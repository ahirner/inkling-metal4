#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Inkling-2-Mini + DSpark Custom Hyper-Fused Metal 4 Kernels for Apple M5 Max
// v3:
//  - 2-byte-aligned char2/uchar2 Q8_0/Q4_0 loads (100% exact!)
//  - Super-fused Q+Gate+R+Sink+K+V single-dispatch projection (6x fewer barriers)
//  - Batched Q/K/V Loop Controllers (4x fewer dispatches)
//  - Barrier-minimized register-cached AttnRes Mix
//  - Sub-block (16-elem) lane-balanced NVFP4 MoE Down (fixes nb=18 44% waste!)
// ============================================================================

struct block_q4_0 {
    half d;
    uint8_t qs[16];
};

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_nvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};

// Temperature sampling through the LM-head argmax (Gumbel-max): with inv_temp > 0 each logit becomes
// softcap(logit) / T plus Gumbel noise keyed by (seed, position of the predicted token, vocab id). The argmax is
// then a sample of softmax(softcap(logits) / T), and every row predicting the same position draws the same
// sample, so exact-match verification of drafts stays lossless. inv_temp == 0 keeps the plain argmax.
struct SampleParams { float inv_temp; uint seed; uint pos0; uint branch_b_start; };

static inline uint lowbias32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

static inline float sample_score(float logit, constant SampleParams& sp, uint row_b, uint vocab_id) {
    if (sp.inv_temp == 0.0f) return logit;
    const bool in_branch = sp.branch_b_start > 0 && row_b >= sp.branch_b_start;
    const uint row_pos = in_branch ? sp.pos0 + 1 + (row_b - sp.branch_b_start) : sp.pos0 + row_b;
    const uint h = lowbias32(vocab_id ^ lowbias32((row_pos + 1) ^ lowbias32(sp.seed)));
    // 23 bits keep u inside (0, 1) in float32: with 24, the top value 1 - 2^-25 rounds to 1 and the noise to +inf.
    const float u = (float(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
    return 30.0f * precise::tanh(logit / 30.0f) * sp.inv_temp - precise::log(-precise::log(u));
}

static inline float bf16_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
}

static inline float4 bf16x4_to_f32(ushort4 b) {
    return as_type<float4>(uint4(b) << 16);
}

static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7u) << 9));
    return (n & 8u) ? -c : c;
}

static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint e = (x >> 3) & 0xFu;
    const uint m = x & 0x7u;
    return e == 0u ? float(m) * (1.0f / 512.0f)
                   : as_type<float>(((e + 120u) << 23) | (m << 20));
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Safely load 4 signed bytes from a 2-byte aligned pointer (block_q8_0.qs)
static inline float4 load_char4_2b(device const int8_t* p) {
    device const char2* p2 = (device const char2*)p;
    char2 a = p2[0];
    char2 b = p2[1];
    return float4(float(a.x), float(a.y), float(b.x), float(b.y));
}

// Safely load 4 unsigned bytes from a 2-byte aligned pointer (block_q4_0.qs)
static inline uchar4 load_uchar4_2b(device const uint8_t* p) {
    device const uchar2* p2 = (device const uchar2*)p;
    uchar2 a = p2[0];
    uchar2 b = p2[1];
    return uchar4(a.x, a.y, b.x, b.y);
}

static inline float dot_q8_block(device const block_q8_0* bk,
                                 float4 x0, float4 x1, float4 x2, float4 x3,
                                 float4 x4, float4 x5, float4 x6, float4 x7) {
    device const int8_t* qs = bk->qs;
    float s = dot(load_char4_2b(qs +  0), x0) + dot(load_char4_2b(qs +  4), x1) +
              dot(load_char4_2b(qs +  8), x2) + dot(load_char4_2b(qs + 12), x3) +
              dot(load_char4_2b(qs + 16), x4) + dot(load_char4_2b(qs + 20), x5) +
              dot(load_char4_2b(qs + 24), x6) + dot(load_char4_2b(qs + 28), x7);
    return s * float(bk->d);
}

static inline float dot_q4_block(device const block_q4_0* bk,
                                 float4 x0, float4 x1, float4 x2, float4 x3,
                                 float4 x4, float4 x5, float4 x6, float4 x7,
                                 float xsum) {
    device const uint8_t* qs = bk->qs;
    uchar4 a = load_uchar4_2b(qs +  0);
    uchar4 b = load_uchar4_2b(qs +  4);
    uchar4 c = load_uchar4_2b(qs +  8);
    uchar4 d = load_uchar4_2b(qs + 12);
    float s = dot(float4(a & 0x0Fu), x0) + dot(float4(b & 0x0Fu), x1) +
              dot(float4(c & 0x0Fu), x2) + dot(float4(d & 0x0Fu), x3) +
              dot(float4(a >> 4),    x4) + dot(float4(b >> 4),    x5) +
              dot(float4(c >> 4),    x6) + dot(float4(d >> 4),    x7);
    return (s - 8.0f * xsum) * float(bk->d);
}

// ============================================================================
// 1. Embedding lookup + RMSNorm
// ============================================================================
kernel void k_embed_norm_bf16(
    device const uint16_t* tok_embd [[buffer(0)]],
    device const float*    tok_norm [[buffer(1)]],
    device const int32_t*  tokens   [[buffer(2)]],
    device float*          out      [[buffer(3)]],
    constant uint&         D        [[buffer(4)]],
    constant float&        eps      [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]])
{
    int tok = tokens[tgp];
    device const uint16_t* row = tok_embd + uint64_t(tok) * D;
    device float* dst = out + uint64_t(tgp) * D;

    float ss = 0.0f;
    for (uint i = tid * 4; i < D; i += tg_size * 4) {
        float4 v = bf16x4_to_f32(*(device const ushort4*)(row + i));
        *(device float4*)(dst + i) = v;
        ss += dot(v, v);
    }
    threadgroup float sh[8];
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float val = simd_sum(tid < (tg_size >> 5) ? sh[tid] : 0.0f);
        if (tid == 0) sh[0] = rsqrt(val / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];
    for (uint i = tid * 4; i < D; i += tg_size * 4) {
        float4 v = *(device float4*)(dst + i);
        float4 w = *(device const float4*)(tok_norm + i);
        *(device float4*)(dst + i) = v * inv * w;
    }
}

kernel void k_embed_norm_q8_0(
    device const block_q8_0* tok_embd [[buffer(0)]],
    device const float*      tok_norm [[buffer(1)]],
    device const int32_t*    tokens   [[buffer(2)]],
    device float*            out      [[buffer(3)]],
    constant uint&           D        [[buffer(4)]],
    constant float&          eps      [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]])
{
    int tok = tokens[tgp];
    uint nb = D >> 5;
    device const block_q8_0* row = tok_embd + uint64_t(tok) * nb;
    device float* dst = out + uint64_t(tgp) * D;

    float ss = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = float(row[i >> 5].d) * float(row[i >> 5].qs[i & 31u]);
        dst[i] = v;
        ss += v * v;
    }
    threadgroup float sh[8];
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float val = simd_sum(tid < (tg_size >> 5) ? sh[tid] : 0.0f);
        if (tid == 0) sh[0] = rsqrt(val / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];
    for (uint i = tid * 4; i < D; i += tg_size * 4) {
        float4 v = *(device float4*)(dst + i);
        float4 w = *(device const float4*)(tok_norm + i);
        *(device float4*)(dst + i) = v * inv * w;
    }
}

// ============================================================================
// 2. Barrier-Minimized Register-Cached Fused Attention Residual Mix
//    Computes ALL source RMS norms in ONE barrier, ALL dots in ONE barrier!
// ============================================================================
struct MixParams {
    uint D;
    uint n_src;
    uint n_q;
    uint B;
    uint apply_norm;
    float eps;
};

kernel void k_fused_attn_res_mix(
    device const float* src0   [[buffer(0)]],
    device const float* cur    [[buffer(1)]],
    device const float* query  [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device float*       out    [[buffer(4)]],
    constant MixParams& p      [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], // 256 threads = 8 simdgroups
    uint tgp [[threadgroup_position_in_grid]])
{
    const uint b = tgp;
    const uint D = p.D;
    const uint D4 = D >> 2;
    const uint n_src = p.n_src;
    const uint n_q = p.n_q;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const uint i0 = tid, i1 = tid + 256, i2 = tid + 512;
    const bool has2 = (i2 < D4);

    float4 sv0[5], sv1[5], sv2[5];
    threadgroup float sh_ss[5][8];
    threadgroup float sh_inv[5];

    // Load all sources ONCE & compute all partial sum-of-squares before ONE barrier!
    for (uint s = 0; s < n_src; ++s) {
        device const float4* v4 = (device const float4*)(
            (s + 1 == n_src) ? (cur + uint64_t(b) * D)
                             : (src0 + (uint64_t(s) * p.B + b) * D));
        float4 a0 = v4[i0], a1 = v4[i1], a2 = has2 ? v4[i2] : float4(0.0f);
        sv0[s] = a0; sv1[s] = a1; sv2[s] = a2;
        float ss = simd_sum(dot(a0, a0) + dot(a1, a1) + dot(a2, a2));
        if (lane == 0) sh_ss[s][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < n_src && lane < 8) {
        float tot = simd_sum(sh_ss[sg][lane]);
        if (lane == 0) sh_inv[sg] = rsqrt(tot / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < n_src; ++s) {
        float inv = sh_inv[s];
        sv0[s] *= inv; sv1[s] *= inv; sv2[s] *= inv;
    }

    const float inv_sqrt_d = rsqrt(float(D));
    threadgroup float sh_dot[4][5][8];
    threadgroup float sh_w[4][5];

    // Compute ALL (q, s) dot products before ONE barrier!
    for (uint q = 0; q < n_q; ++q) {
        device const float4* q4 = (device const float4*)(query + uint64_t(q) * D);
        float4 qv0 = q4[i0], qv1 = q4[i1], qv2 = has2 ? q4[i2] : float4(0.0f);
        for (uint s = 0; s < n_src; ++s) {
            float acc = simd_sum(dot(sv0[s], qv0) + dot(sv1[s], qv1) + dot(sv2[s], qv2));
            if (lane == 0) sh_dot[q][s][sg] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < n_q) {
        // 1 simdgroup handles softmax for query q
        float sc = 0.0f;
        if (lane < n_src) {
            float tot = 0.0f;
            for (uint k = 0; k < 8; ++k) tot += sh_dot[sg][lane][k];
            sc = tot * inv_sqrt_d;
        }
        float mx = simd_max(lane < n_src ? sc : -1e30f);
        float ex = (lane < n_src) ? exp(sc - mx) : 0.0f;
        float sm = simd_sum(ex);
        if (lane < n_src) sh_w[sg][lane] = ex / sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted sum (+ optional fused RMSNorm!)
    float4 o0_arr[4], o1_arr[4], o2_arr[4];
    for (uint q = 0; q < n_q; ++q) {
        float4 o0 = sv0[0] * sh_w[q][0];
        float4 o1 = sv1[0] * sh_w[q][0];
        float4 o2 = sv2[0] * sh_w[q][0];
        for (uint s = 1; s < n_src; ++s) {
            float w = sh_w[q][s];
            o0 += sv0[s] * w; o1 += sv1[s] * w; o2 += sv2[s] * w;
        }
        if (p.apply_norm == 0) {
            device float4* dst4 = (device float4*)(out + (uint64_t(q) * p.B + b) * D);
            dst4[i0] = o0; dst4[i1] = o1; if (has2) dst4[i2] = o2;
        } else {
            o0_arr[q] = o0; o1_arr[q] = o1; o2_arr[q] = o2;
            float ss = simd_sum(dot(o0, o0) + dot(o1, o1) + dot(o2, o2));
            if (lane == 0) sh_ss[q][sg] = ss;
        }
    }
    if (p.apply_norm > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < n_q && lane < 8) {
            float tot = simd_sum(sh_ss[sg][lane]);
            if (lane == 0) sh_inv[sg] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < n_q; ++q) {
            float inv_o = sh_inv[q];
            device const float4* nw4 = (device const float4*)(norm_w + (p.apply_norm == 3 ? uint64_t(q) * D : 0));
            device float4* dst4 = (device float4*)(out + (uint64_t(q) * p.B + b) * D);
            dst4[i0] = o0_arr[q] * inv_o * nw4[i0];
            dst4[i1] = o1_arr[q] * inv_o * nw4[i1];
            if (has2) dst4[i2] = o2_arr[q] * inv_o * nw4[i2];
        }
    }
}

// ============================================================================
// 3. Fast Vectorized RMSNorm (supports n_vecs in grid.y!)
// ============================================================================
kernel void k_rms_norm_multi(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint&      D      [[buffer(3)]],
    constant uint&      B      [[buffer(4)]],
    constant uint&      sep_w  [[buffer(5)]], // 0: shared w, 1: separate w per y
    constant float&     eps    [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], // 256 threads
    uint2 tgp [[threadgroup_position_in_grid]]) // x=b, y=vec_idx(0..2)
{
    const uint b = tgp.x, q = tgp.y;
    const uint D4 = D >> 2;
    const uint64_t off = (uint64_t(q) * B + b) * D;
    device const float4* x4 = (device const float4*)(x + off);
    device const float4* w4 = (device const float4*)(w + (sep_w ? uint64_t(q) * D : 0));
    device float4* dst4 = (device float4*)(out + off);

    const uint i0 = tid, i1 = tid + 256, i2 = tid + 512;
    const bool has2 = (i2 < D4);
    float4 a0 = x4[i0], a1 = x4[i1], a2 = has2 ? x4[i2] : float4(0.0f);
    float ss = simd_sum(dot(a0, a0) + dot(a1, a1) + dot(a2, a2));
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float tot = simd_sum(tid < 8 ? sh[tid] : 0.0f);
        if (tid == 0) sh[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];
    dst4[i0] = a0 * inv * w4[i0];
    dst4[i1] = a1 * inv * w4[i1];
    if (has2) dst4[i2] = a2 * inv * w4[i2];
}

// ============================================================================
// 4. Batched 40-Core Loop Controllers (Q, K, V in ONE batched launch!)
// ============================================================================
kernel void k_loop_prep_norm_multi(
    device const float* cur    [[buffer(0)]], // [n_in, B, D]
    device const float* msg    [[buffer(1)]], // [n_c, B, D]
    device float*       packed [[buffer(2)]], // [n_c, B, 2*D]
    constant uint&      D      [[buffer(3)]],
    constant uint&      B      [[buffer(4)]],
    constant uint&      same_c [[buffer(5)]], // 1 if all n_c read cur[0]
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgp [[threadgroup_position_in_grid]]) // x=b, y=c(0..n_c-1)
{
    const uint b = tgp.x, c = tgp.y;
    const uint D4 = D >> 2;
    const uint i0 = tid, i1 = tid + 256, i2 = tid + 512;
    const bool has2 = (i2 < D4);
    uint64_t coff = (uint64_t(same_c ? 0 : c) * B + b) * D;
    uint64_t moff = (uint64_t(c) * B + b) * D;
    device const float4* c4 = (device const float4*)(cur + coff);
    device const float4* m4 = (device const float4*)(msg + moff);
    float4 c0 = c4[i0], c1 = c4[i1], c2 = has2 ? c4[i2] : float4(0.0f);
    float4 m0 = m4[i0], m1 = m4[i1], m2 = has2 ? m4[i2] : float4(0.0f);

    threadgroup float sh_c[8], sh_m[8];
    float sc = simd_sum(dot(c0, c0) + dot(c1, c1) + dot(c2, c2));
    float sm = simd_sum(dot(m0, m0) + dot(m1, m1) + dot(m2, m2));
    if ((tid & 31u) == 0u) { sh_c[tid >> 5] = sc; sh_m[tid >> 5] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float tc = simd_sum(tid < 8 ? sh_c[tid] : 0.0f);
        float tm = simd_sum(tid < 8 ? sh_m[tid] : 0.0f);
        if (tid == 0) {
            sh_c[0] = rsqrt(tc / float(D) + 1e-6f);
            sh_m[0] = rsqrt(tm / float(D) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ic = sh_c[0], im = sh_m[0];
    uint64_t poff = (uint64_t(c) * B + b) * (2 * D);
    device float4* dst_c = (device float4*)(packed + poff);
    device float4* dst_m = (device float4*)(packed + poff + D);
    dst_c[i0] = c0 * ic; dst_c[i1] = c1 * ic; if (has2) dst_c[i2] = c2 * ic;
    dst_m[i0] = m0 * im; dst_m[i1] = m1 * im; if (has2) dst_m[i2] = m2 * im;
}

struct MultiLoopOffs {
    uint64_t down_off[3];
    uint64_t gain_off[3];
    uint64_t forg_off[3];
    uint32_t D;
    uint32_t B;
    uint32_t same_c;
};

// Batched loop_down (4608 -> 64) for 1 or 3 controllers in ONE dispatch!
kernel void k_loop_down_multi_q8_0(
    device const char*     W_base [[buffer(0)]],
    device const float*    packed [[buffer(1)]], // [n_c, B, 2*D]
    device float*          gate   [[buffer(2)]], // [n_c, B, 64]
    constant MultiLoopOffs& o     [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],  // x=row_tile(0..7), y=b, z=c
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint c = tgp.z, b = tgp.y;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint K = 2 * o.D;
    const uint nb = K >> 5;
    device const block_q8_0* W = (device const block_q8_0*)(W_base + o.down_off[c]);
    device const float* X = packed + (uint64_t(c) * o.B + b) * K;
    device float* Y = gate + (uint64_t(c) * o.B + b) * 64;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
        s0 += dot_q8_block(W + uint64_t(row0 + 0) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        s1 += dot_q8_block(W + uint64_t(row0 + 1) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        s2 += dot_q8_block(W + uint64_t(row0 + 2) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        s3 += dot_q8_block(W + uint64_t(row0 + 3) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_loop_down_multi_q4_0(
    device const char*     W_base [[buffer(0)]],
    device const float*    packed [[buffer(1)]],
    device float*          gate   [[buffer(2)]],
    constant MultiLoopOffs& o     [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint c = tgp.z, b = tgp.y;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint K = 2 * o.D;
    const uint nb = K >> 5;
    device const block_q4_0* W = (device const block_q4_0*)(W_base + o.down_off[c]);
    device const float* X = packed + (uint64_t(c) * o.B + b) * K;
    device float* Y = gate + (uint64_t(c) * o.B + b) * 64;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
        float4 xs = (x0+x1+x2+x3) + (x4v+x5+x6+x7);
        float xsum = xs[0]+xs[1]+xs[2]+xs[3];
        s0 += dot_q4_block(W + uint64_t(row0 + 0) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        s1 += dot_q4_block(W + uint64_t(row0 + 1) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        s2 += dot_q4_block(W + uint64_t(row0 + 2) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        s3 += dot_q4_block(W + uint64_t(row0 + 3) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_loop_down_multi_bf16(
    device const char*     W_base [[buffer(0)]],
    device const float*    packed [[buffer(1)]],
    device float*          gate   [[buffer(2)]],
    constant MultiLoopOffs& o     [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint c = tgp.z, b = tgp.y;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint K = 2 * o.D;
    const uint K4 = K >> 2;
    device const uint16_t* W = (device const uint16_t*)(W_base + o.down_off[c]);
    device const float4* x4 = (device const float4*)(packed + (uint64_t(c) * o.B + b) * K);
    device float* Y = gate + (uint64_t(c) * o.B + b) * 64;

    device const ushort4* r0 = (device const ushort4*)(W + uint64_t(row0+0)*K);
    device const ushort4* r1 = (device const ushort4*)(W + uint64_t(row0+1)*K);
    device const ushort4* r2 = (device const ushort4*)(W + uint64_t(row0+2)*K);
    device const ushort4* r3 = (device const ushort4*)(W + uint64_t(row0+3)*K);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint k = lane; k < K4; k += 32) {
        float4 xv = x4[k];
        s0 += dot(bf16x4_to_f32(r0[k]), xv);
        s1 += dot(bf16x4_to_f32(r1[k]), xv);
        s2 += dot(bf16x4_to_f32(r2[k]), xv);
        s3 += dot(bf16x4_to_f32(r3[k]), xv);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_loop_apply_multi_q8_0(
    device const char*      W_base [[buffer(0)]],
    device const float*     cur    [[buffer(1)]],
    device const float*     msg    [[buffer(2)]],
    device const float*     gate   [[buffer(3)]],
    device float*           out    [[buffer(4)]],
    constant MultiLoopOffs& o      [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) // x=i, y=b, z=c
{
    uint i = gid.x, b = gid.y, c = gid.z;
    if (i >= o.D) return;
    device const float* g = gate + (uint64_t(c) * o.B + b) * 64;
    device const block_q8_0* rg = (device const block_q8_0*)(W_base + o.gain_off[c]) + uint64_t(i) * 2;
    device const block_q8_0* rf = (device const block_q8_0*)(W_base + o.forg_off[c]) + uint64_t(i) * 2;
    float ag = 0.0f, af = 0.0f;
    for (uint ib = 0; ib < 2; ++ib) {
        device const float4* g4 = (device const float4*)(g + ib * 32);
        float4 g0=g4[0],g1=g4[1],g2=g4[2],g3=g4[3],g4v=g4[4],g5=g4[5],g6=g4[6],g7=g4[7];
        ag += dot_q8_block(rg + ib, g0,g1,g2,g3,g4v,g5,g6,g7);
        af += dot_q8_block(rf + ib, g0,g1,g2,g3,g4v,g5,g6,g7);
    }
    uint64_t coff = (uint64_t(o.same_c ? 0 : c) * o.B + b) * o.D + i;
    uint64_t moff = (uint64_t(c) * o.B + b) * o.D + i;
    out[moff] = (1.0f - tanh(af)) * cur[coff] + tanh(ag) * msg[moff];
}

kernel void k_loop_apply_multi_q4_0(
    device const char*      W_base [[buffer(0)]],
    device const float*     cur    [[buffer(1)]],
    device const float*     msg    [[buffer(2)]],
    device const float*     gate   [[buffer(3)]],
    device float*           out    [[buffer(4)]],
    constant MultiLoopOffs& o      [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x, b = gid.y, c = gid.z;
    if (i >= o.D) return;
    device const float* g = gate + (uint64_t(c) * o.B + b) * 64;
    device const block_q4_0* rg = (device const block_q4_0*)(W_base + o.gain_off[c]) + uint64_t(i) * 2;
    device const block_q4_0* rf = (device const block_q4_0*)(W_base + o.forg_off[c]) + uint64_t(i) * 2;
    float ag = 0.0f, af = 0.0f;
    for (uint ib = 0; ib < 2; ++ib) {
        device const float4* g4 = (device const float4*)(g + ib * 32);
        float4 g0=g4[0],g1=g4[1],g2=g4[2],g3=g4[3],g4v=g4[4],g5=g4[5],g6=g4[6],g7=g4[7];
        float4 gs = (g0+g1+g2+g3)+(g4v+g5+g6+g7);
        float gsum = gs[0]+gs[1]+gs[2]+gs[3];
        ag += dot_q4_block(rg + ib, g0,g1,g2,g3,g4v,g5,g6,g7, gsum);
        af += dot_q4_block(rf + ib, g0,g1,g2,g3,g4v,g5,g6,g7, gsum);
    }
    uint64_t coff = (uint64_t(o.same_c ? 0 : c) * o.B + b) * o.D + i;
    uint64_t moff = (uint64_t(c) * o.B + b) * o.D + i;
    out[moff] = (1.0f - tanh(af)) * cur[coff] + tanh(ag) * msg[moff];
}

kernel void k_loop_apply_multi_bf16(
    device const char*      W_base [[buffer(0)]],
    device const float*     cur    [[buffer(1)]],
    device const float*     msg    [[buffer(2)]],
    device const float*     gate   [[buffer(3)]],
    device float*           out    [[buffer(4)]],
    constant MultiLoopOffs& o      [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x, b = gid.y, c = gid.z;
    if (i >= o.D) return;
    device const float4* g4 = (device const float4*)(gate + (uint64_t(c) * o.B + b) * 64);
    device const ushort4* rg = (device const ushort4*)((device const uint16_t*)(W_base + o.gain_off[c]) + uint64_t(i) * 64);
    device const ushort4* rf = (device const ushort4*)((device const uint16_t*)(W_base + o.forg_off[c]) + uint64_t(i) * 64);
    float ag = 0.0f, af = 0.0f;
    for (uint j = 0; j < 16; ++j) {
        float4 gv = g4[j];
        ag += dot(bf16x4_to_f32(rg[j]), gv);
        af += dot(bf16x4_to_f32(rf[j]), gv);
    }
    uint64_t coff = (uint64_t(o.same_c ? 0 : c) * o.B + b) * o.D + i;
    uint64_t moff = (uint64_t(c) * o.B + b) * o.D + i;
    out[moff] = (1.0f - tanh(af)) * cur[coff] + tanh(ag) * msg[moff];
}

// ============================================================================
// 5. SUPER-FUSED Q+Gate+R+Sink+K+V(+DynK+DynV) SINGLE-DISPATCH PROJECTION!
//    Runs ALL 6-8 attention projections concurrently in ONE GPU dispatch!
//    Zero inter-GEMV barriers, 100% 40-core utilization!
// ============================================================================
struct QKVFusedParams {
    uint64_t w_off[8]; // wq, wgate, wrel, wsink, wk, wv, dyn_k, dyn_v
    uint32_t m_end[8]; // cumulative end row: 3072, 6144, 6528, 6552, 7576, 8600, [8632, 8664]
    uint32_t x_idx[8]; // 0, 0, 0, 0, xk_idx, xv_idx, xk_idx, xv_idx
    uint32_t y_off[8]; // float offset in flat packed output buffer (or individual offsets)
    uint32_t n_mats;   // 6 (SWA) or 8 (Full)
    uint32_t K;        // 2304
    uint32_t B;
};

kernel void k_fused_qkv_b1_q8_0(
    device const char*       W_base [[buffer(0)]],
    device const float*      X_base [[buffer(1)]], // [3, D]
    device float*            Y_q    [[buffer(2)]],
    device float*            Y_gate [[buffer(3)]],
    device float*            Y_r    [[buffer(4)]],
    device float*            Y_sink [[buffer(5)]],
    device float*            Y_k    [[buffer(6)]],
    device float*            Y_v    [[buffer(7)]],
    device float*            Y_dk   [[buffer(8)]],
    device float*            Y_dv   [[buffer(9)]],
    constant QKVFusedParams& p      [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    // Each TG handles 8 rows (2 simdgroups x 4 rows) all within the same matrix
    // Wait: every matrix row count (3072, 3072, 384, 24, 1024, 1024, 32, 32) is a MULTIPLE OF 8!
    const uint grow = (tgp.x * 2 + sg) * 4;
    uint mat = 0;
    uint prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) {
        prev_end = p.m_end[mat];
        mat++;
    }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint nb = p.K >> 5;
    device const block_q8_0* W = (device const block_q8_0*)(W_base + p.w_off[mat]);
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * p.K;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
        s0 += dot_q8_block(W + uint64_t(row0 + 0) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        s1 += dot_q8_block(W + uint64_t(row0 + 1) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        s2 += dot_q8_block(W + uint64_t(row0 + 2) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        s3 += dot_q8_block(W + uint64_t(row0 + 3) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                          (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_fused_qkv_b1_q4_0(
    device const char*       W_base [[buffer(0)]],
    device const float*      X_base [[buffer(1)]],
    device float*            Y_q    [[buffer(2)]],
    device float*            Y_gate [[buffer(3)]],
    device float*            Y_r    [[buffer(4)]],
    device float*            Y_sink [[buffer(5)]],
    device float*            Y_k    [[buffer(6)]],
    device float*            Y_v    [[buffer(7)]],
    device float*            Y_dk   [[buffer(8)]],
    device float*            Y_dv   [[buffer(9)]],
    constant QKVFusedParams& p      [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 2 + sg) * 4;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint nb = p.K >> 5;
    device const block_q4_0* W = (device const block_q4_0*)(W_base + p.w_off[mat]);
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * p.K;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
        float4 xs = (x0+x1+x2+x3)+(x4v+x5+x6+x7);
        float xsum = xs[0]+xs[1]+xs[2]+xs[3];
        s0 += dot_q4_block(W + uint64_t(row0 + 0) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        s1 += dot_q4_block(W + uint64_t(row0 + 1) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        s2 += dot_q4_block(W + uint64_t(row0 + 2) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        s3 += dot_q4_block(W + uint64_t(row0 + 3) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                          (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_fused_qkv_b1_bf16(
    device const char*       W_base [[buffer(0)]],
    device const float*      X_base [[buffer(1)]],
    device float*            Y_q    [[buffer(2)]],
    device float*            Y_gate [[buffer(3)]],
    device float*            Y_r    [[buffer(4)]],
    device float*            Y_sink [[buffer(5)]],
    device float*            Y_k    [[buffer(6)]],
    device float*            Y_v    [[buffer(7)]],
    device float*            Y_dk   [[buffer(8)]],
    device float*            Y_dv   [[buffer(9)]],
    constant QKVFusedParams& p      [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 2 + sg) * 4;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint K = p.K, K4 = K >> 2;
    device const uint16_t* W = (device const uint16_t*)(W_base + p.w_off[mat]);
    device const float4* x4 = (device const float4*)(X_base + uint64_t(p.x_idx[mat]) * K);

    device const ushort4* r0 = (device const ushort4*)(W + uint64_t(row0+0)*K);
    device const ushort4* r1 = (device const ushort4*)(W + uint64_t(row0+1)*K);
    device const ushort4* r2 = (device const ushort4*)(W + uint64_t(row0+2)*K);
    device const ushort4* r3 = (device const ushort4*)(W + uint64_t(row0+3)*K);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint k = lane; k < K4; k += 32) {
        float4 xv = x4[k];
        s0 += dot(bf16x4_to_f32(r0[k]), xv);
        s1 += dot(bf16x4_to_f32(r1[k]), xv);
        s2 += dot(bf16x4_to_f32(r2[k]), xv);
        s3 += dot(bf16x4_to_f32(r3[k]), xv);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                          (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

// Standard GEMV (B=1 specialized + batched B=2..8) with SAFE 2-byte aligned loads!
struct GemvParams {
    uint M;
    uint K;
    uint B;
};

kernel void k_gemv_q8_0_b1(
    device const block_q8_0* W [[buffer(0)]],
    device const float*      X [[buffer(1)]],
    device float*            Y [[buffer(2)]],
    constant GemvParams&     p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nb = p.K >> 5;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const bool h1 = (row0 + 1 < p.M), h2 = (row0 + 2 < p.M), h3 = (row0 + 3 < p.M);

    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
        if (row0 < p.M) s0 += dot_q8_block(W + uint64_t(row0 + 0) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        if (h1)         s1 += dot_q8_block(W + uint64_t(row0 + 1) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        if (h2)         s2 += dot_q8_block(W + uint64_t(row0 + 2) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
        if (h3)         s3 += dot_q8_block(W + uint64_t(row0 + 3) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        if (row0 < p.M) Y[row0]     = s0;
        if (h1)         Y[row0 + 1] = s1;
        if (h2)         Y[row0 + 2] = s2;
        if (h3)         Y[row0 + 3] = s3;
    }
}

kernel void k_gemv_q4_0_b1(
    device const block_q4_0* W [[buffer(0)]],
    device const float*      X [[buffer(1)]],
    device float*            Y [[buffer(2)]],
    constant GemvParams&     p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nb = p.K >> 5;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const bool h1 = (row0 + 1 < p.M), h2 = (row0 + 2 < p.M), h3 = (row0 + 3 < p.M);

    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
        float4 xs = (x0+x1+x2+x3)+(x4v+x5+x6+x7);
        float xsum = xs[0]+xs[1]+xs[2]+xs[3];
        if (row0 < p.M) s0 += dot_q4_block(W + uint64_t(row0 + 0) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        if (h1)         s1 += dot_q4_block(W + uint64_t(row0 + 1) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        if (h2)         s2 += dot_q4_block(W + uint64_t(row0 + 2) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        if (h3)         s3 += dot_q4_block(W + uint64_t(row0 + 3) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        if (row0 < p.M) Y[row0]     = s0;
        if (h1)         Y[row0 + 1] = s1;
        if (h2)         Y[row0 + 2] = s2;
        if (h3)         Y[row0 + 3] = s3;
    }
}

kernel void k_gemv_bf16_b1(
    device const uint16_t* W [[buffer(0)]],
    device const float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant GemvParams&   p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint K = p.K, K4 = K >> 2;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const bool h1 = (row0 + 1 < p.M), h2 = (row0 + 2 < p.M), h3 = (row0 + 3 < p.M);

    device const ushort4* r0 = (device const ushort4*)(W + uint64_t(row0) * K);
    device const ushort4* r1 = (device const ushort4*)(W + uint64_t(row0 + 1) * K);
    device const ushort4* r2 = (device const ushort4*)(W + uint64_t(row0 + 2) * K);
    device const ushort4* r3 = (device const ushort4*)(W + uint64_t(row0 + 3) * K);
    device const float4* x4 = (device const float4*)X;

    for (uint k = lane; k < K4; k += 32) {
        float4 xv = x4[k];
        if (row0 < p.M) s0 += dot(bf16x4_to_f32(r0[k]), xv);
        if (h1)         s1 += dot(bf16x4_to_f32(r1[k]), xv);
        if (h2)         s2 += dot(bf16x4_to_f32(r2[k]), xv);
        if (h3)         s3 += dot(bf16x4_to_f32(r3[k]), xv);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        if (row0 < p.M) Y[row0]     = s0;
        if (h1)         Y[row0 + 1] = s1;
        if (h2)         Y[row0 + 2] = s2;
        if (h3)         Y[row0 + 3] = s3;
    }
}

kernel void k_gemv_q8_0(
    device const block_q8_0* W [[buffer(0)]],
    device const float*      X [[buffer(1)]],
    device float*            Y [[buffer(2)]],
    constant GemvParams&     p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb = p.K >> 5;
    const uint B = p.B;
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    const bool has1 = (row0 + 1 < p.M);

    for (uint ib = lane; ib < nb; ib += 32) {
        device const block_q8_0* b0 = W + uint64_t(row0) * nb + ib;
        device const block_q8_0* b1 = has1 ? (W + uint64_t(row0 + 1) * nb + ib) : b0;
        uint k_base = ib * 32;
        for (uint bt = 0; bt < B; ++bt) {
            device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
            float4 x0=x4[0],x1=x4[1],x2=x4[2],x3=x4[3],x4v=x4[4],x5=x4[5],x6=x4[6],x7=x4[7];
            if (row0 < p.M) acc0[bt] += dot_q8_block(b0, x0,x1,x2,x3,x4v,x5,x6,x7);
            if (has1)       acc1[bt] += dot_q8_block(b1, x0,x1,x2,x3,x4v,x5,x6,x7);
        }
    }
    for (uint bt = 0; bt < B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = has1 ? simd_sum(acc1[bt]) : 0.0f;
        if (lane == 0) {
            if (row0 < p.M) Y[uint64_t(bt) * p.M + row0] = v0;
            if (has1)       Y[uint64_t(bt) * p.M + row0 + 1] = v1;
        }
    }
}

kernel void k_gemv_q4_0(
    device const block_q4_0* W [[buffer(0)]],
    device const float*      X [[buffer(1)]],
    device float*            Y [[buffer(2)]],
    constant GemvParams&     p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb = p.K >> 5;
    const uint B = p.B;
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    const bool has1 = (row0 + 1 < p.M);

    for (uint ib = lane; ib < nb; ib += 32) {
        device const block_q4_0* b0 = W + uint64_t(row0) * nb + ib;
        device const block_q4_0* b1 = has1 ? (W + uint64_t(row0 + 1) * nb + ib) : b0;
        uint k_base = ib * 32;
        for (uint bt = 0; bt < B; ++bt) {
            device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
            float4 x0=x4[0],x1=x4[1],x2=x4[2],x3=x4[3],x4v=x4[4],x5=x4[5],x6=x4[6],x7=x4[7];
            float4 xs = (x0+x1+x2+x3)+(x4v+x5+x6+x7);
            float xsum = xs[0]+xs[1]+xs[2]+xs[3];
            if (row0 < p.M) acc0[bt] += dot_q4_block(b0, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
            if (has1)       acc1[bt] += dot_q4_block(b1, x0,x1,x2,x3,x4v,x5,x6,x7, xsum);
        }
    }
    for (uint bt = 0; bt < B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = has1 ? simd_sum(acc1[bt]) : 0.0f;
        if (lane == 0) {
            if (row0 < p.M) Y[uint64_t(bt) * p.M + row0] = v0;
            if (has1)       Y[uint64_t(bt) * p.M + row0 + 1] = v1;
        }
    }
}

kernel void k_gemv_bf16(
    device const uint16_t* W [[buffer(0)]],
    device const float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant GemvParams&   p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint K = p.K, K4 = K >> 2, B = p.B;
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    const bool has1 = (row0 + 1 < p.M);
    device const ushort4* r0 = (device const ushort4*)(W + uint64_t(row0) * K);
    device const ushort4* r1 = has1 ? (device const ushort4*)(W + uint64_t(row0 + 1) * K) : r0;

    for (uint k = lane; k < K4; k += 32) {
        float4 w0 = bf16x4_to_f32(r0[k]);
        float4 w1 = has1 ? bf16x4_to_f32(r1[k]) : float4(0.0f);
        for (uint bt = 0; bt < B; ++bt) {
            float4 xv = ((device const float4*)(X + uint64_t(bt) * K))[k];
            acc0[bt] += dot(w0, xv);
            if (has1) acc1[bt] += dot(w1, xv);
        }
    }
    for (uint bt = 0; bt < B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = has1 ? simd_sum(acc1[bt]) : 0.0f;
        if (lane == 0) {
            if (row0 < p.M) Y[uint64_t(bt) * p.M + row0] = v0;
            if (has1)       Y[uint64_t(bt) * p.M + row0 + 1] = v1;
        }
    }
}

// ============================================================================
// 6. Fused Causal ShortConv (supports K+V fused in grid.y=2!)
// ============================================================================
struct ConvParams {
    uint C;
    uint B;
    uint has_dyn;
    uint n_heads;
    float out_scale;
    uint branch_b_start;
};

kernel void k_fused_shortconv(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* dyn     [[buffer(2)]],
    device float*       state   [[buffer(3)]],
    device float*       out     [[buffer(4)]],
    device const float* res_add [[buffer(5)]],
    constant ConvParams& p      [[buffer(6)]],
    constant uint&       add_res [[buffer(7)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    float4 wv = *(device const float4*)(w + c * 4);
    uint head = p.has_dyn ? (c / (p.C / p.n_heads)) : 0;

    for (uint b = 0; b < p.B; ++b) {
        float xt = x[uint64_t(b) * p.C + c];
        float s = wv[0] * h0 + wv[1] * h1 + wv[2] * h2 + wv[3] * xt;
        if (p.has_dyn) {
            float4 dt = *(device const float4*)(dyn + (uint64_t(b) * p.n_heads + head) * 4);
            s += dt[0] * xt + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
        }
        float y = (xt + s) * p.out_scale;
        if (add_res) y += res_add[uint64_t(b) * p.C + c];
        out[uint64_t(b) * p.C + c] = y;
        h0 = h1; h1 = h2; h2 = xt;
    }
    state[c * 3 + 0] = h0;
    state[c * 3 + 1] = h1;
    state[c * 3 + 2] = h2;
}

// ============================================================================
// 7. Fused Q/K/R L2 Clip + V RMSNorm + Tau Scale + KV Cache Write
// ============================================================================
struct QKVRParams {
    uint B;
    uint pos0;
    uint is_swa;
    uint kv_capacity;
    float qk_clip;
    float rel_clip;
    float eps;
    float log_floor;
    float log_alpha;
    uint branch_b_start;
};

kernel void k_fused_qkvr_prep(
    device float*       Q       [[buffer(0)]],
    device const float* K_in    [[buffer(1)]],
    device const float* V_in    [[buffer(2)]],
    device float*       R       [[buffer(3)]],
    device const float* q_clip  [[buffer(4)]],
    device const float* r_clip  [[buffer(5)]],
    device half*        K_cache [[buffer(6)]],
    device half*        V_cache [[buffer(7)]],
    constant QKVRParams& p      [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint hid = tgp.x, b = tgp.y, pos = p.pos0 + b;
    const uint eff_pos = (p.branch_b_start > 0 && b >= p.branch_b_start) ? (p.pos0 + 1 + (b - p.branch_b_start)) : pos;
    float tau = 1.0f;
    if (!p.is_swa) {
        tau = 1.0f + p.log_alpha * log(max(1.0f, float(eff_pos + 1) / p.log_floor));
    }

    if (hid < 24) {
        device float* qh = Q + (uint64_t(b) * 24 + hid) * 128;
        device const float* qcw = q_clip + uint64_t(hid) * 128;
        float4 qv = *(device const float4*)(qh + lane * 4) * *(device const float4*)(qcw + lane * 4);
        float n2 = simd_sum(dot(qv, qv));
        *(device float4*)(qh + lane * 4) = qv * ((p.qk_clip / max(sqrt(n2), p.qk_clip)) * tau);

        device float* rh = R + (uint64_t(b) * 24 + hid) * 16;
        device const float* rcw = r_clip + uint64_t(hid) * 16;
        float rv = (lane < 16) ? (rh[lane] * rcw[lane]) : 0.0f;
        float rn2 = simd_sum(rv * rv);
        if (lane < 16) rh[lane] = rv * ((p.rel_clip / max(sqrt(rn2), p.rel_clip)) * tau);
    } else if (hid < 32) {
        uint hk = hid - 24;
        uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
        float4 kv = *(device const float4*)(K_in + (uint64_t(b) * 8 + hk) * 128 + lane * 4);
        float n2 = simd_sum(dot(kv, kv));
        kv *= (p.qk_clip / max(sqrt(n2), p.qk_clip));
        *(device half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4) = half4(kv);
    } else {
        uint hv = hid - 32;
        uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
        float4 vv = *(device const float4*)(V_in + (uint64_t(b) * 8 + hv) * 128 + lane * 4);
        float ss = simd_sum(dot(vv, vv));
        vv *= rsqrt(ss / 128.0f + p.eps);
        *(device half4*)(V_cache + (uint64_t(slot) * 8 + hv) * 128 + lane * 4) = half4(vv);
    }
}

// ============================================================================
// 8. Fused Banded FlashAttention + On-the-Fly RelBias + Sink + Sigmoid Gate
// ============================================================================
struct AttnParams {
    uint pos0;
    uint is_swa;
    uint swa_window;
    uint kv_capacity;
    uint rel_extent;
    float kq_scale;
    uint branch_b_start;
};

kernel void k_fused_attn_decode(
    device const float* Q        [[buffer(0)]],
    device const half*  K_cache  [[buffer(1)]],
    device const half*  V_cache  [[buffer(2)]],
    device const float* R        [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const float* sink     [[buffer(5)]],
    device const float* gate     [[buffer(6)]],
    device float*       O        [[buffer(7)]],
    constant AttnParams& p       [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgp.x, b = tgp.y, hk = h / 3, pos = p.pos0 + b;
    const bool in_b = (p.branch_b_start > 0 && b >= p.branch_b_start);
    const uint eff_pos = in_b ? (p.pos0 + 1 + (b - p.branch_b_start)) : pos;
    const uint p_start = (p.is_swa && eff_pos >= p.swa_window) ? (eff_pos - p.swa_window + 1) : 0;

    float4 qv = *(device const float4*)(Q + (uint64_t(b) * 24 + h) * 128 + lane * 4) * p.kq_scale;
    threadgroup float sh_r[16];
    if (sg == 0 && lane < 16) sh_r[lane] = R[(uint64_t(b) * 24 + h) * 16 + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_local = (sg == 0) ? sink[uint64_t(b) * 24 + h] : -1e30f;
    float l_local = (sg == 0) ? 1.0f : 0.0f;
    float4 o_local = float4(0.0f);

    for (uint kp = p_start + sg; kp <= pos; kp += 4) {
        if (in_b && kp > p.pos0 && kp < p.pos0 + p.branch_b_start) continue;
        uint slot = p.is_swa ? (kp % p.kv_capacity) : kp;
        float4 kv = float4(*(device const half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4));
        float score = simd_sum(dot(qv, kv));
        uint eff_kp = (in_b && kp >= p.pos0 + p.branch_b_start) ? (p.pos0 + 1 + (kp - (p.pos0 + p.branch_b_start))) : kp;
        uint dist = eff_pos - eff_kp;
        if (dist < p.rel_extent) {
            float rb = (lane < 16) ? (rel_bias[uint64_t(dist) * 16 + lane] * sh_r[lane]) : 0.0f;
            score += simd_sum(rb);
        }
        float m_new = max(m_local, score);
        float alpha = exp(m_local - m_new);
        float beta = exp(score - m_new);
        l_local = l_local * alpha + beta;
        float4 vv = float4(*(device const half4*)(V_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4));
        o_local = o_local * alpha + vv * beta;
        m_local = m_new;
    }

    threadgroup float sh_m[4], sh_l[4];
    threadgroup float4 sh_o[4][32];
    if (lane == 0) { sh_m[sg] = m_local; sh_l[sg] = l_local; }
    sh_o[sg][lane] = o_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m_all = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float w0 = exp(sh_m[0] - m_all), w1 = exp(sh_m[1] - m_all);
        float w2 = exp(sh_m[2] - m_all), w3 = exp(sh_m[3] - m_all);
        float l_all = sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3;
        float4 o_all = (sh_o[0][lane]*w0 + sh_o[1][lane]*w1 + sh_o[2][lane]*w2 + sh_o[3][lane]*w3) / l_all;
        float4 gv = *(device const float4*)(gate + (uint64_t(b) * 24 + h) * 128 + lane * 4);
        float4 sg_v = float4(fast_sigmoid(gv[0]), fast_sigmoid(gv[1]), fast_sigmoid(gv[2]), fast_sigmoid(gv[3]));
        *(device float4*)(O + (uint64_t(b) * 24 + h) * 128 + lane * 4) = o_all * sg_v;
    }
}

// ============================================================================
// 9. 40-Core Parallel MoE Router
// ============================================================================
kernel void k_moe_router_stage1(
    device const float* x        [[buffer(0)]],
    device const float* w_router [[buffer(1)]],
    device const float* bias     [[buffer(2)]],
    device float*       probs    [[buffer(3)]],
    device float*       scores   [[buffer(4)]],
    constant uint&      D        [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint e = tgp.x * 4 + sg;
    const uint b = tgp.y;
    const uint D4 = D >> 2;
    device const float4* row = (device const float4*)(w_router + uint64_t(e) * D);
    device const float4* xb  = (device const float4*)(x + uint64_t(b) * D);
    float acc = 0.0f;
    for (uint i = lane; i < D4; i += 32) acc += dot(row[i], xb[i]);
    acc = simd_sum(acc);
    if (lane == 0) {
        float p = fast_sigmoid(acc);
        probs[uint64_t(b) * 128 + e] = p;
        scores[uint64_t(b) * 128 + e] = p + bias[e];
    }
}

kernel void k_moe_router_topk(
    device const float* probs   [[buffer(0)]],
    device const float* scores  [[buffer(1)]],
    device int32_t*     top_ids [[buffer(2)]],
    device float*       top_w   [[buffer(3)]],
    constant float&     w_scale [[buffer(4)]],
    constant uint&      top_k   [[buffer(5)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint64_t base = uint64_t(b) * 128;
    float s[4]; int id[4];
    for (int j = 0; j < 4; ++j) { int e = tid * 4 + j; s[j] = scores[base + e]; id[j] = e; }

    int32_t out_ids[8]; float out_p[8];
    for (uint k = 0; k < top_k; ++k) {
        float best_s = s[0]; int best_e = id[0]; int best_j = 0;
        for (int j = 1; j < 4; ++j) {
            if (s[j] > best_s) { best_s = s[j]; best_e = id[j]; best_j = j; }
        }
        float gmax = simd_max(best_s);
        int win = simd_min((best_s == gmax) ? best_e : 999999);
        if (best_e == win) s[best_j] = -1e30f;
        if (tid == 0) { out_ids[k] = win; out_p[k] = probs[base + win]; }
    }
    if (tid == 0) {
        float sum = 1e-20f;
        for (uint k = 0; k < top_k; ++k) sum += out_p[k];
        float mult = w_scale / sum;
        for (uint k = 0; k < top_k; ++k) {
            top_ids[b * 8 + k] = out_ids[k];
            top_w[b * 8 + k] = out_p[k] * mult;
        }
    }
}

// ============================================================================
// 10. Lane-Balanced Sub-Block NVFP4 MoE Gate+Up+SiTU (144 sub-blocks / 32 lanes)
//     Each lane processes 1 sub-block (16 weights = 8 bytes = 2 uint32s) at a time!
//     For D=2304: 144 sub-blocks -> 4.5 iters (90% lane utilization vs 75%!)
// ============================================================================
struct MoeParams {
    uint D;
    uint FF;
    uint has_scale;
    uint top_k;
    float situ_beta;
    float situ_lbeta;
};

static inline float dot_nvfp4_subblock(device const block_nvfp4& bk, uint sub,
                                       float4 y0, float4 y1, float4 y2, float4 y3) {
    device const uint32_t* pw = (device const uint32_t*)(bk.qs + sub * 8);
    uint32_t w0 = pw[0], w1 = pw[1];
    float4 a = (y0 * e2m1_lo4(w0) + y2 * e2m1_lo4(w1)) + (y1 * e2m1_hi4(w0) + y3 * e2m1_hi4(w1));
    return ue4m3_to_fp32(bk.d[sub]) * 16384.0f * ((a[0] + a[1]) + (a[2] + a[3]));
}

kernel void k_fused_moe_gate_up_situ_nvfp4(
    device const block_nvfp4* W_gu    [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device const float*       X       [[buffer(2)]],
    device const int32_t*     top_ids [[buffer(3)]],
    device float*             H_out   [[buffer(4)]],
    constant MoeParams&       p       [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile(0..FF/4-1), y=k(0..7), z=b
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.z, k_idx = tgp.y;
    const int32_t eid = top_ids[b * 8 + k_idx];
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb = p.D / 64;        // 36
    const uint nsb = p.D / 16;       // 144
    const uint64_t exp_stride = uint64_t(2 * p.FF) * nb;
    device const block_nvfp4* W_exp = W_gu + uint64_t(eid) * exp_stride;
    device const float* xb = X + uint64_t(b) * p.D;

    float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
    const bool h1 = (row0 + 1 < p.FF);

    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ib = sb >> 2;
        uint sub = sb & 3u;
        device const float4* y4 = (device const float4*)(xb + sb * 16);
        float4 y0 = y4[0], y1 = y4[2], y2 = y4[1], y3 = y4[3];
        g0 += dot_nvfp4_subblock(W_exp[uint64_t(row0) * nb + ib], sub, y0, y1, y2, y3);
        u0 += dot_nvfp4_subblock(W_exp[uint64_t(p.FF + row0) * nb + ib], sub, y0, y1, y2, y3);
        if (h1) {
            g1 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 1) * nb + ib], sub, y0, y1, y2, y3);
            u1 += dot_nvfp4_subblock(W_exp[uint64_t(p.FF + row0 + 1) * nb + ib], sub, y0, y1, y2, y3);
        }
    }

    float sc = p.has_scale ? W_scale[eid] : 1.0f;
    g0 = simd_sum(g0) * sc; u0 = simd_sum(u0) * sc;
    g1 = simd_sum(g1) * sc; u1 = simd_sum(u1) * sc;
    if (lane == 0) {
        uint64_t base = (uint64_t(b) * 8 + k_idx) * p.FF;
        if (row0 < p.FF) {
            H_out[base + row0] = (p.situ_beta * tanh(g0 / p.situ_beta) * fast_sigmoid(g0)) *
                                 (p.situ_lbeta * tanh(u0 / p.situ_lbeta));
        }
        if (h1) {
            H_out[base + row0 + 1] = (p.situ_beta * tanh(g1 / p.situ_beta) * fast_sigmoid(g1)) *
                                     (p.situ_lbeta * tanh(u1 / p.situ_lbeta));
        }
    }
}

// ============================================================================
// 11. Lane-Balanced Sub-Block NVFP4 MoE Down + Weighted Reduce!
//     FF=1152 -> 72 sub-blocks across 32 lanes (eliminates 44% idle-lane waste!)
// ============================================================================
kernel void k_fused_moe_down_reduce_nvfp4(
    device const block_nvfp4* W_down  [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device const float*       H_in    [[buffer(2)]],
    device const int32_t*     top_ids [[buffer(3)]],
    device const float*       top_w   [[buffer(4)]],
    device float*             Y_out   [[buffer(5)]],
    constant MoeParams&       p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=0..D/8-1, y=b
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.y;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nb = p.FF / 64;   // 18
    const uint nsb = p.FF / 16;  // 72
    const uint64_t exp_stride = uint64_t(p.D) * nb;

    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;

    for (uint k_idx = 0; k_idx < p.top_k; ++k_idx) {
        const int32_t eid = top_ids[b * 8 + k_idx];
        const float w_mult = top_w[b * 8 + k_idx] * (p.has_scale ? W_scale[eid] : 1.0f);
        device const block_nvfp4* W_exp = W_down + uint64_t(eid) * exp_stride;
        device const float* hb = H_in + (uint64_t(b) * 8 + k_idx) * p.FF;

        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2;
            uint sub = sb & 3u;
            device const float4* y4 = (device const float4*)(hb + sb * 16);
            float4 y0 = y4[0], y1 = y4[2], y2 = y4[1], y3 = y4[3];
            a0 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 0) * nb + ib], sub, y0, y1, y2, y3);
            a1 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 1) * nb + ib], sub, y0, y1, y2, y3);
            a2 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 2) * nb + ib], sub, y0, y1, y2, y3);
            a3 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 3) * nb + ib], sub, y0, y1, y2, y3);
        }
        t0 += a0 * w_mult; t1 += a1 * w_mult; t2 += a2 * w_mult; t3 += a3 * w_mult;
    }

    t0 = simd_sum(t0); t1 = simd_sum(t1); t2 = simd_sum(t2); t3 = simd_sum(t3);
    if (lane == 0) {
        device float* y = Y_out + uint64_t(b) * p.D + row0;
        y[0] = t0; y[1] = t1; y[2] = t2; y[3] = t3;
    }
}

// BF16 MoE (lossless original GGUF blk.20..23)
kernel void k_fused_moe_gate_up_situ_bf16(
    device const uint16_t* W_gu    [[buffer(0)]],
    device const float*    X       [[buffer(1)]],
    device const int32_t*  top_ids [[buffer(2)]],
    device float*          H_out   [[buffer(3)]],
    constant MoeParams&    p       [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.z, k_idx = tgp.y;
    const int32_t eid = top_ids[b * 8 + k_idx];
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint64_t exp_stride = uint64_t(2 * p.FF) * p.D;
    device const uint16_t* W_exp = W_gu + uint64_t(eid) * exp_stride;
    device const float4* x4 = (device const float4*)(X + uint64_t(b) * p.D);
    const uint D4 = p.D >> 2;

    float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
    for (uint k = lane; k < D4; k += 32) {
        float4 xv = x4[k];
        g0 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(row0) * p.D))[k]), xv);
        u0 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(p.FF + row0) * p.D))[k]), xv);
        g1 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(row0 + 1) * p.D))[k]), xv);
        u1 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(p.FF + row0 + 1) * p.D))[k]), xv);
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        uint64_t base = (uint64_t(b) * 8 + k_idx) * p.FF;
        H_out[base + row0]     = (p.situ_beta * tanh(g0 / p.situ_beta) * fast_sigmoid(g0)) * (p.situ_lbeta * tanh(u0 / p.situ_lbeta));
        H_out[base + row0 + 1] = (p.situ_beta * tanh(g1 / p.situ_beta) * fast_sigmoid(g1)) * (p.situ_lbeta * tanh(u1 / p.situ_lbeta));
    }
}

kernel void k_fused_moe_down_reduce_bf16(
    device const uint16_t* W_down  [[buffer(0)]],
    device const float*    H_in    [[buffer(1)]],
    device const int32_t*  top_ids [[buffer(2)]],
    device const float*    top_w   [[buffer(3)]],
    device float*          Y_out   [[buffer(4)]],
    constant MoeParams&    p       [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.y;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint64_t exp_stride = uint64_t(p.D) * p.FF;
    const uint FF4 = p.FF >> 2;
    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;

    for (uint k_idx = 0; k_idx < p.top_k; ++k_idx) {
        const int32_t eid = top_ids[b * 8 + k_idx];
        const float w_mult = top_w[b * 8 + k_idx];
        device const uint16_t* W_exp = W_down + uint64_t(eid) * exp_stride;
        device const float4* h4 = (device const float4*)(H_in + (uint64_t(b) * 8 + k_idx) * p.FF);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint k = lane; k < FF4; k += 32) {
            float4 hv = h4[k];
            a0 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(row0+0)*p.FF))[k]), hv);
            a1 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(row0+1)*p.FF))[k]), hv);
            a2 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(row0+2)*p.FF))[k]), hv);
            a3 += dot(bf16x4_to_f32(((device const ushort4*)(W_exp + uint64_t(row0+3)*p.FF))[k]), hv);
        }
        t0 += a0*w_mult; t1 += a1*w_mult; t2 += a2*w_mult; t3 += a3*w_mult;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1); t2 = simd_sum(t2); t3 = simd_sum(t3);
    if (lane == 0) {
        device float* y = Y_out + uint64_t(b) * p.D + row0;
        y[0] = t0; y[1] = t1; y[2] = t2; y[3] = t3;
    }
}

// ============================================================================
// 12. Vectorized LM Head Argmax (SAFE 2-byte aligned Q8_0 / Q4_0 + BF16!)
// ============================================================================
kernel void k_lm_head_argmax_stage1_q8_0(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            p_val [[buffer(2)]],
    device int32_t*          p_id  [[buffer(3)]],
    constant uint&           V     [[buffer(4)]],
    constant uint&           D     [[buffer(5)]],
    constant uint&           B     [[buffer(6)]],
    constant SampleParams&   sp    [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.y;
    const uint nb = D >> 5;
    device const float* xb = X + uint64_t(b) * D;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    float best_v = -1e30f; int32_t best_i = 0;
    for (uint row = row_start + sg; row < row_end; row += 4) {
        float acc = 0.0f;
        for (uint ib = lane; ib < nb; ib += 32) {
            device const float4* x4 = (device const float4*)(xb + ib * 32);
            acc += dot_q8_block(W + uint64_t(row) * nb + ib,
                                x4[0],x4[1],x4[2],x4[3],x4[4],x4[5],x4[6],x4[7]);
        }
        float v = sample_score(simd_sum(acc), sp, b, row);
        if (lane == 0 && v > best_v) { best_v = v; best_i = int32_t(row); }
    }
    threadgroup float sh_v[4]; threadgroup int32_t sh_i[4];
    if (lane == 0) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float bv = sh_v[0]; int32_t bi = sh_i[0];
        for (int k = 1; k < 4; ++k) {
            if (sh_v[k] > bv || (sh_v[k] == bv && sh_i[k] < bi)) { bv = sh_v[k]; bi = sh_i[k]; }
        }
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        p_val[uint64_t(b) * n_tgs + tgp.x] = bv;
        p_id[uint64_t(b) * n_tgs + tgp.x] = bi;
    }
}

kernel void k_lm_head_argmax_stage1_q4_0(
    device const block_q4_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            p_val [[buffer(2)]],
    device int32_t*          p_id  [[buffer(3)]],
    constant uint&           V     [[buffer(4)]],
    constant uint&           D     [[buffer(5)]],
    constant uint&           B     [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.y;
    const uint nb = D >> 5;
    device const float* xb = X + uint64_t(b) * D;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    float best_v = -1e30f; int32_t best_i = 0;
    for (uint row = row_start + sg; row < row_end; row += 4) {
        float acc = 0.0f;
        for (uint ib = lane; ib < nb; ib += 32) {
            device const float4* x4 = (device const float4*)(xb + ib * 32);
            float4 x0=x4[0],x1=x4[1],x2=x4[2],x3=x4[3],x4v=x4[4],x5=x4[5],x6=x4[6],x7=x4[7];
            float4 xs = (x0+x1+x2+x3)+(x4v+x5+x6+x7);
            acc += dot_q4_block(W + uint64_t(row) * nb + ib, x0,x1,x2,x3,x4v,x5,x6,x7, xs[0]+xs[1]+xs[2]+xs[3]);
        }
        float v = simd_sum(acc);
        if (lane == 0 && v > best_v) { best_v = v; best_i = int32_t(row); }
    }
    threadgroup float sh_v[4]; threadgroup int32_t sh_i[4];
    if (lane == 0) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float bv = sh_v[0]; int32_t bi = sh_i[0];
        for (int k = 1; k < 4; ++k) {
            if (sh_v[k] > bv || (sh_v[k] == bv && sh_i[k] < bi)) { bv = sh_v[k]; bi = sh_i[k]; }
        }
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        p_val[uint64_t(b) * n_tgs + tgp.x] = bv;
        p_id[uint64_t(b) * n_tgs + tgp.x] = bi;
    }
}

kernel void k_lm_head_argmax_stage1_bf16(
    device const uint16_t* W     [[buffer(0)]],
    device const float*    X     [[buffer(1)]],
    device float*          p_val [[buffer(2)]],
    device int32_t*        p_id  [[buffer(3)]],
    constant uint&         V     [[buffer(4)]],
    constant uint&         D     [[buffer(5)]],
    constant uint&         B     [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint b = tgp.y;
    const uint D4 = D >> 2;
    device const float4* x4 = (device const float4*)(X + uint64_t(b) * D);
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    float best_v = -1e30f; int32_t best_i = 0;
    for (uint row = row_start + sg; row < row_end; row += 4) {
        device const ushort4* wr = (device const ushort4*)(W + uint64_t(row) * D);
        float acc = 0.0f;
        for (uint k = lane; k < D4; k += 32) acc += dot(bf16x4_to_f32(wr[k]), x4[k]);
        float v = simd_sum(acc);
        if (lane == 0 && v > best_v) { best_v = v; best_i = int32_t(row); }
    }
    threadgroup float sh_v[4]; threadgroup int32_t sh_i[4];
    if (lane == 0) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float bv = sh_v[0]; int32_t bi = sh_i[0];
        for (int k = 1; k < 4; ++k) {
            if (sh_v[k] > bv || (sh_v[k] == bv && sh_i[k] < bi)) { bv = sh_v[k]; bi = sh_i[k]; }
        }
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        p_val[uint64_t(b) * n_tgs + tgp.x] = bv;
        p_id[uint64_t(b) * n_tgs + tgp.x] = bi;
    }
}

kernel void k_argmax_stage2(
    device const float*   p_val [[buffer(0)]],
    device const int32_t* p_id  [[buffer(1)]],
    device int32_t*       out   [[buffer(2)]],
    constant uint&        n_tgs [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    float bv = -1e30f; int32_t bi = 0;
    uint64_t off = uint64_t(b) * n_tgs;
    for (uint i = 0; i < n_tgs; ++i) {
        float v = p_val[off + i]; int32_t id = p_id[off + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    out[b] = bi;
}

kernel void k_copy_f32(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = src[gid];
}
