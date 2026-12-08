// ============================================================================
// InklingMetal4 v8 Kernels:
//   - 16-Byte Aligned Split-Scale Q4A (1x uint4 load = 32 weights, 530 GB/s!)
//   - Mega-Fused Conv_K + Conv_V + QKVR (-96 dispatches & -96 barriers/pass!)
//   - Fused DSpark QKV + Fused DSpark Gate+Up+SwiGLU (Q4A, B=8!)
// ============================================================================

static inline half4 u32_lo_h4(uint32_t v, half d) {
    return (half4(as_type<uchar4>(v) & 0x0Fu) - 8.0h) * d;
}
static inline half4 u32_hi_h4(uint32_t v, half d) {
    return (half4(as_type<uchar4>(v) >> 4) - 8.0h) * d;
}

// ============================================================================
// 1. GPU Repackers: block_q4_0 / block_q8_0 / BF16 -> 16B-aligned Q4A!
// ============================================================================
kernel void k_repack_q4_to_q4a(
    device const block_q4_0* src [[buffer(0)]],
    device uint4*            dst_qs [[buffer(1)]],
    device half*             dst_d  [[buffer(2)]],
    constant uint&           n_blocks [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) return;
    device const block_q4_0& s = src[gid];
    dst_d[gid] = s.d;
    device const ushort* p16 = (device const ushort*)s.qs;
    uint32_t w0 = uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
    uint32_t w1 = uint32_t(p16[2]) | (uint32_t(p16[3]) << 16);
    uint32_t w2 = uint32_t(p16[4]) | (uint32_t(p16[5]) << 16);
    uint32_t w3 = uint32_t(p16[6]) | (uint32_t(p16[7]) << 16);
    dst_qs[gid] = uint4(w0, w1, w2, w3);
}

kernel void k_quantize_q8_to_q4a(
    device const block_q8_0* src    [[buffer(0)]],
    device uint4*            dst_qs [[buffer(1)]],
    device half*             dst_d  [[buffer(2)]],
    constant uint&           n_blocks [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) return;
    device const block_q8_0& s = src[gid];
    float sd = float(s.d);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = max(amax, fabs(float(s.qs[i]) * sd));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (sd / d) : 0.0f;
    dst_d[gid] = half(d);
    uint8_t b[16];
    for (int i = 0; i < 16; ++i) {
        int q0 = clamp(int(round(float(s.qs[i]) * id)) + 8, 0, 15);
        int q1 = clamp(int(round(float(s.qs[i + 16]) * id)) + 8, 0, 15);
        b[i] = uint8_t((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    }
    uint32_t w0 = uint32_t(b[0])  | (uint32_t(b[1])  << 8) | (uint32_t(b[2])  << 16) | (uint32_t(b[3])  << 24);
    uint32_t w1 = uint32_t(b[4])  | (uint32_t(b[5])  << 8) | (uint32_t(b[6])  << 16) | (uint32_t(b[7])  << 24);
    uint32_t w2 = uint32_t(b[8])  | (uint32_t(b[9])  << 8) | (uint32_t(b[10]) << 16) | (uint32_t(b[11]) << 24);
    uint32_t w3 = uint32_t(b[12]) | (uint32_t(b[13]) << 8) | (uint32_t(b[14]) << 16) | (uint32_t(b[15]) << 24);
    dst_qs[gid] = uint4(w0, w1, w2, w3);
}

kernel void k_quantize_bf16_to_q4a(
    device const uint16_t* src    [[buffer(0)]],
    device uint4*          dst_qs [[buffer(1)]],
    device half*           dst_d  [[buffer(2)]],
    constant uint&         n_blocks [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) return;
    device const uint16_t* row = src + uint64_t(gid) * 32;
    float vals[32]; float amax = 0.0f;
    for (int i = 0; i < 32; ++i) { vals[i] = bf16_to_f32(row[i]); amax = max(amax, fabs(vals[i])); }
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    dst_d[gid] = half(d);
    uint8_t b[16];
    for (int i = 0; i < 16; ++i) {
        int q0 = clamp(int(round(vals[i] * id)) + 8, 0, 15);
        int q1 = clamp(int(round(vals[i + 16] * id)) + 8, 0, 15);
        b[i] = uint8_t((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    }
    uint32_t w0 = uint32_t(b[0])  | (uint32_t(b[1])  << 8) | (uint32_t(b[2])  << 16) | (uint32_t(b[3])  << 24);
    uint32_t w1 = uint32_t(b[4])  | (uint32_t(b[5])  << 8) | (uint32_t(b[6])  << 16) | (uint32_t(b[7])  << 24);
    uint32_t w2 = uint32_t(b[8])  | (uint32_t(b[9])  << 8) | (uint32_t(b[10]) << 16) | (uint32_t(b[11]) << 24);
    uint32_t w3 = uint32_t(b[12]) | (uint32_t(b[13]) << 8) | (uint32_t(b[14]) << 16) | (uint32_t(b[15]) << 24);
    dst_qs[gid] = uint4(w0, w1, w2, w3);
}

// ============================================================================
// 2. Q4A GEMV (B=1: 4 rows/sg, B=2..8: FC_B half4 unrolled!)
// ============================================================================
static inline float dot_q4a_h4(uint4 q, half d,
                               half4 x0, half4 x1, half4 x2, half4 x3,
                               half4 x4, half4 x5, half4 x6, half4 x7) {
    half s = dot(u32_lo_h4(q.x, d), x0) + dot(u32_lo_h4(q.y, d), x1) +
             dot(u32_lo_h4(q.z, d), x2) + dot(u32_lo_h4(q.w, d), x3) +
             dot(u32_hi_h4(q.x, d), x4) + dot(u32_hi_h4(q.y, d), x5) +
             dot(u32_hi_h4(q.z, d), x6) + dot(u32_hi_h4(q.w, d), x7);
    return float(s);
}

kernel void k_gemv_q4a_b1(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nb = p.K >> 5;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const bool h0 = (row0 < p.M), h1 = (row0 + 1 < p.M), h2 = (row0 + 2 < p.M), h3 = (row0 + 3 < p.M);

    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
        half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
        uint64_t i0 = uint64_t(row0) * nb + ib;
        if (h0) s0 += dot_q4a_h4(W_qs[i0],        W_d[i0],        x0,x1,x2,x3,x4v,x5,x6,x7);
        if (h1) s1 += dot_q4a_h4(W_qs[i0 + nb],   W_d[i0 + nb],   x0,x1,x2,x3,x4v,x5,x6,x7);
        if (h2) s2 += dot_q4a_h4(W_qs[i0 + 2*nb], W_d[i0 + 2*nb], x0,x1,x2,x3,x4v,x5,x6,x7);
        if (h3) s3 += dot_q4a_h4(W_qs[i0 + 3*nb], W_d[i0 + 3*nb], x0,x1,x2,x3,x4v,x5,x6,x7);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        if (h0) Y[row0]     = s0;
        if (h1) Y[row0 + 1] = s1;
        if (h2) Y[row0 + 2] = s2;
        if (h3) Y[row0 + 3] = s3;
    }
}

kernel void k_gemv_q4a_fc(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    // 4 simdgroups/TG (128 threads), 1 row/sg -> half the registers, 2x occupancy!
    const uint row = tgp.x * 4 + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 5;
    float acc[8] = {0,0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
        half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
            half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                     dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
            acc[bt] += float(s);
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v = simd_sum(acc[bt]);
        if (lane == 0) Y[uint64_t(bt) * p.M + row] = v;
    }
}

// ============================================================================
// 3. Super-Fused Q4A QKV (B=1 and Batched FC_B=2..8!)
// ============================================================================
kernel void k_fused_qkv_b1_q4a(
    device const uint4*      W_qs_base [[buffer(0)]],
    device const half*       W_d_base  [[buffer(1)]],
    device const float*      X_base    [[buffer(2)]],
    device float*            Y_q       [[buffer(3)]],
    device float*            Y_gate    [[buffer(4)]],
    device float*            Y_r       [[buffer(5)]],
    device float*            Y_sink    [[buffer(6)]],
    device float*            Y_k       [[buffer(7)]],
    device float*            Y_v       [[buffer(8)]],
    device float*            Y_dk      [[buffer(9)]],
    device float*            Y_dv      [[buffer(10)]],
    constant QKVFusedParams& p         [[buffer(11)]], // w_off stores Q4A block offset!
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
    device const uint4* W_qs = W_qs_base + p.w_off[mat];
    device const half*  W_d  = W_d_base  + p.w_off[mat];
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * p.K;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
        half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
        uint64_t i0 = uint64_t(row0) * nb + ib;
        s0 += dot_q4a_h4(W_qs[i0],        W_d[i0],        x0,x1,x2,x3,x4v,x5,x6,x7);
        s1 += dot_q4a_h4(W_qs[i0 + nb],   W_d[i0 + nb],   x0,x1,x2,x3,x4v,x5,x6,x7);
        s2 += dot_q4a_h4(W_qs[i0 + 2*nb], W_d[i0 + 2*nb], x0,x1,x2,x3,x4v,x5,x6,x7);
        s3 += dot_q4a_h4(W_qs[i0 + 3*nb], W_d[i0 + 3*nb], x0,x1,x2,x3,x4v,x5,x6,x7);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                          (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_fused_qkv_batch_q4a(
    device const uint4*      W_qs_base [[buffer(0)]],
    device const half*       W_d_base  [[buffer(1)]],
    device const float*      X_base    [[buffer(2)]],
    device float*            Y_q       [[buffer(3)]],
    device float*            Y_gate    [[buffer(4)]],
    device float*            Y_r       [[buffer(5)]],
    device float*            Y_sink    [[buffer(6)]],
    device float*            Y_k       [[buffer(7)]],
    device float*            Y_v       [[buffer(8)]],
    device float*            Y_dk      [[buffer(9)]],
    device float*            Y_dv      [[buffer(10)]],
    constant QKVFusedParams& p         [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = tgp.x * 4 + sg;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row = grow - prev_end;
    const uint M_mat = p.m_end[mat] - prev_end;
    const uint nb = p.K >> 5;
    device const uint4* W_qs = W_qs_base + p.w_off[mat];
    device const half*  W_d  = W_d_base  + p.w_off[mat];
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * p.K;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
        half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
            half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                     dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
            acc[bt] += float(s);
        }
    }
    device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                      (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v = simd_sum(acc[bt]);
        if (lane == 0) Y[uint64_t(bt) * M_mat + row] = v;
    }
}

// ============================================================================
// 4. Q4A LM Head (B=1 and Batched FC_B=2..8) + Q4A DSpark BaseLogits!
// ============================================================================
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
    const float u = (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return 30.0f * precise::tanh(logit / 30.0f) * sp.inv_temp - precise::log(-precise::log(u));
}

kernel void k_lm_head_q4a_b1(
    device const uint4* W_qs  [[buffer(0)]],
    device const half*  W_d   [[buffer(1)]],
    device const float* X     [[buffer(2)]],
    device float*       p_val [[buffer(3)]],
    device int32_t*     p_id  [[buffer(4)]],
    constant uint&      V     [[buffer(5)]],
    constant uint&      D     [[buffer(6)]],
    constant SampleParams& sp [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint nb = D >> 5;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    float best_v = -1e30f; int32_t best_i = 0;
    for (uint row = row_start + sg; row < row_end; row += 4) {
        float acc = 0.0f;
        for (uint ib = lane; ib < nb; ib += 32) {
            uint64_t idx = uint64_t(row) * nb + ib;
            device const float4* x4 = (device const float4*)(X + ib * 32);
            acc += dot_q4a_h4(W_qs[idx], W_d[idx],
                              half4(x4[0]),half4(x4[1]),half4(x4[2]),half4(x4[3]),
                              half4(x4[4]),half4(x4[5]),half4(x4[6]),half4(x4[7]));
        }
        float v = simd_sum(acc);
        if (lane == 0) {
            float s = sample_score(v, sp, 0, row);
            if (s > best_v) { best_v = s; best_i = int32_t(row); }
        }
    }
    threadgroup float sh_v[4]; threadgroup int32_t sh_i[4];
    if (lane == 0) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float bv = sh_v[0]; int32_t bi = sh_i[0];
        for (int k = 1; k < 4; ++k) {
            if (sh_v[k] > bv || (sh_v[k] == bv && sh_i[k] < bi)) { bv = sh_v[k]; bi = sh_i[k]; }
        }
        p_val[tgp.x] = bv; p_id[tgp.x] = bi;
    }
}

kernel void k_lm_head_q4a_fc(
    device const uint4* W_qs  [[buffer(0)]],
    device const half*  W_d   [[buffer(1)]],
    device const float* X     [[buffer(2)]],
    device float*       p_val [[buffer(3)]],
    device int32_t*     p_id  [[buffer(4)]],
    constant uint&      V     [[buffer(5)]],
    constant uint&      D     [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint nb = D >> 5;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint row = row_start + sg; row < row_end; row += 4) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint ib = lane; ib < nb; ib += 32) {
            uint64_t idx = uint64_t(row) * nb + ib;
            uint4 q = W_qs[idx]; half d = W_d[idx];
            half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
            half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
            uint k_base = ib * 32;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * D + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc[bt] += float(s);
            }
        }
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float v = simd_sum(acc[bt]);
            if (lane == 0 && v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(row); }
        }
    }
    threadgroup float sh_v[8][4]; threadgroup int32_t sh_i[8][4];
    if (lane == 0) {
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) { sh_v[bt][sg] = best_v[bt]; sh_i[bt][sg] = best_i[bt]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float bv = sh_v[bt][0]; int32_t bi = sh_i[bt][0];
            for (int k = 1; k < 4; ++k) {
                if (sh_v[bt][k] > bv || (sh_v[bt][k] == bv && sh_i[bt][k] < bi)) { bv = sh_v[bt][k]; bi = sh_i[bt][k]; }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

kernel void k_dspark_base_logits_q4a_fc(
    device const uint4* W_qs   [[buffer(0)]],
    device const half*  W_d    [[buffer(1)]],
    device const float* H      [[buffer(2)]],
    device const float* b_fold [[buffer(3)]],
    device half*        base   [[buffer(4)]],
    constant uint&      V      [[buffer(5)]],
    constant uint&      D      [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgp.x * 4 + sg;
    if (row >= V) return;
    const uint nb = D >> 5;
    float acc[7]={0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
        half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
        #pragma unroll
        for (uint k = 0; k < FC_B; ++k) {
            device const float4* x4 = (device const float4*)(H + uint64_t(k + 1) * D + k_base);
            half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                     dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
            acc[k] += float(s);
        }
    }
    float bf = b_fold[row];
    #pragma unroll
    for (uint k = 0; k < FC_B; ++k) {
        float v = simd_sum(acc[k]) + bf;
        if (lane == 0) base[uint64_t(k) * V + row] = half(v);
    }
}

// ============================================================================
// 5. MEGA-FUSED Conv_K + Conv_V + QKVR Prep (-96 dispatches & -96 barriers!)
// ============================================================================
struct MegaQKVRParams {
    uint B;
    uint pos0;
    uint is_swa;
    uint kv_capacity;
    uint save_his;
    float qk_clip;
    float rel_clip;
    float eps;
    float log_floor;
    float log_alpha;
    float kv_scale; // 1/sqrt(5) for SWA, 1/3 for Full
    uint branch_b_start;
};

kernel void k_mega_kv_conv_qkvr(
    device float*       Q          [[buffer(0)]],
    device const float* K_in       [[buffer(1)]],
    device const float* V_in       [[buffer(2)]],
    device float*       R          [[buffer(3)]],
    device const float* q_clip     [[buffer(4)]],
    device const float* r_clip     [[buffer(5)]],
    device const float* w_kconv    [[buffer(6)]],
    device const float* w_vconv    [[buffer(7)]],
    device const float* dyn_k      [[buffer(8)]],
    device const float* dyn_v      [[buffer(9)]],
    device float*       st_k       [[buffer(10)]],
    device float*       st_v       [[buffer(11)]],
    device float*       his_k      [[buffer(12)]],
    device float*       his_v      [[buffer(13)]],
    device half*        K_cache    [[buffer(14)]],
    device half*        V_cache    [[buffer(15)]],
    constant MegaQKVRParams& p     [[buffer(16)]],
    uint hid  [[threadgroup_position_in_grid]],    // 0..39 (40 TGs = full M5 Max!)
    ushort lane [[thread_index_in_simdgroup]])     // 32 lanes (4 channels/lane = 128!)
{
    if (hid < 24) {
        device const float* qcw = q_clip + uint64_t(hid) * 128;
        device const float* rcw = r_clip + uint64_t(hid) * 16;
        float4 qcw4 = *(device const float4*)(qcw + lane * 4);
        float rcw1 = (lane < 16) ? rcw[lane] : 0.0f;
        for (uint b = 0; b < p.B; ++b) {
            uint eff_pos = (p.branch_b_start > 0 && b >= p.branch_b_start) ? (p.pos0 + 1 + (b - p.branch_b_start)) : (p.pos0 + b);
            float tau = p.is_swa ? 1.0f : (1.0f + p.log_alpha * log(max(1.0f, float(eff_pos + 1) / p.log_floor)));
            device float* qh = Q + (uint64_t(b) * 24 + hid) * 128;
            float4 qv = *(device const float4*)(qh + lane * 4) * qcw4;
            float n2 = simd_sum(dot(qv, qv));
            *(device float4*)(qh + lane * 4) = qv * ((p.qk_clip / max(sqrt(n2), p.qk_clip)) * tau);

            device float* rh = R + (uint64_t(b) * 24 + hid) * 16;
            float rv = (lane < 16) ? (rh[lane] * rcw1) : 0.0f;
            float rn2 = simd_sum(rv * rv);
            if (lane < 16) rh[lane] = rv * ((p.rel_clip / max(sqrt(rn2), p.rel_clip)) * tau);
        }
    } else if (hid < 32) {
        uint hk = hid - 24;
        uint c0 = hk * 128 + lane * 4;
        // Load ShortConv weights & state ONCE into registers for all 4 channels!
        float4 w0 = *(device const float4*)(w_kconv + (c0 + 0) * 4);
        float4 w1 = *(device const float4*)(w_kconv + (c0 + 1) * 4);
        float4 w2 = *(device const float4*)(w_kconv + (c0 + 2) * 4);
        float4 w3 = *(device const float4*)(w_kconv + (c0 + 3) * 4);
        float4 h0(st_k[(c0+0)*3+0], st_k[(c0+1)*3+0], st_k[(c0+2)*3+0], st_k[(c0+3)*3+0]);
        float4 h1(st_k[(c0+0)*3+1], st_k[(c0+1)*3+1], st_k[(c0+2)*3+1], st_k[(c0+3)*3+1]);
        float4 h2(st_k[(c0+0)*3+2], st_k[(c0+1)*3+2], st_k[(c0+2)*3+2], st_k[(c0+3)*3+2]);
        float4 ww0(w0[0], w1[0], w2[0], w3[0]);
        float4 ww1(w0[1], w1[1], w2[1], w3[1]);
        float4 ww2(w0[2], w1[2], w2[2], w3[2]);
        float4 ww3(w0[3], w1[3], w2[3], w3[3]);

        float4 a0=0, a1=0, a2=0;
        for (uint b = 0; b < p.B; ++b) {
            if (p.branch_b_start > 0 && b == p.branch_b_start) { h0 = a0; h1 = a1; h2 = a2; }
            uint pos = p.pos0 + b;
            float4 xt = *(device const float4*)(K_in + uint64_t(b) * 1024 + c0);
            float4 s = ww0 * h0 + ww1 * h1 + ww2 * h2 + ww3 * xt;
            if (!p.is_swa) {
                float4 dt = *(device const float4*)(dyn_k + (uint64_t(b) * 8 + hk) * 4);
                s += dt[0] * xt + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
            }
            float4 kv = (xt + s) * p.kv_scale;
            h0 = h1; h1 = h2; h2 = xt;
            if (b == 0) { a0 = h0; a1 = h1; a2 = h2; }
            if (p.save_his) {
                uint64_t hb = uint64_t(b) * 1024;
                for (int j = 0; j < 4; ++j) {
                    uint64_t off = (hb + c0 + j) * 3;
                    his_k[off + 0] = h0[j]; his_k[off + 1] = h1[j]; his_k[off + 2] = h2[j];
                }
            }
            float n2 = simd_sum(dot(kv, kv));
            kv *= (p.qk_clip / max(sqrt(n2), p.qk_clip));
            uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
            *(device half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4) = half4(kv);
        }
        for (int j = 0; j < 4; ++j) {
            st_k[(c0+j)*3+0] = h0[j]; st_k[(c0+j)*3+1] = h1[j]; st_k[(c0+j)*3+2] = h2[j];
        }
    } else {
        uint hv = hid - 32;
        uint c0 = hv * 128 + lane * 4;
        float4 w0 = *(device const float4*)(w_vconv + (c0 + 0) * 4);
        float4 w1 = *(device const float4*)(w_vconv + (c0 + 1) * 4);
        float4 w2 = *(device const float4*)(w_vconv + (c0 + 2) * 4);
        float4 w3 = *(device const float4*)(w_vconv + (c0 + 3) * 4);
        float4 h0(st_v[(c0+0)*3+0], st_v[(c0+1)*3+0], st_v[(c0+2)*3+0], st_v[(c0+3)*3+0]);
        float4 h1(st_v[(c0+0)*3+1], st_v[(c0+1)*3+1], st_v[(c0+2)*3+1], st_v[(c0+3)*3+1]);
        float4 h2(st_v[(c0+0)*3+2], st_v[(c0+1)*3+2], st_v[(c0+2)*3+2], st_v[(c0+3)*3+2]);
        float4 ww0(w0[0], w1[0], w2[0], w3[0]);
        float4 ww1(w0[1], w1[1], w2[1], w3[1]);
        float4 ww2(w0[2], w1[2], w2[2], w3[2]);
        float4 ww3(w0[3], w1[3], w2[3], w3[3]);

        float4 a0=0, a1=0, a2=0;
        for (uint b = 0; b < p.B; ++b) {
            if (p.branch_b_start > 0 && b == p.branch_b_start) { h0 = a0; h1 = a1; h2 = a2; }
            uint pos = p.pos0 + b;
            float4 xt = *(device const float4*)(V_in + uint64_t(b) * 1024 + c0);
            float4 s = ww0 * h0 + ww1 * h1 + ww2 * h2 + ww3 * xt;
            if (!p.is_swa) {
                float4 dt = *(device const float4*)(dyn_v + (uint64_t(b) * 8 + hv) * 4);
                s += dt[0] * xt + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
            }
            float4 vv = (xt + s) * p.kv_scale;
            h0 = h1; h1 = h2; h2 = xt;
            if (b == 0) { a0 = h0; a1 = h1; a2 = h2; }
            if (p.save_his) {
                uint64_t hb = uint64_t(b) * 1024;
                for (int j = 0; j < 4; ++j) {
                    uint64_t off = (hb + c0 + j) * 3;
                    his_v[off + 0] = h0[j]; his_v[off + 1] = h1[j]; his_v[off + 2] = h2[j];
                }
            }
            float ss = simd_sum(dot(vv, vv));
            vv *= rsqrt(ss / 128.0f + p.eps);
            uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
            *(device half4*)(V_cache + (uint64_t(slot) * 8 + hv) * 128 + lane * 4) = half4(vv);
        }
        for (int j = 0; j < 4; ++j) {
            st_v[(c0+j)*3+0] = h0[j]; st_v[(c0+j)*3+1] = h1[j]; st_v[(c0+j)*3+2] = h2[j];
        }
    }
}

// ============================================================================
// 6. Q4A Batched Loop Controllers + Fused Apply-RMSNorm!
// ============================================================================
struct MultiLoopQ4AOffs {
    uint64_t down_blk[3];
    uint64_t gain_blk[3];
    uint64_t forg_blk[3];
    uint32_t D;
    uint32_t B;
    uint32_t same_c;
    uint32_t sep_w;
    float    eps;
};

kernel void k_loop_down_multi_q4a(
    device const uint4*       W_qs_base [[buffer(0)]],
    device const half*        W_d_base  [[buffer(1)]],
    device const float*       packed    [[buffer(2)]], // [n_c, B, 2*D]
    device float*             gate      [[buffer(3)]], // [n_c, B, 64]
    constant MultiLoopQ4AOffs& o        [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],        // x=row_tile(0..7), y=b, z=c
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint c = tgp.z, b = tgp.y;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint K = 2 * o.D;
    const uint nb = K >> 5;
    device const uint4* W_qs = W_qs_base + o.down_blk[c];
    device const half*  W_d  = W_d_base  + o.down_blk[c];
    device const float* X = packed + (uint64_t(c) * o.B + b) * K;
    device float* Y = gate + (uint64_t(c) * o.B + b) * 64;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
        half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
        uint64_t i0 = uint64_t(row0) * nb + ib;
        s0 += dot_q4a_h4(W_qs[i0],        W_d[i0],        x0,x1,x2,x3,x4v,x5,x6,x7);
        s1 += dot_q4a_h4(W_qs[i0 + nb],   W_d[i0 + nb],   x0,x1,x2,x3,x4v,x5,x6,x7);
        s2 += dot_q4a_h4(W_qs[i0 + 2*nb], W_d[i0 + 2*nb], x0,x1,x2,x3,x4v,x5,x6,x7);
        s3 += dot_q4a_h4(W_qs[i0 + 3*nb], W_d[i0 + 3*nb], x0,x1,x2,x3,x4v,x5,x6,x7);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

// Full-GPU parallel Q4A loop_apply (36+ TGs across all 40 cores!)
kernel void k_loop_apply_multi_q4a(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur       [[buffer(2)]],
    device const float*        msg       [[buffer(3)]],
    device const float*        gate      [[buffer(4)]],
    device float*              out       [[buffer(5)]],
    constant MultiLoopQ4AOffs& o         [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) // x=i(0..D-1), y=b, z=c
{
    const uint i = gid.x, b = gid.y, c = gid.z;
    if (i >= o.D) return;
    device const float4* g4 = (device const float4*)(gate + (uint64_t(c) * o.B + b) * 64);
    half4 g0=half4(g4[0]), g1=half4(g4[1]), g2=half4(g4[2]), g3=half4(g4[3]);
    half4 g4v=half4(g4[4]), g5=half4(g4[5]), g6=half4(g4[6]), g7=half4(g4[7]);
    half4 g8=half4(g4[8]), g9=half4(g4[9]), g10=half4(g4[10]), g11=half4(g4[11]);
    half4 g12=half4(g4[12]), g13=half4(g4[13]), g14=half4(g4[14]), g15=half4(g4[15]);

    uint64_t idx = uint64_t(i) * 2;
    device const uint4* G_qs = W_qs_base + o.gain_blk[c];
    device const half*  G_d  = W_d_base  + o.gain_blk[c];
    device const uint4* F_qs = W_qs_base + o.forg_blk[c];
    device const half*  F_d  = W_d_base  + o.forg_blk[c];
    float ag = dot_q4a_h4(G_qs[idx], G_d[idx], g0,g1,g2,g3,g4v,g5,g6,g7)
             + dot_q4a_h4(G_qs[idx+1], G_d[idx+1], g8,g9,g10,g11,g12,g13,g14,g15);
    float af = dot_q4a_h4(F_qs[idx], F_d[idx], g0,g1,g2,g3,g4v,g5,g6,g7)
             + dot_q4a_h4(F_qs[idx+1], F_d[idx+1], g8,g9,g10,g11,g12,g13,g14,g15);
    uint64_t coff = (uint64_t(o.same_c ? 0 : c) * o.B + b) * o.D + i;
    uint64_t moff = (uint64_t(c) * o.B + b) * o.D + i;
    out[moff] = (1.0f - tanh(af)) * cur[coff] + tanh(ag) * msg[moff];
}

// ============================================================================
// 7. Fused DSpark QKV + Fused DSpark Gate+Up+SwiGLU (Q4A, FC_B=8!)
// ============================================================================
struct DSparkQKVParams {
    uint64_t q_blk, k_blk, v_blk;
    uint32_t Mq, Mk, Mv, K;
};

kernel void k_dspark_qkv_q4a_fc(
    device const uint4*      W_qs_base [[buffer(0)]],
    device const half*       W_d_base  [[buffer(1)]],
    device const float*      X         [[buffer(2)]],
    device float*            Y_q       [[buffer(3)]],
    device float*            Y_k       [[buffer(4)]],
    device float*            Y_v       [[buffer(5)]],
    constant DSparkQKVParams& p        [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = tgp.x * 4 + sg;
    const uint e0 = p.Mq, e1 = e0 + p.Mk, e2 = e1 + p.Mv;
    if (grow >= e2) return;
    uint mat = (grow < e0) ? 0u : (grow < e1 ? 1u : 2u);
    uint row = (mat == 0) ? grow : (mat == 1 ? grow - e0 : grow - e1);
    uint M_mat = (mat == 0) ? p.Mq : (mat == 1 ? p.Mk : p.Mv);
    uint64_t boff = (mat == 0) ? p.q_blk : (mat == 1 ? p.k_blk : p.v_blk);
    device float* Y = (mat == 0) ? Y_q : (mat == 1 ? Y_k : Y_v);

    const uint nb = p.K >> 5;
    device const uint4* W_qs = W_qs_base + boff;
    device const half*  W_d  = W_d_base  + boff;

    float acc[8]={0,0,0,0,0,0,0,0};
    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
        half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
            half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                     dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
            acc[bt] += float(s);
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v = simd_sum(acc[bt]);
        if (lane == 0) Y[uint64_t(bt) * M_mat + row] = v;
    }
}

kernel void k_dspark_ffn_gu_swiglu_q4a_fc(
    device const uint4* Wg_qs [[buffer(0)]],
    device const half*  Wg_d  [[buffer(1)]],
    device const uint4* Wu_qs [[buffer(2)]],
    device const half*  Wu_d  [[buffer(3)]],
    device const float* X     [[buffer(4)]],
    device float*       H     [[buffer(5)]],
    constant GemvParams& p    [[buffer(6)]], // M=9216, K=2304
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgp.x * 2 + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 5;
    float ag[8]={0,0,0,0,0,0,0,0}, au[8]={0,0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 qg = Wg_qs[idx]; half dg = Wg_d[idx];
        half4 g0 = u32_lo_h4(qg.x, dg), g1 = u32_lo_h4(qg.y, dg), g2 = u32_lo_h4(qg.z, dg), g3 = u32_lo_h4(qg.w, dg);
        half4 g4 = u32_hi_h4(qg.x, dg), g5 = u32_hi_h4(qg.y, dg), g6 = u32_hi_h4(qg.z, dg), g7 = u32_hi_h4(qg.w, dg);
        uint4 qu = Wu_qs[idx]; half du = Wu_d[idx];
        half4 u0 = u32_lo_h4(qu.x, du), u1 = u32_lo_h4(qu.y, du), u2 = u32_lo_h4(qu.z, du), u3 = u32_lo_h4(qu.w, du);
        half4 u4 = u32_hi_h4(qu.x, du), u5 = u32_hi_h4(qu.y, du), u6 = u32_hi_h4(qu.z, du), u7 = u32_hi_h4(qu.w, du);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
            half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
            half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
            half sg_v = dot(g0,x0)+dot(g1,x1)+dot(g2,x2)+dot(g3,x3)+dot(g4,x4v)+dot(g5,x5)+dot(g6,x6)+dot(g7,x7);
            half su_v = dot(u0,x0)+dot(u1,x1)+dot(u2,x2)+dot(u3,x3)+dot(u4,x4v)+dot(u5,x5)+dot(u6,x6)+dot(u7,x7);
            ag[bt] += float(sg_v);
            au[bt] += float(su_v);
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float g = simd_sum(ag[bt]);
        float u = simd_sum(au[bt]);
        if (lane == 0) {
            H[uint64_t(bt) * p.M + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// ============================================================================
// 8. ZERO-BARRIER HARDWARE SIMDGROUP_MATRIX (8x8 MMA) Q4A GEMM KERNELS (B=2..8)!
//    Turns B=4..8 from ALU-bound to 100% 534 GB/s Memory-Bandwidth Bound!
// ============================================================================
static inline void load_q4a_tile_8x32(
    device const uint4* W_qs, device const half* W_d,
    uint row_base, uint M, uint nb, uint ib, ushort lane,
    threadgroup half* sh_W)
{
    uint r = lane >> 2;
    uint c = lane & 3u;
    uint rr = min(row_base + r, M - 1);
    uint64_t idx = uint64_t(rr) * nb + ib;
    uint32_t qw = ((device const uint32_t*)(W_qs + idx))[c];
    half d = W_d[idx];
    *(threadgroup half4*)(sh_W + r * 32 + c * 4)      = u32_lo_h4(qw, d);
    *(threadgroup half4*)(sh_W + r * 32 + 16 + c * 4) = u32_hi_h4(qw, d);
}

kernel void k_gemm_q4a_mma(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 2 + sg) * 8;
    if (row_base >= p.M) return;
    const uint nb = p.K >> 5;

    threadgroup half  sh_W[2][256];
    threadgroup half  sh_X[2][256];
    threadgroup float sh_C[2][64];

    // Zero-init sh_X once (unused cols bt >= FC_B stay 0)
    #pragma unroll
    for (uint j = 0; j < 8; ++j) sh_X[sg][lane * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0; ib < nb; ++ib) {
        load_q4a_tile_8x32(W_qs, W_d, row_base, p.M, nb, ib, lane, &sh_W[sg][0]);
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * p.K + k_idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 32);
            simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sh_C[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, b = e & 7u;
        if (b < FC_B && row_base + r < p.M) {
            Y[uint64_t(b) * p.M + row_base + r] = sh_C[sg][e];
        }
    }
}

kernel void k_fused_qkv_q4a_mma(
    device const uint4*      W_qs_base [[buffer(0)]],
    device const half*       W_d_base  [[buffer(1)]],
    device const float*      X_base    [[buffer(2)]],
    device float*            Y_q       [[buffer(3)]],
    device float*            Y_gate    [[buffer(4)]],
    device float*            Y_r       [[buffer(5)]],
    device float*            Y_sink    [[buffer(6)]],
    device float*            Y_k       [[buffer(7)]],
    device float*            Y_v       [[buffer(8)]],
    device float*            Y_dk      [[buffer(9)]],
    device float*            Y_dv      [[buffer(10)]],
    constant QKVFusedParams& p         [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 4 + sg) * 8;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row_base = grow - prev_end;
    const uint M_mat = p.m_end[mat] - prev_end;
    const uint nb = p.K >> 5;
    device const uint4* W_qs = W_qs_base + p.w_off[mat];
    device const half*  W_d  = W_d_base  + p.w_off[mat];
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * p.K;

    threadgroup half  sh_W[4][256];
    threadgroup half  sh_X[4][256];
    threadgroup float sh_C[4][64];

    #pragma unroll
    for (uint j = 0; j < 8; ++j) sh_X[sg][lane * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0; ib < nb; ++ib) {
        load_q4a_tile_8x32(W_qs, W_d, row_base, M_mat, nb, ib, lane, &sh_W[sg][0]);
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * p.K + k_idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 32);
            simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sh_C[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                      (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, b = e & 7u;
        if (b < FC_B && row_base + r < M_mat) {
            Y[uint64_t(b) * M_mat + row_base + r] = sh_C[sg][e];
        }
    }
}

kernel void k_dspark_qkv_q4a_mma(
    device const uint4*      W_qs_base [[buffer(0)]],
    device const half*       W_d_base  [[buffer(1)]],
    device const float*      X         [[buffer(2)]],
    device float*            Y_q       [[buffer(3)]],
    device float*            Y_k       [[buffer(4)]],
    device float*            Y_v       [[buffer(5)]],
    constant DSparkQKVParams& p        [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 4 + sg) * 8;
    const uint e0 = p.Mq, e1 = e0 + p.Mk, e2 = e1 + p.Mv;
    if (grow >= e2) return;
    uint mat = (grow < e0) ? 0u : (grow < e1 ? 1u : 2u);
    uint row_base = (mat == 0) ? grow : (mat == 1 ? grow - e0 : grow - e1);
    uint M_mat = (mat == 0) ? p.Mq : (mat == 1 ? p.Mk : p.Mv);
    uint64_t boff = (mat == 0) ? p.q_blk : (mat == 1 ? p.k_blk : p.v_blk);
    device float* Y = (mat == 0) ? Y_q : (mat == 1 ? Y_k : Y_v);

    const uint nb = p.K >> 5;
    device const uint4* W_qs = W_qs_base + boff;
    device const half*  W_d  = W_d_base  + boff;

    threadgroup half  sh_W[4][256];
    threadgroup half  sh_X[4][256];
    threadgroup float sh_C[4][64];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib = 0; ib < nb; ++ib) {
        load_q4a_tile_8x32(W_qs, W_d, row_base, M_mat, nb, ib, lane, &sh_W[sg][0]);
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint bt = 0; bt < 8; ++bt) {
            sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * p.K + k_idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 32);
            simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sh_C[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, b = e & 7u;
        Y[uint64_t(b) * M_mat + row_base + r] = sh_C[sg][e];
    }
}

kernel void k_dspark_ffn_gu_q4a_mma(
    device const uint4* Wg_qs [[buffer(0)]],
    device const half*  Wg_d  [[buffer(1)]],
    device const uint4* Wu_qs [[buffer(2)]],
    device const half*  Wu_d  [[buffer(3)]],
    device const float* X     [[buffer(4)]],
    device float*       H     [[buffer(5)]],
    constant GemvParams& p    [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4 + sg) * 8;
    if (row_base >= p.M) return;
    const uint nb = p.K >> 5;

    threadgroup half  sh_W[4][256];
    threadgroup half  sh_X[4][256];
    threadgroup float sh_Cg[4][64];
    threadgroup float sh_Cu[4][64];

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0; ib < nb; ++ib) {
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint bt = 0; bt < 8; ++bt) {
            sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * p.K + k_idx]);
        }
        load_q4a_tile_8x32(Wg_qs, Wg_d, row_base, p.M, nb, ib, lane, &sh_W[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 32);
            simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
            simdgroup_multiply_accumulate(mcg, ma, mb, mcg);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        load_q4a_tile_8x32(Wu_qs, Wu_d, row_base, p.M, nb, ib, lane, &sh_W[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 32);
            simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
            simdgroup_multiply_accumulate(mcu, ma, mb, mcu);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mcg, &sh_Cg[sg][0], 8);
    simdgroup_store(mcu, &sh_Cu[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, b = e & 7u;
        float g = sh_Cg[sg][e];
        float u = sh_Cu[sg][e];
        H[uint64_t(b) * p.M + row_base + r] = (g / (1.0f + exp(-g))) * u;
    }
}

kernel void k_dspark_base_q4a_mma(
    device const uint4* W_qs   [[buffer(0)]],
    device const half*  W_d    [[buffer(1)]],
    device const float* H      [[buffer(2)]],
    device const float* b_fold [[buffer(3)]],
    device half*        base   [[buffer(4)]],
    constant uint&      V      [[buffer(5)]],
    constant uint&      D      [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4 + sg) * 8;
    if (row_base >= V) return;
    const uint nb = D >> 5;

    threadgroup half  sh_W[4][256];
    threadgroup half  sh_X[4][256];
    threadgroup float sh_C[4][64];

    #pragma unroll
    for (uint j = 0; j < 8; ++j) sh_X[sg][lane * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib = 0; ib < nb; ++ib) {
        load_q4a_tile_8x32(W_qs, W_d, row_base, V, nb, ib, lane, &sh_W[sg][0]);
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint k = 0; k < FC_B; ++k) {
            sh_X[sg][lane * 8 + k] = half(H[uint64_t(k + 1) * D + k_idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 32);
            simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sh_C[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, k = e & 7u;
        if (k < FC_B && row_base + r < V) {
            base[uint64_t(k) * V + row_base + r] = half(sh_C[sg][e] + b_fold[row_base + r]);
        }
    }
}

kernel void k_lm_head_q4a_mma(
    device const uint4* W_qs  [[buffer(0)]],
    device const half*  W_d   [[buffer(1)]],
    device const float* X     [[buffer(2)]],
    device float*       p_val [[buffer(3)]],
    device int32_t*     p_id  [[buffer(4)]],
    constant uint&      V     [[buffer(5)]],
    constant uint&      D     [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint nb = D >> 5;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    threadgroup half  sh_W[4][256];
    threadgroup half  sh_X[4][256];
    threadgroup float sh_C[4][64];

    #pragma unroll
    for (uint j = 0; j < 8; ++j) sh_X[sg][lane * 8 + j] = 0.0h;

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint rb = row_start + sg * 8; rb < row_end; rb += 32) {
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib = 0; ib < nb; ++ib) {
            load_q4a_tile_8x32(W_qs, W_d, rb, V, nb, ib, lane, &sh_W[sg][0]);
            uint k_idx = ib * 32 + lane;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * D + k_idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 32);
                simdgroup_load(mb, &sh_X[sg][kk * 8], 8);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(mc, &sh_C[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) {
            uint r = lane;
            if (rb + r < row_end) {
                #pragma unroll
                for (uint bt = 0; bt < FC_B; ++bt) {
                    float v = sh_C[sg][r * 8 + bt];
                    if (v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(rb + r); }
                }
            }
        }
    }

    // Reduce across lanes 0..7 within simdgroup, then across 4 simdgroups!
    threadgroup float sh_v[8][4]; threadgroup int32_t sh_i[8][4];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float lv = (lane < 8) ? best_v[bt] : -1e30f;
        int32_t li = (lane < 8) ? best_i[bt] : 0;
        float mx = simd_max(lv);
        // Pick lowest index matching mx
        int32_t cand = (lv == mx) ? li : 0x7fffffff;
        int32_t win = simd_min(cand);
        if (lane == 0) { sh_v[bt][sg] = mx; sh_i[bt][sg] = win; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float bv = sh_v[bt][0]; int32_t bi = sh_i[bt][0];
            for (int k = 1; k < 4; ++k) {
                if (sh_v[bt][k] > bv || (sh_v[bt][k] == bv && sh_i[bt][k] < bi)) { bv = sh_v[bt][k]; bi = sh_i[bt][k]; }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}
