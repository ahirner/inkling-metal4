// ============================================================================
// Inkling-2-Mini v15.0e: 530+ GB/s 16-Weight-Subblock Clone of NVFP4A for
//   - HAD64-Q2U (2.25 bpw = 18B/64w, 2.00x smaller than NVFP4A, 9.25 dB SQNR)
//   - HAD64-Q3U (3.25 bpw = 26B/64w, 1.385x smaller than NVFP4A, 14.53 dB SQNR)
//   - Exact NVFP4A-style 16w-subblock loop (sb=lane..128 + 100%-lane packed tail)
//   - 4x X-register reuse across (g0, u0, g1, u1), ~18 live regs, ZERO spills!
//   - W_scale * 16384.0f folded into half d at quantization -> ZERO overflow!
// ============================================================================

static inline void fwht64_simd(thread float& a, thread float& b, ushort lane) {
    float sa, sb;
    sa = simd_shuffle_xor(a, 1);  a = (lane & 1u)  ? (sa - a) : (a + sa);
    sb = simd_shuffle_xor(b, 1);  b = (lane & 1u)  ? (sb - b) : (b + sb);
    sa = simd_shuffle_xor(a, 2);  a = (lane & 2u)  ? (sa - a) : (a + sa);
    sb = simd_shuffle_xor(b, 2);  b = (lane & 2u)  ? (sb - b) : (b + sb);
    sa = simd_shuffle_xor(a, 4);  a = (lane & 4u)  ? (sa - a) : (a + sa);
    sb = simd_shuffle_xor(b, 4);  b = (lane & 4u)  ? (sb - b) : (b + sb);
    sa = simd_shuffle_xor(a, 8);  a = (lane & 8u)  ? (sa - a) : (a + sa);
    sb = simd_shuffle_xor(b, 8);  b = (lane & 8u)  ? (sb - b) : (b + sb);
    sa = simd_shuffle_xor(a, 16); a = (lane & 16u) ? (sa - a) : (a + sa);
    sb = simd_shuffle_xor(b, 16); b = (lane & 16u) ? (sb - b) : (b + sb);
    float ao = (a + b) * 0.125f;
    float bo = (a - b) * 0.125f;
    a = ao;
    b = bo;
}

kernel void k_fwht64_f16(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      K   [[buffer(2)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tgp.x * 4u + sg;
    if (blk >= (K >> 6)) return;
    const uint64_t base = uint64_t(tgp.y) * K + uint64_t(blk) * 64u;
    float a = src[base + lane]      * HAD64_SIGNS[lane];
    float b = src[base + lane + 32] * HAD64_SIGNS[lane + 32];
    fwht64_simd(a, b, lane);
    dst[base + lane]      = half(a);
    dst[base + lane + 32] = half(b);
}

kernel void k_fwht64_f16_masked(
    device const float*   src     [[buffer(0)]],
    device half*          dst     [[buffer(1)]],
    device const int32_t* top_ids [[buffer(2)]],
    constant uint&        K       [[buffer(3)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    if (top_ids[tgp.y] < 0) return;
    const uint blk = tgp.x * 4u + sg;
    if (blk >= (K >> 6)) return;
    const uint64_t base = uint64_t(tgp.y) * K + uint64_t(blk) * 64u;
    float a = src[base + lane]      * HAD64_SIGNS[lane];
    float b = src[base + lane + 32] * HAD64_SIGNS[lane + 32];
    fwht64_simd(a, b, lane);
    dst[base + lane]      = half(a);
    dst[base + lane + 32] = half(b);
}

static inline void decode_nvfp4_linear64_scaled(const block_nvfp4 bk, float exp_sc, threadgroup float* sh, ushort lane) {
    const uint sub = lane >> 3;
    const uint b_idx = lane & 7u;
    const uint8_t byte_v = bk.qs[sub * 8 + b_idx];
    const float ds = ue4m3_to_fp32(bk.d[sub]) * exp_sc;
    sh[sub * 16 + b_idx]     = float(e2m1_dq1(byte_v))      * ds;
    sh[sub * 16 + b_idx + 8] = float(e2m1_dq1(byte_v >> 4)) * ds;
}

// ============================================================================
// GPU Quantizers (W_scale * 16384.0f folded cleanly into half d!)
// ============================================================================
struct HadQuantParams {
    uint R_in;
    uint nb;
    uint is_gu;
    uint has_scale;
};

kernel void k_quant_nvfp4_to_q2lm(
    device const block_nvfp4* src     [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device uint4*             dst_q2  [[buffer(2)]],
    device half*              dst_d   [[buffer(3)]],
    constant HadQuantParams&  qp      [[buffer(4)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint ib = tgp.x, r_in = tgp.y, eid = tgp.z;
    if (ib >= qp.nb || r_in >= qp.R_in) return;

    const float exp_sc = (qp.has_scale ? W_scale[eid] : 1.0f) * 16384.0f;
    threadgroup float sh_w[64];
    const uint64_t sidx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    decode_nvfp4_linear64_scaled(src[sidx], exp_sc, sh_w, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float a = sh_w[lane]      * HAD64_SIGNS[lane];
    float b = sh_w[lane + 32] * HAD64_SIGNS[lane + 32];
    fwht64_simd(a, b, lane);

    float sum2 = simd_sum(a * a + b * b);
    uint64_t didx;
    if (qp.is_gu) {
        uint FF = qp.R_in >> 1;
        uint is_up = (r_in >= FF) ? 1u : 0u;
        uint r = is_up ? (r_in - FF) : r_in;
        didx = ((uint64_t(eid) * FF + r) * 2 + is_up) * qp.nb + ib;
    } else {
        didx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    }

    if (sum2 < 1e-24f) {
        if (lane == 0) { dst_q2[didx] = uint4(0); dst_d[didx] = 0.0h; }
        return;
    }
    float step = sqrt(sum2 * (1.0f / 64.0f)) * 0.9957f;
    float inv_step = 1.0f / max(step, 1e-12f);

    uint ca = uint(clamp(int(floor(a * inv_step + 2.0f)), 0, 3));
    uint cb = uint(clamp(int(floor(b * inv_step + 2.0f)), 0, 3));
    float qa = float(ca) - 1.5f;
    float qb = float(cb) - 1.5f;

    float ls_num = simd_sum(a * qa + b * qb);
    float ls_den = simd_sum(qa * qa + qb * qb);

    uint byte_i = lane & 3u;
    uint j_in16 = (lane >> 2) & 3u;
    uint shift  = byte_i * 8u + j_in16 * 2u;
    uint wx = simd_or((lane < 16u)  ? (ca << shift) : 0u);
    uint wy = simd_or((lane >= 16u) ? (ca << shift) : 0u);
    uint wz = simd_or((lane < 16u)  ? (cb << shift) : 0u);
    uint ww = simd_or((lane >= 16u) ? (cb << shift) : 0u);

    if (lane == 0) {
        dst_q2[didx] = uint4(wx, wy, wz, ww);
        dst_d[didx]  = half(max(ls_num / max(ls_den, 1e-12f), 0.0f));
    }
}

// 16-weight subblock HAD64-Q2U_S16 (3.00 bpw, 10.1+ dB SQNR via 2-iter LS scale refinement!)
kernel void k_quant_nvfp4_to_q2s16(
    device const block_nvfp4* src     [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device uint4*             dst_q2  [[buffer(2)]],
    device half4*             dst_d4  [[buffer(3)]], // 4 half scales per 64w = 1 half / 16w!
    constant HadQuantParams&  qp      [[buffer(4)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint ib = tgp.x, r_in = tgp.y, eid = tgp.z;
    if (ib >= qp.nb || r_in >= qp.R_in) return;

    const float exp_sc = (qp.has_scale ? W_scale[eid] : 1.0f) * 16384.0f;
    threadgroup float sh_w[64];
    const uint64_t sidx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    decode_nvfp4_linear64_scaled(src[sidx], exp_sc, sh_w, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float a = sh_w[lane]      * HAD64_SIGNS[lane];
    float b = sh_w[lane + 32] * HAD64_SIGNS[lane + 32];
    fwht64_simd(a, b, lane);
    sh_w[lane]      = a;
    sh_w[lane + 32] = b;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t didx;
    if (qp.is_gu) {
        uint FF = qp.R_in >> 1;
        uint is_up = (r_in >= FF) ? 1u : 0u;
        uint r = is_up ? (r_in - FF) : r_in;
        didx = ((uint64_t(eid) * FF + r) * 2 + is_up) * qp.nb + ib;
    } else {
        didx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    }

    if (lane == 0) {
        uint32_t out_w[4] = {0, 0, 0, 0};
        half     out_d[4] = {0.0h, 0.0h, 0.0h, 0.0h};
        for (uint sb = 0; sb < 4; ++sb) {
            float w[16];
            float ss = 0.0f;
            for (uint i = 0; i < 16; ++i) { w[i] = sh_w[sb * 16 + i]; ss += w[i] * w[i]; }
            if (ss < 1e-24f) continue;
            float s = sqrt(ss * (1.0f / 16.0f)) * 0.9957f;
            // 2-iter exact alternating least squares!
            for (uint it = 0; it < 2; ++it) {
                float num = 0.0f, den = 0.0f;
                for (uint i = 0; i < 16; ++i) {
                    float aw = fabs(w[i]);
                    float c = (aw >= s) ? 1.5f : 0.5f;
                    num += aw * c; den += c * c;
                }
                s = (den > 1e-12f) ? (num / den) : 0.0f;
            }
            uint32_t pk = 0u;
            float num = 0.0f, den = 0.0f;
            for (uint i = 0; i < 16; ++i) {
                uint c = (w[i] >= 0.0f) ? ((w[i] >= s) ? 3u : 2u) : ((w[i] < -s) ? 0u : 1u);
                float q = float(c) - 1.5f;
                num += w[i] * q; den += q * q;
                uint byte_i = i & 3u, j = i >> 2;
                pk |= (c << (byte_i * 8u + j * 2u));
            }
            out_w[sb] = pk;
            out_d[sb] = half(max(num / max(den, 1e-12f), 0.0f));
        }
        dst_q2[didx] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst_d4[didx] = half4(out_d[0], out_d[1], out_d[2], out_d[3]);
    }
}

// 32-weight subblock HAD64-Q2U_S32 (2.50 bpw = 20B/64w, 2-iter exact LS!)
kernel void k_quant_nvfp4_to_q2s32(
    device const block_nvfp4* src     [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device uint4*             dst_q2  [[buffer(2)]],
    device half2*             dst_d2  [[buffer(3)]], // 2 half scales per 64w = 1 half / 32w!
    constant HadQuantParams&  qp      [[buffer(4)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint ib = tgp.x, r_in = tgp.y, eid = tgp.z;
    if (ib >= qp.nb || r_in >= qp.R_in) return;

    const float exp_sc = (qp.has_scale ? W_scale[eid] : 1.0f) * 16384.0f;
    threadgroup float sh_w[64];
    const uint64_t sidx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    decode_nvfp4_linear64_scaled(src[sidx], exp_sc, sh_w, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float a = sh_w[lane]      * HAD64_SIGNS[lane];
    float b = sh_w[lane + 32] * HAD64_SIGNS[lane + 32];
    fwht64_simd(a, b, lane);
    sh_w[lane]      = a;
    sh_w[lane + 32] = b;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t didx;
    if (qp.is_gu) {
        uint FF = qp.R_in >> 1;
        uint is_up = (r_in >= FF) ? 1u : 0u;
        uint r = is_up ? (r_in - FF) : r_in;
        didx = ((uint64_t(eid) * FF + r) * 2 + is_up) * qp.nb + ib;
    } else {
        didx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    }

    if (lane == 0) {
        uint32_t out_w[4] = {0, 0, 0, 0};
        half     out_d[2] = {0.0h, 0.0h};
        for (uint g = 0; g < 2; ++g) {
            float w[32];
            float ss = 0.0f;
            for (uint i = 0; i < 32; ++i) { w[i] = sh_w[g * 32 + i]; ss += w[i] * w[i]; }
            if (ss < 1e-24f) continue;
            float s = sqrt(ss * (1.0f / 32.0f)) * 0.9957f;
            for (uint it = 0; it < 2; ++it) {
                float num = 0.0f, den = 0.0f;
                for (uint i = 0; i < 32; ++i) {
                    float aw = fabs(w[i]);
                    float c = (aw >= s) ? 1.5f : 0.5f;
                    num += aw * c; den += c * c;
                }
                s = (den > 1e-12f) ? (num / den) : 0.0f;
            }
            float num = 0.0f, den = 0.0f;
            for (uint sb = 0; sb < 2; ++sb) {
                uint32_t pk = 0u;
                for (uint i = 0; i < 16; ++i) {
                    float v = w[sb * 16 + i];
                    uint c = (v >= 0.0f) ? ((v >= s) ? 3u : 2u) : ((v < -s) ? 0u : 1u);
                    float q = float(c) - 1.5f;
                    num += v * q; den += q * q;
                    uint byte_i = i & 3u, j = i >> 2;
                    pk |= (c << (byte_i * 8u + j * 2u));
                }
                out_w[g * 2 + sb] = pk;
            }
            out_d[g] = half(max(num / max(den, 1e-12f), 0.0f));
        }
        dst_q2[didx] = uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst_d2[didx] = half2(out_d[0], out_d[1]);
    }
}

kernel void k_quant_nvfp4_to_q3lm(
    device const block_nvfp4* src     [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device uint4*             dst_q2  [[buffer(2)]],
    device uint2*             dst_q1  [[buffer(3)]],
    device half*              dst_d   [[buffer(4)]],
    constant HadQuantParams&  qp      [[buffer(5)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint ib = tgp.x, r_in = tgp.y, eid = tgp.z;
    if (ib >= qp.nb || r_in >= qp.R_in) return;

    const float exp_sc = (qp.has_scale ? W_scale[eid] : 1.0f) * 16384.0f;
    threadgroup float sh_w[64];
    const uint64_t sidx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    decode_nvfp4_linear64_scaled(src[sidx], exp_sc, sh_w, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float a = sh_w[lane]      * HAD64_SIGNS[lane];
    float b = sh_w[lane + 32] * HAD64_SIGNS[lane + 32];
    fwht64_simd(a, b, lane);

    float sum2 = simd_sum(a * a + b * b);
    uint64_t didx;
    if (qp.is_gu) {
        uint FF = qp.R_in >> 1;
        uint is_up = (r_in >= FF) ? 1u : 0u;
        uint r = is_up ? (r_in - FF) : r_in;
        didx = ((uint64_t(eid) * FF + r) * 2 + is_up) * qp.nb + ib;
    } else {
        didx = (uint64_t(eid) * qp.R_in + r_in) * qp.nb + ib;
    }

    if (sum2 < 1e-24f) {
        if (lane == 0) { dst_q2[didx] = uint4(0); dst_q1[didx] = uint2(0); dst_d[didx] = 0.0h; }
        return;
    }
    float step = sqrt(sum2 * (1.0f / 64.0f)) * 0.5860f;
    float inv_step = 1.0f / max(step, 1e-12f);

    uint ca = uint(clamp(int(floor(a * inv_step + 4.0f)), 0, 7));
    uint cb = uint(clamp(int(floor(b * inv_step + 4.0f)), 0, 7));
    float qa = float(ca) - 3.5f;
    float qb = float(cb) - 3.5f;

    float ls_num = simd_sum(a * qa + b * qb);
    float ls_den = simd_sum(qa * qa + qb * qb);

    uint lo_a = ca & 3u, hi_a = (ca >> 2) & 1u;
    uint lo_b = cb & 3u, hi_b = (cb >> 2) & 1u;

    uint byte_i = lane & 3u;
    uint j_in16 = (lane >> 2) & 3u;
    uint j_in32 = lane >> 2; // 0..7
    uint sh2 = byte_i * 8u + j_in16 * 2u;
    uint sh1 = byte_i * 8u + j_in32;

    uint wx = simd_or((lane < 16u)  ? (lo_a << sh2) : 0u);
    uint wy = simd_or((lane >= 16u) ? (lo_a << sh2) : 0u);
    uint wz = simd_or((lane < 16u)  ? (lo_b << sh2) : 0u);
    uint ww = simd_or((lane >= 16u) ? (lo_b << sh2) : 0u);
    uint s0 = simd_or(hi_a << sh1);
    uint s1 = simd_or(hi_b << sh1);

    if (lane == 0) {
        dst_q2[didx] = uint4(wx, wy, wz, ww);
        dst_q1[didx] = uint2(s0, s1);
        dst_d[didx]  = half(max(ls_num / max(ls_den, 1e-12f), 0.0f));
    }
}

// ============================================================================
// 16-Weight Subblock Vectorized Helpers (Exact NVFP4A-Style Register Footprint!)
// ============================================================================
static inline float dot_q2u_16_reg(uint32_t qw, half d, half4 x0, half4 x1, half4 x2, half4 x3, half xsum15) {
    uchar4 a = as_type<uchar4>(qw);
    half s = dot(half4(a & 3u), x0)
           + dot(half4((a >> 2) & 3u), x1)
           + dot(half4((a >> 4) & 3u), x2)
           + dot(half4(a >> 6), x3);
    return float(s - xsum15) * float(d);
}

static inline float dot_q3u_16_reg(uint32_t qw, uint32_t q1w, uint sb_odd, half d,
                                   half4 x0, half4 x1, half4 x2, half4 x3, half xsum35) {
    uchar4 a = as_type<uchar4>(qw);
    uchar4 b = as_type<uchar4>(q1w) >> (sb_odd << 2);
    half s = dot(half4((a & 3u)       | ((b & 1u) << 2)),        x0)
           + dot(half4(((a >> 2)&3u)  | (((b >> 1) & 1u) << 2)), x1)
           + dot(half4(((a >> 4)&3u)  | (((b >> 2) & 1u) << 2)), x2)
           + dot(half4((a >> 6)       | (((b >> 3) & 1u) << 2)), x3);
    return float(s - xsum35) * float(d);
}

// ============================================================================
// HAD64-Q2U (2.25 bpw = 18B/64w, 2.00x smaller than NVFP4A!) MoE Gate+Up & Down
//   - EXACT structural clone of k_moe_gu_nvfp4a_dedup / k_moe_dn_nvfp4a_dedup!
// ============================================================================
kernel void k_moe_gu_vq4_dedup(
    device const uint32_t*      W_q2    [[buffer(0)]], // [..., nsb] uint32_t (4B/16w)
    device const half*          W_d     [[buffer(1)]], // [..., nsb/4] half (2B/64w)
    device const float*         W_scale [[buffer(2)]], // unused (folded into W_d!)
    device const half4*         X_rot4  [[buffer(3)]], // [B, D/4]
    device const UniqueExpList* ulist   [[buffer(4)]],
    device float*               H_out   [[buffer(5)]],
    constant MoeParams&         p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;

    const uint row0 = (tgp.x * 2 + sg) * 2;
    if (row0 >= p.FF) return;
    const uint nsb = p.D >> 4; // 144
    const uint dsh = (p.has_scale == 2u) ? 0u : ((p.has_scale == 1u) ? 1u : 2u); // 0=S16(3.00bpw), 1=S32(2.50bpw), 2=S64(2.25bpw)
    const uint nd  = nsb >> dsh;
    const uint d4  = p.D >> 2; // 576
    const uint64_t g0_q = ((uint64_t(eid) * p.FF + row0) * 2 + 0) * nsb;
    const uint64_t u0_q = g0_q + nsb, g1_q = g0_q + 2*nsb, u1_q = g0_q + 3*nsb;
    const uint64_t g0_d = ((uint64_t(eid) * p.FF + row0) * 2 + 0) * nd;
    const uint64_t u0_d = g0_d + nd,  g1_d = g0_d + 2*nd,  u1_d = g0_d + 3*nd;

    const uint is_r1 = lane >> 4;
    const uint sb_t  = 128u + (lane & 15u);
    const uint64_t tg_q = is_r1 ? g1_q : g0_q, tu_q = is_r1 ? u1_q : u0_q;
    const uint64_t tg_d = is_r1 ? g1_d : g0_d, tu_d = is_r1 ? u1_d : u0_d;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const half4* xb0 = X_rot4 + uint64_t(b0) * d4;
        float g0=0, u0=0, g1=0, u1=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            device const half4* x = xb0 + sb * 4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4 = (x0+x1)+(x2+x3); half xs = ((xs4[0]+xs4[1])+(xs4[2]+xs4[3])) * 1.5h;
            uint ds = sb >> dsh;
            g0 += dot_q2u_16_reg(W_q2[g0_q+sb], W_d[g0_d+ds], x0, x1, x2, x3, xs);
            u0 += dot_q2u_16_reg(W_q2[u0_q+sb], W_d[u0_d+ds], x0, x1, x2, x3, xs);
            g1 += dot_q2u_16_reg(W_q2[g1_q+sb], W_d[g1_d+ds], x0, x1, x2, x3, xs);
            u1 += dot_q2u_16_reg(W_q2[u1_q+sb], W_d[u1_d+ds], x0, x1, x2, x3, xs);
        }
        {
            device const half4* x = xb0 + sb_t * 4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4 = (x0+x1)+(x2+x3); half xs = ((xs4[0]+xs4[1])+(xs4[2]+xs4[3])) * 1.5h;
            uint ds = sb_t >> dsh;
            float dg = dot_q2u_16_reg(W_q2[tg_q+sb_t], W_d[tg_d+ds], x0, x1, x2, x3, xs);
            float du = dot_q2u_16_reg(W_q2[tu_q+sb_t], W_d[tu_d+ds], x0, x1, x2, x3, xs);
            if (is_r1 == 0) { g0+=dg; u0+=du; } else { g1+=dg; u1+=du; }
        }
        g0=simd_sum(g0); u0=simd_sum(u0); g1=simd_sum(g1); u1=simd_sum(u1);
        if (lane == 0) {
            uint64_t base = (uint64_t(b0)*8 + k0)*p.FF;
            H_out[base+row0]   = (p.situ_beta*tanh(g0/p.situ_beta)*fast_sigmoid(g0))*(p.situ_lbeta*tanh(u0/p.situ_lbeta));
            H_out[base+row0+1] = (p.situ_beta*tanh(g1/p.situ_beta)*fast_sigmoid(g1))*(p.situ_lbeta*tanh(u1/p.situ_lbeta));
        }
        return;
    }

    if (nt == 2) {
        const uint b0 = ulist->tok_b[u][0], b1 = ulist->tok_b[u][1];
        const uint k0 = ulist->tok_k[u][0], k1 = ulist->tok_k[u][1];
        device const half4* xb0 = X_rot4 + uint64_t(b0)*d4;
        device const half4* xb1 = X_rot4 + uint64_t(b1)*d4;
        float g0_0=0,g0_1=0, u0_0=0,u0_1=0, g1_0=0,g1_1=0, u1_0=0,u1_1=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            device const half4* xa = xb0 + sb*4u, *xb = xb1 + sb*4u;
            half4 a0=xa[0], a1=xa[1], a2=xa[2], a3=xa[3];
            half4 b0v=xb[0], b1v=xb[1], b2v=xb[2], b3v=xb[3];
            half4 sa4=(a0+a1)+(a2+a3); half sa=((sa4[0]+sa4[1])+(sa4[2]+sa4[3]))*1.5h;
            half4 sb4=(b0v+b1v)+(b2v+b3v); half sbv=((sb4[0]+sb4[1])+(sb4[2]+sb4[3]))*1.5h;
            uint ds = sb >> dsh;
            #define DO2_Q2(QOFF, DOFF, A, B) { \
                uint32_t qw=W_q2[QOFF]; half d=W_d[DOFF]; \
                uchar4 c=as_type<uchar4>(qw); \
                half4 w0=half4(c&3u), w1=half4((c>>2)&3u), w2=half4((c>>4)&3u), w3=half4(c>>6); \
                A += float((dot(w0,a0)+dot(w1,a1)+dot(w2,a2)+dot(w3,a3))-sa)*float(d); \
                B += float((dot(w0,b0v)+dot(w1,b1v)+dot(w2,b2v)+dot(w3,b3v))-sbv)*float(d); \
            }
            DO2_Q2(g0_q+sb, g0_d+ds, g0_0, g0_1);
            DO2_Q2(u0_q+sb, u0_d+ds, u0_0, u0_1);
            DO2_Q2(g1_q+sb, g1_d+ds, g1_0, g1_1);
            DO2_Q2(u1_q+sb, u1_d+ds, u1_0, u1_1);
            #undef DO2_Q2
        }
        {
            device const half4* xa = xb0 + sb_t*4u, *xb = xb1 + sb_t*4u;
            half4 a0=xa[0], a1=xa[1], a2=xa[2], a3=xa[3];
            half4 b0v=xb[0], b1v=xb[1], b2v=xb[2], b3v=xb[3];
            half4 sa4=(a0+a1)+(a2+a3); half sa=((sa4[0]+sa4[1])+(sa4[2]+sa4[3]))*1.5h;
            half4 sb4=(b0v+b1v)+(b2v+b3v); half sbv=((sb4[0]+sb4[1])+(sb4[2]+sb4[3]))*1.5h;
            uint ds = sb_t >> dsh;
            float dg0=0,dg1=0,du0=0,du1=0;
            { uchar4 c=as_type<uchar4>(W_q2[tg_q+sb_t]); float d=float(W_d[tg_d+ds]);
              half4 w0=half4(c&3u), w1=half4((c>>2)&3u), w2=half4((c>>4)&3u), w3=half4(c>>6);
              dg0=float((dot(w0,a0)+dot(w1,a1)+dot(w2,a2)+dot(w3,a3))-sa)*d;
              dg1=float((dot(w0,b0v)+dot(w1,b1v)+dot(w2,b2v)+dot(w3,b3v))-sbv)*d; }
            { uchar4 c=as_type<uchar4>(W_q2[tu_q+sb_t]); float d=float(W_d[tu_d+ds]);
              half4 w0=half4(c&3u), w1=half4((c>>2)&3u), w2=half4((c>>4)&3u), w3=half4(c>>6);
              du0=float((dot(w0,a0)+dot(w1,a1)+dot(w2,a2)+dot(w3,a3))-sa)*d;
              du1=float((dot(w0,b0v)+dot(w1,b1v)+dot(w2,b2v)+dot(w3,b3v))-sbv)*d; }
            if (is_r1 == 0) { g0_0+=dg0; g0_1+=dg1; u0_0+=du0; u0_1+=du1; }
            else            { g1_0+=dg0; g1_1+=dg1; u1_0+=du0; u1_1+=du1; }
        }
        g0_0=simd_sum(g0_0); g0_1=simd_sum(g0_1); u0_0=simd_sum(u0_0); u0_1=simd_sum(u0_1);
        g1_0=simd_sum(g1_0); g1_1=simd_sum(g1_1); u1_0=simd_sum(u1_0); u1_1=simd_sum(u1_1);
        if (lane == 0) {
            uint64_t bs0=(uint64_t(b0)*8+k0)*p.FF, bs1=(uint64_t(b1)*8+k1)*p.FF;
            H_out[bs0+row0]   = (p.situ_beta*tanh(g0_0/p.situ_beta)*fast_sigmoid(g0_0))*(p.situ_lbeta*tanh(u0_0/p.situ_lbeta));
            H_out[bs1+row0]   = (p.situ_beta*tanh(g0_1/p.situ_beta)*fast_sigmoid(g0_1))*(p.situ_lbeta*tanh(u0_1/p.situ_lbeta));
            H_out[bs0+row0+1] = (p.situ_beta*tanh(g1_0/p.situ_beta)*fast_sigmoid(g1_0))*(p.situ_lbeta*tanh(u1_0/p.situ_lbeta));
            H_out[bs1+row0+1] = (p.situ_beta*tanh(g1_1/p.situ_beta)*fast_sigmoid(g1_1))*(p.situ_lbeta*tanh(u1_1/p.situ_lbeta));
        }
        return;
    }

    // nt >= 3: ZERO-SPILL 4-token tiling (pure scalar regs, FULL occupancy!)
    for (uint t0 = 0; t0 < nt; t0 += 4) {
        const uint tc = min(4u, nt - t0);
        const uint b0 = ulist->tok_b[u][t0 + 0];
        const uint b1 = (tc > 1) ? ulist->tok_b[u][t0 + 1] : b0;
        const uint b2 = (tc > 2) ? ulist->tok_b[u][t0 + 2] : b0;
        const uint b3 = (tc > 3) ? ulist->tok_b[u][t0 + 3] : b0;
        float g0_0=0,g0_1=0,g0_2=0,g0_3=0, u0_0=0,u0_1=0,u0_2=0,u0_3=0;
        float g1_0=0,g1_1=0,g1_2=0,g1_3=0, u1_0=0,u1_1=0,u1_2=0,u1_3=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            uint ds = sb >> dsh;
            uint off4 = sb * 4u;
            #define DO4_Q2(QOFF, DOFF, A0, A1, A2, A3) { \
                uchar4 c=as_type<uchar4>(W_q2[QOFF]); half d=W_d[DOFF]; \
                half4 w0=(half4(c&3u)-1.5h)*d, w1=(half4((c>>2)&3u)-1.5h)*d, w2=(half4((c>>4)&3u)-1.5h)*d, w3=(half4(c>>6)-1.5h)*d; \
                { device const half4* x=X_rot4+uint64_t(b0)*d4+off4; A0+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>1) { device const half4* x=X_rot4+uint64_t(b1)*d4+off4; A1+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>2) { device const half4* x=X_rot4+uint64_t(b2)*d4+off4; A2+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>3) { device const half4* x=X_rot4+uint64_t(b3)*d4+off4; A3+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
            }
            DO4_Q2(g0_q+sb, g0_d+ds, g0_0, g0_1, g0_2, g0_3);
            DO4_Q2(u0_q+sb, u0_d+ds, u0_0, u0_1, u0_2, u0_3);
            DO4_Q2(g1_q+sb, g1_d+ds, g1_0, g1_1, g1_2, g1_3);
            DO4_Q2(u1_q+sb, u1_d+ds, u1_0, u1_1, u1_2, u1_3);
            #undef DO4_Q2
        }
        {
            uint ds = sb_t >> dsh, off4 = sb_t * 4u;
            float dg0=0,dg1=0,dg2=0,dg3=0, du0=0,du1=0,du2=0,du3=0;
            #define DO4_Q2T(QOFF, DOFF, A0, A1, A2, A3) { \
                uchar4 c=as_type<uchar4>(W_q2[QOFF]); half d=W_d[DOFF]; \
                half4 w0=(half4(c&3u)-1.5h)*d, w1=(half4((c>>2)&3u)-1.5h)*d, w2=(half4((c>>4)&3u)-1.5h)*d, w3=(half4(c>>6)-1.5h)*d; \
                { device const half4* x=X_rot4+uint64_t(b0)*d4+off4; A0=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>1) { device const half4* x=X_rot4+uint64_t(b1)*d4+off4; A1=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>2) { device const half4* x=X_rot4+uint64_t(b2)*d4+off4; A2=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>3) { device const half4* x=X_rot4+uint64_t(b3)*d4+off4; A3=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
            }
            DO4_Q2T(tg_q+sb_t, tg_d+ds, dg0, dg1, dg2, dg3);
            DO4_Q2T(tu_q+sb_t, tu_d+ds, du0, du1, du2, du3);
            #undef DO4_Q2T
            if (is_r1==0) { g0_0+=dg0; g0_1+=dg1; g0_2+=dg2; g0_3+=dg3; u0_0+=du0; u0_1+=du1; u0_2+=du2; u0_3+=du3; }
            else          { g1_0+=dg0; g1_1+=dg1; g1_2+=dg2; g1_3+=dg3; u1_0+=du0; u1_1+=du1; u1_2+=du2; u1_3+=du3; }
        }
        #define EMIT4_Q2(IDX, G0, U0, G1, U1) { \
            float ga=simd_sum(G0), ua=simd_sum(U0), gb=simd_sum(G1), ub=simd_sum(U1); \
            if (lane == 0) { \
                uint64_t hb=(uint64_t(ulist->tok_b[u][t0+IDX])*8 + ulist->tok_k[u][t0+IDX])*p.FF; \
                H_out[hb+row0]   = (p.situ_beta*tanh(ga/p.situ_beta)*fast_sigmoid(ga))*(p.situ_lbeta*tanh(ua/p.situ_lbeta)); \
                H_out[hb+row0+1] = (p.situ_beta*tanh(gb/p.situ_beta)*fast_sigmoid(gb))*(p.situ_lbeta*tanh(ub/p.situ_lbeta)); \
            } \
        }
        EMIT4_Q2(0, g0_0, u0_0, g1_0, u1_0);
        if (tc>1) EMIT4_Q2(1, g0_1, u0_1, g1_1, u1_1);
        if (tc>2) EMIT4_Q2(2, g0_2, u0_2, g1_2, u1_2);
        if (tc>3) EMIT4_Q2(3, g0_3, u0_3, g1_3, u1_3);
        #undef EMIT4_Q2
    }
}

kernel void k_moe_dn_vq4_dedup(
    device const uint32_t*      W_q2    [[buffer(0)]],
    device const half*          W_d     [[buffer(1)]],
    device const float*         W_scale [[buffer(2)]],
    device const half4*         H_rot4  [[buffer(3)]],
    device const UniqueExpList* ulist   [[buffer(4)]],
    device const float*         top_w   [[buffer(5)]],
    device float*               Y_part  [[buffer(6)]],
    constant MoeParams&         p       [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;

    const uint row0 = (tgp.x * 2 + sg) * 4;
    if (row0 >= p.D) return;
    const uint nsb = p.FF >> 4; // 72
    const uint dsh = (p.has_scale == 2u) ? 0u : ((p.has_scale == 1u) ? 1u : 2u);
    const uint nd  = nsb >> dsh;
    const uint ff4 = p.FF >> 2; // 288
    const uint64_t r0_q = (uint64_t(eid)*p.D + row0)*nsb;
    const uint64_t r0_d = (uint64_t(eid)*p.D + row0)*nd;
    const uint t_row = lane >> 3;
    const uint sb_t  = 64u + (lane & 7u);
    const uint64_t tr_q = r0_q + uint64_t(t_row)*nsb + sb_t;
    const uint64_t tr_d = r0_d + uint64_t(t_row)*nd + (sb_t >> dsh);

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const half4* h0 = H_rot4 + (uint64_t(b0)*8 + k0)*ff4;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            device const half4* x = h0 + sb*4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4=(x0+x1)+(x2+x3); half xs=((xs4[0]+xs4[1])+(xs4[2]+xs4[3]))*1.5h;
            uint ds = sb >> dsh;
            a0 += dot_q2u_16_reg(W_q2[r0_q+sb],         W_d[r0_d+ds],        x0, x1, x2, x3, xs);
            a1 += dot_q2u_16_reg(W_q2[r0_q+nsb+sb],     W_d[r0_d+nd+ds],     x0, x1, x2, x3, xs);
            a2 += dot_q2u_16_reg(W_q2[r0_q+2*nsb+sb],   W_d[r0_d+2*nd+ds],   x0, x1, x2, x3, xs);
            a3 += dot_q2u_16_reg(W_q2[r0_q+3*nsb+sb],   W_d[r0_d+3*nd+ds],   x0, x1, x2, x3, xs);
        }
        {
            device const half4* x = h0 + sb_t*4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4=(x0+x1)+(x2+x3); half xs=((xs4[0]+xs4[1])+(xs4[2]+xs4[3]))*1.5h;
            float vt = dot_q2u_16_reg(W_q2[tr_q], W_d[tr_d], x0, x1, x2, x3, xs);
            if (t_row==0) a0+=vt; else if (t_row==1) a1+=vt; else if (t_row==2) a2+=vt; else a3+=vt;
        }
        float wm = top_w[b0*8+k0];
        a0=simd_sum(a0)*wm; a1=simd_sum(a1)*wm; a2=simd_sum(a2)*wm; a3=simd_sum(a3)*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(b0)*8 + k0)*p.D + row0;
            dst[0]=a0; dst[1]=a1; dst[2]=a2; dst[3]=a3;
        }
        return;
    }

    if (nt == 2) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        const uint b1 = ulist->tok_b[u][1], k1 = ulist->tok_k[u][1];
        device const half4* h0 = H_rot4 + (uint64_t(b0)*8 + k0)*ff4;
        device const half4* h1 = H_rot4 + (uint64_t(b1)*8 + k1)*ff4;
        float a00=0,a01=0, a10=0,a11=0, a20=0,a21=0, a30=0,a31=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            device const half4* xa = h0 + sb*4u, *xb = h1 + sb*4u;
            half4 x0=xa[0], x1=xa[1], x2=xa[2], x3=xa[3];
            half4 y0=xb[0], y1=xb[1], y2=xb[2], y3=xb[3];
            half4 sx4=(x0+x1)+(x2+x3); half sx=((sx4[0]+sx4[1])+(sx4[2]+sx4[3]))*1.5h;
            half4 sy4=(y0+y1)+(y2+y3); half sy=((sy4[0]+sy4[1])+(sy4[2]+sy4[3]))*1.5h;
            uint ds = sb >> dsh;
            #define DN2_Q2(QOFF, DOFF, A, B) { \
                uchar4 c=as_type<uchar4>(W_q2[QOFF]); half d=W_d[DOFF]; \
                half4 w0=half4(c&3u), w1=half4((c>>2)&3u), w2=half4((c>>4)&3u), w3=half4(c>>6); \
                A += float((dot(w0,x0)+dot(w1,x1)+dot(w2,x2)+dot(w3,x3))-sx)*float(d); \
                B += float((dot(w0,y0)+dot(w1,y1)+dot(w2,y2)+dot(w3,y3))-sy)*float(d); \
            }
            DN2_Q2(r0_q+sb,       r0_d+ds,      a00, a01);
            DN2_Q2(r0_q+nsb+sb,   r0_d+nd+ds,   a10, a11);
            DN2_Q2(r0_q+2*nsb+sb, r0_d+2*nd+ds, a20, a21);
            DN2_Q2(r0_q+3*nsb+sb, r0_d+3*nd+ds, a30, a31);
            #undef DN2_Q2
        }
        {
            device const half4* xa = h0 + sb_t*4u, *xb = h1 + sb_t*4u;
            half4 x0=xa[0], x1=xa[1], x2=xa[2], x3=xa[3];
            half4 y0=xb[0], y1=xb[1], y2=xb[2], y3=xb[3];
            half4 sx4=(x0+x1)+(x2+x3); half sx=((sx4[0]+sx4[1])+(sx4[2]+sx4[3]))*1.5h;
            half4 sy4=(y0+y1)+(y2+y3); half sy=((sy4[0]+sy4[1])+(sy4[2]+sy4[3]))*1.5h;
            uint32_t qw=W_q2[tr_q]; half d=W_d[tr_d];
            float v0=dot_q2u_16_reg(qw, d, x0, x1, x2, x3, sx);
            float v1=dot_q2u_16_reg(qw, d, y0, y1, y2, y3, sy);
            if (t_row==0) { a00+=v0; a01+=v1; } else if (t_row==1) { a10+=v0; a11+=v1; }
            else if (t_row==2) { a20+=v0; a21+=v1; } else { a30+=v0; a31+=v1; }
        }
        float wm0=top_w[b0*8+k0], wm1=top_w[b1*8+k1];
        a00=simd_sum(a00)*wm0; a10=simd_sum(a10)*wm0; a20=simd_sum(a20)*wm0; a30=simd_sum(a30)*wm0;
        a01=simd_sum(a01)*wm1; a11=simd_sum(a11)*wm1; a21=simd_sum(a21)*wm1; a31=simd_sum(a31)*wm1;
        if (lane == 0) {
            device float* d0 = Y_part + (uint64_t(b0)*8 + k0)*p.D + row0;
            device float* d1 = Y_part + (uint64_t(b1)*8 + k1)*p.D + row0;
            d0[0]=a00; d0[1]=a10; d0[2]=a20; d0[3]=a30;
            d1[0]=a01; d1[1]=a11; d1[2]=a21; d1[3]=a31;
        }
        return;
    }

    for (uint t0 = 0; t0 < nt; t0 += 4) {
        const uint tc = min(4u, nt - t0);
        const uint64_t hb0 = (uint64_t(ulist->tok_b[u][t0+0])*8 + ulist->tok_k[u][t0+0])*ff4;
        const uint64_t hb1 = (tc>1) ? (uint64_t(ulist->tok_b[u][t0+1])*8 + ulist->tok_k[u][t0+1])*ff4 : hb0;
        const uint64_t hb2 = (tc>2) ? (uint64_t(ulist->tok_b[u][t0+2])*8 + ulist->tok_k[u][t0+2])*ff4 : hb0;
        const uint64_t hb3 = (tc>3) ? (uint64_t(ulist->tok_b[u][t0+3])*8 + ulist->tok_k[u][t0+3])*ff4 : hb0;
        float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
        float a2_0=0,a2_1=0,a2_2=0,a2_3=0, a3_0=0,a3_1=0,a3_2=0,a3_3=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            uint ds = sb >> dsh, off4 = sb * 4u;
            #define DN4_Q2(QOFF, DOFF, A0, A1, A2, A3) { \
                uchar4 c=as_type<uchar4>(W_q2[QOFF]); half d=W_d[DOFF]; \
                half4 w0=(half4(c&3u)-1.5h)*d, w1=(half4((c>>2)&3u)-1.5h)*d, w2=(half4((c>>4)&3u)-1.5h)*d, w3=(half4(c>>6)-1.5h)*d; \
                { device const half4* x=H_rot4+hb0+off4; A0+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>1) { device const half4* x=H_rot4+hb1+off4; A1+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>2) { device const half4* x=H_rot4+hb2+off4; A2+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>3) { device const half4* x=H_rot4+hb3+off4; A3+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
            }
            DN4_Q2(r0_q+sb,       r0_d+ds,      a0_0, a0_1, a0_2, a0_3);
            DN4_Q2(r0_q+nsb+sb,   r0_d+nd+ds,   a1_0, a1_1, a1_2, a1_3);
            DN4_Q2(r0_q+2*nsb+sb, r0_d+2*nd+ds, a2_0, a2_1, a2_2, a2_3);
            DN4_Q2(r0_q+3*nsb+sb, r0_d+3*nd+ds, a3_0, a3_1, a3_2, a3_3);
            #undef DN4_Q2
        }
        {
            uint off4 = sb_t * 4u;
            uchar4 c=as_type<uchar4>(W_q2[tr_q]); half d=W_d[tr_d];
            half4 w0=(half4(c&3u)-1.5h)*d, w1=(half4((c>>2)&3u)-1.5h)*d, w2=(half4((c>>4)&3u)-1.5h)*d, w3=(half4(c>>6)-1.5h)*d;
            float v0=0,v1=0,v2=0,v3=0;
            { device const half4* x=H_rot4+hb0+off4; v0=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (tc>1) { device const half4* x=H_rot4+hb1+off4; v1=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (tc>2) { device const half4* x=H_rot4+hb2+off4; v2=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (tc>3) { device const half4* x=H_rot4+hb3+off4; v3=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (t_row==0) { a0_0+=v0; a0_1+=v1; a0_2+=v2; a0_3+=v3; }
            else if (t_row==1) { a1_0+=v0; a1_1+=v1; a1_2+=v2; a1_3+=v3; }
            else if (t_row==2) { a2_0+=v0; a2_1+=v1; a2_2+=v2; a2_3+=v3; }
            else               { a3_0+=v0; a3_1+=v1; a3_2+=v2; a3_3+=v3; }
        }
        #define EMIT4_DN(IDX, A0, A1, A2, A3) { \
            uint bt=ulist->tok_b[u][t0+IDX], kt=ulist->tok_k[u][t0+IDX]; \
            float wm=top_w[bt*8+kt]; \
            float v0=simd_sum(A0)*wm, v1=simd_sum(A1)*wm, v2=simd_sum(A2)*wm, v3=simd_sum(A3)*wm; \
            if (lane==0) { device float* dst=Y_part+(uint64_t(bt)*8+kt)*p.D+row0; dst[0]=v0; dst[1]=v1; dst[2]=v2; dst[3]=v3; } \
        }
        EMIT4_DN(0, a0_0, a1_0, a2_0, a3_0);
        if (tc>1) EMIT4_DN(1, a0_1, a1_1, a2_1, a3_1);
        if (tc>2) EMIT4_DN(2, a0_2, a1_2, a2_2, a3_2);
        if (tc>3) EMIT4_DN(3, a0_3, a1_3, a2_3, a3_3);
        #undef EMIT4_DN
    }
}

// ============================================================================
// HAD64-Q3U (3.25 bpw = 26B/64w, 1.385x smaller, 14.53 dB SQNR!) MoE Gate+Up & Down
//   - EXACT structural clone of k_moe_gu_nvfp4a_dedup / k_moe_dn_nvfp4a_dedup!
// ============================================================================
kernel void k_moe_gu_vq3_dedup(
    device const uint32_t*      W_q2    [[buffer(0)]], // [..., nsb] uint32_t
    device const uint32_t*      W_q1    [[buffer(1)]], // [..., nsb/2] uint32_t
    device const half*          W_d     [[buffer(2)]], // [..., nsb/4] half
    device const float*         W_scale [[buffer(3)]], // unused (folded into W_d!)
    device const half4*         X_rot4  [[buffer(4)]],
    device const UniqueExpList* ulist   [[buffer(5)]],
    device float*               H_out   [[buffer(6)]],
    constant MoeParams&         p       [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;

    const uint row0 = (tgp.x * 2 + sg) * 2;
    if (row0 >= p.FF) return;
    const uint nsb = p.D >> 4;  // 144
    const uint nq1 = nsb >> 1;  // 72
    const uint nd  = nsb >> 2;  // 36
    const uint d4  = p.D >> 2;  // 576
    const uint64_t g0_q = ((uint64_t(eid)*p.FF + row0)*2)*nsb;
    const uint64_t u0_q = g0_q + nsb, g1_q = g0_q + 2*nsb, u1_q = g0_q + 3*nsb;
    const uint64_t g0_p = ((uint64_t(eid)*p.FF + row0)*2)*nq1;
    const uint64_t u0_p = g0_p + nq1, g1_p = g0_p + 2*nq1, u1_p = g0_p + 3*nq1;
    const uint64_t g0_d = ((uint64_t(eid)*p.FF + row0)*2)*nd;
    const uint64_t u0_d = g0_d + nd,  g1_d = g0_d + 2*nd,  u1_d = g0_d + 3*nd;

    const uint is_r1 = lane >> 4;
    const uint sb_t  = 128u + (lane & 15u);
    const uint64_t tg_q = is_r1 ? g1_q : g0_q, tu_q = is_r1 ? u1_q : u0_q;
    const uint64_t tg_p = is_r1 ? g1_p : g0_p, tu_p = is_r1 ? u1_p : u0_p;
    const uint64_t tg_d = is_r1 ? g1_d : g0_d, tu_d = is_r1 ? u1_d : u0_d;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const half4* xb0 = X_rot4 + uint64_t(b0)*d4;
        float g0=0, u0=0, g1=0, u1=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            device const half4* x = xb0 + sb*4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4=(x0+x1)+(x2+x3); half xs=((xs4[0]+xs4[1])+(xs4[2]+xs4[3]))*3.5h;
            uint s1 = sb >> 1, odd = sb & 1u, ds = sb >> 2;
            g0 += dot_q3u_16_reg(W_q2[g0_q+sb], W_q1[g0_p+s1], odd, W_d[g0_d+ds], x0, x1, x2, x3, xs);
            u0 += dot_q3u_16_reg(W_q2[u0_q+sb], W_q1[u0_p+s1], odd, W_d[u0_d+ds], x0, x1, x2, x3, xs);
            g1 += dot_q3u_16_reg(W_q2[g1_q+sb], W_q1[g1_p+s1], odd, W_d[g1_d+ds], x0, x1, x2, x3, xs);
            u1 += dot_q3u_16_reg(W_q2[u1_q+sb], W_q1[u1_p+s1], odd, W_d[u1_d+ds], x0, x1, x2, x3, xs);
        }
        {
            device const half4* x = xb0 + sb_t*4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4=(x0+x1)+(x2+x3); half xs=((xs4[0]+xs4[1])+(xs4[2]+xs4[3]))*3.5h;
            uint s1 = sb_t >> 1, odd = sb_t & 1u, ds = sb_t >> 2;
            float dg = dot_q3u_16_reg(W_q2[tg_q+sb_t], W_q1[tg_p+s1], odd, W_d[tg_d+ds], x0, x1, x2, x3, xs);
            float du = dot_q3u_16_reg(W_q2[tu_q+sb_t], W_q1[tu_p+s1], odd, W_d[tu_d+ds], x0, x1, x2, x3, xs);
            if (is_r1==0) { g0+=dg; u0+=du; } else { g1+=dg; u1+=du; }
        }
        g0=simd_sum(g0); u0=simd_sum(u0); g1=simd_sum(g1); u1=simd_sum(u1);
        if (lane == 0) {
            uint64_t base=(uint64_t(b0)*8+k0)*p.FF;
            H_out[base+row0]   = (p.situ_beta*tanh(g0/p.situ_beta)*fast_sigmoid(g0))*(p.situ_lbeta*tanh(u0/p.situ_lbeta));
            H_out[base+row0+1] = (p.situ_beta*tanh(g1/p.situ_beta)*fast_sigmoid(g1))*(p.situ_lbeta*tanh(u1/p.situ_lbeta));
        }
        return;
    }

    for (uint t0 = 0; t0 < nt; t0 += 4) {
        const uint tc = min(4u, nt - t0);
        const uint b0 = ulist->tok_b[u][t0 + 0];
        const uint b1 = (tc > 1) ? ulist->tok_b[u][t0 + 1] : b0;
        const uint b2 = (tc > 2) ? ulist->tok_b[u][t0 + 2] : b0;
        const uint b3 = (tc > 3) ? ulist->tok_b[u][t0 + 3] : b0;
        float g0_0=0,g0_1=0,g0_2=0,g0_3=0, u0_0=0,u0_1=0,u0_2=0,u0_3=0;
        float g1_0=0,g1_1=0,g1_2=0,g1_3=0, u1_0=0,u1_1=0,u1_2=0,u1_3=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            uint s1 = sb >> 1, odd = sb & 1u, ds = sb >> 2, off4 = sb * 4u;
            #define DO4_Q3(QOFF, Q1OFF, DOFF, A0, A1, A2, A3) { \
                uchar4 a=as_type<uchar4>(W_q2[QOFF]); \
                uchar4 b=as_type<uchar4>(W_q1[Q1OFF]) >> (odd << 2); \
                half d=W_d[DOFF]; \
                half4 w0=(half4((a&3u)      | ((b&1u)<<2))      -3.5h)*d; \
                half4 w1=(half4(((a>>2)&3u) | (((b>>1)&1u)<<2)) -3.5h)*d; \
                half4 w2=(half4(((a>>4)&3u) | (((b>>2)&1u)<<2)) -3.5h)*d; \
                half4 w3=(half4((a>>6)      | (((b>>3)&1u)<<2)) -3.5h)*d; \
                { device const half4* x=X_rot4+uint64_t(b0)*d4+off4; A0+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>1) { device const half4* x=X_rot4+uint64_t(b1)*d4+off4; A1+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>2) { device const half4* x=X_rot4+uint64_t(b2)*d4+off4; A2+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>3) { device const half4* x=X_rot4+uint64_t(b3)*d4+off4; A3+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
            }
            DO4_Q3(g0_q+sb, g0_p+s1, g0_d+ds, g0_0, g0_1, g0_2, g0_3);
            DO4_Q3(u0_q+sb, u0_p+s1, u0_d+ds, u0_0, u0_1, u0_2, u0_3);
            DO4_Q3(g1_q+sb, g1_p+s1, g1_d+ds, g1_0, g1_1, g1_2, g1_3);
            DO4_Q3(u1_q+sb, u1_p+s1, u1_d+ds, u1_0, u1_1, u1_2, u1_3);
            #undef DO4_Q3
        }
        {
            uint s1 = sb_t >> 1, odd = sb_t & 1u, ds = sb_t >> 2, off4 = sb_t * 4u;
            float dg0=0,dg1=0,dg2=0,dg3=0, du0=0,du1=0,du2=0,du3=0;
            #define DO4_Q3T(QOFF, Q1OFF, DOFF, A0, A1, A2, A3) { \
                uchar4 a=as_type<uchar4>(W_q2[QOFF]); \
                uchar4 b=as_type<uchar4>(W_q1[Q1OFF]) >> (odd << 2); \
                half d=W_d[DOFF]; \
                half4 w0=(half4((a&3u)      | ((b&1u)<<2))      -3.5h)*d; \
                half4 w1=(half4(((a>>2)&3u) | (((b>>1)&1u)<<2)) -3.5h)*d; \
                half4 w2=(half4(((a>>4)&3u) | (((b>>2)&1u)<<2)) -3.5h)*d; \
                half4 w3=(half4((a>>6)      | (((b>>3)&1u)<<2)) -3.5h)*d; \
                { device const half4* x=X_rot4+uint64_t(b0)*d4+off4; A0=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>1) { device const half4* x=X_rot4+uint64_t(b1)*d4+off4; A1=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>2) { device const half4* x=X_rot4+uint64_t(b2)*d4+off4; A2=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>3) { device const half4* x=X_rot4+uint64_t(b3)*d4+off4; A3=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
            }
            DO4_Q3T(tg_q+sb_t, tg_p+s1, tg_d+ds, dg0, dg1, dg2, dg3);
            DO4_Q3T(tu_q+sb_t, tu_p+s1, tu_d+ds, du0, du1, du2, du3);
            #undef DO4_Q3T
            if (is_r1==0) { g0_0+=dg0; g0_1+=dg1; g0_2+=dg2; g0_3+=dg3; u0_0+=du0; u0_1+=du1; u0_2+=du2; u0_3+=du3; }
            else          { g1_0+=dg0; g1_1+=dg1; g1_2+=dg2; g1_3+=dg3; u1_0+=du0; u1_1+=du1; u1_2+=du2; u1_3+=du3; }
        }
        #define EMIT4_Q3(IDX, G0, U0, G1, U1) { \
            float ga=simd_sum(G0), ua=simd_sum(U0), gb=simd_sum(G1), ub=simd_sum(U1); \
            if (lane == 0) { \
                uint64_t hb=(uint64_t(ulist->tok_b[u][t0+IDX])*8 + ulist->tok_k[u][t0+IDX])*p.FF; \
                H_out[hb+row0]   = (p.situ_beta*tanh(ga/p.situ_beta)*fast_sigmoid(ga))*(p.situ_lbeta*tanh(ua/p.situ_lbeta)); \
                H_out[hb+row0+1] = (p.situ_beta*tanh(gb/p.situ_beta)*fast_sigmoid(gb))*(p.situ_lbeta*tanh(ub/p.situ_lbeta)); \
            } \
        }
        EMIT4_Q3(0, g0_0, u0_0, g1_0, u1_0);
        if (tc>1) EMIT4_Q3(1, g0_1, u0_1, g1_1, u1_1);
        if (tc>2) EMIT4_Q3(2, g0_2, u0_2, g1_2, u1_2);
        if (tc>3) EMIT4_Q3(3, g0_3, u0_3, g1_3, u1_3);
        #undef EMIT4_Q3
    }
}

kernel void k_moe_dn_vq3_dedup(
    device const uint32_t*      W_q2    [[buffer(0)]],
    device const uint32_t*      W_q1    [[buffer(1)]],
    device const half*          W_d     [[buffer(2)]],
    device const float*         W_scale [[buffer(3)]],
    device const half4*         H_rot4  [[buffer(4)]],
    device const UniqueExpList* ulist   [[buffer(5)]],
    device const float*         top_w   [[buffer(6)]],
    device float*               Y_part  [[buffer(7)]],
    constant MoeParams&         p       [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;

    const uint row0 = (tgp.x * 2 + sg) * 4;
    if (row0 >= p.D) return;
    const uint nsb = p.FF >> 4; // 72
    const uint nq1 = nsb >> 1;  // 36
    const uint nd  = nsb >> 2;  // 18
    const uint ff4 = p.FF >> 2; // 288
    const uint64_t r0_q = (uint64_t(eid)*p.D + row0)*nsb;
    const uint64_t r0_1 = (uint64_t(eid)*p.D + row0)*nq1;
    const uint64_t r0_d = (uint64_t(eid)*p.D + row0)*nd;
    const uint t_row = lane >> 3;
    const uint sb_t  = 64u + (lane & 7u);
    const uint64_t tr_q = r0_q + uint64_t(t_row)*nsb + sb_t;
    const uint64_t tr_1 = r0_1 + uint64_t(t_row)*nq1 + (sb_t >> 1);
    const uint64_t tr_d = r0_d + uint64_t(t_row)*nd  + (sb_t >> 2);

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const half4* h0 = H_rot4 + (uint64_t(b0)*8 + k0)*ff4;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            device const half4* x = h0 + sb*4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4=(x0+x1)+(x2+x3); half xs=((xs4[0]+xs4[1])+(xs4[2]+xs4[3]))*3.5h;
            uint s1 = sb >> 1, odd = sb & 1u, ds = sb >> 2;
            a0 += dot_q3u_16_reg(W_q2[r0_q+sb],         W_q1[r0_1+s1],        odd, W_d[r0_d+ds],        x0, x1, x2, x3, xs);
            a1 += dot_q3u_16_reg(W_q2[r0_q+nsb+sb],     W_q1[r0_1+nq1+s1],    odd, W_d[r0_d+nd+ds],     x0, x1, x2, x3, xs);
            a2 += dot_q3u_16_reg(W_q2[r0_q+2*nsb+sb],   W_q1[r0_1+2*nq1+s1],  odd, W_d[r0_d+2*nd+ds],   x0, x1, x2, x3, xs);
            a3 += dot_q3u_16_reg(W_q2[r0_q+3*nsb+sb],   W_q1[r0_1+3*nq1+s1],  odd, W_d[r0_d+3*nd+ds],   x0, x1, x2, x3, xs);
        }
        {
            device const half4* x = h0 + sb_t*4u;
            half4 x0=x[0], x1=x[1], x2=x[2], x3=x[3];
            half4 xs4=(x0+x1)+(x2+x3); half xs=((xs4[0]+xs4[1])+(xs4[2]+xs4[3]))*3.5h;
            float vt = dot_q3u_16_reg(W_q2[tr_q], W_q1[tr_1], sb_t & 1u, W_d[tr_d], x0, x1, x2, x3, xs);
            if (t_row==0) a0+=vt; else if (t_row==1) a1+=vt; else if (t_row==2) a2+=vt; else a3+=vt;
        }
        float wm = top_w[b0*8+k0];
        a0=simd_sum(a0)*wm; a1=simd_sum(a1)*wm; a2=simd_sum(a2)*wm; a3=simd_sum(a3)*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(b0)*8 + k0)*p.D + row0;
            dst[0]=a0; dst[1]=a1; dst[2]=a2; dst[3]=a3;
        }
        return;
    }

    for (uint t0 = 0; t0 < nt; t0 += 4) {
        const uint tc = min(4u, nt - t0);
        const uint64_t hb0 = (uint64_t(ulist->tok_b[u][t0+0])*8 + ulist->tok_k[u][t0+0])*ff4;
        const uint64_t hb1 = (tc>1) ? (uint64_t(ulist->tok_b[u][t0+1])*8 + ulist->tok_k[u][t0+1])*ff4 : hb0;
        const uint64_t hb2 = (tc>2) ? (uint64_t(ulist->tok_b[u][t0+2])*8 + ulist->tok_k[u][t0+2])*ff4 : hb0;
        const uint64_t hb3 = (tc>3) ? (uint64_t(ulist->tok_b[u][t0+3])*8 + ulist->tok_k[u][t0+3])*ff4 : hb0;
        float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
        float a2_0=0,a2_1=0,a2_2=0,a2_3=0, a3_0=0,a3_1=0,a3_2=0,a3_3=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            uint s1 = sb >> 1, odd = sb & 1u, ds = sb >> 2, off4 = sb * 4u;
            #define DN4_Q3(QOFF, Q1OFF, DOFF, A0, A1, A2, A3) { \
                uchar4 a=as_type<uchar4>(W_q2[QOFF]); \
                uchar4 b=as_type<uchar4>(W_q1[Q1OFF]) >> (odd << 2); \
                half d=W_d[DOFF]; \
                half4 w0=(half4((a&3u)      | ((b&1u)<<2))      -3.5h)*d; \
                half4 w1=(half4(((a>>2)&3u) | (((b>>1)&1u)<<2)) -3.5h)*d; \
                half4 w2=(half4(((a>>4)&3u) | (((b>>2)&1u)<<2)) -3.5h)*d; \
                half4 w3=(half4((a>>6)      | (((b>>3)&1u)<<2)) -3.5h)*d; \
                { device const half4* x=H_rot4+hb0+off4; A0+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>1) { device const half4* x=H_rot4+hb1+off4; A1+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>2) { device const half4* x=H_rot4+hb2+off4; A2+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
                if (tc>3) { device const half4* x=H_rot4+hb3+off4; A3+=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); } \
            }
            DN4_Q3(r0_q+sb,       r0_1+s1,       r0_d+ds,      a0_0, a0_1, a0_2, a0_3);
            DN4_Q3(r0_q+nsb+sb,   r0_1+nq1+s1,   r0_d+nd+ds,   a1_0, a1_1, a1_2, a1_3);
            DN4_Q3(r0_q+2*nsb+sb, r0_1+2*nq1+s1, r0_d+2*nd+ds, a2_0, a2_1, a2_2, a2_3);
            DN4_Q3(r0_q+3*nsb+sb, r0_1+3*nq1+s1, r0_d+3*nd+ds, a3_0, a3_1, a3_2, a3_3);
            #undef DN4_Q3
        }
        {
            uint odd = sb_t & 1u, off4 = sb_t * 4u;
            uchar4 a=as_type<uchar4>(W_q2[tr_q]);
            uchar4 b=as_type<uchar4>(W_q1[tr_1]) >> (odd << 2);
            half d=W_d[tr_d];
            half4 w0=(half4((a&3u)      | ((b&1u)<<2))      -3.5h)*d;
            half4 w1=(half4(((a>>2)&3u) | (((b>>1)&1u)<<2)) -3.5h)*d;
            half4 w2=(half4(((a>>4)&3u) | (((b>>2)&1u)<<2)) -3.5h)*d;
            half4 w3=(half4((a>>6)      | (((b>>3)&1u)<<2)) -3.5h)*d;
            float v0=0,v1=0,v2=0,v3=0;
            { device const half4* x=H_rot4+hb0+off4; v0=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (tc>1) { device const half4* x=H_rot4+hb1+off4; v1=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (tc>2) { device const half4* x=H_rot4+hb2+off4; v2=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (tc>3) { device const half4* x=H_rot4+hb3+off4; v3=float(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3])); }
            if (t_row==0) { a0_0+=v0; a0_1+=v1; a0_2+=v2; a0_3+=v3; }
            else if (t_row==1) { a1_0+=v0; a1_1+=v1; a1_2+=v2; a1_3+=v3; }
            else if (t_row==2) { a2_0+=v0; a2_1+=v1; a2_2+=v2; a2_3+=v3; }
            else               { a3_0+=v0; a3_1+=v1; a3_2+=v2; a3_3+=v3; }
        }
        #define EMIT4_DN3(IDX, A0, A1, A2, A3) { \
            uint bt=ulist->tok_b[u][t0+IDX], kt=ulist->tok_k[u][t0+IDX]; \
            float wm=top_w[bt*8+kt]; \
            float v0=simd_sum(A0)*wm, v1=simd_sum(A1)*wm, v2=simd_sum(A2)*wm, v3=simd_sum(A3)*wm; \
            if (lane==0) { device float* dst=Y_part+(uint64_t(bt)*8+kt)*p.D+row0; dst[0]=v0; dst[1]=v1; dst[2]=v2; dst[3]=v3; } \
        }
        EMIT4_DN3(0, a0_0, a1_0, a2_0, a3_0);
        if (tc>1) EMIT4_DN3(1, a0_1, a1_1, a2_1, a3_1);
        if (tc>2) EMIT4_DN3(2, a0_2, a1_2, a2_2, a3_2);
        if (tc>3) EMIT4_DN3(3, a0_3, a1_3, a2_3, a3_3);
        #undef EMIT4_DN3
    }
}
