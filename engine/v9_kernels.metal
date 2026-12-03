// ============================================================================
// InklingMetal4 v9.1 Kernels:
//   - Ultra-Fast Linear-Symmetric 2-Bit Quantization: {-1.5, -0.5, +0.5, +1.5}
//       88.12% Gaussian variance (within 0.13% of Lloyd-Max) with 4x LESS ALU!
//       dot((q - 1.5)*d, x) = (dot(half4(q), x) - 1.5*sum(x)) * d !
//       Q2_S32 (20 B / 64 w = 2.50 bpw = 1.80x smaller than NVFP4!)
//       Q2_S16 (24 B / 64 w = 3.00 bpw = 1.50x smaller than NVFP4!)
//   - Pre-dequantized weight reuse across tokens in B=2..8 Dedup MoE!
// ============================================================================

static inline float dot_q2s_16(uint32_t qw, half d, half4 x0, half4 x1, half4 x2, half4 x3, half xsum15) {
    uchar4 a = as_type<uchar4>(qw);
    half s = dot(half4(a & 3u), x0)
           + dot(half4((a >> 2) & 3u), x1)
           + dot(half4((a >> 4) & 3u), x2)
           + dot(half4(a >> 6), x3);
    return float((s - xsum15) * d);
}

static inline float fit_q2s_scale(thread const float* w, int N) {
    float ss = 0.0f;
    for (int i = 0; i < N; ++i) ss += w[i] * w[i];
    float s = sqrt(ss / float(N));
    if (s < 1e-12f) return 0.0f;
    for (int it = 0; it < 2; ++it) {
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < N; ++i) {
            float a = fabs(w[i]);
            float c = (a >= s) ? 1.5f : 0.5f;
            num += a * c;
            den += c * c;
        }
        s = (den > 0.0f) ? (num / den) : 0.0f;
    }
    return s;
}

static inline uint32_t pack_q2s_16(thread const float* w, float s) {
    uint8_t b[4];
    for (int i = 0; i < 4; ++i) {
        float w0 = w[i +  0], w1 = w[i +  4], w2 = w[i +  8], w3 = w[i + 12];
        uint8_t c0 = (w0 >= 0.0f) ? ((w0 >= s) ? 3u : 2u) : ((w0 < -s) ? 0u : 1u);
        uint8_t c1 = (w1 >= 0.0f) ? ((w1 >= s) ? 3u : 2u) : ((w1 < -s) ? 0u : 1u);
        uint8_t c2 = (w2 >= 0.0f) ? ((w2 >= s) ? 3u : 2u) : ((w2 < -s) ? 0u : 1u);
        uint8_t c3 = (w3 >= 0.0f) ? ((w3 >= s) ? 3u : 2u) : ((w3 < -s) ? 0u : 1u);
        b[i] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
    }
    return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}

// ============================================================================
// 1. GPU Quantizer: NVFP4 -> Q2_S16 (d_shift=0) or Q2_S32 (d_shift=1)
// ============================================================================
struct Q2QuantParams {
    uint64_t n_blocks;
    uint64_t blocks_per_exp;
    uint32_t has_scale;
    uint32_t d_shift;
};

kernel void k_quantize_nvfp4_to_q2(
    device const block_nvfp4* src     [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device uint4*             dst_qs  [[buffer(2)]],
    device half*              dst_d   [[buffer(3)]],
    constant Q2QuantParams&   p       [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (uint64_t(gid) >= p.n_blocks) return;
    uint eid = uint(uint64_t(gid) / p.blocks_per_exp);
    float gsc = p.has_scale ? W_scale[eid] : 1.0f;

    device const block_nvfp4& bk = src[gid];
    float w[64];
    for (uint sub = 0; sub < 4; ++sub) {
        float sc = ue4m3_to_fp32(bk.d[sub]) * 16384.0f * gsc;
        device const uint32_t* pw = (device const uint32_t*)(bk.qs + sub * 8);
        uint32_t w0 = pw[0], w1 = pw[1];
        float4 v0 = e2m1_lo4(w0) * sc;
        float4 v1 = e2m1_lo4(w1) * sc;
        float4 v2 = e2m1_hi4(w0) * sc;
        float4 v3 = e2m1_hi4(w1) * sc;
        uint base = sub * 16;
        w[base +  0] = v0[0]; w[base +  1] = v0[1]; w[base +  2] = v0[2]; w[base +  3] = v0[3];
        w[base +  4] = v1[0]; w[base +  5] = v1[1]; w[base +  6] = v1[2]; w[base +  7] = v1[3];
        w[base +  8] = v2[0]; w[base +  9] = v2[1]; w[base + 10] = v2[2]; w[base + 11] = v2[3];
        w[base + 12] = v3[0]; w[base + 13] = v3[1]; w[base + 14] = v3[2]; w[base + 15] = v3[3];
    }

    if (p.d_shift == 0) {
        float s0 = fit_q2s_scale(w +  0, 16);
        float s1 = fit_q2s_scale(w + 16, 16);
        float s2 = fit_q2s_scale(w + 32, 16);
        float s3 = fit_q2s_scale(w + 48, 16);
        dst_qs[gid] = uint4(pack_q2s_16(w + 0, s0), pack_q2s_16(w + 16, s1), pack_q2s_16(w + 32, s2), pack_q2s_16(w + 48, s3));
        uint64_t db = uint64_t(gid) * 4;
        dst_d[db + 0] = half(s0); dst_d[db + 1] = half(s1);
        dst_d[db + 2] = half(s2); dst_d[db + 3] = half(s3);
    } else {
        float s0 = fit_q2s_scale(w +  0, 32);
        float s1 = fit_q2s_scale(w + 32, 32);
        dst_qs[gid] = uint4(pack_q2s_16(w + 0, s0), pack_q2s_16(w + 16, s0), pack_q2s_16(w + 32, s1), pack_q2s_16(w + 48, s1));
        uint64_t db = uint64_t(gid) * 2;
        dst_d[db + 0] = half(s0); dst_d[db + 1] = half(s1);
    }
}

kernel void k_quantize_q4a_to_q2lm16(
    device const uint4* src_qs [[buffer(0)]],
    device const half*  src_d  [[buffer(1)]],
    device uint2*       dst_qs [[buffer(2)]],
    device half2*       dst_d  [[buffer(3)]],
    constant uint&      n_blk32 [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blk32) return;
    uint4 q = src_qs[gid];
    half d = src_d[gid];
    float w[32];
    half4 v0 = u32_lo_h4(q.x, d), v1 = u32_lo_h4(q.y, d), v2 = u32_lo_h4(q.z, d), v3 = u32_lo_h4(q.w, d);
    half4 v4 = u32_hi_h4(q.x, d), v5 = u32_hi_h4(q.y, d), v6 = u32_hi_h4(q.z, d), v7 = u32_hi_h4(q.w, d);
    for (int i = 0; i < 4; ++i) {
        w[ 0+i] = float(v0[i]); w[ 4+i] = float(v1[i]); w[ 8+i] = float(v2[i]); w[12+i] = float(v3[i]);
        w[16+i] = float(v4[i]); w[20+i] = float(v5[i]); w[24+i] = float(v6[i]); w[28+i] = float(v7[i]);
    }
    float s0 = fit_q2s_scale(w +  0, 16);
    float s1 = fit_q2s_scale(w + 16, 16);
    dst_qs[gid] = uint2(pack_q2s_16(w + 0, s0), pack_q2s_16(w + 16, s1));
    dst_d[gid]  = half2(half(s0), half(s1));
}

// ============================================================================
// 2. B=1 Q2_S MoE Gate+Up+SiTU (64-bit uint2 loads = 32w/iter!) & 40-Core Down
// ============================================================================
kernel void k_moe_gu_situ_q2(
    device const uint32_t* W_qs    [[buffer(0)]],
    device const half*     W_d     [[buffer(1)]],
    device const float*    X       [[buffer(2)]],
    device const int32_t*  top_ids [[buffer(3)]],
    device float*          H_out   [[buffer(4)]],
    constant MoeParams&    p       [[buffer(5)]], // p.has_scale = d_shift!
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint k_idx = tgp.y;
    const int32_t eid = top_ids[k_idx];
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb32 = p.D >> 5; // 72 blocks of 32 weights (2.25 iters across 32 lanes!)
    const uint d_shift = p.has_scale;
    const uint nd = (p.D >> 4) >> d_shift;
    device const uint2* Wq = (device const uint2*)(W_qs + uint64_t(eid) * uint64_t(2 * p.FF) * (p.D >> 4));
    device const half*  Wd = W_d + uint64_t(eid) * uint64_t(2 * p.FF) * nd;

    float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
    const bool h1 = (row0 + 1 < p.FF);

    for (uint ib = lane; ib < nb32; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
        half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
        half4 sl = x0 + x1 + x2 + x3;
        half4 sh = x4v + x5 + x6 + x7;
        half xsum_lo = (sl[0] + sl[1] + sl[2] + sl[3]) * 1.5h;
        half xsum_hi = (sh[0] + sh[1] + sh[2] + sh[3]) * 1.5h;

        uint64_t g0q = uint64_t(row0) * nb32 + ib;
        uint64_t u0q = uint64_t(p.FF + row0) * nb32 + ib;
        uint64_t g0d = uint64_t(row0) * nd + (d_shift ? ib : ib * 2);
        uint64_t u0d = uint64_t(p.FF + row0) * nd + (d_shift ? ib : ib * 2);
        uint d_off = d_shift ? 0u : 1u;

        {
            uint2 qg = Wq[g0q], qu = Wq[u0q];
            half dg0 = Wd[g0d], dg1 = Wd[g0d + d_off];
            half du0 = Wd[u0d], du1 = Wd[u0d + d_off];
            g0 += dot_q2s_16(qg.x, dg0, x0,x1,x2,x3, xsum_lo) + dot_q2s_16(qg.y, dg1, x4v,x5,x6,x7, xsum_hi);
            u0 += dot_q2s_16(qu.x, du0, x0,x1,x2,x3, xsum_lo) + dot_q2s_16(qu.y, du1, x4v,x5,x6,x7, xsum_hi);
        }
        if (h1) {
            uint2 qg = Wq[g0q + nb32], qu = Wq[u0q + nb32];
            half dg0 = Wd[g0d + nd], dg1 = Wd[g0d + nd + d_off];
            half du0 = Wd[u0d + nd], du1 = Wd[u0d + nd + d_off];
            g1 += dot_q2s_16(qg.x, dg0, x0,x1,x2,x3, xsum_lo) + dot_q2s_16(qg.y, dg1, x4v,x5,x6,x7, xsum_hi);
            u1 += dot_q2s_16(qu.x, du0, x0,x1,x2,x3, xsum_lo) + dot_q2s_16(qu.y, du1, x4v,x5,x6,x7, xsum_hi);
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        uint64_t base = uint64_t(k_idx) * p.FF;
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

kernel void k_moe_dn_par_q2(
    device const uint32_t* W_qs    [[buffer(0)]],
    device const half*     W_d     [[buffer(1)]],
    device const float*    H_in    [[buffer(2)]],
    device const int32_t*  top_ids [[buffer(3)]],
    device const float*    top_w   [[buffer(4)]],
    device float*          Y_part  [[buffer(5)]],
    constant MoeParams&    p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint k_idx = tgp.y;
    const int32_t eid = top_ids[k_idx];
    const float w_mult = top_w[k_idx];
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nsb = p.FF >> 4; // 72 sub-blocks
    const uint d_shift = p.has_scale;
    const uint nd = nsb >> d_shift;
    device const uint32_t* Wq = W_qs + uint64_t(eid) * uint64_t(p.D) * nsb;
    device const half*     Wd = W_d  + uint64_t(eid) * uint64_t(p.D) * nd;
    device const float* hb = H_in + uint64_t(k_idx) * p.FF;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ds = sb >> d_shift;
        device const float4* h4 = (device const float4*)(hb + sb * 16);
        half4 x0 = half4(h4[0]), x1 = half4(h4[1]), x2 = half4(h4[2]), x3 = half4(h4[3]);
        half4 xs = x0 + x1 + x2 + x3;
        half xsum15 = (xs[0] + xs[1] + xs[2] + xs[3]) * 1.5h;
        uint64_t q0 = uint64_t(row0) * nsb + sb;
        uint64_t d0 = uint64_t(row0) * nd  + ds;
        a0 += dot_q2s_16(Wq[q0],          Wd[d0],          x0, x1, x2, x3, xsum15);
        a1 += dot_q2s_16(Wq[q0 + nsb],    Wd[d0 + nd],     x0, x1, x2, x3, xsum15);
        a2 += dot_q2s_16(Wq[q0 + 2*nsb],  Wd[d0 + 2*nd],   x0, x1, x2, x3, xsum15);
        a3 += dot_q2s_16(Wq[q0 + 3*nsb],  Wd[d0 + 3*nd],   x0, x1, x2, x3, xsum15);
    }
    a0 = simd_sum(a0) * w_mult; a1 = simd_sum(a1) * w_mult;
    a2 = simd_sum(a2) * w_mult; a3 = simd_sum(a3) * w_mult;
    if (lane == 0) {
        device float* yp = Y_part + uint64_t(k_idx) * p.D + row0;
        yp[0] = a0; yp[1] = a1; yp[2] = a2; yp[3] = a3;
    }
}

// ============================================================================
// 3. B=2..8 Zero-Spill Expert-Deduplicated Q2_S MoE (Pre-Dequantized Weights!)
// ============================================================================
kernel void k_moe_gu_situ_dedup_q2(
    device const uint32_t*      W_qs  [[buffer(0)]],
    device const half*          W_d   [[buffer(1)]],
    device const float*         X     [[buffer(2)]],
    device const UniqueExpList* ul    [[buffer(3)]],
    device float*               H_out [[buffer(4)]],
    constant MoeParams&         p     [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ul->n_unique) return;
    const int32_t eid = ul->eids[u];
    const uint nt = ul->ntoks[u];
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nsb = p.D >> 4;
    const uint d_shift = p.has_scale;
    const uint nd = nsb >> d_shift;
    device const uint32_t* Wq = W_qs + uint64_t(eid) * uint64_t(2 * p.FF) * nsb;
    device const half*     Wd = W_d  + uint64_t(eid) * uint64_t(2 * p.FF) * nd;
    const bool h1 = (row0 + 1 < p.FF);

    if (nt == 1) {
        uint b0 = ul->tok_b[u][0], k0 = ul->tok_k[u][0];
        device const float* xb = X + uint64_t(b0) * p.D;
        float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ds = sb >> d_shift;
            device const float4* x4 = (device const float4*)(xb + sb * 16);
            half4 x0 = half4(x4[0]), x1 = half4(x4[1]), x2 = half4(x4[2]), x3 = half4(x4[3]);
            half4 xs = x0 + x1 + x2 + x3;
            half xsum15 = (xs[0] + xs[1] + xs[2] + xs[3]) * 1.5h;
            uint64_t g0q = uint64_t(row0) * nsb + sb,        g0d = uint64_t(row0) * nd + ds;
            uint64_t u0q = uint64_t(p.FF + row0) * nsb + sb, u0d = uint64_t(p.FF + row0) * nd + ds;
            g0 += dot_q2s_16(Wq[g0q], Wd[g0d], x0, x1, x2, x3, xsum15);
            u0 += dot_q2s_16(Wq[u0q], Wd[u0d], x0, x1, x2, x3, xsum15);
            if (h1) {
                g1 += dot_q2s_16(Wq[g0q + nsb], Wd[g0d + nd], x0, x1, x2, x3, xsum15);
                u1 += dot_q2s_16(Wq[u0q + nsb], Wd[u0d + nd], x0, x1, x2, x3, xsum15);
            }
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0) {
            uint64_t base = (uint64_t(b0) * 8 + k0) * p.FF;
            if (row0 < p.FF) H_out[base + row0] = (p.situ_beta * tanh(g0 / p.situ_beta) * fast_sigmoid(g0)) * (p.situ_lbeta * tanh(u0 / p.situ_lbeta));
            if (h1)          H_out[base + row0 + 1] = (p.situ_beta * tanh(g1 / p.situ_beta) * fast_sigmoid(g1)) * (p.situ_lbeta * tanh(u1 / p.situ_lbeta));
        }
        return;
    }

    // nt >= 2: dequantize each row's 16 weights ONCE, reuse across up to 4 tokens!
    for (uint t0 = 0; t0 < nt; t0 += 4) {
        uint tc = min(4u, nt - t0);
        uint b0 = ul->tok_b[u][t0 + 0];
        uint b1 = (tc > 1) ? ul->tok_b[u][t0 + 1] : b0;
        uint b2 = (tc > 2) ? ul->tok_b[u][t0 + 2] : b0;
        uint b3 = (tc > 3) ? ul->tok_b[u][t0 + 3] : b0;

        float g0_0=0,g0_1=0,g0_2=0,g0_3=0, u0_0=0,u0_1=0,u0_2=0,u0_3=0;
        float g1_0=0,g1_1=0,g1_2=0,g1_3=0, u1_0=0,u1_1=0,u1_2=0,u1_3=0;

        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ds = sb >> d_shift;
            uint off = sb * 16;
            uint64_t g0q = uint64_t(row0) * nsb + sb,        g0d = uint64_t(row0) * nd + ds;
            uint64_t u0q = uint64_t(p.FF + row0) * nsb + sb, u0d = uint64_t(p.FF + row0) * nd + ds;

            #define DO_ROW(WQ_VAL, WD_VAL, A0, A1, A2, A3) { \
                uchar4 a = as_type<uchar4>(WQ_VAL); half d = WD_VAL; \
                half4 w0 = (half4(a & 3u) - 1.5h) * d; \
                half4 w1 = (half4((a >> 2) & 3u) - 1.5h) * d; \
                half4 w2 = (half4((a >> 4) & 3u) - 1.5h) * d; \
                half4 w3 = (half4(a >> 6) - 1.5h) * d; \
                { device const float4* x4 = (device const float4*)(X + uint64_t(b0)*p.D + off); \
                  A0 += float(dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3]))); } \
                if (tc > 1) { device const float4* x4 = (device const float4*)(X + uint64_t(b1)*p.D + off); \
                  A1 += float(dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3]))); } \
                if (tc > 2) { device const float4* x4 = (device const float4*)(X + uint64_t(b2)*p.D + off); \
                  A2 += float(dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3]))); } \
                if (tc > 3) { device const float4* x4 = (device const float4*)(X + uint64_t(b3)*p.D + off); \
                  A3 += float(dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3]))); } \
            }
            DO_ROW(Wq[g0q], Wd[g0d], g0_0, g0_1, g0_2, g0_3);
            DO_ROW(Wq[u0q], Wd[u0d], u0_0, u0_1, u0_2, u0_3);
            if (h1) {
                DO_ROW(Wq[g0q + nsb], Wd[g0d + nd], g1_0, g1_1, g1_2, g1_3);
                DO_ROW(Wq[u0q + nsb], Wd[u0d + nd], u1_0, u1_1, u1_2, u1_3);
            }
            #undef DO_ROW
        }

        #define STORE_Q2_GU(IDX, G0, U0, G1, U1) do { \
            float sg0 = simd_sum(G0), su0 = simd_sum(U0), sg1 = h1 ? simd_sum(G1) : 0.0f, su1 = h1 ? simd_sum(U1) : 0.0f; \
            if (lane == 0) { \
                uint64_t base = (uint64_t(ul->tok_b[u][t0 + IDX]) * 8 + ul->tok_k[u][t0 + IDX]) * p.FF; \
                if (row0 < p.FF) H_out[base + row0] = (p.situ_beta * tanh(sg0 / p.situ_beta) * fast_sigmoid(sg0)) * (p.situ_lbeta * tanh(su0 / p.situ_lbeta)); \
                if (h1)          H_out[base + row0 + 1] = (p.situ_beta * tanh(sg1 / p.situ_beta) * fast_sigmoid(sg1)) * (p.situ_lbeta * tanh(su1 / p.situ_lbeta)); \
            } \
        } while(0)
        STORE_Q2_GU(0, g0_0, u0_0, g1_0, u1_0);
        if (tc > 1) STORE_Q2_GU(1, g0_1, u0_1, g1_1, u1_1);
        if (tc > 2) STORE_Q2_GU(2, g0_2, u0_2, g1_2, u1_2);
        if (tc > 3) STORE_Q2_GU(3, g0_3, u0_3, g1_3, u1_3);
        #undef STORE_Q2_GU
    }
}

kernel void k_moe_dn_dedup_q2(
    device const uint32_t*      W_qs   [[buffer(0)]],
    device const half*          W_d    [[buffer(1)]],
    device const float*         H_in   [[buffer(2)]],
    device const UniqueExpList* ul     [[buffer(3)]],
    device const float*         top_w  [[buffer(4)]],
    device float*               Y_part [[buffer(5)]],
    constant MoeParams&         p      [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ul->n_unique) return;
    const int32_t eid = ul->eids[u];
    const uint nt = ul->ntoks[u];
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nsb = p.FF >> 4;
    const uint d_shift = p.has_scale;
    const uint nd = nsb >> d_shift;
    device const uint32_t* Wq = W_qs + uint64_t(eid) * uint64_t(p.D) * nsb;
    device const half*     Wd = W_d  + uint64_t(eid) * uint64_t(p.D) * nd;

    if (nt == 1) {
        uint b0 = ul->tok_b[u][0], k0 = ul->tok_k[u][0];
        device const float* hb = H_in + (uint64_t(b0) * 8 + k0) * p.FF;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ds = sb >> d_shift;
            device const float4* h4 = (device const float4*)(hb + sb * 16);
            half4 x0 = half4(h4[0]), x1 = half4(h4[1]), x2 = half4(h4[2]), x3 = half4(h4[3]);
            half4 xs = x0 + x1 + x2 + x3;
            half xsum15 = (xs[0] + xs[1] + xs[2] + xs[3]) * 1.5h;
            uint64_t q0 = uint64_t(row0) * nsb + sb, d0 = uint64_t(row0) * nd + ds;
            a0 += dot_q2s_16(Wq[q0],         Wd[d0],         x0,x1,x2,x3, xsum15);
            a1 += dot_q2s_16(Wq[q0 + nsb],   Wd[d0 + nd],    x0,x1,x2,x3, xsum15);
            a2 += dot_q2s_16(Wq[q0 + 2*nsb], Wd[d0 + 2*nd],  x0,x1,x2,x3, xsum15);
            a3 += dot_q2s_16(Wq[q0 + 3*nsb], Wd[d0 + 3*nd],  x0,x1,x2,x3, xsum15);
        }
        float wm = top_w[b0 * 8 + k0];
        a0 = simd_sum(a0) * wm; a1 = simd_sum(a1) * wm; a2 = simd_sum(a2) * wm; a3 = simd_sum(a3) * wm;
        if (lane == 0) {
            device float* yp = Y_part + (uint64_t(b0) * 8 + k0) * p.D + row0;
            yp[0] = a0; yp[1] = a1; yp[2] = a2; yp[3] = a3;
        }
        return;
    }

    for (uint t0 = 0; t0 < nt; t0 += 4) {
        uint tc = min(4u, nt - t0);
        uint64_t o0 = (uint64_t(ul->tok_b[u][t0+0]) * 8 + ul->tok_k[u][t0+0]) * p.FF;
        uint64_t o1 = (tc > 1) ? (uint64_t(ul->tok_b[u][t0+1]) * 8 + ul->tok_k[u][t0+1]) * p.FF : o0;
        uint64_t o2 = (tc > 2) ? (uint64_t(ul->tok_b[u][t0+2]) * 8 + ul->tok_k[u][t0+2]) * p.FF : o0;
        uint64_t o3 = (tc > 3) ? (uint64_t(ul->tok_b[u][t0+3]) * 8 + ul->tok_k[u][t0+3]) * p.FF : o0;

        float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
        float a2_0=0,a2_1=0,a2_2=0,a2_3=0, a3_0=0,a3_1=0,a3_2=0,a3_3=0;

        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ds = sb >> d_shift;
            uint off = sb * 16;
            uint64_t q0 = uint64_t(row0) * nsb + sb, d0 = uint64_t(row0) * nd + ds;
            #define DO_DN(WQ_VAL, WD_VAL, A0, A1, A2, A3) { \
                uchar4 a = as_type<uchar4>(WQ_VAL); half d = WD_VAL; \
                half4 w0 = (half4(a & 3u) - 1.5h) * d; \
                half4 w1 = (half4((a >> 2) & 3u) - 1.5h) * d; \
                half4 w2 = (half4((a >> 4) & 3u) - 1.5h) * d; \
                half4 w3 = (half4(a >> 6) - 1.5h) * d; \
                { device const float4* h4 = (device const float4*)(H_in + o0 + off); \
                  A0 += float(dot(w0, half4(h4[0])) + dot(w1, half4(h4[1])) + dot(w2, half4(h4[2])) + dot(w3, half4(h4[3]))); } \
                if (tc > 1) { device const float4* h4 = (device const float4*)(H_in + o1 + off); \
                  A1 += float(dot(w0, half4(h4[0])) + dot(w1, half4(h4[1])) + dot(w2, half4(h4[2])) + dot(w3, half4(h4[3]))); } \
                if (tc > 2) { device const float4* h4 = (device const float4*)(H_in + o2 + off); \
                  A2 += float(dot(w0, half4(h4[0])) + dot(w1, half4(h4[1])) + dot(w2, half4(h4[2])) + dot(w3, half4(h4[3]))); } \
                if (tc > 3) { device const float4* h4 = (device const float4*)(H_in + o3 + off); \
                  A3 += float(dot(w0, half4(h4[0])) + dot(w1, half4(h4[1])) + dot(w2, half4(h4[2])) + dot(w3, half4(h4[3]))); } \
            }
            DO_DN(Wq[q0],         Wd[d0],         a0_0, a0_1, a0_2, a0_3);
            DO_DN(Wq[q0 + nsb],   Wd[d0 + nd],    a1_0, a1_1, a1_2, a1_3);
            DO_DN(Wq[q0 + 2*nsb], Wd[d0 + 2*nd],  a2_0, a2_1, a2_2, a2_3);
            DO_DN(Wq[q0 + 3*nsb], Wd[d0 + 3*nd],  a3_0, a3_1, a3_2, a3_3);
            #undef DO_DN
        }
        #define STORE_Q2_DN(IDX, A0, A1, A2, A3) do { \
            uint b = ul->tok_b[u][t0 + IDX], k = ul->tok_k[u][t0 + IDX]; \
            float wm = top_w[b * 8 + k]; \
            float r0=simd_sum(A0)*wm, r1=simd_sum(A1)*wm, r2=simd_sum(A2)*wm, r3=simd_sum(A3)*wm; \
            if (lane == 0) { \
                device float* yp = Y_part + (uint64_t(b) * 8 + k) * p.D + row0; \
                yp[0]=r0; yp[1]=r1; yp[2]=r2; yp[3]=r3; \
            } \
        } while(0)
        STORE_Q2_DN(0, a0_0, a1_0, a2_0, a3_0);
        if (tc > 1) STORE_Q2_DN(1, a0_1, a1_1, a2_1, a3_1);
        if (tc > 2) STORE_Q2_DN(2, a0_2, a1_2, a2_2, a3_2);
        if (tc > 3) STORE_Q2_DN(3, a0_3, a1_3, a2_3, a3_3);
        #undef STORE_Q2_DN
    }
}

// ============================================================================
// 4. Optional Q2_S16 Attention QKV & Wo (kept for completeness)
// ============================================================================
kernel void k_fused_qkv_b1_q2(
    device const uint2*      W_qs_base [[buffer(0)]],
    device const half2*      W_d_base  [[buffer(1)]],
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
    const uint grow = (tgp.x * 2 + sg) * 4;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint nb = p.K >> 5;
    device const uint2* W_qs = W_qs_base + p.w_off[mat];
    device const half2* W_d  = W_d_base  + p.w_off[mat];
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * p.K;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(X + ib * 32);
        half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
        half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
        half4 sl = x0+x1+x2+x3, sh = x4v+x5+x6+x7;
        half xlo = (sl[0]+sl[1]+sl[2]+sl[3])*1.5h, xhi = (sh[0]+sh[1]+sh[2]+sh[3])*1.5h;
        uint64_t i0 = uint64_t(row0) * nb + ib;
        uint2 q0=W_qs[i0], q1=W_qs[i0+nb], q2=W_qs[i0+2*nb], q3=W_qs[i0+3*nb];
        half2 d0=W_d[i0],  d1=W_d[i0+nb],  d2=W_d[i0+2*nb],  d3=W_d[i0+3*nb];
        s0 += dot_q2s_16(q0.x, d0.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q0.y, d0.y, x4v,x5,x6,x7, xhi);
        s1 += dot_q2s_16(q1.x, d1.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q1.y, d1.y, x4v,x5,x6,x7, xhi);
        s2 += dot_q2s_16(q2.x, d2.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q2.y, d2.y, x4v,x5,x6,x7, xhi);
        s3 += dot_q2s_16(q3.x, d3.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q3.y, d3.y, x4v,x5,x6,x7, xhi);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                          (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
        Y[row0+0] = s0; Y[row0+1] = s1; Y[row0+2] = s2; Y[row0+3] = s3;
    }
}

kernel void k_gemv_q2_b1(
    device const uint2* W_qs [[buffer(0)]],
    device const half2* W_d  [[buffer(1)]],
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
        half4 sl = x0+x1+x2+x3, sh = x4v+x5+x6+x7;
        half xlo = (sl[0]+sl[1]+sl[2]+sl[3])*1.5h, xhi = (sh[0]+sh[1]+sh[2]+sh[3])*1.5h;
        uint64_t i0 = uint64_t(row0) * nb + ib;
        if (h0) { uint2 q=W_qs[i0];      half2 d=W_d[i0];      s0 += dot_q2s_16(q.x, d.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q.y, d.y, x4v,x5,x6,x7, xhi); }
        if (h1) { uint2 q=W_qs[i0+nb];   half2 d=W_d[i0+nb];   s1 += dot_q2s_16(q.x, d.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q.y, d.y, x4v,x5,x6,x7, xhi); }
        if (h2) { uint2 q=W_qs[i0+2*nb]; half2 d=W_d[i0+2*nb]; s2 += dot_q2s_16(q.x, d.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q.y, d.y, x4v,x5,x6,x7, xhi); }
        if (h3) { uint2 q=W_qs[i0+3*nb]; half2 d=W_d[i0+3*nb]; s3 += dot_q2s_16(q.x, d.x, x0,x1,x2,x3, xlo) + dot_q2s_16(q.y, d.y, x4v,x5,x6,x7, xhi); }
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        if (h0) Y[row0] = s0; if (h1) Y[row0+1] = s1; if (h2) Y[row0+2] = s2; if (h3) Y[row0+3] = s3;
    }
}

static inline void load_q2_tile_8x32(
    device const uint2* W_qs, device const half2* W_d,
    uint row_base, uint M, uint nb, uint ib, ushort lane,
    threadgroup half* sh_W)
{
    uint r = lane >> 2, c = lane & 3u;
    uint rr = min(row_base + r, M - 1);
    uint64_t idx = uint64_t(rr) * nb + ib;
    uint2 q = W_qs[idx]; half2 d = W_d[idx];
    uint32_t qw = (c < 2u) ? q.x : q.y;
    half dd = (c < 2u) ? d.x : d.y;
    uchar4 a = as_type<uchar4>(qw);
    if ((c & 1u) == 0u) {
        *(threadgroup half4*)(sh_W + r * 32 + (c >> 1) * 16 + 0) = (half4(a & 3u) - 1.5h) * dd;
        *(threadgroup half4*)(sh_W + r * 32 + (c >> 1) * 16 + 4) = (half4((a >> 2) & 3u) - 1.5h) * dd;
    } else {
        *(threadgroup half4*)(sh_W + r * 32 + (c >> 1) * 16 + 8)  = (half4((a >> 4) & 3u) - 1.5h) * dd;
        *(threadgroup half4*)(sh_W + r * 32 + (c >> 1) * 16 + 12) = (half4(a >> 6) - 1.5h) * dd;
    }
}

kernel void k_fused_qkv_q2_mma(
    device const uint2*      W_qs_base [[buffer(0)]],
    device const half2*      W_d_base  [[buffer(1)]],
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
    device const uint2* W_qs = W_qs_base + p.w_off[mat];
    device const half2* W_d  = W_d_base  + p.w_off[mat];
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * p.K;

    threadgroup half  sh_W[4][256];
    threadgroup half  sh_X[4][256];
    threadgroup float sh_C[4][64];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) sh_X[sg][lane * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib = 0; ib < nb; ++ib) {
        load_q2_tile_8x32(W_qs, W_d, row_base, M_mat, nb, ib, lane, &sh_W[sg][0]);
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * p.K + k_idx]);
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
        if (b < FC_B && row_base + r < M_mat) Y[uint64_t(b) * M_mat + row_base + r] = sh_C[sg][e];
    }
}

kernel void k_gemm_q2_mma(
    device const uint2* W_qs [[buffer(0)]],
    device const half2* W_d  [[buffer(1)]],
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
    #pragma unroll
    for (uint j = 0; j < 8; ++j) sh_X[sg][lane * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib = 0; ib < nb; ++ib) {
        load_q2_tile_8x32(W_qs, W_d, row_base, p.M, nb, ib, lane, &sh_W[sg][0]);
        uint k_idx = ib * 32 + lane;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) sh_X[sg][lane * 8 + bt] = half(X[uint64_t(bt) * p.K + k_idx]);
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
        if (b < FC_B && row_base + r < p.M) Y[uint64_t(b) * p.M + row_base + r] = sh_C[sg][e];
    }
}
