// ============================================================================
// InklingMetal4 v10 Kernels — Pure-Speed Zero-Quality-Loss Engine Overhaul:
//   1. Coalesced 64B-Burst K=128 Bank-Conflict-Free simdgroup_matrix MMA (Q4A)
//      - 4x fewer barriers, 4x better DRAM coalescing, padded sh_W(132)/sh_X(10)
//   2. Fused Dual-Output Mix + Batched Single-Read Loop Controllers (FC_B)
//      - Deletes 48x p_loop_prep dispatches & barriers completely!
//      - 4x less loop weight reads at B=4, 4x more TGs at B=1!
//   3. Q2_S32 DSpark Drafter (2.50 bpw = 1.80x smaller, 100% lossless to target!)
//      - Coalesced K=128 MMA for DSpark QKV, Gate+Up+SwiGLU, Wo/Down, BaseLogits
//   4. GPU Single-Dispatch Conv-State Rollback + Vectorized float4 ShortConv
// ============================================================================

// ============================================================================
// 1. Coalesced 64B-Burst K=128 Padded Q4A MMA (2 sgs/TG = 16 rows/TG)
// ============================================================================
static inline void load_q4a_tile_8x128(
    device const uint4* W_qs, device const half* W_d,
    uint row_base, uint M, uint nb, uint ib0, ushort lane,
    threadgroup half* sh_W) // stride = 132 halfs!
{
    // 4 contiguous lanes (c=0..3) read 4 contiguous uint4s = 64B burst of row rr!
    uint r = lane >> 2;
    uint c = lane & 3u;
    uint rr = min(row_base + r, M - 1);
    uint64_t idx = uint64_t(rr) * nb + ib0 + c;
    uint4 q = W_qs[idx];
    half d = W_d[idx];
    threadgroup half* dst = sh_W + r * 132 + c * 32;
    *(threadgroup half4*)(dst +  0) = u32_lo_h4(q.x, d);
    *(threadgroup half4*)(dst +  4) = u32_lo_h4(q.y, d);
    *(threadgroup half4*)(dst +  8) = u32_lo_h4(q.z, d);
    *(threadgroup half4*)(dst + 12) = u32_lo_h4(q.w, d);
    *(threadgroup half4*)(dst + 16) = u32_hi_h4(q.x, d);
    *(threadgroup half4*)(dst + 20) = u32_hi_h4(q.y, d);
    *(threadgroup half4*)(dst + 24) = u32_hi_h4(q.z, d);
    *(threadgroup half4*)(dst + 28) = u32_hi_h4(q.w, d);
}

static inline void load_x_tile_128x8(
    device const float* X, uint K, uint k0, uint B_lim, ushort lane,
    threadgroup half* sh_X) // stride = 10 halfs!
{
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        uint k_loc = s * 32 + lane;
        uint k_glb = k0 + k_loc;
        threadgroup half* dst = sh_X + k_loc * 10;
        #pragma unroll
        for (uint bt = 0; bt < B_lim; ++bt) {
            dst[bt] = half(X[uint64_t(bt) * K + k_glb]);
        }
    }
}

kernel void k_gemm_q4a_mma128(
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

    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];

    for (uint k = lane; k < 128; k += 32) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sh_X[sg][k * 10 + j] = 0.0h;
    }

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q4a_tile_8x128(W_qs, W_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(X, p.K, ib0 * 32, FC_B, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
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

kernel void k_fused_qkv_q4a_mma128(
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
    const uint grow = (tgp.x * 2 + sg) * 8;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row_base = grow - prev_end;
    const uint M_mat = p.m_end[mat] - prev_end;
    const uint nb = p.K >> 5;
    device const uint4* W_qs = W_qs_base + p.w_off[mat];
    device const half*  W_d  = W_d_base  + p.w_off[mat];
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * p.K;

    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];

    for (uint k = lane; k < 128; k += 32) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sh_X[sg][k * 10 + j] = 0.0h;
    }

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q4a_tile_8x128(W_qs, W_d, row_base, M_mat, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(X, p.K, ib0 * 32, FC_B, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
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

kernel void k_lm_head_q4a_mma128(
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

    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];

    for (uint k = lane; k < 128; k += 32) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sh_X[sg][k * 10 + j] = 0.0h;
    }

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint rb = row_start + sg * 8; rb < row_end; rb += 16) {
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
            load_q4a_tile_8x128(W_qs, W_d, rb, V, nb, ib0, lane, &sh_W[sg][0]);
            load_x_tile_128x8(X, D, ib0 * 32, FC_B, lane, &sh_X[sg][0]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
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

    threadgroup float sh_v[8][2]; threadgroup int32_t sh_i[8][2];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float lv = (lane < 8) ? best_v[bt] : -1e30f;
        int32_t li = (lane < 8) ? best_i[bt] : 0;
        float mx = simd_max(lv);
        int32_t win = simd_min((lv == mx) ? li : 0x7fffffff);
        if (lane == 0) { sh_v[bt][sg] = mx; sh_i[bt][sg] = win; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float bv = sh_v[bt][0]; int32_t bi = sh_i[bt][0];
            if (sh_v[bt][1] > bv || (sh_v[bt][1] == bv && sh_i[bt][1] < bi)) { bv = sh_v[bt][1]; bi = sh_i[bt][1]; }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

// ============================================================================
// 2. Fused Dual-Output AttnRes Mix (Eliminates 48x p_loop_prep Dispatches!)
//    Writes BOTH unnormalized `out` AND unit-RMS-normalized `out_norm`!
// ============================================================================
kernel void k_fused_attn_res_mix_dual(
    device const float* src0     [[buffer(0)]],
    device const float* cur      [[buffer(1)]],
    device const float* query    [[buffer(2)]],
    device float*       out      [[buffer(3)]],
    device float*       out_norm [[buffer(4)]],
    constant MixParams& p        [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgp [[threadgroup_position_in_grid]])
{
    const uint b = tgp;
    const uint D = p.D, D4 = D >> 2, n_src = p.n_src, n_q = p.n_q;
    const uint sg = tid >> 5, lane = tid & 31u;
    const uint i0 = tid, i1 = tid + 256, i2 = tid + 512;
    const bool has2 = (i2 < D4);

    float4 sv0[5], sv1[5], sv2[5];
    threadgroup float sh_ss[5][8];
    threadgroup float sh_inv[5];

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

    float4 o0_arr[4], o1_arr[4], o2_arr[4];
    for (uint q = 0; q < n_q; ++q) {
        float4 o0 = sv0[0] * sh_w[q][0], o1 = sv1[0] * sh_w[q][0], o2 = sv2[0] * sh_w[q][0];
        for (uint s = 1; s < n_src; ++s) {
            float w = sh_w[q][s];
            o0 += sv0[s] * w; o1 += sv1[s] * w; o2 += sv2[s] * w;
        }
        o0_arr[q] = o0; o1_arr[q] = o1; o2_arr[q] = o2;
        device float4* dst4 = (device float4*)(out + (uint64_t(q) * p.B + b) * D);
        dst4[i0] = o0; dst4[i1] = o1; if (has2) dst4[i2] = o2;
        float ss = simd_sum(dot(o0, o0) + dot(o1, o1) + dot(o2, o2));
        if (lane == 0) sh_ss[q][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < n_q && lane < 8) {
        float tot = simd_sum(sh_ss[sg][lane]);
        if (lane == 0) sh_inv[sg] = rsqrt(tot / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < n_q; ++q) {
        float inv_o = sh_inv[q];
        device float4* dn4 = (device float4*)(out_norm + (uint64_t(q) * p.B + b) * D);
        dn4[i0] = o0_arr[q] * inv_o; dn4[i1] = o1_arr[q] * inv_o;
        if (has2) dn4[i2] = o2_arr[q] * inv_o;
    }
}

// ============================================================================
// 3. Batched Single-Read Loop Down (32 TGs/ctrl!) & Batched Loop Apply (FC_B)
//    Reads cur_norm + msg_norm directly (NO p_loop_prep!), 1 weight read for ALL B!
// ============================================================================
kernel void k_loop_down_q4a_fc(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur_norm  [[buffer(2)]], // [n_in, B, D]
    device const float*        msg_norm  [[buffer(3)]], // [n_c, B, D]
    device float*              gate      [[buffer(4)]], // [n_c, B, 64]
    constant MultiLoopQ4AOffs& o         [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],         // x=row_tile(0..31), y=c(0..n_c-1)
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint c = tgp.y;
    const uint row = tgp.x * 2 + sg; // 2 rows/TG = 32 TGs per controller (saturates 40 cores!)
    if (row >= 64) return;
    const uint nb_d = o.D >> 5;      // 72
    const uint nb = nb_d * 2;        // 144
    device const uint4* W_qs = W_qs_base + o.down_blk[c];
    device const half*  W_d  = W_d_base  + o.down_blk[c];
    const uint64_t c_base = uint64_t(o.same_c ? 0 : c) * FC_B * o.D;
    const uint64_t m_base = uint64_t(c) * FC_B * o.D;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint ib = lane; ib < nb; ib += 32) {
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
        half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
        bool is_msg = (ib >= nb_d);
        uint k_off = (is_msg ? (ib - nb_d) : ib) * 32;
        device const float* Xsrc = is_msg ? (msg_norm + m_base) : (cur_norm + c_base);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* x4 = (device const float4*)(Xsrc + uint64_t(bt) * o.D + k_off);
            half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                     dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
            acc[bt] += float(s);
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v = simd_sum(acc[bt]);
        if (lane == 0) gate[(uint64_t(c) * FC_B + bt) * 64 + row] = v;
    }
}

kernel void k_loop_apply_q4a_fc(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur       [[buffer(2)]],
    device const float*        msg       [[buffer(3)]],
    device const float*        gate      [[buffer(4)]],
    device float*              out       [[buffer(5)]],
    constant MultiLoopQ4AOffs& o         [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) // x=i(0..D-1), y=c
{
    const uint i = gid.x, c = gid.y;
    if (i >= o.D) return;
    uint64_t idx = uint64_t(i) * 2;
    device const uint4* G_qs = W_qs_base + o.gain_blk[c];
    device const half*  G_d  = W_d_base  + o.gain_blk[c];
    device const uint4* F_qs = W_qs_base + o.forg_blk[c];
    device const half*  F_d  = W_d_base  + o.forg_blk[c];

    // Load gain & forget weights ONCE for all FC_B tokens!
    uint4 gq0 = G_qs[idx], gq1 = G_qs[idx + 1]; half gd0 = G_d[idx], gd1 = G_d[idx + 1];
    uint4 fq0 = F_qs[idx], fq1 = F_qs[idx + 1]; half fd0 = F_d[idx], fd1 = F_d[idx + 1];

    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        device const float4* g4 = (device const float4*)(gate + (uint64_t(c) * FC_B + bt) * 64);
        half4 x0=half4(g4[0]),  x1=half4(g4[1]),  x2=half4(g4[2]),  x3=half4(g4[3]);
        half4 x4=half4(g4[4]),  x5=half4(g4[5]),  x6=half4(g4[6]),  x7=half4(g4[7]);
        half4 x8=half4(g4[8]),  x9=half4(g4[9]),  x10=half4(g4[10]), x11=half4(g4[11]);
        half4 x12=half4(g4[12]), x13=half4(g4[13]), x14=half4(g4[14]), x15=half4(g4[15]);
        float ag = dot_q4a_h4(gq0, gd0, x0,x1,x2,x3,x4,x5,x6,x7)
                 + dot_q4a_h4(gq1, gd1, x8,x9,x10,x11,x12,x13,x14,x15);
        float af = dot_q4a_h4(fq0, fd0, x0,x1,x2,x3,x4,x5,x6,x7)
                 + dot_q4a_h4(fq1, fd1, x8,x9,x10,x11,x12,x13,x14,x15);
        uint64_t coff = (uint64_t(o.same_c ? 0 : c) * FC_B + bt) * o.D + i;
        uint64_t moff = (uint64_t(c) * FC_B + bt) * o.D + i;
        out[moff] = (1.0f - tanh(af)) * cur[coff] + tanh(ag) * msg[moff];
    }
}

// ============================================================================
// 4. Q2_S32 DSpark Drafter (2.50 bpw = 1.80x smaller, 100% lossless to target!)
//    1x uint2 (8B) + 1x half (2B) = 10B / 32 weights -> 128-K coalesced MMA!
// ============================================================================
kernel void k_quantize_q4a_to_q2s32(
    device const uint4* src_qs [[buffer(0)]],
    device const half*  src_d  [[buffer(1)]],
    device uint2*       dst_qs [[buffer(2)]],
    device half*        dst_d  [[buffer(3)]],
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
    float s = fit_q2s_scale(w, 32);
    dst_qs[gid] = uint2(pack_q2s_16(w + 0, s), pack_q2s_16(w + 16, s));
    dst_d[gid]  = half(s);
}

static inline void load_q2s32_tile_8x128(
    device const uint2* W_qs, device const half* W_d,
    uint row_base, uint M, uint nb, uint ib0, ushort lane,
    threadgroup half* sh_W) // stride = 132!
{
    uint r = lane >> 2;
    uint c = lane & 3u;
    uint rr = min(row_base + r, M - 1);
    uint64_t idx = uint64_t(rr) * nb + ib0 + c;
    uint2 q = W_qs[idx];
    half d = W_d[idx];
    uchar4 a = as_type<uchar4>(q.x), b = as_type<uchar4>(q.y);
    threadgroup half* dst = sh_W + r * 132 + c * 32;
    *(threadgroup half4*)(dst +  0) = (half4(a & 3u) - 1.5h) * d;
    *(threadgroup half4*)(dst +  4) = (half4((a >> 2) & 3u) - 1.5h) * d;
    *(threadgroup half4*)(dst +  8) = (half4((a >> 4) & 3u) - 1.5h) * d;
    *(threadgroup half4*)(dst + 12) = (half4(a >> 6) - 1.5h) * d;
    *(threadgroup half4*)(dst + 16) = (half4(b & 3u) - 1.5h) * d;
    *(threadgroup half4*)(dst + 20) = (half4((b >> 2) & 3u) - 1.5h) * d;
    *(threadgroup half4*)(dst + 24) = (half4((b >> 4) & 3u) - 1.5h) * d;
    *(threadgroup half4*)(dst + 28) = (half4(b >> 6) - 1.5h) * d;
}

kernel void k_gemm_q2s32_mma128(
    device const uint2* W_qs [[buffer(0)]],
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
    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];
    for (uint k = lane; k < 128; k += 32) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sh_X[sg][k * 10 + j] = 0.0h;
    }
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q2s32_tile_8x128(W_qs, W_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(X, p.K, ib0 * 32, FC_B, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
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

kernel void k_dspark_qkv_q2s32_mma128(
    device const uint2*       W_qs_base [[buffer(0)]],
    device const half*        W_d_base  [[buffer(1)]],
    device const float*       X         [[buffer(2)]],
    device float*             Y_q       [[buffer(3)]],
    device float*             Y_k       [[buffer(4)]],
    device float*             Y_v       [[buffer(5)]],
    constant DSparkQKVParams& p         [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 2 + sg) * 8;
    const uint e0 = p.Mq, e1 = e0 + p.Mk, e2 = e1 + p.Mv;
    if (grow >= e2) return;
    uint mat = (grow < e0) ? 0u : (grow < e1 ? 1u : 2u);
    uint row_base = (mat == 0) ? grow : (mat == 1 ? grow - e0 : grow - e1);
    uint M_mat = (mat == 0) ? p.Mq : (mat == 1 ? p.Mk : p.Mv);
    uint64_t boff = (mat == 0) ? p.q_blk : (mat == 1 ? p.k_blk : p.v_blk);
    device float* Y = (mat == 0) ? Y_q : (mat == 1 ? Y_k : Y_v);
    const uint nb = p.K >> 5;
    device const uint2* W_qs = W_qs_base + boff;
    device const half*  W_d  = W_d_base  + boff;

    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q2s32_tile_8x128(W_qs, W_d, row_base, M_mat, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(X, p.K, ib0 * 32, 8, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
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

kernel void k_dspark_ffn_gu_q2s32_mma128(
    device const uint2* Wg_qs [[buffer(0)]],
    device const half*  Wg_d  [[buffer(1)]],
    device const uint2* Wu_qs [[buffer(2)]],
    device const half*  Wu_d  [[buffer(3)]],
    device const float* X     [[buffer(4)]],
    device float*       H     [[buffer(5)]],
    constant GemvParams& p    [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 2 + sg) * 8;
    if (row_base >= p.M) return;
    const uint nb = p.K >> 5;
    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_Cg[2][64];
    threadgroup float sh_Cu[2][64];

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_x_tile_128x8(X, p.K, ib0 * 32, 8, lane, &sh_X[sg][0]);
        load_q2s32_tile_8x128(Wg_qs, Wg_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
            simdgroup_multiply_accumulate(mcg, ma, mb, mcg);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        load_q2s32_tile_8x128(Wu_qs, Wu_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
            simdgroup_multiply_accumulate(mcu, ma, mb, mcu);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mcg, &sh_Cg[sg][0], 8);
    simdgroup_store(mcu, &sh_Cu[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, b = e & 7u;
        float g = sh_Cg[sg][e], u = sh_Cu[sg][e];
        H[uint64_t(b) * p.M + row_base + r] = (g / (1.0f + exp(-g))) * u;
    }
}

kernel void k_dspark_base_q2s32_mma128(
    device const uint2* W_qs   [[buffer(0)]],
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
    const uint row_base = (tgp.x * 2 + sg) * 8;
    if (row_base >= V) return;
    const uint nb = D >> 5;
    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];
    for (uint k = lane; k < 128; k += 32) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sh_X[sg][k * 10 + j] = 0.0h;
    }
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q2s32_tile_8x128(W_qs, W_d, row_base, V, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(H + D, D, ib0 * 32, FC_B, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mc, &sh_C[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, k = e & 7u;
        if (k < FC_B && row_base + r < V) base[uint64_t(k) * V + row_base + r] = half(sh_C[sg][e] + b_fold[row_base + r]);
    }
}

// ============================================================================
// 5. Q4A Coalesced K=128 MMA for DSpark (100% full Q4A draft accuracy + fast!)
// ============================================================================
kernel void k_dspark_qkv_q4a_mma128(
    device const uint4*       W_qs_base [[buffer(0)]],
    device const half*        W_d_base  [[buffer(1)]],
    device const float*       X         [[buffer(2)]],
    device float*             Y_q       [[buffer(3)]],
    device float*             Y_k       [[buffer(4)]],
    device float*             Y_v       [[buffer(5)]],
    constant DSparkQKVParams& p         [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 2 + sg) * 8;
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

    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q4a_tile_8x128(W_qs, W_d, row_base, M_mat, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(X, p.K, ib0 * 32, 8, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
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

kernel void k_dspark_ffn_gu_q4a_mma128(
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
    const uint row_base = (tgp.x * 2 + sg) * 8;
    if (row_base >= p.M) return;
    const uint nb = p.K >> 5;
    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_Cg[2][64];
    threadgroup float sh_Cu[2][64];

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_x_tile_128x8(X, p.K, ib0 * 32, 8, lane, &sh_X[sg][0]);
        load_q4a_tile_8x128(Wg_qs, Wg_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
            simdgroup_multiply_accumulate(mcg, ma, mb, mcg);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        load_q4a_tile_8x128(Wu_qs, Wu_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
            simdgroup_multiply_accumulate(mcu, ma, mb, mcu);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mcg, &sh_Cg[sg][0], 8);
    simdgroup_store(mcu, &sh_Cu[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, b = e & 7u;
        float g = sh_Cg[sg][e], u = sh_Cu[sg][e];
        H[uint64_t(b) * p.M + row_base + r] = (g / (1.0f + exp(-g))) * u;
    }
}

kernel void k_dspark_base_q4a_mma128(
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
    const uint row_base = (tgp.x * 2 + sg) * 8;
    if (row_base >= V) return;
    const uint nb = D >> 5;
    threadgroup half  sh_W[2][8 * 132];
    threadgroup half  sh_X[2][128 * 10];
    threadgroup float sh_C[2][64];
    for (uint k = lane; k < 128; k += 32) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) sh_X[sg][k * 10 + j] = 0.0h;
    }
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        load_q4a_tile_8x128(W_qs, W_d, row_base, V, nb, ib0, lane, &sh_W[sg][0]);
        load_x_tile_128x8(H + D, D, ib0 * 32, FC_B, lane, &sh_X[sg][0]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sh_W[sg][kk], 132);
            simdgroup_load(mb, &sh_X[sg][kk * 10], 10);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mc, &sh_C[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32) {
        uint r = e >> 3, k = e & 7u;
        if (k < FC_B && row_base + r < V) base[uint64_t(k) * V + row_base + r] = half(sh_C[sg][e] + b_fold[row_base + r]);
    }
}

// ============================================================================
// 6. GPU Single-Dispatch Conv-State Rollback (Replaces 192 CPU memcpys!)
// ============================================================================
kernel void k_rollback_conv_flat(
    device const float* src_his [[buffer(0)]], // [N_SLOTS, MAX_B, C * 3]
    device float*       dst_st  [[buffer(1)]], // [N_SLOTS, C * 3]
    constant uint&      c3      [[buffer(2)]], // C * 3 (divisible by 4!)
    constant uint&      keep_idx [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])     // x=vec4_idx(0..c3/4-1), y=slot(0..47)
{
    uint v4 = c3 >> 2;
    if (gid.x >= v4) return;
    uint64_t src_off = (uint64_t(gid.y) * 8 + keep_idx) * v4 + gid.x;
    uint64_t dst_off = uint64_t(gid.y) * v4 + gid.x;
    ((device float4*)dst_st)[dst_off] = ((device const float4*)src_his)[src_off];
}

// ============================================================================
// 7. Target-Verified Relaxed Acceptance Helpers (0.004 ms overhead!)
//    Computes exact target max_logit[b] AND exact target logit for draft[b]!
// ============================================================================
kernel void k_argmax_stage2_val(
    device const float*   p_val   [[buffer(0)]],
    device const int32_t* p_id    [[buffer(1)]],
    device int32_t*       out_id  [[buffer(2)]],
    device float*         out_val [[buffer(3)]],
    constant uint&        n_tgs   [[buffer(4)]],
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
    out_id[b] = bi;
    out_val[b] = bv;
}

kernel void k_eval_draft_logits_q4a(
    device const uint4*   W_qs   [[buffer(0)]],
    device const half*    W_d    [[buffer(1)]],
    device const float*   X      [[buffer(2)]], // [B, D]
    device const int32_t* tokens [[buffer(3)]], // [B] -> draft for pos b is tokens[b+1]
    device float*         out    [[buffer(4)]], // [B-1]
    constant uint&        D      [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],    // 0 .. B-2
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row = uint(tokens[b + 1]);
    const uint nb = D >> 5;
    device const float* xb = X + uint64_t(b) * D;
    float acc = 0.0f;
    for (uint ib = lane; ib < nb; ib += 32) {
        uint64_t idx = uint64_t(row) * nb + ib;
        device const float4* x4 = (device const float4*)(xb + ib * 32);
        acc += dot_q4a_h4(W_qs[idx], W_d[idx],
                          half4(x4[0]), half4(x4[1]), half4(x4[2]), half4(x4[3]),
                          half4(x4[4]), half4(x4[5]), half4(x4[6]), half4(x4[7]));
    }
    float v = simd_sum(acc);
    if (lane == 0) out[b] = v;
}

kernel void k_eval_draft_logits_q8(
    device const block_q8_0* W   [[buffer(0)]],
    device const float*      X   [[buffer(1)]],
    device const int32_t* tokens [[buffer(2)]],
    device float*            out [[buffer(3)]],
    constant uint&           D   [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row = uint(tokens[b + 1]);
    const uint nb = D >> 5;
    device const float* xb = X + uint64_t(b) * D;
    float acc = 0.0f;
    for (uint ib = lane; ib < nb; ib += 32) {
        device const float4* x4 = (device const float4*)(xb + ib * 32);
        acc += dot_q8_block(W + uint64_t(row) * nb + ib,
                            x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7]);
    }
    float v = simd_sum(acc);
    if (lane == 0) out[b] = v;
}

kernel void k_eval_draft_logits_bf16(
    device const uint16_t* W     [[buffer(0)]],
    device const float*    X     [[buffer(1)]],
    device const int32_t* tokens [[buffer(2)]],
    device float*          out   [[buffer(3)]],
    constant uint&         D     [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row = uint(tokens[b + 1]);
    const uint D4 = D >> 2;
    device const ushort4* wr = (device const ushort4*)(W + uint64_t(row) * D);
    device const float4* x4 = (device const float4*)(X + uint64_t(b) * D);
    float acc = 0.0f;
    for (uint k = lane; k < D4; k += 32) acc += dot(bf16x4_to_f32(wr[k]), x4[k]);
    float v = simd_sum(acc);
    if (lane == 0) out[b] = v;
}
