// ============================================================================
// Inkling-2-Mini v15.5: Hardware 8x16 2-Tile MMA Kernels (B = 9..16) + DSpark Fusion
//   1. k_gemv_q4a_mma4sg_b16      : Reads Wo / DSpark W ONCE for B=9..16!
//   2. k_fused_qkv_q4a_mma4sg_b16 : Reads QKV W ONCE for B=9..16!
//   3. k_lm_head_q4a_mma4sg_b16   : Reads 260 MB LM Head ONCE for B=9..16!
//   4. k_add_rms_multi            : Fused residual add + RMSNorm for DSpark (-6 dispatches!)
// ============================================================================

// 1. 2-Tile 8x16 Hardware MMA for Q4A GEMM (B = 9..16, reads W ONCE!)
kernel void k_gemv_q4a_mma4sg_b16(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=(M+31)/32
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4u + sg) * 8u;
    const bool valid_sg = (row_base < p.M);
    const uint nb = p.K >> 5;

    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X0[128 * 8];
    threadgroup half sh_X1[128 * 8];

    #pragma unroll
    for (uint j = FC_B - 8; j < 8; ++j) sh_X1[tid * 8 + j] = 0.0h;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32u + tid;
        #pragma unroll
        for (uint bt = 0; bt < 8; ++bt) {
            sh_X0[tid * 8u + bt] = half(X[uint64_t(bt) * p.K + k_glb]);
        }
        #pragma unroll
        for (uint bt = 8; bt < FC_B; ++bt) {
            sh_X1[tid * 8u + (bt - 8)] = half(X[uint64_t(bt) * p.K + k_glb]);
        }
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma,  &sh_W[sg][kk], 132);
                simdgroup_load(mb0, &sh_X0[kk * 8], 8);
                simdgroup_load(mb1, &sh_X1[kk * 8], 8);
                simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
                simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc0, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            uint r = e >> 3, b = e & 7u;
            if (row_base + r < p.M) Y[uint64_t(b) * p.M + row_base + r] = sh_C[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc1, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            uint r = e >> 3, b = 8u + (e & 7u);
            if (b < FC_B && row_base + r < p.M) Y[uint64_t(b) * p.M + row_base + r] = sh_C[e];
        }
    }
}

// 2. 2-Tile 8x16 Hardware MMA for Fused QKV Q4A (B = 9..16, reads W ONCE!)
kernel void k_fused_qkv_q4a_mma4sg_b16(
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
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 4u + sg) * 8u;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    const bool valid_sg = (mat < p.n_mats);
    const uint row_base = valid_sg ? (grow - prev_end) : 0;
    const uint M_mat = valid_sg ? (p.m_end[mat] - prev_end) : 8;
    const uint nb = p.K >> 5;
    device const uint4* W_qs = valid_sg ? (W_qs_base + p.w_off[mat]) : W_qs_base;
    device const half*  W_d  = valid_sg ? (W_d_base  + p.w_off[mat]) : W_d_base;

    uint mat0 = 0;
    uint grow0 = tgp.x * 32u;
    while (mat0 < p.n_mats && grow0 >= p.m_end[mat0]) mat0++;
    if (mat0 >= p.n_mats) return;
    device const float* X = X_base + uint64_t(p.x_idx[mat0]) * FC_B * p.K;

    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X0[128 * 8];
    threadgroup half sh_X1[128 * 8];

    #pragma unroll
    for (uint j = FC_B - 8; j < 8; ++j) sh_X1[tid * 8 + j] = 0.0h;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32u + tid;
        #pragma unroll
        for (uint bt = 0; bt < 8; ++bt) {
            sh_X0[tid * 8u + bt] = half(X[uint64_t(bt) * p.K + k_glb]);
        }
        #pragma unroll
        for (uint bt = 8; bt < FC_B; ++bt) {
            sh_X1[tid * 8u + (bt - 8)] = half(X[uint64_t(bt) * p.K + k_glb]);
        }
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, M_mat, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma,  &sh_W[sg][kk], 132);
                simdgroup_load(mb0, &sh_X0[kk * 8], 8);
                simdgroup_load(mb1, &sh_X1[kk * 8], 8);
                simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
                simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_k :
                          (mat==4)?Y_v : ((p.n_mats==6) ? Y_sink : (mat==5)?Y_dk : (mat==6)?Y_dv : Y_sink);
        simdgroup_store(mc0, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            uint r = e >> 3, b = e & 7u;
            if (row_base + r < M_mat) Y[uint64_t(b) * M_mat + row_base + r] = sh_C[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(mc1, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            uint r = e >> 3, b = 8u + (e & 7u);
            if (b < FC_B && row_base + r < M_mat) Y[uint64_t(b) * M_mat + row_base + r] = sh_C[e];
        }
    }
}

// 3. 2-Tile 8x16 Hardware MMA for Target LM Head Q4A (B = 9..16, reads 260 MB ONCE!)
kernel void k_lm_head_q4a_mma4sg_b16(
    device const uint4* W_qs  [[buffer(0)]],
    device const half*  W_d   [[buffer(1)]],
    device const float* X     [[buffer(2)]],
    device float*       p_val [[buffer(3)]],
    device int32_t*     p_id  [[buffer(4)]],
    constant uint&      V     [[buffer(5)]],
    constant uint&      D     [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint nb = D >> 5;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X0[128 * 8];
    threadgroup half sh_X1[128 * 8];

    #pragma unroll
    for (uint j = FC_B - 8; j < 8; ++j) sh_X1[tid * 8 + j] = 0.0h;

    float best_v[16]; int32_t best_i[16];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint rblk = row_start; rblk < row_end; rblk += 32) {
        uint rb = rblk + sg * 8;
        bool valid_sg = (rb < row_end);
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
            uint k_glb = ib0 * 32u + tid;
            #pragma unroll
            for (uint bt = 0; bt < 8; ++bt) {
                sh_X0[tid * 8u + bt] = half(X[uint64_t(bt) * D + k_glb]);
            }
            #pragma unroll
            for (uint bt = 8; bt < FC_B; ++bt) {
                sh_X1[tid * 8u + (bt - 8)] = half(X[uint64_t(bt) * D + k_glb]);
            }
            if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, rb, V, nb, ib0, lane, &sh_W[sg][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_sg) {
                #pragma unroll
                for (uint kk = 0; kk < 128; kk += 8) {
                    simdgroup_half8x8 ma, mb0, mb1;
                    simdgroup_load(ma,  &sh_W[sg][kk], 132);
                    simdgroup_load(mb0, &sh_X0[kk * 8], 8);
                    simdgroup_load(mb1, &sh_X1[kk * 8], 8);
                    simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
                    simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid_sg) {
            threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
            simdgroup_store(mc0, sh_C, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8 && rb + lane < row_end) {
                #pragma unroll
                for (uint bt = 0; bt < 8; ++bt) {
                    float v = sh_C[lane * 8 + bt];
                    if (v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(rb + lane); }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(mc1, sh_C, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8 && rb + lane < row_end) {
                #pragma unroll
                for (uint bt = 8; bt < FC_B; ++bt) {
                    float v = sh_C[lane * 8 + (bt - 8)];
                    if (v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(rb + lane); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float*   sh_v = (threadgroup float*)(&sh_W[0][0]);
    threadgroup int32_t* sh_i = (threadgroup int32_t*)(&sh_W[1][0]);
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float lv = (lane < 8) ? best_v[bt] : -1e30f;
        int32_t li = (lane < 8) ? best_i[bt] : 0;
        float mx = simd_max(lv);
        int32_t win = simd_min((lv == mx) ? li : 0x7fffffff);
        if (lane == 0) { sh_v[bt * 4 + sg] = mx; sh_i[bt * 4 + sg] = win; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float bv = sh_v[bt * 4 + 0]; int32_t bi = sh_i[bt * 4 + 0];
            for (uint s = 1; s < 4; ++s) {
                float sv = sh_v[bt * 4 + s]; int32_t si = sh_i[bt * 4 + s];
                if (sv > bv || (sv == bv && si < bi)) { bv = sv; bi = si; }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x]  = bi;
        }
    }
}

// 4. Fused Residual Add + RMSNorm (for DSpark: eliminates 6 dispatches & 6 round-trips/step!)
kernel void k_add_rms_multi(
    device float*       x      [[buffer(0)]],
    device const float* add    [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float*       xn     [[buffer(3)]],
    constant uint&      D      [[buffer(4)]],
    constant float&     eps    [[buffer(5)]],
    uint  bt   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint64_t base = uint64_t(bt) * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = x[base + i] + add[base + i];
        x[base + i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sh_ss[8];
    if (lane == 0) sh_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sh_ss[0]+sh_ss[1]+sh_ss[2]+sh_ss[3]+sh_ss[4]+sh_ss[5]+sh_ss[6]+sh_ss[7];
        sh_ss[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh_ss[0];
    for (uint i = tid; i < D; i += 256u) {
        xn[base + i] = x[base + i] * inv * norm_w[i];
    }
}
