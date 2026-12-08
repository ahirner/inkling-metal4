// ============================================================================
// InklingMetal4 v11.1 Kernels — 384-Thread/Core Shared-X 4-sg MMA128 + uint2 Q2_S MoE
//   1. 4-sg (128-thread, 32-row/TG) Shared-X MMA128 (<=10,368 B SMEM -> 3 TGs/core =
//      12 simdgroups/core = 2x occupancy + 4x fewer X loads, coalesced 512B X bursts!)
//   2. Shared-X 4-sg MMA128 for DSpark (QKV, FFN Gate+Up+SwiGLU, BaseLogits)
//   3. 64-bit uint2 Coalesced Zero-Spill Q2_S MoE (Gate+Up & Down, B=1 & Dedup)
//      + Direct Dispatch (eliminates 96x indirect command buffer stalls)
//   4. Hoisted-Unpack Batched Loop Apply (FC_B)
// ============================================================================

static inline void load_q4a_tile_8x128_p132(
    device const uint4* W_qs, device const half* W_d,
    uint row_base, uint M, uint nb, uint ib0, ushort lane,
    threadgroup half* sh_W) // stride = 132 halfs (8B aligned for half4 + ZERO bank conflicts!)
{
    uint r = lane >> 2;
    uint c = lane & 3u;
    uint rr = min(row_base + r, M - 1);
    uint64_t idx = uint64_t(rr) * nb + ib0 + c;
    uint4 q = W_qs[idx];
    half  d = W_d[idx];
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

// ============================================================================
// 1. 4-sg Shared-X MMA128 for Target Wo, Fused QKV, and LM Head (128 threads/TG)
// ============================================================================
kernel void k_gemm_q4a_mma4sg(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4 + sg) * 8;
    const bool valid_sg = (row_base < p.M);
    const uint nb = p.K >> 5;

    threadgroup half sh_W[4][8 * 132]; // 8,320 B
    threadgroup half sh_X[128 * 8];    // 2,048 B -> Total = 10,368 B (3 TGs/core!)

    // Zero unused batch columns once
    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) sh_X[tid * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32 + tid;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            sh_X[tid * 8 + bt] = half(X[uint64_t(bt) * p.K + k_glb]);
        }
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, b = e & 7u;
            if (b < FC_B && row_base + r < p.M) Y[uint64_t(b) * p.M + row_base + r] = sh_C[e];
        }
    }
}

// 2-sg (64-thread, 16-row/TG) Shared-X MMA128: ONLY 6,144 B SMEM -> 5 TGs/core = 10 sgs/core!
// Ideal for Wo (M=2304 -> 144 TGs, zero 40-core wave tail!) and LM Head!
kernel void k_gemm_q4a_mma2sg(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 2 + sg) * 8;
    const bool valid_sg = (row_base < p.M);
    const uint nb = p.K >> 5;

    threadgroup half sh_W[2][8 * 132]; // 4,224 B
    threadgroup half sh_X[128 * 12];   // 3,072 B -> Total = 7,296 B (4 TGs/core, ZERO bank conflicts!)

    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) {
        sh_X[tid * 12 + j] = 0.0h;
        sh_X[(tid + 64) * 12 + j] = 0.0h;
    }

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k0 = ib0 * 32 + tid;
        uint k1 = k0 + 64;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            uint64_t xb = uint64_t(bt) * p.K;
            sh_X[tid * 12 + bt]        = half(X[xb + k0]);
            sh_X[(tid + 64) * 12 + bt] = half(X[xb + k1]);
        }
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 12], 12);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, b = e & 7u;
            if (b < FC_B && row_base + r < p.M) Y[uint64_t(b) * p.M + row_base + r] = sh_C[e];
        }
    }
}

kernel void k_lm_head_q4a_mma2sg(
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

    threadgroup half sh_W[2][8 * 132]; // 4,224 B
    threadgroup half sh_X[128 * 12];   // 3,072 B -> Total = 7,296 B (4 TGs/core, ZERO bank conflicts!)

    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) {
        sh_X[tid * 12 + j] = 0.0h;
        sh_X[(tid + 64) * 12 + j] = 0.0h;
    }

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint rblk = row_start; rblk < row_end; rblk += 16) {
        uint rb = rblk + sg * 8;
        bool valid_sg = (rb < row_end);
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
            uint k0 = ib0 * 32 + tid;
            uint k1 = k0 + 64;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                uint64_t xb = uint64_t(bt) * D;
                sh_X[tid * 12 + bt]        = half(X[xb + k0]);
                sh_X[(tid + 64) * 12 + bt] = half(X[xb + k1]);
            }
            if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, rb, V, nb, ib0, lane, &sh_W[sg][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_sg) {
                #pragma unroll
                for (uint kk = 0; kk < 128; kk += 8) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &sh_W[sg][kk], 132);
                    simdgroup_load(mb, &sh_X[kk * 12], 12);
                    simdgroup_multiply_accumulate(mc, ma, mb, mc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid_sg) {
            threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
            simdgroup_store(mc, sh_C, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8 && rb + lane < row_end) {
                #pragma unroll
                for (uint bt = 0; bt < FC_B; ++bt) {
                    float v = sh_C[lane * 8 + bt];
                    if (v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(rb + lane); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sh_v = (threadgroup float*)(&sh_W[0][0]);
    threadgroup int32_t* sh_i = (threadgroup int32_t*)(&sh_W[1][0]);
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float lv = (lane < 8) ? best_v[bt] : -1e30f;
        int32_t li = (lane < 8) ? best_i[bt] : 0;
        float mx = simd_max(lv);
        int32_t win = simd_min((lv == mx) ? li : 0x7fffffff);
        if (lane == 0) { sh_v[bt * 2 + sg] = mx; sh_i[bt * 2 + sg] = win; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float bv = sh_v[bt * 2 + 0]; int32_t bi = sh_i[bt * 2 + 0];
            float sv = sh_v[bt * 2 + 1]; int32_t si = sh_i[bt * 2 + 1];
            if (sv > bv || (sv == bv && si < bi)) { bv = sv; bi = si; }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

// Note: host puts wsink (24 rows) LAST so EVERY 32-row TG has 100% uniform x_idx!
kernel void k_fused_qkv_q4a_mma4sg(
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
    const uint grow = (tgp.x * 4 + sg) * 8;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    const bool valid_sg = (mat < p.n_mats);
    const uint row_base = valid_sg ? (grow - prev_end) : 0;
    const uint M_mat = valid_sg ? (p.m_end[mat] - prev_end) : 8;
    const uint nb = p.K >> 5;
    device const uint4* W_qs = valid_sg ? (W_qs_base + p.w_off[mat]) : W_qs_base;
    device const half*  W_d  = valid_sg ? (W_d_base  + p.w_off[mat]) : W_d_base;

    // All 4 sgs in a TG share the same x_idx (use sg 0's mat!)
    uint mat0 = 0;
    uint grow0 = tgp.x * 32;
    while (mat0 < p.n_mats && grow0 >= p.m_end[mat0]) mat0++;
    if (mat0 >= p.n_mats) return;
    device const float* X = X_base + uint64_t(p.x_idx[mat0]) * FC_B * p.K;

    threadgroup half sh_W[4][8 * 132]; // 8,320 B
    threadgroup half sh_X[128 * 8];    // 2,048 B -> Total = 10,368 B (3 TGs/core!)

    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) sh_X[tid * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32 + tid;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            sh_X[tid * 8 + bt] = half(X[uint64_t(bt) * p.K + k_glb]);
        }
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, M_mat, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Note: mat ordering in v11 puts wsink at index 5 (SWA) or 7 (full)!
        // Host passes mat->output mapping via order: 0=q,1=gate,2=r,3=k,4=v,5=dk/sink,6=dv,7=sink
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_k :
                          (mat==4)?Y_v : ((p.n_mats==6) ? Y_sink : (mat==5)?Y_dk : (mat==6)?Y_dv : Y_sink);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, b = e & 7u;
            if (b < FC_B && row_base + r < M_mat) Y[uint64_t(b) * M_mat + row_base + r] = sh_C[e];
        }
    }
}

kernel void k_lm_head_q4a_mma4sg(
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

    threadgroup half sh_W[4][8 * 132]; // 8,320 B
    threadgroup half sh_X[128 * 8];    // 2,048 B -> Total = 10,368 B (3 TGs/core!)

    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) sh_X[tid * 8 + j] = 0.0h;

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint rblk = row_start; rblk < row_end; rblk += 32) {
        uint rb = rblk + sg * 8;
        bool valid_sg = (rb < row_end);
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
            uint k_glb = ib0 * 32 + tid;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                sh_X[tid * 8 + bt] = half(X[uint64_t(bt) * D + k_glb]);
            }
            if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, rb, V, nb, ib0, lane, &sh_W[sg][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_sg) {
                #pragma unroll
                for (uint kk = 0; kk < 128; kk += 8) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &sh_W[sg][kk], 132);
                    simdgroup_load(mb, &sh_X[kk * 8], 8);
                    simdgroup_multiply_accumulate(mc, ma, mb, mc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid_sg) {
            threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
            simdgroup_store(mc, sh_C, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8 && rb + lane < row_end) {
                #pragma unroll
                for (uint bt = 0; bt < FC_B; ++bt) {
                    float v = sh_C[lane * 8 + bt];
                    if (v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(rb + lane); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sh_v = (threadgroup float*)(&sh_W[0][0]);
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
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

// ============================================================================
// 2. 4-sg Shared-X MMA128 for DSpark (QKV, FFN Gate+Up+SwiGLU, BaseLogits)
// ============================================================================
kernel void k_dspark_qkv_q4a_mma4sg(
    device const uint4*       W_qs_base [[buffer(0)]],
    device const half*        W_d_base  [[buffer(1)]],
    device const float*       X         [[buffer(2)]],
    device float*             Y_q       [[buffer(3)]],
    device float*             Y_k       [[buffer(4)]],
    device float*             Y_v       [[buffer(5)]],
    constant DSparkQKVParams& p         [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint grow = (tgp.x * 4 + sg) * 8;
    const uint e0 = p.Mq, e1 = e0 + p.Mk, e2 = e1 + p.Mv;
    const bool valid_sg = (grow < e2);
    uint mat = (grow < e0) ? 0u : (grow < e1 ? 1u : 2u);
    uint row_base = (mat == 0) ? grow : (mat == 1 ? grow - e0 : grow - e1);
    uint M_mat = (mat == 0) ? p.Mq : (mat == 1 ? p.Mk : p.Mv);
    uint64_t boff = (mat == 0) ? p.q_blk : (mat == 1 ? p.k_blk : p.v_blk);
    device float* Y = (mat == 0) ? Y_q : (mat == 1 ? Y_k : Y_v);
    const uint nb = p.K >> 5;
    device const uint4* W_qs = W_qs_base + boff;
    device const half*  W_d  = W_d_base  + boff;

    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X[128 * 8];
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32 + tid;
        #pragma unroll
        for (uint bt = 0; bt < 8; ++bt) sh_X[tid * 8 + bt] = half(X[uint64_t(bt) * p.K + k_glb]);
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, M_mat, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, b = e & 7u;
            Y[uint64_t(b) * M_mat + row_base + r] = sh_C[e];
        }
    }
}

kernel void k_dspark_ffn_gu_q4a_mma4sg(
    device const uint4* Wg_qs [[buffer(0)]],
    device const half*  Wg_d  [[buffer(1)]],
    device const uint4* Wu_qs [[buffer(2)]],
    device const half*  Wu_d  [[buffer(3)]],
    device const float* X     [[buffer(4)]],
    device float*       H     [[buffer(5)]],
    constant GemvParams& p    [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4 + sg) * 8;
    const bool valid_sg = (row_base < p.M);
    const uint nb = p.K >> 5;
    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X[128 * 8];

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32 + tid;
        #pragma unroll
        for (uint bt = 0; bt < 8; ++bt) sh_X[tid * 8 + bt] = half(X[uint64_t(bt) * p.K + k_glb]);
        if (valid_sg) load_q4a_tile_8x128_p132(Wg_qs, Wg_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mcg, ma, mb, mcg);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            load_q4a_tile_8x128_p132(Wu_qs, Wu_d, row_base, p.M, nb, ib0, lane, &sh_W[sg][0]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mcu, ma, mb, mcu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_sg) {
        threadgroup float* sh_Cg = (threadgroup float*)(&sh_W[sg][0]);
        threadgroup float* sh_Cu = sh_Cg + 64;
        simdgroup_store(mcg, sh_Cg, 8);
        simdgroup_store(mcu, sh_Cu, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, b = e & 7u;
            float g = sh_Cg[e], u = sh_Cu[e];
            H[uint64_t(b) * p.M + row_base + r] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

kernel void k_dspark_base_q4a_mma4sg(
    device const uint4* W_qs   [[buffer(0)]],
    device const half*  W_d    [[buffer(1)]],
    device const float* H      [[buffer(2)]],
    device const float* b_fold [[buffer(3)]],
    device half*        base   [[buffer(4)]],
    constant uint&      V      [[buffer(5)]],
    constant uint&      D      [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4 + sg) * 8;
    const bool valid_sg = (row_base < V);
    const uint nb = D >> 5;
    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X[128 * 8];
    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) sh_X[tid * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32 + tid;
        #pragma unroll
        for (uint k = 0; k < FC_B; ++k) sh_X[tid * 8 + k] = half(H[uint64_t(k + 1) * D + k_glb]);
        if (valid_sg) load_q4a_tile_8x128_p132(W_qs, W_d, row_base, V, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, k = e & 7u;
            if (k < FC_B && row_base + r < V) base[uint64_t(k) * V + row_base + r] = half(sh_C[e] + b_fold[row_base + r]);
        }
    }
}

// ============================================================================
// 3. 64-bit uint2 Zero-Spill Q2_S MoE (B=1 Down + B=2..8 Dedup GU & Down)
// ============================================================================
kernel void k_moe_dn_par_q2_v11(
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
    const uint row0 = (tgp.x * 4 + sg) * 2;
    if (row0 >= p.D) return;
    const uint nb32 = p.FF >> 5;
    const uint d_shift = p.has_scale;
    const uint nd = (p.FF >> 4) >> d_shift;
    const uint d_off = d_shift ? 0u : 1u;
    device const uint2* Wq = (device const uint2*)(W_qs + uint64_t(eid) * uint64_t(p.D) * (p.FF >> 4));
    device const half*  Wd = W_d + uint64_t(eid) * uint64_t(p.D) * nd;
    device const float* hb = H_in + uint64_t(k_idx) * p.FF;

    float a0 = 0, a1 = 0;
    for (uint ib = lane; ib < nb32; ib += 32) {
        device const float4* h4 = (device const float4*)(hb + ib * 32);
        half4 x0=half4(h4[0]), x1=half4(h4[1]), x2=half4(h4[2]), x3=half4(h4[3]);
        half4 x4v=half4(h4[4]), x5=half4(h4[5]), x6=half4(h4[6]), x7=half4(h4[7]);
        half4 sl = x0 + x1 + x2 + x3, sh = x4v + x5 + x6 + x7;
        half xsum_lo = (sl[0]+sl[1]+sl[2]+sl[3]) * 1.5h;
        half xsum_hi = (sh[0]+sh[1]+sh[2]+sh[3]) * 1.5h;
        uint64_t q0 = uint64_t(row0) * nb32 + ib;
        uint64_t d0 = uint64_t(row0) * nd + (d_shift ? ib : ib * 2);
        uint2 w0 = Wq[q0], w1 = Wq[q0 + nb32];
        a0 += dot_q2s_16(w0.x, Wd[d0], x0,x1,x2,x3, xsum_lo) + dot_q2s_16(w0.y, Wd[d0 + d_off], x4v,x5,x6,x7, xsum_hi);
        a1 += dot_q2s_16(w1.x, Wd[d0 + nd], x0,x1,x2,x3, xsum_lo) + dot_q2s_16(w1.y, Wd[d0 + nd + d_off], x4v,x5,x6,x7, xsum_hi);
    }
    a0 = simd_sum(a0) * w_mult;
    a1 = simd_sum(a1) * w_mult;
    if (lane == 0) {
        device float* yp = Y_part + uint64_t(k_idx) * p.D + row0;
        yp[0] = a0; yp[1] = a1;
    }
}

kernel void k_moe_gu_situ_dedup_q2_v11(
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
    const uint row = tgp.x * 4 + sg;
    if (row >= p.FF) return;
    const int32_t eid = ul->eids[u];
    const uint nt = ul->ntoks[u];
    if (nt == 0) return;
    const uint nb32 = p.D >> 5;
    const uint d_shift = p.has_scale;
    const uint nd = (p.D >> 4) >> d_shift;
    const uint d_off = d_shift ? 0u : 1u;
    device const uint2* Wq = (device const uint2*)(W_qs + uint64_t(eid) * uint64_t(2 * p.FF) * (p.D >> 4));
    device const half*  Wd = W_d + uint64_t(eid) * uint64_t(2 * p.FF) * nd;

    if (nt == 1) {
        uint b0 = ul->tok_b[u][0], k0 = ul->tok_k[u][0];
        device const float* xb = X + uint64_t(b0) * p.D;
        float g0 = 0, u0 = 0;
        for (uint ib = lane; ib < nb32; ib += 32) {
            device const float4* x4 = (device const float4*)(xb + ib * 32);
            half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
            half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
            half4 sl = x0 + x1 + x2 + x3, sh = x4v + x5 + x6 + x7;
            half xsum_lo = (sl[0]+sl[1]+sl[2]+sl[3]) * 1.5h;
            half xsum_hi = (sh[0]+sh[1]+sh[2]+sh[3]) * 1.5h;
            uint64_t gq = uint64_t(row) * nb32 + ib;
            uint64_t uq = uint64_t(p.FF + row) * nb32 + ib;
            uint64_t gd = uint64_t(row) * nd + (d_shift ? ib : ib * 2);
            uint64_t ud = uint64_t(p.FF + row) * nd + (d_shift ? ib : ib * 2);
            uint2 qg = Wq[gq], qu = Wq[uq];
            g0 += dot_q2s_16(qg.x, Wd[gd], x0,x1,x2,x3, xsum_lo) + dot_q2s_16(qg.y, Wd[gd + d_off], x4v,x5,x6,x7, xsum_hi);
            u0 += dot_q2s_16(qu.x, Wd[ud], x0,x1,x2,x3, xsum_lo) + dot_q2s_16(qu.y, Wd[ud + d_off], x4v,x5,x6,x7, xsum_hi);
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        if (lane == 0) {
            H_out[(uint64_t(b0) * 8 + k0) * p.FF + row] =
                (p.situ_beta * tanh(g0 / p.situ_beta) * fast_sigmoid(g0)) *
                (p.situ_lbeta * tanh(u0 / p.situ_lbeta));
        }
        return;
    }

    for (uint t0 = 0; t0 < nt; t0 += 4) {
        uint tc = min(4u, nt - t0);
        uint b0 = ul->tok_b[u][t0 + 0];
        uint b1 = (tc > 1) ? ul->tok_b[u][t0 + 1] : b0;
        uint b2 = (tc > 2) ? ul->tok_b[u][t0 + 2] : b0;
        uint b3 = (tc > 3) ? ul->tok_b[u][t0 + 3] : b0;

        float g0=0,g1=0,g2=0,g3=0, u0=0,u1=0,u2=0,u3=0;
        for (uint ib = lane; ib < nb32; ib += 32) {
            uint64_t gq = uint64_t(row) * nb32 + ib;
            uint64_t uq = uint64_t(p.FF + row) * nb32 + ib;
            uint64_t gd = uint64_t(row) * nd + (d_shift ? ib : ib * 2);
            uint64_t ud = uint64_t(p.FF + row) * nd + (d_shift ? ib : ib * 2);
            uint2 qg = Wq[gq], qu = Wq[uq];
            half dg0 = Wd[gd], dg1 = Wd[gd + d_off];
            half du0 = Wd[ud], du1 = Wd[ud + d_off];

            uchar4 ag0 = as_type<uchar4>(qg.x), au0 = as_type<uchar4>(qu.x);
            half4 wg0=(half4(ag0&3u)-1.5h)*dg0, wg1=(half4((ag0>>2)&3u)-1.5h)*dg0, wg2=(half4((ag0>>4)&3u)-1.5h)*dg0, wg3=(half4(ag0>>6)-1.5h)*dg0;
            half4 wu0=(half4(au0&3u)-1.5h)*du0, wu1=(half4((au0>>2)&3u)-1.5h)*du0, wu2=(half4((au0>>4)&3u)-1.5h)*du0, wu3=(half4(au0>>6)-1.5h)*du0;

            uint off = ib * 32;
            #define DOT_LO(BID, GACC, UACC) { \
                device const float4* x4 = (device const float4*)(X + uint64_t(BID)*p.D + off); \
                half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]); \
                GACC += float(dot(wg0,x0)+dot(wg1,x1)+dot(wg2,x2)+dot(wg3,x3)); \
                UACC += float(dot(wu0,x0)+dot(wu1,x1)+dot(wu2,x2)+dot(wu3,x3)); \
            }
            DOT_LO(b0, g0, u0);
            if (tc > 1) DOT_LO(b1, g1, u1);
            if (tc > 2) DOT_LO(b2, g2, u2);
            if (tc > 3) DOT_LO(b3, g3, u3);
            #undef DOT_LO

            uchar4 ag1 = as_type<uchar4>(qg.y), au1 = as_type<uchar4>(qu.y);
            wg0=(half4(ag1&3u)-1.5h)*dg1; wg1=(half4((ag1>>2)&3u)-1.5h)*dg1; wg2=(half4((ag1>>4)&3u)-1.5h)*dg1; wg3=(half4(ag1>>6)-1.5h)*dg1;
            wu0=(half4(au1&3u)-1.5h)*du1; wu1=(half4((au1>>2)&3u)-1.5h)*du1; wu2=(half4((au1>>4)&3u)-1.5h)*du1; wu3=(half4(au1>>6)-1.5h)*du1;

            #define DOT_HI(BID, GACC, UACC) { \
                device const float4* x4 = (device const float4*)(X + uint64_t(BID)*p.D + off + 16); \
                half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]); \
                GACC += float(dot(wg0,x0)+dot(wg1,x1)+dot(wg2,x2)+dot(wg3,x3)); \
                UACC += float(dot(wu0,x0)+dot(wu1,x1)+dot(wu2,x2)+dot(wu3,x3)); \
            }
            DOT_HI(b0, g0, u0);
            if (tc > 1) DOT_HI(b1, g1, u1);
            if (tc > 2) DOT_HI(b2, g2, u2);
            if (tc > 3) DOT_HI(b3, g3, u3);
            #undef DOT_HI
        }
        #define STORE_V11_GU(IDX, GA, UA) do { \
            float sg_ = simd_sum(GA), su_ = simd_sum(UA); \
            if (lane == 0) { \
                H_out[(uint64_t(ul->tok_b[u][t0+IDX])*8 + ul->tok_k[u][t0+IDX])*p.FF + row] = \
                    (p.situ_beta * tanh(sg_ / p.situ_beta) * fast_sigmoid(sg_)) * \
                    (p.situ_lbeta * tanh(su_ / p.situ_lbeta)); \
            } \
        } while(0)
        STORE_V11_GU(0, g0, u0);
        if (tc > 1) STORE_V11_GU(1, g1, u1);
        if (tc > 2) STORE_V11_GU(2, g2, u2);
        if (tc > 3) STORE_V11_GU(3, g3, u3);
        #undef STORE_V11_GU
    }
}

kernel void k_moe_dn_dedup_q2_v11(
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
    const uint row0 = (tgp.x * 4 + sg) * 2;
    if (row0 >= p.D) return;
    const int32_t eid = ul->eids[u];
    const uint nt = ul->ntoks[u];
    if (nt == 0) return;
    const uint nb32 = p.FF >> 5;
    const uint d_shift = p.has_scale;
    const uint nd = (p.FF >> 4) >> d_shift;
    const uint d_off = d_shift ? 0u : 1u;
    device const uint2* Wq = (device const uint2*)(W_qs + uint64_t(eid) * uint64_t(p.D) * (p.FF >> 4));
    device const half*  Wd = W_d + uint64_t(eid) * uint64_t(p.D) * nd;

    if (nt == 1) {
        uint b0 = ul->tok_b[u][0], k0 = ul->tok_k[u][0];
        device const float* hb = H_in + (uint64_t(b0) * 8 + k0) * p.FF;
        float a0 = 0, a1 = 0;
        for (uint ib = lane; ib < nb32; ib += 32) {
            device const float4* h4 = (device const float4*)(hb + ib * 32);
            half4 x0=half4(h4[0]), x1=half4(h4[1]), x2=half4(h4[2]), x3=half4(h4[3]);
            half4 x4v=half4(h4[4]), x5=half4(h4[5]), x6=half4(h4[6]), x7=half4(h4[7]);
            half4 sl = x0 + x1 + x2 + x3, sh = x4v + x5 + x6 + x7;
            half xsum_lo = (sl[0]+sl[1]+sl[2]+sl[3]) * 1.5h;
            half xsum_hi = (sh[0]+sh[1]+sh[2]+sh[3]) * 1.5h;
            uint64_t q0 = uint64_t(row0) * nb32 + ib;
            uint64_t d0 = uint64_t(row0) * nd + (d_shift ? ib : ib * 2);
            uint2 w0 = Wq[q0], w1 = Wq[q0 + nb32];
            a0 += dot_q2s_16(w0.x, Wd[d0], x0,x1,x2,x3, xsum_lo) + dot_q2s_16(w0.y, Wd[d0 + d_off], x4v,x5,x6,x7, xsum_hi);
            a1 += dot_q2s_16(w1.x, Wd[d0 + nd], x0,x1,x2,x3, xsum_lo) + dot_q2s_16(w1.y, Wd[d0 + nd + d_off], x4v,x5,x6,x7, xsum_hi);
        }
        float wm = top_w[b0 * 8 + k0];
        a0 = simd_sum(a0) * wm; a1 = simd_sum(a1) * wm;
        if (lane == 0) {
            device float* yp = Y_part + (uint64_t(b0) * 8 + k0) * p.D + row0;
            yp[0] = a0; yp[1] = a1;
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
        for (uint ib = lane; ib < nb32; ib += 32) {
            uint64_t q0 = uint64_t(row0) * nb32 + ib;
            uint64_t d0 = uint64_t(row0) * nd + (d_shift ? ib : ib * 2);
            uint2 r0q = Wq[q0], r1q = Wq[q0 + nb32];
            half d00 = Wd[d0], d01 = Wd[d0 + d_off];
            half d10 = Wd[d0 + nd], d11 = Wd[d0 + nd + d_off];

            uchar4 c0 = as_type<uchar4>(r0q.x), c1 = as_type<uchar4>(r1q.x);
            half4 w00=(half4(c0&3u)-1.5h)*d00, w01=(half4((c0>>2)&3u)-1.5h)*d00, w02=(half4((c0>>4)&3u)-1.5h)*d00, w03=(half4(c0>>6)-1.5h)*d00;
            half4 w10=(half4(c1&3u)-1.5h)*d10, w11=(half4((c1>>2)&3u)-1.5h)*d10, w12=(half4((c1>>4)&3u)-1.5h)*d10, w13=(half4(c1>>6)-1.5h)*d10;
            uint off = ib * 32;
            #define DN_LO(OFF, A0, A1) { \
                device const float4* h4 = (device const float4*)(H_in + OFF + off); \
                half4 x0=half4(h4[0]), x1=half4(h4[1]), x2=half4(h4[2]), x3=half4(h4[3]); \
                A0 += float(dot(w00,x0)+dot(w01,x1)+dot(w02,x2)+dot(w03,x3)); \
                A1 += float(dot(w10,x0)+dot(w11,x1)+dot(w12,x2)+dot(w13,x3)); \
            }
            DN_LO(o0, a0_0, a1_0);
            if (tc > 1) DN_LO(o1, a0_1, a1_1);
            if (tc > 2) DN_LO(o2, a0_2, a1_2);
            if (tc > 3) DN_LO(o3, a0_3, a1_3);
            #undef DN_LO

            c0 = as_type<uchar4>(r0q.y); c1 = as_type<uchar4>(r1q.y);
            w00=(half4(c0&3u)-1.5h)*d01; w01=(half4((c0>>2)&3u)-1.5h)*d01; w02=(half4((c0>>4)&3u)-1.5h)*d01; w03=(half4(c0>>6)-1.5h)*d01;
            w10=(half4(c1&3u)-1.5h)*d11; w11=(half4((c1>>2)&3u)-1.5h)*d11; w12=(half4((c1>>4)&3u)-1.5h)*d11; w13=(half4(c1>>6)-1.5h)*d11;
            #define DN_HI(OFF, A0, A1) { \
                device const float4* h4 = (device const float4*)(H_in + OFF + off + 16); \
                half4 x0=half4(h4[0]), x1=half4(h4[1]), x2=half4(h4[2]), x3=half4(h4[3]); \
                A0 += float(dot(w00,x0)+dot(w01,x1)+dot(w02,x2)+dot(w03,x3)); \
                A1 += float(dot(w10,x0)+dot(w11,x1)+dot(w12,x2)+dot(w13,x3)); \
            }
            DN_HI(o0, a0_0, a1_0);
            if (tc > 1) DN_HI(o1, a0_1, a1_1);
            if (tc > 2) DN_HI(o2, a0_2, a1_2);
            if (tc > 3) DN_HI(o3, a0_3, a1_3);
            #undef DN_HI
        }
        #define STORE_V11_DN(IDX, A0, A1) do { \
            uint b = ul->tok_b[u][t0+IDX], k = ul->tok_k[u][t0+IDX]; \
            float wm = top_w[b * 8 + k]; \
            float r0 = simd_sum(A0) * wm, r1 = simd_sum(A1) * wm; \
            if (lane == 0) { \
                device float* yp = Y_part + (uint64_t(b) * 8 + k) * p.D + row0; \
                yp[0] = r0; yp[1] = r1; \
            } \
        } while(0)
        STORE_V11_DN(0, a0_0, a1_0);
        if (tc > 1) STORE_V11_DN(1, a0_1, a1_1);
        if (tc > 2) STORE_V11_DN(2, a0_2, a1_2);
        if (tc > 3) STORE_V11_DN(3, a0_3, a1_3);
        #undef STORE_V11_DN
    }
}

// ============================================================================
// 4. Hoisted-Unpack Batched Loop Apply (FC_B)
// ============================================================================
kernel void k_loop_apply_q4a_fc_v11(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur       [[buffer(2)]],
    device const float*        msg       [[buffer(3)]],
    device const float*        gate      [[buffer(4)]],
    device float*              out       [[buffer(5)]],
    constant MultiLoopQ4AOffs& o         [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, c = gid.y;
    if (i >= o.D) return;
    uint64_t idx = uint64_t(i) * 2;
    device const uint4* G_qs = W_qs_base + o.gain_blk[c];
    device const half*  G_d  = W_d_base  + o.gain_blk[c];
    device const uint4* F_qs = W_qs_base + o.forg_blk[c];
    device const half*  F_d  = W_d_base  + o.forg_blk[c];

    float gs[8], fs[8];
    {
        uint4 gq = G_qs[idx]; half gd = G_d[idx];
        uint4 fq = F_qs[idx]; half fd = F_d[idx];
        half4 gw0=u32_lo_h4(gq.x,gd), gw1=u32_lo_h4(gq.y,gd), gw2=u32_lo_h4(gq.z,gd), gw3=u32_lo_h4(gq.w,gd);
        half4 gw4=u32_hi_h4(gq.x,gd), gw5=u32_hi_h4(gq.y,gd), gw6=u32_hi_h4(gq.z,gd), gw7=u32_hi_h4(gq.w,gd);
        half4 fw0=u32_lo_h4(fq.x,fd), fw1=u32_lo_h4(fq.y,fd), fw2=u32_lo_h4(fq.z,fd), fw3=u32_lo_h4(fq.w,fd);
        half4 fw4=u32_hi_h4(fq.x,fd), fw5=u32_hi_h4(fq.y,fd), fw6=u32_hi_h4(fq.z,fd), fw7=u32_hi_h4(fq.w,fd);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* g4 = (device const float4*)(gate + (uint64_t(c) * FC_B + bt) * 64);
            half4 x0=half4(g4[0]), x1=half4(g4[1]), x2=half4(g4[2]), x3=half4(g4[3]);
            half4 x4=half4(g4[4]), x5=half4(g4[5]), x6=half4(g4[6]), x7=half4(g4[7]);
            gs[bt] = float(dot(gw0,x0)+dot(gw1,x1)+dot(gw2,x2)+dot(gw3,x3)+dot(gw4,x4)+dot(gw5,x5)+dot(gw6,x6)+dot(gw7,x7));
            fs[bt] = float(dot(fw0,x0)+dot(fw1,x1)+dot(fw2,x2)+dot(fw3,x3)+dot(fw4,x4)+dot(fw5,x5)+dot(fw6,x6)+dot(fw7,x7));
        }
    }
    {
        uint4 gq = G_qs[idx+1]; half gd = G_d[idx+1];
        uint4 fq = F_qs[idx+1]; half fd = F_d[idx+1];
        half4 gw0=u32_lo_h4(gq.x,gd), gw1=u32_lo_h4(gq.y,gd), gw2=u32_lo_h4(gq.z,gd), gw3=u32_lo_h4(gq.w,gd);
        half4 gw4=u32_hi_h4(gq.x,gd), gw5=u32_hi_h4(gq.y,gd), gw6=u32_hi_h4(gq.z,gd), gw7=u32_hi_h4(gq.w,gd);
        half4 fw0=u32_lo_h4(fq.x,fd), fw1=u32_lo_h4(fq.y,fd), fw2=u32_lo_h4(fq.z,fd), fw3=u32_lo_h4(fq.w,fd);
        half4 fw4=u32_hi_h4(fq.x,fd), fw5=u32_hi_h4(fq.y,fd), fw6=u32_hi_h4(fq.z,fd), fw7=u32_hi_h4(fq.w,fd);
        const uint64_t c_base = uint64_t(o.same_c ? 0 : c) * FC_B * o.D;
        const uint64_t m_base = uint64_t(c) * FC_B * o.D;
        const uint64_t o_base = uint64_t(c) * FC_B * o.D;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            device const float4* g4 = (device const float4*)(gate + (uint64_t(c) * FC_B + bt) * 64 + 32);
            half4 x0=half4(g4[0]), x1=half4(g4[1]), x2=half4(g4[2]), x3=half4(g4[3]);
            half4 x4=half4(g4[4]), x5=half4(g4[5]), x6=half4(g4[6]), x7=half4(g4[7]);
            float g = gs[bt] + float(dot(gw0,x0)+dot(gw1,x1)+dot(gw2,x2)+dot(gw3,x3)+dot(gw4,x4)+dot(gw5,x5)+dot(gw6,x6)+dot(gw7,x7));
            float f = fs[bt] + float(dot(fw0,x0)+dot(fw1,x1)+dot(fw2,x2)+dot(fw3,x3)+dot(fw4,x4)+dot(fw5,x5)+dot(fw6,x6)+dot(fw7,x7));
            float cv = cur[c_base + uint64_t(bt) * o.D + i];
            float mv = msg[m_base + uint64_t(bt) * o.D + i];
            out[o_base + uint64_t(bt) * o.D + i] = (1.0f - tanh(f)) * cv + tanh(g) * mv;
        }
    }
}

// ============================================================================
// 5. Batch-Pooled Speculative MoE Router (Single-SIMD 32-Thread Kernel!)
//    Guarantees anchor b=0 gets its EXACT true Top-K experts, then fills
//    remaining (pool_u - top_k) slots with highest batch-mass experts across
//    b=1..B-1. Routes EVERY token to Top-K within that shared U-expert pool!
//    Replaces BOTH k_moe_router_topk AND k_moe_build_unique!
// ============================================================================
struct PoolRouterParams {
    uint  B;
    uint  top_k;
    uint  pool_u;
    uint  gu_x;
    uint  dn_x;
    float w_scale;
};

kernel void k_moe_router_pool_topk(
    device const float*      probs   [[buffer(0)]], // [B, 128]
    device const float*      scores  [[buffer(1)]], // [B, 128]
    device int32_t*          top_ids [[buffer(2)]], // [B, 8]
    device float*            top_w   [[buffer(3)]], // [B, 8]
    device UniqueExpList*    ul      [[buffer(4)]],
    constant PoolRouterParams& p     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint pool_u = min(max(p.pool_u, p.top_k), 64u);
    uint in_pool_mask = 0;
    uint8_t pool_slot[4] = {0, 0, 0, 0};

    // 1. Always insert anchor token b=0's exact Top-K experts first!
    float s0[4];
    for (int j = 0; j < 4; ++j) s0[j] = scores[tid * 4 + j];
    for (uint u = 0; u < p.top_k; ++u) {
        float best_s = s0[0]; int best_e = int(tid * 4); int best_j = 0;
        for (int j = 1; j < 4; ++j) {
            if (s0[j] > best_s) { best_s = s0[j]; best_e = int(tid * 4 + j); best_j = j; }
        }
        float gmax = simd_max(best_s);
        int win = simd_min((best_s == gmax) ? best_e : 999999);
        if (best_e == win) {
            s0[best_j] = -1e30f;
            in_pool_mask |= (1u << best_j);
            pool_slot[best_j] = uint8_t(u);
        }
        if (tid == 0) { ul->eids[u] = win; ul->ntoks[u] = 0; }
    }

    // 2. Fill remaining (pool_u - top_k) slots with highest batch-mass experts from b=1..B-1
    if (pool_u > p.top_k) {
        float agg[4] = {0, 0, 0, 0};
        for (uint b = 1; b < p.B; ++b) {
            uint64_t base = uint64_t(b) * 128 + tid * 4;
            agg[0] += probs[base + 0];
            agg[1] += probs[base + 1];
            agg[2] += probs[base + 2];
            agg[3] += probs[base + 3];
        }
        for (int j = 0; j < 4; ++j) {
            if (in_pool_mask & (1u << j)) agg[j] = -1e30f;
        }
        for (uint u = p.top_k; u < pool_u; ++u) {
            float best_s = agg[0]; int best_e = int(tid * 4); int best_j = 0;
            for (int j = 1; j < 4; ++j) {
                if (agg[j] > best_s) { best_s = agg[j]; best_e = int(tid * 4 + j); best_j = j; }
            }
            float gmax = simd_max(best_s);
            int win = simd_min((best_s == gmax) ? best_e : 999999);
            if (best_e == win) {
                agg[best_j] = -1e30f;
                in_pool_mask |= (1u << best_j);
                pool_slot[best_j] = uint8_t(u);
            }
            if (tid == 0) { ul->eids[u] = win; ul->ntoks[u] = 0; }
        }
    }

    // 3. Route EVERY token b=0..B-1 to its best Top-K experts INSIDE the U-expert pool!
    for (uint b = 0; b < p.B; ++b) {
        uint64_t base = uint64_t(b) * 128;
        float sb[4];
        for (int j = 0; j < 4; ++j) {
            sb[j] = (in_pool_mask & (1u << j)) ? scores[base + tid * 4 + j] : -1e30f;
        }
        int32_t out_ids[8]; uint8_t out_u[8]; float out_p[8];
        for (uint k = 0; k < p.top_k; ++k) {
            float best_s = sb[0]; int best_e = int(tid * 4); int best_j = 0;
            for (int j = 1; j < 4; ++j) {
                if (sb[j] > best_s) { best_s = sb[j]; best_e = int(tid * 4 + j); best_j = j; }
            }
            float gmax = simd_max(best_s);
            int win = simd_min((best_s == gmax) ? best_e : 999999);
            uint win_u = simd_min((best_e == win) ? uint(pool_slot[best_j]) : 999999u);
            if (best_e == win) sb[best_j] = -1e30f;
            if (tid == 0) {
                out_ids[k] = win;
                out_u[k] = uint8_t(win_u);
                out_p[k] = probs[base + win];
            }
        }
        if (tid == 0) {
            float sum = 1e-20f;
            for (uint k = 0; k < p.top_k; ++k) sum += out_p[k];
            float mult = p.w_scale / sum;
            for (uint k = 0; k < p.top_k; ++k) {
                top_ids[b * 8 + k] = out_ids[k];
                top_w[b * 8 + k] = out_p[k] * mult;
                uint u = out_u[k];
                uint c = ul->ntoks[u];
                ul->tok_b[u][c] = uint8_t(b);
                ul->tok_k[u][c] = uint8_t(k);
                ul->ntoks[u] = uint8_t(c + 1);
            }
        }
    }
    if (tid == 0) {
        ul->n_unique = pool_u;
        ul->gu_grid[0] = p.gu_x; ul->gu_grid[1] = pool_u; ul->gu_grid[2] = 1;
        ul->dn_grid[0] = p.dn_x; ul->dn_grid[1] = pool_u; ul->dn_grid[2] = 1;
    }
}

// ============================================================================
// 6. Free-Reuse Asymmetric Speculative MoE Router (Single-SIMD 32-Thread Kernel!)
//    - Anchor token b=0 ALWAYS gets its EXACT true Top-K experts!
//    - Draft tokens b=1..B-1 ALWAYS get their OWN EXACT #1 expert (ZERO echoing!),
//      PLUS their EXACT #2 expert FOR FREE if already in the batch union!
//    - Cuts B=8 unique experts from ~14 -> ~6-7 (2.2x less MoE DRAM bytes!)
// ============================================================================
kernel void k_moe_router_asym_topk(
    device const float*      probs   [[buffer(0)]], // [B, 128]
    device const float*      scores  [[buffer(1)]], // [B, 128]
    device int32_t*          top_ids [[buffer(2)]], // [B, 8]
    device float*            top_w   [[buffer(3)]], // [B, 8]
    device UniqueExpList*    ul      [[buffer(4)]],
    constant PoolRouterParams& p     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint in_union = 0;
    uint8_t u_slot[4] = {0, 0, 0, 0};
    uint n_u = 0;

    // Store top-2 exact experts for every token b=0..B-1 in lane 0
    int32_t e_pick[8][4];
    float   p_pick[8][4];
    uint8_t k_cnt[8];

    // 1. Anchor token b=0: exact Top-K!
    {
        float s0[4];
        for (int j = 0; j < 4; ++j) s0[j] = scores[tid * 4 + j];
        uint k0 = min(p.top_k, 4u);
        for (uint k = 0; k < k0; ++k) {
            float best_s = s0[0]; int best_e = int(tid * 4); int best_j = 0;
            for (int j = 1; j < 4; ++j) {
                if (s0[j] > best_s) { best_s = s0[j]; best_e = int(tid * 4 + j); best_j = j; }
            }
            float gmax = simd_max(best_s);
            int win = simd_min((best_s == gmax) ? best_e : 999999);
            if (best_e == win) {
                s0[best_j] = -1e30f;
                in_union |= (1u << best_j);
                u_slot[best_j] = uint8_t(n_u);
            }
            if (tid == 0) {
                ul->eids[n_u] = win;
                ul->ntoks[n_u] = 0;
                e_pick[0][k] = win;
                p_pick[0][k] = probs[win];
            }
            n_u++;
        }
        if (tid == 0) k_cnt[0] = uint8_t(k0);
    }

    // 2. Draft tokens b=1..B-1: pick exact #1 (always added to union!) and exact #2 (candidate for free reuse!)
    for (uint b = 1; b < p.B; ++b) {
        uint64_t base = uint64_t(b) * 128;
        float sb[4];
        for (int j = 0; j < 4; ++j) sb[j] = scores[base + tid * 4 + j];
        for (uint k = 0; k < 2; ++k) {
            float best_s = sb[0]; int best_e = int(tid * 4); int best_j = 0;
            for (int j = 1; j < 4; ++j) {
                if (sb[j] > best_s) { best_s = sb[j]; best_e = int(tid * 4 + j); best_j = j; }
            }
            float gmax = simd_max(best_s);
            int win = simd_min((best_s == gmax) ? best_e : 999999);
            uint already = 0;
            if (best_e == win) {
                sb[best_j] = -1e30f;
                already = (in_union & (1u << best_j)) ? 1u : 0u;
                if (k == 0 && !already) {
                    in_union |= (1u << best_j);
                    u_slot[best_j] = uint8_t(n_u);
                }
            }
            uint is_new = (k == 0) ? (1u - simd_max(already)) : 0u;
            if (is_new) {
                if (tid == 0) { ul->eids[n_u] = win; ul->ntoks[n_u] = 0; }
                n_u++;
            }
            if (tid == 0) {
                e_pick[b][k] = win;
                p_pick[b][k] = probs[base + win];
            }
        }
    }

    // 3. Assign every token to ul->tok_b / ul->tok_k; b>=1 includes exact #2 FOR FREE if in_union!
    for (uint b = 0; b < p.B; ++b) {
        uint kmax = (b == 0) ? min(p.top_k, 4u) : min(p.top_k, 2u);
        uint8_t used_u[4];
        float   used_p[4];
        int32_t used_e[4];
        uint    n_used = 0;

        for (uint k = 0; k < kmax; ++k) {
            int32_t target_e = simd_broadcast(e_pick[b][k], 0);
            uint found_u = 999999u;
            for (int j = 0; j < 4; ++j) {
                if (int(tid * 4 + j) == target_e && (in_union & (1u << j))) {
                    found_u = uint(u_slot[j]);
                }
            }
            uint u = simd_min(found_u);
            if (u < n_u) {
                if (tid == 0) {
                    used_u[n_used] = uint8_t(u);
                    used_e[n_used] = target_e;
                    used_p[n_used] = p_pick[b][k];
                    n_used++;
                }
            }
        }
        if (tid == 0) {
            float sum = 1e-20f;
            for (uint k = 0; k < n_used; ++k) sum += used_p[k];
            float mult = p.w_scale / sum;
            for (uint k = 0; k < p.top_k; ++k) {
                if (k < n_used) {
                    top_ids[b * 8 + k] = used_e[k];
                    top_w[b * 8 + k]   = used_p[k] * mult;
                    uint u = used_u[k];
                    uint c = ul->ntoks[u];
                    ul->tok_b[u][c] = uint8_t(b);
                    ul->tok_k[u][c] = uint8_t(k);
                    ul->ntoks[u] = uint8_t(c + 1);
                } else {
                    top_ids[b * 8 + k] = -1;
                    top_w[b * 8 + k]   = 0.0f;
                }
            }
        }
    }
    if (tid == 0) {
        ul->n_unique = n_u;
        ul->gu_grid[0] = p.gu_x; ul->gu_grid[1] = n_u; ul->gu_grid[2] = 1;
        ul->dn_grid[0] = p.dn_x; ul->dn_grid[1] = n_u; ul->dn_grid[2] = 1;
    }
}

kernel void k_moe_reduce8_masked(
    device const float*   Y_part  [[buffer(0)]],
    device const int32_t* top_ids [[buffer(1)]],
    device float*         Y_out   [[buffer(2)]],
    constant uint&        D       [[buffer(3)]],
    constant uint&        top_k   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i4 = gid.x, b = gid.y;
    const uint D4 = D >> 2;
    if (i4 >= D4) return;
    float4 s = float4(0.0f);
    for (uint k = 0; k < top_k; ++k) {
        if (top_ids[b * 8 + k] >= 0) {
            s += ((device const float4*)(Y_part + (uint64_t(b) * 8 + k) * D))[i4];
        }
    }
    ((device float4*)(Y_out + uint64_t(b) * D))[i4] = s;
}

// 3D-Parallel Loop Apply (grid = (D, n_c, B) -> 72+ TGs saturating all 40 cores!)
kernel void k_loop_apply_q4a_par(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur       [[buffer(2)]],
    device const float*        msg       [[buffer(3)]],
    device const float*        gate      [[buffer(4)]],
    device float*              out       [[buffer(5)]],
    constant MultiLoopQ4AOffs& o         [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) // x=i(0..D-1), y=c(0..n_c-1), z=bt(0..B-1)
{
    const uint i = gid.x, c = gid.y, bt = gid.z;
    if (i >= o.D) return;
    uint64_t idx = uint64_t(i) * 2;
    device const uint4* G_qs = W_qs_base + o.gain_blk[c];
    device const half*  G_d  = W_d_base  + o.gain_blk[c];
    device const uint4* F_qs = W_qs_base + o.forg_blk[c];
    device const half*  F_d  = W_d_base  + o.forg_blk[c];

    device const float4* g4 = (device const float4*)(gate + (uint64_t(c) * o.B + bt) * 64);
    half4 x0=half4(g4[0]),  x1=half4(g4[1]),  x2=half4(g4[2]),  x3=half4(g4[3]);
    half4 x4=half4(g4[4]),  x5=half4(g4[5]),  x6=half4(g4[6]),  x7=half4(g4[7]);
    half4 x8=half4(g4[8]),  x9=half4(g4[9]),  x10=half4(g4[10]), x11=half4(g4[11]);
    half4 x12=half4(g4[12]), x13=half4(g4[13]), x14=half4(g4[14]), x15=half4(g4[15]);
    float ag = dot_q4a_h4(G_qs[idx], G_d[idx], x0,x1,x2,x3,x4,x5,x6,x7)
             + dot_q4a_h4(G_qs[idx+1], G_d[idx+1], x8,x9,x10,x11,x12,x13,x14,x15);
    float af = dot_q4a_h4(F_qs[idx], F_d[idx], x0,x1,x2,x3,x4,x5,x6,x7)
             + dot_q4a_h4(F_qs[idx+1], F_d[idx+1], x8,x9,x10,x11,x12,x13,x14,x15);
    uint64_t coff = (uint64_t(o.same_c ? 0 : c) * o.B + bt) * o.D + i;
    uint64_t moff = (uint64_t(c) * o.B + bt) * o.D + i;
    out[moff] = (1.0f - tanh(af)) * cur[coff] + tanh(ag) * msg[moff];
}

// ============================================================================
// 7. Ultra-Fast Q2_S32 DSpark Base Logits (4-sg Shared-X MMA128: 178 MB -> 0.38 ms!)
//    + Q2_S16 Target LM Head (2-sg Shared-X MMA128: 214 MB -> 0.58 ms!)
// ============================================================================
static inline void load_q2s16_tile_8x128_p132(
    device const uint2* W_qs, device const half2* W_d,
    uint row_base, uint M, uint nb, uint ib0, ushort lane,
    threadgroup half* sh_W)
{
    uint r = lane >> 2;
    uint c = lane & 3u;
    uint rr = min(row_base + r, M - 1);
    uint64_t idx = uint64_t(rr) * nb + ib0 + c;
    uint2 q = W_qs[idx];
    half2 d = W_d[idx];
    uchar4 a = as_type<uchar4>(q.x), b = as_type<uchar4>(q.y);
    threadgroup half* dst = sh_W + r * 132 + c * 32;
    *(threadgroup half4*)(dst +  0) = (half4(a & 3u) - 1.5h) * d.x;
    *(threadgroup half4*)(dst +  4) = (half4((a >> 2) & 3u) - 1.5h) * d.x;
    *(threadgroup half4*)(dst +  8) = (half4((a >> 4) & 3u) - 1.5h) * d.x;
    *(threadgroup half4*)(dst + 12) = (half4(a >> 6) - 1.5h) * d.x;
    *(threadgroup half4*)(dst + 16) = (half4(b & 3u) - 1.5h) * d.y;
    *(threadgroup half4*)(dst + 20) = (half4((b >> 2) & 3u) - 1.5h) * d.y;
    *(threadgroup half4*)(dst + 24) = (half4((b >> 4) & 3u) - 1.5h) * d.y;
    *(threadgroup half4*)(dst + 28) = (half4(b >> 6) - 1.5h) * d.y;
}

kernel void k_dspark_base_q2s32_mma4sg(
    device const uint2* W_qs   [[buffer(0)]],
    device const half*  W_d    [[buffer(1)]],
    device const float* H      [[buffer(2)]],
    device const float* b_fold [[buffer(3)]],
    device half*        base   [[buffer(4)]],
    constant uint&      V      [[buffer(5)]],
    constant uint&      D      [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = (tgp.x * 4 + sg) * 8;
    const bool valid_sg = (row_base < V);
    const uint nb = D >> 5;
    threadgroup half sh_W[4][8 * 132];
    threadgroup half sh_X[128 * 8];
    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) sh_X[tid * 8 + j] = 0.0h;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
        uint k_glb = ib0 * 32 + tid;
        #pragma unroll
        for (uint k = 0; k < FC_B; ++k) sh_X[tid * 8 + k] = half(H[uint64_t(k + 1) * D + k_glb]);
        if (valid_sg) load_q2s32_tile_8x128(W_qs, W_d, row_base, V, nb, ib0, lane, &sh_W[sg][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg) {
            #pragma unroll
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_W[sg][kk], 132);
                simdgroup_load(mb, &sh_X[kk * 8], 8);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_sg) {
        threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
        simdgroup_store(mc, sh_C, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            uint r = e >> 3, k = e & 7u;
            if (k < FC_B && row_base + r < V) base[uint64_t(k) * V + row_base + r] = half(sh_C[e] + b_fold[row_base + r]);
        }
    }
}

kernel void k_lm_head_q2s16_mma2sg(
    device const uint2* W_qs  [[buffer(0)]],
    device const half2* W_d   [[buffer(1)]],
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

    threadgroup half sh_W[2][8 * 132];
    threadgroup half sh_X[128 * 12];
    #pragma unroll
    for (uint j = FC_B; j < 8; ++j) {
        sh_X[tid * 12 + j] = 0.0h;
        sh_X[(tid + 64) * 12 + j] = 0.0h;
    }

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint rblk = row_start; rblk < row_end; rblk += 16) {
        uint rb = rblk + sg * 8;
        bool valid_sg = (rb < row_end);
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib0 = 0; ib0 < nb; ib0 += 4) {
            uint k0 = ib0 * 32 + tid;
            uint k1 = k0 + 64;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                uint64_t xb = uint64_t(bt) * D;
                sh_X[tid * 12 + bt]        = half(X[xb + k0]);
                sh_X[(tid + 64) * 12 + bt] = half(X[xb + k1]);
            }
            if (valid_sg) load_q2s16_tile_8x128_p132(W_qs, W_d, rb, V, nb, ib0, lane, &sh_W[sg][0]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_sg) {
                #pragma unroll
                for (uint kk = 0; kk < 128; kk += 8) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &sh_W[sg][kk], 132);
                    simdgroup_load(mb, &sh_X[kk * 12], 12);
                    simdgroup_multiply_accumulate(mc, ma, mb, mc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid_sg) {
            threadgroup float* sh_C = (threadgroup float*)(&sh_W[sg][0]);
            simdgroup_store(mc, sh_C, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8 && rb + lane < row_end) {
                #pragma unroll
                for (uint bt = 0; bt < FC_B; ++bt) {
                    float v = sh_C[lane * 8 + bt];
                    if (v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(rb + lane); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sh_v = (threadgroup float*)(&sh_W[0][0]);
    threadgroup int32_t* sh_i = (threadgroup int32_t*)(&sh_W[1][0]);
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float lv = (lane < 8) ? best_v[bt] : -1e30f;
        int32_t li = (lane < 8) ? best_i[bt] : 0;
        float mx = simd_max(lv);
        int32_t win = simd_min((lv == mx) ? li : 0x7fffffff);
        if (lane == 0) { sh_v[bt * 2 + sg] = mx; sh_i[bt * 2 + sg] = win; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        uint n_tgs = (V + rows_per_tg - 1) / rows_per_tg;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float bv = sh_v[bt * 2 + 0]; int32_t bi = sh_i[bt * 2 + 0];
            float sv = sh_v[bt * 2 + 1]; int32_t si = sh_i[bt * 2 + 1];
            if (sv > bv || (sv == bv && si < bi)) { bv = sv; bi = si; }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

kernel void k_eval_draft_logits_q2s16(
    device const uint2*   W_qs   [[buffer(0)]],
    device const half2*   W_d    [[buffer(1)]],
    device const float*   X      [[buffer(2)]],
    device const int32_t* tokens [[buffer(3)]],
    device float*         out    [[buffer(4)]],
    constant uint&        D      [[buffer(5)]],
    uint b    [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row = uint(tokens[b + 1]);
    const uint nb = D >> 5;
    device const uint2* wq = W_qs + uint64_t(row) * nb;
    device const half2* wd = W_d  + uint64_t(row) * nb;
    device const float* xb = X + uint64_t(b) * D;
    float acc = 0.0f;
    for (uint ib = lane; ib < nb; ib += 32) {
        uint2 q = wq[ib]; half2 d = wd[ib];
        device const float4* x4 = (device const float4*)(xb + ib * 32);
        half4 x0=half4(x4[0]), x1=half4(x4[1]), x2=half4(x4[2]), x3=half4(x4[3]);
        half4 x4v=half4(x4[4]), x5=half4(x4[5]), x6=half4(x4[6]), x7=half4(x4[7]);
        half4 sl = x0+x1+x2+x3, sh = x4v+x5+x6+x7;
        acc += dot_q2s_16(q.x, d.x, x0,x1,x2,x3, (sl[0]+sl[1]+sl[2]+sl[3])*1.5h)
             + dot_q2s_16(q.y, d.y, x4v,x5,x6,x7, (sh[0]+sh[1]+sh[2]+sh[3])*1.5h);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[b] = acc;
}

// ============================================================================
// 8. Ultra-High-Occupancy SMEM-X256 Q4A GEMV (ZERO sh_W, ONLY 4 KB SMEM -> 32 sgs/core!)
//    128 threads/TG (4 sgs x 4 rows/sg = 16 rows/TG), K_tile = 256 (9 iters for D=2304, 12 for 3072!)
//    8 contiguous lanes/row = 128B full cache-line DRAM burst! 3-op xor shuffle reduction!
// ============================================================================
kernel void k_gemv_q4a_smemX256(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device const float* X    [[buffer(2)]],
    device float*       Y    [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint r_loc = lane >> 3;         // 0..3 (4 rows per simdgroup)
    const uint c_loc = lane & 7u;         // 0..7 (8 contiguous uint4s = 256 weights = 128B burst!)
    const uint row = (tgp.x * 4 + sg) * 4 + r_loc;
    const bool valid = (row < p.M);
    const uint nb = p.K >> 5;
    device const uint4* wq_row = valid ? (W_qs + uint64_t(row) * nb) : W_qs;
    device const half*  wd_row = valid ? (W_d  + uint64_t(row) * nb) : W_d;

    threadgroup half sh_X[8][256]; // ONLY 4,096 B SMEM -> 8 TGs/core = 32 simdgroups/core!

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint ib0 = 0; ib0 < nb; ib0 += 8) {
        uint k_base = ib0 * 32;
        uint k0 = k_base + tid;
        uint k1 = k0 + 128;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            uint64_t xb = uint64_t(bt) * p.K;
            sh_X[bt][tid]       = half(X[xb + k0]);
            sh_X[bt][tid + 128] = half(X[xb + k1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            uint ib = ib0 + c_loc;
            uint4 q = wq_row[ib];
            half  d = wd_row[ib];
            half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
            half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
            uint xoff = c_loc * 32;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                threadgroup const half4* x4 = (threadgroup const half4*)(&sh_X[bt][xoff]);
                acc[bt] += dot(float4(w0), float4(x4[0])) + dot(float4(w1), float4(x4[1])) + dot(float4(w2), float4(x4[2])) + dot(float4(w3), float4(x4[3])) +
                           dot(float4(w4), float4(x4[4])) + dot(float4(w5), float4(x4[5])) + dot(float4(w6), float4(x4[6])) + dot(float4(w7), float4(x4[7]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float v = acc[bt];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (c_loc == 0) Y[uint64_t(bt) * p.M + row] = v;
        }
    }
}

kernel void k_fused_qkv_q4a_smemX256(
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
    const uint r_loc = lane >> 3;
    const uint c_loc = lane & 7u;
    const uint grow = (tgp.x * 4 + sg) * 4 + r_loc;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    const bool valid = (mat < p.n_mats);
    const uint row = valid ? (grow - prev_end) : 0;
    const uint M_mat = valid ? (p.m_end[mat] - prev_end) : 1;
    const uint nb = p.K >> 5;
    device const uint4* wq_row = valid ? (W_qs_base + p.w_off[mat] + uint64_t(row) * nb) : W_qs_base;
    device const half*  wd_row = valid ? (W_d_base  + p.w_off[mat] + uint64_t(row) * nb) : W_d_base;

    uint mat0 = 0;
    uint grow0 = tgp.x * 16;
    while (mat0 < p.n_mats && grow0 >= p.m_end[mat0]) mat0++;
    if (mat0 >= p.n_mats) return;
    device const float* X = X_base + uint64_t(p.x_idx[mat0]) * FC_B * p.K;

    threadgroup half sh_X[8][256];

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint ib0 = 0; ib0 < nb; ib0 += 8) {
        uint k0 = ib0 * 32 + tid;
        uint k1 = k0 + 128;
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            uint64_t xb = uint64_t(bt) * p.K;
            sh_X[bt][tid]       = half(X[xb + k0]);
            sh_X[bt][tid + 128] = half(X[xb + k1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            uint ib = ib0 + c_loc;
            uint4 q = wq_row[ib];
            half  d = wd_row[ib];
            half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
            half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
            uint xoff = c_loc * 32;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                threadgroup const half4* x4 = (threadgroup const half4*)(&sh_X[bt][xoff]);
                acc[bt] += dot(float4(w0), float4(x4[0])) + dot(float4(w1), float4(x4[1])) + dot(float4(w2), float4(x4[2])) + dot(float4(w3), float4(x4[3])) +
                           dot(float4(w4), float4(x4[4])) + dot(float4(w5), float4(x4[5])) + dot(float4(w6), float4(x4[6])) + dot(float4(w7), float4(x4[7]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_k :
                          (mat==4)?Y_v : ((p.n_mats==6) ? Y_sink : (mat==5)?Y_dk : (mat==6)?Y_dv : Y_sink);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float v = acc[bt];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (c_loc == 0) Y[uint64_t(bt) * M_mat + row] = v;
        }
    }
}

kernel void k_lm_head_q4a_smemX256(
    device const uint4* W_qs  [[buffer(0)]],
    device const half*  W_d   [[buffer(1)]],
    device const float* X     [[buffer(2)]],
    device float*       p_val [[buffer(3)]],
    device int32_t*     p_id  [[buffer(4)]],
    constant uint&      V     [[buffer(5)]],
    constant uint&      D     [[buffer(6)]],
    constant SampleParams& sp [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint r_loc = lane >> 3;
    const uint c_loc = lane & 7u;
    const uint nb = D >> 5;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    threadgroup half sh_X[8][256];
    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    // Loop K outer? No: D=2304=9*256; load sh_X ONCE per K-chunk? Even better:
    // Load sh_X for ib0, compute ALL 512 rows? No, 512 accumulators won't fit!
    // Load sh_X once per 32 rows (2 iters of 16 rows = 2x reuse of sh_X!)
    for (uint rblk = row_start; rblk < row_end; rblk += 16) {
        uint row = rblk + sg * 4 + r_loc;
        bool valid = (row < row_end);
        device const uint4* wq_row = valid ? (W_qs + uint64_t(row) * nb) : W_qs;
        device const half*  wd_row = valid ? (W_d  + uint64_t(row) * nb) : W_d;
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint ib0 = 0; ib0 < nb; ib0 += 8) {
            uint k0 = ib0 * 32 + tid;
            uint k1 = k0 + 128;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                uint64_t xb = uint64_t(bt) * D;
                sh_X[bt][tid]       = half(X[xb + k0]);
                sh_X[bt][tid + 128] = half(X[xb + k1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid) {
                uint ib = ib0 + c_loc;
                uint4 q = wq_row[ib]; half d = wd_row[ib];
                half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
                half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
                uint xoff = c_loc * 32;
                #pragma unroll
                for (uint bt = 0; bt < FC_B; ++bt) {
                    threadgroup const half4* x4 = (threadgroup const half4*)(&sh_X[bt][xoff]);
                    acc[bt] += dot(float4(w0), float4(x4[0])) + dot(float4(w1), float4(x4[1])) + dot(float4(w2), float4(x4[2])) + dot(float4(w3), float4(x4[3])) +
                               dot(float4(w4), float4(x4[4])) + dot(float4(w5), float4(x4[5])) + dot(float4(w6), float4(x4[6])) + dot(float4(w7), float4(x4[7]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid) {
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                float v = acc[bt];
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 1);
                if (c_loc == 0) {
                    float s = sample_score(v, sp, bt, row);
                    if (s > best_v[bt]) { best_v[bt] = s; best_i[bt] = int32_t(row); }
                }
            }
        }
    }

    threadgroup float sh_v[8][4];
    threadgroup int32_t sh_i[8][4];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float lv = (c_loc == 0) ? best_v[bt] : -1e30f;
        int32_t li = (c_loc == 0) ? best_i[bt] : 0;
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
            for (uint s = 1; s < 4; ++s) {
                if (sh_v[bt][s] > bv || (sh_v[bt][s] == bv && sh_i[bt][s] < bi)) { bv = sh_v[bt][s]; bi = sh_i[bt][s]; }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

