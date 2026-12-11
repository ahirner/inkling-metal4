// ============================================================================
// InklingMetal4 v5 Kernels:
//   - Zero-Spill Function-Constant (FC_B) Batched GEMV, Fused QKV, LM Head
//   - Register-Specialized Indirect Expert-Deduplicated Batched MoE Verify
//   - Exact ShortConv with Per-Token State History for Lossless Spec Rollback
//   - GPU-Resident DSpark + Algebraic Folded Rank-256 Markov Head
// Included directly after kernels.metal!
// ============================================================================

constant uint FC_B [[function_constant(0)]];

static inline half4 load_half4_char_2b(device const int8_t* p) {
    device const char2* p2 = (device const char2*)p;
    char2 a = p2[0], b = p2[1];
    return half4(a.x, a.y, b.x, b.y);
}

// ============================================================================
// 0. Zero-Spill Half4-Accelerated Function-Constant Batched GEMV
//    Dequantizes & scales W ONCE into half4 registers (2x ALU, 0.5x regs!)
// ============================================================================
kernel void k_gemv_q8_0_fc(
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
    const bool h0 = (row0 < p.M), h1 = (row0 + 1 < p.M);
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        if (h0) {
            device const block_q8_0* bk = W + uint64_t(row0) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc0[bt] += float(s);
            }
        }
        if (h1) {
            device const block_q8_0* bk = W + uint64_t(row0 + 1) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc1[bt] += float(s);
            }
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = h1 ? simd_sum(acc1[bt]) : 0.0f;
        if (lane == 0) {
            if (h0) Y[uint64_t(bt) * p.M + row0] = v0;
            if (h1) Y[uint64_t(bt) * p.M + row0 + 1] = v1;
        }
    }
}

kernel void k_gemv_q4_0_fc(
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
    const bool h0 = (row0 < p.M), h1 = (row0 + 1 < p.M);
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        if (h0) {
            device const block_q4_0* bk = W + uint64_t(row0) * nb + ib;
            device const uint8_t* qs = bk->qs;
            half d = bk->d;
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            half4 w0 = (half4(a & 0x0Fu) - 8.0h) * d, w1 = (half4(b & 0x0Fu) - 8.0h) * d;
            half4 w2 = (half4(c & 0x0Fu) - 8.0h) * d, w3 = (half4(e & 0x0Fu) - 8.0h) * d;
            half4 w4 = (half4(a >> 4)    - 8.0h) * d, w5 = (half4(b >> 4)    - 8.0h) * d;
            half4 w6 = (half4(c >> 4)    - 8.0h) * d, w7 = (half4(e >> 4)    - 8.0h) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc0[bt] += float(s);
            }
        }
        if (h1) {
            device const block_q4_0* bk = W + uint64_t(row0 + 1) * nb + ib;
            device const uint8_t* qs = bk->qs;
            half d = bk->d;
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            half4 w0 = (half4(a & 0x0Fu) - 8.0h) * d, w1 = (half4(b & 0x0Fu) - 8.0h) * d;
            half4 w2 = (half4(c & 0x0Fu) - 8.0h) * d, w3 = (half4(e & 0x0Fu) - 8.0h) * d;
            half4 w4 = (half4(a >> 4)    - 8.0h) * d, w5 = (half4(b >> 4)    - 8.0h) * d;
            half4 w6 = (half4(c >> 4)    - 8.0h) * d, w7 = (half4(e >> 4)    - 8.0h) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc1[bt] += float(s);
            }
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = h1 ? simd_sum(acc1[bt]) : 0.0f;
        if (lane == 0) {
            if (h0) Y[uint64_t(bt) * p.M + row0] = v0;
            if (h1) Y[uint64_t(bt) * p.M + row0 + 1] = v1;
        }
    }
}

kernel void k_gemv_bf16_fc(
    device const uint16_t* W [[buffer(0)]],
    device const float*    X [[buffer(1)]],
    device float*          Y [[buffer(2)]],
    constant GemvParams&   p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint K = p.K, K4 = K >> 2;
    const bool h0 = (row0 < p.M), h1 = (row0 + 1 < p.M);
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    device const ushort4* r0 = (device const ushort4*)(W + uint64_t(row0) * K);
    device const ushort4* r1 = h1 ? (device const ushort4*)(W + uint64_t(row0 + 1) * K) : r0;

    for (uint k = lane; k < K4; k += 32) {
        float4 w0 = h0 ? bf16x4_to_f32(r0[k]) : float4(0.0f);
        float4 w1 = h1 ? bf16x4_to_f32(r1[k]) : float4(0.0f);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float4 xv = ((device const float4*)(X + uint64_t(bt) * K))[k];
            if (h0) acc0[bt] += dot(w0, xv);
            if (h1) acc1[bt] += dot(w1, xv);
        }
    }
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = h1 ? simd_sum(acc1[bt]) : 0.0f;
        if (lane == 0) {
            if (h0) Y[uint64_t(bt) * p.M + row0] = v0;
            if (h1) Y[uint64_t(bt) * p.M + row0 + 1] = v1;
        }
    }
}

// ============================================================================
// 0b. Super-Fused Batched QKV (B = 2..8 in ONE dispatch, ZERO stack spills!)
// ============================================================================
kernel void k_fused_qkv_batch_q8(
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
    const uint grow = (tgp.x * 2 + sg) * 2;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint M_mat = p.m_end[mat] - prev_end;
    const uint nb = p.K >> 5;
    device const block_q8_0* W = (device const block_q8_0*)(W_base + p.w_off[mat]);
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * p.K;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        {
            device const block_q8_0* bk = W + uint64_t(row0) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc0[bt] += float(s);
            }
        }
        {
            device const block_q8_0* bk = W + uint64_t(row0 + 1) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc1[bt] += float(s);
            }
        }
    }
    device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                      (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = simd_sum(acc1[bt]);
        if (lane == 0) {
            Y[uint64_t(bt) * M_mat + row0]     = v0;
            Y[uint64_t(bt) * M_mat + row0 + 1] = v1;
        }
    }
}

kernel void k_fused_qkv_batch_q4(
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
    const uint grow = (tgp.x * 2 + sg) * 2;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint M_mat = p.m_end[mat] - prev_end;
    const uint nb = p.K >> 5;
    device const block_q4_0* W = (device const block_q4_0*)(W_base + p.w_off[mat]);
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * p.K;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        {
            device const block_q4_0* bk = W + uint64_t(row0) * nb + ib;
            device const uint8_t* qs = bk->qs;
            half d = bk->d;
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            half4 w0 = (half4(a & 0x0Fu) - 8.0h) * d, w1 = (half4(b & 0x0Fu) - 8.0h) * d;
            half4 w2 = (half4(c & 0x0Fu) - 8.0h) * d, w3 = (half4(e & 0x0Fu) - 8.0h) * d;
            half4 w4 = (half4(a >> 4)    - 8.0h) * d, w5 = (half4(b >> 4)    - 8.0h) * d;
            half4 w6 = (half4(c >> 4)    - 8.0h) * d, w7 = (half4(e >> 4)    - 8.0h) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc0[bt] += float(s);
            }
        }
        {
            device const block_q4_0* bk = W + uint64_t(row0 + 1) * nb + ib;
            device const uint8_t* qs = bk->qs;
            half d = bk->d;
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            half4 w0 = (half4(a & 0x0Fu) - 8.0h) * d, w1 = (half4(b & 0x0Fu) - 8.0h) * d;
            half4 w2 = (half4(c & 0x0Fu) - 8.0h) * d, w3 = (half4(e & 0x0Fu) - 8.0h) * d;
            half4 w4 = (half4(a >> 4)    - 8.0h) * d, w5 = (half4(b >> 4)    - 8.0h) * d;
            half4 w6 = (half4(c >> 4)    - 8.0h) * d, w7 = (half4(e >> 4)    - 8.0h) * d;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * p.K + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc1[bt] += float(s);
            }
        }
    }
    device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                      (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = simd_sum(acc1[bt]);
        if (lane == 0) {
            Y[uint64_t(bt) * M_mat + row0]     = v0;
            Y[uint64_t(bt) * M_mat + row0 + 1] = v1;
        }
    }
}

kernel void k_fused_qkv_batch_bf16(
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
    const uint grow = (tgp.x * 2 + sg) * 2;
    uint mat = 0, prev_end = 0;
    while (mat < p.n_mats && grow >= p.m_end[mat]) { prev_end = p.m_end[mat]; mat++; }
    if (mat >= p.n_mats) return;
    const uint row0 = grow - prev_end;
    const uint M_mat = p.m_end[mat] - prev_end;
    const uint K = p.K, K4 = K >> 2;
    device const uint16_t* W = (device const uint16_t*)(W_base + p.w_off[mat]);
    device const float* X = X_base + uint64_t(p.x_idx[mat]) * FC_B * K;
    device const ushort4* r0 = (device const ushort4*)(W + uint64_t(row0) * K);
    device const ushort4* r1 = (device const ushort4*)(W + uint64_t(row0 + 1) * K);

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint k = lane; k < K4; k += 32) {
        float4 w0 = bf16x4_to_f32(r0[k]);
        float4 w1 = bf16x4_to_f32(r1[k]);
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float4 xv = ((device const float4*)(X + uint64_t(bt) * K))[k];
            acc0[bt] += dot(w0, xv);
            acc1[bt] += dot(w1, xv);
        }
    }
    device float* Y = (mat==0)?Y_q : (mat==1)?Y_gate : (mat==2)?Y_r : (mat==3)?Y_sink :
                      (mat==4)?Y_k : (mat==5)?Y_v : (mat==6)?Y_dk : Y_dv;
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) {
        float v0 = simd_sum(acc0[bt]);
        float v1 = simd_sum(acc1[bt]);
        if (lane == 0) {
            Y[uint64_t(bt) * M_mat + row0]     = v0;
            Y[uint64_t(bt) * M_mat + row0 + 1] = v1;
        }
    }
}

// ============================================================================
// 0c. Single-Pass Batched LM Head Argmax (reads output.weight ONCE for all FC_B tokens!)
// ============================================================================
kernel void k_lm_head_batch_q8_fc(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            p_val [[buffer(2)]],
    device int32_t*          p_id  [[buffer(3)]],
    constant uint&           V     [[buffer(4)]],
    constant uint&           D     [[buffer(5)]],
    constant SampleParams&   sp    [[buffer(6)]],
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
            device const block_q8_0* bk = W + uint64_t(row) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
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
            float v = sample_score(simd_sum(acc[bt]), sp, bt, row);
            if (lane == 0 && v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(row); }
        }
    }

    threadgroup float sh_v[8][4];
    threadgroup int32_t sh_i[8][4];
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
                if (sh_v[bt][k] > bv || (sh_v[bt][k] == bv && sh_i[bt][k] < bi)) {
                    bv = sh_v[bt][k]; bi = sh_i[bt][k];
                }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

kernel void k_lm_head_batch_q4_fc(
    device const block_q4_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            p_val [[buffer(2)]],
    device int32_t*          p_id  [[buffer(3)]],
    constant uint&           V     [[buffer(4)]],
    constant uint&           D     [[buffer(5)]],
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
            device const block_q4_0* bk = W + uint64_t(row) * nb + ib;
            device const uint8_t* qs = bk->qs;
            float d = float(bk->d);
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            float4 w0 = float4(a & 0x0Fu) - 8.0f, w1 = float4(b & 0x0Fu) - 8.0f;
            float4 w2 = float4(c & 0x0Fu) - 8.0f, w3 = float4(e & 0x0Fu) - 8.0f;
            float4 w4 = float4(a >> 4)    - 8.0f, w5 = float4(b >> 4)    - 8.0f;
            float4 w6 = float4(c >> 4)    - 8.0f, w7 = float4(e >> 4)    - 8.0f;
            uint k_base = ib * 32;
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                device const float4* x4 = (device const float4*)(X + uint64_t(bt) * D + k_base);
                float s = dot(w0, x4[0]) + dot(w1, x4[1]) + dot(w2, x4[2]) + dot(w3, x4[3]) +
                          dot(w4, x4[4]) + dot(w5, x4[5]) + dot(w6, x4[6]) + dot(w7, x4[7]);
                acc[bt] += s * d;
            }
        }
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float v = simd_sum(acc[bt]);
            if (lane == 0 && v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(row); }
        }
    }

    threadgroup float sh_v[8][4];
    threadgroup int32_t sh_i[8][4];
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
                if (sh_v[bt][k] > bv || (sh_v[bt][k] == bv && sh_i[bt][k] < bi)) {
                    bv = sh_v[bt][k]; bi = sh_i[bt][k];
                }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

kernel void k_lm_head_batch_bf16_fc(
    device const uint16_t* W     [[buffer(0)]],
    device const float*    X     [[buffer(1)]],
    device float*          p_val [[buffer(2)]],
    device int32_t*        p_id  [[buffer(3)]],
    constant uint&         V     [[buffer(4)]],
    constant uint&         D     [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint D4 = D >> 2;
    const uint rows_per_tg = 512;
    const uint row_start = tgp.x * rows_per_tg;
    const uint row_end = min(V, row_start + rows_per_tg);

    float best_v[8]; int32_t best_i[8];
    #pragma unroll
    for (uint bt = 0; bt < FC_B; ++bt) { best_v[bt] = -1e30f; best_i[bt] = 0; }

    for (uint row = row_start + sg; row < row_end; row += 4) {
        device const ushort4* wr = (device const ushort4*)(W + uint64_t(row) * D);
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint k = lane; k < D4; k += 32) {
            float4 wv = bf16x4_to_f32(wr[k]);
            #pragma unroll
            for (uint bt = 0; bt < FC_B; ++bt) {
                float4 xv = ((device const float4*)(X + uint64_t(bt) * D))[k];
                acc[bt] += dot(wv, xv);
            }
        }
        #pragma unroll
        for (uint bt = 0; bt < FC_B; ++bt) {
            float v = simd_sum(acc[bt]);
            if (lane == 0 && v > best_v[bt]) { best_v[bt] = v; best_i[bt] = int32_t(row); }
        }
    }

    threadgroup float sh_v[8][4];
    threadgroup int32_t sh_i[8][4];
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
                if (sh_v[bt][k] > bv || (sh_v[bt][k] == bv && sh_i[bt][k] < bi)) {
                    bv = sh_v[bt][k]; bi = sh_i[bt][k];
                }
            }
            p_val[uint64_t(bt) * n_tgs + tgp.x] = bv;
            p_id[uint64_t(bt) * n_tgs + tgp.x] = bi;
        }
    }
}

// ============================================================================
// A. Exact ShortConv with Per-Token State History for Lossless Spec Rollback
// ============================================================================
kernel void k_fused_shortconv_spec(
    device const float* x         [[buffer(0)]],
    device const float* w         [[buffer(1)]],
    device const float* dyn       [[buffer(2)]],
    device float*       state     [[buffer(3)]], // [C, 3]
    device float*       state_his [[buffer(4)]], // [MAX_B, C, 3]
    device float*       out       [[buffer(5)]],
    device const float* res_add   [[buffer(6)]],
    constant ConvParams& p        [[buffer(7)]],
    constant uint&       add_res  [[buffer(8)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    float4 wv = *(device const float4*)(w + c * 4);
    uint head = p.has_dyn ? (c / (p.C / p.n_heads)) : 0;

    float a0 = 0, a1 = 0, a2 = 0;
    for (uint b = 0; b < p.B; ++b) {
        if (p.branch_b_start > 0 && b == p.branch_b_start) { h0 = a0; h1 = a1; h2 = a2; }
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
        if (b == 0) { a0 = h0; a1 = h1; a2 = h2; }
        uint64_t hoff = (uint64_t(b) * p.C + c) * 3;
        state_his[hoff + 0] = h0;
        state_his[hoff + 1] = h1;
        state_his[hoff + 2] = h2;
    }
    state[c * 3 + 0] = h0;
    state[c * 3 + 1] = h1;
    state[c * 3 + 2] = h2;
}

// ============================================================================
// B. Zero-Spill Indirect Expert-Deduplicated Batched MoE Verify (B = 2..8)
// ============================================================================
struct UniqueExpList {
    uint32_t n_unique;
    uint32_t gu_grid[3]; // Indirect args for GU: { (FF+3)/4, n_unique, 1 }
    uint32_t dn_grid[3]; // Indirect args for DN: { (D+7)/8,  n_unique, 1 }
    int32_t  eids[64];
    uint8_t  ntoks[64];
    uint8_t  tok_b[64][8];
    uint8_t  tok_k[64][8];
};

kernel void k_moe_build_unique(
    device const int32_t* top_ids [[buffer(0)]], // [B, 8]
    device UniqueExpList* ulist   [[buffer(1)]],
    constant uint&        B       [[buffer(2)]],
    constant uint&        gu_x    [[buffer(3)]],
    constant uint&        dn_x    [[buffer(4)]],
    constant uint&        top_k   [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    uint n = 0;
    for (uint b = 0; b < B; ++b) {
        for (uint k = 0; k < top_k; ++k) {
            int32_t eid = top_ids[b * 8 + k];
            uint found = n;
            for (uint u = 0; u < n; ++u) {
                if (ulist->eids[u] == eid) { found = u; break; }
            }
            if (found == n) {
                ulist->eids[n] = eid;
                ulist->ntoks[n] = 1;
                ulist->tok_b[n][0] = uint8_t(b);
                ulist->tok_k[n][0] = uint8_t(k);
                n++;
            } else {
                uint c = ulist->ntoks[found];
                ulist->tok_b[found][c] = uint8_t(b);
                ulist->tok_k[found][c] = uint8_t(k);
                ulist->ntoks[found] = uint8_t(c + 1);
            }
        }
    }
    ulist->n_unique = n;
    ulist->gu_grid[0] = gu_x; ulist->gu_grid[1] = n; ulist->gu_grid[2] = 1;
    ulist->dn_grid[0] = dn_x; ulist->dn_grid[1] = n; ulist->dn_grid[2] = 1;
}

// ZERO-SPILL Register-Specialized Deduplicated NVFP4 Gate+Up+SiTU!
// Pure scalar registers for nt=1, nt=2, nt=3, and chunks-of-4 for nt>=4!
kernel void k_moe_gu_situ_dedup_nvfp4(
    device const block_nvfp4*   W_gu    [[buffer(0)]],
    device const float*         W_scale [[buffer(1)]],
    device const float*         X       [[buffer(2)]], // [B, D]
    device const UniqueExpList* ulist   [[buffer(3)]],
    device float*               H_out   [[buffer(4)]], // [B, 8, FF]
    constant MoeParams&         p       [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile, y=u(0..n_unique-1)
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb = p.D >> 6;
    const uint nsb = p.D >> 4;
    const uint64_t exp_stride = uint64_t(2 * p.FF) * nb;
    device const block_nvfp4* W_exp = W_gu + uint64_t(eid) * exp_stride;
    const bool h1 = (row0 + 1 < p.FF);
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0];
        const uint k0 = ulist->tok_k[u][0];
        device const float* xb0 = X + uint64_t(b0) * p.D;
        float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4 = (device const float4*)(xb0 + sb * 16);
            float4 y0 = y4[0], y1 = y4[2], y2 = y4[1], y3 = y4[3];

            device const block_nvfp4& bg0 = W_exp[uint64_t(row0) * nb + ib];
            device const uint32_t* pg0 = (device const uint32_t*)(bg0.qs + sub * 8);
            g0 += (dot(y0, e2m1_lo4(pg0[0])) + dot(y1, e2m1_hi4(pg0[0])) +
                   dot(y2, e2m1_lo4(pg0[1])) + dot(y3, e2m1_hi4(pg0[1]))) * (ue4m3_to_fp32(bg0.d[sub]) * 16384.0f);

            device const block_nvfp4& bu0 = W_exp[uint64_t(p.FF + row0) * nb + ib];
            device const uint32_t* pu0 = (device const uint32_t*)(bu0.qs + sub * 8);
            u0 += (dot(y0, e2m1_lo4(pu0[0])) + dot(y1, e2m1_hi4(pu0[0])) +
                   dot(y2, e2m1_lo4(pu0[1])) + dot(y3, e2m1_hi4(pu0[1]))) * (ue4m3_to_fp32(bu0.d[sub]) * 16384.0f);

            if (h1) {
                device const block_nvfp4& bg1 = W_exp[uint64_t(row0 + 1) * nb + ib];
                device const uint32_t* pg1 = (device const uint32_t*)(bg1.qs + sub * 8);
                g1 += (dot(y0, e2m1_lo4(pg1[0])) + dot(y1, e2m1_hi4(pg1[0])) +
                       dot(y2, e2m1_lo4(pg1[1])) + dot(y3, e2m1_hi4(pg1[1]))) * (ue4m3_to_fp32(bg1.d[sub]) * 16384.0f);

                device const block_nvfp4& bu1 = W_exp[uint64_t(p.FF + row0 + 1) * nb + ib];
                device const uint32_t* pu1 = (device const uint32_t*)(bu1.qs + sub * 8);
                u1 += (dot(y0, e2m1_lo4(pu1[0])) + dot(y1, e2m1_hi4(pu1[0])) +
                       dot(y2, e2m1_lo4(pu1[1])) + dot(y3, e2m1_hi4(pu1[1]))) * (ue4m3_to_fp32(bu1.d[sub]) * 16384.0f);
            }
        }
        g0 = simd_sum(g0) * sc; u0 = simd_sum(u0) * sc;
        g1 = simd_sum(g1) * sc; u1 = simd_sum(u1) * sc;
        if (lane == 0) {
            uint64_t base = (uint64_t(b0) * 8 + k0) * p.FF;
            if (row0 < p.FF) H_out[base + row0] = (p.situ_beta * tanh(g0 / p.situ_beta) * fast_sigmoid(g0)) * (p.situ_lbeta * tanh(u0 / p.situ_lbeta));
            if (h1)          H_out[base + row0 + 1] = (p.situ_beta * tanh(g1 / p.situ_beta) * fast_sigmoid(g1)) * (p.situ_lbeta * tanh(u1 / p.situ_lbeta));
        }
        return;
    }

    if (nt == 2) {
        const uint b0 = ulist->tok_b[u][0], b1 = ulist->tok_b[u][1];
        const uint k0 = ulist->tok_k[u][0], k1 = ulist->tok_k[u][1];
        device const float* xb0 = X + uint64_t(b0) * p.D;
        device const float* xb1 = X + uint64_t(b1) * p.D;
        float g0_0=0, g0_1=0, u0_0=0, u0_1=0, g1_0=0, g1_1=0, u1_0=0, u1_1=0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4_0 = (device const float4*)(xb0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(xb1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];

            {
                device const block_nvfp4& bg = W_exp[uint64_t(row0) * nb + ib];
                device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub * 8);
                float d = ue4m3_to_fp32(bg.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4(pg[0]), w1=e2m1_hi4(pg[0]), w2=e2m1_lo4(pg[1]), w3=e2m1_hi4(pg[1]);
                g0_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                g0_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
            }
            {
                device const block_nvfp4& bu = W_exp[uint64_t(p.FF + row0) * nb + ib];
                device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub * 8);
                float d = ue4m3_to_fp32(bu.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4(pu[0]), w1=e2m1_hi4(pu[0]), w2=e2m1_lo4(pu[1]), w3=e2m1_hi4(pu[1]);
                u0_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                u0_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
            }
            if (h1) {
                device const block_nvfp4& bg = W_exp[uint64_t(row0 + 1) * nb + ib];
                device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub * 8);
                float d = ue4m3_to_fp32(bg.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4(pg[0]), w1=e2m1_hi4(pg[0]), w2=e2m1_lo4(pg[1]), w3=e2m1_hi4(pg[1]);
                g1_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                g1_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;

                device const block_nvfp4& bu = W_exp[uint64_t(p.FF + row0 + 1) * nb + ib];
                device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub * 8);
                float du = ue4m3_to_fp32(bu.d[sub]) * 16384.0f;
                float4 wu0=e2m1_lo4(pu[0]), wu1=e2m1_hi4(pu[0]), wu2=e2m1_lo4(pu[1]), wu3=e2m1_hi4(pu[1]);
                u1_0 += (dot(y00,wu0)+dot(y01,wu1)+dot(y02,wu2)+dot(y03,wu3)) * du;
                u1_1 += (dot(y10,wu0)+dot(y11,wu1)+dot(y12,wu2)+dot(y13,wu3)) * du;
            }
        }
        g0_0=simd_sum(g0_0)*sc; u0_0=simd_sum(u0_0)*sc; g1_0=simd_sum(g1_0)*sc; u1_0=simd_sum(u1_0)*sc;
        g0_1=simd_sum(g0_1)*sc; u0_1=simd_sum(u0_1)*sc; g1_1=simd_sum(g1_1)*sc; u1_1=simd_sum(u1_1)*sc;
        if (lane == 0) {
            uint64_t base0 = (uint64_t(b0) * 8 + k0) * p.FF;
            uint64_t base1 = (uint64_t(b1) * 8 + k1) * p.FF;
            if (row0 < p.FF) {
                H_out[base0 + row0] = (p.situ_beta * tanh(g0_0 / p.situ_beta) * fast_sigmoid(g0_0)) * (p.situ_lbeta * tanh(u0_0 / p.situ_lbeta));
                H_out[base1 + row0] = (p.situ_beta * tanh(g0_1 / p.situ_beta) * fast_sigmoid(g0_1)) * (p.situ_lbeta * tanh(u0_1 / p.situ_lbeta));
            }
            if (h1) {
                H_out[base0 + row0 + 1] = (p.situ_beta * tanh(g1_0 / p.situ_beta) * fast_sigmoid(g1_0)) * (p.situ_lbeta * tanh(u1_0 / p.situ_lbeta));
                H_out[base1 + row0 + 1] = (p.situ_beta * tanh(g1_1 / p.situ_beta) * fast_sigmoid(g1_1)) * (p.situ_lbeta * tanh(u1_1 / p.situ_lbeta));
            }
        }
        return;
    }

    // nt >= 3: process in pure-register chunks of up to 4 tokens (ZERO stack spills!)
    for (uint ti = 0; ti < nt; ti += 4) {
        const uint rem = min(4u, nt - ti);
        const uint b0 = ulist->tok_b[u][ti + 0];
        const uint b1 = (rem > 1) ? ulist->tok_b[u][ti + 1] : b0;
        const uint b2 = (rem > 2) ? ulist->tok_b[u][ti + 2] : b0;
        const uint b3 = (rem > 3) ? ulist->tok_b[u][ti + 3] : b0;
        device const float* xb0 = X + uint64_t(b0) * p.D;
        device const float* xb1 = X + uint64_t(b1) * p.D;
        device const float* xb2 = X + uint64_t(b2) * p.D;
        device const float* xb3 = X + uint64_t(b3) * p.D;
        float g0_0=0,g0_1=0,g0_2=0,g0_3=0, u0_0=0,u0_1=0,u0_2=0,u0_3=0;
        float g1_0=0,g1_1=0,g1_2=0,g1_3=0, u1_0=0,u1_1=0,u1_2=0,u1_3=0;

        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4_0 = (device const float4*)(xb0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(xb1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            device const float4* y4_2 = (device const float4*)(xb2 + sb * 16);
            float4 y20=y4_2[0], y21=y4_2[2], y22=y4_2[1], y23=y4_2[3];
            device const float4* y4_3 = (device const float4*)(xb3 + sb * 16);
            float4 y30=y4_3[0], y31=y4_3[2], y32=y4_3[1], y33=y4_3[3];

            {
                device const block_nvfp4& bg = W_exp[uint64_t(row0) * nb + ib];
                device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub * 8);
                float d = ue4m3_to_fp32(bg.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4(pg[0]), w1=e2m1_hi4(pg[0]), w2=e2m1_lo4(pg[1]), w3=e2m1_hi4(pg[1]);
                g0_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                g0_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
                g0_2 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3)) * d;
                if (rem > 3) g0_3 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3)) * d;
            }
            {
                device const block_nvfp4& bu = W_exp[uint64_t(p.FF + row0) * nb + ib];
                device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub * 8);
                float d = ue4m3_to_fp32(bu.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4(pu[0]), w1=e2m1_hi4(pu[0]), w2=e2m1_lo4(pu[1]), w3=e2m1_hi4(pu[1]);
                u0_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                u0_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
                u0_2 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3)) * d;
                if (rem > 3) u0_3 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3)) * d;
            }
            if (h1) {
                device const block_nvfp4& bg = W_exp[uint64_t(row0 + 1) * nb + ib];
                device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub * 8);
                float d = ue4m3_to_fp32(bg.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4(pg[0]), w1=e2m1_hi4(pg[0]), w2=e2m1_lo4(pg[1]), w3=e2m1_hi4(pg[1]);
                g1_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                g1_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
                g1_2 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3)) * d;
                if (rem > 3) g1_3 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3)) * d;

                device const block_nvfp4& bu = W_exp[uint64_t(p.FF + row0 + 1) * nb + ib];
                device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub * 8);
                float du = ue4m3_to_fp32(bu.d[sub]) * 16384.0f;
                float4 wu0=e2m1_lo4(pu[0]), wu1=e2m1_hi4(pu[0]), wu2=e2m1_lo4(pu[1]), wu3=e2m1_hi4(pu[1]);
                u1_0 += (dot(y00,wu0)+dot(y01,wu1)+dot(y02,wu2)+dot(y03,wu3)) * du;
                u1_1 += (dot(y10,wu0)+dot(y11,wu1)+dot(y12,wu2)+dot(y13,wu3)) * du;
                u1_2 += (dot(y20,wu0)+dot(y21,wu1)+dot(y22,wu2)+dot(y23,wu3)) * du;
                if (rem > 3) u1_3 += (dot(y30,wu0)+dot(y31,wu1)+dot(y32,wu2)+dot(y33,wu3)) * du;
            }
        }
        g0_0=simd_sum(g0_0)*sc; u0_0=simd_sum(u0_0)*sc; g1_0=simd_sum(g1_0)*sc; u1_0=simd_sum(u1_0)*sc;
        g0_1=simd_sum(g0_1)*sc; u0_1=simd_sum(u0_1)*sc; g1_1=simd_sum(g1_1)*sc; u1_1=simd_sum(u1_1)*sc;
        g0_2=simd_sum(g0_2)*sc; u0_2=simd_sum(u0_2)*sc; g1_2=simd_sum(g1_2)*sc; u1_2=simd_sum(u1_2)*sc;
        g0_3=simd_sum(g0_3)*sc; u0_3=simd_sum(u0_3)*sc; g1_3=simd_sum(g1_3)*sc; u1_3=simd_sum(u1_3)*sc;
        if (lane == 0) {
            uint64_t base0 = (uint64_t(b0) * 8 + ulist->tok_k[u][ti+0]) * p.FF;
            if (row0 < p.FF) H_out[base0 + row0] = (p.situ_beta * tanh(g0_0 / p.situ_beta) * fast_sigmoid(g0_0)) * (p.situ_lbeta * tanh(u0_0 / p.situ_lbeta));
            if (h1) H_out[base0 + row0 + 1] = (p.situ_beta * tanh(g1_0 / p.situ_beta) * fast_sigmoid(g1_0)) * (p.situ_lbeta * tanh(u1_0 / p.situ_lbeta));
            if (rem > 1) {
                uint64_t base1 = (uint64_t(b1) * 8 + ulist->tok_k[u][ti+1]) * p.FF;
                if (row0 < p.FF) H_out[base1 + row0] = (p.situ_beta * tanh(g0_1 / p.situ_beta) * fast_sigmoid(g0_1)) * (p.situ_lbeta * tanh(u0_1 / p.situ_lbeta));
                if (h1) H_out[base1 + row0 + 1] = (p.situ_beta * tanh(g1_1 / p.situ_beta) * fast_sigmoid(g1_1)) * (p.situ_lbeta * tanh(u1_1 / p.situ_lbeta));
            }
            if (rem > 2) {
                uint64_t base2 = (uint64_t(b2) * 8 + ulist->tok_k[u][ti+2]) * p.FF;
                if (row0 < p.FF) H_out[base2 + row0] = (p.situ_beta * tanh(g0_2 / p.situ_beta) * fast_sigmoid(g0_2)) * (p.situ_lbeta * tanh(u0_2 / p.situ_lbeta));
                if (h1) H_out[base2 + row0 + 1] = (p.situ_beta * tanh(g1_2 / p.situ_beta) * fast_sigmoid(g1_2)) * (p.situ_lbeta * tanh(u1_2 / p.situ_lbeta));
            }
            if (rem > 3) {
                uint64_t base3 = (uint64_t(b3) * 8 + ulist->tok_k[u][ti+3]) * p.FF;
                if (row0 < p.FF) H_out[base3 + row0] = (p.situ_beta * tanh(g0_3 / p.situ_beta) * fast_sigmoid(g0_3)) * (p.situ_lbeta * tanh(u0_3 / p.situ_lbeta));
                if (h1) H_out[base3 + row0 + 1] = (p.situ_beta * tanh(g1_3 / p.situ_beta) * fast_sigmoid(g1_3)) * (p.situ_lbeta * tanh(u1_3 / p.situ_lbeta));
            }
        }
    }
}

// ZERO-SPILL Register-Specialized Deduplicated NVFP4 Down!
kernel void k_moe_dn_dedup_nvfp4(
    device const block_nvfp4*   W_down  [[buffer(0)]],
    device const float*         W_scale [[buffer(1)]],
    device const float*         H_in    [[buffer(2)]], // [B, 8, FF]
    device const UniqueExpList* ulist   [[buffer(3)]],
    device const float*         top_w   [[buffer(4)]], // [B, 8]
    device float*               Y_part  [[buffer(5)]], // [B, 8, D]
    constant MoeParams&         p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile(0..D/8-1), y=u(0..n_unique-1)
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nb = p.FF >> 6;
    const uint nsb = p.FF >> 4;
    const uint64_t exp_stride = uint64_t(p.D) * nb;
    device const block_nvfp4* W_exp = W_down + uint64_t(eid) * exp_stride;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* h0 = H_in + (uint64_t(b0) * 8 + k0) * p.FF;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4 = (device const float4*)(h0 + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            device const block_nvfp4& bk0 = W_exp[uint64_t(row0+0)*nb + ib];
            device const uint32_t* p0 = (device const uint32_t*)(bk0.qs + sub*8);
            a0 += (dot(y0,e2m1_lo4(p0[0]))+dot(y1,e2m1_hi4(p0[0]))+dot(y2,e2m1_lo4(p0[1]))+dot(y3,e2m1_hi4(p0[1])))*(ue4m3_to_fp32(bk0.d[sub])*16384.0f);
            device const block_nvfp4& bk1 = W_exp[uint64_t(row0+1)*nb + ib];
            device const uint32_t* p1 = (device const uint32_t*)(bk1.qs + sub*8);
            a1 += (dot(y0,e2m1_lo4(p1[0]))+dot(y1,e2m1_hi4(p1[0]))+dot(y2,e2m1_lo4(p1[1]))+dot(y3,e2m1_hi4(p1[1])))*(ue4m3_to_fp32(bk1.d[sub])*16384.0f);
            device const block_nvfp4& bk2 = W_exp[uint64_t(row0+2)*nb + ib];
            device const uint32_t* p2 = (device const uint32_t*)(bk2.qs + sub*8);
            a2 += (dot(y0,e2m1_lo4(p2[0]))+dot(y1,e2m1_hi4(p2[0]))+dot(y2,e2m1_lo4(p2[1]))+dot(y3,e2m1_hi4(p2[1])))*(ue4m3_to_fp32(bk2.d[sub])*16384.0f);
            device const block_nvfp4& bk3 = W_exp[uint64_t(row0+3)*nb + ib];
            device const uint32_t* p3 = (device const uint32_t*)(bk3.qs + sub*8);
            a3 += (dot(y0,e2m1_lo4(p3[0]))+dot(y1,e2m1_hi4(p3[0]))+dot(y2,e2m1_lo4(p3[1]))+dot(y3,e2m1_hi4(p3[1])))*(ue4m3_to_fp32(bk3.d[sub])*16384.0f);
        }
        float wm = top_w[b0 * 8 + k0] * sc;
        a0 = simd_sum(a0)*wm; a1 = simd_sum(a1)*wm; a2 = simd_sum(a2)*wm; a3 = simd_sum(a3)*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(b0) * 8 + k0) * p.D + row0;
            dst[0]=a0; dst[1]=a1; dst[2]=a2; dst[3]=a3;
        }
        return;
    }

    if (nt == 2) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        const uint b1 = ulist->tok_b[u][1], k1 = ulist->tok_k[u][1];
        device const float* h0 = H_in + (uint64_t(b0) * 8 + k0) * p.FF;
        device const float* h1 = H_in + (uint64_t(b1) * 8 + k1) * p.FF;
        float a00=0,a01=0, a10=0,a11=0, a20=0,a21=0, a30=0,a31=0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4_0 = (device const float4*)(h0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(h1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+0)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a00 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a01 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+1)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a10 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a11 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+2)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a20 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a21 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+3)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a30 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a31 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
        }
        float wm0 = top_w[b0*8+k0]*sc, wm1 = top_w[b1*8+k1]*sc;
        a00=simd_sum(a00)*wm0; a10=simd_sum(a10)*wm0; a20=simd_sum(a20)*wm0; a30=simd_sum(a30)*wm0;
        a01=simd_sum(a01)*wm1; a11=simd_sum(a11)*wm1; a21=simd_sum(a21)*wm1; a31=simd_sum(a31)*wm1;
        if (lane == 0) {
            device float* d0 = Y_part + (uint64_t(b0)*8+k0)*p.D + row0; d0[0]=a00; d0[1]=a10; d0[2]=a20; d0[3]=a30;
            device float* d1 = Y_part + (uint64_t(b1)*8+k1)*p.D + row0; d1[0]=a01; d1[1]=a11; d1[2]=a21; d1[3]=a31;
        }
        return;
    }

    // nt >= 3: chunks of 4 in pure registers!
    for (uint ti = 0; ti < nt; ti += 4) {
        const uint rem = min(4u, nt - ti);
        const uint b0 = ulist->tok_b[u][ti+0], k0 = ulist->tok_k[u][ti+0];
        const uint b1 = (rem>1)?ulist->tok_b[u][ti+1]:b0, k1 = (rem>1)?ulist->tok_k[u][ti+1]:k0;
        const uint b2 = (rem>2)?ulist->tok_b[u][ti+2]:b0, k2 = (rem>2)?ulist->tok_k[u][ti+2]:k0;
        const uint b3 = (rem>3)?ulist->tok_b[u][ti+3]:b0, k3 = (rem>3)?ulist->tok_k[u][ti+3]:k0;
        device const float* h0 = H_in + (uint64_t(b0)*8+k0)*p.FF;
        device const float* h1 = H_in + (uint64_t(b1)*8+k1)*p.FF;
        device const float* h2 = H_in + (uint64_t(b2)*8+k2)*p.FF;
        device const float* h3 = H_in + (uint64_t(b3)*8+k3)*p.FF;
        float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
        float a20=0,a21=0,a22=0,a23=0, a30=0,a31=0,a32=0,a33=0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4_0 = (device const float4*)(h0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(h1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            device const float4* y4_2 = (device const float4*)(h2 + sb * 16);
            float4 y20=y4_2[0], y21=y4_2[2], y22=y4_2[1], y23=y4_2[3];
            device const float4* y4_3 = (device const float4*)(h3 + sb * 16);
            float4 y30=y4_3[0], y31=y4_3[2], y32=y4_3[1], y33=y4_3[3];
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+0)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a00 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a01 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
                a02 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3))*d;
                if (rem > 3) a03 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+1)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a10 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a11 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
                a12 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3))*d;
                if (rem > 3) a13 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+2)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a20 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a21 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
                a22 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3))*d;
                if (rem > 3) a23 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+3)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4(pv[0]),w1=e2m1_hi4(pv[0]),w2=e2m1_lo4(pv[1]),w3=e2m1_hi4(pv[1]);
                a30 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a31 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
                a32 += (dot(y20,w0)+dot(y21,w1)+dot(y22,w2)+dot(y23,w3))*d;
                if (rem > 3) a33 += (dot(y30,w0)+dot(y31,w1)+dot(y32,w2)+dot(y33,w3))*d;
            }
        }
        float wm0=top_w[b0*8+k0]*sc, wm1=top_w[b1*8+k1]*sc, wm2=top_w[b2*8+k2]*sc, wm3=top_w[b3*8+k3]*sc;
        a00=simd_sum(a00)*wm0; a10=simd_sum(a10)*wm0; a20=simd_sum(a20)*wm0; a30=simd_sum(a30)*wm0;
        a01=simd_sum(a01)*wm1; a11=simd_sum(a11)*wm1; a21=simd_sum(a21)*wm1; a31=simd_sum(a31)*wm1;
        a02=simd_sum(a02)*wm2; a12=simd_sum(a12)*wm2; a22=simd_sum(a22)*wm2; a32=simd_sum(a32)*wm2;
        a03=simd_sum(a03)*wm3; a13=simd_sum(a13)*wm3; a23=simd_sum(a23)*wm3; a33=simd_sum(a33)*wm3;
        if (lane == 0) {
            device float* d0 = Y_part + (uint64_t(b0)*8+k0)*p.D + row0; d0[0]=a00; d0[1]=a10; d0[2]=a20; d0[3]=a30;
            if (rem > 1) { device float* d1 = Y_part + (uint64_t(b1)*8+k1)*p.D + row0; d1[0]=a01; d1[1]=a11; d1[2]=a21; d1[3]=a31; }
            if (rem > 2) { device float* d2 = Y_part + (uint64_t(b2)*8+k2)*p.D + row0; d2[0]=a02; d2[1]=a12; d2[2]=a22; d2[3]=a32; }
            if (rem > 3) { device float* d3 = Y_part + (uint64_t(b3)*8+k3)*p.D + row0; d3[0]=a03; d3[1]=a13; d3[2]=a23; d3[3]=a33; }
        }
    }
}

kernel void k_moe_reduce8(
    device const float* Y_part [[buffer(0)]], // [B, 8, D]
    device float*       Y_out  [[buffer(1)]], // [B, D]
    constant uint&      D      [[buffer(2)]],
    constant uint&      top_k  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, b = gid.y;
    uint D4 = D >> 2;
    if (i >= D4) return;
    float4 sum = float4(0.0f);
    for (uint k = 0; k < top_k; ++k) {
        sum += ((device const float4*)(Y_part + (uint64_t(b) * 8 + k) * D))[i];
    }
    ((device float4*)(Y_out + uint64_t(b) * D))[i] = sum;
}

// ============================================================================
// C. DSpark Target Feature Mixing & KV Injection (3 layers + f_rnn)
// ============================================================================
kernel void k_dspark_mix_features(
    device const float* feats      [[buffer(0)]], // [4, MAX_B, D]
    device const float* fuse_w     [[buffer(1)]], // [4, 4]
    device const float* norm_w     [[buffer(2)]], // [D]
    device float*       out        [[buffer(3)]], // [B, D]
    constant uint&      row_idx    [[buffer(4)]],
    constant uint&      D          [[buffer(5)]],
    constant uint&      max_b      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint b   [[threadgroup_position_in_grid]])
{
    const uint D4 = D >> 2;
    const uint i0 = tid, i1 = tid + 256, i2 = tid + 512;
    const bool has2 = (i2 < D4);

    float fw0 = fuse_w[row_idx * 4 + 0], fw1 = fuse_w[row_idx * 4 + 1];
    float fw2 = fuse_w[row_idx * 4 + 2], fw3 = fuse_w[row_idx * 4 + 3];
    float mx = max(max(fw0, fw1), max(fw2, fw3));
    float e0 = exp(fw0 - mx), e1 = exp(fw1 - mx), e2 = exp(fw2 - mx), e3 = exp(fw3 - mx);
    float invs = 1.0f / (e0 + e1 + e2 + e3);
    e0 *= invs; e1 *= invs; e2 *= invs; e3 *= invs;

    device const float4* f0 = (device const float4*)(feats + (0 * uint64_t(max_b) + b) * D);
    device const float4* f1 = (device const float4*)(feats + (1 * uint64_t(max_b) + b) * D);
    device const float4* f2 = (device const float4*)(feats + (2 * uint64_t(max_b) + b) * D);
    device const float4* f3 = (device const float4*)(feats + (3 * uint64_t(max_b) + b) * D);

    float4 o0 = f0[i0]*e0 + f1[i0]*e1 + f2[i0]*e2 + f3[i0]*e3;
    float4 o1 = f0[i1]*e0 + f1[i1]*e1 + f2[i1]*e2 + f3[i1]*e3;
    float4 o2 = has2 ? (f0[i2]*e0 + f1[i2]*e1 + f2[i2]*e2 + f3[i2]*e3) : float4(0.0f);

    float ss = simd_sum(dot(o0, o0) + dot(o1, o1) + dot(o2, o2));
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float tot = simd_sum(tid < 8 ? sh[tid] : 0.0f);
        if (tid == 0) sh[0] = rsqrt(tot / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];
    device const float4* nw = (device const float4*)norm_w;
    device float4* dst = (device float4*)(out + uint64_t(b) * D);
    dst[i0] = o0 * inv * nw[i0];
    dst[i1] = o1 * inv * nw[i1];
    if (has2) dst[i2] = o2 * inv * nw[i2];
}

struct DSparkRopeParams {
    uint pos0;
    uint n_heads;
    uint kv_cap;
    uint is_swa;
    uint store_cache;
    float freq_base;
};

kernel void k_dspark_qk_norm_rope(
    device float*       X       [[buffer(0)]],
    device const float* V_in    [[buffer(1)]],
    device const float* norm_w  [[buffer(2)]],
    device half*        K_cache [[buffer(3)]],
    device half*        V_cache [[buffer(4)]],
    constant DSparkRopeParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint h = tgp.x, b = tgp.y;
    const uint pos = p.pos0 + b;
    device float* xh = X + (uint64_t(b) * p.n_heads + h) * 128;

    uint j0 = lane * 2, j1 = lane * 2 + 1;
    float a0 = xh[j0], a1 = xh[j1], b0 = xh[j0 + 64], b1 = xh[j1 + 64];
    float ss = simd_sum(a0*a0 + a1*a1 + b0*b0 + b1*b1);
    float inv = rsqrt(ss / 128.0f + 1e-6f);
    a0 *= inv * norm_w[j0]; a1 *= inv * norm_w[j1];
    b0 *= inv * norm_w[j0 + 64]; b1 *= inv * norm_w[j1 + 64];

    float ang0 = float(pos) * pow(p.freq_base, -float(2 * j0) / 128.0f);
    float ang1 = float(pos) * pow(p.freq_base, -float(2 * j1) / 128.0f);
    float c0 = cos(ang0), s0 = sin(ang0), c1 = cos(ang1), s1 = sin(ang1);
    float ra0 = a0 * c0 - b0 * s0, rb0 = a0 * s0 + b0 * c0;
    float ra1 = a1 * c1 - b1 * s1, rb1 = a1 * s1 + b1 * c1;

    if (p.store_cache) {
        uint slot = p.is_swa ? (pos % p.kv_cap) : pos;
        device half* kc = K_cache + (uint64_t(slot) * 8 + h) * 128;
        kc[j0] = half(ra0); kc[j1] = half(ra1); kc[j0 + 64] = half(rb0); kc[j1 + 64] = half(rb1);
        device const float* vh = V_in + (uint64_t(b) * 8 + h) * 128;
        device half* vc = V_cache + (uint64_t(slot) * 8 + h) * 128;
        vc[j0] = half(vh[j0]); vc[j1] = half(vh[j1]); vc[j0 + 64] = half(vh[j0 + 64]); vc[j1 + 64] = half(vh[j1 + 64]);
    } else {
        xh[j0] = ra0; xh[j1] = ra1; xh[j0 + 64] = rb0; xh[j1 + 64] = rb1;
    }
}

struct DSparkAttnParams {
    uint pos_anchor;
    uint B;
    uint is_swa;
    uint swa_window;
    uint kv_cap;
    float kq_scale;
};

kernel void k_dspark_attn(
    device const float* Q       [[buffer(0)]],
    device const float* K_blk   [[buffer(1)]],
    device const float* V_blk   [[buffer(2)]],
    device const half*  K_cache [[buffer(3)]],
    device const half*  V_cache [[buffer(4)]],
    device float*       O       [[buffer(5)]],
    constant DSparkAttnParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgp.x, b = tgp.y, hk = h / 3;
    const uint p_start = (p.is_swa && p.pos_anchor >= p.swa_window) ? (p.pos_anchor - p.swa_window + 1) : 0;

    float4 qv = *(device const float4*)(Q + (uint64_t(b) * 24 + h) * 128 + lane * 4) * p.kq_scale;
    float m_local = -1e30f;
    float l_local = 0.0f;
    float4 o_local = float4(0.0f);

    for (uint kp = p_start + sg; kp < p.pos_anchor; kp += 4) {
        uint slot = p.is_swa ? (kp % p.kv_cap) : kp;
        float4 kv = float4(*(device const half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4));
        float score = simd_sum(dot(qv, kv));
        float m_new = max(m_local, score);
        float alpha = exp(m_local - m_new);
        float beta = exp(score - m_new);
        l_local = l_local * alpha + beta;
        float4 vv = float4(*(device const half4*)(V_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4));
        o_local = o_local * alpha + vv * beta;
        m_local = m_new;
    }

    for (uint kb = sg; kb < p.B; kb += 4) {
        float4 kv = *(device const float4*)(K_blk + (uint64_t(kb) * 8 + hk) * 128 + lane * 4);
        float score = simd_sum(dot(qv, kv));
        float m_new = max(m_local, score);
        float alpha = exp(m_local - m_new);
        float beta = exp(score - m_new);
        l_local = l_local * alpha + beta;
        float4 vv = *(device const float4*)(V_blk + (uint64_t(kb) * 8 + hk) * 128 + lane * 4);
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
        *(device float4*)(O + (uint64_t(b) * 24 + h) * 128 + lane * 4) = o_all;
    }
}

// Split-K variant of k_dspark_attn for long contexts: threadgroup (h, b, c) folds the cached keys of chunk c into an
// unnormalized partial (max score, sum of weights, weighted values); k_dspark_attn_combine merges the chunks and
// the block's own keys.
struct DSparkAttnSplitParams {
    uint p_start;
    uint p_end;
    uint is_swa;
    uint kv_cap;
    uint chunk;
    uint n_chunks;
    uint B;
    float kq_scale;
};
constant uint DSPARK_ATTN_PART_STRIDE = 132;  // max, sum, 2 pad, 128 values

// 8 lanes per key (16 dimensions each), so a simdgroup folds 4 keys per iteration.
kernel void k_dspark_attn_split(
    device const float* Q       [[buffer(0)]],
    device const half*  K_cache [[buffer(1)]],
    device const half*  V_cache [[buffer(2)]],
    device float*       part    [[buffer(3)]],
    constant DSparkAttnSplitParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgp.x, b = tgp.y, c = tgp.z, hk = h / 3;
    const uint k0 = p.p_start + c * p.chunk, k1 = min(k0 + p.chunk, p.p_end);
    const ushort grp = lane / 8, sub = lane % 8;
    device const float4* qp = (device const float4*)(Q + (uint64_t(b) * 24 + h) * 128 + sub * 16);
    const float4 q0 = qp[0] * p.kq_scale, q1 = qp[1] * p.kq_scale, q2 = qp[2] * p.kq_scale, q3 = qp[3] * p.kq_scale;
    float m = -1e30f, l = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint kp = k0 + sg * 4 + grp; kp < k1; kp += 16) {
        const uint slot = p.is_swa ? (kp % p.kv_cap) : kp;
        device const half4* kr = (device const half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128 + sub * 16);
        float s = dot(q0, float4(kr[0])) + dot(q1, float4(kr[1])) + dot(q2, float4(kr[2])) + dot(q3, float4(kr[3]));
        s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
        const float m_new = max(m, s), alpha = exp(m - m_new), beta = exp(s - m_new);
        l = l * alpha + beta;
        device const half4* vr = (device const half4*)(V_cache + (uint64_t(slot) * 8 + hk) * 128 + sub * 16);
        o0 = o0 * alpha + float4(vr[0]) * beta; o1 = o1 * alpha + float4(vr[1]) * beta;
        o2 = o2 * alpha + float4(vr[2]) * beta; o3 = o3 * alpha + float4(vr[3]) * beta;
        m = m_new;
    }
    for (ushort off = 8; off <= 16; off <<= 1) {  // merge the 4 key groups of the simdgroup
        const float m_o = simd_shuffle_xor(m, off), l_o = simd_shuffle_xor(l, off);
        const float4 p0 = simd_shuffle_xor(o0, off), p1 = simd_shuffle_xor(o1, off);
        const float4 p2 = simd_shuffle_xor(o2, off), p3 = simd_shuffle_xor(o3, off);
        const float m_new = max(m, m_o), a = exp(m - m_new), a_o = exp(m_o - m_new);
        l = l * a + l_o * a_o;
        o0 = o0 * a + p0 * a_o; o1 = o1 * a + p1 * a_o; o2 = o2 * a + p2 * a_o; o3 = o3 * a + p3 * a_o;
        m = m_new;
    }
    threadgroup float sh_m[4], sh_l[4];
    threadgroup float4 sh_o[4][8][4];
    if (lane < 8) {
        if (lane == 0) { sh_m[sg] = m; sh_l[sg] = l; }
        sh_o[sg][sub][0] = o0; sh_o[sg][sub][1] = o1; sh_o[sg][sub][2] = o2; sh_o[sg][sub][3] = o3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 8) {
        const float m_all = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        const float w0 = exp(sh_m[0] - m_all), w1 = exp(sh_m[1] - m_all), w2 = exp(sh_m[2] - m_all), w3 = exp(sh_m[3] - m_all);
        device float* out = part + ((uint64_t(b) * 24 + h) * p.n_chunks + c) * DSPARK_ATTN_PART_STRIDE;
        if (lane == 0) { out[0] = m_all; out[1] = sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3; }
        device float4* oo = (device float4*)(out + 4 + sub * 16);
        for (ushort i = 0; i < 4; ++i)
            oo[i] = sh_o[0][sub][i]*w0 + sh_o[1][sub][i]*w1 + sh_o[2][sub][i]*w2 + sh_o[3][sub][i]*w3;
    }
}

kernel void k_dspark_attn_combine(
    device const float* Q       [[buffer(0)]],
    device const float* K_blk   [[buffer(1)]],
    device const float* V_blk   [[buffer(2)]],
    device const float* part    [[buffer(3)]],
    device float*       O       [[buffer(4)]],
    constant DSparkAttnSplitParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint h = tgp.x, b = tgp.y, hk = h / 3;
    float4 qv = *(device const float4*)(Q + (uint64_t(b) * 24 + h) * 128 + lane * 4) * p.kq_scale;
    float m = -1e30f, l = 0.0f;
    float4 o = float4(0.0f);
    device const float* parts = part + (uint64_t(b) * 24 + h) * p.n_chunks * DSPARK_ATTN_PART_STRIDE;
    for (uint c = 0; c < p.n_chunks; ++c) {
        device const float* pc = parts + c * DSPARK_ATTN_PART_STRIDE;
        float pm = pc[0];
        float m_new = max(m, pm);
        float alpha = exp(m - m_new), beta = exp(pm - m_new);
        l = l * alpha + pc[1] * beta;
        o = o * alpha + *(device const float4*)(pc + 4 + lane * 4) * beta;
        m = m_new;
    }
    for (uint kb = 0; kb < p.B; ++kb) {
        float4 kv = *(device const float4*)(K_blk + (uint64_t(kb) * 8 + hk) * 128 + lane * 4);
        float score = simd_sum(dot(qv, kv));
        float m_new = max(m, score);
        float alpha = exp(m - m_new), beta = exp(score - m_new);
        l = l * alpha + beta;
        float4 vv = *(device const float4*)(V_blk + (uint64_t(kb) * 8 + hk) * 128 + lane * 4);
        o = o * alpha + vv * beta;
        m = m_new;
    }
    *(device float4*)(O + (uint64_t(b) * 24 + h) * 128 + lane * 4) = o / l;
}

kernel void k_swiglu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      n    [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        float g = gate[gid];
        out[gid] = (g * fast_sigmoid(g)) * up[gid];
    }
}

kernel void k_add_inplace(
    device float*       a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) a[gid] += b[gid];
}

kernel void k_dspark_build_mask(
    device const float* mask_embd [[buffer(0)]],
    device float*       dst       [[buffer(1)]],
    constant uint&      D         [[buffer(2)]],
    constant uint&      B         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, b = gid.y + 1;
    if (i < D && b < B) dst[uint64_t(b) * D + i] = mask_embd[i];
}

// ============================================================================
// D. ALGEBRAIC RANK-256 FOLDED MARKOV HEAD + Auto-Q4 DSpark LM Head + Margin!
// ============================================================================
kernel void k_quantize_q8_to_q4(
    device const block_q8_0* src [[buffer(0)]],
    device block_q4_0*       dst [[buffer(1)]],
    constant uint&           n_blocks [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) return;
    device const block_q8_0& s = src[gid];
    float sd = float(s.d);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = max(amax, fabs(float(s.qs[i]) * sd));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (sd / d) : 0.0f;
    dst[gid].d = half(d);
    for (int i = 0; i < 16; ++i) {
        int q0 = clamp(int(round(float(s.qs[i]) * id)) + 8, 0, 15);
        int q1 = clamp(int(round(float(s.qs[i + 16]) * id)) + 8, 0, 15);
        dst[gid].qs[i] = uint8_t((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    }
}

kernel void k_quantize_bf16_to_q4(
    device const uint16_t* src [[buffer(0)]],
    device block_q4_0*     dst [[buffer(1)]],
    constant uint&         n_blocks [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_blocks) return;
    device const uint16_t* row = src + uint64_t(gid) * 32;
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) { vals[i] = bf16_to_f32(row[i]); amax = max(amax, fabs(vals[i])); }
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    dst[gid].d = half(d);
    for (int i = 0; i < 16; ++i) {
        int q0 = clamp(int(round(vals[i] * id)) + 8, 0, 15);
        int q1 = clamp(int(round(vals[i + 16] * id)) + 8, 0, 15);
        dst[gid].qs[i] = uint8_t((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    }
}

kernel void k_precompute_markov_fold_q8(
    device const block_q8_0* W_out   [[buffer(0)]],
    device const uint16_t*   W_ho    [[buffer(1)]],
    device const float*      b_ho    [[buffer(2)]],
    device block_q4_0*       M_q4    [[buffer(3)]],
    device float*            b_fold  [[buffer(4)]],
    constant uint&           V       [[buffer(5)]],
    constant uint&           D       [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint v = tgp;
    if (v >= V) return;
    const uint nb = D >> 5;
    device const block_q8_0* row = W_out + uint64_t(v) * nb;
    threadgroup float sh_w[2304];
    for (uint i = tid; i < D; i += 256) sh_w[i] = float(row[i >> 5].d) * float(row[i >> 5].qs[i & 31u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint k = 0; k < D; ++k) acc += sh_w[k] * bf16_to_f32(W_ho[uint64_t(k) * 256 + tid]);

    const uint sg = tid >> 5, lane = tid & 31u;
    float amax = simd_max(fabs(acc));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = clamp(int(round(acc * id)) + 8, 0, 15);
    int q_hi = simd_shuffle_xor(q, 16);
    device block_q4_0* dst = M_q4 + uint64_t(v) * 8 + sg;
    if (lane == 0) dst->d = half(d);
    if (lane < 16) dst->qs[lane] = uint8_t((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4));

    if (sg == 0) {
        float bacc = 0.0f;
        for (uint k = lane; k < D; k += 32) bacc += sh_w[k] * b_ho[k];
        bacc = simd_sum(bacc);
        if (lane == 0) b_fold[v] = bacc;
    }
}

kernel void k_precompute_markov_fold_q4(
    device const block_q4_0* W_out   [[buffer(0)]],
    device const uint16_t*   W_ho    [[buffer(1)]],
    device const float*      b_ho    [[buffer(2)]],
    device block_q4_0*       M_q4    [[buffer(3)]],
    device float*            b_fold  [[buffer(4)]],
    constant uint&           V       [[buffer(5)]],
    constant uint&           D       [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint v = tgp;
    if (v >= V) return;
    const uint nb = D >> 5;
    device const block_q4_0* row = W_out + uint64_t(v) * nb;
    threadgroup float sh_w[2304];
    for (uint i = tid; i < D; i += 256) {
        uint ib = i >> 5, j = i & 31u;
        uint8_t byte = row[ib].qs[j & 15u];
        int qv = (j < 16) ? int(byte & 0x0Fu) - 8 : int(byte >> 4) - 8;
        sh_w[i] = float(row[ib].d) * float(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint k = 0; k < D; ++k) acc += sh_w[k] * bf16_to_f32(W_ho[uint64_t(k) * 256 + tid]);

    const uint sg = tid >> 5, lane = tid & 31u;
    float amax = simd_max(fabs(acc));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = clamp(int(round(acc * id)) + 8, 0, 15);
    int q_hi = simd_shuffle_xor(q, 16);
    device block_q4_0* dst = M_q4 + uint64_t(v) * 8 + sg;
    if (lane == 0) dst->d = half(d);
    if (lane < 16) dst->qs[lane] = uint8_t((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4));

    if (sg == 0) {
        float bacc = 0.0f;
        for (uint k = lane; k < D; k += 32) bacc += sh_w[k] * b_ho[k];
        bacc = simd_sum(bacc);
        if (lane == 0) b_fold[v] = bacc;
    }
}

kernel void k_precompute_markov_fold_bf16(
    device const uint16_t* W_out   [[buffer(0)]],
    device const uint16_t* W_ho    [[buffer(1)]],
    device const float*    b_ho    [[buffer(2)]],
    device block_q4_0*     M_q4    [[buffer(3)]],
    device float*          b_fold  [[buffer(4)]],
    constant uint&         V       [[buffer(5)]],
    constant uint&         D       [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint v = tgp;
    if (v >= V) return;
    device const uint16_t* row = W_out + uint64_t(v) * D;
    threadgroup float sh_w[2304];
    for (uint i = tid; i < D; i += 256) sh_w[i] = bf16_to_f32(row[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint k = 0; k < D; ++k) acc += sh_w[k] * bf16_to_f32(W_ho[uint64_t(k) * 256 + tid]);

    const uint sg = tid >> 5, lane = tid & 31u;
    float amax = simd_max(fabs(acc));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = clamp(int(round(acc * id)) + 8, 0, 15);
    int q_hi = simd_shuffle_xor(q, 16);
    device block_q4_0* dst = M_q4 + uint64_t(v) * 8 + sg;
    if (lane == 0) dst->d = half(d);
    if (lane < 16) dst->qs[lane] = uint8_t((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4));

    if (sg == 0) {
        float bacc = 0.0f;
        for (uint k = lane; k < D; k += 32) bacc += sh_w[k] * b_ho[k];
        bacc = simd_sum(bacc);
        if (lane == 0) b_fold[v] = bacc;
    }
}

// Zero-Spill Half4 FC_B Batched Base Logits!
kernel void k_dspark_base_logits_q8_fc(
    device const block_q8_0* W_out  [[buffer(0)]],
    device const float*      H      [[buffer(1)]],
    device const float*      b_fold [[buffer(2)]],
    device half*             base   [[buffer(3)]],
    constant uint&           V      [[buffer(4)]],
    constant uint&           D      [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb = D >> 5;
    const bool h0 = (row0 < V), h1 = (row0 + 1 < V);
    float acc0[7]={0,0,0,0,0,0,0}, acc1[7]={0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        if (h0) {
            device const block_q8_0* bk = W_out + uint64_t(row0) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
            #pragma unroll
            for (uint k = 0; k < FC_B; ++k) {
                device const float4* x4 = (device const float4*)(H + uint64_t(k + 1) * D + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc0[k] += float(s);
            }
        }
        if (h1) {
            device const block_q8_0* bk = W_out + uint64_t(row0 + 1) * nb + ib;
            device const int8_t* qs = bk->qs;
            half d = bk->d;
            half4 w0 = load_half4_char_2b(qs +  0) * d, w1 = load_half4_char_2b(qs +  4) * d;
            half4 w2 = load_half4_char_2b(qs +  8) * d, w3 = load_half4_char_2b(qs + 12) * d;
            half4 w4 = load_half4_char_2b(qs + 16) * d, w5 = load_half4_char_2b(qs + 20) * d;
            half4 w6 = load_half4_char_2b(qs + 24) * d, w7 = load_half4_char_2b(qs + 28) * d;
            #pragma unroll
            for (uint k = 0; k < FC_B; ++k) {
                device const float4* x4 = (device const float4*)(H + uint64_t(k + 1) * D + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc1[k] += float(s);
            }
        }
    }
    float bf0 = h0 ? b_fold[row0] : 0.0f;
    float bf1 = h1 ? b_fold[row0 + 1] : 0.0f;
    #pragma unroll
    for (uint k = 0; k < FC_B; ++k) {
        float v0 = simd_sum(acc0[k]) + bf0;
        float v1 = h1 ? (simd_sum(acc1[k]) + bf1) : 0.0f;
        if (lane == 0) {
            if (h0) base[uint64_t(k) * V + row0] = half(v0);
            if (h1) base[uint64_t(k) * V + row0 + 1] = half(v1);
        }
    }
}

kernel void k_dspark_base_logits_q4_fc(
    device const block_q4_0* W_out  [[buffer(0)]],
    device const float*      H      [[buffer(1)]],
    device const float*      b_fold [[buffer(2)]],
    device half*             base   [[buffer(3)]],
    constant uint&           V      [[buffer(4)]],
    constant uint&           D      [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint nb = D >> 5;
    const bool h0 = (row0 < V), h1 = (row0 + 1 < V);
    float acc0[7]={0,0,0,0,0,0,0}, acc1[7]={0,0,0,0,0,0,0};

    for (uint ib = lane; ib < nb; ib += 32) {
        uint k_base = ib * 32;
        if (h0) {
            device const block_q4_0* bk = W_out + uint64_t(row0) * nb + ib;
            device const uint8_t* qs = bk->qs;
            half d = bk->d;
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            half4 w0 = (half4(a & 0x0Fu) - 8.0h) * d, w1 = (half4(b & 0x0Fu) - 8.0h) * d;
            half4 w2 = (half4(c & 0x0Fu) - 8.0h) * d, w3 = (half4(e & 0x0Fu) - 8.0h) * d;
            half4 w4 = (half4(a >> 4)    - 8.0h) * d, w5 = (half4(b >> 4)    - 8.0h) * d;
            half4 w6 = (half4(c >> 4)    - 8.0h) * d, w7 = (half4(e >> 4)    - 8.0h) * d;
            #pragma unroll
            for (uint k = 0; k < FC_B; ++k) {
                device const float4* x4 = (device const float4*)(H + uint64_t(k + 1) * D + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc0[k] += float(s);
            }
        }
        if (h1) {
            device const block_q4_0* bk = W_out + uint64_t(row0 + 1) * nb + ib;
            device const uint8_t* qs = bk->qs;
            half d = bk->d;
            uchar4 a = load_uchar4_2b(qs +  0), b = load_uchar4_2b(qs +  4);
            uchar4 c = load_uchar4_2b(qs +  8), e = load_uchar4_2b(qs + 12);
            half4 w0 = (half4(a & 0x0Fu) - 8.0h) * d, w1 = (half4(b & 0x0Fu) - 8.0h) * d;
            half4 w2 = (half4(c & 0x0Fu) - 8.0h) * d, w3 = (half4(e & 0x0Fu) - 8.0h) * d;
            half4 w4 = (half4(a >> 4)    - 8.0h) * d, w5 = (half4(b >> 4)    - 8.0h) * d;
            half4 w6 = (half4(c >> 4)    - 8.0h) * d, w7 = (half4(e >> 4)    - 8.0h) * d;
            #pragma unroll
            for (uint k = 0; k < FC_B; ++k) {
                device const float4* x4 = (device const float4*)(H + uint64_t(k + 1) * D + k_base);
                half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                         dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
                acc1[k] += float(s);
            }
        }
    }
    float bf0 = h0 ? b_fold[row0] : 0.0f;
    float bf1 = h1 ? b_fold[row0 + 1] : 0.0f;
    #pragma unroll
    for (uint k = 0; k < FC_B; ++k) {
        float v0 = simd_sum(acc0[k]) + bf0;
        float v1 = h1 ? (simd_sum(acc1[k]) + bf1) : 0.0f;
        if (lane == 0) {
            if (h0) base[uint64_t(k) * V + row0] = half(v0);
            if (h1) base[uint64_t(k) * V + row0 + 1] = half(v1);
        }
    }
}

kernel void k_dspark_base_logits_bf16_fc(
    device const uint16_t* W_out  [[buffer(0)]],
    device const float*    H      [[buffer(1)]],
    device const float*    b_fold [[buffer(2)]],
    device half*           base   [[buffer(3)]],
    constant uint&         V      [[buffer(4)]],
    constant uint&         D      [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = (tgp.x * 2 + sg) * 2;
    const uint D4 = D >> 2;
    const bool h0 = (row0 < V), h1 = (row0 + 1 < V);
    device const ushort4* r0 = (device const ushort4*)(W_out + uint64_t(row0) * D);
    device const ushort4* r1 = h1 ? (device const ushort4*)(W_out + uint64_t(row0 + 1) * D) : r0;
    float acc0[7]={0,0,0,0,0,0,0}, acc1[7]={0,0,0,0,0,0,0};

    for (uint k4 = lane; k4 < D4; k4 += 32) {
        float4 w0 = h0 ? bf16x4_to_f32(r0[k4]) : float4(0.0f);
        float4 w1 = h1 ? bf16x4_to_f32(r1[k4]) : float4(0.0f);
        #pragma unroll
        for (uint k = 0; k < FC_B; ++k) {
            float4 xv = ((device const float4*)(H + uint64_t(k + 1) * D))[k4];
            if (h0) acc0[k] += dot(w0, xv);
            if (h1) acc1[k] += dot(w1, xv);
        }
    }
    float bf0 = h0 ? b_fold[row0] : 0.0f;
    float bf1 = h1 ? b_fold[row0 + 1] : 0.0f;
    #pragma unroll
    for (uint k = 0; k < FC_B; ++k) {
        float v0 = simd_sum(acc0[k]) + bf0;
        float v1 = h1 ? (simd_sum(acc1[k]) + bf1) : 0.0f;
        if (lane == 0) {
            if (h0) base[uint64_t(k) * V + row0] = half(v0);
            if (h1) base[uint64_t(k) * V + row0 + 1] = half(v1);
        }
    }
}

kernel void k_dspark_rnn_pack(
    device const float*    state     [[buffer(0)]],
    device const uint16_t* markov_w1 [[buffer(1)]],
    device const int32_t*  prev_tok  [[buffer(2)]],
    device const float*    hidden    [[buffer(3)]],
    device const float*    f_rnn     [[buffer(4)]],
    device float*          joint_in  [[buffer(5)]],
    constant uint&         step_idx  [[buffer(6)]],
    constant uint&         D         [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < 256) {
        joint_in[gid] = (step_idx == 0) ? 0.0f : state[gid];
    } else if (gid < 512) {
        int32_t tok = prev_tok[step_idx];
        joint_in[gid] = bf16_to_f32(markov_w1[uint64_t(tok) * 256 + (gid - 256)]);
    } else if (gid < 512 + D) {
        joint_in[gid] = hidden[uint64_t(step_idx + 1) * D + (gid - 512)];
    } else if (gid < 512 + 2 * D) {
        joint_in[gid] = f_rnn[gid - 512 - D];
    }
}

kernel void k_dspark_rnn_proj_update(
    device const uint16_t* joint_w   [[buffer(0)]],
    device const float*    joint_b   [[buffer(1)]],
    device const float*    joint_in  [[buffer(2)]],
    device float*          state     [[buffer(3)]],
    device float*          latent    [[buffer(4)]],
    constant uint&         step_idx  [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint r = tgp.x * 4 + sg;
    if (r >= 256) return;
    const uint K4 = 5120 / 4;
    device const float4* x4 = (device const float4*)joint_in;
    device const ushort4* w0 = (device const ushort4*)(joint_w + uint64_t(r +   0) * 5120);
    device const ushort4* w1 = (device const ushort4*)(joint_w + uint64_t(r + 256) * 5120);
    device const ushort4* w2 = (device const ushort4*)(joint_w + uint64_t(r + 512) * 5120);

    float s0 = 0, s1 = 0, s2 = 0;
    for (uint k = lane; k < K4; k += 32) {
        float4 xv = x4[k];
        s0 += dot(bf16x4_to_f32(w0[k]), xv);
        s1 += dot(bf16x4_to_f32(w1[k]), xv);
        s2 += dot(bf16x4_to_f32(w2[k]), xv);
    }
    s0 = simd_sum(s0) + joint_b[r +   0];
    s1 = simd_sum(s1) + joint_b[r + 256];
    s2 = simd_sum(s2) + joint_b[r + 512];
    if (lane == 0) {
        float prev_s = (step_idx == 0) ? 0.0f : state[r];
        float g = fast_sigmoid(s0);
        float c = tanh(s1);
        state[r] = c + g * (prev_s - c);
        latent[r] = tanh(s2);
    }
}

// SLC-Resident 28.8MB M_q4 Folded Markov Argmax + Top-2 Logit Margin for Adaptive Draft Length!
kernel void k_dspark_folded_argmax_stage1(
    device const block_q4_0* M_q4   [[buffer(0)]],
    device const half*       base   [[buffer(1)]],
    device const float*      latent [[buffer(2)]],
    device float*            p_val  [[buffer(3)]], // [2 * n_tgs]: max1 at [tgp], max2 at [n_tgs + tgp]
    device int32_t*          p_id   [[buffer(4)]],
    constant uint&           V      [[buffer(5)]],
    constant uint&           step   [[buffer(6)]],
    constant SampleParams&   sp     [[buffer(7)]], // draft step s predicts position pos0 + 1 + s, like target row s
    uint tgp  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    threadgroup float sh_lat[256];
    sh_lat[tid]       = latent[tid];
    sh_lat[tid + 128] = latent[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk = tid & 7u;
    const uint row_in_tg = tid >> 3;
    device const half* base_s = base + uint64_t(step) * V;

    float4 x0 = *(threadgroup const float4*)(sh_lat + blk * 32 +  0);
    float4 x1 = *(threadgroup const float4*)(sh_lat + blk * 32 +  4);
    float4 x2 = *(threadgroup const float4*)(sh_lat + blk * 32 +  8);
    float4 x3 = *(threadgroup const float4*)(sh_lat + blk * 32 + 12);
    float4 x4 = *(threadgroup const float4*)(sh_lat + blk * 32 + 16);
    float4 x5 = *(threadgroup const float4*)(sh_lat + blk * 32 + 20);
    float4 x6 = *(threadgroup const float4*)(sh_lat + blk * 32 + 24);
    float4 x7 = *(threadgroup const float4*)(sh_lat + blk * 32 + 28);
    float4 xs = (x0+x1+x2+x3) + (x4+x5+x6+x7);
    float xsum = xs[0]+xs[1]+xs[2]+xs[3];

    const uint row_start = tgp * 512;
    const uint row_end = min(V, row_start + 512);

    float best_v = -1e30f, sec_v = -1e30f;
    int32_t best_i = 0, sec_i = 0;

    for (uint row = row_start + row_in_tg; row < row_end; row += 16) {
        float part = dot_q4_block(M_q4 + uint64_t(row) * 8 + blk, x0,x1,x2,x3,x4,x5,x6,x7, xsum);
        part += simd_shuffle_xor(part, 1);
        part += simd_shuffle_xor(part, 2);
        part += simd_shuffle_xor(part, 4);
        if (blk == 0) {
            float total = sample_score(float(base_s[row]) + part, sp, step, row);
            if (total > best_v) { sec_v = best_v; sec_i = best_i; best_v = total; best_i = int32_t(row); }
            else if (total > sec_v) { sec_v = total; sec_i = int32_t(row); }
        }
    }

    threadgroup float sh_v[16], sh_s[16];
    threadgroup int32_t sh_i[16], sh_si[16];
    if (blk == 0) { sh_v[row_in_tg] = best_v; sh_s[row_in_tg] = sec_v; sh_i[row_in_tg] = best_i; sh_si[row_in_tg] = sec_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = sh_v[0], sv = sh_s[0]; int32_t bi = sh_i[0], si = sh_si[0];
        for (int k = 1; k < 16; ++k) {
            if (sh_v[k] > bv || (sh_v[k] == bv && sh_i[k] < bi)) {
                if (bv >= sh_s[k]) { sv = bv; si = bi; } else { sv = sh_s[k]; si = sh_si[k]; }
                bv = sh_v[k]; bi = sh_i[k];
            } else if (sh_v[k] > sv) {
                sv = sh_v[k]; si = sh_i[k];
            }
        }
        uint n_tgs = (V + 511) / 512;
        p_val[tgp]         = bv;
        p_val[n_tgs + tgp] = sv;
        p_id[tgp]          = bi;
        p_id[n_tgs + tgp]  = si;
    }
}

kernel void k_dspark_argmax_stage2_write(
    device const float*   p_val    [[buffer(0)]],
    device const int32_t* p_id     [[buffer(1)]],
    device int32_t*       draft_ts [[buffer(2)]],
    device float*         margins  [[buffer(3)]], // [8] softcapped top1-top2 margin!
    constant uint&        n_tgs    [[buffer(4)]],
    constant uint&        step     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    float bv = -1e30f, sv = -1e30f; int32_t bi = 0, si = 0;
    for (uint i = 0; i < n_tgs; ++i) {
        float v = p_val[i], s = p_val[n_tgs + i];
        int32_t id = p_id[i], sid = p_id[n_tgs + i];
        if (v > bv || (v == bv && id < bi)) {
            if (bv >= s) { sv = bv; si = bi; } else { sv = s; si = sid; }
            bv = v; bi = id;
        } else if (v > sv) {
            sv = v; si = id;
        }
    }
    draft_ts[step + 1] = bi;
    if (step == 0) draft_ts[8] = si;
    float c1 = 30.0f * tanh(bv / 30.0f);
    float c2 = 30.0f * tanh(sv / 30.0f);
    margins[step] = c1 - c2;
}

// ============================================================================
// E. GQA-Fused 8-Split FlashDecode Attention (3x less KV reads, 40-core full!)
// ============================================================================
struct SplitAttnParams {
    uint pos0;
    uint is_swa;
    uint swa_window;
    uint kv_capacity;
    uint rel_extent;
    uint n_splits;
    float kq_scale;
    uint branch_b_start;
};

kernel void k_fused_attn_split_gqa(
    device const float* Q        [[buffer(0)]], // [B, 24, 128]
    device const half*  K_cache  [[buffer(1)]], // [kv_cap, 8, 128]
    device const half*  V_cache  [[buffer(2)]], // [kv_cap, 8, 128]
    device const float* R        [[buffer(3)]], // [B, 24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device float*       part_m   [[buffer(5)]], // [B, 24, n_splits]
    device float*       part_l   [[buffer(6)]], // [B, 24, n_splits]
    device float*       part_o   [[buffer(7)]], // [B, 24, n_splits, 128]
    constant SplitAttnParams& p  [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=hk(0..7), y=sp(0..n_splits-1), z=b
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]]) // 4 simdgroups = 128 threads
{
    const uint hk = tgp.x, sp = tgp.y, b = tgp.z;
    const uint h0 = hk * 3, h1 = hk * 3 + 1, h2 = hk * 3 + 2;
    const uint pos = p.pos0 + b;
    const bool in_b = (p.branch_b_start > 0 && b >= p.branch_b_start);
    const uint eff_pos = in_b ? (p.pos0 + 1 + (b - p.branch_b_start)) : pos;
    const uint p_start = (p.is_swa && eff_pos >= p.swa_window) ? (eff_pos - p.swa_window + 1) : 0;
    const uint total_len = pos - p_start + 1;
    const uint chunk = (total_len + p.n_splits - 1) / p.n_splits;
    const uint sp_beg = p_start + sp * chunk;
    const uint sp_end = min(pos + 1, sp_beg + chunk);

    float4 qv0 = *(device const float4*)(Q + (uint64_t(b) * 24 + h0) * 128 + lane * 4) * p.kq_scale;
    float4 qv1 = *(device const float4*)(Q + (uint64_t(b) * 24 + h1) * 128 + lane * 4) * p.kq_scale;
    float4 qv2 = *(device const float4*)(Q + (uint64_t(b) * 24 + h2) * 128 + lane * 4) * p.kq_scale;

    threadgroup float sh_r[3][16];
    if (sg == 0 && lane < 16) {
        sh_r[0][lane] = R[(uint64_t(b) * 24 + h0) * 16 + lane];
        sh_r[1][lane] = R[(uint64_t(b) * 24 + h1) * 16 + lane];
        sh_r[2][lane] = R[(uint64_t(b) * 24 + h2) * 16 + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0 = -1e30f, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -1e30f, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -1e30f, l2 = 0.0f; float4 o2 = float4(0.0f);

    for (uint kp = sp_beg + sg; kp < sp_end; kp += 4) {
        if (in_b && kp > p.pos0 && kp < p.pos0 + p.branch_b_start) continue;
        uint slot = p.is_swa ? (kp % p.kv_capacity) : kp;
        uint64_t kv_off = (uint64_t(slot) * 8 + hk) * 128 + lane * 4;
        float4 kv = float4(*(device const half4*)(K_cache + kv_off));
        float s0 = simd_sum(dot(qv0, kv));
        float s1 = simd_sum(dot(qv1, kv));
        float s2 = simd_sum(dot(qv2, kv));

        uint eff_kp = (in_b && kp >= p.pos0 + p.branch_b_start) ? (p.pos0 + 1 + (kp - (p.pos0 + p.branch_b_start))) : kp;
        uint dist = eff_pos - eff_kp;
        if (dist < p.rel_extent) {
            float rw = (lane < 16) ? rel_bias[uint64_t(dist) * 16 + lane] : 0.0f;
            s0 += simd_sum(rw * ((lane < 16) ? sh_r[0][lane] : 0.0f));
            s1 += simd_sum(rw * ((lane < 16) ? sh_r[1][lane] : 0.0f));
            s2 += simd_sum(rw * ((lane < 16) ? sh_r[2][lane] : 0.0f));
        }

        float4 vv = float4(*(device const half4*)(V_cache + kv_off));
        {
            float mn = max(m0, s0); float a = exp(m0 - mn), bt = exp(s0 - mn);
            l0 = l0 * a + bt; o0 = o0 * a + vv * bt; m0 = mn;
        }
        {
            float mn = max(m1, s1); float a = exp(m1 - mn), bt = exp(s1 - mn);
            l1 = l1 * a + bt; o1 = o1 * a + vv * bt; m1 = mn;
        }
        {
            float mn = max(m2, s2); float a = exp(m2 - mn), bt = exp(s2 - mn);
            l2 = l2 * a + bt; o2 = o2 * a + vv * bt; m2 = mn;
        }
    }

    threadgroup float sh_m[3][4], sh_l[3][4];
    threadgroup float4 sh_o[3][4][32];
    if (lane == 0) {
        sh_m[0][sg] = m0; sh_l[0][sg] = l0;
        sh_m[1][sg] = m1; sh_l[1][sg] = l1;
        sh_m[2][sg] = m2; sh_l[2][sg] = l2;
    }
    sh_o[0][sg][lane] = o0;
    sh_o[1][sg][lane] = o1;
    sh_o[2][sg][lane] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3) {
        uint h = hk * 3 + sg;
        float ma = max(max(sh_m[sg][0], sh_m[sg][1]), max(sh_m[sg][2], sh_m[sg][3]));
        float w0 = (sh_l[sg][0] > 0.0f) ? exp(sh_m[sg][0] - ma) : 0.0f;
        float w1 = (sh_l[sg][1] > 0.0f) ? exp(sh_m[sg][1] - ma) : 0.0f;
        float w2 = (sh_l[sg][2] > 0.0f) ? exp(sh_m[sg][2] - ma) : 0.0f;
        float w3 = (sh_l[sg][3] > 0.0f) ? exp(sh_m[sg][3] - ma) : 0.0f;
        float la = sh_l[sg][0]*w0 + sh_l[sg][1]*w1 + sh_l[sg][2]*w2 + sh_l[sg][3]*w3;
        float4 oa = sh_o[sg][0][lane]*w0 + sh_o[sg][1][lane]*w1 + sh_o[sg][2][lane]*w2 + sh_o[sg][3][lane]*w3;
        uint64_t idx = (uint64_t(b) * 24 + h) * p.n_splits + sp;
        if (lane == 0) { part_m[idx] = ma; part_l[idx] = la; }
        *(device float4*)(part_o + idx * 128 + lane * 4) = oa;
    }
}

kernel void k_attn_split_reduce(
    device const float* part_m [[buffer(0)]],
    device const float* part_l [[buffer(1)]],
    device const float* part_o [[buffer(2)]],
    device const float* sink   [[buffer(3)]],
    device const float* gate   [[buffer(4)]],
    device float*       O      [[buffer(5)]],
    constant uint&      n_splits [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]], // x=h(0..23), y=b
    ushort lane [[thread_index_in_simdgroup]])  // 32 threads
{
    const uint h = tgp.x, b = tgp.y;
    const uint64_t base = (uint64_t(b) * 24 + h) * n_splits;
    float ma = sink[uint64_t(b) * 24 + h];
    for (uint sp = 0; sp < n_splits; ++sp) {
        if (part_l[base + sp] > 0.0f) ma = max(ma, part_m[base + sp]);
    }
    float la = exp(sink[uint64_t(b) * 24 + h] - ma);
    float4 oa = float4(0.0f);
    for (uint sp = 0; sp < n_splits; ++sp) {
        float ls = part_l[base + sp];
        if (ls > 0.0f) {
            float w = exp(part_m[base + sp] - ma);
            la += ls * w;
            oa += *(device const float4*)(part_o + (base + sp) * 128 + lane * 4) * w;
        }
    }
    float4 out_v = oa / la;
    float4 gv = *(device const float4*)(gate + (uint64_t(b) * 24 + h) * 128 + lane * 4);
    float4 sg_v = float4(fast_sigmoid(gv[0]), fast_sigmoid(gv[1]), fast_sigmoid(gv[2]), fast_sigmoid(gv[3]));
    *(device float4*)(O + (uint64_t(b) * 24 + h) * 128 + lane * 4) = out_v * sg_v;
}

// ============================================================================
// F. 40-Core Parallelized B=1 NVFP4 MoE Down (500+ GB/s instead of 300 GB/s!)
// ============================================================================
kernel void k_moe_dn_par_nvfp4(
    device const block_nvfp4* W_down  [[buffer(0)]],
    device const float*       W_scale [[buffer(1)]],
    device const float*       H_in    [[buffer(2)]], // [1, 8, FF]
    device const int32_t*     top_ids [[buffer(3)]], // [1, 8]
    device const float*       top_w   [[buffer(4)]], // [1, 8]
    device float*             Y_part  [[buffer(5)]], // [1, 8, D]
    constant MoeParams&       p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],      // x=row_tile(0..D/8-1), y=k_idx(0..top_k-1)
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint k_idx = tgp.y;
    const int32_t eid = top_ids[k_idx];
    const uint row0 = (tgp.x * 2 + sg) * 4;
    const uint nb = p.FF >> 6;
    const uint nsb = p.FF >> 4;
    const uint64_t exp_stride = uint64_t(p.D) * nb;
    device const block_nvfp4* W_exp = W_down + uint64_t(eid) * exp_stride;
    device const float* hb = H_in + uint64_t(k_idx) * p.FF;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u;
        device const float4* y4 = (device const float4*)(hb + sb * 16);
        float4 y0 = y4[0], y1 = y4[2], y2 = y4[1], y3 = y4[3];
        a0 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 0) * nb + ib], sub, y0, y1, y2, y3);
        a1 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 1) * nb + ib], sub, y0, y1, y2, y3);
        a2 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 2) * nb + ib], sub, y0, y1, y2, y3);
        a3 += dot_nvfp4_subblock(W_exp[uint64_t(row0 + 3) * nb + ib], sub, y0, y1, y2, y3);
    }
    float wm = top_w[k_idx] * (p.has_scale ? W_scale[eid] : 1.0f);
    a0 = simd_sum(a0) * wm; a1 = simd_sum(a1) * wm; a2 = simd_sum(a2) * wm; a3 = simd_sum(a3) * wm;
    if (lane == 0) {
        device float* dst = Y_part + uint64_t(k_idx) * p.D + row0;
        dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
    }
}
