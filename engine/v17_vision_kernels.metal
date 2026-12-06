// ============================================================================
// InklingMetal4 v17.0 Native Vision Encoder Kernels (Metal 4.0 NAX)
//   Zero-dependency Apple Metal 4.0 implementation of Inkling-2-Mini's 23-layer
//   ViT (318M, D=1024, H=16, HD=64, FF=4096, patch=20, 2x2 merge -> 2304).
//   Uses Apple M5 Max Hardware Neural Accelerators (mpp::tensor_ops::matmul2d)
//   directly on FP16 mmproj weights + zero-SMEM bidirectional FlashAttention!
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct VisPatchParams {
    uint32_t H_orig, W_orig, H_pad, W_pad, gh, gw;
};

struct VisGemmParams {
    uint32_t N, M, K;
    uint32_t has_bias;
    uint32_t mode; // 0=raw f32, 1=+bias f32, 2=+bias+gelu_erf -> f16, 3=+bias*ls+res -> f32
};

struct VisRopeParams {
    uint32_t N, gh, gw;
    float    inv_sqrt_hd; // 0.125f for HD=64
};

struct VisAttnParams {
    uint32_t N, H;
};

struct VisMergeParams {
    uint32_t gh, gw, mh, mw;
};

struct VisQKVParams {
    uint64_t wq_off, bq_off;
    uint64_t wk_off, bk_off;
    uint64_t wv_off, bv_off;
    uint32_t N;
};

static inline float exact_erf(float x) {
    float a = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return x < 0.0f ? -y : y;
}

static inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + exact_erf(x * 0.7071067811865475f));
}

// ============================================================================
// 1. Extract 20x20x3 RGB patches with Inkling2 pad (-1.0 raw) & normalize
//    Input:  rgb_u8 [H_orig, W_orig, 3] uint8 (after RGBA checkerboard)
//    Output: patches_h [gh*gw, 1200] half in [c][dy][dx] order (matches GGML)
//    Grid: (1200, gh*gw, 1), TG: (256, 1, 1) -> 1 TG per patch (1200 elems)
// ============================================================================
kernel void k_vis_extract_patches(
    device const uint8_t*   rgb_u8    [[buffer(0)]],
    device half*            patches_h [[buffer(1)]],
    constant VisPatchParams& p        [[buffer(2)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    const uint py = tgp / p.gw;
    const uint px = tgp % p.gw;
    if (py >= p.gh) return;
    device half* dst = patches_h + uint64_t(tgp) * 1200;

    for (uint i = tid; i < 1200; i += tg_size) {
        uint c  = i / 400;
        uint r  = i - c * 400;
        uint dy = r / 20;
        uint dx = r - dy * 20;
        uint y  = py * 20 + dy;
        uint x  = px * 20 + dx;
        float raw = (y < p.H_orig && x < p.W_orig)
                  ? float(rgb_u8[(uint64_t(y) * p.W_orig + x) * 3 + c])
                  : -1.0f;
        // (raw / 255.0 - 0.5) / 0.5 = raw * (2 / 255) - 1
        dst[i] = half(raw * (2.0f / 255.0f) - 1.0f);
    }
}

// ============================================================================
// 2. Add Bilinear-Interpolated 32x32 PosEmbed + Prepend CLS + Pre-LayerNorm
//    Outputs BOTH x_f32 [N, 1024] (residual) and x_h [N, 1024] (ready for NAX!)
//    Grid: (N, 1, 1), TG: (256, 1, 1) where N = 1 + gh * gw
// ============================================================================
kernel void k_vis_pos_cls_preln(
    device const float*     patch_out [[buffer(0)]], // [gh*gw, 1024]
    device const float*     cls_emb   [[buffer(1)]], // [1024]
    device const float*     cls_pos   [[buffer(2)]], // [1024]
    device const float*     pos_emb   [[buffer(3)]], // [32*32, 1024]
    device const float*     ln_w      [[buffer(4)]], // [1024]
    device const float*     ln_b      [[buffer(5)]], // [1024]
    device float*           out_f32   [[buffer(6)]], // [N, 1024]
    constant VisPatchParams& p        [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint N = 1 + p.gh * p.gw;
    if (tgp >= N) return;

    float4 v;
    uint c0 = tid * 4;
    if (tgp == 0) {
        v = *(device const float4*)(cls_emb + c0) + *(device const float4*)(cls_pos + c0);
    } else {
        uint pid = tgp - 1;
        uint py = pid / p.gw;
        uint px = pid % p.gw;
        float sy = (float(py) + 0.5f) * 32.0f / float(p.gh) - 0.5f;
        float sx = (float(px) + 0.5f) * 32.0f / float(p.gw) - 0.5f;
        int y0 = int(floor(sy)), x0 = int(floor(sx));
        float wy1 = sy - float(y0), wy0 = 1.0f - wy1;
        float wx1 = sx - float(x0), wx0 = 1.0f - wx1;
        int cy0 = clamp(y0, 0, 31), cy1 = clamp(y0 + 1, 0, 31);
        int cx0 = clamp(x0, 0, 31), cx1 = clamp(x0 + 1, 0, 31);
        float4 p00 = *(device const float4*)(pos_emb + uint64_t(cy0 * 32 + cx0) * 1024 + c0);
        float4 p01 = *(device const float4*)(pos_emb + uint64_t(cy0 * 32 + cx1) * 1024 + c0);
        float4 p10 = *(device const float4*)(pos_emb + uint64_t(cy1 * 32 + cx0) * 1024 + c0);
        float4 p11 = *(device const float4*)(pos_emb + uint64_t(cy1 * 32 + cx1) * 1024 + c0);
        float4 pe = wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11);
        v = *(device const float4*)(patch_out + uint64_t(pid) * 1024 + c0) + pe;
    }

    // LayerNorm (D = 1024, 256 threads x 4 floats) — separate sh_mean/sh_inv avoids WAR race on sh[0]!
    threadgroup float sh[8];
    threadgroup float sh_mean, sh_inv;
    float s = simd_sum(v[0] + v[1] + v[2] + v[3]);
    if ((tid & 31u) == 0u) sh[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float x = (tid < 8) ? sh[tid] : 0.0f;
        x = simd_sum(x) * (1.0f / 1024.0f);
        if (tid == 0) sh_mean = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh_mean;

    float4 diff = v - mean;
    float vs = simd_sum(dot(diff, diff));
    if ((tid & 31u) == 0u) sh[tid >> 5] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float x = (tid < 8) ? sh[tid] : 0.0f;
        x = rsqrt(simd_sum(x) * (1.0f / 1024.0f) + 1e-5f);
        if (tid == 0) sh_inv = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_inv;

    float4 w = *(device const float4*)(ln_w + c0);
    float4 b = *(device const float4*)(ln_b + c0);
    *(device float4*)(out_f32 + uint64_t(tgp) * 1024 + c0) = diff * inv * w + b;
}

// ============================================================================
// 3. LayerNorm (D = 1024) -> FP16 output (ready for Metal 4 NAX GEMMs!)
//    Grid: (N, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void k_vis_layernorm_f16(
    device const float* x_in  [[buffer(0)]], // [N, 1024]
    device const float* ln_w  [[buffer(1)]], // [1024]
    device const float* ln_b  [[buffer(2)]], // [1024]
    device half*        out_h [[buffer(3)]], // [N, 1024]
    constant uint&      N     [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tgp >= N) return;
    uint c0 = tid * 4;
    float4 v = *(device const float4*)(x_in + uint64_t(tgp) * 1024 + c0);

    threadgroup float sh[8];
    threadgroup float sh_mean, sh_inv;
    float s = simd_sum(v[0] + v[1] + v[2] + v[3]);
    if ((tid & 31u) == 0u) sh[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float x = (tid < 8) ? sh[tid] : 0.0f;
        x = simd_sum(x) * (1.0f / 1024.0f);
        if (tid == 0) sh_mean = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh_mean;

    float4 diff = v - mean;
    float vs = simd_sum(dot(diff, diff));
    if ((tid & 31u) == 0u) sh[tid >> 5] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float x = (tid < 8) ? sh[tid] : 0.0f;
        x = rsqrt(simd_sum(x) * (1.0f / 1024.0f) + 1e-5f);
        if (tid == 0) sh_inv = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_inv;

    float4 w = *(device const float4*)(ln_w + c0);
    float4 b = *(device const float4*)(ln_b + c0);
    *(device half4*)(out_h + uint64_t(tgp) * 1024 + c0) = half4(diff * inv * w + b);
}

// ============================================================================
// 4. Metal 4.0 NAX Direct-FP16 GEMM with Fused Register Epilogue!
//    Y[N, M] = X_h[N, K] @ W_h[M, K]^T (+ bias, gelu_erf, ls*y+res)
//    Zero threadgroup memory! Streams X_h and W_h directly into M5 Max NAX!
//    Grid: ((M+63)/64, (N+63)/64, 1), TG: (128, 1, 1) (4 simdgroups)
// ============================================================================
template<int BM_N>
static inline void run_vis_gemm_nax(
    device half* X_h, device half* W_h,
    device const float* bias, device const float* ls,
    device const float* res_in,
    device float* Y_f32, device half* Y_h,
    constant VisGemmParams& p, uint m0, uint n0)
{
    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(int(p.K), int(p.N)));
    auto gW = tensor<device half, dextents<int, 2>, tensor_inline>(W_h, dextents<int, 2>(int(p.K), int(p.M)));
    constexpr auto desc = matmul2d_descriptor(BM_N, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mX = gX.slice(0, int(n0));
    auto mW = gW.slice(0, int(m0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, cT);

    if (p.mode == 0) {
        auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(Y_f32, dextents<int, 2>(int(p.M), int(p.N)));
        auto mY = gY.slice(int(m0), int(n0));
        cT.store(mY);
        return;
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = m0 + uint(idx[0]);
            uint row = n0 + uint(idx[1]);
            if (col < p.M && row < p.N) {
                float v = cT[i];
                if (p.has_bias) v += bias[col];
                uint64_t off = uint64_t(row) * p.M + col;
                if (p.mode == 1) {
                    Y_f32[off] = v;
                } else if (p.mode == 2) {
                    Y_h[off] = half(gelu_erf(v));
                } else {
                    Y_f32[off] = res_in[off] + ls[col] * v;
                }
            }
        }
    }
}

kernel void k_vis_gemm_f16_nax(
    device half*            X_h    [[buffer(0)]], // [N, K] half
    device half*            W_h    [[buffer(1)]], // [M, K] half
    device const float*     bias   [[buffer(2)]], // [M] float (or dummy)
    device const float*     ls     [[buffer(3)]], // [M] float (or dummy)
    device const float*     res_in [[buffer(4)]], // [N, M] float (or dummy)
    device float*           Y_f32  [[buffer(5)]], // [N, M] float
    device half*            Y_h    [[buffer(6)]], // [N, M] half (mode==2)
    constant VisGemmParams& p      [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    const uint m0 = tgp.x * 64;
    const uint n0 = tgp.y * 64;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint n_rem = min(64u, p.N - n0);
    if (n_rem <= 16)      run_vis_gemm_nax<16>(X_h, W_h, bias, ls, res_in, Y_f32, Y_h, p, m0, n0);
    else if (n_rem <= 32) run_vis_gemm_nax<32>(X_h, W_h, bias, ls, res_in, Y_f32, Y_h, p, m0, n0);
    else                  run_vis_gemm_nax<64>(X_h, W_h, bias, ls, res_in, Y_f32, Y_h, p, m0, n0);
}

// ============================================================================
// 4b. Single-Dispatch Fused Q+K+V NAX GEMM (tgp.z = 0:Q, 1:K, 2:V)
//     - Eliminates 46 barriers across 23 ViT layers
//     - Writes V DIRECTLY to head-major V_h [16, N, 64] half (zero V round-trip!)
//     - Writes Q, K as compact [N, 1024] half (2x less DRAM traffic before RoPE!)
// ============================================================================
template<int BM_N>
static inline void run_vis_qkv_nax(
    device half* X_h, device half* W_h, device const float* bias,
    device half* out_buf, uint N, uint m0, uint n0, uint which)
{
    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(1024, int(N)));
    auto gW = tensor<device half, dextents<int, 2>, tensor_inline>(W_h, dextents<int, 2>(1024, 1024));
    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 1024, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mX = gX.slice(0, int(n0));
    auto mW = gW.slice(0, int(m0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, cT);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = m0 + uint(idx[0]);
            uint row = n0 + uint(idx[1]);
            if (col < 1024 && row < N) {
                half val = half(cT[i] + bias[col]);
                if (which == 2) {
                    // Direct head-major store: V_h[h, row, d] where m0 is 64-aligned -> h = col >> 6!
                    uint h = col >> 6;
                    uint d = col & 63u;
                    out_buf[(uint64_t(h) * N + row) * 64 + d] = val;
                } else {
                    out_buf[uint64_t(row) * 1024 + col] = val;
                }
            }
        }
    }
}

kernel void k_vis_qkv_fused_nax(
    device half*           X_h      [[buffer(0)]], // [N, 1024] half
    device const uint8_t*  vis_base [[buffer(1)]], // visWeightsBuf base
    device half*           Q_tmp    [[buffer(2)]], // [N, 1024] half
    device half*           K_tmp    [[buffer(3)]], // [N, 1024] half
    device half*           V_h      [[buffer(4)]], // [16, N, 64] head-major half!
    constant VisQKVParams& p        [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]])    // x=0..15 (64 cols/TG), y=(N+63)/64, z=0..2
{
    const uint m0 = tgp.x * 64;
    const uint n0 = tgp.y * 64;
    const uint z  = tgp.z;
    if (m0 >= 1024 || n0 >= p.N || z >= 3) return;
    uint64_t w_off = (z == 0) ? p.wq_off : ((z == 1) ? p.wk_off : p.wv_off);
    uint64_t b_off = (z == 0) ? p.bq_off : ((z == 1) ? p.bk_off : p.bv_off);
    device half*        W_h  = (device half*)(vis_base + w_off);
    device const float* bias = (device const float*)(vis_base + b_off);
    device half*        out  = (z == 0) ? Q_tmp : ((z == 1) ? K_tmp : V_h);
    const uint n_rem = min(64u, p.N - n0);
    if (n_rem <= 16)      run_vis_qkv_nax<16>(X_h, W_h, bias, out, p.N, m0, n0, z);
    else if (n_rem <= 32) run_vis_qkv_nax<32>(X_h, W_h, bias, out, p.N, m0, n0, z);
    else                  run_vis_qkv_nax<64>(X_h, W_h, bias, out, p.N, m0, n0, z);
}

// ============================================================================
// 5. Axial 2D RoPE + Scale Q + Head-Major Half Pack [16, N, 64] (Q & K only; V_h already packed!)
//    Grid: (16, N, 1), TG: (32, 1, 1) -> 1 lane per pair (j = 0..31)!
// ============================================================================
kernel void k_vis_rope_qkv_pack(
    device const half*      Q_in [[buffer(0)]], // [N, 1024] half
    device const half*      K_in [[buffer(1)]], // [N, 1024] half
    device half*            Q_h  [[buffer(2)]], // [16, N, 64] half
    device half*            K_h  [[buffer(3)]], // [16, N, 64] half
    constant VisRopeParams& p    [[buffer(4)]],
    uint2 tgp   [[threadgroup_position_in_grid]], // x=head(0..15), y=tok(0..N-1)
    ushort lane [[thread_index_in_simdgroup]])    // 0..31 (pair index in HD=64!)
{
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= 16 || t >= p.N) return;

    float pos_h = 0.0f, pos_w = 0.0f;
    if (t > 0) {
        uint pid = t - 1;
        pos_h = float(pid / p.gw + 1);
        pos_w = float(pid % p.gw + 1);
    }

    uint pair_in_half = lane & 15u;
    float inv_freq = pow(10000.0f, -float(pair_in_half * 2) * (1.0f / 32.0f));
    float angle = ((lane < 16) ? pos_w : pos_h) * inv_freq;
    float cs = cos(angle);
    float sn = sin(angle);

    uint64_t src_off = (uint64_t(t) * 16 + h) * 64 + uint(lane) * 2;
    uint64_t dst_off = (uint64_t(h) * p.N + t) * 64 + uint(lane) * 2;

    half2 qh = *(device const half2*)(Q_in + src_off);
    float q0 = float(qh.x), q1 = float(qh.y);
    float qr0 = (q0 * cs - q1 * sn) * p.inv_sqrt_hd;
    float qr1 = (q0 * sn + q1 * cs) * p.inv_sqrt_hd;
    *(device half2*)(Q_h + dst_off) = half2(half(qr0), half(qr1));

    half2 kh = *(device const half2*)(K_in + src_off);
    float k0 = float(kh.x), k1 = float(kh.y);
    float kr0 = k0 * cs - k1 * sn;
    float kr1 = k0 * sn + k1 * cs;
    *(device half2*)(K_h + dst_off) = half2(half(kr0), half(kr1));
}

// ============================================================================
// 6. Metal 4.0 NAX Bidirectional FlashAttention (BQ=64, BKV=64, HD=64)
//    Zero sh_Q / sh_K / sh_V SMEM! Streams head-major Q_h, K_h, V_h straight
//    from L2/SLC into M5 Max NAX with 64x64x64 tiles! Total SMEM = 24.8 KB!
//    Outputs attn_out_h [N, 1024] half directly ready for Wo NAX GEMM!
//    Grid: (16, (N+63)/64, 1), TG: (128, 1, 1) (4 simdgroups)
// ============================================================================
kernel void k_vis_flash_attn_nax(
    device half*            Q_h   [[buffer(0)]], // [16, N, 64] pre-scaled by 1/sqrt(64)
    device half*            K_h   [[buffer(1)]], // [16, N, 64]
    device half*            V_h   [[buffer(2)]], // [16, N, 64]
    device half*            O_h   [[buffer(3)]], // [N, 1024]
    constant VisAttnParams& p     [[buffer(4)]],
    uint2  tgp  [[threadgroup_position_in_grid]], // x=h(0..15), y=q_tile
    uint   tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgp.x;
    const uint q0 = tgp.y * 64;
    if (h >= p.H || q0 >= p.N) return;
    const uint q_rem = min(64u, p.N - q0);

    threadgroup half  sh_SP[64 * 64]; // 8 KB total! Reused in-place for S -> P!
    threadgroup float sh_m[64];
    threadgroup float sh_l[64];
    threadgroup float sh_alpha[64];

    if (tid < 64) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t h_off = uint64_t(h) * p.N * 64;
    auto gQ = tensor<device half,      dextents<int, 2>,   tensor_inline>(Q_h + h_off, dextents<int, 2>(64, int(p.N)));
    auto gK = tensor<device half,      dextents<int, 2>,   tensor_inline>(K_h + h_off, dextents<int, 2>(64, int(p.N)));
    auto gV = tensor<device half,      dextents<int, 2>,   tensor_inline>(V_h + h_off, dextents<int, 2>(64, int(p.N)));
    auto tSP = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_SP, extents<int, 64, 64>());

    auto mQ = gQ.slice(0, int(q0));

    constexpr auto desc_qk = matmul2d_descriptor(64, 64, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto mV0 = gV.slice(0, 0);
    auto oT = op_pv.get_destination_cooperative_tensor<decltype(tSP), decltype(mV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    for (uint k0 = 0; k0 < p.N; k0 += 64) {
        const uint k_rem = min(64u, p.N - k0);
        auto mK = gK.slice(0, int(k0));
        op_qk.run(mQ, mK, tSP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online Softmax across 64 query rows in FP32, overwriting sh_SP in-place!
        for (uint q = sg; q < 64; q += 4) {
            bool v0 = (q < q_rem) && (lane < k_rem);
            bool v1 = (q < q_rem) && ((lane + 32) < k_rem);
            float s0 = v0 ? float(sh_SP[q * 64 + lane])      : -1e30f;
            float s1 = v1 ? float(sh_SP[q * 64 + lane + 32]) : -1e30f;
            float rmax = simd_max(max(s0, s1));
            float m_old = sh_m[q];
            float m_new = max(m_old, rmax);
            float alpha = (m_old > -1e20f) ? exp(m_old - m_new) : 0.0f;
            float p0 = v0 ? exp(s0 - m_new) : 0.0f;
            float p1 = v1 ? exp(s1 - m_new) : 0.0f;
            float l_new = sh_l[q] * alpha + simd_sum(p0 + p1);
            if (lane == 0) {
                sh_m[q] = m_new;
                sh_l[q] = l_new;
                sh_alpha[q] = alpha;
            }
            sh_SP[q * 64 + lane]      = half(p0);
            sh_SP[q * 64 + lane + 32] = half(p1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale oT accumulator by sh_alpha[q]
        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto idx = oT.get_multidimensional_index(i);
                oT[i] *= sh_alpha[uint(idx[1])];
            }
        }

        // Accumulate P[64, 64] @ V[64, 64] -> oT[64, 64] directly from device half V_h!
        auto mV = gV.slice(0, int(k0));
        op_pv.run(tSP, mV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize by 1/l and store directly to O_h [N, 16, 64] half!
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint q = uint(idx[1]);
            if (q < q_rem && d < 64) {
                float inv_l = (sh_l[q] > 0.0f) ? (1.0f / sh_l[q]) : 0.0f;
                O_h[(uint64_t(q0 + q) * 16 + h) * 64 + d] = half(oT[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 7. 2x2 Spatial Merge (pixel_shuffle): drop CLS, concat 2x2 patches -> [mh*mw, 4096] half
//    Matches GGML order: for (my, mx): [(2*my+0,2*mx+0), (2*my+0,2*mx+1), (2*my+1,2*mx+0), (2*my+1,2*mx+1)]
//    Grid: (mh*mw, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void k_vis_spatial_merge_h(
    device const float*     x_in  [[buffer(0)]], // [1 + gh*gw, 1024]
    device half*            out_h [[buffer(1)]], // [mh*mw, 4096]
    constant VisMergeParams& p    [[buffer(2)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n_out = p.mh * p.mw;
    if (tgp >= n_out) return;
    const uint my = tgp / p.mw;
    const uint mx = tgp % p.mw;
    const uint c0 = tid * 4;

    const uint p00 = 1 + (2 * my + 0) * p.gw + (2 * mx + 0);
    const uint p01 = 1 + (2 * my + 0) * p.gw + (2 * mx + 1);
    const uint p10 = 1 + (2 * my + 1) * p.gw + (2 * mx + 0);
    const uint p11 = 1 + (2 * my + 1) * p.gw + (2 * mx + 1);

    device half* dst = out_h + uint64_t(tgp) * 4096;
    *(device half4*)(dst +    0 + c0) = half4(*(device const float4*)(x_in + uint64_t(p00) * 1024 + c0));
    *(device half4*)(dst + 1024 + c0) = half4(*(device const float4*)(x_in + uint64_t(p01) * 1024 + c0));
    *(device half4*)(dst + 2048 + c0) = half4(*(device const float4*)(x_in + uint64_t(p10) * 1024 + c0));
    *(device half4*)(dst + 3072 + c0) = half4(*(device const float4*)(x_in + uint64_t(p11) * 1024 + c0));
}

// ============================================================================
// 8. Scatter Image Embeddings into Target LM b_cur[B, D] at image token slots
//    Grid: (B, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void k_scatter_img_embeds(
    device const float*   img_embeds [[buffer(0)]], // [N_img, D]
    device const int32_t* slot_map   [[buffer(1)]], // [B]: >=0 index into img_embeds, -1 text token
    device float*         b_cur      [[buffer(2)]], // [B, D]
    constant uint&        D          [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    int slot = slot_map[tgp];
    if (slot < 0) return;
    device const float* src = img_embeds + uint64_t(slot) * D;
    device float*       dst = b_cur      + uint64_t(tgp)  * D;
    for (uint i = tid * 4; i < D; i += tg_size * 4) {
        *(device float4*)(dst + i) = *(device const float4*)(src + i);
    }
}
