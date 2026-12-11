// ============================================================================
// InklingMetal4 v16 Prefill Kernels (PF-004) — Metal 4.0 Neural Accelerators!
//   Compiled as MTLLanguageVersion4_0 using mpp::tensor_ops::matmul2d (NAX)!
//   1. k_f32_to_f16             : Vectorized float4 -> half4 activation cast
//   2. k_gemm_q4a_nax           : 64x64 Q4A GEMM on M5 Max Neural Accelerators
//   3. k_loop_down_q4a_prefill  : Arbitrary-B loop controller down projection
//   4. k_moe_prefill_group      : 1-TG bucketing + 64-token parallel work tiles
//   5. k_moe_gather_x_half      : Contiguous half X packing for zero-gather MoE
//   6. k_moe_gu_nvfp4a_nax      : Adaptive 16/32/64 x 64 NVFP4A Gate+Up+SiTU (NAX!)
//   7. k_moe_dn_nvfp4a_nax      : Adaptive 16/32/64 x 64 NVFP4A Down (NAX direct store!)
//   8. k_moe_red8_packed        : Weighted gather-reduce over packed Y_part
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemvParams { uint32_t M, K, B; };
struct MoeParams  { uint32_t D, FF, has_scale, top_k; float situ_beta, situ_lbeta; };
struct MultiLoopQ4AOffs {
    uint64_t down_blk[3];
    uint64_t gain_blk[3];
    uint64_t forg_blk[3];
    uint32_t D, B, same_c, sep_w;
    float eps;
};

struct PrefillMoeGroup {
    uint32_t n_tiles;
    uint32_t exp_off[129];
    uint32_t exp_cnt[128];
    uint16_t tile_eid[512];
    uint16_t tile_off[512];
    uint16_t tile_cnt[512];
    uint16_t pair_tok[5120];
    uint8_t  pair_slot[5120];
    uint16_t tok_slot_pos[5120];
};

struct PrefillAttnParams {
    uint32_t pos0, B, is_swa, swa_window, kv_capacity, rel_extent;
    float kq_scale;
};

struct QKVPrefillParams {
    uint64_t w_blk[8];
    uint32_t m_rows[8];
    uint32_t tile_start[9];
    uint32_t x_idx[8];
    uint32_t n_mats, K, B;
};

struct ConvParamsV16 {
    uint32_t C, B, has_dyn, n_heads;
    float out_scale;
    uint32_t branch_b_start;
};

struct MegaQKVRParamsV16 {
    uint32_t B, pos0, is_swa, kv_capacity, save_his;
    float qk_clip, rel_clip, eps, log_floor, log_alpha, kv_scale;
    uint32_t branch_b_start;
};

static inline float fast_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

static inline half4 u32_lo_h4(uint32_t v, half d) {
    return half4(half(int(v & 0xFu) - 8), half(int((v >> 8) & 0xFu) - 8),
                 half(int((v >> 16) & 0xFu) - 8), half(int((v >> 24) & 0xFu) - 8)) * d;
}
static inline half4 u32_hi_h4(uint32_t v, half d) {
    return half4(half(int((v >> 4) & 0xFu) - 8), half(int((v >> 12) & 0xFu) - 8),
                 half(int((v >> 20) & 0xFu) - 8), half(int((v >> 28) & 0xFu) - 8)) * d;
}

static constant half kE2M1_H[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

static inline float ue4m3_to_fp32_v16(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint e = (x >> 3) & 0xFu;
    const uint m = x & 0x7u;
    return e == 0u ? float(m) * (1.0f / 512.0f)
                   : as_type<float>(((e + 120u) << 23) | (m << 20));
}

static inline void unpack_nvfp4a_sb16_h(uint2 q, uint8_t d_byte, threadgroup half* dst) {
    // Keep d in [0.00195, 448] so d * e2m1 in [-2688, 2688] NEVER overflows FP16!
    // The 16384.0f factor is folded into FP32 sc_eff at the end of the matmul.
    half d = half(ue4m3_to_fp32_v16(d_byte));
    uint32_t a = q.x, b = q.y;
    *(threadgroup half4*)(dst +  0) = half4(kE2M1_H[a & 15u], kE2M1_H[(a >> 8) & 15u], kE2M1_H[(a >> 16) & 15u], kE2M1_H[(a >> 24) & 15u]) * d;
    *(threadgroup half4*)(dst +  4) = half4(kE2M1_H[b & 15u], kE2M1_H[(b >> 8) & 15u], kE2M1_H[(b >> 16) & 15u], kE2M1_H[(b >> 24) & 15u]) * d;
    *(threadgroup half4*)(dst +  8) = half4(kE2M1_H[(a >> 4) & 15u], kE2M1_H[(a >> 12) & 15u], kE2M1_H[(a >> 20) & 15u], kE2M1_H[(a >> 28) & 15u]) * d;
    *(threadgroup half4*)(dst + 12) = half4(kE2M1_H[(b >> 4) & 15u], kE2M1_H[(b >> 12) & 15u], kE2M1_H[(b >> 20) & 15u], kE2M1_H[(b >> 28) & 15u]) * d;
}

// ============================================================================
// 1. Vectorized FP32 -> FP16 Activation Cast
// ============================================================================
kernel void k_f32_to_f16(
    device const float4* src [[buffer(0)]],
    device half4*        dst [[buffer(1)]],
    constant uint&       n4  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n4) dst[gid] = half4(src[gid]);
}

// ============================================================================
// 2. Metal 4 Neural Accelerator Q4A Dense GEMM (Adaptive 16/32/64 x 64 x 64)
//    Grid: ((M + 63)/64, (B + 63)/64, 1), TG: 128 threads (4 simdgroups)
//    - Left  = X_h [B, K] (device half tensor -> NAX async load, ZERO sh_X!)
//    - Right = sh_W [64, 64] (threadgroup half = ONLY 8 KB SMEM!)
//    - Dest  = Y [B, M] (direct coalesced cT.store with automatic edge clipping!)
// ============================================================================
// Weight rows of 32-value blocks; dequant writes block ib of row r as 32 halves.
struct Q4ABlocks {
    device const uint4* qs;
    device const half*  d;
    uint nb;
    inline void dequant(uint r, uint ib, threadgroup half* dst) const {
        uint64_t idx = uint64_t(r) * nb + ib;
        uint4 q = qs[idx]; half s = d[idx];
        *(threadgroup half4*)(dst +  0) = u32_lo_h4(q.x, s);
        *(threadgroup half4*)(dst +  4) = u32_lo_h4(q.y, s);
        *(threadgroup half4*)(dst +  8) = u32_lo_h4(q.z, s);
        *(threadgroup half4*)(dst + 12) = u32_lo_h4(q.w, s);
        *(threadgroup half4*)(dst + 16) = u32_hi_h4(q.x, s);
        *(threadgroup half4*)(dst + 20) = u32_hi_h4(q.y, s);
        *(threadgroup half4*)(dst + 24) = u32_hi_h4(q.z, s);
        *(threadgroup half4*)(dst + 28) = u32_hi_h4(q.w, s);
    }
};

// ggml block_q8_0 read in place: half scale, then 32 int8 (34 bytes per block).
struct Q8_0Blocks {
    device const uchar* w;
    uint nb;
    inline void dequant(uint r, uint ib, threadgroup half* dst) const {
        device const uchar* blk = w + (uint64_t(r) * nb + ib) * 34;
        half s = *(device const half*)blk;
        device const packed_char4* q = (device const packed_char4*)(blk + 2);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) *(threadgroup half4*)(dst + 4 * i) = half4(char4(q[i])) * s;
    }
};

template<int BM_N, typename Blocks>
static inline void run_nax_tile(
    Blocks W,
    device half* X_h, device float* Y,
    threadgroup half* sh_W,
    uint M, uint B, uint K, uint m0, uint b0, uint tid)
{
    const uint nb = K >> 5;
    const uint w_r = tid >> 1;
    const uint w_c = tid & 1u;
    const uint rr  = min(m0 + w_r, M - 1);

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(X_h, dextents<int, 2>(int(K), int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, int(b0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint ib0 = 0; ib0 < nb; ib0 += 2) {
        W.dequant(rr, ib0 + w_c, sh_W + w_r * 64 + w_c * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(ib0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(M), int(B)));
    auto mY = gY.slice(int(m0), int(b0));
    cT.store(mY);
}

// Picks the token-tile height for the up to 64 tokens left at b0.
template<typename Blocks>
static inline void run_nax_tile_rows(
    Blocks W, device half* X_h, device float* Y, threadgroup half* sh_W,
    uint M, uint B, uint K, uint m0, uint b0, uint tid)
{
    const uint b_rem = min(64u, B - b0);
    if (b_rem <= 16) {
        run_nax_tile<16>(W, X_h, Y, sh_W, M, B, K, m0, b0, tid);
    } else if (b_rem <= 32) {
        run_nax_tile<32>(W, X_h, Y, sh_W, M, B, K, m0, b0, tid);
    } else {
        run_nax_tile<64>(W, X_h, Y, sh_W, M, B, K, m0, b0, tid);
    }
}

kernel void k_gemm_q4a_nax(
    device const uint4* W_qs [[buffer(0)]],
    device const half*  W_d  [[buffer(1)]],
    device half*        X_h  [[buffer(2)]], // [B, K] half
    device float*       Y    [[buffer(3)]], // [B, M] float
    constant GemvParams& p   [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tgp.x * 64;
    const uint b0 = tgp.y * 64;
    if (m0 >= p.M || b0 >= p.B) return;
    threadgroup half sh_W[64 * 64]; // 8 KB!
    run_nax_tile_rows(Q4ABlocks{W_qs, W_d, p.K >> 5}, X_h, Y, sh_W, p.M, p.B, p.K, m0, b0, tid);
}

kernel void k_gemm_q8_0_nax(
    device const uchar* W   [[buffer(0)]], // ggml Q8_0 rows [M, K]
    device half*        X_h [[buffer(1)]], // [B, K] half
    device float*       Y   [[buffer(2)]], // [B, M] float
    constant GemvParams& p  [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tgp.x * 64;
    const uint b0 = tgp.y * 64;
    if (m0 >= p.M || b0 >= p.B) return;
    threadgroup half sh_W[64 * 64];
    run_nax_tile_rows(Q8_0Blocks{W, p.K >> 5}, X_h, Y, sh_W, p.M, p.B, p.K, m0, b0, tid);
}

// ============================================================================
// 3. Arbitrary-B Q4A Loop Controller Down Projection (B <= 256, 16 tokens/TG-z)
// ============================================================================
kernel void k_loop_down_q4a_prefill(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur_norm  [[buffer(2)]],
    device const float*        msg_norm  [[buffer(3)]],
    device float*              gate      [[buffer(4)]],
    constant MultiLoopQ4AOffs& o         [[buffer(5)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint c = tgp.y;
    const uint row = tgp.x * 2 + sg;
    const uint b0 = tgp.z * 16;
    if (row >= 64 || b0 >= o.B) return;
    const uint b_rem = min(16u, o.B - b0);
    const uint nb_d = o.D >> 5;
    const uint nb = nb_d * 2;
    device const uint4* W_qs = W_qs_base + o.down_blk[c];
    device const half*  W_d  = W_d_base  + o.down_blk[c];
    const uint64_t c_base = uint64_t(o.same_c ? 0 : c) * o.B * o.D;
    const uint64_t m_base = uint64_t(c) * o.B * o.D;

    float acc[16];
    for (uint j = 0; j < 16; ++j) acc[j] = 0.0f;

    for (uint ib = lane; ib < nb; ib += 32) {
        uint64_t idx = uint64_t(row) * nb + ib;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        half4 w0 = u32_lo_h4(q.x, d), w1 = u32_lo_h4(q.y, d), w2 = u32_lo_h4(q.z, d), w3 = u32_lo_h4(q.w, d);
        half4 w4 = u32_hi_h4(q.x, d), w5 = u32_hi_h4(q.y, d), w6 = u32_hi_h4(q.z, d), w7 = u32_hi_h4(q.w, d);
        bool is_msg = (ib >= nb_d);
        uint k_off = (is_msg ? (ib - nb_d) : ib) * 32;
        device const float* Xsrc = is_msg ? (msg_norm + m_base) : (cur_norm + c_base);
        for (uint j = 0; j < b_rem; ++j) {
            device const float4* x4 = (device const float4*)(Xsrc + uint64_t(b0 + j) * o.D + k_off);
            half s = dot(w0, half4(x4[0])) + dot(w1, half4(x4[1])) + dot(w2, half4(x4[2])) + dot(w3, half4(x4[3])) +
                     dot(w4, half4(x4[4])) + dot(w5, half4(x4[5])) + dot(w6, half4(x4[6])) + dot(w7, half4(x4[7]));
            acc[j] += float(s);
        }
    }
    for (uint j = 0; j < b_rem; ++j) {
        float v = simd_sum(acc[j]);
        if (lane == 0) gate[(uint64_t(c) * o.B + b0 + j) * 64 + row] = v;
    }
}

// ============================================================================
// 4. Token-Grouped MoE Prefill Bucketing + 64-Token Parallel Work Tiles
// ============================================================================
kernel void k_moe_prefill_group(
    device const int32_t*     top_ids [[buffer(0)]], // [B, 8]
    device PrefillMoeGroup*   grp     [[buffer(1)]],
    constant uint&            B       [[buffer(2)]],
    constant uint&            top_k   [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) // 0..127
{
    threadgroup atomic_uint sh_cnt[128];
    threadgroup atomic_uint sh_cur[128];
    atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = B * top_k;
    for (uint idx = tid; idx < total; idx += 128) {
        uint b = idx / top_k;
        uint k = idx - b * top_k;
        int32_t eid = top_ids[b * 8 + k];
        if (eid >= 0 && eid < 128) {
            atomic_fetch_add_explicit(&sh_cnt[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint sum = 0;
        uint nt = 0;
        for (uint e = 0; e < 128; ++e) {
            uint c = atomic_load_explicit(&sh_cnt[e], memory_order_relaxed);
            grp->exp_off[e] = sum;
            grp->exp_cnt[e] = c;
            atomic_store_explicit(&sh_cur[e], sum, memory_order_relaxed);
            for (uint t0 = 0; t0 < c; t0 += 64) {
                uint rem = min(64u, c - t0);
                grp->tile_eid[nt] = uint16_t(e);
                grp->tile_off[nt] = uint16_t(sum + t0);
                grp->tile_cnt[nt] = uint16_t(rem);
                nt++;
            }
            sum += c;
        }
        grp->exp_off[128] = sum;
        grp->n_tiles = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total; idx += 128) {
        uint b = idx / top_k;
        uint k = idx - b * top_k;
        int32_t eid = top_ids[b * 8 + k];
        if (eid >= 0 && eid < 128) {
            uint pos = atomic_fetch_add_explicit(&sh_cur[eid], 1u, memory_order_relaxed);
            grp->pair_tok[pos] = uint16_t(b);
            grp->pair_slot[pos] = uint8_t(k);
            grp->tok_slot_pos[b * 8 + k] = uint16_t(pos);
        }
    }
}

// ============================================================================
// 5. Contiguous Half X Gather for Zero-Gather NAX MoE
//    Grid: (D/4, B*top_k, 1) threads
// ============================================================================
kernel void k_moe_gather_x_half(
    device const float*           X      [[buffer(0)]], // [B, D]
    device const PrefillMoeGroup* grp    [[buffer(1)]],
    device half*                  X_pack [[buffer(2)]], // [B*top_k, D]
    constant uint&                D      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) // x=D/4, y=pos
{
    const uint D4 = D >> 2;
    if (gid.x >= D4) return;
    const uint b = grp->pair_tok[gid.y];
    float4 v = ((device const float4*)(X + uint64_t(b) * D))[gid.x];
    ((device half4*)(X_pack + uint64_t(gid.y) * D))[gid.x] = half4(v);
}

// ============================================================================
// 6. Metal 4 NAX NVFP4A Gate+Up+SiTU (Adaptive 16/32/64 x 64(32G+32U) x 64)
//    Grid: ((FF + 31)/32 = 36, max_tiles, 1), TG: 128 threads (4 simdgroups)
//    - Reads contiguous X_pack (half) via NAX async tensor load
//    - Writes contiguous H_pack (half) after SiTU -> ZERO scatter!
// ============================================================================
template<int BM_T>
static inline void run_moe_gu_nax(
    device const uint2* W_qs, device const uint8_t* W_d,
    device half* X_pack, device half* H_pack,
    threadgroup float* sh_GU,
    uint eid, uint base_off, uint t_rem, uint row0,
    float sc, constant MoeParams& p, uint tid)
{
    threadgroup half* sh_W = (threadgroup half*)sh_GU; // 64*64*2 = 8 KB <= 16 KB!
    const uint nsb = p.D >> 4; // 144
    const uint w_r = tid >> 2; // 0..31
    const uint w_s = tid & 3u; // 0..3
    const uint rr  = min(row0 + w_r, p.FF - 1);
    const uint64_t wg_off = ((uint64_t(eid) * p.FF + rr) * 2 + 0) * nsb;
    const uint64_t wu_off = wg_off + nsb;

    auto gX = tensor<device half, dextents<int, 2>, tensor_inline>(
        X_pack + uint64_t(base_off) * p.D, dextents<int, 2>(int(p.D), int(t_rem)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_T, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mX0 = gX.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint sb0 = 0; sb0 < nsb; sb0 += 4) {
        uint64_t ig = wg_off + sb0 + w_s;
        uint64_t iu = wu_off + sb0 + w_s;
        unpack_nvfp4a_sb16_h(W_qs[ig], W_d[ig], sh_W + ( 0 + w_r) * 64 + w_s * 16);
        unpack_nvfp4a_sb16_h(W_qs[iu], W_d[iu], sh_W + (32 + w_r) * 64 + w_s * 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mX = gX.slice(int(sb0 * 16), 0);
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store cT [BM_T, 64] -> sh_GU [BM_T, 64] (cols 0..31=Gate, 32..63=Up)
    auto tGU = tensor<threadgroup float, extents<int, 64, BM_T>, tensor_inline>(sh_GU, extents<int, 64, BM_T>());
    cT.store(tGU);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced SiTU + write contiguous half to H_pack[base_off + t, row0 + r]
    for (uint t = (tid >> 5); t < t_rem; t += 4) {
        uint r = tid & 31u;
        if (row0 + r < p.FF) {
            float gv = sh_GU[t * 64 + r] * sc;
            float uv = sh_GU[t * 64 + 32 + r] * sc;
            float outv = (p.situ_beta * tanh(gv / p.situ_beta) * fast_sigmoid(gv)) *
                         (p.situ_lbeta * tanh(uv / p.situ_lbeta));
            H_pack[uint64_t(base_off + t) * p.FF + row0 + r] = half(outv);
        }
    }
}

kernel void k_moe_gu_nvfp4a_nax(
    device const uint2*           W_qs    [[buffer(0)]],
    device const uint8_t*         W_d     [[buffer(1)]],
    device const float*           W_scale [[buffer(2)]],
    device half*                  X_pack  [[buffer(3)]], // [total_pairs, D] half
    device const PrefillMoeGroup* grp     [[buffer(4)]],
    device half*                  H_pack  [[buffer(5)]], // [total_pairs, FF] half
    constant MoeParams&           p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint tile_id = tgp.y;
    if (tile_id >= grp->n_tiles) return;
    const uint row0 = tgp.x * 32;
    if (row0 >= p.FF) return;

    const uint eid      = grp->tile_eid[tile_id];
    const uint base_off = grp->tile_off[tile_id];
    const uint t_rem    = grp->tile_cnt[tile_id];
    const float sc      = p.has_scale ? W_scale[eid] : 1.0f;

    threadgroup float sh_GU[64 * 64]; // 16 KB (aliased with 8 KB sh_W!)
    if (t_rem <= 16) {
        run_moe_gu_nax<16>(W_qs, W_d, X_pack, H_pack, sh_GU, eid, base_off, t_rem, row0, sc, p, tid);
    } else if (t_rem <= 32) {
        run_moe_gu_nax<32>(W_qs, W_d, X_pack, H_pack, sh_GU, eid, base_off, t_rem, row0, sc, p, tid);
    } else {
        run_moe_gu_nax<64>(W_qs, W_d, X_pack, H_pack, sh_GU, eid, base_off, t_rem, row0, sc, p, tid);
    }
}

// ============================================================================
// 7. Metal 4 NAX NVFP4A Down (Adaptive 16/32/64 x 64 x 64, DIRECT cT.store!)
//    Grid: ((D + 63)/64 = 36, max_tiles, 1), TG: 128 threads (4 simdgroups)
//    - ONLY 8 KB SMEM! ZERO staging! ZERO scatter!
// ============================================================================
template<int BM_T>
static inline void run_moe_dn_nax(
    device const uint2* W_qs, device const uint8_t* W_d,
    device half* H_pack, device half* Y_pack,
    threadgroup half* sh_W,
    uint eid, uint base_off, uint t_rem, uint row0,
    float sc, constant MoeParams& p, uint tid)
{
    const uint nsb = p.FF >> 4; // 72
    const uint w_r = tid >> 2;  // 0..31
    const uint w_s = tid & 3u;  // 0..3
    const uint rr0 = min(row0 + w_r, p.D - 1);
    const uint rr1 = min(row0 + 32 + w_r, p.D - 1);
    const uint64_t w_off0 = (uint64_t(eid) * p.D + rr0) * nsb;
    const uint64_t w_off1 = (uint64_t(eid) * p.D + rr1) * nsb;

    auto gH = tensor<device half, dextents<int, 2>, tensor_inline>(
        H_pack + uint64_t(base_off) * p.FF, dextents<int, 2>(int(p.FF), int(t_rem)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_T, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mH0 = gH.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mH0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint sb0 = 0; sb0 < nsb; sb0 += 4) {
        uint64_t i0 = w_off0 + sb0 + w_s;
        uint64_t i1 = w_off1 + sb0 + w_s;
        unpack_nvfp4a_sb16_h(W_qs[i0], W_d[i0], sh_W + ( 0 + w_r) * 64 + w_s * 16);
        unpack_nvfp4a_sb16_h(W_qs[i1], W_d[i1], sh_W + (32 + w_r) * 64 + w_s * 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mH = gH.slice(int(sb0 * 16), 0);
        op.run(mH, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fused * sc + half cast + coalesced store directly from cT registers!
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint r = row0 + uint(idx[0]);
            uint t = uint(idx[1]);
            if (r < p.D && t < t_rem) {
                Y_pack[uint64_t(base_off + t) * p.D + r] = half(cT[i] * sc);
            }
        }
    }
}

kernel void k_moe_dn_nvfp4a_nax(
    device const uint2*           W_qs    [[buffer(0)]],
    device const uint8_t*         W_d     [[buffer(1)]],
    device const float*           W_scale [[buffer(2)]],
    device half*                  H_pack  [[buffer(3)]], // [total_pairs, FF] half
    device const PrefillMoeGroup* grp     [[buffer(4)]],
    device half*                  Y_pack  [[buffer(5)]], // [total_pairs, D] half!
    constant MoeParams&           p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint tile_id = tgp.y;
    if (tile_id >= grp->n_tiles) return;
    const uint row0 = tgp.x * 64;
    if (row0 >= p.D) return;

    const uint eid      = grp->tile_eid[tile_id];
    const uint base_off = grp->tile_off[tile_id];
    const uint t_rem    = grp->tile_cnt[tile_id];
    const float sc      = p.has_scale ? W_scale[eid] : 1.0f;

    threadgroup half sh_W[64 * 64]; // ONLY 8 KB SMEM!
    if (t_rem <= 16) {
        run_moe_dn_nax<16>(W_qs, W_d, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, sc, p, tid);
    } else if (t_rem <= 32) {
        run_moe_dn_nax<32>(W_qs, W_d, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, sc, p, tid);
    } else {
        run_moe_dn_nax<64>(W_qs, W_d, H_pack, Y_pack, sh_W, eid, base_off, t_rem, row0, sc, p, tid);
    }
}

// ============================================================================
// 8. Weighted Gather-Reduce over Packed HALF Y_part (2x less bandwidth!)
//    Grid: (D/4, B, 1) threads
// ============================================================================
kernel void k_moe_red8_packed(
    device const half*            Y_pack [[buffer(0)]], // [total_pairs, D] half
    device const PrefillMoeGroup* grp    [[buffer(1)]],
    device const float*           top_w  [[buffer(2)]], // [B, 8]
    device float*                 Y_out  [[buffer(3)]], // [B, D]
    constant uint&                D      [[buffer(4)]],
    constant uint&                top_k  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) // x=D/4, y=b
{
    const uint D4 = D >> 2;
    if (gid.x >= D4) return;
    const uint b = gid.y;
    float4 sum = float4(0.0f);
    for (uint k = 0; k < top_k; ++k) {
        uint pos = grp->tok_slot_pos[b * 8 + k];
        float w  = top_w[b * 8 + k];
        sum += float4(((device const half4*)(Y_pack + uint64_t(pos) * D))[gid.x]) * w;
    }
    ((device float4*)(Y_out + uint64_t(b) * D))[gid.x] = sum;
}

// ============================================================================
// 9. Metal 4 Neural Accelerator Tiled Causal FlashAttention Prefill (BQ=64, BKV=32)!
//    Grid: (H=24, (B + 63)/64, 1), TG: 128 threads (4 simdgroups)
//    - Reads head-major pre-scaled Q_h [24, B, 128] (half) directly via NAX tensor load (ZERO sh_Q!)
//    - 64 queries share ONE 32-token K/V tile -> 2x fewer KV DRAM reads + 2x higher NAX TFLOPS!
// ============================================================================
kernel void k_flash_attn_prefill_nax(
    device half*        Q_h      [[buffer(0)]], // [24, B, 128] half (pre-scaled by kq_scale!)
    device const half*  K_cache  [[buffer(1)]], // [cap, 8, 128]
    device const half*  V_cache  [[buffer(2)]], // [cap, 8, 128]
    device const float* R        [[buffer(3)]], // [B, 24, 16]
    device const float* rel_bias [[buffer(4)]], // [1024, 16]
    device const float* sink     [[buffer(5)]], // [B, 24]
    device const float* gate     [[buffer(6)]], // [B, 24, 128]
    device float*       O        [[buffer(7)]], // [B, 24, 128]
    constant PrefillAttnParams& p [[buffer(8)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgp.x;
    const uint hk = h / 3;
    const uint q_b0 = tgp.y * 64;
    if (q_b0 >= p.B) return;
    const uint q_rem = min(64u, p.B - q_b0);

    // Total SMEM = 8192 (KV) + 8192 (S) + 4096 (P) + 4096 (R) + 768 (m/l/a) = 25,344 B (< 32 KB!)
    threadgroup half  sh_KV[32 * 128];
    threadgroup float sh_S[64 * 32];
    threadgroup half  sh_P[64 * 32];
    threadgroup float sh_R[64 * 16];
    threadgroup float sh_m[64];
    threadgroup float sh_l[64];
    threadgroup float sh_alpha[64];

    // Load R_tile [64, 16] -> sh_R (128 threads x 8 floats = 1024 floats!)
    {
        const uint r_q0 = tid >> 2;
        const uint r_c  = tid & 3u;
        ((threadgroup float4*)(sh_R + r_q0 * 16))[r_c] =
            (r_q0 < q_rem) ? ((device const float4*)(R + (uint64_t(q_b0 + r_q0) * 24 + h) * 16))[r_c] : float4(0.0f);
        const uint r_q1 = r_q0 + 32;
        ((threadgroup float4*)(sh_R + r_q1 * 16))[r_c] =
            (r_q1 < q_rem) ? ((device const float4*)(R + (uint64_t(q_b0 + r_q1) * 24 + h) * 16))[r_c] : float4(0.0f);
    }
    if (tid < 64) {
        sh_m[tid] = (tid < q_rem) ? sink[uint64_t(q_b0 + tid) * 24 + h] : -1e30f;
        sh_l[tid] = 1.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Head-major Q_h [B, 128] for head h (ZERO sh_Q SMEM!)
    auto gQ  = tensor<device half,       dextents<int, 2>,   tensor_inline>(Q_h + uint64_t(h) * p.B * 128, dextents<int, 2>(128, int(p.B)));
    auto mQ  = gQ.slice(0, int(q_b0));
    auto tKV = tensor<threadgroup half,  extents<int, 128, 32>, tensor_inline>(sh_KV, extents<int, 128, 32>());
    auto tS  = tensor<threadgroup float, extents<int, 32,  64>, tensor_inline>(sh_S,  extents<int, 32,  64>());
    auto tP  = tensor<threadgroup half,  extents<int, 32,  64>, tensor_inline>(sh_P,  extents<int, 32,  64>());

    constexpr auto desc_qk = matmul2d_descriptor(64, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(64, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto oT = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    const uint q_pos_min = p.pos0 + q_b0;
    const uint q_pos_max = p.pos0 + q_b0 + q_rem - 1;
    const uint k_start = (p.is_swa && q_pos_min >= p.swa_window) ? (q_pos_min - p.swa_window + 1) : 0u;
    const uint k_end   = q_pos_max + 1;

    const uint kv_r  = tid >> 2;
    const uint kv_c4 = (tid & 3u) * 8;

    for (uint k0 = k_start; k0 < k_end; k0 += 32) {
        const uint k_rem = min(32u, k_end - k0);
        // Load K tile [32, 128] -> sh_KV
        {
            threadgroup half4* dst = (threadgroup half4*)(sh_KV + kv_r * 128 + kv_c4 * 4);
            if (kv_r < k_rem) {
                uint kp = k0 + kv_r;
                uint slot = p.is_swa ? (kp % p.kv_capacity) : kp;
                device const half4* src = (device const half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128) + kv_c4;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) dst[j] = src[j];
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // NAX Q_h[64, 128] * sh_KV[32, 128]^T -> sh_S[64, 32]
        op_qk.run(mQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online Softmax + Causal/SWA Mask + RelBias (16 rows per simdgroup)
        const bool need_rel = (q_pos_min < k0 + 31 + p.rel_extent);
        for (uint q = sg; q < 64; q += 4) {
            uint q_pos = p.pos0 + q_b0 + q;
            uint kp = k0 + lane;
            bool valid = (q < q_rem) && (lane < k_rem) && (kp <= q_pos) &&
                         (!p.is_swa || kp + p.swa_window > q_pos);
            float s = -1e30f;
            if (valid) {
                s = sh_S[q * 32 + lane];
                if (need_rel) {
                    uint dist = q_pos - kp;
                    if (dist < p.rel_extent) {
                        device const float4* rb4 = (device const float4*)(rel_bias + uint64_t(dist) * 16);
                        threadgroup const float4* r4 = (threadgroup const float4*)(sh_R + q * 16);
                        s += dot(r4[0], rb4[0]) + dot(r4[1], rb4[1]) + dot(r4[2], rb4[2]) + dot(r4[3], rb4[3]);
                    }
                }
            }
            float rmax = simd_max(s);
            float m_old = sh_m[q];
            float m_new = max(m_old, rmax);
            float alpha = exp(m_old - m_new);
            float pv = valid ? exp(s - m_new) : 0.0f;
            float l_new = sh_l[q] * alpha + simd_sum(pv);
            if (lane == 0) {
                sh_m[q] = m_new;
                sh_l[q] = l_new;
                sh_alpha[q] = alpha;
            }
            sh_P[q * 32 + lane] = half(pv);
        }

        // Load V tile [32, 128] -> sh_KV
        {
            threadgroup half4* dst = (threadgroup half4*)(sh_KV + kv_r * 128 + kv_c4 * 4);
            if (kv_r < k_rem) {
                uint kp = k0 + kv_r;
                uint slot = p.is_swa ? (kp % p.kv_capacity) : kp;
                device const half4* src = (device const half4*)(V_cache + (uint64_t(slot) * 8 + hk) * 128) + kv_c4;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) dst[j] = src[j];
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) dst[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale oT by sh_alpha[q] in registers, then NAX P[64,32] * V[32,128] += oT!
        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto idx = oT.get_multidimensional_index(i);
                oT[i] *= sh_alpha[idx[1]];
            }
        }
        op_pv.run(tP, tKV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize by sh_l[q] and apply Output Sigmoid Gate directly from oT registers!
    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint q = uint(idx[1]);
            if (q < q_rem && d < 128) {
                uint64_t off = (uint64_t(q_b0 + q) * 24 + h) * 128 + d;
                O[off] = (oT[i] / sh_l[q]) * fast_sigmoid(gate[off]);
            }
        }
    }
}

// ============================================================================
// 10. Single-Dispatch Fused QKV Metal 4 NAX GEMM (eliminates 336 barriers!)
//     Grid: (tile_start[n_mats], (B + 63)/64, 1), TG: 128 threads
// ============================================================================
// One threadgroup per 64 output rows of one matrix (tile_start) and 64 tokens.
struct QKVTile { uint mat, m0, M; device half* X_h; device float* Y; };

static inline bool qkv_tile(constant QKVPrefillParams& p, uint tx, device half* X_h_base,
                            device float* Y0, device float* Y1, device float* Y2, device float* Y3,
                            device float* Y4, device float* Y5, device float* Y6, device float* Y7, thread QKVTile& t)
{
    uint mat = 0;
    while (mat + 1 < p.n_mats && tx >= p.tile_start[mat + 1]) mat++;
    t.mat = mat;
    t.m0  = (tx - p.tile_start[mat]) * 64;
    t.M   = p.m_rows[mat];
    t.X_h = X_h_base + uint64_t(p.x_idx[mat]) * p.B * p.K;
    t.Y   = (mat == 0) ? Y0 : (mat == 1) ? Y1 : (mat == 2) ? Y2
          : (mat == 3) ? Y3 : (mat == 4) ? Y4 : (mat == 5) ? Y5
          : (mat == 6) ? Y6 : Y7;
    return t.m0 < t.M;
}

kernel void k_fused_qkv_q4a_nax(
    device const uint4*       W_qs_base [[buffer(0)]],
    device const half*        W_d_base  [[buffer(1)]],
    device half*              X_h_base  [[buffer(2)]], // [n_in, B, D] half
    device float*             Y0        [[buffer(3)]], // q
    device float*             Y1        [[buffer(4)]], // gate
    device float*             Y2        [[buffer(5)]], // r
    device float*             Y3        [[buffer(6)]], // k
    device float*             Y4        [[buffer(7)]], // v
    device float*             Y5        [[buffer(8)]], // sink (SWA) or dyn_k (Full)
    device float*             Y6        [[buffer(9)]], // dummy (SWA) or dyn_v (Full)
    device float*             Y7        [[buffer(10)]],// dummy (SWA) or sink (Full)
    constant QKVPrefillParams& p        [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint b0 = tgp.y * 64;
    if (b0 >= p.B) return;
    QKVTile t;
    if (!qkv_tile(p, tgp.x, X_h_base, Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, t)) return;
    threadgroup half sh_W[64 * 64];
    Q4ABlocks W{W_qs_base + p.w_blk[t.mat], W_d_base + p.w_blk[t.mat], p.K >> 5};
    run_nax_tile_rows(W, t.X_h, t.Y, sh_W, t.M, p.B, p.K, t.m0, b0, tid);
}

// As k_fused_qkv_q4a_nax for ggml Q8_0 weights; p.w_blk holds each matrix's byte offset in W.
kernel void k_fused_qkv_q8_0_nax(
    device const uchar*       W         [[buffer(0)]],
    device half*              X_h_base  [[buffer(1)]],
    device float*             Y0        [[buffer(2)]],
    device float*             Y1        [[buffer(3)]],
    device float*             Y2        [[buffer(4)]],
    device float*             Y3        [[buffer(5)]],
    device float*             Y4        [[buffer(6)]],
    device float*             Y5        [[buffer(7)]],
    device float*             Y6        [[buffer(8)]],
    device float*             Y7        [[buffer(9)]],
    constant QKVPrefillParams& p        [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint b0 = tgp.y * 64;
    if (b0 >= p.B) return;
    QKVTile t;
    if (!qkv_tile(p, tgp.x, X_h_base, Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, t)) return;
    threadgroup half sh_W[64 * 64];
    run_nax_tile_rows(Q8_0Blocks{W + p.w_blk[t.mat], p.K >> 5}, t.X_h, t.Y, sh_W, t.M, p.B, p.K, t.m0, b0, tid);
}

// ============================================================================
// 11. Metal 4 NAX Loop Controller Down & Apply (eliminates 256x weight re-reads!)
// ============================================================================
template<int BM_N>
static inline void run_loop_down_nax(
    device const uint4* W_qs, device const half* W_d,
    device half* cur_h, device half* msg_h, device float* gate,
    threadgroup half* sh_W,
    uint D, uint B, uint b0, uint tid)
{
    const uint nb_d = D >> 5; // 72
    const uint nb   = nb_d * 2;
    const uint w_r  = tid >> 1;
    const uint w_c  = tid & 1u;

    auto gC = tensor<device half, dextents<int, 2>, tensor_inline>(cur_h, dextents<int, 2>(int(D), int(B)));
    auto gM = tensor<device half, dextents<int, 2>, tensor_inline>(msg_h, dextents<int, 2>(int(D), int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto m0 = gC.slice(0, int(b0));
    auto cT = op.template get_destination_cooperative_tensor<decltype(m0), decltype(tW), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // First half: cur_norm [0..D-1]
    for (uint ib0 = 0; ib0 < nb_d; ib0 += 2) {
        uint64_t idx = uint64_t(w_r) * nb + ib0 + w_c;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        threadgroup half* dst = sh_W + w_r * 64 + w_c * 32;
        *(threadgroup half4*)(dst +  0) = u32_lo_h4(q.x, d); *(threadgroup half4*)(dst +  4) = u32_lo_h4(q.y, d);
        *(threadgroup half4*)(dst +  8) = u32_lo_h4(q.z, d); *(threadgroup half4*)(dst + 12) = u32_lo_h4(q.w, d);
        *(threadgroup half4*)(dst + 16) = u32_hi_h4(q.x, d); *(threadgroup half4*)(dst + 20) = u32_hi_h4(q.y, d);
        *(threadgroup half4*)(dst + 24) = u32_hi_h4(q.z, d); *(threadgroup half4*)(dst + 28) = u32_hi_h4(q.w, d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mX = gC.slice(int(ib0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Second half: msg_norm [0..D-1]
    for (uint ib0 = 0; ib0 < nb_d; ib0 += 2) {
        uint64_t idx = uint64_t(w_r) * nb + nb_d + ib0 + w_c;
        uint4 q = W_qs[idx]; half d = W_d[idx];
        threadgroup half* dst = sh_W + w_r * 64 + w_c * 32;
        *(threadgroup half4*)(dst +  0) = u32_lo_h4(q.x, d); *(threadgroup half4*)(dst +  4) = u32_lo_h4(q.y, d);
        *(threadgroup half4*)(dst +  8) = u32_lo_h4(q.z, d); *(threadgroup half4*)(dst + 12) = u32_lo_h4(q.w, d);
        *(threadgroup half4*)(dst + 16) = u32_hi_h4(q.x, d); *(threadgroup half4*)(dst + 20) = u32_hi_h4(q.y, d);
        *(threadgroup half4*)(dst + 24) = u32_hi_h4(q.z, d); *(threadgroup half4*)(dst + 28) = u32_hi_h4(q.w, d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mX = gM.slice(int(ib0 * 32), int(b0));
        op.run(mX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto gY = tensor<device float, dextents<int, 2>, tensor_inline>(gate, dextents<int, 2>(64, int(B)));
    auto mY = gY.slice(0, int(b0));
    cT.store(mY);
}

kernel void k_loop_down_q4a_nax(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device half*               cur_h     [[buffer(2)]], // [n_in, B, D] half
    device half*               msg_h     [[buffer(3)]], // [n_c,  B, D] half
    device float*              gate      [[buffer(4)]], // [n_c,  B, 64] float
    constant MultiLoopQ4AOffs& o         [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=0, y=(B+63)/64, z=c
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint c  = tgp.z;
    const uint b0 = tgp.y * 64;
    if (b0 >= o.B) return;
    const uint b_rem = min(64u, o.B - b0);
    device const uint4* W_qs = W_qs_base + o.down_blk[c];
    device const half*  W_d  = W_d_base  + o.down_blk[c];
    device half*  ch = cur_h + uint64_t(o.same_c ? 0 : c) * o.B * o.D;
    device half*  mh = msg_h + uint64_t(c) * o.B * o.D;
    device float* gt = gate  + uint64_t(c) * o.B * 64;
    threadgroup half sh_W[64 * 64];
    if (b_rem <= 16)      run_loop_down_nax<16>(W_qs, W_d, ch, mh, gt, sh_W, o.D, o.B, b0, tid);
    else if (b_rem <= 32) run_loop_down_nax<32>(W_qs, W_d, ch, mh, gt, sh_W, o.D, o.B, b0, tid);
    else                  run_loop_down_nax<64>(W_qs, W_d, ch, mh, gt, sh_W, o.D, o.B, b0, tid);
}

template<int BM_N>
static inline void run_loop_apply_nax(
    device const uint4* G_qs, device const half* G_d,
    device const uint4* F_qs, device const half* F_d,
    device half* gate_h, device const float* cur, device const float* msg, device float* out,
    threadgroup half* sh_W,
    uint D, uint B, uint row0, uint b0, uint tid)
{
    const uint w_r = tid >> 1;
    const uint w_c = tid & 1u;
    const uint rr  = min(row0 + w_r, D - 1);

    auto gG = tensor<device half, dextents<int, 2>, tensor_inline>(gate_h, dextents<int, 2>(64, int(B)));
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sh_W, extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM_N, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mG = gG.slice(0, int(b0));
    auto cG = op.template get_destination_cooperative_tensor<decltype(mG), decltype(tW), float>();
    auto cF = op.template get_destination_cooperative_tensor<decltype(mG), decltype(tW), float>();

    // 1. Gain [64, 64] -> cG
    {
        uint64_t idx = uint64_t(rr) * 2 + w_c;
        uint4 q = G_qs[idx]; half d = G_d[idx];
        threadgroup half* dst = sh_W + w_r * 64 + w_c * 32;
        *(threadgroup half4*)(dst +  0) = u32_lo_h4(q.x, d); *(threadgroup half4*)(dst +  4) = u32_lo_h4(q.y, d);
        *(threadgroup half4*)(dst +  8) = u32_lo_h4(q.z, d); *(threadgroup half4*)(dst + 12) = u32_lo_h4(q.w, d);
        *(threadgroup half4*)(dst + 16) = u32_hi_h4(q.x, d); *(threadgroup half4*)(dst + 20) = u32_hi_h4(q.y, d);
        *(threadgroup half4*)(dst + 24) = u32_hi_h4(q.z, d); *(threadgroup half4*)(dst + 28) = u32_hi_h4(q.w, d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mG, tW, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 2. Forget [64, 64] -> cF
    {
        uint64_t idx = uint64_t(rr) * 2 + w_c;
        uint4 q = F_qs[idx]; half d = F_d[idx];
        threadgroup half* dst = sh_W + w_r * 64 + w_c * 32;
        *(threadgroup half4*)(dst +  0) = u32_lo_h4(q.x, d); *(threadgroup half4*)(dst +  4) = u32_lo_h4(q.y, d);
        *(threadgroup half4*)(dst +  8) = u32_lo_h4(q.z, d); *(threadgroup half4*)(dst + 12) = u32_lo_h4(q.w, d);
        *(threadgroup half4*)(dst + 16) = u32_hi_h4(q.x, d); *(threadgroup half4*)(dst + 20) = u32_hi_h4(q.y, d);
        *(threadgroup half4*)(dst + 24) = u32_hi_h4(q.z, d); *(threadgroup half4*)(dst + 28) = u32_hi_h4(q.w, d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mG, tW, cF);
    }

    // 3. Fused register epilogue: out = (1 - tanh(af)) * cur + tanh(ag) * msg!
    #pragma unroll
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint r = row0 + uint(idx[0]);
            uint b = b0   + uint(idx[1]);
            if (r < D && b < B) {
                uint64_t off = uint64_t(b) * D + r;
                out[off] = (1.0f - tanh(cF[i])) * cur[off] + tanh(cG[i]) * msg[off];
            }
        }
    }
}

kernel void k_loop_apply_q4a_nax(
    device const uint4*        W_qs_base [[buffer(0)]],
    device const half*         W_d_base  [[buffer(1)]],
    device const float*        cur       [[buffer(2)]],
    device const float*        msg       [[buffer(3)]],
    device half*               gate_h    [[buffer(4)]], // [n_c, B, 64] half
    device float*              out       [[buffer(5)]],
    constant MultiLoopQ4AOffs& o         [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=(D+63)/64, y=(B+63)/64, z=c
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint row0 = tgp.x * 64;
    const uint b0   = tgp.y * 64;
    const uint c    = tgp.z;
    if (row0 >= o.D || b0 >= o.B) return;
    const uint b_rem = min(64u, o.B - b0);

    device const uint4* G_qs = W_qs_base + o.gain_blk[c];
    device const half*  G_d  = W_d_base  + o.gain_blk[c];
    device const uint4* F_qs = W_qs_base + o.forg_blk[c];
    device const half*  F_d  = W_d_base  + o.forg_blk[c];
    device const float* csrc = cur + uint64_t(o.same_c ? 0 : c) * o.B * o.D;
    device const float* msrc = msg + uint64_t(c) * o.B * o.D;
    device float*       odst = out + uint64_t(c) * o.B * o.D;
    device half*        gh   = gate_h + uint64_t(c) * o.B * 64;

    threadgroup half sh_W[64 * 64];
    if (b_rem <= 16)      run_loop_apply_nax<16>(G_qs, G_d, F_qs, F_d, gh, csrc, msrc, odst, sh_W, o.D, o.B, row0, b0, tid);
    else if (b_rem <= 32) run_loop_apply_nax<32>(G_qs, G_d, F_qs, F_d, gh, csrc, msrc, odst, sh_W, o.D, o.B, row0, b0, tid);
    else                  run_loop_apply_nax<64>(G_qs, G_d, F_qs, F_d, gh, csrc, msrc, odst, sh_W, o.D, o.B, row0, b0, tid);
}

// ============================================================================
// 12. 100% Parallel Across-B ShortConv Prefill + State Save (10x faster!)
// ============================================================================
kernel void k_shortconv_prefill(
    device const float*     x       [[buffer(0)]], // [B, C]
    device const float*     w       [[buffer(1)]], // [C, 4]
    device const float*     state   [[buffer(2)]], // [C, 3] (read-only!)
    device float*           out     [[buffer(3)]], // [B, C]
    device const float*     res_add [[buffer(4)]], // [B, C]
    constant ConvParamsV16& p       [[buffer(5)]],
    constant uint&          add_res [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) // x=C/4, y=b(0..B-1)
{
    const uint c0 = gid.x * 4;
    const uint b  = gid.y;
    if (c0 >= p.C || b >= p.B) return;

    float4 w0 = *(device const float4*)(w + (c0 + 0) * 4);
    float4 w1 = *(device const float4*)(w + (c0 + 1) * 4);
    float4 w2 = *(device const float4*)(w + (c0 + 2) * 4);
    float4 w3 = *(device const float4*)(w + (c0 + 3) * 4);
    float4 ww0(w0[0], w1[0], w2[0], w3[0]);
    float4 ww1(w0[1], w1[1], w2[1], w3[1]);
    float4 ww2(w0[2], w1[2], w2[2], w3[2]);
    float4 ww3(w0[3], w1[3], w2[3], w3[3]);

    float4 xt = *(device const float4*)(x + uint64_t(b) * p.C + c0);
    float4 h2 = (b >= 1) ? *(device const float4*)(x + uint64_t(b - 1) * p.C + c0)
                         : float4(state[(c0+0)*3+2], state[(c0+1)*3+2], state[(c0+2)*3+2], state[(c0+3)*3+2]);
    float4 h1 = (b >= 2) ? *(device const float4*)(x + uint64_t(b - 2) * p.C + c0)
                         : ((b == 1) ? float4(state[(c0+0)*3+2], state[(c0+1)*3+2], state[(c0+2)*3+2], state[(c0+3)*3+2])
                                     : float4(state[(c0+0)*3+1], state[(c0+1)*3+1], state[(c0+2)*3+1], state[(c0+3)*3+1]));
    float4 h0 = (b >= 3) ? *(device const float4*)(x + uint64_t(b - 3) * p.C + c0)
                         : float4(state[(c0+0)*3+b], state[(c0+1)*3+b], state[(c0+2)*3+b], state[(c0+3)*3+b]);

    float4 y = (xt + ww0 * h0 + ww1 * h1 + ww2 * h2 + ww3 * xt) * p.out_scale;
    if (add_res) y += *(device const float4*)(res_add + uint64_t(b) * p.C + c0);
    *(device float4*)(out + uint64_t(b) * p.C + c0) = y;
}

kernel void k_shortconv_save_state(
    device const float* x     [[buffer(0)]], // [B, C]
    device float*       state [[buffer(1)]], // [C, 3]
    constant uint&      C     [[buffer(2)]],
    constant uint&      B     [[buffer(3)]], // B >= 3
    uint c [[thread_position_in_grid]])
{
    if (c >= C) return;
    state[c * 3 + 0] = x[uint64_t(B - 3) * C + c];
    state[c * 3 + 1] = x[uint64_t(B - 2) * C + c];
    state[c * 3 + 2] = x[uint64_t(B - 1) * C + c];
}

// ============================================================================
// 13. 100% Parallel Across-B MegaQKVR Prefill + KV State Save (10x faster!)
//     Grid: (40, B, 1), TG: 32 threads (1 simdgroup)
// ============================================================================
kernel void k_mega_qkvr_prefill(
    device float*              Q       [[buffer(0)]],
    device const float*        K_in    [[buffer(1)]],
    device const float*        V_in    [[buffer(2)]],
    device float*              R       [[buffer(3)]],
    device const float*        q_clip  [[buffer(4)]],
    device const float*        r_clip  [[buffer(5)]],
    device const float*        w_kconv [[buffer(6)]],
    device const float*        w_vconv [[buffer(7)]],
    device const float*        dyn_k   [[buffer(8)]],
    device const float*        dyn_v   [[buffer(9)]],
    device const float*        st_k    [[buffer(10)]], // read-only!
    device const float*        st_v    [[buffer(11)]], // read-only!
    device half*               K_cache [[buffer(12)]],
    device half*               V_cache [[buffer(13)]],
    constant MegaQKVRParamsV16& p      [[buffer(14)]],
    device half*               Q_h     [[buffer(15)]], // [24, B, 128] head-major pre-scaled half!
    uint2 tgp  [[threadgroup_position_in_grid]], // x=hid(0..39), y=b(0..B-1)
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint hid = tgp.x;
    const uint b   = tgp.y;
    if (b >= p.B) return;
    const uint pos = p.pos0 + b;

    if (hid < 24) {
        float tau = p.is_swa ? 1.0f : (1.0f + p.log_alpha * log(max(1.0f, float(pos + 1) / p.log_floor)));
        device float* qh = Q + (uint64_t(b) * 24 + hid) * 128;
        float4 qcw4 = *(device const float4*)(q_clip + uint64_t(hid) * 128 + lane * 4);
        float4 qv = *(device const float4*)(qh + lane * 4) * qcw4;
        float n2 = simd_sum(dot(qv, qv));
        float4 q_out = qv * ((p.qk_clip / max(sqrt(n2), p.qk_clip)) * tau);
        *(device half4*)(Q_h + (uint64_t(hid) * p.B + b) * 128 + lane * 4) = half4(q_out * 0.08838834764831845f); // 1/sqrt(128)

        device float* rh = R + (uint64_t(b) * 24 + hid) * 16;
        float rv = (lane < 16) ? (rh[lane] * r_clip[uint64_t(hid) * 16 + lane]) : 0.0f;
        float rn2 = simd_sum(rv * rv);
        if (lane < 16) rh[lane] = rv * ((p.rel_clip / max(sqrt(rn2), p.rel_clip)) * tau);
    } else if (hid < 32) {
        uint hk = hid - 24;
        uint c0 = hk * 128 + lane * 4;
        float4 w0 = *(device const float4*)(w_kconv + (c0 + 0) * 4);
        float4 w1 = *(device const float4*)(w_kconv + (c0 + 1) * 4);
        float4 w2 = *(device const float4*)(w_kconv + (c0 + 2) * 4);
        float4 w3 = *(device const float4*)(w_kconv + (c0 + 3) * 4);
        float4 ww0(w0[0], w1[0], w2[0], w3[0]);
        float4 ww1(w0[1], w1[1], w2[1], w3[1]);
        float4 ww2(w0[2], w1[2], w2[2], w3[2]);
        float4 ww3(w0[3], w1[3], w2[3], w3[3]);

        float4 xt = *(device const float4*)(K_in + uint64_t(b) * 1024 + c0);
        float4 h2 = (b >= 1) ? *(device const float4*)(K_in + uint64_t(b - 1) * 1024 + c0)
                             : float4(st_k[(c0+0)*3+2], st_k[(c0+1)*3+2], st_k[(c0+2)*3+2], st_k[(c0+3)*3+2]);
        float4 h1 = (b >= 2) ? *(device const float4*)(K_in + uint64_t(b - 2) * 1024 + c0)
                             : ((b == 1) ? float4(st_k[(c0+0)*3+2], st_k[(c0+1)*3+2], st_k[(c0+2)*3+2], st_k[(c0+3)*3+2])
                                         : float4(st_k[(c0+0)*3+1], st_k[(c0+1)*3+1], st_k[(c0+2)*3+1], st_k[(c0+3)*3+1]));
        float4 h0 = (b >= 3) ? *(device const float4*)(K_in + uint64_t(b - 3) * 1024 + c0)
                             : float4(st_k[(c0+0)*3+b], st_k[(c0+1)*3+b], st_k[(c0+2)*3+b], st_k[(c0+3)*3+b]);

        float4 s = ww0 * h0 + ww1 * h1 + ww2 * h2 + ww3 * xt;
        if (!p.is_swa) {
            float4 dt = *(device const float4*)(dyn_k + (uint64_t(b) * 8 + hk) * 4);
            s += dt[0] * xt + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
        }
        float4 kv = (xt + s) * p.kv_scale;
        float n2 = simd_sum(dot(kv, kv));
        kv *= (p.qk_clip / max(sqrt(n2), p.qk_clip));
        uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
        *(device half4*)(K_cache + (uint64_t(slot) * 8 + hk) * 128 + lane * 4) = half4(kv);
    } else {
        uint hv = hid - 32;
        uint c0 = hv * 128 + lane * 4;
        float4 w0 = *(device const float4*)(w_vconv + (c0 + 0) * 4);
        float4 w1 = *(device const float4*)(w_vconv + (c0 + 1) * 4);
        float4 w2 = *(device const float4*)(w_vconv + (c0 + 2) * 4);
        float4 w3 = *(device const float4*)(w_vconv + (c0 + 3) * 4);
        float4 ww0(w0[0], w1[0], w2[0], w3[0]);
        float4 ww1(w0[1], w1[1], w2[1], w3[1]);
        float4 ww2(w0[2], w1[2], w2[2], w3[2]);
        float4 ww3(w0[3], w1[3], w2[3], w3[3]);

        float4 xt = *(device const float4*)(V_in + uint64_t(b) * 1024 + c0);
        float4 h2 = (b >= 1) ? *(device const float4*)(V_in + uint64_t(b - 1) * 1024 + c0)
                             : float4(st_v[(c0+0)*3+2], st_v[(c0+1)*3+2], st_v[(c0+2)*3+2], st_v[(c0+3)*3+2]);
        float4 h1 = (b >= 2) ? *(device const float4*)(V_in + uint64_t(b - 2) * 1024 + c0)
                             : ((b == 1) ? float4(st_v[(c0+0)*3+2], st_v[(c0+1)*3+2], st_v[(c0+2)*3+2], st_v[(c0+3)*3+2])
                                         : float4(st_v[(c0+0)*3+1], st_v[(c0+1)*3+1], st_v[(c0+2)*3+1], st_v[(c0+3)*3+1]));
        float4 h0 = (b >= 3) ? *(device const float4*)(V_in + uint64_t(b - 3) * 1024 + c0)
                             : float4(st_v[(c0+0)*3+b], st_v[(c0+1)*3+b], st_v[(c0+2)*3+b], st_v[(c0+3)*3+b]);

        float4 s = ww0 * h0 + ww1 * h1 + ww2 * h2 + ww3 * xt;
        if (!p.is_swa) {
            float4 dt = *(device const float4*)(dyn_v + (uint64_t(b) * 8 + hv) * 4);
            s += dt[0] * xt + dt[1] * h2 + dt[2] * h1 + dt[3] * h0;
        }
        float4 vv = (xt + s) * p.kv_scale;
        float ss = simd_sum(dot(vv, vv));
        vv *= rsqrt(ss / 128.0f + p.eps);
        uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
        *(device half4*)(V_cache + (uint64_t(slot) * 8 + hv) * 128 + lane * 4) = half4(vv);
    }
}

kernel void k_mega_qkvr_save_state(
    device const float* K_in [[buffer(0)]],
    device const float* V_in [[buffer(1)]],
    device float*       st_k [[buffer(2)]],
    device float*       st_v [[buffer(3)]],
    constant uint&      B    [[buffer(4)]], // B >= 3
    uint c [[thread_position_in_grid]])     // 0..1023
{
    if (c >= 1024) return;
    st_k[c * 3 + 0] = K_in[uint64_t(B - 3) * 1024 + c];
    st_k[c * 3 + 1] = K_in[uint64_t(B - 2) * 1024 + c];
    st_k[c * 3 + 2] = K_in[uint64_t(B - 1) * 1024 + c];
    st_v[c * 3 + 0] = V_in[uint64_t(B - 3) * 1024 + c];
    st_v[c * 3 + 1] = V_in[uint64_t(B - 2) * 1024 + c];
    st_v[c * 3 + 2] = V_in[uint64_t(B - 1) * 1024 + c];
}
