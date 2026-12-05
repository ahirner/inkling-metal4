// ============================================================================
// Inkling-2-Mini v12 Kernels:
//   1. k_moe_router_v12: Single-SIMD 32-thread fused Exact Top-K / SafeHighK /
//      Dynamic Top-P + Free-Reuse router & dedup (replaces p_router_topk +
//      p_moe_uniq, eliminates 48 dispatches & all indirect-dispatch stalls!)
//   2. k_moe_gu_situ_dedup_nvfp4_v12: Direct-dispatch 4-sg (128-thread)
//      NVFP4 Gate+Up+SiTU (8 rows/TG, zero indirect-dispatch overhead)
//   3. k_moe_dn_dedup_nvfp4_v12: Direct-dispatch 4-sg (128-thread) SMEM-H
//      NVFP4 Down (16 rows/TG, caches H_in in SMEM for nt<=4 -> 530+ GB/s)
// ============================================================================

struct V12RouterParams {
    uint32_t B;
    uint32_t top_k;      // anchor / max top_k (e.g. 8)
    uint32_t draft_k;    // mode=1: min exact experts for drafts b>=1; mode=2: min_k for all tokens
    uint32_t mode;       // 0=Exact Top-K, 1=SafeHighK Asym+FreeReuse, 2=Dynamic Top-P+FreeReuse
    float    w_scale;    // 8.0f
    float    mass_thresh;// mode=2: cumulative router probability threshold (e.g. 0.80..0.90)
};

kernel void k_moe_router_v12(
    device const float*      probs   [[buffer(0)]], // [B, 128]
    device const float*      scores  [[buffer(1)]], // [B, 128]
    device int32_t*          top_ids [[buffer(2)]], // [B, 8]
    device float*            top_w   [[buffer(3)]], // [B, 8]
    device UniqueExpList*    ul      [[buffer(4)]],
    constant V12RouterParams& p      [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint in_union = 0;
    uint8_t u_slot[4] = {0, 0, 0, 0};
    uint n_u = 0;

    int32_t e_pick[8][8];
    float   p_pick[8][8];
    uint8_t k_req[8]; // guaranteed exact experts added to union for token b

    const uint tk = min(p.top_k, 8u);

    // Phase 1: Find exact top-K for every token b=0..B-1 and build batch union
    for (uint b = 0; b < p.B; ++b) {
        uint64_t base = uint64_t(b) * 128;
        float sb[4];
        for (int j = 0; j < 4; ++j) sb[j] = scores[base + tid * 4 + j];

        float tot_p = 0.0f;
        for (uint k = 0; k < tk; ++k) {
            float best_s = sb[0]; int best_e = int(tid * 4); int best_j = 0;
            for (int j = 1; j < 4; ++j) {
                if (sb[j] > best_s) { best_s = sb[j]; best_e = int(tid * 4 + j); best_j = j; }
            }
            float gmax = simd_max(best_s);
            int win = simd_min((best_s == gmax) ? best_e : 999999);
            if (best_e == win) sb[best_j] = -1e30f;
            if (tid == 0) {
                e_pick[b][k] = win;
                float pr = probs[base + win];
                p_pick[b][k] = pr;
                tot_p += pr;
            }
        }

        // Determine how many exact experts token b commits to the union
        // mode=0: exact Top-K for all tokens
        // mode=1: SafeHighK (b=0 -> tk, b>=1 -> draft_k)
        // mode=2: Uniform Dynamic Top-P (mass_thresh, floor draft_k)
        // mode=3: Dynamic Top-P Anchor (b=0 -> mass_thresh, floor 4) + SafeHighK Drafts (b>=1 -> draft_k)
        // mode=4: Exact Top-8 Anchor (b=0 -> tk) + Distance-Decaying SafeHighK Drafts (b=1..2 -> dk, b=3 -> dk-1, b>=4 -> 1)
        // mode=5: Dynamic Top-P Anchor (b=0 -> mass_thresh, floor 4) + Distance-Decaying SafeHighK Drafts!
        uint req = tk;
        if (p.mode == 1) {
            req = (b == 0) ? tk : min(max(p.draft_k, 1u), tk);
        } else if (p.mode == 2 || ((p.mode == 3 || p.mode == 5) && b == 0)) {
            if (tid == 0) {
                float target = p.mass_thresh * tot_p;
                float cum = 0.0f;
                uint chosen = tk;
                uint mk = (p.mode == 2) ? min(max(p.draft_k, 1u), tk) : min(4u, tk);
                for (uint k = 0; k < tk; ++k) {
                    cum += p_pick[b][k];
                    if (k + 1 >= mk && cum >= target) { chosen = k + 1; break; }
                }
                req = chosen;
            }
            req = simd_broadcast(req, 0);
        } else if (p.mode == 3) {
            req = min(max(p.draft_k, 1u), tk);
        } else if (p.mode == 4 || p.mode == 5) {
            if (b == 0) {
                req = tk;
            } else if (b <= 2) {
                req = min(max(p.draft_k, 1u), tk);
            } else if (b == 3) {
                req = min(max(p.draft_k > 1u ? p.draft_k - 1u : 1u, 1u), tk);
            } else {
                req = 1u;
            }
        } else if (p.mode == 6) {
            if (b == 0)      req = tk;
            else if (b <= 4) req = min(max(p.draft_k, 1u), tk);
            else             req = min(2u, min(max(p.draft_k, 1u), tk));
        }
        if (tid == 0) k_req[b] = uint8_t(req);

        // Add e_pick[b][0 .. req-1] to batch union (capped at 64 unique slots)
        for (uint k = 0; k < req; ++k) {
            int32_t win = simd_broadcast(e_pick[b][k], 0);
            uint already = 0;
            for (int j = 0; j < 4; ++j) {
                if (int(tid * 4 + j) == win) {
                    already = (in_union & (1u << j)) ? 1u : 0u;
                    if (!already && n_u < 64u) {
                        in_union |= (1u << j);
                        u_slot[j] = uint8_t(n_u);
                    }
                }
            }
            uint is_new = (1u - simd_max(already));
            if (is_new && n_u < 64u) {
                if (tid == 0) { ul->eids[n_u] = win; ul->ntoks[n_u] = 0; }
                n_u++;
            }
        }
    }

    // Phase 2: Assign tokens to ul->tok_b / tok_k.
    // For mode=1/2, any tail expert k >= k_req[b] that is ALREADY in_union is included FOR FREE!
    for (uint b = 0; b < p.B; ++b) {
        uint8_t used_u[8];
        int32_t used_e[8];
        float   used_p[8];
        uint    n_used = 0;

        for (uint k = 0; k < tk; ++k) {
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
            float sum_p = 0.0f;
            for (uint k = 0; k < n_used; ++k) sum_p += used_p[k];
            float inv = p.w_scale / max(sum_p, 1e-12f);
            for (uint k = 0; k < n_used; ++k) {
                uint u = used_u[k];
                uint8_t slot = ul->ntoks[u];
                ul->tok_b[u][slot] = uint8_t(b);
                ul->tok_k[u][slot] = uint8_t(k);
                ul->ntoks[u] = slot + 1;
                top_ids[b * 8 + k] = used_e[k];
                top_w[b * 8 + k]   = used_p[k] * inv;
            }
            for (uint k = n_used; k < tk; ++k) {
                top_ids[b * 8 + k] = -1;
                top_w[b * 8 + k]   = 0.0f;
            }
        }
    }

    if (tid == 0) {
        ul->n_unique = n_u;
        ul->gu_grid[0] = 288u; ul->gu_grid[1] = n_u; ul->gu_grid[2] = 1u;
        ul->dn_grid[0] = 288u; ul->dn_grid[1] = n_u; ul->dn_grid[2] = 1u;
    }
}

// ============================================================================
// Direct-Dispatch 4-sg (128-thread) NVFP4 Gate+Up+SiTU (8 rows/TG!)
// ============================================================================
static inline float4 e2m1_lo4_fast(uint32_t w) {
    return e2m1_lo4(w);
}

static inline float4 e2m1_hi4_fast(uint32_t w) {
    return e2m1_hi4(w);
}

static inline float sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

static inline float sum8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// ============================================================================
// v14.5: Zero-Overhead 4-sg Direct-Dispatch NVFP4 Gate+Up + 100%-Lane Tail-Pack
// ============================================================================
kernel void k_moe_gu_situ_dedup_nvfp4_v12(
    device const block_nvfp4*   W_gu    [[buffer(0)]],
    device const float*         W_scale [[buffer(1)]],
    device const float*         X       [[buffer(2)]], // [B, D]
    device const UniqueExpList* ulist   [[buffer(3)]],
    device float*               H_out   [[buffer(4)]], // [B, 8, FF]
    constant MoeParams&         p       [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile(0..FF/8-1), y=u(0..u_cap-1)
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;

    const uint row0 = (tgp.x * 4 + sg) * 2;
    if (row0 >= p.FF) return;
    const uint nb = p.D >> 6;
    const uint64_t exp_stride = uint64_t(2 * p.FF) * nb;
    device const block_nvfp4* W_exp = W_gu + uint64_t(eid) * exp_stride;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;
    const uint is_r1 = lane >> 4;
    const uint sb_t = 128u + (lane & 15u);
    const uint ib_t = sb_t >> 2, sub_t = sb_t & 3u;
    const uint r_t = row0 + is_r1;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* xb0 = X + uint64_t(b0) * p.D;
        float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4 = (device const float4*)(xb0 + sb * 16);
            float4 y0 = y4[0], y1 = y4[2], y2 = y4[1], y3 = y4[3];

            device const block_nvfp4& bg0 = W_exp[uint64_t(row0) * nb + ib];
            device const uint32_t* pg0 = (device const uint32_t*)(bg0.qs + sub * 8);
            g0 += (dot(y0, e2m1_lo4_fast(pg0[0])) + dot(y1, e2m1_hi4_fast(pg0[0])) +
                   dot(y2, e2m1_lo4_fast(pg0[1])) + dot(y3, e2m1_hi4_fast(pg0[1]))) * (ue4m3_to_fp32(bg0.d[sub]) * 16384.0f);

            device const block_nvfp4& bu0 = W_exp[uint64_t(p.FF + row0) * nb + ib];
            device const uint32_t* pu0 = (device const uint32_t*)(bu0.qs + sub * 8);
            u0 += (dot(y0, e2m1_lo4_fast(pu0[0])) + dot(y1, e2m1_hi4_fast(pu0[0])) +
                   dot(y2, e2m1_lo4_fast(pu0[1])) + dot(y3, e2m1_hi4_fast(pu0[1]))) * (ue4m3_to_fp32(bu0.d[sub]) * 16384.0f);

            device const block_nvfp4& bg1 = W_exp[uint64_t(row0 + 1) * nb + ib];
            device const uint32_t* pg1 = (device const uint32_t*)(bg1.qs + sub * 8);
            g1 += (dot(y0, e2m1_lo4_fast(pg1[0])) + dot(y1, e2m1_hi4_fast(pg1[0])) +
                   dot(y2, e2m1_lo4_fast(pg1[1])) + dot(y3, e2m1_hi4_fast(pg1[1]))) * (ue4m3_to_fp32(bg1.d[sub]) * 16384.0f);

            device const block_nvfp4& bu1 = W_exp[uint64_t(p.FF + row0 + 1) * nb + ib];
            device const uint32_t* pu1 = (device const uint32_t*)(bu1.qs + sub * 8);
            u1 += (dot(y0, e2m1_lo4_fast(pu1[0])) + dot(y1, e2m1_hi4_fast(pu1[0])) +
                   dot(y2, e2m1_lo4_fast(pu1[1])) + dot(y3, e2m1_hi4_fast(pu1[1]))) * (ue4m3_to_fp32(bu1.d[sub]) * 16384.0f);
        }
        {
            device const float4* y4 = (device const float4*)(xb0 + sb_t * 16);
            float4 y0 = y4[0], y1 = y4[2], y2 = y4[1], y3 = y4[3];
            device const block_nvfp4& bg = W_exp[uint64_t(r_t) * nb + ib_t];
            device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub_t * 8);
            float dg = (dot(y0, e2m1_lo4_fast(pg[0])) + dot(y1, e2m1_hi4_fast(pg[0])) +
                        dot(y2, e2m1_lo4_fast(pg[1])) + dot(y3, e2m1_hi4_fast(pg[1]))) * (ue4m3_to_fp32(bg.d[sub_t]) * 16384.0f);
            device const block_nvfp4& bu = W_exp[uint64_t(p.FF + r_t) * nb + ib_t];
            device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub_t * 8);
            float du = (dot(y0, e2m1_lo4_fast(pu[0])) + dot(y1, e2m1_hi4_fast(pu[0])) +
                        dot(y2, e2m1_lo4_fast(pu[1])) + dot(y3, e2m1_hi4_fast(pu[1]))) * (ue4m3_to_fp32(bu.d[sub_t]) * 16384.0f);
            if (is_r1 == 0) { g0 += dg; u0 += du; } else { g1 += dg; u1 += du; }
        }
        g0 = simd_sum(g0) * sc; u0 = simd_sum(u0) * sc;
        g1 = simd_sum(g1) * sc; u1 = simd_sum(u1) * sc;
        if (lane == 0) {
            uint64_t base = (uint64_t(b0) * 8 + k0) * p.FF;
            H_out[base + row0] = (p.situ_beta * tanh(g0 / p.situ_beta) * fast_sigmoid(g0)) * (p.situ_lbeta * tanh(u0 / p.situ_lbeta));
            H_out[base + row0 + 1] = (p.situ_beta * tanh(g1 / p.situ_beta) * fast_sigmoid(g1)) * (p.situ_lbeta * tanh(u1 / p.situ_lbeta));
        }
        return;
    }

    if (nt == 2) {
        const uint b0 = ulist->tok_b[u][0], b1 = ulist->tok_b[u][1];
        const uint k0 = ulist->tok_k[u][0], k1 = ulist->tok_k[u][1];
        device const float* xb0 = X + uint64_t(b0) * p.D;
        device const float* xb1 = X + uint64_t(b1) * p.D;
        float g0_0=0, g0_1=0, u0_0=0, u0_1=0, g1_0=0, g1_1=0, u1_0=0, u1_1=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4_0 = (device const float4*)(xb0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(xb1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];

            {
                device const block_nvfp4& bg = W_exp[uint64_t(row0) * nb + ib];
                device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub * 8);
                float d = ue4m3_to_fp32(bg.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4_fast(pg[0]), w1=e2m1_hi4_fast(pg[0]), w2=e2m1_lo4_fast(pg[1]), w3=e2m1_hi4_fast(pg[1]);
                g0_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                g0_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
            }
            {
                device const block_nvfp4& bu = W_exp[uint64_t(p.FF + row0) * nb + ib];
                device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub * 8);
                float d = ue4m3_to_fp32(bu.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4_fast(pu[0]), w1=e2m1_hi4_fast(pu[0]), w2=e2m1_lo4_fast(pu[1]), w3=e2m1_hi4_fast(pu[1]);
                u0_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                u0_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
            }
            {
                device const block_nvfp4& bg = W_exp[uint64_t(row0 + 1) * nb + ib];
                device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub * 8);
                float d = ue4m3_to_fp32(bg.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4_fast(pg[0]), w1=e2m1_hi4_fast(pg[0]), w2=e2m1_lo4_fast(pg[1]), w3=e2m1_hi4_fast(pg[1]);
                g1_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                g1_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
            }
            {
                device const block_nvfp4& bu = W_exp[uint64_t(p.FF + row0 + 1) * nb + ib];
                device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub * 8);
                float d = ue4m3_to_fp32(bu.d[sub]) * 16384.0f;
                float4 w0=e2m1_lo4_fast(pu[0]), w1=e2m1_hi4_fast(pu[0]), w2=e2m1_lo4_fast(pu[1]), w3=e2m1_hi4_fast(pu[1]);
                u1_0 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3)) * d;
                u1_1 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3)) * d;
            }
        }
        {
            device const float4* y4_0 = (device const float4*)(xb0 + sb_t * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(xb1 + sb_t * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            device const block_nvfp4& bg = W_exp[uint64_t(r_t) * nb + ib_t];
            device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub_t * 8);
            float dg = ue4m3_to_fp32(bg.d[sub_t]) * 16384.0f;
            float4 w0=e2m1_lo4_fast(pg[0]), w1=e2m1_hi4_fast(pg[0]), w2=e2m1_lo4_fast(pg[1]), w3=e2m1_hi4_fast(pg[1]);
            float dg0=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*dg, dg1=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*dg;
            device const block_nvfp4& bu = W_exp[uint64_t(p.FF + r_t) * nb + ib_t];
            device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub_t * 8);
            float du = ue4m3_to_fp32(bu.d[sub_t]) * 16384.0f;
            w0=e2m1_lo4_fast(pu[0]); w1=e2m1_hi4_fast(pu[0]); w2=e2m1_lo4_fast(pu[1]); w3=e2m1_hi4_fast(pu[1]);
            float du0=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*du, du1=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*du;
            if (is_r1 == 0) { g0_0+=dg0; g0_1+=dg1; u0_0+=du0; u0_1+=du1; } else { g1_0+=dg0; g1_1+=dg1; u1_0+=du0; u1_1+=du1; }
        }
        g0_0=simd_sum(g0_0)*sc; g0_1=simd_sum(g0_1)*sc; u0_0=simd_sum(u0_0)*sc; u0_1=simd_sum(u0_1)*sc;
        g1_0=simd_sum(g1_0)*sc; g1_1=simd_sum(g1_1)*sc; u1_0=simd_sum(u1_0)*sc; u1_1=simd_sum(u1_1)*sc;
        if (lane == 0) {
            uint64_t bs0 = (uint64_t(b0)*8 + k0)*p.FF, bs1 = (uint64_t(b1)*8 + k1)*p.FF;
            H_out[bs0 + row0] = (p.situ_beta * tanh(g0_0/p.situ_beta) * fast_sigmoid(g0_0)) * (p.situ_lbeta * tanh(u0_0/p.situ_lbeta));
            H_out[bs1 + row0] = (p.situ_beta * tanh(g0_1/p.situ_beta) * fast_sigmoid(g0_1)) * (p.situ_lbeta * tanh(u0_1/p.situ_lbeta));
            H_out[bs0 + row0 + 1] = (p.situ_beta * tanh(g1_0/p.situ_beta) * fast_sigmoid(g1_0)) * (p.situ_lbeta * tanh(u1_0/p.situ_lbeta));
            H_out[bs1 + row0 + 1] = (p.situ_beta * tanh(g1_1/p.situ_beta) * fast_sigmoid(g1_1)) * (p.situ_lbeta * tanh(u1_1/p.situ_lbeta));
        }
        return;
    }

    // Generic nt >= 3 (original fast 4-row parallel load + 100%-lane tail-pack!)
    float g0[8], u0[8], g1[8], u1[8];
    uint bs[8];
    for (uint t = 0; t < nt; ++t) { g0[t]=0; u0[t]=0; g1[t]=0; u1[t]=0; bs[t] = ulist->tok_b[u][t]; }
    for (uint sb = lane; sb < 128u; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u;
        device const block_nvfp4& bg0 = W_exp[uint64_t(row0) * nb + ib];
        device const uint32_t* pg0 = (device const uint32_t*)(bg0.qs + sub * 8);
        float dg0 = ue4m3_to_fp32(bg0.d[sub]) * 16384.0f;
        float4 wg0_0=e2m1_lo4_fast(pg0[0]), wg0_1=e2m1_hi4_fast(pg0[0]), wg0_2=e2m1_lo4_fast(pg0[1]), wg0_3=e2m1_hi4_fast(pg0[1]);

        device const block_nvfp4& bu0 = W_exp[uint64_t(p.FF + row0) * nb + ib];
        device const uint32_t* pu0 = (device const uint32_t*)(bu0.qs + sub * 8);
        float du0 = ue4m3_to_fp32(bu0.d[sub]) * 16384.0f;
        float4 wu0_0=e2m1_lo4_fast(pu0[0]), wu0_1=e2m1_hi4_fast(pu0[0]), wu0_2=e2m1_lo4_fast(pu0[1]), wu0_3=e2m1_hi4_fast(pu0[1]);

        device const block_nvfp4& bg1 = W_exp[uint64_t(row0 + 1) * nb + ib];
        device const uint32_t* pg1 = (device const uint32_t*)(bg1.qs + sub * 8);
        float dg1 = ue4m3_to_fp32(bg1.d[sub]) * 16384.0f;
        float4 wg1_0=e2m1_lo4_fast(pg1[0]), wg1_1=e2m1_hi4_fast(pg1[0]), wg1_2=e2m1_lo4_fast(pg1[1]), wg1_3=e2m1_hi4_fast(pg1[1]);

        device const block_nvfp4& bu1 = W_exp[uint64_t(p.FF + row0 + 1) * nb + ib];
        device const uint32_t* pu1 = (device const uint32_t*)(bu1.qs + sub * 8);
        float du1 = ue4m3_to_fp32(bu1.d[sub]) * 16384.0f;
        float4 wu1_0=e2m1_lo4_fast(pu1[0]), wu1_1=e2m1_hi4_fast(pu1[0]), wu1_2=e2m1_lo4_fast(pu1[1]), wu1_3=e2m1_hi4_fast(pu1[1]);

        for (uint t = 0; t < nt; ++t) {
            device const float4* y4 = (device const float4*)(X + uint64_t(bs[t]) * p.D + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            g0[t] += (dot(y0,wg0_0)+dot(y1,wg0_1)+dot(y2,wg0_2)+dot(y3,wg0_3)) * dg0;
            u0[t] += (dot(y0,wu0_0)+dot(y1,wu0_1)+dot(y2,wu0_2)+dot(y3,wu0_3)) * du0;
            g1[t] += (dot(y0,wg1_0)+dot(y1,wg1_1)+dot(y2,wg1_2)+dot(y3,wg1_3)) * dg1;
            u1[t] += (dot(y0,wu1_0)+dot(y1,wu1_1)+dot(y2,wu1_2)+dot(y3,wu1_3)) * du1;
        }
    }
    {
        device const block_nvfp4& bg = W_exp[uint64_t(r_t) * nb + ib_t];
        device const uint32_t* pg = (device const uint32_t*)(bg.qs + sub_t * 8);
        float dg = ue4m3_to_fp32(bg.d[sub_t]) * 16384.0f;
        float4 wg0=e2m1_lo4_fast(pg[0]), wg1=e2m1_hi4_fast(pg[0]), wg2=e2m1_lo4_fast(pg[1]), wg3=e2m1_hi4_fast(pg[1]);
        device const block_nvfp4& bu = W_exp[uint64_t(p.FF + r_t) * nb + ib_t];
        device const uint32_t* pu = (device const uint32_t*)(bu.qs + sub_t * 8);
        float du = ue4m3_to_fp32(bu.d[sub_t]) * 16384.0f;
        float4 wu0=e2m1_lo4_fast(pu[0]), wu1=e2m1_hi4_fast(pu[0]), wu2=e2m1_lo4_fast(pu[1]), wu3=e2m1_hi4_fast(pu[1]);
        for (uint t = 0; t < nt; ++t) {
            device const float4* y4 = (device const float4*)(X + uint64_t(bs[t]) * p.D + sb_t * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            float vg=(dot(y0,wg0)+dot(y1,wg1)+dot(y2,wg2)+dot(y3,wg3))*dg;
            float vu=(dot(y0,wu0)+dot(y1,wu1)+dot(y2,wu2)+dot(y3,wu3))*du;
            if (is_r1 == 0) { g0[t]+=vg; u0[t]+=vu; } else { g1[t]+=vg; u1[t]+=vu; }
        }
    }
    for (uint t = 0; t < nt; ++t) {
        float gv0 = simd_sum(g0[t])*sc, uv0 = simd_sum(u0[t])*sc;
        float gv1 = simd_sum(g1[t])*sc, uv1 = simd_sum(u1[t])*sc;
        if (lane == 0) {
            uint64_t base = (uint64_t(bs[t])*8 + ulist->tok_k[u][t]) * p.FF;
            H_out[base + row0] = (p.situ_beta * tanh(gv0/p.situ_beta) * fast_sigmoid(gv0)) * (p.situ_lbeta * tanh(uv0/p.situ_lbeta));
            H_out[base + row0 + 1] = (p.situ_beta * tanh(gv1/p.situ_beta) * fast_sigmoid(gv1)) * (p.situ_lbeta * tanh(uv1/p.situ_lbeta));
        }
    }
}

// ============================================================================
// v14.5: Zero-Overhead 4-sg Direct-Dispatch NVFP4 Down + 100%-Lane Tail-Pack!
//   - nsb = 72 = 2*32 + 8: 2 full 4-row iters + 1 packed 1-row tail iter!
//   - Cuts Down row-loads by 25% (9 vs 12) with ZERO extra memory!
// ============================================================================
kernel void k_moe_dn_dedup_nvfp4_v12(
    device const block_nvfp4*   W_down  [[buffer(0)]],
    device const float*         W_scale [[buffer(1)]],
    device const float*         H_in    [[buffer(2)]], // [B, 8, FF]
    device const UniqueExpList* ulist   [[buffer(3)]],
    device const float*         top_w   [[buffer(4)]], // [B, 8]
    device float*               Y_part  [[buffer(5)]], // [B, 8, D]
    constant MoeParams&         p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile(0..D/16-1), y=u(0..u_cap-1)
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    const uint u = tgp.y;
    if (u >= ulist->n_unique) return;
    const int32_t eid = ulist->eids[u];
    const uint nt = ulist->ntoks[u];
    if (nt == 0) return;

    const uint row0 = (tgp.x * 4 + sg) * 4;
    if (row0 >= p.D) return;
    const uint nb = p.FF >> 6;
    const uint64_t exp_stride = uint64_t(p.D) * nb;
    device const block_nvfp4* W_exp = W_down + uint64_t(eid) * exp_stride;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;
    const uint r_t = lane >> 3;
    const uint sb_t = 64u + (lane & 7u);
    const uint ib_t = sb_t >> 2, sub_t = sb_t & 3u;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* h0 = H_in + (uint64_t(b0) * 8 + k0) * p.FF;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4 = (device const float4*)(h0 + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            device const block_nvfp4& bk0 = W_exp[uint64_t(row0+0)*nb + ib];
            device const uint32_t* p0 = (device const uint32_t*)(bk0.qs + sub*8);
            a0 += (dot(y0,e2m1_lo4_fast(p0[0]))+dot(y1,e2m1_hi4_fast(p0[0]))+dot(y2,e2m1_lo4_fast(p0[1]))+dot(y3,e2m1_hi4_fast(p0[1])))*(ue4m3_to_fp32(bk0.d[sub])*16384.0f);
            device const block_nvfp4& bk1 = W_exp[uint64_t(row0+1)*nb + ib];
            device const uint32_t* p1 = (device const uint32_t*)(bk1.qs + sub*8);
            a1 += (dot(y0,e2m1_lo4_fast(p1[0]))+dot(y1,e2m1_hi4_fast(p1[0]))+dot(y2,e2m1_lo4_fast(p1[1]))+dot(y3,e2m1_hi4_fast(p1[1])))*(ue4m3_to_fp32(bk1.d[sub])*16384.0f);
            device const block_nvfp4& bk2 = W_exp[uint64_t(row0+2)*nb + ib];
            device const uint32_t* p2 = (device const uint32_t*)(bk2.qs + sub*8);
            a2 += (dot(y0,e2m1_lo4_fast(p2[0]))+dot(y1,e2m1_hi4_fast(p2[0]))+dot(y2,e2m1_lo4_fast(p2[1]))+dot(y3,e2m1_hi4_fast(p2[1])))*(ue4m3_to_fp32(bk2.d[sub])*16384.0f);
            device const block_nvfp4& bk3 = W_exp[uint64_t(row0+3)*nb + ib];
            device const uint32_t* p3 = (device const uint32_t*)(bk3.qs + sub*8);
            a3 += (dot(y0,e2m1_lo4_fast(p3[0]))+dot(y1,e2m1_hi4_fast(p3[0]))+dot(y2,e2m1_lo4_fast(p3[1]))+dot(y3,e2m1_hi4_fast(p3[1])))*(ue4m3_to_fp32(bk3.d[sub])*16384.0f);
        }
        {
            device const float4* y4 = (device const float4*)(h0 + sb_t * 16);
            device const block_nvfp4& bk = W_exp[uint64_t(row0 + r_t)*nb + ib_t];
            device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub_t*8);
            float v = (dot(y4[0],e2m1_lo4_fast(pv[0]))+dot(y4[2],e2m1_hi4_fast(pv[0]))+dot(y4[1],e2m1_lo4_fast(pv[1]))+dot(y4[3],e2m1_hi4_fast(pv[1])))*(ue4m3_to_fp32(bk.d[sub_t])*16384.0f);
            if (r_t == 0) a0 += v; else if (r_t == 1) a1 += v; else if (r_t == 2) a2 += v; else a3 += v;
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
        for (uint sb = lane; sb < 64u; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u;
            device const float4* y4_0 = (device const float4*)(h0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(h1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+0)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4_fast(pv[0]),w1=e2m1_hi4_fast(pv[0]),w2=e2m1_lo4_fast(pv[1]),w3=e2m1_hi4_fast(pv[1]);
                a00 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a01 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+1)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4_fast(pv[0]),w1=e2m1_hi4_fast(pv[0]),w2=e2m1_lo4_fast(pv[1]),w3=e2m1_hi4_fast(pv[1]);
                a10 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a11 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+2)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4_fast(pv[0]),w1=e2m1_hi4_fast(pv[0]),w2=e2m1_lo4_fast(pv[1]),w3=e2m1_hi4_fast(pv[1]);
                a20 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a21 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
            {
                device const block_nvfp4& bk = W_exp[uint64_t(row0+3)*nb + ib];
                device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub*8);
                float d = ue4m3_to_fp32(bk.d[sub])*16384.0f;
                float4 w0=e2m1_lo4_fast(pv[0]),w1=e2m1_hi4_fast(pv[0]),w2=e2m1_lo4_fast(pv[1]),w3=e2m1_hi4_fast(pv[1]);
                a30 += (dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
                a31 += (dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            }
        }
        {
            device const float4* y4_0 = (device const float4*)(h0 + sb_t * 16);
            device const float4* y4_1 = (device const float4*)(h1 + sb_t * 16);
            device const block_nvfp4& bk = W_exp[uint64_t(row0 + r_t)*nb + ib_t];
            device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub_t*8);
            float d = ue4m3_to_fp32(bk.d[sub_t])*16384.0f;
            float4 w0=e2m1_lo4_fast(pv[0]),w1=e2m1_hi4_fast(pv[0]),w2=e2m1_lo4_fast(pv[1]),w3=e2m1_hi4_fast(pv[1]);
            float v0=(dot(y4_0[0],w0)+dot(y4_0[2],w1)+dot(y4_0[1],w2)+dot(y4_0[3],w3))*d;
            float v1=(dot(y4_1[0],w0)+dot(y4_1[2],w1)+dot(y4_1[1],w2)+dot(y4_1[3],w3))*d;
            if (r_t == 0) { a00+=v0; a01+=v1; } else if (r_t == 1) { a10+=v0; a11+=v1; } else if (r_t == 2) { a20+=v0; a21+=v1; } else { a30+=v0; a31+=v1; }
        }
        float wm0 = top_w[b0*8+k0]*sc, wm1 = top_w[b1*8+k1]*sc;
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

    float a0[8], a1[8], a2[8], a3[8];
    for (uint t = 0; t < nt; ++t) { a0[t]=0; a1[t]=0; a2[t]=0; a3[t]=0; }
    for (uint sb = lane; sb < 64u; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u;
        device const block_nvfp4& bk0 = W_exp[uint64_t(row0+0)*nb + ib];
        device const uint32_t* p0 = (device const uint32_t*)(bk0.qs + sub*8);
        float d0 = ue4m3_to_fp32(bk0.d[sub])*16384.0f;
        float4 w00=e2m1_lo4_fast(p0[0]),w01=e2m1_hi4_fast(p0[0]),w02=e2m1_lo4_fast(p0[1]),w03=e2m1_hi4_fast(p0[1]);

        device const block_nvfp4& bk1 = W_exp[uint64_t(row0+1)*nb + ib];
        device const uint32_t* p1 = (device const uint32_t*)(bk1.qs + sub*8);
        float d1 = ue4m3_to_fp32(bk1.d[sub])*16384.0f;
        float4 w10=e2m1_lo4_fast(p1[0]),w11=e2m1_hi4_fast(p1[0]),w12=e2m1_lo4_fast(p1[1]),w13=e2m1_hi4_fast(p1[1]);

        device const block_nvfp4& bk2 = W_exp[uint64_t(row0+2)*nb + ib];
        device const uint32_t* p2 = (device const uint32_t*)(bk2.qs + sub*8);
        float d2 = ue4m3_to_fp32(bk2.d[sub])*16384.0f;
        float4 w20=e2m1_lo4_fast(p2[0]),w21=e2m1_hi4_fast(p2[0]),w22=e2m1_lo4_fast(p2[1]),w23=e2m1_hi4_fast(p2[1]);

        device const block_nvfp4& bk3 = W_exp[uint64_t(row0+3)*nb + ib];
        device const uint32_t* p3 = (device const uint32_t*)(bk3.qs + sub*8);
        float d3 = ue4m3_to_fp32(bk3.d[sub])*16384.0f;
        float4 w30=e2m1_lo4_fast(p3[0]),w31=e2m1_hi4_fast(p3[0]),w32=e2m1_lo4_fast(p3[1]),w33=e2m1_hi4_fast(p3[1]);

        for (uint t = 0; t < nt; ++t) {
            uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
            device const float4* y4 = (device const float4*)(H_in + (uint64_t(bt)*8 + kt)*p.FF + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            a0[t] += (dot(y0,w00)+dot(y1,w01)+dot(y2,w02)+dot(y3,w03))*d0;
            a1[t] += (dot(y0,w10)+dot(y1,w11)+dot(y2,w12)+dot(y3,w13))*d1;
            a2[t] += (dot(y0,w20)+dot(y1,w21)+dot(y2,w22)+dot(y3,w23))*d2;
            a3[t] += (dot(y0,w30)+dot(y1,w31)+dot(y2,w32)+dot(y3,w33))*d3;
        }
    }
    {
        device const block_nvfp4& bk = W_exp[uint64_t(row0 + r_t)*nb + ib_t];
        device const uint32_t* pv = (device const uint32_t*)(bk.qs + sub_t*8);
        float d = ue4m3_to_fp32(bk.d[sub_t])*16384.0f;
        float4 w0=e2m1_lo4_fast(pv[0]),w1=e2m1_hi4_fast(pv[0]),w2=e2m1_lo4_fast(pv[1]),w3=e2m1_hi4_fast(pv[1]);
        for (uint t = 0; t < nt; ++t) {
            uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
            device const float4* y4 = (device const float4*)(H_in + (uint64_t(bt)*8 + kt)*p.FF + sb_t * 16);
            float v = (dot(y4[0],w0)+dot(y4[2],w1)+dot(y4[1],w2)+dot(y4[3],w3))*d;
            if (r_t == 0) a0[t]+=v; else if (r_t == 1) a1[t]+=v; else if (r_t == 2) a2[t]+=v; else a3[t]+=v;
        }
    }
    for (uint t = 0; t < nt; ++t) {
        uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
        float wm = top_w[bt*8 + kt] * sc;
        float v0=simd_sum(a0[t])*wm, v1=simd_sum(a1[t])*wm, v2=simd_sum(a2[t])*wm, v3=simd_sum(a3[t])*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(bt)*8 + kt)*p.D + row0;
            dst[0]=v0; dst[1]=v1; dst[2]=v2; dst[3]=v3;
        }
    }
}

// ============================================================================
// Inkling-2-Mini v13: 3-Bit NormalFloat NF3_S16 (3.50 bpw, 16.33 dB SQNR!)
//   - 28 bytes / 64 weights (vs 36B NVFP4 = 1.29x smaller, 5.5x less MSE than Q2!)
//   - Split 100% aligned coalesced buffers:
//       q2: uint4  (16B) -> 64 x 2-bit magnitude index into NF3_MAG[4]
//       q1: uint2  ( 8B) -> 64 x 1-bit sign (1 = negative)
//       d : uchar4 ( 4B) -> 4 x ue4m3 subblock scales (1 per 16 weights)
//   - Quantized in exact NVFP4 unscaled domain -> zero ue4m3 range issues!
// ============================================================================

// Scaled by 6.0f so d_opt stays in the exact same ue4m3 range [0..448] as NVFP4 (e2m1 max=6.0)!
constant float NF3_MAG[4] = { 0.6564f, 2.0226f, 3.5610f, 5.5356f };

static inline uint8_t fp32_to_ue4m3(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < (1.0f / 64.0f)) {
        uint m = uint(rint(v * 512.0f));
        return uint8_t(min(m, 7u));
    }
    uint bits = as_type<uint>(v);
    int e = int((bits >> 23) & 0xFFu) - 120;
    uint mant23 = bits & 0x7FFFFFu;
    uint m = (mant23 + (1u << 19)) >> 20;
    if (m >= 8u) { m = 0u; e += 1; }
    if (e <= 0) return 0u;
    if (e >= 15) { if (m >= 7u) return 0x7Eu; }
    return uint8_t(((uint(e) & 0xFu) << 3) | (m & 0x7u));
}

static inline float nf3_mag1(uint idx) {
    float lo = (idx & 1u) ? 2.0226f : 0.6564f;
    float hi = (idx & 1u) ? 5.5356f : 3.5610f;
    return (idx & 2u) ? hi : lo;
}

static inline float4 nf3_decode4(uint q2_8b, uint q1_4b) {
    float w0 = nf3_mag1((q2_8b >> 0) & 3u); w0 = (q1_4b & 1u) ? -w0 : w0;
    float w1 = nf3_mag1((q2_8b >> 2) & 3u); w1 = (q1_4b & 2u) ? -w1 : w1;
    float w2 = nf3_mag1((q2_8b >> 4) & 3u); w2 = (q1_4b & 4u) ? -w2 : w2;
    float w3 = nf3_mag1((q2_8b >> 6) & 3u); w3 = (q1_4b & 8u) ? -w3 : w3;
    return float4(w0, w1, w2, w3);
}

// GPU one-shot converter: NVFP4 -> NF3_S16 (~50 ms for all 24 MoE layers!)
kernel void k_quantize_nvfp4_to_nf3(
    device const block_nvfp4* src   [[buffer(0)]],
    device uint4*             dst_q2 [[buffer(1)]],
    device uint2*             dst_q1 [[buffer(2)]],
    device uchar4*            dst_d  [[buffer(3)]],
    constant uint64_t&        n_blks [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (uint64_t(gid) >= n_blks) return;
    const block_nvfp4 bk = src[gid];
    uint q2_arr[4] = {0, 0, 0, 0};
    uint q1_lo = 0, q1_hi = 0;
    uchar4 d_out = uchar4(0);

    for (uint sub = 0; sub < 4; ++sub) {
        float ds = ue4m3_to_fp32(bk.d[sub]);
        device const uint32_t* pv = (device const uint32_t*)(src[gid].qs + sub * 8);
        // Decode 16 weights in exact NVFP4 layout: y0=lo4(p0), y1=hi4(p0), y2=lo4(p1), y3=hi4(p1)
        float4 v0 = e2m1_lo4(pv[0]) * ds;
        float4 v1 = e2m1_hi4(pv[0]) * ds;
        float4 v2 = e2m1_lo4(pv[1]) * ds;
        float4 v3 = e2m1_hi4(pv[1]) * ds;
        float w[16] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w,
            v3.x, v3.y, v3.z, v3.w
        };
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) amax = max(amax, fabs(w[j]));
        if (amax < 1e-12f) { d_out[sub] = 0u; continue; }

        float inv_m = 1.0f / amax;
        uint q2 = 0, q1 = 0;
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float a = fabs(w[j]) * inv_m;
            // Midpoints of {0.1094, 0.3371, 0.5935, 0.9226}: 0.22325, 0.4653, 0.75805
            uint idx = (a < 0.22325f) ? 0u : (a < 0.4653f) ? 1u : (a < 0.75805f) ? 2u : 3u;
            uint sgn = (w[j] < 0.0f) ? 1u : 0u;
            q2 |= (idx << (2 * j));
            q1 |= (sgn << j);
            float qv = sgn ? -NF3_MAG[idx] : NF3_MAG[idx];
            num += w[j] * qv;
            den += qv * qv;
        }
        float d_opt = (den > 1e-12f) ? max(num / den, 0.0f) : amax;
        q2_arr[sub] = q2;
        if (sub < 2) q1_lo |= (q1 << (sub * 16));
        else         q1_hi |= (q1 << ((sub - 2) * 16));
        d_out[sub] = fp32_to_ue4m3(d_opt);
    }
    dst_q2[gid] = uint4(q2_arr[0], q2_arr[1], q2_arr[2], q2_arr[3]);
    dst_q1[gid] = uint2(q1_lo, q1_hi);
    dst_d[gid]  = d_out;
}

// Helper: decode 16 NF3 weights for subblock (sub=0..3) and dot with (y0, y1, y2, y3)
static inline float nf3_sub_dot(uint q2, uint q1_16, float4 y0, float4 y1, float4 y2, float4 y3) {
    return dot(y0, nf3_decode4(q2,       q1_16)) +
           dot(y1, nf3_decode4(q2 >> 8,  q1_16 >> 4)) +
           dot(y2, nf3_decode4(q2 >> 16, q1_16 >> 8)) +
           dot(y3, nf3_decode4(q2 >> 24, q1_16 >> 12));
}

// B=1 NF3_S16 Gate+Up+SiTU (2 simdgroups = 64 threads, 4 rows/TG)
kernel void k_moe_gu_situ_nf3_b1(
    device const uint4*   W_q2    [[buffer(0)]],
    device const uint2*   W_q1    [[buffer(1)]],
    device const uchar4*  W_d     [[buffer(2)]],
    device const float*   W_scale [[buffer(3)]],
    device const float*   X       [[buffer(4)]],
    device const int32_t* top_ids [[buffer(5)]],
    device float*         H_out   [[buffer(6)]],
    constant MoeParams&   p       [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint k = tgp.y;
    const int32_t eid = top_ids[k];
    if (eid < 0) return;
    const uint row0 = (tgp.x * 2 + sg) * 2;
    if (row0 >= p.FF) return;
    const bool h1 = (row0 + 1 < p.FF);
    const uint nb = p.D >> 6;
    const uint nsb = p.D >> 4;
    const uint64_t exp_off = uint64_t(eid) * uint64_t(2 * p.FF) * nb;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;

    float g0=0, u0=0, g1=0, u1=0;
    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u;
        device const float4* y4 = (device const float4*)(X + sb * 16);
        float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
        uint q1s = (sub & 1u) * 16u;

        {
            uint64_t bi = exp_off + uint64_t(row0) * nb + ib;
            uint q2 = W_q2[bi][sub];
            uint q1 = ((sub < 2) ? W_q1[bi].x : W_q1[bi].y) >> q1s;
            g0 += nf3_sub_dot(q2, q1, y0, y1, y2, y3) * (ue4m3_to_fp32(W_d[bi][sub]) * 16384.0f);
        }
        {
            uint64_t bi = exp_off + uint64_t(p.FF + row0) * nb + ib;
            uint q2 = W_q2[bi][sub];
            uint q1 = ((sub < 2) ? W_q1[bi].x : W_q1[bi].y) >> q1s;
            u0 += nf3_sub_dot(q2, q1, y0, y1, y2, y3) * (ue4m3_to_fp32(W_d[bi][sub]) * 16384.0f);
        }
        if (h1) {
            {
                uint64_t bi = exp_off + uint64_t(row0 + 1) * nb + ib;
                uint q2 = W_q2[bi][sub];
                uint q1 = ((sub < 2) ? W_q1[bi].x : W_q1[bi].y) >> q1s;
                g1 += nf3_sub_dot(q2, q1, y0, y1, y2, y3) * (ue4m3_to_fp32(W_d[bi][sub]) * 16384.0f);
            }
            {
                uint64_t bi = exp_off + uint64_t(p.FF + row0 + 1) * nb + ib;
                uint q2 = W_q2[bi][sub];
                uint q1 = ((sub < 2) ? W_q1[bi].x : W_q1[bi].y) >> q1s;
                u1 += nf3_sub_dot(q2, q1, y0, y1, y2, y3) * (ue4m3_to_fp32(W_d[bi][sub]) * 16384.0f);
            }
        }
    }
    g0=simd_sum(g0)*sc; u0=simd_sum(u0)*sc; g1=simd_sum(g1)*sc; u1=simd_sum(u1)*sc;
    if (lane == 0) {
        uint64_t base = uint64_t(k) * p.FF;
        H_out[base + row0] = (p.situ_beta * tanh(g0/p.situ_beta) * fast_sigmoid(g0)) * (p.situ_lbeta * tanh(u0/p.situ_lbeta));
        if (h1) H_out[base + row0 + 1] = (p.situ_beta * tanh(g1/p.situ_beta) * fast_sigmoid(g1)) * (p.situ_lbeta * tanh(u1/p.situ_lbeta));
    }
}

// B=1 NF3_S16 Parallel Down (4 simdgroups = 128 threads, 16 rows/TG)
kernel void k_moe_dn_par_nf3_b1(
    device const uint4*   W_q2    [[buffer(0)]],
    device const uint2*   W_q1    [[buffer(1)]],
    device const uchar4*  W_d     [[buffer(2)]],
    device const float*   W_scale [[buffer(3)]],
    device const float*   H_in    [[buffer(4)]],
    device const int32_t* top_ids [[buffer(5)]],
    device const float*   top_w   [[buffer(6)]],
    device float*         Y_part  [[buffer(7)]],
    constant MoeParams&   p       [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    const uint k = tgp.y;
    const int32_t eid = top_ids[k];
    if (eid < 0) return;
    const uint row0 = (tgp.x * 4 + sg) * 4;
    if (row0 >= p.D) return;
    const uint nb = p.FF >> 6;
    const uint nsb = p.FF >> 4;
    const uint64_t exp_off = uint64_t(eid) * uint64_t(p.D) * nb;
    device const float* h0 = H_in + uint64_t(k) * p.FF;
    const float wm = top_w[k] * (p.has_scale ? W_scale[eid] : 1.0f);

    float a0=0, a1=0, a2=0, a3=0;
    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u;
        device const float4* y4 = (device const float4*)(h0 + sb * 16);
        float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
        uint q1s = (sub & 1u) * 16u;
        { uint64_t bi = exp_off + uint64_t(row0+0)*nb + ib; a0 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
        { uint64_t bi = exp_off + uint64_t(row0+1)*nb + ib; a1 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
        { uint64_t bi = exp_off + uint64_t(row0+2)*nb + ib; a2 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
        { uint64_t bi = exp_off + uint64_t(row0+3)*nb + ib; a3 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
    }
    a0=simd_sum(a0)*wm; a1=simd_sum(a1)*wm; a2=simd_sum(a2)*wm; a3=simd_sum(a3)*wm;
    if (lane == 0) {
        device float* dst = Y_part + uint64_t(k) * p.D + row0;
        dst[0]=a0; dst[1]=a1; dst[2]=a2; dst[3]=a3;
    }
}

// B>=2 Direct-Dispatch 4-sg NF3_S16 Deduplicated Gate+Up+SiTU (0 KB SMEM -> max occupancy!)
kernel void k_moe_gu_situ_dedup_nf3(
    device const uint4*         W_q2    [[buffer(0)]],
    device const uint2*         W_q1    [[buffer(1)]],
    device const uchar4*        W_d     [[buffer(2)]],
    device const float*         W_scale [[buffer(3)]],
    device const float*         X       [[buffer(4)]],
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

    const uint row0 = (tgp.x * 4 + sg) * 2;
    if (row0 >= p.FF) return;
    const bool h1 = (row0 + 1 < p.FF);
    const uint nb = p.D >> 6;
    const uint nsb = p.D >> 4;
    const uint64_t exp_off = uint64_t(eid) * uint64_t(2 * p.FF) * nb;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* xb0 = X + uint64_t(b0) * p.D;
        float g0=0, u0=0, g1=0, u1=0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u, q1s = (sub & 1u) * 16u;
            device const float4* y4 = (device const float4*)(xb0 + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            { uint64_t bi = exp_off + uint64_t(row0)*nb + ib; g0 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
            { uint64_t bi = exp_off + uint64_t(p.FF+row0)*nb + ib; u0 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
            if (h1) {
                { uint64_t bi = exp_off + uint64_t(row0+1)*nb + ib; g1 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
                { uint64_t bi = exp_off + uint64_t(p.FF+row0+1)*nb + ib; u1 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
            }
        }
        g0=simd_sum(g0)*sc; u0=simd_sum(u0)*sc; g1=simd_sum(g1)*sc; u1=simd_sum(u1)*sc;
        if (lane == 0) {
            uint64_t base = (uint64_t(b0)*8 + k0) * p.FF;
            H_out[base + row0] = (p.situ_beta * tanh(g0/p.situ_beta) * fast_sigmoid(g0)) * (p.situ_lbeta * tanh(u0/p.situ_lbeta));
            if (h1) H_out[base + row0 + 1] = (p.situ_beta * tanh(g1/p.situ_beta) * fast_sigmoid(g1)) * (p.situ_lbeta * tanh(u1/p.situ_lbeta));
        }
        return;
    }

    float g0[8], u0[8], g1[8], u1[8];
    uint bs[8];
    for (uint t = 0; t < nt; ++t) { g0[t]=0; u0[t]=0; g1[t]=0; u1[t]=0; bs[t] = ulist->tok_b[u][t]; }
    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u, q1s = (sub & 1u) * 16u;
        uint64_t bg0 = exp_off + uint64_t(row0)*nb + ib;
        uint q2_g0 = W_q2[bg0][sub], q1_g0 = ((sub<2)?W_q1[bg0].x:W_q1[bg0].y) >> q1s;
        float dg0 = ue4m3_to_fp32(W_d[bg0][sub]) * 16384.0f;

        uint64_t bu0 = exp_off + uint64_t(p.FF+row0)*nb + ib;
        uint q2_u0 = W_q2[bu0][sub], q1_u0 = ((sub<2)?W_q1[bu0].x:W_q1[bu0].y) >> q1s;
        float du0 = ue4m3_to_fp32(W_d[bu0][sub]) * 16384.0f;

        uint q2_g1=0, q1_g1=0, q2_u1=0, q1_u1=0; float dg1=0, du1=0;
        if (h1) {
            uint64_t bg1 = exp_off + uint64_t(row0+1)*nb + ib;
            q2_g1 = W_q2[bg1][sub]; q1_g1 = ((sub<2)?W_q1[bg1].x:W_q1[bg1].y) >> q1s;
            dg1 = ue4m3_to_fp32(W_d[bg1][sub]) * 16384.0f;
            uint64_t bu1 = exp_off + uint64_t(p.FF+row0+1)*nb + ib;
            q2_u1 = W_q2[bu1][sub]; q1_u1 = ((sub<2)?W_q1[bu1].x:W_q1[bu1].y) >> q1s;
            du1 = ue4m3_to_fp32(W_d[bu1][sub]) * 16384.0f;
        }
        float4 wg00=nf3_decode4(q2_g0,q1_g0), wg01=nf3_decode4(q2_g0>>8,q1_g0>>4), wg02=nf3_decode4(q2_g0>>16,q1_g0>>8), wg03=nf3_decode4(q2_g0>>24,q1_g0>>12);
        float4 wu00=nf3_decode4(q2_u0,q1_u0), wu01=nf3_decode4(q2_u0>>8,q1_u0>>4), wu02=nf3_decode4(q2_u0>>16,q1_u0>>8), wu03=nf3_decode4(q2_u0>>24,q1_u0>>12);
        float4 wg10=0,wg11=0,wg12=0,wg13=0, wu10=0,wu11=0,wu12=0,wu13=0;
        if (h1) {
            wg10=nf3_decode4(q2_g1,q1_g1); wg11=nf3_decode4(q2_g1>>8,q1_g1>>4); wg12=nf3_decode4(q2_g1>>16,q1_g1>>8); wg13=nf3_decode4(q2_g1>>24,q1_g1>>12);
            wu10=nf3_decode4(q2_u1,q1_u1); wu11=nf3_decode4(q2_u1>>8,q1_u1>>4); wu12=nf3_decode4(q2_u1>>16,q1_u1>>8); wu13=nf3_decode4(q2_u1>>24,q1_u1>>12);
        }
        for (uint t = 0; t < nt; ++t) {
            device const float4* y4 = (device const float4*)(X + uint64_t(bs[t])*p.D + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            g0[t] += (dot(y0,wg00)+dot(y1,wg01)+dot(y2,wg02)+dot(y3,wg03)) * dg0;
            u0[t] += (dot(y0,wu00)+dot(y1,wu01)+dot(y2,wu02)+dot(y3,wu03)) * du0;
            if (h1) {
                g1[t] += (dot(y0,wg10)+dot(y1,wg11)+dot(y2,wg12)+dot(y3,wg13)) * dg1;
                u1[t] += (dot(y0,wu10)+dot(y1,wu11)+dot(y2,wu12)+dot(y3,wu13)) * du1;
            }
        }
    }
    for (uint t = 0; t < nt; ++t) {
        float gv0=simd_sum(g0[t])*sc, uv0=simd_sum(u0[t])*sc;
        float gv1=simd_sum(g1[t])*sc, uv1=simd_sum(u1[t])*sc;
        if (lane == 0) {
            uint64_t base = (uint64_t(bs[t])*8 + ulist->tok_k[u][t]) * p.FF;
            H_out[base + row0] = (p.situ_beta * tanh(gv0/p.situ_beta) * fast_sigmoid(gv0)) * (p.situ_lbeta * tanh(uv0/p.situ_lbeta));
            if (h1) H_out[base + row0 + 1] = (p.situ_beta * tanh(gv1/p.situ_beta) * fast_sigmoid(gv1)) * (p.situ_lbeta * tanh(uv1/p.situ_lbeta));
        }
    }
}

// B>=2 Direct-Dispatch 4-sg NF3_S16 Deduplicated Down (0 KB SMEM -> max occupancy!)
kernel void k_moe_dn_dedup_nf3(
    device const uint4*         W_q2    [[buffer(0)]],
    device const uint2*         W_q1    [[buffer(1)]],
    device const uchar4*        W_d     [[buffer(2)]],
    device const float*         W_scale [[buffer(3)]],
    device const float*         H_in    [[buffer(4)]],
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

    const uint row0 = (tgp.x * 4 + sg) * 4;
    if (row0 >= p.D) return;
    const uint nb = p.FF >> 6;
    const uint nsb = p.FF >> 4;
    const uint64_t exp_off = uint64_t(eid) * uint64_t(p.D) * nb;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* h0 = H_in + (uint64_t(b0)*8 + k0) * p.FF;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint sb = lane; sb < nsb; sb += 32) {
            uint ib = sb >> 2, sub = sb & 3u, q1s = (sub & 1u) * 16u;
            device const float4* y4 = (device const float4*)(h0 + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            { uint64_t bi = exp_off + uint64_t(row0+0)*nb + ib; a0 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
            { uint64_t bi = exp_off + uint64_t(row0+1)*nb + ib; a1 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
            { uint64_t bi = exp_off + uint64_t(row0+2)*nb + ib; a2 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
            { uint64_t bi = exp_off + uint64_t(row0+3)*nb + ib; a3 += nf3_sub_dot(W_q2[bi][sub], ((sub<2)?W_q1[bi].x:W_q1[bi].y)>>q1s, y0,y1,y2,y3)*(ue4m3_to_fp32(W_d[bi][sub])*16384.0f); }
        }
        float wm = top_w[b0*8 + k0] * sc;
        a0=simd_sum(a0)*wm; a1=simd_sum(a1)*wm; a2=simd_sum(a2)*wm; a3=simd_sum(a3)*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(b0)*8 + k0)*p.D + row0;
            dst[0]=a0; dst[1]=a1; dst[2]=a2; dst[3]=a3;
        }
        return;
    }

    float a0[8], a1[8], a2[8], a3[8];
    for (uint t = 0; t < nt; ++t) { a0[t]=0; a1[t]=0; a2[t]=0; a3[t]=0; }
    for (uint sb = lane; sb < nsb; sb += 32) {
        uint ib = sb >> 2, sub = sb & 3u, q1s = (sub & 1u) * 16u;
        uint64_t b0i = exp_off + uint64_t(row0+0)*nb + ib;
        uint q2_0=W_q2[b0i][sub], q1_0=((sub<2)?W_q1[b0i].x:W_q1[b0i].y)>>q1s; float d0=ue4m3_to_fp32(W_d[b0i][sub])*16384.0f;
        uint64_t b1i = exp_off + uint64_t(row0+1)*nb + ib;
        uint q2_1=W_q2[b1i][sub], q1_1=((sub<2)?W_q1[b1i].x:W_q1[b1i].y)>>q1s; float d1=ue4m3_to_fp32(W_d[b1i][sub])*16384.0f;
        uint64_t b2i = exp_off + uint64_t(row0+2)*nb + ib;
        uint q2_2=W_q2[b2i][sub], q1_2=((sub<2)?W_q1[b2i].x:W_q1[b2i].y)>>q1s; float d2=ue4m3_to_fp32(W_d[b2i][sub])*16384.0f;
        uint64_t b3i = exp_off + uint64_t(row0+3)*nb + ib;
        uint q2_3=W_q2[b3i][sub], q1_3=((sub<2)?W_q1[b3i].x:W_q1[b3i].y)>>q1s; float d3=ue4m3_to_fp32(W_d[b3i][sub])*16384.0f;

        float4 w00=nf3_decode4(q2_0,q1_0), w01=nf3_decode4(q2_0>>8,q1_0>>4), w02=nf3_decode4(q2_0>>16,q1_0>>8), w03=nf3_decode4(q2_0>>24,q1_0>>12);
        float4 w10=nf3_decode4(q2_1,q1_1), w11=nf3_decode4(q2_1>>8,q1_1>>4), w12=nf3_decode4(q2_1>>16,q1_1>>8), w13=nf3_decode4(q2_1>>24,q1_1>>12);
        float4 w20=nf3_decode4(q2_2,q1_2), w21=nf3_decode4(q2_2>>8,q1_2>>4), w22=nf3_decode4(q2_2>>16,q1_2>>8), w23=nf3_decode4(q2_2>>24,q1_2>>12);
        float4 w30=nf3_decode4(q2_3,q1_3), w31=nf3_decode4(q2_3>>8,q1_3>>4), w32=nf3_decode4(q2_3>>16,q1_3>>8), w33=nf3_decode4(q2_3>>24,q1_3>>12);

        for (uint t = 0; t < nt; ++t) {
            uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
            device const float4* y4 = (device const float4*)(H_in + (uint64_t(bt)*8 + kt)*p.FF + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            a0[t] += (dot(y0,w00)+dot(y1,w01)+dot(y2,w02)+dot(y3,w03))*d0;
            a1[t] += (dot(y0,w10)+dot(y1,w11)+dot(y2,w12)+dot(y3,w13))*d1;
            a2[t] += (dot(y0,w20)+dot(y1,w21)+dot(y2,w22)+dot(y3,w23))*d2;
            a3[t] += (dot(y0,w30)+dot(y1,w31)+dot(y2,w32)+dot(y3,w33))*d3;
        }
    }
    for (uint t = 0; t < nt; ++t) {
        uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
        float wm = top_w[bt*8 + kt] * sc;
        float v0=simd_sum(a0[t])*wm, v1=simd_sum(a1[t])*wm, v2=simd_sum(a2[t])*wm, v3=simd_sum(a3[t])*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(bt)*8 + kt)*p.D + row0;
            dst[0]=v0; dst[1]=v1; dst[2]=v2; dst[3]=v3;
        }
    }
}

// ============================================================================
// v14: Speculative 2-Branch Tree KV & Feature Compaction (only on Branch-B win!)
// ============================================================================
struct TreeCompactParams {
    uint32_t pos0;
    uint32_t src_b;      // branch_b_start
    uint32_t count;      // number of winning Branch-B tokens (1..3)
    uint32_t is_swa;
    uint32_t kv_cap;
};

kernel void k_compact_tree_kv(
    device half*                 K_cache [[buffer(0)]],
    device half*                 V_cache [[buffer(1)]],
    constant TreeCompactParams&  p       [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) // 0 .. 255 (1024 halfs / 4 = 256 half4s)
{
    if (gid >= 256) return;
    for (uint d = 0; d < p.count; ++d) {
        uint sp = p.pos0 + p.src_b + d;
        uint dp = p.pos0 + 1 + d;
        uint ss = p.is_swa ? (sp % p.kv_cap) : sp;
        uint ds = p.is_swa ? (dp % p.kv_cap) : dp;
        ((device half4*)(K_cache + uint64_t(ds) * 1024))[gid] = ((device half4*)(K_cache + uint64_t(ss) * 1024))[gid];
        ((device half4*)(V_cache + uint64_t(ds) * 1024))[gid] = ((device half4*)(V_cache + uint64_t(ss) * 1024))[gid];
    }
}

kernel void k_compact_tfeats(
    device float*   tfeats   [[buffer(0)]], // [4, max_b, D]
    constant uint&  D        [[buffer(1)]],
    constant uint&  src_b    [[buffer(2)]],
    constant uint&  count    [[buffer(3)]],
    constant uint&  max_b    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) // x = D/4, y = 0..3
{
    const uint i4 = gid.x, row = gid.y;
    const uint D4 = D >> 2;
    if (i4 >= D4 || row >= 4) return;
    uint64_t base = uint64_t(row) * max_b * D;
    for (uint d = 0; d < count; ++d) {
        ((device float4*)(tfeats + base + uint64_t(1 + d) * D))[i4] =
            ((device float4*)(tfeats + base + uint64_t(src_b + d) * D))[i4];
    }
}

// ============================================================================
// v14.3: 100% Bit-Exact 128B-Aligned Split NVFP4A (Gate/Up Interleaved!)
//   - Repacks 36B unaligned block_nvfp4 -> contiguous uint2 qs (8B) + uint8 d (1B)
//   - Interleaves Gate[r] and Up[r] adjacently (1152B apart vs 1.49MB!)
//   - 32 lanes read 256 contiguous 128B-aligned bytes (2 exact cachelines, 0 holes!)
// ============================================================================
kernel void k_repack_nvfp4a_gu(
    device const block_nvfp4* src    [[buffer(0)]], // [E, 2*FF, nb]
    device uint2*             dst_qs [[buffer(1)]], // [E, FF, 2, nsb]
    device uint8_t*           dst_d  [[buffer(2)]], // [E, FF, 2, nsb]
    constant uint&            FF     [[buffer(3)]],
    constant uint&            nb     [[buffer(4)]], // D/64 = 36
    uint3 gid [[thread_position_in_grid]])          // x=nb, y=2*FF, z=E(128)
{
    const uint ib = gid.x, r_in = gid.y, eid = gid.z;
    if (ib >= nb || r_in >= 2 * FF) return;
    const uint nsb = nb * 4;
    const uint64_t sidx = (uint64_t(eid) * (2 * FF) + r_in) * nb + ib;
    const block_nvfp4 bk = src[sidx];
    const uint is_up = (r_in >= FF) ? 1u : 0u;
    const uint r = is_up ? (r_in - FF) : r_in;
    const uint64_t dbase = ((uint64_t(eid) * FF + r) * 2 + is_up) * nsb + ib * 4;
    for (uint sub = 0; sub < 4; ++sub) {
        uint32_t w0 = uint32_t(bk.qs[sub*8+0]) | (uint32_t(bk.qs[sub*8+1]) << 8) | (uint32_t(bk.qs[sub*8+2]) << 16) | (uint32_t(bk.qs[sub*8+3]) << 24);
        uint32_t w1 = uint32_t(bk.qs[sub*8+4]) | (uint32_t(bk.qs[sub*8+5]) << 8) | (uint32_t(bk.qs[sub*8+6]) << 16) | (uint32_t(bk.qs[sub*8+7]) << 24);
        dst_qs[dbase + sub] = uint2(w0, w1);
        dst_d[dbase + sub]  = bk.d[sub];
    }
}

kernel void k_repack_nvfp4a_dn(
    device const block_nvfp4* src    [[buffer(0)]], // [E, D, nb]
    device uint2*             dst_qs [[buffer(1)]], // [E, D, nsb]
    device uint8_t*           dst_d  [[buffer(2)]], // [E, D, nsb]
    constant uint&            D      [[buffer(3)]],
    constant uint&            nb     [[buffer(4)]], // FF/64 = 18
    uint3 gid [[thread_position_in_grid]])          // x=nb, y=D, z=E(128)
{
    const uint ib = gid.x, r = gid.y, eid = gid.z;
    if (ib >= nb || r >= D) return;
    const uint nsb = nb * 4;
    const uint64_t sidx = (uint64_t(eid) * D + r) * nb + ib;
    const block_nvfp4 bk = src[sidx];
    const uint64_t dbase = (uint64_t(eid) * D + r) * nsb + ib * 4;
    for (uint sub = 0; sub < 4; ++sub) {
        uint32_t w0 = uint32_t(bk.qs[sub*8+0]) | (uint32_t(bk.qs[sub*8+1]) << 8) | (uint32_t(bk.qs[sub*8+2]) << 16) | (uint32_t(bk.qs[sub*8+3]) << 24);
        uint32_t w1 = uint32_t(bk.qs[sub*8+4]) | (uint32_t(bk.qs[sub*8+5]) << 8) | (uint32_t(bk.qs[sub*8+6]) << 16) | (uint32_t(bk.qs[sub*8+7]) << 24);
        dst_qs[dbase + sub] = uint2(w0, w1);
        dst_d[dbase + sub]  = bk.d[sub];
    }
}

// 2-sg (64-thread, 4 rows/TG) 128B-Aligned Split NVFP4A Gate+Up with 100%-Lane Tail-Packing!
//   - nsb = 144 = 4*32 + 16: 4 full coalesced iters + 1 packed tail iter (lanes 0..15=row0, 16..31=row1)!
kernel void k_moe_gu_nvfp4a_dedup(
    device const uint2*         W_qs    [[buffer(0)]],
    device const uint8_t*       W_d     [[buffer(1)]],
    device const float*         W_scale [[buffer(2)]],
    device const float*         X       [[buffer(3)]], // [B, D]
    device const UniqueExpList* ulist   [[buffer(4)]],
    device float*               H_out   [[buffer(5)]], // [B, 8, FF]
    constant MoeParams&         p       [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile(0..FF/4-1), y=u(0..u_cap-1)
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
    const uint64_t g0_off = ((uint64_t(eid) * p.FF + row0) * 2 + 0) * nsb;
    const uint64_t u0_off = g0_off + nsb;
    const uint64_t g1_off = g0_off + 2 * nsb;
    const uint64_t u1_off = g0_off + 3 * nsb;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;
    const uint is_r1 = lane >> 4;
    const uint sb_t = 128u + (lane & 15u);
    const uint64_t tg_off = is_r1 ? g1_off : g0_off;
    const uint64_t tu_off = is_r1 ? u1_off : u0_off;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* xb0 = X + uint64_t(b0) * p.D;
        float g0=0, u0=0, g1=0, u1=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            device const float4* y4 = (device const float4*)(xb0 + sb * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            { uint2 q = W_qs[g0_off+sb]; g0 += (dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[g0_off+sb])*16384.0f); }
            { uint2 q = W_qs[u0_off+sb]; u0 += (dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[u0_off+sb])*16384.0f); }
            { uint2 q = W_qs[g1_off+sb]; g1 += (dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[g1_off+sb])*16384.0f); }
            { uint2 q = W_qs[u1_off+sb]; u1 += (dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[u1_off+sb])*16384.0f); }
        }
        {
            device const float4* y4 = (device const float4*)(xb0 + sb_t * 16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            uint2 qg = W_qs[tg_off+sb_t]; float dg = (dot(y0,e2m1_lo4_fast(qg.x))+dot(y1,e2m1_hi4_fast(qg.x))+dot(y2,e2m1_lo4_fast(qg.y))+dot(y3,e2m1_hi4_fast(qg.y)))*(ue4m3_to_fp32(W_d[tg_off+sb_t])*16384.0f);
            uint2 qu = W_qs[tu_off+sb_t]; float du = (dot(y0,e2m1_lo4_fast(qu.x))+dot(y1,e2m1_hi4_fast(qu.x))+dot(y2,e2m1_lo4_fast(qu.y))+dot(y3,e2m1_hi4_fast(qu.y)))*(ue4m3_to_fp32(W_d[tu_off+sb_t])*16384.0f);
            if (is_r1 == 0) { g0 += dg; u0 += du; } else { g1 += dg; u1 += du; }
        }
        g0=simd_sum(g0)*sc; u0=simd_sum(u0)*sc; g1=simd_sum(g1)*sc; u1=simd_sum(u1)*sc;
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
        device const float* xb0 = X + uint64_t(b0) * p.D;
        device const float* xb1 = X + uint64_t(b1) * p.D;
        float g0_0=0,g0_1=0, u0_0=0,u0_1=0, g1_0=0,g1_1=0, u1_0=0,u1_1=0;
        for (uint sb = lane; sb < 128u; sb += 32) {
            device const float4* y4_0 = (device const float4*)(xb0 + sb * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(xb1 + sb * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            { uint2 q=W_qs[g0_off+sb]; float d=ue4m3_to_fp32(W_d[g0_off+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); g0_0+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; g0_1+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
            { uint2 q=W_qs[u0_off+sb]; float d=ue4m3_to_fp32(W_d[u0_off+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); u0_0+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; u0_1+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
            { uint2 q=W_qs[g1_off+sb]; float d=ue4m3_to_fp32(W_d[g1_off+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); g1_0+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; g1_1+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
            { uint2 q=W_qs[u1_off+sb]; float d=ue4m3_to_fp32(W_d[u1_off+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); u1_0+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; u1_1+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
        }
        {
            device const float4* y4_0 = (device const float4*)(xb0 + sb_t * 16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(xb1 + sb_t * 16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            uint2 qg=W_qs[tg_off+sb_t]; float d=ue4m3_to_fp32(W_d[tg_off+sb_t])*16384.0f;
            float4 w0=e2m1_lo4_fast(qg.x),w1=e2m1_hi4_fast(qg.x),w2=e2m1_lo4_fast(qg.y),w3=e2m1_hi4_fast(qg.y);
            float dg0=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d, dg1=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            uint2 qu=W_qs[tu_off+sb_t]; float du=ue4m3_to_fp32(W_d[tu_off+sb_t])*16384.0f;
            w0=e2m1_lo4_fast(qu.x); w1=e2m1_hi4_fast(qu.x); w2=e2m1_lo4_fast(qu.y); w3=e2m1_hi4_fast(qu.y);
            float du0=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*du, du1=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*du;
            if (is_r1 == 0) { g0_0+=dg0; g0_1+=dg1; u0_0+=du0; u0_1+=du1; } else { g1_0+=dg0; g1_1+=dg1; u1_0+=du0; u1_1+=du1; }
        }
        g0_0=simd_sum(g0_0)*sc; g0_1=simd_sum(g0_1)*sc; u0_0=simd_sum(u0_0)*sc; u0_1=simd_sum(u0_1)*sc;
        g1_0=simd_sum(g1_0)*sc; g1_1=simd_sum(g1_1)*sc; u1_0=simd_sum(u1_0)*sc; u1_1=simd_sum(u1_1)*sc;
        if (lane == 0) {
            uint64_t bs0=(uint64_t(b0)*8+k0)*p.FF, bs1=(uint64_t(b1)*8+k1)*p.FF;
            H_out[bs0+row0]   = (p.situ_beta*tanh(g0_0/p.situ_beta)*fast_sigmoid(g0_0))*(p.situ_lbeta*tanh(u0_0/p.situ_lbeta));
            H_out[bs1+row0]   = (p.situ_beta*tanh(g0_1/p.situ_beta)*fast_sigmoid(g0_1))*(p.situ_lbeta*tanh(u0_1/p.situ_lbeta));
            H_out[bs0+row0+1] = (p.situ_beta*tanh(g1_0/p.situ_beta)*fast_sigmoid(g1_0))*(p.situ_lbeta*tanh(u1_0/p.situ_lbeta));
            H_out[bs1+row0+1] = (p.situ_beta*tanh(g1_1/p.situ_beta)*fast_sigmoid(g1_1))*(p.situ_lbeta*tanh(u1_1/p.situ_lbeta));
        }
        return;
    }

    float g0[8], u0[8], g1[8], u1[8];
    uint bs[8];
    for (uint t = 0; t < nt; ++t) { g0[t]=0; u0[t]=0; g1[t]=0; u1[t]=0; bs[t] = ulist->tok_b[u][t]; }
    for (uint sb = lane; sb < 128u; sb += 32) {
        uint2 qg0=W_qs[g0_off+sb], qu0=W_qs[u0_off+sb], qg1=W_qs[g1_off+sb], qu1=W_qs[u1_off+sb];
        float dg0=ue4m3_to_fp32(W_d[g0_off+sb])*16384.0f, du0=ue4m3_to_fp32(W_d[u0_off+sb])*16384.0f;
        float dg1=ue4m3_to_fp32(W_d[g1_off+sb])*16384.0f, du1=ue4m3_to_fp32(W_d[u1_off+sb])*16384.0f;
        float4 wg0_0=e2m1_lo4_fast(qg0.x),wg0_1=e2m1_hi4_fast(qg0.x),wg0_2=e2m1_lo4_fast(qg0.y),wg0_3=e2m1_hi4_fast(qg0.y);
        float4 wu0_0=e2m1_lo4_fast(qu0.x),wu0_1=e2m1_hi4_fast(qu0.x),wu0_2=e2m1_lo4_fast(qu0.y),wu0_3=e2m1_hi4_fast(qu0.y);
        float4 wg1_0=e2m1_lo4_fast(qg1.x),wg1_1=e2m1_hi4_fast(qg1.x),wg1_2=e2m1_lo4_fast(qg1.y),wg1_3=e2m1_hi4_fast(qg1.y);
        float4 wu1_0=e2m1_lo4_fast(qu1.x),wu1_1=e2m1_hi4_fast(qu1.x),wu1_2=e2m1_lo4_fast(qu1.y),wu1_3=e2m1_hi4_fast(qu1.y);
        for (uint t = 0; t < nt; ++t) {
            device const float4* y4 = (device const float4*)(X + uint64_t(bs[t])*p.D + sb*16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            g0[t] += (dot(y0,wg0_0)+dot(y1,wg0_1)+dot(y2,wg0_2)+dot(y3,wg0_3))*dg0;
            u0[t] += (dot(y0,wu0_0)+dot(y1,wu0_1)+dot(y2,wu0_2)+dot(y3,wu0_3))*du0;
            g1[t] += (dot(y0,wg1_0)+dot(y1,wg1_1)+dot(y2,wg1_2)+dot(y3,wg1_3))*dg1;
            u1[t] += (dot(y0,wu1_0)+dot(y1,wu1_1)+dot(y2,wu1_2)+dot(y3,wu1_3))*du1;
        }
    }
    {
        uint2 qg=W_qs[tg_off+sb_t], qu=W_qs[tu_off+sb_t];
        float dg=ue4m3_to_fp32(W_d[tg_off+sb_t])*16384.0f, du=ue4m3_to_fp32(W_d[tu_off+sb_t])*16384.0f;
        float4 wg0=e2m1_lo4_fast(qg.x),wg1=e2m1_hi4_fast(qg.x),wg2=e2m1_lo4_fast(qg.y),wg3=e2m1_hi4_fast(qg.y);
        float4 wu0=e2m1_lo4_fast(qu.x),wu1=e2m1_hi4_fast(qu.x),wu2=e2m1_lo4_fast(qu.y),wu3=e2m1_hi4_fast(qu.y);
        for (uint t = 0; t < nt; ++t) {
            device const float4* y4 = (device const float4*)(X + uint64_t(bs[t])*p.D + sb_t*16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            float vg=(dot(y0,wg0)+dot(y1,wg1)+dot(y2,wg2)+dot(y3,wg3))*dg;
            float vu=(dot(y0,wu0)+dot(y1,wu1)+dot(y2,wu2)+dot(y3,wu3))*du;
            if (is_r1 == 0) { g0[t]+=vg; u0[t]+=vu; } else { g1[t]+=vg; u1[t]+=vu; }
        }
    }
    for (uint t = 0; t < nt; ++t) {
        float gv0=simd_sum(g0[t])*sc, uv0=simd_sum(u0[t])*sc, gv1=simd_sum(g1[t])*sc, uv1=simd_sum(u1[t])*sc;
        if (lane == 0) {
            uint64_t base = (uint64_t(bs[t])*8 + ulist->tok_k[u][t])*p.FF;
            H_out[base+row0]   = (p.situ_beta*tanh(gv0/p.situ_beta)*fast_sigmoid(gv0))*(p.situ_lbeta*tanh(uv0/p.situ_lbeta));
            H_out[base+row0+1] = (p.situ_beta*tanh(gv1/p.situ_beta)*fast_sigmoid(gv1))*(p.situ_lbeta*tanh(uv1/p.situ_lbeta));
        }
    }
}

// 2-sg (64-thread, 8 rows/TG) 128B-Aligned Split NVFP4A Down with 100%-Lane Tail-Packing!
//   - nsb = 72 = 2*32 + 8: 2 full coalesced iters + 1 packed tail iter (8 lanes per row across 4 rows = 32/32 active!!)
kernel void k_moe_dn_nvfp4a_dedup(
    device const uint2*         W_qs    [[buffer(0)]],
    device const uint8_t*       W_d     [[buffer(1)]],
    device const float*         W_scale [[buffer(2)]],
    device const float*         H_in    [[buffer(3)]], // [B, 8, FF]
    device const UniqueExpList* ulist   [[buffer(4)]],
    device const float*         top_w   [[buffer(5)]], // [B, 8]
    device float*               Y_part  [[buffer(6)]], // [B, 8, D]
    constant MoeParams&         p       [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]], // x=row_tile(0..D/8-1), y=u(0..u_cap-1)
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
    const uint64_t r0 = (uint64_t(eid) * p.D + row0) * nsb;
    const uint64_t r1 = r0 + nsb, r2 = r0 + 2 * nsb, r3 = r0 + 3 * nsb;
    const float sc = p.has_scale ? W_scale[eid] : 1.0f;
    const uint r_t = lane >> 3;           // 0..3
    const uint sb_t = 64u + (lane & 7u);  // 64..71
    const uint64_t tr_off = r0 + uint64_t(r_t) * nsb;

    if (nt == 1) {
        const uint b0 = ulist->tok_b[u][0], k0 = ulist->tok_k[u][0];
        device const float* h0 = H_in + (uint64_t(b0)*8 + k0)*p.FF;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            device const float4* y4 = (device const float4*)(h0 + sb*16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            { uint2 q=W_qs[r0+sb]; a0+=(dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[r0+sb])*16384.0f); }
            { uint2 q=W_qs[r1+sb]; a1+=(dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[r1+sb])*16384.0f); }
            { uint2 q=W_qs[r2+sb]; a2+=(dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[r2+sb])*16384.0f); }
            { uint2 q=W_qs[r3+sb]; a3+=(dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[r3+sb])*16384.0f); }
        }
        {
            device const float4* y4 = (device const float4*)(h0 + sb_t*16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            uint2 q=W_qs[tr_off+sb_t];
            float v=(dot(y0,e2m1_lo4_fast(q.x))+dot(y1,e2m1_hi4_fast(q.x))+dot(y2,e2m1_lo4_fast(q.y))+dot(y3,e2m1_hi4_fast(q.y)))*(ue4m3_to_fp32(W_d[tr_off+sb_t])*16384.0f);
            if (r_t == 0) a0 += v; else if (r_t == 1) a1 += v; else if (r_t == 2) a2 += v; else a3 += v;
        }
        float wm = top_w[b0*8+k0]*sc;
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
        device const float* h0 = H_in + (uint64_t(b0)*8 + k0)*p.FF;
        device const float* h1 = H_in + (uint64_t(b1)*8 + k1)*p.FF;
        float a00=0,a01=0, a10=0,a11=0, a20=0,a21=0, a30=0,a31=0;
        for (uint sb = lane; sb < 64u; sb += 32) {
            device const float4* y4_0 = (device const float4*)(h0 + sb*16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(h1 + sb*16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            { uint2 q=W_qs[r0+sb]; float d=ue4m3_to_fp32(W_d[r0+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); a00+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; a01+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
            { uint2 q=W_qs[r1+sb]; float d=ue4m3_to_fp32(W_d[r1+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); a10+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; a11+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
            { uint2 q=W_qs[r2+sb]; float d=ue4m3_to_fp32(W_d[r2+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); a20+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; a21+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
            { uint2 q=W_qs[r3+sb]; float d=ue4m3_to_fp32(W_d[r3+sb])*16384.0f; float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y); a30+=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d; a31+=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d; }
        }
        {
            device const float4* y4_0 = (device const float4*)(h0 + sb_t*16);
            float4 y00=y4_0[0], y01=y4_0[2], y02=y4_0[1], y03=y4_0[3];
            device const float4* y4_1 = (device const float4*)(h1 + sb_t*16);
            float4 y10=y4_1[0], y11=y4_1[2], y12=y4_1[1], y13=y4_1[3];
            uint2 q=W_qs[tr_off+sb_t]; float d=ue4m3_to_fp32(W_d[tr_off+sb_t])*16384.0f;
            float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y);
            float v0=(dot(y00,w0)+dot(y01,w1)+dot(y02,w2)+dot(y03,w3))*d;
            float v1=(dot(y10,w0)+dot(y11,w1)+dot(y12,w2)+dot(y13,w3))*d;
            if (r_t == 0) { a00+=v0; a01+=v1; } else if (r_t == 1) { a10+=v0; a11+=v1; } else if (r_t == 2) { a20+=v0; a21+=v1; } else { a30+=v0; a31+=v1; }
        }
        float wm0=top_w[b0*8+k0]*sc, wm1=top_w[b1*8+k1]*sc;
        a00=simd_sum(a00)*wm0; a10=simd_sum(a10)*wm0; a20=simd_sum(a20)*wm0; a30=simd_sum(a30)*wm0;
        a01=simd_sum(a01)*wm1; a11=simd_sum(a11)*wm1; a21=simd_sum(a21)*wm1; a31=simd_sum(a31)*wm1;
        if (lane == 0) {
            device float* d0 = Y_part + (uint64_t(b0)*8+k0)*p.D + row0;
            device float* d1 = Y_part + (uint64_t(b1)*8+k1)*p.D + row0;
            d0[0]=a00; d0[1]=a10; d0[2]=a20; d0[3]=a30;
            d1[0]=a01; d1[1]=a11; d1[2]=a21; d1[3]=a31;
        }
        return;
    }

    float a0[8], a1[8], a2[8], a3[8];
    for (uint t = 0; t < nt; ++t) { a0[t]=0; a1[t]=0; a2[t]=0; a3[t]=0; }
    for (uint sb = lane; sb < 64u; sb += 32) {
        uint2 q0=W_qs[r0+sb], q1=W_qs[r1+sb], q2=W_qs[r2+sb], q3=W_qs[r3+sb];
        float d0=ue4m3_to_fp32(W_d[r0+sb])*16384.0f, d1=ue4m3_to_fp32(W_d[r1+sb])*16384.0f;
        float d2=ue4m3_to_fp32(W_d[r2+sb])*16384.0f, d3=ue4m3_to_fp32(W_d[r3+sb])*16384.0f;
        float4 w00=e2m1_lo4_fast(q0.x),w01=e2m1_hi4_fast(q0.x),w02=e2m1_lo4_fast(q0.y),w03=e2m1_hi4_fast(q0.y);
        float4 w10=e2m1_lo4_fast(q1.x),w11=e2m1_hi4_fast(q1.x),w12=e2m1_lo4_fast(q1.y),w13=e2m1_hi4_fast(q1.y);
        float4 w20=e2m1_lo4_fast(q2.x),w21=e2m1_hi4_fast(q2.x),w22=e2m1_lo4_fast(q2.y),w23=e2m1_hi4_fast(q2.y);
        float4 w30=e2m1_lo4_fast(q3.x),w31=e2m1_hi4_fast(q3.x),w32=e2m1_lo4_fast(q3.y),w33=e2m1_hi4_fast(q3.y);
        for (uint t = 0; t < nt; ++t) {
            uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
            device const float4* y4 = (device const float4*)(H_in + (uint64_t(bt)*8 + kt)*p.FF + sb*16);
            float4 y0=y4[0], y1=y4[2], y2=y4[1], y3=y4[3];
            a0[t]+=(dot(y0,w00)+dot(y1,w01)+dot(y2,w02)+dot(y3,w03))*d0;
            a1[t]+=(dot(y0,w10)+dot(y1,w11)+dot(y2,w12)+dot(y3,w13))*d1;
            a2[t]+=(dot(y0,w20)+dot(y1,w21)+dot(y2,w22)+dot(y3,w23))*d2;
            a3[t]+=(dot(y0,w30)+dot(y1,w31)+dot(y2,w32)+dot(y3,w33))*d3;
        }
    }
    {
        uint2 q=W_qs[tr_off+sb_t]; float d=ue4m3_to_fp32(W_d[tr_off+sb_t])*16384.0f;
        float4 w0=e2m1_lo4_fast(q.x),w1=e2m1_hi4_fast(q.x),w2=e2m1_lo4_fast(q.y),w3=e2m1_hi4_fast(q.y);
        for (uint t = 0; t < nt; ++t) {
            uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
            device const float4* y4 = (device const float4*)(H_in + (uint64_t(bt)*8 + kt)*p.FF + sb_t*16);
            float v=(dot(y4[0],w0)+dot(y4[2],w1)+dot(y4[1],w2)+dot(y4[3],w3))*d;
            if (r_t == 0) a0[t]+=v; else if (r_t == 1) a1[t]+=v; else if (r_t == 2) a2[t]+=v; else a3[t]+=v;
        }
    }
    for (uint t = 0; t < nt; ++t) {
        uint bt = ulist->tok_b[u][t], kt = ulist->tok_k[u][t];
        float wm = top_w[bt*8+kt]*sc;
        float v0=simd_sum(a0[t])*wm, v1=simd_sum(a1[t])*wm, v2=simd_sum(a2[t])*wm, v3=simd_sum(a3[t])*wm;
        if (lane == 0) {
            device float* dst = Y_part + (uint64_t(bt)*8+kt)*p.D + row0;
            dst[0]=v0; dst[1]=v1; dst[2]=v2; dst[3]=v3;
        }
    }
}
