#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

#include "gguf.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace inkling;

struct MixParams { uint32_t D, n_src, n_q, B, apply_norm; float eps; };
struct GemvParams { uint32_t M, K, B; };
struct ConvParams { uint32_t C, B, has_dyn, n_heads; float out_scale; uint32_t branch_b_start = 0; };
struct QKVRParams { uint32_t B, pos0, is_swa, kv_capacity; float qk_clip, rel_clip, eps, log_floor, log_alpha; uint32_t branch_b_start = 0; };
struct AttnParams { uint32_t pos0, is_swa, swa_window, kv_capacity, rel_extent; float kq_scale; uint32_t branch_b_start = 0; };
struct SplitAttnParams { uint32_t pos0, is_swa, swa_window, kv_capacity, rel_extent, n_splits; float kq_scale; uint32_t branch_b_start = 0; };
struct SampleParams { float inv_temp; uint32_t seed, pos0, branch_b_start; };  // see sample_score in v8_kernels.metal
struct MoeParams  { uint32_t D, FF, has_scale, top_k; float situ_beta, situ_lbeta; };
struct DSparkRopeParams { uint32_t pos0, n_heads, kv_cap, is_swa, store_cache; float freq_base; };
struct DSparkAttnParams { uint32_t pos_anchor, B, is_swa, swa_window, kv_cap; float kq_scale; };

struct MultiLoopOffs {
    uint64_t down_off[3];
    uint64_t gain_off[3];
    uint64_t forg_off[3];
    uint32_t D, B, same_c;
};

struct MultiLoopQ4AOffs {
    uint64_t down_blk[3];
    uint64_t gain_blk[3];
    uint64_t forg_blk[3];
    uint32_t D, B, same_c, sep_w;
    float    eps;
};

struct MegaQKVRParams {
    uint32_t B, pos0, is_swa, kv_capacity, save_his;
    float qk_clip, rel_clip, eps, log_floor, log_alpha, kv_scale;
    uint32_t branch_b_start = 0;
};

struct TreeCompactParams {
    uint32_t pos0, src_b, count, is_swa, kv_cap;
};

struct DSparkQKVParams {
    uint64_t q_blk, k_blk, v_blk;
    uint32_t Mq, Mk, Mv, K;
};

struct Q2QuantParams {
    uint64_t n_blocks;
    uint64_t blocks_per_exp;
    uint32_t has_scale;
    uint32_t d_shift;
};

struct VisPatchParams { uint32_t H_orig, W_orig, H_pad, W_pad, gh, gw; };
struct VisGemmParams  { uint32_t N, M, K, has_bias, mode; };
struct VisRopeParams  { uint32_t N, gh, gw; float inv_sqrt_hd; };
struct VisAttnParams  { uint32_t N, H; };
struct VisMergeParams { uint32_t gh, gw, mh, mw; };
struct VisQKVParams   { uint64_t wq_off, bq_off, wk_off, bk_off, wv_off, bv_off; uint32_t N; };

struct QKVFusedParams {
    uint64_t w_off[8];
    uint32_t m_end[8];
    uint32_t x_idx[8];
    uint32_t y_off[8];
    uint32_t n_mats, K, B;
};

struct UniqueExpList {
    uint32_t n_unique;
    uint32_t gu_grid[3];
    uint32_t dn_grid[3];
    int32_t  eids[64];
    uint8_t  ntoks[64];
    uint8_t  tok_b[64][8];
    uint8_t  tok_k[64][8];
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

struct TensorRef { uint64_t offset = 0; uint64_t n_elem = 0; uint64_t q4a_blk = 0; uint64_t q2_blk = 0; uint32_t type = 0; bool valid = false; bool has_q4a = false; bool has_q2 = false; };

struct PoolRouterParams {
    uint32_t B, top_k, pool_u, gu_x, dn_x;
    float w_scale;
};

struct V12RouterParams {
    uint32_t B, top_k, draft_k, mode;
    float w_scale, mass_thresh;
};

struct PhysLayer {
    bool is_swa = true;
    TensorRef attn_res_query, ffn_res_query, attn_norm;
    TensorRef attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm;
    id<MTLBuffer> packed_qkv_norms = nil;
    TensorRef wq, wk, wv, wo, wgate, wrel, wsink;
    TensorRef q_clip, r_clip, rel_bias;
    TensorRef k_conv, v_conv, attn_post_conv, ffn_post_conv;
    TensorRef k_conv_proj, v_conv_proj;
    TensorRef ffn_norm, ffn_gate_inp, exp_probs_b;
    TensorRef ffn_gate_up_exps, ffn_down_exps;
    TensorRef ffn_gate_up_scale, ffn_down_scale;
    // v9 Metal-native Q2_LM MoE buffers (optional)
    id<MTLBuffer> moe_gu_q2_qs = nil, moe_gu_q2_d = nil;
    id<MTLBuffer> moe_dn_q2_qs = nil, moe_dn_q2_d = nil;
    uint32_t moe_q2_dshift = 0;
    bool has_moe_q2 = false;
    // v13 Metal-native 3-bit NormalFloat NF3_S16 MoE buffers (optional, 3.50 bpw, 16.33 dB SQNR)
    id<MTLBuffer> moe_gu_nf3_q2 = nil, moe_gu_nf3_q1 = nil, moe_gu_nf3_d = nil;
    id<MTLBuffer> moe_dn_nf3_q2 = nil, moe_dn_nf3_q1 = nil, moe_dn_nf3_d = nil;
    bool has_moe_nf3 = false;
    // v14.3 100% Bit-Exact 128B-Aligned Split NVFP4A (Gate/Up Interleaved)
    id<MTLBuffer> moe_gu_a_qs = nil, moe_gu_a_d = nil;
    id<MTLBuffer> moe_dn_a_qs = nil, moe_dn_a_d = nil;
    bool has_nvfp4a = false;
    // v15.0 Hadamard-Rotated Universal Vector-Quantized MoE (VQ4=2.50bpw/11.5dB, VQ3=3.08bpw/15.6dB)
    id<MTLBuffer> moe_gu_vq_idx = nil, moe_gu_vq_meta = nil, moe_gu_vq_d = nil;
    id<MTLBuffer> moe_dn_vq_idx = nil, moe_dn_vq_meta = nil, moe_dn_vq_d = nil;
    uint32_t moe_vq_mode = 0; // 0=none, 1=VQ4, 2=VQ3
};

struct LoopLayer {
    id<MTLBuffer> msg_query = nil;
    TensorRef down[4], gain[4], forget[4];
};

struct DSparkLayer {
    bool is_swa = true;
    TensorRef attn_norm, dflare_norm, ffn_norm;
    TensorRef wq, wk, wv, wo, wk_ctx, wv_ctx;
    TensorRef q_norm, k_norm, k_ctx_norm;
    TensorRef ffn_gate, ffn_up, ffn_down;
};

struct VisBlock {
    TensorRef ln1_w, ln1_b, ln2_w, ln2_b;
    TensorRef ls1_w, ls2_w;
    TensorRef wq, bq, wk, bk, wv, bv, wo, bo;
    TensorRef ffn_up_w, ffn_up_b, ffn_dn_w, ffn_dn_b;
};

class InklingMetal4Engine {
public:
    static constexpr uint32_t D = 2304, H = 24, HKV = 8, HD = 128, D_REL = 16;
    static constexpr uint32_t REL_EXT = 1024, SWA_WIN = 1024;
    static constexpr uint32_t N_PHYS = 24, CORE_START = 6, CORE_END = 18, N_PASSES = 3, N_SLOTS = 48;
    static constexpr uint32_t FF_EXP = 1152, V_UNPAD = 200058, MAX_B = 8, PREF_MAX_B = 640;
    static constexpr uint32_t DS_LAYERS = 3, DS_FF = 9216;

    GGUFFile gguf, ds_gguf, vis_gguf;
    bool has_dspark = false;
    bool has_vision = false;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> weightsBuf = nil, dsWeightsBuf = nil, visWeightsBuf = nil;
    id<MTLBuffer> q4aQsBuf = nil, q4aDBuf = nil;
    id<MTLBuffer> attnQ2QsBuf = nil, attnQ2DBuf = nil;
    id<MTLBuffer> dsQ4aQsBuf = nil, dsQ4aDBuf = nil;
    id<MTLBuffer> dsQ2QsBuf = nil, dsQ2DBuf = nil;
    id<MTLBuffer> ds_W_out_q4a_qs = nil, ds_W_out_q4a_d = nil;
    id<MTLBuffer> ds_W_out_q2_qs = nil, ds_W_out_q2_d = nil;
    id<MTLBuffer> lm_q2_qs = nil, lm_q2_d = nil;

    // Target pipelines
    id<MTLComputePipelineState> p_embed_bf16, p_embed_q8;
    id<MTLComputePipelineState> p_mix, p_mix_dual, p_rms_multi;
    id<MTLComputePipelineState> p_repack_q4a, p_q8_to_q4a, p_bf16_to_q4a, p_q4a_to_q2s32;
    id<MTLComputePipelineState> p_q_nvfp4_q2, p_q_q4a_q2;
    id<MTLComputePipelineState> p_moe_gu_q2, p_moe_dn_par_q2, p_moe_gu_dedup_q2, p_moe_dn_dedup_q2;
    id<MTLComputePipelineState> p_qkv_b1_q2, p_qkv_fc_q2[9], p_gemv_q2_b1, p_gemv_q2_fc[9];
    id<MTLComputePipelineState> p_loop_prep, p_loop_dn_bf16, p_loop_dn_q8, p_loop_dn_q4, p_loop_dn_q4a;
    id<MTLComputePipelineState> p_loop_dn_q4a_fc[17], p_loop_ap_q4a_fc[17];
    id<MTLComputePipelineState> p_loop_ap_bf16, p_loop_ap_q8, p_loop_ap_q4, p_loop_ap_norm_q4a;
    id<MTLComputePipelineState> p_rollback_conv;
    id<MTLComputePipelineState> p_qkv_b1_bf16, p_qkv_b1_q8, p_qkv_b1_q4, p_qkv_b1_q4a;
    id<MTLComputePipelineState> p_qkv_fc_bf16[9], p_qkv_fc_q8[9], p_qkv_fc_q4[9], p_qkv_fc_q4a[17];
    id<MTLComputePipelineState> p_gemv_fc_bf16[9], p_gemv_fc_q8[9], p_gemv_fc_q4[9], p_gemv_q4a_fc[17];
    id<MTLComputePipelineState> p_gemv_bf16_b1, p_gemv_q8_b1, p_gemv_q4_b1, p_gemv_q4a_b1;
    id<MTLComputePipelineState> p_conv, p_conv_spec, p_qkvr, p_mega_qkvr, p_attn, p_attn_split, p_attn_red;
    id<MTLComputePipelineState> p_router1, p_router_topk, p_router_pool_topk, p_router_asym_topk, p_router_v12;
    id<MTLComputePipelineState> p_add_rms_multi;
    id<MTLComputePipelineState> p_moe_gu_nvfp4, p_moe_dn_nvfp4, p_moe_dn_par_nvfp4, p_moe_gu_bf16, p_moe_dn_bf16;
    id<MTLComputePipelineState> p_moe_uniq, p_moe_gu_dedup_nvfp4, p_moe_dn_dedup_nvfp4, p_moe_gu_dedup_nvfp4_v12, p_moe_dn_dedup_nvfp4_v12, p_moe_red8, p_moe_red8_masked;
    id<MTLComputePipelineState> p_q_nvfp4_nf3, p_moe_gu_nf3_b1, p_moe_dn_par_nf3_b1, p_moe_gu_dedup_nf3, p_moe_dn_dedup_nf3;
    id<MTLComputePipelineState> p_repack_nvfp4a_gu, p_repack_nvfp4a_dn, p_moe_gu_nvfp4a_dedup, p_moe_dn_nvfp4a_dedup;
    id<MTLComputePipelineState> p_gemm_q8_0_nax, p_fused_qkv_q8_0_nax;
    id<MTLComputePipelineState> p_f32_to_f16, p_gemm_q4a_nax, p_fused_qkv_q4a_nax, p_loop_dn_q4a_prefill, p_loop_dn_q4a_nax, p_loop_ap_q4a_nax;
    id<MTLComputePipelineState> p_moe_prefill_group, p_moe_gather_x_half, p_moe_gu_nvfp4a_prefill, p_moe_dn_nvfp4a_prefill, p_moe_red8_packed, p_flash_attn_prefill;
    id<MTLComputePipelineState> p_shortconv_prefill, p_shortconv_save, p_mega_qkvr_prefill, p_mega_qkvr_save;
    // v17 Native Metal 4.0 NAX Vision pipelines
    id<MTLComputePipelineState> p_vis_extract_patches, p_vis_pos_cls_preln, p_vis_layernorm_f16;
    id<MTLComputePipelineState> p_vis_gemm_f16_nax, p_vis_qkv_fused_nax, p_vis_rope_qkv_pack, p_vis_flash_attn_nax, p_vis_spatial_merge_h;
    id<MTLComputePipelineState> p_scatter_img_embeds;
    id<MTLComputePipelineState> p_fwht64, p_fwht64_masked, p_q_nvfp4_vq4, p_q_nvfp4_q2s32, p_q_nvfp4_q2s16, p_q_nvfp4_vq3, p_moe_gu_vq4, p_moe_dn_vq4, p_moe_gu_vq3, p_moe_dn_vq3;
    id<MTLComputePipelineState> p_compact_tree_kv, p_compact_tfeats;
    id<MTLComputePipelineState> p_lm_q4, p_lm_q4a_b1, p_lm_q8, p_lm_bf16, p_argmax2, p_argmax2_val, p_copy;
    id<MTLComputePipelineState> p_eval_draft_q4a, p_eval_draft_q8, p_eval_draft_bf16, p_eval_draft_q2s16;
    id<MTLComputePipelineState> p_lm_fc_q4[9], p_lm_q4a_fc[17], p_lm_q2s16_fc[9], p_lm_fc_q8[9], p_lm_fc_bf16[9];

    // DSpark pipelines
    id<MTLComputePipelineState> p_ds_mix, p_ds_rope, p_ds_attn, p_swiglu, p_add_ip, p_ds_mask;
    id<MTLComputePipelineState> p_ds_attn_split, p_ds_attn_combine;
    static constexpr uint32_t DS_ATTN_SPLIT_MIN = 1024, DS_ATTN_MAX_CHUNKS = 64, DS_ATTN_PART_STRIDE = 132;
    id<MTLBuffer> ds_attn_part;
    id<MTLComputePipelineState> p_ds_qkv_q4a_fc, p_ds_ffn_gu_q4a_fc;
    id<MTLComputePipelineState> p_ds_qkv_q2_mma128, p_ds_ffn_gu_q2_mma128, p_gemm_q2s32_mma128[9], p_ds_base_q2_mma128[8];
    id<MTLComputePipelineState> p_fold_q8, p_fold_q4, p_fold_bf16, p_q8_to_q4, p_bf16_to_q4;
    id<MTLComputePipelineState> p_ds_base_fc_q8[8], p_ds_base_fc_q4[8], p_ds_base_q4a_fc[8], p_ds_base_fc_bf16[8];
    id<MTLComputePipelineState> p_ds_rnn_pack, p_ds_rnn_proj, p_ds_fold_am1, p_ds_fold_am2;

    TensorRef tok_embd, tok_norm, output_w, output_norm, output_res_query;
    PhysLayer layers[N_PHYS];
    LoopLayer loops[CORE_END - CORE_START];

    // DSpark tensors
    TensorRef ds_fuse, ds_norm, ds_mask_embd, ds_out_norm;
    TensorRef ds_hidden_out, ds_hidden_out_b, ds_joint_w, ds_joint_b, ds_markov_w1;
    DSparkLayer ds_layers[DS_LAYERS];

    // Vision (mmproj) tensors & reusable GPU scratch
    static constexpr uint32_t VIS_D = 1024, VIS_FF = 4096, VIS_H = 16, VIS_HD = 64, VIS_LAYERS = 23, VIS_PATCH = 20, VIS_MERGE = 2;
    TensorRef vis_cls_emb, vis_cls_pos, vis_patch_w, vis_pos_emb, vis_pre_ln_w, vis_pre_ln_b, vis_mm1_w, vis_mm2_w;
    VisBlock vis_blks[VIS_LAYERS];
    uint32_t vis_cap_n = 0, vis_cap_rgb = 0;
    id<MTLBuffer> vis_b_rgb, vis_b_patches_h, vis_b_patch_out, vis_b_x, vis_b_x2, vis_b_x_h;
    id<MTLBuffer> vis_b_q, vis_b_k, vis_b_v, vis_b_qh, vis_b_kh, vis_b_vh, vis_b_ao_h, vis_b_ffn_h, vis_b_merge_h, vis_b_m1_h, vis_b_out;
    id<MTLBuffer> b_img_slot_map;

    uint32_t full_ctx = 4096, swa_cap = 1792;
    id<MTLBuffer> k_cache[N_SLOTS], v_cache[N_SLOTS];
    id<MTLBuffer> b_conv_k_all, b_conv_v_all, b_conv_attn_all, b_conv_mlp_all;
    id<MTLBuffer> b_conv_k_his_all, b_conv_v_his_all, b_conv_attn_his_all, b_conv_mlp_his_all;

    // Target scratch
    id<MTLBuffer> b_tokens, b_cur, b_inpSA, b_prelude, b_bank, b_bank_out;
    id<MTLBuffer> b_blocks, b_mix_out, b_mix_norm, b_ctrl_out, b_msgs, b_msgs_norm;
    id<MTLBuffer> b_q, b_q_h, b_k, b_v, b_k_c, b_v_c, b_r, b_sink, b_gate, b_dyn_k, b_dyn_v, b_attn_o, b_wo;
    id<MTLBuffer> b_ap_m, b_ap_l, b_ap_o;
    id<MTLBuffer> b_ffn_inp, b_ffn_x, b_ffn_x_h, b_pref_x_h, b_moe_x_pack, b_router_p, b_router_s, b_top_ids, b_top_w, b_moe_h, b_moe_h_h, b_moe_y, b_moe_ypart, b_ulist, b_moe_pgroup;
    id<MTLBuffer> b_loop_packed, b_loop_gate;
    id<MTLBuffer> b_pval, b_pid, b_tok_out, b_max_val, b_draft_val, b_dummy;

    // DSpark buffers
    id<MTLBuffer> b_tfeats;          // [4, MAX_B, D] target hidden states at visits [5,23,41,48]
    id<MTLBuffer> ds_k_cache[DS_LAYERS], ds_v_cache[DS_LAYERS];
    id<MTLBuffer> ds_b_ctx, ds_b_kctx, ds_b_vctx, ds_b_frnn_batch, ds_b_frnn;
    id<MTLBuffer> ds_b_x, ds_b_xn, ds_b_q, ds_b_k, ds_b_v, ds_b_ao, ds_b_wo, ds_b_g, ds_b_u, ds_b_h, ds_b_dn;
    id<MTLBuffer> ds_M_q4;           // [V_UNPAD, 8] block_q4_0 = 28.8 MB (SLC resident!)
    id<MTLBuffer> ds_W_out_q4;       // [V_UNPAD, D/32] block_q4_0 = 259 MB (fast DSpark-only LM head!)
    id<MTLBuffer> ds_b_fold;         // [V_UNPAD] float
    id<MTLBuffer> ds_base_logits;    // [7, V_UNPAD] half
    id<MTLBuffer> ds_rnn_state, ds_rnn_state_saved, ds_rnn_joint_in, ds_rnn_latent, ds_draft_toks, ds_margins;
    id<MTLBuffer> ds_pval, ds_pid;

    uint32_t cur_pos = 0;
    uint32_t cfg_top_k = 8, cfg_top_k_core = 0, cfg_tk_p0 = 0, cfg_tk_p1 = 0, cfg_tk_p2 = 0, cfg_moe_pool = 0, cfg_moe_asym = 0, cfg_skip_p1_moe = 0;
    uint32_t cfg_moe_v12_mode = 0, cfg_moe_draft_k = 4;
    float    cfg_moe_mass_thresh = 0.85f;
    uint32_t cfg_n_passes = 3, cfg_n_draft = 4;
    float    cfg_tau = 0.0f, cfg_accept_delta = 0.0f, cfg_conf_boost = 0.0f;
    float    cfg_inv_temp = 0.0f;  // 0: greedy argmax; otherwise 1/T of Gumbel-max sampling in the LM head
    uint32_t cfg_seed = 0;
    float    cfg_tree_thresh = 0.0f, cfg_chain_thresh = 0.0f;
    uint32_t cfg_tree_b_k = 2;
    uint32_t cfg_pref_chunk = 640;
    bool     cfg_ngram = false, cfg_prefix_cache = true;
    bool     cfg_dspark_q2 = false, cfg_dspark_lm_q2 = false, cfg_lm_q2 = false;
    double   last_gpu_ms = 0.0;

    // Exact multi-turn prefix KV cache: full-attention KV caches are linear append-only,
    // so checkpointing only SWA ring buffers + short-conv states + ds_b_frnn (~180 MB)
    // enables bit-exact prefix rollback & reuse in ~1-2 ms!
    struct PrefixCkpt {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> swa_kv;
        std::vector<uint8_t> conv_state;
        std::vector<float>   ds_frnn;
        int32_t next_tok = 0;
        bool has_next_tok = false;
        bool dspark_synced = false;
        bool valid = false;
    };
    std::vector<int32_t> live_tokens;
    bool live_dspark_synced = false;
    PrefixCkpt ckpt_prompt; // End of previous prompt prefill (matches when client strips <think>)
    PrefixCkpt ckpt_sys;    // End of shared system/tool prefix (matches across different user queries)

    TensorRef refFrom(const GGUFFile& g, const std::string& name, bool required = true) {
        TensorRef tr;
        if (!g.has_tensor(name)) {
            if (required) throw std::runtime_error("Missing tensor: " + name);
            return tr;
        }
        const auto& ti = g.get_tensor(name);
        tr.offset = ti.abs_offset;
        tr.n_elem = ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3];
        tr.type = ti.type; tr.valid = true;
        return tr;
    }

    id<MTLComputePipelineState> makePSO(id<MTLLibrary> lib, NSString* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) throw std::runtime_error(std::string("Missing kernel: ") + name.UTF8String);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) throw std::runtime_error(std::string("PSO error: ") + (err.localizedDescription.UTF8String ?: "unknown Metal error"));
        return pso;
    }

    id<MTLComputePipelineState> makePSOFC(id<MTLLibrary> lib, NSString* name, uint32_t fc_b) {
        NSError* err = nil;
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&fc_b type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
        if (!fn) throw std::runtime_error(std::string("Missing FC kernel: ") + name.UTF8String + ": " + (err ? err.localizedDescription.UTF8String : ""));
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) throw std::runtime_error(std::string("PSO FC error: ") + (err.localizedDescription.UTF8String ?: "unknown Metal error"));
        return pso;
    }

    id<MTLBuffer> allocBuf(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
        std::memset(b.contents, 0, b.length);
        return b;
    }

    void init(const std::string& gguf_path, const std::string& dspark_path,
              const std::string& metal_path, const std::string& ds_metal_path, uint32_t max_ctx = 4096) {
        auto t0 = std::chrono::high_resolution_clock::now();
        full_ctx = max_ctx;
        gguf.open(gguf_path, false);

        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("No default Metal device is available");
        queue = [dev newCommandQueue];
        size_t aligned_len = (gguf.file_size + 16383ULL) & ~16383ULL;
        weightsBuf = [dev newBufferWithBytesNoCopy:gguf.base length:aligned_len options:MTLResourceStorageModeShared deallocator:nil];

        // Concatenate kernels.metal + dspark_kernels.metal + v8 + v9 + v10 + v11 + v12 + v15_vq (Metal 3.x)
        // Compile v16_prefill_kernels.metal separately with Metal 4.0 (mpp::tensor_ops::matmul2d Neural Accelerators!)
        std::string v8_path = "engine/v8_kernels.metal", v9_path = "engine/v9_kernels.metal", v10_path = "engine/v10_kernels.metal", v11_path = "engine/v11_kernels.metal", v12_path = "engine/v12_kernels.metal";
        std::string v15t_path = "engine/v15_vq_tables.metal", v15k_path = "engine/v15_vq_kernels.metal", v15d_path = "engine/v15_fast_dense.metal";
        std::string v16p_path = "engine/v16_prefill_kernels.metal";
        std::string v17v_path = "engine/v17_vision_kernels.metal";
        auto slash = metal_path.find_last_of('/');
        if (slash != std::string::npos) {
            std::string dir = metal_path.substr(0, slash + 1);
            v8_path = dir + "v8_kernels.metal";
            v9_path = dir + "v9_kernels.metal";
            v10_path = dir + "v10_kernels.metal";
            v11_path = dir + "v11_kernels.metal";
            v12_path = dir + "v12_kernels.metal";
            v15t_path = dir + "v15_vq_tables.metal";
            v15k_path = dir + "v15_vq_kernels.metal";
            v15d_path = dir + "v15_fast_dense.metal";
            v16p_path = dir + "v16_prefill_kernels.metal";
            v17v_path = dir + "v17_vision_kernels.metal";
        }
        std::ifstream mf(metal_path), dmf(ds_metal_path), v8f(v8_path), v9f(v9_path), v10f(v10_path), v11f(v11_path), v12f(v12_path), v15tf(v15t_path), v15kf(v15k_path), v15df(v15d_path), v16pf(v16p_path), v17vf(v17v_path);
        if (!mf || !dmf || !v8f || !v9f || !v10f || !v11f || !v12f || !v15tf || !v15kf || !v15df || !v16pf || !v17vf) throw std::runtime_error("Cannot read Metal shader files (incl. v8..v17)");
        std::stringstream ss; ss << mf.rdbuf() << "\n" << dmf.rdbuf() << "\n" << v8f.rdbuf() << "\n" << v9f.rdbuf() << "\n" << v10f.rdbuf() << "\n" << v11f.rdbuf() << "\n" << v12f.rdbuf() << "\n" << v15tf.rdbuf() << "\n" << v15kf.rdbuf() << "\n" << v15df.rdbuf();
        NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) throw std::runtime_error(std::string("Metal compile error:\n") + (err.description.UTF8String ?: "unknown Metal error"));

        std::stringstream ss16; ss16 << v16pf.rdbuf();
        MTLCompileOptions* opts4 = [MTLCompileOptions new];
        opts4.languageVersion = MTLLanguageVersion4_0;
        opts4.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:ss16.str().c_str()] options:opts4 error:&err];
        if (!lib4) throw std::runtime_error(std::string("Metal 4.0 v16 compile error:\n") + (err.localizedDescription.UTF8String ?: "unknown Metal error"));

        std::stringstream ss17; ss17 << v17vf.rdbuf();
        id<MTLLibrary> lib4v = [dev newLibraryWithSource:[NSString stringWithUTF8String:ss17.str().c_str()] options:opts4 error:&err];
        if (!lib4v) throw std::runtime_error(std::string("Metal 4.0 v17 vision compile error:\n") + (err.localizedDescription.UTF8String ?: "unknown Metal error"));

        p_embed_bf16   = makePSO(lib, @"k_embed_norm_bf16");
        p_embed_q8     = makePSO(lib, @"k_embed_norm_q8_0");
        p_mix          = makePSO(lib, @"k_fused_attn_res_mix");
        p_mix_dual     = makePSO(lib, @"k_fused_attn_res_mix_dual");
        p_rms_multi    = makePSO(lib, @"k_rms_norm_multi");
        p_repack_q4a   = makePSO(lib, @"k_repack_q4_to_q4a");
        p_q8_to_q4a    = makePSO(lib, @"k_quantize_q8_to_q4a");
        p_bf16_to_q4a  = makePSO(lib, @"k_quantize_bf16_to_q4a");
        p_q4a_to_q2s32 = makePSO(lib, @"k_quantize_q4a_to_q2s32");
        p_q_nvfp4_q2   = makePSO(lib, @"k_quantize_nvfp4_to_q2");
        p_q_q4a_q2     = makePSO(lib, @"k_quantize_q4a_to_q2lm16");
        p_moe_gu_q2    = makePSO(lib, @"k_moe_gu_situ_q2");
        p_moe_dn_par_q2 = makePSO(lib, @"k_moe_dn_par_q2_v11");
        p_moe_gu_dedup_q2 = makePSO(lib, @"k_moe_gu_situ_dedup_q2_v11");
        p_moe_dn_dedup_q2 = makePSO(lib, @"k_moe_dn_dedup_q2_v11");
        p_qkv_b1_q2    = makePSO(lib, @"k_fused_qkv_b1_q2");
        p_gemv_q2_b1   = makePSO(lib, @"k_gemv_q2_b1");
        p_rollback_conv = makePSO(lib, @"k_rollback_conv_flat");
        for (uint32_t b = 1; b <= 8; ++b) {
            p_loop_dn_q4a_fc[b] = makePSOFC(lib, @"k_loop_down_q4a_fc", b);
            p_loop_ap_q4a_fc[b] = makePSO(lib, @"k_loop_apply_q4a_par");
        }
        for (uint32_t b = 2; b <= 8; ++b) {
            p_qkv_fc_q2[b]  = makePSOFC(lib, @"k_fused_qkv_q2_mma", b);
            p_gemv_q2_fc[b] = makePSOFC(lib, @"k_gemm_q2_mma", b);
            p_gemm_q2s32_mma128[b] = makePSOFC(lib, @"k_gemm_q2s32_mma128", b);
        }
        p_loop_prep    = makePSO(lib, @"k_loop_prep_norm_multi");
        p_loop_dn_bf16 = makePSO(lib, @"k_loop_down_multi_bf16");
        p_loop_dn_q8   = makePSO(lib, @"k_loop_down_multi_q8_0");
        p_loop_dn_q4   = makePSO(lib, @"k_loop_down_multi_q4_0");
        p_loop_dn_q4a  = makePSO(lib, @"k_loop_down_multi_q4a");
        p_loop_ap_bf16 = makePSO(lib, @"k_loop_apply_multi_bf16");
        p_loop_ap_q8   = makePSO(lib, @"k_loop_apply_multi_q8_0");
        p_loop_ap_q4   = makePSO(lib, @"k_loop_apply_multi_q4_0");
        p_loop_ap_norm_q4a = makePSO(lib, @"k_loop_apply_multi_q4a");
        p_qkv_b1_bf16  = makePSO(lib, @"k_fused_qkv_b1_bf16");
        p_qkv_b1_q8    = makePSO(lib, @"k_fused_qkv_b1_q8_0");
        p_qkv_b1_q4    = makePSO(lib, @"k_fused_qkv_b1_q4_0");
        p_qkv_b1_q4a   = makePSO(lib, @"k_fused_qkv_b1_q4a");
        p_gemv_bf16_b1 = makePSO(lib, @"k_gemv_bf16_b1");
        p_gemv_q8_b1   = makePSO(lib, @"k_gemv_q8_0_b1");
        p_gemv_q4_b1   = makePSO(lib, @"k_gemv_q4_0_b1");
        p_gemv_q4a_b1  = makePSO(lib, @"k_gemv_q4a_b1");
        p_add_rms_multi   = makePSO(lib, @"k_add_rms_multi");
        for (uint32_t b = 2; b <= 8; ++b) {
            p_gemv_fc_q8[b]   = makePSOFC(lib, @"k_gemv_q8_0_fc", b);
            p_gemv_fc_q4[b]   = makePSOFC(lib, @"k_gemv_q4_0_fc", b);
            p_gemv_q4a_fc[b]  = makePSOFC(lib, @"k_gemv_q4a_smemX256", b);
            p_gemv_fc_bf16[b] = makePSOFC(lib, @"k_gemv_bf16_fc", b);
            p_qkv_fc_q8[b]    = makePSOFC(lib, @"k_fused_qkv_batch_q8", b);
            p_qkv_fc_q4[b]    = makePSOFC(lib, @"k_fused_qkv_batch_q4", b);
            p_qkv_fc_q4a[b]   = makePSOFC(lib, @"k_fused_qkv_q4a_mma4sg", b);
            p_qkv_fc_bf16[b]  = makePSOFC(lib, @"k_fused_qkv_batch_bf16", b);
            p_lm_fc_q8[b]     = makePSOFC(lib, @"k_lm_head_batch_q8_fc", b);
            p_lm_fc_q4[b]     = makePSOFC(lib, @"k_lm_head_batch_q4_fc", b);
            p_lm_q4a_fc[b]    = makePSOFC(lib, @"k_lm_head_q4a_smemX256", b);
            p_lm_q2s16_fc[b]  = makePSOFC(lib, @"k_lm_head_q2s16_mma2sg", b);
            p_lm_fc_bf16[b]   = makePSOFC(lib, @"k_lm_head_batch_bf16_fc", b);
        }
        p_conv         = makePSO(lib, @"k_fused_shortconv");
        p_conv_spec    = makePSO(lib, @"k_fused_shortconv_spec");
        p_qkvr         = makePSO(lib, @"k_fused_qkvr_prep");
        p_mega_qkvr    = makePSO(lib, @"k_mega_kv_conv_qkvr");
        p_attn         = makePSO(lib, @"k_fused_attn_decode");
        p_attn_split   = makePSO(lib, @"k_fused_attn_split_gqa");
        p_attn_red     = makePSO(lib, @"k_attn_split_reduce");
        p_router1      = makePSO(lib, @"k_moe_router_stage1");
        p_router_topk  = makePSO(lib, @"k_moe_router_topk");
        p_router_pool_topk = makePSO(lib, @"k_moe_router_pool_topk");
        p_router_asym_topk = makePSO(lib, @"k_moe_router_asym_topk");
        p_router_v12       = makePSO(lib, @"k_moe_router_v12");
        p_moe_gu_nvfp4 = makePSO(lib, @"k_fused_moe_gate_up_situ_nvfp4");
        p_moe_dn_nvfp4 = makePSO(lib, @"k_fused_moe_down_reduce_nvfp4");
        p_moe_dn_par_nvfp4 = makePSO(lib, @"k_moe_dn_par_nvfp4");
        p_moe_gu_bf16  = makePSO(lib, @"k_fused_moe_gate_up_situ_bf16");
        p_moe_dn_bf16  = makePSO(lib, @"k_fused_moe_down_reduce_bf16");
        p_moe_uniq     = makePSO(lib, @"k_moe_build_unique");
        p_moe_gu_dedup_nvfp4 = makePSO(lib, @"k_moe_gu_situ_dedup_nvfp4");
        p_moe_dn_dedup_nvfp4 = makePSO(lib, @"k_moe_dn_dedup_nvfp4");
        p_moe_gu_dedup_nvfp4_v12 = makePSO(lib, @"k_moe_gu_situ_dedup_nvfp4_v12");
        p_moe_dn_dedup_nvfp4_v12 = makePSO(lib, @"k_moe_dn_dedup_nvfp4_v12");
        p_q_nvfp4_nf3        = makePSO(lib, @"k_quantize_nvfp4_to_nf3");
        p_moe_gu_nf3_b1      = makePSO(lib, @"k_moe_gu_situ_nf3_b1");
        p_moe_dn_par_nf3_b1  = makePSO(lib, @"k_moe_dn_par_nf3_b1");
        p_moe_gu_dedup_nf3   = makePSO(lib, @"k_moe_gu_situ_dedup_nf3");
        p_moe_dn_dedup_nf3   = makePSO(lib, @"k_moe_dn_dedup_nf3");
        p_repack_nvfp4a_gu   = makePSO(lib, @"k_repack_nvfp4a_gu");
        p_repack_nvfp4a_dn   = makePSO(lib, @"k_repack_nvfp4a_dn");
        p_moe_gu_nvfp4a_dedup = makePSO(lib, @"k_moe_gu_nvfp4a_dedup");
        p_moe_dn_nvfp4a_dedup = makePSO(lib, @"k_moe_dn_nvfp4a_dedup");
        p_fwht64             = makePSO(lib, @"k_fwht64_f16");
        p_fwht64_masked      = makePSO(lib, @"k_fwht64_f16_masked");
        p_q_nvfp4_vq4        = makePSO(lib, @"k_quant_nvfp4_to_q2lm");
        p_q_nvfp4_q2s32      = makePSO(lib, @"k_quant_nvfp4_to_q2s32");
        p_q_nvfp4_q2s16      = makePSO(lib, @"k_quant_nvfp4_to_q2s16");
        p_q_nvfp4_vq3        = makePSO(lib, @"k_quant_nvfp4_to_q3lm");
        p_moe_gu_vq4         = makePSO(lib, @"k_moe_gu_vq4_dedup");
        p_moe_dn_vq4         = makePSO(lib, @"k_moe_dn_vq4_dedup");
        p_moe_gu_vq3         = makePSO(lib, @"k_moe_gu_vq3_dedup");
        p_moe_dn_vq3         = makePSO(lib, @"k_moe_dn_vq3_dedup");
        p_compact_tree_kv    = makePSO(lib, @"k_compact_tree_kv");
        p_compact_tfeats     = makePSO(lib, @"k_compact_tfeats");
        p_f32_to_f16            = makePSO(lib4, @"k_f32_to_f16");
        p_gemm_q4a_nax          = makePSO(lib4, @"k_gemm_q4a_nax");
        p_fused_qkv_q4a_nax     = makePSO(lib4, @"k_fused_qkv_q4a_nax");
        p_gemm_q8_0_nax         = makePSO(lib4, @"k_gemm_q8_0_nax");
        p_fused_qkv_q8_0_nax    = makePSO(lib4, @"k_fused_qkv_q8_0_nax");
        p_loop_dn_q4a_prefill   = makePSO(lib4, @"k_loop_down_q4a_prefill");
        p_loop_dn_q4a_nax       = makePSO(lib4, @"k_loop_down_q4a_nax");
        p_loop_ap_q4a_nax       = makePSO(lib4, @"k_loop_apply_q4a_nax");
        p_moe_prefill_group     = makePSO(lib4, @"k_moe_prefill_group");
        p_moe_gather_x_half     = makePSO(lib4, @"k_moe_gather_x_half");
        p_moe_gu_nvfp4a_prefill = makePSO(lib4, @"k_moe_gu_nvfp4a_nax");
        p_moe_dn_nvfp4a_prefill = makePSO(lib4, @"k_moe_dn_nvfp4a_nax");
        p_moe_red8_packed       = makePSO(lib4, @"k_moe_red8_packed");
        p_flash_attn_prefill    = makePSO(lib4, @"k_flash_attn_prefill_nax");
        p_shortconv_prefill     = makePSO(lib4, @"k_shortconv_prefill");
        p_shortconv_save        = makePSO(lib4, @"k_shortconv_save_state");
        p_mega_qkvr_prefill     = makePSO(lib4, @"k_mega_qkvr_prefill");
        p_mega_qkvr_save        = makePSO(lib4, @"k_mega_qkvr_save_state");
        p_vis_extract_patches   = makePSO(lib4v, @"k_vis_extract_patches");
        p_vis_pos_cls_preln     = makePSO(lib4v, @"k_vis_pos_cls_preln");
        p_vis_layernorm_f16     = makePSO(lib4v, @"k_vis_layernorm_f16");
        p_vis_gemm_f16_nax      = makePSO(lib4v, @"k_vis_gemm_f16_nax");
        p_vis_qkv_fused_nax     = makePSO(lib4v, @"k_vis_qkv_fused_nax");
        p_vis_rope_qkv_pack     = makePSO(lib4v, @"k_vis_rope_qkv_pack");
        p_vis_flash_attn_nax    = makePSO(lib4v, @"k_vis_flash_attn_nax");
        p_vis_spatial_merge_h   = makePSO(lib4v, @"k_vis_spatial_merge_h");
        p_scatter_img_embeds    = makePSO(lib4v, @"k_scatter_img_embeds");
        p_moe_red8     = makePSO(lib, @"k_moe_reduce8");
        p_moe_red8_masked = makePSO(lib, @"k_moe_reduce8_masked");
        p_lm_q4        = makePSO(lib, @"k_lm_head_argmax_stage1_q4_0");
        p_lm_q4a_b1    = makePSO(lib, @"k_lm_head_q4a_b1");
        p_lm_q8        = makePSO(lib, @"k_lm_head_argmax_stage1_q8_0");
        p_lm_bf16      = makePSO(lib, @"k_lm_head_argmax_stage1_bf16");
        p_argmax2      = makePSO(lib, @"k_argmax_stage2");
        p_argmax2_val  = makePSO(lib, @"k_argmax_stage2_val");
        p_eval_draft_q4a  = makePSO(lib, @"k_eval_draft_logits_q4a");
        p_eval_draft_q8   = makePSO(lib, @"k_eval_draft_logits_q8");
        p_eval_draft_bf16 = makePSO(lib, @"k_eval_draft_logits_bf16");
        p_eval_draft_q2s16 = makePSO(lib, @"k_eval_draft_logits_q2s16");
        p_copy         = makePSO(lib, @"k_copy_f32");

        p_ds_mix       = makePSO(lib, @"k_dspark_mix_features");
        p_ds_rope      = makePSO(lib, @"k_dspark_qk_norm_rope");
        p_ds_attn      = makePSO(lib, @"k_dspark_attn");
        p_ds_attn_split   = makePSO(lib, @"k_dspark_attn_split");
        p_ds_attn_combine = makePSO(lib, @"k_dspark_attn_combine");
        p_swiglu       = makePSO(lib, @"k_swiglu_mul");
        p_add_ip       = makePSO(lib, @"k_add_inplace");
        p_ds_mask      = makePSO(lib, @"k_dspark_build_mask");
        p_ds_qkv_q4a_fc = makePSO(lib, @"k_dspark_qkv_q4a_mma4sg");
        p_ds_ffn_gu_q4a_fc = makePSO(lib, @"k_dspark_ffn_gu_q4a_mma4sg");
        p_ds_qkv_q2_mma128 = makePSO(lib, @"k_dspark_qkv_q2s32_mma128");
        p_ds_ffn_gu_q2_mma128 = makePSO(lib, @"k_dspark_ffn_gu_q2s32_mma128");
        p_fold_q8      = makePSO(lib, @"k_precompute_markov_fold_q8");
        p_fold_q4      = makePSO(lib, @"k_precompute_markov_fold_q4");
        p_fold_bf16    = makePSO(lib, @"k_precompute_markov_fold_bf16");
        p_q8_to_q4     = makePSO(lib, @"k_quantize_q8_to_q4");
        p_bf16_to_q4   = makePSO(lib, @"k_quantize_bf16_to_q4");
        for (uint32_t k = 1; k <= 7; ++k) {
            p_ds_base_fc_q8[k]   = makePSOFC(lib, @"k_dspark_base_logits_q8_fc", k);
            p_ds_base_fc_q4[k]   = makePSOFC(lib, @"k_dspark_base_logits_q4_fc", k);
            p_ds_base_q4a_fc[k]  = makePSOFC(lib, @"k_dspark_base_q4a_mma4sg", k);
            p_ds_base_q2_mma128[k] = makePSOFC(lib, @"k_dspark_base_q2s32_mma4sg", k);
            p_ds_base_fc_bf16[k] = makePSOFC(lib, @"k_dspark_base_logits_bf16_fc", k);
        }
        p_ds_rnn_pack  = makePSO(lib, @"k_dspark_rnn_pack");
        p_ds_rnn_proj  = makePSO(lib, @"k_dspark_rnn_proj_update");
        p_ds_fold_am1  = makePSO(lib, @"k_dspark_folded_argmax_stage1");
        p_ds_fold_am2  = makePSO(lib, @"k_dspark_argmax_stage2_write");

        auto ref = [&](const std::string& n, bool req = true) { return refFrom(gguf, n, req); };
        tok_embd = ref("token_embd.weight"); tok_norm = ref("token_embd_norm.weight");
        output_w = ref("output.weight"); output_norm = ref("output_norm.weight");
        output_res_query = ref("output_res_query.weight");

        for (uint32_t i = 0; i < N_PHYS; ++i) {
            auto& L = layers[i];
            std::string p = "blk." + std::to_string(i) + ".";
            L.is_swa = (i % 6 != 5);
            if (i > 0) L.attn_res_query = ref(p + "attn_res_query.weight");
            L.ffn_res_query = ref(p + "ffn_res_query.weight");
            if (L.is_swa) {
                L.attn_norm = ref(p + "attn_norm.weight");
            } else {
                L.attn_q_inp_norm = ref(p + "attn_q_inp_norm.weight");
                L.attn_k_inp_norm = ref(p + "attn_k_inp_norm.weight");
                L.attn_v_inp_norm = ref(p + "attn_v_inp_norm.weight");
                L.packed_qkv_norms = allocBuf(3 * D * sizeof(float));
                float* dst = (float*)L.packed_qkv_norms.contents;
                std::memcpy(dst + 0*D, gguf.tensor_ptr(p + "attn_q_inp_norm.weight"), D * sizeof(float));
                std::memcpy(dst + 1*D, gguf.tensor_ptr(p + "attn_k_inp_norm.weight"), D * sizeof(float));
                std::memcpy(dst + 2*D, gguf.tensor_ptr(p + "attn_v_inp_norm.weight"), D * sizeof(float));
                L.k_conv_proj = ref(p + "attn_k_conv_proj.weight");
                L.v_conv_proj = ref(p + "attn_v_conv_proj.weight");
            }
            L.wq = ref(p + "attn_q.weight"); L.wk = ref(p + "attn_k.weight"); L.wv = ref(p + "attn_v.weight");
            L.wo = ref(p + "attn_output.weight"); L.wgate = ref(p + "attn_gate.weight");
            L.wrel = ref(p + "attn_rel.weight"); L.wsink = ref(p + "attn_sink_proj.weight");
            L.q_clip = ref(p + "attn_q_clip.weight"); L.r_clip = ref(p + "attn_rel_clip.weight");
            L.rel_bias = ref(p + "attn_rel_bias.weight");
            L.k_conv = ref(p + "attn_k_conv.weight"); L.v_conv = ref(p + "attn_v_conv.weight");
            L.attn_post_conv = ref(p + "attn_post_conv.weight"); L.ffn_post_conv = ref(p + "ffn_post_conv.weight");
            L.ffn_norm = ref(p + "ffn_norm.weight"); L.ffn_gate_inp = ref(p + "ffn_gate_inp.weight");
            L.exp_probs_b = ref(p + "exp_probs_b.bias");
            L.ffn_gate_up_exps = ref(p + "ffn_gate_up_exps.weight");
            L.ffn_down_exps = ref(p + "ffn_down_exps.weight");
            L.ffn_gate_up_scale = ref(p + "ffn_gate_up_exps.scale", false);
            L.ffn_down_scale = ref(p + "ffn_down_exps.scale", false);
        }

        // Two GGUF layouts with byte-identical loop tensors: Unsloth's `inkling2` (global res queries,
        // loop_{attn,k,v,mlp}_*) and mainline llama.cpp's `inkling2_loop` (per-block loop_msg_query
        // already in [res(2i), kv(2i), kv(2i+1), res(2i+1)] order, loop_{q,k,v,ffn}_ctrl_*).
        const bool mainline_layout = !gguf.has_tensor("loop_res_query.weight");
        const float* l_res = mainline_layout ? nullptr : (const float*)gguf.tensor_ptr("loop_res_query.weight");
        const float* l_kv  = mainline_layout ? nullptr : (const float*)gguf.tensor_ptr("loop_kv_res_query.weight");
        const char* unsloth_names[4]  = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
        const char* mainline_names[4] = {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"};
        const char* const* names = mainline_layout ? mainline_names : unsloth_names;
        for (uint32_t i = 0; i < CORE_END - CORE_START; ++i) {
            uint32_t ip = CORE_START + i;
            std::string p = "blk." + std::to_string(ip) + ".";
            loops[i].msg_query = allocBuf(4 * D * sizeof(float));
            float* dst = (float*)loops[i].msg_query.contents;
            if (mainline_layout) {
                std::memcpy(dst, gguf.tensor_ptr(p + "loop_msg_query.weight"), 4 * D * sizeof(float));
            } else {
                std::memcpy(dst + 0*D, l_res + (2*i+0)*D, D * sizeof(float));
                std::memcpy(dst + 1*D, l_kv  + (2*i+0)*D, D * sizeof(float));
                std::memcpy(dst + 2*D, l_kv  + (2*i+1)*D, D * sizeof(float));
                std::memcpy(dst + 3*D, l_res + (2*i+1)*D, D * sizeof(float));
            }
            for (int c = 0; c < 4; ++c) {
                loops[i].down[c]   = ref(p + names[c] + "down.weight");
                loops[i].gain[c]   = ref(p + names[c] + "gain.weight");
                loops[i].forget[c] = ref(p + names[c] + "forget.weight");
            }
        }

        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            uint32_t ip = (s < N_PHYS) ? s : (CORE_START + (s - N_PHYS) % (CORE_END - CORE_START));
            uint32_t cap = layers[ip].is_swa ? swa_cap : full_ctx;
            k_cache[s] = allocBuf(uint64_t(cap) * HKV * HD * sizeof(uint16_t));
            v_cache[s] = allocBuf(uint64_t(cap) * HKV * HD * sizeof(uint16_t));
        }
        b_conv_k_all        = allocBuf(uint64_t(N_SLOTS) * HKV * HD * 3 * sizeof(float));
        b_conv_v_all        = allocBuf(uint64_t(N_SLOTS) * HKV * HD * 3 * sizeof(float));
        b_conv_attn_all     = allocBuf(uint64_t(N_SLOTS) * D * 3 * sizeof(float));
        b_conv_mlp_all      = allocBuf(uint64_t(N_SLOTS) * D * 3 * sizeof(float));
        b_conv_k_his_all    = allocBuf(uint64_t(N_SLOTS) * MAX_B * HKV * HD * 3 * sizeof(float));
        b_conv_v_his_all    = allocBuf(uint64_t(N_SLOTS) * MAX_B * HKV * HD * 3 * sizeof(float));
        b_conv_attn_his_all = allocBuf(uint64_t(N_SLOTS) * MAX_B * D * 3 * sizeof(float));
        b_conv_mlp_his_all  = allocBuf(uint64_t(N_SLOTS) * MAX_B * D * 3 * sizeof(float));

        b_tokens = allocBuf(PREF_MAX_B * sizeof(int32_t));
        b_cur = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_inpSA = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_prelude = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_bank = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_bank_out = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_blocks = allocBuf(5 * PREF_MAX_B * D * sizeof(float));
        b_mix_out = allocBuf(4 * PREF_MAX_B * D * sizeof(float));
        b_mix_norm = allocBuf(4 * PREF_MAX_B * D * sizeof(float));
        b_ctrl_out = allocBuf(4 * PREF_MAX_B * D * sizeof(float));
        b_msgs = allocBuf(4 * PREF_MAX_B * D * sizeof(float));
        b_msgs_norm = allocBuf(4 * PREF_MAX_B * D * sizeof(float));
        b_q = allocBuf(PREF_MAX_B * H * HD * sizeof(float));
        b_q_h = allocBuf(PREF_MAX_B * H * HD * sizeof(uint16_t));
        b_k = allocBuf(PREF_MAX_B * HKV * HD * sizeof(float));
        b_v = allocBuf(PREF_MAX_B * HKV * HD * sizeof(float));
        b_k_c = allocBuf(PREF_MAX_B * HKV * HD * sizeof(float));
        b_v_c = allocBuf(PREF_MAX_B * HKV * HD * sizeof(float));
        b_r = allocBuf(PREF_MAX_B * H * D_REL * sizeof(float));
        b_sink = allocBuf(PREF_MAX_B * H * sizeof(float));
        b_gate = allocBuf(PREF_MAX_B * H * HD * sizeof(float));
        b_dyn_k = allocBuf(PREF_MAX_B * HKV * 4 * sizeof(float));
        b_dyn_v = allocBuf(PREF_MAX_B * HKV * 4 * sizeof(float));
        b_attn_o = allocBuf(PREF_MAX_B * H * HD * sizeof(float));
        b_ap_m = allocBuf(MAX_B * H * 8 * sizeof(float));
        b_ap_l = allocBuf(MAX_B * H * 8 * sizeof(float));
        b_ap_o = allocBuf(MAX_B * H * 8 * HD * sizeof(float));
        b_wo = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_ffn_inp = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_ffn_x = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_ffn_x_h = allocBuf(PREF_MAX_B * D * sizeof(uint16_t));
        b_pref_x_h = allocBuf(6 * PREF_MAX_B * H * HD * sizeof(uint16_t));
        b_moe_x_pack = allocBuf(PREF_MAX_B * 8 * D * sizeof(uint16_t));
        b_router_p = allocBuf(PREF_MAX_B * 128 * sizeof(float));
        b_router_s = allocBuf(PREF_MAX_B * 128 * sizeof(float));
        b_top_ids = allocBuf(PREF_MAX_B * 8 * sizeof(int32_t));
        b_top_w = allocBuf(PREF_MAX_B * 8 * sizeof(float));
        b_moe_h = allocBuf(PREF_MAX_B * 8 * FF_EXP * sizeof(float));
        b_moe_h_h = allocBuf(PREF_MAX_B * 8 * FF_EXP * sizeof(uint16_t));
        b_moe_y = allocBuf(PREF_MAX_B * D * sizeof(float));
        b_moe_ypart = allocBuf(PREF_MAX_B * 8 * D * sizeof(float));
        b_ulist = allocBuf(sizeof(UniqueExpList));
        b_moe_pgroup = allocBuf(sizeof(PrefillMoeGroup));
        b_loop_packed = allocBuf(3 * PREF_MAX_B * 2 * D * sizeof(float));
        b_loop_gate   = allocBuf(3 * PREF_MAX_B * 64 * sizeof(float));
        uint32_t n_tgs = (V_UNPAD + 511) / 512;
        b_pval = allocBuf(MAX_B * n_tgs * sizeof(float));
        b_pid  = allocBuf(MAX_B * n_tgs * sizeof(int32_t));
        b_tok_out = allocBuf(MAX_B * sizeof(int32_t));
        b_max_val = allocBuf(MAX_B * sizeof(float));
        b_draft_val = allocBuf(MAX_B * sizeof(float));
        b_dummy = allocBuf(256);
        b_tfeats = allocBuf(4 * PREF_MAX_B * D * sizeof(float));
        b_img_slot_map = allocBuf(PREF_MAX_B * sizeof(int32_t));

        // Repack all target Q4_0 non-MoE weights into 16B-aligned split-scale Q4A!
        {
            std::vector<TensorRef*> refs;
            refs.push_back(&output_w);
            for (uint32_t i = 0; i < N_PHYS; ++i) {
                auto& L = layers[i];
                refs.push_back(&L.wq); refs.push_back(&L.wk); refs.push_back(&L.wv);
                refs.push_back(&L.wo); refs.push_back(&L.wgate); refs.push_back(&L.wrel); refs.push_back(&L.wsink);
                if (!L.is_swa) { refs.push_back(&L.k_conv_proj); refs.push_back(&L.v_conv_proj); }
            }
            for (uint32_t i = 0; i < CORE_END - CORE_START; ++i) {
                for (int c = 0; c < 4; ++c) {
                    refs.push_back(&loops[i].down[c]);
                    refs.push_back(&loops[i].gain[c]);
                    refs.push_back(&loops[i].forget[c]);
                }
            }
            repackQ4ATensors(weightsBuf, refs, q4aQsBuf, q4aDBuf);
        }

        if (!dspark_path.empty()) {
            initDSpark(dspark_path);
        }

        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("InklingMetal4 v17.0 ready in %.1f ms (target=%.2f GB, Q4A=%s, dspark=%s, NAX-prefill=%s)\n",
               ms, gguf.file_size / 1e9, q4aQsBuf ? "ON" : "OFF",
               has_dspark ? "ON (28.8MB SLC folded Markov)" : "OFF",
               p_gemm_q4a_nax ? "ON" : "OFF");
    }

    void repackQ4ATensors(id<MTLBuffer> srcBuf, std::vector<TensorRef*>& refs,
                          __strong id<MTLBuffer>& qsBuf, __strong id<MTLBuffer>& dBuf) {
        uint64_t tot_blks = 0;
        std::vector<std::pair<TensorRef*, uint32_t>> jobs;
        for (TensorRef* r : refs) {
            if (!r->valid || r->type != GGML_TYPE_Q4_0) continue;
            tot_blks = (tot_blks + 7ULL) & ~7ULL; // guarantees 16B offset alignment for half* and 128B for uint4*
            uint32_t nb = (uint32_t)(r->n_elem / 32);
            r->q4a_blk = tot_blks;
            r->has_q4a = true;
            jobs.push_back({r, nb});
            tot_blks += nb;
        }
        if (tot_blks == 0) return;
        qsBuf = allocBuf(tot_blks * 16);
        dBuf  = allocBuf(tot_blks * 2);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_repack_q4a];
            for (auto& j : jobs) {
                uint32_t nb = j.second;
                [enc setBuffer:srcBuf offset:j.first->offset atIndex:0];
                [enc setBuffer:qsBuf  offset:j.first->q4a_blk * 16 atIndex:1];
                [enc setBuffer:dBuf   offset:j.first->q4a_blk * 2  atIndex:2];
                [enc setBytes:&nb length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    }

    // v9/v13: GPU-quantize NVFP4 MoE experts -> Q2_LM (modes 1..4) or NF3_S16 3-bit (mode 5=Core, 6=All-24)
    void quantizeMoEQ2(uint32_t mode) {
        if (mode == 0) return;
        if (mode == 5 || mode == 6) {
            auto t0 = std::chrono::high_resolution_clock::now();
            bool all_layers = (mode == 6);
            uint32_t n_q = 0;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_q_nvfp4_nf3];
                for (uint32_t i = 0; i < N_PHYS; ++i) {
                    if (!all_layers && (i < CORE_START || i >= CORE_END)) continue;
                    auto& L = layers[i];
                    if (L.ffn_gate_up_exps.type != GGML_TYPE_NVFP4) continue;
                    uint64_t gu_blks = L.ffn_gate_up_exps.n_elem / 64;
                    uint64_t dn_blks = L.ffn_down_exps.n_elem / 64;
                    L.moe_gu_nf3_q2 = allocBuf(gu_blks * 16);
                    L.moe_gu_nf3_q1 = allocBuf(gu_blks * 8);
                    L.moe_gu_nf3_d  = allocBuf(gu_blks * 4);
                    L.moe_dn_nf3_q2 = allocBuf(dn_blks * 16);
                    L.moe_dn_nf3_q1 = allocBuf(dn_blks * 8);
                    L.moe_dn_nf3_d  = allocBuf(dn_blks * 4);
                    L.has_moe_nf3 = true;

                    [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:L.moe_gu_nf3_q2 offset:0 atIndex:1];
                    [enc setBuffer:L.moe_gu_nf3_q1 offset:0 atIndex:2];
                    [enc setBuffer:L.moe_gu_nf3_d  offset:0 atIndex:3];
                    [enc setBytes:&gu_blks length:8 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(gu_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:L.moe_dn_nf3_q2 offset:0 atIndex:1];
                    [enc setBuffer:L.moe_dn_nf3_q1 offset:0 atIndex:2];
                    [enc setBuffer:L.moe_dn_nf3_d  offset:0 atIndex:3];
                    [enc setBytes:&dn_blks length:8 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(dn_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    n_q++;
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            printf("  Quantized %u MoE layers NVFP4 -> NF3_S16 (3.50 bpw, 16.33 dB SQNR) on GPU in %.1f ms\n", n_q, ms);
            return;
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        bool all_layers = (mode == 2 || mode == 4);
        uint32_t d_shift = (mode == 1 || mode == 2) ? 1u : 0u;
        uint32_t n_q = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q_nvfp4_q2];
            for (uint32_t i = 0; i < N_PHYS; ++i) {
                if (!all_layers && (i < CORE_START || i >= CORE_END)) continue;
                auto& L = layers[i];
                if (L.ffn_gate_up_exps.type != GGML_TYPE_NVFP4) continue;
                uint64_t gu_blks = L.ffn_gate_up_exps.n_elem / 64;
                uint64_t dn_blks = L.ffn_down_exps.n_elem / 64;
                uint64_t d_mult = (d_shift == 0) ? 4ULL : 2ULL;
                L.moe_gu_q2_qs = allocBuf(gu_blks * 16);
                L.moe_gu_q2_d  = allocBuf(gu_blks * d_mult * 2);
                L.moe_dn_q2_qs = allocBuf(dn_blks * 16);
                L.moe_dn_q2_d  = allocBuf(dn_blks * d_mult * 2);
                L.moe_q2_dshift = d_shift;
                L.has_moe_q2 = true;

                Q2QuantParams qp_gu{gu_blks, gu_blks / 128ULL, L.ffn_gate_up_scale.valid ? 1u : 0u, d_shift};
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                [enc setBuffer:L.moe_gu_q2_qs offset:0 atIndex:2];
                [enc setBuffer:L.moe_gu_q2_d  offset:0 atIndex:3];
                [enc setBytes:&qp_gu length:sizeof(qp_gu) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(gu_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Q2QuantParams qp_dn{dn_blks, dn_blks / 128ULL, L.ffn_down_scale.valid ? 1u : 0u, d_shift};
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                [enc setBuffer:L.moe_dn_q2_qs offset:0 atIndex:2];
                [enc setBuffer:L.moe_dn_q2_d  offset:0 atIndex:3];
                [enc setBytes:&qp_dn length:sizeof(qp_dn) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(dn_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                n_q++;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("  Quantized %u MoE layers -> %s (%.2f bpw) on GPU in %.1f ms\n",
               n_q, d_shift ? "Q2_LM32" : "Q2_LM16", d_shift ? 2.50 : 3.00, ms);
    }

    // v14.3: 100% Bit-Exact 128B-Aligned Split NVFP4A (Gate/Up Interleaved) Repack on GPU!
    void repackMoENVFP4A() {
        auto t0 = std::chrono::high_resolution_clock::now();
        uint32_t n_rep = 0;
        const uint32_t nb_gu = D / 64, nb_dn = FF_EXP / 64;
        const uint32_t nsb_gu = D / 16, nsb_dn = FF_EXP / 16;
        const uint32_t E = 128;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t i = 0; i < N_PHYS; ++i) {
                auto& L = layers[i];
                if (L.ffn_gate_up_exps.type != GGML_TYPE_NVFP4 || L.has_nvfp4a || L.moe_vq_mode > 0) continue;
                uint64_t n_gu = uint64_t(E) * (2 * FF_EXP) * nsb_gu;
                uint64_t n_dn = uint64_t(E) * D * nsb_dn;
                L.moe_gu_a_qs = allocBuf(n_gu * 8);
                L.moe_gu_a_d  = allocBuf(n_gu);
                L.moe_dn_a_qs = allocBuf(n_dn * 8);
                L.moe_dn_a_d  = allocBuf(n_dn);
                L.has_nvfp4a = true;

                uint32_t ff_v = FF_EXP, d_v = D, nb_g = nb_gu, nb_d = nb_dn;
                [enc setComputePipelineState:p_repack_nvfp4a_gu];
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:L.moe_gu_a_qs offset:0 atIndex:1];
                [enc setBuffer:L.moe_gu_a_d  offset:0 atIndex:2];
                [enc setBytes:&ff_v length:4 atIndex:3];
                [enc setBytes:&nb_g length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(nb_g, 2 * FF_EXP, E) threadsPerThreadgroup:MTLSizeMake(36, 4, 1)];

                [enc setComputePipelineState:p_repack_nvfp4a_dn];
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:L.moe_dn_a_qs offset:0 atIndex:1];
                [enc setBuffer:L.moe_dn_a_d  offset:0 atIndex:2];
                [enc setBytes:&d_v length:4 atIndex:3];
                [enc setBytes:&nb_d length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(nb_d, D, E) threadsPerThreadgroup:MTLSizeMake(18, 8, 1)];
                n_rep++;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("  Repacked %u MoE layers -> 100%% Bit-Exact 128B-Aligned Split NVFP4A on GPU in %.1f ms\n", n_rep, ms);
    }

    // v15.0: GPU Hadamard-Rotated Universal Vector-Quantized MoE
    //   mode=1: Core-12 VQ4 (2.50 bpw, 11.5 dB), mode=2: All-24 VQ4 (2.50 bpw)
    //   mode=3: Core-12 VQ3 (3.08 bpw, 15.6 dB), mode=4: All-24 VQ3 (3.08 bpw)
    // v15.0e: ZERO-LUT Hadamard-Rotated Scalar-ALU MoE
    //   mode=1: Core-12 HAD64-Q2U_S64 (2.25 bpw, 9.43 dB) + Prelude/Coda NVFP4A
    //   mode=2: All-24  HAD64-Q2U_S64 (2.25 bpw, 9.43 dB)
    //   mode=3: Core-12 HAD64-Q3U     (3.25 bpw) + Prelude/Coda NVFP4A
    //   mode=4: All-24  HAD64-Q3U     (3.25 bpw)
    //   mode=5: HYBRID  Core-12 Q2U_S64 + Prelude/Coda Q3U
    //   mode=6: Core-12 HAD64-Q2U_S16 (3.00 bpw, 10.1+ dB, 2-iter LS) + Prelude/Coda NVFP4A
    //   mode=7: Inner-Core-8 (blk.8..15) HAD64-Q2U_S16 (3.00 bpw, 10.1+ dB) + rest NVFP4A
    //   mode=8: All-24  HAD64-Q2U_S16 (3.00 bpw, 10.1+ dB)
    void quantizeMoEVQ(uint32_t mode) {
        if (mode == 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        const uint32_t E = 128;
        const uint32_t nb_gu = D / 64, nb_dn = FF_EXP / 64;
        uint64_t n_gu = uint64_t(E) * (2 * FF_EXP) * nb_gu;
        uint64_t n_dn = uint64_t(E) * D * nb_dn;
        uint32_t n_q2 = 0, n_q3 = 0, n_s16 = 0;
        for (uint32_t i = 0; i < N_PHYS; ++i) {
            bool is_core  = (i >= CORE_START && i < CORE_END);
            bool is_inner = (i >= CORE_START + 2 && i < CORE_END - 2);
            uint32_t layer_vq = 0; // 0=skip, 1=Q2U_S64, 2=Q3U, 3=Q2U_S16
            if (mode == 1 && is_core)  layer_vq = 1;
            else if (mode == 2)        layer_vq = 1;
            else if (mode == 3 && is_core) layer_vq = 2;
            else if (mode == 4)        layer_vq = 2;
            else if (mode == 5)        layer_vq = is_core ? 1 : 2;
            else if (mode == 6 && is_core)  layer_vq = 3;
            else if (mode == 7 && is_inner) layer_vq = 3;
            else if (mode == 8)        layer_vq = 3;
            else if (mode == 9 && i >= 2 && i < 22) layer_vq = 3;
            else if (mode == 10 && is_core) layer_vq = 4; // Q2U_S32 (2.50 bpw, 2-iter LS!)
            if (layer_vq == 0) continue;

            auto& L = layers[i];
            if (L.ffn_gate_up_exps.type != GGML_TYPE_NVFP4) continue;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct HadQuantParams { uint32_t R_in, nb, is_gu, has_scale; };
                if (layer_vq == 1 || layer_vq == 3 || layer_vq == 4) {
                    bool is_s16 = (layer_vq == 3);
                    bool is_s32 = (layer_vq == 4);
                    uint64_t meta_b = is_s16 ? 8 : (is_s32 ? 4 : 2); // half4 / half2 / half
                    L.moe_gu_vq_idx  = allocBuf(n_gu * 16);
                    L.moe_gu_vq_meta = allocBuf(n_gu * meta_b);
                    L.moe_dn_vq_idx  = allocBuf(n_dn * 16);
                    L.moe_dn_vq_meta = allocBuf(n_dn * meta_b);
                    L.moe_vq_mode = layer_vq;

                    HadQuantParams qp_gu{2 * FF_EXP, nb_gu, 1u, L.ffn_gate_up_scale.valid ? 1u : 0u};
                    [enc setComputePipelineState:(is_s16 ? p_q_nvfp4_q2s16 : (is_s32 ? p_q_nvfp4_q2s32 : p_q_nvfp4_vq4))];
                    [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:L.moe_gu_vq_idx offset:0 atIndex:2];
                    [enc setBuffer:L.moe_gu_vq_meta offset:0 atIndex:3];
                    [enc setBytes:&qp_gu length:sizeof(qp_gu) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nb_gu, 2 * FF_EXP, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    HadQuantParams qp_dn{D, nb_dn, 0u, L.ffn_down_scale.valid ? 1u : 0u};
                    [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:L.moe_dn_vq_idx offset:0 atIndex:2];
                    [enc setBuffer:L.moe_dn_vq_meta offset:0 atIndex:3];
                    [enc setBytes:&qp_dn length:sizeof(qp_dn) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nb_dn, D, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (is_s16) n_s16++; else n_q2++;
                } else {
                    L.moe_gu_vq_idx  = allocBuf(n_gu * 16);
                    L.moe_gu_vq_meta = allocBuf(n_gu * 8); // uint2 q1 (top bit)
                    L.moe_gu_vq_d    = allocBuf(n_gu * 2); // half d
                    L.moe_dn_vq_idx  = allocBuf(n_dn * 16);
                    L.moe_dn_vq_meta = allocBuf(n_dn * 8);
                    L.moe_dn_vq_d    = allocBuf(n_dn * 2);
                    L.moe_vq_mode = 2;

                    HadQuantParams qp_gu{2 * FF_EXP, nb_gu, 1u, L.ffn_gate_up_scale.valid ? 1u : 0u};
                    [enc setComputePipelineState:p_q_nvfp4_vq3];
                    [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:L.moe_gu_vq_idx offset:0 atIndex:2];
                    [enc setBuffer:L.moe_gu_vq_meta offset:0 atIndex:3];
                    [enc setBuffer:L.moe_gu_vq_d offset:0 atIndex:4];
                    [enc setBytes:&qp_gu length:sizeof(qp_gu) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(nb_gu, 2 * FF_EXP, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    HadQuantParams qp_dn{D, nb_dn, 0u, L.ffn_down_scale.valid ? 1u : 0u};
                    [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:L.moe_dn_vq_idx offset:0 atIndex:2];
                    [enc setBuffer:L.moe_dn_vq_meta offset:0 atIndex:3];
                    [enc setBuffer:L.moe_dn_vq_d offset:0 atIndex:4];
                    [enc setBytes:&qp_dn length:sizeof(qp_dn) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(nb_dn, D, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    n_q3++;
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("  Quantized MoE -> %u Q2U_S64 (2.25bpw) + %u Q2U_S16 (3.00bpw) + %u Q3U (3.25bpw) on GPU in %.1f ms\n",
               n_q2, n_s16, n_q3, ms);
    }

    // v9/v11: Optional Q2_LM16 (3.00 bpw) quantization of Attention:
    //   mode=1: Core all QKV+Wo, mode=2: All-24 all QKV+Wo,
    //   mode=3: Surgical All-24 (wq+wgate+wo ONLY; keeps wk/wv/wrel/wsink/conv at crisp Q4A!)
    //   mode=4: Surgical All-24 (wo ONLY!)
    void quantizeAttnQ2(uint32_t mode) {
        if (mode == 0 || !q4aQsBuf) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        bool all_layers = (mode >= 2);
        std::vector<std::pair<TensorRef*, uint32_t>> jobs;
        uint64_t tot_blks = 0;
        for (uint32_t i = 0; i < N_PHYS; ++i) {
            if (!all_layers && (i < CORE_START || i >= CORE_END)) continue;
            auto& L = layers[i];
            std::vector<TensorRef*> trs;
            if (mode == 3) {
                trs = {&L.wq, &L.wgate, &L.wo};
            } else if (mode == 4) {
                trs = {&L.wo};
            } else {
                trs = {&L.wq, &L.wk, &L.wv, &L.wo, &L.wgate, &L.wrel, &L.wsink};
                if (!L.is_swa) { trs.push_back(&L.k_conv_proj); trs.push_back(&L.v_conv_proj); }
            }
            for (TensorRef* r : trs) {
                if (!r->has_q4a) continue;
                tot_blks = (tot_blks + 7ULL) & ~7ULL;
                uint32_t nb = (uint32_t)(r->n_elem / 32);
                r->q2_blk = tot_blks;
                r->has_q2 = true;
                jobs.push_back({r, nb});
                tot_blks += nb;
            }
        }
        if (tot_blks == 0) return;
        attnQ2QsBuf = allocBuf(tot_blks * 8);
        attnQ2DBuf  = allocBuf(tot_blks * 4);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q_q4a_q2];
            for (auto& j : jobs) {
                uint32_t nb = j.second;
                [enc setBuffer:q4aQsBuf    offset:j.first->q4a_blk * 16 atIndex:0];
                [enc setBuffer:q4aDBuf     offset:j.first->q4a_blk * 2  atIndex:1];
                [enc setBuffer:attnQ2QsBuf offset:j.first->q2_blk * 8   atIndex:2];
                [enc setBuffer:attnQ2DBuf  offset:j.first->q2_blk * 4   atIndex:3];
                [enc setBytes:&nb length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("  Quantized %s Attention QKV+Wo -> Q2_LM16 (3.00 bpw) on GPU in %.1f ms\n",
               all_layers ? "All-24" : "Core-12", ms);
    }

    void quantizeLMQ2() {
        if (!output_w.has_q4a || lm_q2_qs) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        uint32_t nb = (uint32_t)(output_w.n_elem / 32);
        lm_q2_qs = allocBuf(uint64_t(nb) * 8);
        lm_q2_d  = allocBuf(uint64_t(nb) * 4);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q_q4a_q2];
            [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
            [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
            [enc setBuffer:lm_q2_qs offset:0 atIndex:2];
            [enc setBuffer:lm_q2_d  offset:0 atIndex:3];
            [enc setBytes:&nb length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("  Quantized Target LM Head -> Q2_S16 (3.00 bpw, 214 MB) on GPU in %.1f ms\n", ms);
    }

    void initDSpark(const std::string& path) {
        has_dspark = true;
        ds_gguf.open(path, false);
        size_t alen = (ds_gguf.file_size + 16383ULL) & ~16383ULL;
        dsWeightsBuf = [dev newBufferWithBytesNoCopy:ds_gguf.base length:alen options:MTLResourceStorageModeShared deallocator:nil];

        auto dref = [&](const std::string& n) { return refFrom(ds_gguf, n, true); };
        ds_fuse         = dref("dspark_fuse.weight");
        ds_norm         = dref("dspark_norm.weight");
        ds_mask_embd    = dref("mask_embd.weight");
        ds_out_norm     = dref("output_norm.weight");
        ds_hidden_out   = dref("dspark_hidden_out.weight");
        ds_hidden_out_b = dref("dspark_hidden_out.bias");
        ds_joint_w      = dref("joint_proj.weight");
        ds_joint_b      = dref("joint_proj.bias");
        ds_markov_w1    = dref("markov_w1.weight");

        bool swa_pat[3] = {true, false, true};
        for (uint32_t i = 0; i < DS_LAYERS; ++i) {
            auto& L = ds_layers[i];
            std::string p = "blk." + std::to_string(i) + ".";
            L.is_swa      = swa_pat[i];
            L.attn_norm   = dref(p + "attn_norm.weight");
            L.dflare_norm = dref(p + "dflare_norm.weight");
            L.ffn_norm    = dref(p + "ffn_norm.weight");
            L.wq          = dref(p + "attn_q.weight");
            L.wk          = dref(p + "attn_k.weight");
            L.wv          = dref(p + "attn_v.weight");
            L.wo          = dref(p + "attn_output.weight");
            L.wk_ctx      = dref(p + "attn_k_ctx.weight");
            L.wv_ctx      = dref(p + "attn_v_ctx.weight");
            L.q_norm      = dref(p + "attn_q_norm.weight");
            L.k_norm      = dref(p + "attn_k_norm.weight");
            L.k_ctx_norm  = dref(p + "attn_k_ctx_norm.weight");
            L.ffn_gate    = dref(p + "ffn_gate.weight");
            L.ffn_up      = dref(p + "ffn_up.weight");
            L.ffn_down    = dref(p + "ffn_down.weight");

            uint32_t cap = L.is_swa ? swa_cap : full_ctx;
            ds_k_cache[i] = allocBuf(uint64_t(cap) * HKV * HD * sizeof(uint16_t));
            ds_v_cache[i] = allocBuf(uint64_t(cap) * HKV * HD * sizeof(uint16_t));
        }

        ds_b_ctx        = allocBuf(PREF_MAX_B * D * sizeof(float));
        ds_b_kctx       = allocBuf(PREF_MAX_B * HKV * HD * sizeof(float));
        ds_b_vctx       = allocBuf(PREF_MAX_B * HKV * HD * sizeof(float));
        ds_b_frnn_batch = allocBuf(PREF_MAX_B * D * sizeof(float));
        ds_b_frnn       = allocBuf(D * sizeof(float));
        ds_b_x          = allocBuf(MAX_B * D * sizeof(float));
        ds_b_xn         = allocBuf(MAX_B * D * sizeof(float));
        ds_b_q          = allocBuf(MAX_B * H * HD * sizeof(float));
        ds_b_k          = allocBuf(MAX_B * HKV * HD * sizeof(float));
        ds_b_v          = allocBuf(MAX_B * HKV * HD * sizeof(float));
        ds_b_ao         = allocBuf(MAX_B * H * HD * sizeof(float));
        ds_attn_part    = allocBuf(size_t(MAX_B) * H * DS_ATTN_MAX_CHUNKS * DS_ATTN_PART_STRIDE * sizeof(float));
        ds_b_wo         = allocBuf(MAX_B * D * sizeof(float));
        ds_b_g          = allocBuf(MAX_B * DS_FF * sizeof(float));
        ds_b_u          = allocBuf(MAX_B * DS_FF * sizeof(float));
        ds_b_h          = allocBuf(MAX_B * DS_FF * sizeof(float));
        ds_b_dn         = allocBuf(MAX_B * D * sizeof(float));

        // Allocate Algebraic Folded Markov Matrix: 200058 x 8 block_q4_0 (18 bytes each) = 28.8 MB!
        ds_M_q4         = allocBuf(uint64_t(V_UNPAD) * 8 * 18);
        ds_b_fold       = allocBuf(uint64_t(V_UNPAD) * sizeof(float));
        ds_base_logits  = allocBuf(7ULL * V_UNPAD * sizeof(uint16_t));
        ds_rnn_state    = allocBuf(256 * sizeof(float));
        ds_rnn_state_saved = allocBuf(256 * sizeof(float));
        ds_rnn_joint_in = allocBuf(5120 * sizeof(float));
        ds_rnn_latent   = allocBuf(256 * sizeof(float));
        ds_draft_toks   = allocBuf(16 * sizeof(int32_t));
        ds_margins      = allocBuf(16 * sizeof(float));
        uint32_t n_tgs  = (V_UNPAD + 511) / 512;
        ds_pval         = allocBuf(2 * n_tgs * sizeof(float));
        ds_pid          = allocBuf(2 * n_tgs * sizeof(int32_t));

        // Repack DSpark Q4_0 backbone layers into 16B-aligned Q4A!
        {
            std::vector<TensorRef*> drefs;
            for (uint32_t i = 0; i < DS_LAYERS; ++i) {
                auto& L = ds_layers[i];
                drefs.push_back(&L.wq); drefs.push_back(&L.wk); drefs.push_back(&L.wv);
                drefs.push_back(&L.wo); drefs.push_back(&L.wk_ctx); drefs.push_back(&L.wv_ctx);
                drefs.push_back(&L.ffn_gate); drefs.push_back(&L.ffn_up); drefs.push_back(&L.ffn_down);
            }
            repackQ4ATensors(dsWeightsBuf, drefs, dsQ4aQsBuf, dsQ4aDBuf);
        }

        // Auto-quantize a DSpark-only Q4A copy of output.weight (259 MB) on GPU if target output is not Q4A!
        // Target verify STILL uses full-precision output.weight -> 100% lossless target output!
        bool own_q4a_out = !output_w.has_q4a;
        if (own_q4a_out) {
            uint64_t n_blks = uint64_t(V_UNPAD) * (D / 32);
            ds_W_out_q4a_qs = allocBuf(n_blks * 16);
            ds_W_out_q4a_d  = allocBuf(n_blks * 2);
        }

        // Precompute M_q4 = Q4_0(W_out @ W_ho), b_fold = W_out @ b_ho, and optional ds_W_out_q4a on GPU!
        auto tf0 = std::chrono::high_resolution_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (own_q4a_out) {
                uint32_t n_blks = V_UNPAD * (D / 32);
                [enc setComputePipelineState:(output_w.type == GGML_TYPE_Q8_0 ? p_q8_to_q4a : p_bf16_to_q4a)];
                [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                [enc setBuffer:ds_W_out_q4a_qs offset:0 atIndex:1];
                [enc setBuffer:ds_W_out_q4a_d  offset:0 atIndex:2];
                [enc setBytes:&n_blks length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            id<MTLComputePipelineState> fp = (output_w.type == GGML_TYPE_Q4_0) ? p_fold_q4
                                           : (output_w.type == GGML_TYPE_Q8_0) ? p_fold_q8 : p_fold_bf16;
            uint32_t v_val = V_UNPAD, d_val = D;
            [enc setComputePipelineState:fp];
            [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
            [enc setBuffer:dsWeightsBuf offset:ds_hidden_out.offset atIndex:1];
            [enc setBuffer:dsWeightsBuf offset:ds_hidden_out_b.offset atIndex:2];
            [enc setBuffer:ds_M_q4 offset:0 atIndex:3];
            [enc setBuffer:ds_b_fold offset:0 atIndex:4];
            [enc setBytes:&v_val length:4 atIndex:5];
            [enc setBytes:&d_val length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(V_UNPAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double fms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tf0).count();

        // v10: Also quantize DSpark backbone + draft LM head to 2.50-bpw Q2_S32 (100% lossless to target verify!)
        if (dsQ4aQsBuf) {
            uint64_t ds_blks = dsQ4aQsBuf.length / 16;
            dsQ2QsBuf = allocBuf(ds_blks * 8);
            dsQ2DBuf  = allocBuf(ds_blks * 2);
            uint64_t lm_blks = uint64_t(V_UNPAD) * (D / 32);
            ds_W_out_q2_qs = allocBuf(lm_blks * 8);
            ds_W_out_q2_d  = allocBuf(lm_blks * 2);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_q4a_to_q2s32];
                uint32_t n1 = (uint32_t)ds_blks;
                [enc setBuffer:dsQ4aQsBuf offset:0 atIndex:0]; [enc setBuffer:dsQ4aDBuf offset:0 atIndex:1];
                [enc setBuffer:dsQ2QsBuf  offset:0 atIndex:2]; [enc setBuffer:dsQ2DBuf  offset:0 atIndex:3];
                [enc setBytes:&n1 length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t n2 = (uint32_t)lm_blks;
                if (ds_W_out_q4a_qs) {
                    [enc setBuffer:ds_W_out_q4a_qs offset:0 atIndex:0]; [enc setBuffer:ds_W_out_q4a_d offset:0 atIndex:1];
                } else {
                    [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0]; [enc setBuffer:q4aDBuf offset:output_w.q4a_blk * 2 atIndex:1];
                }
                [enc setBuffer:ds_W_out_q2_qs offset:0 atIndex:2]; [enc setBuffer:ds_W_out_q2_d offset:0 atIndex:3];
                [enc setBytes:&n2 length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            }
        }
        printf("  Precomputed 28.8 MB SLC folded Markov + Q2_S32 DSpark drafter on GPU in %.1f ms\n", fms);
    }

    // ========================================================================
    // Native Metal 4.0 NAX Vision Encoder (v17.0) — Zero External Dependencies
    //   Mmaps mmproj-F16.gguf directly, runs all 23 ViT layers + 2x2 merger +
    //   projector MLP in a single GPU command buffer via M5 Max NAX!
    // ========================================================================
    void loadVision(const std::string& mmproj_path) {
        auto t0 = std::chrono::high_resolution_clock::now();
        vis_gguf.open(mmproj_path);
        size_t aligned_len = (vis_gguf.file_size + 16383ULL) & ~16383ULL;
        visWeightsBuf = [dev newBufferWithBytesNoCopy:vis_gguf.base length:aligned_len
                                             options:MTLResourceStorageModeShared deallocator:nil];
        if (!visWeightsBuf) throw std::runtime_error("Failed to map mmproj weights buffer");

        vis_cls_emb  = refFrom(vis_gguf, "v.class_embd");
        vis_cls_pos  = refFrom(vis_gguf, "v.class_position_embd.weight");
        vis_patch_w  = refFrom(vis_gguf, "v.patch_embd.weight");
        vis_pos_emb  = refFrom(vis_gguf, "v.position_embd.weight");
        vis_pre_ln_w = refFrom(vis_gguf, "v.pre_ln.weight");
        vis_pre_ln_b = refFrom(vis_gguf, "v.pre_ln.bias");
        vis_mm1_w    = refFrom(vis_gguf, "mm.1.weight");
        vis_mm2_w    = refFrom(vis_gguf, "mm.2.weight");

        for (uint32_t i = 0; i < VIS_LAYERS; ++i) {
            std::string p = "v.blk." + std::to_string(i) + ".";
            auto& b = vis_blks[i];
            b.ln1_w    = refFrom(vis_gguf, p + "ln1.weight");
            b.ln1_b    = refFrom(vis_gguf, p + "ln1.bias");
            b.ln2_w    = refFrom(vis_gguf, p + "ln2.weight");
            b.ln2_b    = refFrom(vis_gguf, p + "ln2.bias");
            b.ls1_w    = refFrom(vis_gguf, p + "ls1.weight");
            b.ls2_w    = refFrom(vis_gguf, p + "ls2.weight");
            b.wq       = refFrom(vis_gguf, p + "attn_q.weight");
            b.bq       = refFrom(vis_gguf, p + "attn_q.bias");
            b.wk       = refFrom(vis_gguf, p + "attn_k.weight");
            b.bk       = refFrom(vis_gguf, p + "attn_k.bias");
            b.wv       = refFrom(vis_gguf, p + "attn_v.weight");
            b.bv       = refFrom(vis_gguf, p + "attn_v.bias");
            b.wo       = refFrom(vis_gguf, p + "attn_out.weight");
            b.bo       = refFrom(vis_gguf, p + "attn_out.bias");
            b.ffn_up_w = refFrom(vis_gguf, p + "ffn_up.weight");
            b.ffn_up_b = refFrom(vis_gguf, p + "ffn_up.bias");
            b.ffn_dn_w = refFrom(vis_gguf, p + "ffn_down.weight");
            b.ffn_dn_b = refFrom(vis_gguf, p + "ffn_down.bias");
        }
        has_vision = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("  Loaded native Metal 4.0 NAX Vision Encoder (%s, %.1f MB) in %.1f ms\n",
               mmproj_path.c_str(), vis_gguf.file_size / 1e6, ms);
    }

    void ensureVisionScratch(uint32_t N, uint32_t rgb_bytes) {
        if (rgb_bytes > vis_cap_rgb) {
            vis_cap_rgb = std::max(rgb_bytes, vis_cap_rgb * 2u);
            vis_b_rgb = allocBuf(std::max<size_t>(256, vis_cap_rgb));
        }
        if (N > vis_cap_n) {
            vis_cap_n = std::max(N, std::max(1088u, vis_cap_n * 2u));
            uint32_t max_p = vis_cap_n;
            uint32_t max_m = (max_p + 3) / 4;
            vis_b_patches_h = allocBuf(uint64_t(max_p) * 1200 * sizeof(uint16_t));
            vis_b_patch_out = allocBuf(uint64_t(max_p) * VIS_D * sizeof(float));
            vis_b_x         = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(float));
            vis_b_x2        = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(float));
            vis_b_x_h       = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(uint16_t));
            vis_b_q         = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(float));
            vis_b_k         = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(float));
            vis_b_v         = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(float));
            vis_b_qh        = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(uint16_t));
            vis_b_kh        = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(uint16_t));
            vis_b_vh        = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(uint16_t));
            vis_b_ao_h      = allocBuf(uint64_t(vis_cap_n) * VIS_D * sizeof(uint16_t));
            vis_b_ffn_h     = allocBuf(uint64_t(vis_cap_n) * VIS_FF * sizeof(uint16_t));
            vis_b_merge_h   = allocBuf(uint64_t(max_m) * VIS_FF * sizeof(uint16_t));
            vis_b_m1_h      = allocBuf(uint64_t(max_m) * VIS_FF * sizeof(uint16_t));
            vis_b_out       = allocBuf(uint64_t(max_m) * D * sizeof(float));
        }
    }

    static bool decodeImageBytesToRGB(const uint8_t* bytes, size_t len,
                                      std::vector<uint8_t>& rgb_out, uint32_t& out_w, uint32_t& out_h) {
        @autoreleasepool {
            CFDataRef data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull);
            if (!data) return false;
            CGImageSourceRef src = CGImageSourceCreateWithData(data, nil);
            CFRelease(data);
            if (!src) return false;
            CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nil);
            CFRelease(src);
            if (!img) return false;

            size_t w = CGImageGetWidth(img);
            size_t h = CGImageGetHeight(img);
            if (w == 0 || h == 0) { CGImageRelease(img); return false; }

            std::vector<uint8_t> rgba(w * h * 4, 0);
            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!cs) cs = CGColorSpaceCreateDeviceRGB();
            CGContextRef ctx = CGBitmapContextCreate(
                rgba.data(), w, h, 8, w * 4, cs,
                (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
            CGColorSpaceRelease(cs);
            if (!ctx) { CGImageRelease(img); return false; }
            CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
            CGContextRelease(ctx);
            CGImageRelease(img);

            // Composite transparency onto Inkling2's exact 8x8 checkerboard (204 / 153)
            rgb_out.resize(w * h * 3);
            for (size_t y = 0; y < h; ++y) {
                size_t yr = y >> 3;
                for (size_t x = 0; x < w; ++x) {
                    const uint8_t* p = rgba.data() + (y * w + x) * 4;
                    uint8_t* d = rgb_out.data() + (y * w + x) * 3;
                    uint32_t a = p[3];
                    if (a == 255) {
                        d[0] = p[0]; d[1] = p[1]; d[2] = p[2];
                    } else {
                        uint32_t bg = (((yr + (x >> 3)) & 1u) == 0u) ? 204u : 153u;
                        uint32_t add = (bg * (255u - a) + 127u) / 255u;
                        d[0] = (uint8_t)std::min<uint32_t>(255u, p[0] + add);
                        d[1] = (uint8_t)std::min<uint32_t>(255u, p[1] + add);
                        d[2] = (uint8_t)std::min<uint32_t>(255u, p[2] + add);
                    }
                }
            }
            out_w = (uint32_t)w;
            out_h = (uint32_t)h;
            return true;
        }
    }

    void encodeVisGemm(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_h, const TensorRef& w_ref,
                       const TensorRef* b_ref, const TensorRef* ls_ref, id<MTLBuffer> res_in,
                       id<MTLBuffer> y_f32, id<MTLBuffer> y_h,
                       uint32_t N, uint32_t M, uint32_t K, uint32_t mode) {
        VisGemmParams gp{N, M, K, (b_ref && b_ref->valid) ? 1u : 0u, mode};
        [enc setComputePipelineState:p_vis_gemm_f16_nax];
        [enc setBuffer:x_h offset:0 atIndex:0];
        [enc setBuffer:visWeightsBuf offset:w_ref.offset atIndex:1];
        [enc setBuffer:(b_ref && b_ref->valid ? visWeightsBuf : b_dummy) offset:(b_ref && b_ref->valid ? b_ref->offset : 0) atIndex:2];
        [enc setBuffer:(ls_ref && ls_ref->valid ? visWeightsBuf : b_dummy) offset:(ls_ref && ls_ref->valid ? ls_ref->offset : 0) atIndex:3];
        [enc setBuffer:(res_in ? res_in : b_dummy) offset:0 atIndex:4];
        [enc setBuffer:(y_f32 ? y_f32 : b_dummy) offset:0 atIndex:5];
        [enc setBuffer:(y_h ? y_h : b_dummy) offset:0 atIndex:6];
        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encodeImageRGB(const uint8_t* rgb_u8, uint32_t W_orig, uint32_t H_orig,
                        std::vector<float>& out_embeds, uint32_t& out_mh, uint32_t& out_mw,
                        double* out_ms = nullptr) {
        if (!has_vision) throw std::runtime_error("Vision encoder not loaded (pass --mmproj)");
        auto t0 = std::chrono::high_resolution_clock::now();

        const uint32_t unit = VIS_PATCH * VIS_MERGE; // 40
        const uint32_t mh = (H_orig + unit - 1) / unit;
        const uint32_t mw = (W_orig + unit - 1) / unit;
        const uint32_t H_pad = mh * unit;
        const uint32_t W_pad = mw * unit;
        const uint32_t gh = mh * VIS_MERGE;
        const uint32_t gw = mw * VIS_MERGE;
        const uint32_t P = gh * gw;
        const uint32_t N = 1 + P;
        const uint32_t N_out = mh * mw;

        uint32_t rgb_bytes = W_orig * H_orig * 3;
        ensureVisionScratch(N, rgb_bytes);
        std::memcpy(vis_b_rgb.contents, rgb_u8, rgb_bytes);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Extract 20x20x3 patches (padded with -1.0 raw, normalized to [-1, 1])
            VisPatchParams pp{H_orig, W_orig, H_pad, W_pad, gh, gw};
            [enc setComputePipelineState:p_vis_extract_patches];
            [enc setBuffer:vis_b_rgb offset:0 atIndex:0];
            [enc setBuffer:vis_b_patches_h offset:0 atIndex:1];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Patch embedding: [P, 1200] @ [1024, 1200]^T -> [P, 1024]
            encodeVisGemm(enc, vis_b_patches_h, vis_patch_w, nullptr, nullptr, nil, vis_b_patch_out, nil, P, VIS_D, 1200, 0);

            // 3. Bilinear 32x32 PosEmbed + CLS token + Pre-LayerNorm -> vis_b_x [N, 1024]
            [enc setComputePipelineState:p_vis_pos_cls_preln];
            [enc setBuffer:vis_b_patch_out offset:0 atIndex:0];
            [enc setBuffer:visWeightsBuf offset:vis_cls_emb.offset atIndex:1];
            [enc setBuffer:visWeightsBuf offset:vis_cls_pos.offset atIndex:2];
            [enc setBuffer:visWeightsBuf offset:vis_pos_emb.offset atIndex:3];
            [enc setBuffer:visWeightsBuf offset:vis_pre_ln_w.offset atIndex:4];
            [enc setBuffer:visWeightsBuf offset:vis_pre_ln_b.offset atIndex:5];
            [enc setBuffer:vis_b_x offset:0 atIndex:6];
            [enc setBytes:&pp length:sizeof(pp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 4. 23 Vision Transformer Blocks
            VisRopeParams rp{N, gh, gw, 1.0f / sqrtf((float)VIS_HD)};
            VisAttnParams ap{N, VIS_H};
            for (uint32_t l = 0; l < VIS_LAYERS; ++l) {
                const auto& B = vis_blks[l];

                // LN1 -> half
                [enc setComputePipelineState:p_vis_layernorm_f16];
                [enc setBuffer:vis_b_x offset:0 atIndex:0];
                [enc setBuffer:visWeightsBuf offset:B.ln1_w.offset atIndex:1];
                [enc setBuffer:visWeightsBuf offset:B.ln1_b.offset atIndex:2];
                [enc setBuffer:vis_b_x_h offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Fused Single-Dispatch Q+K+V NAX GEMM (V_h directly head-major half!)
                VisQKVParams qkvp{B.wq.offset, B.bq.offset, B.wk.offset, B.bk.offset, B.wv.offset, B.bv.offset, N};
                [enc setComputePipelineState:p_vis_qkv_fused_nax];
                [enc setBuffer:vis_b_x_h offset:0 atIndex:0];
                [enc setBuffer:visWeightsBuf offset:0 atIndex:1];
                [enc setBuffer:vis_b_q offset:0 atIndex:2];
                [enc setBuffer:vis_b_k offset:0 atIndex:3];
                [enc setBuffer:vis_b_vh offset:0 atIndex:4];
                [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(VIS_D / 64, (N + 63) / 64, 3) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Axial 2D RoPE + Q scale + Head-Major half pack (Q & K only; V_h already packed!)
                [enc setComputePipelineState:p_vis_rope_qkv_pack];
                [enc setBuffer:vis_b_q offset:0 atIndex:0];
                [enc setBuffer:vis_b_k offset:0 atIndex:1];
                [enc setBuffer:vis_b_qh offset:0 atIndex:2];
                [enc setBuffer:vis_b_kh offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(VIS_H, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // Bidirectional NAX FlashAttention (BQ=64, BKV=32, HD=64) -> vis_b_ao_h [N, 1024] half
                [enc setComputePipelineState:p_vis_flash_attn_nax];
                [enc setBuffer:vis_b_qh offset:0 atIndex:0];
                [enc setBuffer:vis_b_kh offset:0 atIndex:1];
                [enc setBuffer:vis_b_vh offset:0 atIndex:2];
                [enc setBuffer:vis_b_ao_h offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(VIS_H, (N + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Attn Out + bias * ls1 + residual -> vis_b_x2 (separate buffer: never alias res_in == y_f32 in cooperative_tensor!)
                encodeVisGemm(enc, vis_b_ao_h, B.wo, &B.bo, &B.ls1_w, vis_b_x, vis_b_x2, nil, N, VIS_D, VIS_D, 3);

                // LN2 -> half
                [enc setComputePipelineState:p_vis_layernorm_f16];
                [enc setBuffer:vis_b_x2 offset:0 atIndex:0];
                [enc setBuffer:visWeightsBuf offset:B.ln2_w.offset atIndex:1];
                [enc setBuffer:visWeightsBuf offset:B.ln2_b.offset atIndex:2];
                [enc setBuffer:vis_b_x_h offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // FFN Up + bias + GELU_ERF -> vis_b_ffn_h [N, 4096] half
                encodeVisGemm(enc, vis_b_x_h, B.ffn_up_w, &B.ffn_up_b, nullptr, nil, nil, vis_b_ffn_h, N, VIS_FF, VIS_D, 2);

                // FFN Down + bias * ls2 + residual -> vis_b_x
                encodeVisGemm(enc, vis_b_ffn_h, B.ffn_dn_w, &B.ffn_dn_b, &B.ls2_w, vis_b_x2, vis_b_x, nil, N, VIS_D, VIS_FF, 3);
            }

            // 5. 2x2 Spatial Merge (drop CLS) -> vis_b_merge_h [N_out, 4096] half
            VisMergeParams mp{gh, gw, mh, mw};
            [enc setComputePipelineState:p_vis_spatial_merge_h];
            [enc setBuffer:vis_b_x offset:0 atIndex:0];
            [enc setBuffer:vis_b_merge_h offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 6. Projector MLP: mm.1 (4096->4096, GELU_ERF, no bias) -> mm.2 (4096->2304, no bias)
            encodeVisGemm(enc, vis_b_merge_h, vis_mm1_w, nullptr, nullptr, nil, nil, vis_b_m1_h, N_out, VIS_FF, VIS_FF, 2);
            encodeVisGemm(enc, vis_b_m1_h, vis_mm2_w, nullptr, nullptr, nil, vis_b_out, nil, N_out, D, VIS_FF, 0);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
        }

        out_embeds.resize(uint64_t(N_out) * D);
        std::memcpy(out_embeds.data(), vis_b_out.contents, out_embeds.size() * sizeof(float));
        out_mh = mh; out_mw = mw;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (out_ms) *out_ms = ms;
    }

    void testVisionOracle() {
        printf("\n=== Native Metal 4.0 NAX Vision Encoder Oracle & Speed Test ===\n");
        // Test 1: 120x120 solid white (255,255,255 -> 1.0f) — matches llama-mtmd-debug --image white -n 120!
        {
            std::vector<uint8_t> rgb(120 * 120 * 3, 255);
            std::vector<float> emb; uint32_t mh = 0, mw = 0; double ms = 0;
            encodeImageRGB(rgb.data(), 120, 120, emb, mh, mw, &ms); // warmup
            encodeImageRGB(rgb.data(), 120, 120, emb, mh, mw, &ms);
            double sum = 0; for (float v : emb) sum += v;
            printf("[white 120x120] grid=%ux%u (%zu toks) | %.2f ms | sum=%.4f\n", mh, mw, emb.size() / D, ms, sum);
            printf("  tok0[0..2]  = [%.4f, %.4f, %.4f] (llama ref: [-0.1803, -0.0539, -0.1245])\n", emb[0], emb[1], emb[2]);
            printf("  tok0[-3..]  = [%.4f, %.4f, %.4f] (llama ref: [ 0.0833,  0.1983,  0.0171])\n", emb[D-3], emb[D-2], emb[D-1]);
            printf("  tok1[0..2]  = [%.4f, %.4f, %.4f] (llama ref: [-0.0466, -0.1369, -0.0107])\n", emb[D+0], emb[D+1], emb[D+2]);
            printf("  tok8[0..2]  = [%.4f, %.4f, %.4f] (llama ref: [-0.1101, -0.0796,  0.0877])\n", emb[8*D+0], emb[8*D+1], emb[8*D+2]);
        }
        // Test 2: Latency sweep across 640x640, 1024x768, 1280x720
        const uint32_t sizes[][2] = {{640, 640}, {1024, 768}, {1280, 720}};
        for (auto& sz : sizes) {
            uint32_t W = sz[0], H = sz[1];
            std::vector<uint8_t> rgb(W * H * 3);
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x) {
                    rgb[(y * W + x) * 3 + 0] = (uint8_t)((x * 255) / W);
                    rgb[(y * W + x) * 3 + 1] = (uint8_t)((y * 255) / H);
                    rgb[(y * W + x) * 3 + 2] = (uint8_t)(((x + y) * 255) / (W + H));
                }
            std::vector<float> emb; uint32_t mh = 0, mw = 0; double ms = 0, best_ms = 1e9;
            encodeImageRGB(rgb.data(), W, H, emb, mh, mw, &ms); // warmup
            for (int it = 0; it < 5; ++it) {
                encodeImageRGB(rgb.data(), W, H, emb, mh, mw, &ms);
                best_ms = std::min(best_ms, ms);
            }
            printf("[%ux%u] patches=%u -> %u LM toks | best=%.2f ms (%.0f patches/s)\n",
                   W, H, 1 + 4 * mh * mw, mh * mw, best_ms, (4.0 * mh * mw) / (best_ms / 1000.0));
        }
    }

    void reset() {
        cur_pos = 0;
        live_tokens.clear();
        live_dspark_synced = false;
        ckpt_prompt.valid = false;
        ckpt_sys.valid = false;
        std::memset(b_conv_k_all.contents,    0, b_conv_k_all.length);
        std::memset(b_conv_v_all.contents,    0, b_conv_v_all.length);
        std::memset(b_conv_attn_all.contents, 0, b_conv_attn_all.length);
        std::memset(b_conv_mlp_all.contents,  0, b_conv_mlp_all.length);
    }

    size_t swaSnapshotBytes() const {
        size_t tot = 0;
        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            uint32_t ip = (s < N_PHYS) ? s : (CORE_START + (s - N_PHYS) % (CORE_END - CORE_START));
            if (layers[ip].is_swa) tot += k_cache[s].length + v_cache[s].length;
        }
        if (has_dspark) {
            for (uint32_t i = 0; i < DS_LAYERS; ++i) {
                if (ds_layers[i].is_swa) tot += ds_k_cache[i].length + ds_v_cache[i].length;
            }
        }
        return tot;
    }

    size_t convSnapshotBytes() const {
        return b_conv_k_all.length + b_conv_v_all.length + b_conv_attn_all.length + b_conv_mlp_all.length;
    }

    void saveCheckpoint(PrefixCkpt& ck, const int32_t* toks, size_t n_toks, bool ds_sync, bool has_nxt = false, int32_t nxt = 0) {
        ck.tokens.assign(toks, toks + n_toks);
        ck.swa_kv.resize(swaSnapshotBytes());
        uint8_t* dst = ck.swa_kv.data();
        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            uint32_t ip = (s < N_PHYS) ? s : (CORE_START + (s - N_PHYS) % (CORE_END - CORE_START));
            if (!layers[ip].is_swa) continue;
            std::memcpy(dst, k_cache[s].contents, k_cache[s].length); dst += k_cache[s].length;
            std::memcpy(dst, v_cache[s].contents, v_cache[s].length); dst += v_cache[s].length;
        }
        if (has_dspark) {
            for (uint32_t i = 0; i < DS_LAYERS; ++i) {
                if (!ds_layers[i].is_swa) continue;
                std::memcpy(dst, ds_k_cache[i].contents, ds_k_cache[i].length); dst += ds_k_cache[i].length;
                std::memcpy(dst, ds_v_cache[i].contents, ds_v_cache[i].length); dst += ds_v_cache[i].length;
            }
        }
        ck.conv_state.resize(convSnapshotBytes());
        uint8_t* cd = ck.conv_state.data();
        std::memcpy(cd, b_conv_k_all.contents,    b_conv_k_all.length);    cd += b_conv_k_all.length;
        std::memcpy(cd, b_conv_v_all.contents,    b_conv_v_all.length);    cd += b_conv_v_all.length;
        std::memcpy(cd, b_conv_attn_all.contents, b_conv_attn_all.length); cd += b_conv_attn_all.length;
        std::memcpy(cd, b_conv_mlp_all.contents,  b_conv_mlp_all.length);
        if (has_dspark && ds_sync && ds_b_frnn) {
            ck.ds_frnn.resize(D);
            std::memcpy(ck.ds_frnn.data(), ds_b_frnn.contents, D * sizeof(float));
        } else {
            ck.ds_frnn.clear();
        }
        ck.has_next_tok = has_nxt;
        ck.next_tok = nxt;
        ck.dspark_synced = ds_sync;
        ck.valid = true;
    }

    void restoreCheckpoint(const PrefixCkpt& ck) {
        const uint8_t* src = ck.swa_kv.data();
        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            uint32_t ip = (s < N_PHYS) ? s : (CORE_START + (s - N_PHYS) % (CORE_END - CORE_START));
            if (!layers[ip].is_swa) continue;
            std::memcpy(k_cache[s].contents, src, k_cache[s].length); src += k_cache[s].length;
            std::memcpy(v_cache[s].contents, src, v_cache[s].length); src += v_cache[s].length;
        }
        if (has_dspark) {
            for (uint32_t i = 0; i < DS_LAYERS; ++i) {
                if (!ds_layers[i].is_swa) continue;
                std::memcpy(ds_k_cache[i].contents, src, ds_k_cache[i].length); src += ds_k_cache[i].length;
                std::memcpy(ds_v_cache[i].contents, src, ds_v_cache[i].length); src += ds_v_cache[i].length;
            }
        }
        const uint8_t* cs = ck.conv_state.data();
        std::memcpy(b_conv_k_all.contents,    cs, b_conv_k_all.length);    cs += b_conv_k_all.length;
        std::memcpy(b_conv_v_all.contents,    cs, b_conv_v_all.length);    cs += b_conv_v_all.length;
        std::memcpy(b_conv_attn_all.contents, cs, b_conv_attn_all.length); cs += b_conv_attn_all.length;
        std::memcpy(b_conv_mlp_all.contents,  cs, b_conv_mlp_all.length);
        if (has_dspark && !ck.ds_frnn.empty() && ds_b_frnn) {
            std::memcpy(ds_b_frnn.contents, ck.ds_frnn.data(), D * sizeof(float));
        }
        cur_pos = (uint32_t)ck.tokens.size();
    }

    void encodeCastF32ToF16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint64_t soff,
                            id<MTLBuffer> dst, uint64_t doff, uint32_t n_elem) {
        uint32_t n4 = n_elem >> 2;
        [enc setComputePipelineState:p_f32_to_f16];
        [enc setBuffer:src offset:soff atIndex:0];
        [enc setBuffer:dst offset:doff atIndex:1];
        [enc setBytes:&n4 length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeGemmQ4ANaxHalfX(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wbuf, const TensorRef& W,
                               id<MTLBuffer> X_h, uint64_t xh_off, id<MTLBuffer> Y, uint64_t y_off,
                               uint32_t M, uint32_t K, uint32_t B) {
        GemvParams p{M, K, B};
        id<MTLBuffer> qsBuf = (wbuf == dsWeightsBuf) ? dsQ4aQsBuf : q4aQsBuf;
        id<MTLBuffer> dBuf  = (wbuf == dsWeightsBuf) ? dsQ4aDBuf  : q4aDBuf;
        [enc setComputePipelineState:p_gemm_q4a_nax];
        [enc setBuffer:qsBuf offset:W.q4a_blk * 16 atIndex:0];
        [enc setBuffer:dBuf  offset:W.q4a_blk * 2  atIndex:1];
        [enc setBuffer:X_h offset:xh_off atIndex:2];
        [enc setBuffer:Y offset:y_off atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encodeGemmQ8_0NaxHalfX(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wbuf, const TensorRef& W,
                                id<MTLBuffer> X_h, uint64_t xh_off, id<MTLBuffer> Y, uint64_t y_off,
                                uint32_t M, uint32_t K, uint32_t B) {
        GemvParams p{M, K, B};
        [enc setComputePipelineState:p_gemm_q8_0_nax];
        [enc setBuffer:wbuf offset:W.offset atIndex:0];
        [enc setBuffer:X_h offset:xh_off atIndex:1];
        [enc setBuffer:Y offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encodeGemvBuf(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wbuf, const TensorRef& W,
                       id<MTLBuffer> X, uint64_t x_off, id<MTLBuffer> Y, uint64_t y_off,
                       uint32_t M, uint32_t K, uint32_t B) {
        GemvParams p{M, K, B};
        if (W.has_q2 && wbuf == weightsBuf && B <= MAX_B) {
            [enc setComputePipelineState:(B == 1 ? p_gemv_q2_b1 : p_gemv_q2_fc[B])];
            [enc setBuffer:attnQ2QsBuf offset:W.q2_blk * 8 atIndex:0];
            [enc setBuffer:attnQ2DBuf  offset:W.q2_blk * 4 atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((B == 1 ? (M + 7) / 8 : (M + 15) / 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (W.has_q4a && wbuf == dsWeightsBuf && cfg_dspark_q2 && dsQ2QsBuf && B >= 2 && B <= MAX_B) {
            [enc setComputePipelineState:p_gemm_q2s32_mma128[B]];
            [enc setBuffer:dsQ2QsBuf offset:W.q4a_blk * 8 atIndex:0];
            [enc setBuffer:dsQ2DBuf  offset:W.q4a_blk * 2 atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (W.has_q4a) {
            id<MTLBuffer> qsBuf = (wbuf == dsWeightsBuf) ? dsQ4aQsBuf : q4aQsBuf;
            id<MTLBuffer> dBuf  = (wbuf == dsWeightsBuf) ? dsQ4aDBuf  : q4aDBuf;
            if (B > MAX_B) {
                encodeCastF32ToF16(enc, X, x_off, b_pref_x_h, 0, B * K);
                encodeGemmQ4ANaxHalfX(enc, wbuf, W, b_pref_x_h, 0, Y, y_off, M, K, B);
                return;
            }
            [enc setComputePipelineState:(B == 1 ? p_gemv_q4a_b1 : p_gemv_q4a_fc[B])];
            [enc setBuffer:qsBuf offset:W.q4a_blk * 16 atIndex:0];
            [enc setBuffer:dBuf  offset:W.q4a_blk * 2  atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            if (B == 1) {
                [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (B <= 8) {
                [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (B > MAX_B && W.type == GGML_TYPE_Q8_0) {
            encodeCastF32ToF16(enc, X, x_off, b_pref_x_h, 0, B * K);
            encodeGemmQ8_0NaxHalfX(enc, wbuf, W, b_pref_x_h, 0, Y, y_off, M, K, B);
            return;
        }
        if (B == 1) {
            id<MTLComputePipelineState> pso = (W.type == GGML_TYPE_Q4_0) ? p_gemv_q4_b1
                                            : (W.type == GGML_TYPE_Q8_0) ? p_gemv_q8_b1 : p_gemv_bf16_b1;
            [enc setComputePipelineState:pso];
            [enc setBuffer:wbuf offset:W.offset atIndex:0];
            [enc setBuffer:X offset:x_off atIndex:1];
            [enc setBuffer:Y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = (W.type == GGML_TYPE_Q4_0) ? p_gemv_fc_q4[B]
                                            : (W.type == GGML_TYPE_Q8_0) ? p_gemv_fc_q8[B] : p_gemv_fc_bf16[B];
            [enc setComputePipelineState:pso];
            [enc setBuffer:wbuf offset:W.offset atIndex:0];
            [enc setBuffer:X offset:x_off atIndex:1];
            [enc setBuffer:Y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    void encodeGemv(id<MTLComputeCommandEncoder> enc, const TensorRef& W,
                    id<MTLBuffer> X, uint64_t x_off, id<MTLBuffer> Y, uint64_t y_off,
                    uint32_t M, uint32_t K, uint32_t B) {
        encodeGemvBuf(enc, weightsBuf, W, X, x_off, Y, y_off, M, K, B);
    }

    void encodeFusedQKV(id<MTLComputeCommandEncoder> enc, const PhysLayer& L,
                        id<MTLBuffer> Xbuf, bool same_qkv, uint32_t B) {
        if (B > MAX_B) {
            uint32_t n_in = (same_qkv && L.is_swa) ? 1u : 3u;
            encodeCastF32ToF16(enc, Xbuf, 0, b_pref_x_h, 0, n_in * B * D);
            // Q4A weights are addressed by block in the repacked buffers, Q8_0 weights by byte offset in the GGUF.
            const bool q8_0 = !L.wq.has_q4a;
            auto wsel = [&](const TensorRef& r) { return q8_0 ? r.offset : r.q4a_blk; };
            QKVPrefillParams qp{};
            qp.w_blk[0] = wsel(L.wq);    qp.m_rows[0] = H * HD;    qp.x_idx[0] = 0;
            qp.w_blk[1] = wsel(L.wgate); qp.m_rows[1] = H * HD;    qp.x_idx[1] = 0;
            qp.w_blk[2] = wsel(L.wrel);  qp.m_rows[2] = H * D_REL; qp.x_idx[2] = 0;
            qp.w_blk[3] = wsel(L.wk);    qp.m_rows[3] = HKV * HD;  qp.x_idx[3] = same_qkv ? 0 : 1;
            qp.w_blk[4] = wsel(L.wv);    qp.m_rows[4] = HKV * HD;  qp.x_idx[4] = same_qkv ? 0 : 2;
            if (L.is_swa) {
                qp.w_blk[5] = wsel(L.wsink); qp.m_rows[5] = H; qp.x_idx[5] = 0;
                qp.n_mats = 6;
            } else {
                qp.w_blk[5] = wsel(L.k_conv_proj); qp.m_rows[5] = HKV * 4; qp.x_idx[5] = 1;
                qp.w_blk[6] = wsel(L.v_conv_proj); qp.m_rows[6] = HKV * 4; qp.x_idx[6] = 2;
                qp.w_blk[7] = wsel(L.wsink);       qp.m_rows[7] = H;       qp.x_idx[7] = 0;
                qp.n_mats = 8;
            }
            qp.tile_start[0] = 0;
            for (uint32_t m = 0; m < qp.n_mats; ++m) qp.tile_start[m + 1] = qp.tile_start[m] + (qp.m_rows[m] + 63) / 64;
            qp.K = D; qp.B = B;
            uint32_t at = 0;
            if (q8_0) {
                [enc setComputePipelineState:p_fused_qkv_q8_0_nax];
                [enc setBuffer:weightsBuf offset:0 atIndex:at++];
            } else {
                [enc setComputePipelineState:p_fused_qkv_q4a_nax];
                [enc setBuffer:q4aQsBuf offset:0 atIndex:at++];
                [enc setBuffer:q4aDBuf  offset:0 atIndex:at++];
            }
            [enc setBuffer:b_pref_x_h offset:0 atIndex:at++];
            [enc setBuffer:b_q offset:0 atIndex:at++];
            [enc setBuffer:b_gate offset:0 atIndex:at++];
            [enc setBuffer:b_r offset:0 atIndex:at++];
            [enc setBuffer:b_k offset:0 atIndex:at++];
            [enc setBuffer:b_v offset:0 atIndex:at++];
            [enc setBuffer:(L.is_swa ? b_sink : b_dyn_k) offset:0 atIndex:at++];
            [enc setBuffer:(L.is_swa ? b_dummy : b_dyn_v) offset:0 atIndex:at++];
            [enc setBuffer:(L.is_swa ? b_dummy : b_sink) offset:0 atIndex:at++];
            [enc setBytes:&qp length:sizeof(qp) atIndex:at];
            [enc dispatchThreadgroups:MTLSizeMake(qp.tile_start[qp.n_mats], (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        QKVFusedParams fp{};
        bool use_q2 = L.wq.has_q2 && L.wgate.has_q2 && L.wrel.has_q2 && L.wsink.has_q2 &&
                      L.wk.has_q2 && L.wv.has_q2 && (L.is_swa || (L.k_conv_proj.has_q2 && L.v_conv_proj.has_q2));
        bool use_q4a = !use_q2 && L.wq.has_q4a && L.wgate.has_q4a && L.wrel.has_q4a && L.wsink.has_q4a &&
                       L.wk.has_q4a && L.wv.has_q4a && (L.is_swa || (L.k_conv_proj.has_q4a && L.v_conv_proj.has_q4a));
        auto woff = [&](const TensorRef& r) { return use_q2 ? r.q2_blk : (use_q4a ? r.q4a_blk : r.offset); };
        fp.w_off[0] = woff(L.wq);    fp.m_end[0] = 3072; fp.x_idx[0] = 0;
        fp.w_off[1] = woff(L.wgate); fp.m_end[1] = 6144; fp.x_idx[1] = 0;
        fp.w_off[2] = woff(L.wrel);  fp.m_end[2] = 6528; fp.x_idx[2] = 0;
        fp.w_off[3] = woff(L.wsink); fp.m_end[3] = 6552; fp.x_idx[3] = 0;
        fp.w_off[4] = woff(L.wk);    fp.m_end[4] = 7576; fp.x_idx[4] = same_qkv ? 0 : 1;
        fp.w_off[5] = woff(L.wv);    fp.m_end[5] = 8600; fp.x_idx[5] = same_qkv ? 0 : 2;
        fp.n_mats = 6; uint32_t tot = 8600;
        if (!L.is_swa) {
            fp.w_off[6] = woff(L.k_conv_proj); fp.m_end[6] = 8632; fp.x_idx[6] = 1;
            fp.w_off[7] = woff(L.v_conv_proj); fp.m_end[7] = 8664; fp.x_idx[7] = 2;
            fp.n_mats = 8; tot = 8664;
        }
        fp.K = D; fp.B = B;
        if (use_q2) {
            uint32_t rows_per_tg = (B == 1) ? 8 : 32;
            [enc setComputePipelineState:(B == 1 ? p_qkv_b1_q2 : p_qkv_fc_q2[B])];
            [enc setBuffer:attnQ2QsBuf offset:0 atIndex:0];
            [enc setBuffer:attnQ2DBuf  offset:0 atIndex:1];
            [enc setBuffer:Xbuf offset:0 atIndex:2];
            [enc setBuffer:b_q offset:0 atIndex:3]; [enc setBuffer:b_gate offset:0 atIndex:4];
            [enc setBuffer:b_r offset:0 atIndex:5]; [enc setBuffer:b_sink offset:0 atIndex:6];
            [enc setBuffer:b_k offset:0 atIndex:7]; [enc setBuffer:b_v offset:0 atIndex:8];
            [enc setBuffer:b_dyn_k offset:0 atIndex:9]; [enc setBuffer:b_dyn_v offset:0 atIndex:10];
            [enc setBytes:&fp length:sizeof(fp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((tot + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(B == 1 ? 64 : 128, 1, 1)];
            return;
        }
        // v11.2 Surgical Q2_S16 on wq + wgate ONLY (71% of QKV), crisp Q4A on wrel/wk/wv/conv/wsink!
        if (L.wq.has_q2 && L.wgate.has_q2 && !L.wk.has_q2 && L.wk.has_q4a) {
            QKVFusedParams fp_q2{};
            fp_q2.w_off[0] = L.wq.q2_blk;    fp_q2.m_end[0] = 3072; fp_q2.x_idx[0] = 0;
            fp_q2.w_off[1] = L.wgate.q2_blk; fp_q2.m_end[1] = 6144; fp_q2.x_idx[1] = 0;
            fp_q2.n_mats = 2; fp_q2.K = D; fp_q2.B = B;
            uint32_t rpt_q2 = (B == 1) ? 8 : 32;
            [enc setComputePipelineState:(B == 1 ? p_qkv_b1_q2 : p_qkv_fc_q2[B])];
            [enc setBuffer:attnQ2QsBuf offset:0 atIndex:0];
            [enc setBuffer:attnQ2DBuf  offset:0 atIndex:1];
            [enc setBuffer:Xbuf offset:0 atIndex:2];
            [enc setBuffer:b_q offset:0 atIndex:3]; [enc setBuffer:b_gate offset:0 atIndex:4];
            [enc setBuffer:b_r offset:0 atIndex:5]; [enc setBuffer:b_sink offset:0 atIndex:6];
            [enc setBuffer:b_k offset:0 atIndex:7]; [enc setBuffer:b_v offset:0 atIndex:8];
            [enc setBuffer:b_dyn_k offset:0 atIndex:9]; [enc setBuffer:b_dyn_v offset:0 atIndex:10];
            [enc setBytes:&fp_q2 length:sizeof(fp_q2) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((6144 + rpt_q2 - 1) / rpt_q2, 1, 1) threadsPerThreadgroup:MTLSizeMake(B == 1 ? 64 : 128, 1, 1)];

            QKVFusedParams fp_q4{};
            fp_q4.w_off[0] = L.wrel.q4a_blk; fp_q4.m_end[0] = 384;  fp_q4.x_idx[0] = 0;
            fp_q4.w_off[1] = L.wk.q4a_blk;   fp_q4.m_end[1] = 1408; fp_q4.x_idx[1] = same_qkv ? 0 : 1;
            fp_q4.w_off[2] = L.wv.q4a_blk;   fp_q4.m_end[2] = 2432; fp_q4.x_idx[2] = same_qkv ? 0 : 2;
            uint32_t tot_q4 = 0;
            if (L.is_swa) {
                fp_q4.w_off[3] = L.wsink.q4a_blk; fp_q4.m_end[3] = 2456; fp_q4.x_idx[3] = 0;
                fp_q4.n_mats = 4; tot_q4 = 2456;
            } else {
                fp_q4.w_off[3] = L.k_conv_proj.q4a_blk; fp_q4.m_end[3] = 2464; fp_q4.x_idx[3] = 1;
                fp_q4.w_off[4] = L.v_conv_proj.q4a_blk; fp_q4.m_end[4] = 2496; fp_q4.x_idx[4] = 2;
                fp_q4.w_off[5] = L.wsink.q4a_blk;       fp_q4.m_end[5] = 2520; fp_q4.x_idx[5] = 0;
                fp_q4.n_mats = 6; tot_q4 = 2520;
            }
            fp_q4.K = D; fp_q4.B = B;
            uint32_t rpt_q4 = (B == 1) ? 8 : 32;
            [enc setComputePipelineState:(B == 1 ? p_qkv_b1_q4a : p_qkv_fc_q4a[B])];
            [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
            [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
            [enc setBuffer:Xbuf offset:0 atIndex:2];
            if (B == 1) {
                // B=1 maps mat 0..5 -> slots 3..8 sequentially!
                [enc setBuffer:b_r offset:0 atIndex:3]; [enc setBuffer:b_k offset:0 atIndex:4];
                [enc setBuffer:b_v offset:0 atIndex:5];
                if (L.is_swa) {
                    [enc setBuffer:b_sink offset:0 atIndex:6]; [enc setBuffer:b_dummy offset:0 atIndex:7]; [enc setBuffer:b_dummy offset:0 atIndex:8];
                } else {
                    [enc setBuffer:b_dyn_k offset:0 atIndex:6]; [enc setBuffer:b_dyn_v offset:0 atIndex:7]; [enc setBuffer:b_sink offset:0 atIndex:8];
                }
                [enc setBuffer:b_dummy offset:0 atIndex:9]; [enc setBuffer:b_dummy offset:0 atIndex:10];
            } else {
                // B>=2 maps: 0->3, 1->4, 2->5, 3->7, 4->8, 5(n_mats==6)->6!
                [enc setBuffer:b_r offset:0 atIndex:3]; [enc setBuffer:b_k offset:0 atIndex:4];
                [enc setBuffer:b_v offset:0 atIndex:5]; [enc setBuffer:b_sink offset:0 atIndex:6];
                [enc setBuffer:(L.is_swa ? b_sink : b_dyn_k) offset:0 atIndex:7];
                [enc setBuffer:(L.is_swa ? b_dummy : b_dyn_v) offset:0 atIndex:8];
                [enc setBuffer:b_dummy offset:0 atIndex:9]; [enc setBuffer:b_dummy offset:0 atIndex:10];
            }
            [enc setBytes:&fp_q4 length:sizeof(fp_q4) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((tot_q4 + rpt_q4 - 1) / rpt_q4, 1, 1) threadsPerThreadgroup:MTLSizeMake(B == 1 ? 64 : 128, 1, 1)];
            return;
        }
        if (use_q4a) {
            if (B >= 2) {
                // v11.1: put wsink (24 rows) LAST so every 32-row TG has 100% uniform x_idx!
                fp.w_off[0] = woff(L.wq);    fp.m_end[0] = 3072; fp.x_idx[0] = 0;
                fp.w_off[1] = woff(L.wgate); fp.m_end[1] = 6144; fp.x_idx[1] = 0;
                fp.w_off[2] = woff(L.wrel);  fp.m_end[2] = 6528; fp.x_idx[2] = 0;
                fp.w_off[3] = woff(L.wk);    fp.m_end[3] = 7552; fp.x_idx[3] = same_qkv ? 0 : 1;
                fp.w_off[4] = woff(L.wv);    fp.m_end[4] = 8576; fp.x_idx[4] = same_qkv ? 0 : 2;
                if (L.is_swa) {
                    fp.w_off[5] = woff(L.wsink); fp.m_end[5] = 8600; fp.x_idx[5] = 0;
                    fp.n_mats = 6; tot = 8600;
                } else {
                    fp.w_off[5] = woff(L.k_conv_proj); fp.m_end[5] = 8608; fp.x_idx[5] = 1;
                    fp.w_off[6] = woff(L.v_conv_proj); fp.m_end[6] = 8640; fp.x_idx[6] = 2;
                    fp.w_off[7] = woff(L.wsink);       fp.m_end[7] = 8664; fp.x_idx[7] = 0;
                    fp.n_mats = 8; tot = 8664;
                }
            }
            uint32_t rows_per_tg = (B == 1) ? 8 : 32;
            [enc setComputePipelineState:(B == 1 ? p_qkv_b1_q4a : p_qkv_fc_q4a[B])];
            [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
            [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
            [enc setBuffer:Xbuf offset:0 atIndex:2];
            [enc setBuffer:b_q offset:0 atIndex:3]; [enc setBuffer:b_gate offset:0 atIndex:4];
            [enc setBuffer:b_r offset:0 atIndex:5]; [enc setBuffer:b_sink offset:0 atIndex:6];
            [enc setBuffer:b_k offset:0 atIndex:7]; [enc setBuffer:b_v offset:0 atIndex:8];
            [enc setBuffer:b_dyn_k offset:0 atIndex:9]; [enc setBuffer:b_dyn_v offset:0 atIndex:10];
            [enc setBytes:&fp length:sizeof(fp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((tot + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(B == 1 ? 64 : 128, 1, 1)];
            return;
        }
        id<MTLComputePipelineState> pso;
        uint32_t rows_per_tg;
        if (B == 1) {
            pso = (L.wq.type == GGML_TYPE_Q4_0) ? p_qkv_b1_q4
                : (L.wq.type == GGML_TYPE_Q8_0) ? p_qkv_b1_q8 : p_qkv_b1_bf16;
            rows_per_tg = 8;
        } else {
            pso = (L.wq.type == GGML_TYPE_Q4_0) ? p_qkv_fc_q4[B]
                : (L.wq.type == GGML_TYPE_Q8_0) ? p_qkv_fc_q8[B] : p_qkv_fc_bf16[B];
            rows_per_tg = 4;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:weightsBuf offset:0 atIndex:0];
        [enc setBuffer:Xbuf offset:0 atIndex:1];
        [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBuffer:b_gate offset:0 atIndex:3];
        [enc setBuffer:b_r offset:0 atIndex:4]; [enc setBuffer:b_sink offset:0 atIndex:5];
        [enc setBuffer:b_k offset:0 atIndex:6]; [enc setBuffer:b_v offset:0 atIndex:7];
        [enc setBuffer:b_dyn_k offset:0 atIndex:8]; [enc setBuffer:b_dyn_v offset:0 atIndex:9];
        [enc setBytes:&fp length:sizeof(fp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((tot + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void encodeCopy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint64_t soff,
                    id<MTLBuffer> dst, uint64_t doff, uint32_t n) {
        [enc setComputePipelineState:p_copy];
        [enc setBuffer:src offset:soff atIndex:0];
        [enc setBuffer:dst offset:doff atIndex:1];
        [enc setBytes:&n length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeMix(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src0, uint64_t s0_off,
                   id<MTLBuffer> cur, id<MTLBuffer> qbuf, uint64_t qoff,
                   id<MTLBuffer> norm_buf, uint64_t norm_off,
                   id<MTLBuffer> out, uint32_t n_src, uint32_t n_q, uint32_t B, uint32_t apply_norm) {
        MixParams p{D, n_src, n_q, B, apply_norm, 1e-6f};
        [enc setComputePipelineState:p_mix];
        [enc setBuffer:src0 offset:s0_off atIndex:0];
        [enc setBuffer:cur offset:0 atIndex:1];
        [enc setBuffer:qbuf offset:qoff atIndex:2];
        [enc setBuffer:(norm_buf ? norm_buf : b_dummy) offset:norm_off atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeMixDual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src0, uint64_t s0_off,
                       id<MTLBuffer> cur, id<MTLBuffer> qbuf, uint64_t qoff,
                       id<MTLBuffer> out, id<MTLBuffer> out_norm, uint32_t n_src, uint32_t n_q, uint32_t B) {
        MixParams p{D, n_src, n_q, B, 0, 1e-6f};
        [enc setComputePipelineState:p_mix_dual];
        [enc setBuffer:src0 offset:s0_off atIndex:0];
        [enc setBuffer:cur offset:0 atIndex:1];
        [enc setBuffer:qbuf offset:qoff atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBuffer:out_norm offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeLoopCtrlMulti(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> cur_buf, id<MTLBuffer> cur_norm_buf,
                             id<MTLBuffer> msg_buf, id<MTLBuffer> msg_norm_buf, uint64_t msg_off,
                             const LoopLayer& lp, int c_start, uint32_t n_c, bool same_c,
                             id<MTLBuffer> norm_buf, uint64_t norm_off, uint32_t sep_w,
                             id<MTLBuffer> out_buf, uint32_t B) {
        uint32_t d_val = D, b_val = B, sc_val = same_c ? 1u : 0u;

        if (lp.down[c_start].has_q4a && cur_norm_buf != nil && msg_norm_buf != nil) {
            MultiLoopQ4AOffs o{};
            for (uint32_t i = 0; i < n_c; ++i) {
                o.down_blk[i] = lp.down[c_start + i].q4a_blk;
                o.gain_blk[i] = lp.gain[c_start + i].q4a_blk;
                o.forg_blk[i] = lp.forget[c_start + i].q4a_blk;
            }
            o.D = D; o.B = B; o.same_c = sc_val; o.sep_w = sep_w; o.eps = 1e-6f;
            // v10/v16: ZERO p_loop_prep! Metal 4 NAX for prefill (B > 8), FC GEMV for decode!
            if (B > MAX_B) {
                uint32_t n_cur = same_c ? 1u : n_c;
                uint64_t msg_h_off = uint64_t(3) * B * D * sizeof(uint16_t);
                encodeCastF32ToF16(enc, cur_norm_buf, 0, b_pref_x_h, 0, n_cur * B * D);
                encodeCastF32ToF16(enc, msg_norm_buf, msg_off, b_pref_x_h, msg_h_off, n_c * B * D);

                [enc setComputePipelineState:p_loop_dn_q4a_nax];
                [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
                [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
                [enc setBuffer:b_pref_x_h offset:0 atIndex:2];
                [enc setBuffer:b_pref_x_h offset:msg_h_off atIndex:3];
                [enc setBuffer:b_loop_gate offset:0 atIndex:4];
                [enc setBytes:&o length:sizeof(o) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, (B + 63) / 64, n_c) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encodeCastF32ToF16(enc, b_loop_gate, 0, b_pref_x_h, 0, n_c * B * 64);

                [enc setComputePipelineState:p_loop_ap_q4a_nax];
                [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
                [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
                [enc setBuffer:cur_buf offset:0 atIndex:2];
                [enc setBuffer:msg_buf offset:msg_off atIndex:3];
                [enc setBuffer:b_pref_x_h offset:0 atIndex:4];
                [enc setBuffer:out_buf offset:0 atIndex:5];
                [enc setBytes:&o length:sizeof(o) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, (B + 63) / 64, n_c) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_loop_dn_q4a_fc[B]];
                [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
                [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
                [enc setBuffer:cur_norm_buf offset:0 atIndex:2];
                [enc setBuffer:msg_norm_buf offset:msg_off atIndex:3];
                [enc setBuffer:b_loop_gate offset:0 atIndex:4];
                [enc setBytes:&o length:sizeof(o) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(32, n_c, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_loop_ap_q4a_fc[B]];
                [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
                [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
                [enc setBuffer:cur_buf offset:0 atIndex:2];
                [enc setBuffer:msg_buf offset:msg_off atIndex:3];
                [enc setBuffer:b_loop_gate offset:0 atIndex:4];
                [enc setBuffer:out_buf offset:0 atIndex:5];
                [enc setBytes:&o length:sizeof(o) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(D, n_c, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            float eps = 1e-6f;
            [enc setComputePipelineState:p_rms_multi];
            [enc setBuffer:out_buf offset:0 atIndex:0];
            [enc setBuffer:norm_buf offset:norm_off atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
            [enc setBytes:&sep_w length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, n_c, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }

        [enc setComputePipelineState:p_loop_prep];
        [enc setBuffer:cur_buf offset:0 atIndex:0];
        [enc setBuffer:msg_buf offset:msg_off atIndex:1];
        [enc setBuffer:b_loop_packed offset:0 atIndex:2];
        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4]; [enc setBytes:&sc_val length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_c, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MultiLoopOffs o{};
        for (uint32_t i = 0; i < n_c; ++i) {
            o.down_off[i] = lp.down[c_start + i].offset;
            o.gain_off[i] = lp.gain[c_start + i].offset;
            o.forg_off[i] = lp.forget[c_start + i].offset;
        }
        o.D = D; o.B = B; o.same_c = sc_val;
        uint32_t wtype = lp.down[c_start].type;
        [enc setComputePipelineState:(wtype == GGML_TYPE_Q4_0 ? p_loop_dn_q4 : wtype == GGML_TYPE_Q8_0 ? p_loop_dn_q8 : p_loop_dn_bf16)];
        [enc setBuffer:weightsBuf offset:0 atIndex:0];
        [enc setBuffer:b_loop_packed offset:0 atIndex:1];
        [enc setBuffer:b_loop_gate offset:0 atIndex:2];
        [enc setBytes:&o length:sizeof(o) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, B, n_c) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:(wtype == GGML_TYPE_Q4_0 ? p_loop_ap_q4 : wtype == GGML_TYPE_Q8_0 ? p_loop_ap_q8 : p_loop_ap_bf16)];
        [enc setBuffer:weightsBuf offset:0 atIndex:0];
        [enc setBuffer:cur_buf offset:0 atIndex:1];
        [enc setBuffer:msg_buf offset:msg_off atIndex:2];
        [enc setBuffer:b_loop_gate offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:0 atIndex:4];
        [enc setBytes:&o length:sizeof(o) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D, B, n_c) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        float eps = 1e-6f;
        [enc setComputePipelineState:p_rms_multi];
        [enc setBuffer:out_buf offset:0 atIndex:0];
        [enc setBuffer:norm_buf offset:norm_off atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
        [enc setBytes:&sep_w length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_c, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeConv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t w_off, id<MTLBuffer> dyn,
                    id<MTLBuffer> st, uint64_t st_off, id<MTLBuffer> st_his, uint64_t his_off,
                    id<MTLBuffer> out, id<MTLBuffer> res_add,
                    const ConvParams& cp, uint32_t add_res, bool save_hist) {
        if (!save_hist && cp.B > MAX_B && cp.has_dyn == 0) {
            [enc setComputePipelineState:p_shortconv_prefill];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:w_off atIndex:1];
            [enc setBuffer:st offset:st_off atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
            [enc setBuffer:res_add offset:0 atIndex:4]; [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc setBytes:&add_res length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(cp.C / 4, cp.B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_shortconv_save];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:st offset:st_off atIndex:1];
            [enc setBytes:&cp.C length:4 atIndex:2]; [enc setBytes:&cp.B length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(cp.C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (save_hist) {
            [enc setComputePipelineState:p_conv_spec];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:w_off atIndex:1];
            [enc setBuffer:dyn offset:0 atIndex:2]; [enc setBuffer:st offset:st_off atIndex:3];
            [enc setBuffer:st_his offset:his_off atIndex:4]; [enc setBuffer:out offset:0 atIndex:5];
            [enc setBuffer:res_add offset:0 atIndex:6]; [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc setBytes:&add_res length:4 atIndex:8];
        } else {
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:w_off atIndex:1];
            [enc setBuffer:dyn offset:0 atIndex:2]; [enc setBuffer:st offset:st_off atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4]; [enc setBuffer:res_add offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6]; [enc setBytes:&add_res length:4 atIndex:7];
        }
        [enc dispatchThreads:MTLSizeMake(cp.C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeLayer(id<MTLComputeCommandEncoder> enc, uint32_t il, uint32_t ip, uint32_t B,
                     uint32_t& n_blocks, const LoopLayer* loop, bool save_conv_hist, uint32_t pass_idx = 0, bool allow_pool = false,
                     uint32_t branch_b_start = 0) {
        const auto& L = layers[ip];
        const uint64_t stride_bd = uint64_t(B) * D * sizeof(float);
        const uint64_t kv_st_off = uint64_t(il) * HKV * HD * 3 * sizeof(float);
        const uint64_t kv_hi_off = uint64_t(il) * MAX_B * HKV * HD * 3 * sizeof(float);
        const uint64_t d_st_off  = uint64_t(il) * D * 3 * sizeof(float);
        const uint64_t d_hi_off  = uint64_t(il) * MAX_B * D * 3 * sizeof(float);

        bool same_qkv = (L.is_swa && loop == nullptr);
        id<MTLBuffer> qkv_in = b_mix_out;
        if (ip == 0) {
            uint32_t d_val = D, b_val = B, sw = 0; float eps = 1e-6f;
            [enc setComputePipelineState:p_rms_multi];
            [enc setBuffer:b_cur offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.attn_norm.offset atIndex:1];
            [enc setBuffer:b_mix_out offset:0 atIndex:2];
            [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
            [enc setBytes:&sw length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (loop == nullptr) {
            encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, L.attn_res_query.offset,
                      L.is_swa ? weightsBuf : L.packed_qkv_norms, L.is_swa ? L.attn_norm.offset : 0,
                      b_mix_out, n_blocks + 1, L.is_swa ? 1 : 3, B, L.is_swa ? 1 : 3);
        } else {
            encodeMixDual(enc, b_blocks, 0, b_cur, weightsBuf, L.attn_res_query.offset,
                          b_mix_out, b_mix_norm, n_blocks + 1, L.is_swa ? 1 : 3, B);
            encodeLoopCtrlMulti(enc, b_mix_out, b_mix_norm, b_msgs, b_msgs_norm, 0, *loop, 0, 3, L.is_swa,
                                L.is_swa ? weightsBuf : L.packed_qkv_norms, L.is_swa ? L.attn_norm.offset : 0,
                                L.is_swa ? 0u : 1u, b_ctrl_out, B);
            qkv_in = b_ctrl_out;
        }

        encodeFusedQKV(enc, L, qkv_in, same_qkv, B);

        // v8 Mega-Fused Conv_K + Conv_V + QKVR Prep (1 dispatch instead of 3, -96 barriers/pass!)
        {
            MegaQKVRParams mp{
                B, cur_pos, L.is_swa ? 1u : 0u, L.is_swa ? swa_cap : full_ctx, save_conv_hist ? 1u : 0u,
                22.627416610717773f, 8.0f, 1e-6f, 8192.0f, 0.10000000149011612f,
                L.is_swa ? (1.0f / std::sqrt(5.0f)) : (1.0f / 3.0f),
                branch_b_start
            };
            if (B > MAX_B && !save_conv_hist) {
                [enc setComputePipelineState:p_mega_qkvr_prefill];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2];
                [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.q_clip.offset atIndex:4];
                [enc setBuffer:weightsBuf offset:L.r_clip.offset atIndex:5];
                [enc setBuffer:weightsBuf offset:L.k_conv.offset atIndex:6];
                [enc setBuffer:weightsBuf offset:L.v_conv.offset atIndex:7];
                [enc setBuffer:b_dyn_k offset:0 atIndex:8];
                [enc setBuffer:b_dyn_v offset:0 atIndex:9];
                [enc setBuffer:b_conv_k_all offset:kv_st_off atIndex:10];
                [enc setBuffer:b_conv_v_all offset:kv_st_off atIndex:11];
                [enc setBuffer:k_cache[il] offset:0 atIndex:12];
                [enc setBuffer:v_cache[il] offset:0 atIndex:13];
                [enc setBytes:&mp length:sizeof(mp) atIndex:14];
                [enc setBuffer:b_q_h offset:0 atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(40, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:p_mega_qkvr_save];
                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                [enc setBuffer:b_conv_k_all offset:kv_st_off atIndex:2]; [enc setBuffer:b_conv_v_all offset:kv_st_off atIndex:3];
                [enc setBytes:&B length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:p_mega_qkvr];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2];
                [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.q_clip.offset atIndex:4];
                [enc setBuffer:weightsBuf offset:L.r_clip.offset atIndex:5];
                [enc setBuffer:weightsBuf offset:L.k_conv.offset atIndex:6];
                [enc setBuffer:weightsBuf offset:L.v_conv.offset atIndex:7];
                [enc setBuffer:b_dyn_k offset:0 atIndex:8];
                [enc setBuffer:b_dyn_v offset:0 atIndex:9];
                [enc setBuffer:b_conv_k_all offset:kv_st_off atIndex:10];
                [enc setBuffer:b_conv_v_all offset:kv_st_off atIndex:11];
                [enc setBuffer:b_conv_k_his_all offset:kv_hi_off atIndex:12];
                [enc setBuffer:b_conv_v_his_all offset:kv_hi_off atIndex:13];
                [enc setBuffer:k_cache[il] offset:0 atIndex:14];
                [enc setBuffer:v_cache[il] offset:0 atIndex:15];
                [enc setBytes:&mp length:sizeof(mp) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
        {
            if (B > MAX_B) {
                PrefillAttnParams pap{cur_pos, B, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, REL_EXT, 1.0f / std::sqrt(float(HD))};
                [enc setComputePipelineState:p_flash_attn_prefill];
                [enc setBuffer:b_q_h offset:0 atIndex:0]; [enc setBuffer:k_cache[il] offset:0 atIndex:1];
                [enc setBuffer:v_cache[il] offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.rel_bias.offset atIndex:4]; [enc setBuffer:b_sink offset:0 atIndex:5];
                [enc setBuffer:b_gate offset:0 atIndex:6]; [enc setBuffer:b_attn_o offset:0 atIndex:7];
                [enc setBytes:&pap length:sizeof(pap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(H, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (cur_pos >= 64) {
                uint32_t ns = (cur_pos >= 256) ? 8u : 4u;
                SplitAttnParams sp{cur_pos, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, REL_EXT, ns, 1.0f / std::sqrt(float(HD)), branch_b_start};
                [enc setComputePipelineState:p_attn_split];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:k_cache[il] offset:0 atIndex:1];
                [enc setBuffer:v_cache[il] offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.rel_bias.offset atIndex:4];
                [enc setBuffer:b_ap_m offset:0 atIndex:5]; [enc setBuffer:b_ap_l offset:0 atIndex:6];
                [enc setBuffer:b_ap_o offset:0 atIndex:7]; [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(HKV, ns, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_attn_red];
                [enc setBuffer:b_ap_m offset:0 atIndex:0]; [enc setBuffer:b_ap_l offset:0 atIndex:1];
                [enc setBuffer:b_ap_o offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_attn_o offset:0 atIndex:5];
                [enc setBytes:&ns length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                AttnParams ap{cur_pos, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, REL_EXT, 1.0f / std::sqrt(float(HD)), branch_b_start};
                [enc setComputePipelineState:p_attn];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:k_cache[il] offset:0 atIndex:1];
                [enc setBuffer:v_cache[il] offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.rel_bias.offset atIndex:4]; [enc setBuffer:b_sink offset:0 atIndex:5];
                [enc setBuffer:b_gate offset:0 atIndex:6]; [enc setBuffer:b_attn_o offset:0 atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        encodeGemv(enc, L.wo, b_attn_o, 0, b_wo, 0, D, H * HD, B);
        {
            bool boundary = (ip % 6 == 0);
            if (boundary) {
                encodeCopy(enc, b_cur, 0, b_blocks, uint64_t(n_blocks) * stride_bd, B * D);
                n_blocks++;
            }
            ConvParams cp{D, B, 0, 1, 1.0f / std::sqrt(5.0f), branch_b_start};
            encodeConv(enc, b_wo, L.attn_post_conv.offset, b_dummy, b_conv_attn_all, d_st_off,
                       b_conv_attn_his_all, d_hi_off, b_ffn_inp, b_cur, cp, boundary ? 0u : 1u, save_conv_hist);
        }

        if (loop == nullptr) {
            encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset,
                      weightsBuf, L.ffn_norm.offset, b_ffn_x, n_blocks + 1, 1, B, 1);
        } else {
            encodeMixDual(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset,
                          b_mix_out, b_mix_norm, n_blocks + 1, 1, B);
            encodeLoopCtrlMulti(enc, b_mix_out, b_mix_norm, b_msgs, b_msgs_norm, 3 * stride_bd, *loop, 3, 1, true,
                                weightsBuf, L.ffn_norm.offset, 0, b_ffn_x, B);
        }

        // Optional Pass-1 Selective MoE Skip (keeps ALL 48 Attention+ShortConv+Mix+Loop layers 100% intact!)
        if (pass_idx == 1 && ((cfg_skip_p1_moe == 1 && (ip & 1u)) || (cfg_skip_p1_moe == 2))) {
            encodeCopy(enc, b_ffn_inp, 0, b_cur, 0, B * D);
            return;
        }

        // Router (supports Layer-Aware, Pass-Selective, Batch-Pooled, and Free-Reuse Asymmetric Routing!)
        uint32_t tk_val = cfg_top_k;
        if (ip >= CORE_START && ip < CORE_END) {
            if (pass_idx == 0 && cfg_tk_p0 > 0) tk_val = cfg_tk_p0;
            else if (pass_idx == 1 && cfg_tk_p1 > 0) tk_val = cfg_tk_p1;
            else if (pass_idx == 2 && cfg_tk_p2 > 0) tk_val = cfg_tk_p2;
            else if (cfg_top_k_core > 0) tk_val = cfg_top_k_core;
        }
        bool use_prefill_moe = (B > MAX_B && L.has_nvfp4a);
        bool use_asym = (!use_prefill_moe && allow_pool && B >= 2 && cfg_moe_asym > 0 && tk_val >= 2);
        bool use_pool = (!use_prefill_moe && !use_asym && allow_pool && B >= 2 && cfg_moe_pool > 0);
        bool use_v12_nvfp4 = (!use_prefill_moe && !use_asym && !use_pool && B >= 2 && !L.has_moe_q2 && L.ffn_gate_up_exps.type == GGML_TYPE_NVFP4);
        uint32_t v12_mode = (use_v12_nvfp4 && allow_pool) ? cfg_moe_v12_mode : 0u;
        uint32_t dk_eff = std::min<uint32_t>(cfg_moe_draft_k, tk_val);
        uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
        if (v12_mode == 1 || v12_mode == 3) {
            v12_u_cap = std::min<uint32_t>(tk_val + (B - 1) * dk_eff, 64u);
        } else if (v12_mode == 4 || v12_mode == 5) {
            uint32_t extra = 0;
            if (B >= 2) extra += dk_eff;
            if (B >= 3) extra += dk_eff;
            if (B >= 4) extra += (dk_eff > 1u ? dk_eff - 1u : 1u);
            if (B >= 5) extra += (B - 4);
            v12_u_cap = std::min<uint32_t>(tk_val + extra, 64u);
        } else if (v12_mode == 6) {
            uint32_t n_near = (B > 1) ? std::min<uint32_t>(B - 1, 4u) : 0u;
            uint32_t n_far  = (B > 5) ? (B - 5) : 0u;
            v12_u_cap = std::min<uint32_t>(tk_val + n_near * dk_eff + n_far * std::min<uint32_t>(2u, dk_eff), 64u);
        }
        bool has_prebuilt_ul = (use_asym || use_pool || use_v12_nvfp4);
        uint32_t pool_u = use_pool ? std::min<uint32_t>(std::max<uint32_t>(cfg_moe_pool, tk_val), B * tk_val)
                        : use_asym ? std::min<uint32_t>(tk_val + (B - 1), 32u) : v12_u_cap;
        {
            uint32_t d_val = D; float ws = 8.0f;
            [enc setComputePipelineState:p_router1];
            [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.ffn_gate_inp.offset atIndex:1];
            [enc setBuffer:weightsBuf offset:L.exp_probs_b.offset atIndex:2]; [enc setBuffer:b_router_p offset:0 atIndex:3];
            [enc setBuffer:b_router_s offset:0 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (use_v12_nvfp4) {
                V12RouterParams vp{B, tk_val, cfg_moe_draft_k, v12_mode, ws, cfg_moe_mass_thresh};
                [enc setComputePipelineState:p_router_v12];
                [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
                [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
                [enc setBuffer:b_ulist offset:0 atIndex:4]; [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (use_asym) {
                PoolRouterParams pp{B, tk_val, pool_u, (FF_EXP + 3) / 4, (D + 7) / 8, ws};
                [enc setComputePipelineState:p_router_asym_topk];
                [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
                [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
                [enc setBuffer:b_ulist offset:0 atIndex:4]; [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (use_pool) {
                PoolRouterParams pp{B, tk_val, pool_u, (FF_EXP + 3) / 4, (D + 7) / 8, ws};
                [enc setComputePipelineState:p_router_pool_topk];
                [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
                [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
                [enc setBuffer:b_ulist offset:0 atIndex:4]; [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:p_router_topk];
                [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
                [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
                [enc setBytes:&ws length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }

        // MoE: v16 Batched Prefill / v9 Q2_LM / NVFP4A / NVFP4
        {
            MoeParams mp{D, FF_EXP, L.has_moe_q2 ? L.moe_q2_dshift : (L.ffn_gate_up_scale.valid ? 1u : 0u), tk_val, 4.0f, 25.0f};
            if (use_prefill_moe) {
                uint32_t b_val = B, d_val = D;
                [enc setComputePipelineState:p_moe_prefill_group];
                [enc setBuffer:b_top_ids offset:0 atIndex:0];
                [enc setBuffer:b_moe_pgroup offset:0 atIndex:1];
                [enc setBytes:&b_val length:4 atIndex:2];
                [enc setBytes:&tk_val length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_moe_gather_x_half];
                [enc setBuffer:b_ffn_x offset:0 atIndex:0];
                [enc setBuffer:b_moe_pgroup offset:0 atIndex:1];
                [enc setBuffer:b_moe_x_pack offset:0 atIndex:2];
                [enc setBytes:&d_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D / 4, B * tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                uint32_t max_tiles = std::min<uint32_t>(128u + (B * tk_val) / 64u, 512u);
                [enc setComputePipelineState:p_moe_gu_nvfp4a_prefill];
                [enc setBuffer:L.moe_gu_a_qs offset:0 atIndex:0];
                [enc setBuffer:L.moe_gu_a_d  offset:0 atIndex:1];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:2];
                [enc setBuffer:b_moe_x_pack offset:0 atIndex:3];
                [enc setBuffer:b_moe_pgroup offset:0 atIndex:4];
                [enc setBuffer:b_moe_h_h offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 31) / 32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                [enc setComputePipelineState:p_moe_dn_nvfp4a_prefill];
                [enc setBuffer:L.moe_dn_a_qs offset:0 atIndex:0];
                [enc setBuffer:L.moe_dn_a_d  offset:0 atIndex:1];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:2];
                [enc setBuffer:b_moe_h_h offset:0 atIndex:3];
                [enc setBuffer:b_moe_pgroup offset:0 atIndex:4];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_moe_red8_packed];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:0];
                [enc setBuffer:b_moe_pgroup offset:0 atIndex:1];
                [enc setBuffer:b_top_w offset:0 atIndex:2];
                [enc setBuffer:b_moe_y offset:0 atIndex:3];
                [enc setBytes:&d_val length:4 atIndex:4];
                [enc setBytes:&tk_val length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (L.has_moe_nf3 && B >= 2) {
                uint32_t d_val = D;
                [enc setComputePipelineState:p_moe_gu_dedup_nf3];
                [enc setBuffer:L.moe_gu_nf3_q2 offset:0 atIndex:0];
                [enc setBuffer:L.moe_gu_nf3_q1 offset:0 atIndex:1];
                [enc setBuffer:L.moe_gu_nf3_d  offset:0 atIndex:2];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:3];
                [enc setBuffer:b_ffn_x offset:0 atIndex:4]; [enc setBuffer:b_ulist offset:0 atIndex:5];
                [enc setBuffer:b_moe_h offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                [enc setComputePipelineState:p_moe_dn_dedup_nf3];
                [enc setBuffer:L.moe_dn_nf3_q2 offset:0 atIndex:0];
                [enc setBuffer:L.moe_dn_nf3_q1 offset:0 atIndex:1];
                [enc setBuffer:L.moe_dn_nf3_d  offset:0 atIndex:2];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBuffer:b_ulist offset:0 atIndex:5];
                [enc setBuffer:b_top_w offset:0 atIndex:6]; [enc setBuffer:b_moe_ypart offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (v12_mode > 0) {
                    [enc setComputePipelineState:p_moe_red8_masked];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_top_ids offset:0 atIndex:1];
                    [enc setBuffer:b_moe_y offset:0 atIndex:2];
                    [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&tk_val length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else if (L.has_moe_nf3) {
                uint32_t d_val = D;
                [enc setComputePipelineState:p_moe_gu_nf3_b1];
                [enc setBuffer:L.moe_gu_nf3_q2 offset:0 atIndex:0];
                [enc setBuffer:L.moe_gu_nf3_q1 offset:0 atIndex:1];
                [enc setBuffer:L.moe_gu_nf3_d  offset:0 atIndex:2];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:3];
                [enc setBuffer:b_ffn_x offset:0 atIndex:4]; [enc setBuffer:b_top_ids offset:0 atIndex:5];
                [enc setBuffer:b_moe_h offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                [enc setComputePipelineState:p_moe_dn_par_nf3_b1];
                [enc setBuffer:L.moe_dn_nf3_q2 offset:0 atIndex:0];
                [enc setBuffer:L.moe_dn_nf3_q1 offset:0 atIndex:1];
                [enc setBuffer:L.moe_dn_nf3_d  offset:0 atIndex:2];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBuffer:b_top_ids offset:0 atIndex:5];
                [enc setBuffer:b_top_w offset:0 atIndex:6]; [enc setBuffer:b_moe_ypart offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_moe_red8];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (L.has_moe_q2 && B >= 2) {
                uint32_t b_val = B, d_val = D;
                uint32_t gu_x = (FF_EXP + 3) / 4, dn_x = (D + 7) / 8;
                uint32_t grid_u = has_prebuilt_ul ? pool_u : std::min<uint32_t>(B * tk_val, 32u);
                if (!has_prebuilt_ul) {
                    [enc setComputePipelineState:p_moe_uniq];
                    [enc setBuffer:b_top_ids offset:0 atIndex:0]; [enc setBuffer:b_ulist offset:0 atIndex:1];
                    [enc setBytes:&b_val length:4 atIndex:2]; [enc setBytes:&gu_x length:4 atIndex:3];
                    [enc setBytes:&dn_x length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }

                [enc setComputePipelineState:p_moe_gu_dedup_q2];
                [enc setBuffer:L.moe_gu_q2_qs offset:0 atIndex:0]; [enc setBuffer:L.moe_gu_q2_d offset:0 atIndex:1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(gu_x, grid_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_moe_dn_dedup_q2];
                [enc setBuffer:L.moe_dn_q2_qs offset:0 atIndex:0]; [enc setBuffer:L.moe_dn_q2_d offset:0 atIndex:1];
                [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(dn_x, grid_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (use_asym) {
                    [enc setComputePipelineState:p_moe_red8_masked];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_top_ids offset:0 atIndex:1];
                    [enc setBuffer:b_moe_y offset:0 atIndex:2];
                    [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&tk_val length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else if (L.has_moe_q2) {
                uint32_t d_val = D;
                [enc setComputePipelineState:p_moe_gu_q2];
                [enc setBuffer:L.moe_gu_q2_qs offset:0 atIndex:0]; [enc setBuffer:L.moe_gu_q2_d offset:0 atIndex:1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_moe_dn_par_q2];
                [enc setBuffer:L.moe_dn_q2_qs offset:0 atIndex:0]; [enc setBuffer:L.moe_dn_q2_d offset:0 atIndex:1];
                [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_moe_red8];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (L.ffn_gate_up_exps.type == GGML_TYPE_NVFP4 && B >= 2) {
                uint32_t d_val = D;
                if (use_v12_nvfp4 && L.moe_vq_mode > 0) {
                    // v15.0b: Blazing-Fast Hadamard-Rotated SRAM-LUT FP16 VQ MoE (VQ4=2.50bpw / VQ3=3.08bpw!)
                    uint32_t ff_val = FF_EXP;
                    // 1. Exact orthogonal 64-pt FWHT on X [B, D] -> FP16 b_ffn_x_h
                    [enc setComputePipelineState:p_fwht64];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:0];
                    [enc setBuffer:b_ffn_x_h offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((D / 64) + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    if (L.moe_vq_mode == 1 || L.moe_vq_mode == 3 || L.moe_vq_mode == 4) {
                        mp.has_scale = (L.moe_vq_mode == 3) ? 2u : ((L.moe_vq_mode == 4) ? 1u : 0u); // 2=S16(dsh=0), 1=S32(dsh=1), 0=S64(dsh=2)
                        [enc setComputePipelineState:p_moe_gu_vq4];
                        [enc setBuffer:L.moe_gu_vq_idx offset:0 atIndex:0];
                        [enc setBuffer:L.moe_gu_vq_meta offset:0 atIndex:1];
                        [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:2];
                        [enc setBuffer:b_ffn_x_h offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                        [enc setBuffer:b_moe_h offset:0 atIndex:5]; [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        // Rotate active H [B*8, FF] -> FP16 b_moe_h_h for Down projection (skips empty top_ids<0 slots!)
                        [enc setComputePipelineState:p_fwht64_masked];
                        [enc setBuffer:b_moe_h offset:0 atIndex:0];
                        [enc setBuffer:b_moe_h_h offset:0 atIndex:1];
                        [enc setBuffer:b_top_ids offset:0 atIndex:2];
                        [enc setBytes:&ff_val length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(((FF_EXP / 64) + 3) / 4, B * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        mp.has_scale = (L.moe_vq_mode == 3) ? 2u : ((L.moe_vq_mode == 4) ? 1u : 0u);
                        [enc setComputePipelineState:p_moe_dn_vq4];
                        [enc setBuffer:L.moe_dn_vq_idx offset:0 atIndex:0];
                        [enc setBuffer:L.moe_dn_vq_meta offset:0 atIndex:1];
                        [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:2];
                        [enc setBuffer:b_moe_h_h offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                        [enc setBuffer:b_top_w offset:0 atIndex:5]; [enc setBuffer:b_moe_ypart offset:0 atIndex:6];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_moe_gu_vq3];
                        [enc setBuffer:L.moe_gu_vq_idx offset:0 atIndex:0];
                        [enc setBuffer:L.moe_gu_vq_meta offset:0 atIndex:1];
                        [enc setBuffer:L.moe_gu_vq_d offset:0 atIndex:2];
                        [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:3];
                        [enc setBuffer:b_ffn_x_h offset:0 atIndex:4]; [enc setBuffer:b_ulist offset:0 atIndex:5];
                        [enc setBuffer:b_moe_h offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        [enc setComputePipelineState:p_fwht64];
                        [enc setBuffer:b_moe_h offset:0 atIndex:0];
                        [enc setBuffer:b_moe_h_h offset:0 atIndex:1];
                        [enc setBytes:&ff_val length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(((FF_EXP / 64) + 3) / 4, B * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                        [enc setComputePipelineState:p_moe_dn_vq3];
                        [enc setBuffer:L.moe_dn_vq_idx offset:0 atIndex:0];
                        [enc setBuffer:L.moe_dn_vq_meta offset:0 atIndex:1];
                        [enc setBuffer:L.moe_dn_vq_d offset:0 atIndex:2];
                        [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:3];
                        [enc setBuffer:b_moe_h_h offset:0 atIndex:4]; [enc setBuffer:b_ulist offset:0 atIndex:5];
                        [enc setBuffer:b_top_w offset:0 atIndex:6]; [enc setBuffer:b_moe_ypart offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }

                    if (v12_mode > 0) {
                        [enc setComputePipelineState:p_moe_red8_masked];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_top_ids offset:0 atIndex:1];
                        [enc setBuffer:b_moe_y offset:0 atIndex:2];
                        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&tk_val length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_moe_red8];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                        [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                } else if (use_v12_nvfp4 && L.has_nvfp4a) {
                    // v14.4: 100% Bit-Exact 128B-Aligned Split NVFP4A + Direct Dispatch (ZERO indirect stall!)
                    [enc setComputePipelineState:p_moe_gu_nvfp4a_dedup];
                    [enc setBuffer:L.moe_gu_a_qs offset:0 atIndex:0];
                    [enc setBuffer:L.moe_gu_a_d  offset:0 atIndex:1];
                    [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:2];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                    [enc setBuffer:b_moe_h offset:0 atIndex:5]; [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                    [enc setComputePipelineState:p_moe_dn_nvfp4a_dedup];
                    [enc setBuffer:L.moe_dn_a_qs offset:0 atIndex:0];
                    [enc setBuffer:L.moe_dn_a_d  offset:0 atIndex:1];
                    [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:2];
                    [enc setBuffer:b_moe_h offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                    [enc setBuffer:b_top_w offset:0 atIndex:5]; [enc setBuffer:b_moe_ypart offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    if (v12_mode > 0) {
                        [enc setComputePipelineState:p_moe_red8_masked];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_top_ids offset:0 atIndex:1];
                        [enc setBuffer:b_moe_y offset:0 atIndex:2];
                        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&tk_val length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_moe_red8];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                        [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                } else if (use_v12_nvfp4) {
                    // v12 Direct-Dispatch 4-sg SMEM-H NVFP4 (ZERO indirect dispatch stalls, ZERO p_moe_uniq!)
                    [enc setComputePipelineState:p_moe_gu_dedup_nvfp4_v12];
                    [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                    [enc setComputePipelineState:p_moe_dn_dedup_nvfp4_v12];
                    [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    if (v12_mode > 0) {
                        [enc setComputePipelineState:p_moe_red8_masked];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_top_ids offset:0 atIndex:1];
                        [enc setBuffer:b_moe_y offset:0 atIndex:2];
                        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&tk_val length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_moe_red8];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                        [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                } else {
                    uint32_t b_val = B;
                    uint32_t gu_x = (FF_EXP + 3) / 4, dn_x = (D + 7) / 8;
                    if (!has_prebuilt_ul) {
                        [enc setComputePipelineState:p_moe_uniq];
                        [enc setBuffer:b_top_ids offset:0 atIndex:0];
                        [enc setBuffer:b_ulist offset:0 atIndex:1];
                        [enc setBytes:&b_val length:4 atIndex:2];
                        [enc setBytes:&gu_x length:4 atIndex:3];
                        [enc setBytes:&dn_x length:4 atIndex:4];
                        [enc setBytes:&tk_val length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }

                    [enc setComputePipelineState:p_moe_gu_dedup_nvfp4];
                    [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    if (has_prebuilt_ul) {
                        [enc dispatchThreadgroups:MTLSizeMake(gu_x, pool_u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist
                                               indirectBufferOffset:offsetof(UniqueExpList, gu_grid)
                                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }

                    mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                    [enc setComputePipelineState:p_moe_dn_dedup_nvfp4];
                    [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    if (has_prebuilt_ul) {
                        [enc dispatchThreadgroups:MTLSizeMake(dn_x, pool_u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist
                                               indirectBufferOffset:offsetof(UniqueExpList, dn_grid)
                                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }

                    if (use_asym) {
                        [enc setComputePipelineState:p_moe_red8_masked];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_top_ids offset:0 atIndex:1];
                        [enc setBuffer:b_moe_y offset:0 atIndex:2];
                        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&tk_val length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_moe_red8];
                        [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                        [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                }
            } else if (L.ffn_gate_up_exps.type == GGML_TYPE_NVFP4) {
                uint32_t d_val = D;
                [enc setComputePipelineState:p_moe_gu_nvfp4];
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                [enc setComputePipelineState:p_moe_dn_par_nvfp4];
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_moe_red8];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:p_moe_gu_bf16];
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:b_ffn_x offset:0 atIndex:1]; [enc setBuffer:b_top_ids offset:0 atIndex:2];
                [enc setBuffer:b_moe_h offset:0 atIndex:3]; [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, tk_val, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_moe_dn_bf16];
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:b_moe_h offset:0 atIndex:1]; [enc setBuffer:b_top_ids offset:0 atIndex:2];
                [enc setBuffer:b_top_w offset:0 atIndex:3]; [enc setBuffer:b_moe_y offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }

        ConvParams cp_mlp{D, B, 0, 1, 1.0f / std::sqrt(5.0f), branch_b_start};
        encodeConv(enc, b_moe_y, L.ffn_post_conv.offset, b_dummy, b_conv_mlp_all, d_st_off,
                   b_conv_mlp_his_all, d_hi_off, b_cur, b_ffn_inp, cp_mlp, 1u, save_conv_hist);
    }

    uint32_t effectivePrefChunk() const {
        bool ok = (cfg_pref_chunk > MAX_B) && layers[0].has_nvfp4a && (layers[0].wq.has_q4a || layers[0].wq.type == GGML_TYPE_Q8_0) &&
                  !layers[0].wq.has_q2 && !layers[0].has_moe_q2 && layers[0].moe_vq_mode == 0;
        return ok ? std::min<uint32_t>(cfg_pref_chunk, PREF_MAX_B) : MAX_B;
    }

    void encodeDsparkInject(id<MTLComputeCommandEncoder> enc, uint32_t n_commit, uint32_t pos_inject0) {
        if (n_commit == 0 || !has_dspark) return;
        uint32_t d_val = D, mb_val = PREF_MAX_B;
        for (uint32_t il = 0; il < DS_LAYERS; ++il) {
            const auto& L = ds_layers[il];
            [enc setComputePipelineState:p_ds_mix];
            [enc setBuffer:b_tfeats offset:0 atIndex:0];
            [enc setBuffer:dsWeightsBuf offset:ds_fuse.offset atIndex:1];
            [enc setBuffer:dsWeightsBuf offset:L.dflare_norm.offset atIndex:2];
            [enc setBuffer:ds_b_ctx offset:0 atIndex:3];
            [enc setBytes:&il length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&mb_val length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_commit, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encodeGemvBuf(enc, dsWeightsBuf, L.wk_ctx, ds_b_ctx, 0, ds_b_kctx, 0, HKV * HD, D, n_commit);
            encodeGemvBuf(enc, dsWeightsBuf, L.wv_ctx, ds_b_ctx, 0, ds_b_vctx, 0, HKV * HD, D, n_commit);

            DSparkRopeParams rp{pos_inject0, HKV, L.is_swa ? swa_cap : full_ctx, L.is_swa ? 1u : 0u, 1u, 1000000.0f};
            [enc setComputePipelineState:p_ds_rope];
            [enc setBuffer:ds_b_kctx offset:0 atIndex:0]; [enc setBuffer:ds_b_vctx offset:0 atIndex:1];
            [enc setBuffer:dsWeightsBuf offset:L.k_ctx_norm.offset atIndex:2];
            [enc setBuffer:ds_k_cache[il] offset:0 atIndex:3]; [enc setBuffer:ds_v_cache[il] offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(HKV, n_commit, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        // Compute f_rnn (row_idx = 3) for the last committed position (n_commit - 1)!
        uint32_t row3 = 3;
        [enc setComputePipelineState:p_ds_mix];
        [enc setBuffer:b_tfeats offset:0 atIndex:0];
        [enc setBuffer:dsWeightsBuf offset:ds_fuse.offset atIndex:1];
        [enc setBuffer:dsWeightsBuf offset:ds_norm.offset atIndex:2];
        [enc setBuffer:ds_b_frnn_batch offset:0 atIndex:3];
        [enc setBytes:&row3 length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&mb_val length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_commit, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encodeCopy(enc, ds_b_frnn_batch, uint64_t(n_commit - 1) * D * sizeof(float), ds_b_frnn, 0, D);
    }

    // Target forward pass (also captures GPU target features [5, 23, 41, 48] when has_dspark!)
    void forwardBatch(const int32_t* tokens, uint32_t B, int32_t* out_tokens,
                      bool compute_logits = true, bool save_conv_hist = false,
                      float* out_max_vals = nullptr, float* out_draft_logits = nullptr,
                      uint32_t branch_b_start = 0, bool inject_dspark = false,
                      id<MTLBuffer> img_embeds_buf = nil, const int32_t* img_slot_map = nullptr) {
        std::memcpy(b_tokens.contents, tokens, B * sizeof(int32_t));
        if (img_embeds_buf && img_slot_map) {
            std::memcpy(b_img_slot_map.contents, img_slot_map, B * sizeof(int32_t));
        }
        const uint64_t stride_bd = uint64_t(B) * D * sizeof(float);
        const uint64_t tfeat_stride = uint64_t(PREF_MAX_B) * D * sizeof(float);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            {
                uint32_t d_val = D; float eps = 1e-6f;
                [enc setComputePipelineState:(tok_embd.type == GGML_TYPE_Q8_0 ? p_embed_q8 : p_embed_bf16)];
                [enc setBuffer:weightsBuf offset:tok_embd.offset atIndex:0];
                [enc setBuffer:weightsBuf offset:tok_norm.offset atIndex:1];
                [enc setBuffer:b_tokens offset:0 atIndex:2];
                [enc setBuffer:b_cur offset:0 atIndex:3];
                [enc setBytes:&d_val length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (img_embeds_buf && img_slot_map) {
                    [enc setComputePipelineState:p_scatter_img_embeds];
                    [enc setBuffer:img_embeds_buf offset:0 atIndex:0];
                    [enc setBuffer:b_img_slot_map offset:0 atIndex:1];
                    [enc setBuffer:b_cur offset:0 atIndex:2];
                    [enc setBytes:&d_val length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            uint32_t n_blocks = 0;
            uint32_t visit = 0;
            auto maybe_capture = [&](uint32_t v) {
                if (!has_dspark) return;
                if (v == 5)       encodeCopy(enc, b_cur, 0, b_tfeats, 0 * tfeat_stride, B * D);
                else if (v == 23) encodeCopy(enc, b_cur, 0, b_tfeats, 1 * tfeat_stride, B * D);
                else if (v == 41) encodeCopy(enc, b_cur, 0, b_tfeats, 2 * tfeat_stride, B * D);
            };

            for (uint32_t il = 0; il < CORE_START; ++il) {
                maybe_capture(visit++);
                encodeLayer(enc, il, il, B, n_blocks, nullptr, save_conv_hist, 0, save_conv_hist, branch_b_start);
            }
            encodeCopy(enc, b_cur, 0, b_prelude, 0, B * D);
            const uint32_t pre_nb = n_blocks;

            for (uint32_t pass = 0; pass < cfg_n_passes; ++pass) {
                if (pass > 0) {
                    encodeCopy(enc, b_blocks, uint64_t(pre_nb + 1) * stride_bd, b_bank, 0, B * D);
                    encodeCopy(enc, b_cur, 0, b_bank_out, 0, B * D);
                    encodeCopy(enc, b_prelude, 0, b_cur, 0, B * D);
                    n_blocks = pre_nb;
                }
                for (uint32_t ip = CORE_START; ip < CORE_END; ++ip) {
                    maybe_capture(visit++);
                    uint32_t il = (pass == 0) ? ip : (N_PHYS + (pass - 1) * (CORE_END - CORE_START) + (ip - CORE_START));
                    if (pass == 0) encodeLayer(enc, il, ip, B, n_blocks, nullptr, save_conv_hist, pass, save_conv_hist, branch_b_start);
                    else {
                        const auto& lp = loops[ip - CORE_START];
                        encodeMixDual(enc, b_bank, 0, b_bank_out, lp.msg_query, 0, b_msgs, b_msgs_norm, 2, 4, B);
                        encodeLayer(enc, il, ip, B, n_blocks, &lp, save_conv_hist, pass, save_conv_hist, branch_b_start);
                    }
                }
            }
            for (uint32_t il = CORE_END; il < N_PHYS; ++il) {
                maybe_capture(visit++);
                encodeLayer(enc, il, il, B, n_blocks, nullptr, save_conv_hist, 0, save_conv_hist, branch_b_start);
            }

            if (compute_logits || has_dspark) {
                encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, output_res_query.offset,
                          weightsBuf, output_norm.offset, b_ffn_x, n_blocks + 1, 1, B, 1);
                if (has_dspark) {
                    encodeCopy(enc, b_ffn_x, 0, b_tfeats, 3 * tfeat_stride, B * D);
                    if (inject_dspark) {
                        encodeDsparkInject(enc, B, cur_pos);
                    }
                }
            }

            if (compute_logits) {
                uint32_t v_val = V_UNPAD, d_val = D, b_val = B, n_tgs = (V_UNPAD + 511) / 512;
                if (B > MAX_B) {
                    // Prefill final chunk: only need argmax for the last token (b = B - 1)!
                    uint64_t last_x_off = uint64_t(B - 1) * D * sizeof(float);
                    uint32_t b1 = 1;
                    if (output_w.has_q4a) {
                        [enc setComputePipelineState:p_lm_q4a_b1];
                        [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                        [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                        [enc setBuffer:b_ffn_x offset:last_x_off atIndex:2];
                        [enc setBuffer:b_pval offset:0 atIndex:3]; [enc setBuffer:b_pid offset:0 atIndex:4];
                        [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                        SampleParams sp{cfg_inv_temp, cfg_seed, cur_pos + B - 1, 0};
                        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_q4
                                                           : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_q8 : p_lm_bf16;
                        [enc setComputePipelineState:lm_pso];
                        [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                        [enc setBuffer:b_ffn_x offset:last_x_off atIndex:1];
                        [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                        [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&b1 length:4 atIndex:6];
                        SampleParams sp{cfg_inv_temp, cfg_seed, cur_pos + B - 1, 0};
                        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc setComputePipelineState:p_argmax2];
                    [enc setBuffer:b_pval offset:0 atIndex:0]; [enc setBuffer:b_pid offset:0 atIndex:1];
                    [enc setBuffer:b_tok_out offset:0 atIndex:2]; [enc setBytes:&n_tgs length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                } else {
                if (cfg_lm_q2 && lm_q2_qs && B >= 2) {
                    [enc setComputePipelineState:p_lm_q2s16_fc[B]];
                    [enc setBuffer:lm_q2_qs offset:0 atIndex:0];
                    [enc setBuffer:lm_q2_d  offset:0 atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2];
                    [enc setBuffer:b_pval offset:0 atIndex:3]; [enc setBuffer:b_pid offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (output_w.has_q4a) {
                    [enc setComputePipelineState:(B == 1 ? p_lm_q4a_b1 : p_lm_q4a_fc[B])];
                    [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                    [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2];
                    [enc setBuffer:b_pval offset:0 atIndex:3]; [enc setBuffer:b_pid offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    SampleParams sp{cfg_inv_temp, cfg_seed, cur_pos, branch_b_start};
                    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (B == 1) {
                    id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_q4
                                                       : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_q8 : p_lm_bf16;
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                    [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                    [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&b_val length:4 atIndex:6];
                    SampleParams sp{cfg_inv_temp, cfg_seed, cur_pos, branch_b_start};
                    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_fc_q4[B]
                                                       : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_fc_q8[B] : p_lm_fc_bf16[B];
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                    [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                    [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
                    SampleParams sp{cfg_inv_temp, cfg_seed, cur_pos, branch_b_start};
                    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (out_max_vals != nullptr) {
                    [enc setComputePipelineState:p_argmax2_val];
                    [enc setBuffer:b_pval offset:0 atIndex:0]; [enc setBuffer:b_pid offset:0 atIndex:1];
                    [enc setBuffer:b_tok_out offset:0 atIndex:2]; [enc setBuffer:b_max_val offset:0 atIndex:3];
                    [enc setBytes:&n_tgs length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_argmax2];
                    [enc setBuffer:b_pval offset:0 atIndex:0]; [enc setBuffer:b_pid offset:0 atIndex:1];
                    [enc setBuffer:b_tok_out offset:0 atIndex:2]; [enc setBytes:&n_tgs length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                if (out_draft_logits != nullptr && B >= 2) {
                    if (cfg_lm_q2 && lm_q2_qs) {
                        [enc setComputePipelineState:p_eval_draft_q2s16];
                        [enc setBuffer:lm_q2_qs offset:0 atIndex:0];
                        [enc setBuffer:lm_q2_d  offset:0 atIndex:1];
                        [enc setBuffer:b_ffn_x offset:0 atIndex:2];
                        [enc setBuffer:b_tokens offset:0 atIndex:3];
                        [enc setBuffer:b_draft_val offset:0 atIndex:4];
                        [enc setBytes:&d_val length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(B - 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (output_w.has_q4a) {
                        [enc setComputePipelineState:p_eval_draft_q4a];
                        [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                        [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                        [enc setBuffer:b_ffn_x offset:0 atIndex:2];
                        [enc setBuffer:b_tokens offset:0 atIndex:3];
                        [enc setBuffer:b_draft_val offset:0 atIndex:4];
                        [enc setBytes:&d_val length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(B - 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:(output_w.type == GGML_TYPE_Q8_0 ? p_eval_draft_q8 : p_eval_draft_bf16)];
                        [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                        [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                        [enc setBuffer:b_tokens offset:0 atIndex:2];
                        [enc setBuffer:b_draft_val offset:0 atIndex:3];
                        [enc setBytes:&d_val length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(B - 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                } // end else (B <= MAX_B)
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        cur_pos += B;
        if (compute_logits && out_tokens) {
            if (B > MAX_B) out_tokens[B - 1] = ((int32_t*)b_tok_out.contents)[0];
            else std::memcpy(out_tokens, b_tok_out.contents, B * sizeof(int32_t));
        }
        if (compute_logits && out_max_vals) std::memcpy(out_max_vals, b_max_val.contents, B * sizeof(float));
        if (compute_logits && out_draft_logits && B >= 2) std::memcpy(out_draft_logits, b_draft_val.contents, (B - 1) * sizeof(float));
    }

    // v10: GPU Single-Dispatch Conv-State Rollback (0.015 ms vs 192 CPU memcpys!)
    void encodeRollbackConv(id<MTLComputeCommandEncoder> enc, uint32_t keep_idx) {
        uint32_t kv3 = HKV * HD * 3, d3 = D * 3;
        [enc setComputePipelineState:p_rollback_conv];
        [enc setBuffer:b_conv_k_his_all offset:0 atIndex:0]; [enc setBuffer:b_conv_k_all offset:0 atIndex:1];
        [enc setBytes:&kv3 length:4 atIndex:2]; [enc setBytes:&keep_idx length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(kv3 / 4, N_SLOTS, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setBuffer:b_conv_v_his_all offset:0 atIndex:0]; [enc setBuffer:b_conv_v_all offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(kv3 / 4, N_SLOTS, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setBuffer:b_conv_attn_his_all offset:0 atIndex:0]; [enc setBuffer:b_conv_attn_all offset:0 atIndex:1];
        [enc setBytes:&d3 length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(d3 / 4, N_SLOTS, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setBuffer:b_conv_mlp_his_all offset:0 atIndex:0]; [enc setBuffer:b_conv_mlp_all offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(d3 / 4, N_SLOTS, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void rollbackConvStates(uint32_t keep_idx) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encodeRollbackConv(enc, keep_idx);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // v14: Compact winning Branch-B KV slots + target features [pos0 + src_b .. +count-1] -> [pos0 + 1 .. +count]
    void encodeCompactTreeBranchB(id<MTLComputeCommandEncoder> enc, uint32_t pos0, uint32_t src_b, uint32_t count) {
        [enc setComputePipelineState:p_compact_tree_kv];
        for (uint32_t il = 0; il < N_SLOTS; ++il) {
            uint32_t ip = (il < N_PHYS) ? il : (CORE_START + ((il - N_PHYS) % (CORE_END - CORE_START)));
            bool is_swa = layers[ip].is_swa;
            TreeCompactParams tp{pos0, src_b, count, is_swa ? 1u : 0u, is_swa ? swa_cap : full_ctx};
            [enc setBuffer:k_cache[il] offset:0 atIndex:0];
            [enc setBuffer:v_cache[il] offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        uint32_t d_val = D, mb_val = PREF_MAX_B;
        [enc setComputePipelineState:p_compact_tfeats];
        [enc setBuffer:b_tfeats offset:0 atIndex:0];
        [enc setBytes:&d_val length:4 atIndex:1];
        [enc setBytes:&src_b length:4 atIndex:2];
        [enc setBytes:&count length:4 atIndex:3];
        [enc setBytes:&mb_val length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D / 4, 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // GPU-Resident DSpark KV Injection + Optional GPU Conv Rollback + Tree Compaction + 2-Branch Drafting in ONE CB!
    void dsparkInjectAndDraft(uint32_t n_commit, uint32_t pos_inject0,
                              int32_t anchor_tok, uint32_t pos_anchor,
                              uint32_t draft_k, int32_t* out_drafts, float* out_margins = nullptr,
                              int rollback_keep_idx = -1,
                              uint32_t draft_b_k = 0, int32_t* out_drafts_b = nullptr, float* out_margins_b = nullptr,
                              int compact_src_b = -1, uint32_t compact_count = 0,
                              uint32_t kv_len_override = 0) {
        if (draft_k > 0) {
            ((int32_t*)ds_draft_toks.contents)[0] = anchor_tok;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (compact_src_b > 0 && compact_count > 0) {
                encodeCompactTreeBranchB(enc, pos_inject0, (uint32_t)compact_src_b, compact_count);
            }
            if (rollback_keep_idx >= 0) {
                encodeRollbackConv(enc, (uint32_t)rollback_keep_idx);
            }

            // 1. Inject n_commit target features into DSpark's 3-layer KV cache + compute f_rnn
            if (n_commit > 0) {
                encodeDsparkInject(enc, n_commit, pos_inject0);
            }

            // 2. Draft draft_k tokens via 3-layer DSpark (ALWAYS block_size=8 for non-causal attention!)
            //    + Algebraic Folded Markov Head for positions 1..draft_k!
            if (draft_k > 0) {
                const uint32_t B = 8; // MUST be 8 (dflash.block_size)!
                uint32_t d_val = D, b_val = B, sw0 = 0; float eps = 1e-6f;

                // Slot 0 = tok_norm(tok_embd[anchor_tok])
                [enc setComputePipelineState:(tok_embd.type == GGML_TYPE_Q8_0 ? p_embed_q8 : p_embed_bf16)];
                [enc setBuffer:weightsBuf offset:tok_embd.offset atIndex:0];
                [enc setBuffer:weightsBuf offset:tok_norm.offset atIndex:1];
                [enc setBuffer:ds_draft_toks offset:0 atIndex:2];
                [enc setBuffer:ds_b_x offset:0 atIndex:3];
                [enc setBytes:&d_val length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Slots 1..7 = mask_embd
                [enc setComputePipelineState:p_ds_mask];
                [enc setBuffer:dsWeightsBuf offset:ds_mask_embd.offset atIndex:0];
                [enc setBuffer:ds_b_x offset:0 atIndex:1];
                [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&b_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, B - 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // 3 DSpark Transformer Layers (v15.1: fused k_add_rms_multi eliminates 6 dispatches!)
                [enc setComputePipelineState:p_rms_multi];
                [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:dsWeightsBuf offset:ds_layers[0].attn_norm.offset atIndex:1];
                [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
                [enc setBytes:&sw0 length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                for (uint32_t il = 0; il < DS_LAYERS; ++il) {
                    const auto& L = ds_layers[il];

                    if (L.wq.has_q4a && L.wk.has_q4a && L.wv.has_q4a && cfg_dspark_q2 && dsQ2QsBuf) {
                        DSparkQKVParams qkvp{L.wq.q4a_blk, L.wk.q4a_blk, L.wv.q4a_blk, H * HD, HKV * HD, HKV * HD, D};
                        uint32_t tot_m = H * HD + 2 * HKV * HD;
                        [enc setComputePipelineState:p_ds_qkv_q2_mma128];
                        [enc setBuffer:dsQ2QsBuf offset:0 atIndex:0];
                        [enc setBuffer:dsQ2DBuf  offset:0 atIndex:1];
                        [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                        [enc setBuffer:ds_b_q offset:0 atIndex:3];
                        [enc setBuffer:ds_b_k offset:0 atIndex:4];
                        [enc setBuffer:ds_b_v offset:0 atIndex:5];
                        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((tot_m + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else if (L.wq.has_q4a && L.wk.has_q4a && L.wv.has_q4a) {
                        DSparkQKVParams qkvp{L.wq.q4a_blk, L.wk.q4a_blk, L.wv.q4a_blk, H * HD, HKV * HD, HKV * HD, D};
                        uint32_t tot_m = H * HD + 2 * HKV * HD;
                        [enc setComputePipelineState:p_ds_qkv_q4a_fc];
                        [enc setBuffer:dsQ4aQsBuf offset:0 atIndex:0];
                        [enc setBuffer:dsQ4aDBuf  offset:0 atIndex:1];
                        [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                        [enc setBuffer:ds_b_q offset:0 atIndex:3];
                        [enc setBuffer:ds_b_k offset:0 atIndex:4];
                        [enc setBuffer:ds_b_v offset:0 atIndex:5];
                        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((tot_m + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        encodeGemvBuf(enc, dsWeightsBuf, L.wq, ds_b_xn, 0, ds_b_q, 0, H * HD, D, B);
                        encodeGemvBuf(enc, dsWeightsBuf, L.wk, ds_b_xn, 0, ds_b_k, 0, HKV * HD, D, B);
                        encodeGemvBuf(enc, dsWeightsBuf, L.wv, ds_b_xn, 0, ds_b_v, 0, HKV * HD, D, B);
                    }

                    DSparkRopeParams rpq{pos_anchor, H, 1, 0, 0, 1000000.0f};
                    [enc setComputePipelineState:p_ds_rope];
                    [enc setBuffer:ds_b_q offset:0 atIndex:0]; [enc setBuffer:b_dummy offset:0 atIndex:1];
                    [enc setBuffer:dsWeightsBuf offset:L.q_norm.offset atIndex:2];
                    [enc setBuffer:b_dummy offset:0 atIndex:3]; [enc setBuffer:b_dummy offset:0 atIndex:4];
                    [enc setBytes:&rpq length:sizeof(rpq) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    DSparkRopeParams rpk{pos_anchor, HKV, 1, 0, 0, 1000000.0f};
                    [enc setBuffer:ds_b_k offset:0 atIndex:0];
                    [enc setBuffer:dsWeightsBuf offset:L.k_norm.offset atIndex:2];
                    [enc setBytes:&rpk length:sizeof(rpk) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(HKV, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    uint32_t ds_kv_end = (kv_len_override > 0) ? kv_len_override : pos_anchor;
                    DSparkAttnParams dap{ds_kv_end, B, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, 1.0f / std::sqrt(float(HD))};
                    const uint32_t attn_start = (L.is_swa && ds_kv_end >= SWA_WIN) ? ds_kv_end - SWA_WIN + 1 : 0;
                    if (ds_kv_end - attn_start > DS_ATTN_SPLIT_MIN) {
                        const uint32_t n_keys = ds_kv_end - attn_start;
                        const uint32_t chunk = std::max<uint32_t>(256u, (n_keys + DS_ATTN_MAX_CHUNKS - 1) / DS_ATTN_MAX_CHUNKS);
                        const uint32_t n_chunks = (n_keys + chunk - 1) / chunk;
                        struct { uint32_t p_start, p_end, is_swa, kv_cap, chunk, n_chunks, B; float kq_scale; } sp{
                            attn_start, ds_kv_end, dap.is_swa, dap.kv_cap, chunk, n_chunks, B, dap.kq_scale};
                        [enc setComputePipelineState:p_ds_attn_split];
                        [enc setBuffer:ds_b_q offset:0 atIndex:0]; [enc setBuffer:ds_k_cache[il] offset:0 atIndex:1];
                        [enc setBuffer:ds_v_cache[il] offset:0 atIndex:2]; [enc setBuffer:ds_attn_part offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H, B, n_chunks) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:p_ds_attn_combine];
                        [enc setBuffer:ds_b_q offset:0 atIndex:0]; [enc setBuffer:ds_b_k offset:0 atIndex:1];
                        [enc setBuffer:ds_b_v offset:0 atIndex:2]; [enc setBuffer:ds_attn_part offset:0 atIndex:3];
                        [enc setBuffer:ds_b_ao offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_ds_attn];
                        [enc setBuffer:ds_b_q offset:0 atIndex:0]; [enc setBuffer:ds_b_k offset:0 atIndex:1];
                        [enc setBuffer:ds_b_v offset:0 atIndex:2]; [enc setBuffer:ds_k_cache[il] offset:0 atIndex:3];
                        [enc setBuffer:ds_v_cache[il] offset:0 atIndex:4]; [enc setBuffer:ds_b_ao offset:0 atIndex:5];
                        [enc setBytes:&dap length:sizeof(dap) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    encodeGemvBuf(enc, dsWeightsBuf, L.wo, ds_b_ao, 0, ds_b_wo, 0, D, H * HD, B);
                    [enc setComputePipelineState:p_add_rms_multi];
                    [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:ds_b_wo offset:0 atIndex:1];
                    [enc setBuffer:dsWeightsBuf offset:L.ffn_norm.offset atIndex:2]; [enc setBuffer:ds_b_xn offset:0 atIndex:3];
                    [enc setBytes:&d_val length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (L.ffn_gate.has_q4a && L.ffn_up.has_q4a && cfg_dspark_q2 && dsQ2QsBuf) {
                        GemvParams gp{DS_FF, D, B};
                        [enc setComputePipelineState:p_ds_ffn_gu_q2_mma128];
                        [enc setBuffer:dsQ2QsBuf offset:L.ffn_gate.q4a_blk * 8 atIndex:0];
                        [enc setBuffer:dsQ2DBuf  offset:L.ffn_gate.q4a_blk * 2 atIndex:1];
                        [enc setBuffer:dsQ2QsBuf offset:L.ffn_up.q4a_blk * 8   atIndex:2];
                        [enc setBuffer:dsQ2DBuf  offset:L.ffn_up.q4a_blk * 2   atIndex:3];
                        [enc setBuffer:ds_b_xn offset:0 atIndex:4];
                        [enc setBuffer:ds_b_h  offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((DS_FF + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else if (L.ffn_gate.has_q4a && L.ffn_up.has_q4a) {
                        GemvParams gp{DS_FF, D, B};
                        [enc setComputePipelineState:p_ds_ffn_gu_q4a_fc];
                        [enc setBuffer:dsQ4aQsBuf offset:L.ffn_gate.q4a_blk * 16 atIndex:0];
                        [enc setBuffer:dsQ4aDBuf  offset:L.ffn_gate.q4a_blk * 2  atIndex:1];
                        [enc setBuffer:dsQ4aQsBuf offset:L.ffn_up.q4a_blk * 16   atIndex:2];
                        [enc setBuffer:dsQ4aDBuf  offset:L.ffn_up.q4a_blk * 2    atIndex:3];
                        [enc setBuffer:ds_b_xn offset:0 atIndex:4];
                        [enc setBuffer:ds_b_h  offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((DS_FF + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        encodeGemvBuf(enc, dsWeightsBuf, L.ffn_gate, ds_b_xn, 0, ds_b_g, 0, DS_FF, D, B);
                        encodeGemvBuf(enc, dsWeightsBuf, L.ffn_up,   ds_b_xn, 0, ds_b_u, 0, DS_FF, D, B);
                        uint32_t n_bff = B * DS_FF;
                        [enc setComputePipelineState:p_swiglu];
                        [enc setBuffer:ds_b_g offset:0 atIndex:0]; [enc setBuffer:ds_b_u offset:0 atIndex:1];
                        [enc setBuffer:ds_b_h offset:0 atIndex:2]; [enc setBytes:&n_bff length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(n_bff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    encodeGemvBuf(enc, dsWeightsBuf, L.ffn_down, ds_b_h, 0, ds_b_dn, 0, D, DS_FF, B);
                    uint64_t next_norm_off = (il + 1 < DS_LAYERS) ? ds_layers[il + 1].attn_norm.offset : ds_out_norm.offset;
                    [enc setComputePipelineState:p_add_rms_multi];
                    [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:ds_b_dn offset:0 atIndex:1];
                    [enc setBuffer:dsWeightsBuf offset:next_norm_off atIndex:2]; [enc setBuffer:ds_b_xn offset:0 atIndex:3];
                    [enc setBytes:&d_val length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // ONE batched Q2_S32 (178 MB -> ~0.38 ms!) or Q4A LM head call for all draft_k hidden positions!
                uint32_t v_val = V_UNPAD;
                if ((cfg_dspark_q2 || cfg_dspark_lm_q2) && ds_W_out_q2_qs) {
                    [enc setComputePipelineState:p_ds_base_q2_mma128[draft_k]];
                    [enc setBuffer:ds_W_out_q2_qs offset:0 atIndex:0];
                    [enc setBuffer:ds_W_out_q2_d  offset:0 atIndex:1];
                    [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                    [enc setBuffer:ds_b_fold offset:0 atIndex:3];
                    [enc setBuffer:ds_base_logits offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((V_UNPAD + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_ds_base_q4a_fc[draft_k]];
                    if (ds_W_out_q4a_qs) {
                        [enc setBuffer:ds_W_out_q4a_qs offset:0 atIndex:0];
                        [enc setBuffer:ds_W_out_q4a_d  offset:0 atIndex:1];
                    } else {
                        [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                        [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                    }
                    [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                    [enc setBuffer:ds_b_fold offset:0 atIndex:3];
                    [enc setBuffer:ds_base_logits offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((V_UNPAD + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // Sequential Folded Rank-256 Markov Head (0.06 ms/step from SLC!!)
                uint32_t n_tgs = (V_UNPAD + 511) / 512;
                // Coupled drafting: the drafter samples with the target's noise for the same positions.
                const SampleParams draft_sp{cfg_inv_temp, cfg_seed, pos_anchor, 0};
                uint32_t bk = (out_drafts_b && draft_b_k > 0) ? std::min<uint32_t>(draft_b_k, draft_k) : 0u;
                for (uint32_t s = 0; s < draft_k; ++s) {
                    [enc setComputePipelineState:p_ds_rnn_pack];
                    [enc setBuffer:ds_rnn_state offset:0 atIndex:0];
                    [enc setBuffer:dsWeightsBuf offset:ds_markov_w1.offset atIndex:1];
                    [enc setBuffer:ds_draft_toks offset:0 atIndex:2];
                    [enc setBuffer:ds_b_xn offset:0 atIndex:3];
                    [enc setBuffer:ds_b_frnn offset:0 atIndex:4];
                    [enc setBuffer:ds_rnn_joint_in offset:0 atIndex:5];
                    [enc setBytes:&s length:4 atIndex:6]; [enc setBytes:&d_val length:4 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(5120, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_ds_rnn_proj];
                    [enc setBuffer:dsWeightsBuf offset:ds_joint_w.offset atIndex:0];
                    [enc setBuffer:dsWeightsBuf offset:ds_joint_b.offset atIndex:1];
                    [enc setBuffer:ds_rnn_joint_in offset:0 atIndex:2];
                    [enc setBuffer:ds_rnn_state offset:0 atIndex:3];
                    [enc setBuffer:ds_rnn_latent offset:0 atIndex:4];
                    [enc setBytes:&s length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    if (s == 0 && bk >= 2) {
                        encodeCopy(enc, ds_rnn_state, 0, ds_rnn_state_saved, 0, 256);
                    }

                    [enc setComputePipelineState:p_ds_fold_am1];
                    [enc setBuffer:ds_M_q4 offset:0 atIndex:0];
                    [enc setBuffer:ds_base_logits offset:0 atIndex:1];
                    [enc setBuffer:ds_rnn_latent offset:0 atIndex:2];
                    [enc setBuffer:ds_pval offset:0 atIndex:3];
                    [enc setBuffer:ds_pid offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&s length:4 atIndex:6];
                    [enc setBytes:&draft_sp length:sizeof(draft_sp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_ds_fold_am2];
                    [enc setBuffer:ds_pval offset:0 atIndex:0]; [enc setBuffer:ds_pid offset:0 atIndex:1];
                    [enc setBuffer:ds_draft_toks offset:0 atIndex:2];
                    [enc setBuffer:ds_margins offset:0 atIndex:3];
                    [enc setBytes:&n_tgs length:4 atIndex:4]; [enc setBytes:&s length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }

                // v14: Optional Branch-B continuation (reuses already-computed ds_base_logits -> 0.06 ms/step!)
                if (bk >= 2) {
                    encodeCopy(enc, ds_rnn_state_saved, 0, ds_rnn_state, 0, 256);
                    for (uint32_t s = 1; s < bk; ++s) {
                        [enc setComputePipelineState:p_ds_rnn_pack];
                        [enc setBuffer:ds_rnn_state offset:0 atIndex:0];
                        [enc setBuffer:dsWeightsBuf offset:ds_markov_w1.offset atIndex:1];
                        [enc setBuffer:ds_draft_toks offset:7 * sizeof(int32_t) atIndex:2];
                        [enc setBuffer:ds_b_xn offset:0 atIndex:3];
                        [enc setBuffer:ds_b_frnn offset:0 atIndex:4];
                        [enc setBuffer:ds_rnn_joint_in offset:0 atIndex:5];
                        [enc setBytes:&s length:4 atIndex:6]; [enc setBytes:&d_val length:4 atIndex:7];
                        [enc dispatchThreads:MTLSizeMake(5120, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_ds_rnn_proj];
                        [enc setBuffer:dsWeightsBuf offset:ds_joint_w.offset atIndex:0];
                        [enc setBuffer:dsWeightsBuf offset:ds_joint_b.offset atIndex:1];
                        [enc setBuffer:ds_rnn_joint_in offset:0 atIndex:2];
                        [enc setBuffer:ds_rnn_state offset:0 atIndex:3];
                        [enc setBuffer:ds_rnn_latent offset:0 atIndex:4];
                        [enc setBytes:&s length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:p_ds_fold_am1];
                        [enc setBuffer:ds_M_q4 offset:0 atIndex:0];
                        [enc setBuffer:ds_base_logits offset:0 atIndex:1];
                        [enc setBuffer:ds_rnn_latent offset:0 atIndex:2];
                        [enc setBuffer:ds_pval offset:0 atIndex:3];
                        [enc setBuffer:ds_pid offset:0 atIndex:4];
                        [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&s length:4 atIndex:6];
                        [enc setBytes:&draft_sp length:sizeof(draft_sp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:p_ds_fold_am2];
                        [enc setBuffer:ds_pval offset:0 atIndex:0]; [enc setBuffer:ds_pid offset:0 atIndex:1];
                        [enc setBuffer:ds_draft_toks offset:7 * sizeof(int32_t) atIndex:2];
                        [enc setBuffer:ds_margins offset:8 * sizeof(float) atIndex:3];
                        [enc setBytes:&n_tgs length:4 atIndex:4]; [enc setBytes:&s length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "unknown Metal command buffer error");
            last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        if (draft_k > 0 && out_drafts) {
            std::memcpy(out_drafts, (int32_t*)ds_draft_toks.contents + 1, draft_k * sizeof(int32_t));
            if (out_margins) std::memcpy(out_margins, ds_margins.contents, draft_k * sizeof(float));
        }
        if (draft_k > 0 && draft_b_k > 0 && out_drafts_b) {
            uint32_t bk = std::min<uint32_t>(draft_b_k, draft_k);
            std::memcpy(out_drafts_b, (int32_t*)ds_draft_toks.contents + 8, bk * sizeof(int32_t));
            if (out_margins_b) {
                out_margins_b[0] = 0.0f;
                if (bk > 1) std::memcpy(out_margins_b + 1, (float*)ds_margins.contents + 9, (bk - 1) * sizeof(float));
            }
        }
    }

    // Exact per-component GPU profiler for B=1 and B=5 verify + DSpark draft!
    void profileBreakdown(uint32_t B_test = 5, uint32_t draft_k = 4) {
        auto gpuMs = [&](void (^fn)(id<MTLComputeCommandEncoder>)) -> double {
            double tot = 0;
            const int reps = 5;
            for (int r = 0; r < reps; ++r) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    fn(enc);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r > 0) tot += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                }
            }
            return tot / (reps - 1);
        };

        // Run one real forwardBatch of B_test tokens to populate realistic routing & activations
        int32_t toks[8] = {30819, 220, 39273, 152774, 149878, 149892, 70849, 152106};
        int32_t outs[8];
        forwardBatch(toks, B_test, outs, true, true);
        UniqueExpList* ul = (UniqueExpList*)b_ulist.contents;
        uint32_t last_uniq = ul->n_unique;

        // Measure 48x each component of a layer (using layer 6 = looped core SWA, typical layer)
        const auto& L = layers[6];
        const auto& lp = loops[0];
        uint32_t B = B_test, d_val = D, v_val = V_UNPAD;
        uint32_t n_tgs = (V_UNPAD + 511) / 512;

        double t_qkv = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) encodeFusedQKV(enc, layers[i % 24], b_ctrl_out, true, B);
        });
        double t_wo = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) encodeGemv(enc, layers[i % 24].wo, b_attn_o, 0, b_wo, 0, D, H * HD, B);
        });
        double t_attn = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            AttnParams ap{cur_pos, 1u, SWA_WIN, swa_cap, REL_EXT, 1.0f / std::sqrt(float(HD))};
            for (int i = 0; i < 48; ++i) {
                [enc setComputePipelineState:p_attn];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:k_cache[i] offset:0 atIndex:1];
                [enc setBuffer:v_cache[i] offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:layers[i % 24].rel_bias.offset atIndex:4];
                [enc setBuffer:b_sink offset:0 atIndex:5]; [enc setBuffer:b_gate offset:0 atIndex:6];
                [enc setBuffer:b_attn_o offset:0 atIndex:7]; [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        double t_conv_qkvr = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            ConvParams cp_d{D, B, 0u, 1u, 1.0f / std::sqrt(5.0f)};
            MegaQKVRParams mp{B, cur_pos, 1u, swa_cap, 1u, 22.6274f, 8.0f, 1e-6f, 8192.0f, 0.1f, 1.0f / std::sqrt(5.0f)};
            for (int i = 0; i < 48; ++i) {
                uint64_t kv_st = uint64_t(i) * HKV * HD * 3 * sizeof(float);
                uint64_t kv_hi = uint64_t(i) * MAX_B * HKV * HD * 3 * sizeof(float);
                uint64_t d_st  = uint64_t(i) * D * 3 * sizeof(float);
                uint64_t d_hi  = uint64_t(i) * MAX_B * D * 3 * sizeof(float);
                [enc setComputePipelineState:p_mega_qkvr];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.q_clip.offset atIndex:4]; [enc setBuffer:weightsBuf offset:L.r_clip.offset atIndex:5];
                [enc setBuffer:weightsBuf offset:L.k_conv.offset atIndex:6]; [enc setBuffer:weightsBuf offset:L.v_conv.offset atIndex:7];
                [enc setBuffer:b_dyn_k offset:0 atIndex:8]; [enc setBuffer:b_dyn_v offset:0 atIndex:9];
                [enc setBuffer:b_conv_k_all offset:kv_st atIndex:10]; [enc setBuffer:b_conv_v_all offset:kv_st atIndex:11];
                [enc setBuffer:b_conv_k_his_all offset:kv_hi atIndex:12]; [enc setBuffer:b_conv_v_his_all offset:kv_hi atIndex:13];
                [enc setBuffer:k_cache[i] offset:0 atIndex:14]; [enc setBuffer:v_cache[i] offset:0 atIndex:15];
                [enc setBytes:&mp length:sizeof(mp) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                encodeConv(enc, b_wo, L.attn_post_conv.offset, b_dummy, b_conv_attn_all, d_st, b_conv_attn_his_all, d_hi, b_ffn_inp, b_cur, cp_d, 1, true);
                encodeConv(enc, b_moe_y, L.ffn_post_conv.offset, b_dummy, b_conv_mlp_all, d_st, b_conv_mlp_his_all, d_hi, b_cur, b_ffn_inp, cp_d, 1, true);
            }
        });
        double t_mix_loop = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) {
                encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, L.attn_res_query.offset, weightsBuf, L.attn_norm.offset, b_ctrl_out, 5, 1, B, 1);
                encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset, weightsBuf, L.ffn_norm.offset, b_ffn_x, 5, 1, B, 1);
            }
            for (int i = 0; i < 24; ++i) {
                encodeMixDual(enc, b_bank, 0, b_bank_out, lp.msg_query, 0, b_msgs, b_msgs_norm, 2, 4, B);
                encodeLoopCtrlMulti(enc, b_mix_out, b_mix_norm, b_msgs, b_msgs_norm, 0, lp, 0, 3, true, weightsBuf, L.attn_norm.offset, 0, b_ctrl_out, B);
                encodeLoopCtrlMulti(enc, b_mix_out, b_mix_norm, b_msgs, b_msgs_norm, 0, lp, 3, 1, true, weightsBuf, L.ffn_norm.offset, 0, b_ffn_x, B);
            }
        });
        double t_router = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            float ws = 8.0f; uint32_t tk_val = cfg_top_k;
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                [enc setComputePipelineState:p_router1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:Li.ffn_gate_inp.offset atIndex:1];
                [enc setBuffer:weightsBuf offset:Li.exp_probs_b.offset atIndex:2]; [enc setBuffer:b_router_p offset:0 atIndex:3];
                [enc setBuffer:b_router_s offset:0 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_router_topk];
                [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
                [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
                [enc setBytes:&ws length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        });
        double t_moe_gu = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t tk_val = cfg_top_k;
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                MoeParams mp{D, FF_EXP, Li.has_moe_q2 ? Li.moe_q2_dshift : (Li.ffn_gate_up_scale.valid ? 1u : 0u), tk_val, 4.0f, 25.0f};
                if (Li.has_moe_q2 && B >= 2) {
                    uint32_t max_u = std::min<uint32_t>(B * tk_val, 32u);
                    [enc setComputePipelineState:p_moe_gu_dedup_q2];
                    [enc setBuffer:Li.moe_gu_q2_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_gu_q2_d offset:0 atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, max_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (Li.has_moe_q2) {
                    [enc setComputePipelineState:p_moe_gu_q2];
                    [enc setBuffer:Li.moe_gu_q2_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_gu_q2_d offset:0 atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if ((Li.moe_vq_mode == 1 || Li.moe_vq_mode == 3) && B >= 2) {
                    uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
                    mp.has_scale = (Li.moe_vq_mode == 3) ? 2u : 0u;
                    [enc setComputePipelineState:p_fwht64];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:b_ffn_x_h offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((D / 64) + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_gu_vq4];
                    [enc setBuffer:Li.moe_gu_vq_idx offset:0 atIndex:0]; [enc setBuffer:Li.moe_gu_vq_meta offset:0 atIndex:1];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:2];
                    [enc setBuffer:b_ffn_x_h offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                    [enc setBuffer:b_moe_h offset:0 atIndex:5]; [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (Li.moe_vq_mode == 2 && B >= 2) {
                    uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
                    [enc setComputePipelineState:p_fwht64];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:b_ffn_x_h offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((D / 64) + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_gu_vq3];
                    [enc setBuffer:Li.moe_gu_vq_idx offset:0 atIndex:0]; [enc setBuffer:Li.moe_gu_vq_meta offset:0 atIndex:1];
                    [enc setBuffer:Li.moe_gu_vq_d offset:0 atIndex:2];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:3];
                    [enc setBuffer:b_ffn_x_h offset:0 atIndex:4]; [enc setBuffer:b_ulist offset:0 atIndex:5];
                    [enc setBuffer:b_moe_h offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (Li.has_nvfp4a && B >= 2) {
                    [enc setComputePipelineState:p_moe_gu_nvfp4a_dedup];
                    [enc setBuffer:Li.moe_gu_a_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_gu_a_d offset:0 atIndex:1];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:2];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                    [enc setBuffer:b_moe_h offset:0 atIndex:5]; [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist indirectBufferOffset:offsetof(UniqueExpList, gu_grid) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (B >= 2) {
                    uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
                    [enc setComputePipelineState:p_moe_gu_dedup_nvfp4_v12];
                    [enc setBuffer:weightsBuf offset:Li.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_moe_gu_nvfp4];
                    [enc setBuffer:weightsBuf offset:Li.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        });
        double t_moe_dn = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t tk_val = cfg_top_k;
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                MoeParams mp{D, FF_EXP, Li.has_moe_q2 ? Li.moe_q2_dshift : (Li.ffn_down_scale.valid ? 1u : 0u), tk_val, 4.0f, 25.0f};
                if (Li.has_moe_q2 && B >= 2) {
                    uint32_t max_u = std::min<uint32_t>(B * tk_val, 32u);
                    [enc setComputePipelineState:p_moe_dn_dedup_q2];
                    [enc setBuffer:Li.moe_dn_q2_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_dn_q2_d offset:0 atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, max_u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (Li.has_moe_q2) {
                    [enc setComputePipelineState:p_moe_dn_par_q2];
                    [enc setBuffer:Li.moe_dn_q2_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_dn_q2_d offset:0 atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if ((Li.moe_vq_mode == 1 || Li.moe_vq_mode == 3) && B >= 2) {
                    uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
                    uint32_t ff_val = FF_EXP;
                    mp.has_scale = (Li.moe_vq_mode == 3) ? 2u : 0u;
                    [enc setComputePipelineState:p_fwht64_masked];
                    [enc setBuffer:b_moe_h offset:0 atIndex:0]; [enc setBuffer:b_moe_h_h offset:0 atIndex:1];
                    [enc setBuffer:b_top_ids offset:0 atIndex:2];
                    [enc setBytes:&ff_val length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((FF_EXP / 64) + 3) / 4, B * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_dn_vq4];
                    [enc setBuffer:Li.moe_dn_vq_idx offset:0 atIndex:0]; [enc setBuffer:Li.moe_dn_vq_meta offset:0 atIndex:1];
                    [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:2];
                    [enc setBuffer:b_moe_h_h offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                    [enc setBuffer:b_top_w offset:0 atIndex:5]; [enc setBuffer:b_moe_ypart offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (Li.moe_vq_mode == 2 && B >= 2) {
                    uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
                    uint32_t ff_val = FF_EXP;
                    [enc setComputePipelineState:p_fwht64];
                    [enc setBuffer:b_moe_h offset:0 atIndex:0]; [enc setBuffer:b_moe_h_h offset:0 atIndex:1];
                    [enc setBytes:&ff_val length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((FF_EXP / 64) + 3) / 4, B * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_dn_vq3];
                    [enc setBuffer:Li.moe_dn_vq_idx offset:0 atIndex:0]; [enc setBuffer:Li.moe_dn_vq_meta offset:0 atIndex:1];
                    [enc setBuffer:Li.moe_dn_vq_d offset:0 atIndex:2];
                    [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:3];
                    [enc setBuffer:b_moe_h_h offset:0 atIndex:4]; [enc setBuffer:b_ulist offset:0 atIndex:5];
                    [enc setBuffer:b_top_w offset:0 atIndex:6]; [enc setBuffer:b_moe_ypart offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (Li.has_nvfp4a && B >= 2) {
                    [enc setComputePipelineState:p_moe_dn_nvfp4a_dedup];
                    [enc setBuffer:Li.moe_dn_a_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_dn_a_d offset:0 atIndex:1];
                    [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:2];
                    [enc setBuffer:b_moe_h offset:0 atIndex:3]; [enc setBuffer:b_ulist offset:0 atIndex:4];
                    [enc setBuffer:b_top_w offset:0 atIndex:5]; [enc setBuffer:b_moe_ypart offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist indirectBufferOffset:offsetof(UniqueExpList, dn_grid) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (B >= 2) {
                    uint32_t v12_u_cap = std::min<uint32_t>(B * tk_val, 64u);
                    [enc setComputePipelineState:p_moe_dn_dedup_nvfp4_v12];
                    [enc setBuffer:weightsBuf offset:Li.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, v12_u_cap, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_moe_dn_par_nvfp4];
                    [enc setBuffer:weightsBuf offset:Li.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:p_moe_red8];
                    [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                    [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        });
        double t_lm = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            if (output_w.has_q4a) {
                [enc setComputePipelineState:(B == 1 ? p_lm_q4a_b1 : p_lm_q4a_fc[B])];
                [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:2];
                [enc setBuffer:b_pval offset:0 atIndex:3]; [enc setBuffer:b_pid offset:0 atIndex:4];
                [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                SampleParams sp{};
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (B == 1) {
                id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_q4 : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_q8 : p_lm_bf16;
                uint32_t bv = 1;
                [enc setComputePipelineState:lm_pso];
                [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0]; [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&bv length:4 atIndex:6];
                SampleParams sp{};
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_fc_q4[B] : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_fc_q8[B] : p_lm_fc_bf16[B];
                [enc setComputePipelineState:lm_pso];
                [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0]; [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
                SampleParams sp{};
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        printf("\n=== GPU PROFILE (B=%u, sample n_unique=%u / %u) ===\n", B, last_uniq, B * 8);
        printf("  48x Fused QKV:       %6.2f ms\n", t_qkv);
        printf("  48x Wo:              %6.2f ms\n", t_wo);
        printf("  48x Attn:            %6.2f ms\n", t_attn);
        printf("  48x Conv+QKVR:       %6.2f ms\n", t_conv_qkvr);
        printf("  48x Mix+24xLoop:     %6.2f ms\n", t_mix_loop);
        printf("  48x Router:          %6.2f ms\n", t_router);
        printf("  48x MoE Gate+Up:     %6.2f ms  (%.1f GB/s eff)\n", t_moe_gu, (48.0 * (B>=2?last_uniq:cfg_top_k) * 2.0 * FF_EXP * D * 36.0 / 64.0) / (t_moe_gu * 1e6));
        printf("  48x MoE Down+Red:    %6.2f ms  (%.1f GB/s eff)\n", t_moe_dn, (48.0 * (B>=2?last_uniq:cfg_top_k) * 1.0 * FF_EXP * D * 36.0 / 64.0) / (t_moe_dn * 1e6));
        printf("   1x LM Head:         %6.2f ms\n", t_lm);
        printf("  SUM:                 %6.2f ms\n", t_qkv+t_wo+t_attn+t_conv_qkvr+t_mix_loop+t_router+t_moe_gu+t_moe_dn+t_lm);

        // Measure direct dispatch (fixed max grid with early exit) vs indirect dispatch!
        double t_moe_gu_direct = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            uint32_t tk_val = cfg_top_k;
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                MoeParams mp{D, FF_EXP, Li.ffn_gate_up_scale.valid ? 1u : 0u, tk_val, 4.0f, 25.0f};
                if (B >= 2) {
                    uint32_t b_val = B, gu_x = (FF_EXP + 3) / 4, dn_x = (D + 7) / 8;
                    [enc setComputePipelineState:p_moe_uniq];
                    [enc setBuffer:b_top_ids offset:0 atIndex:0]; [enc setBuffer:b_ulist offset:0 atIndex:1];
                    [enc setBytes:&b_val length:4 atIndex:2]; [enc setBytes:&gu_x length:4 atIndex:3];
                    [enc setBytes:&dn_x length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [enc setComputePipelineState:p_moe_gu_dedup_nvfp4];
                    [enc setBuffer:weightsBuf offset:Li.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist indirectBufferOffset:offsetof(UniqueExpList, gu_grid) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        });
        // Print Top-8 routing weight distribution of the sample batch!
        float* tw = (float*)b_top_w.contents;
        float avg_w[8] = {};
        for (uint32_t b = 0; b < B; ++b) {
            float wsorted[8]; float wsum = 0;
            for (int k = 0; k < 8; ++k) { wsorted[k] = tw[b * 8 + k]; wsum += wsorted[k]; }
            std::sort(wsorted, wsorted + 8, std::greater<float>());
            for (int k = 0; k < 8; ++k) avg_w[k] += (wsorted[k] / std::max(1e-9f, wsum)) / B;
        }
        printf("  48x Uniq+IndGU:      %6.2f ms (uniq overhead = %.2f ms)\n", t_moe_gu_direct, t_moe_gu_direct - t_moe_gu);
        printf("  Top-8 weight share:  ");
        float cum = 0;
        for (int k = 0; k < 8; ++k) { cum += avg_w[k]; printf("k%d=%.1f%%(%.0f%%) ", k+1, avg_w[k]*100, cum*100); }
        printf("\n");

        if (has_dspark) {
            double t_ds_base = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
                if (cfg_dspark_q2 && ds_W_out_q2_qs) {
                    [enc setComputePipelineState:p_ds_base_q2_mma128[draft_k]];
                    [enc setBuffer:ds_W_out_q2_qs offset:0 atIndex:0]; [enc setBuffer:ds_W_out_q2_d offset:0 atIndex:1];
                    [enc setBuffer:ds_b_xn offset:0 atIndex:2]; [enc setBuffer:ds_b_fold offset:0 atIndex:3];
                    [enc setBuffer:ds_base_logits offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((V_UNPAD + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_ds_base_q4a_fc[draft_k]];
                    if (ds_W_out_q4a_qs) {
                        [enc setBuffer:ds_W_out_q4a_qs offset:0 atIndex:0];
                        [enc setBuffer:ds_W_out_q4a_d  offset:0 atIndex:1];
                    } else {
                        [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                        [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                    }
                    [enc setBuffer:ds_b_xn offset:0 atIndex:2]; [enc setBuffer:ds_b_fold offset:0 atIndex:3];
                    [enc setBuffer:ds_base_logits offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((V_UNPAD + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            double t_ds_mk = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
                for (uint32_t s = 0; s < draft_k; ++s) {
                    [enc setComputePipelineState:p_ds_rnn_pack];
                    [enc setBuffer:ds_rnn_state offset:0 atIndex:0]; [enc setBuffer:dsWeightsBuf offset:ds_markov_w1.offset atIndex:1];
                    [enc setBuffer:ds_draft_toks offset:0 atIndex:2]; [enc setBuffer:ds_b_xn offset:0 atIndex:3];
                    [enc setBuffer:ds_b_frnn offset:0 atIndex:4]; [enc setBuffer:ds_rnn_joint_in offset:0 atIndex:5];
                    [enc setBytes:&s length:4 atIndex:6]; [enc setBytes:&d_val length:4 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(5120, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:p_ds_rnn_proj];
                    [enc setBuffer:dsWeightsBuf offset:ds_joint_w.offset atIndex:0]; [enc setBuffer:dsWeightsBuf offset:ds_joint_b.offset atIndex:1];
                    [enc setBuffer:ds_rnn_joint_in offset:0 atIndex:2]; [enc setBuffer:ds_rnn_state offset:0 atIndex:3];
                    [enc setBuffer:ds_rnn_latent offset:0 atIndex:4]; [enc setBytes:&s length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_ds_fold_am1];
                    [enc setBuffer:ds_M_q4 offset:0 atIndex:0]; [enc setBuffer:ds_base_logits offset:0 atIndex:1];
                    [enc setBuffer:ds_rnn_latent offset:0 atIndex:2]; [enc setBuffer:ds_pval offset:0 atIndex:3];
                    [enc setBuffer:ds_pid offset:0 atIndex:4]; [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&s length:4 atIndex:6];
                    const SampleParams greedy{};
                    [enc setBytes:&greedy length:sizeof(greedy) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_ds_fold_am2];
                    [enc setBuffer:ds_pval offset:0 atIndex:0]; [enc setBuffer:ds_pid offset:0 atIndex:1];
                    [enc setBuffer:ds_draft_toks offset:0 atIndex:2]; [enc setBuffer:ds_margins offset:0 atIndex:3];
                    [enc setBytes:&n_tgs length:4 atIndex:4]; [enc setBytes:&s length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
            });
            printf("  DSpark Q4 Base(%u):   %5.2f ms\n", draft_k, t_ds_base);
            printf("  DSpark %ux FoldMarkov: %5.2f ms (%.3f ms/step)\n", draft_k, t_ds_mk, t_ds_mk / draft_k);
        }
    }

    // Zero-cost N-gram suffix lookup in prompt + generated history (tries n=4, 3, 2)
    struct NgramProposal { int32_t toks[16]; uint32_t k = 0, match_len = 3; };
    static NgramProposal ngramPropose(const std::vector<int32_t>& hist, uint32_t max_k) {
        NgramProposal p;
        p.k = ngramDraft(hist, max_k, p.toks, &p.match_len);
        return p;
    }
    static uint32_t ngramDraft(const std::vector<int32_t>& hist, uint32_t max_k, int32_t* out, uint32_t* match_len = nullptr) {
        size_t n = hist.size();
        if (n < 4) return 0;
        for (size_t ng = 5; ng >= 3; --ng) {
            if (n < ng + 1) continue;
            // Search backwards for match of hist[n-ng .. n-1] outside immediate 16-tok echo window
            for (int64_t pos = (int64_t)n - (int64_t)ng - 16; pos >= 0; --pos) {
                bool ok = true;
                for (size_t j = 0; j < ng; ++j) {
                    if (hist[pos + j] != hist[n - ng + j]) { ok = false; break; }
                }
                if (ok) {
                    uint32_t k = 0;
                    while (k < max_k && (size_t)(pos + ng + k) < n) {
                        out[k] = hist[pos + ng + k];
                        k++;
                    }
                    if (k > 0) { if (match_len) *match_len = (uint32_t)ng; return k; }
                }
            }
        }
        return 0;
    }

    // Exact per-component GPU profiler for Batched Prefill (B = 64 / 128 / 256)!
    void profilePrefill(uint32_t B_test = 128, uint32_t ctx_pos = 512) {
        auto gpuMs = [&](void (^fn)(id<MTLComputeCommandEncoder>)) -> double {
            double tot = 0;
            const int reps = 4;
            for (int r = 0; r < reps; ++r) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    fn(enc);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r > 0) tot += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                }
            }
            return tot / (reps - 1);
        };

        std::vector<int32_t> toks(B_test);
        for (uint32_t i = 0; i < B_test; ++i) toks[i] = 1000 + (i * 7919) % 150000;
        std::vector<int32_t> outs(B_test);
        reset();
        forwardBatch(toks.data(), B_test, outs.data(), false, false, nullptr, nullptr, 0, has_dspark);
        double full_ms = last_gpu_ms;
        PrefillMoeGroup* pg = (PrefillMoeGroup*)b_moe_pgroup.contents;
        uint32_t active_exp = 0, max_cnt = 0;
        for (uint32_t e = 0; e < 128; ++e) {
            if (pg->exp_cnt[e] > 0) active_exp++;
            if (pg->exp_cnt[e] > max_cnt) max_cnt = pg->exp_cnt[e];
        }

        const auto& L = layers[6];
        const auto& lp = loops[0];
        uint32_t B = B_test, d_val = D, tk_val = cfg_top_k;
        cur_pos = ctx_pos;

        double t_qkv = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) encodeFusedQKV(enc, layers[i % 24], b_ctrl_out, true, B);
        });
        double t_wo = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) encodeGemv(enc, layers[i % 24].wo, b_attn_o, 0, b_wo, 0, D, H * HD, B);
        });
        double t_attn = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) {
                bool is_swa = layers[i % 24].is_swa;
                PrefillAttnParams pap{ctx_pos, B, is_swa ? 1u : 0u, SWA_WIN, is_swa ? swa_cap : full_ctx, REL_EXT, 1.0f / std::sqrt(float(HD))};
                [enc setComputePipelineState:p_flash_attn_prefill];
                [enc setBuffer:b_q_h offset:0 atIndex:0]; [enc setBuffer:k_cache[i] offset:0 atIndex:1];
                [enc setBuffer:v_cache[i] offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:layers[i % 24].rel_bias.offset atIndex:4];
                [enc setBuffer:b_sink offset:0 atIndex:5]; [enc setBuffer:b_gate offset:0 atIndex:6];
                [enc setBuffer:b_attn_o offset:0 atIndex:7]; [enc setBytes:&pap length:sizeof(pap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(H, (B + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        double t_mega = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            MegaQKVRParams mp{B, ctx_pos, 1u, swa_cap, 0u, 22.6274f, 8.0f, 1e-6f, 8192.0f, 0.1f, 1.0f / std::sqrt(5.0f), 0u};
            for (int i = 0; i < 48; ++i) {
                uint64_t kv_st = uint64_t(i) * HKV * HD * 3 * sizeof(float);
                [enc setComputePipelineState:p_mega_qkvr_prefill];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.q_clip.offset atIndex:4]; [enc setBuffer:weightsBuf offset:L.r_clip.offset atIndex:5];
                [enc setBuffer:weightsBuf offset:L.k_conv.offset atIndex:6]; [enc setBuffer:weightsBuf offset:L.v_conv.offset atIndex:7];
                [enc setBuffer:b_dyn_k offset:0 atIndex:8]; [enc setBuffer:b_dyn_v offset:0 atIndex:9];
                [enc setBuffer:b_conv_k_all offset:kv_st atIndex:10]; [enc setBuffer:b_conv_v_all offset:kv_st atIndex:11];
                [enc setBuffer:k_cache[i] offset:0 atIndex:12]; [enc setBuffer:v_cache[i] offset:0 atIndex:13];
                [enc setBytes:&mp length:sizeof(mp) atIndex:14]; [enc setBuffer:b_q_h offset:0 atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(40, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:p_mega_qkvr_save];
                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b_v offset:0 atIndex:1];
                [enc setBuffer:b_conv_k_all offset:kv_st atIndex:2]; [enc setBuffer:b_conv_v_all offset:kv_st atIndex:3];
                [enc setBytes:&B length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        double t_conv = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            ConvParams cp_d{D, B, 0u, 1u, 1.0f / std::sqrt(5.0f), 0u};
            for (int i = 0; i < 48; ++i) {
                uint64_t d_st = uint64_t(i) * D * 3 * sizeof(float);
                encodeConv(enc, b_wo, L.attn_post_conv.offset, b_dummy, b_conv_attn_all, d_st, b_conv_attn_his_all, 0, b_ffn_inp, b_cur, cp_d, 1, false);
                encodeConv(enc, b_moe_y, L.ffn_post_conv.offset, b_dummy, b_conv_mlp_all, d_st, b_conv_mlp_his_all, 0, b_cur, b_ffn_inp, cp_d, 1, false);
            }
        });
        double t_mix_loop = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) {
                encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, L.attn_res_query.offset, weightsBuf, L.attn_norm.offset, b_ctrl_out, 5, 1, B, 1);
                encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset, weightsBuf, L.ffn_norm.offset, b_ffn_x, 5, 1, B, 1);
            }
            for (int i = 0; i < 24; ++i) {
                encodeMixDual(enc, b_bank, 0, b_bank_out, lp.msg_query, 0, b_msgs, b_msgs_norm, 2, 4, B);
                encodeLoopCtrlMulti(enc, b_mix_out, b_mix_norm, b_msgs, b_msgs_norm, 0, lp, 0, 3, true, weightsBuf, L.attn_norm.offset, 0, b_ctrl_out, B);
                encodeLoopCtrlMulti(enc, b_mix_out, b_mix_norm, b_msgs, b_msgs_norm, 0, lp, 3, 1, true, weightsBuf, L.ffn_norm.offset, 0, b_ffn_x, B);
            }
        });
        double t_router = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            float ws = 8.0f;
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                [enc setComputePipelineState:p_router1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:Li.ffn_gate_inp.offset atIndex:1];
                [enc setBuffer:weightsBuf offset:Li.exp_probs_b.offset atIndex:2]; [enc setBuffer:b_router_p offset:0 atIndex:3];
                [enc setBuffer:b_router_s offset:0 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_router_topk];
                [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
                [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
                [enc setBytes:&ws length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:p_moe_prefill_group];
                [enc setBuffer:b_top_ids offset:0 atIndex:0]; [enc setBuffer:b_moe_pgroup offset:0 atIndex:1];
                [enc setBytes:&B length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        uint32_t max_tiles = std::min<uint32_t>(128u + (B * tk_val) / 64u, 512u);
        double t_moe_gu = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                MoeParams mp{D, FF_EXP, Li.ffn_gate_up_scale.valid ? 1u : 0u, tk_val, 4.0f, 25.0f};
                [enc setComputePipelineState:p_moe_gather_x_half];
                [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:b_moe_pgroup offset:0 atIndex:1];
                [enc setBuffer:b_moe_x_pack offset:0 atIndex:2]; [enc setBytes:&d_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D / 4, B * tk_val, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_moe_gu_nvfp4a_prefill];
                [enc setBuffer:Li.moe_gu_a_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_gu_a_d offset:0 atIndex:1];
                [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:2];
                [enc setBuffer:b_moe_x_pack offset:0 atIndex:3]; [enc setBuffer:b_moe_pgroup offset:0 atIndex:4];
                [enc setBuffer:b_moe_h_h offset:0 atIndex:5]; [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 31) / 32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        double t_moe_dn = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) {
                const auto& Li = layers[i % 24];
                MoeParams mp{D, FF_EXP, Li.ffn_down_scale.valid ? 1u : 0u, tk_val, 4.0f, 25.0f};
                [enc setComputePipelineState:p_moe_dn_nvfp4a_prefill];
                [enc setBuffer:Li.moe_dn_a_qs offset:0 atIndex:0]; [enc setBuffer:Li.moe_dn_a_d offset:0 atIndex:1];
                [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:2];
                [enc setBuffer:b_moe_h_h offset:0 atIndex:3]; [enc setBuffer:b_moe_pgroup offset:0 atIndex:4];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:5]; [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_moe_red8_packed];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_pgroup offset:0 atIndex:1];
                [enc setBuffer:b_top_w offset:0 atIndex:2]; [enc setBuffer:b_moe_y offset:0 atIndex:3];
                [enc setBytes:&d_val length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        });
        double t_ds = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            if (has_dspark) encodeDsparkInject(enc, B, ctx_pos);
        });
        double sum = t_qkv + t_wo + t_attn + t_mega + t_conv + t_mix_loop + t_router + t_moe_gu + t_moe_dn + t_ds;
        printf("\n=== PREFILL GPU PROFILE (B=%u, ctx_pos=%u, active_exp=%u/128, max_cnt=%u) ===\n", B, ctx_pos, active_exp, max_cnt);
        printf("  48x QKV GEMM:        %6.2f ms (%4.1f%%)\n", t_qkv, 100.0*t_qkv/sum);
        printf("  48x Wo GEMM:         %6.2f ms (%4.1f%%)\n", t_wo, 100.0*t_wo/sum);
        printf("  48x Attn (ctx=%4u): %6.2f ms (%4.1f%%)\n", ctx_pos, t_attn, 100.0*t_attn/sum);
        printf("  48x MegaQKVR:        %6.2f ms (%4.1f%%)\n", t_mega, 100.0*t_mega/sum);
        printf("  96x ShortConv:       %6.2f ms (%4.1f%%)\n", t_conv, 100.0*t_conv/sum);
        printf("  48x Mix+24xLoop:     %6.2f ms (%4.1f%%)\n", t_mix_loop, 100.0*t_mix_loop/sum);
        printf("  48x Router+Group:    %6.2f ms (%4.1f%%)\n", t_router, 100.0*t_router/sum);
        printf("  48x MoE Gate+Up:     %6.2f ms (%4.1f%%)  (%.1f GB/s eff)\n", t_moe_gu, 100.0*t_moe_gu/sum, (48.0 * active_exp * 2.0 * FF_EXP * D * 36.0 / 64.0) / (t_moe_gu * 1e6));
        printf("  48x MoE Down+Red8:   %6.2f ms (%4.1f%%)  (%.1f GB/s eff)\n", t_moe_dn, 100.0*t_moe_dn/sum, (48.0 * active_exp * 1.0 * FF_EXP * D * 36.0 / 64.0) / (t_moe_dn * 1e6));
        printf("   1x DSpark Inject:   %6.2f ms (%4.1f%%)\n", t_ds, 100.0*t_ds/sum);
        printf("  SUM:                 %6.2f ms (%.1f tok/s) | real 1st-chunk forwardBatch: %.2f ms (%.1f tok/s)\n",
               sum, B / (sum / 1000.0), full_ms, B / (full_ms / 1000.0));
    }

    struct GenStats {
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int32_t prompt_tokens = 0;
        int32_t generated_tokens = 0;
        int32_t draft_n = 0;
        int32_t draft_accepted = 0;
        int32_t cached_tokens = 0;
    };

    // v15.5: Expected-Speedup Optimal (k_a*, k_b*) Adaptive Speculative Scheduler (B=2..16, 100% d=0 Exact!)
    // --tau -2: draft plan from measured costs and acceptance instead of pickOptimalDraftPlan's fixed calibration
    // (tuned for greedy decoding with SafeHighK verification). Acceptance is a running mean per drafter-margin
    // bucket over the drafts verification has decided; costs are moving averages of the drafter's and each
    // verification batch size's wall time, so the plan follows sampling, exact routing and context depth.
    struct DraftCalibration {
        static constexpr int N_BUCKETS = 10;  // margin buckets of width 1, the last one open-ended
        float accept[N_BUCKETS], seen[N_BUCKETS];
        // n-gram draft j matches the emitted token given drafts < j did, per suffix match length 3, 4 or 5. Learned
        // from every proposal, verified or not, against the tokens the step emitted.
        float ngram_accept[3][MAX_B], ngram_seen[3][MAX_B];
        float draft_ms = 6.0f, verify_ms[MAX_B + 1];
        float dspark_tokens_per_ms = 0.05f;  // realized by DSpark-drafted steps, drafter time included
        static int bucket(float margin) { return std::min(N_BUCKETS - 1, std::max(0, int(margin))); }
        DraftCalibration() {
            for (int b = 0; b < N_BUCKETS; ++b) {
                accept[b] = 1.0f / (1.0f + std::exp(-((b + 0.5f) - 1.80f) * 0.65f));  // pickOptimalDraftPlan's curve
                seen[b] = 8.0f;
            }
            for (uint32_t n = 0; n <= MAX_B; ++n) verify_ms[n] = 20.0f + 2.0f * n;
            for (auto& row : ngram_accept) std::fill(std::begin(row), std::end(row), 0.6f);
            for (auto& row : ngram_seen) std::fill(std::begin(row), std::end(row), 8.0f);
        }
        void observeNgram(const NgramProposal& p, const int32_t* emitted, size_t n_emitted) {
            float* acc = ngram_accept[p.match_len - 3]; float* seen_n = ngram_seen[p.match_len - 3];
            for (uint32_t j = 0; j < std::min<size_t>(std::min<uint32_t>(p.k, MAX_B), n_emitted); ++j) {
                const bool ok = p.toks[j] == emitted[j];
                seen_n[j] = std::min(seen_n[j] + 1.0f, 400.0f);
                acc[j] += ((ok ? 1.0f : 0.0f) - acc[j]) / seen_n[j];
                if (!ok) break;
            }
        }
        // How many of the proposal's drafts to verify: 0 unless some count beats baseline_tokens_per_ms.
        uint32_t ngramDrafts(const NgramProposal& p, float baseline_tokens_per_ms) const {
            const float* acc = ngram_accept[p.match_len - 3];
            uint32_t best_k = 0;
            float best_rate = baseline_tokens_per_ms, e_len = 1.0f, prod_p = 1.0f;
            for (uint32_t k = 1; k <= std::min<uint32_t>(p.k, MAX_B - 1); ++k) {
                prod_p *= acc[k - 1];
                e_len += prod_p;
                if (e_len / verify_ms[1 + k] > best_rate) { best_rate = e_len / verify_ms[1 + k]; best_k = k; }
            }
            return best_k;
        }
        void observe(float margin, bool accepted) {
            int b = bucket(margin);
            seen[b] = std::min(seen[b] + 1.0f, 400.0f);
            accept[b] += ((accepted ? 1.0f : 0.0f) - accept[b]) / seen[b];
        }
        static void track(float& ema, double ms) { ema += 0.1f * (float(ms) - ema); }
    } draft_cal;
    struct PhaseProfile { double wall = 0, gpu = 0; int n = 0; } prof_draft, prof_verify[MAX_B + 1];

    void pickCalibratedDraftPlan(uint32_t max_k, uint32_t draft_b_k, const float* margins, const int32_t* drafts,
                                 const int32_t* drafts_b, uint32_t& out_ka, uint32_t& out_kb, bool& out_tree) const {
        const bool can_tree = (cfg_tree_thresh > 0.0f) && (draft_b_k > 0) &&
                              (margins[0] < cfg_tree_thresh) && (drafts_b[0] != drafts[0]);
        const float p0 = draft_cal.accept[DraftCalibration::bucket(margins[0])];
        const float p_b0 = can_tree ? (1.0f - p0) * (0.45f * std::exp(-0.45f * std::max(margins[0], 0.0f))) : 0.0f;
        float best_rate = -1.0f;
        out_ka = 1; out_kb = 0;
        for (uint32_t kb = 0; kb <= (can_tree ? draft_b_k : 0u); kb += std::max<uint32_t>(draft_b_k, 1u)) {
            float e_len = 1.0f + (kb > 0 ? p_b0 : 0.0f), prod_p = 1.0f;
            for (uint32_t ka = 1; ka <= std::min<uint32_t>(max_k, MAX_B - 1 - kb); ++ka) {
                prod_p *= draft_cal.accept[DraftCalibration::bucket(margins[ka - 1])];
                e_len += prod_p;
                const float rate = e_len / (draft_cal.draft_ms + draft_cal.verify_ms[1 + ka + kb]);
                if (rate > best_rate) { best_rate = rate; out_ka = ka; out_kb = kb; }
            }
        }
        out_tree = out_kb > 0;
    }

    void pickOptimalDraftPlan(uint32_t max_k, uint32_t draft_b_k,
                              const float* margins, const int32_t* drafts, const int32_t* drafts_b,
                              uint32_t& out_ka, uint32_t& out_kb, bool& out_tree) const {
        float p[16];
        for (uint32_t j = 0; j < max_k && j < 16u; ++j) {
            // Calibrated DSpark logit-gap -> acceptance probability (m=0.5->0.30, 1.8->0.50, 3.5->0.75, 5.5->0.92)
            float pj = 1.0f / (1.0f + std::exp(-(margins[j] - 1.80f) * 0.65f));
            if (j >= 7u) pj *= 0.90f; // slight conservative discount for 2nd-wave chained drafts
            p[j] = pj;
        }
        bool can_tree = (cfg_tree_thresh > 0.0f) && (draft_b_k > 0) &&
                        (margins[0] < cfg_tree_thresh) && (drafts_b[0] != drafts[0]);
        float p_b0 = can_tree ? (1.0f - p[0]) * (0.45f * std::exp(-0.45f * std::max(margins[0], 0.0f))) : 0.0f;

        bool has_vq = (layers[CORE_START].moe_vq_mode > 0);
        bool dist_decay = (cfg_moe_v12_mode == 4 || cfg_moe_v12_mode == 5);
        bool far_decay2 = (cfg_moe_v12_mode == 6);
        bool dyn_anchor = (cfg_moe_v12_mode == 3 || cfg_moe_v12_mode == 5);
        float t_base = (has_vq ? 10.6f : 12.2f) - (dyn_anchor ? 1.2f : 0.0f);
        float vq_sc  = has_vq ? 0.78f : 1.0f;

        float dk_sc  = (cfg_moe_v12_mode == 1 && cfg_moe_draft_k <= 2) ? 0.72f : 1.0f;

        auto step_cost = [&](uint32_t n_extra) -> float {
            float t = t_base;
            for (uint32_t j = 1; j <= n_extra; ++j) {
                float cj = 1.85f * dk_sc;
                if (dist_decay) {
                    if (j <= 2)      cj = 1.85f;
                    else if (j == 3) cj = 1.25f;
                    else             cj = 0.75f;
                } else if (far_decay2) {
                    cj = (j <= 4) ? 1.85f : 1.15f;
                }
                t += cj * vq_sc;
            }
            return t;
        };

        float best_rate = -1.0f;
        uint32_t best_ka = 1, best_kb = 0;
        for (uint32_t kb = 0; kb <= (can_tree ? draft_b_k : 0u); kb += (draft_b_k > 0 ? draft_b_k : 1u)) {
            if (kb > 0 && !can_tree) continue;
            uint32_t ka_lim = std::min<uint32_t>(max_k, MAX_B - 1 - kb);
            float e_len = 1.0f + (kb > 0 ? p_b0 : 0.0f);
            float prod_p = 1.0f;
            for (uint32_t ka = 1; ka <= ka_lim; ++ka) {
                prod_p *= p[ka - 1];
                e_len += prod_p;
                float rate = e_len / step_cost(ka + kb);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_ka = ka;
                    best_kb = kb;
                }
            }
        }
        out_ka = best_ka;
        out_kb = best_kb;
        out_tree = (best_kb > 0);
    }

    typedef int (*TokenCB)(const int32_t* tokens, int n_tokens, void* user_data);

    std::vector<float> last_vis_embeds;

    // Switches the LM-head argmax to Gumbel-max sampling at `temperature` (0: greedy). Q4A or Q8_0 output head.
    void setSampling(float temperature, uint32_t seed) {
        const bool samplable_head = output_w.has_q4a || output_w.type == GGML_TYPE_Q8_0;
        if (temperature > 0.0f && (!samplable_head || cfg_lm_q2))
            throw std::runtime_error("temperature sampling needs a Q4_0 or Q8_0 output head and no --lm-q2");
        cfg_inv_temp = temperature > 0.0f ? 1.0f / temperature : 0.0f;
        cfg_seed = seed;
    }

    // Teacher-forced replay of a recorded conversation, shaped like serving it: runs of context tokens
    // (sampled[i] == 0) go through prefill chunks, runs of sampled tokens through verification batches of
    // `verify_b` rows with the same MoE routing as speculative verification. out_argmax[i] is the greedy
    // prediction for token i+1 (-1 where a prefill row has no logits); out_gap[i] is
    // softcap(logit[toks[i+1]]) - softcap(max logit), 0 when toks[i+1] is the argmax (NaN where unknown).
    void scoreReplay(const int32_t* toks, const uint8_t* sampled, int n, uint32_t verify_b,
                     int32_t* out_argmax, float* out_gap) {
        if ((uint32_t)n + 8u >= full_ctx) throw std::runtime_error("replay exceeds engine max_ctx");
        verify_b = std::max<uint32_t>(1, std::min<uint32_t>(verify_b, MAX_B));
        auto scap = [](float x) { return 30.0f * std::tanh(x / 30.0f); };
        std::fill(out_argmax, out_argmax + n, -1);
        std::fill(out_gap, out_gap + n, NAN);
        reset();
        const int pref_chunk = (int)effectivePrefChunk();
        int32_t outs[PREF_MAX_B];
        float mvals[MAX_B], dvals[MAX_B];
        for (int i = 0; i < n; ) {
            int end = i;
            while (end < n && (sampled[end] != 0) == (sampled[i] != 0)) ++end;
            if (sampled[i]) {
                for (int i0 = i; i0 < end; i0 += (int)verify_b) {
                    uint32_t B = (uint32_t)std::min<int>((int)verify_b, end - i0);
                    forwardBatch(toks + i0, B, outs, true, true, mvals, dvals);
                    for (uint32_t b = 0; b < B; ++b) {
                        out_argmax[i0 + b] = outs[b];
                        if (i0 + (int)b + 1 >= n) continue;
                        if (outs[b] == toks[i0 + b + 1]) out_gap[i0 + b] = 0.0f;
                        else if (b + 1 < B) out_gap[i0 + b] = scap(dvals[b]) - scap(mvals[b]);
                    }
                }
            } else {
                int rem = end - i, n_ch = (rem + pref_chunk - 1) / pref_chunk;
                for (int i0 = i; i0 < end; ) {
                    uint32_t B = (uint32_t)std::min<int>((rem + n_ch - 1) / n_ch, end - i0);
                    forwardBatch(toks + i0, B, outs, true, false);
                    int last = i0 + (int)B - 1;
                    out_argmax[last] = outs[B - 1];
                    if (B <= MAX_B) for (uint32_t b = 0; b + 1 < B; ++b) out_argmax[i0 + b] = outs[b];
                    for (int j = i0; j <= last && j + 1 < n; ++j)
                        if (out_argmax[j] == toks[j + 1]) out_gap[j] = 0.0f;
                    i0 += (int)B;
                }
            }
            i = end;
        }
        reset();
    }

    void generateStream(const int32_t* prompt_tokens, int n_prompt, int max_tokens,
                        int32_t eos_id, int32_t eot_id, TokenCB cb, void* ud, GenStats* st,
                        const float* img_embeds = nullptr, int n_img_embeds = 0,
                        const int32_t* img_slot_map = nullptr, const int32_t* cache_key_tokens = nullptr) {
        if (n_prompt <= 0) return;
        if ((uint32_t)n_prompt + 8u >= full_ctx) {
            throw std::runtime_error("Prompt length exceeds engine max_ctx (" + std::to_string(n_prompt) + " >= " + std::to_string(full_ctx) + ")");
        }
        int safe_max = std::min<int>(max_tokens, (int)(full_ctx - (uint32_t)n_prompt - 8u));
        if (safe_max <= 0) return;
        max_tokens = safe_max;

        const int32_t* key_toks = cache_key_tokens ? cache_key_tokens : prompt_tokens;
        id<MTLBuffer> img_buf = nil;
        if (img_embeds && n_img_embeds > 0 && img_slot_map) {
            size_t nbytes = size_t(n_img_embeds) * D * sizeof(float);
            img_buf = [dev newBufferWithBytes:img_embeds length:nbytes options:MTLResourceStorageModeShared];
        }

        auto tp0 = std::chrono::high_resolution_clock::now();
        int32_t next_tok = 0;
        bool use_ds = has_dspark && cfg_n_draft > 0;
        int start_pos = 0;
        bool exact_prompt_hit = false;

        if (cfg_prefix_cache) {
            auto prefix_match = [&](const std::vector<int32_t>& ref) -> bool {
                if (ref.empty() || (int)ref.size() > n_prompt) return false;
                return std::memcmp(ref.data(), key_toks, ref.size() * sizeof(int32_t)) == 0;
            };
            // Pick deepest valid exact-prefix state (0=cold, 1=live, 2=ckpt_prompt, 3=ckpt_sys)
            int best_src = 0;
            int best_len = 0;
            if (live_dspark_synced == use_ds && !live_tokens.empty() && (int)live_tokens.size() < n_prompt &&
                (int)live_tokens.size() == (int)cur_pos && prefix_match(live_tokens)) {
                best_src = 1;
                best_len = (int)live_tokens.size();
            }
            if (ckpt_prompt.valid && ckpt_prompt.dspark_synced == use_ds && prefix_match(ckpt_prompt.tokens)) {
                int len = (int)ckpt_prompt.tokens.size();
                if ((len < n_prompt || (len == n_prompt && ckpt_prompt.has_next_tok && cfg_inv_temp == 0.0f)) && len > best_len) {
                    best_src = 2;
                    best_len = len;
                }
            }
            if (ckpt_sys.valid && ckpt_sys.dspark_synced == use_ds && prefix_match(ckpt_sys.tokens)) {
                int len = (int)ckpt_sys.tokens.size();
                if (len < n_prompt && len > best_len) {
                    best_src = 3;
                    best_len = len;
                }
            }

            if (best_src == 1) {
                start_pos = best_len;
                // Keep checkpoints whose prefix <= start_pos intact!
                if (ckpt_prompt.valid && (int)ckpt_prompt.tokens.size() > start_pos) ckpt_prompt.valid = false;
                if (ckpt_sys.valid    && (int)ckpt_sys.tokens.size()    > start_pos) ckpt_sys.valid = false;
            } else if (best_src == 2) {
                restoreCheckpoint(ckpt_prompt);
                start_pos = best_len;
                if (start_pos == n_prompt) {
                    exact_prompt_hit = true;
                    next_tok = ckpt_prompt.next_tok;
                }
                if (ckpt_sys.valid && (int)ckpt_sys.tokens.size() > start_pos) ckpt_sys.valid = false;
            } else if (best_src == 3) {
                restoreCheckpoint(ckpt_sys);
                start_pos = best_len;
                ckpt_prompt.valid = false;
            } else {
                reset();
            }
        } else {
            reset();
        }

        // Identify shared system/tools prefix boundary (first <|message_user|>=200000 after >=128 tokens)
        int sys_snap_pos = -1;
        if (cfg_prefix_cache && (!ckpt_sys.valid || (int)ckpt_sys.tokens.size() > start_pos)) {
            for (int k = 128; k < n_prompt - 8; ++k) {
                if (prompt_tokens[k] == 200000) { // <|message_user|>
                    sys_snap_pos = k;
                    break;
                }
            }
        }

        const int pref_chunk = (int)effectivePrefChunk();
        if (!exact_prompt_hit) {
            int32_t outs[PREF_MAX_B];
            for (int i = start_pos; i < n_prompt; ) {
                int target_end = (sys_snap_pos > i) ? sys_snap_pos : n_prompt;
                int rem = target_end - i;
                int n_ch = (rem + pref_chunk - 1) / pref_chunk;
                uint32_t chunk = (uint32_t)((rem + n_ch - 1) / n_ch);
                bool last = (i + (int)chunk == n_prompt);
                forwardBatch(prompt_tokens + i, chunk, outs, last, false, nullptr, nullptr, 0, use_ds,
                             img_buf, img_slot_map ? (img_slot_map + i) : nullptr);
                if (last) next_tok = outs[chunk - 1];
                i += (int)chunk;
                if (cfg_prefix_cache && sys_snap_pos > 0 && i == sys_snap_pos) {
                    saveCheckpoint(ckpt_sys, key_toks, (size_t)i, use_ds, false, 0);
                }
            }
            if (cfg_prefix_cache && n_prompt >= 32) {
                saveCheckpoint(ckpt_prompt, key_toks, (size_t)n_prompt, use_ds, true, next_tok);
            }
        }
        auto tp1 = std::chrono::high_resolution_clock::now();

        std::vector<int32_t> hist(prompt_tokens, prompt_tokens + n_prompt);
        int n_gen = 0;
        auto is_stop = [&](int32_t t) { return (eos_id >= 0 && t == eos_id) || (eot_id >= 0 && t == eot_id); };

        auto emit_one = [&](int32_t t) -> bool {
            hist.push_back(t);
            n_gen++;
            if (cb) { if (cb(&t, 1, ud) != 0) return false; }
            if (is_stop(t) || n_gen >= max_tokens) return false;
            return true;
        };

        auto td0 = std::chrono::high_resolution_clock::now();
        bool cont = emit_one(next_tok);
        int32_t draft_n = 0, draft_acc = 0;

        if (cont && !use_ds && !cfg_ngram) {
            while (n_gen < max_tokens) {
                int32_t tok = hist.back(), nxt = 0;
                forwardBatch(&tok, 1, &nxt, true, false);
                if (!emit_one(nxt)) break;
            }
        } else if (cont && !use_ds && cfg_ngram) {
            // Pure Zero-Cost N-Gram Speculation (falls back to B=1 when no match!)
            const uint32_t ng_lim = (layers[0].wq.has_q4a && !layers[0].wq.has_q2 && !cfg_lm_q2) ? 15u : 7u;
            const bool calibrated = cfg_tau <= -2.0f;
            auto timed = [&](auto&& run, uint32_t B) {
                auto t0 = std::chrono::high_resolution_clock::now();
                run();
                DraftCalibration::track(draft_cal.verify_ms[B],
                    std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
            };
            while (n_gen < max_tokens) {
                const NgramProposal ng = ngramPropose(hist, std::min<uint32_t>(cfg_n_draft > 0 ? cfg_n_draft : 4, ng_lim));
                const int32_t* drafts = ng.toks;
                const uint32_t k_use = calibrated ? draft_cal.ngramDrafts(ng, 1.0f / draft_cal.verify_ms[1]) : ng.k;
                const size_t hist_before = hist.size();
                if (k_use == 0) {
                    int32_t tok = hist.back(), nxt = 0;
                    timed([&] { forwardBatch(&tok, 1, &nxt, true, false); }, 1);
                    const bool more = emit_one(nxt);
                    if (calibrated) draft_cal.observeNgram(ng, hist.data() + hist_before, hist.size() - hist_before);
                    if (!more) break;
                } else {
                    uint32_t pos_anchor = cur_pos;
                    int32_t vin[16]; vin[0] = hist.back();
                    for (uint32_t k = 0; k < k_use; ++k) vin[k + 1] = drafts[k];
                    int32_t vout[16];
                    timed([&] { forwardBatch(vin, k_use + 1, vout, true, true); }, k_use + 1);
                    uint32_t n_match = 0;
                    bool stop = false;
                    while (n_match < k_use && vout[n_match] == drafts[n_match]) {
                        if (!emit_one(drafts[n_match])) { stop = true; n_match++; break; }
                        n_match++;
                    }
                    if (!stop && n_gen < max_tokens) {
                        if (!emit_one(vout[n_match])) stop = true;
                    }
                    if (calibrated) draft_cal.observeNgram(ng, hist.data() + hist_before, hist.size() - hist_before);
                    draft_n += (int32_t)k_use; draft_acc += (int32_t)n_match;
                    uint32_t n_commit = n_match + 1;
                    if (n_commit < k_use + 1) rollbackConvStates(n_commit - 1);
                    cur_pos = pos_anchor + n_commit;
                    if (stop) break;
                }
            }
        } else if (cont) {
            // DSpark (+ optional N-gram B=16 hybrid + optional v14 2-Branch Tree + v15.5 2x DSpark Chaining!)
            const bool can_b16 = false;
            const uint32_t ng_lim = 7u;
            int32_t drafts[16], drafts_b[8]; float margins[16], margins_b[8];
            uint32_t max_k = std::min<uint32_t>(cfg_n_draft > 0 ? cfg_n_draft : 7u, 7u);
            uint32_t draft_b_k = (cfg_tree_thresh > 0.0f && cfg_tree_b_k > 0) ? std::min<uint32_t>(cfg_tree_b_k, max_k) : 0u;
            auto pick_k = [&]() -> uint32_t {
                if (cfg_tau <= 0.0f) return max_k;
                float pcum = 1.0f; uint32_t ku = 0;
                for (uint32_t s = 0; s < max_k; ++s) {
                    pcum *= 1.0f / (1.0f + std::exp(-margins[s]));
                    if (s == 0 || pcum >= cfg_tau) ku = s + 1; else break;
                }
                return std::max<uint32_t>(1, ku);
            };
            auto maybe_chain_wave2 = [&](uint32_t& k_avail) {
                if (!can_b16 || cfg_chain_thresh <= 0.0f || cfg_tau >= 0.0f || max_k < 7u) return;
                if (cur_pos + 16u >= full_ctx) return;
                float prod_p7 = 1.0f;
                for (uint32_t j = 0; j < 7u; ++j) {
                    prod_p7 *= 1.0f / (1.0f + std::exp(-(margins[j] - 1.80f) * 0.65f));
                }
                if (prod_p7 >= cfg_chain_thresh) {
                    dsparkInjectAndDraft(0, 0, drafts[6], cur_pos + 7u, 7u, drafts + 7, margins + 7,
                                         -1, 0, nullptr, nullptr, -1, 0, cur_pos);
                    k_avail = 14u;
                }
            };
            bool next_from_ngram = false;
            uint32_t next_ng_k = 0;
            uint32_t next_k_avail = max_k;
            NgramProposal next_ng;
            // Sets next_ng, next_ng_k and next_from_ngram, and on an n-gram step its drafts.
            auto propose_ngram = [&]() {
                next_ng = ngramPropose(hist, ng_lim);
                next_ng_k = (cfg_tau <= -2.0f) ? draft_cal.ngramDrafts(next_ng, draft_cal.dspark_tokens_per_ms) : next_ng.k;
                next_from_ngram = (cfg_tau <= -2.0f) ? next_ng_k > 0 : next_ng_k >= 3;
                if (next_from_ngram) std::copy(next_ng.toks, next_ng.toks + next_ng_k, drafts);
            };
            if (cfg_ngram) propose_ngram();
            dsparkInjectAndDraft(0, 0, hist.back(), cur_pos, next_from_ngram ? 0 : max_k, drafts, margins, -1,
                                 next_from_ngram ? 0 : draft_b_k, drafts_b, margins_b);
            if (!next_from_ngram) maybe_chain_wave2(next_k_avail);
            while (n_gen < max_tokens) {
                uint32_t pos_anchor = cur_pos;
                bool from_ngram = next_from_ngram;
                const NgramProposal step_ng = next_ng;
                const size_t hist_before = hist.size();
                uint32_t k_a = 0, k_b = 0, branch_b_start = 0;
                bool use_tree = false;
                if (from_ngram) {
                    k_a = next_ng_k;
                } else if (cfg_tau <= -2.0f) {
                    pickCalibratedDraftPlan(next_k_avail, draft_b_k, margins, drafts, drafts_b, k_a, k_b, use_tree);
                    if (use_tree) branch_b_start = 1 + k_a;
                } else if (cfg_tau < 0.0f) {
                    pickOptimalDraftPlan(next_k_avail, draft_b_k, margins, drafts, drafts_b, k_a, k_b, use_tree);
                    if (use_tree) branch_b_start = 1 + k_a;
                } else {
                    uint32_t k_use = pick_k();
                    use_tree = (cfg_tree_thresh > 0.0f) && (draft_b_k > 0) &&
                               (margins[0] < cfg_tree_thresh) && (drafts_b[0] != drafts[0]);
                    k_a = k_use;
                    if (use_tree) {
                        k_b = draft_b_k;
                        if (k_a > k_b) k_a -= k_b;
                        else if (1 + k_a + k_b > MAX_B) k_a = MAX_B - 1 - k_b;
                        branch_b_start = 1 + k_a;
                    }
                }
                uint32_t B_run = 1 + k_a + k_b;
                int32_t vin[16]; vin[0] = hist.back();
                for (uint32_t k = 0; k < k_a; ++k) vin[k + 1] = drafts[k];
                for (uint32_t j = 0; j < k_b; ++j) vin[branch_b_start + j] = drafts_b[j];
                int32_t vout[16]; float mvals[16], dvals[16];
                // NEVER apply relaxed acceptance to N-gram drafts (prevents echo feedback loops)!
                bool use_rel = (cfg_accept_delta > 0.0f || cfg_conf_boost > 0.0f) && !from_ngram && cfg_inv_temp == 0.0f;
                auto tv0 = std::chrono::high_resolution_clock::now();
                forwardBatch(vin, B_run, vout, true, true, use_rel ? mvals : nullptr, use_rel ? dvals : nullptr, branch_b_start);
                const double verify_wall = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tv0).count();
                { double w = verify_wall;
                  DraftCalibration::track(draft_cal.verify_ms[B_run], w);
                  prof_verify[B_run].wall += w; prof_verify[B_run].gpu += last_gpu_ms; prof_verify[B_run].n++; }
                uint32_t n_match = 0; bool stop = false;
                auto scap = [](float x) { return 30.0f * std::tanh(x / 30.0f); };
                auto would_repeat_trigram = [&](int32_t cand) -> bool {
                    size_t hn = hist.size();
                    if (hn < 6) return false;
                    int32_t a = hist[hn - 2], b = hist[hn - 1];
                    size_t lo = (hn > 128) ? (hn - 128) : 0;
                    uint32_t bi_cnt = 0;
                    for (size_t j = lo; j + 1 < hn; ++j) {
                        if (j + 2 < hn && hist[j] == a && hist[j + 1] == b && hist[j + 2] == cand) return true;
                        if (hist[j] == b && hist[j + 1] == cand) { if (++bi_cnt >= 3) return true; }
                    }
                    return false;
                };
                auto check_relaxed = [&](int32_t v_tok, int32_t d_tok, float mv, float dv, float mg) -> bool {
                    bool no_ctrl = (v_tok < 199999 && d_tok < 199999);
                    float d_eff = cfg_accept_delta;
                    float m_floor = (cfg_accept_delta == 0.0f) ? 2.5f : 1.5f;
                    if (cfg_conf_boost > 0.0f && mg > m_floor) {
                        d_eff += cfg_conf_boost * std::min(mg - m_floor, 3.0f);
                    }
                    // Safety cap: never accept a token > 2.0 softcap-logits below target top-1!
                    float d_cap = std::max(cfg_accept_delta, 2.0f);
                    if (d_eff > d_cap) d_eff = d_cap;
                    return use_rel && no_ctrl && (d_eff > 0.0f) &&
                           (scap(dv) >= scap(mv) - d_eff) &&
                           !would_repeat_trigram(d_tok);
                };
                while (n_match < k_a) {
                    bool exact = (vout[n_match] == drafts[n_match]);
                    bool relaxed = !exact && check_relaxed(vout[n_match], drafts[n_match], mvals[n_match], dvals[n_match], margins[n_match]);
                    if (!exact && !relaxed) break;
                    if (!emit_one(drafts[n_match])) { stop = true; n_match++; break; }
                    n_match++;
                }

                uint32_t n_commit = 0;
                int rb_idx = -1;
                int compact_src_b = -1;
                uint32_t compact_count = 0;

                if (n_match == 0 && use_tree && vout[0] == drafts_b[0]) {
                    // 100% Bit-Exact Branch-B Rescue!
                    uint32_t m_b = 1;
                    if (!emit_one(drafts_b[0])) stop = true;
                    while (!stop && m_b < k_b) {
                        uint32_t slot = branch_b_start + m_b - 1;
                        bool exact = (vout[slot] == drafts_b[m_b]);
                        bool relaxed = !exact && check_relaxed(vout[slot], drafts_b[m_b], mvals[slot], dvals[slot], margins_b[m_b]);
                        if (!exact && !relaxed) break;
                        if (!emit_one(drafts_b[m_b])) { stop = true; m_b++; break; }
                        m_b++;
                    }
                    if (!stop && n_gen < max_tokens) {
                        if (!emit_one(vout[branch_b_start + m_b - 1])) stop = true;
                    }
                    n_match = m_b;
                    n_commit = 1 + m_b;
                    rb_idx = (int)(branch_b_start + m_b - 1);
                    compact_src_b = (int)branch_b_start;
                    compact_count = m_b;
                } else {
                    if (!stop && n_gen < max_tokens) {
                        if (!emit_one(vout[n_match])) stop = true;
                    }
                    n_commit = n_match + 1;
                    rb_idx = (n_commit < B_run) ? (int)(n_commit - 1) : -1;
                }
                draft_n += (int32_t)(k_a + k_b); draft_acc += (int32_t)n_match;
                if (!from_ngram) {
                    const uint32_t chain_accepted = (compact_src_b > 0) ? 0u : n_match;
                    for (uint32_t j = 0; j < std::min<uint32_t>(chain_accepted + 1, k_a); ++j)
                        draft_cal.observe(margins[j], j < chain_accepted);
                    draft_cal.dspark_tokens_per_ms += 0.05f *
                        (float(n_commit) / (draft_cal.draft_ms + float(verify_wall)) - draft_cal.dspark_tokens_per_ms);
                }
                if (cfg_ngram && cfg_tau <= -2.0f) draft_cal.observeNgram(step_ng, hist.data() + hist_before, hist.size() - hist_before);
                cur_pos = pos_anchor + n_commit;
                if (stop) {
                    if (cfg_prefix_cache) {
                        // Keep Target KV (if Branch-B) + DSpark KV + conv states synchronized at cur_pos!
                        dsparkInjectAndDraft(n_commit, pos_anchor, hist.back(), cur_pos, 0, nullptr, nullptr, rb_idx,
                                             0, nullptr, nullptr, compact_src_b, compact_count);
                    } else if (rb_idx >= 0) {
                        rollbackConvStates((uint32_t)rb_idx);
                    }
                    break;
                }
                next_from_ngram = false; next_ng_k = 0; next_k_avail = max_k;
                if (cfg_ngram) propose_ngram();
                auto td0 = std::chrono::high_resolution_clock::now();
                dsparkInjectAndDraft(n_commit, pos_anchor, hist.back(), cur_pos, next_from_ngram ? 0 : max_k, drafts, margins, rb_idx,
                                     next_from_ngram ? 0 : draft_b_k, drafts_b, margins_b, compact_src_b, compact_count);
                if (!next_from_ngram) {
                    double w = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
                    DraftCalibration::track(draft_cal.draft_ms, w);
                    prof_draft.wall += w; prof_draft.gpu += last_gpu_ms; prof_draft.n++;
                }
                if (!next_from_ngram) maybe_chain_wave2(next_k_avail);
            }
        }
        // Record exact live KV state [0 .. cur_pos-1] for zero-copy next-turn continuation
        if (cfg_prefix_cache && cur_pos <= hist.size()) {
            live_tokens.assign(hist.begin(), hist.begin() + cur_pos);
            if (cache_key_tokens) {
                size_t klen = std::min<size_t>((size_t)n_prompt, live_tokens.size());
                std::memcpy(live_tokens.data(), key_toks, klen * sizeof(int32_t));
            }
            live_dspark_synced = use_ds;
        } else {
            live_tokens.clear();
            live_dspark_synced = false;
        }
        if (getenv("INKLING_PROF")) {
            auto line = [](const char* name, PhaseProfile& p) {
                if (p.n) fprintf(stderr, "prof %s n=%d wall %.2f gpu %.2f ms\n", name, p.n, p.wall / p.n, p.gpu / p.n);
                p = PhaseProfile{};
            };
            double phases = prof_draft.wall;
            for (uint32_t b = 1; b <= MAX_B; ++b) phases += prof_verify[b].wall;
            const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();
            fprintf(stderr, "prof decode %.1f ms, outside drafter and verification %.1f ms\n", decode_ms, decode_ms - phases);
            line("draft", prof_draft);
            for (uint32_t b = 1; b <= MAX_B; ++b) { char nm[16]; snprintf(nm, sizeof nm, "verify B%u", b); line(nm, prof_verify[b]); }
        }
        auto td1 = std::chrono::high_resolution_clock::now();
        if (st) {
            st->prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            st->decode_ms  = std::chrono::duration<double, std::milli>(td1 - td0).count();
            st->prompt_tokens = n_prompt;
            st->generated_tokens = n_gen;
            st->draft_n = draft_n;
            st->draft_accepted = draft_acc;
            st->cached_tokens = start_pos;
        }
    }
};

#ifdef INKLING_SHARED_LIB
extern "C" {
void* inkling_create(const char* model_path, const char* dspark_path,
                     const char* metal_path, const char* ds_metal_path, uint32_t max_ctx) {
    try {
        auto* eng = new InklingMetal4Engine();
        eng->init(model_path, dspark_path ? dspark_path : "", metal_path, ds_metal_path, max_ctx);
        // Quick warmup
        eng->reset();
        int32_t dm = 100, dout = 0;
        eng->forwardBatch(&dm, 1, &dout, true, false);
        return (void*)eng;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_create failed: %s\n", e.what());
        return nullptr;
    }
}
void inkling_destroy(void* h) { delete (InklingMetal4Engine*)h; }
void inkling_set_config(void* h, uint32_t n_draft, uint32_t top_k, uint32_t n_passes, float tau, int ngram) {
    auto* eng = (InklingMetal4Engine*)h;
    eng->cfg_n_draft = n_draft; eng->cfg_top_k = top_k; eng->cfg_n_passes = n_passes;
    eng->cfg_tau = tau; eng->cfg_ngram = (ngram != 0);
}
void inkling_set_q2(void* h, uint32_t moe_q2, uint32_t attn_q2, uint32_t top_k_core) {
    auto* eng = (InklingMetal4Engine*)h;
    eng->cfg_top_k_core = top_k_core;
    if (moe_q2 > 0) eng->quantizeMoEQ2(moe_q2);
    if (attn_q2 > 0) eng->quantizeAttnQ2(attn_q2);
}
void inkling_set_accept_delta(void* h, float accept_delta, uint32_t tk_p0, uint32_t tk_p1, uint32_t tk_p2, int dspark_q2) {
    auto* eng = (InklingMetal4Engine*)h;
    eng->cfg_accept_delta = accept_delta;
    eng->cfg_tk_p0 = tk_p0; eng->cfg_tk_p1 = tk_p1; eng->cfg_tk_p2 = tk_p2;
    eng->cfg_dspark_q2 = (dspark_q2 != 0);
}
void inkling_set_v11(void* h, uint32_t moe_pool, uint32_t moe_asym, uint32_t skip_p1_moe, uint32_t dspark_lm_q2, uint32_t lm_q2, float conf_boost) {
    auto* eng = (InklingMetal4Engine*)h;
    eng->cfg_moe_pool = moe_pool;
    eng->cfg_moe_asym = moe_asym;
    eng->cfg_skip_p1_moe = skip_p1_moe;
    eng->cfg_dspark_lm_q2 = (dspark_lm_q2 != 0);
    eng->cfg_lm_q2 = (lm_q2 != 0);
    eng->cfg_conf_boost = conf_boost;
    if (lm_q2 != 0) eng->quantizeLMQ2();
}
void inkling_set_v12(void* h, uint32_t mode, uint32_t draft_k, float mass_thresh) {
    auto* eng = (InklingMetal4Engine*)h;
    eng->cfg_moe_v12_mode = mode;
    eng->cfg_moe_draft_k = draft_k;
    eng->cfg_moe_mass_thresh = mass_thresh;
}
void inkling_set_tree(void* h, float thresh, uint32_t b_k) {
    auto* eng = (InklingMetal4Engine*)h;
    eng->cfg_tree_thresh = thresh;
    if (b_k > 0) eng->cfg_tree_b_k = b_k;
}
void inkling_set_nvfp4a(void* h, int enable) {
    if (enable) ((InklingMetal4Engine*)h)->repackMoENVFP4A();
}
void inkling_set_vq(void* h, uint32_t mode) {
    if (mode > 0) ((InklingMetal4Engine*)h)->quantizeMoEVQ(mode);
}
void inkling_set_chain(void* h, float chain_thresh) {
    ((InklingMetal4Engine*)h)->cfg_chain_thresh = chain_thresh;
}
void inkling_set_cache(void* h, int enable) {
    ((InklingMetal4Engine*)h)->cfg_prefix_cache = (enable != 0);
}
int inkling_load_vision(void* h, const char* mmproj_path) {
    try {
        ((InklingMetal4Engine*)h)->loadVision(mmproj_path);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_load_vision failed: %s\n", e.what());
        return -1;
    }
}
int inkling_encode_image_bytes(void* h, const uint8_t* bytes, int len,
                               uint32_t* out_n_toks, uint32_t* out_mh, uint32_t* out_mw, double* out_ms) {
    try {
        auto* eng = (InklingMetal4Engine*)h;
        std::vector<uint8_t> rgb;
        uint32_t w = 0, h_px = 0;
        if (!InklingMetal4Engine::decodeImageBytesToRGB(bytes, (size_t)len, rgb, w, h_px)) {
            fprintf(stderr, "inkling_encode_image_bytes: failed to decode image (%d bytes)\n", len);
            return -2;
        }
        uint32_t mh = 0, mw = 0; double ms = 0.0;
        eng->encodeImageRGB(rgb.data(), w, h_px, eng->last_vis_embeds, mh, mw, &ms);
        if (out_n_toks) *out_n_toks = mh * mw;
        if (out_mh) *out_mh = mh;
        if (out_mw) *out_mw = mw;
        if (out_ms) *out_ms = ms;
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_encode_image_bytes failed: %s\n", e.what());
        return -1;
    }
}
void inkling_copy_last_image_embeds(void* h, float* dst) {
    auto* eng = (InklingMetal4Engine*)h;
    if (dst && !eng->last_vis_embeds.empty()) {
        std::memcpy(dst, eng->last_vis_embeds.data(), eng->last_vis_embeds.size() * sizeof(float));
    }
}
int inkling_generate_multimodal(void* h, const int32_t* prompt_tokens, const int32_t* cache_key_tokens,
                                const int32_t* img_slot_map, const float* img_embeds, int n_img_embeds,
                                int n_prompt, int max_tokens, int32_t eos_id, int32_t eot_id,
                                InklingMetal4Engine::TokenCB cb, void* ud, InklingMetal4Engine::GenStats* st) {
    try {
        ((InklingMetal4Engine*)h)->generateStream(prompt_tokens, n_prompt, max_tokens, eos_id, eot_id,
                                                  cb, ud, st, img_embeds, n_img_embeds, img_slot_map, cache_key_tokens);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_generate_multimodal failed: %s\n", e.what());
        return -1;
    }
}
int inkling_set_sampling(void* h, float temperature, uint32_t seed) {
    try {
        ((InklingMetal4Engine*)h)->setSampling(temperature, seed);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_set_sampling failed: %s\n", e.what());
        return -1;
    }
}
int inkling_score_replay(void* h, const int32_t* toks, const uint8_t* sampled, int n, uint32_t verify_b,
                         int32_t* out_argmax, float* out_gap) {
    try {
        ((InklingMetal4Engine*)h)->scoreReplay(toks, sampled, n, verify_b, out_argmax, out_gap);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_score_replay failed: %s\n", e.what());
        return -1;
    }
}
int inkling_generate(void* h, const int32_t* prompt_tokens, int n_prompt, int max_tokens,
                     int32_t eos_id, int32_t eot_id, InklingMetal4Engine::TokenCB cb, void* ud,
                     InklingMetal4Engine::GenStats* st) {
    try {
        ((InklingMetal4Engine*)h)->generateStream(prompt_tokens, n_prompt, max_tokens, eos_id, eot_id, cb, ud, st);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling_generate failed: %s\n", e.what());
        return -1;
    }
}
}
#else
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <model.gguf> [--dspark <draft.gguf>] [--n-draft K] [--top-k K] [--n-passes P] [--tokens ...] [--gen N]\n", argv[0]); return 1; }
    std::string model_path = argv[1], dspark_path = "", mmproj_path = "";
    std::string metal_path = "engine/kernels.metal", ds_metal_path = "engine/dspark_kernels.metal";
    std::vector<int32_t> prompt_tokens = {100887,150202,149878,152202,157242,152221,13};
    int n_gen = 256;
    uint32_t n_draft = 4, top_k = 8, top_k_core = 0, n_passes = 3, moe_q2 = 0, attn_q2 = 0, moe_pool = 0;
    uint32_t moe_v12_mode = 0, moe_draft_k = 4, tree_b_k = 2, moe_vq = 0, pref_chunk_arg = 640;
    float adaptive_tau = 0.0f, accept_delta = 0.0f, tree_thresh = 0.0f, moe_mass = 0.85f, chain_thresh = 0.0f;
    bool do_profile = false, do_profile_prefill = false, do_test_vision = false, dspark_q2 = false, dspark_lm_q2 = false, use_nvfp4a = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dspark" && i + 1 < argc) dspark_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--test-vision") do_test_vision = true;
        else if (a == "--n-draft" && i + 1 < argc) n_draft = std::stoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--top-k-core" && i + 1 < argc) top_k_core = std::stoi(argv[++i]);
        else if (a == "--moe-q2" && i + 1 < argc) moe_q2 = std::stoi(argv[++i]);
        else if (a == "--moe-vq" && i + 1 < argc) moe_vq = std::stoi(argv[++i]);
        else if (a == "--attn-q2" && i + 1 < argc) attn_q2 = std::stoi(argv[++i]);
        else if (a == "--moe-pool" && i + 1 < argc) moe_pool = std::stoi(argv[++i]);
        else if (a == "--moe-v12-mode" && i + 1 < argc) moe_v12_mode = std::stoi(argv[++i]);
        else if (a == "--moe-draft-k" && i + 1 < argc) moe_draft_k = std::stoi(argv[++i]);
        else if (a == "--moe-mass" && i + 1 < argc) moe_mass = std::stof(argv[++i]);
        else if (a == "--n-passes" && i + 1 < argc) n_passes = std::stoi(argv[++i]);
        else if (a == "--adaptive-tau" && i + 1 < argc) adaptive_tau = std::stof(argv[++i]);
        else if (a == "--accept-delta" && i + 1 < argc) accept_delta = std::stof(argv[++i]);
        else if (a == "--tree-thresh" && i + 1 < argc) tree_thresh = std::stof(argv[++i]);
        else if (a == "--tree-b-k" && i + 1 < argc) tree_b_k = std::stoi(argv[++i]);
        else if (a == "--chain-thresh" && i + 1 < argc) chain_thresh = std::stof(argv[++i]);
        else if (a == "--dspark-q2") dspark_q2 = true;
        else if (a == "--dspark-lm-q2") dspark_lm_q2 = true;
        else if (a == "--nvfp4a") use_nvfp4a = true;
        else if (a == "--pref-chunk" && i + 1 < argc) pref_chunk_arg = std::stoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) n_gen = std::stoi(argv[++i]);
        else if (a == "--profile") do_profile = true;
        else if (a == "--profile-prefill") do_profile_prefill = true;
        else if (a == "--tokens" && i + 1 < argc) {
            prompt_tokens.clear(); std::stringstream ss(argv[++i]); std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) prompt_tokens.push_back(std::stoi(item));
        }
    }
    try {
        InklingMetal4Engine eng;
        eng.init(model_path, dspark_path, metal_path, ds_metal_path, 4096);
        eng.cfg_top_k = top_k; eng.cfg_top_k_core = top_k_core; eng.cfg_n_passes = n_passes; eng.cfg_n_draft = n_draft; eng.cfg_tau = adaptive_tau; eng.cfg_accept_delta = accept_delta; eng.cfg_moe_pool = moe_pool;
        eng.cfg_moe_v12_mode = moe_v12_mode; eng.cfg_moe_draft_k = moe_draft_k; eng.cfg_moe_mass_thresh = moe_mass;
        eng.cfg_tree_thresh = tree_thresh; eng.cfg_tree_b_k = tree_b_k; eng.cfg_chain_thresh = chain_thresh;
        eng.cfg_dspark_q2 = dspark_q2; eng.cfg_dspark_lm_q2 = dspark_lm_q2; eng.cfg_pref_chunk = pref_chunk_arg;
        if (moe_q2 > 0) eng.quantizeMoEQ2(moe_q2);
        if (moe_vq > 0) eng.quantizeMoEVQ(moe_vq);
        if (attn_q2 > 0) eng.quantizeAttnQ2(attn_q2);
        if (use_nvfp4a) eng.repackMoENVFP4A();
        if (!mmproj_path.empty()) eng.loadVision(mmproj_path);
        if (do_test_vision) {
            eng.testVisionOracle();
            return 0;
        }
        if (do_profile) {
            eng.reset(); eng.profileBreakdown(1, n_draft);
            eng.reset(); eng.profileBreakdown(n_draft + 1, n_draft);
            return 0;
        }
        if (do_profile_prefill) {
            eng.profilePrefill(256, 512);
            eng.profilePrefill(512, 512);
            eng.profilePrefill(640, 512);
            eng.profilePrefill(512, 2048);
            return 0;
        }

        // Warmup
        eng.reset();
        int32_t dm = 100, dout = 0;
        eng.forwardBatch(&dm, 1, &dout, true, false);
        if (eng.has_dspark) {
            int32_t dr[8];
            eng.dsparkInjectAndDraft(1, 0, dout, 1, n_draft, dr);
            int32_t vin[8] = {dout}; for (uint32_t k = 0; k < n_draft; ++k) vin[k + 1] = dr[k];
            int32_t vout[8];
            eng.forwardBatch(vin, n_draft + 1, vout, true, true);
        }

        // Timed run
        eng.reset();
        auto tp0 = std::chrono::high_resolution_clock::now();
        int32_t next_tok = 0;
        const size_t pref_chunk = eng.effectivePrefChunk();
        int32_t outs[InklingMetal4Engine::PREF_MAX_B];
        for (size_t i = 0; i < prompt_tokens.size(); ) {
            size_t rem = prompt_tokens.size() - i;
            size_t n_ch = (rem + pref_chunk - 1) / pref_chunk;
            uint32_t chunk = (uint32_t)((rem + n_ch - 1) / n_ch);
            bool last = (i + chunk == prompt_tokens.size());
            eng.forwardBatch(prompt_tokens.data() + i, chunk, outs, last, false, nullptr, nullptr, 0, eng.has_dspark);
            if (last) {
                next_tok = outs[chunk - 1];
            }
            i += chunk;
        }
        auto tp1 = std::chrono::high_resolution_clock::now();

        std::vector<int32_t> generated = {next_tok};
        uint64_t total_drafted = 0, total_accepted = 0, steps = 0, chain_steps = 0;
        uint64_t tree_steps = 0, branch_b_wins = 0, branch_b_toks = 0;
        uint64_t pos_hits[16] = {};
        double draft_ms_tot = 0.0, verify_ms_tot = 0.0, gpu_ms_tot = 0.0;

        auto tg0 = std::chrono::high_resolution_clock::now();
        if (!eng.has_dspark) {
            while ((int)generated.size() < n_gen) {
                int32_t tok = generated.back(), nxt = 0;
                eng.forwardBatch(&tok, 1, &nxt, true, false);
                gpu_ms_tot += eng.last_gpu_ms;
                generated.push_back(nxt);
                steps++;
            }
        } else {
            int32_t drafts[16], drafts_b[8];
            float margins[16], margins_b[8];
            uint32_t max_k = n_draft;
            uint32_t draft_b_k = (tree_thresh > 0.0f && tree_b_k > 0) ? std::min<uint32_t>(tree_b_k, max_k) : 0u;
            auto pick_k = [&]() -> uint32_t {
                if (adaptive_tau <= 0.0f) return n_draft;
                float pcum = 1.0f;
                uint32_t ku = 0;
                for (uint32_t s = 0; s < max_k; ++s) {
                    float p = 1.0f / (1.0f + std::exp(-margins[s]));
                    pcum *= p;
                    if (s == 0 || pcum >= adaptive_tau) ku = s + 1;
                    else break;
                }
                return std::max<uint32_t>(1, ku);
            };
            auto maybe_chain = [&](uint32_t& k_avail) {
                if (chain_thresh <= 0.0f || adaptive_tau >= 0.0f || max_k < 7u) return;
                float prod_p7 = 1.0f;
                for (uint32_t j = 0; j < 7u; ++j) {
                    prod_p7 *= 1.0f / (1.0f + std::exp(-(margins[j] - 1.80f) * 0.65f));
                }
                if (prod_p7 >= chain_thresh) {
                    eng.dsparkInjectAndDraft(0, 0, drafts[6], eng.cur_pos + 7u, 7u, drafts + 7, margins + 7,
                                             -1, 0, nullptr, nullptr, -1, 0, eng.cur_pos);
                    k_avail = 14u;
                    chain_steps++;
                }
            };
            // First draft uses already-injected prompt features
            uint32_t k_avail = max_k;
            auto td0 = std::chrono::high_resolution_clock::now();
            eng.dsparkInjectAndDraft(0, 0, generated.back(), eng.cur_pos, max_k, drafts, margins, -1,
                                     draft_b_k, drafts_b, margins_b);
            maybe_chain(k_avail);
            draft_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();

            while ((int)generated.size() < n_gen) {
                uint32_t pos_anchor = eng.cur_pos;
                uint32_t k_a = 0, k_b = 0, branch_b_start = 0;
                bool use_tree = false;
                if (adaptive_tau < 0.0f) {
                    eng.pickOptimalDraftPlan(k_avail, draft_b_k, margins, drafts, drafts_b, k_a, k_b, use_tree);
                    if (use_tree) { branch_b_start = 1 + k_a; tree_steps++; }
                } else {
                    uint32_t k_use = pick_k();
                    use_tree = (tree_thresh > 0.0f) && (draft_b_k > 0) &&
                               (margins[0] < tree_thresh) && (drafts_b[0] != drafts[0]);
                    k_a = k_use;
                    if (use_tree) {
                        k_b = draft_b_k;
                        if (k_a > k_b) k_a -= k_b;
                        else if (1 + k_a + k_b > InklingMetal4Engine::MAX_B) k_a = InklingMetal4Engine::MAX_B - 1 - k_b;
                        branch_b_start = 1 + k_a;
                        tree_steps++;
                    }
                }
                uint32_t B_run = 1 + k_a + k_b;
                int32_t vin[16];
                vin[0] = generated.back();
                for (uint32_t k = 0; k < k_a; ++k) vin[k + 1] = drafts[k];
                for (uint32_t j = 0; j < k_b; ++j) vin[branch_b_start + j] = drafts_b[j];
                int32_t vout[16]; float mvals[16], dvals[16];
                bool use_rel = (accept_delta > 0.0f);

                auto tv0 = std::chrono::high_resolution_clock::now();
                eng.forwardBatch(vin, B_run, vout, true, true, use_rel ? mvals : nullptr, use_rel ? dvals : nullptr, branch_b_start);
                verify_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tv0).count();

                uint32_t n_match = 0;
                auto scap = [](float x) { return 30.0f * std::tanh(x / 30.0f); };
                while (n_match < k_a) {
                    bool ok = (vout[n_match] == drafts[n_match]) ||
                              (use_rel && scap(dvals[n_match]) >= scap(mvals[n_match]) - accept_delta);
                    if (!ok) break;
                    pos_hits[n_match]++;
                    generated.push_back(drafts[n_match]);
                    n_match++;
                    if ((int)generated.size() >= n_gen) break;
                }

                uint32_t n_commit = 0;
                int rb_idx = -1, compact_src_b = -1;
                uint32_t compact_count = 0;

                if (n_match == 0 && use_tree && vout[0] == drafts_b[0]) {
                    branch_b_wins++;
                    uint32_t m_b = 1;
                    pos_hits[0]++;
                    generated.push_back(drafts_b[0]);
                    while ((int)generated.size() < n_gen && m_b < k_b) {
                        uint32_t slot = branch_b_start + m_b - 1;
                        bool ok = (vout[slot] == drafts_b[m_b]) ||
                                  (use_rel && scap(dvals[slot]) >= scap(mvals[slot]) - accept_delta);
                        if (!ok) break;
                        pos_hits[m_b]++;
                        generated.push_back(drafts_b[m_b]);
                        m_b++;
                    }
                    if ((int)generated.size() < n_gen) {
                        generated.push_back(vout[branch_b_start + m_b - 1]);
                    }
                    n_match = m_b;
                    branch_b_toks += m_b;
                    n_commit = 1 + m_b;
                    rb_idx = (int)(branch_b_start + m_b - 1);
                    compact_src_b = (int)branch_b_start;
                    compact_count = m_b;
                } else {
                    if ((int)generated.size() < n_gen) {
                        generated.push_back(vout[n_match]);
                    }
                    n_commit = n_match + 1;
                    rb_idx = (n_commit < B_run) ? (int)(n_commit - 1) : -1;
                }
                total_drafted += k_a + k_b;
                total_accepted += n_match;
                steps++;
                eng.cur_pos = pos_anchor + n_commit;

                if ((int)generated.size() < n_gen) {
                    k_avail = max_k;
                    auto td1 = std::chrono::high_resolution_clock::now();
                    eng.dsparkInjectAndDraft(n_commit, pos_anchor, generated.back(), eng.cur_pos, max_k, drafts, margins, rb_idx,
                                             draft_b_k, drafts_b, margins_b, compact_src_b, compact_count);
                    maybe_chain(k_avail);
                    draft_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td1).count();
                }
            }
        }
        auto tg1 = std::chrono::high_resolution_clock::now();

        double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        double gen_toks = (double)(generated.size() - 1);
        uint64_t fnv = 14695981039346656037ULL;
        for (int32_t t : generated) { fnv ^= (uint64_t)(uint32_t)t; fnv *= 1099511628211ULL; }
        printf("Prefill %zu tokens: %.2f ms (%.1f tok/s)\n", prompt_tokens.size(), pp_ms, prompt_tokens.size() / (pp_ms / 1000.0));
        printf("Decode  %d tokens: %.2f ms (%.2f ms/tok, %.2f tok/s) | avg_gpu=%.2f ms/step | hash=%016llx\n",
               (int)gen_toks, tg_ms, tg_ms / gen_toks, gen_toks / (tg_ms / 1000.0), gpu_ms_tot / std::max<uint64_t>(1, steps), fnv);
        if (eng.has_dspark) {
            printf("  DSpark stats: steps=%llu, accepted=%llu/%llu (%.1f%%), mean_len=%.2f | avg_draft=%.2f ms, avg_verify=%.2f ms\n",
                   steps, total_accepted, total_drafted, 100.0 * total_accepted / std::max<uint64_t>(1, total_drafted),
                   (double)(total_accepted + steps) / std::max<uint64_t>(1, steps),
                   draft_ms_tot / std::max<uint64_t>(1, steps), verify_ms_tot / std::max<uint64_t>(1, steps));
            if (tree_thresh > 0.0f) {
                printf("  Tree stats:   tree_steps=%llu/%llu (%.1f%%), branch_b_wins=%llu (%.1f%% of tree), branch_b_toks=%llu\n",
                       tree_steps, steps, 100.0 * tree_steps / std::max<uint64_t>(1, steps),
                       branch_b_wins, 100.0 * branch_b_wins / std::max<uint64_t>(1, tree_steps), branch_b_toks);
            }
            if (chain_thresh > 0.0f) {
                printf("  Chain stats:  chain_steps=%llu/%llu (%.1f%%)\n",
                       chain_steps, steps, 100.0 * chain_steps / std::max<uint64_t>(1, steps));
            }
            printf("  Per-pos acc:");
            uint32_t np_show = (chain_steps > 0) ? 14u : n_draft;
            for (uint32_t k = 0; k < np_show; ++k) printf(" p%u=%.1f%%", k, 100.0 * pos_hits[k] / std::max<uint64_t>(1, steps));
            printf("\n");
        }
        printf("Generated token IDs:");
        for (size_t i = 0; i < std::min<size_t>(generated.size(), 24); ++i) printf(" %d", generated[i]);
        printf("\n");
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what()); return 1;
    }
    return 0;
}
#endif
