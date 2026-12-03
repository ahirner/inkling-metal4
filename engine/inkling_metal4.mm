#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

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
struct ConvParams { uint32_t C, B, has_dyn, n_heads; float out_scale; };
struct QKVRParams { uint32_t B, pos0, is_swa, kv_capacity; float qk_clip, rel_clip, eps, log_floor, log_alpha; };
struct AttnParams { uint32_t pos0, is_swa, swa_window, kv_capacity, rel_extent; float kq_scale; };
struct SplitAttnParams { uint32_t pos0, is_swa, swa_window, kv_capacity, rel_extent, n_splits; float kq_scale; };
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
};

struct DSparkQKVParams {
    uint64_t q_blk, k_blk, v_blk;
    uint32_t Mq, Mk, Mv, K;
};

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

struct TensorRef { uint64_t offset = 0; uint64_t n_elem = 0; uint64_t q4a_blk = 0; uint32_t type = 0; bool valid = false; bool has_q4a = false; };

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

class InklingMetal4Engine {
public:
    static constexpr uint32_t D = 2304, H = 24, HKV = 8, HD = 128, D_REL = 16;
    static constexpr uint32_t REL_EXT = 1024, SWA_WIN = 1024;
    static constexpr uint32_t N_PHYS = 24, CORE_START = 6, CORE_END = 18, N_PASSES = 3, N_SLOTS = 48;
    static constexpr uint32_t FF_EXP = 1152, V_UNPAD = 200058, MAX_B = 8;
    static constexpr uint32_t DS_LAYERS = 3, DS_FF = 9216;

    GGUFFile gguf, ds_gguf;
    bool has_dspark = false;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> weightsBuf = nil, dsWeightsBuf = nil;
    id<MTLBuffer> q4aQsBuf = nil, q4aDBuf = nil;
    id<MTLBuffer> dsQ4aQsBuf = nil, dsQ4aDBuf = nil;
    id<MTLBuffer> ds_W_out_q4a_qs = nil, ds_W_out_q4a_d = nil;

    // Target pipelines
    id<MTLComputePipelineState> p_embed_bf16, p_embed_q8;
    id<MTLComputePipelineState> p_mix, p_rms_multi;
    id<MTLComputePipelineState> p_repack_q4a, p_q8_to_q4a, p_bf16_to_q4a;
    id<MTLComputePipelineState> p_loop_prep, p_loop_dn_bf16, p_loop_dn_q8, p_loop_dn_q4, p_loop_dn_q4a;
    id<MTLComputePipelineState> p_loop_ap_bf16, p_loop_ap_q8, p_loop_ap_q4, p_loop_ap_norm_q4a;
    id<MTLComputePipelineState> p_qkv_b1_bf16, p_qkv_b1_q8, p_qkv_b1_q4, p_qkv_b1_q4a;
    id<MTLComputePipelineState> p_qkv_fc_bf16[9], p_qkv_fc_q8[9], p_qkv_fc_q4[9], p_qkv_fc_q4a[9];
    id<MTLComputePipelineState> p_gemv_fc_bf16[9], p_gemv_fc_q8[9], p_gemv_fc_q4[9], p_gemv_q4a_fc[9];
    id<MTLComputePipelineState> p_gemv_bf16_b1, p_gemv_q8_b1, p_gemv_q4_b1, p_gemv_q4a_b1;
    id<MTLComputePipelineState> p_conv, p_conv_spec, p_qkvr, p_mega_qkvr, p_attn, p_attn_split, p_attn_red;
    id<MTLComputePipelineState> p_router1, p_router_topk;
    id<MTLComputePipelineState> p_moe_gu_nvfp4, p_moe_dn_nvfp4, p_moe_dn_par_nvfp4, p_moe_gu_bf16, p_moe_dn_bf16;
    id<MTLComputePipelineState> p_moe_uniq, p_moe_gu_dedup_nvfp4, p_moe_dn_dedup_nvfp4, p_moe_red8;
    id<MTLComputePipelineState> p_lm_q4, p_lm_q4a_b1, p_lm_q8, p_lm_bf16, p_argmax2, p_copy;
    id<MTLComputePipelineState> p_lm_fc_q4[9], p_lm_q4a_fc[9], p_lm_fc_q8[9], p_lm_fc_bf16[9];

    // DSpark pipelines
    id<MTLComputePipelineState> p_ds_mix, p_ds_rope, p_ds_attn, p_swiglu, p_add_ip, p_ds_mask;
    id<MTLComputePipelineState> p_ds_qkv_q4a_fc, p_ds_ffn_gu_q4a_fc;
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

    uint32_t full_ctx = 4096, swa_cap = 1024;
    id<MTLBuffer> k_cache[N_SLOTS], v_cache[N_SLOTS];
    id<MTLBuffer> conv_k[N_SLOTS], conv_v[N_SLOTS], conv_attn[N_SLOTS], conv_mlp[N_SLOTS];
    id<MTLBuffer> conv_k_his[N_SLOTS], conv_v_his[N_SLOTS], conv_attn_his[N_SLOTS], conv_mlp_his[N_SLOTS];

    // Target scratch
    id<MTLBuffer> b_tokens, b_cur, b_inpSA, b_prelude, b_bank, b_bank_out;
    id<MTLBuffer> b_blocks, b_mix_out, b_ctrl_out, b_msgs;
    id<MTLBuffer> b_q, b_k, b_v, b_k_c, b_v_c, b_r, b_sink, b_gate, b_dyn_k, b_dyn_v, b_attn_o, b_wo;
    id<MTLBuffer> b_ap_m, b_ap_l, b_ap_o;
    id<MTLBuffer> b_ffn_inp, b_ffn_x, b_router_p, b_router_s, b_top_ids, b_top_w, b_moe_h, b_moe_y, b_moe_ypart, b_ulist;
    id<MTLBuffer> b_loop_packed, b_loop_gate;
    id<MTLBuffer> b_pval, b_pid, b_tok_out, b_dummy;

    // DSpark buffers
    id<MTLBuffer> b_tfeats;          // [4, MAX_B, D] target hidden states at visits [5,23,41,48]
    id<MTLBuffer> ds_k_cache[DS_LAYERS], ds_v_cache[DS_LAYERS];
    id<MTLBuffer> ds_b_ctx, ds_b_kctx, ds_b_vctx, ds_b_frnn_batch, ds_b_frnn;
    id<MTLBuffer> ds_b_x, ds_b_xn, ds_b_q, ds_b_k, ds_b_v, ds_b_ao, ds_b_wo, ds_b_g, ds_b_u, ds_b_h, ds_b_dn;
    id<MTLBuffer> ds_M_q4;           // [V_UNPAD, 8] block_q4_0 = 28.8 MB (SLC resident!)
    id<MTLBuffer> ds_W_out_q4;       // [V_UNPAD, D/32] block_q4_0 = 259 MB (fast DSpark-only LM head!)
    id<MTLBuffer> ds_b_fold;         // [V_UNPAD] float
    id<MTLBuffer> ds_base_logits;    // [7, V_UNPAD] half
    id<MTLBuffer> ds_rnn_state, ds_rnn_joint_in, ds_rnn_latent, ds_draft_toks, ds_margins;
    id<MTLBuffer> ds_pval, ds_pid;

    uint32_t cur_pos = 0;
    uint32_t cfg_top_k = 8, cfg_n_passes = 3, cfg_n_draft = 4;
    float    cfg_tau = 0.0f;
    bool     cfg_ngram = false;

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
        if (!pso) throw std::runtime_error(std::string("PSO error: ") + err.localizedDescription.UTF8String);
        return pso;
    }

    id<MTLComputePipelineState> makePSOFC(id<MTLLibrary> lib, NSString* name, uint32_t fc_b) {
        NSError* err = nil;
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&fc_b type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
        if (!fn) throw std::runtime_error(std::string("Missing FC kernel: ") + name.UTF8String + ": " + (err ? err.localizedDescription.UTF8String : ""));
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) throw std::runtime_error(std::string("PSO FC error: ") + err.localizedDescription.UTF8String);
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
        queue = [dev newCommandQueue];
        size_t aligned_len = (gguf.file_size + 16383ULL) & ~16383ULL;
        weightsBuf = [dev newBufferWithBytesNoCopy:gguf.base length:aligned_len options:MTLResourceStorageModeShared deallocator:nil];

        // Concatenate kernels.metal + dspark_kernels.metal + v8_kernels.metal
        std::string v8_path = "engine/v8_kernels.metal";
        auto slash = metal_path.find_last_of('/');
        if (slash != std::string::npos) v8_path = metal_path.substr(0, slash + 1) + "v8_kernels.metal";
        std::ifstream mf(metal_path), dmf(ds_metal_path), v8f(v8_path);
        if (!mf || !dmf || !v8f) throw std::runtime_error("Cannot read Metal shader files (incl. v8_kernels.metal)");
        std::stringstream ss; ss << mf.rdbuf() << "\n" << dmf.rdbuf() << "\n" << v8f.rdbuf();
        NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) throw std::runtime_error(std::string("Metal compile error:\n") + err.localizedDescription.UTF8String);

        p_embed_bf16   = makePSO(lib, @"k_embed_norm_bf16");
        p_embed_q8     = makePSO(lib, @"k_embed_norm_q8_0");
        p_mix          = makePSO(lib, @"k_fused_attn_res_mix");
        p_rms_multi    = makePSO(lib, @"k_rms_norm_multi");
        p_repack_q4a   = makePSO(lib, @"k_repack_q4_to_q4a");
        p_q8_to_q4a    = makePSO(lib, @"k_quantize_q8_to_q4a");
        p_bf16_to_q4a  = makePSO(lib, @"k_quantize_bf16_to_q4a");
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
        for (uint32_t b = 2; b <= 8; ++b) {
            p_gemv_fc_q8[b]   = makePSOFC(lib, @"k_gemv_q8_0_fc", b);
            p_gemv_fc_q4[b]   = makePSOFC(lib, @"k_gemv_q4_0_fc", b);
            p_gemv_q4a_fc[b]  = makePSOFC(lib, @"k_gemm_q4a_mma", b);
            p_gemv_fc_bf16[b] = makePSOFC(lib, @"k_gemv_bf16_fc", b);
            p_qkv_fc_q8[b]    = makePSOFC(lib, @"k_fused_qkv_batch_q8", b);
            p_qkv_fc_q4[b]    = makePSOFC(lib, @"k_fused_qkv_batch_q4", b);
            p_qkv_fc_q4a[b]   = makePSOFC(lib, @"k_fused_qkv_q4a_mma", b);
            p_qkv_fc_bf16[b]  = makePSOFC(lib, @"k_fused_qkv_batch_bf16", b);
            p_lm_fc_q8[b]     = makePSOFC(lib, @"k_lm_head_batch_q8_fc", b);
            p_lm_fc_q4[b]     = makePSOFC(lib, @"k_lm_head_batch_q4_fc", b);
            p_lm_q4a_fc[b]    = makePSOFC(lib, @"k_lm_head_q4a_mma", b);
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
        p_moe_gu_nvfp4 = makePSO(lib, @"k_fused_moe_gate_up_situ_nvfp4");
        p_moe_dn_nvfp4 = makePSO(lib, @"k_fused_moe_down_reduce_nvfp4");
        p_moe_dn_par_nvfp4 = makePSO(lib, @"k_moe_dn_par_nvfp4");
        p_moe_gu_bf16  = makePSO(lib, @"k_fused_moe_gate_up_situ_bf16");
        p_moe_dn_bf16  = makePSO(lib, @"k_fused_moe_down_reduce_bf16");
        p_moe_uniq     = makePSO(lib, @"k_moe_build_unique");
        p_moe_gu_dedup_nvfp4 = makePSO(lib, @"k_moe_gu_situ_dedup_nvfp4");
        p_moe_dn_dedup_nvfp4 = makePSO(lib, @"k_moe_dn_dedup_nvfp4");
        p_moe_red8     = makePSO(lib, @"k_moe_reduce8");
        p_lm_q4        = makePSO(lib, @"k_lm_head_argmax_stage1_q4_0");
        p_lm_q4a_b1    = makePSO(lib, @"k_lm_head_q4a_b1");
        p_lm_q8        = makePSO(lib, @"k_lm_head_argmax_stage1_q8_0");
        p_lm_bf16      = makePSO(lib, @"k_lm_head_argmax_stage1_bf16");
        p_argmax2      = makePSO(lib, @"k_argmax_stage2");
        p_copy         = makePSO(lib, @"k_copy_f32");

        p_ds_mix       = makePSO(lib, @"k_dspark_mix_features");
        p_ds_rope      = makePSO(lib, @"k_dspark_qk_norm_rope");
        p_ds_attn      = makePSO(lib, @"k_dspark_attn");
        p_swiglu       = makePSO(lib, @"k_swiglu_mul");
        p_add_ip       = makePSO(lib, @"k_add_inplace");
        p_ds_mask      = makePSO(lib, @"k_dspark_build_mask");
        p_ds_qkv_q4a_fc = makePSO(lib, @"k_dspark_qkv_q4a_mma");
        p_ds_ffn_gu_q4a_fc = makePSO(lib, @"k_dspark_ffn_gu_q4a_mma");
        p_fold_q8      = makePSO(lib, @"k_precompute_markov_fold_q8");
        p_fold_q4      = makePSO(lib, @"k_precompute_markov_fold_q4");
        p_fold_bf16    = makePSO(lib, @"k_precompute_markov_fold_bf16");
        p_q8_to_q4     = makePSO(lib, @"k_quantize_q8_to_q4");
        p_bf16_to_q4   = makePSO(lib, @"k_quantize_bf16_to_q4");
        for (uint32_t k = 1; k <= 7; ++k) {
            p_ds_base_fc_q8[k]   = makePSOFC(lib, @"k_dspark_base_logits_q8_fc", k);
            p_ds_base_fc_q4[k]   = makePSOFC(lib, @"k_dspark_base_logits_q4_fc", k);
            p_ds_base_q4a_fc[k]  = makePSOFC(lib, @"k_dspark_base_q4a_mma", k);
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

        const float* l_res = (const float*)gguf.tensor_ptr("loop_res_query.weight");
        const float* l_kv  = (const float*)gguf.tensor_ptr("loop_kv_res_query.weight");
        const char* names[4] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
        for (uint32_t i = 0; i < CORE_END - CORE_START; ++i) {
            uint32_t ip = CORE_START + i;
            std::string p = "blk." + std::to_string(ip) + ".";
            loops[i].msg_query = allocBuf(4 * D * sizeof(float));
            float* dst = (float*)loops[i].msg_query.contents;
            std::memcpy(dst + 0*D, l_res + (2*i+0)*D, D * sizeof(float));
            std::memcpy(dst + 1*D, l_kv  + (2*i+0)*D, D * sizeof(float));
            std::memcpy(dst + 2*D, l_kv  + (2*i+1)*D, D * sizeof(float));
            std::memcpy(dst + 3*D, l_res + (2*i+1)*D, D * sizeof(float));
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
            conv_k[s] = allocBuf(HKV * HD * 3 * sizeof(float));
            conv_v[s] = allocBuf(HKV * HD * 3 * sizeof(float));
            conv_attn[s] = allocBuf(D * 3 * sizeof(float));
            conv_mlp[s]  = allocBuf(D * 3 * sizeof(float));
            conv_k_his[s] = allocBuf(MAX_B * HKV * HD * 3 * sizeof(float));
            conv_v_his[s] = allocBuf(MAX_B * HKV * HD * 3 * sizeof(float));
            conv_attn_his[s] = allocBuf(MAX_B * D * 3 * sizeof(float));
            conv_mlp_his[s]  = allocBuf(MAX_B * D * 3 * sizeof(float));
        }

        b_tokens = allocBuf(MAX_B * sizeof(int32_t));
        b_cur = allocBuf(MAX_B * D * sizeof(float));
        b_inpSA = allocBuf(MAX_B * D * sizeof(float));
        b_prelude = allocBuf(MAX_B * D * sizeof(float));
        b_bank = allocBuf(MAX_B * D * sizeof(float));
        b_bank_out = allocBuf(MAX_B * D * sizeof(float));
        b_blocks = allocBuf(5 * MAX_B * D * sizeof(float));
        b_mix_out = allocBuf(4 * MAX_B * D * sizeof(float));
        b_ctrl_out = allocBuf(4 * MAX_B * D * sizeof(float));
        b_msgs = allocBuf(4 * MAX_B * D * sizeof(float));
        b_q = allocBuf(MAX_B * H * HD * sizeof(float));
        b_k = allocBuf(MAX_B * HKV * HD * sizeof(float));
        b_v = allocBuf(MAX_B * HKV * HD * sizeof(float));
        b_k_c = allocBuf(MAX_B * HKV * HD * sizeof(float));
        b_v_c = allocBuf(MAX_B * HKV * HD * sizeof(float));
        b_r = allocBuf(MAX_B * H * D_REL * sizeof(float));
        b_sink = allocBuf(MAX_B * H * sizeof(float));
        b_gate = allocBuf(MAX_B * H * HD * sizeof(float));
        b_dyn_k = allocBuf(MAX_B * HKV * 4 * sizeof(float));
        b_dyn_v = allocBuf(MAX_B * HKV * 4 * sizeof(float));
        b_attn_o = allocBuf(MAX_B * H * HD * sizeof(float));
        b_ap_m = allocBuf(MAX_B * H * 8 * sizeof(float));
        b_ap_l = allocBuf(MAX_B * H * 8 * sizeof(float));
        b_ap_o = allocBuf(MAX_B * H * 8 * HD * sizeof(float));
        b_wo = allocBuf(MAX_B * D * sizeof(float));
        b_ffn_inp = allocBuf(MAX_B * D * sizeof(float));
        b_ffn_x = allocBuf(MAX_B * D * sizeof(float));
        b_router_p = allocBuf(MAX_B * 128 * sizeof(float));
        b_router_s = allocBuf(MAX_B * 128 * sizeof(float));
        b_top_ids = allocBuf(MAX_B * 8 * sizeof(int32_t));
        b_top_w = allocBuf(MAX_B * 8 * sizeof(float));
        b_moe_h = allocBuf(MAX_B * 8 * FF_EXP * sizeof(float));
        b_moe_y = allocBuf(MAX_B * D * sizeof(float));
        b_moe_ypart = allocBuf(MAX_B * 8 * D * sizeof(float));
        b_ulist = allocBuf(sizeof(UniqueExpList));
        b_loop_packed = allocBuf(3 * MAX_B * 2 * D * sizeof(float));
        b_loop_gate   = allocBuf(3 * MAX_B * 64 * sizeof(float));
        uint32_t n_tgs = (V_UNPAD + 511) / 512;
        b_pval = allocBuf(MAX_B * n_tgs * sizeof(float));
        b_pid  = allocBuf(MAX_B * n_tgs * sizeof(int32_t));
        b_tok_out = allocBuf(MAX_B * sizeof(int32_t));
        b_dummy = allocBuf(256);
        b_tfeats = allocBuf(4 * MAX_B * D * sizeof(float));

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
        printf("InklingMetal4 v8 ready in %.1f ms (target=%.2f GB, Q4A=%s, dspark=%s)\n",
               ms, gguf.file_size / 1e9, q4aQsBuf ? "ON" : "OFF", has_dspark ? "ON (28.8MB SLC folded Markov)" : "OFF");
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
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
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

        ds_b_ctx        = allocBuf(MAX_B * D * sizeof(float));
        ds_b_kctx       = allocBuf(MAX_B * HKV * HD * sizeof(float));
        ds_b_vctx       = allocBuf(MAX_B * HKV * HD * sizeof(float));
        ds_b_frnn_batch = allocBuf(MAX_B * D * sizeof(float));
        ds_b_frnn       = allocBuf(D * sizeof(float));
        ds_b_x          = allocBuf(MAX_B * D * sizeof(float));
        ds_b_xn         = allocBuf(MAX_B * D * sizeof(float));
        ds_b_q          = allocBuf(MAX_B * H * HD * sizeof(float));
        ds_b_k          = allocBuf(MAX_B * HKV * HD * sizeof(float));
        ds_b_v          = allocBuf(MAX_B * HKV * HD * sizeof(float));
        ds_b_ao         = allocBuf(MAX_B * H * HD * sizeof(float));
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
        ds_rnn_joint_in = allocBuf(5120 * sizeof(float));
        ds_rnn_latent   = allocBuf(256 * sizeof(float));
        ds_draft_toks   = allocBuf(8 * sizeof(int32_t));
        ds_margins      = allocBuf(8 * sizeof(float));
        uint32_t n_tgs  = (V_UNPAD + 511) / 512;
        ds_pval         = allocBuf(2 * n_tgs * sizeof(float));
        ds_pid          = allocBuf(n_tgs * sizeof(int32_t));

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
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
        double fms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tf0).count();
        printf("  Precomputed 28.8 MB SLC folded Markov + Q4 draft LM head on GPU in %.1f ms\n", fms);
    }

    void reset() {
        cur_pos = 0;
        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            std::memset(conv_k[s].contents, 0, conv_k[s].length);
            std::memset(conv_v[s].contents, 0, conv_v[s].length);
            std::memset(conv_attn[s].contents, 0, conv_attn[s].length);
            std::memset(conv_mlp[s].contents, 0, conv_mlp[s].length);
        }
    }

    void encodeGemvBuf(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wbuf, const TensorRef& W,
                       id<MTLBuffer> X, uint64_t x_off, id<MTLBuffer> Y, uint64_t y_off,
                       uint32_t M, uint32_t K, uint32_t B) {
        GemvParams p{M, K, B};
        if (W.has_q4a) {
            id<MTLBuffer> qsBuf = (wbuf == dsWeightsBuf) ? dsQ4aQsBuf : q4aQsBuf;
            id<MTLBuffer> dBuf  = (wbuf == dsWeightsBuf) ? dsQ4aDBuf  : q4aDBuf;
            [enc setComputePipelineState:(B == 1 ? p_gemv_q4a_b1 : p_gemv_q4a_fc[B])];
            [enc setBuffer:qsBuf offset:W.q4a_blk * 16 atIndex:0];
            [enc setBuffer:dBuf  offset:W.q4a_blk * 2  atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((B == 1 ? (M + 7) / 8 : (M + 15) / 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
        QKVFusedParams fp{};
        bool use_q4a = L.wq.has_q4a && L.wgate.has_q4a && L.wrel.has_q4a && L.wsink.has_q4a &&
                       L.wk.has_q4a && L.wv.has_q4a && (L.is_swa || (L.k_conv_proj.has_q4a && L.v_conv_proj.has_q4a));
        fp.w_off[0] = use_q4a ? L.wq.q4a_blk    : L.wq.offset;    fp.m_end[0] = 3072; fp.x_idx[0] = 0;
        fp.w_off[1] = use_q4a ? L.wgate.q4a_blk : L.wgate.offset; fp.m_end[1] = 6144; fp.x_idx[1] = 0;
        fp.w_off[2] = use_q4a ? L.wrel.q4a_blk  : L.wrel.offset;  fp.m_end[2] = 6528; fp.x_idx[2] = 0;
        fp.w_off[3] = use_q4a ? L.wsink.q4a_blk : L.wsink.offset; fp.m_end[3] = 6552; fp.x_idx[3] = 0;
        fp.w_off[4] = use_q4a ? L.wk.q4a_blk    : L.wk.offset;    fp.m_end[4] = 7576; fp.x_idx[4] = same_qkv ? 0 : 1;
        fp.w_off[5] = use_q4a ? L.wv.q4a_blk    : L.wv.offset;    fp.m_end[5] = 8600; fp.x_idx[5] = same_qkv ? 0 : 2;
        fp.n_mats = 6; uint32_t tot = 8600;
        if (!L.is_swa) {
            fp.w_off[6] = use_q4a ? L.k_conv_proj.q4a_blk : L.k_conv_proj.offset; fp.m_end[6] = 8632; fp.x_idx[6] = 1;
            fp.w_off[7] = use_q4a ? L.v_conv_proj.q4a_blk : L.v_conv_proj.offset; fp.m_end[7] = 8664; fp.x_idx[7] = 2;
            fp.n_mats = 8; tot = 8664;
        }
        fp.K = D; fp.B = B;
        if (use_q4a) {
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

    void encodeLoopCtrlMulti(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> cur_buf, id<MTLBuffer> msg_buf, uint64_t msg_off,
                             const LoopLayer& lp, int c_start, uint32_t n_c, bool same_c,
                             id<MTLBuffer> norm_buf, uint64_t norm_off, uint32_t sep_w,
                             id<MTLBuffer> out_buf, uint32_t B) {
        uint32_t d_val = D, b_val = B, sc_val = same_c ? 1u : 0u;
        [enc setComputePipelineState:p_loop_prep];
        [enc setBuffer:cur_buf offset:0 atIndex:0];
        [enc setBuffer:msg_buf offset:msg_off atIndex:1];
        [enc setBuffer:b_loop_packed offset:0 atIndex:2];
        [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4]; [enc setBytes:&sc_val length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_c, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (lp.down[c_start].has_q4a) {
            MultiLoopQ4AOffs o{};
            for (uint32_t i = 0; i < n_c; ++i) {
                o.down_blk[i] = lp.down[c_start + i].q4a_blk;
                o.gain_blk[i] = lp.gain[c_start + i].q4a_blk;
                o.forg_blk[i] = lp.forget[c_start + i].q4a_blk;
            }
            o.D = D; o.B = B; o.same_c = sc_val; o.sep_w = sep_w; o.eps = 1e-6f;
            [enc setComputePipelineState:p_loop_dn_q4a];
            [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
            [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
            [enc setBuffer:b_loop_packed offset:0 atIndex:2];
            [enc setBuffer:b_loop_gate offset:0 atIndex:3];
            [enc setBytes:&o length:sizeof(o) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, B, n_c) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_loop_ap_norm_q4a];
            [enc setBuffer:q4aQsBuf offset:0 atIndex:0];
            [enc setBuffer:q4aDBuf  offset:0 atIndex:1];
            [enc setBuffer:cur_buf offset:0 atIndex:2];
            [enc setBuffer:msg_buf offset:msg_off atIndex:3];
            [enc setBuffer:b_loop_gate offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&o length:sizeof(o) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, B, n_c) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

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
                    id<MTLBuffer> st, id<MTLBuffer> st_his, id<MTLBuffer> out, id<MTLBuffer> res_add,
                    const ConvParams& cp, uint32_t add_res, bool save_hist) {
        if (save_hist) {
            [enc setComputePipelineState:p_conv_spec];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:w_off atIndex:1];
            [enc setBuffer:dyn offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
            [enc setBuffer:st_his offset:0 atIndex:4]; [enc setBuffer:out offset:0 atIndex:5];
            [enc setBuffer:res_add offset:0 atIndex:6]; [enc setBytes:&cp length:sizeof(cp) atIndex:7];
            [enc setBytes:&add_res length:4 atIndex:8];
        } else {
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:w_off atIndex:1];
            [enc setBuffer:dyn offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4]; [enc setBuffer:res_add offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6]; [enc setBytes:&add_res length:4 atIndex:7];
        }
        [enc dispatchThreads:MTLSizeMake(cp.C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeLayer(id<MTLComputeCommandEncoder> enc, uint32_t il, uint32_t ip, uint32_t B,
                     uint32_t& n_blocks, const LoopLayer* loop, bool save_conv_hist) {
        const auto& L = layers[ip];
        const uint64_t stride_bd = uint64_t(B) * D * sizeof(float);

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
            encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, L.attn_res_query.offset,
                      nil, 0, b_mix_out, n_blocks + 1, L.is_swa ? 1 : 3, B, 0);
            encodeLoopCtrlMulti(enc, b_mix_out, b_msgs, 0, *loop, 0, 3, L.is_swa,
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
                L.is_swa ? (1.0f / std::sqrt(5.0f)) : (1.0f / 3.0f)
            };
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
            [enc setBuffer:conv_k[il] offset:0 atIndex:10];
            [enc setBuffer:conv_v[il] offset:0 atIndex:11];
            [enc setBuffer:conv_k_his[il] offset:0 atIndex:12];
            [enc setBuffer:conv_v_his[il] offset:0 atIndex:13];
            [enc setBuffer:k_cache[il] offset:0 atIndex:14];
            [enc setBuffer:v_cache[il] offset:0 atIndex:15];
            [enc setBytes:&mp length:sizeof(mp) atIndex:16];
            [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        {
            if (cur_pos >= 64) {
                uint32_t ns = (cur_pos >= 256) ? 8u : 4u;
                SplitAttnParams sp{cur_pos, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, REL_EXT, ns, 1.0f / std::sqrt(float(HD))};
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
                AttnParams ap{cur_pos, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, REL_EXT, 1.0f / std::sqrt(float(HD))};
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
            ConvParams cp{D, B, 0, 1, 1.0f / std::sqrt(5.0f)};
            encodeConv(enc, b_wo, L.attn_post_conv.offset, b_dummy, conv_attn[il], conv_attn_his[il],
                       b_ffn_inp, b_cur, cp, boundary ? 0u : 1u, save_conv_hist);
        }

        if (loop == nullptr) {
            encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset,
                      weightsBuf, L.ffn_norm.offset, b_ffn_x, n_blocks + 1, 1, B, 1);
        } else {
            encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset,
                      nil, 0, b_mix_out, n_blocks + 1, 1, B, 0);
            encodeLoopCtrlMulti(enc, b_mix_out, b_msgs, 3 * stride_bd, *loop, 3, 1, true,
                                weightsBuf, L.ffn_norm.offset, 0, b_ffn_x, B);
        }

        // Router
        {
            uint32_t d_val = D, tk_val = cfg_top_k; float ws = 8.0f;
            [enc setComputePipelineState:p_router1];
            [enc setBuffer:b_ffn_x offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.ffn_gate_inp.offset atIndex:1];
            [enc setBuffer:weightsBuf offset:L.exp_probs_b.offset atIndex:2]; [enc setBuffer:b_router_p offset:0 atIndex:3];
            [enc setBuffer:b_router_s offset:0 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_router_topk];
            [enc setBuffer:b_router_p offset:0 atIndex:0]; [enc setBuffer:b_router_s offset:0 atIndex:1];
            [enc setBuffer:b_top_ids offset:0 atIndex:2]; [enc setBuffer:b_top_w offset:0 atIndex:3];
            [enc setBytes:&ws length:4 atIndex:4]; [enc setBytes:&tk_val length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // MoE: Expert-Deduplicated Batched Verify when B >= 2 and NVFP4!
        {
            uint32_t tk_val = cfg_top_k;
            MoeParams mp{D, FF_EXP, L.ffn_gate_up_scale.valid ? 1u : 0u, tk_val, 4.0f, 25.0f};
            if (L.ffn_gate_up_exps.type == GGML_TYPE_NVFP4 && B >= 2) {
                uint32_t b_val = B, d_val = D;
                uint32_t gu_x = (FF_EXP + 3) / 4, dn_x = (D + 7) / 8;
                [enc setComputePipelineState:p_moe_uniq];
                [enc setBuffer:b_top_ids offset:0 atIndex:0];
                [enc setBuffer:b_ulist offset:0 atIndex:1];
                [enc setBytes:&b_val length:4 atIndex:2];
                [enc setBytes:&gu_x length:4 atIndex:3];
                [enc setBytes:&dn_x length:4 atIndex:4];
                [enc setBytes:&tk_val length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:p_moe_gu_dedup_nvfp4];
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist
                                       indirectBufferOffset:offsetof(UniqueExpList, gu_grid)
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                [enc setComputePipelineState:p_moe_dn_dedup_nvfp4];
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist
                                       indirectBufferOffset:offsetof(UniqueExpList, dn_grid)
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_moe_red8];
                [enc setBuffer:b_moe_ypart offset:0 atIndex:0]; [enc setBuffer:b_moe_y offset:0 atIndex:1];
                [enc setBytes:&d_val length:4 atIndex:2]; [enc setBytes:&tk_val length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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

        ConvParams cp_mlp{D, B, 0, 1, 1.0f / std::sqrt(5.0f)};
        encodeConv(enc, b_moe_y, L.ffn_post_conv.offset, b_dummy, conv_mlp[il], conv_mlp_his[il],
                   b_cur, b_ffn_inp, cp_mlp, 1u, save_conv_hist);
    }

    // Target forward pass (also captures GPU target features [5, 23, 41, 48] when has_dspark!)
    void forwardBatch(const int32_t* tokens, uint32_t B, int32_t* out_tokens,
                      bool compute_logits = true, bool save_conv_hist = false) {
        std::memcpy(b_tokens.contents, tokens, B * sizeof(int32_t));
        const uint64_t stride_bd = uint64_t(B) * D * sizeof(float);
        const uint64_t tfeat_stride = uint64_t(MAX_B) * D * sizeof(float);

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
                encodeLayer(enc, il, il, B, n_blocks, nullptr, save_conv_hist);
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
                    if (pass == 0) encodeLayer(enc, il, ip, B, n_blocks, nullptr, save_conv_hist);
                    else {
                        const auto& lp = loops[ip - CORE_START];
                        encodeMix(enc, b_bank, 0, b_bank_out, lp.msg_query, 0, nil, 0, b_msgs, 2, 4, B, 0);
                        encodeLayer(enc, il, ip, B, n_blocks, &lp, save_conv_hist);
                    }
                }
            }
            for (uint32_t il = CORE_END; il < N_PHYS; ++il) {
                maybe_capture(visit++);
                encodeLayer(enc, il, il, B, n_blocks, nullptr, save_conv_hist);
            }

            if (compute_logits || has_dspark) {
                encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, output_res_query.offset,
                          weightsBuf, output_norm.offset, b_ffn_x, n_blocks + 1, 1, B, 1);
                if (has_dspark) {
                    encodeCopy(enc, b_ffn_x, 0, b_tfeats, 3 * tfeat_stride, B * D);
                }
            }

            if (compute_logits) {
                uint32_t v_val = V_UNPAD, d_val = D, b_val = B, n_tgs = (V_UNPAD + 511) / 512;
                if (output_w.has_q4a) {
                    [enc setComputePipelineState:(B == 1 ? p_lm_q4a_b1 : p_lm_q4a_fc[B])];
                    [enc setBuffer:q4aQsBuf offset:output_w.q4a_blk * 16 atIndex:0];
                    [enc setBuffer:q4aDBuf  offset:output_w.q4a_blk * 2  atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2];
                    [enc setBuffer:b_pval offset:0 atIndex:3]; [enc setBuffer:b_pid offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&d_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (B == 1) {
                    id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_q4
                                                       : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_q8 : p_lm_bf16;
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                    [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                    [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&b_val length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_fc_q4[B]
                                                       : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_fc_q8[B] : p_lm_fc_bf16[B];
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                    [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                    [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc setComputePipelineState:p_argmax2];
                [enc setBuffer:b_pval offset:0 atIndex:0]; [enc setBuffer:b_pid offset:0 atIndex:1];
                [enc setBuffer:b_tok_out offset:0 atIndex:2]; [enc setBytes:&n_tgs length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
        cur_pos += B;
        if (compute_logits && out_tokens) std::memcpy(out_tokens, b_tok_out.contents, B * sizeof(int32_t));
    }

    // Rollback all 48 slots' conv states to token index `keep_idx` (0 .. B-1) in unified memory!
    void rollbackConvStates(uint32_t keep_idx) {
        size_t kv_bytes = HKV * HD * 3 * sizeof(float);
        size_t d_bytes  = D * 3 * sizeof(float);
        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            std::memcpy(conv_k[s].contents,    (uint8_t*)conv_k_his[s].contents    + keep_idx * kv_bytes, kv_bytes);
            std::memcpy(conv_v[s].contents,    (uint8_t*)conv_v_his[s].contents    + keep_idx * kv_bytes, kv_bytes);
            std::memcpy(conv_attn[s].contents, (uint8_t*)conv_attn_his[s].contents + keep_idx * d_bytes,  d_bytes);
            std::memcpy(conv_mlp[s].contents,  (uint8_t*)conv_mlp_his[s].contents  + keep_idx * d_bytes,  d_bytes);
        }
    }

    // GPU-Resident DSpark KV Injection (uses b_tfeats[0..n_commit-1] directly on GPU — ZERO host copies!)
    // + Combined with Drafting in a SINGLE command buffer when `draft_k > 0`!!
    void dsparkInjectAndDraft(uint32_t n_commit, uint32_t pos_inject0,
                              int32_t anchor_tok, uint32_t pos_anchor,
                              uint32_t draft_k, int32_t* out_drafts, float* out_margins = nullptr) {
        if (draft_k > 0) {
            ((int32_t*)ds_draft_toks.contents)[0] = anchor_tok;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Inject n_commit target features into DSpark's 3-layer KV cache + compute f_rnn
            if (n_commit > 0) {
                uint32_t d_val = D, mb_val = MAX_B;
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

                // 3 DSpark Transformer Layers
                for (uint32_t il = 0; il < DS_LAYERS; ++il) {
                    const auto& L = ds_layers[il];
                    [enc setComputePipelineState:p_rms_multi];
                    [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:dsWeightsBuf offset:L.attn_norm.offset atIndex:1];
                    [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                    [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
                    [enc setBytes:&sw0 length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (L.wq.has_q4a && L.wk.has_q4a && L.wv.has_q4a) {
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

                    DSparkAttnParams dap{pos_anchor, B, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, 1.0f / std::sqrt(float(HD))};
                    [enc setComputePipelineState:p_ds_attn];
                    [enc setBuffer:ds_b_q offset:0 atIndex:0]; [enc setBuffer:ds_b_k offset:0 atIndex:1];
                    [enc setBuffer:ds_b_v offset:0 atIndex:2]; [enc setBuffer:ds_k_cache[il] offset:0 atIndex:3];
                    [enc setBuffer:ds_v_cache[il] offset:0 atIndex:4]; [enc setBuffer:ds_b_ao offset:0 atIndex:5];
                    [enc setBytes:&dap length:sizeof(dap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encodeGemvBuf(enc, dsWeightsBuf, L.wo, ds_b_ao, 0, ds_b_wo, 0, D, H * HD, B);
                    uint32_t n_bd = B * D;
                    [enc setComputePipelineState:p_add_ip];
                    [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:ds_b_wo offset:0 atIndex:1];
                    [enc setBytes:&n_bd length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n_bd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_rms_multi];
                    [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:dsWeightsBuf offset:L.ffn_norm.offset atIndex:1];
                    [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                    [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
                    [enc setBytes:&sw0 length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (L.ffn_gate.has_q4a && L.ffn_up.has_q4a) {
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
                    [enc setComputePipelineState:p_add_ip];
                    [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:ds_b_dn offset:0 atIndex:1];
                    [enc setBytes:&n_bd length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n_bd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Final output_norm -> ds_b_xn [B, D]
                [enc setComputePipelineState:p_rms_multi];
                [enc setBuffer:ds_b_x offset:0 atIndex:0]; [enc setBuffer:dsWeightsBuf offset:ds_out_norm.offset atIndex:1];
                [enc setBuffer:ds_b_xn offset:0 atIndex:2];
                [enc setBytes:&d_val length:4 atIndex:3]; [enc setBytes:&b_val length:4 atIndex:4];
                [enc setBytes:&sw0 length:4 atIndex:5]; [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // ONE batched 16B-aligned Q4A LM head call for all draft_k hidden positions (259 MB -> ~0.48 ms!)
                uint32_t v_val = V_UNPAD;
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

                // Sequential Folded Rank-256 Markov Head (0.06 ms/step from SLC!!)
                uint32_t n_tgs = (V_UNPAD + 511) / 512;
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

                    [enc setComputePipelineState:p_ds_fold_am1];
                    [enc setBuffer:ds_M_q4 offset:0 atIndex:0];
                    [enc setBuffer:ds_base_logits offset:0 atIndex:1];
                    [enc setBuffer:ds_rnn_latent offset:0 atIndex:2];
                    [enc setBuffer:ds_pval offset:0 atIndex:3];
                    [enc setBuffer:ds_pid offset:0 atIndex:4];
                    [enc setBytes:&v_val length:4 atIndex:5]; [enc setBytes:&s length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_ds_fold_am2];
                    [enc setBuffer:ds_pval offset:0 atIndex:0]; [enc setBuffer:ds_pid offset:0 atIndex:1];
                    [enc setBuffer:ds_draft_toks offset:0 atIndex:2];
                    [enc setBuffer:ds_margins offset:0 atIndex:3];
                    [enc setBytes:&n_tgs length:4 atIndex:4]; [enc setBytes:&s length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
        if (draft_k > 0 && out_drafts) {
            std::memcpy(out_drafts, (int32_t*)ds_draft_toks.contents + 1, draft_k * sizeof(int32_t));
            if (out_margins) std::memcpy(out_margins, ds_margins.contents, draft_k * sizeof(float));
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
                [enc setComputePipelineState:p_mega_qkvr];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                [enc setBuffer:weightsBuf offset:L.q_clip.offset atIndex:4]; [enc setBuffer:weightsBuf offset:L.r_clip.offset atIndex:5];
                [enc setBuffer:weightsBuf offset:L.k_conv.offset atIndex:6]; [enc setBuffer:weightsBuf offset:L.v_conv.offset atIndex:7];
                [enc setBuffer:b_dyn_k offset:0 atIndex:8]; [enc setBuffer:b_dyn_v offset:0 atIndex:9];
                [enc setBuffer:conv_k[i] offset:0 atIndex:10]; [enc setBuffer:conv_v[i] offset:0 atIndex:11];
                [enc setBuffer:conv_k_his[i] offset:0 atIndex:12]; [enc setBuffer:conv_v_his[i] offset:0 atIndex:13];
                [enc setBuffer:k_cache[i] offset:0 atIndex:14]; [enc setBuffer:v_cache[i] offset:0 atIndex:15];
                [enc setBytes:&mp length:sizeof(mp) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                encodeConv(enc, b_wo, L.attn_post_conv.offset, b_dummy, conv_attn[i], conv_attn_his[i], b_ffn_inp, b_inpSA, cp_d, 1, true);
                encodeConv(enc, b_moe_y, L.ffn_post_conv.offset, b_dummy, conv_mlp[i], conv_mlp_his[i], b_cur, b_ffn_inp, cp_d, 1, true);
            }
        });
        double t_mix_loop = gpuMs(^(id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < 48; ++i) {
                encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, L.attn_res_query.offset, weightsBuf, L.attn_norm.offset, b_ctrl_out, 5, 1, B, 1);
                encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset, weightsBuf, L.ffn_norm.offset, b_ffn_x, 5, 1, B, 1);
            }
            for (int i = 0; i < 24; ++i) {
                encodeLoopCtrlMulti(enc, b_mix_out, b_msgs, 0, lp, 0, 1, true, weightsBuf, L.attn_norm.offset, 0, b_ctrl_out, B);
                encodeLoopCtrlMulti(enc, b_mix_out, b_msgs, 0, lp, 3, 1, true, weightsBuf, L.ffn_norm.offset, 0, b_ffn_x, B);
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
                MoeParams mp{D, FF_EXP, Li.ffn_gate_up_scale.valid ? 1u : 0u, tk_val, 4.0f, 25.0f};
                if (B >= 2) {
                    [enc setComputePipelineState:p_moe_gu_dedup_nvfp4];
                    [enc setBuffer:weightsBuf offset:Li.ffn_gate_up_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_gate_up_scale.valid ? Li.ffn_gate_up_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist indirectBufferOffset:offsetof(UniqueExpList, gu_grid) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
                MoeParams mp{D, FF_EXP, Li.ffn_down_scale.valid ? 1u : 0u, tk_val, 4.0f, 25.0f};
                if (B >= 2) {
                    [enc setComputePipelineState:p_moe_dn_dedup_nvfp4];
                    [enc setBuffer:weightsBuf offset:Li.ffn_down_exps.offset atIndex:0];
                    [enc setBuffer:(Li.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(Li.ffn_down_scale.valid ? Li.ffn_down_scale.offset : 0) atIndex:1];
                    [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_ulist offset:0 atIndex:3];
                    [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_ypart offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ulist indirectBufferOffset:offsetof(UniqueExpList, dn_grid) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (B == 1) {
                id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_q4 : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_q8 : p_lm_bf16;
                uint32_t bv = 1;
                [enc setComputePipelineState:lm_pso];
                [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0]; [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&bv length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_fc_q4[B] : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_fc_q8[B] : p_lm_fc_bf16[B];
                [enc setComputePipelineState:lm_pso];
                [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0]; [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                [enc setBuffer:b_pval offset:0 atIndex:2]; [enc setBuffer:b_pid offset:0 atIndex:3];
                [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5];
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
    static uint32_t ngramDraft(const std::vector<int32_t>& hist, uint32_t max_k, int32_t* out) {
        size_t n = hist.size();
        if (n < 4) return 0;
        for (size_t ng = 5; ng >= 3; --ng) {
            if (n < ng + 1) continue;
            // Search backwards for most recent exact match of hist[n-ng .. n-1]
            for (int64_t pos = (int64_t)n - (int64_t)ng - 1; pos >= 0; --pos) {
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
                    if (k > 0) return k;
                }
            }
        }
        return 0;
    }

    struct GenStats {
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int32_t prompt_tokens = 0;
        int32_t generated_tokens = 0;
        int32_t draft_n = 0;
        int32_t draft_accepted = 0;
    };

    typedef int (*TokenCB)(const int32_t* tokens, int n_tokens, void* user_data);

    void generateStream(const int32_t* prompt_tokens, int n_prompt, int max_tokens,
                        int32_t eos_id, int32_t eot_id, TokenCB cb, void* ud, GenStats* st) {
        reset();
        auto tp0 = std::chrono::high_resolution_clock::now();
        int32_t next_tok = 0;
        bool use_ds = has_dspark && cfg_n_draft > 0;
        for (int i = 0; i < n_prompt; ) {
            uint32_t chunk = (uint32_t)std::min<int>(8, n_prompt - i);
            bool last = (i + (int)chunk == n_prompt);
            int32_t outs[8];
            uint32_t pos0 = cur_pos;
            forwardBatch(prompt_tokens + i, chunk, outs, last, false);
            if (use_ds) {
                dsparkInjectAndDraft(chunk, pos0, 0, 0, 0, nullptr);
            }
            if (last) next_tok = outs[chunk - 1];
            i += (int)chunk;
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
            while (n_gen < max_tokens) {
                int32_t drafts[8];
                uint32_t k_use = ngramDraft(hist, std::min<uint32_t>(cfg_n_draft > 0 ? cfg_n_draft : 4, 7), drafts);
                if (k_use == 0) {
                    int32_t tok = hist.back(), nxt = 0;
                    forwardBatch(&tok, 1, &nxt, true, false);
                    if (!emit_one(nxt)) break;
                } else {
                    uint32_t pos_anchor = cur_pos;
                    int32_t vin[8]; vin[0] = hist.back();
                    for (uint32_t k = 0; k < k_use; ++k) vin[k + 1] = drafts[k];
                    int32_t vout[8];
                    forwardBatch(vin, k_use + 1, vout, true, true);
                    uint32_t n_match = 0;
                    bool stop = false;
                    while (n_match < k_use && vout[n_match] == drafts[n_match]) {
                        if (!emit_one(drafts[n_match])) { stop = true; n_match++; break; }
                        n_match++;
                    }
                    if (!stop && n_gen < max_tokens) {
                        if (!emit_one(vout[n_match])) stop = true;
                    }
                    draft_n += (int32_t)k_use; draft_acc += (int32_t)n_match;
                    uint32_t n_commit = n_match + 1;
                    if (n_commit < k_use + 1) rollbackConvStates(n_commit - 1);
                    cur_pos = pos_anchor + n_commit;
                    if (stop) break;
                }
            }
        } else if (cont) {
            // DSpark (+ optional N-gram hybrid!)
            int32_t drafts[8]; float margins[8];
            uint32_t max_k = (cfg_tau > 0.0f) ? 7u : std::min<uint32_t>(cfg_n_draft, 7u);
            auto pick_k = [&]() -> uint32_t {
                if (cfg_tau <= 0.0f) return max_k;
                float pcum = 1.0f; uint32_t ku = 0;
                for (uint32_t s = 0; s < max_k; ++s) {
                    pcum *= 1.0f / (1.0f + std::exp(-margins[s]));
                    if (s == 0 || pcum >= cfg_tau) ku = s + 1; else break;
                }
                return std::max<uint32_t>(1, ku);
            };
            dsparkInjectAndDraft(0, 0, hist.back(), cur_pos, max_k, drafts, margins);
            while (n_gen < max_tokens) {
                uint32_t pos_anchor = cur_pos;
                uint32_t k_use = pick_k();
                if (cfg_ngram) {
                    int32_t ng_d[8];
                    uint32_t nk = ngramDraft(hist, 6, ng_d);
                    if (nk >= 3) { k_use = nk; for (uint32_t k = 0; k < nk; ++k) drafts[k] = ng_d[k]; }
                }
                int32_t vin[8]; vin[0] = hist.back();
                for (uint32_t k = 0; k < k_use; ++k) vin[k + 1] = drafts[k];
                int32_t vout[8];
                forwardBatch(vin, k_use + 1, vout, true, true);
                uint32_t n_match = 0; bool stop = false;
                while (n_match < k_use && vout[n_match] == drafts[n_match]) {
                    if (!emit_one(drafts[n_match])) { stop = true; n_match++; break; }
                    n_match++;
                }
                if (!stop && n_gen < max_tokens) {
                    if (!emit_one(vout[n_match])) stop = true;
                }
                draft_n += (int32_t)k_use; draft_acc += (int32_t)n_match;
                uint32_t n_commit = n_match + 1;
                if (n_commit < k_use + 1) rollbackConvStates(n_commit - 1);
                cur_pos = pos_anchor + n_commit;
                if (stop) break;
                dsparkInjectAndDraft(n_commit, pos_anchor, hist.back(), cur_pos, max_k, drafts, margins);
            }
        }
        auto td1 = std::chrono::high_resolution_clock::now();
        if (st) {
            st->prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            st->decode_ms  = std::chrono::duration<double, std::milli>(td1 - td0).count();
            st->prompt_tokens = n_prompt;
            st->generated_tokens = n_gen;
            st->draft_n = draft_n;
            st->draft_accepted = draft_acc;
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
    std::string model_path = argv[1], dspark_path = "";
    std::string metal_path = "engine/kernels.metal", ds_metal_path = "engine/dspark_kernels.metal";
    std::vector<int32_t> prompt_tokens = {100887,150202,149878,152202,157242,152221,13};
    int n_gen = 256;
    uint32_t n_draft = 4, top_k = 8, n_passes = 3;
    float adaptive_tau = 0.0f;
    bool do_profile = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dspark" && i + 1 < argc) dspark_path = argv[++i];
        else if (a == "--n-draft" && i + 1 < argc) n_draft = std::stoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--n-passes" && i + 1 < argc) n_passes = std::stoi(argv[++i]);
        else if (a == "--adaptive-tau" && i + 1 < argc) adaptive_tau = std::stof(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) n_gen = std::stoi(argv[++i]);
        else if (a == "--profile") do_profile = true;
        else if (a == "--tokens" && i + 1 < argc) {
            prompt_tokens.clear(); std::stringstream ss(argv[++i]); std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) prompt_tokens.push_back(std::stoi(item));
        }
    }
    try {
        InklingMetal4Engine eng;
        eng.init(model_path, dspark_path, metal_path, ds_metal_path, 4096);
        eng.cfg_top_k = top_k; eng.cfg_n_passes = n_passes; eng.cfg_n_draft = n_draft; eng.cfg_tau = adaptive_tau;
        if (do_profile) {
            eng.reset(); eng.profileBreakdown(1, n_draft);
            eng.reset(); eng.profileBreakdown(n_draft + 1, n_draft);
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
        for (size_t i = 0; i < prompt_tokens.size(); ) {
            uint32_t chunk = (uint32_t)std::min<size_t>(8, prompt_tokens.size() - i);
            bool last = (i + chunk == prompt_tokens.size());
            int32_t outs[8];
            uint32_t pos0 = eng.cur_pos;
            eng.forwardBatch(prompt_tokens.data() + i, chunk, outs, last, false);
            if (eng.has_dspark && !last) {
                eng.dsparkInjectAndDraft(chunk, pos0, 0, 0, 0, nullptr);
            }
            if (last) {
                next_tok = outs[chunk - 1];
                if (eng.has_dspark) {
                    // Inject final prompt chunk right before decode loop!
                    eng.dsparkInjectAndDraft(chunk, pos0, 0, 0, 0, nullptr);
                }
            }
            i += chunk;
        }
        auto tp1 = std::chrono::high_resolution_clock::now();

        std::vector<int32_t> generated = {next_tok};
        uint64_t total_drafted = 0, total_accepted = 0, steps = 0;
        uint64_t pos_hits[8] = {};
        double draft_ms_tot = 0.0, verify_ms_tot = 0.0;

        auto tg0 = std::chrono::high_resolution_clock::now();
        if (!eng.has_dspark) {
            while ((int)generated.size() < n_gen) {
                int32_t tok = generated.back(), nxt = 0;
                eng.forwardBatch(&tok, 1, &nxt, true, false);
                generated.push_back(nxt);
                steps++;
            }
        } else {
            int32_t drafts[8];
            float margins[8];
            uint32_t max_k = (adaptive_tau > 0.0f) ? 7u : n_draft;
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
            // First draft uses already-injected prompt features
            auto td0 = std::chrono::high_resolution_clock::now();
            eng.dsparkInjectAndDraft(0, 0, generated.back(), eng.cur_pos, max_k, drafts, margins);
            draft_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td0).count();

            while ((int)generated.size() < n_gen) {
                uint32_t pos_anchor = eng.cur_pos;
                uint32_t k_use = pick_k();
                int32_t vin[8];
                vin[0] = generated.back();
                for (uint32_t k = 0; k < k_use; ++k) vin[k + 1] = drafts[k];
                int32_t vout[8];

                auto tv0 = std::chrono::high_resolution_clock::now();
                eng.forwardBatch(vin, k_use + 1, vout, true, true);
                verify_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tv0).count();

                uint32_t n_match = 0;
                while (n_match < k_use && vout[n_match] == drafts[n_match]) {
                    pos_hits[n_match]++;
                    generated.push_back(drafts[n_match]);
                    n_match++;
                    if ((int)generated.size() >= n_gen) break;
                }
                if ((int)generated.size() < n_gen) {
                    generated.push_back(vout[n_match]);
                }
                total_drafted += k_use;
                total_accepted += n_match;
                steps++;

                uint32_t n_commit = n_match + 1;
                if (n_commit < k_use + 1) {
                    eng.rollbackConvStates(n_commit - 1);
                }
                eng.cur_pos = pos_anchor + n_commit;

                if ((int)generated.size() < n_gen) {
                    auto td1 = std::chrono::high_resolution_clock::now();
                    eng.dsparkInjectAndDraft(n_commit, pos_anchor, generated.back(), eng.cur_pos, max_k, drafts, margins);
                    draft_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - td1).count();
                }
            }
        }
        auto tg1 = std::chrono::high_resolution_clock::now();

        double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        double gen_toks = (double)(generated.size() - 1);
        printf("Prefill %zu tokens: %.2f ms (%.1f tok/s)\n", prompt_tokens.size(), pp_ms, prompt_tokens.size() / (pp_ms / 1000.0));
        printf("Decode  %d tokens: %.2f ms (%.2f ms/tok, %.2f tok/s)\n", (int)gen_toks, tg_ms, tg_ms / gen_toks, gen_toks / (tg_ms / 1000.0));
        if (eng.has_dspark) {
            printf("  DSpark stats: steps=%llu, accepted=%llu/%llu (%.1f%%), mean_len=%.2f | avg_draft=%.2f ms, avg_verify=%.2f ms\n",
                   steps, total_accepted, total_drafted, 100.0 * total_accepted / std::max<uint64_t>(1, total_drafted),
                   (double)(total_accepted + steps) / std::max<uint64_t>(1, steps),
                   draft_ms_tot / std::max<uint64_t>(1, steps), verify_ms_tot / std::max<uint64_t>(1, steps));
            printf("  Per-pos acc:");
            for (uint32_t k = 0; k < n_draft; ++k) printf(" p%u=%.1f%%", k, 100.0 * pos_hits[k] / std::max<uint64_t>(1, steps));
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
