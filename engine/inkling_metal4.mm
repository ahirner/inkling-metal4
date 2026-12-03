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
struct MoeParams  { uint32_t D, FF, has_scale; float situ_beta, situ_lbeta; };

struct MultiLoopOffs {
    uint64_t down_off[3];
    uint64_t gain_off[3];
    uint64_t forg_off[3];
    uint32_t D, B, same_c;
};

struct QKVFusedParams {
    uint64_t w_off[8];
    uint32_t m_end[8];
    uint32_t x_idx[8];
    uint32_t y_off[8];
    uint32_t n_mats, K, B;
};

struct TensorRef { uint64_t offset = 0; uint32_t type = 0; bool valid = false; };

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

class InklingMetal4Engine {
public:
    static constexpr uint32_t D = 2304, H = 24, HKV = 8, HD = 128, D_REL = 16;
    static constexpr uint32_t REL_EXT = 1024, SWA_WIN = 1024;
    static constexpr uint32_t N_PHYS = 24, CORE_START = 6, CORE_END = 18, N_PASSES = 3, N_SLOTS = 48;
    static constexpr uint32_t FF_EXP = 1152, V_UNPAD = 200058, MAX_B = 8;

    GGUFFile gguf;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> weightsBuf = nil;

    id<MTLComputePipelineState> p_embed_bf16, p_embed_q8;
    id<MTLComputePipelineState> p_mix, p_rms_multi;
    id<MTLComputePipelineState> p_loop_prep, p_loop_dn_bf16, p_loop_dn_q8, p_loop_dn_q4;
    id<MTLComputePipelineState> p_loop_ap_bf16, p_loop_ap_q8, p_loop_ap_q4;
    id<MTLComputePipelineState> p_qkv_b1_bf16, p_qkv_b1_q8, p_qkv_b1_q4;
    id<MTLComputePipelineState> p_gemv_bf16, p_gemv_q8, p_gemv_q4;
    id<MTLComputePipelineState> p_gemv_bf16_b1, p_gemv_q8_b1, p_gemv_q4_b1;
    id<MTLComputePipelineState> p_conv, p_qkvr, p_attn;
    id<MTLComputePipelineState> p_router1, p_router_topk;
    id<MTLComputePipelineState> p_moe_gu_nvfp4, p_moe_dn_nvfp4, p_moe_gu_bf16, p_moe_dn_bf16;
    id<MTLComputePipelineState> p_lm_q4, p_lm_q8, p_lm_bf16, p_argmax2, p_copy;

    TensorRef tok_embd, tok_norm, output_w, output_norm, output_res_query;
    PhysLayer layers[N_PHYS];
    LoopLayer loops[CORE_END - CORE_START];

    uint32_t full_ctx = 4096, swa_cap = 1024;
    id<MTLBuffer> k_cache[N_SLOTS], v_cache[N_SLOTS];
    id<MTLBuffer> conv_k[N_SLOTS], conv_v[N_SLOTS], conv_attn[N_SLOTS], conv_mlp[N_SLOTS];

    id<MTLBuffer> b_tokens, b_cur, b_inpSA, b_prelude, b_bank, b_bank_out;
    id<MTLBuffer> b_blocks, b_mix_out, b_ctrl_out, b_msgs;
    id<MTLBuffer> b_q, b_k, b_v, b_k_c, b_v_c, b_r, b_sink, b_gate, b_dyn_k, b_dyn_v, b_attn_o, b_wo;
    id<MTLBuffer> b_ffn_inp, b_ffn_x, b_router_p, b_router_s, b_top_ids, b_top_w, b_moe_h, b_moe_y;
    id<MTLBuffer> b_loop_packed, b_loop_gate;
    id<MTLBuffer> b_pval, b_pid, b_tok_out, b_dummy;

    uint32_t cur_pos = 0;

    TensorRef ref(const std::string& name, bool required = true) {
        TensorRef tr;
        if (!gguf.has_tensor(name)) {
            if (required) throw std::runtime_error("Missing required tensor: " + name);
            return tr;
        }
        const auto& ti = gguf.get_tensor(name);
        tr.offset = ti.abs_offset; tr.type = ti.type; tr.valid = true;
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

    id<MTLBuffer> allocBuf(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
        std::memset(b.contents, 0, b.length);
        return b;
    }

    void init(const std::string& gguf_path, const std::string& metal_path, uint32_t max_ctx = 4096) {
        auto t0 = std::chrono::high_resolution_clock::now();
        full_ctx = max_ctx;
        gguf.open(gguf_path, false);

        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        size_t aligned_len = (gguf.file_size + 16383ULL) & ~16383ULL;
        weightsBuf = [dev newBufferWithBytesNoCopy:gguf.base length:aligned_len options:MTLResourceStorageModeShared deallocator:nil];
        if (!weightsBuf) throw std::runtime_error("newBufferWithBytesNoCopy failed");

        std::ifstream mf(metal_path);
        if (!mf) throw std::runtime_error("Cannot read Metal shader: " + metal_path);
        std::stringstream ss; ss << mf.rdbuf();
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
        p_loop_prep    = makePSO(lib, @"k_loop_prep_norm_multi");
        p_loop_dn_bf16 = makePSO(lib, @"k_loop_down_multi_bf16");
        p_loop_dn_q8   = makePSO(lib, @"k_loop_down_multi_q8_0");
        p_loop_dn_q4   = makePSO(lib, @"k_loop_down_multi_q4_0");
        p_loop_ap_bf16 = makePSO(lib, @"k_loop_apply_multi_bf16");
        p_loop_ap_q8   = makePSO(lib, @"k_loop_apply_multi_q8_0");
        p_loop_ap_q4   = makePSO(lib, @"k_loop_apply_multi_q4_0");
        p_qkv_b1_bf16  = makePSO(lib, @"k_fused_qkv_b1_bf16");
        p_qkv_b1_q8    = makePSO(lib, @"k_fused_qkv_b1_q8_0");
        p_qkv_b1_q4    = makePSO(lib, @"k_fused_qkv_b1_q4_0");
        p_gemv_bf16    = makePSO(lib, @"k_gemv_bf16");
        p_gemv_q8      = makePSO(lib, @"k_gemv_q8_0");
        p_gemv_q4      = makePSO(lib, @"k_gemv_q4_0");
        p_gemv_bf16_b1 = makePSO(lib, @"k_gemv_bf16_b1");
        p_gemv_q8_b1   = makePSO(lib, @"k_gemv_q8_0_b1");
        p_gemv_q4_b1   = makePSO(lib, @"k_gemv_q4_0_b1");
        p_conv         = makePSO(lib, @"k_fused_shortconv");
        p_qkvr         = makePSO(lib, @"k_fused_qkvr_prep");
        p_attn         = makePSO(lib, @"k_fused_attn_decode");
        p_router1      = makePSO(lib, @"k_moe_router_stage1");
        p_router_topk  = makePSO(lib, @"k_moe_router_topk");
        p_moe_gu_nvfp4 = makePSO(lib, @"k_fused_moe_gate_up_situ_nvfp4");
        p_moe_dn_nvfp4 = makePSO(lib, @"k_fused_moe_down_reduce_nvfp4");
        p_moe_gu_bf16  = makePSO(lib, @"k_fused_moe_gate_up_situ_bf16");
        p_moe_dn_bf16  = makePSO(lib, @"k_fused_moe_down_reduce_bf16");
        p_lm_q4        = makePSO(lib, @"k_lm_head_argmax_stage1_q4_0");
        p_lm_q8        = makePSO(lib, @"k_lm_head_argmax_stage1_q8_0");
        p_lm_bf16      = makePSO(lib, @"k_lm_head_argmax_stage1_bf16");
        p_argmax2      = makePSO(lib, @"k_argmax_stage2");
        p_copy         = makePSO(lib, @"k_copy_f32");

        tok_embd = ref("token_embd.weight");
        tok_norm = ref("token_embd_norm.weight");
        output_w = ref("output.weight");
        output_norm = ref("output_norm.weight");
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
        b_wo = allocBuf(MAX_B * D * sizeof(float));
        b_ffn_inp = allocBuf(MAX_B * D * sizeof(float));
        b_ffn_x = allocBuf(MAX_B * D * sizeof(float));
        b_router_p = allocBuf(MAX_B * 128 * sizeof(float));
        b_router_s = allocBuf(MAX_B * 128 * sizeof(float));
        b_top_ids = allocBuf(MAX_B * 8 * sizeof(int32_t));
        b_top_w = allocBuf(MAX_B * 8 * sizeof(float));
        b_moe_h = allocBuf(MAX_B * 8 * FF_EXP * sizeof(float));
        b_moe_y = allocBuf(MAX_B * D * sizeof(float));
        b_loop_packed = allocBuf(3 * MAX_B * 2 * D * sizeof(float));
        b_loop_gate   = allocBuf(3 * MAX_B * 64 * sizeof(float));
        uint32_t n_tgs = (V_UNPAD + 511) / 512;
        b_pval = allocBuf(MAX_B * n_tgs * sizeof(float));
        b_pid  = allocBuf(MAX_B * n_tgs * sizeof(int32_t));
        b_tok_out = allocBuf(MAX_B * sizeof(int32_t));
        b_dummy = allocBuf(256);

        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        printf("InklingMetal4 v3 ready in %.1f ms (%.2f GB, attn=%u, out=%u, coda=%u)\n",
               ms, gguf.file_size / 1e9, layers[0].wq.type, output_w.type, layers[20].ffn_gate_up_exps.type);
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

    void encodeGemv(id<MTLComputeCommandEncoder> enc, const TensorRef& W,
                    id<MTLBuffer> X, uint64_t x_off, id<MTLBuffer> Y, uint64_t y_off,
                    uint32_t M, uint32_t K, uint32_t B) {
        GemvParams p{M, K, B};
        if (B == 1) {
            id<MTLComputePipelineState> pso = (W.type == GGML_TYPE_Q4_0) ? p_gemv_q4_b1
                                            : (W.type == GGML_TYPE_Q8_0) ? p_gemv_q8_b1 : p_gemv_bf16_b1;
            [enc setComputePipelineState:pso];
            [enc setBuffer:weightsBuf offset:W.offset atIndex:0];
            [enc setBuffer:X offset:x_off atIndex:1];
            [enc setBuffer:Y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = (W.type == GGML_TYPE_Q4_0) ? p_gemv_q4
                                            : (W.type == GGML_TYPE_Q8_0) ? p_gemv_q8 : p_gemv_bf16;
            [enc setComputePipelineState:pso];
            [enc setBuffer:weightsBuf offset:W.offset atIndex:0];
            [enc setBuffer:X offset:x_off atIndex:1];
            [enc setBuffer:Y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    void encodeFusedQKV(id<MTLComputeCommandEncoder> enc, const PhysLayer& L,
                        id<MTLBuffer> Xbuf, bool same_qkv, uint32_t B) {
        if (B == 1) {
            QKVFusedParams fp{};
            fp.w_off[0] = L.wq.offset;    fp.m_end[0] = 3072; fp.x_idx[0] = 0;
            fp.w_off[1] = L.wgate.offset; fp.m_end[1] = 6144; fp.x_idx[1] = 0;
            fp.w_off[2] = L.wrel.offset;  fp.m_end[2] = 6528; fp.x_idx[2] = 0;
            fp.w_off[3] = L.wsink.offset; fp.m_end[3] = 6552; fp.x_idx[3] = 0;
            fp.w_off[4] = L.wk.offset;    fp.m_end[4] = 7576; fp.x_idx[4] = same_qkv ? 0 : 1;
            fp.w_off[5] = L.wv.offset;    fp.m_end[5] = 8600; fp.x_idx[5] = same_qkv ? 0 : 2;
            fp.n_mats = 6;
            uint32_t tot = 8600;
            if (!L.is_swa) {
                fp.w_off[6] = L.k_conv_proj.offset; fp.m_end[6] = 8632; fp.x_idx[6] = 1;
                fp.w_off[7] = L.v_conv_proj.offset; fp.m_end[7] = 8664; fp.x_idx[7] = 2;
                fp.n_mats = 8; tot = 8664;
            }
            fp.K = D; fp.B = 1;
            id<MTLComputePipelineState> pso = (L.wq.type == GGML_TYPE_Q4_0) ? p_qkv_b1_q4
                                            : (L.wq.type == GGML_TYPE_Q8_0) ? p_qkv_b1_q8 : p_qkv_b1_bf16;
            [enc setComputePipelineState:pso];
            [enc setBuffer:weightsBuf offset:0 atIndex:0];
            [enc setBuffer:Xbuf offset:0 atIndex:1];
            [enc setBuffer:b_q offset:0 atIndex:2];
            [enc setBuffer:b_gate offset:0 atIndex:3];
            [enc setBuffer:b_r offset:0 atIndex:4];
            [enc setBuffer:b_sink offset:0 atIndex:5];
            [enc setBuffer:b_k offset:0 atIndex:6];
            [enc setBuffer:b_v offset:0 atIndex:7];
            [enc setBuffer:b_dyn_k offset:0 atIndex:8];
            [enc setBuffer:b_dyn_v offset:0 atIndex:9];
            [enc setBytes:&fp length:sizeof(fp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            uint64_t stride = uint64_t(B) * D * sizeof(float);
            uint64_t xk = same_qkv ? 0 : stride, xv = same_qkv ? 0 : 2 * stride;
            encodeGemv(enc, L.wq, Xbuf, 0, b_q, 0, H*HD, D, B);
            encodeGemv(enc, L.wgate, Xbuf, 0, b_gate, 0, H*HD, D, B);
            encodeGemv(enc, L.wrel, Xbuf, 0, b_r, 0, H*D_REL, D, B);
            encodeGemv(enc, L.wsink, Xbuf, 0, b_sink, 0, H, D, B);
            encodeGemv(enc, L.wk, Xbuf, xk, b_k, 0, HKV*HD, D, B);
            encodeGemv(enc, L.wv, Xbuf, xv, b_v, 0, HKV*HD, D, B);
            if (!L.is_swa) {
                encodeGemv(enc, L.k_conv_proj, Xbuf, xk, b_dyn_k, 0, HKV*4, D, B);
                encodeGemv(enc, L.v_conv_proj, Xbuf, xv, b_dyn_v, 0, HKV*4, D, B);
            }
        }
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

    // Batched loop controller: handles 3 controllers (Q,K,V) OR 1 controller (FFN) in 4 launches total!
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
        [enc setBytes:&d_val length:4 atIndex:3];
        [enc setBytes:&b_val length:4 atIndex:4];
        [enc setBytes:&sc_val length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_c, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MultiLoopOffs o{};
        for (uint32_t i = 0; i < n_c; ++i) {
            o.down_off[i] = lp.down[c_start + i].offset;
            o.gain_off[i] = lp.gain[c_start + i].offset;
            o.forg_off[i] = lp.forget[c_start + i].offset;
        }
        o.D = D; o.B = B; o.same_c = sc_val;
        uint32_t wtype = lp.down[c_start].type;
        id<MTLComputePipelineState> p_dn = (wtype == GGML_TYPE_Q4_0) ? p_loop_dn_q4
                                         : (wtype == GGML_TYPE_Q8_0) ? p_loop_dn_q8 : p_loop_dn_bf16;
        [enc setComputePipelineState:p_dn];
        [enc setBuffer:weightsBuf offset:0 atIndex:0];
        [enc setBuffer:b_loop_packed offset:0 atIndex:1];
        [enc setBuffer:b_loop_gate offset:0 atIndex:2];
        [enc setBytes:&o length:sizeof(o) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, B, n_c) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        id<MTLComputePipelineState> p_ap = (wtype == GGML_TYPE_Q4_0) ? p_loop_ap_q4
                                         : (wtype == GGML_TYPE_Q8_0) ? p_loop_ap_q8 : p_loop_ap_bf16;
        [enc setComputePipelineState:p_ap];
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
        [enc setBytes:&d_val length:4 atIndex:3];
        [enc setBytes:&b_val length:4 atIndex:4];
        [enc setBytes:&sep_w length:4 atIndex:5];
        [enc setBytes:&eps length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, n_c, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encodeRouter(id<MTLComputeCommandEncoder> enc, const PhysLayer& L, uint32_t B) {
        uint32_t d_val = D; float ws = 8.0f;
        [enc setComputePipelineState:p_router1];
        [enc setBuffer:b_ffn_x offset:0 atIndex:0];
        [enc setBuffer:weightsBuf offset:L.ffn_gate_inp.offset atIndex:1];
        [enc setBuffer:weightsBuf offset:L.exp_probs_b.offset atIndex:2];
        [enc setBuffer:b_router_p offset:0 atIndex:3];
        [enc setBuffer:b_router_s offset:0 atIndex:4];
        [enc setBytes:&d_val length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_router_topk];
        [enc setBuffer:b_router_p offset:0 atIndex:0];
        [enc setBuffer:b_router_s offset:0 atIndex:1];
        [enc setBuffer:b_top_ids offset:0 atIndex:2];
        [enc setBuffer:b_top_w offset:0 atIndex:3];
        [enc setBytes:&ws length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encodeLayer(id<MTLComputeCommandEncoder> enc, uint32_t il, uint32_t ip, uint32_t B,
                     uint32_t& n_blocks, const LoopLayer* loop) {
        const auto& L = layers[ip];
        const uint64_t stride_bd = uint64_t(B) * D * sizeof(float);
        encodeCopy(enc, b_cur, 0, b_inpSA, 0, B * D);

        bool same_qkv = (L.is_swa && loop == nullptr);
        id<MTLBuffer> qkv_in = b_mix_out;
        if (ip == 0) {
            uint32_t d_val = D, b_val = B, sw = 0; float eps = 1e-6f;
            [enc setComputePipelineState:p_rms_multi];
            [enc setBuffer:b_cur offset:0 atIndex:0];
            [enc setBuffer:weightsBuf offset:L.attn_norm.offset atIndex:1];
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

        // ShortConv K & V
        {
            ConvParams cp{HKV * HD, B, L.is_swa ? 0u : 1u, HKV, L.is_swa ? (1.0f / std::sqrt(5.0f)) : (1.0f / 3.0f)};
            uint32_t add_res = 0;
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.k_conv.offset atIndex:1];
            [enc setBuffer:b_dyn_k offset:0 atIndex:2]; [enc setBuffer:conv_k[il] offset:0 atIndex:3];
            [enc setBuffer:b_k_c offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6]; [enc setBytes:&add_res length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(HKV * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:b_v offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.v_conv.offset atIndex:1];
            [enc setBuffer:b_dyn_v offset:0 atIndex:2]; [enc setBuffer:conv_v[il] offset:0 atIndex:3];
            [enc setBuffer:b_v_c offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(HKV * HD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // QKVR clip + KV store
        {
            QKVRParams qp{B, cur_pos, L.is_swa ? 1u : 0u, L.is_swa ? swa_cap : full_ctx,
                          22.627416610717773f, 8.0f, 1e-6f, 8192.0f, 0.10000000149011612f};
            [enc setComputePipelineState:p_qkvr];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k_c offset:0 atIndex:1];
            [enc setBuffer:b_v_c offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
            [enc setBuffer:weightsBuf offset:L.q_clip.offset atIndex:4]; [enc setBuffer:weightsBuf offset:L.r_clip.offset atIndex:5];
            [enc setBuffer:k_cache[il] offset:0 atIndex:6]; [enc setBuffer:v_cache[il] offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(40, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // FlashAttention + RelBias + Sink + Gate
        {
            AttnParams ap{cur_pos, L.is_swa ? 1u : 0u, SWA_WIN, L.is_swa ? swa_cap : full_ctx, REL_EXT, 1.0f / std::sqrt(float(HD))};
            [enc setComputePipelineState:p_attn];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:k_cache[il] offset:0 atIndex:1];
            [enc setBuffer:v_cache[il] offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
            [enc setBuffer:weightsBuf offset:L.rel_bias.offset atIndex:4]; [enc setBuffer:b_sink offset:0 atIndex:5];
            [enc setBuffer:b_gate offset:0 atIndex:6]; [enc setBuffer:b_attn_o offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Wo + Post-Conv + Res/Block push
        encodeGemv(enc, L.wo, b_attn_o, 0, b_wo, 0, D, H * HD, B);
        {
            bool boundary = (ip % 6 == 0);
            if (boundary) {
                encodeCopy(enc, b_inpSA, 0, b_blocks, uint64_t(n_blocks) * stride_bd, B * D);
                n_blocks++;
            }
            ConvParams cp{D, B, 0, 1, 1.0f / std::sqrt(5.0f)};
            uint32_t add_res = boundary ? 0u : 1u;
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:b_wo offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.attn_post_conv.offset atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:conv_attn[il] offset:0 atIndex:3];
            [enc setBuffer:b_ffn_inp offset:0 atIndex:4]; [enc setBuffer:b_inpSA offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6]; [enc setBytes:&add_res length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Pre-FFN Mix + optional Loop Control + Norm
        if (loop == nullptr) {
            encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset,
                      weightsBuf, L.ffn_norm.offset, b_ffn_x, n_blocks + 1, 1, B, 1);
        } else {
            encodeMix(enc, b_blocks, 0, b_ffn_inp, weightsBuf, L.ffn_res_query.offset,
                      nil, 0, b_mix_out, n_blocks + 1, 1, B, 0);
            encodeLoopCtrlMulti(enc, b_mix_out, b_msgs, 3 * stride_bd, *loop, 3, 1, true,
                                weightsBuf, L.ffn_norm.offset, 0, b_ffn_x, B);
        }

        encodeRouter(enc, L, B);

        // MoE Gate+Up+SiTU & Down+Reduce
        {
            MoeParams mp{D, FF_EXP, L.ffn_gate_up_scale.valid ? 1u : 0u, 4.0f, 25.0f};
            if (L.ffn_gate_up_exps.type == GGML_TYPE_NVFP4) {
                [enc setComputePipelineState:p_moe_gu_nvfp4];
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_gate_up_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_gate_up_scale.valid ? L.ffn_gate_up_scale.offset : 0) atIndex:1];
                [enc setBuffer:b_ffn_x offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_moe_h offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, 8, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                mp.has_scale = L.ffn_down_scale.valid ? 1u : 0u;
                [enc setComputePipelineState:p_moe_dn_nvfp4];
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:(L.ffn_down_scale.valid ? weightsBuf : b_dummy) offset:(L.ffn_down_scale.valid ? L.ffn_down_scale.offset : 0) atIndex:1];
                [enc setBuffer:b_moe_h offset:0 atIndex:2]; [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_top_w offset:0 atIndex:4]; [enc setBuffer:b_moe_y offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:p_moe_gu_bf16];
                [enc setBuffer:weightsBuf offset:L.ffn_gate_up_exps.offset atIndex:0];
                [enc setBuffer:b_ffn_x offset:0 atIndex:1]; [enc setBuffer:b_top_ids offset:0 atIndex:2];
                [enc setBuffer:b_moe_h offset:0 atIndex:3]; [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((FF_EXP + 3) / 4, 8, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_moe_dn_bf16];
                [enc setBuffer:weightsBuf offset:L.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:b_moe_h offset:0 atIndex:1]; [enc setBuffer:b_top_ids offset:0 atIndex:2];
                [enc setBuffer:b_top_w offset:0 atIndex:3]; [enc setBuffer:b_moe_y offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }

        // MoE Post-Conv + Residual
        {
            ConvParams cp{D, B, 0, 1, 1.0f / std::sqrt(5.0f)}; uint32_t add_res = 1u;
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:b_moe_y offset:0 atIndex:0]; [enc setBuffer:weightsBuf offset:L.ffn_post_conv.offset atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:conv_mlp[il] offset:0 atIndex:3];
            [enc setBuffer:b_cur offset:0 atIndex:4]; [enc setBuffer:b_ffn_inp offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6]; [enc setBytes:&add_res length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void forwardBatch(const int32_t* tokens, uint32_t B, int32_t* out_tokens, bool compute_logits = true) {
        std::memcpy(b_tokens.contents, tokens, B * sizeof(int32_t));
        const uint64_t stride_bd = uint64_t(B) * D * sizeof(float);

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
            for (uint32_t il = 0; il < CORE_START; ++il) encodeLayer(enc, il, il, B, n_blocks, nullptr);
            encodeCopy(enc, b_cur, 0, b_prelude, 0, B * D);
            const uint32_t pre_nb = n_blocks;

            for (uint32_t pass = 0; pass < N_PASSES; ++pass) {
                if (pass > 0) {
                    encodeCopy(enc, b_blocks, uint64_t(pre_nb + 1) * stride_bd, b_bank, 0, B * D);
                    encodeCopy(enc, b_cur, 0, b_bank_out, 0, B * D);
                    encodeCopy(enc, b_prelude, 0, b_cur, 0, B * D);
                    n_blocks = pre_nb;
                }
                for (uint32_t ip = CORE_START; ip < CORE_END; ++ip) {
                    uint32_t il = (pass == 0) ? ip : (N_PHYS + (pass - 1) * (CORE_END - CORE_START) + (ip - CORE_START));
                    if (pass == 0) encodeLayer(enc, il, ip, B, n_blocks, nullptr);
                    else {
                        const auto& lp = loops[ip - CORE_START];
                        encodeMix(enc, b_bank, 0, b_bank_out, lp.msg_query, 0, nil, 0, b_msgs, 2, 4, B, 0);
                        encodeLayer(enc, il, ip, B, n_blocks, &lp);
                    }
                }
            }
            for (uint32_t il = CORE_END; il < N_PHYS; ++il) encodeLayer(enc, il, il, B, n_blocks, nullptr);

            if (compute_logits) {
                encodeMix(enc, b_blocks, 0, b_cur, weightsBuf, output_res_query.offset,
                          weightsBuf, output_norm.offset, b_ffn_x, n_blocks + 1, 1, B, 1);
                uint32_t v_val = V_UNPAD, d_val = D, b_val = B, n_tgs = (V_UNPAD + 511) / 512;
                id<MTLComputePipelineState> lm_pso = (output_w.type == GGML_TYPE_Q4_0) ? p_lm_q4
                                                   : (output_w.type == GGML_TYPE_Q8_0) ? p_lm_q8 : p_lm_bf16;
                [enc setComputePipelineState:lm_pso];
                [enc setBuffer:weightsBuf offset:output_w.offset atIndex:0];
                [enc setBuffer:b_ffn_x offset:0 atIndex:1];
                [enc setBuffer:b_pval offset:0 atIndex:2];
                [enc setBuffer:b_pid offset:0 atIndex:3];
                [enc setBytes:&v_val length:4 atIndex:4]; [enc setBytes:&d_val length:4 atIndex:5]; [enc setBytes:&b_val length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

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
};

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <model.gguf> [--tokens t0,t1,...] [--gen N]\n", argv[0]); return 1; }
    std::string model_path = argv[1], metal_path = "engine/kernels.metal";
    std::vector<int32_t> prompt_tokens = {100887,150202,149878,152202,157242,152221,13};
    int n_gen = 64;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
        else if (a == "--gen" && i + 1 < argc) n_gen = std::stoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            prompt_tokens.clear(); std::stringstream ss(argv[++i]); std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) prompt_tokens.push_back(std::stoi(item));
        }
    }
    try {
        InklingMetal4Engine eng;
        eng.init(model_path, metal_path, 4096);
        eng.reset();
        int32_t dummy = 100, out = 0;
        eng.forwardBatch(&dummy, 1, &out, true);
        eng.forwardBatch(&out, 1, &out, true);

        eng.reset();
        auto tp0 = std::chrono::high_resolution_clock::now();
        int32_t next_tok = 0;
        for (size_t i = 0; i < prompt_tokens.size(); ) {
            uint32_t chunk = (uint32_t)std::min<size_t>(8, prompt_tokens.size() - i);
            bool last = (i + chunk == prompt_tokens.size());
            int32_t outs[8];
            eng.forwardBatch(prompt_tokens.data() + i, chunk, outs, last);
            if (last) next_tok = outs[chunk - 1];
            i += chunk;
        }
        auto tp1 = std::chrono::high_resolution_clock::now();

        std::vector<int32_t> generated = {next_tok};
        auto tg0 = std::chrono::high_resolution_clock::now();
        for (int g = 1; g < n_gen; ++g) {
            int32_t tok = generated.back(), nxt = 0;
            eng.forwardBatch(&tok, 1, &nxt, true);
            generated.push_back(nxt);
        }
        auto tg1 = std::chrono::high_resolution_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        printf("Prefill %zu tokens: %.2f ms (%.1f tok/s)\n", prompt_tokens.size(), pp_ms, prompt_tokens.size() / (pp_ms / 1000.0));
        printf("Decode  %d tokens: %.2f ms (%.2f ms/tok, %.2f tok/s)\n", n_gen - 1, tg_ms, tg_ms / (n_gen - 1), (n_gen - 1) / (tg_ms / 1000.0));
        printf("Generated token IDs:");
        for (size_t i = 0; i < std::min<size_t>(generated.size(), 24); ++i) printf(" %d", generated[i]);
        printf("\n");
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what()); return 1;
    }
    return 0;
}
