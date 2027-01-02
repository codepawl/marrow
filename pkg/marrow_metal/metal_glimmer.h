/*
 * Dedicated Apple Silicon Metal engine for Muse Glimmer 1.5 30B.
 * - Multi-span 16 KB zero-copy mmap -> newBufferWithBytesNoCopy
 * - AOT .metallib loader (build/marrow_metal_glimmer.metallib adjacent to exe)
 * - Exact op-for-op parity with Meta / llama.cpp muse-glimmer:
 *     * Weightless embedding RMSNorm (eps = rms_norm_eps)
 *     * Per-layer pre/post norms (post_norm_eps = 1e-8)
 *     * Interleaved RoPE on SWA layers only; NoPE on global layers
 *     * Hybrid KV cache: SWA FP16 ring buffer + global FP16 / fractional_q4 (gs=32)
 *     * GQA 16:1 attention + fused sigmoid output gate
 *     * logit_scale + final_logit_softcapping + 2-stage parallel argmax
 * - Single MTLCommandBuffer per decode/prefill step, zero intermediate CPU sync.
 */
#ifndef MARROW_METAL_GLIMMER_H
#define MARROW_METAL_GLIMMER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define GLM_MAX_SESSIONS 4
#define GLM_MAX_SPANS 16
#define GLM_MAX_LAYERS 128
#define GLM_PAGE_ALIGN 16384ULL
#define GLM_MAX_SPAN_BYTES (4ULL * 1024ULL * 1024ULL * 1024ULL)
#define GLM_SPAN_OVERLAP_BYTES (1ULL * 1024ULL * 1024ULL * 1024ULL)

/* Slot layout per layer:
 * 0=attn_norm, 1=post_attention_norm, 2=ffn_norm, 3=post_ffw_norm,
 * 4=attn_q_norm, 5=attn_k_norm, 6=attn_q, 7=attn_k, 8=attn_v,
 * 9=attn_gate, 10=attn_output, 11=ffn_gate, 12=ffn_up, 13=ffn_down
 */
#define GLM_GLOBAL_SLOTS 4
#define GLM_LAYER_SLOTS 14

typedef struct {
    int32_t span_idx;
    uint32_t ggml_type;
    uint64_t abs_off;   /* byte offset in file */
    uint64_t rel_off;   /* byte offset from span base */
    uint64_t byte_len;
    uint64_t rows;
    uint64_t cols;
} GlmWeightRef;

typedef struct {
    int active;
    char last_error[512];

    /* Config */
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t ff_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t vocab_size;
    uint32_t sliding_window;
    uint32_t swa_ring_len;
    uint32_t max_seq;
    uint32_t prefill_chunk;
    float rms_norm_eps;
    float post_norm_eps;
    float rope_theta;
    float logit_scale;
    float final_logit_softcap;
    int32_t act_quant;   /* 0 = none (float), 1 = int8 (Meta QAT) */
    int32_t kv_dtype;    /* 0 = fp16 all layers, 1 = hybrid (SWA fp16 + global q4 gs=32) */
    int32_t tied_lm_head;
    int32_t exact_lm_head; /* 0 = use 2-stage head1b if present, 1 = force full exact LM head */
    int32_t cpu_embed;       /* 1 = exclude token_embd from GPU spans, dequant via CPU mmap */
    int32_t cpu_head_refine; /* 1 = exclude output.weight from GPU spans, refine head1b on CPU */
    int32_t has_nax;
    uint8_t layer_is_swa[GLM_MAX_LAYERS];

    /* Zero-copy mmap */
    int fd;
    void *map_ptr;
    size_t map_len;
    uint64_t data_start;
    uint32_t n_spans;
    void *span_bufs[GLM_MAX_SPANS];       /* retained id<MTLBuffer> */
    uint64_t span_file_off[GLM_MAX_SPANS];
    uint64_t span_len[GLM_MAX_SPANS];
    void *residency_set_obj;              /* optional id<MTLResidencySet> on macOS 15+ */

    /* Weight table: 4 globals (0=embd, 1=out_norm, 2=output, 3=head1b) + n_layers * 14 */
    uint32_t n_weights;
    GlmWeightRef *weights;
    uint64_t weight_bytes;

    /* Per-layer KV cache (retained id<MTLBuffer>) */
    void *k_f16[GLM_MAX_LAYERS];
    void *v_f16[GLM_MAX_LAYERS];
    void *k_q4[GLM_MAX_LAYERS];
    void *k_sc[GLM_MAX_LAYERS];
    void *k_off[GLM_MAX_LAYERS];
    void *v_q4[GLM_MAX_LAYERS];
    void *v_sc[GLM_MAX_LAYERS];
    void *v_off[GLM_MAX_LAYERS];
    uint64_t kv_bytes;

    /* Scratch buffers for max chunk = prefill_chunk */
    void *buf_ids;
    void *buf_x;
    void *buf_h;
    void *buf_h16;       /* [(prefill_chunk + 64) * max_act_cols] half for NAX/stream4 */
    void *buf_hq;
    void *buf_hsc;
    void *buf_xblk_sum;
    void *buf_q;
    void *buf_k;
    void *buf_v;
    void *buf_gate;
    void *buf_attn;
    void *buf_attn_part;
    void *buf_y;
    void *buf_ff_g;
    void *buf_ff_u;
    void *buf_logits;
    void *buf_arg_val;
    void *buf_arg_idx;
    void *buf_cand_score;
    void *buf_cand_idx;
    void *buf_cand_logit;
    void *buf_out_tok;
    void *buf_dummy_q4;  /* 16-byte placeholder when binding unused KV slot */
    void *buf_dummy_f16;
    uint32_t arg_groups;
    uint32_t cand_per_tg;

    void *queue_obj;
    uint32_t pos;

    /* Telemetry */
    double mmap_ms;
    double metallib_ms;
    double pso_ms;
    uint64_t working_set_bytes;
    uint64_t allocated_bytes;

    /* DFlash-2 tap capture & multi-token verify */
    void *buf_taps;            /* [prefill_chunk * n_taps * hidden_size] floats */
    void *buf_verify_toks;     /* [prefill_chunk] u32 */
    void *buf_cand_idx_b;      /* [16 * arg_groups * cand_per_tg] u32 */
    void *buf_cand_logit_b;    /* [16 * arg_groups * cand_per_tg] f32 */
    void *buf_verify_logits;   /* [16 * vocab_size] f32 (allocated lazily on verify without head1b) */
    uint32_t n_taps;
    uint32_t tap_layers[8];
    int32_t capture_taps;
} GlmSession;

static GlmSession g_glm_sessions[GLM_MAX_SESSIONS];
static id<MTLLibrary> g_glm_lib = nil;
static id<MTLComputePipelineState> g_glm_pso_embed = nil;
static id<MTLComputePipelineState> g_glm_pso_rms = nil;
static id<MTLComputePipelineState> g_glm_pso_rms_blksum = nil;
static id<MTLComputePipelineState> g_glm_pso_post_pre_rms = nil;
static id<MTLComputePipelineState> g_glm_pso_qact = nil;
static id<MTLComputePipelineState> g_glm_pso_blksum = nil;
static id<MTLComputePipelineState> g_glm_pso_lin = nil;
static id<MTLComputePipelineState> g_glm_pso_lin_q4k_b = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_vec = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_qkvg = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_gu_sw = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_b8 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_nax16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_nax32 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_nax64 = nil;
static id<MTLComputePipelineState> g_glm_pso_act_to_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_swiglu_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_s4_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_nax64_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_nax32_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_reg16_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_qkvg64_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_qkvg32_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_qkvg16_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_gu64_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_gu32_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_g256_gu16_h16 = nil;
static id<MTLComputePipelineState> g_glm_pso_attn_nax = nil;
static id<MTLComputePipelineState> g_glm_pso_qk_kv = nil;
static id<MTLComputePipelineState> g_glm_pso_attn = nil;
static id<MTLComputePipelineState> g_glm_pso_attn_sh = nil;
static id<MTLComputePipelineState> g_glm_pso_attn_splitk = nil;
static id<MTLComputePipelineState> g_glm_pso_attn_reduce = nil;
static id<MTLComputePipelineState> g_glm_pso_swiglu = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_s1 = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_s1_xsh = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_ref = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_arg = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_s1_b = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_s1_b_nax = nil;
static id<MTLComputePipelineState> g_glm_pso_f32_to_f16 = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_ref_b = nil;
static id<MTLComputePipelineState> g_glm_pso_h1b_arg_b = nil;
static id<MTLComputePipelineState> g_glm_pso_copy_taps = nil;
static id<MTLComputePipelineState> g_glm_pso_arg1 = nil;
static id<MTLComputePipelineState> g_glm_pso_arg2 = nil;
static id<MTLComputePipelineState> g_glm_pso_df_conv = nil;
static id<MTLComputePipelineState> g_glm_pso_df_qk_neox = nil;
static id<MTLComputePipelineState> g_glm_pso_df_attn = nil;
static id<MTLComputePipelineState> g_glm_pso_df_attn_sh = nil;
static id<MTLComputePipelineState> g_glm_pso_df_f16 = nil;
static id<MTLComputePipelineState> g_glm_pso_df_f16_nax16 = nil;
static id<MTLComputePipelineState> g_glm_pso_add_inplace = nil;
static double g_glm_metallib_ms = 0.0;
static double g_glm_pso_ms = 0.0;
static int g_glm_pipelines_ready = 0;

static double glm_now_ms(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1.0e-6;
}

static void glm_set_err(GlmSession *s, const char *msg) {
    if (!s) return;
    snprintf(s->last_error, sizeof(s->last_error), "%s", msg ? msg : "unknown error");
}

static id<MTLBuffer> glm_b(void *p) { return (__bridge id<MTLBuffer>)p; }

static void glm_rel(void **pp) {
    if (*pp) {
        CFRelease(*pp);
        *pp = NULL;
    }
}

static id<MTLComputePipelineState> glm_make_pso(id<MTLLibrary> lib, NSString *name, char *err_buf, size_t err_cap) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        if (err_buf) snprintf(err_buf, err_cap, "missing Metal function %s", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        if (err_buf) snprintf(err_buf, err_cap, "PSO %s failed: %s", [name UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    return pso;
}

static int32_t glm_init_pipelines(char *err_buf, size_t err_cap) {
    if (g_glm_pipelines_ready) return 0;
    if (marrow_metal_init() != 0 || !g_device) {
        if (err_buf) snprintf(err_buf, err_cap, "Metal device init failed");
        return -1;
    }
    @autoreleasepool {
        double t0 = glm_now_ms();
        NSString *found_path = nil;
        const char *env_path = getenv("MARROW_GLIMMER_METALLIB");
        if (env_path && env_path[0] != '\0') {
            NSString *ep = [NSString stringWithUTF8String:env_path];
            if ([[NSFileManager defaultManager] fileExistsAtPath:ep]) found_path = ep;
        }
        if (!found_path) {
            char exe_path[2048];
            uint32_t sz = (uint32_t)sizeof(exe_path);
            if (_NSGetExecutablePath(exe_path, &sz) == 0) {
                NSString *dir = [[NSString stringWithUTF8String:exe_path] stringByDeletingLastPathComponent];
                NSString *cand1 = [dir stringByAppendingPathComponent:@"marrow_metal_glimmer.metallib"];
                NSString *cand2 = [[dir stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"build/marrow_metal_glimmer.metallib"];
                if ([[NSFileManager defaultManager] fileExistsAtPath:cand1]) found_path = cand1;
                else if ([[NSFileManager defaultManager] fileExistsAtPath:cand2]) found_path = cand2;
            }
        }
        if (!found_path) {
            NSString *cwd_cand = @"build/marrow_metal_glimmer.metallib";
            if ([[NSFileManager defaultManager] fileExistsAtPath:cwd_cand]) found_path = cwd_cand;
        }
        NSError *err = nil;
        if (found_path) {
            g_glm_lib = [g_device newLibraryWithURL:[NSURL fileURLWithPath:found_path] error:&err];
            if (!g_glm_lib) {
                if (err_buf) snprintf(err_buf, err_cap, "metallib load failed (%s): %s", [found_path UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
                return -2;
            }
        } else {
            if (err_buf) snprintf(err_buf, err_cap, "marrow_metal_glimmer.metallib not found (run tools/build_metal_glimmer.py or set MARROW_GLIMMER_METALLIB)");
            return -2;
        }
        double t1 = glm_now_ms();
        g_glm_metallib_ms = t1 - t0;

        g_glm_pso_embed      = glm_make_pso(g_glm_lib, @"glm_embed_norm", err_buf, err_cap);
        g_glm_pso_rms        = glm_make_pso(g_glm_lib, @"glm_rmsnorm_f32", err_buf, err_cap);
        g_glm_pso_rms_blksum = glm_make_pso(g_glm_lib, @"glm_rmsnorm_blksum_f32", err_buf, err_cap);
        g_glm_pso_post_pre_rms = glm_make_pso(g_glm_lib, @"glm_post_add_pre_rms_blksum", err_buf, err_cap);
        g_glm_pso_qact       = glm_make_pso(g_glm_lib, @"glm_quant_act_i8", err_buf, err_cap);
        g_glm_pso_blksum     = glm_make_pso(g_glm_lib, @"glm_block_sums", err_buf, err_cap);
        g_glm_pso_lin        = glm_make_pso(g_glm_lib, @"glm_linear_ggml", err_buf, err_cap);
        g_glm_pso_lin_q4k_b  = glm_make_pso(g_glm_lib, @"glm_linear_q4_k_batch", err_buf, err_cap);
        g_glm_pso_g256_vec   = glm_make_pso(g_glm_lib, @"glm_linear_q4_g256_vec", err_buf, err_cap);
        g_glm_pso_g256_qkvg  = glm_make_pso(g_glm_lib, @"glm_linear_q4_g256_qkvg_vec", err_buf, err_cap);
        g_glm_pso_g256_gu_sw = glm_make_pso(g_glm_lib, @"glm_linear_q4_g256_gate_up_swiglu_vec", err_buf, err_cap);
        g_glm_pso_g256_b8    = glm_make_pso(g_glm_lib, @"glm_linear_q4_g256_batch8", err_buf, err_cap);
        g_glm_pso_qk_kv      = glm_make_pso(g_glm_lib, @"glm_qk_norm_rope_kv", err_buf, err_cap);
        g_glm_pso_attn       = glm_make_pso(g_glm_lib, @"glm_gqa_attn_gated", err_buf, err_cap);
        g_glm_pso_attn_sh    = glm_make_pso(g_glm_lib, @"glm_gqa_attn_gated_shared", err_buf, err_cap);
        g_glm_pso_attn_splitk = glm_make_pso(g_glm_lib, @"glm_gqa_attn_gated_splitk", err_buf, err_cap);
        g_glm_pso_attn_reduce = glm_make_pso(g_glm_lib, @"glm_gqa_attn_gated_reduce", err_buf, err_cap);
        g_glm_pso_swiglu     = glm_make_pso(g_glm_lib, @"glm_swiglu_inplace", err_buf, err_cap);
        g_glm_pso_h1b_s1     = glm_make_pso(g_glm_lib, @"glm_lm_head_1bit_stage1", err_buf, err_cap);
        g_glm_pso_h1b_s1_xsh = glm_make_pso(g_glm_lib, @"glm_lm_head_1bit_stage1_xsh", err_buf, err_cap);
        g_glm_pso_f32_to_f16 = glm_make_pso(g_glm_lib, @"glm_f32_to_f16_pad", err_buf, err_cap);
        g_glm_pso_h1b_ref    = glm_make_pso(g_glm_lib, @"glm_lm_head_refine_g256", err_buf, err_cap);
        g_glm_pso_h1b_arg    = glm_make_pso(g_glm_lib, @"glm_lm_head_argmax_cands", err_buf, err_cap);
        g_glm_pso_h1b_s1_b   = glm_make_pso(g_glm_lib, @"glm_lm_head_1bit_stage1_batch", err_buf, err_cap);
        g_glm_pso_h1b_ref_b  = glm_make_pso(g_glm_lib, @"glm_lm_head_refine_g256_batch", err_buf, err_cap);
        g_glm_pso_h1b_arg_b  = glm_make_pso(g_glm_lib, @"glm_lm_head_argmax_batch", err_buf, err_cap);
        g_glm_pso_copy_taps  = glm_make_pso(g_glm_lib, @"glm_copy_taps", err_buf, err_cap);
        g_glm_pso_df_conv    = glm_make_pso(g_glm_lib, @"glm_dflash2_conv", err_buf, err_cap);
        g_glm_pso_df_qk_neox = glm_make_pso(g_glm_lib, @"glm_qk_norm_neox_rope_kv", err_buf, err_cap);
        g_glm_pso_df_attn    = glm_make_pso(g_glm_lib, @"glm_dflash_noncausal_attn", err_buf, err_cap);
        g_glm_pso_df_attn_sh = glm_make_pso(g_glm_lib, @"glm_dflash_noncausal_attn_shared", err_buf, err_cap);
        g_glm_pso_df_f16     = glm_make_pso(g_glm_lib, @"glm_linear_f16_batch", err_buf, err_cap);
        g_glm_pso_add_inplace = glm_make_pso(g_glm_lib, @"glm_add_inplace", err_buf, err_cap);
        g_glm_pso_arg1       = glm_make_pso(g_glm_lib, @"glm_argmax_stage1", err_buf, err_cap);
        g_glm_pso_arg2       = glm_make_pso(g_glm_lib, @"glm_argmax_stage2", err_buf, err_cap);
        g_glm_pso_act_to_h16 = glm_make_pso(g_glm_lib, @"glm_act_to_h16", err_buf, err_cap);
        g_glm_pso_swiglu_h16 = glm_make_pso(g_glm_lib, @"glm_swiglu_to_h16", err_buf, err_cap);
        g_glm_pso_g256_s4_h16 = glm_make_pso(g_glm_lib, @"glm_linear_q4_g256_stream4_h16", err_buf, err_cap);
        /* Optional Metal 4 NAX kernels (present only when compiled with -std=metal4.0) */
        id<MTLFunction> fn_n16 = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_16"];
        id<MTLFunction> fn_n32 = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_32"];
        id<MTLFunction> fn_n64 = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_64"];
        id<MTLFunction> fn_f16_n16 = [g_glm_lib newFunctionWithName:@"glm_linear_f16_nax_16"];
        id<MTLFunction> fn_h1b_nax = [g_glm_lib newFunctionWithName:@"glm_lm_head_1bit_stage1_batch_nax"];
        if (fn_n16) {
            NSError *nerr = nil;
            g_glm_pso_g256_nax16 = [g_device newComputePipelineStateWithFunction:fn_n16 error:&nerr];
        }
        if (fn_n32 && fn_n64) {
            NSError *nerr = nil;
            g_glm_pso_g256_nax32 = [g_device newComputePipelineStateWithFunction:fn_n32 error:&nerr];
            g_glm_pso_g256_nax64 = [g_device newComputePipelineStateWithFunction:fn_n64 error:&nerr];
        }
        {
            NSError *nerr = nil;
            id<MTLFunction> f;
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_64_h16"]))    g_glm_pso_g256_nax64_h16  = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_32_h16"]))    g_glm_pso_g256_nax32_h16  = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_reg16_h16"])) g_glm_pso_g256_reg16_h16  = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_qkvg_64_h16"]))    g_glm_pso_g256_qkvg64_h16 = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_qkvg_32_h16"]))    g_glm_pso_g256_qkvg32_h16 = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_qkvg_reg16_h16"])) g_glm_pso_g256_qkvg16_h16 = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_gu_64_h16"]))      g_glm_pso_g256_gu64_h16   = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_gu_32_h16"]))      g_glm_pso_g256_gu32_h16   = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_linear_q4_g256_nax_gu_reg16_h16"]))   g_glm_pso_g256_gu16_h16   = [g_device newComputePipelineStateWithFunction:f error:&nerr];
            if ((f = [g_glm_lib newFunctionWithName:@"glm_gqa_attn_gated_prefill_nax"]))        g_glm_pso_attn_nax        = [g_device newComputePipelineStateWithFunction:f error:&nerr];
        }
        if (fn_f16_n16) {
            NSError *nerr = nil;
            g_glm_pso_df_f16_nax16 = [g_device newComputePipelineStateWithFunction:fn_f16_n16 error:&nerr];
        }
        if (fn_h1b_nax) {
            NSError *nerr = nil;
            g_glm_pso_h1b_s1_b_nax = [g_device newComputePipelineStateWithFunction:fn_h1b_nax error:&nerr];
        }
        double t2 = glm_now_ms();
        g_glm_pso_ms = t2 - t1;

        if (!g_glm_pso_embed || !g_glm_pso_rms || !g_glm_pso_qact || !g_glm_pso_blksum ||
            !g_glm_pso_lin || !g_glm_pso_lin_q4k_b || !g_glm_pso_g256_vec || !g_glm_pso_g256_b8 ||
            !g_glm_pso_qk_kv || !g_glm_pso_attn || !g_glm_pso_attn_sh || !g_glm_pso_swiglu ||
            !g_glm_pso_h1b_s1 || !g_glm_pso_h1b_ref || !g_glm_pso_h1b_arg ||
            !g_glm_pso_arg1 || !g_glm_pso_arg2) {
            return -3;
        }
        g_glm_pipelines_ready = 1;
        return 0;
    }
}

static GlmSession *glm_get(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)GLM_MAX_SESSIONS) return NULL;
    GlmSession *s = &g_glm_sessions[handle - 1u];
    return s->active ? s : NULL;
}

static void *glm_alloc_buf(size_t bytes, uint64_t *acct) {
    if (bytes == 0) bytes = 16;
    id<MTLBuffer> b = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    if (acct) *acct += (uint64_t)bytes;
    return (void *)CFBridgingRetain(b);
}

static int32_t glm_open_mmap(GlmSession *s, const char *path, uint64_t data_start, uint64_t file_size) {
    double t0 = glm_now_ms();
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        glm_set_err(s, "open() failed on model file");
        return -10;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < file_size) {
        close(fd);
        glm_set_err(s, "fstat() failed or file shorter than expected");
        return -11;
    }
    size_t mlen = (size_t)st.st_size;
    /* MAP_SHARED maps read-only UBC pages directly into IOGPU without CoW shadow PTE overhead (-1.15s cold start, 0 swap). */
    void *ptr = mmap(NULL, mlen, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        glm_set_err(s, "mmap() failed");
        return -12;
    }
    /* Avoid blocking madvise(MADV_WILLNEED) stall during mmap open. */
    (void)madvise(ptr, mlen, MADV_NORMAL);
    s->fd = fd;
    s->map_ptr = ptr;
    s->map_len = mlen;
    s->data_start = data_start;
    s->n_spans = 0;
    s->mmap_ms = glm_now_ms() - t0;
    return 0;
}

static int32_t glm_find_span(GlmSession *s, uint64_t abs_off, uint64_t byte_len, int32_t *out_span, uint64_t *out_rel) {
    for (uint32_t i = 0; i < s->n_spans; ++i) {
        uint64_t start = s->span_file_off[i];
        uint64_t end = start + s->span_len[i];
        if (abs_off >= start && abs_off + byte_len <= end) {
            *out_span = (int32_t)i;
            *out_rel = abs_off - start;
            return 0;
        }
    }
    return -1;
}

static inline int glm_is_cpu_weight(const GlmSession *s, uint32_t i) {
    if (i == 0u && s->cpu_embed) return 1;
    if (i == 2u && s->cpu_head_refine) return 1;
    return 0;
}

static void glm_madvise_random_range(const void *map_ptr, size_t map_len, uint64_t off, uint64_t len) {
    if (!map_ptr || len == 0u) return;
    uint64_t pg_lo = off & ~(GLM_PAGE_ALIGN - 1ULL);
    uint64_t pg_hi = (off + len + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
    if (pg_hi > (uint64_t)map_len) pg_hi = (uint64_t)map_len & ~(GLM_PAGE_ALIGN - 1ULL);
    if (pg_hi > pg_lo) {
        (void)madvise((uint8_t *)map_ptr + pg_lo, (size_t)(pg_hi - pg_lo), MADV_RANDOM);
    }
}

static void glm_cpu_embed_q4_g256(
    const GlmSession *s, const uint32_t *toks, uint32_t seq_q, int apply_norm, float *out_f32
) {
    const GlmWeightRef *w = &s->weights[0];
    uint32_t dim = s->hidden_size;
    uint32_t nb = dim >> 8;
    uint64_t vocab = (uint64_t)s->vocab_size;
    const uint8_t *qs_base = (const uint8_t *)s->map_ptr + w->abs_off;
    const float *sc_base = (const float *)(qs_base + vocab * (uint64_t)nb * 128ULL);
    for (uint32_t t = 0; t < seq_q; ++t) {
        uint32_t r = toks[t];
        if (r >= s->vocab_size) r = 0u;
        float *dst = out_f32 + (size_t)t * (size_t)dim;
        /* Deduplicate consecutive identical tokens (e.g. DFlash-2's 15 identical mask tokens). */
        if (t > 0u) {
            uint32_t prev_r = toks[t - 1u];
            if (prev_r >= s->vocab_size) prev_r = 0u;
            if (r == prev_r) {
                memcpy(dst, out_f32 + (size_t)(t - 1u) * (size_t)dim, (size_t)dim * sizeof(float));
                continue;
            }
        }
        const uint8_t *rq = qs_base + (uint64_t)r * (uint64_t)nb * 128ULL;
        const float *rs = sc_base + (uint64_t)r * (uint64_t)nb * 2ULL;
        double sum_sq = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            float d = rs[b * 2u];
            float m = rs[b * 2u + 1u];
            const uint8_t *bq = rq + (size_t)b * 128u;
            float *bd = dst + (size_t)b * 256u;
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint8_t *gq = bq + g * 32u;
                float *gd_lo = bd + g * 64u;
                float *gd_hi = gd_lo + 32u;
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint8_t byte = gq[l];
                    float vlo = (float)(byte & 0xFu) * d - m;
                    float vhi = (float)(byte >> 4) * d - m;
                    gd_lo[l] = vlo;
                    gd_hi[l] = vhi;
                    sum_sq += (double)vlo * (double)vlo + (double)vhi * (double)vhi;
                }
            }
        }
        if (apply_norm) {
            float inv = 1.0f / sqrtf((float)(sum_sq / (double)dim) + s->rms_norm_eps);
            for (uint32_t c = 0; c < dim; ++c) dst[c] *= inv;
        }
    }
}

static inline float glm_cpu_dot_q4_g256_row(
    const uint8_t *rq, const float *rs, const float *x, const float *xblk, uint32_t nb
) {
    float acc = 0.0f;
#if defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *bq = rq + (size_t)b * 128u;
        const float *bx = x + (size_t)b * 256u;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint8_t *gq = bq + g * 32u;
            const float *gx_lo = bx + g * 64u;
            const float *gx_hi = gx_lo + 32u;
            for (uint32_t off = 0u; off < 32u; off += 16u) {
                uint8x16_t raw = vld1q_u8(gq + off);
                uint8x16_t qlo = vandq_u8(raw, mask_lo);
                uint8x16_t qhi = vshrq_n_u8(raw, 4);
                uint16x8_t lo01 = vmovl_u8(vget_low_u8(qlo));
                uint16x8_t lo23 = vmovl_u8(vget_high_u8(qlo));
                uint16x8_t hi01 = vmovl_u8(vget_low_u8(qhi));
                uint16x8_t hi23 = vmovl_u8(vget_high_u8(qhi));
                s0 = vfmaq_f32(s0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo01))), vld1q_f32(gx_lo + off + 0u));
                s1 = vfmaq_f32(s1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo01))), vld1q_f32(gx_lo + off + 4u));
                s2 = vfmaq_f32(s2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo23))), vld1q_f32(gx_lo + off + 8u));
                s3 = vfmaq_f32(s3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo23))), vld1q_f32(gx_lo + off + 12u));
                s0 = vfmaq_f32(s0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi01))), vld1q_f32(gx_hi + off + 0u));
                s1 = vfmaq_f32(s1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi01))), vld1q_f32(gx_hi + off + 4u));
                s2 = vfmaq_f32(s2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi23))), vld1q_f32(gx_hi + off + 8u));
                s3 = vfmaq_f32(s3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi23))), vld1q_f32(gx_hi + off + 12u));
            }
        }
        float fdot = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        acc += rs[b * 2u] * fdot - rs[b * 2u + 1u] * xblk[b];
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *bq = rq + (size_t)b * 128u;
        const float *bx = x + (size_t)b * 256u;
        float fdot = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint8_t *gq = bq + g * 32u;
            const float *gx_lo = bx + g * 64u;
            const float *gx_hi = gx_lo + 32u;
            for (uint32_t l = 0; l < 32u; ++l) {
                uint8_t byte = gq[l];
                fdot += (float)(byte & 0xFu) * gx_lo[l] + (float)(byte >> 4) * gx_hi[l];
            }
        }
        acc += rs[b * 2u] * fdot - rs[b * 2u + 1u] * xblk[b];
    }
#endif
    return acc;
}

static void glm_cpu_refine_q4_g256(
    const GlmSession *s, const float *x_f32, const uint32_t *cand_idx,
    uint32_t m, uint32_t n_cands, float out_scale, float softcap, float *out_logits
) {
    const GlmWeightRef *w = &s->weights[2];
    uint32_t dim = s->hidden_size;
    uint32_t nb = dim >> 8;
    uint64_t vocab = (uint64_t)s->vocab_size;
    const uint8_t *qs_base = (const uint8_t *)s->map_ptr + w->abs_off;
    const float *sc_base = (const float *)(qs_base + vocab * (uint64_t)nb * 128ULL);
    uint64_t row_q_bytes = (uint64_t)nb * 128ULL;
    uint64_t row_s_floats = (uint64_t)nb * 2ULL;

    float xblk_stack[16 * 32];
    float *xblk = (m * nb <= 16u * 32u) ? xblk_stack : (float *)malloc((size_t)m * (size_t)nb * sizeof(float));
    if (!xblk) return;
    for (uint32_t t = 0; t < m; ++t) {
        const float *xr = x_f32 + (size_t)t * (size_t)dim;
        float *br = xblk + (size_t)t * (size_t)nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float *xb = xr + (size_t)b * 256u;
            float sum = 0.0f;
            for (uint32_t i = 0; i < 256u; ++i) sum += xb[i];
            br[b] = sum;
        }
    }

    size_t total = (size_t)m * (size_t)n_cands;
    size_t chunk = 64u;
    size_t n_chunks = (total + chunk - 1u) / chunk;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ci_blk) {
        size_t start = ci_blk * chunk;
        size_t end = start + chunk;
        if (end > total) end = total;
        for (size_t idx = start; idx < end; ++idx) {
            uint32_t t = (uint32_t)(idx / n_cands);
            uint32_t r = cand_idx[idx];
            if (r >= s->vocab_size) {
                out_logits[idx] = -INFINITY;
                continue;
            }
            const float *xr = x_f32 + (size_t)t * (size_t)dim;
            const float *br = xblk + (size_t)t * (size_t)nb;
            float acc = glm_cpu_dot_q4_g256_row(
                qs_base + (uint64_t)r * row_q_bytes,
                sc_base + (uint64_t)r * row_s_floats,
                xr, br, nb
            ) * out_scale;
            if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);
            out_logits[idx] = acc;
        }
    });
    if (xblk != xblk_stack) free(xblk);
}

static void glm_cpu_full_logits_q4_g256(
    const GlmSession *s, const float *x_f32, float out_scale, float softcap, float *out_logits
) {
    const GlmWeightRef *w = &s->weights[2];
    uint32_t dim = s->hidden_size;
    uint32_t nb = dim >> 8;
    uint32_t vocab = s->vocab_size;
    const uint8_t *qs_base = (const uint8_t *)s->map_ptr + w->abs_off;
    const float *sc_base = (const float *)(qs_base + (uint64_t)vocab * (uint64_t)nb * 128ULL);
    uint64_t row_q_bytes = (uint64_t)nb * 128ULL;
    uint64_t row_s_floats = (uint64_t)nb * 2ULL;
    float xblk[64];
    const float *xblk_p = xblk;
    for (uint32_t b = 0; b < nb && b < 64u; ++b) {
        const float *xb = x_f32 + (size_t)b * 256u;
        float sum = 0.0f;
        for (uint32_t i = 0; i < 256u; ++i) sum += xb[i];
        xblk[b] = sum;
    }
    size_t chunk = 512u;
    size_t n_chunks = ((size_t)vocab + chunk - 1u) / chunk;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t blk) {
        size_t start = blk * chunk;
        size_t end = start + chunk;
        if (end > vocab) end = vocab;
        for (size_t r = start; r < end; ++r) {
            float acc = glm_cpu_dot_q4_g256_row(
                qs_base + (uint64_t)r * row_q_bytes,
                sc_base + (uint64_t)r * row_s_floats,
                x_f32, xblk_p, nb
            ) * out_scale;
            if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);
            out_logits[r] = acc;
        }
    });
}

static int32_t glm_build_exact_spans(GlmSession *s) {
    double t0 = glm_now_ms();
    uint64_t max_buf = (uint64_t)[g_device maxBufferLength];
    if (max_buf == 0u) max_buf = GLM_MAX_SPAN_BYTES;
    max_buf &= ~(GLM_PAGE_ALIGN - 1ULL);
    if (max_buf < GLM_PAGE_ALIGN) max_buf = GLM_PAGE_ALIGN;

    /* Find min/max covered byte offset and split strictly at page-aligned
     * boundaries outside every tensor (0 bytes overlap so macOS IOGPU only
     * counts the exact model weight size against recommendedMaxWorkingSetSize). */
    uint64_t lo = (uint64_t)s->map_len;
    uint64_t hi = 0u;
    for (uint32_t i = 0; i < s->n_weights; ++i) {
        if (s->weights[i].byte_len == 0u) continue;
        if (glm_is_cpu_weight(s, i)) {
            glm_madvise_random_range(s->map_ptr, s->map_len, s->weights[i].abs_off, s->weights[i].byte_len);
            continue;
        }
        if (s->weights[i].abs_off < lo) lo = s->weights[i].abs_off;
        uint64_t end = s->weights[i].abs_off + s->weights[i].byte_len;
        if (end > hi) hi = end;
    }
    if (hi == 0u || lo >= hi) {
        glm_set_err(s, "no valid tensor offsets to map");
        return -13;
    }

    uint64_t cur = lo & ~(GLM_PAGE_ALIGN - 1ULL);
    s->n_spans = 0;
    while (cur < hi) {
        if (s->n_spans >= GLM_MAX_SPANS) {
            glm_set_err(s, "model requires more than GLM_MAX_SPANS zero-copy buffers");
            return -13;
        }
        uint64_t limit = cur + max_buf;
        if (limit > hi) limit = hi;
        uint64_t span_end = limit;
        uint64_t next_cur = limit;
        if (limit < hi) {
            /* Prefer an exact 16KB tensor boundary (MRW1 v3 gives 0 overlap).
             * For 32B-aligned GGUFs where adjacent tensors share a 16KB page,
             * overlap ONLY the single crossing tensor (<<1 GiB) so total GPU
             * buffer length stays tightly below recommendedMaxWorkingSetSize. */
            uint64_t cross_lo = limit & ~(GLM_PAGE_ALIGN - 1ULL);
            uint64_t cross_hi = (limit + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
            int crossed = 0;
            for (uint32_t i = 0; i < s->n_weights; ++i) {
                if (s->weights[i].byte_len == 0u || glm_is_cpu_weight(s, i)) continue;
                uint64_t ts = s->weights[i].abs_off;
                uint64_t te = ts + s->weights[i].byte_len;
                if (ts < limit && te > limit) {
                    if (ts < cross_lo) cross_lo = ts;
                    if (te > cross_hi) cross_hi = te;
                    crossed = 1;
                }
            }
            if (crossed) {
                /* Put the crossing tensor in the NEXT span if it fits with cur <= floor(ts). */
                uint64_t cand_end = (cross_lo + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
                uint64_t cand_next = cross_lo & ~(GLM_PAGE_ALIGN - 1ULL);
                if (cand_next > cur) {
                    span_end = cand_end;
                    next_cur = cand_next;
                } else {
                    span_end = (cross_hi + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
                    next_cur = cross_hi & ~(GLM_PAGE_ALIGN - 1ULL);
                }
            } else {
                span_end = limit & ~(GLM_PAGE_ALIGN - 1ULL);
                next_cur = span_end;
            }
        }
        uint64_t raw_len = span_end - cur;
        uint64_t nocopy_len = (raw_len + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
        id<MTLBuffer> mb = [g_device newBufferWithBytesNoCopy:((uint8_t *)s->map_ptr + cur)
                                                       length:(size_t)nocopy_len
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        if (!mb) {
            glm_set_err(s, "Metal newBufferWithBytesNoCopy failed on exact span");
            return -14;
        }
        s->span_bufs[s->n_spans] = (void *)CFBridgingRetain(mb);
        s->span_file_off[s->n_spans] = cur;
        s->span_len[s->n_spans] = raw_len;
        s->n_spans++;
        if (limit >= hi) break;
        cur = next_cur;
    }

    for (uint32_t i = 0; i < s->n_weights; ++i) {
        if (s->weights[i].byte_len == 0u || glm_is_cpu_weight(s, i)) continue;
        int32_t sp = -1;
        uint64_t rel = 0;
        if (glm_find_span(s, s->weights[i].abs_off, s->weights[i].byte_len, &sp, &rel) != 0) {
            glm_set_err(s, "weight does not fit in any zero-copy span");
            return -15;
        }
        s->weights[i].span_idx = sp;
        s->weights[i].rel_off = rel;
    }
    s->mmap_ms += glm_now_ms() - t0;
    return 0;
}

static uint64_t glm_ggml_row_bytes(uint32_t ggml_type, uint64_t cols) {
    switch (ggml_type) {
        case 0u:   return cols * 4u;
        case 1u:   return cols * 2u;
        case 8u:   return (cols % 32u == 0u) ? (cols / 32u) * 34u : 0u;
        case 12u:  return (cols % 256u == 0u) ? (cols / 256u) * 144u : 0u;
        case 14u:  return (cols % 256u == 0u) ? (cols / 256u) * 210u : 0u;
        case 100u: return (cols % 256u == 0u) ? (cols / 256u) * 136u : 0u;
        case 101u: return (cols % 256u == 0u) ? (cols / 256u) * 32u : 0u;
        default:   return 0u;
    }
}

static int glm_is_supported_weight_type(uint64_t slot_idx, uint32_t ggml_type) {
    if (slot_idx == 3u) return ggml_type == 101u;
    int is_norm = (slot_idx == 1u);
    if (slot_idx >= GLM_GLOBAL_SLOTS) {
        uint64_t local = (slot_idx - GLM_GLOBAL_SLOTS) % GLM_LAYER_SLOTS;
        if (local <= 5u) is_norm = 1;
    }
    if (is_norm) return ggml_type == 0u;
    return ggml_type == 0u || ggml_type == 1u || ggml_type == 8u
        || ggml_type == 12u || ggml_type == 14u || ggml_type == 100u;
}

void marrow_run_glimmer_close(uint64_t handle) {
    GlmSession *s = glm_get(handle);
    if (!s) return;
    @autoreleasepool {
        if (s->residency_set_obj && s->queue_obj) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (__bridge id<MTLResidencySet>)s->residency_set_obj;
                id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)s->queue_obj;
                [q removeResidencySet:rset];
                [rset endResidency];
            }
        }
        glm_rel(&s->residency_set_obj);
        for (uint32_t l = 0; l < GLM_MAX_LAYERS; ++l) {
            glm_rel(&s->k_f16[l]); glm_rel(&s->v_f16[l]);
            glm_rel(&s->k_q4[l]);  glm_rel(&s->k_sc[l]);  glm_rel(&s->k_off[l]);
            glm_rel(&s->v_q4[l]);  glm_rel(&s->v_sc[l]);  glm_rel(&s->v_off[l]);
        }
        glm_rel(&s->buf_ids); glm_rel(&s->buf_x); glm_rel(&s->buf_h); glm_rel(&s->buf_h16);
        glm_rel(&s->buf_hq);  glm_rel(&s->buf_hsc); glm_rel(&s->buf_xblk_sum);
        glm_rel(&s->buf_q);   glm_rel(&s->buf_k); glm_rel(&s->buf_v);
        glm_rel(&s->buf_gate); glm_rel(&s->buf_attn); glm_rel(&s->buf_attn_part); glm_rel(&s->buf_y);
        glm_rel(&s->buf_ff_g); glm_rel(&s->buf_ff_u);
        glm_rel(&s->buf_logits); glm_rel(&s->buf_arg_val);
        glm_rel(&s->buf_arg_idx); glm_rel(&s->buf_cand_score);
        glm_rel(&s->buf_cand_idx); glm_rel(&s->buf_cand_logit);
        glm_rel(&s->buf_taps); glm_rel(&s->buf_verify_toks);
        glm_rel(&s->buf_cand_idx_b); glm_rel(&s->buf_cand_logit_b);
        glm_rel(&s->buf_verify_logits);
        glm_rel(&s->buf_out_tok);
        glm_rel(&s->buf_dummy_q4); glm_rel(&s->buf_dummy_f16);
        glm_rel(&s->queue_obj);
        for (uint32_t i = 0; i < s->n_spans; ++i) {
            glm_rel(&s->span_bufs[i]);
        }
        if (s->map_ptr && s->map_ptr != MAP_FAILED) {
            munmap(s->map_ptr, s->map_len);
        }
        if (s->fd >= 0) close(s->fd);
        free(s->weights);
        memset(s, 0, sizeof(*s));
        s->fd = -1;
    }
}

int32_t marrow_run_glimmer_create(
    const uint8_t *path_ptr, uint64_t path_len,
    uint64_t data_start, uint64_t file_size,
    const uint32_t *u_cfg, uint64_t u_cfg_len,   /* 12 u32s */
    const float *f_cfg, uint64_t f_cfg_len,      /* 4 f32s */
    const uint8_t *is_swa, uint64_t is_swa_len,
    int32_t act_quant, int32_t kv_dtype,
    uint64_t *out_handle
) {
    if (!out_handle || !path_ptr || path_len == 0 || path_len >= 2048 || u_cfg_len < 12 || f_cfg_len < 4) {
        return -1;
    }
    char path[2048];
    memcpy(path, path_ptr, (size_t)path_len);
    path[path_len] = '\0';

    char perr[512] = {0};
    int32_t prc = glm_init_pipelines(perr, sizeof(perr));
    if (prc != 0) {
        fprintf(stderr, "glimmer init error: %s\n", perr);
        return prc;
    }

    int slot = -1;
    for (int i = 0; i < GLM_MAX_SESSIONS; ++i) {
        if (!g_glm_sessions[i].active) { slot = i; break; }
    }
    if (slot < 0) return -4;

    GlmSession *s = &g_glm_sessions[slot];
    memset(s, 0, sizeof(*s));
    s->active = 1;
    s->fd = -1;
    s->n_layers       = u_cfg[0];
    s->hidden_size    = u_cfg[1];
    s->ff_dim         = u_cfg[2];
    s->n_heads        = u_cfg[3];
    s->n_kv_heads     = u_cfg[4];
    s->head_dim       = u_cfg[5];
    s->rope_dim       = u_cfg[6];
    s->vocab_size     = u_cfg[7];
    s->sliding_window = u_cfg[8];
    s->max_seq        = u_cfg[9];
    s->prefill_chunk  = u_cfg[10];
    s->tied_lm_head   = (int32_t)u_cfg[11];
    s->rms_norm_eps        = f_cfg[0];
    s->post_norm_eps       = f_cfg[1];
    s->rope_theta          = f_cfg[2];
    s->logit_scale         = f_cfg[3];
    s->final_logit_softcap = (f_cfg_len >= 5) ? f_cfg[4] : 0.0f;
    s->act_quant = act_quant ? 1 : 0;
    s->kv_dtype  = kv_dtype ? 1 : 0;
    s->metallib_ms = g_glm_metallib_ms;
    s->pso_ms = g_glm_pso_ms;
    s->working_set_bytes = (uint64_t)[g_device recommendedMaxWorkingSetSize];

    if (s->n_layers == 0 || s->n_layers > GLM_MAX_LAYERS || s->max_seq == 0 || s->prefill_chunk == 0) {
        marrow_run_glimmer_close((uint64_t)(slot + 1));
        return -5;
    }
    if (s->prefill_chunk > 512u) s->prefill_chunk = 512u;
    for (uint32_t l = 0; l < s->n_layers; ++l) {
        s->layer_is_swa[l] = (l < is_swa_len) ? (is_swa[l] ? 1u : 0u) : ((l % 4u != 3u) ? 1u : 0u);
    }

    s->n_weights = GLM_GLOBAL_SLOTS + s->n_layers * GLM_LAYER_SLOTS;
    s->has_nax = (g_glm_pso_g256_nax32 != nil && g_glm_pso_g256_nax64 != nil) ? 1 : 0;
    s->exact_lm_head = (getenv("MARROW_GLIMMER_EXACT_HEAD") && getenv("MARROW_GLIMMER_EXACT_HEAD")[0] == '1') ? 1 : 0;
    s->weights = (GlmWeightRef *)calloc(s->n_weights, sizeof(GlmWeightRef));
    if (!s->weights) {
        marrow_run_glimmer_close((uint64_t)(slot + 1));
        return -6;
    }
    for (uint32_t i = 0; i < s->n_weights; ++i) s->weights[i].span_idx = -1;

    int32_t mrc = glm_open_mmap(s, path, data_start, file_size);
    if (mrc != 0) {
        fprintf(stderr, "glimmer mmap error: %s\n", s->last_error);
        marrow_run_glimmer_close((uint64_t)(slot + 1));
        return mrc;
    }

    @autoreleasepool {
        id<MTLCommandQueue> q = [g_device newCommandQueue];
        if (!q) {
            marrow_run_glimmer_close((uint64_t)(slot + 1));
            return -7;
        }
        s->queue_obj = (void *)CFBridgingRetain(q);
    }
    *out_handle = (uint64_t)(slot + 1);
    return 0;
}

int32_t marrow_run_glimmer_bind_weight(
    uint64_t handle, uint64_t slot_idx, uint32_t ggml_type,
    uint64_t abs_offset, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    GlmSession *s = glm_get(handle);
    if (!s || slot_idx >= s->n_weights || byte_len == 0u) return -1;
    if (abs_offset + byte_len > (uint64_t)s->map_len) {
        glm_set_err(s, "weight range exceeds mapped file size");
        return -2;
    }
    if (!glm_is_supported_weight_type(slot_idx, ggml_type)) {
        char msg[128];
        snprintf(msg, sizeof(msg), "unsupported ggml_type %u for Glimmer slot %llu", ggml_type, (unsigned long long)slot_idx);
        glm_set_err(s, msg);
        return -3;
    }
    uint64_t rb = glm_ggml_row_bytes(ggml_type, cols);
    if (rb == 0u || rows == 0u || (rows * rb) > byte_len) {
        glm_set_err(s, "weight byte_len smaller than required row stride");
        return -4;
    }
    GlmWeightRef *w = &s->weights[slot_idx];
    w->span_idx = -1;
    w->ggml_type = ggml_type;
    w->abs_off = abs_offset;
    w->rel_off = 0u;
    w->byte_len = byte_len;
    w->rows = rows;
    w->cols = cols;
    s->weight_bytes += byte_len;
    return 0;
}

int32_t marrow_run_glimmer_finalize(uint64_t handle) {
    GlmSession *s = glm_get(handle);
    if (!s) return -1;
    /* Check all required weights are bound (output.weight may be tied; slot 3 output.head1b is optional). */
    for (uint32_t i = 0; i < s->n_weights; ++i) {
        if (i == 2u && s->tied_lm_head && s->weights[i].byte_len == 0u) continue;
        if (i == 3u && s->weights[i].byte_len == 0u) continue;
        if (s->weights[i].byte_len == 0u) {
            char msg[128];
            snprintf(msg, sizeof(msg), "missing bound weight slot %u", i);
            glm_set_err(s, msg);
            return -2;
        }
    }
    @autoreleasepool {
        /* Exclude giant vocabulary tables from Metal GPU spans (-1.43 GB wired RAM on 24 GB Macs).
         * Keep token_embd on GPU whenever LM head is tied so GPU LM-head kernels have a valid span. */
        s->cpu_embed = (!s->tied_lm_head && s->weights[0].ggml_type == 100u && (s->hidden_size % 256u) == 0u) ? 1 : 0;
        s->cpu_head_refine = (!s->exact_lm_head && s->weights[3].byte_len > 0u &&
                              s->weights[2].byte_len > 0u && s->weights[2].ggml_type == 100u &&
                              (s->hidden_size % 256u) == 0u) ? 1 : 0;
        int32_t src = glm_build_exact_spans(s);
        if (src != 0) return src;
        const GlmWeightRef *w_lm_chk = (s->weights[2].byte_len > 0u) ? &s->weights[2] : &s->weights[0];
        if (!s->cpu_head_refine && w_lm_chk->span_idx < 0) {
            glm_set_err(s, "LM head weight has no GPU span");
            return -16;
        }
        uint64_t kv_dim = (uint64_t)s->n_kv_heads * (uint64_t)s->head_dim;
        uint64_t q_dim  = (uint64_t)s->n_heads * (uint64_t)s->head_dim;
        uint64_t ch     = (uint64_t)s->prefill_chunk;
        uint32_t swa_pad = (s->prefill_chunk > 16u) ? s->prefill_chunk : 16u;
        s->swa_ring_len = s->sliding_window + swa_pad;
        uint64_t max_act_cols = s->ff_dim > s->hidden_size ? s->ff_dim : s->hidden_size;
        if (q_dim > max_act_cols) max_act_cols = q_dim;

        s->kv_bytes = 0;
        for (uint32_t l = 0; l < s->n_layers; ++l) {
            if (s->layer_is_swa[l] || s->kv_dtype == 0) {
                uint64_t len_tok = s->layer_is_swa[l] ? (uint64_t)s->swa_ring_len : (uint64_t)s->max_seq;
                size_t bytes = (size_t)(len_tok * kv_dim * sizeof(uint16_t));
                s->k_f16[l] = glm_alloc_buf(bytes, &s->kv_bytes);
                s->v_f16[l] = glm_alloc_buf(bytes, &s->kv_bytes);
                if (!s->k_f16[l] || !s->v_f16[l]) return -3;
            } else {
                uint64_t n_grp = (uint64_t)(s->head_dim >> 5);
                uint64_t tot_grp = (uint64_t)s->max_seq * (uint64_t)s->n_kv_heads * n_grp;
                s->k_q4[l]  = glm_alloc_buf((size_t)(tot_grp * 16u), &s->kv_bytes);
                s->k_sc[l]  = glm_alloc_buf((size_t)(tot_grp * 2u), &s->kv_bytes);
                s->k_off[l] = glm_alloc_buf((size_t)(tot_grp * 2u), &s->kv_bytes);
                s->v_q4[l]  = glm_alloc_buf((size_t)(tot_grp * 16u), &s->kv_bytes);
                s->v_sc[l]  = glm_alloc_buf((size_t)(tot_grp * 2u), &s->kv_bytes);
                s->v_off[l] = glm_alloc_buf((size_t)(tot_grp * 2u), &s->kv_bytes);
                if (!s->k_q4[l] || !s->k_sc[l] || !s->k_off[l] || !s->v_q4[l] || !s->v_sc[l] || !s->v_off[l]) return -3;
            }
        }

        s->buf_ids       = glm_alloc_buf((size_t)(ch * sizeof(uint32_t)), NULL);
        s->buf_x         = glm_alloc_buf((size_t)(ch * s->hidden_size * sizeof(float)), NULL);
        s->buf_h         = glm_alloc_buf((size_t)(ch * s->hidden_size * sizeof(float)), NULL);
        s->buf_h16       = glm_alloc_buf((size_t)((ch + 64u) * max_act_cols * sizeof(uint16_t)), NULL);
        uint64_t hq_bytes = ch * max_act_cols;
        uint64_t min_hq_f16 = 16ULL * max_act_cols * sizeof(uint16_t);
        if (hq_bytes < min_hq_f16) hq_bytes = min_hq_f16;
        s->buf_hq        = glm_alloc_buf((size_t)hq_bytes, NULL);
        s->buf_hsc       = glm_alloc_buf((size_t)(ch * sizeof(float)), NULL);
        s->buf_xblk_sum  = glm_alloc_buf((size_t)(ch * ((max_act_cols + 255u) / 256u) * sizeof(float)), NULL);
        s->buf_q         = glm_alloc_buf((size_t)(ch * q_dim * sizeof(float)), NULL);
        s->buf_k         = glm_alloc_buf((size_t)(ch * kv_dim * sizeof(float)), NULL);
        s->buf_v         = glm_alloc_buf((size_t)(ch * kv_dim * sizeof(float)), NULL);
        s->buf_gate      = glm_alloc_buf((size_t)(ch * q_dim * sizeof(float)), NULL);
        s->buf_attn      = glm_alloc_buf((size_t)(ch * q_dim * sizeof(float)), NULL);
        s->buf_attn_part = glm_alloc_buf((size_t)(256u * (uint64_t)s->n_heads * 132u * sizeof(float)), NULL);
        s->buf_y         = glm_alloc_buf((size_t)(ch * s->hidden_size * sizeof(float)), NULL);
        s->buf_ff_g      = glm_alloc_buf((size_t)(ch * s->ff_dim * sizeof(float)), NULL);
        s->buf_ff_u      = glm_alloc_buf((size_t)(ch * s->ff_dim * sizeof(float)), NULL);
        s->buf_logits    = glm_alloc_buf((size_t)((uint64_t)s->vocab_size * sizeof(float)), NULL);
        s->arg_groups    = (s->vocab_size + 1023u) / 1024u;
        s->cand_per_tg   = 4u;
        uint32_t n_cands = s->arg_groups * s->cand_per_tg;
        s->buf_arg_val   = glm_alloc_buf((size_t)(s->arg_groups * sizeof(float)), NULL);
        s->buf_arg_idx   = glm_alloc_buf((size_t)(s->arg_groups * sizeof(uint32_t)), NULL);
        s->buf_cand_score = glm_alloc_buf((size_t)(n_cands * sizeof(int32_t)), NULL);
        s->buf_cand_idx   = glm_alloc_buf((size_t)(n_cands * sizeof(uint32_t)), NULL);
        s->buf_cand_logit = glm_alloc_buf((size_t)(n_cands * sizeof(float)), NULL);
        s->buf_cand_idx_b   = glm_alloc_buf((size_t)(16u * n_cands * sizeof(uint32_t)), NULL);
        s->buf_cand_logit_b = glm_alloc_buf((size_t)(16u * n_cands * sizeof(float)), NULL);
        s->buf_verify_toks  = glm_alloc_buf((size_t)(ch * sizeof(uint32_t)), NULL);
        s->buf_out_tok   = glm_alloc_buf(sizeof(uint32_t), NULL);
        s->buf_dummy_q4  = glm_alloc_buf(16, NULL);
        s->buf_dummy_f16 = glm_alloc_buf(16, NULL);

        if (!s->buf_ids || !s->buf_x || !s->buf_h || !s->buf_h16 || !s->buf_hq || !s->buf_hsc || !s->buf_xblk_sum ||
            !s->buf_q || !s->buf_k || !s->buf_v || !s->buf_gate || !s->buf_attn || !s->buf_attn_part ||
            !s->buf_y || !s->buf_ff_g || !s->buf_ff_u || !s->buf_logits ||
            !s->buf_arg_val || !s->buf_arg_idx || !s->buf_cand_score || !s->buf_cand_idx || !s->buf_cand_logit ||
            !s->buf_out_tok || !s->buf_dummy_q4 || !s->buf_dummy_f16) {
            return -4;
        }
        /* Pin zero-copy weight spans + KV cache via MTLResidencySet only when explicitly requested
         * (forcing requestResidency on 24 GB Macs under swap pressure blocks load for ~6s). */
        const char *pin_env = getenv("MARROW_GLIMMER_PIN_RESIDENCY");
        if (pin_env && pin_env[0] == '1') {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.label = @"marrow.glimmer";
                rdesc.initialCapacity = (NSUInteger)(s->n_spans + s->n_layers * 6u + 4u);
                NSError *rerr = nil;
                id<MTLResidencySet> rset = [g_device newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rset) {
                    for (uint32_t i = 0; i < s->n_spans; ++i) {
                        if (s->span_bufs[i]) [rset addAllocation:glm_b(s->span_bufs[i])];
                    }
                    for (uint32_t l = 0; l < s->n_layers; ++l) {
                        if (s->k_f16[l]) [rset addAllocation:glm_b(s->k_f16[l])];
                        if (s->v_f16[l]) [rset addAllocation:glm_b(s->v_f16[l])];
                        if (s->k_q4[l])  [rset addAllocation:glm_b(s->k_q4[l])];
                        if (s->k_sc[l])  [rset addAllocation:glm_b(s->k_sc[l])];
                        if (s->k_off[l]) [rset addAllocation:glm_b(s->k_off[l])];
                        if (s->v_q4[l])  [rset addAllocation:glm_b(s->v_q4[l])];
                        if (s->v_sc[l])  [rset addAllocation:glm_b(s->v_sc[l])];
                        if (s->v_off[l]) [rset addAllocation:glm_b(s->v_off[l])];
                    }
                    [rset commit];
                    [rset requestResidency];
                    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)s->queue_obj;
                    [q addResidencySet:rset];
                    s->residency_set_obj = (void *)CFBridgingRetain(rset);
                }
            }
        }
        s->allocated_bytes = (uint64_t)[g_device currentAllocatedSize];
    }
    return 0;
}

static void glm_enc_blksum(
    id<MTLComputeCommandEncoder> e, GlmSession *s,
    id<MTLBuffer> x_f32, id<MTLBuffer> x_q, uint32_t m, uint32_t k
) {
    struct { uint32_t m, k, act_quant, _pad; } bp = { m, k, (uint32_t)s->act_quant, 0u };
    uint32_t nb = k >> 8;
    [e setComputePipelineState:g_glm_pso_blksum];
    [e setBuffer:x_f32 offset:0 atIndex:0];
    [e setBuffer:x_q offset:0 atIndex:1];
    [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:2];
    [e setBytes:&bp length:sizeof(bp) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nb + 7u) / 8u), (NSUInteger)m, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void glm_enc_act_to_h16(
    id<MTLComputeCommandEncoder> e,
    id<MTLBuffer> x_f32, id<MTLBuffer> x_q, id<MTLBuffer> x_sc, id<MTLBuffer> y_h16,
    uint32_t m, uint32_t k, uint32_t act_quant
) {
    uint32_t m_pad = (m >= 25u) ? ((m + 63u) & ~63u) : m;
    struct { uint32_t m, m_pad, k, act_quant; } p = { m, m_pad, k, act_quant };
    [e setComputePipelineState:g_glm_pso_act_to_h16];
    [e setBuffer:x_f32 offset:0 atIndex:0];
    [e setBuffer:x_q offset:0 atIndex:1];
    [e setBuffer:x_sc offset:0 atIndex:2];
    [e setBuffer:y_h16 offset:0 atIndex:3];
    [e setBytes:&p length:sizeof(p) atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)(k >> 2), (NSUInteger)m_pad, 1)
 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int glm_can_use_h16_g256(const GlmWeightRef *w, uint32_t m, uint32_t k) {
    if (w->ggml_type != 100u || m < 2u || (k & 255u) != 0u || !g_glm_pso_act_to_h16) return 0;
    if (m >= 49u && g_glm_pso_g256_nax64_h16) return 1;
    if (m >= 25u && g_glm_pso_g256_nax32_h16) return 1;
    if (m >= 5u  && g_glm_pso_g256_reg16_h16) return 1;
    if (m <= 4u  && g_glm_pso_g256_s4_h16)    return 1;
    return 0;
}

static void glm_enc_linear_h16(
    id<MTLComputeCommandEncoder> e, GlmSession *s,
    const GlmWeightRef *w, id<MTLBuffer> x_h16,
    id<MTLBuffer> y, uint32_t m, uint32_t n, uint32_t k,
    float out_scale, float softcap
) {
    struct {
        uint64_t w_off;
        uint32_t ggml_type, m, n, k, act_quant;
        float out_scale, softcap;
        uint32_t _pad;
    } p = { w->rel_off, w->ggml_type, m, n, k, (uint32_t)s->act_quant, out_scale, softcap, 0u };
    id<MTLBuffer> wb = glm_b(s->span_bufs[w->span_idx]);
    if (m >= 49u && g_glm_pso_g256_nax64_h16) {
        [e setComputePipelineState:g_glm_pso_g256_nax64_h16];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_h16 offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 63u) / 64u), (NSUInteger)((n + 63u) / 64u), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (m >= 25u && g_glm_pso_g256_nax32_h16) {
        [e setComputePipelineState:g_glm_pso_g256_nax32_h16];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_h16 offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 31u) / 32u), (NSUInteger)((n + 63u) / 64u), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (m >= 5u && g_glm_pso_g256_reg16_h16) {
        [e setComputePipelineState:g_glm_pso_g256_reg16_h16];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_h16 offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 15u) / 16u), (NSUInteger)((n + 63u) / 64u), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [e setComputePipelineState:g_glm_pso_g256_s4_h16];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_h16 offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 3u) / 4u), (NSUInteger)((n + 7u) / 8u), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void glm_enc_linear(
    id<MTLComputeCommandEncoder> e, GlmSession *s,
    const GlmWeightRef *w, id<MTLBuffer> x_f32, id<MTLBuffer> x_q, id<MTLBuffer> x_sc,
    id<MTLBuffer> y, uint32_t m, uint32_t n, uint32_t k,
    float out_scale, float softcap
) {
    if (glm_can_use_h16_g256(w, m, k)) {
        id<MTLBuffer> bh16 = glm_b(s->buf_h16);
        glm_enc_act_to_h16(e, x_f32, x_q, x_sc, bh16, m, k, (uint32_t)s->act_quant);
        glm_enc_linear_h16(e, s, w, bh16, y, m, n, k, out_scale, softcap);
        return;
    }
    struct {
        uint64_t w_off;
        uint32_t ggml_type, m, n, k, act_quant;
        float out_scale, softcap;
        uint32_t _pad;
    } p = { w->rel_off, w->ggml_type, m, n, k, (uint32_t)s->act_quant, out_scale, softcap, 0u };

    if (w->ggml_type == 100u) {
        if (m >= 64u && g_glm_pso_g256_nax64 && (k % 64u) == 0u) {
            [e setComputePipelineState:g_glm_pso_g256_nax64];
            [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
            [e setBuffer:x_f32 offset:0 atIndex:1];
            [e setBuffer:x_q offset:0 atIndex:2];
            [e setBuffer:x_sc offset:0 atIndex:3];
            [e setBuffer:y offset:0 atIndex:4];
            [e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)((m + 63u) / 64u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (m >= 32u && g_glm_pso_g256_nax32 && (k % 64u) == 0u) {
            [e setComputePipelineState:g_glm_pso_g256_nax32];
            [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
            [e setBuffer:x_f32 offset:0 atIndex:1];
            [e setBuffer:x_q offset:0 atIndex:2];
            [e setBuffer:x_sc offset:0 atIndex:3];
            [e setBuffer:y offset:0 atIndex:4];
            [e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)((m + 31u) / 32u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (m >= 9u && g_glm_pso_g256_nax16 && (k % 64u) == 0u) {
            [e setComputePipelineState:g_glm_pso_g256_nax16];
            [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
            [e setBuffer:x_f32 offset:0 atIndex:1];
            [e setBuffer:x_q offset:0 atIndex:2];
            [e setBuffer:x_sc offset:0 atIndex:3];
            [e setBuffer:y offset:0 atIndex:4];
            [e setBytes:&p length:sizeof(p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)((m + 15u) / 16u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (m > 1u) {
            [e setComputePipelineState:g_glm_pso_g256_b8];
            [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
            [e setBuffer:x_f32 offset:0 atIndex:1];
            [e setBuffer:x_q offset:0 atIndex:2];
            [e setBuffer:x_sc offset:0 atIndex:3];
            [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:4];
            [e setBuffer:y offset:0 atIndex:5];
            [e setBytes:&p length:sizeof(p) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)((m + 7u) / 8u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e setComputePipelineState:g_glm_pso_g256_vec];
            [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
            [e setBuffer:x_f32 offset:0 atIndex:1];
            [e setBuffer:x_q offset:0 atIndex:2];
            [e setBuffer:x_sc offset:0 atIndex:3];
            [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:4];
            [e setBuffer:y offset:0 atIndex:5];
            [e setBytes:&p length:sizeof(p) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 7u) / 8u), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    if (w->ggml_type == 12u && m > 1u) {
        [e setComputePipelineState:g_glm_pso_lin_q4k_b];
        [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:x_q offset:0 atIndex:2];
        [e setBuffer:x_sc offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)((m + 7u) / 8u), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [e setComputePipelineState:g_glm_pso_lin];
        [e setBuffer:glm_b(s->span_bufs[w->span_idx]) offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:x_q offset:0 atIndex:2];
        [e setBuffer:x_sc offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)m, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static int32_t glm_run_chunk(GlmSession *s, const uint32_t *toks, uint32_t seq_q, int want_logits, int want_argmax, uint32_t *out_tok, float *out_logits) {
    if (seq_q == 0 || seq_q > s->prefill_chunk || s->pos + seq_q > s->max_seq) return -1;
    @autoreleasepool {
        memcpy([glm_b(s->buf_ids) contents], toks, (size_t)seq_q * sizeof(uint32_t));
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)s->queue_obj;
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];

        uint32_t d = s->hidden_size;
        uint32_t ff = s->ff_dim;
        uint32_t nh = s->n_heads;
        uint32_t nkv = s->n_kv_heads;
        uint32_t hd = s->head_dim;
        uint32_t qd = nh * hd;
        uint32_t kvd = nkv * hd;
        uint32_t start_pos = s->pos;

        /* 1. Embedding + weightless RMSNorm (CPU mmap dequant when cpu_embed=1) */
        if (s->cpu_embed) {
            glm_cpu_embed_q4_g256(s, toks, seq_q, 1, (float *)[glm_b(s->buf_x) contents]);
        } else {
            const GlmWeightRef *w_emb = &s->weights[0];
            struct { uint64_t w_off; uint32_t ggml_type, seq_q, dim, apply_norm; float eps; uint32_t n_rows; } emb_p = {
                w_emb->rel_off, w_emb->ggml_type, seq_q, d, 1u, s->rms_norm_eps, s->vocab_size
            };
            [e setComputePipelineState:g_glm_pso_embed];
            [e setBuffer:glm_b(s->span_bufs[w_emb->span_idx]) offset:0 atIndex:0];
            [e setBuffer:glm_b(s->buf_ids) offset:0 atIndex:1];
            [e setBuffer:glm_b(s->buf_x) offset:0 atIndex:2];
            [e setBytes:&emb_p length:sizeof(emb_p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        id<MTLBuffer> bx = glm_b(s->buf_x);
        id<MTLBuffer> bh = glm_b(s->buf_h);
        id<MTLBuffer> bh16 = glm_b(s->buf_h16);
        id<MTLBuffer> bhq = glm_b(s->buf_hq);
        id<MTLBuffer> bhsc = glm_b(s->buf_hsc);
        id<MTLBuffer> bq = glm_b(s->buf_q);
        id<MTLBuffer> bk = glm_b(s->buf_k);
        id<MTLBuffer> bv = glm_b(s->buf_v);
        id<MTLBuffer> bgate = glm_b(s->buf_gate);
        id<MTLBuffer> battn = glm_b(s->buf_attn);
        id<MTLBuffer> by = glm_b(s->buf_y);
        id<MTLBuffer> bfg = glm_b(s->buf_ff_g);
        id<MTLBuffer> bfu = glm_b(s->buf_ff_u);
        id<MTLBuffer> df16 = glm_b(s->buf_dummy_f16);
        id<MTLBuffer> dq4 = glm_b(s->buf_dummy_q4);

        int pre_attn_ready = 0;
        for (uint32_t l = 0; l < s->n_layers; ++l) {
            /* DFlash-2 target_layers = [2, 14, 26, 38, 50] use hidden_states[l] = INPUT to layer l! */
            if (s->capture_taps && s->buf_taps && g_glm_pso_copy_taps) {
                for (uint32_t ti = 0; ti < s->n_taps; ++ti) {
                    if (s->tap_layers[ti] == l) {
                        struct { uint32_t seq_q, dim, n_taps, tap_idx; } tp = { seq_q, d, s->n_taps, ti };
                        [e setComputePipelineState:g_glm_pso_copy_taps];
                        [e setBuffer:bx offset:0 atIndex:0];
                        [e setBuffer:glm_b(s->buf_taps) offset:0 atIndex:1];
                        [e setBytes:&tp length:sizeof(tp) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((d + 255u) / 256u), seq_q, 1)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        break;
                    }
                }
            }
            const GlmWeightRef *lw = &s->weights[GLM_GLOBAL_SLOTS + l * GLM_LAYER_SLOTS];
            int is_swa = s->layer_is_swa[l];
            int use_f16 = is_swa || (s->kv_dtype == 0);

            /* pre-attn RMSNorm (+ optional INT8 quant + fused blksum) */
            struct { uint64_t w_off; uint32_t rows, cols; float eps; uint32_t add_res, quant_act, _pad; } rms_p = {
                lw[0].rel_off, seq_q, d, s->rms_norm_eps, 0u, (uint32_t)s->act_quant, 0u
            };
            if (!pre_attn_ready) {
                int need_bs = (lw[6].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&lw[6], seq_q, d));
                if (need_bs && g_glm_pso_rms_blksum && (d % 256u) == 0u && (lw[0].rel_off & 3u) == 0u) {
                    [e setComputePipelineState:g_glm_pso_rms_blksum];
                    [e setBuffer:bx offset:0 atIndex:0];
                    [e setBuffer:glm_b(s->span_bufs[lw[0].span_idx]) offset:0 atIndex:1];
                    [e setBuffer:bh offset:0 atIndex:2];
                    [e setBuffer:bhq offset:0 atIndex:3];
                    [e setBuffer:bhsc offset:0 atIndex:4];
                    [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:5];
                    [e setBytes:&rms_p length:sizeof(rms_p) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [e setComputePipelineState:g_glm_pso_rms];
                    [e setBuffer:bx offset:0 atIndex:0];
                    [e setBuffer:glm_b(s->span_bufs[lw[0].span_idx]) offset:0 atIndex:1];
                    [e setBuffer:bh offset:0 atIndex:2];
                    [e setBuffer:bhq offset:0 atIndex:3];
                    [e setBuffer:bhsc offset:0 atIndex:4];
                    [e setBytes:&rms_p length:sizeof(rms_p) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (need_bs) glm_enc_blksum(e, s, bh, bhq, seq_q, d);
                }
            }
            pre_attn_ready = 0;

            /* Q, K, V, Gate projections (M=1 fused vec, M>=2 h16 + fused NAX QKV+Gate) */
            if (seq_q == 1u && g_glm_pso_g256_qkvg
                && lw[6].ggml_type == 100u && lw[7].ggml_type == 100u
                && lw[8].ggml_type == 100u && lw[9].ggml_type == 100u
                && lw[6].span_idx == lw[7].span_idx && lw[6].span_idx == lw[8].span_idx
                && lw[6].span_idx == lw[9].span_idx) {
                uint32_t tg_q = (qd + 7u) / 8u;
                uint32_t tg_k = (kvd + 7u) / 8u;
                uint32_t tg_v = (kvd + 7u) / 8u;
                uint32_t tg_g = (qd + 7u) / 8u;
                struct {
                    uint64_t w_off_q, w_off_k, w_off_v, w_off_g;
                    uint32_t n_q, n_k, n_v, n_g, tg_q, tg_k, tg_v, k, act_quant, _pad;
                } qkvp = {
                    lw[6].rel_off, lw[7].rel_off, lw[8].rel_off, lw[9].rel_off,
                    qd, kvd, kvd, qd, tg_q, tg_k, tg_v, d, (uint32_t)s->act_quant, 0u
                };
                [e setComputePipelineState:g_glm_pso_g256_qkvg];
                [e setBuffer:glm_b(s->span_bufs[lw[6].span_idx]) offset:0 atIndex:0];
                [e setBuffer:bh offset:0 atIndex:1];
                [e setBuffer:bhq offset:0 atIndex:2];
                [e setBuffer:bhsc offset:0 atIndex:3];
                [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:4];
                [e setBuffer:bq offset:0 atIndex:5];
                [e setBuffer:bk offset:0 atIndex:6];
                [e setBuffer:bv offset:0 atIndex:7];
                [e setBuffer:bgate offset:0 atIndex:8];
                [e setBytes:&qkvp length:sizeof(qkvp) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(tg_q + tg_k + tg_v + tg_g), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (seq_q >= 2u && lw[6].ggml_type == 100u && lw[7].ggml_type == 100u &&
                lw[8].ggml_type == 100u && lw[9].ggml_type == 100u && glm_can_use_h16_g256(&lw[6], seq_q, d)) {
                glm_enc_act_to_h16(e, bh, bhq, bhsc, bh16, seq_q, d, (uint32_t)s->act_quant);
                int same_span = (lw[6].span_idx == lw[7].span_idx && lw[6].span_idx == lw[8].span_idx && lw[6].span_idx == lw[9].span_idx);
                if (same_span && seq_q >= 5u && g_glm_pso_g256_qkvg64_h16 && g_glm_pso_g256_qkvg32_h16 && g_glm_pso_g256_qkvg16_h16) {
                    uint32_t tq = (qd + 63u) / 64u, tk = (kvd + 63u) / 64u, tv = (kvd + 63u) / 64u, tg = (qd + 63u) / 64u;
                    struct {
                        uint64_t w_off_q, w_off_k, w_off_v, w_off_g;
                        uint32_t m, k, n_q, n_k, n_v, n_g, tiles_q, tiles_k, tiles_v, tiles_g;
                    } qp4 = { lw[6].rel_off, lw[7].rel_off, lw[8].rel_off, lw[9].rel_off, seq_q, d, qd, kvd, kvd, qd, tq, tk, tv, tg };
                    id<MTLBuffer> wb = glm_b(s->span_bufs[lw[6].span_idx]);
                    if (seq_q >= 49u) {
                        [e setComputePipelineState:g_glm_pso_g256_qkvg64_h16];
                        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:bh16 offset:0 atIndex:1];
                        [e setBuffer:bq offset:0 atIndex:2]; [e setBuffer:bk offset:0 atIndex:3];
                        [e setBuffer:bv offset:0 atIndex:4]; [e setBuffer:bgate offset:0 atIndex:5];
                        [e setBytes:&qp4 length:sizeof(qp4) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + 63u) / 64u), (NSUInteger)(tq + tk + tv + tg), 1)
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else if (seq_q >= 25u) {
                        [e setComputePipelineState:g_glm_pso_g256_qkvg32_h16];
                        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:bh16 offset:0 atIndex:1];
                        [e setBuffer:bq offset:0 atIndex:2]; [e setBuffer:bk offset:0 atIndex:3];
                        [e setBuffer:bv offset:0 atIndex:4]; [e setBuffer:bgate offset:0 atIndex:5];
                        [e setBytes:&qp4 length:sizeof(qp4) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + 31u) / 32u), (NSUInteger)(tq + tk + tv + tg), 1)
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [e setComputePipelineState:g_glm_pso_g256_qkvg16_h16];
                        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:bh16 offset:0 atIndex:1];
                        [e setBuffer:bq offset:0 atIndex:2]; [e setBuffer:bk offset:0 atIndex:3];
                        [e setBuffer:bv offset:0 atIndex:4]; [e setBuffer:bgate offset:0 atIndex:5];
                        [e setBytes:&qp4 length:sizeof(qp4) atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + 15u) / 16u), (NSUInteger)(tq + tk + tv + tg), 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    glm_enc_linear_h16(e, s, &lw[6], bh16, bq, seq_q, qd, d, 1.0f, 0.0f);
                    glm_enc_linear_h16(e, s, &lw[7], bh16, bk, seq_q, kvd, d, 1.0f, 0.0f);
                    glm_enc_linear_h16(e, s, &lw[8], bh16, bv, seq_q, kvd, d, 1.0f, 0.0f);
                    glm_enc_linear_h16(e, s, &lw[9], bh16, bgate, seq_q, qd, d, 1.0f, 0.0f);
                }
            } else {
                glm_enc_linear(e, s, &lw[6], bh, bhq, bhsc, bq, seq_q, qd, d, 1.0f, 0.0f);
                glm_enc_linear(e, s, &lw[7], bh, bhq, bhsc, bk, seq_q, kvd, d, 1.0f, 0.0f);
                glm_enc_linear(e, s, &lw[8], bh, bhq, bhsc, bv, seq_q, kvd, d, 1.0f, 0.0f);
                glm_enc_linear(e, s, &lw[9], bh, bhq, bhsc, bgate, seq_q, qd, d, 1.0f, 0.0f);
            }

            /* QK norm + interleaved RoPE (SWA only) + KV store */
            id<MTLBuffer> k16 = use_f16 ? glm_b(s->k_f16[l]) : df16;
            id<MTLBuffer> v16 = use_f16 ? glm_b(s->v_f16[l]) : df16;
            id<MTLBuffer> kq4 = use_f16 ? dq4  : glm_b(s->k_q4[l]);
            id<MTLBuffer> ksc = use_f16 ? df16 : glm_b(s->k_sc[l]);
            id<MTLBuffer> kof = use_f16 ? df16 : glm_b(s->k_off[l]);
            id<MTLBuffer> vq4 = use_f16 ? dq4  : glm_b(s->v_q4[l]);
            id<MTLBuffer> vsc = use_f16 ? df16 : glm_b(s->v_sc[l]);
            id<MTLBuffer> vof = use_f16 ? df16 : glm_b(s->v_off[l]);

            struct {
                uint64_t qnorm_off, knorm_off;
                uint32_t seq_q, start_pos, n_heads, n_kv_heads, head_dim, rope_dim;
                uint32_t apply_rope, is_swa, sliding_window, kv_ring_len, kv_dtype;
                float eps, rope_theta;
            } qkp = {
                lw[4].rel_off, lw[5].rel_off,
                seq_q, start_pos, nh, nkv, hd, s->rope_dim,
                (uint32_t)is_swa, (uint32_t)is_swa, s->sliding_window, s->swa_ring_len, (uint32_t)s->kv_dtype,
                s->rms_norm_eps, s->rope_theta
            };
            [e setComputePipelineState:g_glm_pso_qk_kv];
            [e setBuffer:bq offset:0 atIndex:0];
            [e setBuffer:bk offset:0 atIndex:1];
            [e setBuffer:bv offset:0 atIndex:2];
            [e setBuffer:glm_b(s->span_bufs[lw[4].span_idx]) offset:0 atIndex:3];
            [e setBuffer:glm_b(s->span_bufs[lw[5].span_idx]) offset:0 atIndex:13];
            [e setBuffer:k16 offset:0 atIndex:4];
            [e setBuffer:v16 offset:0 atIndex:5];
            [e setBuffer:kq4 offset:0 atIndex:6];
            [e setBuffer:ksc offset:0 atIndex:7];
            [e setBuffer:kof offset:0 atIndex:8];
            [e setBuffer:vq4 offset:0 atIndex:9];
            [e setBuffer:vsc offset:0 atIndex:10];
            [e setBuffer:vof offset:0 atIndex:11];
            [e setBytes:&qkp length:sizeof(qkp) atIndex:12];
            [e dispatchThreadgroups:MTLSizeMake(nh + nkv, seq_q, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            /* GQA 16:1 causal attention + fused sigmoid gate
             * (Prefill NAX FlashAttention for seq_q >= 8; FlashDecoding Split-K for decode / short seq_q) */
            uint32_t max_pos = start_pos + seq_q - 1u;
            uint32_t eff_kv = (is_swa && max_pos + 1u > s->sliding_window) ? s->sliding_window : (max_pos + 1u);
            uint32_t n_splits = 1u;
            if (seq_q <= 16u) {
                n_splits = (eff_kv + 31u) / 32u;
                if (n_splits > 16u) n_splits = 16u;
            }
            int did_attn_blksum = 0;
            if (seq_q >= 8u && (nh / nkv) == 16u && hd == 128u && g_glm_pso_attn_nax) {
                struct {
                    uint32_t seq_q, start_pos, n_heads, n_kv_heads, head_dim, is_swa, sliding_window, kv_dtype;
                    float kq_scale;
                    uint32_t kv_ring_len;
                } ap = {
                    seq_q, start_pos, nh, nkv, hd, (uint32_t)is_swa, s->sliding_window, (uint32_t)s->kv_dtype,
                    1.0f / sqrtf((float)hd), s->swa_ring_len
                };
                [e setComputePipelineState:g_glm_pso_attn_nax];
                [e setBuffer:bq offset:0 atIndex:0];
                [e setBuffer:bgate offset:0 atIndex:1];
                [e setBuffer:k16 offset:0 atIndex:2];
                [e setBuffer:v16 offset:0 atIndex:3];
                [e setBuffer:kq4 offset:0 atIndex:4];
                [e setBuffer:ksc offset:0 atIndex:5];
                [e setBuffer:kof offset:0 atIndex:6];
                [e setBuffer:vq4 offset:0 atIndex:7];
                [e setBuffer:vsc offset:0 atIndex:8];
                [e setBuffer:vof offset:0 atIndex:9];
                [e setBuffer:battn offset:0 atIndex:10];
                [e setBytes:&ap length:sizeof(ap) atIndex:11];
                [e dispatchThreadgroups:MTLSizeMake(nkv, (NSUInteger)((seq_q + 3u) / 4u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (seq_q <= 16u && n_splits >= 2u && (nh / nkv) >= 4u && (nh / nkv) <= 16u
                && hd == 128u && g_glm_pso_attn_splitk && g_glm_pso_attn_reduce && s->buf_attn_part) {
                uint32_t emit_bs = (!s->act_quant && lw[10].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&lw[10], seq_q, qd) && (nh & 1u) == 0u) ? 1u : 0u;
                struct {
                    uint32_t seq_q, start_pos, n_heads, n_kv_heads, head_dim, is_swa, sliding_window, kv_dtype;
                    float kq_scale;
                    uint32_t kv_ring_len, n_splits, emit_blksum;
                } asp = {
                    seq_q, start_pos, nh, nkv, hd, (uint32_t)is_swa, s->sliding_window, (uint32_t)s->kv_dtype,
                    1.0f / sqrtf((float)hd), s->swa_ring_len, n_splits, emit_bs
                };
                [e setComputePipelineState:g_glm_pso_attn_splitk];
                [e setBuffer:bq offset:0 atIndex:0];
                [e setBuffer:k16 offset:0 atIndex:1];
                [e setBuffer:v16 offset:0 atIndex:2];
                [e setBuffer:kq4 offset:0 atIndex:3];
                [e setBuffer:ksc offset:0 atIndex:4];
                [e setBuffer:kof offset:0 atIndex:5];
                [e setBuffer:vq4 offset:0 atIndex:6];
                [e setBuffer:vsc offset:0 atIndex:7];
                [e setBuffer:vof offset:0 atIndex:8];
                [e setBuffer:glm_b(s->buf_attn_part) offset:0 atIndex:9];
                [e setBytes:&asp length:sizeof(asp) atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake(nkv, n_splits, seq_q) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e setComputePipelineState:g_glm_pso_attn_reduce];
                [e setBuffer:glm_b(s->buf_attn_part) offset:0 atIndex:0];
                [e setBuffer:bgate offset:0 atIndex:1];
                [e setBuffer:battn offset:0 atIndex:2];
                [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:3];
                [e setBytes:&asp length:sizeof(asp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nh + 1u) / 2u), seq_q, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                if (emit_bs) did_attn_blksum = 1;
            } else {
                struct {
                    uint32_t seq_q, start_pos, n_heads, n_kv_heads, head_dim, is_swa, sliding_window, kv_dtype;
                    float kq_scale;
                    uint32_t kv_ring_len;
                } ap = {
                    seq_q, start_pos, nh, nkv, hd, (uint32_t)is_swa, s->sliding_window, (uint32_t)s->kv_dtype,
                    1.0f / sqrtf((float)hd), s->swa_ring_len
                };
                if ((nh / nkv) >= 4u && (nh / nkv) <= 16u && hd == 128u && g_glm_pso_attn_sh) {
                    [e setComputePipelineState:g_glm_pso_attn_sh];
                    [e setBuffer:bq offset:0 atIndex:0];
                    [e setBuffer:bgate offset:0 atIndex:1];
                    [e setBuffer:k16 offset:0 atIndex:2];
                    [e setBuffer:v16 offset:0 atIndex:3];
                    [e setBuffer:kq4 offset:0 atIndex:4];
                    [e setBuffer:ksc offset:0 atIndex:5];
                    [e setBuffer:kof offset:0 atIndex:6];
                    [e setBuffer:vq4 offset:0 atIndex:7];
                    [e setBuffer:vsc offset:0 atIndex:8];
                    [e setBuffer:vof offset:0 atIndex:9];
                    [e setBuffer:battn offset:0 atIndex:10];
                    [e setBytes:&ap length:sizeof(ap) atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(nkv, seq_q, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [e setComputePipelineState:g_glm_pso_attn];
                    [e setBuffer:bq offset:0 atIndex:0];
                    [e setBuffer:bgate offset:0 atIndex:1];
                    [e setBuffer:k16 offset:0 atIndex:2];
                    [e setBuffer:v16 offset:0 atIndex:3];
                    [e setBuffer:kq4 offset:0 atIndex:4];
                    [e setBuffer:ksc offset:0 atIndex:5];
                    [e setBuffer:kof offset:0 atIndex:6];
                    [e setBuffer:vq4 offset:0 atIndex:7];
                    [e setBuffer:vsc offset:0 atIndex:8];
                    [e setBuffer:vof offset:0 atIndex:9];
                    [e setBuffer:battn offset:0 atIndex:10];
                    [e setBytes:&ap length:sizeof(ap) atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(nh, seq_q, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }

            if (s->act_quant) {
                struct { uint32_t rows, cols; } qp = { seq_q, qd };
                [e setComputePipelineState:g_glm_pso_qact];
                [e setBuffer:battn offset:0 atIndex:0];
                [e setBuffer:bhq offset:0 atIndex:1];
                [e setBuffer:bhsc offset:0 atIndex:2];
                [e setBytes:&qp length:sizeof(qp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (lw[10].ggml_type == 100u && seq_q < 9u && !did_attn_blksum && !glm_can_use_h16_g256(&lw[10], seq_q, qd)) glm_enc_blksum(e, s, battn, bhq, seq_q, qd);

            /* o_proj + fused (post_attention_norm + residual add + pre_ffn_norm + blksum) */
            glm_enc_linear(e, s, &lw[10], battn, bhq, bhsc, by, seq_q, d, qd, 1.0f, 0.0f);
            if (g_glm_pso_post_pre_rms && (d % 256u) == 0u && (lw[1].rel_off & 3u) == 0u && (lw[2].rel_off & 3u) == 0u) {
                uint32_t emit_bs = (lw[11].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&lw[11], seq_q, d)) ? 1u : 0u;
                struct {
                    uint64_t w_post_off, w_pre_off;
                    uint32_t rows, cols;
                    float post_eps, pre_eps;
                    uint32_t quant_act, emit_blksum;
                } frp = {
                    lw[1].rel_off, lw[2].rel_off, seq_q, d, s->post_norm_eps, s->rms_norm_eps, (uint32_t)s->act_quant, emit_bs
                };
                [e setComputePipelineState:g_glm_pso_post_pre_rms];
                [e setBuffer:by offset:0 atIndex:0];
                [e setBuffer:bx offset:0 atIndex:1];
                [e setBuffer:glm_b(s->span_bufs[lw[1].span_idx]) offset:0 atIndex:2];
                [e setBuffer:glm_b(s->span_bufs[lw[2].span_idx]) offset:0 atIndex:3];
                [e setBuffer:bh offset:0 atIndex:4];
                [e setBuffer:bhq offset:0 atIndex:5];
                [e setBuffer:bhsc offset:0 atIndex:6];
                [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:7];
                [e setBytes:&frp length:sizeof(frp) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                rms_p.w_off = lw[1].rel_off;
                rms_p.eps = s->post_norm_eps;
                rms_p.add_res = 1u;
                rms_p.quant_act = 0u;
                [e setComputePipelineState:g_glm_pso_rms];
                [e setBuffer:by offset:0 atIndex:0];
                [e setBuffer:glm_b(s->span_bufs[lw[1].span_idx]) offset:0 atIndex:1];
                [e setBuffer:bx offset:0 atIndex:2];
                [e setBuffer:bhq offset:0 atIndex:3];
                [e setBuffer:bhsc offset:0 atIndex:4];
                [e setBytes:&rms_p length:sizeof(rms_p) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                rms_p.w_off = lw[2].rel_off;
                rms_p.eps = s->rms_norm_eps;
                rms_p.add_res = 0u;
                rms_p.quant_act = (uint32_t)s->act_quant;
                [e setComputePipelineState:g_glm_pso_rms];
                [e setBuffer:bx offset:0 atIndex:0];
                [e setBuffer:glm_b(s->span_bufs[lw[2].span_idx]) offset:0 atIndex:1];
                [e setBuffer:bh offset:0 atIndex:2];
                [e setBuffer:bhq offset:0 atIndex:3];
                [e setBuffer:bhsc offset:0 atIndex:4];
                [e setBytes:&rms_p length:sizeof(rms_p) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (lw[11].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&lw[11], seq_q, d)) glm_enc_blksum(e, s, bh, bhq, seq_q, d);
            }

            /* SwiGLU FFN + down_proj (M=1 fused Gate+Up+SwiGLU vec; M>=2 h16 + fused NAX Gate+Up + SwiGLU->h16) */
            if (seq_q == 1u && g_glm_pso_g256_gu_sw
                && lw[11].ggml_type == 100u && lw[12].ggml_type == 100u
                && lw[11].span_idx == lw[12].span_idx) {
                struct { uint64_t w_gate_off, w_up_off; uint32_t n, k, act_quant, _pad; } gup = {
                    lw[11].rel_off, lw[12].rel_off, ff, d, (uint32_t)s->act_quant, 0u
                };
                [e setComputePipelineState:g_glm_pso_g256_gu_sw];
                [e setBuffer:glm_b(s->span_bufs[lw[11].span_idx]) offset:0 atIndex:0];
                [e setBuffer:bh offset:0 atIndex:1];
                [e setBuffer:bhq offset:0 atIndex:2];
                [e setBuffer:bhsc offset:0 atIndex:3];
                [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:4];
                [e setBuffer:bfg offset:0 atIndex:5];
                [e setBytes:&gup length:sizeof(gup) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((ff + 7u) / 8u), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (s->act_quant) {
                    struct { uint32_t rows, cols; } qp = { seq_q, ff };
                    [e setComputePipelineState:g_glm_pso_qact];
                    [e setBuffer:bfg offset:0 atIndex:0];
                    [e setBuffer:bhq offset:0 atIndex:1];
                    [e setBuffer:bhsc offset:0 atIndex:2];
                    [e setBytes:&qp length:sizeof(qp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (lw[13].ggml_type == 100u) glm_enc_blksum(e, s, bfg, bhq, seq_q, ff);
                glm_enc_linear(e, s, &lw[13], bfg, bhq, bhsc, by, seq_q, d, ff, 1.0f, 0.0f);
            } else if (seq_q >= 2u && lw[11].ggml_type == 100u && lw[12].ggml_type == 100u && glm_can_use_h16_g256(&lw[11], seq_q, d)) {
                glm_enc_act_to_h16(e, bh, bhq, bhsc, bh16, seq_q, d, (uint32_t)s->act_quant);
                if (lw[11].span_idx == lw[12].span_idx && seq_q >= 5u &&
                    g_glm_pso_g256_gu64_h16 && g_glm_pso_g256_gu32_h16 && g_glm_pso_g256_gu16_h16) {
                    struct { uint64_t w_off_g, w_off_u; uint32_t m, n, k, _pad; } gup = {
                        lw[11].rel_off, lw[12].rel_off, seq_q, ff, d, 0u
                    };
                    uint32_t tn = (ff + 63u) / 64u;
                    id<MTLBuffer> wb = glm_b(s->span_bufs[lw[11].span_idx]);
                    if (seq_q >= 49u) {
                        [e setComputePipelineState:g_glm_pso_g256_gu64_h16];
                        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:bh16 offset:0 atIndex:1];
                        [e setBuffer:bfg offset:0 atIndex:2]; [e setBuffer:bfu offset:0 atIndex:3];
                        [e setBytes:&gup length:sizeof(gup) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + 63u) / 64u), (NSUInteger)(tn * 2u), 1)
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else if (seq_q >= 25u) {
                        [e setComputePipelineState:g_glm_pso_g256_gu32_h16];
                        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:bh16 offset:0 atIndex:1];
                        [e setBuffer:bfg offset:0 atIndex:2]; [e setBuffer:bfu offset:0 atIndex:3];
                        [e setBytes:&gup length:sizeof(gup) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + 31u) / 32u), (NSUInteger)(tn * 2u), 1)
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [e setComputePipelineState:g_glm_pso_g256_gu16_h16];
                        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:bh16 offset:0 atIndex:1];
                        [e setBuffer:bfg offset:0 atIndex:2]; [e setBuffer:bfu offset:0 atIndex:3];
                        [e setBytes:&gup length:sizeof(gup) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + 15u) / 16u), (NSUInteger)(tn * 2u), 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    glm_enc_linear_h16(e, s, &lw[11], bh16, bfg, seq_q, ff, d, 1.0f, 0.0f);
                    glm_enc_linear_h16(e, s, &lw[12], bh16, bfu, seq_q, ff, d, 1.0f, 0.0f);
                }
                if (!s->act_quant && g_glm_pso_swiglu_h16 && glm_can_use_h16_g256(&lw[13], seq_q, ff)) {
                    uint32_t m_pad = (seq_q >= 25u) ? ((seq_q + 63u) & ~63u) : seq_q;
                    struct { uint32_t m, m_pad, k, act_quant; } sp = { seq_q, m_pad, ff, 0u };
                    [e setComputePipelineState:g_glm_pso_swiglu_h16];
                    [e setBuffer:bfg offset:0 atIndex:0];
                    [e setBuffer:bfu offset:0 atIndex:1];
                    [e setBuffer:bh16 offset:0 atIndex:2];
                    [e setBytes:&sp length:sizeof(sp) atIndex:3];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)(ff >> 2), (NSUInteger)m_pad, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    glm_enc_linear_h16(e, s, &lw[13], bh16, by, seq_q, d, ff, 1.0f, 0.0f);
                } else {
                    uint32_t sw_n = seq_q * ff;
                    struct { uint32_t count; } ep = { sw_n };
                    [e setComputePipelineState:g_glm_pso_swiglu];
                    [e setBuffer:bfg offset:0 atIndex:0];
                    [e setBuffer:bfu offset:0 atIndex:1];
                    [e setBytes:&ep length:sizeof(ep) atIndex:2];
                    [e dispatchThreads:MTLSizeMake(sw_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (s->act_quant) {
                        struct { uint32_t rows, cols; } qp = { seq_q, ff };
                        [e setComputePipelineState:g_glm_pso_qact];
                        [e setBuffer:bfg offset:0 atIndex:0];
                        [e setBuffer:bhq offset:0 atIndex:1];
                        [e setBuffer:bhsc offset:0 atIndex:2];
                        [e setBytes:&qp length:sizeof(qp) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (lw[13].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&lw[13], seq_q, ff)) glm_enc_blksum(e, s, bfg, bhq, seq_q, ff);
                    glm_enc_linear(e, s, &lw[13], bfg, bhq, bhsc, by, seq_q, d, ff, 1.0f, 0.0f);
                }
            } else {
                glm_enc_linear(e, s, &lw[11], bh, bhq, bhsc, bfg, seq_q, ff, d, 1.0f, 0.0f);
                glm_enc_linear(e, s, &lw[12], bh, bhq, bhsc, bfu, seq_q, ff, d, 1.0f, 0.0f);
                uint32_t sw_n = seq_q * ff;
                struct { uint32_t count; } ep = { sw_n };
                [e setComputePipelineState:g_glm_pso_swiglu];
                [e setBuffer:bfg offset:0 atIndex:0];
                [e setBuffer:bfu offset:0 atIndex:1];
                [e setBytes:&ep length:sizeof(ep) atIndex:2];
                [e dispatchThreads:MTLSizeMake(sw_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (s->act_quant) {
                    struct { uint32_t rows, cols; } qp = { seq_q, ff };
                    [e setComputePipelineState:g_glm_pso_qact];
                    [e setBuffer:bfg offset:0 atIndex:0];
                    [e setBuffer:bhq offset:0 atIndex:1];
                    [e setBuffer:bhsc offset:0 atIndex:2];
                    [e setBytes:&qp length:sizeof(qp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (lw[13].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&lw[13], seq_q, ff)) glm_enc_blksum(e, s, bfg, bhq, seq_q, ff);
                glm_enc_linear(e, s, &lw[13], bfg, bhq, bhsc, by, seq_q, d, ff, 1.0f, 0.0f);
            }

            /* post_ffw_norm (eps=1e-8) + residual add into x (+ fused next-layer pre-attn norm!) */
            int next_is_tap = 0;
            if (s->capture_taps && l + 1u < s->n_layers) {
                for (uint32_t ti = 0; ti < s->n_taps; ++ti) {
                    if (s->tap_layers[ti] == l + 1u) { next_is_tap = 1; break; }
                }
            }
            if (!next_is_tap && l + 1u < s->n_layers && g_glm_pso_post_pre_rms && (d % 256u) == 0u) {
                const GlmWeightRef *nlw = &s->weights[GLM_GLOBAL_SLOTS + (l + 1u) * GLM_LAYER_SLOTS];
                if ((lw[3].rel_off & 3u) == 0u && (nlw[0].rel_off & 3u) == 0u) {
                    uint32_t emit_bs = (nlw[6].ggml_type == 100u && seq_q < 9u && !glm_can_use_h16_g256(&nlw[6], seq_q, d)) ? 1u : 0u;
                    struct {
                        uint64_t w_post_off, w_pre_off;
                        uint32_t rows, cols;
                        float post_eps, pre_eps;
                        uint32_t quant_act, emit_blksum;
                    } frp = {
                        lw[3].rel_off, nlw[0].rel_off, seq_q, d, s->post_norm_eps, s->rms_norm_eps, (uint32_t)s->act_quant, emit_bs
                    };
                    [e setComputePipelineState:g_glm_pso_post_pre_rms];
                    [e setBuffer:by offset:0 atIndex:0];
                    [e setBuffer:bx offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->span_bufs[lw[3].span_idx]) offset:0 atIndex:2];
                    [e setBuffer:glm_b(s->span_bufs[nlw[0].span_idx]) offset:0 atIndex:3];
                    [e setBuffer:bh offset:0 atIndex:4];
                    [e setBuffer:bhq offset:0 atIndex:5];
                    [e setBuffer:bhsc offset:0 atIndex:6];
                    [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:7];
                    [e setBytes:&frp length:sizeof(frp) atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pre_attn_ready = 1;
                }
            }
            if (!pre_attn_ready) {
                rms_p.w_off = lw[3].rel_off;
                rms_p.eps = s->post_norm_eps;
                rms_p.add_res = 1u;
                rms_p.quant_act = 0u;
                [e setComputePipelineState:g_glm_pso_rms];
                [e setBuffer:by offset:0 atIndex:0];
                [e setBuffer:glm_b(s->span_bufs[lw[3].span_idx]) offset:0 atIndex:1];
                [e setBuffer:bx offset:0 atIndex:2];
                [e setBuffer:bhq offset:0 atIndex:3];
                [e setBuffer:bhsc offset:0 atIndex:4];
                [e setBytes:&rms_p length:sizeof(rms_p) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        /* Optional post-last-layer tap (if target_layers includes n_layers). */
        if (s->capture_taps && s->buf_taps && g_glm_pso_copy_taps) {
            for (uint32_t ti = 0; ti < s->n_taps; ++ti) {
                if (s->tap_layers[ti] == s->n_layers) {
                    struct { uint32_t seq_q, dim, n_taps, tap_idx; } tp = { seq_q, d, s->n_taps, ti };
                    [e setComputePipelineState:g_glm_pso_copy_taps];
                    [e setBuffer:bx offset:0 atIndex:0];
                    [e setBuffer:glm_b(s->buf_taps) offset:0 atIndex:1];
                    [e setBytes:&tp length:sizeof(tp) atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((d + 255u) / 256u), seq_q, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
            }
        }

        int cpu_head_mode = 0; /* 0 = GPU wrote out_tok/logits, 1 = single head1b CPU, 2 = batch head1b CPU, 3 = full logits CPU */
        if (want_logits == 2) {
            /* Batched multi-token greedy argmax over all seq_q positions (seq_q <= 16) for DFlash-2 verify. */
            const GlmWeightRef *w_on = &s->weights[1];
            const GlmWeightRef *w_lm = s->cpu_head_refine ? &s->weights[2] : ((s->weights[2].span_idx >= 0) ? &s->weights[2] : &s->weights[0]);
            const GlmWeightRef *w_h1b = &s->weights[3];
            struct { uint64_t w_off; uint32_t rows, cols; float eps; uint32_t add_res, quant_act, _pad; } rms_p = {
                w_on->rel_off, seq_q, d, s->rms_norm_eps, 0u, (uint32_t)s->act_quant, 0u
            };
            [e setComputePipelineState:g_glm_pso_rms];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:glm_b(s->span_bufs[w_on->span_idx]) offset:0 atIndex:1];
            [e setBuffer:bh offset:0 atIndex:2];
            [e setBuffer:bhq offset:0 atIndex:3];
            [e setBuffer:bhsc offset:0 atIndex:4];
            [e setBytes:&rms_p length:sizeof(rms_p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            int use_h1b_b = (!s->exact_lm_head && w_h1b->span_idx >= 0 && w_lm->ggml_type == 100u && (d % 128u) == 0u && seq_q <= 16u);
            if (use_h1b_b && g_glm_pso_h1b_s1_b && s->cpu_head_refine) {
                struct { uint64_t h1b_off; uint32_t vocab, dim, m, cand_per_tg, n_tgs, _pad; } hbp = {
                    w_h1b->rel_off, s->vocab_size, d, seq_q, s->cand_per_tg, s->arg_groups, 0u
                };
                if (seq_q >= 2u && g_glm_pso_h1b_s1_b_nax && g_glm_pso_f32_to_f16 && (d % 64u) == 0u) {
                    struct { uint32_t m, pad_m, cols, _pad; } cp = { seq_q, 16u, d, 0u };
                    [e setComputePipelineState:g_glm_pso_f32_to_f16];
                    [e setBuffer:bh offset:0 atIndex:0];
                    [e setBuffer:bhq offset:0 atIndex:1];
                    [e setBytes:&cp length:sizeof(cp) atIndex:2];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)(16u * (d >> 2)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [e setComputePipelineState:g_glm_pso_h1b_s1_b_nax];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bhq offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_idx_b) offset:0 atIndex:2];
                    [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [e setComputePipelineState:g_glm_pso_h1b_s1_b];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bh offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_idx_b) offset:0 atIndex:2];
                    [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                cpu_head_mode = 2;
            } else if (use_h1b_b && g_glm_pso_h1b_s1_b && g_glm_pso_h1b_ref_b && g_glm_pso_h1b_arg_b) {
                glm_enc_blksum(e, s, bh, bhq, seq_q, d);
                uint32_t n_cands = s->arg_groups * s->cand_per_tg;
                struct { uint64_t h1b_off; uint32_t vocab, dim, m, cand_per_tg, n_tgs, _pad; } hbp = {
                    w_h1b->rel_off, s->vocab_size, d, seq_q, s->cand_per_tg, s->arg_groups, 0u
                };
                if (!s->act_quant && seq_q >= 2u && g_glm_pso_h1b_s1_b_nax && g_glm_pso_f32_to_f16 && (d % 64u) == 0u) {
                    struct { uint32_t m, pad_m, cols, _pad; } cp = { seq_q, 16u, d, 0u };
                    [e setComputePipelineState:g_glm_pso_f32_to_f16];
                    [e setBuffer:bh offset:0 atIndex:0];
                    [e setBuffer:bhq offset:0 atIndex:1];
                    [e setBytes:&cp length:sizeof(cp) atIndex:2];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)(16u * (d >> 2)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [e setComputePipelineState:g_glm_pso_h1b_s1_b_nax];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bhq offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_idx_b) offset:0 atIndex:2];
                    [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [e setComputePipelineState:g_glm_pso_h1b_s1_b];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bh offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_idx_b) offset:0 atIndex:2];
                    [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                struct { uint64_t w_off; uint32_t vocab, dim, n_cands, m, act_quant; float out_scale, softcap; } rbp = {
                    w_lm->rel_off, s->vocab_size, d, n_cands, seq_q, (uint32_t)s->act_quant, s->logit_scale, s->final_logit_softcap
                };
                [e setComputePipelineState:g_glm_pso_h1b_ref_b];
                [e setBuffer:glm_b(s->span_bufs[w_lm->span_idx]) offset:0 atIndex:0];
                [e setBuffer:bh offset:0 atIndex:1];
                [e setBuffer:bhq offset:0 atIndex:2];
                [e setBuffer:bhsc offset:0 atIndex:3];
                [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:4];
                [e setBuffer:glm_b(s->buf_cand_idx_b) offset:0 atIndex:5];
                [e setBuffer:glm_b(s->buf_cand_logit_b) offset:0 atIndex:6];
                [e setBytes:&rbp length:sizeof(rbp) atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_cands + 3u) / 4u), seq_q, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t n, m; } abp = { n_cands, seq_q };
                [e setComputePipelineState:g_glm_pso_h1b_arg_b];
                [e setBuffer:glm_b(s->buf_cand_logit_b) offset:0 atIndex:0];
                [e setBuffer:glm_b(s->buf_cand_idx_b) offset:0 atIndex:1];
                [e setBuffer:glm_b(s->buf_verify_toks) offset:0 atIndex:2];
                [e setBytes:&abp length:sizeof(abp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (!s->buf_verify_logits) {
                    s->buf_verify_logits = glm_alloc_buf((size_t)(16u * (uint64_t)s->vocab_size * sizeof(float)), NULL);
                }
                id<MTLBuffer> bvl = glm_b(s->buf_verify_logits);
                if (w_lm->ggml_type == 100u && seq_q < 9u) glm_enc_blksum(e, s, bh, bhq, seq_q, d);
                glm_enc_linear(e, s, w_lm, bh, bhq, bhsc, bvl, seq_q, s->vocab_size, d, s->logit_scale, s->final_logit_softcap);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    uint64_t l_off = (uint64_t)t * (uint64_t)s->vocab_size * sizeof(float);
                    struct { uint32_t n; } a1p = { s->vocab_size };
                    [e setComputePipelineState:g_glm_pso_arg1];
                    [e setBuffer:bvl offset:(NSUInteger)l_off atIndex:0];
                    [e setBuffer:glm_b(s->buf_arg_val) offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_arg_idx) offset:0 atIndex:2];
                    [e setBytes:&a1p length:sizeof(a1p) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct { uint32_t n; } a2p = { s->arg_groups };
                    [e setComputePipelineState:g_glm_pso_arg2];
                    [e setBuffer:glm_b(s->buf_arg_val) offset:0 atIndex:0];
                    [e setBuffer:glm_b(s->buf_arg_idx) offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_verify_toks) offset:(NSUInteger)(t * sizeof(uint32_t)) atIndex:2];
                    [e setBytes:&a2p length:sizeof(a2p) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        } else if (want_logits || want_argmax) {
            /* Final norm on LAST token only (offset (seq_q - 1) * d) */
            const GlmWeightRef *w_on = &s->weights[1];
            const GlmWeightRef *w_lm = s->cpu_head_refine ? &s->weights[2] : ((s->weights[2].span_idx >= 0) ? &s->weights[2] : &s->weights[0]);
            uint32_t last_off = (seq_q - 1u) * d * (uint32_t)sizeof(float);
            struct { uint64_t w_off; uint32_t rows, cols; float eps; uint32_t add_res, quant_act, _pad; } rms_p = {
                w_on->rel_off, 1u, d, s->rms_norm_eps, 0u, (uint32_t)s->act_quant, 0u
            };
            [e setComputePipelineState:g_glm_pso_rms];
            [e setBuffer:bx offset:last_off atIndex:0];
            [e setBuffer:glm_b(s->span_bufs[w_on->span_idx]) offset:0 atIndex:1];
            [e setBuffer:bh offset:0 atIndex:2];
            [e setBuffer:bhq offset:0 atIndex:3];
            [e setBuffer:bhsc offset:0 atIndex:4];
            [e setBytes:&rms_p length:sizeof(rms_p) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            id<MTLBuffer> bl = glm_b(s->buf_logits);
            const GlmWeightRef *w_h1b = &s->weights[3];
            int use_h1b = (want_argmax && !want_logits && !s->exact_lm_head && w_h1b->span_idx >= 0 && w_lm->ggml_type == 100u && (d % 128u) == 0u);
            if (use_h1b && s->cpu_head_refine) {
                struct { uint64_t h1b_off; uint32_t vocab, dim, cand_per_tg, n_tgs; } h1p = {
                    w_h1b->rel_off, s->vocab_size, d, s->cand_per_tg, s->arg_groups
                };
                if (g_glm_pso_h1b_s1_xsh && d <= 6656u && (d % 128u) == 0u && (w_h1b->rel_off & 15u) == 0u) {
                    [e setComputePipelineState:g_glm_pso_h1b_s1_xsh];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bh offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_score) offset:0 atIndex:2];
                    [e setBuffer:glm_b(s->buf_cand_idx) offset:0 atIndex:3];
                    [e setBytes:&h1p length:sizeof(h1p) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [e setComputePipelineState:g_glm_pso_h1b_s1];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bh offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_score) offset:0 atIndex:2];
                    [e setBuffer:glm_b(s->buf_cand_idx) offset:0 atIndex:3];
                    [e setBytes:&h1p length:sizeof(h1p) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                cpu_head_mode = 1;
            } else if (use_h1b) {
                if (w_lm->ggml_type == 100u) glm_enc_blksum(e, s, bh, bhq, 1u, d);
                uint32_t n_cands = s->arg_groups * s->cand_per_tg;
                struct { uint64_t h1b_off; uint32_t vocab, dim, cand_per_tg, n_tgs; } h1p = {
                    w_h1b->rel_off, s->vocab_size, d, s->cand_per_tg, s->arg_groups
                };
                if (g_glm_pso_h1b_s1_xsh && d <= 6656u && (d % 128u) == 0u && (w_h1b->rel_off & 15u) == 0u) {
                    [e setComputePipelineState:g_glm_pso_h1b_s1_xsh];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bh offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_score) offset:0 atIndex:2];
                    [e setBuffer:glm_b(s->buf_cand_idx) offset:0 atIndex:3];
                    [e setBytes:&h1p length:sizeof(h1p) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [e setComputePipelineState:g_glm_pso_h1b_s1];
                    [e setBuffer:glm_b(s->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                    [e setBuffer:bh offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_cand_score) offset:0 atIndex:2];
                    [e setBuffer:glm_b(s->buf_cand_idx) offset:0 atIndex:3];
                    [e setBytes:&h1p length:sizeof(h1p) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                struct { uint64_t w_off; uint32_t vocab, dim, n_cands, act_quant; float out_scale, softcap; } rfp = {
                    w_lm->rel_off, s->vocab_size, d, n_cands, (uint32_t)s->act_quant, s->logit_scale, s->final_logit_softcap
                };
                [e setComputePipelineState:g_glm_pso_h1b_ref];
                [e setBuffer:glm_b(s->span_bufs[w_lm->span_idx]) offset:0 atIndex:0];
                [e setBuffer:bh offset:0 atIndex:1];
                [e setBuffer:bhq offset:0 atIndex:2];
                [e setBuffer:bhsc offset:0 atIndex:3];
                [e setBuffer:glm_b(s->buf_xblk_sum) offset:0 atIndex:4];
                [e setBuffer:glm_b(s->buf_cand_idx) offset:0 atIndex:5];
                [e setBuffer:glm_b(s->buf_cand_logit) offset:0 atIndex:6];
                [e setBytes:&rfp length:sizeof(rfp) atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_cands + 3u) / 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t n; } cap = { n_cands };
                [e setComputePipelineState:g_glm_pso_h1b_arg];
                [e setBuffer:glm_b(s->buf_cand_logit) offset:0 atIndex:0];
                [e setBuffer:glm_b(s->buf_cand_idx) offset:0 atIndex:1];
                [e setBuffer:glm_b(s->buf_out_tok) offset:0 atIndex:2];
                [e setBytes:&cap length:sizeof(cap) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (s->cpu_head_refine) {
                cpu_head_mode = 3;
            } else {
                if (w_lm->ggml_type == 100u) glm_enc_blksum(e, s, bh, bhq, 1u, d);
                glm_enc_linear(e, s, w_lm, bh, bhq, bhsc, bl, 1u, s->vocab_size, d, s->logit_scale, s->final_logit_softcap);

                if (want_argmax) {
                    struct { uint32_t n; } a1p = { s->vocab_size };
                    [e setComputePipelineState:g_glm_pso_arg1];
                    [e setBuffer:bl offset:0 atIndex:0];
                    [e setBuffer:glm_b(s->buf_arg_val) offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_arg_idx) offset:0 atIndex:2];
                    [e setBytes:&a1p length:sizeof(a1p) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(s->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t n; } a2p = { s->arg_groups };
                    [e setComputePipelineState:g_glm_pso_arg2];
                    [e setBuffer:glm_b(s->buf_arg_val) offset:0 atIndex:0];
                    [e setBuffer:glm_b(s->buf_arg_idx) offset:0 atIndex:1];
                    [e setBuffer:glm_b(s->buf_out_tok) offset:0 atIndex:2];
                    [e setBytes:&a2p length:sizeof(a2p) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }

        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSError *cerr = cb.error;
            glm_set_err(s, cerr ? [[cerr localizedDescription] UTF8String] : "Metal command buffer failed");
            return -5;
        }
        s->pos += seq_q;
        if (cpu_head_mode == 1) {
            uint32_t n_cands = s->arg_groups * s->cand_per_tg;
            const uint32_t *cidx = (const uint32_t *)[glm_b(s->buf_cand_idx) contents];
            float *clog = (float *)[glm_b(s->buf_cand_logit) contents];
            glm_cpu_refine_q4_g256(s, (const float *)[glm_b(s->buf_h) contents], cidx, 1u, n_cands, s->logit_scale, s->final_logit_softcap, clog);
            float bv = -INFINITY;
            uint32_t bi = 0u;
            for (uint32_t i = 0; i < n_cands; ++i) {
                float v = clog[i];
                uint32_t id = cidx[i];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
            if (out_tok) *out_tok = bi;
        } else if (cpu_head_mode == 2) {
            uint32_t n_cands = s->arg_groups * s->cand_per_tg;
            const uint32_t *cidx = (const uint32_t *)[glm_b(s->buf_cand_idx_b) contents];
            float *clog = (float *)[glm_b(s->buf_cand_logit_b) contents];
            glm_cpu_refine_q4_g256(s, (const float *)[glm_b(s->buf_h) contents], cidx, seq_q, n_cands, s->logit_scale, s->final_logit_softcap, clog);
            if (out_tok) {
                for (uint32_t t = 0; t < seq_q; ++t) {
                    const uint32_t *rc = cidx + (size_t)t * (size_t)n_cands;
                    const float *rl = clog + (size_t)t * (size_t)n_cands;
                    float bv = -INFINITY;
                    uint32_t bi = 0u;
                    for (uint32_t i = 0; i < n_cands; ++i) {
                        float v = rl[i];
                        uint32_t id = rc[i];
                        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                    }
                    out_tok[t] = bi;
                }
            }
        } else if (cpu_head_mode == 3) {
            float *lg = (float *)[glm_b(s->buf_logits) contents];
            glm_cpu_full_logits_q4_g256(s, (const float *)[glm_b(s->buf_h) contents], s->logit_scale, s->final_logit_softcap, lg);
            if (want_argmax && out_tok) {
                float bv = -INFINITY;
                uint32_t bi = 0u;
                for (uint32_t i = 0; i < s->vocab_size; ++i) {
                    if (lg[i] > bv) { bv = lg[i]; bi = i; }
                }
                *out_tok = bi;
            }
            if (want_logits == 1 && out_logits) {
                memcpy(out_logits, lg, (size_t)s->vocab_size * sizeof(float));
            }
        } else {
            if (want_logits == 2 && out_tok) {
                memcpy(out_tok, [glm_b(s->buf_verify_toks) contents], (size_t)seq_q * sizeof(uint32_t));
            } else if (want_argmax && out_tok) {
                *out_tok = *(const uint32_t *)[glm_b(s->buf_out_tok) contents];
            }
            if (want_logits == 1 && out_logits) {
                memcpy(out_logits, [glm_b(s->buf_logits) contents], (size_t)s->vocab_size * sizeof(float));
            }
        }
    }
    return 0;
}

int32_t marrow_run_glimmer_prefill(uint64_t handle, const uint32_t *tokens, uint64_t count, float *out_logits, uint64_t logits_cap, uint32_t *out_next) {
    GlmSession *s = glm_get(handle);
    if (!s || !tokens || count == 0u) return -1;
    int want_l = (out_logits != NULL && logits_cap >= (uint64_t)s->vocab_size) ? 1 : 0;
    uint64_t off = 0u;
    while (off < count) {
        uint64_t rem = count - off;
        uint32_t take = (rem > (uint64_t)s->prefill_chunk) ? s->prefill_chunk : (uint32_t)rem;
        int is_last = (off + take == count);
        int32_t rc = glm_run_chunk(
            s, tokens + off, take,
            is_last && want_l,
            is_last && out_next != NULL,
            out_next, want_l ? out_logits : NULL
        );
        if (rc != 0) return rc;
        off += take;
    }
    return 0;
}

int32_t marrow_run_glimmer_decode_greedy(uint64_t handle, uint32_t token_id, uint32_t *out_next) {
    GlmSession *s = glm_get(handle);
    if (!s || !out_next) return -1;
    return glm_run_chunk(s, &token_id, 1u, 0, 1, out_next, NULL);
}

int32_t marrow_run_glimmer_decode_steps(uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t *out_tokens) {
    GlmSession *s = glm_get(handle);
    if (!s || !out_tokens) return -1;
    uint32_t cur = first_token;
    for (uint64_t i = 0; i < n_steps; ++i) {
        uint32_t nxt = 0;
        int32_t rc = glm_run_chunk(s, &cur, 1u, 0, 1, &nxt, NULL);
        if (rc != 0) return rc;
        out_tokens[i] = nxt;
        cur = nxt;
    }
    return 0;
}

int32_t marrow_run_glimmer_reset(uint64_t handle) {
    GlmSession *s = glm_get(handle);
    if (!s) return -1;
    s->pos = 0u;
    return 0;
}

int32_t marrow_run_glimmer_truncate(uint64_t handle, uint64_t new_pos) {
    GlmSession *s = glm_get(handle);
    if (!s) return -1;
    if (new_pos < (uint64_t)s->pos) s->pos = (uint32_t)new_pos;
    return 0;
}

int32_t marrow_run_glimmer_thermal_state(void) {
    return (int32_t)[[NSProcessInfo processInfo] thermalState];
}

int32_t marrow_run_glimmer_stats(
    uint64_t handle,
    uint64_t *out_u64, uint64_t u_cap, /* weight_bytes, kv_bytes, working_set, allocated, pos, n_spans */
    double *out_f64, uint64_t f_cap    /* mmap_ms, metallib_ms, pso_ms */
) {
    GlmSession *s = glm_get(handle);
    if (!s) return -1;
    if (out_u64 && u_cap >= 6u) {
        out_u64[0] = s->weight_bytes;
        out_u64[1] = s->kv_bytes;
        out_u64[2] = s->working_set_bytes;
        out_u64[3] = (uint64_t)[g_device currentAllocatedSize];
        out_u64[4] = (uint64_t)s->pos;
        out_u64[5] = (uint64_t)s->n_spans;
    }
    if (out_f64 && f_cap >= 3u) {
        out_f64[0] = s->mmap_ms;
        out_f64[1] = s->metallib_ms;
        out_f64[2] = s->pso_ms;
    }
    return 0;
}

int32_t marrow_run_glimmer_set_exact_head(uint64_t handle, int32_t exact) {
    GlmSession *s = glm_get(handle);
    if (!s) return -1;
    s->exact_lm_head = exact ? 1 : 0;
    return 0;
}

int32_t marrow_run_glimmer_verify_greedy(uint64_t handle, const uint32_t *tokens, uint64_t count, uint32_t *out_tokens) {
    GlmSession *s = glm_get(handle);
    if (!s || !tokens || !out_tokens || count == 0u || count > 16u) return -1;
    return glm_run_chunk(s, tokens, (uint32_t)count, 2, 0, out_tokens, NULL);
}

int32_t marrow_run_glimmer_last_error(uint64_t handle, uint8_t *dst, uint64_t cap, uint64_t *out_len) {
    GlmSession *s = glm_get(handle);
    if (!dst || cap == 0 || !out_len) return -1;
    const char *msg = s ? s->last_error : "invalid handle";
    size_t len = strlen(msg);
    if (len > (size_t)cap) len = (size_t)cap;
    memcpy(dst, msg, len);
    *out_len = (uint64_t)len;
    return 0;
}

#endif /* MARROW_METAL_GLIMMER_H */
