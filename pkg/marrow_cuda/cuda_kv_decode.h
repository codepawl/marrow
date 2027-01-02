/* GPU-resident KV-cache decode session with fused QKV/SwiGLU and CUDAGraph decode replay on CUDA. */
#ifndef MARROW_CUDA_KV_DECODE_H
#define MARROW_CUDA_KV_DECODE_H

#define CUDA_KV_PROMPT_SLOTS 8u

typedef struct {
    uint64_t rows;
    int mode;
} CudaKvPromptKey;

typedef struct {
    int32_t kind; /* 0=F32, 1=FP16, 2=INT8, 3=INT4, 4=GGML_Q4_K, 5=GGML_Q5_K, 6=GGML_Q6_K, 7=GGML_Q8_0, 8=packed GGUF with FP activations */
    int32_t ggml_type;
    uint64_t rows;
    uint64_t cols;
    uint64_t group_size;
    uint64_t d_f32;
    uint64_t d_f16;
    /* Only the first group member owns storage. Every member, including the
     * first one, can replace its view during upload without freeing siblings. */
    uint64_t pack_base;
    uint64_t pack_bytes;
    int32_t pack_view;
    uint64_t d_q;
    uint64_t d_scales;
    uint64_t d_zeros;
    uint64_t bytes;
} CudaKvWeight;

typedef struct {
    int32_t active;
    int32_t finalized;
    int32_t single_prompt;
    int32_t paged_only;
    uint64_t act_seq;
    CUfunction prompt_projection;
    uint64_t depth;
    uint64_t dim;
    uint64_t hidden;
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t q_dim;
    uint64_t kv_dim;
    uint64_t vocab;
    uint64_t max_seq;
    float eps;
    float theta;
    int32_t mode; /* 0=F32, 1=FP16, 2=INT8, 3=INT4 */
    uint64_t group_size;
    uint64_t pos;
    int32_t d_pos_dirty;
    int32_t tied_lm_head;
    int32_t has_qkv_bias;
    int32_t rope_scale_type; /* 0=none, 1=linear, 2=llama3, 3=yarn */
    int32_t kv_dtype; /* 0=F32, 1=FP16, 2=INT8 */
    int32_t ffn_act; /* 0=SwiGLU, 1=GeGLU */
    int32_t rmsnorm_unit_offset;
    float attn_logit_softcap;
    float final_logit_softcap;
    uint64_t sliding_window;
    uint64_t swa_pattern;
    float rope_factor;
    float rope_low_freq;
    float rope_high_freq;
    uint64_t rope_orig_ctx;
    float rope_mscale;
    uint64_t d_inv_freq;

    uint64_t n_weights;
    CudaKvWeight* weights;
    uint64_t* d_q_norm;
    uint64_t* d_k_norm;
    uint64_t* d_q_bias;
    uint64_t* d_k_bias;
    uint64_t* d_v_bias;
    uint64_t* d_post_attn_norm;
    uint64_t* d_post_ffn_norm;

    uint64_t* k_cache;
    uint64_t* v_cache;
    uint64_t* k_scale;
    uint64_t* v_scale;
    uint64_t kv_bytes;
    uint64_t weight_bytes;

    /* Preallocated activation scratch (zero per-step allocations) */
    uint64_t d_tokens;
    uint64_t d_pos;
    uint64_t d_x;
    uint64_t d_h;
    uint64_t d_rstd;
    uint64_t d_q_in;
    uint64_t d_k_in;
    uint64_t d_v_in;
    uint64_t d_q_rot;
    uint64_t d_attn_out;
    uint64_t d_gate;
    uint64_t d_up;
    int32_t paired_scratch;
    int32_t shared_qkv;
    uint64_t d_logits;
    uint64_t d_argmax;
    uint64_t d_out_tokens;

    /* Per-session CUDA stream and scratch (zero cross-session mutable state) */
    CUstream stream;
    CUdeviceptr d_a16;
    size_t a16_bytes;
    CUdeviceptr d_b16;
    size_t b16_bytes;
    CUdeviceptr d_ws;
    size_t ws_bytes;
    CUdeviceptr d_q8_1;
    size_t q8_1_bytes;
    CUdeviceptr d_row_tmp;
    size_t row_tmp_bytes;
    uint64_t d_argmax_vals;
    uint64_t d_argmax_idxs;

    /* Captured CUDA Graphs for single-token decode */
    CUgraphExec graph_greedy;
    CUgraphExec graph_logits;
    int32_t graph_greedy_warmed;
    int32_t graph_logits_warmed;
    int32_t graph_greedy_failed;
    int32_t graph_logits_failed;
    uint64_t graph_greedy_a16;
    uint64_t graph_greedy_b16;
    uint64_t graph_greedy_q8;
    uint64_t graph_greedy_row;
    uint64_t graph_logits_a16;
    uint64_t graph_logits_b16;
    uint64_t graph_logits_q8;
    uint64_t graph_logits_row;
    /* Bounded cache for recurring prompt shapes. No input IDs or KV entries
     * are shared across requests. */
    CUgraphExec prompt_graph[CUDA_KV_PROMPT_SLOTS];
    // Gate/up shape and precision are fixed per session except for row count.
    uint64_t gate_plan_rows;
    int gate_plan_valid;
    cublasLtMatmulAlgo_t gate_plan;
    CudaKvPromptKey prompt_key[CUDA_KV_PROMPT_SLOTS];
    CudaKvPromptKey prompt_recent[CUDA_KV_PROMPT_SLOTS];
    uint64_t prompt_used[CUDA_KV_PROMPT_SLOTS];
    uint64_t prompt_clock;
    unsigned prompt_next;
    int32_t prompt_capture_failed;
    /* Pinned host staging for prompt token H2D and greedy argmax D2H. */
    uint32_t* h_tokens_pin;
    uint32_t* h_argmax_pin;
    uint64_t h_tokens_pin_cap;
    /* Explicit Q8_1 activation reuse tag for Q->K->V and Gate->Up DP4A groups. */
    uint64_t q8_last_x;
    uint64_t q8_last_seq;
    uint64_t q8_last_k;
} CudaKvSession;

#define CUDA_KV_MAX_SESSIONS 32
#define CUDA_KV_ARGMAX_BLOCKS 128u
typedef struct {
    CudaKvSession sessions[CUDA_KV_MAX_SESSIONS];
    int32_t ggml_loaded;
    CUfunction fn_quantize_q8_1;
    CUfunction fn_gemv_q4_k_dp4a;
    CUfunction fn_gemv_q4_k_swiglu_dp4a;
    CUfunction fn_gemv_q5_k_dp4a;
    CUfunction fn_gemv_q6_k_dp4a;
    CUfunction fn_q8_grouped_qkv;
    CUfunction fn_q8_fused_swiglu;
    CUfunction fn_gemv_q8_0_dp4a;
    CUfunction fn_deq_q4_k_f16;
    CUfunction fn_deq_q5_k_f16;
    CUfunction fn_deq_q6_k_f16;
    CUfunction fn_deq_q8_0_f16;
    CUfunction fn_deq_iq4_xs_f16;
    CUfunction fn_gemv_iq4_xs;
    CUfunction fn_swiglu_vec4;
    CUfunction fn_gemm_q4_k_dp4a;
    CUfunction fn_gemm_q4_k_dp4a_m16;
    CUfunction fn_gemm_q4_k_swiglu_dp4a;
    CUfunction fn_gemm_q5_k_dp4a;
    CUfunction fn_gemm_q6_k_dp4a;
    CUfunction fn_gemm_q6_k_dp4a_m16;
    CUfunction fn_gemm_q8_0_dp4a;
    CUfunction fn_gguf_gemv;
    CUfunction fn_gguf_qkv;
    CUfunction fn_gguf_swiglu;
    CUfunction fn_gguf_unpack;
    CUfunction fn_gguf_embed;
} MarrowDecode;
static MarrowDecode g_decode_devices[MARROW_CUDA_MAX_DEVICES];
#define g_decode (g_decode_devices[g_active_dev_idx])

static void kv_ensure_ggml_fns(void) {
    if (g_decode.ggml_loaded || !g_train.mod) return;
    g_decode.ggml_loaded = 1;
    if (p_cuModuleGetFunction(&g_decode.fn_gguf_qkv, g_train.mod, "t_gguf_qkv_f32") != 0) g_decode.fn_gguf_qkv = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gguf_swiglu, g_train.mod, "t_gguf_swiglu_f32") != 0) g_decode.fn_gguf_swiglu = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gguf_gemv, g_train.mod, "t_gguf_gemv_f32") != 0) g_decode.fn_gguf_gemv = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gguf_unpack, g_train.mod, "t_gguf_unpack_f16") != 0) g_decode.fn_gguf_unpack = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gguf_embed, g_train.mod, "t_gguf_embed_f32") != 0) g_decode.fn_gguf_embed = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_quantize_q8_1, g_train.mod, "t_quantize_q8_1_f32") != 0) g_decode.fn_quantize_q8_1 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemv_q4_k_dp4a, g_train.mod, "t_gemv_q4_k_dp4a_splitk_f32") != 0) g_decode.fn_gemv_q4_k_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemv_q4_k_swiglu_dp4a, g_train.mod, "t_gemv_q4_k_swiglu_dp4a_splitk_f32") != 0) g_decode.fn_gemv_q4_k_swiglu_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemv_q5_k_dp4a, g_train.mod, "t_gemv_q5_k_dp4a_splitk_f32") != 0) g_decode.fn_gemv_q5_k_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemv_q6_k_dp4a, g_train.mod, "t_gemv_q6_k_dp4a_splitk_f32") != 0) g_decode.fn_gemv_q6_k_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_q8_grouped_qkv, g_train.mod, "t_q8_grouped_qkv") != 0) g_decode.fn_q8_grouped_qkv = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_q8_fused_swiglu, g_train.mod, "t_q8_fused_swiglu") != 0) g_decode.fn_q8_fused_swiglu = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemv_q8_0_dp4a, g_train.mod, "t_gemv_q8_0_dp4a_splitk_f32") != 0) g_decode.fn_gemv_q8_0_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q4_k_dp4a, g_train.mod, "t_gemm_q4_k_dp4a_f32") != 0) g_decode.fn_gemm_q4_k_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q4_k_dp4a_m16, g_train.mod, "t_gemm_q4_k_dp4a_m16_f32") != 0) g_decode.fn_gemm_q4_k_dp4a_m16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q4_k_swiglu_dp4a, g_train.mod, "t_gemm_q4_k_swiglu_dp4a_f32") != 0) g_decode.fn_gemm_q4_k_swiglu_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q5_k_dp4a, g_train.mod, "t_gemm_q5_k_dp4a_f32") != 0) g_decode.fn_gemm_q5_k_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q6_k_dp4a, g_train.mod, "t_gemm_q6_k_dp4a_f32") != 0) g_decode.fn_gemm_q6_k_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q6_k_dp4a_m16, g_train.mod, "t_gemm_q6_k_dp4a_m16_f32") != 0) g_decode.fn_gemm_q6_k_dp4a_m16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemm_q8_0_dp4a, g_train.mod, "t_gemm_q8_0_dp4a_f32") != 0) g_decode.fn_gemm_q8_0_dp4a = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_deq_q4_k_f16, g_train.mod, "t_deq_q4_k_to_f16") != 0) g_decode.fn_deq_q4_k_f16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_deq_q5_k_f16, g_train.mod, "t_deq_q5_k_to_f16") != 0) g_decode.fn_deq_q5_k_f16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_deq_q6_k_f16, g_train.mod, "t_deq_q6_k_to_f16") != 0) g_decode.fn_deq_q6_k_f16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_deq_q8_0_f16, g_train.mod, "t_deq_q8_0_to_f16") != 0) g_decode.fn_deq_q8_0_f16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_deq_iq4_xs_f16, g_train.mod, "t_deq_iq4_xs_to_f16") != 0) g_decode.fn_deq_iq4_xs_f16 = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_gemv_iq4_xs, g_train.mod, "t_gemv_iq4_xs_f32") != 0) g_decode.fn_gemv_iq4_xs = NULL;
    if (p_cuModuleGetFunction(&g_decode.fn_swiglu_vec4, g_train.mod, "t_swiglu_fwd_vec4_f32") != 0) g_decode.fn_swiglu_vec4 = NULL;
}

static CUstream kv_stream(const CudaKvSession* s) {
    return (s && s->stream) ? s->stream : g_train.stream;
}

static void kv_launch_1d_s(CUfunction fn, uint64_t n, void** params, CUstream stream) {
    if (n == 0 || !fn) return;
    unsigned int threads = 256u;
    unsigned int blocks = (unsigned int)((n + 255u) / 256u);
    p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, params, NULL);
}

static int32_t kv_ensure_tmp_s(CUdeviceptr* ptr, size_t* cap, size_t need) {
    if (need == 0) return 0;
    if (*cap >= need && *ptr != 0) return 0;
    if (g_train.graph_capturing) return -20;
    if (*ptr != 0) {
        p_cuMemFree_v2(*ptr);
        *ptr = 0;
        *cap = 0;
    }
    size_t alloc_sz = (need + 4095u) & ~((size_t)4095u);
    if (p_cuMemAlloc_v2(ptr, alloc_sz) != 0) {
        *ptr = 0;
        *cap = 0;
        return -1;
    }
    *cap = alloc_sz;
    return 0;
}

static int32_t kv_launch_gemm_f32_s(
    CudaKvSession* s,
    int32_t trans_a, int32_t trans_b,
    uint64_t m, uint64_t n, uint64_t k,
    float alpha, uint64_t d_a, uint64_t d_b,
    float beta, uint64_t d_c
) {
    TrGemmCacheEntry* e = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
    if (!e) return -21;
    CUdeviceptr ws = (s && s->d_ws) ? s->d_ws : g_train.ws;
    size_t ws_b = (s && s->d_ws) ? s->ws_bytes : g_tr_ws_bytes;
    cublasStatus_t st = p_cublasLtMatmul(
        g_lt, e->desc, &alpha,
        (const void*)(uintptr_t)d_b, e->lb,
        (const void*)(uintptr_t)d_a, e->la,
        &beta,
        (const void*)(uintptr_t)d_c, e->lc,
        (void*)(uintptr_t)d_c, e->lc,
        &e->algo, (void*)(uintptr_t)ws, ws_b, kv_stream(s)
    );
    if (st == 0) g_train.f32_hits += 1u;
    return (int32_t)st;
}

static void kv_launch_argmax_s(const CudaKvSession* s) {
    CUstream st = kv_stream(s);
    if (g_train.fn_argmax_s1 && g_train.fn_argmax_s2 && s->d_argmax_vals && s->d_argmax_idxs) {
        uint32_t blocks = (uint32_t)((s->vocab + 255u) / 256u);
        if (blocks == 0u) blocks = 1u;
        if (blocks > CUDA_KV_ARGMAX_BLOCKS) blocks = CUDA_KV_ARGMAX_BLOCKS;
        void* p1[4] = { (void*)&s->d_logits, (void*)&s->d_argmax_vals, (void*)&s->d_argmax_idxs, (void*)&s->vocab };
        p_cuLaunchKernel(g_train.fn_argmax_s1, blocks, 1, 1, 256, 1, 1, 0, st, p1, NULL);
        void* p2[4] = { (void*)&s->d_argmax_vals, (void*)&s->d_argmax_idxs, (void*)&s->d_argmax, &blocks };
        p_cuLaunchKernel(g_train.fn_argmax_s2, 1, 1, 1, 256, 1, 1, 0, st, p2, NULL);
        return;
    }
    void* ap[3] = { (void*)&s->d_logits, (void*)&s->d_argmax, (void*)&s->vocab };
    p_cuLaunchKernel(g_train.fn_argmax_f32, 1, 1, 1, 256, 1, 1, 0, st, ap, NULL);
}

/* The rotated queries are live only from RoPE through attention. While
 * projecting on the same stream, we can borrow them for the input cast.
 * Down projection instead borrows the up branch consumed by SwiGLU.
 * Check the exact session inputs so paged batches retain their own scratch. */
static CUdeviceptr kv_cast_scratch(const CudaKvSession* s, uint64_t x, uint64_t count) {
    if (!s || !s->stream) return 0;
    uint64_t qd = s->q_dim ? s->q_dim : s->dim;
    uint64_t act_seq = (s->act_seq > 0u) ? s->act_seq : s->max_seq;
    int attention = x >= s->d_attn_out && x - s->d_attn_out < act_seq * qd * sizeof(float);
    if ((x == s->d_h || attention) && count <= 2u * act_seq * qd) return s->d_q_rot;
    if (x == s->d_gate && count <= 2u * act_seq * s->hidden) return s->d_up;
    return 0;
}

static void kv_launch_cast_a16_s(CudaKvSession* s, uint64_t d_x, uint64_t na, CUdeviceptr dst) {
    CUstream st = kv_stream(s);
    if (g_train.fn_f32_to_f16_v2 && ((na & 1u) == 0u)) {
        uint64_t n2 = na >> 1;
        void* pa[3] = { &d_x, &dst, &n2 };
        kv_launch_1d_s(g_train.fn_f32_to_f16_v2, n2, pa, st);
    } else {
        void* pa[3] = { &d_x, &dst, &na };
        kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st);
    }
}

static uint32_t kv_pow2_shift(uint32_t val, int32_t* is_pow2) {
    if (val > 0u && ((val & (val - 1u)) == 0u)) {
        *is_pow2 = 1;
        uint32_t sh = 0u;
        uint32_t tmp = val;
        while (tmp > 1u) { tmp >>= 1; sh += 1u; }
        return sh;
    }
    *is_pow2 = 0;
    return 0u;
}

static CudaKvSession* kv_get_session(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)CUDA_KV_MAX_SESSIONS) return NULL;
    CudaKvSession* s = &g_decode.sessions[handle - 1u];
    return s->active ? s : NULL;
}

static void kv_free_weight(CudaKvWeight* w) {
    if (w->d_f32) { marrow_cuda_train_free(w->d_f32); w->d_f32 = 0; }
    if (w->d_f16 && !w->pack_view) marrow_cuda_train_free(w->d_f16);
    w->d_f16 = 0;
    w->pack_view = 0;
    if (w->d_q) { marrow_cuda_train_free(w->d_q); w->d_q = 0; }
    if (w->d_scales) { marrow_cuda_train_free(w->d_scales); w->d_scales = 0; }
    if (w->d_zeros) { marrow_cuda_train_free(w->d_zeros); w->d_zeros = 0; }
    w->bytes = 0;
}

static int32_t kv_is_proj_weight(const CudaKvSession* s, uint64_t idx) {
    if (idx == 0u) return 0; /* tok_emb stays F32 */
    if (idx == s->n_weights - 2u) return 0; /* final rmsnorm */
    if (idx == s->n_weights - 1u) return 1; /* lm_head */
    uint64_t rel = (idx - 1u) % 9u;
    if (rel == 0u || rel == 5u) return 0; /* norm1, norm2 */
    return 1; /* q, k, v, o, gate, up, down */
}

static void kv_weight_dims(const CudaKvSession* s, uint64_t idx, uint64_t* out_rows, uint64_t* out_cols) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    if (idx == 0u) { *out_rows = s->vocab; *out_cols = s->dim; return; }
    if (idx == s->n_weights - 2u) { *out_rows = s->dim; *out_cols = 1u; return; }
    if (idx == s->n_weights - 1u) { *out_rows = s->vocab; *out_cols = s->dim; return; }
    uint64_t rel = (idx - 1u) % 9u;
    switch (rel) {
        case 0u: *out_rows = s->dim; *out_cols = 1u; break;
        case 1u: *out_rows = qd; *out_cols = s->dim; break;
        case 2u: *out_rows = s->kv_dim; *out_cols = s->dim; break;
        case 3u: *out_rows = s->kv_dim; *out_cols = s->dim; break;
        case 4u: *out_rows = s->dim; *out_cols = qd; break;
        case 5u: *out_rows = s->dim; *out_cols = 1u; break;
        case 6u: *out_rows = s->hidden; *out_cols = s->dim; break;
        case 7u: *out_rows = s->hidden; *out_cols = s->dim; break;
        default: *out_rows = s->dim; *out_cols = s->hidden; break;
    }
}

/* Avoid the cuBLASLt first-use cost for small, one-shot CLI prompts.
 * Persistent sessions keep cuBLASLt for higher steady-state throughput.
 * Missing symbols (old cubins or pre-Ampere FP16) fall back once per session. */
static CUfunction kv_prefill_projection(CudaKvSession* s) {
    if (!s->prompt_projection) {
        const char* name = s->mode ? "t_prefill_f16" : "t_prefill_f32";
        CUfunction fn = NULL;
        if (p_cuModuleGetFunction(&fn, g_train.mod, name) != 0) {
            s->single_prompt = 0;
            return NULL;
        }
        s->prompt_projection = fn;
    }
    return s->prompt_projection;
}

static int kv_matmul_fp16(TrGemmCacheEntry* e, CUdeviceptr weight, CUdeviceptr x,
                          CUdeviceptr y, float beta, CUdeviceptr ws, size_t ws_bytes, CUstream st) {
    float alpha = 1.f;
    cublasStatus_t rc = p_cublasLtMatmul(g_lt, e->desc, &alpha,
        (const void*)(uintptr_t)weight, e->lb, (const void*)(uintptr_t)x, e->la, &beta,
        (const void*)(uintptr_t)y, e->lc, (void*)(uintptr_t)y, e->lc,
        &e->algo, (void*)(uintptr_t)ws, ws_bytes, st);
    if (rc == 0) g_train.f16_hits++;
    return rc == 0;
}

static inline int32_t kv_ggml_use_dp4a(uint64_t seq_q, uint64_t n, uint64_t k) {
    if (seq_q <= 16u) return 1;
    if (seq_q <= 32u && (n * k) > (64ull * 1024ull * 1024ull)) return 1;
    return 0;
}

static int32_t kv_linear_dispatch_s(
    CudaKvSession* s,
    const CudaKvWeight* w,
    uint64_t d_x, uint64_t d_y,
    uint64_t seq_q, uint64_t n, uint64_t k,
    int32_t add_to_out,
    int32_t reuse_a16
) {
    if (seq_q == 0u || n == 0u || k == 0u) return 0;
    CUstream st = kv_stream(s);
    CUdeviceptr* a16_slot = (s && s->stream) ? &s->d_a16 : &g_train.a16;
    size_t* a16_cap = (s && s->stream) ? &s->a16_bytes : &g_train.a16_bytes;
    CUdeviceptr scratch = seq_q >= 2u ? kv_cast_scratch(s, d_x, seq_q * k) : 0;
    if (scratch) a16_slot = &scratch;
    CUdeviceptr* b16_slot = (s && s->stream) ? &s->d_b16 : &g_train.b16;
    size_t* b16_cap = (s && s->stream) ? &s->b16_bytes : &g_train.b16_bytes;
    CUdeviceptr ws = (s && s->d_ws) ? s->d_ws : g_train.ws;
    size_t ws_b = (s && s->d_ws) ? s->ws_bytes : g_tr_ws_bytes;

    if (seq_q >= 4u && seq_q <= 128u && s && s->single_prompt &&
        s->dim <= 768u && w->kind == s->mode &&
        n <= 4096u && k <= 4096u && (n & 31u) == 0u && (k & 15u) == 0u &&
        (d_x == s->d_h || d_x == s->d_attn_out || d_x == s->d_gate) &&
        (w->kind == 0 || (w->kind == 1 && scratch))) {
        CUfunction fn = kv_prefill_projection(s);
        if (fn) {
            unsigned m32 = (unsigned)seq_q, n32 = (unsigned)n, k32 = (unsigned)k;
            uint64_t a = w->kind ? scratch : d_x;
            uint64_t b = w->kind ? w->d_f16 : w->d_f32;
            if (w->kind && !reuse_a16) kv_launch_cast_a16_s(s, d_x, seq_q * k, scratch);
            unsigned rows = w->kind ? 16u : 32u;
            unsigned threads = w->kind ? 64u : 128u;
            void* params[] = { &a, &b, &d_y, &m32, &n32, &k32, &add_to_out };
            CUresult rc = p_cuLaunchKernel(fn, n32 / 32u, (m32 + rows - 1u) / rows, 1,
                                          threads, 1, 1, 0, st, params, NULL);
            if (rc != 0) return (int32_t)rc;
            if (w->kind) g_train.f16_hits++;
            else g_train.f32_hits++;
            return 0;
        }
    }

    CudaKvWeight expanded;
    if (w->kind == 8) {
        uint64_t raw = w->d_q;
        int32_t type = w->ggml_type;
        uint64_t count = n * k;
        if (seq_q < 4u || n < 16u || k < 16u ||
            kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)count * 2u) != 0) {
            void* params[] = { &d_x, &raw, &d_y, &n, &k, &type, &add_to_out };
            return p_cuLaunchKernel(g_decode.fn_gguf_gemv, (unsigned int)((n + 3u) / 4u),
                (unsigned int)seq_q, 1, 128, 1, 1, 0, st, params, NULL);
        }
        void* params[] = { &raw, b16_slot, &count, &type };
        kv_launch_1d_s(g_decode.fn_gguf_unpack, count, params, st);
        expanded = *w;
        expanded.kind = 1;
        expanded.d_f16 = *b16_slot;
        w = &expanded;
    }

    if (w->kind == 9 && w->d_q != 0u) {
        kv_ensure_ggml_fns();
        if (((int32_t)k & 255) == 0) {
            if (seq_q == 1u && g_decode.fn_gemv_iq4_xs) {
                size_t row_need = add_to_out ? ((size_t)n * sizeof(float)) : 0u;
                if (!add_to_out || (s && kv_ensure_tmp_s(&s->d_row_tmp, &s->row_tmp_bytes, row_need) == 0)) {
                    uint64_t w_ptr = w->d_q;
                    uint64_t out_ptr = add_to_out ? (uint64_t)s->d_row_tmp : d_y;
                    int32_t n32 = (int32_t)n;
                    int32_t k32 = (int32_t)k;
                    void* gp[5] = { &w_ptr, &d_x, &out_ptr, &n32, &k32 };
                    if (p_cuLaunchKernel(g_decode.fn_gemv_iq4_xs, (unsigned int)n32, 1, 1, 128, 1, 1, 0, st, gp, NULL) != 0) return -28;
                    if (add_to_out) {
                        uint64_t one_n = n;
                        void* ap[4] = { &d_y, &out_ptr, &d_y, &one_n };
                        kv_launch_1d_s(g_train.fn_add, one_n, ap, st);
                    }
                    return 0;
                }
            }
            if (seq_q >= 2u && n >= 16u && k >= 16u && g_decode.fn_deq_iq4_xs_f16) {
                uint64_t na = seq_q * k;
                uint64_t nb = n * k;
                if ((reuse_a16 || scratch || kv_ensure_tmp_s(a16_slot, a16_cap, (size_t)na * 2u) == 0) &&
                    kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)nb * 2u) == 0) {
                    TrGemmCacheEntry* e16 = tr_get_gemm_entry(0, 1, seq_q, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
                    if (e16) {
                        if (!reuse_a16) {
                            if (s && s->stream) kv_launch_cast_a16_s(s, d_x, na, *a16_slot);
                            else { void* pa[3] = { &d_x, a16_slot, &na }; kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st); }
                        }
                        uint64_t w_ptr = w->d_q;
                        uint64_t b16_ptr = (uint64_t)(*b16_slot);
                        int32_t n32 = (int32_t)n;
                        int32_t k32 = (int32_t)k;
                        uint32_t total_blks = (uint32_t)(n * (k >> 8));
                        void* dp[4] = { &w_ptr, &b16_ptr, &n32, &k32 };
                        p_cuLaunchKernel(g_decode.fn_deq_iq4_xs_f16, (total_blks + 3u) / 4u, 1, 1, 128, 1, 1, 0, st, dp, NULL);
                        float alpha = 1.0f;
                        float beta = add_to_out ? 1.0f : 0.0f;
                        cublasStatus_t cst = p_cublasLtMatmul(
                            g_lt, e16->desc, &alpha,
                            (const void*)(uintptr_t)(*b16_slot), e16->lb,
                            (const void*)(uintptr_t)(*a16_slot), e16->la,
                            &beta,
                            (const void*)(uintptr_t)d_y, e16->lc,
                            (void*)(uintptr_t)d_y, e16->lc,
                            &e16->algo, (void*)(uintptr_t)ws, ws_b, st
                        );
                        if (cst == 0) { g_train.f16_hits += 1u; return 0; }
                    }
                }
            }
        }
        return -29;
    }

    if (w->kind >= 4 && w->kind <= 7 && w->d_q != 0u) {
        kv_ensure_ggml_fns();
        int32_t blk_elems = (w->kind == 7) ? 32 : 256;
        if (((int32_t)k & (blk_elems - 1)) == 0) {
            if (seq_q == 1u && s && g_decode.fn_quantize_q8_1) {
                CUfunction gemv_fn = (w->kind == 4) ? g_decode.fn_gemv_q4_k_dp4a
                                   : (w->kind == 5) ? g_decode.fn_gemv_q5_k_dp4a
                                   : (w->kind == 6) ? g_decode.fn_gemv_q6_k_dp4a
                                                    : g_decode.fn_gemv_q8_0_dp4a;
                size_t q8_need = (size_t)(k >> 5) * 48u;
                size_t row_need = add_to_out ? ((size_t)n * sizeof(float)) : 0u;
                if (gemv_fn &&
                    kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0 &&
                    (!add_to_out || kv_ensure_tmp_s(&s->d_row_tmp, &s->row_tmp_bytes, row_need) == 0)) {
                    uint64_t q8_ptr = (uint64_t)s->d_q8_1;
                    int32_t n_q8 = (int32_t)(k >> 5);
                    if (reuse_a16 == 0) {
                        void* qp[3] = { &d_x, &q8_ptr, &n_q8 };
                        unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
                        if (p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL) != 0) return -28;
                    }
                    uint64_t w_ptr = w->d_q;
                    uint64_t out_ptr = add_to_out ? (uint64_t)s->d_row_tmp : d_y;
                    int32_t n32 = (int32_t)n;
                    int32_t k32 = (int32_t)k;
                    void* gp[5] = { &w_ptr, &q8_ptr, &out_ptr, &n32, &k32 };
                    if (p_cuLaunchKernel(gemv_fn, (unsigned int)n32, 1, 1, 128, 1, 1, 0, st, gp, NULL) != 0) return -28;
                    if (add_to_out) {
                        uint64_t one_n = n;
                        void* ap[4] = { &d_y, &out_ptr, &d_y, &one_n };
                        kv_launch_1d_s(g_train.fn_add, one_n, ap, st);
                    }
                    return 0;
                }
            }
            if (seq_q >= 2u && kv_ggml_use_dp4a(seq_q, n, k) && s && g_decode.fn_quantize_q8_1) {
                CUfunction gemm_fn = (w->kind == 4) ? g_decode.fn_gemm_q4_k_dp4a
                                   : (w->kind == 5) ? g_decode.fn_gemm_q5_k_dp4a
                                   : (w->kind == 6) ? g_decode.fn_gemm_q6_k_dp4a
                                                    : g_decode.fn_gemm_q8_0_dp4a;
                int32_t total_q8 = (int32_t)(seq_q * (k >> 5));
                size_t q8_need = (size_t)total_q8 * 48u;
                size_t row_need = add_to_out ? ((size_t)(seq_q * n) * sizeof(float)) : 0u;
                if (gemm_fn &&
                    kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0 &&
                    (!add_to_out || kv_ensure_tmp_s(&s->d_row_tmp, &s->row_tmp_bytes, row_need) == 0)) {
                    uint64_t q8_ptr = (uint64_t)s->d_q8_1;
                    int32_t have_q8 = (reuse_a16 != 0 && s->q8_last_x == d_x &&
                                       s->q8_last_seq == seq_q && s->q8_last_k == k);
                    if (!have_q8) {
                        void* qp[3] = { &d_x, &q8_ptr, &total_q8 };
                        unsigned int q_grid = (unsigned int)((total_q8 + 7) / 8);
                        if (p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL) != 0) return -28;
                        s->q8_last_x = d_x;
                        s->q8_last_seq = seq_q;
                        s->q8_last_k = k;
                    }
                    uint64_t w_ptr = w->d_q;
                    uint64_t out_ptr = add_to_out ? (uint64_t)s->d_row_tmp : d_y;
                    int32_t m32 = (int32_t)seq_q, n32 = (int32_t)n, k32 = (int32_t)k;
                    unsigned int grid_y = (unsigned int)((seq_q + 7u) / 8u);
                    if (seq_q >= 9u && w->kind == 4 && g_decode.fn_gemm_q4_k_dp4a_m16) {
                        gemm_fn = g_decode.fn_gemm_q4_k_dp4a_m16;
                        grid_y = (unsigned int)((seq_q + 15u) / 16u);
                    } else if (seq_q >= 9u && w->kind == 6 && g_decode.fn_gemm_q6_k_dp4a_m16) {
                        gemm_fn = g_decode.fn_gemm_q6_k_dp4a_m16;
                        grid_y = (unsigned int)((seq_q + 15u) / 16u);
                    }
                    void* gp[6] = { &w_ptr, &q8_ptr, &out_ptr, &m32, &n32, &k32 };
                    if (p_cuLaunchKernel(gemm_fn, (unsigned int)n32, grid_y, 1, 128, 1, 1, 0, st, gp, NULL) != 0) return -28;
                    if (add_to_out) {
                        uint64_t total_out = seq_q * n;
                        void* ap[4] = { &d_y, &out_ptr, &d_y, &total_out };
                        kv_launch_1d_s(g_train.fn_add, total_out, ap, st);
                    }
                    return 0;
                }
            }
            if (seq_q >= 2u && n >= 16u && k >= 16u) {
                CUfunction deq_fn = (w->kind == 4) ? g_decode.fn_deq_q4_k_f16
                                  : (w->kind == 5) ? g_decode.fn_deq_q5_k_f16
                                  : (w->kind == 6) ? g_decode.fn_deq_q6_k_f16
                                                   : g_decode.fn_deq_q8_0_f16;
                uint64_t na = seq_q * k;
                uint64_t nb = n * k;
                if (deq_fn &&
                    (reuse_a16 || scratch || kv_ensure_tmp_s(a16_slot, a16_cap, (size_t)na * 2u) == 0) &&
                    kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)nb * 2u) == 0) {
                    TrGemmCacheEntry* e16 = tr_get_gemm_entry(0, 1, seq_q, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
                    if (e16) {
                        if (!reuse_a16) {
                            if (s && s->stream) kv_launch_cast_a16_s(s, d_x, na, *a16_slot);
                            else { void* pa[3] = { &d_x, a16_slot, &na }; kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st); }
                        }
                        uint64_t w_ptr = w->d_q;
                        uint64_t b16_ptr = (uint64_t)(*b16_slot);
                        int32_t n32 = (int32_t)n;
                        int32_t k32 = (int32_t)k;
                        uint32_t total_blks = (uint32_t)(n * (k / (uint64_t)blk_elems));
                        void* dp[4] = { &w_ptr, &b16_ptr, &n32, &k32 };
                        p_cuLaunchKernel(deq_fn, (total_blks + 3u) / 4u, 1, 1, 128, 1, 1, 0, st, dp, NULL);
                        float alpha = 1.0f;
                        float beta = add_to_out ? 1.0f : 0.0f;
                        cublasStatus_t cst = p_cublasLtMatmul(
                            g_lt, e16->desc, &alpha,
                            (const void*)(uintptr_t)(*b16_slot), e16->lb,
                            (const void*)(uintptr_t)(*a16_slot), e16->la,
                            &beta,
                            (const void*)(uintptr_t)d_y, e16->lc,
                            (void*)(uintptr_t)d_y, e16->lc,
                            &e16->algo, (void*)(uintptr_t)ws, ws_b, st
                        );
                        if (cst == 0) { g_train.f16_hits += 1u; return 0; }
                    }
                }
            }
        }
        return -29;
    }
    if (w->kind == 2 && w->d_q != 0u && w->d_scales != 0u) {
        /* Fused small-batch W8A16 Tensor Core GEMM (seq_q = 2..32): reads INT8 weights once (1 B/param). */
        if (seq_q >= 2u && seq_q <= 32u && ((k & 31u) == 0u) && g_train.fn_gemm_q8_w8a16 &&
            n <= 0xFFFFFFFFu && k <= 0xFFFFFFFFu) {
            uint64_t na = seq_q * k;
            if (reuse_a16 || scratch || kv_ensure_tmp_s(a16_slot, a16_cap, (size_t)na * 2u) == 0) {
                if (!reuse_a16) {
                    if (s && s->stream) kv_launch_cast_a16_s(s, d_x, na, *a16_slot);
                    else { void* pa[3] = { &d_x, a16_slot, &na }; kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st); }
                }
                uint64_t a16_ptr = (uint64_t)(*a16_slot);
                uint64_t q_ptr = w->d_q;
                uint64_t s_ptr = w->d_scales;
                uint32_t m32 = (uint32_t)seq_q;
                uint32_t n32 = (uint32_t)n;
                uint32_t k32 = (uint32_t)k;
                unsigned int gx = (unsigned int)((n + 63u) / 64u);
                unsigned int gy = (unsigned int)((seq_q + 15u) / 16u);
                void* p[8] = { &a16_ptr, &q_ptr, &s_ptr, &d_y, &m32, &n32, &k32, &add_to_out };
                if (p_cuLaunchKernel(g_train.fn_gemm_q8_w8a16, gx, gy, 1, 128, 1, 1, 0, st, p, NULL) == 0) {
                    g_train.f16_hits += 1u;
                    return 0;
                }
            }
        }
        if (seq_q >= 4u && n >= 16u && k >= 16u && ((k & 3u) == 0u) && g_train.fn_deq_q8_f16_v4) {
            uint64_t na = seq_q * k;
            uint64_t nb = n * k;
            if ((reuse_a16 || scratch || kv_ensure_tmp_s(a16_slot, a16_cap, (size_t)na * 2u) == 0) &&
                kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)nb * 2u) == 0) {
                TrGemmCacheEntry* e16 = tr_get_gemm_entry(0, 1, seq_q, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
                if (e16) {
                    if (!reuse_a16) {
                        if (s && s->stream) kv_launch_cast_a16_s(s, d_x, na, *a16_slot);
                        else { void* pa[3] = { &d_x, a16_slot, &na }; kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st); }
                    }
                    uint64_t q_ptr = w->d_q;
                    uint64_t s_ptr = w->d_scales;
                    uint64_t b16_ptr = (uint64_t)(*b16_slot);
                    if (n <= 65535u && (k & 15u) == 0u && g_train.fn_deq_q8_f16_v16) {
                        uint32_t n32 = (uint32_t)n;
                        uint32_t k_div16 = (uint32_t)(k >> 4);
                        unsigned int dgx = (unsigned int)((k_div16 + 127u) / 128u);
                        void* dp[5] = { &q_ptr, &s_ptr, &b16_ptr, &n32, &k_div16 };
                        p_cuLaunchKernel(g_train.fn_deq_q8_f16_v16, dgx, (unsigned int)n32, 1, 128, 1, 1, 0, st, dp, NULL);
                    } else {
                        void* dp[5] = { &q_ptr, &s_ptr, &b16_ptr, &n, &k };
                        kv_launch_1d_s(g_train.fn_deq_q8_f16_v4, n * (k >> 2), dp, st);
                    }
                    float alpha = 1.0f;
                    float beta = add_to_out ? 1.0f : 0.0f;
                    cublasStatus_t cst = p_cublasLtMatmul(
                        g_lt, e16->desc, &alpha,
                        (const void*)(uintptr_t)(*b16_slot), e16->lb,
                        (const void*)(uintptr_t)(*a16_slot), e16->la,
                        &beta,
                        (const void*)(uintptr_t)d_y, e16->lc,
                        (void*)(uintptr_t)d_y, e16->lc,
                        &e16->algo, (void*)(uintptr_t)ws, ws_b, st
                    );
                    if (cst == 0) { g_train.f16_hits += 1u; return 0; }
                }
            }
        }
        if (seq_q >= 16u && kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)(n * k) * sizeof(float)) == 0) {
            uint64_t q_ptr = w->d_q;
            uint64_t s_ptr = w->d_scales;
            uint64_t tmp_w = (uint64_t)(*b16_slot);
            void* dp[5] = { &q_ptr, &s_ptr, &tmp_w, &n, &k };
            kv_launch_1d_s(g_train.fn_deq_q8, n * k, dp, st);
            float beta = add_to_out ? 1.0f : 0.0f;
            return kv_launch_gemm_f32_s(s, 0, 1, seq_q, n, k, 1.0f, d_x, tmp_w, beta, d_y);
        }
        unsigned int gx = (unsigned int)((n + 7u) / 8u);
        unsigned int gy = (unsigned int)seq_q;
        uint64_t q_ptr = w->d_q;
        uint64_t s_ptr = w->d_scales;
        void* p[7] = { &d_x, &q_ptr, &s_ptr, &d_y, &n, &k, &add_to_out };
        p_cuLaunchKernel(g_train.fn_gemm_q8, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        return 0;
    }
    if (w->kind == 3 && w->d_q != 0u && w->d_scales != 0u && w->d_zeros != 0u) {
        if (seq_q >= 2u && n >= 16u && k >= 16u && ((k & 7u) == 0u) && g_train.fn_deq_q4_f16_v8) {
            uint64_t na = seq_q * k;
            uint64_t nb = n * k;
            if ((reuse_a16 || scratch || kv_ensure_tmp_s(a16_slot, a16_cap, (size_t)na * 2u) == 0) &&
                kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)nb * 2u) == 0) {
                TrGemmCacheEntry* e16 = tr_get_gemm_entry(0, 1, seq_q, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
                if (e16) {
                    if (!reuse_a16) {
                        if (s && s->stream) kv_launch_cast_a16_s(s, d_x, na, *a16_slot);
                        else { void* pa[3] = { &d_x, a16_slot, &na }; kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st); }
                    }
                    uint64_t p_ptr = w->d_q;
                    uint64_t s_ptr = w->d_scales;
                    uint64_t z_ptr = w->d_zeros;
                    uint64_t b16_ptr = (uint64_t)(*b16_slot);
                    uint32_t n32 = (uint32_t)n;
                    uint32_t k32 = (uint32_t)k;
                    uint32_t gs32 = (uint32_t)w->group_size;
                    int32_t is_pow2 = 0;
                    uint32_t gs_shift = kv_pow2_shift(gs32, &is_pow2);
                    if (n <= 65535u && (k & 31u) == 0u && (w->group_size & 31u) == 0u && g_train.fn_deq_q4_f16_v32) {
                        uint32_t k_div32 = k32 >> 5;
                        uint32_t gs_div32 = gs32 >> 5;
                        int32_t div_pow2 = 0;
                        uint32_t div_shift = kv_pow2_shift(gs_div32, &div_pow2);
                        uint32_t groups_per_row = div_pow2 ? (k_div32 >> div_shift) : (k_div32 / gs_div32);
                        unsigned int dgx = (unsigned int)((k_div32 + 127u) / 128u);
                        void* dp[10] = { &p_ptr, &s_ptr, &z_ptr, &b16_ptr, &n32, &k_div32, &groups_per_row, &gs_div32, &div_shift, &div_pow2 };
                        p_cuLaunchKernel(g_train.fn_deq_q4_f16_v32, dgx, (unsigned int)n32, 1, 128, 1, 1, 0, st, dp, NULL);
                    } else {
                        void* dp[9] = { &p_ptr, &s_ptr, &z_ptr, &b16_ptr, &n32, &k32, &gs32, &gs_shift, &is_pow2 };
                        kv_launch_1d_s(g_train.fn_deq_q4_f16_v8, n * (k >> 3), dp, st);
                    }
                    float alpha = 1.0f;
                    float beta = add_to_out ? 1.0f : 0.0f;
                    cublasStatus_t cst = p_cublasLtMatmul(
                        g_lt, e16->desc, &alpha,
                        (const void*)(uintptr_t)(*b16_slot), e16->lb,
                        (const void*)(uintptr_t)(*a16_slot), e16->la,
                        &beta,
                        (const void*)(uintptr_t)d_y, e16->lc,
                        (void*)(uintptr_t)d_y, e16->lc,
                        &e16->algo, (void*)(uintptr_t)ws, ws_b, st
                    );
                    if (cst == 0) { g_train.f16_hits += 1u; return 0; }
                }
            }
        }
        if (seq_q >= 16u && kv_ensure_tmp_s(b16_slot, b16_cap, (size_t)(n * k) * sizeof(float)) == 0) {
            uint64_t p_ptr = w->d_q;
            uint64_t s_ptr = w->d_scales;
            uint64_t z_ptr = w->d_zeros;
            uint64_t tmp_w = (uint64_t)(*b16_slot);
            uint64_t gs = w->group_size;
            void* dp[7] = { &p_ptr, &s_ptr, &z_ptr, &tmp_w, &n, &k, &gs };
            kv_launch_1d_s(g_train.fn_deq_q4, n * (k >> 1), dp, st);
            float beta = add_to_out ? 1.0f : 0.0f;
            return kv_launch_gemm_f32_s(s, 0, 1, seq_q, n, k, 1.0f, d_x, tmp_w, beta, d_y);
        }
        unsigned int gx = (unsigned int)((n + 7u) / 8u);
        unsigned int gy = (unsigned int)seq_q;
        uint64_t p_ptr = w->d_q;
        uint64_t s_ptr = w->d_scales;
        uint64_t z_ptr = w->d_zeros;
        uint64_t gs = w->group_size;
        void* p[9] = { &d_x, &p_ptr, &s_ptr, &z_ptr, &d_y, &n, &k, &gs, &add_to_out };
        p_cuLaunchKernel(g_train.fn_gemm_q4, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        return 0;
    }
    if (w->kind == 1 && w->d_f16 != 0u) {
        if (seq_q >= 4u && n >= 16u && k >= 16u) {
            uint64_t na = seq_q * k;
            if (reuse_a16 || scratch || kv_ensure_tmp_s(a16_slot, a16_cap, (size_t)na * 2u) == 0) {
                TrGemmCacheEntry* e16 = tr_get_gemm_entry(0, 1, seq_q, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
                if (e16) {
                    if (!reuse_a16) {
                        if (s && s->stream) kv_launch_cast_a16_s(s, d_x, na, *a16_slot);
                        else { void* pa[3] = { &d_x, a16_slot, &na }; kv_launch_1d_s(g_train.fn_f32_to_f16, na, pa, st); }
                    }
                    if (kv_matmul_fp16(e16, w->d_f16, *a16_slot, d_y, add_to_out ? 1.f : 0.f,
                                       ws, ws_b, st)) return 0;
                }
            }
        }
        unsigned int gx = (unsigned int)((n + 7u) / 8u);
        unsigned int gy = (unsigned int)seq_q;
        uint64_t w_ptr = w->d_f16;
        void* p[6] = { &d_x, &w_ptr, &d_y, &n, &k, &add_to_out };
        p_cuLaunchKernel(g_train.fn_gemv_f16w, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        g_train.f16_hits += 1u;
        return 0;
    }
    if (w->kind == 0 && w->d_f32 != 0u) {
        if (seq_q >= 16u) {
            float beta = add_to_out ? 1.0f : 0.0f;
            return kv_launch_gemm_f32_s(s, 0, 1, seq_q, n, k, 1.0f, d_x, w->d_f32, beta, d_y);
        }
        unsigned int gx = (unsigned int)((n + 7u) / 8u);
        unsigned int gy = (unsigned int)seq_q;
        uint64_t w_ptr = w->d_f32;
        void* p[6] = { &d_x, &w_ptr, &d_y, &n, &k, &add_to_out };
        p_cuLaunchKernel(g_train.fn_gemv_f32, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        g_train.f32_hits += 1u;
        return 0;
    }
    return -20;
}

static int32_t kv_linear_dispatch(
    const CudaKvWeight* w,
    uint64_t d_x, uint64_t d_y,
    uint64_t seq_q, uint64_t n, uint64_t k,
    int32_t add_to_out
) {
    return kv_linear_dispatch_s(NULL, w, d_x, d_y, seq_q, n, k, add_to_out, 0);
}

static int32_t kv_qkv_fused_dispatch(
    CudaKvSession* s,
    const CudaKvWeight* wq, const CudaKvWeight* wk, const CudaKvWeight* wv,
    uint64_t seq_q
) {
    CUstream st = kv_stream(s);
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    unsigned int gx = (unsigned int)((qd + 2u * s->kv_dim + 3u) / 4u);
    unsigned int gy = (unsigned int)seq_q;
    uint64_t d_x = s->d_h;
    uint64_t q_out = s->d_q_in;
    uint64_t k_out = s->d_k_in;
    uint64_t v_out = s->d_v_in;
    uint64_t dim = s->dim;
    uint64_t kv_dim = s->kv_dim;
    if (wq->kind == 8 && wk->kind == 8 && wv->kind == 8 && g_decode.fn_gguf_qkv) {
        uint64_t pq = wq->d_q, pk = wk->d_q, pv = wv->d_q;
        int32_t tq = wq->ggml_type, tk = wk->ggml_type, tv = wv->ggml_type;
        void* p[] = { &d_x, &pq, &pk, &pv, &q_out, &k_out, &v_out, &qd, &dim, &kv_dim, &tq, &tk, &tv };
        return p_cuLaunchKernel(g_decode.fn_gguf_qkv, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
    }
    if (wq->kind == 0 && wk->kind == 0 && wv->kind == 0) {
        uint64_t pq = wq->d_f32, pk = wk->d_f32, pv = wv->d_f32;
        void* p[10] = { &d_x, &pq, &pk, &pv, &q_out, &k_out, &v_out, &qd, &dim, &kv_dim };
        p_cuLaunchKernel(g_train.fn_qkv_f32, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        g_train.f32_hits += 3u;
        return 0;
    }
    if (wq->kind == 1 && wk->kind == 1 && wv->kind == 1) {
        uint64_t pq = wq->d_f16, pk = wk->d_f16, pv = wv->d_f16;
        void* p[10] = { &d_x, &pq, &pk, &pv, &q_out, &k_out, &v_out, &qd, &dim, &kv_dim };
        p_cuLaunchKernel(g_train.fn_qkv_f16w, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        g_train.f16_hits += 3u;
        return 0;
    }
    if (wq->kind == 2 && wk->kind == 2 && wv->kind == 2) {
        uint64_t qq = wq->d_q, sq = wq->d_scales;
        uint64_t qk = wk->d_q, sk = wk->d_scales;
        uint64_t qv = wv->d_q, sv = wv->d_scales;
        void* p[13] = { &d_x, &qq, &sq, &qk, &sk, &qv, &sv, &q_out, &k_out, &v_out, &qd, &dim, &kv_dim };
        p_cuLaunchKernel(g_train.fn_qkv_q8, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        return 0;
    }
    if (wq->kind == 3 && wk->kind == 3 && wv->kind == 3 &&
        wq->group_size == wk->group_size && wq->group_size == wv->group_size) {
        uint64_t pq = wq->d_q, sq = wq->d_scales, zq = wq->d_zeros;
        uint64_t pk = wk->d_q, sk = wk->d_scales, zk = wk->d_zeros;
        uint64_t pv = wv->d_q, sv = wv->d_scales, zv = wv->d_zeros;
        uint64_t gs = wq->group_size;
        void* p[17] = { &d_x, &pq, &sq, &zq, &pk, &sk, &zk, &pv, &sv, &zv, &q_out, &k_out, &v_out, &qd, &dim, &kv_dim, &gs };
        p_cuLaunchKernel(g_train.fn_qkv_q4, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        return 0;
    }
    int32_t q8_reuse = (seq_q == 1u && s && g_decode.fn_quantize_q8_1 &&
                        wq->kind >= 4 && wq->kind <= 7 && wk->kind >= 4 && wk->kind <= 7 && wv->kind >= 4 && wv->kind <= 7 &&
                        ((dim & 31u) == 0u));
    if (q8_reuse) {
        kv_ensure_ggml_fns();
        size_t q8_need = (size_t)(dim >> 5) * 48u;
        if (kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0) {
            uint64_t q8_ptr = (uint64_t)s->d_q8_1;
            int32_t n_q8 = (int32_t)(dim >> 5);
            void* qp[3] = { &d_x, &q8_ptr, &n_q8 };
            unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
            p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL);
        } else {
            q8_reuse = 0;
        }
    }
    int32_t rc = kv_linear_dispatch_s(s, wq, d_x, q_out, seq_q, qd, dim, 0, q8_reuse);
    if (rc != 0) return rc;
    rc = kv_linear_dispatch_s(s, wk, d_x, k_out, seq_q, kv_dim, dim, 0, q8_reuse);
    if (rc != 0) return rc;
    return kv_linear_dispatch_s(s, wv, d_x, v_out, seq_q, kv_dim, dim, 0, q8_reuse);
}

static int32_t kv_swiglu_fused_dispatch(
    CudaKvSession* s,
    const CudaKvWeight* wg, const CudaKvWeight* wu,
    uint64_t seq_q
) {
    CUstream st = kv_stream(s);
    unsigned int gx = (unsigned int)((s->hidden + 3u) / 4u);
    unsigned int gy = (unsigned int)seq_q;
    uint64_t d_x = s->d_h;
    uint64_t d_out = s->d_gate;
    uint64_t hidden = s->hidden;
    uint64_t dim = s->dim;
    if (s->ffn_act == 0 && wg->kind == 8 && wu->kind == 8 && g_decode.fn_gguf_swiglu) {
        uint64_t pg = wg->d_q, pu = wu->d_q;
        int32_t tg = wg->ggml_type, tu = wu->ggml_type;
        void* p[] = { &d_x, &pg, &pu, &d_out, &hidden, &dim, &tg, &tu };
        return p_cuLaunchKernel(g_decode.fn_gguf_swiglu, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
    }
    if (s->ffn_act == 0 && wg->kind == 0 && wu->kind == 0) {
        uint64_t pg = wg->d_f32, pu = wu->d_f32;
        void* p[6] = { &d_x, &pg, &pu, &d_out, &hidden, &dim };
        p_cuLaunchKernel(g_train.fn_swiglu_f32, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        g_train.f32_hits += 2u;
        return 0;
    }
    if (s->ffn_act == 0 && wg->kind == 1 && wu->kind == 1) {
        uint64_t pg = wg->d_f16, pu = wu->d_f16;
        void* p[6] = { &d_x, &pg, &pu, &d_out, &hidden, &dim };
        p_cuLaunchKernel(g_train.fn_swiglu_f16w, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        g_train.f16_hits += 2u;
        return 0;
    }
    if (s->ffn_act == 0 && wg->kind == 2 && wu->kind == 2) {
        uint64_t qg = wg->d_q, sg = wg->d_scales;
        uint64_t qu = wu->d_q, su = wu->d_scales;
        void* p[8] = { &d_x, &qg, &sg, &qu, &su, &d_out, &hidden, &dim };
        p_cuLaunchKernel(g_train.fn_swiglu_q8, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        return 0;
    }
    if (s->ffn_act == 0 && wg->kind == 3 && wu->kind == 3 && wg->group_size == wu->group_size) {
        uint64_t pg = wg->d_q, sg = wg->d_scales, zg = wg->d_zeros;
        uint64_t pu = wu->d_q, su = wu->d_scales, zu = wu->d_zeros;
        uint64_t gs = wg->group_size;
        void* p[11] = { &d_x, &pg, &sg, &zg, &pu, &su, &zu, &d_out, &hidden, &dim, &gs };
        p_cuLaunchKernel(g_train.fn_swiglu_q4, gx, gy, 1, 128, 1, 1, 0, st, p, NULL);
        return 0;
    }
    kv_ensure_ggml_fns();
    if (s->ffn_act == 0 && seq_q == 1u && wg->kind == 4 && wu->kind == 4 && ((dim & 255u) == 0u) && s && g_decode.fn_quantize_q8_1 && g_decode.fn_gemv_q4_k_swiglu_dp4a) {
        size_t q8_need = (size_t)(dim >> 5) * 48u;
        if (kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0) {
            uint64_t q8_ptr = (uint64_t)s->d_q8_1;
            int32_t n_q8 = (int32_t)(dim >> 5);
            void* qp[3] = { &d_x, &q8_ptr, &n_q8 };
            unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
            p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL);
            uint64_t pg = wg->d_q, pu = wu->d_q;
            int32_t h32 = (int32_t)hidden, d32 = (int32_t)dim;
            void* sp[6] = { &pg, &pu, &q8_ptr, &d_out, &h32, &d32 };
            p_cuLaunchKernel(g_decode.fn_gemv_q4_k_swiglu_dp4a, (unsigned int)h32, 1, 1, 128, 1, 1, 0, st, sp, NULL);
            return 0;
        }
    }
    if (s->ffn_act == 0 && seq_q >= 2u && seq_q <= 8u && wg->kind == 4 && wu->kind == 4 && ((dim & 255u) == 0u) && s && g_decode.fn_quantize_q8_1 && g_decode.fn_gemm_q4_k_swiglu_dp4a) {
        int32_t n_q8 = (int32_t)(seq_q * (dim >> 5));
        size_t q8_need = (size_t)n_q8 * 48u;
        if (kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0) {
            uint64_t q8_ptr = (uint64_t)s->d_q8_1;
            void* qp[3] = { &d_x, &q8_ptr, &n_q8 };
            unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
            p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL);
            uint64_t pg = wg->d_q, pu = wu->d_q;
            int32_t m32 = (int32_t)seq_q, h32 = (int32_t)hidden, d32 = (int32_t)dim;
            unsigned int grid_y = (unsigned int)((seq_q + 7u) / 8u);
            void* sp[7] = { &pg, &pu, &q8_ptr, &d_out, &m32, &h32, &d32 };
            p_cuLaunchKernel(g_decode.fn_gemm_q4_k_swiglu_dp4a, (unsigned int)h32, grid_y, 1, 128, 1, 1, 0, st, sp, NULL);
            return 0;
        }
    }
    int32_t q8_reuse = (seq_q == 1u && s && g_decode.fn_quantize_q8_1 &&
                        wg->kind >= 4 && wg->kind <= 7 && wu->kind >= 4 && wu->kind <= 7 &&
                        ((dim & 31u) == 0u));
    if (q8_reuse) {
        size_t q8_need = (size_t)(dim >> 5) * 48u;
        if (kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0) {
            uint64_t q8_ptr = (uint64_t)s->d_q8_1;
            int32_t n_q8 = (int32_t)(dim >> 5);
            void* qp[3] = { &d_x, &q8_ptr, &n_q8 };
            unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
            p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL);
        } else {
            q8_reuse = 0;
        }
    }
    int32_t rc = kv_linear_dispatch_s(s, wg, d_x, s->d_gate, seq_q, hidden, dim, 0, q8_reuse);
    if (rc != 0) return rc;
    rc = kv_linear_dispatch_s(s, wu, d_x, s->d_up, seq_q, hidden, dim, 0, q8_reuse);
    if (rc != 0) return rc;
    uint64_t sw_n = seq_q * hidden;
    void* swp[4] = { &s->d_gate, &s->d_up, &s->d_gate, &sw_n };
    if (s->ffn_act == 1 && g_train.fn_geglu_fwd) {
        kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
    } else if (g_decode.fn_swiglu_vec4 && (sw_n >= 4u)) {
        uint64_t n4 = (sw_n >> 2) + ((sw_n & 3u) ? 1u : 0u);
        kv_launch_1d_s(g_decode.fn_swiglu_vec4, n4, swp, st);
    } else {
        kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
    }
    return 0;
}

MARROW_API void marrow_cuda_kv_close(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s) return;
    if (s->graph_greedy && p_cuGraphExecDestroy) p_cuGraphExecDestroy(s->graph_greedy);
    if (s->graph_logits && p_cuGraphExecDestroy) p_cuGraphExecDestroy(s->graph_logits);
    for (unsigned i = 0; i < CUDA_KV_PROMPT_SLOTS; ++i) {
        if (s->prompt_graph[i]) p_cuGraphExecDestroy(s->prompt_graph[i]);
    }
    if (s->weights) {
        for (uint64_t i = 0; i < s->n_weights; ++i) {
            kv_free_weight(&s->weights[i]);
            if (s->weights[i].pack_base) marrow_cuda_train_free(s->weights[i].pack_base);
        }
        free(s->weights);
    }
    if (s->k_cache) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->k_cache[l]) marrow_cuda_train_free(s->k_cache[l]);
        }
        free(s->k_cache);
    }
    if (s->v_cache) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->v_cache[l]) marrow_cuda_train_free(s->v_cache[l]);
        }
        free(s->v_cache);
    }
    if (s->k_scale) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->k_scale[l]) marrow_cuda_train_free(s->k_scale[l]);
        }
        free(s->k_scale);
    }
    if (s->v_scale) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->v_scale[l]) marrow_cuda_train_free(s->v_scale[l]);
        }
        free(s->v_scale);
    }
    if (s->d_q_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_q_norm[l]) marrow_cuda_train_free(s->d_q_norm[l]);
        free(s->d_q_norm);
    }
    if (s->d_k_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_k_norm[l]) marrow_cuda_train_free(s->d_k_norm[l]);
        free(s->d_k_norm);
    }
    if (s->d_q_bias) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_q_bias[l]) marrow_cuda_train_free(s->d_q_bias[l]);
        free(s->d_q_bias);
    }
    if (s->d_k_bias) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_k_bias[l]) marrow_cuda_train_free(s->d_k_bias[l]);
        free(s->d_k_bias);
    }
    if (s->d_v_bias) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_v_bias[l]) marrow_cuda_train_free(s->d_v_bias[l]);
        free(s->d_v_bias);
    }
    if (s->d_post_attn_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_post_attn_norm[l]) marrow_cuda_train_free(s->d_post_attn_norm[l]);
        free(s->d_post_attn_norm);
    }
    if (s->d_post_ffn_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_post_ffn_norm[l]) marrow_cuda_train_free(s->d_post_ffn_norm[l]);
        free(s->d_post_ffn_norm);
    }
    if (s->d_inv_freq) marrow_cuda_train_free(s->d_inv_freq);
    if (s->d_tokens) marrow_cuda_train_free(s->d_tokens);
    if (s->d_pos) marrow_cuda_train_free(s->d_pos);
    if (s->d_x) marrow_cuda_train_free(s->d_x);
    if (s->d_h) marrow_cuda_train_free(s->d_h);
    if (s->d_rstd) marrow_cuda_train_free(s->d_rstd);
    if (!s->shared_qkv) {
        if (s->d_q_in) marrow_cuda_train_free(s->d_q_in);
        if (s->d_k_in) marrow_cuda_train_free(s->d_k_in);
        if (s->d_v_in) marrow_cuda_train_free(s->d_v_in);
        if (s->d_attn_out) marrow_cuda_train_free(s->d_attn_out);
    }
    if (s->d_q_rot) marrow_cuda_train_free(s->d_q_rot);
    if (s->d_q8_1) { p_cuMemFree_v2(s->d_q8_1); s->d_q8_1 = 0; s->q8_1_bytes = 0; }
    if (s->d_row_tmp) { p_cuMemFree_v2(s->d_row_tmp); s->d_row_tmp = 0; s->row_tmp_bytes = 0; }
    if (s->h_tokens_pin && p_cuMemFreeHost) { p_cuMemFreeHost(s->h_tokens_pin); s->h_tokens_pin = NULL; s->h_tokens_pin_cap = 0; }
    if (s->h_argmax_pin && p_cuMemFreeHost) { p_cuMemFreeHost(s->h_argmax_pin); s->h_argmax_pin = NULL; }
    if (s->d_gate) marrow_cuda_train_free(s->d_gate);
    if (s->d_up && !s->paired_scratch) marrow_cuda_train_free(s->d_up);
    if (s->d_logits) marrow_cuda_train_free(s->d_logits);
    if (s->d_argmax) marrow_cuda_train_free(s->d_argmax);
    if (s->d_out_tokens) marrow_cuda_train_free(s->d_out_tokens);
    if (s->d_argmax_vals) marrow_cuda_train_free(s->d_argmax_vals);
    if (s->d_argmax_idxs) marrow_cuda_train_free(s->d_argmax_idxs);
    if (s->d_a16) { p_cuMemFree_v2(s->d_a16); s->d_a16 = 0; }
    if (s->d_b16) { p_cuMemFree_v2(s->d_b16); s->d_b16 = 0; }
    if (s->d_ws) { p_cuMemFree_v2(s->d_ws); s->d_ws = 0; }
    if (s->stream) { p_cuStreamSynchronize(s->stream); p_cuStreamDestroy_v2(s->stream); s->stream = NULL; }
    memset(s, 0, sizeof(CudaKvSession));
}

static int32_t g_kv_default_paged_only = 0;

MARROW_API void marrow_cuda_kv_set_default_paged_only(int32_t on) {
    g_kv_default_paged_only = on ? 1 : 0;
}

MARROW_API int32_t marrow_cuda_kv_create(
    uint64_t depth, uint64_t dim, uint64_t hidden,
    uint64_t heads, uint64_t kv_heads, uint64_t vocab,
    float eps, float theta, uint64_t max_seq,
    int32_t mode, uint64_t group_size, uint64_t* out_handle
) {
    if (!g_train.ready || !out_handle || depth == 0u || dim == 0u || hidden == 0u ||
        heads == 0u || kv_heads == 0u || vocab == 0u || max_seq == 0u ||
        (dim % heads) != 0u || (heads % kv_heads) != 0u) {
        return -1;
    }
    int32_t slot = -1;
    for (int32_t i = 0; i < CUDA_KV_MAX_SESSIONS; ++i) {
        if (!g_decode.sessions[i].active) { slot = i; break; }
    }
    if (slot < 0) return -2;
    CudaKvSession* s = &g_decode.sessions[slot];
    memset(s, 0, sizeof(CudaKvSession));
    s->active = 1;
    s->paged_only = g_kv_default_paged_only;
    s->depth = depth;
    s->dim = dim;
    s->hidden = hidden;
    s->heads = heads;
    s->kv_heads = kv_heads;
    s->head_dim = dim / heads;
    s->q_dim = dim;
    s->kv_dim = s->head_dim * kv_heads;
    s->rope_factor = 1.0f;
    s->rope_low_freq = 1.0f;
    s->rope_high_freq = 4.0f;
    s->rope_mscale = 1.0f;
    s->vocab = vocab;
    s->max_seq = max_seq;
    s->eps = eps;
    s->theta = theta;
    s->mode = mode;
    s->group_size = group_size;
    s->n_weights = 3u + 9u * depth;
    s->weights = (CudaKvWeight*)calloc((size_t)s->n_weights, sizeof(CudaKvWeight));
    s->k_cache = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->v_cache = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->k_scale = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->v_scale = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_q_norm = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_k_norm = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_q_bias = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_k_bias = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_v_bias = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_post_attn_norm = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    s->d_post_ffn_norm = (uint64_t*)calloc((size_t)depth, sizeof(uint64_t));
    if (!s->weights || !s->k_cache || !s->v_cache || !s->d_q_norm || !s->d_k_norm || !s->d_q_bias || !s->d_k_bias || !s->d_v_bias || !s->d_post_attn_norm || !s->d_post_ffn_norm) {
        marrow_cuda_kv_close((uint64_t)(slot + 1));
        return -3;
    }
    *out_handle = (uint64_t)(slot + 1);
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_head_dim(uint64_t handle, uint64_t head_dim) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || head_dim == 0u || (head_dim & 1u) != 0u) return -1;
    s->head_dim = head_dim;
    s->q_dim = s->heads * head_dim;
    s->kv_dim = s->kv_heads * head_dim;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_tied_lm_head(uint64_t handle, int32_t tied) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized) return -1;
    s->tied_lm_head = tied ? 1 : 0;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_kv_dtype(uint64_t handle, int32_t kv_dtype) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized) return -1;
    if (kv_dtype < 0 || kv_dtype > 3) return -2;
    if (kv_dtype == 3 && ((s->head_dim & 31u) != 0u || s->head_dim > 256u)) return -3;
    s->kv_dtype = kv_dtype;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_quant_start(uint64_t handle, uint64_t quant_start) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized) return -1;
    (void)quant_start;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_arch_flags(
    uint64_t handle, int32_t ffn_act, int32_t rmsnorm_unit_offset,
    float attn_logit_softcap, float final_logit_softcap,
    uint64_t sliding_window, uint64_t swa_pattern
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized) return -1;
    s->ffn_act = ffn_act;
    s->rmsnorm_unit_offset = rmsnorm_unit_offset ? 1 : 0;
    s->attn_logit_softcap = attn_logit_softcap;
    s->final_logit_softcap = final_logit_softcap;
    s->sliding_window = sliding_window;
    s->swa_pattern = swa_pattern;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_rope_scaling(
    uint64_t handle, int32_t scale_type, float factor, float low_freq, float high_freq, uint64_t orig_ctx
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized) return -1;
    s->rope_scale_type = scale_type;
    s->rope_factor = (factor > 0.0f) ? factor : 1.0f;
    s->rope_low_freq = (low_freq > 0.0f) ? low_freq : 1.0f;
    s->rope_high_freq = (high_freq > 0.0f) ? high_freq : 4.0f;
    s->rope_orig_ctx = orig_ctx;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_layer_aux(
    uint64_t handle, uint64_t layer, int32_t aux_kind, const float* data, uint64_t numel
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || layer >= s->depth || !data || numel == 0u) return -1;
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    uint64_t* slot = NULL;
    uint64_t exp_n = 0u;
    switch (aux_kind) {
        case 0: slot = &s->d_q_norm[layer]; exp_n = s->head_dim; break;
        case 1: slot = &s->d_k_norm[layer]; exp_n = s->head_dim; break;
        case 2: slot = &s->d_q_bias[layer]; exp_n = qd; s->has_qkv_bias = 1; break;
        case 3: slot = &s->d_k_bias[layer]; exp_n = s->kv_dim; s->has_qkv_bias = 1; break;
        case 4: slot = &s->d_v_bias[layer]; exp_n = s->kv_dim; s->has_qkv_bias = 1; break;
        case 5: slot = &s->d_post_attn_norm[layer]; exp_n = s->dim; break;
        case 6: slot = &s->d_post_ffn_norm[layer]; exp_n = s->dim; break;
        default: return -2;
    }
    if (numel != exp_n) return -3;
    if (*slot) marrow_cuda_train_free(*slot);
    *slot = 0;
    int32_t rc = marrow_cuda_train_alloc(numel * sizeof(float), slot);
    if (rc != 0) return rc;
    rc = marrow_cuda_train_h2d_f32(*slot, data, numel);
    if (rc != 0) { marrow_cuda_train_free(*slot); *slot = 0; return rc; }
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_weight_f32(uint64_t handle, uint64_t index, const float* data, uint64_t numel);

static int32_t kv_maybe_convert_tok_emb_f16(CudaKvSession* s) {
    if (!s || s->mode == 0 || !s->tied_lm_head) return 0;
    CudaKvWeight* w = &s->weights[0];
    if (w->kind != 0 || w->d_f32 == 0u) return 0;
    uint64_t numel = w->rows * w->cols;
    if (numel == 0u) return 0;
    uint64_t f16_bytes = numel * 2u;
    uint64_t d_f16 = 0u;
    int32_t rc = marrow_cuda_train_alloc(f16_bytes, &d_f16);
    if (rc != 0) return rc;
    void* p[3] = { &w->d_f32, &d_f16, &numel };
    tr_launch_1d(g_train.fn_f32_to_f16, numel, p);
    if (marrow_cuda_train_sync() != 0) {
        marrow_cuda_train_free(d_f16);
        return -4;
    }
    marrow_cuda_train_free(w->d_f32);
    w->d_f32 = 0u;
    w->d_f16 = d_f16;
    w->kind = 1;
    w->bytes = f16_bytes;
    return 0;
}

static int32_t kv_store_ggml(
    uint64_t handle, uint64_t index, int32_t ggml_type,
    const uint8_t* raw_bytes, uint64_t byte_len, uint64_t rows, uint64_t cols, int packed
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || index >= s->n_weights || !raw_bytes || byte_len == 0u) return -1;
    int32_t use_dp4a = 0;
    if (packed) {
        if (s->mode != 1 || (index && !kv_is_proj_weight(s, index))) return -2;
        kv_ensure_ggml_fns();
        if ((index > 0u || g_decode.fn_gguf_embed != NULL) && g_decode.fn_quantize_q8_1) {
            if (ggml_type == 12 && g_decode.fn_gemv_q4_k_dp4a && g_decode.fn_gemm_q4_k_dp4a && g_decode.fn_deq_q4_k_f16) use_dp4a = 1;
            else if (ggml_type == 13 && g_decode.fn_gemv_q5_k_dp4a && g_decode.fn_gemm_q5_k_dp4a && g_decode.fn_deq_q5_k_f16) use_dp4a = 1;
            else if (ggml_type == 14 && g_decode.fn_gemv_q6_k_dp4a && g_decode.fn_gemm_q6_k_dp4a && g_decode.fn_deq_q6_k_f16) use_dp4a = 1;
            else if (ggml_type == 8 && g_decode.fn_gemv_q8_0_dp4a && g_decode.fn_gemm_q8_0_dp4a && g_decode.fn_deq_q8_0_f16) use_dp4a = 1;
            else if (index > 0u && ggml_type == 23 && g_decode.fn_gemv_iq4_xs && g_decode.fn_deq_iq4_xs_f16) use_dp4a = 1;
        }
        if (!use_dp4a) {
            if (ggml_type == 12 || ggml_type == 23) return -2;
            if (!g_decode.fn_gguf_gemv || !g_decode.fn_gguf_unpack || !g_decode.fn_gguf_embed) return -2;
        }
    } else if (index == 0u) {
        return -5;
    }
    int32_t kind = 0;
    uint64_t blk_elems = 0u, blk_bytes = 0u;
    switch (ggml_type) {
        case 6:  if (!packed) return -2;
                 blk_elems = 32u; blk_bytes = 22u; break; /* Q5_0 */
        case 12: kind = 4; blk_elems = 256u; blk_bytes = 144u; break; /* Q4_K */
        case 13: kind = 5; blk_elems = 256u; blk_bytes = 176u; break; /* Q5_K */
        case 14: kind = 6; blk_elems = 256u; blk_bytes = 210u; break; /* Q6_K */
        case 8:  kind = 7; blk_elems = 32u;  blk_bytes = 34u;  break; /* Q8_0 */
        case 23: kind = 9; blk_elems = 256u; blk_bytes = 136u; break; /* IQ4_XS */
        default: return -2;
    }
    uint64_t exp_r = 0u, exp_c = 0u;
    kv_weight_dims(s, index, &exp_r, &exp_c);
    if (rows != exp_r || cols != exp_c || (cols % blk_elems) != 0u) return -3;
    uint64_t expected_bytes = rows * (cols / blk_elems) * blk_bytes;
    if (byte_len != expected_bytes) return -4;
    CudaKvWeight* w = &s->weights[index];
    kv_free_weight(w);
    int32_t rc = marrow_cuda_train_alloc(byte_len, &w->d_q);
    if (rc != 0) return rc;
    rc = marrow_cuda_train_h2d_bytes(w->d_q, raw_bytes, byte_len);
    if (rc != 0) { kv_free_weight(w); return rc; }
    w->kind = (packed && !use_dp4a) ? 8 : kind;
    w->ggml_type = ggml_type;
    w->rows = rows;
    w->cols = cols;
    w->group_size = blk_elems;
    w->bytes = byte_len;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_weight_ggml(
    uint64_t handle, uint64_t index, int32_t ggml_type,
    const uint8_t* raw_bytes, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    return kv_store_ggml(handle, index, ggml_type, raw_bytes, byte_len, rows, cols, 0);
}

/* Reserve one combined matrix per projection group, in any upload order.
 * The ordinary decode kernels keep using the original per-matrix views. */
static int32_t kv_alloc_projection(CudaKvSession* s, uint64_t index, uint64_t bytes) {
    CudaKvWeight* w = &s->weights[index];
    if (!index || index >= s->n_weights - 2u || s->mode != 1 || s->max_seq < 16u ||
        s->dim < 16u || (s->dim & 7u)) return marrow_cuda_train_alloc(bytes, &w->d_f16);
    uint64_t rel = (index - 1u) % 9u;
    int qkv = g_train.fn_kv_packed_norm_rope && rel >= 1u && rel <= 3u;
    int ffn = g_train.fn_kv_packed_swiglu && (rel == 6u || rel == 7u);
    if (!qkv && !ffn) return marrow_cuda_train_alloc(bytes, &w->d_f16);
    uint64_t slot = rel - (qkv ? 1u : 6u);
    CudaKvWeight* owner = w - slot;
    uint64_t first = qkv ? s->q_dim : s->hidden;
    uint64_t other = qkv ? s->kv_dim : s->hidden;
    uint64_t total = first + (qkv ? 2u : 1u) * other;
    uint64_t offset = slot ? first + (slot - 1u) * other : 0u;
    if (!total || first > total || other > total || s->dim > UINT64_MAX / 2u / total ||
        (first & 15u) || (other & 15u)) return marrow_cuda_train_alloc(bytes, &w->d_f16);
    uint64_t capacity = total * s->dim * 2u;
    if (bytes != (slot ? other : first) * s->dim * 2u) return -1;
    if (!owner->pack_base && marrow_cuda_train_alloc(capacity, &owner->pack_base) == 0)
        owner->pack_bytes = capacity;
    if (owner->pack_bytes != capacity) return marrow_cuda_train_alloc(bytes, &w->d_f16);
    w->d_f16 = owner->pack_base + offset * s->dim * 2u;
    w->pack_view = 1;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_weight_bf16(
    uint64_t handle, uint64_t index, const uint8_t* raw_bf16, uint64_t rows, uint64_t cols
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || index >= s->n_weights || !raw_bf16) return -1;
    uint64_t exp_r = 0u, exp_c = 0u;
    kv_weight_dims(s, index, &exp_r, &exp_c);
    uint64_t numel = rows * cols;
    if (numel == 0u || exp_r * exp_c != numel) return -2;
    CudaKvWeight* w = &s->weights[index];
    kv_free_weight(w);
    w->rows = exp_r;
    w->cols = exp_c;
    uint64_t bf16_bytes = numel * 2u;
    int32_t to_f16 = (s->mode == 1 && kv_is_proj_weight(s, index)) ||
                     (index == 0u && s->mode != 0 && s->tied_lm_head);
    if (to_f16) {
        // Both formats use two bytes. Each conversion thread reads and
        // replaces only its own element, including within packed views.
        int32_t rc = kv_alloc_projection(s, index, bf16_bytes);
        if (rc != 0) return rc;
        rc = marrow_cuda_train_h2d_bytes(w->d_f16, raw_bf16, bf16_bytes);
        if (rc != 0) { kv_free_weight(w); return rc; }
        void* p[3] = { &w->d_f16, &w->d_f16, &numel };
        tr_launch_1d(g_train.fn_bf16_to_f16, numel, p);
        rc = marrow_cuda_train_sync();
        if (rc != 0) { kv_free_weight(w); return -4; }
        w->kind = 1;
        w->bytes = bf16_bytes;
        return 0;
    }
    uint64_t d_stage = 0u;
    int32_t rc = marrow_cuda_train_alloc(bf16_bytes, &d_stage);
    if (rc != 0) return rc;
    rc = marrow_cuda_train_h2d_bytes(d_stage, raw_bf16, bf16_bytes);
    if (rc != 0) {
        marrow_cuda_train_free(d_stage);
        return rc;
    }
    uint64_t f32_bytes = numel * sizeof(float);
    rc = marrow_cuda_train_alloc(f32_bytes, &w->d_f32);
    if (rc != 0) {
        marrow_cuda_train_free(d_stage);
        return rc;
    }
    void* p[3] = { &d_stage, &w->d_f32, &numel };
    tr_launch_1d(g_train.fn_bf16_to_f32, numel, p);
    rc = marrow_cuda_train_sync();
    marrow_cuda_train_free(d_stage);
    if (rc != 0) { kv_free_weight(w); return -4; }
    w->kind = 0;
    w->bytes = f32_bytes;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_weight_f32(uint64_t handle, uint64_t index, const float* data, uint64_t numel) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || index >= s->n_weights || !data || numel == 0u) return -1;
    CudaKvWeight* w = &s->weights[index];
    kv_free_weight(w);
    uint64_t rows = 0u, cols = 0u;
    kv_weight_dims(s, index, &rows, &cols);
    if (rows * cols != numel) return -2;
    w->rows = rows;
    w->cols = cols;
    w->kind = 0;
    uint64_t bytes = numel * sizeof(float);
    int32_t rc = marrow_cuda_train_alloc(bytes, &w->d_f32);
    if (rc != 0) return rc;
    rc = marrow_cuda_train_h2d_f32(w->d_f32, data, numel);
    if (rc != 0) { kv_free_weight(w); return rc; }
    w->bytes = bytes;
    if (index == 0u) {
        rc = kv_maybe_convert_tok_emb_f16(s);
        if (rc != 0) { kv_free_weight(w); return rc; }
    } else if (s->mode == 1 && kv_is_proj_weight(s, index)) {
        uint64_t f16_bytes = numel * 2u;
        rc = kv_alloc_projection(s, index, f16_bytes);
        if (rc != 0) { kv_free_weight(w); return rc; }
        void* p[3] = { &w->d_f32, &w->d_f16, &numel };
        tr_launch_1d(g_train.fn_f32_to_f16, numel, p);
        if (marrow_cuda_train_sync() != 0) { kv_free_weight(w); return -4; }
        marrow_cuda_train_free(w->d_f32);
        w->d_f32 = 0;
        w->kind = 1;
        w->bytes = f16_bytes;
    }
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_weight_i8(
    uint64_t handle, uint64_t index,
    const uint8_t* qdata, uint64_t qlen,
    const float* scales, uint64_t slen,
    uint64_t rows, uint64_t cols
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || index >= s->n_weights || !qdata || !scales) return -1;
    uint64_t exp_r = 0u, exp_c = 0u;
    kv_weight_dims(s, index, &exp_r, &exp_c);
    if (rows != exp_r || cols != exp_c || qlen != rows * cols || slen != rows) return -2;
    CudaKvWeight* w = &s->weights[index];
    kv_free_weight(w);
    w->rows = rows;
    w->cols = cols;
    w->kind = 2;
    int32_t rc = marrow_cuda_train_alloc(qlen, &w->d_q);
    if (rc != 0) return rc;
    rc = marrow_cuda_train_alloc(slen * sizeof(float), &w->d_scales);
    if (rc != 0) { kv_free_weight(w); return rc; }
    rc = marrow_cuda_train_h2d_bytes(w->d_q, qdata, qlen);
    if (rc != 0) { kv_free_weight(w); return rc; }
    rc = marrow_cuda_train_h2d_f32(w->d_scales, scales, slen);
    if (rc != 0) { kv_free_weight(w); return rc; }
    w->bytes = qlen + slen * sizeof(float);
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_set_weight_i4(
    uint64_t handle, uint64_t index,
    const uint8_t* packed, uint64_t plen,
    const float* scales, uint64_t slen,
    const float* zeros, uint64_t zlen,
    uint64_t rows, uint64_t cols, uint64_t group_size
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized || index >= s->n_weights || !packed || !scales || !zeros) return -1;
    uint64_t exp_r = 0u, exp_c = 0u;
    kv_weight_dims(s, index, &exp_r, &exp_c);
    if (rows != exp_r || cols != exp_c || group_size == 0u || (group_size & 1u) != 0u || (cols % group_size) != 0u) return -2;
    uint64_t groups = cols / group_size;
    if (plen != rows * (cols / 2u) || slen != rows * groups || zlen != rows * groups) return -3;
    CudaKvWeight* w = &s->weights[index];
    kv_free_weight(w);
    w->rows = rows;
    w->cols = cols;
    w->group_size = group_size;
    w->kind = 3;
    int32_t rc = marrow_cuda_train_alloc(plen, &w->d_q);
    if (rc != 0) return rc;
    rc = marrow_cuda_train_alloc(slen * sizeof(float), &w->d_scales);
    if (rc != 0) { kv_free_weight(w); return rc; }
    rc = marrow_cuda_train_alloc(zlen * sizeof(float), &w->d_zeros);
    if (rc != 0) { kv_free_weight(w); return rc; }
    rc = marrow_cuda_train_h2d_bytes(w->d_q, packed, plen);
    if (rc != 0) { kv_free_weight(w); return rc; }
    rc = marrow_cuda_train_h2d_f32(w->d_scales, scales, slen);
    if (rc != 0) { kv_free_weight(w); return rc; }
    rc = marrow_cuda_train_h2d_f32(w->d_zeros, zeros, zlen);
    if (rc != 0) { kv_free_weight(w); return rc; }
    w->bytes = plen + (slen + zlen) * sizeof(float);
    return 0;
}

MARROW_API int32_t marrow_cuda_q8_gemm_f32(
    uint64_t d_x, uint64_t d_q, uint64_t d_scales, uint64_t d_y,
    uint64_t m, uint64_t n, uint64_t k, int32_t add_to_out
) {
    if (!g_train.ready || m == 0u || n == 0u || k == 0u) return -1;
    unsigned int gx = (unsigned int)((n + 7u) / 8u);
    unsigned int gy = (unsigned int)m;
    void* p[7] = { &d_x, &d_q, &d_scales, &d_y, &n, &k, &add_to_out };
    p_cuLaunchKernel(g_train.fn_gemm_q8, gx, gy, 1, 128, 1, 1, 0, g_train.stream, p, NULL);
    return 0;
}

MARROW_API int32_t marrow_cuda_q4_gemm_f32(
    uint64_t d_x, uint64_t d_packed, uint64_t d_scales, uint64_t d_zeros, uint64_t d_y,
    uint64_t m, uint64_t n, uint64_t k, uint64_t group_size, int32_t add_to_out
) {
    if (!g_train.ready || m == 0u || n == 0u || k == 0u || group_size == 0u || (group_size & 1u) != 0u || (k % group_size) != 0u) return -1;
    unsigned int gx = (unsigned int)((n + 7u) / 8u);
    unsigned int gy = (unsigned int)m;
    void* p[9] = { &d_x, &d_packed, &d_scales, &d_zeros, &d_y, &n, &k, &group_size, &add_to_out };
    p_cuLaunchKernel(g_train.fn_gemm_q4, gx, gy, 1, 128, 1, 1, 0, g_train.stream, p, NULL);
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_finalize(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->finalized) return -1;
    if (kv_maybe_convert_tok_emb_f16(s) != 0) return -4;
    uint64_t wb = 0u;
    for (uint64_t i = 0; i < s->n_weights; ++i) {
        if (i == s->n_weights - 1u && s->tied_lm_head && s->weights[i].bytes == 0u) continue;
        if (s->weights[i].bytes == 0u) return -2;
        wb += s->weights[i].bytes;
    }
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    /* Per-head norms and projection biases live outside the weight slots. */
    for (uint64_t l = 0; l < s->depth; ++l) {
        if (s->d_q_norm[l]) wb += s->head_dim * sizeof(float);
        if (s->d_k_norm[l]) wb += s->head_dim * sizeof(float);
        if (s->d_q_bias[l]) wb += qd * sizeof(float);
        if (s->d_k_bias[l]) wb += s->kv_dim * sizeof(float);
        if (s->d_v_bias[l]) wb += s->kv_dim * sizeof(float);
        if (s->d_post_attn_norm[l]) wb += s->dim * sizeof(float);
        if (s->d_post_ffn_norm[l]) wb += s->dim * sizeof(float);
    }
    s->weight_bytes = wb;

    uint64_t kv_elem = s->kv_heads * s->max_seq * s->head_dim;
    if (s->kv_dtype == 3 && ((s->head_dim & 31u) != 0u || s->head_dim > 512u)) return -4;
    uint64_t kv_scale_bytes = (s->kv_dtype == 2) ? (s->kv_heads * s->max_seq * sizeof(float))
                            : (s->kv_dtype == 3) ? ((kv_elem / 32u) * sizeof(float))
                            : 0u;
    uint64_t kv_layer_bytes = (s->kv_dtype == 0) ? (kv_elem * sizeof(float))
                            : (s->kv_dtype == 1) ? (kv_elem * 2u)
                            : (s->kv_dtype == 3) ? (kv_elem / 2u)
                            : kv_elem;
    if (s->paged_only) {
        s->kv_bytes = 0u;
    } else {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (marrow_cuda_train_alloc(kv_layer_bytes, &s->k_cache[l]) != 0) return -3;
            if (marrow_cuda_train_alloc(kv_layer_bytes, &s->v_cache[l]) != 0) return -3;
            if (kv_scale_bytes > 0u) {
                if (marrow_cuda_train_alloc(kv_scale_bytes, &s->k_scale[l]) != 0) return -3;
                if (marrow_cuda_train_alloc(kv_scale_bytes, &s->v_scale[l]) != 0) return -3;
            }
        }
        s->kv_bytes = s->depth * 2u * (kv_layer_bytes + kv_scale_bytes);
    }

    /* Precompute RoPE inverse frequencies (supports none, linear, llama3, yarn, ntk/dynamic). */
    uint64_t half_hd = s->head_dim / 2u;
    float* h_inv = (float*)malloc((size_t)(half_hd * sizeof(float)));
    if (!h_inv) return -4;
    const float pi_f = 3.14159265358979323846f;
    float eff_theta = s->theta;
    if (s->rope_scale_type == 4 && s->rope_factor > 1.0f && s->head_dim > 2u) {
        eff_theta = s->theta * powf(s->rope_factor, (float)s->head_dim / (float)(s->head_dim - 2u));
    }
    s->rope_mscale = 1.0f;
    if (s->rope_scale_type == 3 && s->rope_factor > 1.0f) {
        s->rope_mscale = 0.1f * logf(s->rope_factor) + 1.0f;
    }
    for (uint64_t d = 0; d < half_hd; ++d) {
        float freq = powf(eff_theta, -2.0f * (float)d / (float)s->head_dim);
        if (s->rope_scale_type == 1 && s->rope_factor > 0.0f) {
            freq /= s->rope_factor;
        } else if (s->rope_scale_type == 2 && s->rope_orig_ctx > 0u && s->rope_factor > 1.0f) {
            float wavelen = 2.0f * pi_f / freq;
            float low_w = (float)s->rope_orig_ctx / s->rope_low_freq;
            float high_w = (float)s->rope_orig_ctx / s->rope_high_freq;
            if (wavelen > low_w) {
                freq /= s->rope_factor;
            } else if (wavelen >= high_w && low_w > high_w) {
                float smooth = ((float)s->rope_orig_ctx / wavelen - s->rope_low_freq) / (s->rope_high_freq - s->rope_low_freq);
                freq = (1.0f - smooth) * (freq / s->rope_factor) + smooth * freq;
            }
        } else if (s->rope_scale_type == 3 && s->rope_orig_ctx > 0u && s->rope_factor > 1.0f) {
            float beta_slow = (s->rope_low_freq > 0.0f) ? s->rope_low_freq : 1.0f;
            float beta_fast = (s->rope_high_freq > 0.0f) ? s->rope_high_freq : 32.0f;
            float dim_f = (float)s->head_dim;
            float low_d = floorf(dim_f * logf((float)s->rope_orig_ctx / (beta_fast * 2.0f * pi_f)) / (2.0f * logf(eff_theta)));
            float high_d = ceilf(dim_f * logf((float)s->rope_orig_ctx / (beta_slow * 2.0f * pi_f)) / (2.0f * logf(eff_theta)));
            if (low_d < 0.0f) low_d = 0.0f;
            if (high_d > dim_f - 1.0f) high_d = dim_f - 1.0f;
            float ramp = (high_d == low_d) ? 1.0f : ((float)d - low_d) / (high_d - low_d);
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            float interp = 1.0f - ramp;
            freq = (freq / s->rope_factor) * (1.0f - interp) + freq * interp;
        }
        h_inv[d] = freq;
    }
    if (marrow_cuda_train_alloc(half_hd * sizeof(float), &s->d_inv_freq) != 0) { free(h_inv); return -4; }
    if (marrow_cuda_train_h2d_f32(s->d_inv_freq, h_inv, half_hd) != 0) { free(h_inv); return -4; }
    free(h_inv);

    uint64_t act_seq = (s->paged_only && s->max_seq > 512u) ? 512u : s->max_seq;
    s->act_seq = act_seq;
    if (marrow_cuda_train_alloc(act_seq * sizeof(uint32_t), &s->d_tokens) != 0) return -4;
    if (marrow_cuda_train_alloc(sizeof(uint64_t), &s->d_pos) != 0) return -4;
    if (marrow_cuda_train_alloc(act_seq * s->dim * sizeof(float), &s->d_x) != 0) return -4;
    if (marrow_cuda_train_alloc(act_seq * s->dim * sizeof(float), &s->d_h) != 0) return -4;
    if (marrow_cuda_train_alloc(act_seq * s->heads * sizeof(float), &s->d_rstd) != 0) return -4;
    if (marrow_cuda_train_alloc(act_seq * qd * sizeof(float), &s->d_q_rot) != 0) return -4;
    if (s->hidden > UINT64_MAX / (2u * sizeof(float)) / act_seq) return -4;
    uint64_t branch_bytes = act_seq * s->hidden * sizeof(float);
    if (s->mode == 1 && act_seq >= 16u && !(branch_bytes & 255u) &&
        (g_train.fn_kv_packed_norm_rope || g_train.fn_kv_packed_swiglu) &&
        branch_bytes <= UINT64_MAX / 2u &&
        marrow_cuda_train_alloc(2u * branch_bytes, &s->d_gate) == 0) {
        s->paired_scratch = 1;
        s->d_up = s->d_gate + branch_bytes;
    } else {
        if (marrow_cuda_train_alloc(branch_bytes, &s->d_gate) != 0) return -4;
        if (marrow_cuda_train_alloc(branch_bytes, &s->d_up) != 0) return -4;
    }
    /* RoPE consumes Q/K/V on the session stream before attention writes
     * its output. O projection finishes before the FFN reuses both views.
     * d_x, rotated Q and every externally visible buffer stay independent. */
    if (s->paired_scratch && qd <= s->hidden && s->kv_dim <= (2u * s->hidden - qd) / 2u &&
        !(qd & 63u) && !(s->kv_dim & 63u)) {
        s->shared_qkv = 1;
        s->d_q_in = s->d_gate;
        s->d_k_in = s->d_q_in + act_seq * qd * sizeof(float);
        s->d_v_in = s->d_k_in + act_seq * s->kv_dim * sizeof(float);
        s->d_attn_out = s->d_up;
    } else {
        if (marrow_cuda_train_alloc(act_seq * qd * sizeof(float), &s->d_q_in) != 0) return -4;
        if (marrow_cuda_train_alloc(act_seq * s->kv_dim * sizeof(float), &s->d_k_in) != 0) return -4;
        if (marrow_cuda_train_alloc(act_seq * s->kv_dim * sizeof(float), &s->d_v_in) != 0) return -4;
        if (marrow_cuda_train_alloc(act_seq * qd * sizeof(float), &s->d_attn_out) != 0) return -4;
    }
    if (marrow_cuda_train_alloc(s->vocab * sizeof(float), &s->d_logits) != 0) return -4;
    if (marrow_cuda_train_alloc(sizeof(uint32_t), &s->d_argmax) != 0) return -4;
    if (marrow_cuda_train_alloc(act_seq * sizeof(uint32_t), &s->d_out_tokens) != 0) return -4;
    if (marrow_cuda_train_alloc((uint64_t)CUDA_KV_ARGMAX_BLOCKS * sizeof(float), &s->d_argmax_vals) != 0) return -4;
    if (marrow_cuda_train_alloc((uint64_t)CUDA_KV_ARGMAX_BLOCKS * sizeof(uint32_t), &s->d_argmax_idxs) != 0) return -4;
    if (p_cuStreamCreate(&s->stream, CU_STREAM_NON_BLOCKING) != 0) {
        s->stream = NULL;
    }
    s->ws_bytes = g_tr_ws_bytes;
    if (p_cuMemAlloc_v2(&s->d_ws, s->ws_bytes) != 0) {
        s->d_ws = 0;
        s->ws_bytes = 0;
    }

    int32_t has_ggml = 0;
    for (uint64_t wi = 0; wi < s->n_weights; ++wi) {
        if ((s->weights[wi].kind >= 4 && s->weights[wi].kind <= 7) || s->weights[wi].kind == 9) { has_ggml = 1; break; }
    }
    if (has_ggml) {
        uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
        uint64_t max_k = s->dim;
        if (s->hidden > max_k) max_k = s->hidden;
        if (qd > max_k) max_k = qd;
        size_t q8_need = (size_t)((max_k + 31u) / 32u) * 48u;
        size_t row_need = (size_t)max_k * sizeof(float);
        if (kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) != 0) return -3;
        if (kv_ensure_tmp_s(&s->d_row_tmp, &s->row_tmp_bytes, row_need) != 0) return -3;
    }

    s->pos = 0u;
    s->d_pos_dirty = 1;
    s->finalized = 1;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_reset(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized) return -1;
    s->pos = 0u;
    s->d_pos_dirty = 1;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_truncate(uint64_t handle, uint64_t new_pos) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized) return -1;
    if (new_pos > s->pos) return -2;
    s->pos = new_pos;
    s->d_pos_dirty = 1;
    return 0;
}

static void kv_launch_emb_buffers(CudaKvSession* s, uint64_t tokens, uint64_t out, uint64_t n_ids, CUstream st) {
    const CudaKvWeight* emb = &s->weights[0];
    uint64_t total = n_ids * s->dim;
    if (emb->kind >= 4 && emb->kind <= 8 && g_decode.fn_gguf_embed) {
        uint64_t raw = emb->d_q;
        int32_t type = emb->ggml_type;
        void* ep[] = { &raw, &tokens, &out, &n_ids, &s->dim, &type, &s->tied_lm_head };
        kv_launch_1d_s(g_decode.fn_gguf_embed, total, ep, st);
    } else if (emb->kind == 3 && emb->d_q != 0u && emb->d_scales != 0u && emb->d_zeros != 0u && g_train.fn_emb_fwd_q4) {
        uint64_t pq = emb->d_q, ps = emb->d_scales, pz = emb->d_zeros, gs = emb->group_size;
        void* ep[8] = { &pq, &ps, &pz, &tokens, &out, &n_ids, &s->dim, &gs };
        kv_launch_1d_s(g_train.fn_emb_fwd_q4, total, ep, st);
    } else if (emb->kind == 2 && emb->d_q != 0u && emb->d_scales != 0u && g_train.fn_emb_fwd_q8) {
        uint64_t pq = emb->d_q, ps = emb->d_scales;
        void* ep[6] = { &pq, &ps, &tokens, &out, &n_ids, &s->dim };
        kv_launch_1d_s(g_train.fn_emb_fwd_q8, total, ep, st);
    } else if (emb->kind == 1 && emb->d_f16 != 0u) {
        uint64_t pf = emb->d_f16;
        void* ep[5] = { &pf, &tokens, &out, &n_ids, &s->dim };
        kv_launch_1d_s(g_train.fn_emb_fwd_f16, total, ep, st);
    } else {
        uint64_t pf = emb->d_f32;
        void* ep[5] = { &pf, &tokens, &out, &n_ids, &s->dim };
        kv_launch_1d_s(g_train.fn_emb_fwd, total, ep, st);
    }
}

static void kv_launch_emb_s(CudaKvSession* s, uint64_t n_ids, CUstream st) {
    kv_launch_emb_buffers(s, s->d_tokens, s->d_x, n_ids, st);
}

static int32_t kv_enqueue_decode_step(CudaKvSession* s, int32_t with_argmax) {
    CUstream st = kv_stream(s);
    uint64_t one = 1u;
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    kv_launch_emb_s(s, one, st);

    uint64_t half = s->head_dim / 2u;
    uint64_t rope_n = s->heads * half;
    float scale = 1.0f / sqrtf((float)s->head_dim);

    int fp16_kv = s->kv_dtype == 1 && s->d_inv_freq && g_train.fn_kv_rope_devpos_freq_f16 && g_train.fn_kv_sdpa_devpos_f16;
    for (uint64_t l = 0; l < s->depth; ++l) {
        uint64_t b = 1u + 9u * l;
        void* n1p[7] = { &s->d_x, &s->weights[b].d_f32, &s->d_h, &s->d_rstd, &one, &s->dim, &s->eps };
        p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, 1, 1, 1, 256, 1, 1, 0, st, n1p, NULL);

        int32_t rc = kv_qkv_fused_dispatch(s, &s->weights[b + 1u], &s->weights[b + 2u], &s->weights[b + 3u], 1u);
        if (rc != 0) return rc;
        if (s->d_q_bias && s->d_q_bias[l]) {
            void* bp[4] = { &s->d_q_in, &s->d_q_bias[l], &one, &qd };
            kv_launch_1d_s(g_train.fn_add_row_bias, qd, bp, st);
        }
        if (s->d_k_bias && s->d_k_bias[l]) {
            void* bp[4] = { &s->d_k_in, &s->d_k_bias[l], &one, &s->kv_dim };
            kv_launch_1d_s(g_train.fn_add_row_bias, s->kv_dim, bp, st);
        }
        if (s->d_v_bias && s->d_v_bias[l]) {
            void* bp[4] = { &s->d_v_in, &s->d_v_bias[l], &one, &s->kv_dim };
            kv_launch_1d_s(g_train.fn_add_row_bias, s->kv_dim, bp, st);
        }
        int fuse_norm = fp16_kv && s->mode == 1 && g_train.fn_kv_norm_devpos_f16 &&
            s->d_q_norm && s->d_q_norm[l] && s->d_k_norm && s->d_k_norm[l] &&
            (s->head_dim == 64u || s->head_dim == 128u) && s->heads + s->kv_heads <= 65535u;
        if (!fuse_norm && s->d_q_norm && s->d_q_norm[l]) {
            void* qp[7] = { &s->d_q_in, &s->d_q_norm[l], &s->d_q_in, &s->d_rstd, &s->heads, &s->head_dim, &s->eps };
            p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, qp, NULL);
        }
        if (!fuse_norm && s->d_k_norm && s->d_k_norm[l]) {
            void* kp[7] = { &s->d_k_in, &s->d_k_norm[l], &s->d_k_in, &s->d_rstd, &s->kv_heads, &s->head_dim, &s->eps };
            p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)s->kv_heads, 1, 1, 256, 1, 1, 0, st, kp, NULL);
        }

        uint64_t kc = s->k_cache[l];
        uint64_t vc = s->v_cache[l];
        if (fp16_kv) {
            void* rp[16] = {
                &s->d_q_in, &s->d_k_in, &s->d_v_in,
                &s->d_q_rot, &kc, &vc,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &s->d_inv_freq, &s->rope_mscale,
                fuse_norm ? &s->d_q_norm[l] : NULL, fuse_norm ? &s->d_k_norm[l] : NULL, &s->eps
            };
            if (fuse_norm) {
                CUresult rc_norm = p_cuLaunchKernel(g_train.fn_kv_norm_devpos_f16,
                    1, (unsigned int)(s->heads + s->kv_heads), 1, 32, 1, 1, 0, st, rp, NULL);
                if (rc_norm != 0) return (int32_t)rc_norm;
            } else {
                kv_launch_1d_s(g_train.fn_kv_rope_devpos_freq_f16, rope_n, rp, st);
            }
            void* sp[10] = {
                &s->d_q_rot, &kc, &vc, &s->d_attn_out,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &scale
            };
            int wide = s->mode == 1 && s->head_dim == 128u && g_train.fn_kv_decode128_f16;
            CUfunction step = wide ? g_train.fn_kv_decode128_f16 : g_train.fn_kv_sdpa_devpos_f16;
            // The projected input is dead until the FFN. Reuse its buffer for
            // eight 128-element partials and their aligned softmax statistics.
            int split = wide && s->max_seq >= 1024u && s->heads <= 64u &&
                s->max_seq * s->dim >= s->heads * 8u * 132u && g_train.fn_kv_merge128_f16;
            if (split) sp[3] = &s->d_h;
            CUresult status = p_cuLaunchKernel(step, (unsigned int)s->heads, split ? 8u : 1u, 1,
                wide ? 512u : 128u, 1, 1, 0, st, sp, NULL);
            if (status != 0) return (int32_t)status;
            if (split) {
                void* mp[2] = { &s->d_h, &s->d_attn_out };
                status = p_cuLaunchKernel(g_train.fn_kv_merge128_f16, (unsigned int)s->heads,
                                          1, 1, 128, 1, 1, 0, st, mp, NULL);
                if (status != 0) return (int32_t)status;
            }
        } else if (s->kv_dtype == 2 && s->d_inv_freq && g_train.fn_kv_rope_devpos_freq_i8 && g_train.fn_kv_sdpa_devpos_i8) {
            uint64_t ks = s->k_scale[l];
            uint64_t vs = s->v_scale[l];
            void* rp[15] = {
                &s->d_q_in, &s->d_k_in, &s->d_v_in,
                &s->d_q_rot, &kc, &vc, &ks, &vs,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &s->d_inv_freq, &s->rope_mscale
            };
            p_cuLaunchKernel(g_train.fn_kv_rope_devpos_freq_i8, (unsigned int)s->heads, 1, 1, 32, 1, 1, 0, st, rp, NULL);
            void* sp[12] = {
                &s->d_q_rot, &kc, &vc, &ks, &vs, &s->d_attn_out,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &scale
            };
            p_cuLaunchKernel(g_train.fn_kv_sdpa_devpos_i8, (unsigned int)s->heads, 1, 1, 128, 1, 1, 0, st, sp, NULL);
        } else if (s->kv_dtype == 3) {
            if (!s->d_inv_freq || !g_train.fn_kv_rope_devpos_freq_q4 || !g_train.fn_kv_sdpa_devpos_q4) return -99;
            uint64_t ks = s->k_scale[l];
            uint64_t vs = s->v_scale[l];
            void* rp[15] = {
                &s->d_q_in, &s->d_k_in, &s->d_v_in,
                &s->d_q_rot, &kc, &vc, &ks, &vs,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &s->d_inv_freq, &s->rope_mscale
            };
            CUresult rrc = p_cuLaunchKernel(g_train.fn_kv_rope_devpos_freq_q4, (unsigned int)s->heads, 1, 1, 32, 1, 1, 0, st, rp, NULL);
            if (rrc != 0) return (int32_t)rrc;
            void* sp[12] = {
                &s->d_q_rot, &kc, &vc, &ks, &vs, &s->d_attn_out,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &scale
            };
            CUresult arc = p_cuLaunchKernel(g_train.fn_kv_sdpa_devpos_q4, (unsigned int)s->heads, 1, 1, 128, 1, 1, 0, st, sp, NULL);
            if (arc != 0) return (int32_t)arc;
        } else {
            if (s->d_inv_freq && g_train.fn_kv_rope_devpos_freq) {
                void* rp[13] = {
                    &s->d_q_in, &s->d_k_in, &s->d_v_in,
                    &s->d_q_rot, &kc, &vc,
                    &s->heads, &s->kv_heads, &s->head_dim,
                    &s->d_pos, &s->max_seq, &s->d_inv_freq, &s->rope_mscale
                };
                kv_launch_1d_s(g_train.fn_kv_rope_devpos_freq, rope_n, rp, st);
            } else {
                void* rp[12] = {
                    &s->d_q_in, &s->d_k_in, &s->d_v_in,
                    &s->d_q_rot, &kc, &vc,
                    &s->heads, &s->kv_heads, &s->head_dim,
                    &s->d_pos, &s->max_seq, &s->theta
                };
                kv_launch_1d_s(g_train.fn_kv_rope_devpos, rope_n, rp, st);
            }

            void* sp[10] = {
                &s->d_q_rot, &kc, &vc, &s->d_attn_out,
                &s->heads, &s->kv_heads, &s->head_dim,
                &s->d_pos, &s->max_seq, &scale
            };
            p_cuLaunchKernel(g_train.fn_kv_sdpa_devpos, (unsigned int)s->heads, 1, 1, 128, 1, 1, 0, st, sp, NULL);
        }

        rc = kv_linear_dispatch_s(s, &s->weights[b + 4u], s->d_attn_out, s->d_x, 1u, s->dim, qd, 1, 0);
        if (rc != 0) return rc;

        void* n2p[7] = { &s->d_x, &s->weights[b + 5u].d_f32, &s->d_h, &s->d_rstd, &one, &s->dim, &s->eps };
        p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, 1, 1, 1, 256, 1, 1, 0, st, n2p, NULL);
        rc = kv_swiglu_fused_dispatch(s, &s->weights[b + 6u], &s->weights[b + 7u], 1u);
        if (rc != 0) return rc;
        rc = kv_linear_dispatch_s(s, &s->weights[b + 8u], s->d_gate, s->d_x, 1u, s->dim, s->hidden, 1, 0);
        if (rc != 0) return rc;
    }

    void* nfp[7] = { &s->d_x, &s->weights[s->n_weights - 2u].d_f32, &s->d_h, &s->d_rstd, &one, &s->dim, &s->eps };
    p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, 1, 1, 1, 256, 1, 1, 0, st, nfp, NULL);
    const CudaKvWeight* w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
        ? &s->weights[0]
        : &s->weights[s->n_weights - 1u];
    int32_t rc = kv_linear_dispatch_s(s, w_lm, s->d_h, s->d_logits, 1u, s->vocab, s->dim, 0, 0);
    if (rc != 0) return rc;
    if (s->final_logit_softcap > 0.0f && g_train.fn_softcap_f32) {
        uint64_t vn = s->vocab;
        float cap = s->final_logit_softcap;
        void* scp[3] = { &s->d_logits, &vn, &cap };
        kv_launch_1d_s(g_train.fn_softcap_f32, vn, scp, st);
    }

    if (with_argmax) {
        kv_launch_argmax_s(s);
    }
    void* ip[1] = { &s->d_pos };
    p_cuLaunchKernel(g_train.fn_kv_inc_pos, 1, 1, 1, 1, 1, 1, 0, st, ip, NULL);
    return 0;
}

static void kv_ensure_decode_graph(CudaKvSession* s, int32_t with_argmax) {
    CUstream st = kv_stream(s);
    CUgraphExec* exec_slot = with_argmax ? &s->graph_greedy : &s->graph_logits;
    int32_t* warm_slot = with_argmax ? &s->graph_greedy_warmed : &s->graph_logits_warmed;
    int32_t* fail_slot = with_argmax ? &s->graph_greedy_failed : &s->graph_logits_failed;
    uint64_t* p_a16 = with_argmax ? &s->graph_greedy_a16 : &s->graph_logits_a16;
    uint64_t* p_b16 = with_argmax ? &s->graph_greedy_b16 : &s->graph_logits_b16;
    uint64_t* p_q8 = with_argmax ? &s->graph_greedy_q8 : &s->graph_logits_q8;
    uint64_t* p_row = with_argmax ? &s->graph_greedy_row : &s->graph_logits_row;

    if (*exec_slot) {
        if (*p_a16 != (uint64_t)s->d_a16 || *p_b16 != (uint64_t)s->d_b16 ||
            *p_q8 != (uint64_t)s->d_q8_1 || *p_row != (uint64_t)s->d_row_tmp) {
            if (p_cuGraphExecDestroy) p_cuGraphExecDestroy(*exec_slot);
            *exec_slot = NULL;
            *warm_slot = 1;
        }
    }

    if (!(*exec_slot) && !(*fail_slot) && (*warm_slot) &&
        p_cuStreamBeginCapture_v2 && p_cuStreamEndCapture && p_cuGraphInstantiateWithFlags && p_cuGraphLaunch) {
        p_cuStreamSynchronize(st);
        g_train.graph_capturing = 1;
        CUresult beg = p_cuStreamBeginCapture_v2(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (beg == 0) {
            int32_t erc = kv_enqueue_decode_step(s, with_argmax);
            CUgraph graph = NULL;
            CUresult end = p_cuStreamEndCapture(st, &graph);
            g_train.graph_capturing = 0;
            if (erc == 0 && end == 0 && graph) {
                CUresult inst = p_cuGraphInstantiateWithFlags(exec_slot, graph, 0);
                p_cuGraphDestroy(graph);
                if (inst == 0 && *exec_slot) {
                    *p_a16 = (uint64_t)s->d_a16;
                    *p_b16 = (uint64_t)s->d_b16;
                    *p_q8 = (uint64_t)s->d_q8_1;
                    *p_row = (uint64_t)s->d_row_tmp;
                } else {
                    *exec_slot = NULL;
                    *fail_slot = 1;
                }
            } else {
                if (graph) p_cuGraphDestroy(graph);
                *fail_slot = 1;
            }
        } else {
            g_train.graph_capturing = 0;
            *fail_slot = 1;
        }
    }
}

static int32_t kv_run_decode_1(CudaKvSession* s, uint32_t token, int32_t with_argmax) {
    if (!s || !s->finalized || s->pos + 1u > s->max_seq) return -1;
    CUstream st = kv_stream(s);
    if (s->d_pos_dirty) {
        CUresult pr = p_cuMemcpyHtoDAsync_v2((CUdeviceptr)s->d_pos, &s->pos, sizeof(uint64_t), st);
        if (pr != 0) return (int32_t)pr;
        s->d_pos_dirty = 0;
    }
    CUresult tr = p_cuMemcpyHtoDAsync_v2((CUdeviceptr)s->d_tokens, &token, sizeof(uint32_t), st);
    if (tr != 0) return (int32_t)tr;

    int32_t* warm_slot = with_argmax ? &s->graph_greedy_warmed : &s->graph_logits_warmed;
    if (!(*warm_slot)) {
        /* Run 1 eager warmup step to size scratch buffers and warm cuBLASLt caches before capture. */
        int32_t erc = kv_enqueue_decode_step(s, with_argmax);
        if (erc != 0) return erc;
        *warm_slot = 1;
        s->pos += 1u;
        return 0;
    }

    kv_ensure_decode_graph(s, with_argmax);
    CUgraphExec exec_slot = with_argmax ? s->graph_greedy : s->graph_logits;
    if (exec_slot) {
        CUresult lrc = p_cuGraphLaunch(exec_slot, st);
        if (lrc != 0) return (int32_t)lrc;
    } else {
        int32_t erc = kv_enqueue_decode_step(s, with_argmax);
        if (erc != 0) return erc;
    }
    s->pos += 1u;
    return 0;
}

static int32_t kv_share_cast(CudaKvSession* s, uint64_t seq_q) {
    if (!s->stream) return 0;
    uint64_t count = seq_q * s->dim;
    CUdeviceptr dst = kv_cast_scratch(s, s->d_h, count);
    if (!dst) {
        if (kv_ensure_tmp_s(&s->d_a16, &s->a16_bytes, (size_t)count * 2u) != 0) return 0;
        dst = s->d_a16;
    }
    kv_launch_cast_a16_s(s, s->d_h, count, dst);
    return 1;
}

static int kv_norm_to_half(CudaKvSession* s, CUdeviceptr residual, CUdeviceptr weight,
                           CUdeviceptr output, uint64_t seq) {
    void* args[] = { &residual, &weight, &output, &s->dim, &s->eps };
    return p_cuLaunchKernel(g_train.fn_kv_norm_cast, (unsigned)seq, 1, 1,
                            256, 1, 1, 0, s->stream, args, NULL) == 0;
}

/* The FP16 input of a packed projection fits in the inactive RoPE buffer.
 * If cuBLASLt has no algorithm, leave the residual for the ordinary path. */
static int kv_norm_project(CudaKvSession* s, uint64_t residual, const CudaKvWeight* norm,
                           uint64_t seq, uint64_t columns) {
    if (!g_train.fn_kv_norm_cast || !s->stream || !s->d_ws || 2u * s->q_dim < s->dim ||
        (s->single_prompt && seq <= 128u && s->dim <= 768u)) return 0;
    TrGemmCacheEntry* e = tr_get_gemm_entry(0, 1, seq, columns, s->dim,
                                           CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
    if (!e) return 0;
    if (!kv_norm_to_half(s, residual, norm->d_f32, s->d_q_rot, seq)) return 0;
    return kv_matmul_fp16(e, norm[1].d_f16, s->d_q_rot, s->d_gate, 0.f,
                          s->d_ws, s->ws_bytes, s->stream);
}

// On SM86 the default wide projection can schedule many small tiles.
// Ask cuBLASLt for a larger tile only when it can halve the wave count
// without a reduction workspace. Leave the shared training plan untouched.
static int kv_pick_gate_plan(CudaKvSession* s, const TrGemmCacheEntry* e) {
    if (g_disk.sm_key != 806u || e->m < 384u || e->m % 128u != 0u || e->n < 5u * e->k) return 0;
    if (s->gate_plan_rows == e->m) return s->gate_plan_valid;
    s->gate_plan_rows = e->m;
    s->gate_plan_valid = 0;
    cublasLtMatmulPreference_t pref = NULL;
    if (p_cublasLtMatmulPreferenceCreate(&pref)) return 0;
    cublasLtMatmulHeuristicResult_t first, alt;
    int count = 0;
    if (!p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &s->ws_bytes, sizeof(s->ws_bytes)) &&
        !p_cublasLtMatmulAlgoGetHeuristic(g_lt, e->desc, e->lb, e->la, e->lc, e->lc, pref, 1, &first, &count) &&
        count == 1 && !first.state && first.wavesCount > 4.f) {
        float limit = first.wavesCount * 0.5f;
        count = 0;
        if (!p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT,
                                                    &limit, sizeof(limit)) &&
            !p_cublasLtMatmulAlgoGetHeuristic(g_lt, e->desc, e->lb, e->la, e->lc, e->lc, pref, 1, &alt, &count) &&
            count == 1 && !alt.state && !alt.workspaceSize && alt.wavesCount >= 1.f && alt.wavesCount <= limit) {
            s->gate_plan = alt.algo;
            s->gate_plan_valid = 1;
        }
    }
    p_cublasLtMatmulPreferenceDestroy(pref);
    return s->gate_plan_valid;
}

static int kv_norm_project_f16(CudaKvSession* s, uint64_t residual, const CudaKvWeight* norm,
                               CUdeviceptr in_h16, CUdeviceptr out_h16,
                               uint64_t seq, uint64_t columns, int gate_up) {
    if (!g_train.fn_kv_norm_cast || !s->stream || !s->d_ws ||
        (s->single_prompt && seq <= 128u && s->dim <= 768u)) return 0;
    TrGemmCacheEntry* e = tr_get_gemm_entry(0, 1, seq, columns, s->dim,
                                           CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F);
    if (!e) return 0;
    if (!kv_norm_to_half(s, residual, norm->d_f32, in_h16, seq)) return 0;
    if (gate_up && kv_pick_gate_plan(s, e)) {
        TrGemmCacheEntry alt = *e;
        alt.algo = s->gate_plan;
        if (kv_matmul_fp16(&alt, norm[1].d_f16, in_h16, out_h16, 0.f,
                           s->d_ws, s->ws_bytes, s->stream)) return 1;
        s->gate_plan_valid = 0;
    }
    return kv_matmul_fp16(e, norm[1].d_f16, in_h16, out_h16, 0.f,
                          s->d_ws, s->ws_bytes, s->stream);
}

static int kv_can_packed_ffn_h16(CudaKvSession* s, CudaKvWeight* gate, uint64_t seq) {
    return s->paired_scratch && gate[0].pack_view && gate[1].pack_view &&
        gate[2].kind == 1 && s->ffn_act == 0 && s->d_ws && s->stream &&
        g_train.fn_kv_packed_swiglu_h16 && g_train.fn_kv_norm_cast &&
        seq >= 16u && seq <= 65535u && (s->hidden % 8u == 0u) &&
        !(s->single_prompt && seq <= 128u && s->dim <= 768u) &&
        seq * s->hidden <= 2u * s->max_seq * s->q_dim &&
        seq * s->dim <= 2u * s->max_seq * s->dim &&
        s->hidden <= UINT32_MAX / 2u;
}

// At two to four full 128-row tiles the same weight panel can serve
// adjacent blocks. Longer prompts keep the packed cuBLASLt route.
static int kv_turing_gate(CudaKvSession* s, CUdeviceptr residual, CudaKvWeight* gate, uint64_t seq) {
    if (!g_train.fn_kv_gate_mma || !g_train.fn_kv_norm_cast || g_disk.sm_key != 705u ||
        seq % 128u || seq / 128u < 2u || seq / 128u > 4u ||
        !s->dim || s->dim % 32u || !s->hidden || s->hidden % 64u ||
        s->dim > UINT32_MAX / seq || s->hidden > UINT32_MAX / seq ||
        2u * s->hidden > UINT32_MAX / s->dim) return 0;
    if (!kv_norm_to_half(s, residual, gate[-1].d_f32, s->d_q_rot, seq)) return 0;
    unsigned k = (unsigned)s->dim;
    unsigned hidden = (unsigned)s->hidden;
    void* args[] = { &s->d_q_rot, &gate->d_f16, &s->d_gate, &k, &hidden };
    return p_cuLaunchKernel(g_train.fn_kv_gate_mma, hidden / 64u, (unsigned)(seq / 128u),
                            1, 128, 1, 1, 0, s->stream, args, NULL) == 0;
}

/* The fallback groups gate and up by row. Its SwiGLU kernel rounds once to
 * half in the dead RoPE buffer, as the separate cast would for the down GEMM.
 * A missing algorithm leaves the residual untouched for the ordinary path. */
static int kv_packed_ffn(CudaKvSession* s, uint64_t residual, CudaKvWeight* gate, uint64_t seq) {
    if (kv_can_packed_ffn_h16(s, gate, seq) &&
        kv_norm_project_f16(s, residual, gate - 1, s->d_h, s->d_gate, seq, 2u * s->hidden, 1)) {
        unsigned width8 = (unsigned)(s->hidden / 8u);
        void* sargs[] = { &s->d_gate, &s->d_q_rot, &width8 };
        if (p_cuLaunchKernel(g_train.fn_kv_packed_swiglu_h16, (width8 + 255u) / 256u,
                             (unsigned)seq, 1, 256, 1, 1, 0, s->stream, sargs, NULL) == 0) {
            TrGemmCacheEntry* down = tr_get_gemm_entry(0, 1, seq, s->dim, s->hidden,
                                                      CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
            if (down && kv_matmul_fp16(down, gate[2].d_f16, s->d_q_rot, residual, 1.f,
                                       s->d_ws, s->ws_bytes, s->stream)) {
                return 1;
            }
        }
    }
    if (!s->paired_scratch || !gate[0].pack_view || !gate[1].pack_view ||
        gate[2].kind != 1 || s->ffn_act != 0 || !s->d_ws || !s->stream ||
        seq < 16u || seq > 65535u || seq * s->hidden > 2u * s->max_seq * s->q_dim ||
        2u * s->q_dim < s->dim || s->hidden > UINT32_MAX / 2u ||
        !g_train.fn_kv_packed_swiglu) return 0;
    int fused = kv_turing_gate(s, residual, gate, seq);
    if (!fused && !kv_norm_project(s, residual, gate - 1, seq, 2u * s->hidden)) return 0;
    TrGemmCacheEntry* down = tr_get_gemm_entry(0, 1, seq, s->dim, s->hidden,
                                              CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
    if (!down) return 0;
    if (!fused) {
        unsigned width = (unsigned)(s->hidden / 4u);
        void* args[] = { &s->d_gate, &s->d_q_rot, &width };
        CUresult rc = p_cuLaunchKernel(g_train.fn_kv_packed_swiglu, (width + 255u) / 256u,
                                      (unsigned)seq, 1, 256, 1, 1, 0, s->stream, args, NULL);
        if (rc != 0) return 0;
    }
    CUdeviceptr input = fused ? s->d_gate : s->d_q_rot;
    return kv_matmul_fp16(down, gate[2].d_f16, input, residual, 1.f,
                          s->d_ws, s->ws_bytes, s->stream);
}

// The projection writes the rotated queries and both caches in place.
// The packed path has already checked the weights, bias and scratch space.
static int kv_turing_qkv(CudaKvSession* s, uint64_t layer, uint64_t base,
                         uint64_t seq, CUdeviceptr table) {
    if (!table || !g_train.fn_kv_qkv_mma || !g_train.fn_kv_norm_cast || !s->stream ||
        s->head_dim != 128u || !s->dim || s->dim % 32u || s->dim > 2u * s->hidden ||
        seq % 128u || seq < 256u || seq > 1024u || !s->q_dim || !s->kv_dim ||
        s->max_seq > UINT32_MAX / s->q_dim || s->max_seq > UINT32_MAX / s->kv_dim ||
        s->q_dim + 2u * s->kv_dim > UINT32_MAX / s->dim) return 0;
    if (!g_disk.cache_loaded) tr_load_disk_cache();
    if (g_disk.sm_key != 705u ||
        !kv_norm_to_half(s, s->d_x, s->weights[base].d_f32, s->d_gate, seq)) return 0;
    unsigned dim = (unsigned)s->dim;
    unsigned rows = (unsigned)seq;
    unsigned heads = (unsigned)s->heads;
    unsigned kv_heads = (unsigned)s->kv_heads;
    unsigned offset = (unsigned)s->pos;
    unsigned capacity = (unsigned)s->max_seq;
    void* args[] = {
        &s->d_gate, &s->weights[base + 1u].d_f16, &s->d_q_rot, &s->k_cache[layer], &s->v_cache[layer],
        &dim, &rows, &heads, &kv_heads, &offset, &capacity, &table,
        &s->d_q_norm[layer], &s->d_k_norm[layer], &s->eps
    };
    return p_cuLaunchKernel(g_train.fn_kv_qkv_mma, heads + 2u * kv_heads, rows / 128u,
                            1, 128, 1, 1, 0, s->stream, args, NULL) == 0;
}

static int32_t kv_enqueue_prompt(CudaKvSession* s, uint64_t seq_q, int last_only) {
    CUstream st = kv_stream(s);

    kv_launch_emb_s(s, seq_q, st);

    uint64_t half = s->head_dim / 2u;
    uint64_t rope_n = seq_q * s->heads * half;
    float scale = 1.0f / sqrtf((float)s->head_dim);
    uint64_t pos_offset = s->pos;
    int tiled = g_train.fn_kv_flash_attn2_f16 && s->mode == 1 && seq_q >= 16u &&
        (s->head_dim == 64u || s->head_dim == 128u) && s->max_seq <= UINT32_MAX - 64u;
    // The direct and fallback attention kernels must both accept FP16 queries.
    int can_pack_q = tiled && s->kv_dtype == 1 && g_train.fn_kv_norm_q16 &&
        g_train.fn_kv_flash_q16 && g_train.fn_kv_flash_q16_halfout;
    CUdeviceptr table = 0;
    // Use only the space after the active normalization rows. A full cache
    // or an older cubin keeps the original per-head angle calculation.
    if (can_pack_q && seq_q >= 128u && s->paired_scratch && !s->has_qkv_bias &&
        s->d_q_norm && s->d_k_norm && s->d_inv_freq &&
        (s->max_seq - seq_q) * s->dim >= seq_q * s->head_dim &&
        g_train.fn_kv_angles && g_train.fn_kv_packed_angles) {
        table = s->d_h + seq_q * s->dim * sizeof(float);
        void* angles[] = { &table, &s->d_inv_freq, &s->head_dim, &pos_offset, &s->rope_mscale };
        CUresult rc = p_cuLaunchKernel(g_train.fn_kv_angles, (unsigned)seq_q, 1, 1,
                                      (unsigned)half, 1, 1, 0, st, angles, NULL);
        if (rc != 0) table = 0;
    }

    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    for (uint64_t l = 0; l < s->depth; ++l) {
        uint64_t b = 1u + 9u * l;
        int applied_output = 0;
        int fuse_norm = s->mode == 1 && s->kv_dtype == 1 && seq_q >= 16u && s->d_inv_freq &&
            g_train.fn_kv_norm_rope_f16 && g_train.fn_kv_rope_append_freq_f16 && g_train.fn_kv_gqa_sdpa_f16 &&
            s->d_q_norm && s->d_q_norm[l] && s->d_k_norm && s->d_k_norm[l] &&
            (s->head_dim == 64u || s->head_dim == 128u) && s->heads + s->kv_heads <= 65535u;
        int packed_qkv = fuse_norm && s->paired_scratch && !s->has_qkv_bias &&
            g_train.fn_kv_packed_norm_rope && qd + 2u * s->kv_dim <= 2u * s->hidden &&
            s->weights[b + 1u].pack_view && s->weights[b + 2u].pack_view && s->weights[b + 3u].pack_view;
        int projected_h16 = packed_qkv && can_pack_q && table && g_train.fn_kv_packed_angles_h16 &&
            kv_norm_project_f16(s, s->d_x, &s->weights[b], s->d_h, s->d_gate, seq_q,
                                qd + 2u * s->kv_dim, 0);
        int projected = !projected_h16 && packed_qkv && kv_turing_qkv(s, l, b, seq_q, table);
        if (packed_qkv && !projected_h16 && !projected)
            packed_qkv = kv_norm_project(s, s->d_x, &s->weights[b], seq_q, qd + 2u * s->kv_dim);
        int32_t rc = 0;
        if (!packed_qkv) {
            void* n1p[7] = { &s->d_x, &s->weights[b].d_f32, &s->d_h, &s->d_rstd, &seq_q, &s->dim, &s->eps };
            p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)seq_q, 1, 1, 256, 1, 1, 0, st, n1p, NULL);
        }
        if (seq_q < 4u) {
            rc = kv_qkv_fused_dispatch(s, &s->weights[b + 1u], &s->weights[b + 2u], &s->weights[b + 3u], seq_q);
            if (rc != 0) return rc;
        } else if (!packed_qkv) {
            /* Cast d_h once and reuse across Q, K, and V. */
            int32_t can_reuse = (seq_q >= 4u && s->weights[b + 1u].kind != 0 && s->weights[b + 2u].kind != 0 && s->weights[b + 3u].kind != 0 &&
                                 s->dim >= 16u && qd >= 16u && s->kv_dim >= 16u && ((s->dim & 7u) == 0u));
            int32_t did_cast = can_reuse && kv_share_cast(s, seq_q);
            rc = kv_linear_dispatch_s(s, &s->weights[b + 1u], s->d_h, s->d_q_in, seq_q, qd, s->dim, 0, did_cast);
            if (rc != 0) return rc;
            rc = kv_linear_dispatch_s(s, &s->weights[b + 2u], s->d_h, s->d_k_in, seq_q, s->kv_dim, s->dim, 0, did_cast);
            if (rc != 0) return rc;
            rc = kv_linear_dispatch_s(s, &s->weights[b + 3u], s->d_h, s->d_v_in, seq_q, s->kv_dim, s->dim, 0, did_cast);
            if (rc != 0) return rc;
        }
        if (s->d_q_bias && s->d_q_bias[l]) {
            void* bp[4] = { &s->d_q_in, &s->d_q_bias[l], &seq_q, &qd };
            kv_launch_1d_s(g_train.fn_add_row_bias, seq_q * qd, bp, st);
        }
        if (s->d_k_bias && s->d_k_bias[l]) {
            void* bp[4] = { &s->d_k_in, &s->d_k_bias[l], &seq_q, &s->kv_dim };
            kv_launch_1d_s(g_train.fn_add_row_bias, seq_q * s->kv_dim, bp, st);
        }
        if (s->d_v_bias && s->d_v_bias[l]) {
            void* bp[4] = { &s->d_v_in, &s->d_v_bias[l], &seq_q, &s->kv_dim };
            kv_launch_1d_s(g_train.fn_add_row_bias, seq_q * s->kv_dim, bp, st);
        }
        if (!fuse_norm && s->d_q_norm && s->d_q_norm[l]) {
            uint64_t q_rows = seq_q * s->heads;
            void* qp[7] = { &s->d_q_in, &s->d_q_norm[l], &s->d_q_in, &s->d_rstd, &q_rows, &s->head_dim, &s->eps };
            p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)q_rows, 1, 1, 256, 1, 1, 0, st, qp, NULL);
        }
        if (!fuse_norm && s->d_k_norm && s->d_k_norm[l]) {
            uint64_t k_rows = seq_q * s->kv_heads;
            void* kp[7] = { &s->d_k_in, &s->d_k_norm[l], &s->d_k_in, &s->d_rstd, &k_rows, &s->head_dim, &s->eps };
            p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)k_rows, 1, 1, 256, 1, 1, 0, st, kp, NULL);
        }

        // Every KV entry is live, but only the final logit needs the last
        // layer's residual. Keep a full tile for the same Tensor Core path.
        // Verification and partial offload still request all hidden rows.
        uint64_t rows = seq_q;
        if (last_only && seq_q >= 256u && l + 1u == s->depth && packed_qkv &&
            s->weights[b + 4u].kind == 1 && s->weights[b + 6u].kind == 1 &&
            s->weights[b + 7u].kind == 1 && s->weights[b + 8u].kind == 1)
            rows = 64u + seq_q % 64u;
        uint64_t skip = seq_q - rows;
        uint64_t residual = s->d_x + skip * s->dim * sizeof(float);
        uint64_t attention_out = s->d_attn_out + skip * qd * sizeof(float);
        uint64_t kc = s->k_cache[l];
        uint64_t vc = s->v_cache[l];
        if (s->kv_dtype == 1 && s->d_inv_freq && g_train.fn_kv_rope_append_freq_f16 && g_train.fn_kv_gqa_sdpa_f16) {
            int half_q = can_pack_q && packed_qkv;
            CUdeviceptr frequencies = half_q && table ? table : s->d_inv_freq;
            void* rp[17] = {
                &s->d_q_in, &s->d_k_in, &s->d_v_in,
                &s->d_q_rot, &kc, &vc,
                &seq_q, &s->heads, &s->kv_heads, &s->head_dim,
                &pos_offset, &s->max_seq, &frequencies, &s->rope_mscale,
                fuse_norm ? &s->d_q_norm[l] : NULL, fuse_norm ? &s->d_k_norm[l] : NULL, &s->eps
            };
            if (fuse_norm && !projected) {
                CUfunction norm = g_train.fn_kv_norm_rope_f16;
                if (packed_qkv) {
                    norm = half_q ? g_train.fn_kv_norm_q16 : g_train.fn_kv_packed_norm_rope;
                    rp[2] = &s->d_gate;
                    if (table && half_q) {
                        norm = projected_h16 ? g_train.fn_kv_packed_angles_h16 : g_train.fn_kv_packed_angles;
                    }
                }
                CUresult rc_norm = p_cuLaunchKernel(norm,
                    (unsigned int)((seq_q + 3u) / 4u), (unsigned int)(s->heads + s->kv_heads),
                    1, 128, 1, 1, 0, st, packed_qkv ? rp + 2 : rp, NULL);
                if (rc_norm != 0) return (int32_t)rc_norm;
            } else if (!fuse_norm) {
                kv_launch_1d_s(g_train.fn_kv_rope_append_freq_f16, rope_n, rp, st);
            }
            void* sp[11] = {
                &s->d_q_rot, &kc, &vc, &s->d_attn_out,
                &s->heads, &s->kv_heads, &seq_q, &s->head_dim,
                &pos_offset, &s->max_seq, &scale
            };
            CUfunction attention = g_train.fn_kv_gqa_sdpa_f16;
            if (tiled) attention = half_q ? g_train.fn_kv_flash_q16 : g_train.fn_kv_flash_attn2_f16;
            uint64_t blocks = s->heads * (tiled ? (seq_q + 63u) / 64u : seq_q);
            // Round the attention result at the store. A failed matmul can
            // retry through the original FP32 output and cast path.
            if (tiled && s->weights[b + 4u].kind == 1 && s->stream && s->d_ws &&
                !(s->single_prompt && seq_q <= 128u && s->dim <= 768u) &&
                g_train.fn_kv_flash_attn2_halfout) {
                TrGemmCacheEntry* out = tr_get_gemm_entry(0, 1, rows, s->dim, qd,
                                                          CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
                // The FP16 kernel visits the last tile across all heads first.
                uint64_t tail_blocks = s->heads * ((rows + 63u) / 64u);
                uint64_t values = s->d_attn_out + skip * qd * sizeof(uint16_t);
                CUfunction store = half_q ? g_train.fn_kv_flash_q16_halfout : g_train.fn_kv_flash_attn2_halfout;
                // Turing can skip padded loads when every query tile is
                // complete and the prefix ends on a key tile boundary.
                if (half_q && g_train.fn_kv_flash_q16_full && s->head_dim == 128u &&
                    seq_q % 64u == 0u && pos_offset % 32u == 0u &&
                    pos_offset <= s->max_seq && seq_q <= s->max_seq - pos_offset)
                    store = g_train.fn_kv_flash_q16_full;
                if (out && p_cuLaunchKernel(store,
                        (unsigned int)tail_blocks, 1, 1, 128, 1, 1, 0, st, sp, NULL) == 0) {
                    applied_output = kv_matmul_fp16(out, s->weights[b + 4u].d_f16,
                        values, residual, 1.f, s->d_ws, s->ws_bytes, st);
                }
            }
            CUresult arc = applied_output ? 0 : p_cuLaunchKernel(attention, (unsigned int)blocks, 1, 1, 128, 1, 1, 0, st, sp, NULL);
            if (arc != 0) return (int32_t)arc;
        } else if (s->kv_dtype == 2 && s->d_inv_freq && g_train.fn_kv_rope_append_freq_i8 && g_train.fn_kv_gqa_sdpa_i8) {
            uint64_t ks = s->k_scale[l];
            uint64_t vs = s->v_scale[l];
            void* rp[16] = {
                &s->d_q_in, &s->d_k_in, &s->d_v_in,
                &s->d_q_rot, &kc, &vc, &ks, &vs,
                &seq_q, &s->heads, &s->kv_heads, &s->head_dim,
                &pos_offset, &s->max_seq, &s->d_inv_freq, &s->rope_mscale
            };
            p_cuLaunchKernel(g_train.fn_kv_rope_append_freq_i8, (unsigned int)(seq_q * s->heads), 1, 1, 32, 1, 1, 0, st, rp, NULL);
            void* sp[13] = {
                &s->d_q_rot, &kc, &vc, &ks, &vs, &s->d_attn_out,
                &s->heads, &s->kv_heads, &seq_q, &s->head_dim,
                &pos_offset, &s->max_seq, &scale
            };
            p_cuLaunchKernel(g_train.fn_kv_gqa_sdpa_i8, (unsigned int)(s->heads * seq_q), 1, 1, 128, 1, 1, 0, st, sp, NULL);
        } else if (s->kv_dtype == 3) {
            if (!s->d_inv_freq || !g_train.fn_kv_rope_append_freq_q4 || !g_train.fn_kv_gqa_sdpa_q4) return -99;
            uint64_t ks = s->k_scale[l];
            uint64_t vs = s->v_scale[l];
            void* rp[16] = {
                &s->d_q_in, &s->d_k_in, &s->d_v_in,
                &s->d_q_rot, &kc, &vc, &ks, &vs,
                &seq_q, &s->heads, &s->kv_heads, &s->head_dim,
                &pos_offset, &s->max_seq, &s->d_inv_freq, &s->rope_mscale
            };
            CUresult rrc = p_cuLaunchKernel(g_train.fn_kv_rope_append_freq_q4, (unsigned int)(seq_q * s->heads), 1, 1, 32, 1, 1, 0, st, rp, NULL);
            if (rrc != 0) return (int32_t)rrc;
            void* sp[13] = {
                &s->d_q_rot, &kc, &vc, &ks, &vs, &s->d_attn_out,
                &s->heads, &s->kv_heads, &seq_q, &s->head_dim,
                &pos_offset, &s->max_seq, &scale
            };
            CUresult arc = p_cuLaunchKernel(g_train.fn_kv_gqa_sdpa_q4, (unsigned int)(s->heads * seq_q), 1, 1, 128, 1, 1, 0, st, sp, NULL);
            if (arc != 0) return (int32_t)arc;
        } else {
            if (s->d_inv_freq && g_train.fn_kv_rope_append_freq) {
                void* rp[14] = {
                    &s->d_q_in, &s->d_k_in, &s->d_v_in,
                    &s->d_q_rot, &kc, &vc,
                    &seq_q, &s->heads, &s->kv_heads, &s->head_dim,
                    &pos_offset, &s->max_seq, &s->d_inv_freq, &s->rope_mscale
                };
                kv_launch_1d_s(g_train.fn_kv_rope_append_freq, rope_n, rp, st);
            } else {
                void* rp[13] = {
                    &s->d_q_in, &s->d_k_in, &s->d_v_in,
                    &s->d_q_rot, &kc, &vc,
                    &seq_q, &s->heads, &s->kv_heads, &s->head_dim,
                    &pos_offset, &s->max_seq, &s->theta
                };
                kv_launch_1d_s(g_train.fn_kv_rope_append, rope_n, rp, st);
            }

            if (g_train.fn_kv_flash_attn2 && seq_q >= 16u &&
                (s->head_dim == 32u || s->head_dim == 64u || s->head_dim == 128u || s->head_dim == 256u)) {
                uint64_t q_tiles = (seq_q + 63u) / 64u;
                unsigned int fgrid = (unsigned int)(q_tiles * s->heads);
                void* sp[11] = {
                    &s->d_q_rot, &kc, &vc, &s->d_attn_out,
                    &s->heads, &s->kv_heads, &seq_q, &s->head_dim,
                    &pos_offset, &s->max_seq, &scale
                };
                p_cuLaunchKernel(g_train.fn_kv_flash_attn2, fgrid, 1, 1, 128, 1, 1, 0, st, sp, NULL);
            } else {
                void* sp[11] = {
                    &s->d_q_rot, &kc, &vc, &s->d_attn_out,
                    &s->heads, &s->kv_heads, &seq_q, &s->head_dim,
                    &pos_offset, &s->max_seq, &scale
                };
                p_cuLaunchKernel(g_train.fn_kv_gqa_sdpa, (unsigned int)(s->heads * seq_q), 1, 1, 128, 1, 1, 0, st, sp, NULL);
            }
        }

        if (!applied_output) {
            rc = kv_linear_dispatch_s(s, &s->weights[b + 4u], attention_out, residual,
                                      rows, s->dim, qd, 1, 0);
        }
        if (rc != 0) return rc;

        if (kv_packed_ffn(s, residual, &s->weights[b + 6u], rows)) continue;
        void* n2p[7] = { &residual, &s->weights[b + 5u].d_f32, &s->d_h, &s->d_rstd, &rows, &s->dim, &s->eps };
        p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, st, n2p, NULL);
        if (rows < 4u) {
            rc = kv_swiglu_fused_dispatch(s, &s->weights[b + 6u], &s->weights[b + 7u], rows);
            if (rc != 0) return rc;
        } else {
            int32_t can_reuse = (s->weights[b + 6u].kind != 0 && s->weights[b + 7u].kind != 0 &&
                                 s->hidden >= 16u && s->dim >= 16u && ((s->dim & 7u) == 0u));
            int32_t did_cast = can_reuse && kv_share_cast(s, rows);
            rc = kv_linear_dispatch_s(s, &s->weights[b + 6u], s->d_h, s->d_gate, rows, s->hidden, s->dim, 0, did_cast);
            if (rc != 0) return rc;
            rc = kv_linear_dispatch_s(s, &s->weights[b + 7u], s->d_h, s->d_up, rows, s->hidden, s->dim, 0, did_cast);
            if (rc != 0) return rc;
            uint64_t sw_n = rows * s->hidden;
            void* swp[4] = { &s->d_gate, &s->d_up, &s->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) {
                kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            } else if (g_decode.fn_swiglu_vec4 && (sw_n >= 4u)) {
                uint64_t n4 = (sw_n >> 2) + ((sw_n & 3u) ? 1u : 0u);
                kv_launch_1d_s(g_decode.fn_swiglu_vec4, n4, swp, st);
            } else {
                kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            }
        }
        rc = kv_linear_dispatch_s(s, &s->weights[b + 8u], s->d_gate, residual, rows, s->dim, s->hidden, 1, 0);
        if (rc != 0) return rc;
    }

    return 0;
}

static int32_t kv_enqueue_prefill_tail(CudaKvSession* s, uint64_t seq_q, int greedy) {
    CUstream st = kv_stream(s);
    uint64_t one = 1u;
    uint64_t last_x = s->d_x + (seq_q - 1u) * s->dim * sizeof(float);
    void* nfp[7] = { &last_x, &s->weights[s->n_weights - 2u].d_f32, &s->d_h, &s->d_rstd, &one, &s->dim, &s->eps };
    p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, 1, 1, 1, 256, 1, 1, 0, st, nfp, NULL);
    const CudaKvWeight* w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
        ? &s->weights[0]
        : &s->weights[s->n_weights - 1u];
    int32_t rc = kv_linear_dispatch_s(s, w_lm, s->d_h, s->d_logits, 1u, s->vocab, s->dim, 0, 0);
    if (rc != 0) return rc;
    if (s->final_logit_softcap > 0.0f && g_train.fn_softcap_f32) {
        uint64_t vn = s->vocab;
        float cap = s->final_logit_softcap;
        void* scp[3] = { &s->d_logits, &vn, &cap };
        kv_launch_1d_s(g_train.fn_softcap_f32, vn, scp, st);
    }
    if (greedy) kv_launch_argmax_s(s);
    return 0;
}

static void kv_ensure_prompt_pin(CudaKvSession* s, uint64_t seq_q) {
    if (!p_cuMemHostAlloc || !p_cuMemFreeHost) return;
    if (!s->h_argmax_pin) {
        void* p = NULL;
        if (p_cuMemHostAlloc(&p, sizeof(uint32_t), CU_MEMHOSTALLOC_PORTABLE) == 0) {
            s->h_argmax_pin = (uint32_t*)p;
        }
    }
    if (seq_q <= 16384u && (!s->h_tokens_pin || s->h_tokens_pin_cap < seq_q)) {
        uint64_t new_cap = (s->max_seq >= seq_q && s->max_seq <= 16384u) ? s->max_seq : seq_q;
        void* p = NULL;
        if (p_cuMemHostAlloc(&p, (size_t)(new_cap * sizeof(uint32_t)), CU_MEMHOSTALLOC_PORTABLE) == 0) {
            if (s->h_tokens_pin) p_cuMemFreeHost(s->h_tokens_pin);
            s->h_tokens_pin = (uint32_t*)p;
            s->h_tokens_pin_cap = new_cap;
        }
    }
}

/* mode: 0 = hidden only, 1 = hidden + LM-head logits, 2 = hidden + LM-head + argmax. */
static CUgraphExec kv_prompt_graph(CudaKvSession* s, uint64_t rows, int mode) {
    if (s->pos || s->single_prompt || rows < 16u || s->mode != 1 || s->kv_dtype != 1 ||
        !s->stream || !s->d_ws || !s->d_up || !s->d_q_rot ||
        (s->q_dim && s->dim > 2u * s->q_dim) || !p_cuStreamBeginCapture_v2 ||
        !p_cuStreamEndCapture || !p_cuGraphInstantiateWithFlags || !p_cuGraphDestroy ||
        !p_cuGraphExecDestroy || !p_cuGraphLaunch) return NULL;
    // Only capture a shape seen twice in a short window. An isolated
    // request cannot evict a hot graph or pay for a one-use capture.
    uint64_t tick = ++s->prompt_clock;
    unsigned i = 0;
    unsigned seen = CUDA_KV_PROMPT_SLOTS;
    for (unsigned j = 0; j < CUDA_KV_PROMPT_SLOTS; ++j) {
        if (s->prompt_key[j].rows == rows && s->prompt_key[j].mode == mode) {
            s->prompt_used[j] = tick;
            return s->prompt_graph[j];
        }
        if (s->prompt_recent[j].rows == rows && s->prompt_recent[j].mode == mode) seen = j;
        if (s->prompt_used[j] < s->prompt_used[i]) i = j;
    }
    CudaKvPromptKey key = {rows, mode};
    if (s->prompt_capture_failed) return NULL;
    if (seen == CUDA_KV_PROMPT_SLOTS) {
        s->prompt_recent[s->prompt_next++ % CUDA_KV_PROMPT_SLOTS] = key;
        return NULL;
    }
    s->prompt_recent[seen].rows = 0;
    if (s->prompt_graph[i] && tick - s->prompt_used[i] <= CUDA_KV_PROMPT_SLOTS) return NULL;
    // Quantized projections can reallocate their dequantization buffers.
    for (uint64_t j = 1; j < s->n_weights - 2; ++j) {
        if (kv_is_proj_weight(s, j) && s->weights[j].kind != 1) return NULL;
    }
    if (mode >= 1) {
        const CudaKvWeight* w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
            ? &s->weights[0]
            : &s->weights[s->n_weights - 1u];
        if (w_lm->kind != 1) return NULL;
    }
    CUgraph graph = NULL;
    CUgraphExec exec = NULL;
    if (p_cuStreamBeginCapture_v2(s->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == 0) {
        int32_t status = kv_enqueue_prompt(s, rows, mode != 0);
        if (!status && mode >= 1) status = kv_enqueue_prefill_tail(s, rows, mode == 2);
        CUresult end = p_cuStreamEndCapture(s->stream, &graph);
        if (!status && !end && graph && p_cuGraphInstantiateWithFlags(&exec, graph, 0) != 0) exec = NULL;
        if (graph) p_cuGraphDestroy(graph);
    }
    if (!exec) {
        s->prompt_capture_failed = 1;
        return NULL;
    }
    if (s->prompt_graph[i]) p_cuGraphExecDestroy(s->prompt_graph[i]);
    s->prompt_graph[i] = exec;
    s->prompt_key[i] = key;
    s->prompt_used[i] = tick;
    return exec;
}

static int32_t kv_prefill_rows(CudaKvSession* s, const uint32_t* tokens, uint64_t seq_q, int mode, int* out_did_tail) {
    if (out_did_tail) *out_did_tail = 0;
    if (!s || !s->finalized || !tokens || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
    CUstream st = kv_stream(s);
    s->q8_last_x = 0u;
    kv_ensure_prompt_pin(s, seq_q);
    const uint32_t* src_toks = tokens;
    if (s->h_tokens_pin && seq_q <= s->h_tokens_pin_cap) {
        memcpy(s->h_tokens_pin, tokens, (size_t)(seq_q * sizeof(uint32_t)));
        src_toks = s->h_tokens_pin;
    }
    // The caller's token buffer changes on every invocation. Never capture it.
    CUresult hrc = p_cuMemcpyHtoDAsync_v2((CUdeviceptr)s->d_tokens, src_toks, (size_t)(seq_q * sizeof(uint32_t)), st);
    if (hrc != 0) return (int32_t)hrc;
    CUgraphExec graph = kv_prompt_graph(s, seq_q, mode);
    int32_t status = 0;
    if (graph) {
        status = (int32_t)p_cuGraphLaunch(graph, st);
        if (status == 0 && mode >= 1 && out_did_tail) *out_did_tail = 1;
    } else {
        status = kv_enqueue_prompt(s, seq_q, mode != 0);
    }
    if (status != 0) return status;
    s->pos += seq_q;
    s->d_pos_dirty = 1;
    return 0;
}

static int32_t kv_run_prefill_hidden(CudaKvSession* s, const uint32_t* tokens, uint64_t seq_q) {
    if (!s || s->paged_only) return -1;
    return kv_prefill_rows(s, tokens, seq_q, 0, NULL);
}

static int32_t kv_run_prefill_mode(CudaKvSession* s, const uint32_t* tokens, uint64_t seq_q, int greedy) {
    int did_tail = 0;
    int32_t rc = kv_prefill_rows(s, tokens, seq_q, greedy ? 2 : 1, &did_tail);
    if (rc != 0) return rc;
    if (did_tail) return 0;
    return kv_enqueue_prefill_tail(s, seq_q, greedy);
}

static int32_t kv_run_prefill(CudaKvSession* s, const uint32_t* tokens, uint64_t seq_q) {
    return kv_run_prefill_mode(s, tokens, seq_q, 0);
}

MARROW_API int32_t marrow_cuda_kv_verify_greedy(
    uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_tokens
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !tokens || !out_tokens || seq_q == 0u || seq_q > s->max_seq) return -1;
    CUstream st = kv_stream(s);
    int32_t rc = kv_run_prefill_hidden(s, tokens, seq_q);
    if (rc != 0) return rc;
    const CudaKvWeight* w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
        ? &s->weights[0]
        : &s->weights[s->n_weights - 1u];
    uint64_t one = 1u;
    for (uint64_t r = 0u; r < seq_q; ++r) {
        uint64_t rx = s->d_x + r * s->dim * sizeof(float);
        void* nfp[7] = { &rx, &s->weights[s->n_weights - 2u].d_f32, &s->d_h, &s->d_rstd, &one, &s->dim, &s->eps };
        p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, 1, 1, 1, 256, 1, 1, 0, st, nfp, NULL);
        rc = kv_linear_dispatch_s(s, w_lm, s->d_h, s->d_logits, 1u, s->vocab, s->dim, 0, 0);
        if (rc != 0) return rc;
        if (s->final_logit_softcap > 0.0f && g_train.fn_softcap_f32) {
            uint64_t vn = s->vocab;
            float cap = s->final_logit_softcap;
            void* scp[3] = { &s->d_logits, &vn, &cap };
            kv_launch_1d_s(g_train.fn_softcap_f32, vn, scp, st);
        }
        kv_launch_argmax_s(s);
        if (g_train.fn_kv_step_chain) {
            void* cp[4] = { &s->d_argmax, &s->d_tokens, &s->d_out_tokens, &r };
            /* Note: writes d_out_tokens[r] = d_argmax[0] on-device; last copy to d_tokens is harmless. */
            p_cuLaunchKernel(g_train.fn_kv_step_chain, 1, 1, 1, 1, 1, 1, 0, st, cp, NULL);
        } else {
            p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(s->d_out_tokens + r * sizeof(uint32_t)), (CUdeviceptr)s->d_argmax, sizeof(uint32_t), st);
        }
    }
    CUresult sr = p_cuStreamSynchronize(st);
    if (sr != 0) return (int32_t)sr;
    return (int32_t)p_cuMemcpyDtoH_v2(out_tokens, (CUdeviceptr)s->d_out_tokens, (size_t)(seq_q * sizeof(uint32_t)));
}

MARROW_API int32_t marrow_cuda_kv_forward_logits(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* logits_out) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->paged_only || !logits_out || !tokens || seq_q == 0u) return -1;
    CUstream st = kv_stream(s);
    marrow_nvtx_push(seq_q == 1u ? "marrow.decode_step" : "marrow.prefill");
    int32_t rc = (seq_q == 1u) ? kv_run_decode_1(s, tokens[0], 0) : kv_run_prefill(s, tokens, seq_q);
    if (rc != 0) { marrow_nvtx_pop(); return rc; }
    p_cuStreamSynchronize(st);
    CUresult cr = p_cuMemcpyDtoH_v2(logits_out, (CUdeviceptr)s->d_logits, (size_t)(s->vocab * sizeof(float)));
    marrow_nvtx_pop();
    return (int32_t)cr;
}

MARROW_API int32_t marrow_cuda_kv_forward_greedy(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_token) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->paged_only || !out_token || !tokens || seq_q == 0u) return -1;
    CUstream st = kv_stream(s);
    if (seq_q == 1u) {
        marrow_nvtx_push("marrow.decode_step");
        int32_t rc = kv_run_decode_1(s, tokens[0], 1);
        if (rc != 0) { marrow_nvtx_pop(); return rc; }
        p_cuStreamSynchronize(st);
        CUresult cr = p_cuMemcpyDtoH_v2(out_token, (CUdeviceptr)s->d_argmax, sizeof(uint32_t));
        marrow_nvtx_pop();
        return (int32_t)cr;
    }
    marrow_nvtx_push("marrow.prefill");
    int32_t rc = kv_run_prefill_mode(s, tokens, seq_q, 1);
    if (rc != 0) { marrow_nvtx_pop(); return rc; }
    if (s->h_argmax_pin && p_cuMemcpyDtoHAsync_v2) {
        CUresult dr = p_cuMemcpyDtoHAsync_v2(s->h_argmax_pin, (CUdeviceptr)s->d_argmax, sizeof(uint32_t), st);
        CUresult sr = p_cuStreamSynchronize(st);
        marrow_nvtx_pop();
        if (dr != 0) return (int32_t)dr;
        if (sr != 0) return (int32_t)sr;
        *out_token = *s->h_argmax_pin;
        return 0;
    }
    p_cuStreamSynchronize(st);
    CUresult cr = p_cuMemcpyDtoH_v2(out_token, (CUdeviceptr)s->d_argmax, sizeof(uint32_t));
    marrow_nvtx_pop();
    return (int32_t)cr;
}

MARROW_API int32_t marrow_cuda_kv_forward_sample(
    uint64_t handle,
    const uint32_t* tokens,
    uint64_t seq_q,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint64_t seed,
    uint64_t offset,
    uint32_t* out_token
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->paged_only || !out_token || !tokens || seq_q == 0u || !g_train.fn_sample_top_kp) return -1;
    CUstream st = kv_stream(s);
    int32_t rc = (seq_q == 1u) ? kv_run_decode_1(s, tokens[0], 0) : kv_run_prefill(s, tokens, seq_q);
    if (rc != 0) return rc;
    void* sp[8] = { &s->d_logits, &s->d_argmax, &s->vocab, &temperature, &top_k, &top_p, &seed, &offset };
    p_cuLaunchKernel(g_train.fn_sample_top_kp, 1, 1, 1, 256, 1, 1, 0, st, sp, NULL);
    p_cuStreamSynchronize(st);
    return (int32_t)p_cuMemcpyDtoH_v2(out_token, (CUdeviceptr)s->d_argmax, sizeof(uint32_t));
}

MARROW_API int32_t marrow_cuda_kv_decode_greedy_steps(
    uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t* out_tokens
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || s->paged_only || !s->finalized || !out_tokens || s->pos + n_steps > s->max_seq) return -1;
    if (n_steps == 0u) return 0;
    CUstream st = kv_stream(s);
    if (s->d_pos_dirty) {
        CUresult pr = p_cuMemcpyHtoDAsync_v2((CUdeviceptr)s->d_pos, &s->pos, sizeof(uint64_t), st);
        if (pr != 0) return (int32_t)pr;
        s->d_pos_dirty = 0;
    }
    CUresult tr = p_cuMemcpyHtoDAsync_v2((CUdeviceptr)s->d_tokens, &first_token, sizeof(uint32_t), st);
    if (tr != 0) return (int32_t)tr;
    marrow_nvtx_push("marrow.decode_step");
    for (uint64_t step = 0u; step < n_steps; ++step) {
        if (!s->graph_greedy_warmed) {
            int32_t erc = kv_enqueue_decode_step(s, 1);
            if (erc != 0) { marrow_nvtx_pop(); return erc; }
            s->graph_greedy_warmed = 1;
        } else {
            kv_ensure_decode_graph(s, 1);
            if (s->graph_greedy) {
                CUresult lrc = p_cuGraphLaunch(s->graph_greedy, st);
                if (lrc != 0) { marrow_nvtx_pop(); return (int32_t)lrc; }
            } else {
                int32_t erc = kv_enqueue_decode_step(s, 1);
                if (erc != 0) { marrow_nvtx_pop(); return erc; }
            }
        }
        void* cp[4] = { &s->d_argmax, &s->d_tokens, &s->d_out_tokens, &step };
        CUresult crc = p_cuLaunchKernel(g_train.fn_kv_step_chain, 1, 1, 1, 1, 1, 1, 0, st, cp, NULL);
        if (crc != 0) { marrow_nvtx_pop(); return (int32_t)crc; }
        s->pos += 1u;
    }
    CUresult sr = p_cuStreamSynchronize(st);
    if (sr != 0) { marrow_nvtx_pop(); return (int32_t)sr; }
    CUresult cr = p_cuMemcpyDtoH_v2(out_tokens, (CUdeviceptr)s->d_out_tokens, (size_t)(n_steps * sizeof(uint32_t)));
    marrow_nvtx_pop();
    return (int32_t)cr;
}

MARROW_API uint64_t marrow_cuda_kv_pos(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    return s ? s->pos : 0u;
}

MARROW_API uint64_t marrow_cuda_kv_weight_bytes(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    return s ? s->weight_bytes : 0u;
}

MARROW_API uint64_t marrow_cuda_kv_kv_bytes(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    return s ? s->kv_bytes : 0u;
}

#endif
