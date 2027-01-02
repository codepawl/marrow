/*
 * Native Apple Silicon Metal DFlash-2 speculative drafter + SamLookup suffix copy
 * for Muse Glimmer 1.5 30B.
 *
 * Equations match ggml-org/llama.cpp src/models/{dflash.cpp,dflash2.cpp} and
 * common/speculative.cpp verbatim:
 *   - Target taps after layers [1, 13, 25, 37, 49] -> fc + enc.output_norm -> K/V ctx ring
 *   - Draft block [anchor, mask * 15] at positions [ctx_pos .. ctx_pos + 15]
 *   - Dynamic grouped conv (kernel=2, group_size=16) wrapping attn & FFN pre/post
 *   - NeoX split-half RoPE (theta=500000) + non-causal GQA-4 over [ctx_swa, block_16]
 *   - Shared target token_embd (apply_norm=0) and shared target output.weight / head1b
 *   - Low-rank pairwise greedy selector walk (rank=256, top_k=16)
 *   - 100% lossless greedy verification against target glm_run_chunk
 */
#ifndef MARROW_METAL_GLIMMER_DFLASH_H
#define MARROW_METAL_GLIMMER_DFLASH_H

#include "metal_glimmer.h"

#define DF_GLOBAL_SLOTS 6
#define DF_LAYER_SLOTS 15
#define DF_MAX_LAYERS 16
#define DF_MAX_BLOCK 16
#define DF_MAX_TOPK 16

typedef struct {
    int active;
    GlmSession *target;
    uint64_t target_handle;

    /* Config */
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t ff_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t block_size;
    uint32_t conv_kernel;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t sliding_window;
    uint32_t mask_token_id;
    uint32_t n_target_layers;
    uint32_t target_layers[8];
    float rms_norm_eps;
    float rope_theta;
    float logit_scale;
    float final_logit_softcap;
    int32_t softcap_after_correction;

    /* Zero-copy mmap of dflash.marrow (1.79 GB, single span) */
    int fd;
    void *map_ptr;
    size_t map_len;
    void *span_bufs[GLM_MAX_SPANS];
    uint64_t span_file_off[GLM_MAX_SPANS];
    uint64_t span_len[GLM_MAX_SPANS];
    uint32_t n_spans;

    uint32_t n_weights;
    GlmWeightRef *weights;

    /* Persistent FP16 SWA ring buffer for injected context K/V */
    void *ctx_k[DF_MAX_LAYERS];
    void *ctx_v[DF_MAX_LAYERS];
    /* Ephemeral noise-block K/V scratch (never overwrites context KV) */
    void *blk_k[DF_MAX_LAYERS];
    void *blk_v[DF_MAX_LAYERS];
    uint64_t kv_bytes;
    uint32_t ctx_pos;

    /* Scratch buffers */
    void *buf_ids;
    void *buf_inp_g;
    void *buf_x;
    void *buf_h;
    void *buf_h2;
    void *buf_h16;
    void *buf_dyn;
    void *buf_hq;
    void *buf_hsc;
    void *buf_xblk_sum;
    void *buf_q;
    void *buf_k;
    void *buf_v;
    void *buf_attn;
    void *buf_y;
    void *buf_ff_g;
    void *buf_ff_u;
    void *buf_gate;       /* [block_size * selector_rank] f32 */
    void *buf_cand_idx;   /* [block_size * arg_groups * cand_per_tg] u32 */
    void *buf_cand_logit; /* [block_size * arg_groups * cand_per_tg] f32 */
    void *buf_logits;     /* lazy fallback [block_size * vocab_size] f32 if !head1b */

    /* Stats for last generate call */
    uint64_t last_steps;
    uint64_t last_accepted;
    uint64_t last_drafted;
    uint64_t last_lookup_accepted;
    double last_draft_ms;
    double last_verify_ms;
    double last_inject_ms;
} DfSession;

static DfSession g_df_sessions[GLM_MAX_SESSIONS];

static inline float df_f16_to_f32(uint16_t h) {
    _Float16 fh;
    memcpy(&fh, &h, sizeof(fh));
    return (float)fh;
}

static inline DfSession *df_get(uint64_t h) {
    if (h == 0u || h > (uint64_t)GLM_MAX_SESSIONS) return NULL;
    return g_df_sessions[h - 1u].active ? &g_df_sessions[h - 1u] : NULL;
}

static inline void df_rel(void **pp) { glm_rel(pp); }

static void df_close_impl(DfSession *d) {
    if (!d || !d->active) return;
    @autoreleasepool {
        if (d->target) d->target->capture_taps = 0;
        for (uint32_t l = 0; l < DF_MAX_LAYERS; ++l) {
            df_rel(&d->ctx_k[l]); df_rel(&d->ctx_v[l]);
            df_rel(&d->blk_k[l]); df_rel(&d->blk_v[l]);
        }
        df_rel(&d->buf_ids); df_rel(&d->buf_inp_g); df_rel(&d->buf_x);
        df_rel(&d->buf_h); df_rel(&d->buf_h2); df_rel(&d->buf_h16); df_rel(&d->buf_dyn);
        df_rel(&d->buf_hq); df_rel(&d->buf_hsc); df_rel(&d->buf_xblk_sum);
        df_rel(&d->buf_q); df_rel(&d->buf_k); df_rel(&d->buf_v);
        df_rel(&d->buf_attn); df_rel(&d->buf_y);
        df_rel(&d->buf_ff_g); df_rel(&d->buf_ff_u);
        df_rel(&d->buf_gate); df_rel(&d->buf_cand_idx); df_rel(&d->buf_cand_logit);
        df_rel(&d->buf_logits);
        for (uint32_t i = 0; i < d->n_spans; ++i) df_rel(&d->span_bufs[i]);
        if (d->map_ptr && d->map_ptr != MAP_FAILED) munmap(d->map_ptr, d->map_len);
        if (d->fd >= 0) close(d->fd);
        free(d->weights);
        memset(d, 0, sizeof(*d));
        d->fd = -1;
    }
}

void marrow_run_glimmer_dflash_close(uint64_t handle) {
    df_close_impl(df_get(handle));
}

int32_t marrow_run_glimmer_dflash_truncate(uint64_t handle, uint64_t new_pos) {
    DfSession *d = df_get(handle);
    if (!d) return -1;
    if (new_pos < (uint64_t)d->ctx_pos) d->ctx_pos = (uint32_t)new_pos;
    return 0;
}

int32_t marrow_run_glimmer_dflash_create(
    uint64_t target_handle,
    const uint8_t *path_ptr, uint64_t path_len,
    uint64_t file_size,
    const uint32_t *u_cfg, uint64_t u_cfg_len,   /* 14 u32s */
    const float *f_cfg, uint64_t f_cfg_len,      /* 4 f32s */
    const uint32_t *tap_layers, uint64_t n_taps,
    uint64_t *out_handle
) {
    GlmSession *t = glm_get(target_handle);
    if (!t || !out_handle || !path_ptr || path_len == 0 || path_len >= 2048 || u_cfg_len < 14 || f_cfg_len < 4 || n_taps == 0 || n_taps > 8) {
        return -1;
    }
    int slot = -1;
    for (int i = 0; i < GLM_MAX_SESSIONS; ++i) {
        if (!g_df_sessions[i].active) { slot = i; break; }
    }
    if (slot < 0) return -2;

    char path[2048];
    memcpy(path, path_ptr, (size_t)path_len);
    path[path_len] = '\0';
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -3;
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < file_size) { close(fd); return -4; }
    size_t mlen = (size_t)st.st_size;
    void *ptr = mmap(NULL, mlen, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) { close(fd); return -5; }
    (void)madvise(ptr, mlen, MADV_NORMAL);

    DfSession *d = &g_df_sessions[slot];
    memset(d, 0, sizeof(*d));
    d->active = 1;
    d->target = t;
    d->target_handle = target_handle;
    d->fd = fd;
    d->map_ptr = ptr;
    d->map_len = mlen;

    d->n_layers       = u_cfg[0];
    d->hidden_size    = u_cfg[1];
    d->ff_dim         = u_cfg[2];
    d->n_heads        = u_cfg[3];
    d->n_kv_heads     = u_cfg[4];
    d->head_dim       = u_cfg[5];
    d->rope_dim       = u_cfg[6];
    d->block_size     = u_cfg[7];
    d->conv_kernel    = u_cfg[8];
    d->conv_group_size = u_cfg[9];
    d->selector_rank  = u_cfg[10];
    d->selector_top_k = u_cfg[11];
    d->sliding_window = u_cfg[12];
    d->mask_token_id  = u_cfg[13];
    d->rms_norm_eps   = f_cfg[0];
    d->rope_theta     = f_cfg[1];
    d->logit_scale    = (f_cfg[2] > 0.0f) ? f_cfg[2] : 1.0f;
    d->final_logit_softcap = (f_cfg[3] > 0.0f) ? f_cfg[3] : 0.0f;
    d->softcap_after_correction = (u_cfg_len >= 15) ? (int32_t)u_cfg[14] : 0;

    if (d->n_layers == 0 || d->n_layers > DF_MAX_LAYERS
        || d->hidden_size == 0 || d->hidden_size != t->hidden_size
        || d->ff_dim == 0 || d->n_heads == 0 || d->n_kv_heads == 0
        || (d->n_heads % d->n_kv_heads) != 0
        || d->head_dim == 0 || (d->head_dim % 32u) != 0 || d->head_dim > 128u
        || d->rope_dim == 0 || d->rope_dim > d->head_dim || (d->rope_dim % 2u) != 0
        || d->block_size < 2 || d->block_size > DF_MAX_BLOCK
        || d->conv_kernel == 0 || d->conv_group_size == 0 || (d->hidden_size % d->conv_group_size) != 0
        || d->selector_rank == 0 || d->selector_rank > 512u
        || d->selector_top_k == 0 || d->selector_top_k > DF_MAX_TOPK
        || d->mask_token_id >= t->vocab_size) {
        glm_set_err(t, "invalid or mismatched DFlash-2 drafter config");
        df_close_impl(d);
        return -6;
    }
    if (d->sliding_window == 0) d->sliding_window = t->sliding_window > 0 ? t->sliding_window : 2048u;
    d->n_target_layers = (uint32_t)n_taps;
    for (uint32_t i = 0; i < (uint32_t)n_taps; ++i) {
        if (tap_layers[i] > t->n_layers) {
            glm_set_err(t, "DFlash-2 target_layers index exceeds target layer count");
            df_close_impl(d);
            return -6;
        }
        d->target_layers[i] = tap_layers[i];
    }

    d->n_weights = DF_GLOBAL_SLOTS + d->n_layers * DF_LAYER_SLOTS;
    d->weights = (GlmWeightRef *)calloc(d->n_weights, sizeof(GlmWeightRef));
    if (!d->weights) { df_close_impl(d); return -7; }
    for (uint32_t i = 0; i < d->n_weights; ++i) d->weights[i].span_idx = -1;

    *out_handle = (uint64_t)(slot + 1);
    return 0;
}

static int df_is_supported_weight_type(uint64_t slot_idx, uint32_t ggml_type) {
    if (slot_idx == 4u || slot_idx == 5u) return ggml_type == 1u;
    if (slot_idx == 1u || slot_idx == 2u) return ggml_type == 0u;
    if (slot_idx >= DF_GLOBAL_SLOTS) {
        uint64_t local = (slot_idx - DF_GLOBAL_SLOTS) % DF_LAYER_SLOTS;
        if (local <= 3u) return ggml_type == 0u;
        if (local == 11u || local == 13u) return ggml_type == 0u || ggml_type == 1u;
    }
    return ggml_type == 0u || ggml_type == 1u || ggml_type == 8u
        || ggml_type == 12u || ggml_type == 14u || ggml_type == 100u;
}

int32_t marrow_run_glimmer_dflash_bind_weight(
    uint64_t handle, uint64_t slot_idx, uint32_t ggml_type,
    uint64_t abs_offset, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    DfSession *d = df_get(handle);
    if (!d || slot_idx >= d->n_weights || byte_len == 0u || abs_offset + byte_len > (uint64_t)d->map_len) return -1;
    if (!df_is_supported_weight_type(slot_idx, ggml_type)) {
        if (d->target) glm_set_err(d->target, "unsupported ggml_type for DFlash-2 slot");
        return -3;
    }
    uint64_t rb = glm_ggml_row_bytes(ggml_type, cols);
    if (rb == 0u || rows == 0u || (rows * rb) > byte_len) {
        if (d->target) glm_set_err(d->target, "DFlash-2 weight byte_len smaller than required row stride");
        return -4;
    }
    GlmWeightRef *w = &d->weights[slot_idx];
    w->ggml_type = ggml_type;
    w->abs_off = abs_offset;
    w->byte_len = byte_len;
    w->rows = rows;
    w->cols = cols;
    return 0;
}

int32_t marrow_run_glimmer_dflash_finalize(uint64_t handle) {
    DfSession *d = df_get(handle);
    if (!d || !d->target) return -1;
    GlmSession *t = d->target;
    @autoreleasepool {
        /* Build 2 zero-copy spans excluding selector_predecessor (slot 4) and selector_successor (slot 5) (-207 MB).
         * span_bufs[0]: slot 3 (selector_hidden.weight, 3.41 MB)
         * span_bufs[1]: all remaining GPU weights (fc.weight .. output_norm.weight, 1.58 GB)
         */
        for (uint32_t i = 0; i < d->n_weights; ++i) {
            if (d->weights[i].byte_len == 0u) return -2;
        }
        /* Validate selector embedding dimensions and target LM-head compatibility upfront (before prefill). */
        uint64_t need_sel_bytes = (uint64_t)t->vocab_size * (uint64_t)d->selector_rank * sizeof(uint16_t);
        if (d->weights[4].byte_len < need_sel_bytes || d->weights[5].byte_len < need_sel_bytes) {
            glm_set_err(t, "DFlash-2 selector embedding table smaller than target vocab * selector_rank");
            return -5;
        }
        const GlmWeightRef *w_lm_t = t->cpu_head_refine ? &t->weights[2] : ((t->weights[2].span_idx >= 0) ? &t->weights[2] : &t->weights[0]);
        const GlmWeightRef *w_h1b_t = &t->weights[3];
        int h1b_ok = (!t->exact_lm_head && w_h1b_t->span_idx >= 0 && w_lm_t->ggml_type == 100u && g_glm_pso_h1b_s1_b
                      && (t->cpu_head_refine || (w_lm_t->span_idx >= 0 && g_glm_pso_h1b_ref_b)));
        int exact_ok = (t->exact_lm_head && w_lm_t->span_idx >= 0 && w_lm_t->ggml_type == 100u && g_glm_pso_g256_nax16
                        && (d->hidden_size % 64u) == 0u);
        if (!h1b_ok && !exact_ok) {
            glm_set_err(t, "DFlash-2 requires a packed G256 target with output.head1b (or --exact-lm-head on Metal 4 NAX)");
            return -6;
        }
        glm_madvise_random_range(d->map_ptr, d->map_len, d->weights[4].abs_off, d->weights[4].byte_len);
        glm_madvise_random_range(d->map_ptr, d->map_len, d->weights[5].abs_off, d->weights[5].byte_len);
        d->weights[4].span_idx = -1;
        d->weights[5].span_idx = -1;

        uint64_t s3_lo = d->weights[3].abs_off & ~(GLM_PAGE_ALIGN - 1ULL);
        uint64_t s3_hi = (d->weights[3].abs_off + d->weights[3].byte_len + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
        /* Guard against 32B-aligned GGUF overlap with slot 4/5 (MRW1 v3 is 16KB aligned so disjoint). */
        uint64_t s3_len = s3_hi - s3_lo;
        id<MTLBuffer> mb0 = [g_device newBufferWithBytesNoCopy:((uint8_t *)d->map_ptr + s3_lo)
                                                        length:(size_t)s3_len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (!mb0) return -3;
        d->span_bufs[0] = (void *)CFBridgingRetain(mb0);
        d->span_file_off[0] = s3_lo;
        d->span_len[0] = s3_len;
        d->weights[3].span_idx = 0;
        d->weights[3].rel_off = d->weights[3].abs_off - s3_lo;

        uint64_t lo = (uint64_t)d->map_len, hi = 0u;
        for (uint32_t i = 0; i < d->n_weights; ++i) {
            if (i == 3u || i == 4u || i == 5u) continue;
            if (d->weights[i].abs_off < lo) lo = d->weights[i].abs_off;
            uint64_t end = d->weights[i].abs_off + d->weights[i].byte_len;
            if (end > hi) hi = end;
        }
        uint64_t cur = lo & ~(GLM_PAGE_ALIGN - 1ULL);
        uint64_t raw_len = hi - cur;
        uint64_t nocopy_len = (raw_len + GLM_PAGE_ALIGN - 1ULL) & ~(GLM_PAGE_ALIGN - 1ULL);
        id<MTLBuffer> mb1 = [g_device newBufferWithBytesNoCopy:((uint8_t *)d->map_ptr + cur)
                                                        length:(size_t)nocopy_len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (!mb1) return -3;
        d->span_bufs[1] = (void *)CFBridgingRetain(mb1);
        d->span_file_off[1] = cur;
        d->span_len[1] = raw_len;
        d->n_spans = 2u;
        for (uint32_t i = 0; i < d->n_weights; ++i) {
            if (i == 3u || i == 4u || i == 5u) continue;
            d->weights[i].span_idx = 1;
            d->weights[i].rel_off = d->weights[i].abs_off - cur;
        }

        uint32_t dd = d->hidden_size;
        uint32_t ff = d->ff_dim;
        uint32_t qd = d->n_heads * d->head_dim;
        uint32_t kvd = d->n_kv_heads * d->head_dim;
        uint32_t bsz = d->block_size;
        uint32_t ch = t->prefill_chunk;
        if (ch < bsz) ch = bsz;
        uint32_t n_groups = dd / d->conv_group_size;
        uint32_t dyn_dim = 2u * d->conv_kernel * n_groups;
        uint32_t max_k = ff > (d->n_target_layers * dd) ? ff : (d->n_target_layers * dd);

        d->kv_bytes = 0u;
        for (uint32_t l = 0; l < d->n_layers; ++l) {
            size_t ctx_b = (size_t)d->sliding_window * (size_t)kvd * sizeof(uint16_t);
            size_t blk_b = (size_t)bsz * (size_t)kvd * sizeof(uint16_t);
            d->ctx_k[l] = glm_alloc_buf(ctx_b, &d->kv_bytes);
            d->ctx_v[l] = glm_alloc_buf(ctx_b, &d->kv_bytes);
            d->blk_k[l] = glm_alloc_buf(blk_b, &d->kv_bytes);
            d->blk_v[l] = glm_alloc_buf(blk_b, &d->kv_bytes);
            if (!d->ctx_k[l] || !d->ctx_v[l] || !d->blk_k[l] || !d->blk_v[l]) return -4;
        }

        d->buf_ids   = glm_alloc_buf((size_t)ch * sizeof(uint32_t), NULL);
        d->buf_inp_g = glm_alloc_buf((size_t)ch * dd * sizeof(float), NULL);
        d->buf_x     = glm_alloc_buf((size_t)bsz * dd * sizeof(float), NULL);
        d->buf_h     = glm_alloc_buf((size_t)ch * dd * sizeof(float), NULL);
        d->buf_h2    = glm_alloc_buf((size_t)bsz * dd * sizeof(float), NULL);
        d->buf_h16   = glm_alloc_buf((size_t)(ch + 64u) * max_k * sizeof(uint16_t), NULL);
        d->buf_dyn   = glm_alloc_buf((size_t)bsz * dyn_dim * sizeof(float), NULL);
        uint64_t df_hq_bytes = (uint64_t)ch * (uint64_t)max_k;
        uint64_t df_min_hq_f16 = 16ULL * (uint64_t)max_k * sizeof(uint16_t);
        if (df_hq_bytes < df_min_hq_f16) df_hq_bytes = df_min_hq_f16;
        d->buf_hq    = glm_alloc_buf((size_t)df_hq_bytes, NULL);
        d->buf_hsc   = glm_alloc_buf((size_t)ch * sizeof(float), NULL);
        d->buf_xblk_sum = glm_alloc_buf((size_t)ch * ((max_k + 255u) / 256u) * sizeof(float), NULL);
        d->buf_q     = glm_alloc_buf((size_t)bsz * qd * sizeof(float), NULL);
        d->buf_k     = glm_alloc_buf((size_t)ch * kvd * sizeof(float), NULL);
        d->buf_v     = glm_alloc_buf((size_t)ch * kvd * sizeof(float), NULL);
        d->buf_attn  = glm_alloc_buf((size_t)bsz * qd * sizeof(float), NULL);
        d->buf_y     = glm_alloc_buf((size_t)bsz * dd * sizeof(float), NULL);
        d->buf_ff_g  = glm_alloc_buf((size_t)bsz * ff * sizeof(float), NULL);
        d->buf_ff_u  = glm_alloc_buf((size_t)bsz * ff * sizeof(float), NULL);
        d->buf_gate  = glm_alloc_buf((size_t)bsz * d->selector_rank * sizeof(float), NULL);
        uint32_t n_cands = t->arg_groups * t->cand_per_tg;
        d->buf_cand_idx   = glm_alloc_buf((size_t)bsz * n_cands * sizeof(uint32_t), NULL);
        d->buf_cand_logit = glm_alloc_buf((size_t)bsz * n_cands * sizeof(float), NULL);

        /* Enable tap capture on target session. */
        if (!t->buf_taps) {
            t->buf_taps = glm_alloc_buf((size_t)t->prefill_chunk * d->n_target_layers * t->hidden_size * sizeof(float), NULL);
            if (!t->buf_taps) return -5;
        }
        t->n_taps = d->n_target_layers;
        for (uint32_t i = 0; i < d->n_target_layers; ++i) t->tap_layers[i] = d->target_layers[i];
        t->capture_taps = 1;
        d->ctx_pos = 0u;
    }
    return 0;
}

static void df_enc_linear(
    id<MTLComputeCommandEncoder> e, DfSession *d, const GlmWeightRef *w,
    id<MTLBuffer> x_f32, id<MTLBuffer> y, uint32_t m, uint32_t n, uint32_t k
) {
    struct {
        uint64_t w_off;
        uint32_t ggml_type, m, n, k, act_quant;
        float out_scale, softcap;
        uint32_t _pad;
    } p = { w->rel_off, w->ggml_type, m, n, k, 0u, 1.0f, 0.0f, 0u };
    id<MTLBuffer> wb = glm_b(d->span_bufs[w->span_idx]);
    if (w->ggml_type == 1u) {
        if (m >= 2u && m <= 16u && g_glm_pso_df_f16_nax16 && g_glm_pso_f32_to_f16
            && (n % 32u) == 0u && (k % 64u) == 0u && (w->rel_off & 7u) == 0u) {
            struct { uint32_t m, pad_m, cols, _pad; } cp = { m, 16u, k, 0u };
            [e setComputePipelineState:g_glm_pso_f32_to_f16];
            [e setBuffer:x_f32 offset:0 atIndex:0];
            [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
            [e setBytes:&cp length:sizeof(cp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(16u * (k >> 2)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [e setComputePipelineState:g_glm_pso_df_f16_nax16];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(n / 32u), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [e setComputePipelineState:g_glm_pso_df_f16];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:x_f32 offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)((m + 15u) / 16u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (glm_can_use_h16_g256(w, m, k) && d->buf_h16) {
        id<MTLBuffer> bh16 = glm_b(d->buf_h16);
        glm_enc_act_to_h16(e, x_f32, glm_b(d->buf_hq), glm_b(d->buf_hsc), bh16, m, k, 0u);
        if (m >= 49u && g_glm_pso_g256_nax64_h16) {
            [e setComputePipelineState:g_glm_pso_g256_nax64_h16];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:bh16 offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 63u) / 64u), (NSUInteger)((n + 63u) / 64u), 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (m >= 25u && g_glm_pso_g256_nax32_h16) {
            [e setComputePipelineState:g_glm_pso_g256_nax32_h16];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:bh16 offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 31u) / 32u), (NSUInteger)((n + 63u) / 64u), 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (m >= 5u && g_glm_pso_g256_reg16_h16) {
            [e setComputePipelineState:g_glm_pso_g256_reg16_h16];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:bh16 offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 15u) / 16u), (NSUInteger)((n + 63u) / 64u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e setComputePipelineState:g_glm_pso_g256_s4_h16];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:bh16 offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + 3u) / 4u), (NSUInteger)((n + 7u) / 8u), 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (w->ggml_type == 100u && m >= 32u && g_glm_pso_g256_nax32 && (k % 64u) == 0u) {
        [e setComputePipelineState:g_glm_pso_g256_nax32];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)((m + 31u) / 32u), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (w->ggml_type == 100u && m >= 2u && g_glm_pso_g256_nax16 && (k % 64u) == 0u) {
        [e setComputePipelineState:g_glm_pso_g256_nax16];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)((m + 15u) / 16u), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (w->ggml_type == 100u && m == 1u) {
        uint32_t nb = k >> 8;
        struct { uint32_t m, k, act_quant, _pad; } bp = { 1u, k, 0u, 0u };
        [e setComputePipelineState:g_glm_pso_blksum];
        [e setBuffer:x_f32 offset:0 atIndex:0];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_xblk_sum) offset:0 atIndex:2];
        [e setBytes:&bp length:sizeof(bp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nb + 7u) / 8u), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_glm_pso_g256_vec];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
        [e setBuffer:glm_b(d->buf_xblk_sum) offset:0 atIndex:4];
        [e setBuffer:y offset:0 atIndex:5];
        [e setBytes:&p length:sizeof(p) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 7u) / 8u), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (w->ggml_type == 100u) {
        /* Fallback via d->buf_xblk_sum + batch8 (uses float activations). */
        uint32_t nb = k >> 8;
        struct { uint32_t m, k, act_quant, _pad; } bp = { m, k, 0u, 0u };
        [e setComputePipelineState:g_glm_pso_blksum];
        [e setBuffer:x_f32 offset:0 atIndex:0];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_xblk_sum) offset:0 atIndex:2];
        [e setBytes:&bp length:sizeof(bp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nb + 7u) / 8u), (NSUInteger)m, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_glm_pso_g256_b8];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
        [e setBuffer:glm_b(d->buf_xblk_sum) offset:0 atIndex:4];
        [e setBuffer:y offset:0 atIndex:5];
        [e setBytes:&p length:sizeof(p) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)((m + 7u) / 8u), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [e setComputePipelineState:g_glm_pso_lin];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x_f32 offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)m, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

/* Encode injecting `n_tok` captured taps from target->buf_taps into DFlash context KV ring starting at `ctx_pos0`. */
static void df_encode_inject(id<MTLComputeCommandEncoder> e, DfSession *d, uint32_t n_tok, uint32_t ctx_pos0) {
    GlmSession *t = d->target;
    uint32_t dd = d->hidden_size;
    uint32_t kvd = d->n_kv_heads * d->head_dim;
    uint32_t enc_k = d->n_target_layers * dd;

    /* 1. fc @ taps -> buf_h, then enc.output_norm -> buf_inp_g */
    df_enc_linear(e, d, &d->weights[0], glm_b(t->buf_taps), glm_b(d->buf_h), n_tok, dd, enc_k);
    struct { uint64_t w_off; uint32_t rows, cols; float eps; uint32_t add_res, quant_act, _pad; } rp = {
        d->weights[1].rel_off, n_tok, dd, d->rms_norm_eps, 0u, 0u, 0u
    };
    [e setComputePipelineState:g_glm_pso_rms];
    [e setBuffer:glm_b(d->buf_h) offset:0 atIndex:0];
    [e setBuffer:glm_b(d->span_bufs[d->weights[1].span_idx]) offset:0 atIndex:1];
    [e setBuffer:glm_b(d->buf_inp_g) offset:0 atIndex:2];
    [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:3];
    [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:4];
    [e setBytes:&rp length:sizeof(rp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    /* 2. Per-layer K/V projection + attn_k_norm + NeoX RoPE -> ctx ring buffer */
    for (uint32_t l = 0; l < d->n_layers; ++l) {
        const GlmWeightRef *lw = &d->weights[DF_GLOBAL_SLOTS + l * DF_LAYER_SLOTS];
        df_enc_linear(e, d, &lw[5], glm_b(d->buf_inp_g), glm_b(d->buf_k), n_tok, kvd, dd);
        df_enc_linear(e, d, &lw[6], glm_b(d->buf_inp_g), glm_b(d->buf_v), n_tok, kvd, dd);
        struct {
            uint64_t qnorm_off, knorm_off;
            uint32_t seq_q, start_pos, n_heads, n_kv_heads, head_dim, rope_dim, sliding_window, mode;
            float eps, rope_theta;
        } qp = {
            lw[2].rel_off, lw[3].rel_off,
            n_tok, ctx_pos0, d->n_heads, d->n_kv_heads, d->head_dim, d->rope_dim,
            d->sliding_window, 0u, d->rms_norm_eps, d->rope_theta
        };
        [e setComputePipelineState:g_glm_pso_df_qk_neox];
        [e setBuffer:glm_b(d->buf_q) offset:0 atIndex:0];
        [e setBuffer:glm_b(d->buf_k) offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_v) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->span_bufs[lw[2].span_idx]) offset:0 atIndex:3];
        [e setBuffer:glm_b(d->span_bufs[lw[3].span_idx]) offset:0 atIndex:4];
        [e setBuffer:glm_b(d->ctx_k[l]) offset:0 atIndex:5];
        [e setBuffer:glm_b(d->ctx_v[l]) offset:0 atIndex:6];
        [e setBuffer:glm_b(d->blk_k[l]) offset:0 atIndex:7];
        [e setBuffer:glm_b(d->blk_v[l]) offset:0 atIndex:8];
        [e setBytes:&qp length:sizeof(qp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(d->n_kv_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

static int32_t df_inject_taps(DfSession *d, uint32_t n_tok) {
    if (n_tok == 0u) return 0;
    double t0 = glm_now_ms();
    GlmSession *t = d->target;
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)t->queue_obj;
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        df_encode_inject(e, d, n_tok, d->ctx_pos);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        d->ctx_pos += n_tok;
    }
    d->last_inject_ms += glm_now_ms() - t0;
    return 0;
}

/* Encode one DFlash-2 draft block pass (5 layers + final norm + selector gate + head1b coarse/refine).
 * Returns 0 on success (cpu_head_refine = 1 means caller runs CPU refine before selector walk). */
static int32_t df_encode_draft(id<MTLComputeCommandEncoder> e, DfSession *d, uint32_t ctx_pos_eff) {
    GlmSession *t = d->target;
    uint32_t bsz = d->block_size;
    uint32_t dd = d->hidden_size;
    uint32_t ff = d->ff_dim;
    uint32_t qd = d->n_heads * d->head_dim;
    uint32_t kvd = d->n_kv_heads * d->head_dim;
    uint32_t rank = d->selector_rank;
    uint32_t n_groups = dd / d->conv_group_size;
    uint32_t dyn_dim = 2u * d->conv_kernel * n_groups;
    uint32_t n_cands = t->arg_groups * t->cand_per_tg;
    const GlmWeightRef *w_emb = &t->weights[0];
    const GlmWeightRef *w_lm = t->cpu_head_refine ? &t->weights[2] : ((t->weights[2].span_idx >= 0) ? &t->weights[2] : &t->weights[0]);
    const GlmWeightRef *w_h1b = &t->weights[3];

    if (!t->cpu_embed) {
        /* Shared target token_embd (apply_norm = 0 per dflash.cpp). */
        struct { uint64_t w_off; uint32_t ggml_type, seq_q, dim, apply_norm; float eps; uint32_t n_rows; } ep = {
            w_emb->rel_off, w_emb->ggml_type, bsz, dd, 0u, d->rms_norm_eps, t->vocab_size
        };
        [e setComputePipelineState:g_glm_pso_embed];
        [e setBuffer:glm_b(t->span_bufs[w_emb->span_idx]) offset:0 atIndex:0];
        [e setBuffer:glm_b(d->buf_ids) offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_x) offset:0 atIndex:2];
        [e setBytes:&ep length:sizeof(ep) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(bsz, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    id<MTLBuffer> bx = glm_b(d->buf_x);
    id<MTLBuffer> bh = glm_b(d->buf_h);
    id<MTLBuffer> bh2 = glm_b(d->buf_h2);
    id<MTLBuffer> bdyn = glm_b(d->buf_dyn);
    id<MTLBuffer> by = glm_b(d->buf_y);

    /* 2. 5 DFlash-2 layers */
    for (uint32_t l = 0; l < d->n_layers; ++l) {
        const GlmWeightRef *lw = &d->weights[DF_GLOBAL_SLOTS + l * DF_LAYER_SLOTS];
        id<MTLBuffer> wb_l = glm_b(d->span_bufs[lw[0].span_idx]);

        /* attn_norm */
        struct { uint64_t w_off; uint32_t rows, cols; float eps; uint32_t add_res, quant_act, _pad; } rp = {
            lw[0].rel_off, bsz, dd, d->rms_norm_eps, 0u, 0u, 0u
        };
        [e setComputePipelineState:g_glm_pso_rms];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:wb_l offset:0 atIndex:1];
        [e setBuffer:bh offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:3];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:4];
        [e setBytes:&rp length:sizeof(rp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(bsz, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* attn_conv_proj + attn_conv_in (side=0) */
        df_enc_linear(e, d, &lw[12], bh, bdyn, bsz, dyn_dim, dd);
        struct { uint64_t base_off; uint32_t bsz, dd, ks, gs, side, _pad; } cp = {
            lw[11].rel_off, bsz, dd, d->conv_kernel, d->conv_group_size, 0u, 0u
        };
        [e setComputePipelineState:g_glm_pso_df_conv];
        [e setBuffer:bh offset:0 atIndex:0];
        [e setBuffer:bdyn offset:0 atIndex:1];
        [e setBuffer:glm_b(d->span_bufs[lw[11].span_idx]) offset:0 atIndex:2];
        [e setBuffer:bh2 offset:0 atIndex:3];
        [e setBytes:&cp length:sizeof(cp) atIndex:4];
        [e dispatchThreads:MTLSizeMake(dd, bsz, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* Q, K, V */
        df_enc_linear(e, d, &lw[4], bh2, glm_b(d->buf_q), bsz, qd, dd);
        df_enc_linear(e, d, &lw[5], bh2, glm_b(d->buf_k), bsz, kvd, dd);
        df_enc_linear(e, d, &lw[6], bh2, glm_b(d->buf_v), bsz, kvd, dd);

        /* QK norm + NeoX RoPE -> blk_k/blk_v scratch */
        struct {
            uint64_t qnorm_off, knorm_off;
            uint32_t seq_q, start_pos, n_heads, n_kv_heads, head_dim, rope_dim, sliding_window, mode;
            float eps, rope_theta;
        } qp = {
            lw[2].rel_off, lw[3].rel_off,
            bsz, ctx_pos_eff, d->n_heads, d->n_kv_heads, d->head_dim, d->rope_dim,
            d->sliding_window, 1u, d->rms_norm_eps, d->rope_theta
        };
        [e setComputePipelineState:g_glm_pso_df_qk_neox];
        [e setBuffer:glm_b(d->buf_q) offset:0 atIndex:0];
        [e setBuffer:glm_b(d->buf_k) offset:0 atIndex:1];
        [e setBuffer:glm_b(d->buf_v) offset:0 atIndex:2];
        [e setBuffer:glm_b(d->span_bufs[lw[2].span_idx]) offset:0 atIndex:3];
        [e setBuffer:glm_b(d->span_bufs[lw[3].span_idx]) offset:0 atIndex:4];
        [e setBuffer:glm_b(d->ctx_k[l]) offset:0 atIndex:5];
        [e setBuffer:glm_b(d->ctx_v[l]) offset:0 atIndex:6];
        [e setBuffer:glm_b(d->blk_k[l]) offset:0 atIndex:7];
        [e setBuffer:glm_b(d->blk_v[l]) offset:0 atIndex:8];
        [e setBytes:&qp length:sizeof(qp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(d->n_heads + d->n_kv_heads, bsz, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        /* Non-causal GQA-4 attention over [ctx_swa, blk_16] (shared-KV tiled fast path) */
        struct { uint32_t nh, nkv, hd, ctx_len, swa, bsz; float kq_scale; uint32_t _pad; } ap = {
            d->n_heads, d->n_kv_heads, d->head_dim, ctx_pos_eff, d->sliding_window, bsz, 1.0f / sqrtf((float)d->head_dim), 0u
        };
        if (g_glm_pso_df_attn_sh && d->head_dim == 128u && (d->n_heads / d->n_kv_heads) <= 16u) {
            [e setComputePipelineState:g_glm_pso_df_attn_sh];
            [e setBuffer:glm_b(d->buf_q) offset:0 atIndex:0];
            [e setBuffer:glm_b(d->ctx_k[l]) offset:0 atIndex:1];
            [e setBuffer:glm_b(d->ctx_v[l]) offset:0 atIndex:2];
            [e setBuffer:glm_b(d->blk_k[l]) offset:0 atIndex:3];
            [e setBuffer:glm_b(d->blk_v[l]) offset:0 atIndex:4];
            [e setBuffer:glm_b(d->buf_attn) offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(d->n_kv_heads, bsz, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e setComputePipelineState:g_glm_pso_df_attn];
            [e setBuffer:glm_b(d->buf_q) offset:0 atIndex:0];
            [e setBuffer:glm_b(d->ctx_k[l]) offset:0 atIndex:1];
            [e setBuffer:glm_b(d->ctx_v[l]) offset:0 atIndex:2];
            [e setBuffer:glm_b(d->blk_k[l]) offset:0 atIndex:3];
            [e setBuffer:glm_b(d->blk_v[l]) offset:0 atIndex:4];
            [e setBuffer:glm_b(d->buf_attn) offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(d->n_heads, bsz, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        /* o_proj + attn_conv_out (side=1) + residual add into x */
        df_enc_linear(e, d, &lw[7], glm_b(d->buf_attn), by, bsz, dd, qd);
        cp.side = 1u;
        [e setComputePipelineState:g_glm_pso_df_conv];
        [e setBuffer:by offset:0 atIndex:0];
        [e setBuffer:bdyn offset:0 atIndex:1];
        [e setBuffer:glm_b(d->span_bufs[lw[11].span_idx]) offset:0 atIndex:2];
        [e setBuffer:bh2 offset:0 atIndex:3];
        [e setBytes:&cp length:sizeof(cp) atIndex:4];
        [e dispatchThreads:MTLSizeMake(dd, bsz, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t count; } adp = { bsz * dd };
        [e setComputePipelineState:g_glm_pso_add_inplace];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bh2 offset:0 atIndex:1];
        [e setBytes:&adp length:sizeof(adp) atIndex:2];
        [e dispatchThreads:MTLSizeMake(bsz * dd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* ffn_norm + ffn_conv_proj + ffn_conv_in (side=0) */
        rp.w_off = lw[1].rel_off;
        [e setComputePipelineState:g_glm_pso_rms];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:glm_b(d->span_bufs[lw[1].span_idx]) offset:0 atIndex:1];
        [e setBuffer:bh offset:0 atIndex:2];
        [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:3];
        [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:4];
        [e setBytes:&rp length:sizeof(rp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(bsz, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        df_enc_linear(e, d, &lw[14], bh, bdyn, bsz, dyn_dim, dd);
        cp.base_off = lw[13].rel_off;
        cp.side = 0u;
        [e setComputePipelineState:g_glm_pso_df_conv];
        [e setBuffer:bh offset:0 atIndex:0];
        [e setBuffer:bdyn offset:0 atIndex:1];
        [e setBuffer:glm_b(d->span_bufs[lw[13].span_idx]) offset:0 atIndex:2];
        [e setBuffer:bh2 offset:0 atIndex:3];
        [e setBytes:&cp length:sizeof(cp) atIndex:4];
        [e dispatchThreads:MTLSizeMake(dd, bsz, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* SwiGLU FFN */
        df_enc_linear(e, d, &lw[8], bh2, glm_b(d->buf_ff_g), bsz, ff, dd);
        df_enc_linear(e, d, &lw[9], bh2, glm_b(d->buf_ff_u), bsz, ff, dd);
        struct { uint32_t count; } swp = { bsz * ff };
        [e setComputePipelineState:g_glm_pso_swiglu];
        [e setBuffer:glm_b(d->buf_ff_g) offset:0 atIndex:0];
        [e setBuffer:glm_b(d->buf_ff_u) offset:0 atIndex:1];
        [e setBytes:&swp length:sizeof(swp) atIndex:2];
        [e dispatchThreads:MTLSizeMake(bsz * ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        df_enc_linear(e, d, &lw[10], glm_b(d->buf_ff_g), by, bsz, dd, ff);
        cp.side = 1u;
        [e setComputePipelineState:g_glm_pso_df_conv];
        [e setBuffer:by offset:0 atIndex:0];
        [e setBuffer:bdyn offset:0 atIndex:1];
        [e setBuffer:glm_b(d->span_bufs[lw[13].span_idx]) offset:0 atIndex:2];
        [e setBuffer:bh2 offset:0 atIndex:3];
        [e setBytes:&cp length:sizeof(cp) atIndex:4];
        [e dispatchThreads:MTLSizeMake(dd, bsz, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_glm_pso_add_inplace];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bh2 offset:0 atIndex:1];
        [e setBytes:&adp length:sizeof(adp) atIndex:2];
        [e dispatchThreads:MTLSizeMake(bsz * dd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 3. Final norm + selector_hidden gate projection */
    struct { uint64_t w_off; uint32_t rows, cols; float eps; uint32_t add_res, quant_act, _pad; } rfp = {
        d->weights[2].rel_off, bsz, dd, d->rms_norm_eps, 0u, 0u, 0u
    };
    [e setComputePipelineState:g_glm_pso_rms];
    [e setBuffer:bx offset:0 atIndex:0];
    [e setBuffer:glm_b(d->span_bufs[d->weights[2].span_idx]) offset:0 atIndex:1];
    [e setBuffer:bh offset:0 atIndex:2];
    [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:3];
    [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:4];
    [e setBytes:&rfp length:sizeof(rfp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(bsz, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    df_enc_linear(e, d, &d->weights[3], bh, glm_b(d->buf_gate), bsz, rank, dd);

    /* 4. Batched LM head: full exact when t->exact_lm_head=1, else 2-stage 4-bit float-LUT head1b. */
    if (!t->exact_lm_head && w_h1b->span_idx >= 0 && w_lm->ggml_type == 100u && g_glm_pso_h1b_s1_b) {
        struct { uint64_t h1b_off; uint32_t vocab, dim, m, cand_per_tg, n_tgs, _pad; } hbp = {
            w_h1b->rel_off, t->vocab_size, dd, bsz, t->cand_per_tg, t->arg_groups, 0u
        };
        if (t->cpu_head_refine) {
            if (bsz >= 2u && g_glm_pso_h1b_s1_b_nax && g_glm_pso_f32_to_f16 && (dd % 64u) == 0u) {
                struct { uint32_t m, pad_m, cols, _pad; } cp = { bsz, 16u, dd, 0u };
                [e setComputePipelineState:g_glm_pso_f32_to_f16];
                [e setBuffer:bh offset:0 atIndex:0];
                [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
                [e setBytes:&cp length:sizeof(cp) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)(16u * (dd >> 2)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [e setComputePipelineState:g_glm_pso_h1b_s1_b_nax];
                [e setBuffer:glm_b(t->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
                [e setBuffer:glm_b(d->buf_cand_idx) offset:0 atIndex:2];
                [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(t->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [e setComputePipelineState:g_glm_pso_h1b_s1_b];
                [e setBuffer:glm_b(t->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                [e setBuffer:bh offset:0 atIndex:1];
                [e setBuffer:glm_b(d->buf_cand_idx) offset:0 atIndex:2];
                [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(t->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (g_glm_pso_h1b_ref_b) {
            uint32_t nb = dd >> 8;
            struct { uint32_t m, k, act_quant, _pad; } bp = { bsz, dd, 0u, 0u };
            [e setComputePipelineState:g_glm_pso_blksum];
            [e setBuffer:bh offset:0 atIndex:0];
            [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
            [e setBuffer:glm_b(t->buf_xblk_sum) offset:0 atIndex:2];
            [e setBytes:&bp length:sizeof(bp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nb + 7u) / 8u), bsz, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (bsz >= 2u && g_glm_pso_h1b_s1_b_nax && g_glm_pso_f32_to_f16 && (dd % 64u) == 0u) {
                struct { uint32_t m, pad_m, cols, _pad; } cp = { bsz, 16u, dd, 0u };
                [e setComputePipelineState:g_glm_pso_f32_to_f16];
                [e setBuffer:bh offset:0 atIndex:0];
                [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
                [e setBytes:&cp length:sizeof(cp) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)(16u * (dd >> 2)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [e setComputePipelineState:g_glm_pso_h1b_s1_b_nax];
                [e setBuffer:glm_b(t->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:1];
                [e setBuffer:glm_b(d->buf_cand_idx) offset:0 atIndex:2];
                [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(t->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [e setComputePipelineState:g_glm_pso_h1b_s1_b];
                [e setBuffer:glm_b(t->span_bufs[w_h1b->span_idx]) offset:0 atIndex:0];
                [e setBuffer:bh offset:0 atIndex:1];
                [e setBuffer:glm_b(d->buf_cand_idx) offset:0 atIndex:2];
                [e setBytes:&hbp length:sizeof(hbp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(t->arg_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            float sc_cap = d->softcap_after_correction ? 0.0f : d->final_logit_softcap;
            struct { uint64_t w_off; uint32_t vocab, dim, n_cands, m, act_quant; float out_scale, softcap; } rbp = {
                w_lm->rel_off, t->vocab_size, dd, n_cands, bsz, 0u, d->logit_scale, sc_cap
            };
            [e setComputePipelineState:g_glm_pso_h1b_ref_b];
            [e setBuffer:glm_b(t->span_bufs[w_lm->span_idx]) offset:0 atIndex:0];
            [e setBuffer:bh offset:0 atIndex:1];
            [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
            [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
            [e setBuffer:glm_b(t->buf_xblk_sum) offset:0 atIndex:4];
            [e setBuffer:glm_b(d->buf_cand_idx) offset:0 atIndex:5];
            [e setBuffer:glm_b(d->buf_cand_logit) offset:0 atIndex:6];
            [e setBytes:&rbp length:sizeof(rbp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_cands + 3u) / 4u), bsz, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            return -2;
        }
    } else if (t->exact_lm_head && w_lm->span_idx >= 0) {
        if (!d->buf_logits) {
            d->buf_logits = glm_alloc_buf((size_t)bsz * (size_t)t->vocab_size * sizeof(float), NULL);
            if (!d->buf_logits) return -2;
        }
        float sc_cap = d->softcap_after_correction ? 0.0f : d->final_logit_softcap;
        struct {
            uint64_t w_off;
            uint32_t ggml_type, m, n, k, act_quant;
            float out_scale, softcap;
            uint32_t _pad;
        } lp = { w_lm->rel_off, w_lm->ggml_type, bsz, t->vocab_size, dd, 0u, d->logit_scale, sc_cap, 0u };
        id<MTLBuffer> wlb = glm_b(t->span_bufs[w_lm->span_idx]);
        if (w_lm->ggml_type == 100u && g_glm_pso_g256_nax16 && (dd % 64u) == 0u) {
            [e setComputePipelineState:g_glm_pso_g256_nax16];
            [e setBuffer:wlb offset:0 atIndex:0];
            [e setBuffer:bh offset:0 atIndex:1];
            [e setBuffer:glm_b(d->buf_hq) offset:0 atIndex:2];
            [e setBuffer:glm_b(d->buf_hsc) offset:0 atIndex:3];
            [e setBuffer:glm_b(d->buf_logits) offset:0 atIndex:4];
            [e setBytes:&lp length:sizeof(lp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((t->vocab_size + 63u) / 64u), (NSUInteger)((bsz + 15u) / 16u), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            return -2;
        }
    } else {
        return -2;
    }
    return 0;
}

static void df_finish_selector_walk(DfSession *d, uint32_t anchor_tok, uint32_t *out_drafts, uint32_t *out_count) {
    GlmSession *t = d->target;
    uint32_t bsz = d->block_size;
    uint32_t dd = d->hidden_size;
    uint32_t rank = d->selector_rank;
    uint32_t topk = d->selector_top_k;
    uint32_t n_cands = t->arg_groups * t->cand_per_tg;
    const uint32_t *all_cidx = (const uint32_t *)[glm_b(d->buf_cand_idx) contents];
    float *all_clog = (float *)[glm_b(d->buf_cand_logit) contents];
    const float *full_logits = (t->exact_lm_head && d->buf_logits) ? (const float *)[glm_b(d->buf_logits) contents] : NULL;

    if (!full_logits && t->cpu_head_refine) {
        float sc_cap = d->softcap_after_correction ? 0.0f : d->final_logit_softcap;
        const float *h_ptr = (const float *)[glm_b(d->buf_h) contents];
        glm_cpu_refine_q4_g256(
            t, h_ptr + (size_t)dd, all_cidx + (size_t)n_cands,
            bsz - 1u, n_cands, d->logit_scale, sc_cap, all_clog + (size_t)n_cands
        );
    }

    const float *all_gate = (const float *)[glm_b(d->buf_gate) contents];
    const uint16_t *pred_f16 = (const uint16_t *)((const uint8_t *)d->map_ptr + d->weights[4].abs_off);
    const uint16_t *succ_f16 = (const uint16_t *)((const uint8_t *)d->map_ptr + d->weights[5].abs_off);

    uint32_t prev_tok = anchor_tok;
    uint32_t produced = 0u;
    float cond[512];
    for (uint32_t pos = 1u; pos < bsz; ++pos) {
        uint32_t tk_id[DF_MAX_TOPK];
        float tk_u[DF_MAX_TOPK];
        for (uint32_t k = 0; k < topk; ++k) { tk_id[k] = 0u; tk_u[k] = -INFINITY; }
        if (full_logits) {
            const float *row_l = full_logits + (size_t)pos * (size_t)t->vocab_size;
            for (uint32_t i = 0; i < t->vocab_size; ++i) {
                float v = row_l[i];
                if (v > tk_u[topk - 1u]) {
                    uint32_t ins = topk - 1u;
                    while (ins > 0u && v > tk_u[ins - 1u]) {
                        tk_u[ins] = tk_u[ins - 1u];
                        tk_id[ins] = tk_id[ins - 1u];
                        ins--;
                    }
                    tk_u[ins] = v;
                    tk_id[ins] = i;
                }
            }
        } else {
            const uint32_t *cidx = all_cidx + (size_t)pos * n_cands;
            const float *clog = all_clog + (size_t)pos * n_cands;
            for (uint32_t i = 0; i < n_cands; ++i) {
                float v = clog[i];
                if (v > tk_u[topk - 1u]) {
                    uint32_t ins = topk - 1u;
                    while (ins > 0u && v > tk_u[ins - 1u]) {
                        tk_u[ins] = tk_u[ins - 1u];
                        tk_id[ins] = tk_id[ins - 1u];
                        ins--;
                    }
                    tk_u[ins] = v;
                    tk_id[ins] = cidx[i];
                }
            }
        }
        const float *g = all_gate + (size_t)pos * rank;
        const uint16_t *pr = pred_f16 + (size_t)prev_tok * rank;
        for (uint32_t r = 0; r < rank && r < 512u; ++r) cond[r] = df_f16_to_f32(pr[r]) * g[r];

        float best_s = -INFINITY;
        uint32_t best_tok = tk_id[0];
        for (uint32_t k = 0; k < topk; ++k) {
            uint32_t cid = tk_id[k];
            const uint16_t *sr = succ_f16 + (size_t)cid * rank;
            float dot = 0.0f;
            for (uint32_t r = 0; r < rank && r < 512u; ++r) dot += df_f16_to_f32(sr[r]) * cond[r];
            float sc = dot + tk_u[k];
            if (d->softcap_after_correction && d->final_logit_softcap > 0.0f) {
                sc = d->final_logit_softcap * tanhf(sc / d->final_logit_softcap);
            }
            if (sc > best_s) { best_s = sc; best_tok = cid; }
        }
        out_drafts[produced++] = best_tok;
        prev_tok = best_tok;
    }
    *out_count = produced;
}

/* Fused single-command-buffer inject (if n_inject > 0) + draft pass. */
static int32_t df_inject_and_draft(
    DfSession *d, uint32_t n_inject, uint32_t anchor_tok, uint32_t *out_drafts, uint32_t *out_count
) {
    double t0 = glm_now_ms();
    GlmSession *t = d->target;
    uint32_t bsz = d->block_size;
    @autoreleasepool {
        uint32_t *ids = (uint32_t *)[glm_b(d->buf_ids) contents];
        ids[0] = anchor_tok;
        for (uint32_t i = 1; i < bsz; ++i) ids[i] = d->mask_token_id;
        if (t->cpu_embed) {
            glm_cpu_embed_q4_g256(t, ids, bsz, 0, (float *)[glm_b(d->buf_x) contents]);
        }

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)t->queue_obj;
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];

        uint32_t ctx_after = d->ctx_pos + n_inject;
        if (n_inject > 0u) {
            df_encode_inject(e, d, n_inject, d->ctx_pos);
        }
        int32_t erc = df_encode_draft(e, d, ctx_after);
        [e endEncoding];
        if (erc != 0) return erc;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        d->ctx_pos = ctx_after;

        df_finish_selector_walk(d, anchor_tok, out_drafts, out_count);
    }
    d->last_draft_ms += glm_now_ms() - t0;
    return 0;
}

static int32_t df_draft_block(DfSession *d, uint32_t anchor_tok, uint32_t *out_drafts, uint32_t *out_count) {
    return df_inject_and_draft(d, 0u, anchor_tok, out_drafts, out_count);
}

/* Lightweight Suffix/N-gram lookup over token history (returns # of copied draft tokens). */
static uint32_t df_sam_lookup(const uint32_t *hist, uint32_t hlen, uint32_t max_out, uint32_t *out_toks) {
    if (hlen < 6u || max_out == 0u) return 0u;
    uint32_t best_len = 0u;
    int64_t best_pos = -1;
    uint32_t max_n = hlen < 12u ? (hlen / 2u) : 6u;
    for (uint32_t n = max_n; n >= 3u; --n) {
        for (int64_t p = (int64_t)hlen - (int64_t)n - 1; p >= 0; --p) {
            int ok = 1;
            for (uint32_t j = 0; j < n; ++j) {
                if (hist[p + j] != hist[hlen - n + j]) { ok = 0; break; }
            }
            if (ok && (uint32_t)p + n < hlen) {
                best_len = n;
                best_pos = p + (int64_t)n;
                break;
            }
        }
        if (best_pos >= 0) break;
    }
    if (best_pos < 0 || best_len < 3u) return 0u;
    uint32_t avail = hlen - (uint32_t)best_pos;
    uint32_t take = avail < max_out ? avail : max_out;
    for (uint32_t i = 0; i < take; ++i) out_toks[i] = hist[(uint32_t)best_pos + i];
    return take;
}

int32_t marrow_run_glimmer_dflash_prefill_inject(uint64_t handle, const uint32_t *prompt_tokens, uint64_t count, uint32_t *out_first) {
    DfSession *d = df_get(handle);
    if (!d || !d->target || !prompt_tokens || count == 0u || !out_first) return -1;
    GlmSession *t = d->target;
    /* Align DFlash context ring to target pos so prefix reuse (glimmer_truncate + suffix inject) works cleanly. */
    d->ctx_pos = t->pos;
    d->last_steps = 0u;
    d->last_accepted = 0u;
    d->last_drafted = 0u;
    d->last_lookup_accepted = 0u;
    d->last_draft_ms = 0.0;
    d->last_verify_ms = 0.0;
    d->last_inject_ms = 0.0;

    uint64_t off = 0u;
    while (off < count) {
        uint64_t rem = count - off;
        uint32_t take = (rem > (uint64_t)t->prefill_chunk) ? t->prefill_chunk : (uint32_t)rem;
        int is_last = (off + take == count);
        int32_t rc = glm_run_chunk(t, prompt_tokens + off, take, 0, is_last, is_last ? out_first : NULL, NULL);
        if (rc != 0) return rc;
        rc = df_inject_taps(d, take);
        if (rc != 0) return rc;
        off += take;
    }
    return 0;
}

int32_t marrow_run_glimmer_dflash_decode_steps(
    uint64_t handle,
    const uint32_t *prompt_tokens, uint64_t prompt_len,
    uint32_t first_token, uint64_t max_tokens, uint32_t eos_token, uint32_t eot_token,
    uint32_t *out_tokens, uint64_t *out_count,
    uint64_t *out_stats_u64, double *out_stats_f64
) {
    DfSession *d = df_get(handle);
    if (!d || !d->target || !out_tokens || !out_count || max_tokens == 0u) return -1;
    GlmSession *t = d->target;
    uint32_t cap = (uint32_t)(prompt_len + max_tokens + 32u);
    uint32_t *hist = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!hist) return -2;
    uint32_t hlen = 0u;
    for (uint64_t i = 0; i < prompt_len && hlen < cap; ++i) hist[hlen++] = prompt_tokens[i];

    uint32_t gen = 0u;
    uint32_t cur = first_token;
    out_tokens[gen++] = cur;
    if (hlen < cap) hist[hlen++] = cur;

    uint32_t drafts[DF_MAX_BLOCK];
    uint32_t verify_in[DF_MAX_BLOCK];
    uint32_t verify_out[DF_MAX_BLOCK];
    int has_prefetched = 0;
    uint32_t pref_n = 0u;
    int pref_lookup = 0;

    while ((uint64_t)gen < max_tokens && cur != eos_token && cur != eot_token && t->pos < t->max_seq) {
        uint32_t n_draft = 0u;
        int used_lookup = 0;
        uint32_t room = t->max_seq - t->pos;
        uint32_t max_d = d->block_size - 1u;
        uint64_t rem = max_tokens - (uint64_t)gen;
        if (rem < (uint64_t)max_d) max_d = (uint32_t)rem;
        if (room - 1u < max_d) max_d = room - 1u;

        if (max_d == 0u) {
            has_prefetched = 0;
            n_draft = 0u;
        } else if (has_prefetched) {
            n_draft = pref_n;
            used_lookup = pref_lookup;
            if (n_draft > max_d) n_draft = max_d;
            has_prefetched = 0;
        } else {
            /* Check suffix copy first for long repeated spans (>= 6 tokens). */
            uint32_t lu_n = df_sam_lookup(hist, hlen, max_d, drafts);
            if (lu_n >= 6u) {
                n_draft = lu_n;
                used_lookup = 1;
            } else {
                int32_t drc = df_draft_block(d, cur, drafts, &n_draft);
                if (drc != 0) { free(hist); return drc; }
                if (n_draft > max_d) n_draft = max_d;
            }
        }

        verify_in[0] = cur;
        for (uint32_t i = 0; i < n_draft; ++i) verify_in[1u + i] = drafts[i];
        uint32_t vcnt = 1u + n_draft;

        uint32_t pos_before = t->pos;
        double tv0 = glm_now_ms();
        int32_t vrc = glm_run_chunk(t, verify_in, vcnt, 2, 0, verify_out, NULL);
        d->last_verify_ms += glm_now_ms() - tv0;
        if (vrc != 0) { free(hist); return vrc; }

        uint32_t accepted = 0u;
        while (accepted < n_draft && drafts[accepted] == verify_out[accepted]) {
            accepted++;
        }
        d->last_steps++;
        d->last_drafted += n_draft;
        d->last_accepted += accepted;
        if (used_lookup) d->last_lookup_accepted += accepted;

        /* Emit accepted draft tokens + 1 guaranteed bonus token verify_out[accepted]. */
        for (uint32_t i = 0; i < accepted && (uint64_t)gen < max_tokens; ++i) {
            uint32_t tk = drafts[i];
            out_tokens[gen++] = tk;
            if (hlen < cap) hist[hlen++] = tk;
            if (tk == eos_token || tk == eot_token) { cur = tk; break; }
        }
        if ((uint64_t)gen < max_tokens && cur != eos_token && cur != eot_token) {
            uint32_t bonus = verify_out[accepted];
            out_tokens[gen++] = bonus;
            if (hlen < cap) hist[hlen++] = bonus;
            cur = bonus;
        } else {
            cur = out_tokens[gen - 1u];
        }

        /* Truncate target KV to exact accepted boundary. */
        uint32_t n_commit = 1u + accepted;
        t->pos = pos_before + n_commit;

        /* Fuse inject(n_commit) + next draft into ONE MTLCommandBuffer if loop continues. */
        if ((uint64_t)gen < max_tokens && cur != eos_token && cur != eot_token && t->pos < t->max_seq) {
            uint32_t next_room = t->max_seq - t->pos;
            uint32_t next_max_d = d->block_size - 1u;
            uint64_t next_rem = max_tokens - (uint64_t)gen;
            if (next_rem < (uint64_t)next_max_d) next_max_d = (uint32_t)next_rem;
            if (next_room - 1u < next_max_d) next_max_d = next_room - 1u;
            if (next_max_d == 0u) {
                int32_t irc = df_inject_taps(d, n_commit);
                if (irc != 0) { free(hist); return irc; }
                has_prefetched = 0;
            } else {
                uint32_t lu_n = df_sam_lookup(hist, hlen, next_max_d, drafts);
                if (lu_n >= 6u) {
                    int32_t irc = df_inject_taps(d, n_commit);
                    if (irc != 0) { free(hist); return irc; }
                    pref_n = lu_n;
                    pref_lookup = 1;
                    has_prefetched = 1;
                } else {
                    int32_t fdrc = df_inject_and_draft(d, n_commit, cur, drafts, &pref_n);
                    if (fdrc != 0) { free(hist); return fdrc; }
                    pref_lookup = 0;
                    has_prefetched = 1;
                }
            }
        }
    }

    free(hist);
    *out_count = (uint64_t)gen;
    if (out_stats_u64) {
        out_stats_u64[0] = d->last_steps;
        out_stats_u64[1] = d->last_drafted;
        out_stats_u64[2] = d->last_accepted;
        out_stats_u64[3] = d->last_lookup_accepted;
        out_stats_u64[4] = d->kv_bytes;
    }
    if (out_stats_f64) {
        out_stats_f64[0] = d->last_draft_ms;
        out_stats_f64[1] = d->last_verify_ms;
        out_stats_f64[2] = d->last_inject_ms;
    }
    return 0;
}

#endif /* MARROW_METAL_GLIMMER_DFLASH_H */
