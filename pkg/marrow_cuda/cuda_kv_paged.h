/* Paged KV-cache batched decode pool (PAGE_TOKENS=16, max_batch=32) with F32/FP16/INT8 KV,
 * modern arch flags (GeGLU, unit-offset RMSNorm, attn/final softcap, SWA), and hidden-state embeddings.
 */
#ifndef MARROW_CUDA_KV_PAGED_H
#define MARROW_CUDA_KV_PAGED_H

#define CUDA_KV_PAGE_TOKENS 16u
#define CUDA_KV_MAX_BATCH 32u
#define CUDA_KV_MAX_PAGED_POOLS 16

typedef struct {
    int32_t active;
    int32_t kv_dtype; /* 0=F32, 1=FP16, 2=INT8 */
    uint64_t session_handle;
    uint64_t max_batch;
    uint64_t max_seq;
    uint64_t max_blocks_per_seq;
    uint64_t total_pages;
    uint64_t pages_used;
    uint64_t depth;
    uint64_t kv_heads;
    uint64_t head_dim;

    uint64_t* k_pool; /* [depth] -> [total_pages, kv_heads, 16, head_dim] */
    uint64_t* v_pool;
    uint64_t* k_scale_pool; /* [depth] -> [total_pages, kv_heads, 16] (INT8 only) */
    uint64_t* v_scale_pool;
    int32_t* h_block_table; /* [max_batch * max_blocks_per_seq] */
    uint32_t* h_slot_pos;   /* [max_batch] */
    uint32_t* h_page_refcount; /* [total_pages] */
    int32_t* h_tbl_tmp;
    uint32_t* h_pos_tmp;
    uint64_t d_block_table;
    uint64_t d_slot_pos;
    uint64_t d_tokens;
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
    uint64_t d_logits;
} CudaKvPagedPool;

typedef struct {
    uint64_t arch_pool[CUDA_KV_MAX_SESSIONS];
    CudaKvPagedPool paged[CUDA_KV_MAX_PAGED_POOLS];
} MarrowPaged;
static MarrowPaged g_pages_devices[MARROW_CUDA_MAX_DEVICES];
#define g_pages (g_pages_devices[g_active_dev_idx])

static CudaKvPagedPool* kv_get_paged(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)CUDA_KV_MAX_PAGED_POOLS) return NULL;
    CudaKvPagedPool* p = &g_pages.paged[handle - 1u];
    return p->active ? p : NULL;
}

static uint64_t kv_paged_elem_bytes(int32_t kv_dtype) {
    if (kv_dtype == 1) return 2u;
    if (kv_dtype == 2) return 1u;
    return 4u;
}

static int32_t kv_paged_alloc_page(CudaKvPagedPool* p) {
    for (uint64_t i = 0u; i < p->total_pages; ++i) {
        if (p->h_page_refcount[i] == 0u) {
            p->h_page_refcount[i] = 1u;
            p->pages_used += 1u;
            return (int32_t)i;
        }
    }
    return -1;
}

static void kv_paged_free_slot_pages(CudaKvPagedPool* p, uint64_t slot) {
    if (slot >= p->max_batch) return;
    uint64_t base = slot * p->max_blocks_per_seq;
    for (uint64_t b = 0u; b < p->max_blocks_per_seq; ++b) {
        int32_t pb = p->h_block_table[base + b];
        if (pb >= 0 && (uint64_t)pb < p->total_pages) {
            if (p->h_page_refcount[pb] > 0u) {
                p->h_page_refcount[pb] -= 1u;
                if (p->h_page_refcount[pb] == 0u && p->pages_used > 0u) {
                    p->pages_used -= 1u;
                }
            }
        }
        p->h_block_table[base + b] = -1;
    }
    p->h_slot_pos[slot] = 0u;
}

MARROW_API void marrow_cuda_kv_batch_close(uint64_t pool_handle) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p) return;
    if (p->k_pool) {
        for (uint64_t l = 0u; l < p->depth; ++l) if (p->k_pool[l]) marrow_cuda_train_free(p->k_pool[l]);
        free(p->k_pool);
    }
    if (p->v_pool) {
        for (uint64_t l = 0u; l < p->depth; ++l) if (p->v_pool[l]) marrow_cuda_train_free(p->v_pool[l]);
        free(p->v_pool);
    }
    if (p->k_scale_pool) {
        for (uint64_t l = 0u; l < p->depth; ++l) if (p->k_scale_pool[l]) marrow_cuda_train_free(p->k_scale_pool[l]);
        free(p->k_scale_pool);
    }
    if (p->v_scale_pool) {
        for (uint64_t l = 0u; l < p->depth; ++l) if (p->v_scale_pool[l]) marrow_cuda_train_free(p->v_scale_pool[l]);
        free(p->v_scale_pool);
    }
    if (p->h_block_table) free(p->h_block_table);
    if (p->h_slot_pos) free(p->h_slot_pos);
    if (p->h_page_refcount) free(p->h_page_refcount);
    if (p->h_tbl_tmp) free(p->h_tbl_tmp);
    if (p->h_pos_tmp) free(p->h_pos_tmp);
    if (p->d_block_table) marrow_cuda_train_free(p->d_block_table);
    if (p->d_slot_pos) marrow_cuda_train_free(p->d_slot_pos);
    if (p->d_tokens) marrow_cuda_train_free(p->d_tokens);
    if (p->d_x) marrow_cuda_train_free(p->d_x);
    if (p->d_h) marrow_cuda_train_free(p->d_h);
    if (p->d_rstd) marrow_cuda_train_free(p->d_rstd);
    if (p->d_q_in) marrow_cuda_train_free(p->d_q_in);
    if (p->d_k_in) marrow_cuda_train_free(p->d_k_in);
    if (p->d_v_in) marrow_cuda_train_free(p->d_v_in);
    if (p->d_q_rot) marrow_cuda_train_free(p->d_q_rot);
    if (p->d_attn_out) marrow_cuda_train_free(p->d_attn_out);
    if (p->d_gate) marrow_cuda_train_free(p->d_gate);
    if (p->d_up) marrow_cuda_train_free(p->d_up);
    if (p->d_logits) marrow_cuda_train_free(p->d_logits);
    memset(p, 0, sizeof(CudaKvPagedPool));
}

MARROW_API int32_t marrow_cuda_kv_batch_create(
    uint64_t session_handle, uint64_t max_batch, uint64_t max_seq, uint64_t total_pages, uint64_t* out_pool
) {
    CudaKvSession* s = kv_get_session(session_handle);
    if (!s || !s->finalized || !out_pool) return -1;
    if (!g_train.fn_e4_kv_paged_sdpa_f32 && (!g_train.fn_kv_paged_rope_append || !g_train.fn_kv_paged_gqa_sdpa)) return -1;
    if (max_batch == 0u || max_batch > CUDA_KV_MAX_BATCH || max_seq == 0u || max_seq > 32768u) return -2;
    uint64_t max_blocks = (max_seq + CUDA_KV_PAGE_TOKENS - 1u) / CUDA_KV_PAGE_TOKENS;
    if (total_pages == 0u) total_pages = max_batch * max_blocks;
    int32_t idx = -1;
    for (int32_t i = 0; i < CUDA_KV_MAX_PAGED_POOLS; ++i) {
        if (!g_pages.paged[i].active) { idx = i; break; }
    }
    if (idx < 0) return -3;
    CudaKvPagedPool* p = &g_pages.paged[idx];
    memset(p, 0, sizeof(CudaKvPagedPool));
    p->active = 1;
    p->session_handle = session_handle;
    p->max_batch = max_batch;
    p->max_seq = max_seq;
    p->max_blocks_per_seq = max_blocks;
    p->total_pages = total_pages;
    p->depth = s->depth;
    p->kv_heads = s->kv_heads;
    p->head_dim = s->head_dim;

    /* Select KV dtype matching session when E4 kernels are available. */
    int32_t eff_dt = 0;
    if (s->kv_dtype == 1 && g_train.fn_e4_kv_paged_rope_f16 && g_train.fn_e4_kv_paged_sdpa_f16) eff_dt = 1;
    else if (s->kv_dtype == 2 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_i8 && g_train.fn_e4_kv_paged_sdpa_i8) eff_dt = 2;
    p->kv_dtype = eff_dt;

    p->k_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
    p->v_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
    if (eff_dt == 2) {
        p->k_scale_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
        p->v_scale_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
    }
    p->h_block_table = (int32_t*)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
    p->h_slot_pos = (uint32_t*)calloc((size_t)max_batch, sizeof(uint32_t));
    p->h_page_refcount = (uint32_t*)calloc((size_t)total_pages, sizeof(uint32_t));
    p->h_tbl_tmp = (int32_t*)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
    p->h_pos_tmp = (uint32_t*)calloc((size_t)max_batch, sizeof(uint32_t));
    if (!p->k_pool || !p->v_pool || !p->h_block_table || !p->h_slot_pos || !p->h_page_refcount || !p->h_tbl_tmp || !p->h_pos_tmp ||
        (eff_dt == 2 && (!p->k_scale_pool || !p->v_scale_pool))) {
        marrow_cuda_kv_batch_close((uint64_t)(idx + 1));
        return -4;
    }
    for (uint64_t i = 0u; i < max_batch * max_blocks; ++i) p->h_block_table[i] = -1;

    uint64_t layer_elems = total_pages * s->kv_heads * CUDA_KV_PAGE_TOKENS * s->head_dim;
    uint64_t eb = kv_paged_elem_bytes(eff_dt);
    uint64_t scale_elems = total_pages * s->kv_heads * CUDA_KV_PAGE_TOKENS;
    int32_t rc = 0;
    for (uint64_t l = 0u; l < s->depth; ++l) {
        rc |= marrow_cuda_train_alloc(layer_elems * eb, &p->k_pool[l]);
        rc |= marrow_cuda_train_alloc(layer_elems * eb, &p->v_pool[l]);
        if (eff_dt == 2) {
            rc |= marrow_cuda_train_alloc(scale_elems * sizeof(float), &p->k_scale_pool[l]);
            rc |= marrow_cuda_train_alloc(scale_elems * sizeof(float), &p->v_scale_pool[l]);
        }
    }
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    rc |= marrow_cuda_train_alloc(max_batch * max_blocks * sizeof(int32_t), &p->d_block_table);
    rc |= marrow_cuda_train_alloc(max_batch * sizeof(uint32_t), &p->d_slot_pos);
    rc |= marrow_cuda_train_alloc(max_batch * sizeof(uint32_t), &p->d_tokens);
    rc |= marrow_cuda_train_alloc(max_batch * s->dim * sizeof(float), &p->d_x);
    rc |= marrow_cuda_train_alloc(max_batch * s->dim * sizeof(float), &p->d_h);
    uint64_t rstd_rows = max_batch * ((s->heads > 1u) ? s->heads : 1u);
    rc |= marrow_cuda_train_alloc(rstd_rows * sizeof(float), &p->d_rstd);
    rc |= marrow_cuda_train_alloc(max_batch * qd * sizeof(float), &p->d_q_in);
    rc |= marrow_cuda_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_k_in);
    rc |= marrow_cuda_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_v_in);
    rc |= marrow_cuda_train_alloc(max_batch * qd * sizeof(float), &p->d_q_rot);
    rc |= marrow_cuda_train_alloc(max_batch * qd * sizeof(float), &p->d_attn_out);
    rc |= marrow_cuda_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_gate);
    rc |= marrow_cuda_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_up);
    rc |= marrow_cuda_train_alloc(max_batch * s->vocab * sizeof(float), &p->d_logits);
    if (rc != 0) {
        marrow_cuda_kv_batch_close((uint64_t)(idx + 1));
        return -5;
    }
    *out_pool = (uint64_t)(idx + 1);
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_batch_reset_slot(uint64_t pool_handle, uint64_t slot) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || slot >= p->max_batch) return -1;
    kv_paged_free_slot_pages(p, slot);
    return 0;
}

/* Zero-copy Copy-on-Write fork: dst shares all physical KV pages with src until mutation. */
MARROW_API int32_t marrow_cuda_kv_batch_fork_slot(uint64_t pool_handle, uint64_t src_slot, uint64_t dst_slot) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || src_slot >= p->max_batch || dst_slot >= p->max_batch) return -1;
    if (src_slot == dst_slot) return 0;
    kv_paged_free_slot_pages(p, dst_slot);
    uint64_t src_base = src_slot * p->max_blocks_per_seq;
    uint64_t dst_base = dst_slot * p->max_blocks_per_seq;
    for (uint64_t b = 0u; b < p->max_blocks_per_seq; ++b) {
        int32_t pb = p->h_block_table[src_base + b];
        p->h_block_table[dst_base + b] = pb;
        if (pb >= 0 && (uint64_t)pb < p->total_pages) {
            p->h_page_refcount[pb] += 1u;
        }
    }
    p->h_slot_pos[dst_slot] = p->h_slot_pos[src_slot];
    return 0;
}

MARROW_API uint64_t marrow_cuda_kv_batch_slot_pos(uint64_t pool_handle, uint64_t slot) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || slot >= p->max_batch) return 0u;
    return (uint64_t)p->h_slot_pos[slot];
}

static void kv_paged_rmsnorm(CUfunction fn_std, CUfunction fn_unit, int32_t unit_off, uint64_t x, uint64_t w, uint64_t y, uint64_t rstd, uint64_t rows, uint64_t cols, float eps, unsigned int block, CUstream st) {
    CUfunction fn = (unit_off && fn_unit) ? fn_unit : fn_std;
    void* p[7] = { &x, &w, &y, &rstd, &rows, &cols, &eps };
    p_cuLaunchKernel(fn, (unsigned int)rows, 1, 1, block, 1, 1, 0, st, p, NULL);
}

/* A prompt's intermediate tokens need KV updates but no vocabulary projection. */
static int32_t kv_paged_decode_step(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, float* logits_out
) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || !tokens || !slots || batch_n == 0u || batch_n > p->max_batch) return -1;
    CudaKvSession* s = kv_get_session(p->session_handle);
    if (!s || !s->finalized) return -2;
    CUstream st = kv_stream(s);
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    int32_t* tbl_tmp = p->h_tbl_tmp;
    uint32_t* pos_tmp = p->h_pos_tmp;
    uint64_t eb = kv_paged_elem_bytes(p->kv_dtype);

    for (uint64_t b = 0u; b < batch_n; ++b) {
        uint64_t sl = slots[b];
        if (sl >= p->max_batch) return -4;
        uint32_t pos = p->h_slot_pos[sl];
        if ((uint64_t)pos >= p->max_seq) return -5;
        uint64_t lblk = (uint64_t)(pos / CUDA_KV_PAGE_TOKENS);
        int32_t* row = &p->h_block_table[sl * p->max_blocks_per_seq];
        if (row[lblk] < 0) {
            int32_t np = kv_paged_alloc_page(p);
            if (np < 0) return -6;
            row[lblk] = np;
        } else if (p->h_page_refcount[row[lblk]] > 1u) {
            int32_t old_p = row[lblk];
            int32_t new_p = kv_paged_alloc_page(p);
            if (new_p < 0) return -6;
            uint64_t page_bytes = p->kv_heads * CUDA_KV_PAGE_TOKENS * p->head_dim * eb;
            uint64_t src_off = (uint64_t)old_p * page_bytes;
            uint64_t dst_off = (uint64_t)new_p * page_bytes;
            for (uint64_t l = 0u; l < p->depth; ++l) {
                p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->k_pool[l] + dst_off), (CUdeviceptr)(p->k_pool[l] + src_off), (size_t)page_bytes, st);
                p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->v_pool[l] + dst_off), (CUdeviceptr)(p->v_pool[l] + src_off), (size_t)page_bytes, st);
                if (p->kv_dtype == 2) {
                    uint64_t s_bytes = p->kv_heads * CUDA_KV_PAGE_TOKENS * sizeof(float);
                    uint64_t s_src = (uint64_t)old_p * s_bytes;
                    uint64_t s_dst = (uint64_t)new_p * s_bytes;
                    p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->k_scale_pool[l] + s_dst), (CUdeviceptr)(p->k_scale_pool[l] + s_src), (size_t)s_bytes, st);
                    p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->v_scale_pool[l] + s_dst), (CUdeviceptr)(p->v_scale_pool[l] + s_src), (size_t)s_bytes, st);
                }
            }
            p->h_page_refcount[old_p] -= 1u;
            row[lblk] = new_p;
        }
        memcpy(&tbl_tmp[b * p->max_blocks_per_seq], row, (size_t)p->max_blocks_per_seq * sizeof(int32_t));
        pos_tmp[b] = pos;
    }

    p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_block_table, tbl_tmp, (size_t)(batch_n * p->max_blocks_per_seq * sizeof(int32_t)), st);
    p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_slot_pos, pos_tmp, (size_t)(batch_n * sizeof(uint32_t)), st);
    p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_tokens, tokens, (size_t)(batch_n * sizeof(uint32_t)), st);

    kv_launch_emb_buffers(s, p->d_tokens, p->d_x, batch_n, st);

    float scale = 1.0f / sqrtf((float)s->head_dim);
    for (uint64_t l = 0u; l < s->depth; ++l) {
        uint64_t base_w = 1u + l * 9u;
        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         p->d_x, s->weights[base_w].d_f32, p->d_h, p->d_rstd, batch_n, s->dim, s->eps, 256, st);

        int32_t rc = kv_linear_dispatch_s(s, &s->weights[base_w + 1u], p->d_h, p->d_q_in, batch_n, qd, s->dim, 0, 0);
        if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[base_w + 2u], p->d_h, p->d_k_in, batch_n, s->kv_dim, s->dim, 0, 0);
        if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[base_w + 3u], p->d_h, p->d_v_in, batch_n, s->kv_dim, s->dim, 0, 0);
        if (rc != 0) return rc;

        if (s->d_q_bias[l]) {
            void* bp[4] = { &p->d_q_in, &s->d_q_bias[l], &batch_n, &qd };
            kv_launch_1d_s(g_train.fn_add_row_bias, batch_n * qd, bp, st);
        }
        if (s->d_k_bias[l]) {
            void* bp[4] = { &p->d_k_in, &s->d_k_bias[l], &batch_n, &s->kv_dim };
            kv_launch_1d_s(g_train.fn_add_row_bias, batch_n * s->kv_dim, bp, st);
        }
        if (s->d_v_bias[l]) {
            void* bp[4] = { &p->d_v_in, &s->d_v_bias[l], &batch_n, &s->kv_dim };
            kv_launch_1d_s(g_train.fn_add_row_bias, batch_n * s->kv_dim, bp, st);
        }
        if (s->d_q_norm[l]) {
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             p->d_q_in, s->d_q_norm[l], p->d_q_in, p->d_rstd, batch_n * s->heads, s->head_dim, s->eps, 128, st);
        }
        if (s->d_k_norm[l]) {
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             p->d_k_in, s->d_k_norm[l], p->d_k_in, p->d_rstd, batch_n * s->kv_heads, s->head_dim, s->eps, 128, st);
        }

        uint64_t rope_n = batch_n * s->heads * (s->head_dim >> 1);
        uint64_t eff_win = 0u;
        if (s->sliding_window > 0u) {
            int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
            if (is_local) eff_win = s->sliding_window;
        }
        float softcap = s->attn_logit_softcap;

        if (p->kv_dtype == 1 && g_train.fn_e4_kv_paged_rope_f16 && g_train.fn_e4_kv_paged_sdpa_f16) {
            void* rp[15] = {
                &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l],
                &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale
            };
            kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_f16, rope_n, rp, st);
            void* ap[14] = {
                &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
            };
            p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f16, (unsigned int)(batch_n * s->heads), 1, 1, 256, 1, 1, 0, st, ap, NULL);
        } else if (p->kv_dtype == 2 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_i8 && g_train.fn_e4_kv_paged_sdpa_i8) {
            void* rq[8] = {
                &p->d_q_in, &p->d_q_rot, &p->d_slot_pos, &s->d_inv_freq,
                &batch_n, &s->heads, &s->head_dim, &s->rope_mscale
            };
            kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q, rope_n, rq, st);
            void* ri[14] = {
                &p->d_k_in, &p->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq,
                &batch_n, &p->max_blocks_per_seq, &s->kv_heads, &s->head_dim, &s->rope_mscale
            };
            p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_i8, (unsigned int)(batch_n * s->kv_heads), 1, 1, 128, 1, 1, 0, st, ri, NULL);
            void* ap[16] = {
                &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                &p->d_block_table, &p->d_slot_pos, &p->d_attn_out,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
            };
            p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_i8, (unsigned int)(batch_n * s->heads), 1, 1, 256, 1, 1, 0, st, ap, NULL);
        } else {
            void* rp[15] = {
                &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l],
                &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale
            };
            kv_launch_1d_s(g_train.fn_kv_paged_rope_append, rope_n, rp, st);
            if (g_train.fn_e4_kv_paged_sdpa_f32) {
                void* ap[14] = {
                    &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out,
                    &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
                };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f32, (unsigned int)(batch_n * s->heads), 1, 1, 256, 1, 1, 0, st, ap, NULL);
            } else {
                void* ap[12] = {
                    &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out,
                    &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale
                };
                p_cuLaunchKernel(g_train.fn_kv_paged_gqa_sdpa, (unsigned int)(batch_n * s->heads), 1, 1, 256, 1, 1, 0, st, ap, NULL);
            }
        }

        rc = kv_linear_dispatch_s(s, &s->weights[base_w + 4u], p->d_attn_out, p->d_x, batch_n, s->dim, qd, 1, 0);
        if (rc != 0) return rc;

        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         p->d_x, s->weights[base_w + 5u].d_f32, p->d_h, p->d_rstd, batch_n, s->dim, s->eps, 256, st);

        rc = kv_linear_dispatch_s(s, &s->weights[base_w + 6u], p->d_h, p->d_gate, batch_n, s->hidden, s->dim, 0, 0);
        if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[base_w + 7u], p->d_h, p->d_up, batch_n, s->hidden, s->dim, 0, 0);
        if (rc != 0) return rc;
        uint64_t sw_n = batch_n * s->hidden;
        void* swp[4] = { &p->d_gate, &p->d_up, &p->d_gate, &sw_n };
        if (s->ffn_act == 1 && g_train.fn_geglu_fwd) {
            kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
        } else {
            kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
        }
        rc = kv_linear_dispatch_s(s, &s->weights[base_w + 8u], p->d_gate, p->d_x, batch_n, s->dim, s->hidden, 1, 0);
        if (rc != 0) return rc;
    }

    if (logits_out) {
        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         p->d_x, s->weights[s->n_weights - 2u].d_f32, p->d_h, p->d_rstd, batch_n, s->dim, s->eps, 256, st);
        const CudaKvWeight* w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
            ? &s->weights[0]
            : &s->weights[s->n_weights - 1u];
        int32_t rc = kv_linear_dispatch_s(s, w_lm, p->d_h, p->d_logits, batch_n, s->vocab, s->dim, 0, 0);
        if (rc != 0) return rc;
        if (s->final_logit_softcap > 0.0f && g_train.fn_softcap_f32) {
            uint64_t vn = batch_n * s->vocab;
            float cap = s->final_logit_softcap;
            void* scp[3] = { &p->d_logits, &vn, &cap };
            kv_launch_1d_s(g_train.fn_softcap_f32, vn, scp, st);
        }
    }
    /* The next step reuses host page and position staging buffers. */
    CUresult sr = p_cuStreamSynchronize(st);
    if (sr != 0) return (int32_t)sr;
    if (logits_out) {
        CUresult dr = p_cuMemcpyDtoH_v2(logits_out, (CUdeviceptr)p->d_logits, (size_t)(batch_n * s->vocab * sizeof(float)));
        if (dr != 0) return (int32_t)dr;
    }
    for (uint64_t b = 0u; b < batch_n; ++b) p->h_slot_pos[slots[b]] += 1u;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_batch_decode_step(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, float* logits_out
) {
    if (!logits_out) return -1;
    return kv_paged_decode_step(pool_handle, tokens, slots, batch_n, logits_out);
}

MARROW_API void marrow_cuda_kv_batch_stats(uint64_t pool_handle, uint64_t* out_used, uint64_t* out_total) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (out_used) *out_used = p ? p->pages_used : 0u;
    if (out_total) *out_total = p ? p->total_pages : 0u;
}

/* Compute final-layer L2-normalized hidden state [dim] WITHOUT mutating session KV cache or pos. */
MARROW_API int32_t marrow_cuda_kv_forward_hidden(
    uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* hidden_out
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized || !tokens || !hidden_out || seq_q == 0u || seq_q > s->max_seq) return -1;
    uint64_t tmp_pool = 0u;
    int32_t prc = marrow_cuda_kv_batch_create(handle, 1u, seq_q + 1u, (seq_q + CUDA_KV_PAGE_TOKENS) / CUDA_KV_PAGE_TOKENS + 1u, &tmp_pool);
    if (prc != 0) return prc;
    CudaKvPagedPool* p = kv_get_paged(tmp_pool);
    CUstream st = kv_stream(s);
    uint64_t slot0 = 0u;
    float* h_dummy_logits = NULL;
    int32_t rc = 0;
    /* Run token-by-token through isolated tmp_pool so s->pos & s->k_cache/v_cache stay untouched. */
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    (void)qd;
    (void)h_dummy_logits;
    uint64_t one = 1u;
    for (uint64_t t = 0u; t < seq_q; ++t) {
        uint32_t tok = tokens[t];
        /* Allocate page if needed */
        uint64_t lblk = t / CUDA_KV_PAGE_TOKENS;
        int32_t* row = &p->h_block_table[0];
        if (row[lblk] < 0) {
            int32_t np = kv_paged_alloc_page(p);
            if (np < 0) { rc = -6; break; }
            row[lblk] = np;
        }
        uint32_t pos = (uint32_t)t;
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_block_table, row, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)), st);
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_slot_pos, &pos, sizeof(uint32_t), st);
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_tokens, &tok, sizeof(uint32_t), st);

        kv_launch_emb_buffers(s, p->d_tokens, p->d_x, one, st);
        float scale = 1.0f / sqrtf((float)s->head_dim);
        uint64_t qd_l = (s->q_dim > 0u) ? s->q_dim : s->dim;
        for (uint64_t l = 0u; l < s->depth; ++l) {
            uint64_t bw = 1u + l * 9u;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             p->d_x, s->weights[bw].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 1u], p->d_h, p->d_q_in, 1u, qd_l, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 2u], p->d_h, p->d_k_in, 1u, s->kv_dim, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 3u], p->d_h, p->d_v_in, 1u, s->kv_dim, s->dim, 0, 0);
            if (rc != 0) break;
            if (s->d_q_bias[l]) { void* bp[4] = { &p->d_q_in, &s->d_q_bias[l], &one, &qd_l }; kv_launch_1d_s(g_train.fn_add_row_bias, qd_l, bp, st); }
            if (s->d_k_bias[l]) { void* bp[4] = { &p->d_k_in, &s->d_k_bias[l], &one, &s->kv_dim }; kv_launch_1d_s(g_train.fn_add_row_bias, s->kv_dim, bp, st); }
            if (s->d_v_bias[l]) { void* bp[4] = { &p->d_v_in, &s->d_v_bias[l], &one, &s->kv_dim }; kv_launch_1d_s(g_train.fn_add_row_bias, s->kv_dim, bp, st); }
            if (s->d_q_norm[l]) kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_q_in, s->d_q_norm[l], p->d_q_in, p->d_rstd, s->heads, s->head_dim, s->eps, 128, st);
            if (s->d_k_norm[l]) kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_k_in, s->d_k_norm[l], p->d_k_in, p->d_rstd, s->kv_heads, s->head_dim, s->eps, 128, st);
            uint64_t rope_n = s->heads * (s->head_dim >> 1);
            uint64_t eff_win = 0u;
            if (s->sliding_window > 0u) {
                int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
                if (is_local) eff_win = s->sliding_window;
            }
            float softcap = s->attn_logit_softcap;
            if (p->kv_dtype == 1 && g_train.fn_e4_kv_paged_rope_f16 && g_train.fn_e4_kv_paged_sdpa_f16) {
                void* rp[15] = { &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_f16, rope_n, rp, st);
                void* ap[14] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f16, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
            } else if (p->kv_dtype == 2 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_i8 && g_train.fn_e4_kv_paged_sdpa_i8) {
                void* rq[8] = { &p->d_q_in, &p->d_q_rot, &p->d_slot_pos, &s->d_inv_freq, &one, &s->heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q, rope_n, rq, st);
                void* ri[14] = { &p->d_k_in, &p->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_i8, (unsigned int)s->kv_heads, 1, 1, 128, 1, 1, 0, st, ri, NULL);
                void* ap[16] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_i8, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
            } else {
                void* rp[15] = { &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_kv_paged_rope_append, rope_n, rp, st);
                if (g_train.fn_e4_kv_paged_sdpa_f32) {
                    void* ap[14] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f32, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
                } else {
                    void* ap[12] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale };
                    p_cuLaunchKernel(g_train.fn_kv_paged_gqa_sdpa, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
                }
            }
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 4u], p->d_attn_out, p->d_x, 1u, s->dim, qd_l, 1, 0);
            if (rc != 0) break;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_x, s->weights[bw + 5u].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 6u], p->d_h, p->d_gate, 1u, s->hidden, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 7u], p->d_h, p->d_up, 1u, s->hidden, s->dim, 0, 0);
            if (rc != 0) break;
            uint64_t sw_n = s->hidden;
            void* swp[4] = { &p->d_gate, &p->d_up, &p->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            else kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 8u], p->d_gate, p->d_x, 1u, s->dim, s->hidden, 1, 0);
            if (rc != 0) break;
        }
        if (rc != 0) break;
        p->h_slot_pos[slot0] = (uint32_t)(t + 1u);
    }
    if (rc == 0) {
        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         p->d_x, s->weights[s->n_weights - 2u].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
        p_cuStreamSynchronize(st);
        CUresult dr = p_cuMemcpyDtoH_v2(hidden_out, (CUdeviceptr)p->d_h, (size_t)(s->dim * sizeof(float)));
        if (dr != 0) rc = (int32_t)dr;
        else {
            double norm_sq = 0.0;
            for (uint64_t i = 0u; i < s->dim; ++i) norm_sq += (double)hidden_out[i] * (double)hidden_out[i];
            if (norm_sq > 1e-18) {
                float inv = (float)(1.0 / sqrt(norm_sq));
                for (uint64_t i = 0u; i < s->dim; ++i) hidden_out[i] *= inv;
            }
        }
    }
    marrow_cuda_kv_batch_close(tmp_pool);
    return rc;
}

static int32_t kv_session_needs_arch_path(const CudaKvSession* s) {
    if (!s) return 0;
    return (s->ffn_act != 0 || s->rmsnorm_unit_offset != 0 ||
            s->attn_logit_softcap > 0.0f || s->final_logit_softcap > 0.0f ||
            s->sliding_window > 0u) ? 1 : 0;
}

static uint64_t kv_get_or_create_arch_pool(uint64_t handle, const CudaKvSession* s) {
    if (handle == 0u || handle > (uint64_t)CUDA_KV_MAX_SESSIONS || !s) return 0u;
    uint64_t ph = g_pages.arch_pool[handle - 1u];
    if (ph != 0u && kv_get_paged(ph) != NULL) return ph;
    uint64_t total_pages = (s->max_seq + CUDA_KV_PAGE_TOKENS - 1u) / CUDA_KV_PAGE_TOKENS + 2u;
    int32_t rc = marrow_cuda_kv_batch_create(handle, 1u, s->max_seq, total_pages, &ph);
    if (rc != 0) return 0u;
    g_pages.arch_pool[handle - 1u] = ph;
    return ph;
}

MARROW_API int32_t marrow_cuda_kv_e4_forward_logits(
    uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* logits_out
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized || !tokens || !logits_out || seq_q == 0u) return -1;
    if (!kv_session_needs_arch_path(s)) {
        return marrow_cuda_kv_forward_logits(handle, tokens, seq_q, logits_out);
    }
    uint64_t ph = kv_get_or_create_arch_pool(handle, s);
    if (ph == 0u) return -4;
    CudaKvPagedPool* p = kv_get_paged(ph);
    if (!p) return -4;
    uint64_t slot0 = 0u;
    for (uint64_t i = 0u; i < seq_q; ++i) {
        float* output = (i + 1u == seq_q) ? logits_out : NULL;
        int32_t rc = kv_paged_decode_step(ph, &tokens[i], &slot0, 1u, output);
        if (rc != 0) return rc;
    }
    s->pos = (uint64_t)p->h_slot_pos[0];
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_e4_forward_greedy(
    uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_token
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized || !tokens || !out_token || seq_q == 0u) return -1;
    if (!kv_session_needs_arch_path(s)) {
        return marrow_cuda_kv_forward_greedy(handle, tokens, seq_q, out_token);
    }
    float* h_logits = (float*)malloc((size_t)(s->vocab * sizeof(float)));
    if (!h_logits) return -12;
    int32_t rc = marrow_cuda_kv_e4_forward_logits(handle, tokens, seq_q, h_logits);
    if (rc == 0) {
        uint32_t best_id = 0u;
        float best_val = h_logits[0];
        for (uint64_t v = 1u; v < s->vocab; ++v) {
            if (h_logits[v] > best_val) {
                best_val = h_logits[v];
                best_id = (uint32_t)v;
            }
        }
        *out_token = best_id;
    }
    free(h_logits);
    return rc;
}

MARROW_API int32_t marrow_cuda_kv_e4_decode_greedy_steps(
    uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t* out_tokens
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized || (!out_tokens && n_steps > 0u)) return -1;
    if (!kv_session_needs_arch_path(s)) {
        return marrow_cuda_kv_decode_greedy_steps(handle, first_token, n_steps, out_tokens);
    }
    uint32_t cur = first_token;
    for (uint64_t i = 0u; i < n_steps; ++i) {
        uint32_t nxt = 0u;
        int32_t rc = marrow_cuda_kv_e4_forward_greedy(handle, &cur, 1u, &nxt);
        if (rc != 0) return rc;
        out_tokens[i] = nxt;
        cur = nxt;
    }
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_e4_reset(uint64_t handle) {
    if (handle > 0u && handle <= (uint64_t)CUDA_KV_MAX_SESSIONS && g_pages.arch_pool[handle - 1u] != 0u) {
        marrow_cuda_kv_batch_reset_slot(g_pages.arch_pool[handle - 1u], 0u);
    }
    return marrow_cuda_kv_reset(handle);
}

MARROW_API int32_t marrow_cuda_kv_e4_truncate(uint64_t handle, uint64_t new_pos) {
    if (handle > 0u && handle <= (uint64_t)CUDA_KV_MAX_SESSIONS && g_pages.arch_pool[handle - 1u] != 0u) {
        CudaKvPagedPool* p = kv_get_paged(g_pages.arch_pool[handle - 1u]);
        if (p) {
            if (new_pos == 0u) {
                marrow_cuda_kv_batch_reset_slot(g_pages.arch_pool[handle - 1u], 0u);
            } else if (new_pos < (uint64_t)p->h_slot_pos[0]) {
                p->h_slot_pos[0] = (uint32_t)new_pos;
            }
        }
    }
    return marrow_cuda_kv_truncate(handle, new_pos);
}

MARROW_API void marrow_cuda_kv_e4_close(uint64_t handle) {
    if (handle > 0u && handle <= (uint64_t)CUDA_KV_MAX_SESSIONS && g_pages.arch_pool[handle - 1u] != 0u) {
        marrow_cuda_kv_batch_close(g_pages.arch_pool[handle - 1u]);
        g_pages.arch_pool[handle - 1u] = 0u;
    }
    marrow_cuda_kv_close(handle);
}

/* Match kv_run_prefill_hidden's cache dispatch. Never use its FP32 fallback
 * with a narrow cache if the corresponding kernels were unavailable. */
static int32_t kv_can_prefill_raw_hidden(const CudaKvSession* s) {
    if (kv_session_needs_arch_path(s)) return 0;
    if (s->kv_dtype == 1) {
        return s->d_inv_freq && g_train.fn_kv_rope_append_freq_f16 && g_train.fn_kv_gqa_sdpa_f16;
    }
    if (s->kv_dtype == 2) {
        return s->d_inv_freq && g_train.fn_kv_rope_append_freq_i8 && g_train.fn_kv_gqa_sdpa_i8;
    }
    return s->kv_dtype == 0;
}

/* Runs embedding + layers 0..s->depth-1 (NO final RMSNorm, NO LM head, NO L2-norm)
 * for tokens[0..seq_q-1], writing [seq_q, dim] raw hidden states into hidden_out.
 * Used for CPU-GPU hybrid layer offload (GPU prefix -> CPU tail). */
MARROW_API int32_t marrow_cuda_kv_e4_forward_raw_hidden(
    uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* hidden_out
) {
    CudaKvSession* s = kv_get_session(handle);
    if (!s || !s->finalized || !tokens || !hidden_out || seq_q == 0u) return -1;
    if (s->pos > s->max_seq || seq_q > s->max_seq - s->pos) return -5;
    if (kv_can_prefill_raw_hidden(s)) {
        /* Keep both prompt and single-token calls on the session's own cache.
         * The CPU tail consumes all hidden rows in one contiguous transfer. */
        uint64_t initial_pos = s->pos;
        int32_t rc = kv_run_prefill_hidden(s, tokens, seq_q);
        if (rc != 0) return rc;
        CUresult result = p_cuStreamSynchronize(kv_stream(s));
        if (result == 0) {
            result = p_cuMemcpyDtoH_v2(hidden_out, (CUdeviceptr)s->d_x, (size_t)(seq_q * s->dim * sizeof(float)));
        }
        if (result != 0) s->pos = initial_pos;
        return (int32_t)result;
    }
    uint64_t ph = kv_get_or_create_arch_pool(handle, s);
    if (ph == 0u) return -4;
    CudaKvPagedPool* p = kv_get_paged(ph);
    if (!p) return -4;
    CUstream st = kv_stream(s);
    uint64_t one = 1u;
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    float scale = 1.0f / sqrtf((float)s->head_dim);
    int32_t rc = 0;

    for (uint64_t t = 0u; t < seq_q; ++t) {
        uint32_t pos = p->h_slot_pos[0];
        if ((uint64_t)pos >= p->max_seq) return -5;
        uint64_t lblk = (uint64_t)(pos / CUDA_KV_PAGE_TOKENS);
        int32_t* row = &p->h_block_table[0];
        if (row[lblk] < 0) {
            int32_t np = kv_paged_alloc_page(p);
            if (np < 0) return -6;
            row[lblk] = np;
        }
        uint32_t tok = tokens[t];
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_block_table, row, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)), st);
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_slot_pos, &pos, sizeof(uint32_t), st);
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_tokens, &tok, sizeof(uint32_t), st);

        kv_launch_emb_buffers(s, p->d_tokens, p->d_x, one, st);

        for (uint64_t l = 0u; l < s->depth; ++l) {
            uint64_t bw = 1u + l * 9u;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             p->d_x, s->weights[bw].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 1u], p->d_h, p->d_q_in, 1u, qd, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 2u], p->d_h, p->d_k_in, 1u, s->kv_dim, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 3u], p->d_h, p->d_v_in, 1u, s->kv_dim, s->dim, 0, 0);
            if (rc != 0) return rc;
            if (s->d_q_bias[l]) { void* bp[4] = { &p->d_q_in, &s->d_q_bias[l], &one, &qd }; kv_launch_1d_s(g_train.fn_add_row_bias, qd, bp, st); }
            if (s->d_k_bias[l]) { void* bp[4] = { &p->d_k_in, &s->d_k_bias[l], &one, &s->kv_dim }; kv_launch_1d_s(g_train.fn_add_row_bias, s->kv_dim, bp, st); }
            if (s->d_v_bias[l]) { void* bp[4] = { &p->d_v_in, &s->d_v_bias[l], &one, &s->kv_dim }; kv_launch_1d_s(g_train.fn_add_row_bias, s->kv_dim, bp, st); }
            if (s->d_q_norm[l]) kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_q_in, s->d_q_norm[l], p->d_q_in, p->d_rstd, s->heads, s->head_dim, s->eps, 128, st);
            if (s->d_k_norm[l]) kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_k_in, s->d_k_norm[l], p->d_k_in, p->d_rstd, s->kv_heads, s->head_dim, s->eps, 128, st);
            uint64_t rope_n = s->heads * (s->head_dim >> 1);
            uint64_t eff_win = 0u;
            if (s->sliding_window > 0u) {
                int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
                if (is_local) eff_win = s->sliding_window;
            }
            float softcap = s->attn_logit_softcap;
            if (p->kv_dtype == 1 && g_train.fn_e4_kv_paged_rope_f16 && g_train.fn_e4_kv_paged_sdpa_f16) {
                void* rp[15] = { &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_f16, rope_n, rp, st);
                void* ap[14] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f16, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
            } else if (p->kv_dtype == 2 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_i8 && g_train.fn_e4_kv_paged_sdpa_i8) {
                void* rq[8] = { &p->d_q_in, &p->d_q_rot, &p->d_slot_pos, &s->d_inv_freq, &one, &s->heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q, rope_n, rq, st);
                void* ri[14] = { &p->d_k_in, &p->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_i8, (unsigned int)s->kv_heads, 1, 1, 128, 1, 1, 0, st, ri, NULL);
                void* ap[16] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_i8, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
            } else {
                void* rp[15] = { &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_kv_paged_rope_append, rope_n, rp, st);
                if (g_train.fn_e4_kv_paged_sdpa_f32) {
                    void* ap[14] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f32, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
                } else {
                    void* ap[12] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale };
                    p_cuLaunchKernel(g_train.fn_kv_paged_gqa_sdpa, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
                }
            }
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 4u], p->d_attn_out, p->d_x, 1u, s->dim, qd, 1, 0);
            if (rc != 0) return rc;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_x, s->weights[bw + 5u].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 6u], p->d_h, p->d_gate, 1u, s->hidden, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 7u], p->d_h, p->d_up, 1u, s->hidden, s->dim, 0, 0);
            if (rc != 0) return rc;
            uint64_t sw_n = s->hidden;
            void* swp[4] = { &p->d_gate, &p->d_up, &p->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            else kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 8u], p->d_gate, p->d_x, 1u, s->dim, s->hidden, 1, 0);
            if (rc != 0) return rc;
        }
        p_cuStreamSynchronize(st);
        CUresult dr = p_cuMemcpyDtoH_v2(hidden_out + t * s->dim, (CUdeviceptr)p->d_x, (size_t)(s->dim * sizeof(float)));
        if (dr != 0) return (int32_t)dr;
        p->h_slot_pos[0] = pos + 1u;
        s->pos = (uint64_t)p->h_slot_pos[0];
    }
    return 0;
}

#endif
