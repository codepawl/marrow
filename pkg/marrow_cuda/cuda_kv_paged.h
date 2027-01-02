/* Paged KV-cache batched decode pool (PAGE_TOKENS=16, max_batch=32) with F32/FP16/INT8 KV,
 * modern arch flags (GeGLU, unit-offset RMSNorm, attn/final softcap, SWA), and hidden-state embeddings.
 */
#ifndef MARROW_CUDA_KV_PAGED_H
#define MARROW_CUDA_KV_PAGED_H

#define CUDA_KV_PAGE_TOKENS 16u
#define CUDA_KV_MAX_BATCH 32u
#define CUDA_KV_MAX_PAGED_POOLS 16
#define CUDA_KV_MAX_LORA_ADAPTERS 8
#define CUDA_KV_LORA_PROJS 7u

typedef struct {
    uint64_t d_a;    /* [rank, in_dim] F32 */
    uint64_t d_b;    /* [out_dim, rank] F32, pre-scaled by lora_alpha / rank */
    uint64_t rank;
    uint64_t in_dim;
    uint64_t out_dim;
} CudaKvLoraProj;

typedef struct {
    uint64_t a16;
    uint64_t b16;
    uint64_t q8;
    uint64_t row;
} CudaKvGraphPtrs;

typedef struct {
    int32_t active;
    int32_t kv_dtype; /* 0=F32, 1=FP16, 2=INT8, 3=Q4_0 */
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
    uint64_t d_out_tokens;
    uint32_t* h_tokens_pin;
    uint32_t* h_out_pin;
    int32_t* h_tbl_pin;
    uint32_t* h_pos_pin;
    CUgraphExec graph_logits[CUDA_KV_MAX_BATCH + 1];
    CUgraphExec graph_greedy[CUDA_KV_MAX_BATCH + 1];
    CudaKvGraphPtrs graph_logits_ptrs[CUDA_KV_MAX_BATCH + 1];
    CudaKvGraphPtrs graph_greedy_ptrs[CUDA_KV_MAX_BATCH + 1];
    uint8_t warmed_logits[CUDA_KV_MAX_BATCH + 1];
    uint8_t warmed_greedy[CUDA_KV_MAX_BATCH + 1];
    uint8_t graph_logits_failed[CUDA_KV_MAX_BATCH + 1];
    uint8_t graph_greedy_failed[CUDA_KV_MAX_BATCH + 1];
    int32_t slot_lora[CUDA_KV_MAX_BATCH];
    CudaKvLoraProj* lora_projs; /* lazy [CUDA_KV_MAX_LORA_ADAPTERS * depth * 7] */
    uint64_t d_lora_tmp;
    uint64_t lora_tmp_bytes;
} CudaKvPagedPool;

typedef struct {
    uint64_t arch_pool[CUDA_KV_MAX_SESSIONS];
    uint64_t embed_pool[CUDA_KV_MAX_SESSIONS];
    CudaKvPagedPool paged[CUDA_KV_MAX_PAGED_POOLS];
} MarrowPaged;
static MarrowPaged g_pages_devices[MARROW_CUDA_MAX_DEVICES];
#define g_pages (g_pages_devices[g_active_dev_idx])

static CudaKvPagedPool* kv_get_paged(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)CUDA_KV_MAX_PAGED_POOLS) return NULL;
    CudaKvPagedPool* p = &g_pages.paged[handle - 1u];
    return p->active ? p : NULL;
}

static uint64_t kv_paged_page_bytes(const CudaKvPagedPool* p) {
    uint64_t toks = p->kv_heads * CUDA_KV_PAGE_TOKENS;
    if (p->kv_dtype == 1) return toks * p->head_dim * 2u;
    if (p->kv_dtype == 2) return toks * p->head_dim;
    if (p->kv_dtype == 3) return toks * (p->head_dim >> 1);
    return toks * p->head_dim * 4u;
}

static uint64_t kv_paged_scale_page_bytes(const CudaKvPagedPool* p) {
    uint64_t toks = p->kv_heads * CUDA_KV_PAGE_TOKENS;
    if (p->kv_dtype == 2) return toks * sizeof(float);
    if (p->kv_dtype == 3) return toks * (p->head_dim >> 5) * sizeof(float);
    return 0u;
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
    p->slot_lora[slot] = -1;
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
    if (p->d_out_tokens) marrow_cuda_train_free(p->d_out_tokens);
    if (p->h_tokens_pin && p_cuMemFreeHost) p_cuMemFreeHost(p->h_tokens_pin);
    if (p->h_out_pin && p_cuMemFreeHost) p_cuMemFreeHost(p->h_out_pin);
    if (p->h_tbl_pin && p_cuMemFreeHost) p_cuMemFreeHost(p->h_tbl_pin);
    if (p->h_pos_pin && p_cuMemFreeHost) p_cuMemFreeHost(p->h_pos_pin);
    if (p_cuGraphExecDestroy) {
        for (uint64_t i = 0u; i <= CUDA_KV_MAX_BATCH; ++i) {
            if (p->graph_logits[i]) p_cuGraphExecDestroy(p->graph_logits[i]);
            if (p->graph_greedy[i]) p_cuGraphExecDestroy(p->graph_greedy[i]);
        }
    }
    if (p->lora_projs) {
        uint64_t total_lora = (uint64_t)CUDA_KV_MAX_LORA_ADAPTERS * p->depth * CUDA_KV_LORA_PROJS;
        for (uint64_t i = 0u; i < total_lora; ++i) {
            if (p->lora_projs[i].d_a) marrow_cuda_train_free(p->lora_projs[i].d_a);
            if (p->lora_projs[i].d_b) marrow_cuda_train_free(p->lora_projs[i].d_b);
        }
        free(p->lora_projs);
    }
    if (p->d_lora_tmp) marrow_cuda_train_free(p->d_lora_tmp);
    memset(p, 0, sizeof(CudaKvPagedPool));
}

static void kv_paged_apply_lora_rows(
    CudaKvPagedPool* p, int32_t adapter_id, uint64_t layer, uint64_t proj_kind,
    uint64_t d_in, uint64_t d_out, uint64_t rows, CUstream st
) {
    if (!p->lora_projs || !g_train.fn_gemv_f32 || adapter_id < 0 || adapter_id >= CUDA_KV_MAX_LORA_ADAPTERS || rows == 0u) return;
    if (layer >= p->depth || proj_kind >= CUDA_KV_LORA_PROJS) return;
    uint64_t idx = ((uint64_t)adapter_id * p->depth + layer) * CUDA_KV_LORA_PROJS + proj_kind;
    const CudaKvLoraProj* lp = &p->lora_projs[idx];
    if (!lp->d_a || !lp->d_b || lp->rank == 0u) return;
    uint64_t need = rows * lp->rank * sizeof(float);
    if (!p->d_lora_tmp || need > p->lora_tmp_bytes) return;
    int32_t add0 = 0, add1 = 1;
    uint64_t da = lp->d_a, db = lp->d_b, tmp = p->d_lora_tmp;
    uint64_t r = lp->rank, id = lp->in_dim, od = lp->out_dim;
    void* p0[6] = { &d_in, &da, &tmp, &r, &id, &add0 };
    p_cuLaunchKernel(g_train.fn_gemv_f32, (unsigned int)((r + 7u) / 8u), (unsigned int)rows, 1, 128, 1, 1, 0, st, p0, NULL);
    void* p1[6] = { &tmp, &db, &d_out, &od, &r, &add1 };
    p_cuLaunchKernel(g_train.fn_gemv_f32, (unsigned int)((od + 7u) / 8u), (unsigned int)rows, 1, 128, 1, 1, 0, st, p1, NULL);
}

static void kv_paged_apply_lora_batch(
    CudaKvPagedPool* p, const uint64_t* slots, uint64_t batch_n,
    uint64_t layer, uint64_t proj_kind, uint64_t d_in, uint64_t d_out, uint64_t in_dim, uint64_t out_dim, CUstream st
) {
    if (!p->lora_projs || !slots) return;
    for (uint64_t b = 0u; b < batch_n; ++b) {
        int32_t aid = p->slot_lora[slots[b]];
        if (aid >= 0) {
            kv_paged_apply_lora_rows(p, aid, layer, proj_kind,
                d_in + b * in_dim * sizeof(float),
                d_out + b * out_dim * sizeof(float), 1u, st);
        }
    }
}

MARROW_API int32_t marrow_cuda_kv_batch_lora_register(
    uint64_t pool_handle, int32_t adapter_id, uint64_t layer_idx, int32_t proj_kind,
    uint64_t rank, uint64_t in_dim, uint64_t out_dim, float scale, const float* h_a, const float* h_b
) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || !h_a || !h_b || adapter_id < 0 || adapter_id >= CUDA_KV_MAX_LORA_ADAPTERS) return -1;
    if (layer_idx >= p->depth || proj_kind < 0 || (uint64_t)proj_kind >= CUDA_KV_LORA_PROJS) return -2;
    if (rank == 0u || in_dim == 0u || out_dim == 0u) return -3;
    if (!p->lora_projs) {
        uint64_t total_lora = (uint64_t)CUDA_KV_MAX_LORA_ADAPTERS * p->depth * CUDA_KV_LORA_PROJS;
        p->lora_projs = (CudaKvLoraProj*)calloc((size_t)total_lora, sizeof(CudaKvLoraProj));
        if (!p->lora_projs) return -4;
    }
    uint64_t max_rows = (p->max_seq > 512u) ? 512u : p->max_seq;
    if (p->max_batch > max_rows) max_rows = p->max_batch;
    uint64_t need_tmp = max_rows * rank * sizeof(float);
    if (need_tmp > p->lora_tmp_bytes) {
        uint64_t new_tmp = 0u;
        if (marrow_cuda_train_alloc(need_tmp, &new_tmp) != 0) return -5;
        if (p->d_lora_tmp) marrow_cuda_train_free(p->d_lora_tmp);
        p->d_lora_tmp = new_tmp;
        p->lora_tmp_bytes = need_tmp;
    }
    uint64_t a_bytes = rank * in_dim * sizeof(float);
    uint64_t b_elems = out_dim * rank;
    uint64_t b_bytes = b_elems * sizeof(float);
    uint64_t d_a = 0u, d_b = 0u;
    if (marrow_cuda_train_alloc(a_bytes, &d_a) != 0) return -5;
    if (marrow_cuda_train_alloc(b_bytes, &d_b) != 0) { marrow_cuda_train_free(d_a); return -5; }
    float* b_scaled = (float*)malloc((size_t)b_bytes);
    if (!b_scaled) { marrow_cuda_train_free(d_a); marrow_cuda_train_free(d_b); return -4; }
    for (uint64_t i = 0u; i < b_elems; ++i) b_scaled[i] = h_b[i] * scale;
    CUresult ra = p_cuMemcpyHtoD_v2((CUdeviceptr)d_a, h_a, (size_t)a_bytes);
    CUresult rb = p_cuMemcpyHtoD_v2((CUdeviceptr)d_b, b_scaled, (size_t)b_bytes);
    free(b_scaled);
    if (ra != 0 || rb != 0) { marrow_cuda_train_free(d_a); marrow_cuda_train_free(d_b); return -6; }
    uint64_t idx = ((uint64_t)adapter_id * p->depth + layer_idx) * CUDA_KV_LORA_PROJS + (uint64_t)proj_kind;
    if (p->lora_projs[idx].d_a) marrow_cuda_train_free(p->lora_projs[idx].d_a);
    if (p->lora_projs[idx].d_b) marrow_cuda_train_free(p->lora_projs[idx].d_b);
    p->lora_projs[idx].d_a = d_a;
    p->lora_projs[idx].d_b = d_b;
    p->lora_projs[idx].rank = rank;
    p->lora_projs[idx].in_dim = in_dim;
    p->lora_projs[idx].out_dim = out_dim;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_batch_set_slot_lora(uint64_t pool_handle, uint64_t slot, int32_t adapter_id) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || slot >= p->max_batch) return -1;
    if (adapter_id < -1 || adapter_id >= CUDA_KV_MAX_LORA_ADAPTERS) return -2;
    p->slot_lora[slot] = adapter_id;
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_batch_create(
    uint64_t session_handle, uint64_t max_batch, uint64_t max_seq, uint64_t total_pages, uint64_t* out_pool
) {
    CudaKvSession* s = kv_get_session(session_handle);
    if (!s || !s->finalized || !out_pool) return -1;
    if (!g_train.fn_e4_kv_paged_sdpa_f32 && (!g_train.fn_kv_paged_rope_append || !g_train.fn_kv_paged_gqa_sdpa)) return -1;
    if (max_batch == 0u || max_batch > CUDA_KV_MAX_BATCH || max_seq == 0u || max_seq > 32768u) return -2;
    uint64_t max_blocks = (max_seq + CUDA_KV_PAGE_TOKENS - 1u) / CUDA_KV_PAGE_TOKENS;
    int32_t idx = -1;
    for (int32_t i = 0; i < CUDA_KV_MAX_PAGED_POOLS; ++i) {
        if (!g_pages.paged[i].active) { idx = i; break; }
    }
    if (idx < 0) return -3;
    CudaKvPagedPool* p = &g_pages.paged[idx];
    memset(p, 0, sizeof(CudaKvPagedPool));
    p->active = 1;
    for (uint64_t si = 0u; si < CUDA_KV_MAX_BATCH; ++si) p->slot_lora[si] = -1;
    p->session_handle = session_handle;
    p->max_batch = max_batch;
    p->max_seq = max_seq;
    p->max_blocks_per_seq = max_blocks;
    p->depth = s->depth;
    p->kv_heads = s->kv_heads;
    p->head_dim = s->head_dim;

    /* Select KV dtype matching session when E4 kernels are available. */
    int32_t eff_dt = 0;
    if (s->kv_dtype == 1 && g_train.fn_e4_kv_paged_rope_f16 && g_train.fn_e4_kv_paged_sdpa_f16) eff_dt = 1;
    else if (s->kv_dtype == 3 && s->head_dim <= 256u && (s->head_dim & 31u) == 0u &&
             g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_q4 && g_train.fn_e4_kv_paged_sdpa_q4) eff_dt = 3;
    else if ((s->kv_dtype == 2 || s->kv_dtype == 3) && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_i8 && g_train.fn_e4_kv_paged_sdpa_i8) eff_dt = 2;
    else if (s->kv_dtype == 3 && g_train.fn_e4_kv_paged_rope_f16 && g_train.fn_e4_kv_paged_sdpa_f16) eff_dt = 1;
    p->kv_dtype = eff_dt;

    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    uint64_t rstd_rows = max_batch * ((s->heads > 1u) ? s->heads : 1u);
    uint64_t dp4a_m = (max_batch <= 32u) ? max_batch : 32u;
    uint64_t row_m = (max_batch <= 16u) ? max_batch : 16u;
    uint64_t max_k = s->dim;
    if (s->hidden > max_k) max_k = s->hidden;
    if (qd > max_k) max_k = qd;
    uint64_t max_layer_n = s->dim;
    if (s->hidden > max_layer_n) max_layer_n = s->hidden;
    if (qd > max_layer_n) max_layer_n = qd;
    uint64_t need_q8 = (max_k >= 32u) ? (dp4a_m * (max_k >> 5) * 48u) : 0u;
    uint64_t need_row = (max_layer_n > 0u) ? (row_m * max_layer_n * sizeof(float)) : 0u;
    uint64_t need_a16 = 0u;
    uint64_t need_b16 = 0u;
    if (max_batch > 16u) {
        need_a16 = max_batch * max_k * 2u;
        uint64_t max_layer_nb = qd * s->dim;
        if (s->hidden * s->dim > max_layer_nb) max_layer_nb = s->hidden * s->dim;
        if (s->dim * s->hidden > max_layer_nb) max_layer_nb = s->dim * s->hidden;
        if (s->kv_dim * s->dim > max_layer_nb) max_layer_nb = s->kv_dim * s->dim;
        if (s->dim * qd > max_layer_nb) max_layer_nb = s->dim * qd;
        need_b16 = max_layer_nb * 2u;
    }

    if (total_pages == 0u) {
        uint64_t want_pages = max_batch * max_blocks;
        total_pages = want_pages;
        uint64_t per_page_bytes = s->depth * (2u * kv_paged_page_bytes(p) + 2u * kv_paged_scale_page_bytes(p));
        uint64_t fixed_bytes =
            max_batch * max_blocks * sizeof(int32_t) +
            max_batch * sizeof(uint32_t) +
            max_batch * sizeof(uint32_t) +
            max_batch * s->dim * sizeof(float) +
            max_batch * s->dim * sizeof(float) +
            rstd_rows * sizeof(float) +
            max_batch * qd * sizeof(float) +
            max_batch * s->kv_dim * sizeof(float) +
            max_batch * s->kv_dim * sizeof(float) +
            max_batch * qd * sizeof(float) +
            max_batch * qd * sizeof(float) +
            max_batch * s->hidden * sizeof(float) +
            max_batch * s->hidden * sizeof(float) +
            max_batch * s->vocab * sizeof(float) +
            max_batch * sizeof(uint32_t);
        if (need_q8 > (uint64_t)s->q8_1_bytes) fixed_bytes += need_q8;
        if (need_row > (uint64_t)s->row_tmp_bytes) fixed_bytes += need_row;
        if (need_a16 > (uint64_t)s->a16_bytes) fixed_bytes += need_a16;
        if (need_b16 > (uint64_t)s->b16_bytes) fixed_bytes += need_b16;
        size_t free_b = 0u, total_b = 0u;
        if (per_page_bytes > 0u && p_cuMemGetInfo_v2 && p_cuMemGetInfo_v2(&free_b, &total_b) == 0) {
            size_t headroom = free_b / 10u;
            size_t min_headroom = 256u * 1024u * 1024u;
            if (total_b >= 1024u * 1024u * 1024u && headroom < min_headroom) headroom = min_headroom;
            if ((uint64_t)free_b <= fixed_bytes + (uint64_t)headroom) {
                p->active = 0;
                return -5;
            }
            uint64_t fit_pages = ((uint64_t)free_b - fixed_bytes - (uint64_t)headroom) / per_page_bytes;
            if (fit_pages < 16u) {
                p->active = 0;
                return -5;
            }
            if (fit_pages < want_pages) {
                total_pages = fit_pages;
                fprintf(
                    stderr,
                    "marrow_cuda: auto-budgeted paged KV pages %llu -> %llu (free %llu MiB, headroom %llu MiB, fixed %llu MiB)\n",
                    (unsigned long long)want_pages,
                    (unsigned long long)fit_pages,
                    (unsigned long long)(free_b >> 20),
                    (unsigned long long)(headroom >> 20),
                    (unsigned long long)(fixed_bytes >> 20)
                );
            }
        }
    }
    p->total_pages = total_pages;

    int32_t has_scales = (eff_dt == 2 || eff_dt == 3);
    p->k_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
    p->v_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
    if (has_scales) {
        p->k_scale_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
        p->v_scale_pool = (uint64_t*)calloc((size_t)s->depth, sizeof(uint64_t));
    }
    p->h_block_table = (int32_t*)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
    p->h_slot_pos = (uint32_t*)calloc((size_t)max_batch, sizeof(uint32_t));
    p->h_page_refcount = (uint32_t*)calloc((size_t)total_pages, sizeof(uint32_t));
    p->h_tbl_tmp = (int32_t*)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
    p->h_pos_tmp = (uint32_t*)calloc((size_t)max_batch, sizeof(uint32_t));
    if (!p->k_pool || !p->v_pool || !p->h_block_table || !p->h_slot_pos || !p->h_page_refcount || !p->h_tbl_tmp || !p->h_pos_tmp ||
        (has_scales && (!p->k_scale_pool || !p->v_scale_pool))) {
        marrow_cuda_kv_batch_close((uint64_t)(idx + 1));
        return -4;
    }
    for (uint64_t i = 0u; i < max_batch * max_blocks; ++i) p->h_block_table[i] = -1;

    uint64_t layer_bytes = total_pages * kv_paged_page_bytes(p);
    uint64_t layer_scale_bytes = total_pages * kv_paged_scale_page_bytes(p);
    int32_t rc = 0;
    for (uint64_t l = 0u; l < s->depth; ++l) {
        rc |= marrow_cuda_train_alloc(layer_bytes, &p->k_pool[l]);
        rc |= marrow_cuda_train_alloc(layer_bytes, &p->v_pool[l]);
        if (has_scales) {
            rc |= marrow_cuda_train_alloc(layer_scale_bytes, &p->k_scale_pool[l]);
            rc |= marrow_cuda_train_alloc(layer_scale_bytes, &p->v_scale_pool[l]);
        }
    }
    rc |= marrow_cuda_train_alloc(max_batch * max_blocks * sizeof(int32_t), &p->d_block_table);
    rc |= marrow_cuda_train_alloc(max_batch * sizeof(uint32_t), &p->d_slot_pos);
    rc |= marrow_cuda_train_alloc(max_batch * sizeof(uint32_t), &p->d_tokens);
    rc |= marrow_cuda_train_alloc(max_batch * s->dim * sizeof(float), &p->d_x);
    rc |= marrow_cuda_train_alloc(max_batch * s->dim * sizeof(float), &p->d_h);
    rc |= marrow_cuda_train_alloc(rstd_rows * sizeof(float), &p->d_rstd);
    rc |= marrow_cuda_train_alloc(max_batch * qd * sizeof(float), &p->d_q_in);
    rc |= marrow_cuda_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_k_in);
    rc |= marrow_cuda_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_v_in);
    rc |= marrow_cuda_train_alloc(max_batch * qd * sizeof(float), &p->d_q_rot);
    rc |= marrow_cuda_train_alloc(max_batch * qd * sizeof(float), &p->d_attn_out);
    rc |= marrow_cuda_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_gate);
    rc |= marrow_cuda_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_up);
    rc |= marrow_cuda_train_alloc(max_batch * s->vocab * sizeof(float), &p->d_logits);
    rc |= marrow_cuda_train_alloc(max_batch * sizeof(uint32_t), &p->d_out_tokens);
    /* Pre-allocate dp4a scratch buffers for max_batch so paged CUDA Graph capture never reallocates. */
    if (need_q8 > 0u) {
        rc |= kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, (size_t)need_q8);
    }
    if (need_row > 0u) {
        rc |= kv_ensure_tmp_s(&s->d_row_tmp, &s->row_tmp_bytes, (size_t)need_row);
    }
    if (need_a16 > 0u) {
        rc |= kv_ensure_tmp_s(&s->d_a16, &s->a16_bytes, (size_t)need_a16);
    }
    if (need_b16 > 0u) {
        rc |= kv_ensure_tmp_s(&s->d_b16, &s->b16_bytes, (size_t)need_b16);
    }
    if (p_cuMemHostAlloc) {
        void* pt = NULL;
        if (p_cuMemHostAlloc(&pt, (size_t)(max_batch * sizeof(uint32_t)), 0u) == 0) p->h_tokens_pin = (uint32_t*)pt;
        pt = NULL;
        if (p_cuMemHostAlloc(&pt, (size_t)(max_batch * sizeof(uint32_t)), 0u) == 0) p->h_out_pin = (uint32_t*)pt;
        pt = NULL;
        if (p_cuMemHostAlloc(&pt, (size_t)(max_batch * max_blocks * sizeof(int32_t)), 0u) == 0) p->h_tbl_pin = (int32_t*)pt;
        pt = NULL;
        if (p_cuMemHostAlloc(&pt, (size_t)(max_batch * sizeof(uint32_t)), 0u) == 0) p->h_pos_pin = (uint32_t*)pt;
    }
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

static void kv_paged_maybe_scale_emb(const CudaKvSession* s, uint64_t d_x, uint64_t rows, CUstream st) {
    if (s->rmsnorm_unit_offset && g_train.fn_scale) {
        uint64_t n = rows * s->dim;
        float sc = sqrtf((float)s->dim);
        void* sp[4] = { &d_x, &d_x, &sc, &n };
        kv_launch_1d_s(g_train.fn_scale, n, sp, st);
    }
}

static int32_t kv_paged_residual_proj_lora(
    CudaKvPagedPool* p, const uint64_t* slots, uint64_t layer, uint64_t proj_kind,
    CudaKvSession* s, const CudaKvWeight* w, uint64_t d_in, uint64_t d_x, uint64_t d_scratch,
    uint64_t d_rstd, uint64_t post_norm, uint64_t rows, uint64_t n, uint64_t k, CUstream st
) {
    if (post_norm && g_train.fn_add_inplace) {
        int32_t rc = kv_linear_dispatch_s(s, w, d_in, d_scratch, rows, n, k, 0, 0);
        if (rc != 0) return rc;
        if (slots && p->lora_projs) kv_paged_apply_lora_batch(p, slots, rows, layer, proj_kind, d_in, d_scratch, k, n, st);
        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         d_scratch, post_norm, d_scratch, d_rstd, rows, n, s->eps, 256, st);
        uint64_t total = rows * n;
        void* ap[3] = { &d_x, &d_scratch, &total };
        kv_launch_1d_s(g_train.fn_add_inplace, total, ap, st);
        return 0;
    }
    int32_t rc = kv_linear_dispatch_s(s, w, d_in, d_x, rows, n, k, 1, 0);
    if (rc == 0 && slots && p->lora_projs) kv_paged_apply_lora_batch(p, slots, rows, layer, proj_kind, d_in, d_x, k, n, st);
    return rc;
}

static int32_t kv_paged_residual_proj(
    CudaKvSession* s, const CudaKvWeight* w, uint64_t d_in, uint64_t d_x, uint64_t d_scratch,
    uint64_t d_rstd, uint64_t post_norm, uint64_t rows, uint64_t n, uint64_t k, CUstream st
) {
    if (post_norm && g_train.fn_add_inplace) {
        int32_t rc = kv_linear_dispatch_s(s, w, d_in, d_scratch, rows, n, k, 0, 0);
        if (rc != 0) return rc;
        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         d_scratch, post_norm, d_scratch, d_rstd, rows, n, s->eps, 256, st);
        uint64_t total = rows * n;
        void* ap[3] = { &d_x, &d_scratch, &total };
        kv_launch_1d_s(g_train.fn_add_inplace, total, ap, st);
        return 0;
    }
    return kv_linear_dispatch_s(s, w, d_in, d_x, rows, n, k, 1, 0);
}

/* Return 1 when weight kind k0 guaranteed populated the same activation cache (a16 or q8_1)
 * that weight kind k1 consumes for (seq_q, k_dim). Supports kinds 1..7 and 9. */
static int32_t kv_paged_can_reuse_act(int32_t k0, int32_t k1, uint64_t seq_q, uint64_t k_dim) {
    if (k0 >= 4 && k0 <= 7 && k1 >= 4 && k1 <= 7) {
        if (seq_q <= 16u) return 1;
        return (k_dim >= 16u);
    }
    int32_t p0 = 0;
    if (k0 == 1) p0 = (seq_q >= 4u && k_dim >= 16u);
    else if (k0 == 2) p0 = ((seq_q >= 2u && seq_q <= 32u && (k_dim & 31u) == 0u && g_train.fn_gemm_q8_w8a16 != NULL) ||
                            (seq_q >= 4u && k_dim >= 16u && (k_dim & 3u) == 0u && g_train.fn_deq_q8_f16_v4 != NULL));
    else if (k0 == 3) p0 = (seq_q >= 2u && k_dim >= 16u && (k_dim & 7u) == 0u && g_train.fn_deq_q4_f16_v8 != NULL);
    else if (k0 >= 4 && k0 <= 7) p0 = (seq_q >= 17u && k_dim >= 16u);
    else if (k0 == 9) p0 = (seq_q >= 2u && k_dim >= 16u && (k_dim & 255u) == 0u);
    if (!p0) return 0;
    int32_t p1 = 0;
    if (k1 == 1) p1 = (seq_q >= 4u && k_dim >= 16u);
    else if (k1 == 2) p1 = ((seq_q >= 2u && seq_q <= 32u && (k_dim & 31u) == 0u && g_train.fn_gemm_q8_w8a16 != NULL) ||
                            (seq_q >= 4u && k_dim >= 16u && (k_dim & 3u) == 0u && g_train.fn_deq_q8_f16_v4 != NULL));
    else if (k1 == 3) p1 = (seq_q >= 2u && k_dim >= 16u && (k_dim & 7u) == 0u && g_train.fn_deq_q4_f16_v8 != NULL);
    else if (k1 >= 4 && k1 <= 7) p1 = (seq_q >= 17u && k_dim >= 16u);
    else if (k1 == 9) p1 = (seq_q >= 2u && k_dim >= 16u && (k_dim & 255u) == 0u);
    return p1;
}

/* Pre-validate every batch slot and page capacity before mutating h_block_table / h_page_refcount. */
static int32_t kv_paged_prevalidate_batch_pages(const CudaKvPagedPool* p, const uint64_t* slots, uint64_t batch_n) {
    uint64_t need_pages = 0u;
    int32_t cow_pages[CUDA_KV_MAX_BATCH];
    uint64_t cow_count = 0u;
    for (uint64_t b = 0u; b < batch_n; ++b) {
        uint64_t sl = slots[b];
        if (sl >= p->max_batch) return -4;
        uint32_t pos = p->h_slot_pos[sl];
        if ((uint64_t)pos >= p->max_seq) return -5;
        uint64_t lblk = (uint64_t)(pos / CUDA_KV_PAGE_TOKENS);
        if (lblk >= p->max_blocks_per_seq) return -5;
        int32_t cur_p = p->h_block_table[sl * p->max_blocks_per_seq + lblk];
        if (cur_p < 0) {
            int dup_slot = 0;
            for (uint64_t k = 0u; k < b; ++k) {
                if (slots[k] == sl) { dup_slot = 1; break; }
            }
            if (!dup_slot) need_pages += 1u;
        } else if ((uint64_t)cur_p < p->total_pages && p->h_page_refcount[cur_p] > 1u) {
            int dup_slot = 0;
            for (uint64_t k = 0u; k < b; ++k) {
                if (slots[k] == sl) { dup_slot = 1; break; }
            }
            if (!dup_slot) {
                uint32_t prior_splits = 0u;
                for (uint64_t c = 0u; c < cow_count; ++c) {
                    if (cow_pages[c] == cur_p) prior_splits += 1u;
                }
                if (p->h_page_refcount[cur_p] > prior_splits + 1u) {
                    cow_pages[cow_count++] = cur_p;
                    need_pages += 1u;
                }
            }
        }
    }
    uint64_t free_pages = (p->total_pages >= p->pages_used) ? (p->total_pages - p->pages_used) : 0u;
    if (need_pages > free_pages) return -6;
    return 0;
}

static int32_t kv_paged_quantize_vector(CudaKvSession* s, uint64_t x, CUstream st) {
    int32_t blocks = (int32_t)(s->dim >> 5);
    if (kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, (size_t)blocks * 48u) != 0) return -28;
    void* qp[3] = { &x, &s->d_q8_1, &blocks };
    return p_cuLaunchKernel(g_decode.fn_quantize_q8_1, (blocks + 7) / 8, 1, 1, 256, 1, 1, 0, st, qp, NULL) ? -28 : 0;
}

static int32_t kv_paged_launch_forward_ex(
    CudaKvPagedPool* p, CudaKvSession* s, const uint64_t* slots, uint64_t batch_n, int32_t want_logits, int32_t want_argmax, CUstream st
) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    s->q8_last_x = 0u;
    kv_launch_emb_buffers(s, p->d_tokens, p->d_x, batch_n, st);
    kv_paged_maybe_scale_emb(s, p->d_x, batch_n, st);

    float scale = 1.0f / sqrtf((float)s->head_dim);
    for (uint64_t l = 0u; l < s->depth; ++l) {
        uint64_t base_w = 1u + l * 9u;
        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         p->d_x, s->weights[base_w].d_f32, p->d_h, p->d_rstd, batch_n, s->dim, s->eps, 256, st);

        const CudaKvWeight* qkv = &s->weights[base_w + 1u];
        int32_t rc = 0;
        if (batch_n == 1u && (s->dim & 31u) == 0u && qkv[0].kind == 7 && qkv[1].kind == 7 &&
            qkv[2].kind == 7 && qkv[0].d_q && qkv[1].d_q && qkv[2].d_q &&
            g_decode.fn_q8_grouped_qkv && g_decode.fn_quantize_q8_1) {
            if (kv_paged_quantize_vector(s, p->d_h, st) != 0) return -28;
            int nq = (int)qd, nk = (int)s->kv_dim, cols = (int)s->dim;
            uint64_t q = qkv[0].d_q, k = qkv[1].d_q, v = qkv[2].d_q;
            void* args[] = { &q, &k, &v, &s->d_q8_1, &p->d_q_in, &p->d_k_in, &p->d_v_in, &nq, &nk, &cols };
            if (p_cuLaunchKernel(g_decode.fn_q8_grouped_qkv, nq + 2 * nk, 1, 1, 128, 1, 1, 0, st, args, NULL)) return -28;
        } else {
            int32_t qk_reuse = kv_paged_can_reuse_act(s->weights[base_w + 1u].kind, s->weights[base_w + 2u].kind, batch_n, s->dim);
            int32_t qv_reuse = kv_paged_can_reuse_act(s->weights[base_w + 1u].kind, s->weights[base_w + 3u].kind, batch_n, s->dim);
            rc = kv_linear_dispatch_s(s, &s->weights[base_w + 1u], p->d_h, p->d_q_in, batch_n, qd, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[base_w + 2u], p->d_h, p->d_k_in, batch_n, s->kv_dim, s->dim, 0, qk_reuse);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[base_w + 3u], p->d_h, p->d_v_in, batch_n, s->kv_dim, s->dim, 0, qv_reuse);
        }
        if (rc != 0) return rc;
        if (slots && p->lora_projs) {
            kv_paged_apply_lora_batch(p, slots, batch_n, l, 0u, p->d_h, p->d_q_in, s->dim, qd, st);
            kv_paged_apply_lora_batch(p, slots, batch_n, l, 1u, p->d_h, p->d_k_in, s->dim, s->kv_dim, st);
            kv_paged_apply_lora_batch(p, slots, batch_n, l, 2u, p->d_h, p->d_v_in, s->dim, s->kv_dim, st);
        }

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
        const int fuse_norm = p->kv_dtype == 1 && !s->rmsnorm_unit_offset &&
            s->d_q_norm[l] && s->d_k_norm[l] && s->head_dim <= 256u && !(s->head_dim & 1u) &&
            g_train.fn_e4_kv_paged_norm_rope_f16 && g_train.fn_e4_kv_paged_rope_f16 &&
            g_train.fn_e4_kv_paged_sdpa_f16;
        if (!fuse_norm && s->d_q_norm[l]) {
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             p->d_q_in, s->d_q_norm[l], p->d_q_in, p->d_rstd, batch_n * s->heads, s->head_dim, s->eps, 128, st);
        }
        if (!fuse_norm && s->d_k_norm[l]) {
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
            void* rp[18] = {
                &p->d_q_in, &p->d_k_in, &p->d_v_in, &p->d_q_rot, &p->k_pool[l], &p->v_pool[l],
                &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale,
                &s->d_q_norm[l], &s->d_k_norm[l], &s->eps
            };
            if (fuse_norm) {
                CUresult rc_norm = p_cuLaunchKernel(g_train.fn_e4_kv_paged_norm_rope_f16,
                    (unsigned int)(s->heads + s->kv_heads), (unsigned int)batch_n, 1, 32, 1, 1, 0, st, rp, NULL);
                if (rc_norm != 0) return (int32_t)rc_norm;
            } else {
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_f16, rope_n, rp, st);
            }
            void* ap[14] = {
                &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
            };
            p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_f16, (unsigned int)(batch_n * s->heads), 1, 1, 256, 1, 1, 0, st, ap, NULL);
        } else if (p->kv_dtype == 3 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_q4 && g_train.fn_e4_kv_paged_sdpa_q4) {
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
            p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_q4, (unsigned int)(batch_n * s->kv_heads), 1, 1, 128, 1, 1, 0, st, ri, NULL);
            void* ap[16] = {
                &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                &p->d_block_table, &p->d_slot_pos, &p->d_attn_out,
                &batch_n, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
            };
            p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_q4, (unsigned int)(batch_n * s->heads), 1, 1, 256, 1, 1, 0, st, ap, NULL);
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

        rc = kv_paged_residual_proj_lora(p, slots, l, 3u, s, &s->weights[base_w + 4u], p->d_attn_out, p->d_x, p->d_q_in, p->d_rstd, s->d_post_attn_norm ? s->d_post_attn_norm[l] : 0u, batch_n, s->dim, qd, st);
        if (rc != 0) return rc;

        kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                         p->d_x, s->weights[base_w + 5u].d_f32, p->d_h, p->d_rstd, batch_n, s->dim, s->eps, 256, st);

        int32_t has_lora = 0;
        if (slots && p->lora_projs) {
            for (uint64_t b = 0u; b < batch_n; ++b) {
                if (p->slot_lora[slots[b]] >= 0) { has_lora = 1; break; }
            }
        }
        const CudaKvWeight* wg = &s->weights[base_w + 6u];
        const CudaKvWeight* wu = &s->weights[base_w + 7u];
        int32_t fused_sw = 0;
        if (!has_lora && s->ffn_act == 0 && wg->kind == 4 && wu->kind == 4 && ((s->dim & 255u) == 0u) &&
            wg->d_q != 0u && wu->d_q != 0u) {
            kv_ensure_ggml_fns();
            int32_t n_q8 = (int32_t)(batch_n * (s->dim >> 5));
            size_t q8_need = (size_t)n_q8 * 48u;
            if (batch_n == 1u && g_decode.fn_quantize_q8_1 && g_decode.fn_gemv_q4_k_swiglu_dp4a &&
                kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0) {
                uint64_t q8_ptr = (uint64_t)s->d_q8_1;
                void* qp[3] = { &p->d_h, &q8_ptr, &n_q8 };
                unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
                p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL);
                uint64_t pg = wg->d_q, pu = wu->d_q;
                int32_t h32 = (int32_t)s->hidden, d32 = (int32_t)s->dim;
                void* sp[6] = { &pg, &pu, &q8_ptr, &p->d_gate, &h32, &d32 };
                p_cuLaunchKernel(g_decode.fn_gemv_q4_k_swiglu_dp4a, (unsigned int)h32, 1, 1, 128, 1, 1, 0, st, sp, NULL);
                fused_sw = 1;
            } else if (batch_n >= 2u && batch_n <= 8u && g_decode.fn_quantize_q8_1 && g_decode.fn_gemm_q4_k_swiglu_dp4a &&
                       kv_ensure_tmp_s(&s->d_q8_1, &s->q8_1_bytes, q8_need) == 0) {
                uint64_t q8_ptr = (uint64_t)s->d_q8_1;
                void* qp[3] = { &p->d_h, &q8_ptr, &n_q8 };
                unsigned int q_grid = (unsigned int)((n_q8 + 7) / 8);
                p_cuLaunchKernel(g_decode.fn_quantize_q8_1, q_grid, 1, 1, 256, 1, 1, 0, st, qp, NULL);
                uint64_t pg = wg->d_q, pu = wu->d_q;
                int32_t m32 = (int32_t)batch_n, h32 = (int32_t)s->hidden, d32 = (int32_t)s->dim;
                unsigned int grid_y = (unsigned int)((batch_n + 7u) / 8u);
                void* sp[7] = { &pg, &pu, &q8_ptr, &p->d_gate, &m32, &h32, &d32 };
                p_cuLaunchKernel(g_decode.fn_gemm_q4_k_swiglu_dp4a, (unsigned int)h32, grid_y, 1, 128, 1, 1, 0, st, sp, NULL);
                fused_sw = 1;
            }
        }
        if (batch_n == 1u && !has_lora && s->ffn_act == 0 && (s->dim & 31u) == 0u &&
            wg->kind == 7 && wu->kind == 7 && wg->d_q && wu->d_q &&
            g_decode.fn_q8_fused_swiglu && g_decode.fn_quantize_q8_1) {
            if (kv_paged_quantize_vector(s, p->d_h, st) != 0) return -28;
            int cols = (int)s->dim;
            uint64_t gate = wg->d_q, up = wu->d_q;
            void* args[] = { &gate, &up, &s->d_q8_1, &p->d_gate, &cols };
            if (p_cuLaunchKernel(g_decode.fn_q8_fused_swiglu, s->hidden, 1, 1, 128, 1, 1, 0, st, args, NULL)) return -28;
            fused_sw = 1;
        }
        if (!fused_sw) {
            int32_t gu_reuse = kv_paged_can_reuse_act(wg->kind, wu->kind, batch_n, s->dim);
            rc = kv_linear_dispatch_s(s, wg, p->d_h, p->d_gate, batch_n, s->hidden, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, wu, p->d_h, p->d_up, batch_n, s->hidden, s->dim, 0, gu_reuse);
            if (rc != 0) return rc;
            if (slots && p->lora_projs) {
                kv_paged_apply_lora_batch(p, slots, batch_n, l, 4u, p->d_h, p->d_gate, s->dim, s->hidden, st);
                kv_paged_apply_lora_batch(p, slots, batch_n, l, 5u, p->d_h, p->d_up, s->dim, s->hidden, st);
            }
            uint64_t sw_n = batch_n * s->hidden;
            void* swp[4] = { &p->d_gate, &p->d_up, &p->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) {
                kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            } else if (s->ffn_act == 0 && (sw_n & 3u) == 0u && g_decode.fn_swiglu_vec4) {
                kv_launch_1d_s(g_decode.fn_swiglu_vec4, sw_n >> 2, swp, st);
            } else {
                kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            }
        }
        rc = kv_paged_residual_proj_lora(p, slots, l, 6u, s, &s->weights[base_w + 8u], p->d_gate, p->d_x, p->d_q_in, p->d_rstd, s->d_post_ffn_norm ? s->d_post_ffn_norm[l] : 0u, batch_n, s->dim, s->hidden, st);
        if (rc != 0) return rc;
    }

    if (want_logits || want_argmax) {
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
        if (want_argmax) {
            if (!g_train.fn_e4_batched_argmax) return -98;
            void* agp[4] = { &p->d_logits, &p->d_out_tokens, &batch_n, &s->vocab };
            p_cuLaunchKernel(g_train.fn_e4_batched_argmax, (unsigned int)batch_n, 1, 1, 256, 1, 1, 0, st, agp, NULL);
        }
    }
    return 0;
}

static int32_t kv_paged_launch_forward(
    CudaKvPagedPool* p, CudaKvSession* s, uint64_t batch_n, int32_t want_logits, int32_t want_argmax, CUstream st
) {
    return kv_paged_launch_forward_ex(p, s, NULL, batch_n, want_logits, want_argmax, st);
}

static int32_t kv_paged_decode_step_impl(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n,
    float* logits_out, uint32_t* out_tokens
) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || !tokens || !slots || batch_n == 0u || batch_n > p->max_batch) return -1;
    CudaKvSession* s = kv_get_session(p->session_handle);
    if (!s || !s->finalized) return -2;
    CUstream st = kv_stream(s);
    int32_t* tbl_tmp = p->h_tbl_pin ? p->h_tbl_pin : p->h_tbl_tmp;
    uint32_t* pos_tmp = p->h_pos_pin ? p->h_pos_pin : p->h_pos_tmp;
    uint32_t* tok_src = p->h_tokens_pin ? p->h_tokens_pin : NULL;
    uint64_t page_bytes = kv_paged_page_bytes(p);
    uint64_t s_bytes = kv_paged_scale_page_bytes(p);
    int32_t want_logits = (logits_out != NULL) ? 1 : 0;
    int32_t want_argmax = (out_tokens != NULL && logits_out == NULL) ? 1 : 0;

    int32_t vrc = kv_paged_prevalidate_batch_pages(p, slots, batch_n);
    if (vrc != 0) return vrc;

    for (uint64_t b = 0u; b < batch_n; ++b) {
        uint64_t sl = slots[b];
        uint32_t pos = p->h_slot_pos[sl];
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
            uint64_t src_off = (uint64_t)old_p * page_bytes;
            uint64_t dst_off = (uint64_t)new_p * page_bytes;
            for (uint64_t l = 0u; l < p->depth; ++l) {
                p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->k_pool[l] + dst_off), (CUdeviceptr)(p->k_pool[l] + src_off), (size_t)page_bytes, st);
                p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->v_pool[l] + dst_off), (CUdeviceptr)(p->v_pool[l] + src_off), (size_t)page_bytes, st);
                if (s_bytes > 0u) {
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
        if (tok_src) tok_src[b] = tokens[b];
    }

    p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_block_table, tbl_tmp, (size_t)(batch_n * p->max_blocks_per_seq * sizeof(int32_t)), st);
    p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_slot_pos, pos_tmp, (size_t)(batch_n * sizeof(uint32_t)), st);
    p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_tokens, tok_src ? tok_src : tokens, (size_t)(batch_n * sizeof(uint32_t)), st);

    int32_t any_lora = 0;
    if (p->lora_projs) {
        for (uint64_t b = 0u; b < batch_n; ++b) {
            if (p->slot_lora[slots[b]] >= 0) { any_lora = 1; break; }
        }
    }
    int32_t can_graph = (!any_lora && p_cuStreamBeginCapture_v2 && p_cuStreamEndCapture &&
                         p_cuGraphInstantiateWithFlags && p_cuGraphLaunch &&
                         (want_logits || want_argmax)) ? 1 : 0;
    CUgraphExec* gslot = want_argmax ? &p->graph_greedy[batch_n] : &p->graph_logits[batch_n];
    CudaKvGraphPtrs* gptr = want_argmax ? &p->graph_greedy_ptrs[batch_n] : &p->graph_logits_ptrs[batch_n];
    uint8_t* wslot = want_argmax ? &p->warmed_greedy[batch_n] : &p->warmed_logits[batch_n];
    uint8_t* fslot = want_argmax ? &p->graph_greedy_failed[batch_n] : &p->graph_logits_failed[batch_n];

    if (can_graph && *gslot) {
        if (gptr->a16 != (uint64_t)s->d_a16 || gptr->b16 != (uint64_t)s->d_b16 ||
            gptr->q8 != (uint64_t)s->d_q8_1 || gptr->row != (uint64_t)s->d_row_tmp) {
            if (p_cuGraphExecDestroy) p_cuGraphExecDestroy(*gslot);
            *gslot = NULL;
            *wslot = 1u;
        }
    }

    if (can_graph && *gslot) {
        CUresult lrc = p_cuGraphLaunch(*gslot, st);
        if (lrc != 0) return (int32_t)lrc;
    } else if (can_graph && *wslot && !*fslot) {
        g_train.graph_capturing = 1;
        CUresult bc = p_cuStreamBeginCapture_v2(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (bc == 0) {
            int32_t frc = kv_paged_launch_forward(p, s, batch_n, want_logits, want_argmax, st);
            CUgraph gr = NULL;
            CUresult ec = p_cuStreamEndCapture(st, &gr);
            g_train.graph_capturing = 0;
            if (frc == 0 && ec == 0 && gr) {
                CUgraphExec exec = NULL;
                CUresult ir = p_cuGraphInstantiateWithFlags(&exec, gr, 0);
                p_cuGraphDestroy(gr);
                if (ir == 0 && exec) {
                    *gslot = exec;
                    gptr->a16 = (uint64_t)s->d_a16;
                    gptr->b16 = (uint64_t)s->d_b16;
                    gptr->q8 = (uint64_t)s->d_q8_1;
                    gptr->row = (uint64_t)s->d_row_tmp;
                    CUresult lrc = p_cuGraphLaunch(*gslot, st);
                    if (lrc != 0) return (int32_t)lrc;
                } else {
                    *fslot = 1u;
                    int32_t r2 = kv_paged_launch_forward(p, s, batch_n, want_logits, want_argmax, st);
                    if (r2 != 0) return r2;
                }
            } else {
                if (gr) p_cuGraphDestroy(gr);
                *fslot = 1u;
                int32_t r2 = kv_paged_launch_forward(p, s, batch_n, want_logits, want_argmax, st);
                if (r2 != 0) return r2;
            }
        } else {
            g_train.graph_capturing = 0;
            *fslot = 1u;
            int32_t r2 = kv_paged_launch_forward(p, s, batch_n, want_logits, want_argmax, st);
            if (r2 != 0) return r2;
        }
    } else {
        int32_t r2 = any_lora
            ? kv_paged_launch_forward_ex(p, s, slots, batch_n, want_logits, want_argmax, st)
            : kv_paged_launch_forward(p, s, batch_n, want_logits, want_argmax, st);
        if (r2 != 0) return r2;
        if (can_graph && !*fslot) *wslot = 1u;
    }

    if (want_argmax) {
        uint32_t* dst = p->h_out_pin ? p->h_out_pin : out_tokens;
        if (p_cuMemcpyDtoHAsync_v2(dst, (CUdeviceptr)p->d_out_tokens, (size_t)(batch_n * sizeof(uint32_t)), st) != 0) {
            CUresult sr = p_cuStreamSynchronize(st);
            if (sr != 0) return (int32_t)sr;
            CUresult dr = p_cuMemcpyDtoH_v2(out_tokens, (CUdeviceptr)p->d_out_tokens, (size_t)(batch_n * sizeof(uint32_t)));
            if (dr != 0) return (int32_t)dr;
        } else {
            CUresult sr = p_cuStreamSynchronize(st);
            if (sr != 0) return (int32_t)sr;
            if (p->h_out_pin) memcpy(out_tokens, p->h_out_pin, (size_t)(batch_n * sizeof(uint32_t)));
        }
    } else {
        CUresult sr = p_cuStreamSynchronize(st);
        if (sr != 0) return (int32_t)sr;
        if (want_logits) {
            CUresult dr = p_cuMemcpyDtoH_v2(logits_out, (CUdeviceptr)p->d_logits, (size_t)(batch_n * s->vocab * sizeof(float)));
            if (dr != 0) return (int32_t)dr;
        }
    }
    for (uint64_t b = 0u; b < batch_n; ++b) p->h_slot_pos[slots[b]] += 1u;
    return 0;
}

/* A prompt's intermediate tokens need KV updates but no vocabulary projection. */
static int32_t kv_paged_decode_step(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, float* logits_out
) {
    return kv_paged_decode_step_impl(pool_handle, tokens, slots, batch_n, logits_out, NULL);
}

MARROW_API int32_t marrow_cuda_kv_batch_decode_greedy(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, uint32_t* out_tokens
) {
    if (!out_tokens) return -1;
    marrow_nvtx_push("marrow.paged_decode");
    int32_t rc = kv_paged_decode_step_impl(pool_handle, tokens, slots, batch_n, NULL, out_tokens);
    marrow_nvtx_pop();
    return rc;
}

MARROW_API int32_t marrow_cuda_kv_batch_decode_step(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, float* logits_out
) {
    if (!logits_out) return -1;
    marrow_nvtx_push("marrow.paged_decode");
    int32_t rc = kv_paged_decode_step(pool_handle, tokens, slots, batch_n, logits_out);
    marrow_nvtx_pop();
    return rc;
}

MARROW_API int32_t marrow_cuda_kv_batch_step_no_logits(
    uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n
) {
    return kv_paged_decode_step(pool_handle, tokens, slots, batch_n, NULL);
}

static int32_t kv_paged_ensure_slot_pages(CudaKvPagedPool* p, CudaKvSession* s, uint64_t slot, uint64_t start_pos, uint64_t count) {
    if (slot >= p->max_batch || count == 0u) return -1;
    if (start_pos + count > p->max_seq) return -5;
    uint64_t page_bytes = kv_paged_page_bytes(p);
    uint64_t s_bytes = kv_paged_scale_page_bytes(p);
    CUstream st = kv_stream(s);
    int32_t* row = &p->h_block_table[slot * p->max_blocks_per_seq];
    uint64_t first_blk = start_pos / CUDA_KV_PAGE_TOKENS;
    uint64_t last_blk = (start_pos + count - 1u) / CUDA_KV_PAGE_TOKENS;
    if (last_blk >= p->max_blocks_per_seq) return -5;
    uint64_t need_pages = 0u;
    for (uint64_t lblk = first_blk; lblk <= last_blk; ++lblk) {
        if (row[lblk] < 0 || p->h_page_refcount[row[lblk]] > 1u) need_pages += 1u;
    }
    uint64_t free_pages = (p->total_pages >= p->pages_used) ? (p->total_pages - p->pages_used) : 0u;
    if (need_pages > free_pages) return -6;
    for (uint64_t lblk = first_blk; lblk <= last_blk; ++lblk) {
        if (row[lblk] < 0) {
            int32_t np = kv_paged_alloc_page(p);
            if (np < 0) return -6;
            row[lblk] = np;
        } else if (p->h_page_refcount[row[lblk]] > 1u) {
            int32_t old_p = row[lblk];
            int32_t new_p = kv_paged_alloc_page(p);
            if (new_p < 0) return -6;
            uint64_t src_off = (uint64_t)old_p * page_bytes;
            uint64_t dst_off = (uint64_t)new_p * page_bytes;
            for (uint64_t l = 0u; l < p->depth; ++l) {
                p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->k_pool[l] + dst_off), (CUdeviceptr)(p->k_pool[l] + src_off), (size_t)page_bytes, st);
                p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->v_pool[l] + dst_off), (CUdeviceptr)(p->v_pool[l] + src_off), (size_t)page_bytes, st);
                if (s_bytes > 0u) {
                    uint64_t s_src = (uint64_t)old_p * s_bytes;
                    uint64_t s_dst = (uint64_t)new_p * s_bytes;
                    p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->k_scale_pool[l] + s_dst), (CUdeviceptr)(p->k_scale_pool[l] + s_src), (size_t)s_bytes, st);
                    p_cuMemcpyDtoDAsync_v2((CUdeviceptr)(p->v_scale_pool[l] + s_dst), (CUdeviceptr)(p->v_scale_pool[l] + s_src), (size_t)s_bytes, st);
                }
            }
            p->h_page_refcount[old_p] -= 1u;
            row[lblk] = new_p;
        }
    }
    return 0;
}

static int32_t kv_paged_prefill_chunk_internal(
    CudaKvPagedPool* p, CudaKvSession* s, uint64_t slot, const uint32_t* tokens, uint64_t seq_q
) {
    CUstream st = kv_stream(s);
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    float scale = 1.0f / sqrtf((float)s->head_dim);
    float softcap = s->attn_logit_softcap;
    int32_t* row = &p->h_block_table[slot * p->max_blocks_per_seq];
    int32_t can_f16 = (p->kv_dtype == 1 && g_train.fn_e4_kv_paged_rope_chunk_f16 && g_train.fn_e4_kv_paged_causal_sdpa_f16);
    int32_t can_i8 = (p->kv_dtype == 2 && g_train.fn_e4_kv_paged_rope_q_chunk && g_train.fn_e4_kv_paged_rope_chunk_i8 && g_train.fn_e4_kv_paged_causal_sdpa_i8);
    int32_t can_q4 = (p->kv_dtype == 3 && g_train.fn_e4_kv_paged_rope_q_chunk && g_train.fn_e4_kv_paged_rope_chunk_q4 && g_train.fn_e4_kv_paged_causal_sdpa_q4);
    int32_t can_f32 = (p->kv_dtype == 0 && g_train.fn_e4_kv_paged_rope_chunk_f32 && g_train.fn_e4_kv_paged_causal_sdpa_f32);
    if (!can_f16 && !can_i8 && !can_q4 && !can_f32) return -99;

    uint64_t max_chunk = (s->act_seq > 0u) ? s->act_seq : s->max_seq;
    if (max_chunk > 512u) max_chunk = 512u;
    uint64_t done = 0u;
    while (done < seq_q) {
        uint64_t chunk = seq_q - done;
        if (chunk > max_chunk) chunk = max_chunk;
        uint64_t start_pos = (uint64_t)p->h_slot_pos[slot];
        int32_t prc = kv_paged_ensure_slot_pages(p, s, slot, start_pos, chunk);
        if (prc != 0) return prc;

        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)p->d_block_table, row, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)), st);
        p_cuMemcpyHtoDAsync_v2((CUdeviceptr)s->d_tokens, tokens + done, (size_t)(chunk * sizeof(uint32_t)), st);
        kv_launch_emb_buffers(s, s->d_tokens, s->d_x, chunk, st);
        kv_paged_maybe_scale_emb(s, s->d_x, chunk, st);

        for (uint64_t l = 0u; l < s->depth; ++l) {
            uint64_t bw = 1u + l * 9u;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             s->d_x, s->weights[bw].d_f32, s->d_h, s->d_rstd, chunk, s->dim, s->eps, 256, st);
            int32_t qk_reuse = kv_paged_can_reuse_act(s->weights[bw + 1u].kind, s->weights[bw + 2u].kind, chunk, s->dim);
            int32_t qv_reuse = kv_paged_can_reuse_act(s->weights[bw + 1u].kind, s->weights[bw + 3u].kind, chunk, s->dim);
            int32_t rc = kv_linear_dispatch_s(s, &s->weights[bw + 1u], s->d_h, s->d_q_in, chunk, qd, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 2u], s->d_h, s->d_k_in, chunk, s->kv_dim, s->dim, 0, qk_reuse);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 3u], s->d_h, s->d_v_in, chunk, s->kv_dim, s->dim, 0, qv_reuse);
            if (rc != 0) return rc;
            if (p->lora_projs && p->slot_lora[slot] >= 0) {
                int32_t aid = p->slot_lora[slot];
                kv_paged_apply_lora_rows(p, aid, l, 0u, s->d_h, s->d_q_in, chunk, st);
                kv_paged_apply_lora_rows(p, aid, l, 1u, s->d_h, s->d_k_in, chunk, st);
                kv_paged_apply_lora_rows(p, aid, l, 2u, s->d_h, s->d_v_in, chunk, st);
            }
            if (s->d_q_bias[l]) { void* bp[4] = { &s->d_q_in, &s->d_q_bias[l], &chunk, &qd }; kv_launch_1d_s(g_train.fn_add_row_bias, chunk * qd, bp, st); }
            if (s->d_k_bias[l]) { void* bp[4] = { &s->d_k_in, &s->d_k_bias[l], &chunk, &s->kv_dim }; kv_launch_1d_s(g_train.fn_add_row_bias, chunk * s->kv_dim, bp, st); }
            if (s->d_v_bias[l]) { void* bp[4] = { &s->d_v_in, &s->d_v_bias[l], &chunk, &s->kv_dim }; kv_launch_1d_s(g_train.fn_add_row_bias, chunk * s->kv_dim, bp, st); }
            if (s->d_q_norm[l]) kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, s->d_q_in, s->d_q_norm[l], s->d_q_in, s->d_rstd, chunk * s->heads, s->head_dim, s->eps, 128, st);
            if (s->d_k_norm[l]) kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, s->d_k_in, s->d_k_norm[l], s->d_k_in, s->d_rstd, chunk * s->kv_heads, s->head_dim, s->eps, 128, st);

            uint64_t rope_n = chunk * s->heads * (s->head_dim >> 1);
            uint64_t eff_win = 0u;
            if (s->sliding_window > 0u) {
                int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
                if (is_local) eff_win = s->sliding_window;
            }
            if (can_f16) {
                void* rp[14] = {
                    &s->d_q_in, &s->d_k_in, &s->d_v_in, &s->d_q_rot, &p->k_pool[l], &p->v_pool[l],
                    &p->d_block_table, &start_pos, &chunk, &s->d_inv_freq,
                    &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale
                };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_chunk_f16, rope_n, rp, st);
                void* ap[13] = {
                    &s->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &start_pos, &s->d_attn_out,
                    &chunk, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
                };
                if (g_train.fn_e4_kv_paged_flash_tc_f16 && (s->head_dim == 64u || s->head_dim == 128u)) {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_flash_tc_f16, (unsigned int)((chunk + 63u) / 64u), (unsigned int)s->heads, 1, 128, 1, 1, 0, st, ap, NULL);
                } else if (g_train.fn_e4_kv_paged_flash_prefill_f16 && s->head_dim <= 256u) {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_flash_prefill_f16, (unsigned int)((chunk + 15u) / 16u), (unsigned int)s->heads, 1, 512, 1, 1, 0, st, ap, NULL);
                } else {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_causal_sdpa_f16, (unsigned int)chunk, (unsigned int)s->heads, 1, 256, 1, 1, 0, st, ap, NULL);
                }
            } else if (can_q4) {
                void* rq[8] = { &s->d_q_in, &s->d_q_rot, &start_pos, &chunk, &s->d_inv_freq, &s->heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q_chunk, rope_n, rq, st);
                void* ri[13] = {
                    &s->d_k_in, &s->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                    &p->d_block_table, &start_pos, &chunk, &s->d_inv_freq,
                    &s->kv_heads, &s->head_dim, &s->rope_mscale
                };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_chunk_q4, (unsigned int)(chunk * s->kv_heads), 1, 1, 128, 1, 1, 0, st, ri, NULL);
                void* ap[15] = {
                    &s->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                    &p->d_block_table, &start_pos, &s->d_attn_out,
                    &chunk, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
                };
                if (g_train.fn_e4_kv_paged_flash_tc_q4 && (s->head_dim == 64u || s->head_dim == 128u)) {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_flash_tc_q4, (unsigned int)((chunk + 63u) / 64u), (unsigned int)s->heads, 1, 128, 1, 1, 0, st, ap, NULL);
                } else {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_causal_sdpa_q4, (unsigned int)chunk, (unsigned int)s->heads, 1, 256, 1, 1, 0, st, ap, NULL);
                }
            } else if (can_i8) {
                void* rq[8] = { &s->d_q_in, &s->d_q_rot, &start_pos, &chunk, &s->d_inv_freq, &s->heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q_chunk, rope_n, rq, st);
                void* ri[13] = {
                    &s->d_k_in, &s->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                    &p->d_block_table, &start_pos, &chunk, &s->d_inv_freq,
                    &s->kv_heads, &s->head_dim, &s->rope_mscale
                };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_chunk_i8, (unsigned int)(chunk * s->kv_heads), 1, 1, 128, 1, 1, 0, st, ri, NULL);
                void* ap[15] = {
                    &s->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l],
                    &p->d_block_table, &start_pos, &s->d_attn_out,
                    &chunk, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
                };
                if (g_train.fn_e4_kv_paged_flash_tc_i8 && (s->head_dim == 64u || s->head_dim == 128u)) {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_flash_tc_i8, (unsigned int)((chunk + 63u) / 64u), (unsigned int)s->heads, 1, 128, 1, 1, 0, st, ap, NULL);
                } else if (g_train.fn_e4_kv_paged_flash_prefill_i8 && s->head_dim <= 256u) {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_flash_prefill_i8, (unsigned int)((chunk + 15u) / 16u), (unsigned int)s->heads, 1, 512, 1, 1, 0, st, ap, NULL);
                } else {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_causal_sdpa_i8, (unsigned int)chunk, (unsigned int)s->heads, 1, 256, 1, 1, 0, st, ap, NULL);
                }
            } else {
                void* rp[14] = {
                    &s->d_q_in, &s->d_k_in, &s->d_v_in, &s->d_q_rot, &p->k_pool[l], &p->v_pool[l],
                    &p->d_block_table, &start_pos, &chunk, &s->d_inv_freq,
                    &s->heads, &s->kv_heads, &s->head_dim, &s->rope_mscale
                };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_chunk_f32, rope_n, rp, st);
                void* ap[13] = {
                    &s->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->d_block_table, &start_pos, &s->d_attn_out,
                    &chunk, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win
                };
                if (g_train.fn_e4_kv_paged_flash_prefill_f32 && s->head_dim <= 256u) {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_flash_prefill_f32, (unsigned int)((chunk + 15u) / 16u), (unsigned int)s->heads, 1, 512, 1, 1, 0, st, ap, NULL);
                } else {
                    p_cuLaunchKernel(g_train.fn_e4_kv_paged_causal_sdpa_f32, (unsigned int)chunk, (unsigned int)s->heads, 1, 256, 1, 1, 0, st, ap, NULL);
                }
            }

            if (p->lora_projs && p->slot_lora[slot] >= 0) {
                int32_t aid = p->slot_lora[slot];
                uint64_t pn = s->d_post_attn_norm ? s->d_post_attn_norm[l] : 0u;
                if (pn && g_train.fn_add_inplace) {
                    rc = kv_linear_dispatch_s(s, &s->weights[bw + 4u], s->d_attn_out, s->d_q_in, chunk, s->dim, qd, 0, 0);
                    if (rc != 0) return rc;
                    kv_paged_apply_lora_rows(p, aid, l, 3u, s->d_attn_out, s->d_q_in, chunk, st);
                    kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, s->d_q_in, pn, s->d_q_in, s->d_rstd, chunk, s->dim, s->eps, 256, st);
                    uint64_t total = chunk * s->dim;
                    void* ap[3] = { &s->d_x, &s->d_q_in, &total };
                    kv_launch_1d_s(g_train.fn_add_inplace, total, ap, st);
                } else {
                    rc = kv_linear_dispatch_s(s, &s->weights[bw + 4u], s->d_attn_out, s->d_x, chunk, s->dim, qd, 1, 0);
                    if (rc != 0) return rc;
                    kv_paged_apply_lora_rows(p, aid, l, 3u, s->d_attn_out, s->d_x, chunk, st);
                }
            } else {
                rc = kv_paged_residual_proj(s, &s->weights[bw + 4u], s->d_attn_out, s->d_x, s->d_q_in, s->d_rstd, s->d_post_attn_norm ? s->d_post_attn_norm[l] : 0u, chunk, s->dim, qd, st);
                if (rc != 0) return rc;
            }
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             s->d_x, s->weights[bw + 5u].d_f32, s->d_h, s->d_rstd, chunk, s->dim, s->eps, 256, st);
            int32_t gu_reuse = kv_paged_can_reuse_act(s->weights[bw + 6u].kind, s->weights[bw + 7u].kind, chunk, s->dim);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 6u], s->d_h, s->d_gate, chunk, s->hidden, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 7u], s->d_h, s->d_up, chunk, s->hidden, s->dim, 0, gu_reuse);
            if (rc != 0) return rc;
            if (p->lora_projs && p->slot_lora[slot] >= 0) {
                int32_t aid = p->slot_lora[slot];
                kv_paged_apply_lora_rows(p, aid, l, 4u, s->d_h, s->d_gate, chunk, st);
                kv_paged_apply_lora_rows(p, aid, l, 5u, s->d_h, s->d_up, chunk, st);
            }
            uint64_t sw_n = chunk * s->hidden;
            void* swp[4] = { &s->d_gate, &s->d_up, &s->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            else kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            if (p->lora_projs && p->slot_lora[slot] >= 0) {
                int32_t aid = p->slot_lora[slot];
                uint64_t pn = s->d_post_ffn_norm ? s->d_post_ffn_norm[l] : 0u;
                if (pn && g_train.fn_add_inplace) {
                    rc = kv_linear_dispatch_s(s, &s->weights[bw + 8u], s->d_gate, s->d_q_in, chunk, s->dim, s->hidden, 0, 0);
                    if (rc != 0) return rc;
                    kv_paged_apply_lora_rows(p, aid, l, 6u, s->d_gate, s->d_q_in, chunk, st);
                    kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, s->d_q_in, pn, s->d_q_in, s->d_rstd, chunk, s->dim, s->eps, 256, st);
                    uint64_t total = chunk * s->dim;
                    void* ap[3] = { &s->d_x, &s->d_q_in, &total };
                    kv_launch_1d_s(g_train.fn_add_inplace, total, ap, st);
                } else {
                    rc = kv_linear_dispatch_s(s, &s->weights[bw + 8u], s->d_gate, s->d_x, chunk, s->dim, s->hidden, 1, 0);
                    if (rc != 0) return rc;
                    kv_paged_apply_lora_rows(p, aid, l, 6u, s->d_gate, s->d_x, chunk, st);
                }
            } else {
                rc = kv_paged_residual_proj(s, &s->weights[bw + 8u], s->d_gate, s->d_x, s->d_q_in, s->d_rstd, s->d_post_ffn_norm ? s->d_post_ffn_norm[l] : 0u, chunk, s->dim, s->hidden, st);
                if (rc != 0) return rc;
            }
        }
        p->h_slot_pos[slot] += (uint32_t)chunk;
        done += chunk;
    }
    return 0;
}

MARROW_API int32_t marrow_cuda_kv_batch_prefill_slot(
    uint64_t pool_handle, uint64_t slot, const uint32_t* tokens, uint64_t seq_q
) {
    CudaKvPagedPool* p = kv_get_paged(pool_handle);
    if (!p || !tokens || slot >= p->max_batch || seq_q == 0u) return -1;
    CudaKvSession* s = kv_get_session(p->session_handle);
    if (!s || !s->finalized) return -2;
    if ((uint64_t)p->h_slot_pos[slot] + seq_q > p->max_seq) return -5;
    if (seq_q >= 2u && !s->single_prompt) {
        marrow_nvtx_push("marrow.paged_prefill");
        int32_t rc = kv_paged_prefill_chunk_internal(p, s, slot, tokens, seq_q);
        marrow_nvtx_pop();
        if (rc != -99) {
            if (rc == 0) {
                CUresult sr = p_cuStreamSynchronize(kv_stream(s));
                if (sr != 0) return (int32_t)sr;
            }
            return rc;
        }
    }
    for (uint64_t t = 0u; t < seq_q; ++t) {
        int32_t rc = kv_paged_decode_step(pool_handle, &tokens[t], &slot, 1u, NULL);
        if (rc != 0) return rc;
    }
    return 0;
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
    uint64_t emb_pool = g_pages.embed_pool[handle - 1u];
    CudaKvPagedPool* p = emb_pool ? kv_get_paged(emb_pool) : NULL;
    if (!p || p->max_seq < s->max_seq) {
        if (emb_pool) { marrow_cuda_kv_batch_close(emb_pool); g_pages.embed_pool[handle - 1u] = 0u; }
        uint64_t pages = (s->max_seq + CUDA_KV_PAGE_TOKENS - 1u) / CUDA_KV_PAGE_TOKENS + 2u;
        int32_t prc = marrow_cuda_kv_batch_create(handle, 1u, s->max_seq, pages, &emb_pool);
        if (prc != 0) return prc;
        g_pages.embed_pool[handle - 1u] = emb_pool;
        p = kv_get_paged(emb_pool);
    }
    marrow_cuda_kv_batch_reset_slot(emb_pool, 0u);
    CUstream st = kv_stream(s);
    int32_t rc = 0;
    if (!s->single_prompt && seq_q >= 2u) {
        rc = kv_paged_prefill_chunk_internal(p, s, 0u, tokens, seq_q);
        if (rc == 0) {
            uint64_t last_idx = ((seq_q - 1u) % 512u);
            if (seq_q > s->max_seq) last_idx = 0u;
            uint64_t last_x = s->d_x + last_idx * s->dim * sizeof(float);
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset,
                             last_x, s->weights[s->n_weights - 2u].d_f32, s->d_h, s->d_rstd, 1u, s->dim, s->eps, 256, st);
            p_cuStreamSynchronize(st);
            CUresult dr = p_cuMemcpyDtoH_v2(hidden_out, (CUdeviceptr)s->d_h, (size_t)(s->dim * sizeof(float)));
            if (dr != 0) rc = (int32_t)dr;
            else {
                double norm_sq = 0.0;
                for (uint64_t i = 0u; i < s->dim; ++i) norm_sq += (double)hidden_out[i] * (double)hidden_out[i];
                if (norm_sq > 1e-18) {
                    float inv = (float)(1.0 / sqrt(norm_sq));
                    for (uint64_t i = 0u; i < s->dim; ++i) hidden_out[i] *= inv;
                }
            }
            marrow_cuda_kv_batch_reset_slot(emb_pool, 0u);
            return rc;
        }
        if (rc != -99) { marrow_cuda_kv_batch_reset_slot(emb_pool, 0u); return rc; }
        marrow_cuda_kv_batch_reset_slot(emb_pool, 0u);
        rc = 0;
    }
    uint64_t tmp_pool = emb_pool;
    uint64_t slot0 = 0u;
    float* h_dummy_logits = NULL;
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
        kv_paged_maybe_scale_emb(s, p->d_x, one, st);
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
            } else if (p->kv_dtype == 3 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_q4 && g_train.fn_e4_kv_paged_sdpa_q4) {
                void* rq[8] = { &p->d_q_in, &p->d_q_rot, &p->d_slot_pos, &s->d_inv_freq, &one, &s->heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q, rope_n, rq, st);
                void* ri[14] = { &p->d_k_in, &p->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_q4, (unsigned int)s->kv_heads, 1, 1, 128, 1, 1, 0, st, ri, NULL);
                void* ap[16] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_q4, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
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
            rc = kv_paged_residual_proj(s, &s->weights[bw + 4u], p->d_attn_out, p->d_x, p->d_q_in, p->d_rstd, s->d_post_attn_norm ? s->d_post_attn_norm[l] : 0u, 1u, s->dim, qd_l, st);
            if (rc != 0) break;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_x, s->weights[bw + 5u].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 6u], p->d_h, p->d_gate, 1u, s->hidden, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 7u], p->d_h, p->d_up, 1u, s->hidden, s->dim, 0, 0);
            if (rc != 0) break;
            uint64_t sw_n = s->hidden;
            void* swp[4] = { &p->d_gate, &p->d_up, &p->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            else kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            rc = kv_paged_residual_proj(s, &s->weights[bw + 8u], p->d_gate, p->d_x, p->d_q_in, p->d_rstd, s->d_post_ffn_norm ? s->d_post_ffn_norm[l] : 0u, 1u, s->dim, s->hidden, st);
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
    marrow_cuda_kv_batch_reset_slot(tmp_pool, 0u);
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
    if (handle > 0u && handle <= (uint64_t)CUDA_KV_MAX_SESSIONS) {
        if (g_pages.arch_pool[handle - 1u] != 0u) {
            marrow_cuda_kv_batch_close(g_pages.arch_pool[handle - 1u]);
            g_pages.arch_pool[handle - 1u] = 0u;
        }
        if (g_pages.embed_pool[handle - 1u] != 0u) {
            marrow_cuda_kv_batch_close(g_pages.embed_pool[handle - 1u]);
            g_pages.embed_pool[handle - 1u] = 0u;
        }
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
    if (s->kv_dtype == 3) {
        return s->d_inv_freq && g_train.fn_kv_rope_append_freq_q4 && g_train.fn_kv_gqa_sdpa_q4;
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
        kv_paged_maybe_scale_emb(s, p->d_x, one, st);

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
            } else if (p->kv_dtype == 3 && g_train.fn_e4_kv_paged_rope_q && g_train.fn_e4_kv_paged_rope_q4 && g_train.fn_e4_kv_paged_sdpa_q4) {
                void* rq[8] = { &p->d_q_in, &p->d_q_rot, &p->d_slot_pos, &s->d_inv_freq, &one, &s->heads, &s->head_dim, &s->rope_mscale };
                kv_launch_1d_s(g_train.fn_e4_kv_paged_rope_q, rope_n, rq, st);
                void* ri[14] = { &p->d_k_in, &p->d_v_in, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &s->d_inv_freq, &one, &p->max_blocks_per_seq, &s->kv_heads, &s->head_dim, &s->rope_mscale };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_rope_q4, (unsigned int)s->kv_heads, 1, 1, 128, 1, 1, 0, st, ri, NULL);
                void* ap[16] = { &p->d_q_rot, &p->k_pool[l], &p->v_pool[l], &p->k_scale_pool[l], &p->v_scale_pool[l], &p->d_block_table, &p->d_slot_pos, &p->d_attn_out, &one, &p->max_blocks_per_seq, &s->heads, &s->kv_heads, &s->head_dim, &scale, &softcap, &eff_win };
                p_cuLaunchKernel(g_train.fn_e4_kv_paged_sdpa_q4, (unsigned int)s->heads, 1, 1, 256, 1, 1, 0, st, ap, NULL);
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
            rc = kv_paged_residual_proj(s, &s->weights[bw + 4u], p->d_attn_out, p->d_x, p->d_q_in, p->d_rstd, s->d_post_attn_norm ? s->d_post_attn_norm[l] : 0u, 1u, s->dim, qd, st);
            if (rc != 0) return rc;
            kv_paged_rmsnorm(g_train.fn_rmsnorm_fwd, g_train.fn_rmsnorm_unit_offset, s->rmsnorm_unit_offset, p->d_x, s->weights[bw + 5u].d_f32, p->d_h, p->d_rstd, 1u, s->dim, s->eps, 256, st);
            rc = kv_linear_dispatch_s(s, &s->weights[bw + 6u], p->d_h, p->d_gate, 1u, s->hidden, s->dim, 0, 0);
            if (rc == 0) rc = kv_linear_dispatch_s(s, &s->weights[bw + 7u], p->d_h, p->d_up, 1u, s->hidden, s->dim, 0, 0);
            if (rc != 0) return rc;
            uint64_t sw_n = s->hidden;
            void* swp[4] = { &p->d_gate, &p->d_up, &p->d_gate, &sw_n };
            if (s->ffn_act == 1 && g_train.fn_geglu_fwd) kv_launch_1d_s(g_train.fn_geglu_fwd, sw_n, swp, st);
            else kv_launch_1d_s(g_train.fn_swiglu_fwd, sw_n, swp, st);
            rc = kv_paged_residual_proj(s, &s->weights[bw + 8u], p->d_gate, p->d_x, p->d_q_in, p->d_rstd, s->d_post_ffn_norm ? s->d_post_ffn_norm[l] : 0u, 1u, s->dim, s->hidden, st);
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
