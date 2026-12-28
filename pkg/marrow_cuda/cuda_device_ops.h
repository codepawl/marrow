/*
 * Unified CUDA device-dispatch executor (`marrow_cuda_dev_exec` / `marrow_cuda_dev_sync`).
 * Included at the bottom of `cuda_shim.c`.
 */

typedef struct {
    int32_t valid;
    int32_t dt_code, ta, tb;
    int64_t batch, m, n, k, sa, sb, sc;
    uint64_t last_used;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lb, la, lc;
    cublasLtMatmulAlgo_t algo;
} DevLtCacheEntry;

#define DEV_LT_CACHE_MAX 128
typedef struct {
    int ready;
    CUdeviceptr scratch;
    size_t scratch_cap;
    size_t scratch_off;
    CUfunction dfn_fill;
    CUfunction dfn_cast;
    CUfunction dfn_copy_contig;
    CUfunction dfn_unary_fwd;
    CUfunction dfn_unary_bwd;
    CUfunction dfn_bin_contig;
    CUfunction dfn_bin_bcast;
    CUfunction dfn_where_contig;
    CUfunction dfn_where_bcast;
    CUfunction dfn_softmax_axis;
    CUfunction dfn_softmax_bwd;
    CUfunction dfn_ce_ext;
    CUfunction dfn_class_count;
    CUfunction dfn_flag_nonfinite;
    CUfunction dfn_emb_fwd_i64;
    CUfunction dfn_emb_bwd_i64;
    CUfunction dfn_gn_fwd;
    CUfunction dfn_gn_bwd;
    CUfunction dfn_rope_off;
    CUfunction dfn_sdpa_masked;
    CUfunction dfn_conv2d_fwd;
    CUfunction dfn_conv2d_bwd;
    CUfunction dfn_conv_tr2d_fwd;
    CUfunction dfn_conv_tr2d_bwd;
    CUfunction dfn_add_chan_bias;
    CUfunction dfn_sum_nhw_init;
    CUfunction dfn_pool2d_fwd;
    CUfunction dfn_pool2d_bwd;
    CUfunction dfn_upsample_fwd;
    CUfunction dfn_upsample_bwd;
    CUfunction dfn_reduce_axis;
    CUfunction dfn_cat_slice;
    CUfunction dfn_slice_copy;
    CUfunction dfn_index_copy;
    CUfunction dfn_scatter_add;
    CUfunction dfn_topk;
    CUfunction dfn_adamw_typed;
    CUfunction dfn_sgd_typed;
    CUfunction dfn_norm_sq;
    CUfunction dfn_scale_inv_sqrt;
    CUfunction dfn_muon_update;
    CUfunction dfn_linear_comb;
    CUfunction dfn_dequant_4bit;
    CUfunction dfn_im2col;
    CUfunction dfn_col2im;
    CUfunction dfn_scan;
    CUfunction dfn_scan_bwd;
    CUfunction dfn_scan_reduce;
    DevLtCacheEntry lt_cache[DEV_LT_CACHE_MAX];
    uint64_t lt_clock;
} MarrowDeviceOps;
static MarrowDeviceOps g_ops_devices[MARROW_CUDA_MAX_DEVICES];
#define g_ops (g_ops_devices[g_active_dev_idx])

static int32_t dev_load_fn(CUfunction* out, const char* name) {
    return p_cuModuleGetFunction(out, g_train.mod, name);
}

static int32_t dev_ensure_init(void) {
    if (g_ops.ready) return 0;
    if (!g_train.ready) {
        const char* env_cubin = getenv("MARROW_CUDA_CUBIN");
        const char* candidates[3] = {
            env_cubin ? env_cubin : "",
            "build/marrow_cuda_train_ops.cubin",
            "../build/marrow_cuda_train_ops.cubin",
        };
        int32_t loaded = -1;
        for (int i = 0; i < 3; ++i) {
            if (candidates[i][0] == '\0') continue;
            loaded = marrow_cuda_train_init(candidates[i], (uint64_t)strlen(candidates[i]));
            if (loaded == 0) break;
        }
        if (loaded != 0) return -10;
    }
    int32_t lr = 0;
    lr |= dev_load_fn(&g_ops.dfn_fill, "d_fill_any");
    lr |= dev_load_fn(&g_ops.dfn_cast, "d_cast_any");
    lr |= dev_load_fn(&g_ops.dfn_copy_contig, "d_copy_contiguous");
    lr |= dev_load_fn(&g_ops.dfn_unary_fwd, "d_unary_fwd");
    lr |= dev_load_fn(&g_ops.dfn_unary_bwd, "d_unary_bwd");
    lr |= dev_load_fn(&g_ops.dfn_bin_contig, "d_binary_contig");
    lr |= dev_load_fn(&g_ops.dfn_bin_bcast, "d_binary_bcast");
    lr |= dev_load_fn(&g_ops.dfn_where_contig, "d_where_contig");
    lr |= dev_load_fn(&g_ops.dfn_where_bcast, "d_where_bcast");
    lr |= dev_load_fn(&g_ops.dfn_softmax_axis, "d_softmax_axis_f32");
    lr |= dev_load_fn(&g_ops.dfn_softmax_bwd, "d_softmax_bwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_ce_ext, "d_ce_fwd_bwd_ext");
    lr |= dev_load_fn(&g_ops.dfn_emb_fwd_i64, "d_emb_fwd_i64");
    lr |= dev_load_fn(&g_ops.dfn_emb_bwd_i64, "d_emb_bwd_i64");
    lr |= dev_load_fn(&g_ops.dfn_gn_fwd, "d_groupnorm_fwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_gn_bwd, "d_groupnorm_bwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_rope_off, "d_rope_offset_f32");
    if (dev_load_fn(&g_ops.dfn_sdpa_masked, "d_sdpa_masked") != 0) g_ops.dfn_sdpa_masked = NULL;
    lr |= dev_load_fn(&g_ops.dfn_conv2d_fwd, "d_conv2d_fwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_conv2d_bwd, "d_conv2d_bwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_conv_tr2d_fwd, "d_conv_tr2d_fwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_conv_tr2d_bwd, "d_conv_tr2d_bwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_add_chan_bias, "d_add_chan_bias_f32");
    lr |= dev_load_fn(&g_ops.dfn_sum_nhw_init, "d_sum_nhw_init_f32");
    lr |= dev_load_fn(&g_ops.dfn_pool2d_fwd, "d_pool2d_fwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_pool2d_bwd, "d_pool2d_bwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_upsample_fwd, "d_upsample2d_fwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_upsample_bwd, "d_upsample2d_bwd_f32");
    lr |= dev_load_fn(&g_ops.dfn_reduce_axis, "d_reduce_axis_f32");
    lr |= dev_load_fn(&g_ops.dfn_cat_slice, "d_cat_slice_f32");
    lr |= dev_load_fn(&g_ops.dfn_slice_copy, "d_slice_copy_typed");
    lr |= dev_load_fn(&g_ops.dfn_index_copy, "d_index_copy_typed");
    lr |= dev_load_fn(&g_ops.dfn_scatter_add, "d_scatter_add_f32");
    lr |= dev_load_fn(&g_ops.dfn_topk, "d_topk_f32");
    lr |= dev_load_fn(&g_ops.dfn_adamw_typed, "d_adamw_typed");
    lr |= dev_load_fn(&g_ops.dfn_sgd_typed, "d_sgd_typed");
    lr |= dev_load_fn(&g_ops.dfn_norm_sq, "d_norm_sq_f32");
    lr |= dev_load_fn(&g_ops.dfn_scale_inv_sqrt, "d_scale_by_inv_sqrt_f32");
    lr |= dev_load_fn(&g_ops.dfn_muon_update, "d_muon_update_typed");
    lr |= dev_load_fn(&g_ops.dfn_linear_comb, "d_linear_comb_f32");
    lr |= dev_load_fn(&g_ops.dfn_dequant_4bit, "d_dequant_4bit_kernel");
    lr |= dev_load_fn(&g_ops.dfn_im2col, "d_im2col_f32");
    lr |= dev_load_fn(&g_ops.dfn_col2im, "d_col2im_f32");
    if (lr != 0) {
        fprintf(stderr, "marrow_cuda: failed loading one or more device_ops kernel symbols\n");
        return -11;
    }
    g_ops.ready = 1;
    return 0;
}

static size_t dev_align256(size_t n) {
    return (n + 255u) & ~((size_t)255u);
}

static int32_t dev_scratch_reserve(size_t total_bytes) {
    if (total_bytes <= g_ops.scratch_cap && g_ops.scratch != 0) return 0;
    if (g_ops.scratch != 0) {
        p_cuStreamSynchronize(g_train.stream);
        p_cuMemFree_v2(g_ops.scratch);
        g_ops.scratch = 0;
        g_ops.scratch_cap = 0;
    }
    size_t alloc_sz = total_bytes < (16u << 20) ? (16u << 20) : dev_align256(total_bytes * 2u);
    if (p_cuMemAlloc_v2(&g_ops.scratch, alloc_sz) != 0) return -12;
    g_ops.scratch_cap = alloc_sz;
    return 0;
}

static uint64_t dev_scratch_alloc(size_t bytes) {
    size_t sz = dev_align256(bytes > 0 ? bytes : 16u);
    uint64_t out = (uint64_t)g_ops.scratch + (uint64_t)g_ops.scratch_off;
    g_ops.scratch_off += sz;
    return out;
}

static void dev_launch_1d(CUfunction fn, uint64_t n, void** params) {
    if (n == 0) return;
    unsigned int blocks = (unsigned int)((n + 255u) / 256u);
    p_cuLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
}

static void dev_cast_launch(uint64_t src, uint64_t dst, uint64_t n, int32_t src_dt, int32_t dst_dt) {
    if (n == 0) return;
    void* params[5] = { &src, &dst, &n, &src_dt, &dst_dt };
    dev_launch_1d(g_ops.dfn_cast, n, params);
}

static uint64_t dev_upcast_f32(uint64_t src, uint64_t n, int32_t dt) {
    if (src == 0 || dt == 0 || n == 0) return src;
    uint64_t tmp = dev_scratch_alloc((size_t)n * sizeof(float));
    dev_cast_launch(src, tmp, n, dt, 0);
    return tmp;
}

static void dev_downcast_f32(uint64_t src_f32, uint64_t dst, uint64_t n, int32_t dt) {
    if (dst == 0 || dt == 0 || n == 0) return;
    dev_cast_launch(src_f32, dst, n, 0, dt);
}

typedef struct {
    uint64_t numel;
    int64_t rank;
    int64_t off_a;
    int64_t off_b;
    int64_t off_c;
    int64_t shape[8];
    int64_t st_a[8];
    int64_t st_b[8];
    int64_t st_c[8];
} DevStridedParamsHost;

static int32_t dev_cublaslt_gemm_batched(
    int32_t dt_code, int32_t ta, int32_t tb,
    int64_t batch, int64_t m, int64_t n, int64_t k,
    int64_t stride_a, int64_t stride_b, int64_t stride_c,
    float alpha, uint64_t d_a, uint64_t d_b, float beta, uint64_t d_c
) {
    if (batch <= 0 || m <= 0 || n <= 0) return 0;
    g_ops.lt_clock += 1u;
    int32_t slot = -1;
    uint64_t oldest = UINT64_MAX;
    for (int32_t i = 0; i < DEV_LT_CACHE_MAX; ++i) {
        DevLtCacheEntry* e = &g_ops.lt_cache[i];
        if (e->valid && e->dt_code == dt_code && e->ta == ta && e->tb == tb &&
            e->batch == batch && e->m == m && e->n == n && e->k == k &&
            e->sa == stride_a && e->sb == stride_b && e->sc == stride_c) {
            e->last_used = g_ops.lt_clock;
            return (int32_t)p_cublasLtMatmul(
                g_lt, e->desc, &alpha,
                (const void*)(uintptr_t)d_b, e->lb,
                (const void*)(uintptr_t)d_a, e->la,
                &beta,
                (const void*)(uintptr_t)d_c, e->lc,
                (void*)(uintptr_t)d_c, e->lc,
                &e->algo, (void*)(uintptr_t)g_train.ws, g_tr_ws_bytes, g_train.stream
            );
        }
        if (!e->valid && slot < 0) { slot = i; oldest = 0; }
        else if (e->valid && oldest > 0 && e->last_used < oldest) { oldest = e->last_used; slot = i; }
    }

    int32_t cuda_dt = (dt_code == 1) ? CUDA_R_16F : ((dt_code == 2) ? CUDA_R_16BF : CUDA_R_32F);
    int32_t compute_t = CUBLAS_COMPUTE_32F;
    int64_t lda = ta ? m : k;
    int64_t ldb = tb ? k : n;
    int64_t ldc = n;
    int32_t op_left = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t op_right = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    uint64_t b_rows = tb ? (uint64_t)k : (uint64_t)n;
    uint64_t b_cols = tb ? (uint64_t)n : (uint64_t)k;
    uint64_t a_rows = ta ? (uint64_t)m : (uint64_t)k;
    uint64_t a_cols = ta ? (uint64_t)k : (uint64_t)m;

    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t lb = NULL, la = NULL, lc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    cublasStatus_t st = p_cublasLtMatmulDescCreate(&desc, compute_t, CUDA_R_32F);
    if (st != 0) return st;
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_left, sizeof(op_left));
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_right, sizeof(op_right));
    p_cublasLtMatrixLayoutCreate(&lb, cuda_dt, b_rows, b_cols, ldb);
    p_cublasLtMatrixLayoutCreate(&la, cuda_dt, a_rows, a_cols, lda);
    p_cublasLtMatrixLayoutCreate(&lc, cuda_dt, (uint64_t)n, (uint64_t)m, ldc);
    if (batch > 1) {
        int32_t bc = (int32_t)batch;
        p_cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        p_cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        p_cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        p_cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
        p_cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
        p_cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));
    }
    p_cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = g_tr_ws_bytes;
    p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t hres;
    int returned = 0;
    st = p_cublasLtMatmulAlgoGetHeuristic(g_lt, desc, lb, la, lc, lc, pref, 1, &hres, &returned);
    p_cublasLtMatmulPreferenceDestroy(pref);
    if (st != 0 || returned <= 0) {
        p_cublasLtMatrixLayoutDestroy(lc);
        p_cublasLtMatrixLayoutDestroy(la);
        p_cublasLtMatrixLayoutDestroy(lb);
        p_cublasLtMatmulDescDestroy(desc);
        return (st != 0) ? (int32_t)st : -15;
    }
    st = p_cublasLtMatmul(
        g_lt, desc, &alpha,
        (const void*)(uintptr_t)d_b, lb,
        (const void*)(uintptr_t)d_a, la,
        &beta,
        (const void*)(uintptr_t)d_c, lc,
        (void*)(uintptr_t)d_c, lc,
        &hres.algo, (void*)(uintptr_t)g_train.ws, g_tr_ws_bytes, g_train.stream
    );
    if (st == 0 && slot >= 0) {
        DevLtCacheEntry* e = &g_ops.lt_cache[slot];
        if (e->valid) {
            p_cublasLtMatrixLayoutDestroy(e->lc);
            p_cublasLtMatrixLayoutDestroy(e->la);
            p_cublasLtMatrixLayoutDestroy(e->lb);
            p_cublasLtMatmulDescDestroy(e->desc);
        }
        e->valid = 1; e->dt_code = dt_code; e->ta = ta; e->tb = tb;
        e->batch = batch; e->m = m; e->n = n; e->k = k;
        e->sa = stride_a; e->sb = stride_b; e->sc = stride_c;
        e->last_used = g_ops.lt_clock;
        e->desc = desc; e->lb = lb; e->la = la; e->lc = lc; e->algo = hres.algo;
    } else {
        p_cublasLtMatrixLayoutDestroy(lc);
        p_cublasLtMatrixLayoutDestroy(la);
        p_cublasLtMatrixLayoutDestroy(lb);
        p_cublasLtMatmulDescDestroy(desc);
    }
    return (int32_t)st;
}

static size_t dev_calc_out_conv(uint64_t hi, uint64_t kh, int64_t sh, int64_t ph, int64_t dh) {
    return (size_t)(((int64_t)hi + 2 * ph - dh * ((int64_t)kh - 1) - 1) / sh + 1);
}

static size_t dev_calc_out_conv_tr(uint64_t hi, uint64_t kh, int64_t sh, int64_t ph, int64_t dh) {
    return (size_t)(((int64_t)hi - 1) * sh - 2 * ph + dh * ((int64_t)kh - 1) + 1);
}

static int32_t dev_affine_scan(
    int32_t op, int32_t dtype, const uint64_t* ptrs, uint64_t count,
    const int64_t* dims, uint64_t rank
) {
    if (dtype != 0 || count != (op == 56 ? 3u : 5u) || rank != 4) return -1;
    if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 || (dims[3] != 1 && dims[3] != dims[2])) return -1;
    uint64_t n = (uint64_t)dims[0], time = (uint64_t)dims[1];
    uint64_t width = (uint64_t)dims[2], stride = (uint64_t)dims[3];
    if (n > UINT64_MAX / sizeof(float) / time / width) return -1;
    uint64_t lanes = n * width, rows = n * time;
    uint64_t blocks = (lanes + 127) / 128, row_blocks = (rows + 3) / 4;
    if (blocks > 0x7fffffffu || (op == 57 && stride != width && row_blocks > 0x7fffffffu)) return -1;
    uint64_t a = ptrs[0], b = ptrs[1], c = ptrs[2];
    if (op == 56) {
        if (!g_ops.dfn_scan && dev_load_fn(&g_ops.dfn_scan, "d_affine_scan_f32")) return -11;
        void* args[] = { &a, &b, &c, &lanes, &time, &width, &stride };
        return p_cuLaunchKernel(g_ops.dfn_scan, (unsigned)blocks, 1, 1, 128, 1, 1, 0, g_train.stream, args, NULL);
    }
    if (!g_ops.dfn_scan_bwd && dev_load_fn(&g_ops.dfn_scan_bwd, "d_affine_scan_bwd_f32")) return -11;
    uint64_t da = ptrs[3], db = ptrs[4];
    void* args[] = { &a, &b, &c, &da, &db, &lanes, &time, &width, &stride };
    int32_t rc = p_cuLaunchKernel(g_ops.dfn_scan_bwd, (unsigned)blocks, 1, 1, 128, 1, 1, 0, g_train.stream, args, NULL);
    if (rc || stride == width) return rc;
    if (!g_ops.dfn_scan_reduce && dev_load_fn(&g_ops.dfn_scan_reduce, "d_affine_scan_reduce_f32")) return -11;
    void* reduction[] = { &b, &db, &da, &rows, &time, &width };
    return p_cuLaunchKernel(g_ops.dfn_scan_reduce, (unsigned)row_blocks, 1, 1, 128, 1, 1, 0, g_train.stream, reduction, NULL);
}

MARROW_API int32_t marrow_cuda_dev_sync(void) {
    if (!g_train.stream) return 0;
    return (int32_t)p_cuStreamSynchronize(g_train.stream);
}

static int32_t dev_masked_sdpa(
    uint64_t q, uint64_t k, uint64_t v, uint64_t mask, uint64_t dout,
    uint64_t result, uint64_t dk, uint64_t dv, uint64_t lse,
    const int64_t* ints, uint64_t n_ints, int32_t dtype_code, float scale
) {
    if (!g_ops.dfn_sdpa_masked) {
        fprintf(stderr, "marrow_cuda: rebuild train_ops.cubin for masked SDPA\n");
        return -11;
    }
    uint64_t heads = (uint64_t)ints[1], kv_heads = (uint64_t)ints[2];
    uint64_t sq = (uint64_t)ints[3], sk = (uint64_t)ints[4], width = (uint64_t)ints[5];
    uint64_t rows = (uint64_t)ints[0] * heads * sq;
    int32_t causal = (int32_t)ints[6];
    /* Legacy callers supplied a contiguous [Sq,Sk] mask in the input dtype. */
    int32_t mask_dt = n_ints >= 13 ? (int32_t)ints[8] : dtype_code;
    uint64_t sb = n_ints >= 13 ? (uint64_t)ints[9] : 0;
    uint64_t sh = n_ints >= 13 ? (uint64_t)ints[10] : 0;
    uint64_t si = n_ints >= 13 ? (uint64_t)ints[11] : sk;
    uint64_t sj = n_ints >= 13 ? (uint64_t)ints[12] : 1;
    if (!rows) return 0;
    if (!mask && sk) return -1;
    void* params[] = {
        &q, &k, &v, &mask, &dout, &result, &dk, &dv, &lse, &rows, &heads,
        &kv_heads, &sq, &sk, &width, &causal, &scale, &mask_dt, &sb, &sh, &si, &sj
    };
    return (int32_t)p_cuLaunchKernel(g_ops.dfn_sdpa_masked,
        (unsigned int)((rows + 3) / 4), 1, 1, 128, 1, 1, 0, g_train.stream, params, NULL);
}

MARROW_API int32_t marrow_cuda_dev_exec(
    int32_t op_id, int32_t dtype_code,
    const uint64_t* ptrs, uint64_t n_ptrs,
    const int64_t* ints, uint64_t n_ints,
    const float* floats, uint64_t n_floats
) {
    int32_t rc = dev_ensure_init();
    if (rc != 0) return rc;
    g_ops.scratch_off = 0;
    (void)n_ptrs; (void)n_ints; (void)n_floats;

    switch (op_id) {
        case 1: { /* FILL */
            uint64_t dst = ptrs[0];
            uint64_t n = (uint64_t)ints[0];
            float val = floats[0];
            void* params[4] = { &dst, &n, &val, &dtype_code };
            dev_launch_1d(g_ops.dfn_fill, n, params);
            return 0;
        }
        case 2: { /* CAST */
            uint64_t src = ptrs[0], dst = ptrs[1];
            uint64_t n = (uint64_t)ints[0];
            int32_t src_dt = (int32_t)ints[1];
            int32_t dst_dt = (int32_t)ints[2];
            dev_cast_launch(src, dst, n, src_dt, dst_dt);
            return 0;
        }
        case 3: { /* COPY_CONTIGUOUS */
            uint64_t src = ptrs[0], dst = ptrs[1];
            DevStridedParamsHost p;
            memset(&p, 0, sizeof(p));
            p.numel = (uint64_t)ints[0];
            p.rank = ints[1];
            p.off_a = ints[2];
            for (int d = 0; d < 8; ++d) p.shape[d] = ints[3 + d];
            for (int d = 0; d < 8; ++d) p.st_a[d] = ints[11 + d];
            void* params[4] = { &src, &dst, &p, &dtype_code };
            dev_launch_1d(g_ops.dfn_copy_contig, p.numel, params);
            return 0;
        }
        case 4: { /* UNARY */
            uint64_t src = ptrs[0], dst = ptrs[1];
            int32_t sub = (int32_t)ints[0];
            uint64_t n = (uint64_t)ints[1];
            float p0 = (n_floats > 0) ? floats[0] : 0.0f;
            float p1 = (n_floats > 1) ? floats[1] : 0.0f;
            void* params[7] = { &src, &dst, &n, &sub, &p0, &p1, &dtype_code };
            dev_launch_1d(g_ops.dfn_unary_fwd, n, params);
            return 0;
        }
        case 5: { /* UNARY_BWD */
            uint64_t g = ptrs[0], x = ptrs[1], y = ptrs[2], dx = ptrs[3];
            int32_t sub = (int32_t)ints[0];
            uint64_t n = (uint64_t)ints[1];
            float p0 = (n_floats > 0) ? floats[0] : 0.0f;
            float p1 = (n_floats > 1) ? floats[1] : 0.0f;
            void* params[9] = { &g, &x, &y, &dx, &n, &sub, &p0, &p1, &dtype_code };
            dev_launch_1d(g_ops.dfn_unary_bwd, n, params);
            return 0;
        }
        case 6: { /* BINARY */
            uint64_t a = ptrs[0], b = ptrs[1], out = ptrs[2];
            int32_t sub = (int32_t)ints[0];
            uint64_t n = (uint64_t)ints[1];
            int64_t rank = ints[2];
            if (rank == 0) {
                void* params[6] = { &a, &b, &out, &n, &sub, &dtype_code };
                dev_launch_1d(g_ops.dfn_bin_contig, n, params);
            } else {
                DevStridedParamsHost p;
                memset(&p, 0, sizeof(p));
                p.numel = n; p.rank = rank; p.off_a = ints[3]; p.off_b = ints[4];
                for (int d = 0; d < 8; ++d) p.shape[d] = ints[5 + d];
                for (int d = 0; d < 8; ++d) p.st_a[d] = ints[13 + d];
                for (int d = 0; d < 8; ++d) p.st_b[d] = ints[21 + d];
                void* params[6] = { &a, &b, &out, &p, &sub, &dtype_code };
                dev_launch_1d(g_ops.dfn_bin_bcast, n, params);
            }
            return 0;
        }
        case 7: { /* WHERE */
            uint64_t cond = ptrs[0], a = ptrs[1], b = ptrs[2], out = ptrs[3];
            uint64_t n = (uint64_t)ints[0];
            int32_t cond_dt = (int32_t)ints[1];
            int64_t rank = ints[2];
            if (rank == 0) {
                void* params[7] = { &cond, &a, &b, &out, &n, &cond_dt, &dtype_code };
                dev_launch_1d(g_ops.dfn_where_contig, n, params);
            } else {
                DevStridedParamsHost p;
                memset(&p, 0, sizeof(p));
                p.numel = n; p.rank = rank;
                for (int d = 0; d < 8; ++d) p.shape[d] = ints[3 + d];
                for (int d = 0; d < 8; ++d) p.st_c[d] = ints[11 + d];
                for (int d = 0; d < 8; ++d) p.st_a[d] = ints[19 + d];
                for (int d = 0; d < 8; ++d) p.st_b[d] = ints[27 + d];
                void* params[7] = { &cond, &a, &b, &out, &p, &cond_dt, &dtype_code };
                dev_launch_1d(g_ops.dfn_where_bcast, n, params);
            }
            return 0;
        }
        case 8: { /* GEMM */
            int32_t ta = (int32_t)ints[0], tb = (int32_t)ints[1];
            int64_t m = ints[2], n = ints[3], k = ints[4];
            float alpha = (n_floats > 0) ? floats[0] : 1.0f;
            float beta = (n_floats > 1) ? floats[1] : 0.0f;
            return dev_cublaslt_gemm_batched(dtype_code, ta, tb, 1, m, n, k, 0, 0, 0, alpha, ptrs[0], ptrs[1], beta, ptrs[2]);
        }
        case 9: { /* BMM */
            int64_t batch = ints[0];
            int32_t ta = (int32_t)ints[1], tb = (int32_t)ints[2];
            int64_t m = ints[3], n = ints[4], k = ints[5];
            int64_t sa = ints[6], sb = ints[7], sc = ints[8];
            float alpha = (n_floats > 0) ? floats[0] : 1.0f;
            float beta = (n_floats > 1) ? floats[1] : 0.0f;
            return dev_cublaslt_gemm_batched(dtype_code, ta, tb, batch, m, n, k, sa, sb, sc, alpha, ptrs[0], ptrs[1], beta, ptrs[2]);
        }
        case 10: { /* ADD_ROW_BIAS */
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            if (dtype_code == 0) {
                marrow_cuda_train_add_row_bias(ptrs[0], ptrs[1], rows, cols);
            } else {
                size_t need = dev_align256((size_t)(rows * cols) * 4) + dev_align256((size_t)cols * 4);
                if (dev_scratch_reserve(need) != 0) return -12;
                uint64_t yo = dev_upcast_f32(ptrs[0], rows * cols, dtype_code);
                uint64_t bf = dev_upcast_f32(ptrs[1], cols, dtype_code);
                marrow_cuda_train_add_row_bias(yo, bf, rows, cols);
                dev_downcast_f32(yo, ptrs[0], rows * cols, dtype_code);
            }
            return 0;
        }
        case 11: { /* SUM_ROWS */
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            if (dtype_code == 0) {
                marrow_cuda_train_sum_rows(ptrs[0], ptrs[1], rows, cols);
            } else {
                size_t need = dev_align256((size_t)(rows * cols) * 4) + dev_align256((size_t)cols * 4);
                if (dev_scratch_reserve(need) != 0) return -12;
                uint64_t xf = dev_upcast_f32(ptrs[0], rows * cols, dtype_code);
                uint64_t of = dev_scratch_alloc((size_t)cols * 4);
                marrow_cuda_train_sum_rows(xf, of, rows, cols);
                dev_downcast_f32(of, ptrs[1], cols, dtype_code);
            }
            return 0;
        }
        case 12: { /* RMSNORM_FWD */
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            int32_t has_w = (int32_t)ints[2];
            float eps = floats[0];
            size_t need = dev_align256((size_t)(rows * cols) * 8) + dev_align256((size_t)cols * 4) + dev_align256((size_t)rows * 4);
            if (dtype_code != 0 || !has_w || ptrs[3] == 0) {
                if (dev_scratch_reserve(need) != 0) return -12;
            }
            uint64_t xf = dev_upcast_f32(ptrs[0], rows * cols, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[1], cols, dtype_code) : dev_scratch_alloc((size_t)cols * 4);
            if (!has_w) {
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &wf, &cols, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, cols, fp);
            }
            uint64_t yf = (dtype_code == 0) ? ptrs[2] : dev_scratch_alloc((size_t)(rows * cols) * 4);
            uint64_t rs = ptrs[3] ? ptrs[3] : dev_scratch_alloc((size_t)rows * 4);
            marrow_cuda_train_rmsnorm_fwd(xf, wf, yf, rs, rows, cols, eps);
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[2], rows * cols, dtype_code);
            return 0;
        }
        case 13: { /* RMSNORM_BWD */
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            int32_t has_w = (int32_t)ints[2];
            float eps = (n_floats > 0) ? floats[0] : 1e-5f;
            size_t need = dev_align256((size_t)(rows * cols) * 16) + dev_align256((size_t)cols * 8) + dev_align256((size_t)rows * 4);
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], rows * cols, dtype_code);
            uint64_t xf = dev_upcast_f32(ptrs[1], rows * cols, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[2], cols, dtype_code) : dev_scratch_alloc((size_t)cols * 4);
            if (!has_w) {
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &wf, &cols, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, cols, fp);
            }
            uint64_t rs = ptrs[3];
            if (!rs) {
                rs = dev_scratch_alloc((size_t)rows * 4);
                uint64_t ty = dev_scratch_alloc((size_t)(rows * cols) * 4);
                marrow_cuda_train_rmsnorm_fwd(xf, wf, ty, rs, rows, cols, eps);
            }
            uint64_t dxf = (dtype_code == 0 && ptrs[4]) ? ptrs[4] : dev_scratch_alloc((size_t)(rows * cols) * 4);
            uint64_t dwf = (dtype_code == 0 && ptrs[5]) ? ptrs[5] : dev_scratch_alloc((size_t)cols * 4);
            marrow_cuda_train_zero(dwf, cols);
            marrow_cuda_train_rmsnorm_bwd(dyf, xf, wf, rs, dxf, dwf, rows, cols);
            if (dtype_code != 0 && ptrs[4]) dev_downcast_f32(dxf, ptrs[4], rows * cols, dtype_code);
            if (dtype_code != 0 && ptrs[5]) dev_downcast_f32(dwf, ptrs[5], cols, dtype_code);
            return 0;
        }
        case 14: { /* LAYERNORM_FWD */
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            int32_t has_w = (int32_t)ints[2], has_b = (int32_t)ints[3];
            float eps = floats[0];
            size_t need = dev_align256((size_t)(rows * cols) * 8) + dev_align256((size_t)cols * 8) + dev_align256((size_t)rows * 8);
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], rows * cols, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[1], cols, dtype_code) : dev_scratch_alloc((size_t)cols * 4);
            uint64_t bf = has_b ? dev_upcast_f32(ptrs[2], cols, dtype_code) : dev_scratch_alloc((size_t)cols * 4);
            if (!has_w) {
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &wf, &cols, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, cols, fp);
            }
            if (!has_b) marrow_cuda_train_zero(bf, cols);
            uint64_t yf = (dtype_code == 0) ? ptrs[3] : dev_scratch_alloc((size_t)(rows * cols) * 4);
            uint64_t mf = ptrs[4] ? ptrs[4] : dev_scratch_alloc((size_t)rows * 4);
            uint64_t rf = ptrs[5] ? ptrs[5] : dev_scratch_alloc((size_t)rows * 4);
            marrow_cuda_train_layernorm_fwd(xf, wf, bf, yf, mf, rf, rows, cols, eps);
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[3], rows * cols, dtype_code);
            return 0;
        }
        case 15: { /* LAYERNORM_BWD */
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            int32_t has_w = (int32_t)ints[2];
            float eps = (n_floats > 0) ? floats[0] : 1e-5f;
            size_t need = dev_align256((size_t)(rows * cols) * 16) + dev_align256((size_t)cols * 16) + dev_align256((size_t)rows * 8);
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], rows * cols, dtype_code);
            uint64_t xf = dev_upcast_f32(ptrs[1], rows * cols, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[2], cols, dtype_code) : dev_scratch_alloc((size_t)cols * 4);
            if (!has_w) {
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &wf, &cols, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, cols, fp);
            }
            uint64_t mf = ptrs[3], rf = ptrs[4];
            if (!mf || !rf) {
                mf = dev_scratch_alloc((size_t)rows * 4);
                rf = dev_scratch_alloc((size_t)rows * 4);
                uint64_t zb = dev_scratch_alloc((size_t)cols * 4);
                uint64_t ty = dev_scratch_alloc((size_t)(rows * cols) * 4);
                marrow_cuda_train_zero(zb, cols);
                marrow_cuda_train_layernorm_fwd(xf, wf, zb, ty, mf, rf, rows, cols, eps);
            }
            uint64_t dxf = (dtype_code == 0 && ptrs[5]) ? ptrs[5] : dev_scratch_alloc((size_t)(rows * cols) * 4);
            uint64_t dwf = (dtype_code == 0 && ptrs[6]) ? ptrs[6] : dev_scratch_alloc((size_t)cols * 4);
            uint64_t dbf = (dtype_code == 0 && ptrs[7]) ? ptrs[7] : dev_scratch_alloc((size_t)cols * 4);
            marrow_cuda_train_zero(dwf, cols);
            marrow_cuda_train_zero(dbf, cols);
            marrow_cuda_train_layernorm_bwd(dyf, xf, wf, mf, rf, dxf, dwf, dbf, rows, cols);
            if (dtype_code != 0 && ptrs[5]) dev_downcast_f32(dxf, ptrs[5], rows * cols, dtype_code);
            if (dtype_code != 0 && ptrs[6]) dev_downcast_f32(dwf, ptrs[6], cols, dtype_code);
            if (dtype_code != 0 && ptrs[7]) dev_downcast_f32(dbf, ptrs[7], cols, dtype_code);
            return 0;
        }
        case 16: { /* BATCHNORM2D_FWD */
            uint64_t b = (uint64_t)ints[0], ch = (uint64_t)ints[1], hw = (uint64_t)ints[2];
            int32_t has_w = (int32_t)ints[3], has_b = (int32_t)ints[4], has_rm = (int32_t)ints[5], training = (int32_t)ints[6];
            float eps = floats[0], mom = (n_floats > 1) ? floats[1] : 0.1f;
            uint64_t total = b * ch * hw;
            size_t need = dev_align256((size_t)total * 8) + dev_align256((size_t)ch * 24);
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], total, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[1], ch, dtype_code) : dev_scratch_alloc((size_t)ch * 4);
            uint64_t bf = has_b ? dev_upcast_f32(ptrs[2], ch, dtype_code) : dev_scratch_alloc((size_t)ch * 4);
            if (!has_w) {
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &wf, &ch, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, ch, fp);
            }
            if (!has_b) marrow_cuda_train_zero(bf, ch);
            uint64_t rm = has_rm ? ptrs[3] : dev_scratch_alloc((size_t)ch * 4);
            uint64_t rv = has_rm ? ptrs[4] : dev_scratch_alloc((size_t)ch * 4);
            if (!has_rm) {
                marrow_cuda_train_zero(rm, ch);
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &rv, &ch, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, ch, fp);
            }
            uint64_t yf = (dtype_code == 0) ? ptrs[5] : dev_scratch_alloc((size_t)total * 4);
            uint64_t sm = ptrs[6] ? ptrs[6] : dev_scratch_alloc((size_t)ch * 4);
            uint64_t sr = ptrs[7] ? ptrs[7] : dev_scratch_alloc((size_t)ch * 4);
            marrow_cuda_train_bn2d_fwd(xf, wf, bf, rm, rv, yf, sm, sr, b, ch, hw, eps, mom, training);
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[5], total, dtype_code);
            return 0;
        }
        case 17: { /* BATCHNORM2D_BWD */
            uint64_t b = (uint64_t)ints[0], ch = (uint64_t)ints[1], hw = (uint64_t)ints[2];
            int32_t has_w = (int32_t)ints[3];
            uint64_t total = b * ch * hw;
            size_t need = dev_align256((size_t)total * 12) + dev_align256((size_t)ch * 16);
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], total, dtype_code);
            uint64_t xf = dev_upcast_f32(ptrs[1], total, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[2], ch, dtype_code) : dev_scratch_alloc((size_t)ch * 4);
            if (!has_w) {
                float one = 1.0f; int32_t f32 = 0;
                void* fp[4] = { &wf, &ch, &one, &f32 };
                dev_launch_1d(g_ops.dfn_fill, ch, fp);
            }
            uint64_t dxf = (dtype_code == 0 && ptrs[5]) ? ptrs[5] : dev_scratch_alloc((size_t)total * 4);
            uint64_t dwf = (dtype_code == 0 && ptrs[6]) ? ptrs[6] : dev_scratch_alloc((size_t)ch * 4);
            uint64_t dbf = (dtype_code == 0 && ptrs[7]) ? ptrs[7] : dev_scratch_alloc((size_t)ch * 4);
            marrow_cuda_train_zero(dwf, ch);
            marrow_cuda_train_zero(dbf, ch);
            marrow_cuda_train_bn2d_bwd(dyf, xf, wf, ptrs[3], ptrs[4], dxf, dwf, dbf, b, ch, hw);
            if (dtype_code != 0 && ptrs[5]) dev_downcast_f32(dxf, ptrs[5], total, dtype_code);
            if (dtype_code != 0 && ptrs[6]) dev_downcast_f32(dwf, ptrs[6], ch, dtype_code);
            if (dtype_code != 0 && ptrs[7]) dev_downcast_f32(dbf, ptrs[7], ch, dtype_code);
            return 0;
        }
        case 18: { /* GROUPNORM_FWD */
            uint64_t b = (uint64_t)ints[0], ch = (uint64_t)ints[1], hw = (uint64_t)ints[2], groups = (uint64_t)ints[3];
            int32_t has_w = (int32_t)ints[4], has_b = (int32_t)ints[5];
            float eps = floats[0];
            uint64_t total = b * ch * hw;
            size_t need = dev_align256((size_t)total * 8) + dev_align256((size_t)ch * 8);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], total, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[1], ch, dtype_code) : 0;
            uint64_t bf = has_b ? dev_upcast_f32(ptrs[2], ch, dtype_code) : 0;
            uint64_t yf = (dtype_code == 0) ? ptrs[3] : dev_scratch_alloc((size_t)total * 4);
            uint64_t mf = ptrs[4], rf = ptrs[5];
            void* params[13] = { &xf, &wf, &bf, &yf, &mf, &rf, &b, &ch, &hw, &groups, &has_w, &has_b, &eps };
            p_cuLaunchKernel(g_ops.dfn_gn_fwd, (unsigned int)(b * groups), 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[3], total, dtype_code);
            return 0;
        }
        case 19: { /* GROUPNORM_BWD */
            uint64_t b = (uint64_t)ints[0], ch = (uint64_t)ints[1], hw = (uint64_t)ints[2], groups = (uint64_t)ints[3];
            int32_t has_w = (int32_t)ints[4], need_dx = (int32_t)ints[5], need_dw = (int32_t)ints[6], need_db = (int32_t)ints[7];
            uint64_t total = b * ch * hw;
            size_t need = dev_align256((size_t)total * 12) + dev_align256((size_t)ch * 12);
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], total, dtype_code);
            uint64_t xf = dev_upcast_f32(ptrs[1], total, dtype_code);
            uint64_t wf = has_w ? dev_upcast_f32(ptrs[2], ch, dtype_code) : 0;
            uint64_t mf = ptrs[3], rf = ptrs[4];
            uint64_t dxf = (dtype_code == 0 && ptrs[5]) ? ptrs[5] : (need_dx ? dev_scratch_alloc((size_t)total * 4) : 0);
            uint64_t dwf = (dtype_code == 0 && ptrs[6]) ? ptrs[6] : (need_dw ? dev_scratch_alloc((size_t)ch * 4) : 0);
            uint64_t dbf = (dtype_code == 0 && ptrs[7]) ? ptrs[7] : (need_db ? dev_scratch_alloc((size_t)ch * 4) : 0);
            if (need_dw && dwf) marrow_cuda_train_zero(dwf, ch);
            if (need_db && dbf) marrow_cuda_train_zero(dbf, ch);
            void* params[16] = { &dyf, &xf, &wf, &mf, &rf, &dxf, &dwf, &dbf, &b, &ch, &hw, &groups, &has_w, &need_dx, &need_dw, &need_db };
            p_cuLaunchKernel(g_ops.dfn_gn_bwd, (unsigned int)(b * groups), 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
            if (dtype_code != 0 && need_dx && ptrs[5]) dev_downcast_f32(dxf, ptrs[5], total, dtype_code);
            if (dtype_code != 0 && need_dw && ptrs[6]) dev_downcast_f32(dwf, ptrs[6], ch, dtype_code);
            if (dtype_code != 0 && need_db && ptrs[7]) dev_downcast_f32(dbf, ptrs[7], ch, dtype_code);
            return 0;
        }
        case 20: /* SOFTMAX_FWD */
        case 22: { /* LOG_SOFTMAX_FWD */
            uint64_t outer = (uint64_t)ints[0], dim_size = (uint64_t)ints[1], inner = (uint64_t)ints[2];
            int32_t log_mode = (op_id == 22) ? 1 : 0;
            uint64_t inp = ptrs[0], out = ptrs[1];
            void* params[7] = { &inp, &out, &outer, &dim_size, &inner, &log_mode, &dtype_code };
            p_cuLaunchKernel(g_ops.dfn_softmax_axis, (unsigned int)(outer * inner), 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
            return 0;
        }
        case 21: { /* SOFTMAX_BWD */
            uint64_t outer = (uint64_t)ints[0], dim_size = (uint64_t)ints[1], inner = (uint64_t)ints[2];
            uint64_t dy = ptrs[0], y = ptrs[1], dx = ptrs[2];
            void* params[7] = { &dy, &y, &dx, &outer, &dim_size, &inner, &dtype_code };
            p_cuLaunchKernel(g_ops.dfn_softmax_bwd, (unsigned int)(outer * inner), 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
            return 0;
        }
        case 63: { /* FLAG_NONFINITE */
            if (n_ptrs != 2 || n_ints != 1 || ints[0] < 0 || dtype_code < 0 || dtype_code > 2) return -1;
            if (!g_ops.dfn_flag_nonfinite && dev_load_fn(&g_ops.dfn_flag_nonfinite, "d_flag_nonfinite")) return -11;
            uint64_t src = ptrs[0], flag = ptrs[1], n = (uint64_t)ints[0];
            if (n == 0) return 0;
            void* args[] = { &src, &flag, &n, &dtype_code };
            return p_cuLaunchKernel(g_ops.dfn_flag_nonfinite, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, g_train.stream, args, NULL);
        }
        case 62: { /* CLASS_COUNT */
            if (n_ptrs != 2 || n_ints != 4 || ints[0] < 0 || ints[1] < 0) return -1;
            if (!g_ops.dfn_class_count && dev_load_fn(&g_ops.dfn_class_count, "d_class_count")) return -11;
            uint64_t input = ptrs[0], output = ptrs[1];
            int64_t count = ints[0], vocab = ints[1], skip = ints[2], enabled = ints[3];
            void* args[] = { &input, &output, &count, &vocab, &skip, &enabled };
            return p_cuLaunchKernel(g_ops.dfn_class_count, 1, 1, 1, 256, 1, 1, 0, g_train.stream, args, NULL);
        }
        case 23: { /* CROSS_ENTROPY_FWD_BWD */
            uint64_t rows = (uint64_t)ints[0], vocab = (uint64_t)ints[1];
            int64_t ignore_idx = ints[2];
            int32_t need_dl = (int32_t)ints[3];
            float ls = (n_floats > 0) ? floats[0] : 0.0f;
            float lscale = (n_floats > 1) ? floats[1] : 1.0f;
            float valid_cnt = (n_floats > 2) ? floats[2] : (float)rows;
            uint64_t logits = ptrs[0], tgts = ptrs[1], dlogits = ptrs[2], loss_out = ptrs[3];
            uint64_t one = 1;
            void* clear[] = { &loss_out, &one };
            int rc = p_cuLaunchKernel(g_train.fn_zero, 1, 1, 1, 256, 1, 1, 0, g_train.stream, clear, NULL);
            if (rc || !rows) return rc;
            void* params[12] = { &logits, &tgts, &dlogits, &loss_out, &rows, &vocab, &ignore_idx, &need_dl, &ls, &lscale, &valid_cnt, &dtype_code };
            return p_cuLaunchKernel(g_ops.dfn_ce_ext, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
        }
        case 24: { /* EMBEDDING_FWD (native typed, zero upcast scratch) */
            uint64_t n_ids = (uint64_t)ints[0], dim = (uint64_t)ints[1], vocab = (uint64_t)ints[2];
            uint64_t on = n_ids * dim;
            uint64_t w = ptrs[0], ids = ptrs[1], out = ptrs[2];
            void* params[7] = { &w, &ids, &out, &n_ids, &dim, &vocab, &dtype_code };
            dev_launch_1d(g_ops.dfn_emb_fwd_i64, on, params);
            return 0;
        }
        case 25: { /* EMBEDDING_BWD (native dout load, F32 atomic accumulate) */
            uint64_t n_ids = (uint64_t)ints[0], dim = (uint64_t)ints[1], vocab = (uint64_t)ints[2];
            uint64_t wn = vocab * dim, on = n_ids * dim;
            if (dtype_code != 0) {
                size_t need = dev_align256((size_t)wn * 4);
                if (dev_scratch_reserve(need) != 0) return -12;
            }
            uint64_t dout = ptrs[0], ids = ptrs[1];
            uint64_t dwf = (dtype_code == 0) ? ptrs[2] : dev_scratch_alloc((size_t)wn * 4);
            marrow_cuda_train_zero(dwf, wn);
            void* params[7] = { &dout, &ids, &dwf, &n_ids, &dim, &vocab, &dtype_code };
            dev_launch_1d(g_ops.dfn_emb_bwd_i64, on, params);
            if (dtype_code != 0) dev_downcast_f32(dwf, ptrs[2], wn, dtype_code);
            return 0;
        }
        case 26: /* ROPE_FWD */
        case 27: { /* ROPE_BWD */
            uint64_t tr = (uint64_t)ints[0], sl = (uint64_t)ints[1], hd = (uint64_t)ints[2];
            int64_t off = ints[3];
            float theta = floats[0];
            int32_t bwd = (op_id == 27) ? 1 : 0;
            uint64_t x = ptrs[0], y = ptrs[1];
            void* params[9] = { &x, &y, &tr, &sl, &hd, &off, &theta, &bwd, &dtype_code };
            dev_launch_1d(g_ops.dfn_rope_off, tr * (hd >> 1), params);
            return 0;
        }
        case 28: { /* SDPA_FWD */
            if (n_ptrs < 6 || n_ints < 8 || n_floats < 1) return -1;
            uint64_t b = (uint64_t)ints[0], h = (uint64_t)ints[1], kvh = (uint64_t)ints[2];
            uint64_t sq = (uint64_t)ints[3], sk = (uint64_t)ints[4], hd = (uint64_t)ints[5];
            int32_t is_causal = (int32_t)ints[6], has_mask = (int32_t)ints[7];
            float sc = floats[0];
            uint64_t qn = b * h * sq * hd, kvn = b * kvh * sk * hd;
            size_t need = ptrs[5] ? 0 : dev_align256((size_t)(b * h * sq) * 4);
            if (dtype_code != 0) {
                need += 2 * dev_align256((size_t)qn * 4) + 2 * dev_align256((size_t)kvn * 4);
            }
            if (need && dev_scratch_reserve(need) != 0) return -12;
            uint64_t qf = dev_upcast_f32(ptrs[0], qn, dtype_code);
            uint64_t kf = dev_upcast_f32(ptrs[1], kvn, dtype_code);
            uint64_t vf = dev_upcast_f32(ptrs[2], kvn, dtype_code);
            uint64_t of = (dtype_code == 0) ? ptrs[4] : dev_scratch_alloc((size_t)qn * 4);
            uint64_t lse = ptrs[5] ? ptrs[5] : dev_scratch_alloc((size_t)(b * h * sq) * 4);
            if (has_mask) {
                rc = dev_masked_sdpa(qf, kf, vf, ptrs[3], 0, of, 0, 0, lse, ints, n_ints, dtype_code, sc);
                if (rc != 0) return rc;
            } else {
                marrow_cuda_train_sdpa_fwd(qf, kf, vf, of, lse, b, h, kvh, sq, sk, hd, is_causal, sc);
            }
            if (dtype_code != 0) dev_downcast_f32(of, ptrs[4], qn, dtype_code);
            return 0;
        }
        case 29: { /* SDPA_BWD */
            if (n_ptrs < 9 || n_ints < 7 || n_floats < 1) return -1;
            int has_mask = n_ints >= 8 && ints[7];
            if (has_mask && n_ptrs < 10) return -1;
            uint64_t b = (uint64_t)ints[0], h = (uint64_t)ints[1], kvh = (uint64_t)ints[2];
            uint64_t sq = (uint64_t)ints[3], sk = (uint64_t)ints[4], hd = (uint64_t)ints[5];
            int32_t is_causal = (int32_t)ints[6];
            float sc = floats[0];
            uint64_t qn = b * h * sq * hd, kvn = b * kvh * sk * hd;
            size_t qbytes = dev_align256((size_t)qn * 4);
            size_t kvbytes = dev_align256((size_t)kvn * 4);
            size_t need = has_mask ? 0 : dev_align256((size_t)(b * h * sq) * 4);
            if (dtype_code != 0) {
                need += (has_mask ? 3 : 4) * qbytes + 4 * kvbytes;
            } else {
                if (!ptrs[6]) need += qbytes;
                if (!ptrs[7]) need += kvbytes;
                if (!ptrs[8]) need += kvbytes;
            }
            if (need && dev_scratch_reserve(need) != 0) return -12;
            uint64_t dof = dev_upcast_f32(ptrs[0], qn, dtype_code);
            uint64_t of = has_mask ? 0 : dev_upcast_f32(ptrs[1], qn, dtype_code);
            uint64_t qf = dev_upcast_f32(ptrs[2], qn, dtype_code);
            uint64_t kf = dev_upcast_f32(ptrs[3], kvn, dtype_code);
            uint64_t vf = dev_upcast_f32(ptrs[4], kvn, dtype_code);
            uint64_t lse = ptrs[5];
            uint64_t delta = has_mask ? 0 : dev_scratch_alloc((size_t)(b * h * sq) * 4);
            uint64_t dqf = (dtype_code == 0 && ptrs[6]) ? ptrs[6] : dev_scratch_alloc((size_t)qn * 4);
            uint64_t dkf = (dtype_code == 0 && ptrs[7]) ? ptrs[7] : dev_scratch_alloc((size_t)kvn * 4);
            uint64_t dvf = (dtype_code == 0 && ptrs[8]) ? ptrs[8] : dev_scratch_alloc((size_t)kvn * 4);
            if (has_mask) {
                if (kvn) {
                    marrow_cuda_train_zero(dkf, kvn);
                    marrow_cuda_train_zero(dvf, kvn);
                }
                rc = dev_masked_sdpa(qf, kf, vf, ptrs[9], dof, dqf, dkf, dvf, 0, ints, n_ints, dtype_code, sc);
                if (rc != 0) return rc;
            } else {
                marrow_cuda_train_sdpa_bwd(dof, of, qf, kf, vf, lse, delta, dqf, dkf, dvf, b, h, kvh, sq, sk, hd, is_causal, sc);
            }
            if (dtype_code != 0 && ptrs[6]) dev_downcast_f32(dqf, ptrs[6], qn, dtype_code);
            if (dtype_code != 0 && ptrs[7]) dev_downcast_f32(dkf, ptrs[7], kvn, dtype_code);
            if (dtype_code != 0 && ptrs[8]) dev_downcast_f32(dvf, ptrs[8], kvn, dtype_code);
            return 0;
        }
        case 30: { /* CONV2D_FWD (im2col + cuBLASLt GEMM for groups==1) */
            uint64_t b = (uint64_t)ints[0], ci = (uint64_t)ints[1], hi = (uint64_t)ints[2], wi = (uint64_t)ints[3];
            uint64_t co = (uint64_t)ints[4], kh = (uint64_t)ints[5], kw = (uint64_t)ints[6];
            int64_t sh = ints[7], sw = ints[8], ph = ints[9], pw = ints[10], dh = ints[11], dw = ints[12];
            uint64_t groups = (uint64_t)ints[13];
            int32_t has_b = (int32_t)ints[14];
            uint64_t ho = dev_calc_out_conv(hi, kh, sh, ph, dh);
            uint64_t wo = dev_calc_out_conv(wi, kw, sw, pw, dw);
            uint64_t xn = b * ci * hi * wi, wn = co * (ci / groups) * kh * kw, yn = b * co * ho * wo;
            uint64_t k_dim = ci * kh * kw, hw_o = ho * wo;
            uint64_t col_elems = k_dim * hw_o;
            size_t base_need = (dtype_code != 0) ? dev_align256((size_t)(xn + wn + yn + co) * 4) : 0u;
            int32_t use_im2col = (groups == 1u && col_elems > 0u && col_elems <= (64u << 20));
            size_t total_need = base_need + (use_im2col ? dev_align256((size_t)col_elems * 4) : 0u);
            if (total_need > 0u && dev_scratch_reserve(total_need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], xn, dtype_code);
            uint64_t wf = dev_upcast_f32(ptrs[1], wn, dtype_code);
            uint64_t bf = has_b ? dev_upcast_f32(ptrs[2], co, dtype_code) : 0;
            uint64_t yf = (dtype_code == 0) ? ptrs[3] : dev_scratch_alloc((size_t)yn * 4);
            if (use_im2col) {
                uint64_t col = dev_scratch_alloc((size_t)col_elems * 4);
                uint64_t x_stride = ci * hi * wi * 4u;
                uint64_t y_stride = co * hw_o * 4u;
                for (uint64_t bi = 0; bi < b; ++bi) {
                    uint64_t x_b = xf + bi * x_stride;
                    uint64_t y_b = yf + bi * y_stride;
                    void* ip[15] = { &x_b, &col, &ci, &hi, &wi, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw };
                    dev_launch_1d(g_ops.dfn_im2col, col_elems, ip);
                    int32_t grc = dev_cublaslt_gemm_batched(0, 0, 0, 1, (int64_t)co, (int64_t)hw_o, (int64_t)k_dim, 0, 0, 0, 1.0f, wf, col, 0.0f, y_b);
                    if (grc != 0) return grc;
                }
                if (has_b && bf) {
                    void* bp[5] = { &yf, &bf, &b, &co, &hw_o };
                    dev_launch_1d(g_ops.dfn_add_chan_bias, yn, bp);
                }
            } else {
                void* params[21] = { &xf, &wf, &bf, &yf, &b, &ci, &hi, &wi, &co, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw, &groups, &has_b };
                dev_launch_1d(g_ops.dfn_conv2d_fwd, yn, params);
            }
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[3], yn, dtype_code);
            return 0;
        }
        case 31: { /* CONV2D_BWD (im2col + cuBLASLt GEMM for groups==1) */
            uint64_t b = (uint64_t)ints[0], ci = (uint64_t)ints[1], hi = (uint64_t)ints[2], wi = (uint64_t)ints[3];
            uint64_t co = (uint64_t)ints[4], kh = (uint64_t)ints[5], kw = (uint64_t)ints[6];
            int64_t sh = ints[7], sw = ints[8], ph = ints[9], pw = ints[10], dh = ints[11], dw = ints[12];
            uint64_t groups = (uint64_t)ints[13];
            int32_t need_dx = (int32_t)ints[14], need_dw = (int32_t)ints[15], need_db = (int32_t)ints[16];
            uint64_t ho = dev_calc_out_conv(hi, kh, sh, ph, dh);
            uint64_t wo = dev_calc_out_conv(wi, kw, sw, pw, dw);
            uint64_t xn = b * ci * hi * wi, wn = co * (ci / groups) * kh * kw, yn = b * co * ho * wo;
            uint64_t k_dim = ci * kh * kw, hw_o = ho * wo;
            uint64_t col_elems = k_dim * hw_o;
            size_t base_need = (dtype_code != 0) ? dev_align256((size_t)(xn * 2 + wn * 2 + yn + co) * 4) : 0u;
            int32_t use_im2col = (groups == 1u && col_elems > 0u && col_elems <= (64u << 20));
            size_t total_need = base_need + (use_im2col ? dev_align256((size_t)col_elems * 4) : 0u);
            if (total_need > 0u && dev_scratch_reserve(total_need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], yn, dtype_code);
            uint64_t xf = dev_upcast_f32(ptrs[1], xn, dtype_code);
            uint64_t wf = dev_upcast_f32(ptrs[2], wn, dtype_code);
            uint64_t dxf = (dtype_code == 0) ? ptrs[3] : (need_dx ? dev_scratch_alloc((size_t)xn * 4) : 0);
            uint64_t dwf = (dtype_code == 0) ? ptrs[4] : (need_dw ? dev_scratch_alloc((size_t)wn * 4) : 0);
            uint64_t dbf = (dtype_code == 0) ? ptrs[5] : (need_db ? dev_scratch_alloc((size_t)co * 4) : 0);
            if (use_im2col) {
                uint64_t col = dev_scratch_alloc((size_t)col_elems * 4);
                uint64_t x_stride = ci * hi * wi * 4u;
                uint64_t y_stride = co * hw_o * 4u;
                if (need_dw && dwf) marrow_cuda_train_zero(dwf, wn);
                for (uint64_t bi = 0; bi < b; ++bi) {
                    uint64_t dy_b = dyf + bi * y_stride;
                    if (need_dw && dwf) {
                        uint64_t x_b = xf + bi * x_stride;
                        void* ip[15] = { &x_b, &col, &ci, &hi, &wi, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw };
                        dev_launch_1d(g_ops.dfn_im2col, col_elems, ip);
                        int32_t grc = dev_cublaslt_gemm_batched(0, 0, 1, 1, (int64_t)co, (int64_t)k_dim, (int64_t)hw_o, 0, 0, 0, 1.0f, dy_b, col, 1.0f, dwf);
                        if (grc != 0) return grc;
                    }
                    if (need_dx && dxf) {
                        uint64_t dx_b = dxf + bi * x_stride;
                        int32_t grc = dev_cublaslt_gemm_batched(0, 1, 0, 1, (int64_t)k_dim, (int64_t)hw_o, (int64_t)co, 0, 0, 0, 1.0f, wf, dy_b, 0.0f, col);
                        if (grc != 0) return grc;
                        void* cp[15] = { &col, &dx_b, &ci, &hi, &wi, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw };
                        dev_launch_1d(g_ops.dfn_col2im, ci * hi * wi, cp);
                    }
                }
                if (need_db && dbf) {
                    void* bp[5] = { &dyf, &dbf, &b, &co, &hw_o };
                    dev_launch_1d(g_ops.dfn_sum_nhw_init, co, bp);
                }
            } else {
                if (need_dx && dxf) marrow_cuda_train_zero(dxf, xn);
                if (need_dw && dwf) marrow_cuda_train_zero(dwf, wn);
                if (need_db && dbf) marrow_cuda_train_zero(dbf, co);
                void* params25[25] = { &dyf, &xf, &wf, &dxf, &dwf, &dbf, &b, &ci, &hi, &wi, &co, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw, &groups, &need_dx, &need_dw, &need_db };
                dev_launch_1d(g_ops.dfn_conv2d_bwd, yn, params25);
            }
            if (dtype_code != 0 && need_dx && ptrs[3]) dev_downcast_f32(dxf, ptrs[3], xn, dtype_code);
            if (dtype_code != 0 && need_dw && ptrs[4]) dev_downcast_f32(dwf, ptrs[4], wn, dtype_code);
            if (dtype_code != 0 && need_db && ptrs[5]) dev_downcast_f32(dbf, ptrs[5], co, dtype_code);
            return 0;
        }
        case 32: { /* CONV_TRANSPOSE2D_FWD */
            uint64_t b = (uint64_t)ints[0], ci = (uint64_t)ints[1], hi = (uint64_t)ints[2], wi = (uint64_t)ints[3];
            uint64_t co = (uint64_t)ints[4], kh = (uint64_t)ints[5], kw = (uint64_t)ints[6];
            int64_t sh = ints[7], sw = ints[8], ph = ints[9], pw = ints[10], dh = ints[11], dw = ints[12];
            uint64_t groups = (uint64_t)ints[13];
            int32_t has_b = (int32_t)ints[14];
            uint64_t ho = n_ints >= 17 ? (uint64_t)ints[15] : dev_calc_out_conv_tr(hi, kh, sh, ph, dh);
            uint64_t wo = n_ints >= 17 ? (uint64_t)ints[16] : dev_calc_out_conv_tr(wi, kw, sw, pw, dw);
            uint64_t xn = b * ci * hi * wi, wn = ci * (co / groups) * kh * kw, yn = b * co * ho * wo;
            size_t need = dev_align256((size_t)(xn + wn + yn + co) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], xn, dtype_code);
            uint64_t wf = dev_upcast_f32(ptrs[1], wn, dtype_code);
            uint64_t bf = has_b ? dev_upcast_f32(ptrs[2], co, dtype_code) : 0;
            uint64_t yf = (dtype_code == 0) ? ptrs[3] : dev_scratch_alloc((size_t)yn * 4);
            marrow_cuda_train_zero(yf, yn);
            void* params[21] = { &xf, &wf, &bf, &yf, &b, &ci, &hi, &wi, &co, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw, &groups, &has_b };
            dev_launch_1d(g_ops.dfn_conv_tr2d_fwd, xn, params);
            if (has_b && bf) {
                uint64_t hw = ho * wo;
                void* bp[5] = { &yf, &bf, &b, &co, &hw };
                dev_launch_1d(g_ops.dfn_add_chan_bias, yn, bp);
            }
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[3], yn, dtype_code);
            return 0;
        }
        case 33: { /* CONV_TRANSPOSE2D_BWD */
            uint64_t b = (uint64_t)ints[0], ci = (uint64_t)ints[1], hi = (uint64_t)ints[2], wi = (uint64_t)ints[3];
            uint64_t co = (uint64_t)ints[4], kh = (uint64_t)ints[5], kw = (uint64_t)ints[6];
            int64_t sh = ints[7], sw = ints[8], ph = ints[9], pw = ints[10], dh = ints[11], dw = ints[12];
            uint64_t groups = (uint64_t)ints[13];
            int32_t need_dx = (int32_t)ints[14], need_dw = (int32_t)ints[15], need_db = (int32_t)ints[16];
            uint64_t ho = n_ints >= 19 ? (uint64_t)ints[17] : dev_calc_out_conv_tr(hi, kh, sh, ph, dh);
            uint64_t wo = n_ints >= 19 ? (uint64_t)ints[18] : dev_calc_out_conv_tr(wi, kw, sw, pw, dw);
            uint64_t xn = b * ci * hi * wi, wn = ci * (co / groups) * kh * kw, yn = b * co * ho * wo;
            size_t need = dev_align256((size_t)(xn * 2 + wn * 2 + yn + co) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], yn, dtype_code);
            uint64_t xf = dev_upcast_f32(ptrs[1], xn, dtype_code);
            uint64_t wf = dev_upcast_f32(ptrs[2], wn, dtype_code);
            uint64_t dxf = (dtype_code == 0) ? ptrs[3] : (need_dx ? dev_scratch_alloc((size_t)xn * 4) : 0);
            uint64_t dwf = (dtype_code == 0) ? ptrs[4] : (need_dw ? dev_scratch_alloc((size_t)wn * 4) : 0);
            uint64_t dbf = (dtype_code == 0) ? ptrs[5] : (need_db ? dev_scratch_alloc((size_t)co * 4) : 0);
            if (need_dw && dwf) marrow_cuda_train_zero(dwf, wn);
            void* params[25] = { &dyf, &xf, &wf, &dxf, &dwf, &dbf, &b, &ci, &hi, &wi, &co, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw, &dh, &dw, &groups, &need_dx, &need_dw, &need_db };
            dev_launch_1d(g_ops.dfn_conv_tr2d_bwd, xn, params);
            if (need_db && dbf) {
                uint64_t hw = ho * wo;
                void* bp[5] = { &dyf, &dbf, &b, &co, &hw };
                dev_launch_1d(g_ops.dfn_sum_nhw_init, co, bp);
            }
            if (dtype_code != 0 && need_dx && ptrs[3]) dev_downcast_f32(dxf, ptrs[3], xn, dtype_code);
            if (dtype_code != 0 && need_dw && ptrs[4]) dev_downcast_f32(dwf, ptrs[4], wn, dtype_code);
            if (dtype_code != 0 && need_db && ptrs[5]) dev_downcast_f32(dbf, ptrs[5], co, dtype_code);
            return 0;
        }
        case 34: { /* POOL2D_FWD */
            int32_t kind = (int32_t)ints[0];
            uint64_t b = (uint64_t)ints[1], ch = (uint64_t)ints[2], hi = (uint64_t)ints[3], wi = (uint64_t)ints[4];
            uint64_t ho = (uint64_t)ints[5], wo = (uint64_t)ints[6], kh = (uint64_t)ints[7], kw = (uint64_t)ints[8];
            int64_t sh = ints[9], sw = ints[10], ph = ints[11], pw = ints[12];
            uint64_t xn = b * ch * hi * wi, yn = b * ch * ho * wo;
            size_t need = dev_align256((size_t)(xn + yn) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], xn, dtype_code);
            uint64_t yf = (dtype_code == 0) ? ptrs[1] : dev_scratch_alloc((size_t)yn * 4);
            uint64_t idxs = ptrs[2];
            void* params[16] = { &xf, &yf, &idxs, &kind, &b, &ch, &hi, &wi, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw };
            dev_launch_1d(g_ops.dfn_pool2d_fwd, yn, params);
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[1], yn, dtype_code);
            return 0;
        }
        case 35: { /* POOL2D_BWD */
            int32_t kind = (int32_t)ints[0];
            uint64_t b = (uint64_t)ints[1], ch = (uint64_t)ints[2], hi = (uint64_t)ints[3], wi = (uint64_t)ints[4];
            uint64_t ho = (uint64_t)ints[5], wo = (uint64_t)ints[6], kh = (uint64_t)ints[7], kw = (uint64_t)ints[8];
            int64_t sh = ints[9], sw = ints[10], ph = ints[11], pw = ints[12];
            uint64_t xn = b * ch * hi * wi, yn = b * ch * ho * wo;
            size_t need = dev_align256((size_t)(xn + yn) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], yn, dtype_code);
            uint64_t idxs = ptrs[1];
            uint64_t dxf = (dtype_code == 0) ? ptrs[2] : dev_scratch_alloc((size_t)xn * 4);
            marrow_cuda_train_zero(dxf, xn);
            void* params[16] = { &dyf, &idxs, &dxf, &kind, &b, &ch, &hi, &wi, &ho, &wo, &kh, &kw, &sh, &sw, &ph, &pw };
            dev_launch_1d(g_ops.dfn_pool2d_bwd, yn, params);
            if (dtype_code != 0) dev_downcast_f32(dxf, ptrs[2], xn, dtype_code);
            return 0;
        }
        case 36: { /* UPSAMPLE2D_FWD */
            int32_t kind = (int32_t)ints[0];
            uint64_t b = (uint64_t)ints[1], ch = (uint64_t)ints[2], hi = (uint64_t)ints[3], wi = (uint64_t)ints[4];
            uint64_t ho = (uint64_t)ints[5], wo = (uint64_t)ints[6];
            int32_t ac = (int32_t)ints[7];
            uint64_t xn = b * ch * hi * wi, yn = b * ch * ho * wo;
            size_t need = dev_align256((size_t)(xn + yn) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], xn, dtype_code);
            uint64_t yf = (dtype_code == 0) ? ptrs[1] : dev_scratch_alloc((size_t)yn * 4);
            void* params[10] = { &xf, &yf, &kind, &b, &ch, &hi, &wi, &ho, &wo, &ac };
            dev_launch_1d(g_ops.dfn_upsample_fwd, yn, params);
            if (dtype_code != 0) dev_downcast_f32(yf, ptrs[1], yn, dtype_code);
            return 0;
        }
        case 37: { /* UPSAMPLE2D_BWD */
            int32_t kind = (int32_t)ints[0];
            uint64_t b = (uint64_t)ints[1], ch = (uint64_t)ints[2], hi = (uint64_t)ints[3], wi = (uint64_t)ints[4];
            uint64_t ho = (uint64_t)ints[5], wo = (uint64_t)ints[6];
            int32_t ac = (int32_t)ints[7];
            uint64_t xn = b * ch * hi * wi, yn = b * ch * ho * wo;
            size_t need = dev_align256((size_t)(xn + yn) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t dyf = dev_upcast_f32(ptrs[0], yn, dtype_code);
            uint64_t dxf = (dtype_code == 0) ? ptrs[1] : dev_scratch_alloc((size_t)xn * 4);
            marrow_cuda_train_zero(dxf, xn);
            void* params[10] = { &dyf, &dxf, &kind, &b, &ch, &hi, &wi, &ho, &wo, &ac };
            dev_launch_1d(g_ops.dfn_upsample_bwd, yn, params);
            if (dtype_code != 0) dev_downcast_f32(dxf, ptrs[1], xn, dtype_code);
            return 0;
        }
        case 38: { /* REDUCE_AXIS (block-parallel warp reduction, native typed) */
            int32_t kind = (int32_t)ints[0];
            uint64_t outer = (uint64_t)ints[1], dim_size = (uint64_t)ints[2], inner = (uint64_t)ints[3];
            uint64_t out_n = outer * inner;
            uint64_t inp = ptrs[0], out = ptrs[1], idxs = ptrs[2];
            if (out_n > 0u) {
                void* params[8] = { &inp, &out, &idxs, &kind, &outer, &dim_size, &inner, &dtype_code };
                p_cuLaunchKernel(g_ops.dfn_reduce_axis, (unsigned int)out_n, 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
            }
            return 0;
        }
        case 39: { /* CAT */
            uint64_t outer = (uint64_t)ints[0], src_d = (uint64_t)ints[1], dst_d = (uint64_t)ints[2];
            uint64_t dst_off = (uint64_t)ints[3], inner = (uint64_t)ints[4];
            uint64_t src = ptrs[0], dst = ptrs[1];
            void* params[8] = { &src, &dst, &outer, &src_d, &dst_d, &dst_off, &inner, &dtype_code };
            dev_launch_1d(g_ops.dfn_cat_slice, outer * src_d * inner, params);
            return 0;
        }
        case 40: { /* SLICE_COPY */
            int32_t mode = (int32_t)ints[0];
            uint64_t outer = (uint64_t)ints[1], full_d = (uint64_t)ints[2], slice_d = (uint64_t)ints[3];
            int64_t start = ints[4], step = ints[5];
            uint64_t inner = (uint64_t)ints[6];
            uint64_t src = ptrs[0], dst = ptrs[1];
            void* params[10] = { &src, &dst, &mode, &outer, &full_d, &slice_d, &start, &step, &inner, &dtype_code };
            dev_launch_1d(g_ops.dfn_slice_copy, outer * slice_d * inner, params);
            return 0;
        }
        case 41: /* GATHER */
        case 42: { /* INDEX_SELECT */
            uint64_t outer = (uint64_t)ints[0], inp_d = (uint64_t)ints[1], idx_d = (uint64_t)ints[2], inner = (uint64_t)ints[3];
            uint64_t src = ptrs[0], idx = ptrs[1], dst = ptrs[2];
            int32_t dt = (int32_t)dtype_code, select = op_id == 42;
            void* params[9] = { &src, &idx, &dst, &outer, &inp_d, &idx_d, &inner, &dt, &select };
            dev_launch_1d(g_ops.dfn_index_copy, outer * idx_d * inner, params);
            return 0;
        }
        case 43: { /* SCATTER_ADD */
            int32_t mode = (int32_t)ints[0];
            uint64_t outer = (uint64_t)ints[1], dst_d = (uint64_t)ints[2], idx_d = (uint64_t)ints[3], inner = (uint64_t)ints[4];
            uint64_t src_n = outer * idx_d * inner, dst_n = outer * dst_d * inner;
            size_t need = dev_align256((size_t)(src_n + dst_n) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t sf = dev_upcast_f32(ptrs[0], src_n, dtype_code);
            uint64_t idx = ptrs[1];
            uint64_t df = (dtype_code == 0) ? ptrs[2] : dev_scratch_alloc((size_t)dst_n * 4);
            marrow_cuda_train_zero(df, dst_n);
            void* params[8] = { &sf, &idx, &df, &mode, &outer, &dst_d, &idx_d, &inner };
            dev_launch_1d(g_ops.dfn_scatter_add, src_n, params);
            if (dtype_code != 0) dev_downcast_f32(df, ptrs[2], dst_n, dtype_code);
            return 0;
        }
        case 44: { /* TOPK */
            uint64_t outer = (uint64_t)ints[0], dim_size = (uint64_t)ints[1], k = (uint64_t)ints[2], inner = (uint64_t)ints[3];
            int32_t largest = (int32_t)ints[4];
            uint64_t in_n = outer * dim_size * inner, out_n = outer * k * inner;
            size_t need = dev_align256((size_t)(in_n + out_n) * 4);
            if (dtype_code != 0 && dev_scratch_reserve(need) != 0) return -12;
            uint64_t xf = dev_upcast_f32(ptrs[0], in_n, dtype_code);
            uint64_t ov = (dtype_code == 0) ? ptrs[1] : dev_scratch_alloc((size_t)out_n * 4);
            uint64_t oi = ptrs[2];
            void* params[8] = { &xf, &ov, &oi, &outer, &dim_size, &k, &inner, &largest };
            dev_launch_1d(g_ops.dfn_topk, outer * inner, params);
            if (dtype_code != 0) dev_downcast_f32(ov, ptrs[1], out_n, dtype_code);
            return 0;
        }
        case 45: { /* ADAMW_STEP */
            uint64_t p = ptrs[0], g = ptrs[1], m = ptrs[2], v = ptrs[3];
            uint64_t n = (uint64_t)ints[0];
            int32_t decoupled = (int32_t)ints[1];
            float lr = floats[0], b1 = floats[1], b2 = floats[2], eps = floats[3], wd = floats[4], bc1 = floats[5], bc2 = floats[6];
            void* params[14] = { &p, &g, &m, &v, &n, &dtype_code, &decoupled, &lr, &b1, &b2, &eps, &wd, &bc1, &bc2 };
            dev_launch_1d(g_ops.dfn_adamw_typed, n, params);
            return 0;
        }
        case 46: { /* SGD_STEP */
            uint64_t p = ptrs[0], g = ptrs[1], vel = ptrs[2];
            uint64_t n = (uint64_t)ints[0];
            int32_t has_vel = (int32_t)ints[1], nesterov = (int32_t)ints[2];
            float lr = floats[0], mom = floats[1], damp = floats[2], wd = floats[3];
            void* params[11] = { &p, &g, &vel, &n, &dtype_code, &has_vel, &nesterov, &lr, &mom, &damp, &wd };
            dev_launch_1d(g_ops.dfn_sgd_typed, n, params);
            return 0;
        }
        case 47: { /* MUON_STEP (Newton-Schulz orthogonalization on GPU) */
            uint64_t p = ptrs[0], g = ptrs[1], mom = ptrs[2];
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
            int32_t ns_steps = (int32_t)ints[2];
            float lr = floats[0], beta = floats[1], wd = floats[2];
            uint64_t n = rows * cols;
            uint64_t tall = (rows > cols) ? 1u : 0u;
            uint64_t sq_dim = tall ? cols : rows;
            size_t need = dev_align256((size_t)n * 12) + dev_align256((size_t)(sq_dim * sq_dim) * 8) + 256u;
            if (dev_scratch_reserve(need) != 0) return -12;
            uint64_t gf = dev_upcast_f32(g, n, dtype_code);
            float one_c = 1.0f;
            void* lcp[6] = { &mom, &gf, &mom, &n, &beta, &one_c };
            dev_launch_1d(g_ops.dfn_linear_comb, n, lcp);
            uint64_t x = dev_scratch_alloc((size_t)n * 4);
            uint64_t x_new = dev_scratch_alloc((size_t)n * 4);
            uint64_t a_mat = dev_scratch_alloc((size_t)(sq_dim * sq_dim) * 4);
            uint64_t b_mat = dev_scratch_alloc((size_t)(sq_dim * sq_dim) * 4);
            uint64_t norm_sq = dev_scratch_alloc(16u);
            /* Nesterov: u = g + beta * mom (matches CPU Muon.step verbatim). */
            void* np[6] = { &gf, &mom, &x, &n, &one_c, &beta };
            dev_launch_1d(g_ops.dfn_linear_comb, n, np);
            marrow_cuda_train_zero(norm_sq, 1u);
            void* nsp[3] = { &x, &norm_sq, &n };
            unsigned int nblocks = (unsigned int)((n + 255u) / 256u);
            if (nblocks > 128u) nblocks = 128u;
            p_cuLaunchKernel(g_ops.dfn_norm_sq, nblocks, 1, 1, 256, 1, 1, 0, g_train.stream, nsp, NULL);
            float eps = 1e-7f;
            void* sip[4] = { &x, &norm_sq, &n, &eps };
            dev_launch_1d(g_ops.dfn_scale_inv_sqrt, n, sip);
            uint64_t sq_n = sq_dim * sq_dim;
            for (int32_t s = 0; s < ns_steps; ++s) {
                if (tall) {
                    dev_cublaslt_gemm_batched(0, 1, 0, 1, (int64_t)cols, (int64_t)cols, (int64_t)rows, 0, 0, 0, 1.0f, x, x, 0.0f, a_mat);
                } else {
                    dev_cublaslt_gemm_batched(0, 0, 1, 1, (int64_t)rows, (int64_t)rows, (int64_t)cols, 0, 0, 0, 1.0f, x, x, 0.0f, a_mat);
                }
                dev_cublaslt_gemm_batched(0, 0, 0, 1, (int64_t)sq_dim, (int64_t)sq_dim, (int64_t)sq_dim, 0, 0, 0, 2.0315f, a_mat, a_mat, 0.0f, b_mat);
                float cb = -4.7750f, ca = 1.0f;
                void* bp[6] = { &a_mat, &b_mat, &b_mat, &sq_n, &cb, &ca };
                dev_launch_1d(g_ops.dfn_linear_comb, sq_n, bp);
                if (tall) {
                    dev_cublaslt_gemm_batched(0, 0, 0, 1, (int64_t)rows, (int64_t)cols, (int64_t)cols, 0, 0, 0, 1.0f, x, b_mat, 0.0f, x_new);
                } else {
                    dev_cublaslt_gemm_batched(0, 0, 0, 1, (int64_t)rows, (int64_t)cols, (int64_t)rows, 0, 0, 0, 1.0f, b_mat, x, 0.0f, x_new);
                }
                float c0 = 3.4445f, c1 = 1.0f;
                void* xp[6] = { &x, &x_new, &x, &n, &c0, &c1 };
                dev_launch_1d(g_ops.dfn_linear_comb, n, xp);
            }
            float ratio = (rows > cols) ? sqrtf((float)rows / (float)cols) : 1.0f;
            void* up[7] = { &p, &x, &n, &dtype_code, &lr, &wd, &ratio };
            dev_launch_1d(g_ops.dfn_muon_update, n, up);
            return 0;
        }
        case 48: { /* DEQUANT_4BIT */
            uint64_t packed = ptrs[0], scales = ptrs[1], zeros = ptrs[2], out = ptrs[3];
            uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1], group_size = (uint64_t)ints[2];
            int32_t is_nf4 = (int32_t)ints[3];
            uint64_t total = rows * cols;
            void* params[9] = { &packed, &scales, &zeros, &out, &rows, &cols, &group_size, &is_nf4, &dtype_code };
            dev_launch_1d(g_ops.dfn_dequant_4bit, total, params);
            return 0;
        }
        case 53: { /* MOE_TOPK_ROUTER */
            if (!g_train.fn_e4_moe_topk_router || n_ptrs < 3 || n_ints < 4) return -1;
            uint64_t logits = ptrs[0], topk_idx = ptrs[1], topk_w = ptrs[2];
            uint64_t rows = (uint64_t)ints[0], num_experts = (uint64_t)ints[1], top_k = (uint64_t)ints[2];
            int32_t renorm = (int32_t)ints[3];
            void* params[7] = { &logits, &topk_idx, &topk_w, &rows, &num_experts, &top_k, &renorm };
            p_cuLaunchKernel(g_train.fn_e4_moe_topk_router, (unsigned int)rows, 1, 1, 32, 1, 1, 0, g_train.stream, params, NULL);
            return 0;
        }
        case 54: { /* FP8_GEMV (E4M3FN) */
            if (!g_train.fn_e4_fp8_gemv || n_ptrs < 3 || n_ints < 3 || n_floats < 1) return -1;
            uint64_t x = ptrs[0], w_fp8 = ptrs[1], y = ptrs[2];
            uint64_t n = (uint64_t)ints[0], k = (uint64_t)ints[1];
            int32_t add_to_out = (int32_t)ints[2];
            float w_scale = floats[0];
            void* params[7] = { &x, &w_fp8, &w_scale, &y, &n, &k, &add_to_out };
            unsigned int blocks = (unsigned int)((n + 7u) / 8u);
            p_cuLaunchKernel(g_train.fn_e4_fp8_gemv, blocks, 1, 1, 256, 1, 1, 0, g_train.stream, params, NULL);
            return 0;
        }
        case 55: { /* SSM_STEP (DeltaNet recurrent state update) */
            if (!g_train.fn_e4_ssm_step || n_ptrs < 5 || n_ints < 4 || n_floats < 1) return -1;
            uint64_t state = ptrs[0], q = ptrs[1], k = ptrs[2], v = ptrs[3], out = ptrs[4];
            uint64_t batch = (uint64_t)ints[0], heads = (uint64_t)ints[1], d_k = (uint64_t)ints[2], d_v = (uint64_t)ints[3];
            float decay = floats[0];
            void* params[10] = { &state, &q, &k, &v, &decay, &out, &batch, &heads, &d_k, &d_v };
            p_cuLaunchKernel(g_train.fn_e4_ssm_step, (unsigned int)(batch * heads), 1, 1, 128, 1, 1, 0, g_train.stream, params, NULL);
            return 0;
        }
        case 56: /* AFFINE_SCAN_FWD */
        case 57: /* AFFINE_SCAN_BWD */
            return dev_affine_scan(op_id, dtype_code, ptrs, n_ptrs, ints, n_ints);
        default:
            return -1;
    }
}
