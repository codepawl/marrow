/* Cross-platform streaming disk reader + dynamic CUDA runtime shim for marrow_run. */
#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "train_terminal.h"

#ifdef _WIN32
#include <direct.h>
extern uint32_t __stdcall GetModuleFileNameA(void* hModule, char* lpFilename, uint32_t nSize);
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "../../pkg/marrow_cuda/cuda_shim.c"
#include "model_scan.h"

uint64_t marrow_run_training_peak_bytes(void) { return g_train.peak_bytes; }

int32_t marrow_fs_mkdir_all(const uint8_t* path_ptr, uint64_t path_len) {
    char buf[2048];
    if (path_len == 0 || path_len >= sizeof(buf)) return -1;
    memcpy(buf, path_ptr, (size_t)path_len);
    buf[path_len] = '\0';
    for (uint64_t i = 1; i <= path_len; ++i) {
        if (buf[i] == '/' || buf[i] == '\\' || buf[i] == '\0') {
            char saved = buf[i];
            if (i == 2 && buf[1] == ':') continue;
            buf[i] = '\0';
            if (buf[0] != '\0') {
#ifdef _WIN32
                _mkdir(buf);
#else
                mkdir(buf, 0755);
#endif
            }
            buf[i] = saved;
        }
    }
    return 0;
}

static FILE* marrow_open_slice(const uint8_t* path_ptr, uint64_t path_len) {
    char buf[2048];
    if (path_len == 0 || path_len >= sizeof(buf)) {
        return NULL;
    }
    memcpy(buf, path_ptr, (size_t)path_len);
    buf[path_len] = '\0';
    return fopen(buf, "rb");
}

uint64_t marrow_fs_file_size(const uint8_t* path_ptr, uint64_t path_len) {
    FILE* file = marrow_open_slice(path_ptr, path_len);
    if (!file) {
        return 0;
    }
#ifdef _WIN32
    _fseeki64(file, 0, SEEK_END);
    int64_t size = _ftelli64(file);
#else
    fseeko(file, 0, SEEK_END);
    int64_t size = (int64_t)ftello(file);
#endif
    fclose(file);
    return size > 0 ? (uint64_t)size : 0;
}

int32_t marrow_fs_pread_bytes(const uint8_t* path_ptr, uint64_t path_len, uint64_t offset, uint8_t* dst, uint64_t count) {
    if (count == 0) {
        return 0;
    }
    FILE* file = marrow_open_slice(path_ptr, path_len);
    if (!file) {
        return -1;
    }
#ifdef _WIN32
    int seek_rc = _fseeki64(file, (int64_t)offset, SEEK_SET);
#else
    int seek_rc = fseeko(file, (off_t)offset, SEEK_SET);
#endif
    if (seek_rc != 0) {
        fclose(file);
        return -2;
    }
    size_t got = fread(dst, 1, (size_t)count, file);
    fclose(file);
    return got == (size_t)count ? 0 : -3;
}

int32_t marrow_fs_pread_f32(const uint8_t* path_ptr, uint64_t path_len, uint64_t offset, float* dst, uint64_t numel) {
    if (numel == 0) {
        return 0;
    }
    FILE* file = marrow_open_slice(path_ptr, path_len);
    if (!file) {
        return -1;
    }
#ifdef _WIN32
    int seek_rc = _fseeki64(file, (int64_t)offset, SEEK_SET);
#else
    int seek_rc = fseeko(file, (off_t)offset, SEEK_SET);
#endif
    if (seek_rc != 0) {
        fclose(file);
        return -2;
    }
    size_t got = fread(dst, sizeof(float), (size_t)numel, file);
    fclose(file);
    return got == (size_t)numel ? 0 : -3;
}

#include "pack_writer.h"

/* --- Unified marrow_run GPU/Accelerate dispatch (CUDA on Windows/Linux) --- */

#include "rocm_gemm.h"

static int run_try_cubin(const char* path) {
    if (!path || !path[0]) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fclose(f);
    return marrow_cuda_train_init(path, (uint64_t)strlen(path));
}

MARROW_API int32_t marrow_run_gpu_init(int32_t kind) {
    /* kind: 1 = cuda, 2 = metal */
    if (kind != 1) return -1;
    if (marrow_cuda_init() != 0) return -2;
    if (g_train.ready) return 0;
    const char* env_cubin = getenv("MARROW_CUDA_CUBIN");
    if (run_try_cubin(env_cubin) == 0) return 0;
    char exe[1024];
    exe[0] = '\0';
#ifdef _WIN32
    uint32_t el = GetModuleFileNameA(NULL, exe, (uint32_t)sizeof(exe));
    if (el > 0 && el < sizeof(exe)) {
        char* sep = strrchr(exe, '\\');
        char* fsep = strrchr(exe, '/');
        if (fsep && (!sep || fsep > sep)) sep = fsep;
        if (sep) {
            *sep = '\0';
            char cand[1200];
            snprintf(cand, sizeof(cand), "%s\\marrow_cuda_train_ops.cubin", exe);
            if (run_try_cubin(cand) == 0) return 0;
            snprintf(cand, sizeof(cand), "%s\\marrow_cuda_train_ops.fatbin", exe);
            if (run_try_cubin(cand) == 0) return 0;
            snprintf(cand, sizeof(cand), "%s\\..\\build\\marrow_cuda_train_ops.cubin", exe);
            if (run_try_cubin(cand) == 0) return 0;
            snprintf(cand, sizeof(cand), "%s\\..\\build\\marrow_cuda_train_ops.fatbin", exe);
            if (run_try_cubin(cand) == 0) return 0;
        }
    }
#else
    ssize_t el = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (el > 0) {
        exe[el] = '\0';
        char* sep = strrchr(exe, '/');
        if (sep) {
            *sep = '\0';
            char cand[1200];
            snprintf(cand, sizeof(cand), "%s/marrow_cuda_train_ops.cubin", exe);
            if (run_try_cubin(cand) == 0) return 0;
            snprintf(cand, sizeof(cand), "%s/marrow_cuda_train_ops.fatbin", exe);
            if (run_try_cubin(cand) == 0) return 0;
            snprintf(cand, sizeof(cand), "%s/../build/marrow_cuda_train_ops.cubin", exe);
            if (run_try_cubin(cand) == 0) return 0;
            snprintf(cand, sizeof(cand), "%s/../build/marrow_cuda_train_ops.fatbin", exe);
            if (run_try_cubin(cand) == 0) return 0;
        }
    }
#endif
    if (run_try_cubin("build/marrow_cuda_train_ops.cubin") == 0) return 0;
    if (run_try_cubin("build/marrow_cuda_train_ops.fatbin") == 0) return 0;
    if (run_try_cubin("../build/marrow_cuda_train_ops.cubin") == 0) return 0;
    if (run_try_cubin("../build/marrow_cuda_train_ops.fatbin") == 0) return 0;
    return -3;
}

MARROW_API int32_t marrow_run_gpu_sm(void) {
    if (marrow_cuda_init() != 0 || !p_cuDeviceGetAttribute) return 0;
    int maj = 0, min = 0;
    if (p_cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_devs[g_active_dev_idx]) != 0) return 0;
    if (p_cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_devs[g_active_dev_idx]) != 0) return 0;
    return maj * 10 + min;
}

MARROW_API int32_t marrow_run_has_packed_gguf(void) {
    if (marrow_run_gpu_init(1) != 0) return 0;
    kv_ensure_ggml_fns();
    return g_decode.fn_gguf_gemv && g_decode.fn_gguf_unpack && g_decode.fn_gguf_embed;
}

MARROW_API int32_t marrow_run_has_cuda(void) { return marrow_run_gpu_init(1) == 0 ? 1 : 0; }
MARROW_API int32_t marrow_run_has_metal(void) { return 0; }
MARROW_API int32_t marrow_run_has_accel(void) { return 0; }
MARROW_API int32_t marrow_run_set_device(int32_t dev_idx) {
    if (marrow_cuda_init() != 0) return -2;
    return marrow_cuda_set_device(dev_idx);
}

MARROW_API int32_t marrow_run_dev_alloc(uint64_t bytes, uint64_t* out_ptr) {
    return marrow_cuda_train_alloc(bytes, out_ptr);
}

MARROW_API void marrow_run_dev_free(uint64_t ptr) {
    marrow_cuda_train_free(ptr);
}

MARROW_API int32_t marrow_run_h2d_bytes(uint64_t dst, const uint8_t* src, uint64_t bytes) {
    return marrow_cuda_train_h2d_bytes(dst, src, bytes);
}

MARROW_API int32_t marrow_run_d2h_bytes(uint8_t* dst, uint64_t src, uint64_t bytes) {
    return marrow_cuda_train_d2h_bytes(dst, src, bytes);
}

MARROW_API int32_t marrow_run_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    return marrow_cuda_train_d2d(dst, src, bytes);
}

MARROW_API int32_t marrow_run_dev_exec(
    int32_t op_id, int32_t dtype_code,
    const uint64_t* ptrs, uint64_t n_ptrs,
    const int64_t* ints, uint64_t n_ints,
    const float* floats, uint64_t n_floats
) {
    return marrow_cuda_dev_exec(op_id, dtype_code, ptrs, n_ptrs, ints, n_ints, floats, n_floats);
}

MARROW_API int32_t marrow_run_dev_sync(void) {
    return marrow_cuda_dev_sync();
}

MARROW_API int32_t marrow_run_graph_begin(void) {
    if (!g_train.stream) return -1;
    g_train.graph_capturing = 1;
    CUresult cr = p_cuStreamBeginCapture_v2(g_train.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (cr != 0) {
        g_train.graph_capturing = 0;
        return (int32_t)cr;
    }
    return 0;
}

MARROW_API int32_t marrow_run_graph_end(uint64_t* out_exec) {
    if (!g_train.stream) {
        g_train.graph_capturing = 0;
        return -1;
    }
    CUgraph graph = NULL;
    CUresult cr = p_cuStreamEndCapture(g_train.stream, &graph);
    g_train.graph_capturing = 0;
    if (cr != 0) return (int32_t)cr;
    CUgraphExec exec = NULL;
    cr = p_cuGraphInstantiateWithFlags(&exec, graph, 0);
    p_cuGraphDestroy(graph);
    if (cr != 0) return (int32_t)cr;
    *out_exec = (uint64_t)(uintptr_t)exec;
    return 0;
}

MARROW_API int32_t marrow_run_graph_launch(uint64_t exec) {
    if (!exec || !g_train.stream) return -1;
    CUresult cr = p_cuGraphLaunch((CUgraphExec)(uintptr_t)exec, g_train.stream);
    if (cr != 0) return (int32_t)cr;
    return (int32_t)p_cuStreamSynchronize(g_train.stream);
}

MARROW_API void marrow_run_graph_destroy(uint64_t exec) {
    if (exec) p_cuGraphExecDestroy((CUgraphExec)(uintptr_t)exec);
}

MARROW_API int32_t marrow_run_accel_gemm_f32(
    int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    float alpha, const float* a, int64_t lda,
    const float* b, int64_t ldb,
    float beta, float* c, int64_t ldc
) {
    if (mr_rocm.error) return mr_rocm.error;
    int rc = mr_rocm_gemm(&mr_rocm, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    if (rc) mr_rocm.error = rc;
    return rc;
}

MARROW_API int32_t marrow_run_gpu_mem_info(uint64_t* out_free, uint64_t* out_total) {
    if (!out_free || !out_total) return -1;
    *out_free = 0u;
    *out_total = 0u;
    if (!p_cuMemGetInfo_v2) return -2;
    size_t free_b = 0u, total_b = 0u;
    if (p_cuMemGetInfo_v2(&free_b, &total_b) != 0) return -3;
    *out_free = (uint64_t)free_b;
    *out_total = (uint64_t)total_b;
    return 0;
}

MARROW_API int32_t marrow_run_kv_create(
    uint64_t depth, uint64_t dim, uint64_t hidden,
    uint64_t heads, uint64_t kv_heads, uint64_t vocab,
    float eps, float theta, uint64_t max_seq,
    int32_t mode, uint64_t group_size, uint64_t* out_handle
) {
    return marrow_cuda_kv_create(depth, dim, hidden, heads, kv_heads, vocab, eps, theta, max_seq, mode, group_size, out_handle);
}

MARROW_API void marrow_run_kv_single_prompt(uint64_t handle) {
    CudaKvSession* s = kv_get_session(handle);
    if (s) s->single_prompt = 1;
}

MARROW_API int32_t marrow_run_kv_set_head_dim(uint64_t handle, uint64_t head_dim) {
    return marrow_cuda_kv_set_head_dim(handle, head_dim);
}

MARROW_API int32_t marrow_run_kv_set_tied_lm_head(uint64_t handle, int32_t tied) {
    return marrow_cuda_kv_set_tied_lm_head(handle, tied);
}

static uint64_t g_marrow_run_kv_quant_start = 0u;

MARROW_API void marrow_run_kv_set_default_quant_start(uint64_t quant_start) {
    g_marrow_run_kv_quant_start = quant_start;
}

MARROW_API void marrow_run_kv_set_default_paged_only(int32_t on) {
    marrow_cuda_kv_set_default_paged_only(on);
}

MARROW_API int32_t marrow_run_kv_set_kv_dtype(uint64_t handle, int32_t kv_dtype) {
    int32_t rc = marrow_cuda_kv_set_kv_dtype(handle, kv_dtype);
    if (rc == 0 && g_marrow_run_kv_quant_start > 0u) {
        rc = marrow_cuda_kv_set_quant_start(handle, g_marrow_run_kv_quant_start);
    }
    return rc;
}

MARROW_API int32_t marrow_run_kv_set_arch_flags(
    uint64_t handle, int32_t ffn_act, int32_t rmsnorm_unit_offset,
    float attn_logit_softcap, float final_logit_softcap,
    uint64_t sliding_window, uint64_t swa_pattern
) {
    return marrow_cuda_kv_set_arch_flags(handle, ffn_act, rmsnorm_unit_offset, attn_logit_softcap, final_logit_softcap, sliding_window, swa_pattern);
}

MARROW_API int32_t marrow_run_kv_forward_hidden(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* hidden_out) {
    return marrow_cuda_kv_forward_hidden(handle, tokens, seq_q, hidden_out);
}

MARROW_API int32_t marrow_run_kv_forward_raw_hidden(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* hidden_out) {
    return marrow_cuda_kv_e4_forward_raw_hidden(handle, tokens, seq_q, hidden_out);
}

MARROW_API int32_t marrow_run_kv_set_rope_scaling(
    uint64_t handle, int32_t scale_type, float factor, float low_freq, float high_freq, uint64_t orig_ctx
) {
    return marrow_cuda_kv_set_rope_scaling(handle, scale_type, factor, low_freq, high_freq, orig_ctx);
}

MARROW_API int32_t marrow_run_kv_set_weight_f32(uint64_t handle, uint64_t index, const float* data, uint64_t numel) {
    return marrow_cuda_kv_set_weight_f32(handle, index, data, numel);
}

MARROW_API int32_t marrow_run_kv_set_weight_bf16(uint64_t handle, uint64_t index, const uint8_t* raw_bf16, uint64_t rows, uint64_t cols) {
    return marrow_cuda_kv_set_weight_bf16(handle, index, raw_bf16, rows, cols);
}

MARROW_API int32_t marrow_run_kv_set_weight_i8(
    uint64_t handle, uint64_t index,
    const uint8_t* qdata, uint64_t qlen,
    const float* scales, uint64_t slen,
    uint64_t rows, uint64_t cols
) {
    return marrow_cuda_kv_set_weight_i8(handle, index, qdata, qlen, scales, slen, rows, cols);
}

MARROW_API int32_t marrow_run_kv_set_weight_i4(
    uint64_t handle, uint64_t index,
    const uint8_t* packed, uint64_t plen,
    const float* scales, uint64_t slen,
    const float* zeros, uint64_t zlen,
    uint64_t rows, uint64_t cols, uint64_t group_size
) {
    return marrow_cuda_kv_set_weight_i4(handle, index, packed, plen, scales, slen, zeros, zlen, rows, cols, group_size);
}

MARROW_API int32_t marrow_run_kv_set_weight_ggml(
    uint64_t handle, uint64_t index, int32_t ggml_type,
    const uint8_t* raw_bytes, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    return kv_store_ggml(handle, index, ggml_type, raw_bytes, byte_len, rows, cols, 1);
}

MARROW_API int32_t marrow_run_kv_set_layer_aux(uint64_t handle, uint64_t layer, int32_t aux_kind, const float* data, uint64_t numel) {
    return marrow_cuda_kv_set_layer_aux(handle, layer, aux_kind, data, numel);
}

MARROW_API int32_t marrow_run_kv_finalize(uint64_t handle) {
    return marrow_cuda_kv_finalize(handle);
}

MARROW_API int32_t marrow_run_kv_reset(uint64_t handle) {
    return marrow_cuda_kv_e4_reset(handle);
}

MARROW_API int32_t marrow_run_kv_truncate(uint64_t handle, uint64_t new_pos) {
    return marrow_cuda_kv_e4_truncate(handle, new_pos);
}

MARROW_API int32_t marrow_run_kv_batch_create(uint64_t session_handle, uint64_t max_batch, uint64_t max_seq, uint64_t total_pages, uint64_t* out_pool) {
    return marrow_cuda_kv_batch_create(session_handle, max_batch, max_seq, total_pages, out_pool);
}

MARROW_API int32_t marrow_run_kv_batch_reset_slot(uint64_t pool_handle, uint64_t slot) {
    return marrow_cuda_kv_batch_reset_slot(pool_handle, slot);
}

MARROW_API int32_t marrow_run_kv_batch_decode_step(uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, float* logits_out) {
    return marrow_cuda_kv_batch_decode_step(pool_handle, tokens, slots, batch_n, logits_out);
}

MARROW_API int32_t marrow_run_kv_batch_decode_greedy(uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, uint32_t* out_tokens) {
    return marrow_cuda_kv_batch_decode_greedy(pool_handle, tokens, slots, batch_n, out_tokens);
}

MARROW_API int32_t marrow_run_kv_batch_step_no_logits(uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n) {
    return marrow_cuda_kv_batch_step_no_logits(pool_handle, tokens, slots, batch_n);
}

MARROW_API int32_t marrow_run_kv_batch_prefill_slot(uint64_t pool_handle, uint64_t slot, const uint32_t* tokens, uint64_t seq_q) {
    return marrow_cuda_kv_batch_prefill_slot(pool_handle, slot, tokens, seq_q);
}

MARROW_API void marrow_run_kv_batch_stats(uint64_t pool_handle, uint64_t* out_used, uint64_t* out_total) {
    marrow_cuda_kv_batch_stats(pool_handle, out_used, out_total);
}

MARROW_API int32_t marrow_run_kv_batch_fork_slot(uint64_t pool_handle, uint64_t src_slot, uint64_t dst_slot) {
    return marrow_cuda_kv_batch_fork_slot(pool_handle, src_slot, dst_slot);
}

MARROW_API uint64_t marrow_run_kv_batch_slot_pos(uint64_t pool_handle, uint64_t slot) {
    return marrow_cuda_kv_batch_slot_pos(pool_handle, slot);
}

MARROW_API void marrow_run_kv_batch_close(uint64_t pool_handle) {
    marrow_cuda_kv_batch_close(pool_handle);
}

MARROW_API int32_t marrow_run_kv_batch_lora_register(
    uint64_t pool_handle, int32_t adapter_id, uint64_t layer_idx, int32_t proj_kind,
    uint64_t rank, uint64_t in_dim, uint64_t out_dim, float scale, const float* h_a, const float* h_b
) {
    return marrow_cuda_kv_batch_lora_register(pool_handle, adapter_id, layer_idx, proj_kind, rank, in_dim, out_dim, scale, h_a, h_b);
}

MARROW_API int32_t marrow_run_kv_batch_set_slot_lora(uint64_t pool_handle, uint64_t slot, int32_t adapter_id) {
    return marrow_cuda_kv_batch_set_slot_lora(pool_handle, slot, adapter_id);
}

MARROW_API int32_t marrow_run_kv_forward_logits(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* logits_out) {
    return marrow_cuda_kv_e4_forward_logits(handle, tokens, seq_q, logits_out);
}

MARROW_API int32_t marrow_run_kv_forward_greedy(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_token) {
    return marrow_cuda_kv_e4_forward_greedy(handle, tokens, seq_q, out_token);
}

MARROW_API int32_t marrow_run_kv_decode_greedy_steps(uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t* out_tokens) {
    return marrow_cuda_kv_e4_decode_greedy_steps(handle, first_token, n_steps, out_tokens);
}

MARROW_API int32_t marrow_run_kv_verify_greedy(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_tokens) {
    return marrow_cuda_kv_verify_greedy(handle, tokens, seq_q, out_tokens);
}

MARROW_API uint64_t marrow_run_kv_pos(uint64_t handle) { return marrow_cuda_kv_pos(handle); }
MARROW_API uint64_t marrow_run_kv_weight_bytes(uint64_t handle) { return marrow_cuda_kv_weight_bytes(handle); }
MARROW_API uint64_t marrow_run_kv_kv_bytes(uint64_t handle) { return marrow_cuda_kv_kv_bytes(handle); }
MARROW_API void marrow_run_kv_close(uint64_t handle) { marrow_cuda_kv_e4_close(handle); }
MARROW_API uint64_t marrow_run_disk_cache_hits(void) { return marrow_cuda_train_get_disk_cache_hits(); }

#define MARROW_HYBRID_EMBEDDED 1
#include "../../pkg/marrow_cuda/marrow_hybrid_shim.c"

MARROW_API int32_t marrow_run_hybrid_last_error(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    return marrow_hybrid_last_error(dst, cap, out_len);
}
MARROW_API int32_t marrow_run_hybrid_create(
    uint64_t* out_handle, const int32_t* shape, uint64_t shape_len,
    const int32_t* layer_is_linear, uint64_t linear_len, float rms_eps, float rope_theta
) {
    return marrow_hybrid_create(out_handle, shape, shape_len, layer_is_linear, linear_len, rms_eps, rope_theta);
}
MARROW_API int32_t marrow_run_hybrid_load_tensor(
    uint64_t handle, const uint8_t* name_ptr, uint64_t name_len,
    int32_t ggml_type, const uint8_t* data, uint64_t byte_len, int32_t rows, int32_t cols
) {
    return marrow_hybrid_load_tensor(handle, name_ptr, name_len, ggml_type, data, byte_len, rows, cols);
}
MARROW_API int32_t marrow_run_hybrid_map_expert(
    uint64_t handle, const uint8_t* path, uint64_t path_len, const uint8_t* name, uint64_t name_len,
    int32_t type, uint64_t offset, uint64_t len, int32_t rows, int32_t cols
) {
    MhSession* s = (MhSession*)(uintptr_t)handle;
    char key[512];
    if (!s || !name || !name_len || name_len >= sizeof(key) || memchr(name, 0, (size_t)name_len)) return -1;
    if (!s->mmap_base && mh_map_model(s, path, path_len)) return -2;
    memcpy(key, name, (size_t)name_len);
    key[name_len] = 0;
    int rc = mh_bind_expert(s, key, type, rows, cols, offset, len);
    if (!rc && mh_mmap_prefetch_mode() == MH_PREFETCH_ALL) {
        uint64_t ram = mh_total_phys_ram_bytes();
        if (ram && s->mmap_len <= (ram * 3u) / 4u) {
            mh_prefetch_mmap_range((uint8_t*)s->mmap_base + offset, (size_t)len);
        }
    }
    return rc;
}
MARROW_API int32_t marrow_run_hybrid_load_mrw(
    uint64_t handle, const uint8_t* path_ptr, uint64_t path_len,
    uint64_t toc_offset, uint64_t toc_len, uint64_t n_tensors,
    uint64_t* out_ggml, uint64_t* out_f32
) {
    return marrow_hybrid_load_mrw(handle, path_ptr, path_len, toc_offset, toc_len, n_tensors, out_ggml, out_f32);
}
MARROW_API int32_t marrow_run_hybrid_prefill(uint64_t handle, const int32_t* ids, int32_t count, float* out_logits) {
    return marrow_hybrid_prefill(handle, ids, count, out_logits);
}
MARROW_API int32_t marrow_run_hybrid_decode_greedy(uint64_t handle, int32_t token_id, int32_t* out_next) {
    return marrow_hybrid_decode_greedy(handle, token_id, out_next);
}
MARROW_API int32_t marrow_run_hybrid_kv_len(uint64_t handle) { return marrow_hybrid_kv_len(handle); }
MARROW_API int32_t marrow_run_hybrid_reset(uint64_t handle) { return marrow_hybrid_reset(handle); }
MARROW_API int32_t marrow_run_hybrid_has_mtp(uint64_t handle) { return marrow_hybrid_has_mtp(handle); }
MARROW_API int32_t marrow_run_hybrid_draft_mtp(uint64_t handle, int32_t last_token, int32_t k, int32_t* out_drafts) {
    return marrow_hybrid_draft_mtp(handle, last_token, k, out_drafts);
}
MARROW_API int32_t marrow_run_hybrid_verify_greedy(uint64_t handle, const int32_t* tokens, int32_t count, int32_t* out_accepted, int32_t* out_tokens) {
    return marrow_hybrid_verify_greedy(handle, tokens, count, out_accepted, out_tokens);
}
MARROW_API int32_t marrow_run_hybrid_rollback(uint64_t handle, int32_t new_kv_len) {
    return marrow_hybrid_rollback(handle, new_kv_len);
}
MARROW_API void marrow_run_hybrid_close(uint64_t handle) { marrow_hybrid_close(handle); }

/* Muse Glimmer 1.5 native Metal engine is macOS-only in Milestone 1. */
MARROW_API int32_t marrow_run_glimmer_create(
    const uint8_t* path_ptr, uint64_t path_len,
    uint64_t data_start, uint64_t file_size,
    const uint32_t* u_cfg, uint64_t u_cfg_len,
    const float* f_cfg, uint64_t f_cfg_len,
    const uint8_t* is_swa, uint64_t is_swa_len,
    int32_t act_quant, int32_t kv_dtype,
    uint64_t* out_handle
) {
    (void)path_ptr; (void)path_len; (void)data_start; (void)file_size;
    (void)u_cfg; (void)u_cfg_len; (void)f_cfg; (void)f_cfg_len;
    (void)is_swa; (void)is_swa_len; (void)act_quant; (void)kv_dtype;
    if (out_handle) *out_handle = 0u;
    return -9;
}
MARROW_API int32_t marrow_run_glimmer_bind_weight(
    uint64_t handle, uint64_t slot_idx, uint32_t ggml_type,
    uint64_t abs_offset, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    (void)handle; (void)slot_idx; (void)ggml_type; (void)abs_offset; (void)byte_len; (void)rows; (void)cols;
    return -9;
}
MARROW_API int32_t marrow_run_glimmer_finalize(uint64_t handle) { (void)handle; return -9; }
MARROW_API int32_t marrow_run_glimmer_prefill(uint64_t handle, const uint32_t* tokens, uint64_t count, float* out_logits, uint64_t logits_cap, uint32_t* out_next) {
    (void)handle; (void)tokens; (void)count; (void)out_logits; (void)logits_cap; (void)out_next; return -9;
}
MARROW_API int32_t marrow_run_glimmer_decode_greedy(uint64_t handle, uint32_t token_id, uint32_t* out_next) {
    (void)handle; (void)token_id; if (out_next) *out_next = 0u; return -9;
}
MARROW_API int32_t marrow_run_glimmer_decode_steps(uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t* out_tokens) {
    (void)handle; (void)first_token; (void)n_steps; (void)out_tokens; return -9;
}
MARROW_API int32_t marrow_run_glimmer_reset(uint64_t handle) { (void)handle; return -9; }
MARROW_API int32_t marrow_run_glimmer_truncate(uint64_t handle, uint64_t new_pos) { (void)handle; (void)new_pos; return -9; }
MARROW_API int32_t marrow_run_glimmer_stats(uint64_t handle, uint64_t* out_u64, uint64_t u_cap, double* out_f64, uint64_t f_cap) {
    (void)handle; (void)out_u64; (void)u_cap; (void)out_f64; (void)f_cap; return -9;
}
MARROW_API int32_t marrow_run_glimmer_last_error(uint64_t handle, uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    static const char kMsg[] = "Muse Glimmer native Metal engine is macOS-only in Milestone 1";
    size_t n = sizeof(kMsg) - 1u;
    size_t c = (dst && cap > 0u) ? (n < (size_t)cap ? n : (size_t)cap) : 0u;
    (void)handle;
    if (out_len) *out_len = (uint64_t)c;
    if (c > 0u) memcpy(dst, kMsg, c);
    return -9;
}
MARROW_API void marrow_run_glimmer_close(uint64_t handle) { (void)handle; }
MARROW_API int32_t marrow_run_glimmer_set_exact_head(uint64_t handle, int32_t exact) { (void)handle; (void)exact; return -9; }
MARROW_API int32_t marrow_run_glimmer_verify_greedy(uint64_t handle, const uint32_t* tokens, uint64_t count, uint32_t* out_tokens) {
    (void)handle; (void)tokens; (void)count; (void)out_tokens; return -9;
}
MARROW_API int32_t marrow_run_glimmer_dflash_create(
    uint64_t target_handle, const uint8_t* path_ptr, uint64_t path_len, uint64_t file_size,
    const uint32_t* u_cfg, uint64_t u_cfg_len, const float* f_cfg, uint64_t f_cfg_len,
    const uint32_t* tap_layers, uint64_t n_taps, uint64_t* out_handle
) {
    (void)target_handle; (void)path_ptr; (void)path_len; (void)file_size;
    (void)u_cfg; (void)u_cfg_len; (void)f_cfg; (void)f_cfg_len;
    (void)tap_layers; (void)n_taps;
    if (out_handle) *out_handle = 0u;
    return -9;
}
MARROW_API int32_t marrow_run_glimmer_dflash_bind_weight(
    uint64_t handle, uint64_t slot_idx, uint32_t ggml_type,
    uint64_t abs_offset, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    (void)handle; (void)slot_idx; (void)ggml_type; (void)abs_offset; (void)byte_len; (void)rows; (void)cols;
    return -9;
}
MARROW_API int32_t marrow_run_glimmer_dflash_finalize(uint64_t handle) { (void)handle; return -9; }
MARROW_API int32_t marrow_run_glimmer_dflash_prefill_inject(uint64_t handle, const uint32_t* prompt_tokens, uint64_t count, uint32_t* out_first) {
    (void)handle; (void)prompt_tokens; (void)count; if (out_first) *out_first = 0u; return -9;
}
MARROW_API int32_t marrow_run_glimmer_dflash_decode_steps(
    uint64_t handle, const uint32_t* prompt_tokens, uint64_t prompt_len,
    uint32_t first_token, uint64_t max_tokens, uint32_t eos_token, uint32_t eot_token,
    uint32_t* out_tokens, uint64_t* out_count, uint64_t* out_stats_u64, double* out_stats_f64
) {
    (void)handle; (void)prompt_tokens; (void)prompt_len; (void)first_token;
    (void)max_tokens; (void)eos_token; (void)eot_token; (void)out_tokens; (void)out_stats_u64; (void)out_stats_f64;
    if (out_count) *out_count = 0u;
    return -9;
}
MARROW_API void marrow_run_glimmer_dflash_close(uint64_t handle) { (void)handle; }
MARROW_API int32_t marrow_run_glimmer_dflash_truncate(uint64_t handle, uint64_t new_pos) { (void)handle; (void)new_pos; return -9; }
MARROW_API int32_t marrow_run_glimmer_thermal_state(void) { return 0; }
