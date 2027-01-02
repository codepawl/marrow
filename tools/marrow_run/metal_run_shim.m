// Streaming disk reader + Metal + Apple Accelerate shim for marrow_run on macOS.
#import <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "train_terminal.h"
#include <sys/stat.h>

#include "../../pkg/marrow_metal/metal_shim.m"

int32_t marrow_fs_mkdir_all(const uint8_t* path_ptr, uint64_t path_len) {
    char buf[2048];
    if (path_len == 0 || path_len >= sizeof(buf)) return -1;
    memcpy(buf, path_ptr, (size_t)path_len);
    buf[path_len] = '\0';
    for (uint64_t i = 1; i <= path_len; ++i) {
        if (buf[i] == '/' || buf[i] == '\0') {
            char saved = buf[i];
            buf[i] = '\0';
            if (buf[0] != '\0') mkdir(buf, 0755);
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
    if (!file) return 0;
    fseeko(file, 0, SEEK_END);
    int64_t size = (int64_t)ftello(file);
    fclose(file);
    return size > 0 ? (uint64_t)size : 0;
}

int32_t marrow_fs_pread_bytes(const uint8_t* path_ptr, uint64_t path_len, uint64_t offset, uint8_t* dst, uint64_t count) {
    if (count == 0) return 0;
    FILE* file = marrow_open_slice(path_ptr, path_len);
    if (!file) return -1;
    if (fseeko(file, (off_t)offset, SEEK_SET) != 0) { fclose(file); return -2; }
    size_t got = fread(dst, 1, (size_t)count, file);
    fclose(file);
    return got == (size_t)count ? 0 : -3;
}

int32_t marrow_fs_pread_f32(const uint8_t* path_ptr, uint64_t path_len, uint64_t offset, float* dst, uint64_t numel) {
    if (numel == 0) return 0;
    FILE* file = marrow_open_slice(path_ptr, path_len);
    if (!file) return -1;
    if (fseeko(file, (off_t)offset, SEEK_SET) != 0) { fclose(file); return -2; }
    size_t got = fread(dst, sizeof(float), (size_t)numel, file);
    fclose(file);
    return got == (size_t)numel ? 0 : -3;
}

#include "pack_writer.h"

int32_t marrow_run_gpu_init(int32_t kind) {
    /* kind: 1 = cuda, 2 = metal */
    if (kind != 2) return -1;
    return marrow_metal_init();
}

int32_t marrow_run_has_packed_gguf(void) { return 1; }
int32_t marrow_run_has_cuda(void) { return 0; }
int32_t marrow_run_has_metal(void) { return marrow_metal_init() == 0 ? 1 : 0; }
int32_t marrow_run_has_accel(void) { return 1; }
int32_t marrow_run_has_rocm(void) { return 0; }
int32_t marrow_run_rocm_calls(void) { return 0; }
int32_t marrow_run_rocm_linear(uint64_t slot, uint64_t m, uint64_t n, uint64_t k,
                              const float* x, const float* weight, float* y) {
    (void)slot; (void)m; (void)n; (void)k; (void)x; (void)weight; (void)y;
    return -1;
}
uint64_t marrow_run_rocm_weight_bytes(uint64_t* uploads) {
    if (uploads) *uploads = 0;
    return 0;
}
uint64_t marrow_run_rocm_detail(uint8_t* dst, uint64_t cap) {
    (void)dst;
    (void)cap;
    return 0;
}
int32_t marrow_run_set_device(int32_t dev_idx) { return marrow_metal_set_device(dev_idx); }

int32_t marrow_run_dev_alloc(uint64_t bytes, uint64_t* out_ptr) {
    return marrow_metal_train_alloc(bytes, out_ptr);
}

void marrow_run_dev_free(uint64_t ptr) {
    marrow_metal_train_free(ptr);
}

int32_t marrow_run_h2d_bytes(uint64_t dst, const uint8_t* src, uint64_t bytes) {
    return marrow_metal_train_h2d_bytes(dst, src, bytes);
}

int32_t marrow_run_d2h_bytes(uint8_t* dst, uint64_t src, uint64_t bytes) {
    return marrow_metal_train_d2h_bytes(dst, src, bytes);
}

int32_t marrow_run_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    return marrow_metal_train_d2d(dst, src, bytes);
}

int32_t marrow_run_dev_exec(
    int32_t op_id, int32_t dtype_code,
    const uint64_t* ptrs, uint64_t n_ptrs,
    const int64_t* ints, uint64_t n_ints,
    const float* floats, uint64_t n_floats
) {
    return marrow_metal_dev_exec(op_id, dtype_code, ptrs, n_ptrs, ints, n_ints, floats, n_floats);
}

int32_t marrow_run_dev_sync(void) {
    return marrow_metal_dev_sync();
}

int32_t marrow_run_graph_begin(void) { return -1; }
int32_t marrow_run_graph_end(uint64_t* out_exec) { if (out_exec) *out_exec = 0; return -1; }
int32_t marrow_run_graph_launch(uint64_t exec) { (void)exec; return -1; }
void marrow_run_graph_destroy(uint64_t exec) { (void)exec; }

int32_t marrow_run_accel_gemm_f32(
    int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    float alpha, const float* a, int64_t lda,
    const float* b, int64_t ldb,
    float beta, float* c, int64_t ldc
) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    cblas_sgemm(
        CblasRowMajor,
        trans_a ? CblasTrans : CblasNoTrans,
        trans_b ? CblasTrans : CblasNoTrans,
        (int)m, (int)n, (int)k,
        alpha, a, (int)lda, b, (int)ldb,
        beta, c, (int)ldc
    );
    return 0;
}

uint64_t marrow_run_training_peak_bytes(void) {
    return g_device ? (uint64_t)[g_device currentAllocatedSize] : 0u;
}

int32_t marrow_run_gpu_mem_info(uint64_t* out_free, uint64_t* out_total) {
    if (!out_free || !out_total) return -1;
    *out_free = 0u;
    *out_total = 0u;
    id<MTLDevice> dev = g_device ? g_device : MTLCreateSystemDefaultDevice();
    if (!dev) return -2;
    uint64_t total_b = (uint64_t)[dev recommendedMaxWorkingSetSize];
    uint64_t used_b = (uint64_t)[dev currentAllocatedSize];
    *out_total = total_b;
    *out_free = total_b > used_b ? (total_b - used_b) : 0u;
    return 0;
}

int32_t marrow_run_gpu_sm(void) {
    return 0;
}

int32_t marrow_run_kv_create(
    uint64_t depth, uint64_t dim, uint64_t hidden,
    uint64_t heads, uint64_t kv_heads, uint64_t vocab,
    float eps, float theta, uint64_t max_seq,
    int32_t mode, uint64_t group_size, uint64_t* out_handle
) {
    return marrow_metal_kv_create(depth, dim, hidden, heads, kv_heads, vocab, eps, theta, max_seq, mode, group_size, out_handle);
}

void marrow_run_kv_single_prompt(uint64_t handle) {
    (void)handle;
}

int32_t marrow_run_kv_set_head_dim(uint64_t handle, uint64_t head_dim) {
    return marrow_metal_kv_set_head_dim(handle, head_dim);
}

int32_t marrow_run_kv_set_tied_lm_head(uint64_t handle, int32_t tied) {
    return marrow_metal_kv_set_tied_lm_head(handle, tied);
}

static uint64_t g_marrow_run_kv_quant_start = 0u;

void marrow_run_kv_set_default_quant_start(uint64_t quant_start) {
    g_marrow_run_kv_quant_start = quant_start;
}

void marrow_run_kv_set_default_paged_only(int32_t on) {
    marrow_metal_kv_set_default_paged_only(on);
}

int32_t marrow_run_kv_set_kv_dtype(uint64_t handle, int32_t kv_dtype) {
    int32_t rc = marrow_metal_kv_set_kv_dtype(handle, kv_dtype);
    if (rc == 0 && g_marrow_run_kv_quant_start > 0u) {
        rc = marrow_metal_kv_set_quant_start(handle, g_marrow_run_kv_quant_start);
    }
    return rc;
}

int32_t marrow_run_kv_set_arch_flags(
    uint64_t handle, int32_t ffn_act, int32_t rmsnorm_unit_offset,
    float attn_logit_softcap, float final_logit_softcap,
    uint64_t sliding_window, uint64_t swa_pattern
) {
    return marrow_metal_kv_set_arch_flags(handle, ffn_act, rmsnorm_unit_offset, attn_logit_softcap, final_logit_softcap, sliding_window, swa_pattern);
}

int32_t marrow_run_kv_forward_hidden(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* hidden_out) {
    return marrow_metal_kv_forward_hidden(handle, tokens, seq_q, hidden_out);
}

int32_t marrow_run_kv_forward_raw_hidden(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* hidden_out) {
    return marrow_metal_kv_e4_forward_raw_hidden(handle, tokens, seq_q, hidden_out);
}

int32_t marrow_run_kv_set_rope_scaling(
    uint64_t handle, int32_t scale_type, float factor, float low_freq, float high_freq, uint64_t orig_ctx
) {
    return marrow_metal_kv_set_rope_scaling(handle, scale_type, factor, low_freq, high_freq, orig_ctx);
}

int32_t marrow_run_kv_set_weight_f32(uint64_t handle, uint64_t index, const float* data, uint64_t numel) {
    return marrow_metal_kv_set_weight_f32(handle, index, data, numel);
}

int32_t marrow_run_kv_set_weight_bf16(uint64_t handle, uint64_t index, const uint8_t* raw_bf16, uint64_t rows, uint64_t cols) {
    return marrow_metal_kv_set_weight_bf16(handle, index, raw_bf16, rows, cols);
}

int32_t marrow_run_kv_set_weight_i8(
    uint64_t handle, uint64_t index,
    const uint8_t* qdata, uint64_t qlen,
    const float* scales, uint64_t slen,
    uint64_t rows, uint64_t cols
) {
    return marrow_metal_kv_set_weight_i8(handle, index, qdata, qlen, scales, slen, rows, cols);
}

int32_t marrow_run_kv_set_weight_i4(
    uint64_t handle, uint64_t index,
    const uint8_t* packed, uint64_t plen,
    const float* scales, uint64_t slen,
    const float* zeros, uint64_t zlen,
    uint64_t rows, uint64_t cols, uint64_t group_size
) {
    return marrow_metal_kv_set_weight_i4(handle, index, packed, plen, scales, slen, zeros, zlen, rows, cols, group_size);
}

int32_t marrow_run_kv_set_weight_ggml(
    uint64_t handle, uint64_t index, int32_t ggml_type,
    const uint8_t* raw_bytes, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    return marrow_metal_kv_set_weight_ggml(handle, index, ggml_type, raw_bytes, byte_len, rows, cols);
}

int32_t marrow_run_kv_set_layer_aux(uint64_t handle, uint64_t layer, int32_t aux_kind, const float* data, uint64_t numel) {
    return marrow_metal_kv_set_layer_aux(handle, layer, aux_kind, data, numel);
}

int32_t marrow_run_kv_finalize(uint64_t handle) { return marrow_metal_kv_finalize(handle); }
int32_t marrow_run_kv_reset(uint64_t handle) { return marrow_metal_kv_reset(handle); }
int32_t marrow_run_kv_truncate(uint64_t handle, uint64_t new_pos) { return marrow_metal_kv_truncate(handle, new_pos); }
int32_t marrow_run_kv_batch_create(uint64_t session_handle, uint64_t max_batch, uint64_t max_seq, uint64_t total_pages, uint64_t* out_pool) {
    return marrow_metal_kv_batch_create(session_handle, max_batch, max_seq, total_pages, out_pool);
}
int32_t marrow_run_kv_batch_reset_slot(uint64_t pool_handle, uint64_t slot) {
    return marrow_metal_kv_batch_reset_slot(pool_handle, slot);
}
int32_t marrow_run_kv_batch_decode_step(uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, float* logits_out) {
    return marrow_metal_kv_batch_decode_step(pool_handle, tokens, slots, batch_n, logits_out);
}

int32_t marrow_run_kv_batch_decode_greedy(uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n, uint32_t* out_tokens) {
    (void)pool_handle; (void)tokens; (void)slots; (void)batch_n; (void)out_tokens;
    return -1;
}
int32_t marrow_run_kv_batch_step_no_logits(uint64_t pool_handle, const uint32_t* tokens, const uint64_t* slots, uint64_t batch_n) {
    return marrow_metal_kv_batch_step_no_logits(pool_handle, tokens, slots, batch_n);
}
int32_t marrow_run_kv_batch_prefill_slot(uint64_t pool_handle, uint64_t slot, const uint32_t* tokens, uint64_t seq_q) {
    return marrow_metal_kv_batch_prefill_slot(pool_handle, slot, tokens, seq_q);
}
void marrow_run_kv_batch_stats(uint64_t pool_handle, uint64_t* out_used, uint64_t* out_total) {
    marrow_metal_kv_batch_stats(pool_handle, out_used, out_total);
}
int32_t marrow_run_kv_batch_fork_slot(uint64_t pool_handle, uint64_t src_slot, uint64_t dst_slot) {
    return marrow_metal_kv_batch_fork_slot(pool_handle, src_slot, dst_slot);
}
uint64_t marrow_run_kv_batch_slot_pos(uint64_t pool_handle, uint64_t slot) {
    return marrow_metal_kv_batch_slot_pos(pool_handle, slot);
}
void marrow_run_kv_batch_close(uint64_t pool_handle) {
    marrow_metal_kv_batch_close(pool_handle);
}

int32_t marrow_run_kv_batch_lora_register(
    uint64_t pool_handle, int32_t adapter_id, uint64_t layer_idx, int32_t proj_kind,
    uint64_t rank, uint64_t in_dim, uint64_t out_dim, float scale, const float* h_a, const float* h_b
) {
    (void)pool_handle; (void)adapter_id; (void)layer_idx; (void)proj_kind;
    (void)rank; (void)in_dim; (void)out_dim; (void)scale; (void)h_a; (void)h_b;
    return -1;
}

int32_t marrow_run_kv_batch_set_slot_lora(uint64_t pool_handle, uint64_t slot, int32_t adapter_id) {
    (void)pool_handle; (void)slot; (void)adapter_id;
    return (adapter_id < 0) ? 0 : -1;
}

int32_t marrow_run_kv_forward_logits(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, float* logits_out) {
    return marrow_metal_kv_forward_logits(handle, tokens, seq_q, logits_out);
}

int32_t marrow_run_kv_forward_greedy(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_token) {
    return marrow_metal_kv_forward_greedy(handle, tokens, seq_q, out_token);
}

int32_t marrow_run_kv_decode_greedy_steps(uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t* out_tokens) {
    return marrow_metal_kv_decode_greedy_steps(handle, first_token, n_steps, out_tokens);
}

int32_t marrow_run_kv_verify_greedy(uint64_t handle, const uint32_t* tokens, uint64_t seq_q, uint32_t* out_tokens) {
    return marrow_metal_kv_verify_greedy(handle, tokens, seq_q, out_tokens);
}

uint64_t marrow_run_kv_pos(uint64_t handle) { return marrow_metal_kv_pos(handle); }
uint64_t marrow_run_kv_weight_bytes(uint64_t handle) { return marrow_metal_kv_weight_bytes(handle); }
uint64_t marrow_run_kv_kv_bytes(uint64_t handle) { return marrow_metal_kv_kv_bytes(handle); }
void marrow_run_kv_close(uint64_t handle) { marrow_metal_kv_close(handle); }
uint64_t marrow_run_disk_cache_hits(void) { return 0u; }

int32_t marrow_run_hybrid_last_error(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    static const char kMsg[] = "CUDA hybrid Gated DeltaNet backend is unavailable on macOS Metal";
    size_t msg_len = sizeof(kMsg) - 1u;
    size_t copy_len = (dst && cap > 0u) ? (msg_len < (size_t)cap ? msg_len : (size_t)cap) : 0u;
    if (out_len) *out_len = (uint64_t)copy_len;
    if (copy_len > 0u) memcpy(dst, kMsg, copy_len);
    return -9;
}
int32_t marrow_run_hybrid_create(
    uint64_t* out_handle, const int32_t* shape, uint64_t shape_len,
    const int32_t* layer_is_linear, uint64_t linear_len, float rms_eps, float rope_theta
) {
    if (out_handle) *out_handle = 0u;
    (void)shape; (void)shape_len; (void)layer_is_linear; (void)linear_len; (void)rms_eps; (void)rope_theta;
    return -9;
}
int32_t marrow_run_hybrid_load_tensor(
    uint64_t handle, const uint8_t* name_ptr, uint64_t name_len,
    int32_t ggml_type, const uint8_t* data, uint64_t byte_len, int32_t rows, int32_t cols
) {
    (void)handle; (void)name_ptr; (void)name_len; (void)ggml_type; (void)data; (void)byte_len; (void)rows; (void)cols;
    return -9;
}
int32_t marrow_run_hybrid_map_expert(
    uint64_t handle, const uint8_t* path, uint64_t path_len, const uint8_t* name, uint64_t name_len,
    int32_t type, uint64_t offset, uint64_t len, int32_t rows, int32_t cols
) {
    (void)handle; (void)path; (void)path_len; (void)name; (void)name_len;
    (void)type; (void)offset; (void)len; (void)rows; (void)cols;
    return -9;
}
int32_t marrow_run_hybrid_load_mrw(
    uint64_t handle, const uint8_t* path_ptr, uint64_t path_len,
    uint64_t toc_offset, uint64_t toc_len, uint64_t n_tensors,
    uint64_t* out_ggml, uint64_t* out_f32
) {
    (void)handle; (void)path_ptr; (void)path_len;
    (void)toc_offset; (void)toc_len; (void)n_tensors;
    if (out_ggml) *out_ggml = 0;
    if (out_f32) *out_f32 = 0;
    return -9;
}
int32_t marrow_run_hybrid_prefill(uint64_t handle, const int32_t* ids, int32_t count, float* out_logits) {
    (void)handle; (void)ids; (void)count; (void)out_logits; return -9;
}
int32_t marrow_run_hybrid_decode_greedy(uint64_t handle, int32_t token_id, int32_t* out_next) {
    if (out_next) *out_next = 0;
    (void)handle; (void)token_id;
    return -9;
}
int32_t marrow_run_hybrid_kv_len(uint64_t handle) { (void)handle; return -9; }
int32_t marrow_run_hybrid_reset(uint64_t handle) { (void)handle; return -9; }
int32_t marrow_run_hybrid_has_mtp(uint64_t handle) { (void)handle; return 0; }
int32_t marrow_run_hybrid_draft_mtp(uint64_t handle, int32_t last_token, int32_t k, int32_t* out_drafts) {
    (void)handle; (void)last_token; (void)k; (void)out_drafts; return -9;
}
int32_t marrow_run_hybrid_verify_greedy(uint64_t handle, const int32_t* tokens, int32_t count, int32_t* out_accepted, int32_t* out_tokens) {
    if (out_accepted) *out_accepted = 0;
    (void)handle; (void)tokens; (void)count; (void)out_tokens; return -9;
}
int32_t marrow_run_hybrid_rollback(uint64_t handle, int32_t new_kv_len) {
    (void)handle; (void)new_kv_len; return -9;
}
#include "model_scan.h"
#include "../../pkg/marrow_metal/metal_glimmer.h"
#include "../../pkg/marrow_metal/metal_glimmer_dflash.h"

void marrow_run_hybrid_close(uint64_t handle) { (void)handle; }
