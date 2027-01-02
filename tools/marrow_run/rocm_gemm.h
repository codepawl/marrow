/* Optional host-tensor SGEMM provider. HIP and rocBLAS are loaded only on
 * discovery or explicit selection. The native CLI serializes backend calls.
 * rocBLAS uses column-major operands, so compute C^T = op(B)^T op(A)^T. */
#ifndef MARROW_RUN_ROCM_GEMM_H
#define MARROW_RUN_ROCM_GEMM_H

#include <limits.h>

typedef struct {
    void* data;
    int rows;
    int cols;
} MrRocmWeight;

typedef struct {
    void* hip;
    void* blas;
    void* handle;
    int (*count)(int*);
    int (*alloc)(void**, size_t);
    int (*release)(void*);
    int (*copy)(void*, size_t, const void*, size_t, size_t, size_t, int);
    int (*create)(void**);
    int (*destroy)(void*);
    int (*sgemm)(void*, int, int, int, int, int, const float*, const float*, int,
                 const float*, int, const float*, float*, int);
    void* buffers[3];
    size_t capacity[3];
    MrRocmWeight* weights;
    size_t weight_count;
    uint64_t weight_bytes;
    const char* library;
    const char* operation;
    int status;
    int attempted;
    int error;
    int calls;
} MrRocm;

static MrRocm mr_rocm;

static void mr_rocm_close(void) {
    MrRocm* r = &mr_rocm;
    for (size_t i = 0; i < r->weight_count; ++i) r->release(r->weights[i].data);
    free(r->weights);
    r->weights = NULL;
    r->weight_count = 0;
    r->weight_bytes = 0;
    for (int i = 0; i < 3; ++i) {
        if (r->buffers[i]) r->release(r->buffers[i]);
        r->buffers[i] = NULL;
        r->capacity[i] = 0;
    }
    if (r->handle) r->destroy(r->handle);
    r->handle = NULL;
}

MARROW_API uint64_t marrow_run_rocm_detail(uint8_t* dst, uint64_t cap) {
    MrRocm* r = &mr_rocm;
    if (!dst || !cap || !r->operation) return 0;
    const char* library = r->library ? r->library : "rocBLAS";
    int n = r->status
        ? snprintf((char*)dst, (size_t)cap, "%s: %s (status %d)", library, r->operation, r->status)
        : snprintf((char*)dst, (size_t)cap, "%s: %s", library, r->operation);
    if (n <= 0) return 0;
    return (uint64_t)n < cap ? (uint64_t)n : cap - 1;
}

static void* mr_rocm_library(MrRocm* r, const char* const* names) {
    for (int i = 0; names[i]; ++i) {
        void* h = shim_dlopen(names[i]);
        if (h) {
            r->library = names[i];
            return h;
        }
    }
    return NULL;
}

MARROW_API int32_t marrow_run_has_rocm(void) {
    MrRocm* r = &mr_rocm;
    if (r->attempted) return r->handle != NULL;
    r->attempted = 1;
#ifdef _WIN32
    const char* hip_names[] = {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll", NULL};
    const char* blas_names[] = {"rocblas.dll", NULL};
#else
    const char* hip_names[] = {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", NULL};
    const char* blas_names[] = {"librocblas.so", "librocblas.so.5", "librocblas.so.4", NULL};
#endif
    r->operation = "cannot load rocBLAS and its HIP dependencies";
    r->blas = mr_rocm_library(r, blas_names);
    if (!r->blas) return 0;
    /* Prefer the runtime already linked by rocBLAS on multi-version hosts. */
#ifdef _WIN32
    extern void* __stdcall GetModuleHandleA(const char*);
    for (int i = 0; hip_names[i]; ++i) {
        void* existing = GetModuleHandleA(hip_names[i]);
        if (!existing) continue;
        if (r->hip && r->hip != existing) {
            r->operation = "multiple HIP runtimes loaded";
            return 0;
        }
        r->hip = existing;
    }
#else
    if (shim_dlsym(r->blas, "hipGetDeviceCount")) r->hip = r->blas;
#endif
    r->operation = "cannot resolve HIP device count";
    if (!r->hip) r->hip = mr_rocm_library(r, hip_names);
    if (!r->hip) return 0;
    r->count = (int (*)(int*))shim_dlsym(r->hip, "hipGetDeviceCount");
    if (!r->count) return 0;
    int n = 0;
    r->operation = "hipGetDeviceCount found no usable GPU";
    r->status = r->count(&n);
    if (r->status || n < 1) return 0;
    r->operation = "missing HIP or rocBLAS entry point";
    r->alloc = (int (*)(void**, size_t))shim_dlsym(r->hip, "hipMalloc");
    r->release = (int (*)(void*))shim_dlsym(r->hip, "hipFree");
    r->copy = (int (*)(void*, size_t, const void*, size_t, size_t, size_t, int))
        shim_dlsym(r->hip, "hipMemcpy2D");
    r->create = (int (*)(void**))shim_dlsym(r->blas, "rocblas_create_handle");
    r->destroy = (int (*)(void*))shim_dlsym(r->blas, "rocblas_destroy_handle");
    r->sgemm = (int (*)(void*, int, int, int, int, int, const float*, const float*, int,
                        const float*, int, const float*, float*, int))shim_dlsym(r->blas, "rocblas_sgemm");
    if (!r->alloc || !r->release || !r->copy || !r->create || !r->destroy || !r->sgemm) return 0;
    void* handle = NULL;
    r->operation = "rocblas_create_handle failed";
    r->status = r->create(&handle);
    if (r->status || !handle) return 0;
    r->handle = handle;
    r->operation = "cannot register cleanup";
    if (atexit(mr_rocm_close) != 0) mr_rocm_close();
    if (r->handle) r->operation = NULL;
    return r->handle != NULL;
}

/* Called before writing model output. A CPU-only graph is not a ROCm run. */
MARROW_API int32_t marrow_run_rocm_calls(void) {
    return mr_rocm.error ? mr_rocm.error : mr_rocm.calls;
}

static int mr_rocm_reserve(MrRocm* r, int i, size_t rows, size_t cols) {
    if (cols > SIZE_MAX / sizeof(float) / rows) return -1;
    size_t bytes = rows * cols * sizeof(float);
    if (r->capacity[i] >= bytes) return 0;
    if (r->buffers[i]) {
        r->operation = "hipFree failed";
        r->status = r->release(r->buffers[i]);
        if (r->status) return -1;
    }
    r->buffers[i] = NULL;
    r->capacity[i] = 0;
    void* ptr = NULL;
    r->operation = "hipMalloc failed";
    r->status = r->alloc(&ptr, bytes);
    if (r->status || !ptr) return -1;
    r->buffers[i] = ptr;
    r->capacity[i] = bytes;
    return 0;
}

static int mr_rocm_upload(MrRocm* r, int slot, const float* src, int64_t stride, int rows, int cols) {
    const size_t width = (size_t)cols * sizeof(float);
    r->operation = "hipMemcpy2D upload failed";
    r->status = r->copy(r->buffers[slot], width, src, (size_t)stride * sizeof(float),
                   width, (size_t)rows, 1 /* hipMemcpyHostToDevice */);
    return r->status;
}

static int mr_rocm_product(
    MrRocm* r, int ta, int tb, int64_t m, int64_t n, int64_t k,
    float alpha, const float* a, int64_t lda, const float* b, int64_t ldb,
    float beta, float* c, int64_t ldc, const void* resident_b
) {
    if (!r->handle || r->error) return -1;
    if (m == 0 || n == 0) return 0;
    r->operation = "invalid dimensions, buffers or strides";
    if (!a || !b || !c || m < 0 || n < 0 || k <= 0 ||
        m > INT_MAX || n > INT_MAX || k > INT_MAX ||
        lda < (ta ? m : k) || ldb < (tb ? k : n) || ldc < n ||
        lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX) return -2;
    int ar = (int)(ta ? k : m);
    int ac = (int)(ta ? m : k);
    int br = (int)(tb ? n : k);
    int bc = (int)(tb ? k : n);
    if (mr_rocm_reserve(r, 0, ar, ac) || (!resident_b && mr_rocm_reserve(r, 1, br, bc)) ||
        mr_rocm_reserve(r, 2, (size_t)m, (size_t)n)) return -3;
    if (mr_rocm_upload(r, 0, a, lda, ar, ac) ||
        (!resident_b && mr_rocm_upload(r, 1, b, ldb, br, bc))) return -4;
    if (beta != 0.0f && mr_rocm_upload(r, 2, c, ldc, (int)m, (int)n)) return -4;
    enum { roc_none = 111, roc_transpose = 112 };
    r->operation = "rocblas_sgemm failed";
    r->status = r->sgemm(r->handle, tb ? roc_transpose : roc_none, ta ? roc_transpose : roc_none,
                 (int)n, (int)m, (int)k, &alpha, resident_b ? resident_b : r->buffers[1], bc, r->buffers[0], ac,
                 &beta, r->buffers[2], (int)n);
    if (r->status) return -5;
    size_t width = (size_t)n * sizeof(float);
    r->operation = "hipMemcpy2D download failed";
    r->status = r->copy(c, (size_t)ldc * sizeof(float), r->buffers[2], width, width,
                (size_t)m, 2 /* hipMemcpyDeviceToHost */);
    if (r->status) return -6;
    r->operation = NULL;
    if (r->calls < INT_MAX) ++r->calls;
    return 0;
}

static int mr_rocm_gemm(
    MrRocm* r, int ta, int tb, int64_t m, int64_t n, int64_t k,
    float alpha, const float* a, int64_t lda, const float* b, int64_t ldb,
    float beta, float* c, int64_t ldc
) {
    return mr_rocm_product(r, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, NULL);
}

/* One immutable model per CLI process. Only generate/chat use these slots.
 * Graph inputs are mutable and must always take the uncached SGEMM path. */
MARROW_API int32_t marrow_run_rocm_linear(
    uint64_t slot, uint64_t m, uint64_t n, uint64_t k,
    const float* x, const float* weight, float* y
) {
    MrRocm* r = &mr_rocm;
    if (!r->handle || r->error) return -1;
    r->operation = "invalid ROCm projection slot, dimensions or buffers";
    r->status = 0;
    if (!x || !weight || !y || !m || !n || !k || m > INT_MAX || n > INT_MAX || k > INT_MAX ||
        slot > r->weight_count || slot >= SIZE_MAX / sizeof(MrRocmWeight) ||
        n > SIZE_MAX / sizeof(float) / k) return -2;
    if (slot == r->weight_count) {
        size_t bytes = (size_t)n * k * sizeof(float);
        r->operation = "cannot grow ROCm projection table";
        MrRocmWeight* table = realloc(r->weights, (slot + 1) * sizeof(*table));
        if (!table) return -3;
        r->weights = table;
        void* data = NULL;
        r->operation = "hipMalloc for projection failed";
        r->status = r->alloc(&data, bytes);
        if (r->status || !data) return -3;
        size_t width = (size_t)k * sizeof(float);
        r->operation = "hipMemcpy2D projection upload failed";
        r->status = r->copy(data, width, weight, width, width, (size_t)n, 1);
        if (r->status) {
            r->release(data);
            return -4;
        }
        table[slot] = (MrRocmWeight){data, (int)n, (int)k};
        r->weight_count++;
        r->weight_bytes += bytes;
    }
    MrRocmWeight w = r->weights[slot];
    if (w.rows != (int)n || w.cols != (int)k) return -2;
    return mr_rocm_product(r, 0, 1, m, n, k, 1.0f, x, k, weight, k, 0.0f, y, n, w.data);
}

MARROW_API uint64_t marrow_run_rocm_weight_bytes(uint64_t* uploads) {
    if (uploads) *uploads = mr_rocm.weight_count;
    return mr_rocm.weight_bytes;
}

#endif
