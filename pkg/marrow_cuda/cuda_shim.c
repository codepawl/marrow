/*
 * Dynamic CUDA Driver API + cublasLt shim for marrow_cuda (zero hardcoded user paths).
 * Windows uses LoadLibraryA/GetProcAddress directly (no <windows.h> needed).
 * Linux uses dlopen/dlsym.
 *
 * Concurrency / device contract: global runtime state (`g_ctx`, `g_lt`, `g_tr_stream`,
 * `g_tr_pool`, `g_tr_gemm_cache`, and `g_live_events`) targets single-process, single-thread,
 * single-GPU execution on device 0. Callers sharing across host threads must serialize externally.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#ifdef _WIN32
#define MARROW_API __declspec(dllexport)
#define WINCALL __stdcall
extern void* WINCALL LoadLibraryA(const char* name);
extern void* WINCALL GetProcAddress(void* module, const char* name);
static void* shim_dlopen(const char* name) { return LoadLibraryA(name); }
static void* shim_dlsym(void* mod, const char* name) { return GetProcAddress(mod, name); }
#else
#define MARROW_API
#include <dlfcn.h>
static void* shim_dlopen(const char* name) { return dlopen(name, RTLD_NOW | RTLD_GLOBAL); }
static void* shim_dlsym(void* mod, const char* name) { return dlsym(mod, name); }
#endif

typedef int32_t CUresult;
typedef int32_t CUdevice;
typedef void* CUcontext;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUgraph;
typedef void* CUgraphExec;
typedef uint64_t CUdeviceptr;

typedef int32_t cublasStatus_t;
typedef void* cublasLtHandle_t;
typedef void* cublasLtMatmulDesc_t;
typedef void* cublasLtMatrixLayout_t;
typedef void* cublasLtMatmulPreference_t;

typedef struct {
    uint64_t opaque[8];
} cublasLtMatmulAlgo_t;

typedef struct {
    cublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    cublasStatus_t state;
    float wavesCount;
    int32_t reserved[4];
} cublasLtMatmulHeuristicResult_t;

/* Constants from CUDA / cublasLt headers */
#define CUDA_R_16F  2
#define CUDA_R_32F  0
#define CUDA_R_16BF 14
#define CUBLAS_COMPUTE_32F 68
#define CUBLAS_COMPUTE_32F_FAST_TF32 77
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#define CUBLASLT_MATMUL_DESC_TRANSA 3
#define CUBLASLT_MATMUL_DESC_TRANSB 4
#define CUBLASLT_MATMUL_DESC_EPILOGUE 7
#define CUBLASLT_MATMUL_DESC_BIAS_POINTER 8
#define CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE 26
#define CUBLASLT_EPILOGUE_BIAS 4
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES 1
#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT 5
#define CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET 6
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_MEMHOSTALLOC_PORTABLE 1
#define CU_STREAM_NON_BLOCKING 1
#define CU_STREAM_CAPTURE_MODE_GLOBAL 0
#define CU_EVENT_DEFAULT 0

static int g_initialized = 0;
static CUdevice g_device = 0;
static CUcontext g_ctx = NULL;
static cublasLtHandle_t g_lt = NULL;

static CUresult (*p_cuInit)(unsigned int) = NULL;
static CUresult (*p_cuGetErrorString)(CUresult, const char**) = NULL;
static CUresult (*p_cuDeviceGet)(CUdevice*, int) = NULL;
static CUresult (*p_cuDeviceGetAttribute)(int*, int, CUdevice) = NULL;
static CUresult (*p_cuDeviceTotalMem_v2)(size_t*, CUdevice) = NULL;
static CUresult (*p_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = NULL;
static CUresult (*p_cuCtxSetCurrent)(CUcontext) = NULL;
static CUresult (*p_cuMemAlloc_v2)(CUdeviceptr*, size_t) = NULL;
static CUresult (*p_cuMemFree_v2)(CUdeviceptr) = NULL;
static CUresult (*p_cuMemHostAlloc)(void**, size_t, unsigned int) = NULL;
static CUresult (*p_cuMemFreeHost)(void*) = NULL;
static CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = NULL;
static CUresult (*p_cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = NULL;
static CUresult (*p_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = NULL;
static CUresult (*p_cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = NULL;
static CUresult (*p_cuStreamCreate)(CUstream*, unsigned int) = NULL;
static CUresult (*p_cuStreamDestroy_v2)(CUstream) = NULL;
static CUresult (*p_cuStreamSynchronize)(CUstream) = NULL;
static CUresult (*p_cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = NULL;
static CUresult (*p_cuStreamBeginCapture_v2)(CUstream, int) = NULL;
static CUresult (*p_cuStreamEndCapture)(CUstream, CUgraph*) = NULL;
static CUresult (*p_cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = NULL;
static CUresult (*p_cuGraphLaunch)(CUgraphExec, CUstream) = NULL;
static CUresult (*p_cuGraphExecDestroy)(CUgraphExec) = NULL;
static CUresult (*p_cuGraphDestroy)(CUgraph) = NULL;
static CUresult (*p_cuEventCreate)(CUevent*, unsigned int) = NULL;
static CUresult (*p_cuEventDestroy_v2)(CUevent) = NULL;
static CUresult (*p_cuEventRecord)(CUevent, CUstream) = NULL;
static CUresult (*p_cuEventQuery)(CUevent) = NULL;
static CUresult (*p_cuEventSynchronize)(CUevent) = NULL;
static CUresult (*p_cuEventElapsedTime)(float*, CUevent, CUevent) = NULL;
static CUresult (*p_cuModuleLoadData)(CUmodule*, const void*) = NULL;
static CUresult (*p_cuModuleUnload)(CUmodule) = NULL;
static CUresult (*p_cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = NULL;
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                    unsigned int, unsigned int, unsigned int,
                                    unsigned int, CUstream, void**, void**) = NULL;

static cublasStatus_t (*p_cublasLtCreate)(cublasLtHandle_t*) = NULL;
static cublasStatus_t (*p_cublasLtMatmulDescCreate)(cublasLtMatmulDesc_t*, int32_t, int32_t) = NULL;
static cublasStatus_t (*p_cublasLtMatmulDescDestroy)(cublasLtMatmulDesc_t) = NULL;
static cublasStatus_t (*p_cublasLtMatmulDescSetAttribute)(cublasLtMatmulDesc_t, int32_t, const void*, size_t) = NULL;
static cublasStatus_t (*p_cublasLtMatrixLayoutCreate)(cublasLtMatrixLayout_t*, int32_t, uint64_t, uint64_t, int64_t) = NULL;
static cublasStatus_t (*p_cublasLtMatrixLayoutSetAttribute)(cublasLtMatrixLayout_t, int32_t, const void*, size_t) = NULL;
static cublasStatus_t (*p_cublasLtMatrixLayoutDestroy)(cublasLtMatrixLayout_t) = NULL;
static cublasStatus_t (*p_cublasLtMatmulPreferenceCreate)(cublasLtMatmulPreference_t*) = NULL;
static cublasStatus_t (*p_cublasLtMatmulPreferenceDestroy)(cublasLtMatmulPreference_t) = NULL;
static cublasStatus_t (*p_cublasLtMatmulPreferenceSetAttribute)(cublasLtMatmulPreference_t, int32_t, const void*, size_t) = NULL;
static cublasStatus_t (*p_cublasLtMatmulAlgoGetHeuristic)(cublasLtHandle_t, cublasLtMatmulDesc_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*) = NULL;
static cublasStatus_t (*p_cublasLtMatmul)(cublasLtHandle_t, cublasLtMatmulDesc_t,
    const void*, const void*, cublasLtMatrixLayout_t,
    const void*, cublasLtMatrixLayout_t,
    const void*, const void*, cublasLtMatrixLayout_t,
    void*, cublasLtMatrixLayout_t,
    const cublasLtMatmulAlgo_t*, void*, size_t, CUstream) = NULL;

static void log_cu_err(const char* op, CUresult cr) {
    if (cr == 0) return;
    const char* err_str = NULL;
    if (p_cuGetErrorString && p_cuGetErrorString(cr, &err_str) == 0 && err_str) {
        fprintf(stderr, "marrow_cuda: %s failed (CUresult=%d: %s)\n", op, cr, err_str);
    } else {
        fprintf(stderr, "marrow_cuda: %s failed (CUresult=%d)\n", op, cr);
    }
}

static uint64_t* g_live_events = NULL;
static size_t g_live_event_count = 0;
static size_t g_live_event_cap = 0;

static void track_live_event(uint64_t ev) {
    if (!ev) return;
    for (size_t i = 0; i < g_live_event_count; ++i) {
        if (g_live_events[i] == ev) return;
    }
    if (g_live_event_count == g_live_event_cap) {
        size_t ncap = g_live_event_cap ? g_live_event_cap * 2u : 64u;
        uint64_t* np = (uint64_t*)realloc(g_live_events, ncap * sizeof(uint64_t));
        if (!np) return;
        g_live_events = np;
        g_live_event_cap = ncap;
    }
    g_live_events[g_live_event_count++] = ev;
}

static int32_t untrack_live_event(uint64_t ev) {
    for (size_t i = 0; i < g_live_event_count; ++i) {
        if (g_live_events[i] == ev) {
            g_live_events[i] = g_live_events[--g_live_event_count];
            return 1;
        }
    }
    return 0;
}

static int32_t is_live_event(uint64_t ev) {
    for (size_t i = 0; i < g_live_event_count; ++i) {
        if (g_live_events[i] == ev) return 1;
    }
    return 0;
}

static void* load_cublas_lt(void) {
#ifdef _WIN32
    static const char* dll_names[] = { "cublasLt64_13.dll", "cublasLt64_12.dll" };
    static const char* subdirs[] = { "\\bin\\x64\\", "\\bin\\" };
    const char* cuda_path = getenv("CUDA_PATH");
    if (cuda_path && cuda_path[0]) {
        size_t base_len = strlen(cuda_path);
        char* path_buf = (char*)malloc(base_len + 64u);
        if (path_buf) {
            for (size_t di = 0; di < sizeof(dll_names) / sizeof(dll_names[0]); ++di) {
                for (size_t si = 0; si < sizeof(subdirs) / sizeof(subdirs[0]); ++si) {
                    snprintf(path_buf, base_len + 64u, "%s%s%s", cuda_path, subdirs[si], dll_names[di]);
                    void* mod = shim_dlopen(path_buf);
                    if (mod) { free(path_buf); return mod; }
                }
            }
            free(path_buf);
        }
    }
    for (size_t di = 0; di < sizeof(dll_names) / sizeof(dll_names[0]); ++di) {
        void* mod = shim_dlopen(dll_names[di]);
        if (mod) return mod;
    }
    return shim_dlopen("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.5\\bin\\x64\\cublasLt64_13.dll");
#else
    static const char* so_names[] = { "libcublasLt.so", "libcublasLt.so.13", "libcublasLt.so.12" };
    for (size_t i = 0; i < sizeof(so_names) / sizeof(so_names[0]); ++i) {
        void* mod = shim_dlopen(so_names[i]);
        if (mod) return mod;
    }
    return NULL;
#endif
}

MARROW_API int32_t marrow_cuda_init(void) {
    if (g_initialized) return 0;
#ifdef _WIN32
    void* cu_mod = shim_dlopen("nvcuda.dll");
#else
    void* cu_mod = shim_dlopen("libcuda.so.1");
#endif
    if (!cu_mod) return 10;
    void* lt_mod = load_cublas_lt();
    if (!lt_mod) return 11;

    p_cuInit = shim_dlsym(cu_mod, "cuInit");
    p_cuGetErrorString = shim_dlsym(cu_mod, "cuGetErrorString");
    p_cuDeviceGet = shim_dlsym(cu_mod, "cuDeviceGet");
    p_cuDeviceGetAttribute = shim_dlsym(cu_mod, "cuDeviceGetAttribute");
    p_cuDeviceTotalMem_v2 = shim_dlsym(cu_mod, "cuDeviceTotalMem_v2");
    p_cuDevicePrimaryCtxRetain = shim_dlsym(cu_mod, "cuDevicePrimaryCtxRetain");
    p_cuCtxSetCurrent = shim_dlsym(cu_mod, "cuCtxSetCurrent");
    p_cuMemAlloc_v2 = shim_dlsym(cu_mod, "cuMemAlloc_v2");
    p_cuMemFree_v2 = shim_dlsym(cu_mod, "cuMemFree_v2");
    p_cuMemHostAlloc = shim_dlsym(cu_mod, "cuMemHostAlloc");
    p_cuMemFreeHost = shim_dlsym(cu_mod, "cuMemFreeHost");
    p_cuMemcpyHtoD_v2 = shim_dlsym(cu_mod, "cuMemcpyHtoD_v2");
    p_cuMemcpyDtoH_v2 = shim_dlsym(cu_mod, "cuMemcpyDtoH_v2");
    p_cuMemcpyHtoDAsync_v2 = shim_dlsym(cu_mod, "cuMemcpyHtoDAsync_v2");
    p_cuMemcpyDtoHAsync_v2 = shim_dlsym(cu_mod, "cuMemcpyDtoHAsync_v2");
    p_cuStreamCreate = shim_dlsym(cu_mod, "cuStreamCreate");
    p_cuStreamDestroy_v2 = shim_dlsym(cu_mod, "cuStreamDestroy_v2");
    p_cuStreamSynchronize = shim_dlsym(cu_mod, "cuStreamSynchronize");
    p_cuStreamWaitEvent = shim_dlsym(cu_mod, "cuStreamWaitEvent");
    p_cuStreamBeginCapture_v2 = shim_dlsym(cu_mod, "cuStreamBeginCapture_v2");
    p_cuStreamEndCapture = shim_dlsym(cu_mod, "cuStreamEndCapture");
    p_cuGraphInstantiateWithFlags = shim_dlsym(cu_mod, "cuGraphInstantiateWithFlags");
    p_cuGraphLaunch = shim_dlsym(cu_mod, "cuGraphLaunch");
    p_cuGraphExecDestroy = shim_dlsym(cu_mod, "cuGraphExecDestroy");
    p_cuGraphDestroy = shim_dlsym(cu_mod, "cuGraphDestroy");
    p_cuEventCreate = shim_dlsym(cu_mod, "cuEventCreate");
    p_cuEventDestroy_v2 = shim_dlsym(cu_mod, "cuEventDestroy_v2");
    p_cuEventRecord = shim_dlsym(cu_mod, "cuEventRecord");
    p_cuEventQuery = shim_dlsym(cu_mod, "cuEventQuery");
    p_cuEventSynchronize = shim_dlsym(cu_mod, "cuEventSynchronize");
    p_cuEventElapsedTime = shim_dlsym(cu_mod, "cuEventElapsedTime");
    p_cuModuleLoadData = shim_dlsym(cu_mod, "cuModuleLoadData");
    p_cuModuleUnload = shim_dlsym(cu_mod, "cuModuleUnload");
    p_cuModuleGetFunction = shim_dlsym(cu_mod, "cuModuleGetFunction");
    p_cuLaunchKernel = shim_dlsym(cu_mod, "cuLaunchKernel");

    p_cublasLtCreate = shim_dlsym(lt_mod, "cublasLtCreate");
    p_cublasLtMatmulDescCreate = shim_dlsym(lt_mod, "cublasLtMatmulDescCreate");
    p_cublasLtMatmulDescDestroy = shim_dlsym(lt_mod, "cublasLtMatmulDescDestroy");
    p_cublasLtMatmulDescSetAttribute = shim_dlsym(lt_mod, "cublasLtMatmulDescSetAttribute");
    p_cublasLtMatrixLayoutCreate = shim_dlsym(lt_mod, "cublasLtMatrixLayoutCreate");
    p_cublasLtMatrixLayoutSetAttribute = shim_dlsym(lt_mod, "cublasLtMatrixLayoutSetAttribute");
    p_cublasLtMatrixLayoutDestroy = shim_dlsym(lt_mod, "cublasLtMatrixLayoutDestroy");
    p_cublasLtMatmulPreferenceCreate = shim_dlsym(lt_mod, "cublasLtMatmulPreferenceCreate");
    p_cublasLtMatmulPreferenceDestroy = shim_dlsym(lt_mod, "cublasLtMatmulPreferenceDestroy");
    p_cublasLtMatmulPreferenceSetAttribute = shim_dlsym(lt_mod, "cublasLtMatmulPreferenceSetAttribute");
    p_cublasLtMatmulAlgoGetHeuristic = shim_dlsym(lt_mod, "cublasLtMatmulAlgoGetHeuristic");
    p_cublasLtMatmul = shim_dlsym(lt_mod, "cublasLtMatmul");

    if (!p_cuInit || !p_cuDeviceGet || !p_cuDevicePrimaryCtxRetain || !p_cublasLtCreate || !p_cublasLtMatmul) {
        return 12;
    }
    if (p_cuInit(0) != 0) return 13;
    if (p_cuDeviceGet(&g_device, 0) != 0) return 14;
    if (p_cuDevicePrimaryCtxRetain(&g_ctx, g_device) != 0) return 15;
    if (p_cuCtxSetCurrent(g_ctx) != 0) return 16;
    if (p_cublasLtCreate(&g_lt) != 0) return 17;
    g_initialized = 1;
    return 0;
}

MARROW_API int32_t marrow_cuda_device_info(int32_t* out_major, int32_t* out_minor, uint64_t* out_vram_mb) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    int major = 0, minor = 0;
    size_t mem = 0;
    p_cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_device);
    p_cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_device);
    p_cuDeviceTotalMem_v2(&mem, g_device);
    if (out_major) *out_major = major;
    if (out_minor) *out_minor = minor;
    if (out_vram_mb) *out_vram_mb = (uint64_t)(mem / (1024u * 1024u));
    return 0;
}

MARROW_API int32_t marrow_cuda_malloc(uint64_t bytes, uint64_t* out_ptr) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    CUdeviceptr ptr = 0;
    CUresult cr = p_cuMemAlloc_v2(&ptr, (size_t)bytes);
    if (cr != 0) return cr;
    *out_ptr = (uint64_t)ptr;
    return 0;
}

MARROW_API int32_t marrow_cuda_free(uint64_t dptr) {
    if (!g_initialized) return 0;
    return p_cuMemFree_v2((CUdeviceptr)dptr);
}

MARROW_API int32_t marrow_cuda_malloc_host(uint64_t bytes, uint64_t* out_ptr) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    void* ptr = NULL;
    CUresult cr = p_cuMemHostAlloc(&ptr, (size_t)bytes, CU_MEMHOSTALLOC_PORTABLE);
    if (cr != 0) return cr;
    *out_ptr = (uint64_t)(uintptr_t)ptr;
    return 0;
}

MARROW_API int32_t marrow_cuda_free_host(uint64_t hptr) {
    if (!g_initialized || !hptr) return 0;
    return p_cuMemFreeHost((void*)(uintptr_t)hptr);
}

MARROW_API int32_t marrow_cuda_stream_create(uint64_t* out_stream) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    CUstream stream = NULL;
    CUresult cr = p_cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
    if (cr != 0) return cr;
    *out_stream = (uint64_t)(uintptr_t)stream;
    return 0;
}

MARROW_API int32_t marrow_cuda_stream_destroy(uint64_t stream) {
    if (!stream) return 0;
    return p_cuStreamDestroy_v2((CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_stream_sync(uint64_t stream) {
    return p_cuStreamSynchronize((CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_event_create(uint64_t* out_event) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    CUevent ev = NULL;
    CUresult cr = p_cuEventCreate(&ev, CU_EVENT_DEFAULT);
    if (cr != 0) { log_cu_err("cuEventCreate", cr); return cr; }
    uint64_t h = (uint64_t)(uintptr_t)ev;
    track_live_event(h);
    *out_event = h;
    return 0;
}

MARROW_API int32_t marrow_cuda_event_destroy(uint64_t ev) {
    if (!ev) return 0;
    if (!untrack_live_event(ev)) return 0;
    return p_cuEventDestroy_v2((CUevent)(uintptr_t)ev);
}

MARROW_API int32_t marrow_cuda_event_record(uint64_t ev, uint64_t stream) {
    return p_cuEventRecord((CUevent)(uintptr_t)ev, (CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_stream_wait_event(uint64_t stream, uint64_t ev) {
    return p_cuStreamWaitEvent((CUstream)(uintptr_t)stream, (CUevent)(uintptr_t)ev, 0);
}

MARROW_API int32_t marrow_cuda_event_query(uint64_t ev) {
    if (!ev || !is_live_event(ev)) return 0;
    CUresult cr = p_cuEventQuery((CUevent)(uintptr_t)ev);
    return (cr == 0) ? 0 : 1;
}

MARROW_API int32_t marrow_cuda_h2d_async(uint64_t dst_dev, const float* src_host, uint64_t bytes, uint64_t stream) {
    return p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst_dev, src_host, (size_t)bytes, (CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_d2h_async(float* dst_host, uint64_t src_dev, uint64_t bytes, uint64_t stream) {
    return p_cuMemcpyDtoHAsync_v2(dst_host, (CUdeviceptr)src_dev, (size_t)bytes, (CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_graph_begin(uint64_t stream) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    return p_cuStreamBeginCapture_v2((CUstream)(uintptr_t)stream, CU_STREAM_CAPTURE_MODE_GLOBAL);
}

MARROW_API int32_t marrow_cuda_graph_end(uint64_t stream, uint64_t* out_exec) {
    CUgraph graph = NULL;
    CUresult cr = p_cuStreamEndCapture((CUstream)(uintptr_t)stream, &graph);
    if (cr != 0) return cr;
    CUgraphExec exec = NULL;
    cr = p_cuGraphInstantiateWithFlags(&exec, graph, 0);
    p_cuGraphDestroy(graph);
    if (cr != 0) return cr;
    *out_exec = (uint64_t)(uintptr_t)exec;
    return 0;
}

MARROW_API int32_t marrow_cuda_graph_launch(uint64_t exec, uint64_t stream) {
    return p_cuGraphLaunch((CUgraphExec)(uintptr_t)exec, (CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_graph_destroy(uint64_t exec) {
    if (!exec) return 0;
    return p_cuGraphExecDestroy((CUgraphExec)(uintptr_t)exec);
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t bias = 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + bias) >> 16);
}

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = ((uint32_t)value) << 16;
    float out = 0.0f;
    memcpy(&out, &bits, 4);
    return out;
}

static uint16_t f32_to_f16(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t value) {
    uint32_t sign = ((uint32_t)(value & 0x8000u)) << 16;
    uint32_t exp = (value >> 10) & 0x1Fu;
    uint32_t mant = value & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) bits = sign;
    else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float out = 0.0f;
    memcpy(&out, &bits, 4);
    return out;
}

static int32_t run_cublaslt_gemm_dev(
    int32_t data_type,
    int32_t trans_a,
    int32_t trans_b,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    CUdeviceptr d_a,
    int64_t lda,
    CUdeviceptr d_b,
    int64_t ldb,
    float beta,
    CUdeviceptr d_c,
    int64_t ldc,
    CUstream stream,
    void* workspace,
    size_t workspace_size
) {
    /* Row-major C[M,N] = alpha*op(A)@op(B) + beta*C <=> Col-major C^T[N,M] = alpha*op(B)^T@op(A)^T + beta*C^T */
    int32_t op_left = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t op_right = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    uint64_t b_rows = trans_b ? (uint64_t)k : (uint64_t)n;
    uint64_t b_cols = trans_b ? (uint64_t)n : (uint64_t)k;
    uint64_t a_rows = trans_a ? (uint64_t)m : (uint64_t)k;
    uint64_t a_cols = trans_a ? (uint64_t)k : (uint64_t)m;

    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t lay_b = NULL, lay_a = NULL, lay_c = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    cublasStatus_t st = p_cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != 0) return st;
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_left, sizeof(op_left));
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_right, sizeof(op_right));
    p_cublasLtMatrixLayoutCreate(&lay_b, data_type, b_rows, b_cols, ldb);
    p_cublasLtMatrixLayoutCreate(&lay_a, data_type, a_rows, a_cols, lda);
    p_cublasLtMatrixLayoutCreate(&lay_c, data_type, (uint64_t)n, (uint64_t)m, ldc);
    p_cublasLtMatmulPreferenceCreate(&pref);
    p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    st = p_cublasLtMatmulAlgoGetHeuristic(g_lt, desc, lay_b, lay_a, lay_c, lay_c, pref, 1, &heuristic, &returned);
    if (st == 0 && returned > 0) {
        st = p_cublasLtMatmul(
            g_lt, desc, &alpha,
            (const void*)(uintptr_t)d_b, lay_b,
            (const void*)(uintptr_t)d_a, lay_a,
            &beta,
            (const void*)(uintptr_t)d_c, lay_c,
            (void*)(uintptr_t)d_c, lay_c,
            &heuristic.algo, workspace, workspace_size, stream
        );
    } else if (st == 0) {
        st = -1;
    }
    p_cublasLtMatmulPreferenceDestroy(pref);
    p_cublasLtMatrixLayoutDestroy(lay_c);
    p_cublasLtMatrixLayoutDestroy(lay_a);
    p_cublasLtMatrixLayoutDestroy(lay_b);
    p_cublasLtMatmulDescDestroy(desc);
    return st;
}

static CUdeviceptr g_gemm_da = 0;
static CUdeviceptr g_gemm_db = 0;
static CUdeviceptr g_gemm_dc = 0;
static CUdeviceptr g_gemm_ws = 0;
static size_t g_gemm_cap_a = 0;
static size_t g_gemm_cap_b = 0;
static size_t g_gemm_cap_c = 0;
static size_t g_gemm_cap_ws = 0;

static int32_t ensure_dev_buf(CUdeviceptr* ptr, size_t* cap, size_t need) {
    if (need <= *cap && *ptr != 0) return 0;
    if (*ptr != 0) {
        p_cuMemFree_v2(*ptr);
        *ptr = 0;
        *cap = 0;
    }
    size_t alloc_sz = (need < 65536u) ? 65536u : need;
    if (p_cuMemAlloc_v2(ptr, alloc_sz) != 0) return -1;
    *cap = alloc_sz;
    return 0;
}

MARROW_API int32_t marrow_cuda_gemm_f32(
    int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const float* a, int64_t lda,
    const float* b, int64_t ldb,
    float beta,
    float* c, int64_t ldc
) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    size_t a_bytes = (size_t)((trans_a ? k : m) * lda) * sizeof(float);
    size_t b_bytes = (size_t)((trans_b ? n : k) * ldb) * sizeof(float);
    size_t c_bytes = (size_t)(m * ldc) * sizeof(float);
    size_t ws_bytes = 4u * 1024u * 1024u;
    if (ensure_dev_buf(&g_gemm_da, &g_gemm_cap_a, a_bytes) != 0) return 20;
    if (ensure_dev_buf(&g_gemm_db, &g_gemm_cap_b, b_bytes) != 0) return 21;
    if (ensure_dev_buf(&g_gemm_dc, &g_gemm_cap_c, c_bytes) != 0) return 22;
    if (ensure_dev_buf(&g_gemm_ws, &g_gemm_cap_ws, ws_bytes) != 0) return 23;
    p_cuMemcpyHtoD_v2(g_gemm_da, a, a_bytes);
    p_cuMemcpyHtoD_v2(g_gemm_db, b, b_bytes);
    if (beta != 0.0f) p_cuMemcpyHtoD_v2(g_gemm_dc, c, c_bytes);
    rc = run_cublaslt_gemm_dev(CUDA_R_32F, trans_a, trans_b, m, n, k, alpha, g_gemm_da, lda, g_gemm_db, ldb, beta, g_gemm_dc, ldc, NULL, (void*)(uintptr_t)g_gemm_ws, g_gemm_cap_ws);
    if (rc == 0) p_cuMemcpyDtoH_v2(c, g_gemm_dc, c_bytes);
    return rc;
}

MARROW_API int32_t marrow_cuda_gemm_lowp(
    int32_t dtype_code, int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    const float* a_f32, const float* b_f32, float* c_f32
) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    int32_t cuda_dt = (dtype_code == 0) ? CUDA_R_16F : CUDA_R_16BF;
    size_t a_elems = (size_t)(m * k);
    size_t b_elems = (size_t)(k * n);
    size_t c_elems = (size_t)(m * n);
    uint16_t* a_h = (uint16_t*)malloc(a_elems * 2);
    uint16_t* b_h = (uint16_t*)malloc(b_elems * 2);
    uint16_t* c_h = (uint16_t*)calloc(c_elems, 2);
    for (size_t i = 0; i < a_elems; i++) a_h[i] = (dtype_code == 0) ? f32_to_f16(a_f32[i]) : f32_to_bf16(a_f32[i]);
    for (size_t i = 0; i < b_elems; i++) b_h[i] = (dtype_code == 0) ? f32_to_f16(b_f32[i]) : f32_to_bf16(b_f32[i]);
    CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
    p_cuMemAlloc_v2(&d_a, a_elems * 2);
    p_cuMemAlloc_v2(&d_b, b_elems * 2);
    p_cuMemAlloc_v2(&d_c, c_elems * 2);
    p_cuMemcpyHtoD_v2(d_a, a_h, a_elems * 2);
    p_cuMemcpyHtoD_v2(d_b, b_h, b_elems * 2);
    p_cuMemcpyHtoD_v2(d_c, c_h, c_elems * 2);
    int64_t lda = trans_a ? m : k;
    int64_t ldb = trans_b ? k : n;
    rc = run_cublaslt_gemm_dev(cuda_dt, trans_a, trans_b, m, n, k, 1.0f, d_a, lda, d_b, ldb, 0.0f, d_c, n, NULL, NULL, 0);
    if (rc == 0) {
        p_cuMemcpyDtoH_v2(c_h, d_c, c_elems * 2);
        for (size_t i = 0; i < c_elems; i++) c_f32[i] = (dtype_code == 0) ? f16_to_f32(c_h[i]) : bf16_to_f32(c_h[i]);
    }
    p_cuMemFree_v2(d_c);
    p_cuMemFree_v2(d_b);
    p_cuMemFree_v2(d_a);
    free(c_h);
    free(b_h);
    free(a_h);
    return rc;
}

MARROW_API int32_t marrow_cuda_bench_gemm(int32_t dtype_code, int64_t m, int64_t n, int64_t k, int32_t iters, double* out_ms) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    int32_t cuda_dt = (dtype_code == 0) ? CUDA_R_16F : ((dtype_code == 1) ? CUDA_R_16BF : CUDA_R_32F);
    size_t elem_sz = (cuda_dt == CUDA_R_32F) ? 4 : 2;
    size_t ws_sz = 32u * 1024u * 1024u;
    CUdeviceptr d_a = 0, d_b = 0, d_c = 0, d_ws = 0;
    p_cuMemAlloc_v2(&d_a, (size_t)(m * k) * elem_sz);
    p_cuMemAlloc_v2(&d_b, (size_t)(k * n) * elem_sz);
    p_cuMemAlloc_v2(&d_c, (size_t)(m * n) * elem_sz);
    p_cuMemAlloc_v2(&d_ws, ws_sz);
    CUstream stream = NULL;
    CUevent ev_start = NULL, ev_stop = NULL;
    p_cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
    p_cuEventCreate(&ev_start, CU_EVENT_DEFAULT);
    p_cuEventCreate(&ev_stop, CU_EVENT_DEFAULT);
    for (int i = 0; i < 5; i++) {
        rc = run_cublaslt_gemm_dev(cuda_dt, 0, 0, m, n, k, 1.0f, d_a, k, d_b, n, 0.0f, d_c, n, stream, (void*)(uintptr_t)d_ws, ws_sz);
        if (rc != 0) break;
    }
    p_cuStreamSynchronize(stream);
    if (rc == 0) {
        p_cuEventRecord(ev_start, stream);
        for (int i = 0; i < iters; i++) {
            rc = run_cublaslt_gemm_dev(cuda_dt, 0, 0, m, n, k, 1.0f, d_a, k, d_b, n, 0.0f, d_c, n, stream, (void*)(uintptr_t)d_ws, ws_sz);
            if (rc != 0) break;
        }
        p_cuEventRecord(ev_stop, stream);
        p_cuEventSynchronize(ev_stop);
        float ms = 0.0f;
        p_cuEventElapsedTime(&ms, ev_start, ev_stop);
        *out_ms = (double)ms / (double)iters;
    }
    p_cuEventDestroy_v2(ev_stop);
    p_cuEventDestroy_v2(ev_start);
    p_cuStreamDestroy_v2(stream);
    p_cuMemFree_v2(d_ws);
    p_cuMemFree_v2(d_c);
    p_cuMemFree_v2(d_b);
    p_cuMemFree_v2(d_a);
    return rc;
}

MARROW_API int32_t marrow_cuda_load_module(const uint8_t* cubin, uint64_t len, uint64_t* out_mod) {
    (void)len;
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    CUmodule mod = NULL;
    CUresult cr = p_cuModuleLoadData(&mod, cubin);
    if (cr != 0) return cr;
    *out_mod = (uint64_t)(uintptr_t)mod;
    return 0;
}

MARROW_API int32_t marrow_cuda_load_module_file(const char* path, uint64_t* out_mod) {
    FILE* file = fopen(path, "rb");
    if (!file) return 30;
    fseek(file, 0, SEEK_END);
    long sz = ftell(file);
    fseek(file, 0, SEEK_SET);
    if (sz <= 0) { fclose(file); return 31; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    size_t got = fread(buf, 1, (size_t)sz, file);
    fclose(file);
    if (got != (size_t)sz) { free(buf); return 32; }
    int32_t rc = marrow_cuda_load_module(buf, (uint64_t)sz, out_mod);
    free(buf);
    return rc;
}

MARROW_API int32_t marrow_cuda_unload_module(uint64_t mod) {
    if (!mod) return 0;
    return p_cuModuleUnload((CUmodule)(uintptr_t)mod);
}

MARROW_API int32_t marrow_cuda_launch_vec_add(uint64_t mod, const float* a, const float* b, float* out, uint64_t n) {
    CUfunction fn = NULL;
    CUresult cr = p_cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, "k_vec_add_f32");
    if (cr != 0) return cr;
    size_t bytes = (size_t)n * 4;
    CUdeviceptr da = 0, db = 0, dout = 0;
    p_cuMemAlloc_v2(&da, bytes);
    p_cuMemAlloc_v2(&db, bytes);
    p_cuMemAlloc_v2(&dout, bytes);
    p_cuMemcpyHtoD_v2(da, a, bytes);
    p_cuMemcpyHtoD_v2(db, b, bytes);
    void* params[4] = { &da, &db, &dout, &n };
    unsigned int block = 128;
    unsigned int grid = (unsigned int)((n + block - 1) / block);
    cr = p_cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
    if (cr == 0) {
        p_cuStreamSynchronize(NULL);
        p_cuMemcpyDtoH_v2(out, dout, bytes);
    }
    p_cuMemFree_v2(dout);
    p_cuMemFree_v2(db);
    p_cuMemFree_v2(da);
    return cr;
}

MARROW_API int32_t marrow_cuda_launch_rmsnorm(uint64_t mod, const float* inp, const float* w, float* out, uint64_t rows, uint64_t cols, float eps) {
    CUfunction fn = NULL;
    CUresult cr = p_cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, "k_rmsnorm_f32");
    if (cr != 0) return cr;
    size_t in_bytes = (size_t)(rows * cols) * 4;
    size_t w_bytes = (size_t)cols * 4;
    CUdeviceptr di = 0, dw = 0, dout = 0;
    p_cuMemAlloc_v2(&di, in_bytes);
    p_cuMemAlloc_v2(&dw, w_bytes);
    p_cuMemAlloc_v2(&dout, in_bytes);
    p_cuMemcpyHtoD_v2(di, inp, in_bytes);
    p_cuMemcpyHtoD_v2(dw, w, w_bytes);
    void* params[6] = { &di, &dw, &dout, &rows, &cols, &eps };
    unsigned int block = 64;
    unsigned int grid = (unsigned int)((rows + block - 1) / block);
    cr = p_cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
    if (cr == 0) {
        p_cuStreamSynchronize(NULL);
        p_cuMemcpyDtoH_v2(out, dout, in_bytes);
    }
    p_cuMemFree_v2(dout);
    p_cuMemFree_v2(dw);
    p_cuMemFree_v2(di);
    return cr;
}

MARROW_API int32_t marrow_cuda_launch_softmax(uint64_t mod, const float* inp, float* out, uint64_t rows, uint64_t cols) {
    CUfunction fn = NULL;
    CUresult cr = p_cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, "k_softmax_f32");
    if (cr != 0) return cr;
    size_t bytes = (size_t)(rows * cols) * 4;
    CUdeviceptr di = 0, dout = 0;
    p_cuMemAlloc_v2(&di, bytes);
    p_cuMemAlloc_v2(&dout, bytes);
    p_cuMemcpyHtoD_v2(di, inp, bytes);
    void* params[4] = { &di, &dout, &rows, &cols };
    unsigned int block = 64;
    unsigned int grid = (unsigned int)((rows + block - 1) / block);
    cr = p_cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
    if (cr == 0) {
        p_cuStreamSynchronize(NULL);
        p_cuMemcpyDtoH_v2(out, dout, bytes);
    }
    p_cuMemFree_v2(dout);
    p_cuMemFree_v2(di);
    return cr;
}

MARROW_API int32_t marrow_cuda_launch_flash_attn(
    uint64_t mod,
    const float* q, const float* k, const float* v, const uint32_t* mask, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    uint32_t is_causal, uint32_t use_block_mask, uint64_t block_size, float scale
) {
    CUfunction fn = NULL;
    CUresult cr = p_cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, "k_flash_attn_f32");
    if (cr != 0) return cr;
    size_t q_bytes = (size_t)(heads * seq_q * head_dim) * 4;
    size_t kv_bytes = (size_t)(kv_heads * seq_k * head_dim) * 4;
    uint64_t qb = (seq_q + block_size - 1) / block_size;
    uint64_t kb = (seq_k + block_size - 1) / block_size;
    size_t m_bytes = (size_t)(qb * kb > 0 ? qb * kb : 1) * 4;
    CUdeviceptr dq = 0, dk = 0, dv = 0, dm = 0, dout = 0;
    p_cuMemAlloc_v2(&dq, q_bytes);
    p_cuMemAlloc_v2(&dk, kv_bytes);
    p_cuMemAlloc_v2(&dv, kv_bytes);
    p_cuMemAlloc_v2(&dm, m_bytes);
    p_cuMemAlloc_v2(&dout, q_bytes);
    p_cuMemcpyHtoD_v2(dq, q, q_bytes);
    p_cuMemcpyHtoD_v2(dk, k, kv_bytes);
    p_cuMemcpyHtoD_v2(dv, v, kv_bytes);
    if (use_block_mask && mask) p_cuMemcpyHtoD_v2(dm, mask, m_bytes);
    void* params[14] = {
        &dq, &dk, &dv, &dm, &dout,
        &heads, &kv_heads, &seq_q, &seq_k, &head_dim,
        &is_causal, &use_block_mask, &block_size, &scale
    };
    uint64_t total = heads * seq_q;
    unsigned int block = 64;
    unsigned int grid = (unsigned int)((total + block - 1) / block);
    cr = p_cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
    if (cr == 0) {
        p_cuStreamSynchronize(NULL);
        p_cuMemcpyDtoH_v2(out, dout, q_bytes);
    }
    p_cuMemFree_v2(dout);
    p_cuMemFree_v2(dm);
    p_cuMemFree_v2(dv);
    p_cuMemFree_v2(dk);
    p_cuMemFree_v2(dq);
    return cr;
}

/* ---------------------------------------------------------------------------
 * Device-resident static-arena CUDAGraph executor (zero per-op host sync!)
 * --------------------------------------------------------------------------- */

#define MG_OP_GEMM         1
#define MG_OP_EMBEDDING    2
#define MG_OP_BIN          3
#define MG_OP_BCAST_BIN    4
#define MG_OP_SCALAR       5
#define MG_OP_RELU         6
#define MG_OP_SILU         7
#define MG_OP_GELU_ERF     8
#define MG_OP_GELU_TANH    9
#define MG_OP_NEG          10
#define MG_OP_SQRT         11
#define MG_OP_RMSNORM      12
#define MG_OP_LAYERNORM    13
#define MG_OP_BATCHNORM    14
#define MG_OP_SOFTMAX      15
#define MG_OP_IM2COL       16
#define MG_OP_MAXPOOL2D    17
#define MG_OP_MEAN_SPATIAL 18
#define MG_OP_SUM_LAST     19
#define MG_OP_PERMUTE4D    20
#define MG_OP_SLICE_LAST   21
#define MG_OP_SELECT_DIM1  22
#define MG_OP_CAT2_LAST    23
#define MG_OP_EXPAND_GQA   24
#define MG_OP_COPY               25
#define MG_OP_SDPA               26
#define MG_OP_SIGMOID            27
#define MG_OP_TANH               28
#define MG_OP_RSQRT              29
#define MG_OP_EXP                30
#define MG_OP_POW_SCALAR         31
#define MG_OP_PERMUTE5D          32
#define MG_OP_SLICE3D            33
#define MG_OP_COPY_STRIDED3D     34
#define MG_OP_REDUCE_AXIS        35
#define MG_OP_AVGPOOL2D          36
#define MG_OP_ADAPTIVE_AVGPOOL2D 37
#define MG_OP_UPSAMPLE_NEAREST2D 38
#define MG_OP_UPSAMPLE_BILINEAR2D 39
#define MG_OP_GROUPNORM          40
#define MG_OP_WHERE              41
#define MG_OP_ADD_ROW_BIAS       42
#define MG_OP_SILU_MUL           43

typedef struct {
    int32_t kind;
    int32_t trans_a;
    int32_t trans_b;
    int32_t use_f16_bias;
    int32_t fused_bias;
    int32_t out_is_f32;
    CUdeviceptr p0;
    CUdeviceptr p1;
    CUdeviceptr p2;
    CUdeviceptr p3;
    CUdeviceptr p4;
    CUdeviceptr p5;
    uint64_t u[12];
    int32_t i[8];
    float f[2];
    cublasLtMatmulDesc_t lt_desc;
    cublasLtMatrixLayout_t lay_b;
    cublasLtMatrixLayout_t lay_a;
    cublasLtMatrixLayout_t lay_c;
    cublasLtMatmulAlgo_t algo;
    cublasLtMatmulDesc_t lt_desc2;
    cublasLtMatrixLayout_t lay_b2;
    cublasLtMatrixLayout_t lay_a2;
    cublasLtMatrixLayout_t lay_c2;
    cublasLtMatmulAlgo_t algo2;
    size_t ws_size;
    int32_t has_lt;
    int32_t has_lt2;
} MgOp;

typedef struct {
    CUmodule mod;
    CUstream stream;
    CUgraphExec graph_exec;
    int32_t graph_ready;
    int32_t used_graph;
    int32_t dtype_mode; /* 0=F32, 1=TF32, 2=FP16 */
    CUdeviceptr d_arena;
    size_t arena_bytes;
    CUdeviceptr d_scratch;
    size_t scratch_bytes;
    CUdeviceptr d_ws;
    size_t ws_bytes;
    CUdeviceptr d_tmp_a16;
    size_t tmp_a16_bytes;
    CUdeviceptr d_tmp_c16;
    size_t tmp_c16_bytes;
    CUdeviceptr* extra_ptrs;
    size_t extra_count;
    size_t extra_cap;
    MgOp* ops;
    size_t op_count;
    size_t op_cap;
    CUfunction fn_f32_to_f16;
    CUfunction fn_f16_to_f32;
    CUfunction fn_copy;
    CUfunction fn_embedding;
    CUfunction fn_add;
    CUfunction fn_sub;
    CUfunction fn_mul;
    CUfunction fn_div;
    CUfunction fn_bcast_bin;
    CUfunction fn_scalar;
    CUfunction fn_add_bias;
    CUfunction fn_add_bias_relu;
    CUfunction fn_add_bias_gelu_erf;
    CUfunction fn_add_bias_gelu_tanh;
    CUfunction fn_silu_mul;
    CUfunction fn_relu;
    CUfunction fn_silu;
    CUfunction fn_gelu_erf;
    CUfunction fn_gelu_tanh;
    CUfunction fn_neg;
    CUfunction fn_sqrt;
    CUfunction fn_rmsnorm;
    CUfunction fn_layernorm;
    CUfunction fn_batchnorm;
    CUfunction fn_softmax_causal;
    CUfunction fn_im2col;
    CUfunction fn_maxpool2d;
    CUfunction fn_mean_spatial;
    CUfunction fn_sum_last;
    CUfunction fn_permute4d;
    CUfunction fn_slice_last;
    CUfunction fn_select_dim1;
    CUfunction fn_cat2_last;
    CUfunction fn_expand_gqa;
    CUfunction fn_sigmoid;
    CUfunction fn_tanh;
    CUfunction fn_rsqrt;
    CUfunction fn_exp;
    CUfunction fn_pow_scalar;
    CUfunction fn_permute5d;
    CUfunction fn_slice3d;
    CUfunction fn_copy_strided3d;
    CUfunction fn_reduce_axis;
    CUfunction fn_softmax_masked;
    CUfunction fn_avg_pool2d;
    CUfunction fn_adaptive_avg_pool2d;
    CUfunction fn_upsample_nearest2d;
    CUfunction fn_upsample_bilinear2d;
    CUfunction fn_group_norm;
    CUfunction fn_where;
    CUfunction fn_add_row_bias;
    CUfunction fn_sdpa_flash;
} MarrowCudaGraph;

static void mg_track_ptr(MarrowCudaGraph* g, CUdeviceptr ptr) {
    if (!ptr) return;
    if (g->extra_count == g->extra_cap) {
        size_t ncap = g->extra_cap ? g->extra_cap * 2 : 64;
        CUdeviceptr* np = (CUdeviceptr*)realloc(g->extra_ptrs, ncap * sizeof(CUdeviceptr));
        if (!np) return;
        g->extra_ptrs = np;
        g->extra_cap = ncap;
    }
    g->extra_ptrs[g->extra_count++] = ptr;
}

static MgOp* mg_push_op(MarrowCudaGraph* g, int32_t kind) {
    if (g->op_count == g->op_cap) {
        size_t ncap = g->op_cap ? g->op_cap * 2 : 128;
        MgOp* np = (MgOp*)realloc(g->ops, ncap * sizeof(MgOp));
        if (!np) return NULL;
        g->ops = np;
        g->op_cap = ncap;
    }
    MgOp* op = &g->ops[g->op_count++];
    memset(op, 0, sizeof(MgOp));
    op->kind = kind;
    return op;
}

static int32_t mg_load_fn(CUmodule mod, const char* name, CUfunction* out) {
    return p_cuModuleGetFunction(out, mod, name);
}

static void mg_ensure_tmp(CUdeviceptr* ptr, size_t* cap, size_t need) {
    if (need <= *cap && *ptr != 0) return;
    if (*ptr != 0) p_cuMemFree_v2(*ptr);
    size_t alloc_sz = need < 65536u ? 65536u : need;
    if (p_cuMemAlloc_v2(ptr, alloc_sz) == 0) *cap = alloc_sz;
}

MARROW_API void marrow_cg_destroy(uint64_t handle);

MARROW_API int32_t marrow_cg_create(
    const uint8_t* cubin_path,
    uint64_t path_len,
    int32_t dtype_mode,
    uint64_t arena_bytes,
    uint64_t scratch_bytes,
    uint64_t* out_handle
) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    char* path_buf = (char*)malloc((size_t)path_len + 1u);
    if (!path_buf) return 43;
    if (path_len > 0 && cubin_path) memcpy(path_buf, cubin_path, (size_t)path_len);
    path_buf[path_len] = '\0';
    FILE* fp = fopen(path_buf, "rb");
    free(path_buf);
    if (!fp) return 40;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return 41; }
    void* buf = malloc((size_t)sz);
    if (!buf) { fclose(fp); return 43; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if ((long)rd != sz) { free(buf); return 42; }

    MarrowCudaGraph* g = (MarrowCudaGraph*)calloc(1, sizeof(MarrowCudaGraph));
    if (!g) { free(buf); return 43; }
    g->dtype_mode = dtype_mode;
    rc = p_cuModuleLoadData(&g->mod, buf);
    free(buf);
    if (rc != 0) { log_cu_err("cuModuleLoadData", rc); free(g); return 44; }
    rc = p_cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING);
    if (rc != 0) { log_cu_err("cuStreamCreate", rc); p_cuModuleUnload(g->mod); free(g); return 45; }

    g->arena_bytes = arena_bytes > 256u ? (size_t)arena_bytes : 256u;
    g->scratch_bytes = scratch_bytes > 256u ? (size_t)scratch_bytes : 256u;
    g->ws_bytes = 4u * 1024u * 1024u;
    CUresult alloc_cr = p_cuMemAlloc_v2(&g->d_arena, g->arena_bytes);
    if (alloc_cr != 0) {
        log_cu_err("cuMemAlloc_v2(arena)", alloc_cr);
        marrow_cg_destroy((uint64_t)(uintptr_t)g);
        return 46;
    }
    alloc_cr = p_cuMemAlloc_v2(&g->d_scratch, g->scratch_bytes);
    if (alloc_cr != 0) {
        log_cu_err("cuMemAlloc_v2(scratch)", alloc_cr);
        marrow_cg_destroy((uint64_t)(uintptr_t)g);
        return 47;
    }
    alloc_cr = p_cuMemAlloc_v2(&g->d_ws, g->ws_bytes);
    if (alloc_cr != 0) {
        log_cu_err("cuMemAlloc_v2(ws)", alloc_cr);
        marrow_cg_destroy((uint64_t)(uintptr_t)g);
        return 48;
    }

    int32_t ok = 0;
    ok |= mg_load_fn(g->mod, "k_f32_to_f16", &g->fn_f32_to_f16);
    ok |= mg_load_fn(g->mod, "k_f16_to_f32", &g->fn_f16_to_f32);
    ok |= mg_load_fn(g->mod, "k_copy_f32", &g->fn_copy);
    ok |= mg_load_fn(g->mod, "k_embedding_f32", &g->fn_embedding);
    ok |= mg_load_fn(g->mod, "k_add_f32", &g->fn_add);
    ok |= mg_load_fn(g->mod, "k_sub_f32", &g->fn_sub);
    ok |= mg_load_fn(g->mod, "k_mul_f32", &g->fn_mul);
    ok |= mg_load_fn(g->mod, "k_div_f32", &g->fn_div);
    ok |= mg_load_fn(g->mod, "k_broadcast_bin_f32", &g->fn_bcast_bin);
    ok |= mg_load_fn(g->mod, "k_scalar_f32", &g->fn_scalar);
    ok |= mg_load_fn(g->mod, "k_add_bias_f32", &g->fn_add_bias);
    ok |= mg_load_fn(g->mod, "k_add_bias_relu_f32", &g->fn_add_bias_relu);
    ok |= mg_load_fn(g->mod, "k_add_bias_gelu_erf_f32", &g->fn_add_bias_gelu_erf);
    ok |= mg_load_fn(g->mod, "k_add_bias_gelu_tanh_f32", &g->fn_add_bias_gelu_tanh);
    ok |= mg_load_fn(g->mod, "k_silu_mul_f32", &g->fn_silu_mul);
    ok |= mg_load_fn(g->mod, "k_relu_f32", &g->fn_relu);
    ok |= mg_load_fn(g->mod, "k_silu_f32", &g->fn_silu);
    ok |= mg_load_fn(g->mod, "k_gelu_erf_f32", &g->fn_gelu_erf);
    ok |= mg_load_fn(g->mod, "k_gelu_tanh_f32", &g->fn_gelu_tanh);
    ok |= mg_load_fn(g->mod, "k_neg_f32", &g->fn_neg);
    ok |= mg_load_fn(g->mod, "k_sqrt_f32", &g->fn_sqrt);
    ok |= mg_load_fn(g->mod, "k_rmsnorm_f32", &g->fn_rmsnorm);
    ok |= mg_load_fn(g->mod, "k_layernorm_f32", &g->fn_layernorm);
    ok |= mg_load_fn(g->mod, "k_batchnorm_eval_f32", &g->fn_batchnorm);
    ok |= mg_load_fn(g->mod, "k_softmax_causal_f32", &g->fn_softmax_causal);
    ok |= mg_load_fn(g->mod, "k_im2col_f32", &g->fn_im2col);
    ok |= mg_load_fn(g->mod, "k_max_pool2d_f32", &g->fn_maxpool2d);
    ok |= mg_load_fn(g->mod, "k_mean_spatial_f32", &g->fn_mean_spatial);
    ok |= mg_load_fn(g->mod, "k_sum_last_f32", &g->fn_sum_last);
    ok |= mg_load_fn(g->mod, "k_permute_4d_f32", &g->fn_permute4d);
    ok |= mg_load_fn(g->mod, "k_slice_last_f32", &g->fn_slice_last);
    ok |= mg_load_fn(g->mod, "k_select_dim1_f32", &g->fn_select_dim1);
    ok |= mg_load_fn(g->mod, "k_cat2_last_f32", &g->fn_cat2_last);
    ok |= mg_load_fn(g->mod, "k_expand_kv_gqa_f32", &g->fn_expand_gqa);
    ok |= mg_load_fn(g->mod, "k_sigmoid_f32", &g->fn_sigmoid);
    ok |= mg_load_fn(g->mod, "k_tanh_f32", &g->fn_tanh);
    ok |= mg_load_fn(g->mod, "k_rsqrt_f32", &g->fn_rsqrt);
    ok |= mg_load_fn(g->mod, "k_exp_f32", &g->fn_exp);
    ok |= mg_load_fn(g->mod, "k_pow_scalar_f32", &g->fn_pow_scalar);
    ok |= mg_load_fn(g->mod, "k_permute5d_f32", &g->fn_permute5d);
    ok |= mg_load_fn(g->mod, "k_slice_3d_f32", &g->fn_slice3d);
    ok |= mg_load_fn(g->mod, "k_copy_strided_3d_f32", &g->fn_copy_strided3d);
    ok |= mg_load_fn(g->mod, "k_reduce_axis_f32", &g->fn_reduce_axis);
    ok |= mg_load_fn(g->mod, "k_softmax_masked_f32", &g->fn_softmax_masked);
    ok |= mg_load_fn(g->mod, "k_avg_pool2d_f32", &g->fn_avg_pool2d);
    ok |= mg_load_fn(g->mod, "k_adaptive_avg_pool2d_f32", &g->fn_adaptive_avg_pool2d);
    ok |= mg_load_fn(g->mod, "k_upsample_nearest2d_f32", &g->fn_upsample_nearest2d);
    ok |= mg_load_fn(g->mod, "k_upsample_bilinear2d_f32", &g->fn_upsample_bilinear2d);
    ok |= mg_load_fn(g->mod, "k_group_norm_f32", &g->fn_group_norm);
    ok |= mg_load_fn(g->mod, "k_where_f32", &g->fn_where);
    ok |= mg_load_fn(g->mod, "k_add_row_bias_f32", &g->fn_add_row_bias);
    ok |= mg_load_fn(g->mod, "k_sdpa_flash_f32", &g->fn_sdpa_flash);
    if (ok != 0) {
        fprintf(stderr, "marrow_cg: failed loading one or more kernel symbols from cubin\n");
        marrow_cg_destroy((uint64_t)(uintptr_t)g);
        return 49;
    }

    *out_handle = (uint64_t)(uintptr_t)g;
    return 0;
}

MARROW_API void marrow_cg_destroy(uint64_t handle) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g) return;
    if (g->graph_exec) p_cuGraphExecDestroy(g->graph_exec);
    for (size_t i = 0; i < g->op_count; ++i) {
        if (g->ops[i].has_lt) {
            if (g->ops[i].lay_c) p_cublasLtMatrixLayoutDestroy(g->ops[i].lay_c);
            if (g->ops[i].lay_a) p_cublasLtMatrixLayoutDestroy(g->ops[i].lay_a);
            if (g->ops[i].lay_b) p_cublasLtMatrixLayoutDestroy(g->ops[i].lay_b);
            if (g->ops[i].lt_desc) p_cublasLtMatmulDescDestroy(g->ops[i].lt_desc);
        }
        if (g->ops[i].has_lt2) {
            if (g->ops[i].lay_c2) p_cublasLtMatrixLayoutDestroy(g->ops[i].lay_c2);
            if (g->ops[i].lay_a2) p_cublasLtMatrixLayoutDestroy(g->ops[i].lay_a2);
            if (g->ops[i].lay_b2) p_cublasLtMatrixLayoutDestroy(g->ops[i].lay_b2);
            if (g->ops[i].lt_desc2) p_cublasLtMatmulDescDestroy(g->ops[i].lt_desc2);
        }
    }
    free(g->ops);
    for (size_t i = 0; i < g->extra_count; ++i) p_cuMemFree_v2(g->extra_ptrs[i]);
    free(g->extra_ptrs);
    if (g->d_tmp_a16) p_cuMemFree_v2(g->d_tmp_a16);
    if (g->d_tmp_c16) p_cuMemFree_v2(g->d_tmp_c16);
    if (g->d_ws) p_cuMemFree_v2(g->d_ws);
    if (g->d_scratch) p_cuMemFree_v2(g->d_scratch);
    if (g->d_arena) p_cuMemFree_v2(g->d_arena);
    if (g->stream) p_cuStreamDestroy_v2(g->stream);
    if (g->mod) p_cuModuleUnload(g->mod);
    free(g);
}

MARROW_API uint64_t marrow_cg_arena_ptr(uint64_t handle, uint64_t offset) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    return g->d_arena + offset;
}

MARROW_API uint64_t marrow_cg_scratch_ptr(uint64_t handle, uint64_t offset) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    return g->d_scratch + offset;
}

MARROW_API int32_t marrow_cg_upload_f32(uint64_t handle, const float* src, uint64_t numel, uint64_t* out_dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    CUdeviceptr dptr = 0;
    size_t bytes = (size_t)(numel > 0 ? numel : 1) * 4u;
    if (p_cuMemAlloc_v2(&dptr, bytes) != 0) return -1;
    if (numel > 0 && src) p_cuMemcpyHtoD_v2(dptr, src, numel * 4u);
    mg_track_ptr(g, dptr);
    *out_dptr = (uint64_t)dptr;
    return 0;
}

MARROW_API int32_t marrow_cg_upload_f16_from_f32(uint64_t handle, const float* src, uint64_t numel, uint64_t* out_dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    size_t n = (size_t)(numel > 0 ? numel : 1);
    uint16_t* tmp = (uint16_t*)malloc(n * 2u);
    if (!tmp) return -1;
    for (size_t i = 0; i < (size_t)numel; ++i) tmp[i] = f32_to_f16(src[i]);
    CUdeviceptr dptr = 0;
    if (p_cuMemAlloc_v2(&dptr, n * 2u) != 0) { free(tmp); return -2; }
    if (numel > 0) p_cuMemcpyHtoD_v2(dptr, tmp, numel * 2u);
    free(tmp);
    mg_track_ptr(g, dptr);
    *out_dptr = (uint64_t)dptr;
    return 0;
}

MARROW_API int32_t marrow_cg_upload_bytes(uint64_t handle, const uint8_t* src, uint64_t bytes, uint64_t* out_dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    CUdeviceptr dptr = 0;
    size_t alloc_sz = bytes > 0 ? (size_t)bytes : 16u;
    if (p_cuMemAlloc_v2(&dptr, alloc_sz) != 0) return -1;
    if (bytes > 0 && src) p_cuMemcpyHtoD_v2(dptr, src, (size_t)bytes);
    mg_track_ptr(g, dptr);
    *out_dptr = (uint64_t)dptr;
    return 0;
}

MARROW_API int32_t marrow_cg_update_bytes(uint64_t dptr, const uint8_t* src, uint64_t bytes) {
    if (bytes == 0 || !src) return 0;
    return p_cuMemcpyHtoD_v2((CUdeviceptr)dptr, src, (size_t)bytes);
}

MARROW_API int32_t marrow_cg_update_f32(uint64_t dptr, const float* src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    return p_cuMemcpyHtoD_v2((CUdeviceptr)dptr, src, (size_t)numel * 4u);
}

static int32_t mg_build_lt_gemm(MarrowCudaGraph* g, MgOp* op, int32_t dt, int32_t out_dt, int32_t compute_type, int32_t use_bias) {
    int32_t ta = op->trans_a;
    int32_t tb = op->trans_b;
    int64_t m = (int64_t)op->u[0];
    int64_t n = (int64_t)op->u[1];
    int64_t k = (int64_t)op->u[2];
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
    if (p_cublasLtMatmulDescCreate(&desc, compute_type, CUDA_R_32F) != 0) return -1;
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_left, sizeof(op_left));
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_right, sizeof(op_right));
    if (use_bias) {
        int32_t bdt = (out_dt == CUDA_R_32F) ? CUDA_R_32F : dt;
        void* bp = (out_dt == CUDA_R_32F) ? (void*)(uintptr_t)op->p4 : (void*)(uintptr_t)op->p3;
        if (bp != NULL) {
            int32_t epi = CUBLASLT_EPILOGUE_BIAS;
            p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
            p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
        } else {
            use_bias = 0;
        }
    }
    p_cublasLtMatrixLayoutCreate(&lb, dt, b_rows, b_cols, ldb);
    p_cublasLtMatrixLayoutCreate(&la, dt, a_rows, a_cols, lda);
    p_cublasLtMatrixLayoutCreate(&lc, out_dt, (uint64_t)n, (uint64_t)m, ldc);
    p_cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = g->ws_bytes;
    p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t hres;
    int returned = 0;
    cublasStatus_t st = p_cublasLtMatmulAlgoGetHeuristic(g_lt, desc, lb, la, lc, lc, pref, 1, &hres, &returned);
    p_cublasLtMatmulPreferenceDestroy(pref);
    if (st != 0 || returned <= 0) {
        p_cublasLtMatrixLayoutDestroy(lc);
        p_cublasLtMatrixLayoutDestroy(la);
        p_cublasLtMatrixLayoutDestroy(lb);
        p_cublasLtMatmulDescDestroy(desc);
        return -2;
    }
    op->lt_desc = desc;
    op->lay_b = lb;
    op->lay_a = la;
    op->lay_c = lc;
    op->algo = hres.algo;
    op->ws_size = ws;
    op->fused_bias = use_bias;
    op->out_is_f32 = (out_dt == CUDA_R_32F) ? 1 : 0;
    op->has_lt = 1;
    return 0;
}

MARROW_API int32_t marrow_cg_add_gemm(
    uint64_t handle, int32_t trans_a, int32_t trans_b,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t d_a, uint64_t d_b, uint64_t d_c, uint64_t d_bias,
    uint64_t d_b16, uint64_t d_bias16
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    MgOp* op = mg_push_op(g, MG_OP_GEMM);
    if (!op) return -1;
    op->trans_a = trans_a;
    op->trans_b = trans_b;
    op->p0 = (CUdeviceptr)d_a;
    op->p1 = (g->dtype_mode == 2 && d_b16) ? (CUdeviceptr)d_b16 : (CUdeviceptr)d_b;
    op->p2 = (CUdeviceptr)d_c;
    op->p3 = (g->dtype_mode == 2 && d_bias16) ? (CUdeviceptr)d_bias16 : 0u;
    op->p4 = (CUdeviceptr)d_bias;
    op->u[0] = m;
    op->u[1] = n;
    op->u[2] = k;
    op->use_f16_bias = (g->dtype_mode == 2 && d_bias16) ? 1 : 0;
    op->i[0] = (g->dtype_mode == 2 && d_b16) ? 1 : 0;
    if (g->dtype_mode == 2 && d_b16 != 0) {
        mg_ensure_tmp(&g->d_tmp_a16, &g->tmp_a16_bytes, (size_t)(m * k) * 2u);
        /* Fast path: mixed FP16 inputs -> F32 output (skips k_f16_to_f32 and uses F32 bias epilogue). */
        if (d_bias != 0) {
            if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1) == 0) return 0;
        }
        if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
        /* Fallback: FP16 output + k_f16_to_f32 (only fuse FP16 bias if d_bias16 is non-zero; else post-GEMM kernel applies F32 d_bias). */
        mg_ensure_tmp(&g->d_tmp_c16, &g->tmp_c16_bytes, (size_t)(m * n) * 2u);
        if (d_bias16 != 0) {
            if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, 1) == 0) return 0;
        }
        if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
    }
    /* Fallback to TF32 (if mode==1) or exact F32 whenever FP16 weight copy is absent. */
    op->p1 = (CUdeviceptr)d_b;
    op->p3 = (CUdeviceptr)d_bias;
    op->use_f16_bias = 0;
    op->i[0] = 0;
    int32_t fb_ct = (g->dtype_mode == 1 || g->dtype_mode == 2) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    if (d_bias != 0) {
        if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, fb_ct, 1) == 0) return 0;
    }
    if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, fb_ct, 0) != 0) {
        if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 0) != 0) return -3;
    }
    return 0;
}

MARROW_API int32_t marrow_cg_add_gemm_f16a(
    uint64_t handle,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t d_a, uint64_t d_a16, uint64_t d_b, uint64_t d_c, uint64_t d_bias
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    MgOp* op = mg_push_op(g, MG_OP_GEMM);
    if (!op) return -1;
    op->trans_a = 0;
    op->trans_b = 0;
    op->p0 = (CUdeviceptr)d_a16;
    op->p1 = (CUdeviceptr)d_b;
    op->p2 = (CUdeviceptr)d_c;
    op->p3 = (CUdeviceptr)d_bias;
    op->p4 = (CUdeviceptr)d_bias;
    op->u[0] = m;
    op->u[1] = n;
    op->u[2] = k;
    op->i[0] = 2; /* Pre-converted FP16 A (weights), F32 B (im2col/input) -> cast B to tmp_a16 -> F32 C */
    if (g->dtype_mode == 2 && d_a16 != 0) {
        mg_ensure_tmp(&g->d_tmp_a16, &g->tmp_a16_bytes, (size_t)(k * n) * 2u);
        if (d_bias != 0) {
            if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1) == 0) return 0;
        }
        if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
        mg_ensure_tmp(&g->d_tmp_c16, &g->tmp_c16_bytes, (size_t)(m * n) * 2u);
        if (mg_build_lt_gemm(g, op, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
    }
    op->p0 = (CUdeviceptr)d_a;
    op->i[0] = 0;
    int32_t fb_ct = (g->dtype_mode == 1 || g->dtype_mode == 2) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    if (d_bias != 0) {
        if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, fb_ct, 1) == 0) return 0;
    }
    if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, fb_ct, 0) != 0) {
        if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 0) != 0) return -3;
    }
    return 0;
}

MARROW_API int32_t marrow_cg_set_last_gemm_act(uint64_t handle, int32_t act_kind) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g || g->op_count == 0) return -1;
    MgOp* op = &g->ops[g->op_count - 1];
    if (op->kind != MG_OP_GEMM) return -2;
    op->i[1] = act_kind;
    return 0;
}

MARROW_API int32_t marrow_cg_add_simple(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    float f0
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    MgOp* op = mg_push_op(g, kind);
    if (!op) return -1;
    op->p0 = p0; op->p1 = p1; op->p2 = p2; op->p3 = p3;
    op->u[0] = u0; op->u[1] = u1; op->u[2] = u2; op->u[3] = u3; op->u[4] = u4;
    op->f[0] = f0;
    return 0;
}

MARROW_API int32_t marrow_cg_add_ext(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    uint64_t u5, uint64_t u6, uint64_t u7, uint64_t u8,
    int32_t i0, int32_t i1, int32_t i2, int32_t i3, int32_t i4, int32_t i5
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    MgOp* op = mg_push_op(g, kind);
    if (!op) return -1;
    op->p0 = p0; op->p1 = p1; op->p2 = p2;
    op->u[0] = u0; op->u[1] = u1; op->u[2] = u2; op->u[3] = u3; op->u[4] = u4;
    op->u[5] = u5; op->u[6] = u6; op->u[7] = u7; op->u[8] = u8;
    op->i[0] = i0; op->i[1] = i1; op->i[2] = i2; op->i[3] = i3; op->i[4] = i4; op->i[5] = i5;
    return 0;
}

MARROW_API int32_t marrow_cg_add_sdpa_masked(
    uint64_t handle,
    uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_mask, uint64_t d_out, uint64_t d_scores,
    uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, int32_t has_mask, int32_t mask_is_bool,
    int32_t ms0, int32_t ms1, int32_t ms2, int32_t ms3,
    float scale
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    MgOp* op = mg_push_op(g, MG_OP_SDPA);
    if (!op) return -1;
    op->p0 = d_q; op->p1 = d_k; op->p2 = d_v; op->p3 = d_out; op->p4 = d_scores; op->p5 = d_mask;
    op->u[0] = heads; op->u[1] = kv_heads; op->u[2] = seq_q; op->u[3] = seq_k; op->u[4] = head_dim;
    op->u[5] = batch > 0 ? batch : 1u;
    op->i[0] = is_causal;
    op->i[1] = has_mask;
    op->i[2] = mask_is_bool;
    op->i[3] = ms0;
    op->i[4] = ms1;
    op->i[5] = ms2;
    op->i[6] = ms3;
    op->f[0] = scale;
    /* Pre-build Q@K^T and P@V cublasLt descriptors (reuse one per shape!). */
    int32_t ct = (g->dtype_mode >= 1) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    int32_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    size_t ws = g->ws_bytes;
    op->i[7] = 0;

    if (has_mask == 0 && kv_heads > 0 && (heads % kv_heads == 0) && p_cublasLtMatrixLayoutSetAttribute != NULL) {
        uint64_t b_cnt = batch > 0 ? batch : 1u;
        int32_t bk = (int32_t)(b_cnt * kv_heads);
        uint64_t group = heads / kv_heads;
        uint64_t m_eff = group * seq_q;
        int64_t stride_q = (int64_t)(m_eff * head_dim);
        int64_t stride_kv = (int64_t)(seq_k * head_dim);
        int64_t stride_sc = (int64_t)(m_eff * seq_k);

        cublasLtMatmulDesc_t d1 = NULL;
        cublasLtMatrixLayout_t lb = NULL, la = NULL, lc = NULL;
        cublasLtMatmulPreference_t pref = NULL;
        p_cublasLtMatmulDescCreate(&d1, ct, CUDA_R_32F);
        p_cublasLtMatmulDescSetAttribute(d1, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        p_cublasLtMatmulDescSetAttribute(d1, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        p_cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, head_dim, seq_k, head_dim);
        p_cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        p_cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_kv, sizeof(stride_kv));
        p_cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, head_dim, m_eff, head_dim);
        p_cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        p_cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_q, sizeof(stride_q));
        p_cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, seq_k, m_eff, seq_k);
        p_cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        p_cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_sc, sizeof(stride_sc));
        p_cublasLtMatmulPreferenceCreate(&pref);
        p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t hres1;
        int ret1 = 0;
        cublasStatus_t st1 = p_cublasLtMatmulAlgoGetHeuristic(g_lt, d1, lb, la, lc, lc, pref, 1, &hres1, &ret1);
        p_cublasLtMatmulPreferenceDestroy(pref);

        cublasLtMatmulDesc_t d2 = NULL;
        cublasLtMatrixLayout_t lb2 = NULL, la2 = NULL, lc2 = NULL;
        cublasLtMatmulPreference_t pref2 = NULL;
        p_cublasLtMatmulDescCreate(&d2, ct, CUDA_R_32F);
        p_cublasLtMatmulDescSetAttribute(d2, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
        p_cublasLtMatmulDescSetAttribute(d2, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        p_cublasLtMatrixLayoutCreate(&lb2, CUDA_R_32F, head_dim, seq_k, head_dim);
        p_cublasLtMatrixLayoutSetAttribute(lb2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        p_cublasLtMatrixLayoutSetAttribute(lb2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_kv, sizeof(stride_kv));
        p_cublasLtMatrixLayoutCreate(&la2, CUDA_R_32F, seq_k, m_eff, seq_k);
        p_cublasLtMatrixLayoutSetAttribute(la2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        p_cublasLtMatrixLayoutSetAttribute(la2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_sc, sizeof(stride_sc));
        p_cublasLtMatrixLayoutCreate(&lc2, CUDA_R_32F, head_dim, m_eff, head_dim);
        p_cublasLtMatrixLayoutSetAttribute(lc2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        p_cublasLtMatrixLayoutSetAttribute(lc2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_q, sizeof(stride_q));
        p_cublasLtMatmulPreferenceCreate(&pref2);
        p_cublasLtMatmulPreferenceSetAttribute(pref2, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t hres2;
        int ret2 = 0;
        cublasStatus_t st2 = p_cublasLtMatmulAlgoGetHeuristic(g_lt, d2, lb2, la2, lc2, lc2, pref2, 1, &hres2, &ret2);
        p_cublasLtMatmulPreferenceDestroy(pref2);

        if (st1 == 0 && ret1 > 0 && st2 == 0 && ret2 > 0) {
            op->lt_desc = d1; op->lay_b = lb; op->lay_a = la; op->lay_c = lc;
            op->algo = hres1.algo; op->ws_size = ws; op->has_lt = 1;
            op->lt_desc2 = d2; op->lay_b2 = lb2; op->lay_a2 = la2; op->lay_c2 = lc2;
            op->algo2 = hres2.algo; op->has_lt2 = 1;
            op->i[7] = 1;
            return 0;
        }
        p_cublasLtMatrixLayoutDestroy(lc2); p_cublasLtMatrixLayoutDestroy(la2); p_cublasLtMatrixLayoutDestroy(lb2);
        p_cublasLtMatmulDescDestroy(d2);
        p_cublasLtMatrixLayoutDestroy(lc); p_cublasLtMatrixLayoutDestroy(la); p_cublasLtMatrixLayoutDestroy(lb);
        p_cublasLtMatmulDescDestroy(d1);
    }

    cublasLtMatmulDesc_t d1 = NULL;
    cublasLtMatrixLayout_t lb = NULL, la = NULL, lc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    p_cublasLtMatmulDescCreate(&d1, ct, CUDA_R_32F);
    p_cublasLtMatmulDescSetAttribute(d1, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    p_cublasLtMatmulDescSetAttribute(d1, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    p_cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, head_dim, seq_k, head_dim);
    p_cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, head_dim, seq_q, head_dim);
    p_cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, seq_k, seq_q, seq_k);
    p_cublasLtMatmulPreferenceCreate(&pref);
    p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t hres;
    int ret = 0;
    p_cublasLtMatmulAlgoGetHeuristic(g_lt, d1, lb, la, lc, lc, pref, 1, &hres, &ret);
    p_cublasLtMatmulPreferenceDestroy(pref);
    op->lt_desc = d1; op->lay_b = lb; op->lay_a = la; op->lay_c = lc;
    op->algo = hres.algo; op->ws_size = ws; op->has_lt = (ret > 0) ? 1 : 0;
    /* Pre-build P @ V cublasLt descriptors (required for CUDA Graph capture!). */
    cublasLtMatmulDesc_t d2 = NULL;
    cublasLtMatrixLayout_t lb2 = NULL, la2 = NULL, lc2 = NULL;
    cublasLtMatmulPreference_t pref2 = NULL;
    p_cublasLtMatmulDescCreate(&d2, ct, CUDA_R_32F);
    p_cublasLtMatmulDescSetAttribute(d2, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
    p_cublasLtMatmulDescSetAttribute(d2, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    p_cublasLtMatrixLayoutCreate(&lb2, CUDA_R_32F, head_dim, seq_k, head_dim);
    p_cublasLtMatrixLayoutCreate(&la2, CUDA_R_32F, seq_k, seq_q, seq_k);
    p_cublasLtMatrixLayoutCreate(&lc2, CUDA_R_32F, head_dim, seq_q, head_dim);
    p_cublasLtMatmulPreferenceCreate(&pref2);
    p_cublasLtMatmulPreferenceSetAttribute(pref2, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t hres2;
    int ret2 = 0;
    p_cublasLtMatmulAlgoGetHeuristic(g_lt, d2, lb2, la2, lc2, lc2, pref2, 1, &hres2, &ret2);
    p_cublasLtMatmulPreferenceDestroy(pref2);
    op->lt_desc2 = d2; op->lay_b2 = lb2; op->lay_a2 = la2; op->lay_c2 = lc2;
    op->algo2 = hres2.algo; op->has_lt2 = (ret2 > 0) ? 1 : 0;
    return 0;
}

MARROW_API int32_t marrow_cg_add_sdpa(
    uint64_t handle,
    uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_out, uint64_t d_scores,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, float scale
) {
    return marrow_cg_add_sdpa_masked(handle, d_q, d_k, d_v, 0u, d_out, d_scores, 1u, heads, kv_heads, seq_q, seq_k, head_dim, is_causal, 0, 0, 0, 0, 0, 0, scale);
}

MARROW_API int32_t marrow_cg_add_ext2(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    uint64_t u5, uint64_t u6, uint64_t u7, uint64_t u8, uint64_t u9,
    int32_t i0, int32_t i1, int32_t i2, int32_t i3, int32_t i4, int32_t i5,
    float f0
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    MgOp* op = mg_push_op(g, kind);
    if (!op) return -1;
    op->p0 = p0; op->p1 = p1; op->p2 = p2; op->p3 = p3;
    op->u[0] = u0; op->u[1] = u1; op->u[2] = u2; op->u[3] = u3; op->u[4] = u4;
    op->u[5] = u5; op->u[6] = u6; op->u[7] = u7; op->u[8] = u8; op->u[9] = u9;
    op->i[0] = i0; op->i[1] = i1; op->i[2] = i2; op->i[3] = i3; op->i[4] = i4; op->i[5] = i5;
    op->f[0] = f0;
    return 0;
}

static int32_t mg_launch_1d(CUfunction fn, CUstream st, uint64_t total, void** params) {
    if (total == 0) return 0;
    if (!fn) {
        fprintf(stderr, "marrow_cg: null kernel function\n");
        return -11;
    }
    unsigned int block = 256;
    unsigned int grid = (unsigned int)((total + block - 1) / block);
    CUresult cr = p_cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, st, params, NULL);
    if (cr != 0) { log_cu_err("cuLaunchKernel(1d)", cr); return (int32_t)cr; }
    return 0;
}

static int32_t mg_launch_grid(CUfunction fn, CUstream st, unsigned int grid_x, unsigned int block_x, void** params) {
    if (grid_x == 0) return 0;
    if (!fn) {
        fprintf(stderr, "marrow_cg: null kernel function\n");
        return -11;
    }
    CUresult cr = p_cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, st, params, NULL);
    if (cr != 0) { log_cu_err("cuLaunchKernel(grid)", cr); return (int32_t)cr; }
    return 0;
}

static int32_t mg_lt_matmul(
    cublasLtMatmulDesc_t desc, const void* alpha,
    const void* b, cublasLtMatrixLayout_t lb,
    const void* a, cublasLtMatrixLayout_t la,
    const void* beta,
    const void* c_in, void* c_out, cublasLtMatrixLayout_t lc,
    const cublasLtMatmulAlgo_t* algo, void* ws, size_t ws_size, CUstream st
) {
    if (!desc || !lb || !la || !lc) {
        fprintf(stderr, "marrow_cg: missing cublasLt descriptor\n");
        return -12;
    }
    cublasStatus_t cst = p_cublasLtMatmul(g_lt, desc, alpha, b, lb, a, la, beta, c_in, lc, c_out, lc, algo, ws, ws_size, st);
    if (cst != 0) {
        fprintf(stderr, "marrow_cg: cublasLtMatmul failed (status=%d)\n", cst);
        return (int32_t)cst;
    }
    return 0;
}

static int32_t mg_replay_ops(MarrowCudaGraph* g) {
    CUstream st = g->stream;
    float one = 1.0f, zero = 0.0f;
    int32_t rc = 0;
    for (size_t idx = 0; idx < g->op_count; ++idx) {
        MgOp* op = &g->ops[idx];
        switch (op->kind) {
            case MG_OP_GEMM: {
                if (op->i[0] == 1) {
                    uint64_t m = op->u[0], n = op->u[1], k = op->u[2];
                    uint64_t ak = m * k;
                    void* c1[3] = { &op->p0, &g->d_tmp_a16, &ak };
                    rc = mg_launch_1d(g->fn_f32_to_f16, st, ak, c1);
                    if (rc != 0) return rc;
                    if (op->out_is_f32) {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)op->p1, op->lay_b,
                            (const void*)(uintptr_t)g->d_tmp_a16, op->lay_a,
                            &zero, (const void*)(uintptr_t)op->p2, (void*)(uintptr_t)op->p2, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                    } else {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)op->p1, op->lay_b,
                            (const void*)(uintptr_t)g->d_tmp_a16, op->lay_a,
                            &zero, (const void*)(uintptr_t)g->d_tmp_c16, (void*)(uintptr_t)g->d_tmp_c16, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                        uint64_t mn = m * n;
                        void* c2[3] = { &g->d_tmp_c16, &op->p2, &mn };
                        rc = mg_launch_1d(g->fn_f16_to_f32, st, mn, c2);
                        if (rc != 0) return rc;
                    }
                    if (!op->fused_bias && op->p4 != 0) {
                        void* bp[4] = { &op->p2, &op->p4, &m, &n };
                        CUfunction bf = (op->i[1] == 1) ? g->fn_add_bias_relu
                                      : (op->i[1] == 2) ? g->fn_add_bias_gelu_erf
                                      : (op->i[1] == 3) ? g->fn_add_bias_gelu_tanh
                                      : g->fn_add_bias;
                        rc = mg_launch_1d(bf, st, m * n, bp);
                        if (rc != 0) return rc;
                    } else if (op->i[1] != 0) {
                        uint64_t mn = m * n;
                        void* ap[3] = { &op->p2, &op->p2, &mn };
                        CUfunction af = (op->i[1] == 1) ? g->fn_relu
                                      : (op->i[1] == 2) ? g->fn_gelu_erf
                                      : g->fn_gelu_tanh;
                        rc = mg_launch_1d(af, st, mn, ap);
                        if (rc != 0) return rc;
                    }
                    break;
                }
                if (op->i[0] == 2) {
                    uint64_t m = op->u[0], n = op->u[1], k = op->u[2];
                    uint64_t kn = k * n;
                    void* c1[3] = { &op->p1, &g->d_tmp_a16, &kn };
                    rc = mg_launch_1d(g->fn_f32_to_f16, st, kn, c1);
                    if (rc != 0) return rc;
                    if (op->out_is_f32) {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)g->d_tmp_a16, op->lay_b,
                            (const void*)(uintptr_t)op->p0, op->lay_a,
                            &zero, (const void*)(uintptr_t)op->p2, (void*)(uintptr_t)op->p2, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                    } else {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)g->d_tmp_a16, op->lay_b,
                            (const void*)(uintptr_t)op->p0, op->lay_a,
                            &zero, (const void*)(uintptr_t)g->d_tmp_c16, (void*)(uintptr_t)g->d_tmp_c16, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                        uint64_t mn = m * n;
                        void* c2[3] = { &g->d_tmp_c16, &op->p2, &mn };
                        rc = mg_launch_1d(g->fn_f16_to_f32, st, mn, c2);
                        if (rc != 0) return rc;
                    }
                    if (!op->fused_bias && op->p4 != 0) {
                        void* bp[4] = { &op->p2, &op->p4, &m, &n };
                        CUfunction bf = (op->i[1] == 1) ? g->fn_add_bias_relu
                                      : (op->i[1] == 2) ? g->fn_add_bias_gelu_erf
                                      : (op->i[1] == 3) ? g->fn_add_bias_gelu_tanh
                                      : g->fn_add_bias;
                        rc = mg_launch_1d(bf, st, m * n, bp);
                        if (rc != 0) return rc;
                    } else if (op->i[1] != 0) {
                        uint64_t mn = m * n;
                        void* ap[3] = { &op->p2, &op->p2, &mn };
                        CUfunction af = (op->i[1] == 1) ? g->fn_relu
                                      : (op->i[1] == 2) ? g->fn_gelu_erf
                                      : g->fn_gelu_tanh;
                        rc = mg_launch_1d(af, st, mn, ap);
                        if (rc != 0) return rc;
                    }
                    break;
                }
                rc = mg_lt_matmul(op->lt_desc, &one,
                    (const void*)(uintptr_t)op->p1, op->lay_b,
                    (const void*)(uintptr_t)op->p0, op->lay_a,
                    &zero, (const void*)(uintptr_t)op->p2, (void*)(uintptr_t)op->p2, op->lay_c,
                    &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                if (rc != 0) return rc;
                if (!op->fused_bias && op->p4 != 0) {
                    uint64_t m = op->u[0], n = op->u[1];
                    void* bp[4] = { &op->p2, &op->p4, &m, &n };
                    CUfunction bf = (op->i[1] == 1) ? g->fn_add_bias_relu
                                  : (op->i[1] == 2) ? g->fn_add_bias_gelu_erf
                                  : (op->i[1] == 3) ? g->fn_add_bias_gelu_tanh
                                  : g->fn_add_bias;
                    rc = mg_launch_1d(bf, st, m * n, bp);
                    if (rc != 0) return rc;
                } else if (op->i[1] != 0) {
                    uint64_t mn = op->u[0] * op->u[1];
                    void* ap[3] = { &op->p2, &op->p2, &mn };
                    CUfunction af = (op->i[1] == 1) ? g->fn_relu
                                  : (op->i[1] == 2) ? g->fn_gelu_erf
                                  : g->fn_gelu_tanh;
                    rc = mg_launch_1d(af, st, mn, ap);
                    if (rc != 0) return rc;
                }
                break;
            }
            case MG_OP_EMBEDDING: {
                void* p[5] = { &op->p0, &op->p1, &op->p2, &op->u[0], &op->u[1] };
                rc = mg_launch_1d(g->fn_embedding, st, op->u[0] * op->u[1], p);
                break;
            }
            case MG_OP_BIN: {
                CUfunction fn = (op->u[2] == 0) ? g->fn_add : (op->u[2] == 1) ? g->fn_sub : (op->u[2] == 2) ? g->fn_mul : g->fn_div;
                void* p[5] = { &op->p0, &op->p1, &op->p2, &op->u[0], &op->u[1] };
                rc = mg_launch_1d(fn, st, op->u[0], p);
                break;
            }
            case MG_OP_BCAST_BIN: {
                uint32_t d0 = (uint32_t)op->u[1], d1 = (uint32_t)op->u[2], d2 = (uint32_t)op->u[3], d3 = (uint32_t)op->u[4];
                uint32_t a0 = (uint32_t)op->u[5], a1 = (uint32_t)op->u[6], a2 = (uint32_t)op->u[7], a3 = (uint32_t)op->u[8];
                uint32_t b0 = (uint32_t)op->i[0], b1 = (uint32_t)op->i[1], b2 = (uint32_t)op->i[2], b3 = (uint32_t)op->i[3];
                uint32_t okd = (uint32_t)op->i[4];
                void* p[16] = { &op->p0, &op->p1, &op->p2, &op->u[0], &d0, &d1, &d2, &d3, &a0, &a1, &a2, &a3, &b0, &b1, &b2, &b3 };
                /* Pack op_kind via 17th arg */
                void* p17[17];
                for (int q = 0; q < 16; ++q) p17[q] = p[q];
                p17[16] = &okd;
                rc = mg_launch_1d(g->fn_bcast_bin, st, op->u[0], p17);
                break;
            }
            case MG_OP_SCALAR: {
                uint32_t okd = (uint32_t)op->u[1];
                void* p[5] = { &op->p0, &op->p1, &op->u[0], &op->f[0], &okd };
                rc = mg_launch_1d(g->fn_scalar, st, op->u[0], p);
                break;
            }
            case MG_OP_RELU: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_relu, st, op->u[0], p); break; }
            case MG_OP_SILU: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_silu, st, op->u[0], p); break; }
            case MG_OP_GELU_ERF: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_gelu_erf, st, op->u[0], p); break; }
            case MG_OP_GELU_TANH: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_gelu_tanh, st, op->u[0], p); break; }
            case MG_OP_NEG: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_neg, st, op->u[0], p); break; }
            case MG_OP_SQRT: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_sqrt, st, op->u[0], p); break; }
            case MG_OP_COPY: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_copy, st, op->u[0], p); break; }
            case MG_OP_RMSNORM: {
                uint32_t rows = (uint32_t)op->u[0], cols = (uint32_t)op->u[1], has_w = (uint32_t)op->u[2];
                void* p[7] = { &op->p0, &op->p1, &op->p2, &rows, &cols, &op->f[0], &has_w };
                rc = mg_launch_grid(g->fn_rmsnorm, st, rows, 256, p);
                break;
            }
            case MG_OP_LAYERNORM: {
                uint32_t rows = (uint32_t)op->u[0], cols = (uint32_t)op->u[1], hw = (uint32_t)op->u[2], hb = (uint32_t)op->u[3];
                void* p[9] = { &op->p0, &op->p1, &op->p2, &op->p3, &rows, &cols, &op->f[0], &hw, &hb };
                rc = mg_launch_grid(g->fn_layernorm, st, rows, 256, p);
                break;
            }
            case MG_OP_BATCHNORM: {
                void* p[7] = { &op->p0, &op->p1, &op->p2, &op->p3, &op->u[0], &op->u[1], &op->u[2] };
                rc = mg_launch_1d(g->fn_batchnorm, st, op->u[0], p);
                break;
            }
            case MG_OP_SOFTMAX: {
                uint32_t rows = (uint32_t)op->u[0], cols = (uint32_t)op->u[1], sq = (uint32_t)op->u[2], causal = (uint32_t)op->u[3];
                void* p[5] = { &op->p0, &rows, &cols, &sq, &causal };
                rc = mg_launch_grid(g->fn_softmax_causal, st, rows, 256, p);
                break;
            }
            case MG_OP_IM2COL: {
                uint32_t ci = (uint32_t)op->u[0], hi = (uint32_t)op->u[1], wi = (uint32_t)op->u[2];
                uint32_t kh = (uint32_t)op->u[3], kw = (uint32_t)op->u[4];
                uint32_t ho = (uint32_t)op->u[5], wo = (uint32_t)op->u[6];
                void* p[15] = { &op->p0, &op->p1, &ci, &hi, &wi, &kh, &kw, &op->i[0], &op->i[1], &op->i[2], &op->i[3], &op->i[4], &op->i[5], &ho, &wo };
                rc = mg_launch_1d(g->fn_im2col, st, (uint64_t)ci * kh * kw * ho * wo, p);
                break;
            }
            case MG_OP_MAXPOOL2D: {
                uint32_t ba = (uint32_t)op->u[0], ch = (uint32_t)op->u[1], hi = (uint32_t)op->u[2], wi = (uint32_t)op->u[3];
                uint32_t kh = (uint32_t)op->u[4], kw = (uint32_t)op->u[5], ho = (uint32_t)op->u[6], wo = (uint32_t)op->u[7];
                uint32_t sh = (uint32_t)op->i[0], sw = (uint32_t)op->i[1], ph = (uint32_t)op->i[2], pw = (uint32_t)op->i[3];
                void* p[14] = { &op->p0, &op->p1, &ba, &ch, &hi, &wi, &kh, &kw, &sh, &sw, &ph, &pw, &ho, &wo };
                rc = mg_launch_1d(g->fn_maxpool2d, st, (uint64_t)ba * ch * ho * wo, p);
                break;
            }
            case MG_OP_MEAN_SPATIAL: {
                uint32_t bc = (uint32_t)op->u[0], sp = (uint32_t)op->u[1];
                void* p[4] = { &op->p0, &op->p1, &bc, &sp };
                rc = mg_launch_grid(g->fn_mean_spatial, st, bc, 256, p);
                break;
            }
            case MG_OP_SUM_LAST: {
                uint32_t r = (uint32_t)op->u[0], c = (uint32_t)op->u[1];
                void* p[4] = { &op->p0, &op->p1, &r, &c };
                rc = mg_launch_grid(g->fn_sum_last, st, r, 256, p);
                break;
            }
            case MG_OP_PERMUTE4D: {
                uint32_t od0 = (uint32_t)op->u[1], od1 = (uint32_t)op->u[2], od2 = (uint32_t)op->u[3], od3 = (uint32_t)op->u[4];
                uint32_t is0 = (uint32_t)op->i[0], is1 = (uint32_t)op->i[1], is2 = (uint32_t)op->i[2], is3 = (uint32_t)op->i[3];
                void* p[11] = { &op->p0, &op->p1, &op->u[0], &od0, &od1, &od2, &od3, &is0, &is1, &is2, &is3 };
                rc = mg_launch_1d(g->fn_permute4d, st, op->u[0], p);
                break;
            }
            case MG_OP_SLICE_LAST: {
                void* p[6] = { &op->p0, &op->p1, &op->u[0], &op->u[1], &op->u[2], &op->u[3] };
                rc = mg_launch_1d(g->fn_slice_last, st, op->u[0] * op->u[3], p);
                break;
            }
            case MG_OP_SELECT_DIM1: {
                void* p[6] = { &op->p0, &op->p1, &op->u[0], &op->u[1], &op->u[2], &op->u[3] };
                rc = mg_launch_1d(g->fn_select_dim1, st, op->u[0] * op->u[2], p);
                break;
            }
            case MG_OP_CAT2_LAST: {
                void* p[6] = { &op->p0, &op->p1, &op->p2, &op->u[0], &op->u[1], &op->u[2] };
                rc = mg_launch_1d(g->fn_cat2_last, st, op->u[0] * (op->u[1] + op->u[2]), p);
                break;
            }
            case MG_OP_EXPAND_GQA: {
                uint32_t b = (uint32_t)op->u[0], kh = (uint32_t)op->u[1], rp = (uint32_t)op->u[2], sq = (uint32_t)op->u[3], dm = (uint32_t)op->u[4];
                void* p[7] = { &op->p0, &op->p1, &b, &kh, &rp, &sq, &dm };
                rc = mg_launch_1d(g->fn_expand_gqa, st, (uint64_t)b * kh * rp * sq * dm, p);
                break;
            }
            case MG_OP_SDPA: {
                uint64_t batch = op->u[5] > 0 ? op->u[5] : 1u;
                uint64_t heads = op->u[0], kv_heads = op->u[1], sq = op->u[2], sk = op->u[3], hd = op->u[4];
                uint64_t group = heads / kv_heads;
                float scale = op->f[0];
                uint32_t r32 = (uint32_t)sq, c32 = (uint32_t)sk, cs32 = (uint32_t)op->i[0];
                uint32_t has_mask = (uint32_t)op->i[1], mask_is_bool = (uint32_t)op->i[2];
                if (op->i[7] == 1) {
                    rc = mg_lt_matmul(op->lt_desc, &scale,
                        (const void*)(uintptr_t)op->p1, op->lay_b,
                        (const void*)(uintptr_t)op->p0, op->lay_a,
                        &zero, (const void*)(uintptr_t)op->p4, (void*)(uintptr_t)op->p4, op->lay_c,
                        &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                    if (rc != 0) return rc;
                    uint32_t total_rows = (uint32_t)(batch * heads * sq);
                    void* smp[5] = { &op->p4, &total_rows, &c32, &r32, &cs32 };
                    rc = mg_launch_grid(g->fn_softmax_causal, st, total_rows, 256, smp);
                    if (rc != 0) return rc;
                    rc = mg_lt_matmul(op->lt_desc2, &one,
                        (const void*)(uintptr_t)op->p2, op->lay_b2,
                        (const void*)(uintptr_t)op->p4, op->lay_a2,
                        &zero, (const void*)(uintptr_t)op->p3, (void*)(uintptr_t)op->p3, op->lay_c2,
                        &op->algo2, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                    if (rc != 0) return rc;
                    break;
                }
                uint32_t ms0 = (uint32_t)op->i[3], ms1 = (uint32_t)op->i[4], ms2 = (uint32_t)op->i[5], ms3 = (uint32_t)op->i[6];
                for (uint64_t b = 0; b < batch; ++b) {
                    for (uint64_t h = 0; h < heads; ++h) {
                        uint64_t kv_h = h / group;
                        CUdeviceptr qp = op->p0 + (b * heads + h) * sq * hd * 4u;
                        CUdeviceptr kp = op->p1 + (b * kv_heads + kv_h) * sk * hd * 4u;
                        CUdeviceptr vp = op->p2 + (b * kv_heads + kv_h) * sk * hd * 4u;
                        CUdeviceptr outp = op->p3 + (b * heads + h) * sq * hd * 4u;
                        CUdeviceptr sp = op->p4;
                        rc = mg_lt_matmul(op->lt_desc, &scale,
                            (const void*)(uintptr_t)kp, op->lay_b,
                            (const void*)(uintptr_t)qp, op->lay_a,
                            &zero, (const void*)(uintptr_t)sp, (void*)(uintptr_t)sp, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                        if (has_mask) {
                            uint32_t b32 = (uint32_t)b, h32 = (uint32_t)h;
                            CUdeviceptr mf = mask_is_bool ? 0u : op->p5;
                            CUdeviceptr mb = mask_is_bool ? op->p5 : 0u;
                            void* smp[14] = { &sp, &mf, &mb, &r32, &c32, &cs32, &has_mask, &mask_is_bool, &b32, &h32, &ms0, &ms1, &ms2, &ms3 };
                            rc = mg_launch_grid(g->fn_softmax_masked, st, r32, 256, smp);
                        } else {
                            void* smp[5] = { &sp, &r32, &c32, &r32, &cs32 };
                            rc = mg_launch_grid(g->fn_softmax_causal, st, r32, 256, smp);
                        }
                        if (rc != 0) return rc;
                        rc = mg_lt_matmul(op->lt_desc2, &one,
                            (const void*)(uintptr_t)vp, op->lay_b2,
                            (const void*)(uintptr_t)sp, op->lay_a2,
                            &zero, (const void*)(uintptr_t)outp, (void*)(uintptr_t)outp, op->lay_c2,
                            &op->algo2, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                    }
                }
                break;
            }
            case MG_OP_SIGMOID: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_sigmoid, st, op->u[0], p); break; }
            case MG_OP_TANH: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_tanh, st, op->u[0], p); break; }
            case MG_OP_RSQRT: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_rsqrt, st, op->u[0], p); break; }
            case MG_OP_EXP: { void* p[3] = { &op->p0, &op->p1, &op->u[0] }; rc = mg_launch_1d(g->fn_exp, st, op->u[0], p); break; }
            case MG_OP_POW_SCALAR: { void* p[4] = { &op->p0, &op->p1, &op->u[0], &op->f[0] }; rc = mg_launch_1d(g->fn_pow_scalar, st, op->u[0], p); break; }
            case MG_OP_PERMUTE5D: {
                uint32_t od0 = (uint32_t)op->u[1], od1 = (uint32_t)op->u[2], od2 = (uint32_t)op->u[3], od3 = (uint32_t)op->u[4], od4 = (uint32_t)op->u[5];
                uint32_t is0 = (uint32_t)op->i[0], is1 = (uint32_t)op->i[1], is2 = (uint32_t)op->i[2], is3 = (uint32_t)op->i[3], is4 = (uint32_t)op->i[4];
                void* p[13] = { &op->p0, &op->p1, &op->u[0], &od0, &od1, &od2, &od3, &od4, &is0, &is1, &is2, &is3, &is4 };
                rc = mg_launch_1d(g->fn_permute5d, st, op->u[0], p);
                break;
            }
            case MG_OP_SLICE3D: {
                void* p[8] = { &op->p0, &op->p1, &op->u[0], &op->u[1], &op->u[2], &op->u[3], &op->u[4], &op->u[5] };
                rc = mg_launch_1d(g->fn_slice3d, st, op->u[0] * op->u[5] * op->u[2], p);
                break;
            }
            case MG_OP_COPY_STRIDED3D: {
                void* p[7] = { &op->p0, &op->p1, &op->u[0], &op->u[1], &op->u[2], &op->u[3], &op->u[4] };
                rc = mg_launch_1d(g->fn_copy_strided3d, st, op->u[0] * op->u[1] * op->u[4], p);
                break;
            }
            case MG_OP_REDUCE_AXIS: {
                uint32_t is_mean = (uint32_t)op->u[3];
                void* p[6] = { &op->p0, &op->p1, &op->u[0], &op->u[1], &op->u[2], &is_mean };
                rc = mg_launch_1d(g->fn_reduce_axis, st, op->u[0] * op->u[2], p);
                break;
            }
            case MG_OP_AVGPOOL2D: {
                uint32_t ba = (uint32_t)op->u[0], ch = (uint32_t)op->u[1], hi = (uint32_t)op->u[2], wi = (uint32_t)op->u[3];
                uint32_t kh = (uint32_t)op->u[4], kw = (uint32_t)op->u[5], ho = (uint32_t)op->u[6], wo = (uint32_t)op->u[7];
                uint32_t sh = (uint32_t)op->i[0], sw = (uint32_t)op->i[1], ph = (uint32_t)op->i[2], pw = (uint32_t)op->i[3];
                void* p[14] = { &op->p0, &op->p1, &ba, &ch, &hi, &wi, &kh, &kw, &sh, &sw, &ph, &pw, &ho, &wo };
                rc = mg_launch_1d(g->fn_avg_pool2d, st, (uint64_t)ba * ch * ho * wo, p);
                break;
            }
            case MG_OP_ADAPTIVE_AVGPOOL2D: {
                uint32_t ba = (uint32_t)op->u[0], ch = (uint32_t)op->u[1], hi = (uint32_t)op->u[2], wi = (uint32_t)op->u[3];
                uint32_t ho = (uint32_t)op->u[4], wo = (uint32_t)op->u[5];
                void* p[8] = { &op->p0, &op->p1, &ba, &ch, &hi, &wi, &ho, &wo };
                rc = mg_launch_1d(g->fn_adaptive_avg_pool2d, st, (uint64_t)ba * ch * ho * wo, p);
                break;
            }
            case MG_OP_UPSAMPLE_NEAREST2D: {
                uint32_t ba = (uint32_t)op->u[0], ch = (uint32_t)op->u[1], hi = (uint32_t)op->u[2], wi = (uint32_t)op->u[3];
                uint32_t ho = (uint32_t)op->u[4], wo = (uint32_t)op->u[5];
                void* p[8] = { &op->p0, &op->p1, &ba, &ch, &hi, &wi, &ho, &wo };
                rc = mg_launch_1d(g->fn_upsample_nearest2d, st, (uint64_t)ba * ch * ho * wo, p);
                break;
            }
            case MG_OP_UPSAMPLE_BILINEAR2D: {
                uint32_t ba = (uint32_t)op->u[0], ch = (uint32_t)op->u[1], hi = (uint32_t)op->u[2], wi = (uint32_t)op->u[3];
                uint32_t ho = (uint32_t)op->u[4], wo = (uint32_t)op->u[5], ac = (uint32_t)op->i[0];
                void* p[9] = { &op->p0, &op->p1, &ba, &ch, &hi, &wi, &ho, &wo, &ac };
                rc = mg_launch_1d(g->fn_upsample_bilinear2d, st, (uint64_t)ba * ch * ho * wo, p);
                break;
            }
            case MG_OP_GROUPNORM: {
                uint32_t ba = (uint32_t)op->u[0], ch = (uint32_t)op->u[1], sp = (uint32_t)op->u[2], gr = (uint32_t)op->u[3];
                uint32_t hw = (uint32_t)op->i[0], hb = (uint32_t)op->i[1];
                void* p[11] = { &op->p0, &op->p1, &op->p2, &op->p3, &ba, &ch, &sp, &gr, &op->f[0], &hw, &hb };
                rc = mg_launch_grid(g->fn_group_norm, st, (unsigned int)(ba * gr), 256, p);
                break;
            }
            case MG_OP_WHERE: {
                void* p[8] = { &op->p0, &op->p1, &op->p2, &op->p3, &op->u[0], &op->u[1], &op->u[2], &op->u[3] };
                rc = mg_launch_1d(g->fn_where, st, op->u[0], p);
                break;
            }
            case MG_OP_ADD_ROW_BIAS: {
                void* p[4] = { &op->p0, &op->p1, &op->u[0], &op->u[1] };
                rc = mg_launch_1d(g->fn_add_row_bias, st, op->u[0] * op->u[1], p);
                break;
            }
            case MG_OP_SILU_MUL: {
                void* p[4] = { &op->p0, &op->p1, &op->p2, &op->u[0] };
                rc = mg_launch_1d(g->fn_silu_mul, st, op->u[0], p);
                break;
            }
            default:
                return -10;
        }
        if (rc != 0) return rc;
    }
    return 0;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static int32_t mg_capture_graph(MarrowCudaGraph* g) {
    if (g->graph_exec) {
        p_cuGraphExecDestroy(g->graph_exec);
        g->graph_exec = NULL;
    }
    g->used_graph = 0;
    g->graph_ready = 0;
    CUgraph graph = NULL;
    CUresult beg_cr = p_cuStreamBeginCapture_v2(g->stream, CU_STREAM_CAPTURE_MODE_GLOBAL);
    if (beg_cr != 0) {
        log_cu_err("cuStreamBeginCapture_v2", beg_cr);
        return (int32_t)beg_cr;
    }
    int32_t replay_rc = mg_replay_ops(g);
    CUresult end_cr = p_cuStreamEndCapture(g->stream, &graph);
    if (replay_rc != 0) {
        if (graph) p_cuGraphDestroy(graph);
        fprintf(stderr, "marrow_cg: mg_replay_ops failed during capture (rc=%d)\n", replay_rc);
        return replay_rc;
    }
    if (end_cr != 0) {
        log_cu_err("cuStreamEndCapture", end_cr);
        if (graph) p_cuGraphDestroy(graph);
        return (int32_t)end_cr;
    }
    CUresult inst_cr = p_cuGraphInstantiateWithFlags(&g->graph_exec, graph, 0);
    p_cuGraphDestroy(graph);
    if (inst_cr != 0) {
        log_cu_err("cuGraphInstantiateWithFlags", inst_cr);
        return (int32_t)inst_cr;
    }
    g->graph_ready = 1;
    g->used_graph = 1;
    return 0;
}

MARROW_API int32_t marrow_cg_compile_and_run(
    uint64_t handle,
    uint64_t d_out,
    float* host_out,
    uint64_t out_numel,
    int32_t warmup,
    int32_t iters,
    int32_t* out_used_graph,
    double* out_median_ms,
    double* out_min_ms
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g) return -1;
    /* 1. Warmup pass outside graph capture (populates cublasLt heuristic caches!). */
    int32_t rc = mg_replay_ops(g);
    if (rc != 0) return rc;
    CUresult scr = p_cuStreamSynchronize(g->stream);
    if (scr != 0) { log_cu_err("cuStreamSynchronize(warmup)", scr); return (int32_t)scr; }

    /* 2. Full-graph CUDA Graph capture + instantiation (never swallow capture errors). */
    rc = mg_capture_graph(g);
    if (rc != 0) return rc;
    if (out_used_graph) *out_used_graph = g->used_graph;

    for (int32_t w = 0; w < warmup; ++w) {
        int32_t lrc = g->graph_ready ? (int32_t)p_cuGraphLaunch(g->graph_exec, g->stream) : mg_replay_ops(g);
        if (lrc != 0) { log_cu_err("cuGraphLaunch", (CUresult)lrc); return lrc; }
        scr = p_cuStreamSynchronize(g->stream);
        if (scr != 0) { log_cu_err("cuStreamSynchronize", scr); return (int32_t)scr; }
    }

    int32_t n_it = iters > 0 ? iters : 1;
    double* ms = (double*)calloc((size_t)n_it, sizeof(double));
    CUevent ev0 = NULL, ev1 = NULL;
    p_cuEventCreate(&ev0, CU_EVENT_DEFAULT);
    p_cuEventCreate(&ev1, CU_EVENT_DEFAULT);
    for (int32_t it = 0; it < n_it; ++it) {
        p_cuEventRecord(ev0, g->stream);
        int32_t lrc = g->graph_ready ? (int32_t)p_cuGraphLaunch(g->graph_exec, g->stream) : mg_replay_ops(g);
        if (lrc != 0) {
            log_cu_err("cuGraphLaunch", (CUresult)lrc);
            p_cuEventDestroy_v2(ev0);
            p_cuEventDestroy_v2(ev1);
            free(ms);
            return lrc;
        }
        p_cuEventRecord(ev1, g->stream);
        p_cuEventSynchronize(ev1);
        float elapsed_ms = 0.0f;
        p_cuEventElapsedTime(&elapsed_ms, ev0, ev1);
        ms[it] = (double)elapsed_ms;
    }
    p_cuEventDestroy_v2(ev0);
    p_cuEventDestroy_v2(ev1);
    qsort(ms, (size_t)n_it, sizeof(double), cmp_double);
    if (out_median_ms) *out_median_ms = ms[n_it / 2];
    if (out_min_ms) *out_min_ms = ms[0];
    free(ms);

    if (host_out && out_numel > 0 && d_out != 0) {
        CUresult cp_cr = p_cuMemcpyDtoH_v2(host_out, (CUdeviceptr)d_out, (size_t)out_numel * 4u);
        if (cp_cr != 0) { log_cu_err("cuMemcpyDtoH_v2", cp_cr); return (int32_t)cp_cr; }
    }
    return 0;
}

MARROW_API int32_t marrow_cg_compile(uint64_t handle, int32_t* out_used_graph) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g) return -1;
    int32_t rc = mg_replay_ops(g);
    if (rc != 0) return rc;
    CUresult scr = p_cuStreamSynchronize(g->stream);
    if (scr != 0) { log_cu_err("cuStreamSynchronize(compile)", scr); return (int32_t)scr; }
    rc = mg_capture_graph(g);
    if (rc != 0) return rc;
    if (out_used_graph) *out_used_graph = g->used_graph;
    return 0;
}

MARROW_API int32_t marrow_cg_run_once(
    uint64_t handle,
    uint64_t d_out,
    float* host_out,
    uint64_t out_numel,
    double* out_elapsed_ms
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g) return -1;
    CUevent ev0 = NULL, ev1 = NULL;
    p_cuEventCreate(&ev0, CU_EVENT_DEFAULT);
    p_cuEventCreate(&ev1, CU_EVENT_DEFAULT);
    p_cuEventRecord(ev0, g->stream);
    int32_t rc = 0;
    if (g->graph_ready) rc = p_cuGraphLaunch(g->graph_exec, g->stream);
    else rc = mg_replay_ops(g);
    p_cuEventRecord(ev1, g->stream);
    p_cuEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    p_cuEventElapsedTime(&elapsed_ms, ev0, ev1);
    p_cuEventDestroy_v2(ev0);
    p_cuEventDestroy_v2(ev1);
    if (out_elapsed_ms) *out_elapsed_ms = (double)elapsed_ms;
    if (rc != 0) return rc;
    if (host_out && out_numel > 0 && d_out != 0) {
        p_cuMemcpyDtoH_v2(host_out, (CUdeviceptr)d_out, (size_t)out_numel * 4u);
    }
    return 0;
}

#ifdef _WIN32
extern int32_t WINCALL QueryPerformanceCounter(int64_t* count);
extern int32_t WINCALL QueryPerformanceFrequency(int64_t* freq);
static double shim_host_now_ms(void) {
    int64_t c = 0, f = 0;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    return (f > 0) ? ((double)c * 1000.0 / (double)f) : 0.0;
}
#else
#include <time.h>
static double shim_host_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

MARROW_API int32_t marrow_cg_compile_and_run_dual(
    uint64_t handle,
    uint64_t d_out,
    float* host_out,
    uint64_t out_numel,
    int32_t warmup,
    int32_t iters,
    int32_t* out_used_graph,
    double* out_dev_med_ms,
    double* out_dev_min_ms,
    double* out_host_med_ms,
    double* out_host_p95_ms,
    double* out_host_cv_pct
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g) return -1;
    int32_t rc = mg_replay_ops(g);
    if (rc != 0) return rc;
    CUresult scr = p_cuStreamSynchronize(g->stream);
    if (scr != 0) { log_cu_err("cuStreamSynchronize(warmup)", scr); return (int32_t)scr; }
    rc = mg_capture_graph(g);
    if (rc != 0) return rc;
    if (out_used_graph) *out_used_graph = g->used_graph;
    for (int32_t w = 0; w < warmup; ++w) {
        int32_t lrc = g->graph_ready ? (int32_t)p_cuGraphLaunch(g->graph_exec, g->stream) : mg_replay_ops(g);
        if (lrc != 0) { log_cu_err("cuGraphLaunch", (CUresult)lrc); return lrc; }
        scr = p_cuStreamSynchronize(g->stream);
        if (scr != 0) { log_cu_err("cuStreamSynchronize", scr); return (int32_t)scr; }
    }
    int32_t n_it = iters > 0 ? iters : 1;
    double* dev_ms = (double*)calloc((size_t)n_it, sizeof(double));
    double* host_ms = (double*)calloc((size_t)n_it, sizeof(double));
    CUevent ev0 = NULL, ev1 = NULL;
    p_cuEventCreate(&ev0, CU_EVENT_DEFAULT);
    p_cuEventCreate(&ev1, CU_EVENT_DEFAULT);
    double h_sum = 0.0;
    for (int32_t it = 0; it < n_it; ++it) {
        double t0 = shim_host_now_ms();
        p_cuEventRecord(ev0, g->stream);
        int32_t lrc = g->graph_ready ? (int32_t)p_cuGraphLaunch(g->graph_exec, g->stream) : mg_replay_ops(g);
        if (lrc != 0) {
            log_cu_err("cuGraphLaunch", (CUresult)lrc);
            p_cuEventDestroy_v2(ev0);
            p_cuEventDestroy_v2(ev1);
            free(dev_ms);
            free(host_ms);
            return lrc;
        }
        p_cuEventRecord(ev1, g->stream);
        p_cuEventSynchronize(ev1);
        double t1 = shim_host_now_ms();
        float elapsed_ms = 0.0f;
        p_cuEventElapsedTime(&elapsed_ms, ev0, ev1);
        dev_ms[it] = (double)elapsed_ms;
        host_ms[it] = t1 - t0;
        h_sum += host_ms[it];
    }
    p_cuEventDestroy_v2(ev0);
    p_cuEventDestroy_v2(ev1);
    double h_mean = h_sum / (double)n_it;
    double h_var = 0.0;
    for (int32_t it = 0; it < n_it; ++it) {
        double d = host_ms[it] - h_mean;
        h_var += d * d;
    }
    double h_cv = (h_mean > 0.0 && n_it > 1) ? (sqrt(h_var / (double)(n_it - 1)) / h_mean * 100.0) : 0.0;
    qsort(dev_ms, (size_t)n_it, sizeof(double), cmp_double);
    qsort(host_ms, (size_t)n_it, sizeof(double), cmp_double);
    int32_t p95_idx = (int32_t)ceil(0.95 * (double)n_it) - 1;
    if (p95_idx < 0) p95_idx = 0;
    if (p95_idx >= n_it) p95_idx = n_it - 1;
    double d_med = (n_it % 2 == 1) ? dev_ms[n_it / 2] : 0.5 * (dev_ms[n_it / 2 - 1] + dev_ms[n_it / 2]);
    double h_med = (n_it % 2 == 1) ? host_ms[n_it / 2] : 0.5 * (host_ms[n_it / 2 - 1] + host_ms[n_it / 2]);
    if (out_dev_med_ms) *out_dev_med_ms = d_med;
    if (out_dev_min_ms) *out_dev_min_ms = dev_ms[0];
    if (out_host_med_ms) *out_host_med_ms = h_med;
    if (out_host_p95_ms) *out_host_p95_ms = host_ms[p95_idx];
    if (out_host_cv_pct) *out_host_cv_pct = h_cv;
    free(dev_ms);
    free(host_ms);
    if (host_out && out_numel > 0 && d_out != 0) {
        p_cuMemcpyDtoH_v2(host_out, (CUdeviceptr)d_out, (size_t)out_numel * 4u);
    }
    return 0;
}

/* =========================================================================
 * Phase 10: Device-resident GPU Training Engine (marrow_cuda_train_*)
 * ========================================================================= */

typedef struct TrBlock {
    uint64_t ptr;
    uint64_t bytes;
    int32_t in_use;
} TrBlock;

typedef struct TrGemmCacheEntry {
    int32_t valid;
    int32_t ta, tb, dt, out_dt, ct;
    uint64_t m, n, k;
    uint64_t last_used;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lb, la, lc;
    cublasLtMatmulAlgo_t algo;
} TrGemmCacheEntry;

#define TR_POOL_INIT_CAP 4096
#define TR_GEMM_CACHE_MAX 256

static int g_tr_ready = 0;
static CUstream g_tr_stream = NULL;
static CUmodule g_tr_mod = NULL;
static CUdeviceptr g_tr_ws = 0;
static size_t g_tr_ws_bytes = 32u * 1024u * 1024u;
static CUdeviceptr g_tr_a16 = 0;
static size_t g_tr_a16_bytes = 0;
static CUdeviceptr g_tr_b16 = 0;
static size_t g_tr_b16_bytes = 0;
static CUdeviceptr g_tr_c16 = 0;
static size_t g_tr_c16_bytes = 0;
static CUresult (*p_cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = NULL;

static TrBlock* g_tr_pool = NULL;
static int32_t g_tr_pool_len = 0;
static int32_t g_tr_pool_cap = 0;
static uint64_t g_tr_live_allocs = 0;
static TrGemmCacheEntry g_tr_gemm_cache[TR_GEMM_CACHE_MAX];
static uint64_t g_tr_gemm_clock = 0;

static CUfunction g_fn_zero = NULL;
static CUfunction g_fn_add = NULL;
static CUfunction g_fn_add_inplace = NULL;
static CUfunction g_fn_scale = NULL;
static CUfunction g_fn_add_row_bias = NULL;
static CUfunction g_fn_add_chan_bias = NULL;
static CUfunction g_fn_sum_rows = NULL;
static CUfunction g_fn_sum_nhw = NULL;
static CUfunction g_fn_f32_to_f16 = NULL;
static CUfunction g_fn_f16_to_f32 = NULL;
static CUfunction g_fn_relu_fwd = NULL;
static CUfunction g_fn_relu_bwd = NULL;
static CUfunction g_fn_silu_fwd = NULL;
static CUfunction g_fn_silu_bwd = NULL;
static CUfunction g_fn_gelu_fwd = NULL;
static CUfunction g_fn_gelu_bwd = NULL;
static CUfunction g_fn_swiglu_fwd = NULL;
static CUfunction g_fn_swiglu_bwd = NULL;
static CUfunction g_fn_rmsnorm_fwd = NULL;
static CUfunction g_fn_rmsnorm_bwd_dx = NULL;
static CUfunction g_fn_rmsnorm_bwd_dw = NULL;
static CUfunction g_fn_layernorm_fwd = NULL;
static CUfunction g_fn_layernorm_bwd_dx = NULL;
static CUfunction g_fn_layernorm_bwd_dwb = NULL;
static CUfunction g_fn_bn2d_fwd = NULL;
static CUfunction g_fn_bn2d_bwd = NULL;
static CUfunction g_fn_rope_fwd = NULL;
static CUfunction g_fn_rope_bwd = NULL;
static CUfunction g_fn_sdpa_fwd = NULL;
static CUfunction g_fn_sdpa_bwd_delta = NULL;
static CUfunction g_fn_sdpa_bwd_dq = NULL;
static CUfunction g_fn_sdpa_bwd_dkv = NULL;
static CUfunction g_fn_qkv_split = NULL;
static CUfunction g_fn_qkv_merge = NULL;
static CUfunction g_fn_im2col_nhwc = NULL;
static CUfunction g_fn_col2im_nhwc = NULL;
static CUfunction g_fn_nhwc_to_nchw_bias = NULL;
static CUfunction g_fn_nchw_to_nhwc = NULL;
static CUfunction g_fn_gap_fwd = NULL;
static CUfunction g_fn_gap_bwd = NULL;
static CUfunction g_fn_emb_fwd = NULL;
static CUfunction g_fn_emb_bwd = NULL;
static CUfunction g_fn_ce_fwd_bwd = NULL;
static CUfunction g_fn_gnorm_sq_check = NULL;
static CUfunction g_fn_gunscale_clip = NULL;
static CUfunction g_fn_adamw_step = NULL;
static CUfunction g_fn_adamw_step_cond = NULL;
static CUfunction g_fn_im2col_from_nhwc = NULL;
static CUfunction g_fn_col2im_to_nhwc = NULL;
static CUfunction g_fn_bn2d_nhwc_fwd = NULL;
static CUfunction g_fn_bn2d_nhwc_bwd = NULL;
static CUfunction g_fn_bn_nhwc_fwd_stats = NULL;
static CUfunction g_fn_bn_nhwc_fwd_fin = NULL;
static CUfunction g_fn_bn_nhwc_fwd_apply = NULL;
static CUfunction g_fn_bn_nhwc_bwd_stats = NULL;
static CUfunction g_fn_bn_nhwc_bwd_fin = NULL;
static CUfunction g_fn_bn_nhwc_bwd_apply = NULL;
static CUdeviceptr g_tr_bn_part = 0;
static size_t g_tr_bn_part_cap = 0;
static CUfunction g_fn_gap_nhwc_fwd = NULL;
static CUfunction g_fn_gap_nhwc_bwd = NULL;
static uint64_t g_tr_f16_hits = 0u;
static uint64_t g_tr_f32_hits = 0u;

static int32_t tr_load_fn(CUfunction* dst, const char* name) {
    return p_cuModuleGetFunction(dst, g_tr_mod, name);
}

static int32_t tr_ensure_tmp(CUdeviceptr* ptr, size_t* cap, size_t need) {
    if (need == 0) return 0;
    if (*cap >= need && *ptr != 0) return 0;
    if (*ptr != 0) p_cuMemFree_v2(*ptr);
    size_t alloc_sz = (need + 4095u) & ~((size_t)4095u);
    if (p_cuMemAlloc_v2(ptr, alloc_sz) != 0) return -1;
    *cap = alloc_sz;
    return 0;
}

static void tr_launch_1d(CUfunction fn, uint64_t n, void** params) {
    if (n == 0 || !fn) return;
    unsigned int threads = 256u;
    unsigned int blocks = (unsigned int)((n + 255u) / 256u);
    p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, g_tr_stream, params, NULL);
}

MARROW_API int32_t marrow_cuda_train_init(const char* cubin_path, uint64_t path_len) {
    if (g_tr_ready) return 0;
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
#ifdef _WIN32
    void* cu_mod = shim_dlopen("nvcuda.dll");
#else
    void* cu_mod = shim_dlopen("libcuda.so.1");
#endif
    if (cu_mod) {
        p_cuMemcpyDtoDAsync_v2 = shim_dlsym(cu_mod, "cuMemcpyDtoDAsync_v2");
    }
    if (!g_tr_stream) {
        CUresult scr = p_cuStreamCreate(&g_tr_stream, CU_STREAM_NON_BLOCKING);
        if (scr != 0) { log_cu_err("cuStreamCreate(train)", scr); return -2; }
    }
    if (!g_tr_ws) {
        CUresult wcr = p_cuMemAlloc_v2(&g_tr_ws, g_tr_ws_bytes);
        if (wcr != 0) { log_cu_err("cuMemAlloc_v2(train_ws)", wcr); return -3; }
    }
    char* path_buf = (char*)malloc((size_t)path_len + 1u);
    if (!path_buf) return -6;
    if (path_len > 0 && cubin_path) memcpy(path_buf, cubin_path, (size_t)path_len);
    path_buf[path_len] = '\0';
    FILE* f = fopen(path_buf, "rb");
    free(path_buf);
    if (!f) return -4;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return -5; }
    uint8_t* data = (uint8_t*)malloc((size_t)sz);
    if (!data) { fclose(f); return -6; }
    size_t got = fread(data, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(data); return -7; }
    CUresult mr = p_cuModuleLoadData(&g_tr_mod, data);
    free(data);
    if (mr != 0) { log_cu_err("cuModuleLoadData(train)", mr); g_tr_mod = NULL; return -8; }

    int32_t lr = 0;
    lr |= tr_load_fn(&g_fn_zero, "t_zero_f32");
    lr |= tr_load_fn(&g_fn_add, "t_add_f32");
    lr |= tr_load_fn(&g_fn_add_inplace, "t_add_inplace_f32");
    lr |= tr_load_fn(&g_fn_scale, "t_scale_f32");
    lr |= tr_load_fn(&g_fn_add_row_bias, "t_add_row_bias_f32");
    lr |= tr_load_fn(&g_fn_add_chan_bias, "t_add_chan_bias_f32");
    lr |= tr_load_fn(&g_fn_sum_rows, "t_sum_rows_f32");
    lr |= tr_load_fn(&g_fn_sum_nhw, "t_sum_nhw_f32");
    lr |= tr_load_fn(&g_fn_f32_to_f16, "t_f32_to_f16");
    lr |= tr_load_fn(&g_fn_f16_to_f32, "t_f16_to_f32");
    lr |= tr_load_fn(&g_fn_relu_fwd, "t_relu_fwd");
    lr |= tr_load_fn(&g_fn_relu_bwd, "t_relu_bwd");
    lr |= tr_load_fn(&g_fn_silu_fwd, "t_silu_fwd");
    lr |= tr_load_fn(&g_fn_silu_bwd, "t_silu_bwd");
    lr |= tr_load_fn(&g_fn_gelu_fwd, "t_gelu_fwd");
    lr |= tr_load_fn(&g_fn_gelu_bwd, "t_gelu_bwd");
    lr |= tr_load_fn(&g_fn_swiglu_fwd, "t_swiglu_fwd");
    lr |= tr_load_fn(&g_fn_swiglu_bwd, "t_swiglu_bwd");
    lr |= tr_load_fn(&g_fn_rmsnorm_fwd, "t_rmsnorm_fwd");
    lr |= tr_load_fn(&g_fn_rmsnorm_bwd_dx, "t_rmsnorm_bwd_dx");
    lr |= tr_load_fn(&g_fn_rmsnorm_bwd_dw, "t_rmsnorm_bwd_dw");
    lr |= tr_load_fn(&g_fn_layernorm_fwd, "t_layernorm_fwd");
    lr |= tr_load_fn(&g_fn_layernorm_bwd_dx, "t_layernorm_bwd_dx");
    lr |= tr_load_fn(&g_fn_layernorm_bwd_dwb, "t_layernorm_bwd_dwb");
    lr |= tr_load_fn(&g_fn_bn2d_fwd, "t_batchnorm2d_fwd");
    lr |= tr_load_fn(&g_fn_bn2d_bwd, "t_batchnorm2d_bwd");
    lr |= tr_load_fn(&g_fn_rope_fwd, "t_rope_fwd");
    lr |= tr_load_fn(&g_fn_rope_bwd, "t_rope_bwd");
    lr |= tr_load_fn(&g_fn_sdpa_fwd, "t_sdpa_fwd");
    lr |= tr_load_fn(&g_fn_sdpa_bwd_delta, "t_sdpa_bwd_delta");
    lr |= tr_load_fn(&g_fn_sdpa_bwd_dq, "t_sdpa_bwd_dq");
    lr |= tr_load_fn(&g_fn_sdpa_bwd_dkv, "t_sdpa_bwd_dkv");
    lr |= tr_load_fn(&g_fn_qkv_split, "t_qkv_split_f32");
    lr |= tr_load_fn(&g_fn_qkv_merge, "t_qkv_merge_f32");
    lr |= tr_load_fn(&g_fn_im2col_nhwc, "t_im2col_nhwc_f32");
    lr |= tr_load_fn(&g_fn_col2im_nhwc, "t_col2im_nhwc_f32");
    lr |= tr_load_fn(&g_fn_nhwc_to_nchw_bias, "t_nhwc_to_nchw_bias_f32");
    lr |= tr_load_fn(&g_fn_nchw_to_nhwc, "t_nchw_to_nhwc_f32");
    lr |= tr_load_fn(&g_fn_gap_fwd, "t_global_avg_pool2d_fwd");
    lr |= tr_load_fn(&g_fn_gap_bwd, "t_global_avg_pool2d_bwd");
    lr |= tr_load_fn(&g_fn_emb_fwd, "t_embedding_fwd");
    lr |= tr_load_fn(&g_fn_emb_bwd, "t_embedding_bwd");
    lr |= tr_load_fn(&g_fn_ce_fwd_bwd, "t_cross_entropy_fwd_bwd");
    lr |= tr_load_fn(&g_fn_gnorm_sq_check, "t_grad_norm_sq_check_f32");
    lr |= tr_load_fn(&g_fn_gunscale_clip, "t_grad_unscale_clip_f32");
    lr |= tr_load_fn(&g_fn_adamw_step, "t_adamw_step_f32");
    lr |= tr_load_fn(&g_fn_adamw_step_cond, "t_adamw_step_cond_f32");
    lr |= tr_load_fn(&g_fn_im2col_from_nhwc, "t_im2col_from_nhwc_f32");
    lr |= tr_load_fn(&g_fn_col2im_to_nhwc, "t_col2im_to_nhwc_f32");
    lr |= tr_load_fn(&g_fn_bn2d_nhwc_fwd, "t_batchnorm2d_nhwc_fwd");
    lr |= tr_load_fn(&g_fn_bn2d_nhwc_bwd, "t_batchnorm2d_nhwc_bwd");
    lr |= tr_load_fn(&g_fn_bn_nhwc_fwd_stats, "t_bn_nhwc_fwd_stats");
    lr |= tr_load_fn(&g_fn_bn_nhwc_fwd_fin, "t_bn_nhwc_fwd_finalize");
    lr |= tr_load_fn(&g_fn_bn_nhwc_fwd_apply, "t_bn_nhwc_fwd_apply");
    lr |= tr_load_fn(&g_fn_bn_nhwc_bwd_stats, "t_bn_nhwc_bwd_stats");
    lr |= tr_load_fn(&g_fn_bn_nhwc_bwd_fin, "t_bn_nhwc_bwd_finalize");
    lr |= tr_load_fn(&g_fn_bn_nhwc_bwd_apply, "t_bn_nhwc_bwd_apply");
    lr |= tr_load_fn(&g_fn_gap_nhwc_fwd, "t_gap_nhwc_fwd");
    lr |= tr_load_fn(&g_fn_gap_nhwc_bwd, "t_gap_nhwc_bwd");
    if (lr != 0) {
        fprintf(stderr, "marrow_cuda: failed loading one or more train kernel symbols\n");
        if (g_tr_mod) { p_cuModuleUnload(g_tr_mod); g_tr_mod = NULL; }
        return -9;
    }
    g_tr_ready = 1;
    return 0;
}

MARROW_API int32_t marrow_cuda_train_alloc(uint64_t bytes, uint64_t* out_ptr) {
    if (!g_tr_ready) {
        int32_t rc = marrow_cuda_init();
        if (rc != 0) return rc;
    }
    uint64_t need = (bytes == 0u) ? 256u : ((bytes + 255u) & ~((uint64_t)255u));
    int32_t best = -1;
    uint64_t best_sz = UINT64_MAX;
    for (int32_t i = 0; i < g_tr_pool_len; ++i) {
        if (!g_tr_pool[i].in_use && g_tr_pool[i].bytes >= need && g_tr_pool[i].bytes < best_sz) {
            best = i;
            best_sz = g_tr_pool[i].bytes;
            if (best_sz == need) break;
        }
    }
    if (best >= 0) {
        g_tr_pool[best].in_use = 1;
        g_tr_live_allocs += 1u;
        *out_ptr = g_tr_pool[best].ptr;
        return 0;
    }
    CUdeviceptr dptr = 0;
    CUresult cr = p_cuMemAlloc_v2(&dptr, (size_t)need);
    if (cr != 0) { log_cu_err("cuMemAlloc_v2(train)", cr); return cr; }
    if (g_tr_pool_len >= g_tr_pool_cap) {
        int32_t new_cap = (g_tr_pool_cap == 0) ? TR_POOL_INIT_CAP : (g_tr_pool_cap * 2);
        TrBlock* np = (TrBlock*)realloc(g_tr_pool, (size_t)new_cap * sizeof(TrBlock));
        if (np) {
            g_tr_pool = np;
            g_tr_pool_cap = new_cap;
        }
    }
    if (g_tr_pool_len < g_tr_pool_cap) {
        g_tr_pool[g_tr_pool_len].ptr = (uint64_t)dptr;
        g_tr_pool[g_tr_pool_len].bytes = need;
        g_tr_pool[g_tr_pool_len].in_use = 1;
        g_tr_pool_len += 1;
    }
    g_tr_live_allocs += 1u;
    *out_ptr = (uint64_t)dptr;
    return 0;
}

MARROW_API void marrow_cuda_train_free(uint64_t ptr) {
    if (ptr == 0) return;
    for (int32_t i = 0; i < g_tr_pool_len; ++i) {
        if (g_tr_pool[i].ptr == ptr) {
            if (g_tr_pool[i].in_use) {
                g_tr_pool[i].in_use = 0;
                if (g_tr_live_allocs > 0) g_tr_live_allocs -= 1u;
            }
            return;
        }
    }
    CUresult fr = p_cuMemFree_v2((CUdeviceptr)ptr);
    if (fr == 0 && g_tr_live_allocs > 0) {
        g_tr_live_allocs -= 1u;
    } else if (fr != 0) {
        log_cu_err("cuMemFree_v2(train)", fr);
    }
}

MARROW_API uint64_t marrow_cuda_train_live_allocs(void) {
    return g_tr_live_allocs;
}

MARROW_API int32_t marrow_cuda_train_h2d_f32(uint64_t dst, const float* src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    CUresult cr = g_tr_stream
        ? p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst, src, (size_t)numel * 4u, g_tr_stream)
        : p_cuMemcpyHtoD_v2((CUdeviceptr)dst, src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("h2d_f32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_h2d_u32(uint64_t dst, const uint32_t* src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    CUresult cr = g_tr_stream
        ? p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst, src, (size_t)numel * 4u, g_tr_stream)
        : p_cuMemcpyHtoD_v2((CUdeviceptr)dst, src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("h2d_u32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_h2d_bytes(uint64_t dst, const uint8_t* src, uint64_t bytes) {
    if (bytes == 0 || !src) return 0;
    CUresult cr = g_tr_stream
        ? p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst, src, (size_t)bytes, g_tr_stream)
        : p_cuMemcpyHtoD_v2((CUdeviceptr)dst, src, (size_t)bytes);
    if (cr != 0) log_cu_err("h2d_bytes", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2h_f32(float* dst, uint64_t src, uint64_t numel) {
    if (numel == 0 || !dst) return 0;
    if (g_tr_stream) p_cuStreamSynchronize(g_tr_stream);
    CUresult cr = p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("d2h_f32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2h_u32(uint32_t* dst, uint64_t src, uint64_t numel) {
    if (numel == 0 || !dst) return 0;
    if (g_tr_stream) p_cuStreamSynchronize(g_tr_stream);
    CUresult cr = p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("d2h_u32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2h_bytes(uint8_t* dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0 || !dst) return 0;
    if (g_tr_stream) p_cuStreamSynchronize(g_tr_stream);
    CUresult cr = p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, (size_t)bytes);
    if (cr != 0) log_cu_err("d2h_bytes", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0 || dst == src) return 0;
    if (p_cuMemcpyDtoDAsync_v2 && g_tr_stream) {
        return p_cuMemcpyDtoDAsync_v2((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)bytes, g_tr_stream);
    }
    return -1;
}

MARROW_API int32_t marrow_cuda_train_sync(void) {
    if (!g_tr_stream) return 0;
    return p_cuStreamSynchronize(g_tr_stream);
}

MARROW_API int32_t marrow_cuda_train_event_ms(uint64_t* out_ev) {
    CUevent ev = NULL;
    CUresult cr = p_cuEventCreate(&ev, CU_EVENT_DEFAULT);
    if (cr != 0) return cr;
    p_cuEventRecord(ev, g_tr_stream);
    *out_ev = (uint64_t)(uintptr_t)ev;
    return 0;
}

MARROW_API int32_t marrow_cuda_train_event_elapsed(uint64_t ev0, uint64_t ev1, double* out_ms) {
    CUevent e0 = (CUevent)(uintptr_t)ev0;
    CUevent e1 = (CUevent)(uintptr_t)ev1;
    p_cuEventSynchronize(e1);
    float ms = 0.0f;
    CUresult cr = p_cuEventElapsedTime(&ms, e0, e1);
    p_cuEventDestroy_v2(e0);
    p_cuEventDestroy_v2(e1);
    if (out_ms) *out_ms = (double)ms;
    return cr;
}

static TrGemmCacheEntry* tr_get_gemm_entry(int32_t ta, int32_t tb, uint64_t m, uint64_t n, uint64_t k, int32_t dt, int32_t out_dt, int32_t ct) {
    g_tr_gemm_clock += 1u;
    for (int32_t i = 0; i < TR_GEMM_CACHE_MAX; ++i) {
        TrGemmCacheEntry* e = &g_tr_gemm_cache[i];
        if (e->valid && e->ta == ta && e->tb == tb && e->m == m && e->n == n && e->k == k && e->dt == dt && e->out_dt == out_dt && e->ct == ct) {
            e->last_used = g_tr_gemm_clock;
            return e;
        }
    }
    int32_t slot = -1;
    uint64_t oldest_tick = UINT64_MAX;
    int32_t oldest_slot = 0;
    for (int32_t i = 0; i < TR_GEMM_CACHE_MAX; ++i) {
        if (!g_tr_gemm_cache[i].valid) { slot = i; break; }
        if (g_tr_gemm_cache[i].last_used < oldest_tick) {
            oldest_tick = g_tr_gemm_cache[i].last_used;
            oldest_slot = i;
        }
    }
    if (slot < 0) {
        slot = oldest_slot;
        TrGemmCacheEntry* ev = &g_tr_gemm_cache[slot];
        if (ev->valid) {
            if (ev->lc) p_cublasLtMatrixLayoutDestroy(ev->lc);
            if (ev->la) p_cublasLtMatrixLayoutDestroy(ev->la);
            if (ev->lb) p_cublasLtMatrixLayoutDestroy(ev->lb);
            if (ev->desc) p_cublasLtMatmulDescDestroy(ev->desc);
            memset(ev, 0, sizeof(TrGemmCacheEntry));
        }
    }
    int64_t lda = ta ? (int64_t)m : (int64_t)k;
    int64_t ldb = tb ? (int64_t)k : (int64_t)n;
    int64_t ldc = (int64_t)n;
    int32_t op_left = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t op_right = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    uint64_t b_rows = tb ? k : n;
    uint64_t b_cols = tb ? n : k;
    uint64_t a_rows = ta ? m : k;
    uint64_t a_cols = ta ? k : m;

    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t lb = NULL, la = NULL, lc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    if (p_cublasLtMatmulDescCreate(&desc, ct, CUDA_R_32F) != 0) return NULL;
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_left, sizeof(op_left));
    p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_right, sizeof(op_right));
    p_cublasLtMatrixLayoutCreate(&lb, dt, b_rows, b_cols, ldb);
    p_cublasLtMatrixLayoutCreate(&la, dt, a_rows, a_cols, lda);
    p_cublasLtMatrixLayoutCreate(&lc, out_dt, n, m, ldc);
    p_cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = g_tr_ws_bytes;
    p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t hres;
    int returned = 0;
    cublasStatus_t st = p_cublasLtMatmulAlgoGetHeuristic(g_lt, desc, lb, la, lc, lc, pref, 1, &hres, &returned);
    p_cublasLtMatmulPreferenceDestroy(pref);
    if (st != 0 || returned <= 0) {
        p_cublasLtMatrixLayoutDestroy(lc);
        p_cublasLtMatrixLayoutDestroy(la);
        p_cublasLtMatrixLayoutDestroy(lb);
        p_cublasLtMatmulDescDestroy(desc);
        return NULL;
    }
    TrGemmCacheEntry* e = &g_tr_gemm_cache[slot];
    e->valid = 1;
    e->ta = ta; e->tb = tb; e->dt = dt; e->out_dt = out_dt; e->ct = ct;
    e->m = m; e->n = n; e->k = k;
    e->last_used = g_tr_gemm_clock;
    e->desc = desc; e->lb = lb; e->la = la; e->lc = lc;
    e->algo = hres.algo;
    return e;
}

MARROW_API void marrow_cuda_train_reset_prec_stats(void) { g_tr_f16_hits = 0u; g_tr_f32_hits = 0u; }
MARROW_API uint64_t marrow_cuda_train_get_f16_hits(void) { return g_tr_f16_hits; }
MARROW_API uint64_t marrow_cuda_train_get_f32_hits(void) { return g_tr_f32_hits; }

MARROW_API int32_t marrow_cuda_train_gemm_f32(
    int32_t trans_a, int32_t trans_b,
    uint64_t m, uint64_t n, uint64_t k,
    float alpha, uint64_t d_a, uint64_t d_b,
    float beta, uint64_t d_c,
    int32_t precision_mode
) {
    /* precision_mode: 0=exact F32, 1=TF32, 2=AMP FP16 Tensor Core */
    uint64_t min_dim = m < n ? (m < k ? m : k) : (n < k ? n : k);
    if (precision_mode == 2 && min_dim >= 64ULL && (m * n * k) >= 4000000ULL) {
        uint64_t na = m * k;
        uint64_t nb = k * n;
        if (tr_ensure_tmp(&g_tr_a16, &g_tr_a16_bytes, (size_t)na * 2u) == 0 &&
            tr_ensure_tmp(&g_tr_b16, &g_tr_b16_bytes, (size_t)nb * 2u) == 0) {
            /* Preferred: mixed FP16 inputs -> F32 output (supports beta != 0, skips f16_to_f32). */
            TrGemmCacheEntry* e16 = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
            if (e16) {
                void* pa[3] = { &d_a, &g_tr_a16, &na };
                void* pb[3] = { &d_b, &g_tr_b16, &nb };
                tr_launch_1d(g_fn_f32_to_f16, na, pa);
                tr_launch_1d(g_fn_f32_to_f16, nb, pb);
                cublasStatus_t st = p_cublasLtMatmul(
                    g_lt, e16->desc, &alpha,
                    (const void*)(uintptr_t)g_tr_b16, e16->lb,
                    (const void*)(uintptr_t)g_tr_a16, e16->la,
                    &beta,
                    (const void*)(uintptr_t)d_c, e16->lc,
                    (void*)(uintptr_t)d_c, e16->lc,
                    &e16->algo, (void*)(uintptr_t)g_tr_ws, g_tr_ws_bytes, g_tr_stream
                );
                if (st == 0) { g_tr_f16_hits += 1u; return 0; }
            }
        }
        if (beta == 0.0f) {
            uint64_t nc = m * n;
            if (tr_ensure_tmp(&g_tr_a16, &g_tr_a16_bytes, (size_t)na * 2u) == 0 &&
                tr_ensure_tmp(&g_tr_b16, &g_tr_b16_bytes, (size_t)nb * 2u) == 0 &&
                tr_ensure_tmp(&g_tr_c16, &g_tr_c16_bytes, (size_t)nc * 2u) == 0) {
                TrGemmCacheEntry* e16 = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F);
                if (e16) {
                    void* pa[3] = { &d_a, &g_tr_a16, &na };
                    void* pb[3] = { &d_b, &g_tr_b16, &nb };
                    tr_launch_1d(g_fn_f32_to_f16, na, pa);
                    tr_launch_1d(g_fn_f32_to_f16, nb, pb);
                    cublasStatus_t st = p_cublasLtMatmul(
                        g_lt, e16->desc, &alpha,
                        (const void*)(uintptr_t)g_tr_b16, e16->lb,
                        (const void*)(uintptr_t)g_tr_a16, e16->la,
                        &beta,
                        (const void*)(uintptr_t)g_tr_c16, e16->lc,
                        (void*)(uintptr_t)g_tr_c16, e16->lc,
                        &e16->algo, (void*)(uintptr_t)g_tr_ws, g_tr_ws_bytes, g_tr_stream
                    );
                    if (st == 0) {
                        void* pc[3] = { &g_tr_c16, &d_c, &nc };
                        tr_launch_1d(g_fn_f16_to_f32, nc, pc);
                        g_tr_f16_hits += 1u;
                        return 0;
                    }
                }
            }
        }
    }
    g_tr_f32_hits += 1u;
    int32_t ct = (precision_mode >= 1) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    TrGemmCacheEntry* e = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_32F, CUDA_R_32F, ct);
    if (!e) {
        e = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
    }
    if (!e) return -2;
    return p_cublasLtMatmul(
        g_lt, e->desc, &alpha,
        (const void*)(uintptr_t)d_b, e->lb,
        (const void*)(uintptr_t)d_a, e->la,
        &beta,
        (const void*)(uintptr_t)d_c, e->lc,
        (void*)(uintptr_t)d_c, e->lc,
        &e->algo, (void*)(uintptr_t)g_tr_ws, g_tr_ws_bytes, g_tr_stream
    );
}

MARROW_API void marrow_cuda_train_zero(uint64_t out, uint64_t n) {
    void* p[2] = { &out, &n };
    tr_launch_1d(g_fn_zero, n, p);
}

MARROW_API void marrow_cuda_train_add(uint64_t a, uint64_t b, uint64_t out, uint64_t n) {
    void* p[4] = { &a, &b, &out, &n };
    tr_launch_1d(g_fn_add, n, p);
}

MARROW_API void marrow_cuda_train_add_inplace(uint64_t dst, uint64_t src, uint64_t n) {
    void* p[3] = { &dst, &src, &n };
    tr_launch_1d(g_fn_add_inplace, n, p);
}

MARROW_API void marrow_cuda_train_scale(uint64_t inp, uint64_t out, float s, uint64_t n) {
    void* p[4] = { &inp, &out, &s, &n };
    tr_launch_1d(g_fn_scale, n, p);
}

MARROW_API void marrow_cuda_train_add_row_bias(uint64_t out, uint64_t bias, uint64_t rows, uint64_t cols) {
    void* p[4] = { &out, &bias, &rows, &cols };
    tr_launch_1d(g_fn_add_row_bias, rows * cols, p);
}

MARROW_API void marrow_cuda_train_add_chan_bias(uint64_t out, uint64_t bias, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &out, &bias, &batch, &ch, &hw };
    tr_launch_1d(g_fn_add_chan_bias, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_sum_rows(uint64_t inp, uint64_t out, uint64_t rows, uint64_t cols) {
    void* p[4] = { &inp, &out, &rows, &cols };
    tr_launch_1d(g_fn_sum_rows, cols, p);
}

MARROW_API void marrow_cuda_train_sum_nhw(uint64_t inp, uint64_t out, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &inp, &out, &batch, &ch, &hw };
    tr_launch_1d(g_fn_sum_nhw, ch, p);
}

MARROW_API void marrow_cuda_train_relu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    void* p[3] = { &x, &y, &n };
    tr_launch_1d(g_fn_relu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_relu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    void* p[4] = { &dy, &x, &dx, &n };
    tr_launch_1d(g_fn_relu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_silu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    void* p[3] = { &x, &y, &n };
    tr_launch_1d(g_fn_silu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_silu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    void* p[4] = { &dy, &x, &dx, &n };
    tr_launch_1d(g_fn_silu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_gelu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    void* p[3] = { &x, &y, &n };
    tr_launch_1d(g_fn_gelu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_gelu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    void* p[4] = { &dy, &x, &dx, &n };
    tr_launch_1d(g_fn_gelu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_swiglu_fwd(uint64_t gate, uint64_t up, uint64_t out, uint64_t n) {
    void* p[4] = { &gate, &up, &out, &n };
    tr_launch_1d(g_fn_swiglu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_swiglu_bwd(uint64_t dout, uint64_t gate, uint64_t up, uint64_t d_gate, uint64_t d_up, uint64_t n) {
    void* p[6] = { &dout, &gate, &up, &d_gate, &d_up, &n };
    tr_launch_1d(g_fn_swiglu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_rmsnorm_fwd(uint64_t x, uint64_t w, uint64_t y, uint64_t rstd, uint64_t rows, uint64_t cols, float eps) {
    void* p[7] = { &x, &w, &y, &rstd, &rows, &cols, &eps };
    p_cuLaunchKernel(g_fn_rmsnorm_fwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_rmsnorm_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t rstd, uint64_t dx, uint64_t dw, uint64_t rows, uint64_t cols) {
    void* p1[7] = { &dy, &x, &w, &rstd, &dx, &rows, &cols };
    p_cuLaunchKernel(g_fn_rmsnorm_bwd_dx, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_tr_stream, p1, NULL);
    void* p2[6] = { &dy, &x, &rstd, &dw, &rows, &cols };
    tr_launch_1d(g_fn_rmsnorm_bwd_dw, cols, p2);
}

MARROW_API void marrow_cuda_train_layernorm_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t y, uint64_t mean_out, uint64_t rstd_out, uint64_t rows, uint64_t cols, float eps) {
    void* p[9] = { &x, &w, &b, &y, &mean_out, &rstd_out, &rows, &cols, &eps };
    p_cuLaunchKernel(g_fn_layernorm_fwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_layernorm_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t mean_in, uint64_t rstd_in, uint64_t dx, uint64_t dw, uint64_t db, uint64_t rows, uint64_t cols) {
    void* p1[8] = { &dy, &x, &w, &mean_in, &rstd_in, &dx, &rows, &cols };
    p_cuLaunchKernel(g_fn_layernorm_bwd_dx, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_tr_stream, p1, NULL);
    void* p2[8] = { &dy, &x, &mean_in, &rstd_in, &dw, &db, &rows, &cols };
    tr_launch_1d(g_fn_layernorm_bwd_dwb, cols, p2);
}

MARROW_API void marrow_cuda_train_bn2d_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t rmean, uint64_t rvar, uint64_t y, uint64_t smean, uint64_t srstd, uint64_t batch, uint64_t ch, uint64_t hw, float eps, float momentum, int32_t training) {
    void* p[14] = { &x, &w, &b, &rmean, &rvar, &y, &smean, &srstd, &batch, &ch, &hw, &eps, &momentum, &training };
    p_cuLaunchKernel(g_fn_bn2d_fwd, (unsigned int)ch, 1, 1, 256, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_bn2d_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t smean, uint64_t srstd, uint64_t dx, uint64_t dw, uint64_t db, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[11] = { &dy, &x, &w, &smean, &srstd, &dx, &dw, &db, &batch, &ch, &hw };
    p_cuLaunchKernel(g_fn_bn2d_bwd, (unsigned int)ch, 1, 1, 256, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_rope_fwd(uint64_t x, uint64_t y, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    void* p[6] = { &x, &y, &total_rows, &seq_len, &head_dim, &theta };
    tr_launch_1d(g_fn_rope_fwd, total_rows, p);
}

MARROW_API void marrow_cuda_train_rope_bwd(uint64_t dy, uint64_t dx, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    void* p[6] = { &dy, &dx, &total_rows, &seq_len, &head_dim, &theta };
    tr_launch_1d(g_fn_rope_bwd, total_rows, p);
}

MARROW_API void marrow_cuda_train_sdpa_fwd(uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim, int32_t is_causal, float scale) {
    uint64_t q_rows = batch * heads * seq_q;
    void* p[13] = { &q, &k, &v, &out, &lse, &batch, &heads, &kv_heads, &seq_q, &seq_k, &head_dim, &is_causal, &scale };
    p_cuLaunchKernel(g_fn_sdpa_fwd, (unsigned int)q_rows, 1, 1, 64, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_sdpa_bwd(uint64_t dout, uint64_t out, uint64_t q, uint64_t k, uint64_t v, uint64_t lse, uint64_t delta, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim, int32_t is_causal, float scale) {
    uint64_t q_rows = batch * heads * seq_q;
    uint64_t kv_rows = batch * kv_heads * seq_k;
    void* pd[5] = { &dout, &out, &delta, &q_rows, &head_dim };
    tr_launch_1d(g_fn_sdpa_bwd_delta, q_rows, pd);
    void* pq2[15] = { &dout, &q, &k, &v, &lse, &delta, &dq, &batch, &heads, &kv_heads, &seq_q, &seq_k, &head_dim, &is_causal, &scale };
    p_cuLaunchKernel(g_fn_sdpa_bwd_dq, (unsigned int)q_rows, 1, 1, 64, 1, 1, 0, g_tr_stream, pq2, NULL);
    void* pkv[16] = { &dout, &q, &k, &v, &lse, &delta, &dk, &dv, &batch, &heads, &kv_heads, &seq_q, &seq_k, &head_dim, &is_causal, &scale };
    p_cuLaunchKernel(g_fn_sdpa_bwd_dkv, (unsigned int)kv_rows, 1, 1, 64, 1, 1, 0, g_tr_stream, pkv, NULL);
}

MARROW_API void marrow_cuda_train_qkv_split(uint64_t inp, uint64_t out, uint64_t batch, uint64_t seq_len, uint64_t heads, uint64_t head_dim) {
    void* p[6] = { &inp, &out, &batch, &seq_len, &heads, &head_dim };
    tr_launch_1d(g_fn_qkv_split, batch * seq_len * heads * head_dim, p);
}

MARROW_API void marrow_cuda_train_qkv_merge(uint64_t inp, uint64_t out, uint64_t batch, uint64_t seq_len, uint64_t heads, uint64_t head_dim) {
    void* p[6] = { &inp, &out, &batch, &seq_len, &heads, &head_dim };
    tr_launch_1d(g_fn_qkv_merge, batch * seq_len * heads * head_dim, p);
}

MARROW_API void marrow_cuda_train_im2col_nhwc(uint64_t inp, uint64_t col, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    void* p[14] = { &inp, &col, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_fn_im2col_nhwc, batch * h_out * w_out * c_in * kh * kw, p);
}

MARROW_API void marrow_cuda_train_col2im_nhwc(uint64_t col, uint64_t dx, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    uint64_t dx_n = batch * c_in * h_in * w_in;
    marrow_cuda_train_zero(dx, dx_n);
    void* p[14] = { &col, &dx, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_fn_col2im_nhwc, batch * h_out * w_out * c_in * kh * kw, p);
}

MARROW_API void marrow_cuda_train_nhwc_to_nchw_bias(uint64_t inp, uint64_t bias, int32_t has_bias, uint64_t out, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[7] = { &inp, &bias, &has_bias, &out, &batch, &ch, &hw };
    tr_launch_1d(g_fn_nhwc_to_nchw_bias, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_nchw_to_nhwc(uint64_t inp, uint64_t out, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &inp, &out, &batch, &ch, &hw };
    tr_launch_1d(g_fn_nchw_to_nhwc, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_gap_fwd(uint64_t x, uint64_t y, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &x, &y, &batch, &ch, &hw };
    tr_launch_1d(g_fn_gap_fwd, batch * ch, p);
}

MARROW_API void marrow_cuda_train_gap_bwd(uint64_t dy, uint64_t dx, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &dy, &dx, &batch, &ch, &hw };
    tr_launch_1d(g_fn_gap_bwd, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_emb_fwd(uint64_t weight, uint64_t ids, uint64_t out, uint64_t n_ids, uint64_t dim) {
    void* p[5] = { &weight, &ids, &out, &n_ids, &dim };
    tr_launch_1d(g_fn_emb_fwd, n_ids * dim, p);
}

MARROW_API void marrow_cuda_train_emb_bwd(uint64_t dout, uint64_t ids, uint64_t dweight, uint64_t n_ids, uint64_t dim) {
    void* p[5] = { &dout, &ids, &dweight, &n_ids, &dim };
    tr_launch_1d(g_fn_emb_bwd, n_ids * dim, p);
}

MARROW_API void marrow_cuda_train_ce_fwd_bwd(uint64_t logits, uint64_t targets, uint64_t dlogits, uint64_t loss_out, uint64_t rows, uint64_t vocab, float loss_scale) {
    uint64_t one = 1u;
    marrow_cuda_train_zero(loss_out, one);
    void* p[7] = { &logits, &targets, &dlogits, &loss_out, &rows, &vocab, &loss_scale };
    p_cuLaunchKernel(g_fn_ce_fwd_bwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_grad_norm_sq_check(uint64_t g, uint64_t norm_sq, uint64_t found_inf, uint64_t n) {
    if (n == 0) return;
    unsigned int blocks = (unsigned int)((n + 255u) / 256u);
    if (blocks > 128u) blocks = 128u;
    void* p[4] = { &g, &norm_sq, &found_inf, &n };
    p_cuLaunchKernel(g_fn_gnorm_sq_check, blocks, 1, 1, 256, 1, 1, 0, g_tr_stream, p, NULL);
}

MARROW_API void marrow_cuda_train_grad_unscale_clip(uint64_t g, float scale, uint64_t n) {
    void* p[3] = { &g, &scale, &n };
    tr_launch_1d(g_fn_gunscale_clip, n, p);
}

MARROW_API void marrow_cuda_train_adamw_step(uint64_t p, uint64_t g, uint64_t m, uint64_t v, uint64_t n, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2) {
    void* params[12] = { &p, &g, &m, &v, &n, &lr, &beta1, &beta2, &eps, &wd, &bc1, &bc2 };
    tr_launch_1d(g_fn_adamw_step, n, params);
}

MARROW_API void marrow_cuda_train_adamw_step_cond(uint64_t p, uint64_t g, uint64_t m, uint64_t v, uint64_t found_inf, uint64_t n, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2) {
    void* params[13] = { &p, &g, &m, &v, &found_inf, &n, &lr, &beta1, &beta2, &eps, &wd, &bc1, &bc2 };
    tr_launch_1d(g_fn_adamw_step_cond, n, params);
}

MARROW_API void marrow_cuda_train_im2col_from_nhwc(uint64_t inp, uint64_t col, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    void* p[14] = { &inp, &col, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_fn_im2col_from_nhwc, batch * h_out * w_out * c_in * kh * kw, p);
}

MARROW_API void marrow_cuda_train_col2im_to_nhwc(uint64_t col, uint64_t dx, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    void* p[14] = { &col, &dx, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_fn_col2im_to_nhwc, batch * h_in * w_in * c_in, p);
}

MARROW_API void marrow_cuda_train_bn2d_nhwc_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t rmean, uint64_t rvar, uint64_t y, uint64_t smean, uint64_t srstd, uint64_t batch, uint64_t ch, uint64_t hw, float eps, float momentum, int32_t training) {
    if (ch == 0 || hw == 0 || batch == 0) return;
    unsigned int c_tiles = (unsigned int)((ch + 31u) / 32u);
    uint64_t m_total = batch * hw;
    uint32_t splits = (m_total >= 1024u) ? 32u : ((m_total >= 256u) ? 8u : 1u);
    size_t part_floats = (size_t)c_tiles * (size_t)splits * 32u;
    size_t need = (part_floats * 3u + (size_t)ch * 2u) * sizeof(float);
    if (tr_ensure_tmp(&g_tr_bn_part, &g_tr_bn_part_cap, need) != 0) return;
    uint64_t p_mean = (uint64_t)g_tr_bn_part;
    uint64_t p_m2 = p_mean + part_floats * sizeof(float);
    uint64_t p_cnt = p_m2 + part_floats * sizeof(float);
    uint64_t d_scale = p_cnt + part_floats * sizeof(float);
    uint64_t d_shift = d_scale + (size_t)ch * sizeof(float);
    if (training != 0) {
        void* p1[7] = { &x, &p_mean, &p_m2, &p_cnt, &m_total, &ch, &splits };
        p_cuLaunchKernel(g_fn_bn_nhwc_fwd_stats, c_tiles, splits, 1, 256, 1, 1, 0, g_tr_stream, p1, NULL);
    }
    void* p2[17] = { &p_mean, &p_m2, &p_cnt, &rmean, &rvar, &smean, &srstd, &w, &b, &d_scale, &d_shift, &m_total, &ch, &splits, &eps, &momentum, &training };
    p_cuLaunchKernel(g_fn_bn_nhwc_fwd_fin, c_tiles, 1, 1, 32, 1, 1, 0, g_tr_stream, p2, NULL);
    uint64_t total = m_total * ch;
    uint32_t ch_u = (uint32_t)ch;
    void* p3[6] = { &x, &d_scale, &d_shift, &y, &total, &ch_u };
    tr_launch_1d(g_fn_bn_nhwc_fwd_apply, total, p3);
}

MARROW_API void marrow_cuda_train_bn2d_nhwc_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t smean, uint64_t srstd, uint64_t dx, uint64_t dw, uint64_t db, uint64_t batch, uint64_t ch, uint64_t hw) {
    if (ch == 0 || hw == 0 || batch == 0) return;
    unsigned int c_tiles = (unsigned int)((ch + 31u) / 32u);
    uint64_t m_total = batch * hw;
    uint32_t splits = (m_total >= 1024u) ? 32u : ((m_total >= 256u) ? 8u : 1u);
    size_t part_floats = (size_t)c_tiles * (size_t)splits * 32u;
    size_t need = (part_floats * 2u + (size_t)ch * 2u) * sizeof(float);
    if (tr_ensure_tmp(&g_tr_bn_part, &g_tr_bn_part_cap, need) != 0) return;
    uint64_t p_s1 = (uint64_t)g_tr_bn_part;
    uint64_t p_s2 = p_s1 + part_floats * sizeof(float);
    uint64_t d_sum1 = p_s2 + part_floats * sizeof(float);
    uint64_t d_sum2 = d_sum1 + (size_t)ch * sizeof(float);
    void* p1[9] = { &dy, &x, &smean, &srstd, &p_s1, &p_s2, &m_total, &ch, &splits };
    p_cuLaunchKernel(g_fn_bn_nhwc_bwd_stats, c_tiles, splits, 1, 256, 1, 1, 0, g_tr_stream, p1, NULL);
    void* p2[8] = { &p_s1, &p_s2, &dw, &db, &d_sum1, &d_sum2, &ch, &splits };
    p_cuLaunchKernel(g_fn_bn_nhwc_bwd_fin, c_tiles, 1, 1, 32, 1, 1, 0, g_tr_stream, p2, NULL);
    uint64_t total = m_total * ch;
    uint32_t ch_u = (uint32_t)ch;
    float inv_m = 1.0f / (float)m_total;
    void* p3[11] = { &dy, &x, &w, &smean, &srstd, &d_sum1, &d_sum2, &dx, &total, &ch_u, &inv_m };
    tr_launch_1d(g_fn_bn_nhwc_bwd_apply, total, p3);
}

MARROW_API void marrow_cuda_train_gap_nhwc_fwd(uint64_t x, uint64_t y, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &x, &y, &batch, &ch, &hw };
    tr_launch_1d(g_fn_gap_nhwc_fwd, batch * ch, p);
}

MARROW_API void marrow_cuda_train_gap_nhwc_bwd(uint64_t dy, uint64_t dx, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &dy, &dx, &batch, &ch, &hw };
    tr_launch_1d(g_fn_gap_nhwc_bwd, batch * ch * hw, p);
}
