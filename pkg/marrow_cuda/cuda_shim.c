/*
 * Dynamic CUDA Driver API + cublasLt shim for marrow_cuda (zero hardcoded user paths).
 * Windows uses LoadLibraryA/GetProcAddress directly (no <windows.h> needed).
 * Linux uses dlopen/dlsym.
 *
 * Device selection is process-wide. Serialize calls across host threads and
 * select the owning device before using its handles. Pools, kernels, streams
 * and GEMM workspaces belong to the selected primary context.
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
extern int WINCALL CreateDirectoryA(const char* path, void* sec);
extern uint32_t WINCALL GetCurrentProcessId(void);
extern int WINCALL MoveFileExA(const char* src, const char* dst, uint32_t flags);
#ifndef MOVEFILE_REPLACE_EXISTING
#define MOVEFILE_REPLACE_EXISTING 0x1u
#endif
static void* shim_dlopen(const char* name) { return LoadLibraryA(name); }
static void* shim_dlsym(void* mod, const char* name) { return GetProcAddress(mod, name); }
#else
#define MARROW_API
#define WINCALL
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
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
#define CUBLASLT_EPILOGUE_DEFAULT 1
#define CUBLASLT_EPILOGUE_RELU 2
#define CUBLASLT_EPILOGUE_BIAS 4
#define CUBLASLT_EPILOGUE_RELU_BIAS 6
#define CUBLASLT_EPILOGUE_GELU 32
#define CUBLASLT_EPILOGUE_GELU_BIAS 36
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES 1
#define CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT 9
#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT 5
#define CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET 6
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_MEMHOSTALLOC_PORTABLE 1
#define CU_STREAM_NON_BLOCKING 1
#define CU_STREAM_CAPTURE_MODE_GLOBAL 0
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL 1
#define CU_EVENT_DEFAULT 0

static int g_initialized = 0;
static CUdevice g_device = 0;
static CUcontext g_ctx = NULL;
static int g_dev_count = 0;
static int g_active_dev_idx = 0;
#define MARROW_CUDA_MAX_DEVICES 8
static CUdevice g_devs[MARROW_CUDA_MAX_DEVICES];
static CUcontext g_dev_ctxs[MARROW_CUDA_MAX_DEVICES];
static cublasLtHandle_t g_dev_lt[MARROW_CUDA_MAX_DEVICES];
#define g_lt (g_dev_lt[g_active_dev_idx])

static CUresult (*p_cuInit)(unsigned int) = NULL;
static CUresult (*p_cuGetErrorString)(CUresult, const char**) = NULL;
static CUresult (*p_cuDeviceGetCount)(int*) = NULL;
static CUresult (*p_cuDeviceGet)(CUdevice*, int) = NULL;
static CUresult (*p_cuDeviceGetAttribute)(int*, int, CUdevice) = NULL;
static CUresult (*p_cuDeviceTotalMem_v2)(size_t*, CUdevice) = NULL;
static CUresult (*p_cuMemGetInfo_v2)(size_t*, size_t*) = NULL;
static CUresult (*p_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = NULL;
static CUresult (*p_cuCtxSetCurrent)(CUcontext) = NULL;
static CUresult (*p_cuMemAlloc_v2)(CUdeviceptr*, size_t) = NULL;
static CUresult (*p_cuMemFree_v2)(CUdeviceptr) = NULL;
static CUresult (*p_cuMemHostAlloc)(void**, size_t, unsigned int) = NULL;
static CUresult (*p_cuMemFreeHost)(void*) = NULL;
static CUresult (*p_cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = NULL;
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

static size_t (*p_cublasLtGetVersion)(void) = NULL;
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

static int (*p_nvtxRangePushA)(const char*) = NULL;
static int (*p_nvtxRangePop)(void) = NULL;
static int g_nvtx_tried = 0;

static void marrow_nvtx_init(void) {
    if (g_nvtx_tried) return;
    g_nvtx_tried = 1;
    void* mod = NULL;
#ifdef _WIN32
    mod = shim_dlopen("nvToolsExt64_1.dll");
    if (!mod) {
        const char* cp = getenv("CUDA_PATH");
        if (cp && cp[0]) {
            char buf[512];
            int n = snprintf(buf, sizeof(buf), "%s\\bin\\nvToolsExt64_1.dll", cp);
            if (n > 0 && (size_t)n < sizeof(buf)) mod = shim_dlopen(buf);
        }
    }
#else
    mod = shim_dlopen("libnvToolsExt.so");
    if (!mod) mod = shim_dlopen("libnvToolsExt.so.1");
#endif
    if (!mod) return;
    p_nvtxRangePushA = (int (*)(const char*))shim_dlsym(mod, "nvtxRangePushA");
    p_nvtxRangePop = (int (*)(void))shim_dlsym(mod, "nvtxRangePop");
    if (!p_nvtxRangePushA || !p_nvtxRangePop) {
        p_nvtxRangePushA = NULL;
        p_nvtxRangePop = NULL;
    }
}

static void marrow_nvtx_push(const char* name) {
    if (p_nvtxRangePushA && name) (void)p_nvtxRangePushA(name);
}

static void marrow_nvtx_pop(void) {
    if (p_nvtxRangePop) (void)p_nvtxRangePop();
}

static void log_cu_err(const char* op, CUresult cr) {
    if (cr == 0) return;
    const char* err_str = NULL;
    if (p_cuGetErrorString && p_cuGetErrorString(cr, &err_str) == 0 && err_str) {
        fprintf(stderr, "marrow_cuda: %s failed (CUresult=%d: %s)\n", op, cr, err_str);
    } else {
        fprintf(stderr, "marrow_cuda: %s failed (CUresult=%d)\n", op, cr);
    }
}

typedef struct {
    uint64_t* events;
    size_t event_count;
    size_t event_cap;
} MarrowEvents;
static MarrowEvents g_events_devices[MARROW_CUDA_MAX_DEVICES];
#define g_events (g_events_devices[g_active_dev_idx])

static void track_live_event(uint64_t ev) {
    if (!ev) return;
    for (size_t i = 0; i < g_events.event_count; ++i) {
        if (g_events.events[i] == ev) return;
    }
    if (g_events.event_count == g_events.event_cap) {
        size_t ncap = g_events.event_cap ? g_events.event_cap * 2u : 64u;
        uint64_t* np = (uint64_t*)realloc(g_events.events, ncap * sizeof(uint64_t));
        if (!np) return;
        g_events.events = np;
        g_events.event_cap = ncap;
    }
    g_events.events[g_events.event_count++] = ev;
}

static int32_t untrack_live_event(uint64_t ev) {
    for (size_t i = 0; i < g_events.event_count; ++i) {
        if (g_events.events[i] == ev) {
            g_events.events[i] = g_events.events[--g_events.event_count];
            return 1;
        }
    }
    return 0;
}

static int32_t is_live_event(uint64_t ev) {
    for (size_t i = 0; i < g_events.event_count; ++i) {
        if (g_events.events[i] == ev) return 1;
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
    p_cuDeviceGetCount = shim_dlsym(cu_mod, "cuDeviceGetCount");
    p_cuDeviceGet = shim_dlsym(cu_mod, "cuDeviceGet");
    p_cuDeviceGetAttribute = shim_dlsym(cu_mod, "cuDeviceGetAttribute");
    p_cuDeviceTotalMem_v2 = shim_dlsym(cu_mod, "cuDeviceTotalMem_v2");
    p_cuMemGetInfo_v2 = shim_dlsym(cu_mod, "cuMemGetInfo_v2");
    p_cuDevicePrimaryCtxRetain = shim_dlsym(cu_mod, "cuDevicePrimaryCtxRetain");
    p_cuCtxSetCurrent = shim_dlsym(cu_mod, "cuCtxSetCurrent");
    p_cuMemAlloc_v2 = shim_dlsym(cu_mod, "cuMemAlloc_v2");
    p_cuMemFree_v2 = shim_dlsym(cu_mod, "cuMemFree_v2");
    p_cuMemHostAlloc = shim_dlsym(cu_mod, "cuMemHostAlloc");
    p_cuMemFreeHost = shim_dlsym(cu_mod, "cuMemFreeHost");
    p_cuMemcpyDtoDAsync_v2 = shim_dlsym(cu_mod, "cuMemcpyDtoDAsync_v2");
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

    p_cublasLtGetVersion = shim_dlsym(lt_mod, "cublasLtGetVersion");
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
    int dev_cnt = 1;
    if (p_cuDeviceGetCount && p_cuDeviceGetCount(&dev_cnt) == 0 && dev_cnt > 0) {
        g_dev_count = (dev_cnt > MARROW_CUDA_MAX_DEVICES) ? MARROW_CUDA_MAX_DEVICES : dev_cnt;
    } else {
        g_dev_count = 1;
    }
    if (p_cuDeviceGet(&g_device, 0) != 0) return 14;
    if (p_cuDevicePrimaryCtxRetain(&g_ctx, g_device) != 0) return 15;
    if (p_cuCtxSetCurrent(g_ctx) != 0) return 16;
    g_devs[0] = g_device;
    g_dev_ctxs[0] = g_ctx;
    g_active_dev_idx = 0;
    if (p_cublasLtCreate(&g_lt) != 0) return 17;
    marrow_nvtx_init();
    g_initialized = 1;
    return 0;
}

MARROW_API int32_t marrow_cuda_device_count(void) {
    if (marrow_cuda_init() != 0) return 0;
    return (int32_t)g_dev_count;
}

MARROW_API int32_t marrow_cuda_current_device(void) {
    return (int32_t)g_active_dev_idx;
}

MARROW_API int32_t marrow_cuda_set_device(int32_t dev_idx) {
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    if (dev_idx < 0 || dev_idx >= g_dev_count) return -19;
    if (!g_dev_ctxs[dev_idx]) {
        if (p_cuDeviceGet(&g_devs[dev_idx], dev_idx) != 0) return -19;
        if (p_cuDevicePrimaryCtxRetain(&g_dev_ctxs[dev_idx], g_devs[dev_idx]) != 0) return -20;
    }
    if (p_cuCtxSetCurrent(g_dev_ctxs[dev_idx]) != 0) return -21;
    if (!g_dev_lt[dev_idx] && p_cublasLtCreate(&g_dev_lt[dev_idx]) != 0) {
        g_dev_lt[dev_idx] = NULL;
        if (p_cuCtxSetCurrent(g_ctx) != 0) return -21;
        return 17;
    }
    g_active_dev_idx = dev_idx;
    g_device = g_devs[dev_idx];
    g_ctx = g_dev_ctxs[dev_idx];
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

MARROW_API int32_t marrow_cuda_event_sync(uint64_t ev) {
    if (!ev || !is_live_event(ev)) return 0;
    return (int32_t)p_cuEventSynchronize((CUevent)(uintptr_t)ev);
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
    return p_cuStreamBeginCapture_v2((CUstream)(uintptr_t)stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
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

static int32_t tr_ensure_stream(void);
static int32_t marrow_cuda_train_graph_begin_impl(void);
static int32_t marrow_cuda_train_graph_end_impl(uint64_t* out_exec);
static int32_t marrow_cuda_train_graph_launch_impl(uint64_t exec);
static int32_t marrow_cuda_train_graph_destroy_impl(uint64_t exec);

MARROW_API int32_t marrow_cuda_train_graph_begin(void) {
    return marrow_cuda_train_graph_begin_impl();
}

MARROW_API int32_t marrow_cuda_train_graph_end(uint64_t* out_exec) {
    return marrow_cuda_train_graph_end_impl(out_exec);
}

MARROW_API int32_t marrow_cuda_train_graph_launch(uint64_t exec) {
    return marrow_cuda_train_graph_launch_impl(exec);
}

MARROW_API int32_t marrow_cuda_train_graph_destroy(uint64_t exec) {
    return marrow_cuda_train_graph_destroy_impl(exec);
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

typedef struct {
    CUdeviceptr da;
    CUdeviceptr db;
    CUdeviceptr dc;
    CUdeviceptr ws;
    size_t cap_a;
    size_t cap_b;
    size_t cap_c;
    size_t cap_ws;
} MarrowGemmBuffers;
static MarrowGemmBuffers g_gemm_devices[MARROW_CUDA_MAX_DEVICES];
#define g_gemm (g_gemm_devices[g_active_dev_idx])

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
    size_t ws_bytes = 32u * 1024u * 1024u;
    if (ensure_dev_buf(&g_gemm.da, &g_gemm.cap_a, a_bytes) != 0) return 20;
    if (ensure_dev_buf(&g_gemm.db, &g_gemm.cap_b, b_bytes) != 0) return 21;
    if (ensure_dev_buf(&g_gemm.dc, &g_gemm.cap_c, c_bytes) != 0) return 22;
    if (ensure_dev_buf(&g_gemm.ws, &g_gemm.cap_ws, ws_bytes) != 0) return 23;
    rc = p_cuMemcpyHtoD_v2(g_gemm.da, a, a_bytes);
    if (rc != 0) return rc;
    rc = p_cuMemcpyHtoD_v2(g_gemm.db, b, b_bytes);
    if (rc != 0) return rc;
    if (beta != 0.0f) {
        rc = p_cuMemcpyHtoD_v2(g_gemm.dc, c, c_bytes);
        if (rc != 0) return rc;
    }
    rc = run_cublaslt_gemm_dev(CUDA_R_32F, trans_a, trans_b, m, n, k, alpha, g_gemm.da, lda, g_gemm.db, ldb, beta, g_gemm.dc, ldc, NULL, (void*)(uintptr_t)g_gemm.ws, g_gemm.cap_ws);
    if (rc == 0) rc = p_cuMemcpyDtoH_v2(c, g_gemm.dc, c_bytes);
    return rc;
}

MARROW_API int32_t marrow_cuda_gemm_lowp(
    int32_t dtype_code, int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    const float* a_f32, const float* b_f32, float* c_f32
) {
    if (m <= 0 || n <= 0 || k <= 0 || !a_f32 || !b_f32 || !c_f32) return -1;
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    int32_t cuda_dt = (dtype_code == 0) ? CUDA_R_16F : CUDA_R_16BF;
    const uint64_t max_e = (uint64_t)SIZE_MAX / 2u;
    if ((uint64_t)m > max_e / (uint64_t)k || (uint64_t)k > max_e / (uint64_t)n || (uint64_t)m > max_e / (uint64_t)n) return -1;
    size_t a_elems = (size_t)((uint64_t)m * (uint64_t)k);
    size_t b_elems = (size_t)((uint64_t)k * (uint64_t)n);
    size_t c_elems = (size_t)((uint64_t)m * (uint64_t)n);
    uint16_t* a_h = (uint16_t*)malloc(a_elems * 2u);
    uint16_t* b_h = (uint16_t*)malloc(b_elems * 2u);
    uint16_t* c_h = (uint16_t*)calloc(c_elems, 2u);
    CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
    if (!a_h || !b_h || !c_h) { rc = -2; goto cleanup; }
    for (size_t i = 0; i < a_elems; i++) a_h[i] = (dtype_code == 0) ? f32_to_f16(a_f32[i]) : f32_to_bf16(a_f32[i]);
    for (size_t i = 0; i < b_elems; i++) b_h[i] = (dtype_code == 0) ? f32_to_f16(b_f32[i]) : f32_to_bf16(b_f32[i]);
    if (p_cuMemAlloc_v2(&d_a, a_elems * 2u) != 0 ||
        p_cuMemAlloc_v2(&d_b, b_elems * 2u) != 0 ||
        p_cuMemAlloc_v2(&d_c, c_elems * 2u) != 0) { rc = -3; goto cleanup; }
    if (p_cuMemcpyHtoD_v2(d_a, a_h, a_elems * 2u) != 0 ||
        p_cuMemcpyHtoD_v2(d_b, b_h, b_elems * 2u) != 0 ||
        p_cuMemcpyHtoD_v2(d_c, c_h, c_elems * 2u) != 0) { rc = -4; goto cleanup; }
    int64_t lda = trans_a ? m : k;
    int64_t ldb = trans_b ? k : n;
    rc = run_cublaslt_gemm_dev(cuda_dt, trans_a, trans_b, m, n, k, 1.0f, d_a, lda, d_b, ldb, 0.0f, d_c, n, NULL, NULL, 0);
    if (rc == 0) {
        if (p_cuMemcpyDtoH_v2(c_h, d_c, c_elems * 2u) != 0) { rc = -5; goto cleanup; }
        for (size_t i = 0; i < c_elems; i++) c_f32[i] = (dtype_code == 0) ? f16_to_f32(c_h[i]) : bf16_to_f32(c_h[i]);
    }
cleanup:
    if (d_c) p_cuMemFree_v2(d_c);
    if (d_b) p_cuMemFree_v2(d_b);
    if (d_a) p_cuMemFree_v2(d_a);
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
#define MG_OP_ROTARY             44

// GEMM-only discriminator in i[2]. Packed projections own p1.
enum { MG_PACK_QKV = 1, MG_PACK_GATE, MG_PACK_ROTARY, MG_PACK_FLOAT };
enum { MG_HEAD_MAJOR, MG_TOKEN_STRIDED, MG_ROTARY_HEADS };

typedef struct {
    int32_t kind;
    int32_t trans_a;
    int32_t trans_b;
    int32_t use_f16_bias;
    int32_t fused_bias;
    int32_t epilogue_act; /* 0=none, 1=RELU_BIAS, 2=GELU_BIAS */
    int32_t out_is_f32;
    int32_t compute_type;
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
    int32_t mod_cached;
    CUstream stream;
    CUevent ev_start;
    CUevent ev_stop;
    CUgraphExec graph_exec;
    int32_t graph_ready;
    int32_t used_graph;
    int32_t dtype_mode; /* 0=F32, 1=TF32, 2=FP16, 3=BF16 */
    CUdeviceptr d_arena;
    size_t arena_bytes;
    CUdeviceptr d_scratch;
    size_t scratch_bytes;
    CUdeviceptr d_ws;
    size_t ws_bytes;
    CUdeviceptr d_tmp_input;
    size_t tmp_input_bytes;
    CUdeviceptr d_tmp_result;
    size_t tmp_result_bytes;
    CUdeviceptr* extra_ptrs;
    size_t* extra_sizes;
    size_t extra_count;
    size_t extra_cap;
    size_t live_extra_bytes;
    MgOp* ops;
    size_t op_count;
    size_t op_cap;
    CUfunction fn_f32_to_f16;
    CUfunction fn_f16_to_f32;
    CUfunction fn_f32_to_bf16;
    CUfunction fn_bf16_to_f32;
    CUfunction fn_copy;
    CUfunction fn_embedding;
    CUfunction fn_embedding_f16;
    CUfunction fn_embedding_bf16;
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
    CUfunction fn_rotary;
    CUfunction fn_add_norm_cast;
    CUfunction fn_add_norm_cast_bf16;
    CUfunction fn_add_norm_cast_mp;
    CUfunction fn_silu_mul_cast;
    CUfunction fn_silu_mul_cast_bf16;
    CUfunction fn_gelu_erf_cast;
    CUfunction fn_gelu_erf_cast_bf16;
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
    CUfunction fn_short_sdpa;
    CUfunction fn_flash_attn2_f32_io;
    CUfunction fn_flash_attn2_packed_f16;
    CUfunction fn_flash_attn2_packed_bf16;
    CUfunction fn_float_value, fn_float_heads, fn_packed_sdpa, fn_packed_gate, fn_packed_gate_bf16, fn_rotate_packed, fn_rotate_packed_bf16, fn_packed_gqa;
    size_t packed_bytes, weight_half_bytes, max_packed_bytes;
    int tune_pending, tuned_shapes;
    int report_paths;
    CUfunction fn_im2col;
    CUfunction fn_im2col_half, fn_im2col_bf16, fn_im2col_float;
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
    CUfunction fn_conv_relu;
    CUfunction fn_sdpa_flash;
} MarrowCudaGraph;

static inline int mg_is_low_mode(const MarrowCudaGraph* g) {
    return g->dtype_mode == 2 || g->dtype_mode == 3;
}
static inline int32_t mg_low_dt(const MarrowCudaGraph* g) {
    return (g->dtype_mode == 3) ? CUDA_R_16BF : CUDA_R_16F;
}
static inline CUfunction mg_fn_to_low(const MarrowCudaGraph* g) {
    return (g->dtype_mode == 3) ? g->fn_f32_to_bf16 : g->fn_f32_to_f16;
}
static inline CUfunction mg_fn_from_low(const MarrowCudaGraph* g) {
    return (g->dtype_mode == 3) ? g->fn_bf16_to_f32 : g->fn_f16_to_f32;
}

static size_t mg_max_packed_bytes(MarrowCudaGraph* g) {
    if (g->max_packed_bytes == 0u) {
        size_t free_b = 0u, total_b = 0u;
        size_t limit = (1024u << 20);
        if (p_cuMemGetInfo_v2 && p_cuMemGetInfo_v2(&free_b, &total_b) == 0 && free_b > 0u) {
            size_t half_free = free_b / 2u;
            size_t two_gib = (size_t)2u * 1024u * 1024u * 1024u;
            limit = half_free < two_gib ? half_free : two_gib;
            if (limit < (256u << 20)) limit = (256u << 20);
        }
        g->max_packed_bytes = limit;
    }
    return g->max_packed_bytes;
}

static int mg_track_ptr_sz(MarrowCudaGraph* g, CUdeviceptr ptr, size_t bytes) {
    if (!ptr) return -1;
    if (g->extra_count == g->extra_cap) {
        size_t ncap = g->extra_cap ? g->extra_cap * 2 : 64;
        CUdeviceptr* np = (CUdeviceptr*)realloc(g->extra_ptrs, ncap * sizeof(CUdeviceptr));
        size_t* ns = (size_t*)realloc(g->extra_sizes, ncap * sizeof(size_t));
        if (!np || !ns) {
            if (np) g->extra_ptrs = np;
            if (ns) g->extra_sizes = ns;
            return -1;
        }
        g->extra_ptrs = np;
        g->extra_sizes = ns;
        g->extra_cap = ncap;
    }
    g->extra_ptrs[g->extra_count] = ptr;
    g->extra_sizes[g->extra_count] = bytes;
    g->extra_count += 1u;
    g->live_extra_bytes += bytes;
    return 0;
}

static int mg_track_ptr(MarrowCudaGraph* g, CUdeviceptr ptr) {
    return mg_track_ptr_sz(g, ptr, 0u);
}

MARROW_API int32_t marrow_cg_free_ptr(uint64_t handle, uint64_t dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g || !dptr) return 0;
    for (size_t i = 0; i < g->extra_count; ++i) {
        if (g->extra_ptrs[i] == (CUdeviceptr)dptr) {
            p_cuMemFree_v2((CUdeviceptr)dptr);
            g->live_extra_bytes -= g->extra_sizes[i];
            g->extra_count -= 1u;
            g->extra_ptrs[i] = g->extra_ptrs[g->extra_count];
            g->extra_sizes[i] = g->extra_sizes[g->extra_count];
            return 0;
        }
    }
    return -1;
}

MARROW_API uint64_t marrow_cg_vram_bytes(uint64_t handle) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g) return 0u;
    return (uint64_t)(g->live_extra_bytes + g->packed_bytes);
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

static int mg_ensure_tmp(CUdeviceptr* ptr, size_t* cap, size_t need) {
    if (need <= *cap && *ptr != 0) return 0;
    size_t alloc_sz = need < 65536u ? 65536u : need;
    CUdeviceptr next = 0;
    if (p_cuMemAlloc_v2(&next, alloc_sz)) return -1;
    if (*ptr != 0) p_cuMemFree_v2(*ptr);
    *ptr = next;
    *cap = alloc_sz;
    return 0;
}

typedef struct {
    char path[1024];
    CUmodule mod;
} MarrowModCacheEntry;

#define MARROW_MOD_CACHE_MAX 16
typedef struct {
    MarrowModCacheEntry cache[MARROW_MOD_CACHE_MAX];
    int32_t cache_len;
} MarrowModules;
static MarrowModules g_modules_devices[MARROW_CUDA_MAX_DEVICES];
#define g_modules (g_modules_devices[g_active_dev_idx])

static int32_t marrow_load_module_cached(const char* path_buf, CUmodule* out_mod, int32_t* out_cached) {
    if (!path_buf || !out_mod) return 40;
    size_t plen = strlen(path_buf);
    if (plen > 0 && plen < 1024) {
        for (int32_t i = 0; i < g_modules.cache_len; ++i) {
            if (strcmp(g_modules.cache[i].path, path_buf) == 0) {
                *out_mod = g_modules.cache[i].mod;
                if (out_cached) *out_cached = 1;
                return 0;
            }
        }
    }
    FILE* fp = fopen(path_buf, "rb");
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
    CUmodule loaded = NULL;
    CUresult rc = p_cuModuleLoadData(&loaded, buf);
    free(buf);
    if (rc != 0) { log_cu_err("cuModuleLoadData", rc); return 44; }
    if (plen > 0 && plen < 1024 && g_modules.cache_len < MARROW_MOD_CACHE_MAX) {
        memcpy(g_modules.cache[g_modules.cache_len].path, path_buf, plen + 1u);
        g_modules.cache[g_modules.cache_len].mod = loaded;
        g_modules.cache_len += 1;
        if (out_cached) *out_cached = 1;
    } else if (out_cached) {
        *out_cached = 0;
    }
    *out_mod = loaded;
    return 0;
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

    MarrowCudaGraph* g = (MarrowCudaGraph*)calloc(1, sizeof(MarrowCudaGraph));
    if (!g) { free(path_buf); return 43; }
    g->dtype_mode = dtype_mode;
    const char *tune = getenv("MARROW_CUDA_TUNE");
    g->tune_pending = !tune || strcmp(tune, "0") != 0;
    g->report_paths = getenv("MARROW_CUDA_REPORT_PATH") != NULL;
    rc = marrow_load_module_cached(path_buf, &g->mod, &g->mod_cached);
    free(path_buf);
    if (rc != 0) { free(g); return rc; }
    rc = p_cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING);
    if (rc != 0) {
        log_cu_err("cuStreamCreate", rc);
        if (!g->mod_cached) p_cuModuleUnload(g->mod);
        free(g);
        return 45;
    }
    p_cuEventCreate(&g->ev_start, CU_EVENT_DEFAULT);
    p_cuEventCreate(&g->ev_stop, CU_EVENT_DEFAULT);

    g->arena_bytes = arena_bytes > 256u ? (size_t)arena_bytes : 256u;
    g->scratch_bytes = scratch_bytes > 256u ? (size_t)scratch_bytes : 256u;
    g->ws_bytes = 32u * 1024u * 1024u;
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
    if (p_cuModuleGetFunction(&g->fn_f32_to_bf16, g->mod, "k_f32_to_bf16") != 0) g->fn_f32_to_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_bf16_to_f32, g->mod, "k_bf16_to_f32") != 0) g->fn_bf16_to_f32 = NULL;
    ok |= mg_load_fn(g->mod, "k_copy_f32", &g->fn_copy);
    ok |= mg_load_fn(g->mod, "k_embedding_f32", &g->fn_embedding);
    if (p_cuModuleGetFunction(&g->fn_embedding_f16, g->mod, "k_embedding_f16") != 0) g->fn_embedding_f16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_embedding_bf16, g->mod, "k_embedding_bf16") != 0) g->fn_embedding_bf16 = NULL;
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
    if (p_cuModuleGetFunction(&g->fn_silu_mul_cast, g->mod, "k_silu_mul_cast") != 0)
        g->fn_silu_mul_cast = NULL;
    if (p_cuModuleGetFunction(&g->fn_silu_mul_cast_bf16, g->mod, "k_silu_mul_cast_bf16") != 0)
        g->fn_silu_mul_cast_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_gelu_erf_cast, g->mod, "k_gelu_erf_cast") != 0)
        g->fn_gelu_erf_cast = NULL;
    if (p_cuModuleGetFunction(&g->fn_gelu_erf_cast_bf16, g->mod, "k_gelu_erf_cast_bf16") != 0)
        g->fn_gelu_erf_cast_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_add_norm_cast, g->mod, "k_add_norm_cast") != 0)
        g->fn_add_norm_cast = NULL;
    if (p_cuModuleGetFunction(&g->fn_add_norm_cast_bf16, g->mod, "k_add_norm_cast_bf16") != 0)
        g->fn_add_norm_cast_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_add_norm_cast_mp, g->mod, "k_add_norm_cast_mp") != 0)
        g->fn_add_norm_cast_mp = NULL;
    if (p_cuModuleGetFunction(&g->fn_rotary, g->mod, "k_rotary_f32") != 0)
        g->fn_rotary = NULL;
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
    if (p_cuModuleGetFunction(&g->fn_packed_sdpa, g->mod, "k_packed_sdpa") != 0)
        g->fn_packed_sdpa = NULL;
    if (p_cuModuleGetFunction(&g->fn_rotate_packed, g->mod, "k_rotate_packed")) g->fn_rotate_packed = NULL;
    if (p_cuModuleGetFunction(&g->fn_rotate_packed_bf16, g->mod, "k_rotate_packed_bf16")) g->fn_rotate_packed_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_packed_gqa, g->mod, "k_packed_gqa")) g->fn_packed_gqa = NULL;
    if (p_cuModuleGetFunction(&g->fn_float_value, g->mod, "k_float_value")) g->fn_float_value = NULL;
    if (p_cuModuleGetFunction(&g->fn_float_heads, g->mod, "k_float_heads")) g->fn_float_heads = NULL;
    if (p_cuModuleGetFunction(&g->fn_packed_gate, g->mod, "k_packed_gate")) g->fn_packed_gate = NULL;
    if (p_cuModuleGetFunction(&g->fn_packed_gate_bf16, g->mod, "k_packed_gate_bf16")) g->fn_packed_gate_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_short_sdpa, g->mod, "k_short_sdpa") != 0)
        g->fn_short_sdpa = NULL;
    if (p_cuModuleGetFunction(&g->fn_flash_attn2_f32_io, g->mod, "k_flash_attn2_f32_io") != 0)
        g->fn_flash_attn2_f32_io = NULL;
    if (p_cuModuleGetFunction(&g->fn_flash_attn2_packed_f16, g->mod, "k_flash_attn2_packed_f16") != 0)
        g->fn_flash_attn2_packed_f16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_flash_attn2_packed_bf16, g->mod, "k_flash_attn2_packed_bf16") != 0)
        g->fn_flash_attn2_packed_bf16 = NULL;
    ok |= mg_load_fn(g->mod, "k_im2col_f32", &g->fn_im2col);
    if (p_cuModuleGetFunction(&g->fn_im2col_half, g->mod, "k_im2col_half"))
        g->fn_im2col_half = NULL;
    if (p_cuModuleGetFunction(&g->fn_im2col_bf16, g->mod, "k_im2col_bf16"))
        g->fn_im2col_bf16 = NULL;
    if (p_cuModuleGetFunction(&g->fn_im2col_float, g->mod, "k_im2col_float"))
        g->fn_im2col_float = NULL;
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
    if (p_cuModuleGetFunction(&g->fn_conv_relu, g->mod, "k_conv_relu"))
        g->fn_conv_relu = NULL;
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
        if (g->ops[i].kind == MG_OP_GEMM && g->ops[i].i[2] && g->ops[i].i[2] != MG_PACK_FLOAT) p_cuMemFree_v2(g->ops[i].p1);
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
    free(g->extra_sizes);
    if (g->d_tmp_input) p_cuMemFree_v2(g->d_tmp_input);
    if (g->d_tmp_result) p_cuMemFree_v2(g->d_tmp_result);
    if (g->d_ws) p_cuMemFree_v2(g->d_ws);
    if (g->d_scratch) p_cuMemFree_v2(g->d_scratch);
    if (g->d_arena) p_cuMemFree_v2(g->d_arena);
    if (g->ev_start) p_cuEventDestroy_v2(g->ev_start);
    if (g->ev_stop) p_cuEventDestroy_v2(g->ev_stop);
    if (g->stream) p_cuStreamDestroy_v2(g->stream);
    if (g->mod && !g->mod_cached) p_cuModuleUnload(g->mod);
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

// The three views share one tracked allocation, including on fallback.
MARROW_API int32_t marrow_cg_upload_three(uint64_t handle, const float *a, uint64_t na,
    const float *b, uint64_t nb, const float *c, uint64_t nc, uint64_t *out) {
    MarrowCudaGraph *g = (MarrowCudaGraph*)(uintptr_t)handle;
    const char *pack = getenv("MARROW_CUDA_PACK_QKV");
    if (!g || !a || !b || !c || !out || !na || !nb || !nc ||
        (pack && !strcmp(pack, "0")) || na > UINT32_MAX || nb > UINT32_MAX || nc > UINT32_MAX ||
        na + nb + nc > (16u << 20) || na % 32 || nb % 32) return -1;
    CUdeviceptr base = 0;
    if (p_cuMemAlloc_v2(&base, (na + nb + nc) * 4u)) return -1;
    if (p_cuMemcpyHtoD_v2(base, a, na*4u) ||
        p_cuMemcpyHtoD_v2(base + na*4u, b, nb*4u) ||
        p_cuMemcpyHtoD_v2(base + (na+nb)*4u, c, nc*4u) || mg_track_ptr_sz(g, base, (size_t)(na + nb + nc) * 4u)) {
        p_cuMemFree_v2(base);
        return -1;
    }
    *out = base;
    return 0;
}

MARROW_API int32_t marrow_cg_upload_f32(uint64_t handle, const float* src, uint64_t numel, uint64_t* out_dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    CUdeviceptr dptr = 0;
    size_t bytes = (size_t)(numel > 0 ? numel : 1) * 4u;
    if (p_cuMemAlloc_v2(&dptr, bytes) != 0) return -1;
    if ((numel && (!src || p_cuMemcpyHtoD_v2(dptr, src, bytes))) || mg_track_ptr_sz(g, dptr, bytes)) {
        p_cuMemFree_v2(dptr);
        return -2;
    }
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
    int rc = numel ? p_cuMemcpyHtoD_v2(dptr, tmp, numel * 2u) : 0;
    free(tmp);
    if (rc || mg_track_ptr_sz(g, dptr, n * 2u)) {
        p_cuMemFree_v2(dptr);
        return -3;
    }
    g->weight_half_bytes += n * 2u;
    *out_dptr = (uint64_t)dptr;
    return 0;
}

MARROW_API int32_t marrow_cg_upload_bf16_from_f32(uint64_t handle, const float* src, uint64_t numel, uint64_t* out_dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    size_t n = (size_t)(numel > 0 ? numel : 1);
    uint16_t* tmp = (uint16_t*)malloc(n * 2u);
    if (!tmp) return -1;
    for (size_t i = 0; i < (size_t)numel; ++i) tmp[i] = f32_to_bf16(src[i]);
    CUdeviceptr dptr = 0;
    if (p_cuMemAlloc_v2(&dptr, n * 2u) != 0) { free(tmp); return -2; }
    int rc = numel ? p_cuMemcpyHtoD_v2(dptr, tmp, numel * 2u) : 0;
    free(tmp);
    if (rc || mg_track_ptr_sz(g, dptr, n * 2u)) {
        p_cuMemFree_v2(dptr);
        return -3;
    }
    g->weight_half_bytes += n * 2u;
    *out_dptr = (uint64_t)dptr;
    return 0;
}

MARROW_API int32_t marrow_cg_upload_bytes(uint64_t handle, const uint8_t* src, uint64_t bytes, uint64_t* out_dptr) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    CUdeviceptr dptr = 0;
    size_t alloc_sz = bytes > 0 ? (size_t)bytes : 16u;
    if (p_cuMemAlloc_v2(&dptr, alloc_sz) != 0) return -1;
    if ((bytes && (!src || p_cuMemcpyHtoD_v2(dptr, src, (size_t)bytes))) || mg_track_ptr_sz(g, dptr, alloc_sz)) {
        p_cuMemFree_v2(dptr);
        return -2;
    }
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
    if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_left, sizeof(op_left))) goto fail;
    if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_right, sizeof(op_right))) goto fail;
    int32_t epi_used = CUBLASLT_EPILOGUE_DEFAULT;
    if (use_bias) {
        int32_t bdt = (out_dt == CUDA_R_32F) ? CUDA_R_32F : dt;
        void* bp = (out_dt == CUDA_R_32F) ? (void*)(uintptr_t)op->p4 : (void*)(uintptr_t)op->p3;
        if (bp != NULL) {
            epi_used = (op->epilogue_act == 2) ? CUBLASLT_EPILOGUE_GELU_BIAS
                     : (op->epilogue_act == 1) ? CUBLASLT_EPILOGUE_RELU_BIAS
                     : CUBLASLT_EPILOGUE_BIAS;
            if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_used, sizeof(epi_used))) {
                epi_used = CUBLASLT_EPILOGUE_BIAS;
                op->epilogue_act = 0;
                if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_used, sizeof(epi_used))) goto fail;
            }
            if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp))) goto fail;
            if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt))) goto fail;
        } else {
            use_bias = 0;
        }
    }
    if (!use_bias && op->epilogue_act != 0) {
        epi_used = (op->epilogue_act == 2) ? CUBLASLT_EPILOGUE_GELU : CUBLASLT_EPILOGUE_RELU;
        if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_used, sizeof(epi_used))) {
            epi_used = CUBLASLT_EPILOGUE_DEFAULT;
            op->epilogue_act = 0;
            if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_used, sizeof(epi_used))) goto fail;
        }
    }
    if (p_cublasLtMatrixLayoutCreate(&lb, dt, b_rows, b_cols, ldb)) goto fail;
    if (p_cublasLtMatrixLayoutCreate(&la, dt, a_rows, a_cols, lda)) goto fail;
    if (p_cublasLtMatrixLayoutCreate(&lc, out_dt, (uint64_t)n, (uint64_t)m, ldc)) goto fail;
    if (p_cublasLtMatmulPreferenceCreate(&pref)) goto fail;
    size_t ws = g->ws_bytes;
    if (p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws))) goto fail;
    cublasLtMatmulHeuristicResult_t hres;
    int returned = 0;
    cublasStatus_t st = p_cublasLtMatmulAlgoGetHeuristic(g_lt, desc, lb, la, lc, lc, pref, 1, &hres, &returned);
    int32_t base_epi = use_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    if ((st || returned <= 0 || hres.state) && epi_used != base_epi) {
        epi_used = base_epi;
        op->epilogue_act = 0;
        if (p_cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_used, sizeof(epi_used))) goto fail;
        returned = 0;
        st = p_cublasLtMatmulAlgoGetHeuristic(g_lt, desc, lb, la, lc, lc, pref, 1, &hres, &returned);
    }
    if (st || returned <= 0 || hres.state) goto fail;
    p_cublasLtMatmulPreferenceDestroy(pref);
    op->lt_desc = desc;
    op->lay_b = lb;
    op->lay_a = la;
    op->lay_c = lc;
    op->algo = hres.algo;
    op->ws_size = ws;
    op->fused_bias = use_bias;
    op->out_is_f32 = (out_dt == CUDA_R_32F) ? 1 : 0;
    op->compute_type = compute_type;
    op->has_lt = 1;
    return 0;
fail:
    if (pref) p_cublasLtMatmulPreferenceDestroy(pref);
    if (lc) p_cublasLtMatrixLayoutDestroy(lc);
    if (la) p_cublasLtMatrixLayoutDestroy(la);
    if (lb) p_cublasLtMatrixLayoutDestroy(lb);
    p_cublasLtMatmulDescDestroy(desc);
    return -2;
}

static int32_t mg_launch_1d(CUfunction fn, CUstream st, uint64_t total, void** params);

// All host uploads use the default stream. Fence once before the graph's
// non-blocking stream starts reading constants for device-side conversion.
MARROW_API int32_t marrow_cg_finish_uploads(void) {
    return (int32_t)p_cuStreamSynchronize(NULL);
}

static int32_t mg_cast_weight(MarrowCudaGraph *g, CUdeviceptr src, CUdeviceptr dst, uint64_t n) {
    CUfunction fn = mg_fn_to_low(g);
    if (!fn) return -1;
    void *args[] = { &src, &dst, &n };
    return mg_launch_1d(fn, g->stream, n, args);
}

MARROW_API uint64_t marrow_cg_half_weight(uint64_t handle, uint64_t src, uint64_t n) {
    MarrowCudaGraph *g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g || !src || !n || n > UINT32_MAX) return 0;
    CUdeviceptr dst = 0;
    if (p_cuMemAlloc_v2(&dst, n * 2u)) return 0;
    if (mg_cast_weight(g, src, dst, n) || mg_track_ptr_sz(g, dst, n * 2u)) {
        p_cuMemFree_v2(dst);
        return 0;
    }
    g->weight_half_bytes += n * 2u;
    return dst;
}

MARROW_API int32_t marrow_cg_add_packed_gate(
    uint64_t handle, uint64_t x, uint64_t dst, uint64_t gate, uint64_t up,
    uint64_t rows, uint64_t dim, uint64_t hidden
) {
    const char *pack = getenv("MARROW_CUDA_PACK_GATE");
    MarrowCudaGraph *g = (MarrowCudaGraph *)(uintptr_t)handle;
    CUfunction gate_fn = (g && g->dtype_mode == 3) ? g->fn_packed_gate_bf16 : (g ? g->fn_packed_gate : NULL);
    if ((pack && !strcmp(pack, "0")) || !g || !gate_fn || !mg_fn_to_low(g) ||
        !mg_is_low_mode(g) || !x || !dst || !gate || !up || !rows || !dim || !hidden ||
        hidden % 16 || dim % 16 || rows > UINT32_MAX / dim || rows > UINT32_MAX / 2 / hidden) return -1;
    size_t max_pb = mg_max_packed_bytes(g);
    size_t bytes = hidden * dim * 4u;
    if (bytes > max_pb || g->packed_bytes > max_pb - bytes) return -1;
    if (mg_ensure_tmp(&g->d_tmp_input, &g->tmp_input_bytes, rows * (dim > hidden ? dim : hidden) * 2u) ||
        mg_ensure_tmp(&g->d_tmp_result, &g->tmp_result_bytes, rows * hidden * 4u)) return -1;
    CUdeviceptr weights = 0;
    if (p_cuMemAlloc_v2(&weights, bytes)) return -1;
    if (mg_cast_weight(g, gate, weights, hidden * dim) ||
        mg_cast_weight(g, up, weights + bytes/2, hidden * dim)) {
        p_cuMemFree_v2(weights);
        return -1;
    }
    MgOp *op = mg_push_op(g, MG_OP_GEMM);
    if (!op) {
        p_cuMemFree_v2(weights);
        return -1;
    }
    op->p0 = x;
    op->p1 = weights;
    op->p2 = dst;
    op->trans_b = 1;
    op->u[0] = rows;
    op->u[1] = 2 * hidden;
    op->u[2] = dim;
    op->i[0] = 1;
    op->i[2] = MG_PACK_GATE;
    int32_t ldt = mg_low_dt(g);
    if (mg_build_lt_gemm(g, op, ldt, ldt, CUBLAS_COMPUTE_32F, 0)) {
        --g->op_count;
        p_cuMemFree_v2(weights);
        return -1;
    }
    g->packed_bytes += bytes;
    g->weight_half_bytes += bytes;
    if (g->report_paths) fprintf(stderr, "marrow_cuda_packed_bytes=%zu\n", g->packed_bytes);
    return 0;
}

static int32_t mg_add_sdpa(
    uint64_t handle,
    uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_mask, uint64_t d_out, uint64_t d_scores,
    uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, int32_t has_mask, int32_t mask_is_bool,
    int32_t ms0, int32_t ms1, int32_t ms2, int32_t ms3,
    float scale, int packed
);

// For encoders, read token-major Q/K/V with strided GEMMs. For grouped
// decoders, fold the head permutation into RoPE and reuse the QKV
// projection buffer for the attention output. Both paths keep F32 data.
static int32_t mg_float_attention(MarrowCudaGraph *g, uint64_t x, uint64_t dst,
    const CUdeviceptr *src, uint64_t seq, uint64_t heads, uint64_t width, int32_t causal, float scale,
    uint64_t kv, CUdeviceptr cosine, CUdeviceptr sine) {
    uint64_t dim = heads * width;
    int rotary = cosine != 0;
    size_t columns = dim + 2 * kv * width;
    size_t bytes = columns * (dim + !rotary) * 4u;
    size_t tmp = seq * columns * 4u;
    if (!p_cublasLtMatrixLayoutSetAttribute ||
        bytes > mg_max_packed_bytes(g) || g->packed_bytes > mg_max_packed_bytes(g) - bytes ||
        seq * seq * heads * 4u > g->scratch_bytes ||
        mg_ensure_tmp(&g->d_tmp_result, &g->tmp_result_bytes, tmp)) return -1;
    if (rotary && (!g->fn_float_heads || mg_ensure_tmp(&g->d_tmp_input, &g->tmp_input_bytes, tmp))) return -1;
    CUdeviceptr weights = src[0], bias = rotary ? 0 : src[3];
    size_t start = g->op_count;
    size_t step = dim * 4u;
    if (src[1] != weights + step*dim || src[2] != src[1] + step*kv*width ||
        (!rotary && (src[4] != bias + step || src[5] != bias + 2*step))) return -1;
    // Reject unrelated allocations even if the device returned adjacent addresses.
    for (size_t i = 0; i < g->extra_count; ++i) {
        CUdeviceptr ptr = g->extra_ptrs[i];
        if (ptr == src[1] || ptr == src[2] || (!rotary && (ptr == src[4] || ptr == src[5]))) return -1;
    }
    MgOp *op = mg_push_op(g, MG_OP_GEMM);
    if (!op) goto fail;
    op->trans_b = 1;
    op->p0 = x;
    op->p1 = weights;
    op->p4 = bias;
    op->u[0] = seq;
    op->u[1] = columns;
    op->u[2] = dim;
    op->i[2] = MG_PACK_FLOAT;
    int ct = g->dtype_mode == 1 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    if (mg_build_lt_gemm(g, op, CUDA_R_32F, CUDA_R_32F, ct, !rotary)) goto fail;
    if (mg_add_sdpa((uint64_t)(uintptr_t)g, cosine, sine, 0, 0, dst, g->d_scratch,
        1, heads, kv, seq, seq, width, causal, 0, 0, 0, 0, 0, 0, scale, rotary ? MG_ROTARY_HEADS : MG_TOKEN_STRIDED)) {
        op = &g->ops[start];
        p_cublasLtMatrixLayoutDestroy(op->lay_c);
        p_cublasLtMatrixLayoutDestroy(op->lay_a);
        p_cublasLtMatrixLayoutDestroy(op->lay_b);
        p_cublasLtMatmulDescDestroy(op->lt_desc);
        goto fail;
    }
    g->packed_bytes += bytes;
    if (g->report_paths) fprintf(stderr, "marrow_cuda_shared_weight_bytes=%zu\n", g->packed_bytes);
    if (g->report_paths) fprintf(stderr, "marrow_cuda_packed_bytes=%zu\n", g->packed_bytes);
    return 0;
fail:
    g->op_count = start;
    return -1;
}

// Pack immutable Q/K/V weights once, then project to one interleaved FP16
// buffer. Reserve scratch before exposing the operation to graph capture.
MARROW_API int32_t marrow_cg_add_packed_attention(
    uint64_t handle, uint64_t x, uint64_t dst,
    uint64_t qw, uint64_t kw, uint64_t vw, uint64_t qb, uint64_t kb, uint64_t vb,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t width, int32_t causal, float scale,
    uint64_t kv_heads, uint64_t cosine, uint64_t sine
) {
    MarrowCudaGraph *g = (MarrowCudaGraph *)(uintptr_t)handle;
    const int rotary = cosine != 0;
    const int has_bias = (qb != 0 || kb != 0 || vb != 0);
    const char *pack = getenv("MARROW_CUDA_PACK_QKV");
    int hd_ok = (width == 32 || width == 64 || ((width == 128 || width == 256) && g && g->fn_flash_attn2_packed_f16));
    int seq_ok = (seq > 0 && ((seq <= 128 && seq % 32 == 0) || (g && g->fn_flash_attn2_packed_f16)));
    if ((pack && !strcmp(pack, "0")) || !g ||
        !batch || !heads || heads > 256 || !seq_ok || !hd_ok ||
        !x || !dst || (dst & 7u) || !qw || !kw || !vw || !kv_heads || heads % kv_heads) return -1;
    if (has_bias && (!qb || !kb || !vb)) return -1;
    if (rotary) {
        CUfunction rot_fn = (g->dtype_mode == 3) ? g->fn_rotate_packed_bf16 : g->fn_rotate_packed;
        if (!rot_fn || !sine) return -1;
    } else if (!has_bias || kv_heads != heads || sine) return -1;
    if (!mg_is_low_mode(g)) {
        if (batch != 1 || width > 64 || seq > 128 || seq % 32 != 0 || (rotary && has_bias)) return -1;
        const CUdeviceptr src[] = {qw, kw, vw, qb, kb, vb};
        return mg_float_attention(g, x, dst, src, seq, heads, width, causal, scale, kv_heads, cosine, sine);
    }
    int use_fa2 = (g->dtype_mode == 3 || width == 128 || width == 256 || seq > 128 || seq % 32 != 0);
    CUfunction attn_fn = use_fa2
        ? ((g->dtype_mode == 3) ? g->fn_flash_attn2_packed_bf16 : g->fn_flash_attn2_packed_f16)
        : (rotary ? g->fn_packed_gqa : g->fn_packed_sdpa);
    if (!attn_fn || !mg_fn_to_low(g)) return -1;
    const uint64_t dim = heads * width;
    if (batch > UINT32_MAX / 3 / seq / dim) return -1;
    const uint64_t rows = batch * seq;
    size_t columns = dim + 2 * kv_heads * width;
    size_t bytes = columns * (dim + (has_bias ? 1u : 0u)) * 2u;
    size_t max_pb = mg_max_packed_bytes(g);
    if (bytes > max_pb || g->packed_bytes > max_pb - bytes) return -1;
    if (mg_ensure_tmp(&g->d_tmp_input, &g->tmp_input_bytes, rows * dim * 2u) ||
        mg_ensure_tmp(&g->d_tmp_result, &g->tmp_result_bytes, rows * columns * 2u)) return -1;
    CUdeviceptr weights = 0;
    if (p_cuMemAlloc_v2(&weights, bytes)) return -1;
    CUdeviceptr bias = has_bias ? (weights + dim * columns * 2u) : 0u;
    size_t offset = 0;
    CUdeviceptr src[] = {qw, kw, vw, qb, kb, vb};
    for (unsigned i = 0; i < 3; ++i) {
        size_t count = i == 0 ? dim : kv_heads * width;
        if (mg_cast_weight(g, src[i], weights + offset * dim * 2u, dim * count) ||
            (has_bias && mg_cast_weight(g, src[i+3], bias + offset * 2u, count))) {
            p_cuMemFree_v2(weights);
            return -1;
        }
        offset += count;
    }
    MgOp *op = mg_push_op(g, MG_OP_GEMM);
    if (!op) {
        p_cuMemFree_v2(weights);
        return -1;
    }
    op->p0 = x;
    op->p1 = weights;
    op->p2 = dst;
    op->p3 = bias;
    op->p4 = cosine;
    op->p5 = sine;
    op->trans_b = 1;
    op->u[0] = rows;
    op->u[1] = columns;
    op->u[2] = dim;
    op->u[3] = seq;
    op->u[4] = heads;
    op->u[5] = width;
    op->u[6] = kv_heads;
    op->i[0] = 1;
    op->i[2] = rotary ? MG_PACK_ROTARY : MG_PACK_QKV;
    op->i[3] = causal;
    op->f[0] = scale;
    int32_t ldt = mg_low_dt(g);
    if (mg_build_lt_gemm(g, op, ldt, ldt, CUBLAS_COMPUTE_32F, has_bias)) {
        --g->op_count;
        p_cuMemFree_v2(weights);
        return -1;
    }
    g->packed_bytes += bytes;
    g->weight_half_bytes += bytes;
    if (g->report_paths) fprintf(stderr, "marrow_cuda_packed_bytes=%zu\n", g->packed_bytes);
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
    int is_low = mg_is_low_mode(g);
    int32_t ldt = mg_low_dt(g);
    op->p1 = (is_low && d_b16) ? (CUdeviceptr)d_b16 : (CUdeviceptr)d_b;
    op->p2 = (CUdeviceptr)d_c;
    op->p3 = (is_low && d_bias16) ? (CUdeviceptr)d_bias16 : 0u;
    op->p4 = (CUdeviceptr)d_bias;
    op->u[0] = m;
    op->u[1] = n;
    op->u[2] = k;
    op->use_f16_bias = (is_low && d_bias16) ? 1 : 0;
    op->i[0] = (is_low && d_b16) ? 1 : 0;
    if (is_low && d_b16 != 0) {
        if (mg_ensure_tmp(&g->d_tmp_input, &g->tmp_input_bytes, (size_t)(m * k) * 2u)) return -1;
        /* Fast path: mixed FP16/BF16 inputs -> F32 output (skips cast-back and uses F32 bias epilogue). */
        if (d_bias != 0) {
            if (mg_build_lt_gemm(g, op, ldt, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1) == 0) return 0;
        }
        if (mg_build_lt_gemm(g, op, ldt, CUDA_R_32F, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
        /* Fallback: low-precision output + cast back to F32. */
        if (mg_ensure_tmp(&g->d_tmp_result, &g->tmp_result_bytes, (size_t)(m * n) * 2u)) return -1;
        if (d_bias16 != 0) {
            if (mg_build_lt_gemm(g, op, ldt, ldt, CUBLAS_COMPUTE_32F, 1) == 0) return 0;
        }
        if (mg_build_lt_gemm(g, op, ldt, ldt, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
    }
    /* Fallback to TF32 (if mode>=1) or exact F32 whenever low-precision weight copy is absent. */
    op->p1 = (CUdeviceptr)d_b;
    op->p3 = (CUdeviceptr)d_bias;
    op->use_f16_bias = 0;
    op->i[0] = 0;
    int32_t fb_ct = (g->dtype_mode >= 1) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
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
    if (mg_is_low_mode(g) && d_a16 != 0) {
        int32_t ldt = mg_low_dt(g);
        if (mg_ensure_tmp(&g->d_tmp_input, &g->tmp_input_bytes, (size_t)(k * n) * 2u)) return -1;
        if (d_bias != 0) {
            if (mg_build_lt_gemm(g, op, ldt, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1) == 0) return 0;
        }
        if (mg_build_lt_gemm(g, op, ldt, CUDA_R_32F, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
        if (mg_ensure_tmp(&g->d_tmp_result, &g->tmp_result_bytes, (size_t)(m * n) * 2u)) return -1;
        if (mg_build_lt_gemm(g, op, ldt, ldt, CUBLAS_COMPUTE_32F, 0) == 0) return 0;
    }
    op->p0 = (CUdeviceptr)d_a;
    op->i[0] = 0;
    int32_t fb_ct = (g->dtype_mode >= 1) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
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
    /* Rebuild cuBLASLt descriptor with fused RELU/GELU epilogue when supported.
     * Keep exact erf GELU separate in strict F32 mode (dtype_mode == 0). */
    int32_t want_epi = 0;
    if (act_kind == 1) want_epi = 1;
    else if (act_kind == 3 || (act_kind == 2 && g->dtype_mode >= 1)) want_epi = 2;
    if (want_epi != 0 && op->has_lt && op->i[2] == 0 && (op->fused_bias || op->p4 == 0)) {
        cublasLtMatmulDesc_t old_desc = op->lt_desc;
        cublasLtMatrixLayout_t old_lb = op->lay_b;
        cublasLtMatrixLayout_t old_la = op->lay_a;
        cublasLtMatrixLayout_t old_lc = op->lay_c;
        cublasLtMatmulAlgo_t old_algo = op->algo;
        size_t old_ws = op->ws_size;
        int32_t old_fb = op->fused_bias;
        int32_t old_f32 = op->out_is_f32;
        int32_t old_ct = op->compute_type;
        int32_t dt = (op->i[0] == 1 || op->i[0] == 2) ? mg_low_dt(g) : CUDA_R_32F;
        int32_t out_dt = old_f32 ? CUDA_R_32F : mg_low_dt(g);
        op->epilogue_act = want_epi;
        int32_t brc = mg_build_lt_gemm(g, op, dt, out_dt, old_ct, old_fb);
        if (brc == 0 && op->epilogue_act == want_epi) {
            if (old_lc) p_cublasLtMatrixLayoutDestroy(old_lc);
            if (old_la) p_cublasLtMatrixLayoutDestroy(old_la);
            if (old_lb) p_cublasLtMatrixLayoutDestroy(old_lb);
            if (old_desc) p_cublasLtMatmulDescDestroy(old_desc);
        } else {
            if (brc == 0) {
                if (op->lay_c) p_cublasLtMatrixLayoutDestroy(op->lay_c);
                if (op->lay_a) p_cublasLtMatrixLayoutDestroy(op->lay_a);
                if (op->lay_b) p_cublasLtMatrixLayoutDestroy(op->lay_b);
                if (op->lt_desc) p_cublasLtMatmulDescDestroy(op->lt_desc);
            }
            op->lt_desc = old_desc;
            op->lay_b = old_lb;
            op->lay_a = old_la;
            op->lay_c = old_lc;
            op->algo = old_algo;
            op->ws_size = old_ws;
            op->fused_bias = old_fb;
            op->out_is_f32 = old_f32;
            op->compute_type = old_ct;
            op->has_lt = 1;
            op->epilogue_act = 0;
        }
    }
    return 0;
}

MARROW_API int32_t marrow_cg_add_simple(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    float f0
) {
    MarrowCudaGraph* g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (kind == MG_OP_ROTARY && (!g->fn_rotary || !u0 || u0 > UINT32_MAX ||
        !u1 || !u2 || u0 > g->scratch_bytes / 4)) return -1;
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
    return mg_add_sdpa(handle, d_q, d_k, d_v, d_mask, d_out, d_scores,
        batch, heads, kv_heads, seq_q, seq_k, head_dim, is_causal, has_mask, mask_is_bool,
        ms0, ms1, ms2, ms3, scale, MG_HEAD_MAJOR);
}

static int32_t mg_add_sdpa(
    uint64_t handle,
    uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_mask, uint64_t d_out, uint64_t d_scores,
    uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, int32_t has_mask, int32_t mask_is_bool,
    int32_t ms0, int32_t ms1, int32_t ms2, int32_t ms3,
    float scale, int packed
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
    op->u[6] = packed;

    if (has_mask == 0 && kv_heads > 0 && (heads % kv_heads == 0) && p_cublasLtMatrixLayoutSetAttribute != NULL) {
        uint64_t b_cnt = batch > 0 ? batch : 1u;
        int32_t bk = (int32_t)(b_cnt * kv_heads);
        uint64_t group = heads / kv_heads;
        uint64_t m_eff = group * seq_q;
        int64_t stride_q = (int64_t)(m_eff * head_dim);
        int64_t stride_kv = (int64_t)(seq_k * head_dim);
        int64_t stride_sc = (int64_t)(m_eff * seq_k);

        // Batch one: successive heads are adjacent inside each token.
        int64_t ld = packed == MG_TOKEN_STRIDED ? 3 * heads * head_dim : head_dim;
        int64_t output_ld = packed == MG_TOKEN_STRIDED ? heads * head_dim : head_dim;
        if (packed == MG_TOKEN_STRIDED) stride_q = stride_kv = head_dim;

        int layout_error = 0;
        cublasLtMatmulDesc_t d1 = NULL;
        cublasLtMatrixLayout_t lb = NULL, la = NULL, lc = NULL;
        cublasLtMatmulPreference_t pref = NULL;
        p_cublasLtMatmulDescCreate(&d1, ct, CUDA_R_32F);
        p_cublasLtMatmulDescSetAttribute(d1, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        p_cublasLtMatmulDescSetAttribute(d1, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        p_cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, head_dim, seq_k, ld);
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_kv, sizeof(stride_kv));
        p_cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, head_dim, m_eff, ld);
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_q, sizeof(stride_q));
        p_cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, seq_k, m_eff, seq_k);
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_sc, sizeof(stride_sc));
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
        p_cublasLtMatrixLayoutCreate(&lb2, CUDA_R_32F, head_dim, seq_k, ld);
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lb2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lb2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_kv, sizeof(stride_kv));
        p_cublasLtMatrixLayoutCreate(&la2, CUDA_R_32F, seq_k, m_eff, seq_k);
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(la2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(la2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_sc, sizeof(stride_sc));
        p_cublasLtMatrixLayoutCreate(&lc2, CUDA_R_32F, head_dim, m_eff, output_ld);
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lc2, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bk, sizeof(bk));
        layout_error |= p_cublasLtMatrixLayoutSetAttribute(lc2, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_q, sizeof(stride_q));
        p_cublasLtMatmulPreferenceCreate(&pref2);
        p_cublasLtMatmulPreferenceSetAttribute(pref2, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t hres2;
        int ret2 = 0;
        cublasStatus_t st2 = p_cublasLtMatmulAlgoGetHeuristic(g_lt, d2, lb2, la2, lc2, lc2, pref2, 1, &hres2, &ret2);
        p_cublasLtMatmulPreferenceDestroy(pref2);

        if (!layout_error && !st1 && ret1 > 0 && !hres1.state && !st2 && ret2 > 0 && !hres2.state) {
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
    if (packed) return -1;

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

static int mg_disjoint(CUdeviceptr a, uint64_t size_a, CUdeviceptr b, uint64_t size_b) {
    return a <= b ? b - a >= size_a : a - b >= size_b;
}

// Only a complete bias operation can absorb the activation. A partial
// group, a shifted alias or an older kernel module retains separate ops.
MARROW_API int32_t marrow_cg_fuse_conv_relu(uint64_t handle, uint64_t src, uint64_t residual,
                                           uint64_t dst, uint64_t count) {
    MarrowCudaGraph *g = (MarrowCudaGraph*)(uintptr_t)handle;
    if (!g || !g->op_count || !g->fn_conv_relu || !src || !dst || !count || count > UINT32_MAX - 255u)
        return -1;
    MgOp *bias = g->ops + g->op_count - 1;
    if (bias->kind != MG_OP_ADD_ROW_BIAS || bias->p0 != src || !bias->u[1] ||
        count / bias->u[1] != bias->u[0] || count % bias->u[1] ||
        (src != dst && !mg_disjoint(src, count*4, dst, count*4)) ||
        (residual && residual != dst && !mg_disjoint(residual, count*4, dst, count*4)) ||
        !mg_disjoint(bias->p1, bias->u[0]*4, dst, count*4)) return -1;
    bias->p2 = residual;
    bias->p3 = dst;
    return 0;
}

/* GEMM(A, W) -> C, copy C -> T, permute T -> C. Both C and T remain
 * observable. Write to T directly only when the permutation replaces C
 * completely and the temporary does not overlap any live GEMM input. */
static int mg_direct_projection(const MarrowCudaGraph *g, size_t idx) {
    if (idx + 2 >= g->op_count) return 0;
    const MgOp *gemm = g->ops + idx, *copy = gemm + 1, *permute = gemm + 2;
    if (gemm->i[2] || copy->kind != MG_OP_COPY || permute->kind != MG_OP_PERMUTE4D ||
        gemm->i[0] == 2 || copy->p0 != gemm->p2 || copy->p1 != permute->p0 ||
        permute->p1 != gemm->p2 || (copy->p1 & 15u)) return 0;
    uint64_t m = gemm->u[0], n = gemm->u[1], k = gemm->u[2];
    if (!m || !n || !k || n > g->arena_bytes / 4 / m ||
        m*n != copy->u[0] || m*n != permute->u[0]) return 0;
    CUdeviceptr dst = copy->p1;
    uint64_t bytes = m*n*4;
    if (dst < g->d_arena || dst - g->d_arena > g->arena_bytes - bytes) return 0;
    return mg_disjoint(dst, bytes, gemm->p2, bytes) &&
           mg_disjoint(dst, bytes, gemm->p0, m*k*4) &&
           mg_disjoint(dst, bytes, gemm->p1, n*k*(gemm->i[0] ? 2 : 4)) &&
           (!gemm->p3 || mg_disjoint(dst, bytes, gemm->p3, n*2)) &&
           (!gemm->p4 || mg_disjoint(dst, bytes, gemm->p4, n*4));
}

// Prepare the next input during an activation. Keep the original F32
// result observable, including for additional consumers after the GEMM.
static int mg_cast_for_next(const MarrowCudaGraph* g, size_t idx, CUdeviceptr output, uint64_t count) {
    if (idx + 1 >= g->op_count || count > g->tmp_input_bytes / 2) return 0;
    const MgOp* next = g->ops + idx + 1;
    return next->kind == MG_OP_GEMM && next->i[0] == 1 && next->p0 == output &&
           next->u[0] * next->u[2] == count;
}

static int mg_norm_cast(const MarrowCudaGraph *g, size_t idx) {
    if ((!g->fn_add_norm_cast && !g->fn_add_norm_cast_mp) || idx + 2 >= g->op_count) return 0;
    const MgOp *add = g->ops + idx, *norm = add + 1;
    int rms = norm->kind == MG_OP_RMSNORM;
    if (!rms && (norm->kind != MG_OP_LAYERNORM || !norm->u[3] || !norm->p2)) return 0;
    uint64_t rows = norm->u[0], cols = norm->u[1];
    if (!rows || !cols || rows > UINT32_MAX / cols ||
        !norm->p1 || !norm->u[2] || add->u[2] || add->p2 != norm->p0 ||
        add->u[0] != rows*cols || add->u[1] != rows*cols) return 0;
    CUdeviceptr dst = rms ? norm->p2 : norm->p3;
    int can_fast = (cols <= 1024 && (cols % 128 == 0) && (((add->p0 | add->p1 | add->p2 | norm->p1 | norm->p2 | dst) & 15u) == 0));
    if (!can_fast && !g->fn_add_norm_cast_mp) return 0;
    uint64_t bytes = rows * cols * 4;
    // A norm may replace exactly one residual input after reading it.
    // Partial overlaps or shared normalization parameters are unsafe.
    return ((g->fn_float_value && (g->dtype_mode == 0 || g->dtype_mode == 1)) || mg_cast_for_next(g, idx + 1, dst, rows*cols)) &&
           mg_disjoint(add->p2, bytes, add->p0, bytes) &&
           mg_disjoint(add->p2, bytes, add->p1, bytes) &&
           mg_disjoint(add->p2, bytes, dst, bytes) &&
           (dst == add->p0 || mg_disjoint(dst, bytes, add->p0, bytes)) &&
           (dst == add->p1 || mg_disjoint(dst, bytes, add->p1, bytes)) &&
           mg_disjoint(dst, bytes, norm->p1, cols*4) &&
           mg_disjoint(add->p2, bytes, norm->p1, cols*4) &&
           (rms || (mg_disjoint(dst, bytes, norm->p2, cols*4) &&
                    mg_disjoint(add->p2, bytes, norm->p2, cols*4)));
}

// Tune before capture. The actual GEMM overwrites its destination with beta=0.
static int mg_same_projection(const MgOp *a, const MgOp *b) {
    return b->kind == MG_OP_GEMM && a->i[0] == b->i[0] && a->compute_type == b->compute_type && a->trans_a == b->trans_a &&
           a->trans_b == b->trans_b && a->fused_bias == b->fused_bias && a->epilogue_act == b->epilogue_act &&
           a->out_is_f32 == b->out_is_f32 && a->u[0] == b->u[0] && a->u[1] == b->u[1] &&
           a->u[2] == b->u[2] && (((b->i[0] ? 0 : b->p0) | b->p1 | b->p2 | b->p3 | b->p4) & 255u) == 0;
}

static void mg_tune_projection(MarrowCudaGraph *g, MgOp *op) {
    if ((op->i[0] > 1) || !mg_same_projection(op, op) || op->trans_a || !op->trans_b ||
        !op->u[0] || !op->u[1] || !op->u[2]) return;
    int large = op->u[0] > g->scratch_bytes / (op->out_is_f32 ? 4u : 2u) / op->u[1];
    int use_tmp_res = 0;
    if (large) {
        if (op->i[0] == 1 && op->i[2] != 0 && !op->out_is_f32 &&
            op->u[0] * op->u[1] * 2u <= g->tmp_result_bytes) {
            use_tmp_res = 1;
        } else {
            // Large projections without packed redirect can time trials in the pending output.
            if (!((g->dtype_mode == 1 && !op->i[0]) || (op->i[0] == 1 && !op->i[2])) ||
                op->i[2] || op->p4 || !op->p2 || !op->out_is_f32) return;
            uint64_t bytes = op->u[0] * op->u[1] * 4u;
            uint64_t a_bytes = op->u[0] * op->u[2] * (op->i[0] ? 2u : 4u);
            uint64_t b_bytes = op->u[1] * op->u[2] * (op->i[0] ? 2u : 4u);
            if (!mg_disjoint(op->p2, bytes, op->i[0] ? g->d_tmp_input : op->p0, a_bytes) ||
                !mg_disjoint(op->p2, bytes, op->p1, b_bytes)) return;
        }
    }
    // A projection can only borrow scratch if its inputs remain intact.
    if (!large && !op->i[0] && (!mg_disjoint(g->d_scratch, g->scratch_bytes, op->p0, op->u[0]*op->u[2]*4u) ||
                      !mg_disjoint(g->d_scratch, g->scratch_bytes, op->p1, op->u[1]*op->u[2]*4u))) return;
    size_t repeats = 0;
    for (MgOp *other = g->ops; other < g->ops + g->op_count; ++other) {
        if (!mg_same_projection(op, other)) continue;
        if (other < op) return;
        ++repeats;
    }
    if ((repeats < 4 && !(large && op->u[1] >= 8192)) || g->tuned_shapes >= 24) return;
    cublasLtMatmulPreference_t pref = NULL;
    if (p_cublasLtMatmulPreferenceCreate(&pref)) return;
    cublasLtMatmulHeuristicResult_t candidates[8];
    int count = 0;
    cublasStatus_t status = p_cublasLtMatmulPreferenceSetAttribute(pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &op->ws_size, sizeof(op->ws_size));
    if (!status) status = p_cublasLtMatmulAlgoGetHeuristic(g_lt, op->lt_desc, op->lay_b, op->lay_a,
        op->lay_c, op->lay_c, pref, 8, candidates, &count);
    // The unrestricted heuristic can miss fast no-workspace algorithms.
    if (!status && g->dtype_mode == 1 && count > 0) {
        size_t zero_ws = 0;
        int extra = 0;
        int keep = count > 5 ? 5 : count;
        if (!p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero_ws, sizeof(zero_ws)) &&
            !p_cublasLtMatmulAlgoGetHeuristic(g_lt, op->lt_desc, op->lay_b, op->lay_a,
                op->lay_c, op->lay_c, pref, 8 - keep, candidates + keep, &extra) && extra > 0) count = keep + extra;
    }
    p_cublasLtMatmulPreferenceDestroy(pref);
    if (status || count < 2 || candidates[0].state) return;

    int choices = 0;
    for (int i = 1; i < count; ++i)
        if (!candidates[i].state && candidates[i].workspaceSize <= op->ws_size) ++choices;
    if (!choices) return;

    CUevent start = NULL, end = NULL;
    if (p_cuEventCreate(&start, CU_EVENT_DEFAULT)) return;
    if (p_cuEventCreate(&end, CU_EVENT_DEFAULT)) {
        p_cuEventDestroy_v2(start);
        return;
    }
    ++g->tuned_shapes;
    float one = 1.0f, zero = 0.0f;
    float best[8];
    for (int i = 0; i < count; ++i) best[i] = 1e30f;
    void *dst = (void*)(uintptr_t)(use_tmp_res ? g->d_tmp_result : (large ? op->p2 : g->d_scratch));
    for (int round = 0; round < 3; ++round) {
        for (int j = 0; j < count; ++j) {
            int i = (j + round) % count;
            if (candidates[i].state || candidates[i].workspaceSize > op->ws_size) continue;
            for (int step = 0; step <= (op->i[0] ? 16 : 6); ++step) {
                if (step == 1 && p_cuEventRecord(start, g->stream)) goto cleanup;
                status = p_cublasLtMatmul(g_lt, op->lt_desc, &one,
                    (const void*)(uintptr_t)op->p1, op->lay_b,
                    (const void*)(uintptr_t)(op->i[0] ? g->d_tmp_input : op->p0), op->lay_a,
                    &zero, dst, op->lay_c, dst, op->lay_c,
                    &candidates[i].algo, (void*)(uintptr_t)g->d_ws, op->ws_size, g->stream);
                if (status) goto cleanup;
            }
            float elapsed = 0;
            if (p_cuEventRecord(end, g->stream) || p_cuEventSynchronize(end) ||
                p_cuEventElapsedTime(&elapsed, start, end)) goto cleanup;
            if (elapsed > 0 && elapsed < best[i]) best[i] = elapsed;
        }
    }
    int pick = 0;
    for (int i = 1; i < count; ++i)
        if (best[i] < best[pick] * 0.98f) pick = i;
    if (pick) {
        for (MgOp *other = op; other < g->ops + g->op_count; ++other)
            if (mg_same_projection(op, other)) other->algo = candidates[pick].algo;
    }
    if (g->report_paths) fprintf(stderr, "marrow_cuda_projection=%llu,%llu,%llu choice=%d\n",
        (unsigned long long)op->u[0], (unsigned long long)op->u[1], (unsigned long long)op->u[2], pick);
cleanup:
    p_cuEventDestroy_v2(end);
    p_cuEventDestroy_v2(start);
}

static int32_t mg_replay_ops(MarrowCudaGraph* g) {
    CUstream st = g->stream;
    float one = 1.0f, zero = 0.0f;
    int32_t rc = 0;
    if (g->report_paths && g->weight_half_bytes)
        fprintf(stderr, "marrow_cuda_weight_half_bytes=%zu\n", g->weight_half_bytes);
    if (g->report_paths)
        fprintf(stderr, "marrow_cuda_vram_bytes=%zu\n", g->live_extra_bytes + g->packed_bytes);
    int half_col = 0;
    int tune = g->tune_pending;
    g->tune_pending = 0;
    CUdeviceptr cast_src = 0;
    uint64_t cast_size = 0;
    for (size_t idx = 0; idx < g->op_count; ++idx) {
        MgOp* op = &g->ops[idx];
        /* Reuse the input cast across parallel projections. Track byte ranges,
         * since distinct offsets in the arena may partially overlap. */
        if (cast_src && op->kind != MG_OP_GEMM) {
            if ((op->kind != MG_OP_COPY && op->kind != MG_OP_PERMUTE4D && op->kind != MG_OP_SILU) ||
                !mg_disjoint(cast_src, cast_size, op->p1, op->u[0]*4)) cast_src = 0;
        }
        switch (op->kind) {
            case MG_OP_GEMM: {
                MgOp *original = op;
                MgOp redirected;
                if (mg_direct_projection(g, idx)) {
                    redirected = *op;
                    redirected.p2 = g->ops[++idx].p1;
                    op = &redirected;
                }
                if (op->i[0] != 1) cast_src = 0;
                if (op->i[0] == 1) {
                    uint64_t m = op->u[0], n = op->u[1], k = op->u[2];
                    uint64_t ak = m * k;
                    if (cast_src != op->p0 || cast_size != ak*4) {
                        void* c1[3] = { &op->p0, &g->d_tmp_input, &ak };
                        rc = mg_launch_1d(mg_fn_to_low(g), st, ak, c1);
                        if (rc != 0) return rc;
                        cast_src = op->p0;
                        cast_size = ak*4;
                    }
                    if (tune) {
                        mg_tune_projection(g, original);
                        if (op != original) op->algo = original->algo;
                    }
                    if (op->i[2]) {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)op->p1, op->lay_b,
                            (const void*)(uintptr_t)g->d_tmp_input, op->lay_a,
                            &zero, (const void*)(uintptr_t)g->d_tmp_result, (void*)(uintptr_t)g->d_tmp_result, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                        if (op->i[2] == MG_PACK_GATE) {
                            uint32_t width = (uint32_t)(n/2), total = (uint32_t)(m * width);
                            void *args[] = { &g->d_tmp_result, &op->p2, &g->d_tmp_input, &width, &total };
                            CUfunction gfn = (g->dtype_mode == 3) ? g->fn_packed_gate_bf16 : g->fn_packed_gate;
                            rc = mg_launch_1d(gfn, st, total, args);
                            if (rc) return rc;
                            if (g->report_paths) fprintf(stderr, "marrow_cuda_cast=swiglu packed=1\n");
                            cast_src = op->p2;
                            cast_size = (uint64_t)total * 4u;
                            break;
                        }
                        uint32_t seq = (uint32_t)op->u[3], heads = (uint32_t)op->u[4], width = (uint32_t)op->u[5];
                        uint32_t kv_heads = (uint32_t)op->u[6], group = heads / kv_heads;
                        uint32_t batch_cnt = (uint32_t)(m / seq);
                        int use_fa2 = (g->dtype_mode == 3 || width == 128u || width == 256u || seq > 128u || seq % 32u != 0u);
                        if (op->i[2] == MG_PACK_ROTARY) {
                            uint32_t half = width / 2u, pairs = (uint32_t)(m * (heads + kv_heads) * half);
                            void *rotate[] = { &g->d_tmp_result, &op->p4, &op->p5, &seq, &heads, &kv_heads, &half, &pairs };
                            CUfunction rfn = (g->dtype_mode == 3) ? g->fn_rotate_packed_bf16 : g->fn_rotate_packed;
                            rc = mg_launch_1d(rfn, st, pairs, rotate);
                            if (rc) return rc;
                        }
                        if (use_fa2) {
                            uint32_t q_tiles = (seq + 63u) / 64u;
                            uint32_t fgrid = q_tiles * batch_cnt * heads;
                            CUfunction fa2_fn = (g->dtype_mode == 3) ? g->fn_flash_attn2_packed_bf16 : g->fn_flash_attn2_packed_f16;
                            void *args[] = { &g->d_tmp_result, &op->p2, &g->d_tmp_input, &batch_cnt, &heads, &kv_heads, &seq, &width, &op->i[3], &op->f[0] };
                            rc = mg_launch_grid(fa2_fn, st, fgrid, 128u, args);
                            if (g->report_paths) fprintf(stderr, "marrow_cuda_sdpa=fa2 group=%u packed=1\n", group);
                        } else if (op->i[2] == MG_PACK_ROTARY) {
                            uint32_t blocks = (uint32_t)(m * heads / 16);
                            void *args[] = { &g->d_tmp_result, &op->p2, &g->d_tmp_input, &seq,
                                             &heads, &width, &group, &op->i[3], &op->f[0] };
                            rc = mg_launch_grid(g->fn_packed_gqa, st, blocks, 32, args);
                            if (g->report_paths) fprintf(stderr, "marrow_cuda_rotary=fused packed=1\n");
                        } else {
                            uint32_t blocks = (uint32_t)(m * heads / 16);
                            void *args[] = { &g->d_tmp_result, &op->p2, &g->d_tmp_input, &seq,
                                             &heads, &width, &op->i[3], &op->f[0] };
                            rc = mg_launch_grid(g->fn_packed_sdpa, st, blocks, 32, args);
                            if (g->report_paths) fprintf(stderr, "marrow_cuda_sdpa=mma group=%u packed=1\n", group);
                        }
                        if (rc) return rc;
                        cast_src = op->p2;
                        cast_size = m * k * 4u;
                        break;
                    }
                    if (!mg_disjoint(cast_src, cast_size, op->p2, m*n*4)) cast_src = 0;
                    if (op->out_is_f32) {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)op->p1, op->lay_b,
                            (const void*)(uintptr_t)g->d_tmp_input, op->lay_a,
                            &zero, (const void*)(uintptr_t)op->p2, (void*)(uintptr_t)op->p2, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                    } else {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)op->p1, op->lay_b,
                            (const void*)(uintptr_t)g->d_tmp_input, op->lay_a,
                            &zero, (const void*)(uintptr_t)g->d_tmp_result, (void*)(uintptr_t)g->d_tmp_result, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                        uint64_t mn = m * n;
                        void* c2[3] = { &g->d_tmp_result, &op->p2, &mn };
                        rc = mg_launch_1d(mg_fn_from_low(g), st, mn, c2);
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
                    } else if (!op->epilogue_act && op->i[1] == 2 && ((g->dtype_mode == 3) ? g->fn_gelu_erf_cast_bf16 : g->fn_gelu_erf_cast) && mg_cast_for_next(g, idx, op->p2, m*n)) {
                        if (g->report_paths) fprintf(stderr, "marrow_cuda_cast=gelu\n");
                        uint64_t mn = m * n;
                        void* args[] = { &op->p2, &g->d_tmp_input, &mn };
                        CUfunction gfn = (g->dtype_mode == 3) ? g->fn_gelu_erf_cast_bf16 : g->fn_gelu_erf_cast;
                        rc = mg_launch_1d(gfn, st, mn, args);
                        if (rc != 0) return rc;
                        cast_src = op->p2;
                        cast_size = mn * 4;
                    } else if (!op->epilogue_act && op->i[1] != 0) {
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
                    if (!half_col) {
                        void* c1[3] = { &op->p1, &g->d_tmp_input, &kn };
                        rc = mg_launch_1d(mg_fn_to_low(g), st, kn, c1);
                        if (rc != 0) return rc;
                    }
                    half_col = 0;
                    if (op->out_is_f32) {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)g->d_tmp_input, op->lay_b,
                            (const void*)(uintptr_t)op->p0, op->lay_a,
                            &zero, (const void*)(uintptr_t)op->p2, (void*)(uintptr_t)op->p2, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                    } else {
                        rc = mg_lt_matmul(op->lt_desc, &one,
                            (const void*)(uintptr_t)g->d_tmp_input, op->lay_b,
                            (const void*)(uintptr_t)op->p0, op->lay_a,
                            &zero, (const void*)(uintptr_t)g->d_tmp_result, (void*)(uintptr_t)g->d_tmp_result, op->lay_c,
                            &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                        if (rc != 0) return rc;
                        uint64_t mn = m * n;
                        void* c2[3] = { &g->d_tmp_result, &op->p2, &mn };
                        rc = mg_launch_1d(mg_fn_from_low(g), st, mn, c2);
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
                    } else if (!op->epilogue_act && op->i[1] != 0) {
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
                if (op->i[2] == MG_PACK_FLOAT) {
                    redirected = *op;
                    redirected.p2 = g->d_tmp_result;
                    op = &redirected;
                }
                if (tune && !mg_is_low_mode(g)) {
                    mg_tune_projection(g, original);
                    if (op != original) op->algo = original->algo;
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
                } else if (!op->epilogue_act && op->i[1] != 0) {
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
                CUfunction efn = g->fn_embedding;
                CUdeviceptr ew = op->p0;
                if (op->p3 != 0u && mg_is_low_mode(g)) {
                    CUfunction low_efn = (g->dtype_mode == 3) ? g->fn_embedding_bf16 : g->fn_embedding_f16;
                    if (low_efn) { efn = low_efn; ew = op->p3; }
                }
                void* p[5] = { &ew, &op->p1, &op->p2, &op->u[0], &op->u[1] };
                rc = mg_launch_1d(efn, st, op->u[0] * op->u[1], p);
                break;
            }
            case MG_OP_BIN: {
                if (mg_norm_cast(g, idx)) {
                    if (g->report_paths) fprintf(stderr, !mg_is_low_mode(g) ? "marrow_cuda_norm=fused\n" : "marrow_cuda_cast=norm\n");
                    MgOp *norm = op + 1;
                    int rms = norm->kind == MG_OP_RMSNORM;
                    CUdeviceptr dst = rms ? norm->p2 : norm->p3;
                    CUdeviceptr beta = rms ? 0 : norm->p2;
                    uint32_t rows = (uint32_t)norm->u[0], cols = (uint32_t)norm->u[1];
                    CUdeviceptr cast = mg_is_low_mode(g) ? g->d_tmp_input : 0;
                    int can_fast = (cols <= 1024u && (cols % 128u == 0u) && (((op->p0 | op->p1 | op->p2 | norm->p1 | beta | dst) & 15u) == 0u));
                    if (can_fast && ((g->dtype_mode == 3) ? g->fn_add_norm_cast_bf16 : g->fn_add_norm_cast)) {
                        CUfunction nfn = (g->dtype_mode == 3) ? g->fn_add_norm_cast_bf16 : g->fn_add_norm_cast;
                        void *args[] = { &op->p0, &op->p1, &norm->p1, &beta, &op->p2, &dst,
                                         &cast, &rows, &cols, &norm->f[0] };
                        rc = mg_launch_grid(nfn, st, (rows + 3u) / 4u, 128, args);
                    } else {
                        uint32_t cmode = (g->dtype_mode == 3) ? 2u : (g->dtype_mode == 2 ? 1u : 0u);
                        void *args[] = { &op->p0, &op->p1, &norm->p1, &beta, &op->p2, &dst,
                                         &cast, &rows, &cols, &norm->f[0], &cmode };
                        rc = mg_launch_grid(g->fn_add_norm_cast_mp, st, rows, 256, args);
                    }
                    cast_src = dst;
                    cast_size = op->u[0] * 4;
                    ++idx;
                    break;
                }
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
                rc = mg_launch_grid(g->fn_softmax_causal, st, rows, cols <= 128u ? 32u : 256u, p);
                break;
            }
            case MG_OP_IM2COL: {
                uint32_t ci = (uint32_t)op->u[0], hi = (uint32_t)op->u[1], wi = (uint32_t)op->u[2];
                uint32_t kh = (uint32_t)op->u[3], kw = (uint32_t)op->u[4];
                uint32_t ho = (uint32_t)op->u[5], wo = (uint32_t)op->u[6];
                void* p[15] = { &op->p0, &op->p1, &ci, &hi, &wi, &kh, &kw, &op->i[0], &op->i[1], &op->i[2], &op->i[3], &op->i[4], &op->i[5], &ho, &wo };
                const MgOp *next = idx + 1 < g->op_count ? op + 1 : NULL;
                uint64_t area = (uint64_t)ho * wo, depth = (uint64_t)ci * kh * kw;
                // Only private im2col scratch immediately consumed by a half
                // weight GEMM can bypass the full-precision column buffer.
                CUfunction im_low = (g->dtype_mode == 3) ? g->fn_im2col_bf16 : g->fn_im2col_half;
                int to_half = im_low && next && next->kind == MG_OP_GEMM && next->i[0] == 2 &&
                    op->p1 == g->d_scratch && next->p1 == op->p1 && next->u[1] == area && next->u[2] == depth &&
                    area && depth <= g->tmp_input_bytes / 2 / area;
                CUfunction fast = to_half ? im_low : g->fn_im2col_float;
                if (fast &&
                    area && depth && depth <= (UINT32_MAX - 255u) / area &&
                    ci && hi && wi &&
                    ci <= UINT32_MAX / hi / wi && kh && kw && kh <= 64 && kw <= 64 &&
                    op->i[0] > 0 && op->i[1] > 0 && op->i[2] >= 0 && op->i[3] >= 0 &&
                    op->i[4] > 0 && op->i[5] > 0 &&
                    (ho-1ull)*op->i[0] + (kh-1ull)*op->i[4] <= INT32_MAX &&
                    (wo-1ull)*op->i[1] + (kw-1ull)*op->i[5] <= INT32_MAX) {
                    if (to_half) p[1] = &g->d_tmp_input;
                    uint64_t per_channel = (kw == 3 && kh == 3) ? 1u : kh;
                    rc = mg_launch_1d(fast, st, ci * per_channel * area, p);
                    half_col = to_half;
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_conv=%s_columns\n", to_half ? "half" : "float");
                } else {
                    rc = mg_launch_1d(g->fn_im2col, st, depth * area, p);
                }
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
                MgOp packed;
                if (op->u[6] == MG_ROTARY_HEADS) {
                    uint32_t heads = op->u[0], kv = op->u[1], seq = op->u[2], half = op->u[4] / 2u;
                    uint32_t pairs = seq * (heads + 2u * kv) * half;
                    void *args[] = { &g->d_tmp_result, &g->d_tmp_input, &op->p0, &op->p1, &seq, &heads, &kv, &half };
                    rc = mg_launch_1d(g->fn_float_heads, st, pairs, args);
                    if (rc) return rc;
                    packed = *op;
                    packed.p0 = g->d_tmp_input;
                    packed.p1 = packed.p0 + seq * heads * half * 8u;
                    packed.p2 = packed.p1 + seq * kv * half * 8u;
                    packed.p3 = g->d_tmp_result;
                    op = &packed;
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_rotary=fused strided=1\n");
                } else if (op->u[6] == MG_TOKEN_STRIDED) {
                    packed = *op;
                    packed.p0 = g->d_tmp_result;
                    packed.p1 = packed.p0 + op->u[0] * op->u[4] * 4u;
                    packed.p2 = packed.p1 + op->u[0] * op->u[4] * 4u;
                    op = &packed;
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_sdpa=strided packed=1\n");
                }
                uint64_t batch = op->u[5] > 0 ? op->u[5] : 1u;
                uint64_t heads = op->u[0], kv_heads = op->u[1], sq = op->u[2], sk = op->u[3], hd = op->u[4];
                uint64_t group = heads / kv_heads;
                float scale = op->f[0];
                uint32_t r32 = (uint32_t)sq, c32 = (uint32_t)sk, cs32 = (uint32_t)op->i[0];
                uint32_t has_mask = (uint32_t)op->i[1], mask_is_bool = (uint32_t)op->i[2];
                if (g->dtype_mode == 2 && g->fn_short_sdpa && op->i[7] == 1 && !has_mask &&
                    (hd == 32u || hd == 64u) && sq > 0 && sq <= 128u && sq % 16u == 0 &&
                    sk > 0 && sk <= 128u && sk % 32u == 0 &&
                    group && heads % kv_heads == 0 && batch <= UINT32_MAX / hd / (sq > sk ? sq : sk) / heads &&
                    ((op->p0 | op->p1 | op->p2 | op->p3) & 7u) == 0 &&
                    mg_disjoint(op->p3, batch*heads*sq*hd*4, op->p0, batch*heads*sq*hd*4) &&
                    mg_disjoint(op->p3, batch*heads*sq*hd*4, op->p1, batch*kv_heads*sk*hd*4) &&
                    mg_disjoint(op->p3, batch*heads*sq*hd*4, op->p2, batch*kv_heads*sk*hd*4)) {
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_sdpa=mma group=%llu\n", (unsigned long long)group);
                    uint32_t width = (uint32_t)hd, group32 = (uint32_t)group;
                    void *args[] = { &op->p0, &op->p1, &op->p2, &op->p3, &r32,
                                     &group32, &cs32, &scale, &width, &c32 };
                    rc = mg_launch_grid(g->fn_short_sdpa, st, (uint32_t)(batch * heads * sq / 16u), 32u, args);
                    if (rc != 0) return rc;
                    break;
                }
                if (mg_is_low_mode(g) && g->fn_flash_attn2_f32_io && !has_mask &&
                    (hd == 32u || hd == 64u || hd == 128u || hd == 256u) &&
                    sq > 0 && sk > 0 && group && heads % kv_heads == 0 &&
                    mg_disjoint(op->p3, batch*heads*sq*hd*4, op->p0, batch*heads*sq*hd*4) &&
                    mg_disjoint(op->p3, batch*heads*sq*hd*4, op->p1, batch*kv_heads*sk*hd*4) &&
                    mg_disjoint(op->p3, batch*heads*sq*hd*4, op->p2, batch*kv_heads*sk*hd*4)) {
                    uint32_t b32 = (uint32_t)batch, h32 = (uint32_t)heads, kh32 = (uint32_t)kv_heads;
                    uint32_t hd32 = (uint32_t)hd, bf16_flag = (g->dtype_mode == 3) ? 1u : 0u;
                    uint32_t q_tiles = (r32 + 63u) / 64u;
                    uint32_t fgrid = q_tiles * b32 * h32;
                    void *args[] = { &op->p0, &op->p1, &op->p2, &op->p3, &b32, &h32, &kh32, &r32, &c32, &hd32, &cs32, &scale, &bf16_flag };
                    rc = mg_launch_grid(g->fn_flash_attn2_f32_io, st, fgrid, 128u, args);
                    if (rc != 0) return rc;
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_sdpa=fa2 group=%llu\n", (unsigned long long)group);
                    break;
                }
                if (op->i[7] == 1) {
                    rc = mg_lt_matmul(op->lt_desc, &scale,
                        (const void*)(uintptr_t)op->p1, op->lay_b,
                        (const void*)(uintptr_t)op->p0, op->lay_a,
                        &zero, (const void*)(uintptr_t)op->p4, (void*)(uintptr_t)op->p4, op->lay_c,
                        &op->algo, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                    if (rc != 0) return rc;
                    uint32_t total_rows = (uint32_t)(batch * heads * sq);
                    void* smp[5] = { &op->p4, &total_rows, &c32, &r32, &cs32 };
                    rc = mg_launch_grid(g->fn_softmax_causal, st, total_rows, c32 <= 128u ? 32u : 256u, smp);
                    if (rc != 0) return rc;
                    if (g->dtype_mode == 0 && op->u[6] == MG_TOKEN_STRIDED && hd == 32 && g->fn_float_value) {
                        uint32_t count = (uint32_t)heads;
                        void *args[] = { &op->p4, &op->p2, &op->p3, &r32, &count };
                        rc = mg_launch_grid(g->fn_float_value, st, total_rows / 8u, 128, args);
                        if (rc) return rc;
                        if (g->report_paths) fprintf(stderr, "marrow_cuda_value=warp\n");
                        break;
                    }
                    rc = mg_lt_matmul(op->lt_desc2, &one,
                        (const void*)(uintptr_t)op->p2, op->lay_b2,
                        (const void*)(uintptr_t)op->p4, op->lay_a2,
                        &zero, (const void*)(uintptr_t)op->p3, (void*)(uintptr_t)op->p3, op->lay_c2,
                        &op->algo2, (void*)(uintptr_t)g->d_ws, op->ws_size, st);
                    if (rc != 0) return rc;
                    if (op->u[6] == MG_ROTARY_HEADS) {
                        uint64_t total = heads * sq * hd;
                        uint32_t one_dim = 1, nh = heads, w = hd, stride = sq * hd, bs = total;
                        void *args[] = { &g->d_tmp_result, &g->ops[idx].p3, &total, &one_dim, &r32, &nh,
                                         &w, &bs, &w, &stride, &one_dim };
                        rc = mg_launch_1d(g->fn_permute4d, st, total, args);
                        if (rc) return rc;
                    }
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
                            rc = mg_launch_grid(g->fn_softmax_causal, st, r32, c32 <= 128u ? 32u : 256u, smp);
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
                if (op->p3) {
                    uint32_t cols = (uint32_t)op->u[1], n = (uint32_t)(op->u[0]*op->u[1]);
                    void *args[] = { &op->p0, &op->p1, &op->p2, &op->p3, &cols, &n };
                    rc = mg_launch_1d(g->fn_conv_relu, st, n, args);
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_conv=relu residual=%d\n", op->p2 != 0);
                    break;
                }
                void* p[4] = { &op->p0, &op->p1, &op->u[0], &op->u[1] };
                rc = mg_launch_1d(g->fn_add_row_bias, st, op->u[0] * op->u[1], p);
                break;
            }
            case MG_OP_ROTARY: {
                if (g->report_paths) fprintf(stderr, "marrow_cuda_rotary=fused\n");
                // The output can overlap a previously consumed slice input.
                uint64_t bytes = op->u[0] * 4u, table = op->u[1] * op->u[2] * 4u;
                int direct = mg_disjoint(op->p0, bytes, op->p3, bytes) &&
                             mg_disjoint(op->p1, table, op->p3, bytes) &&
                             mg_disjoint(op->p2, table, op->p3, bytes);
                CUdeviceptr dst = direct ? op->p3 : g->d_scratch;
                uint32_t pairs = (uint32_t)(op->u[0] / 2), span = (uint32_t)(table / 4);
                uint32_t half_width = (uint32_t)op->u[2];
                void *args[] = { &op->p0, &op->p1, &op->p2, &dst, &pairs, &span, &half_width };
                rc = mg_launch_1d(g->fn_rotary, st, pairs, args);
                if (rc == 0 && !direct) {
                    void *copy[] = { &dst, &op->p3, &op->u[0] };
                    rc = mg_launch_1d(g->fn_copy, st, op->u[0], copy);
                }
                break;
            }
            case MG_OP_SILU_MUL: {
                CUfunction sfn = (g->dtype_mode == 3) ? g->fn_silu_mul_cast_bf16 : g->fn_silu_mul_cast;
                if (sfn && mg_cast_for_next(g, idx, op->p2, op->u[0])) {
                    if (g->report_paths) fprintf(stderr, "marrow_cuda_cast=swiglu\n");
                    void* args[] = { &op->p0, &op->p1, &op->p2, &g->d_tmp_input, &op->u[0] };
                    rc = mg_launch_1d(sfn, st, op->u[0], args);
                    cast_src = op->p2;
                    cast_size = op->u[0] * 4;
                    break;
                }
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
    CUresult beg_cr = p_cuStreamBeginCapture_v2(g->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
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
    int32_t owns_events = 0;
    CUevent ev0 = g->ev_start;
    CUevent ev1 = g->ev_stop;
    if (!ev0 || !ev1) {
        p_cuEventCreate(&ev0, CU_EVENT_DEFAULT);
        p_cuEventCreate(&ev1, CU_EVENT_DEFAULT);
        owns_events = 1;
    }
    p_cuEventRecord(ev0, g->stream);
    int32_t rc = 0;
    if (g->graph_ready) rc = p_cuGraphLaunch(g->graph_exec, g->stream);
    else rc = mg_replay_ops(g);
    p_cuEventRecord(ev1, g->stream);
    p_cuEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    p_cuEventElapsedTime(&elapsed_ms, ev0, ev1);
    if (owns_events) {
        p_cuEventDestroy_v2(ev0);
        p_cuEventDestroy_v2(ev1);
    }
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
    if (getenv("MARROW_CUDA_TIMING_TRACE")) {
        for (int32_t i = 0; i < n_it; ++i)
            fprintf(stderr, "marrow_timing_ms=%.8f,%.8f\n", host_ms[i], dev_ms[i]);
    }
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
    uint64_t base_ptr;
    uint64_t base_bytes;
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
static const size_t g_tr_ws_bytes = 32u * 1024u * 1024u;
#define TR_GEMM_CACHE_MAX 256

typedef struct {
    int ready;
    int32_t graph_capturing;
    CUstream stream;
    CUmodule mod;
    CUdeviceptr ws;
    CUdeviceptr a16;
    size_t a16_bytes;
    CUdeviceptr b16;
    size_t b16_bytes;
    CUdeviceptr c16;
    size_t c16_bytes;
    TrBlock* pool;
    int32_t pool_len;
    int32_t pool_cap;
    uint64_t live_allocs;
    uint64_t live_bytes;
    uint64_t peak_bytes;
    TrGemmCacheEntry gemm_cache[TR_GEMM_CACHE_MAX];
    uint64_t gemm_clock;
    CUfunction fn_zero;
    CUfunction fn_add;
    CUfunction fn_add_inplace;
    CUfunction fn_scale;
    CUfunction fn_add_row_bias;
    CUfunction fn_add_chan_bias;
    CUfunction fn_sum_rows;
    CUfunction fn_sum_nhw;
    CUfunction fn_f32_to_f16;
    CUfunction fn_f16_to_f32;
    CUfunction fn_relu_fwd;
    CUfunction fn_relu_bwd;
    CUfunction fn_silu_fwd;
    CUfunction fn_silu_bwd;
    CUfunction fn_gelu_fwd;
    CUfunction fn_gelu_bwd;
    CUfunction fn_swiglu_fwd;
    CUfunction fn_swiglu_bwd;
    CUfunction fn_rmsnorm_fwd;
    CUfunction fn_rmsnorm_bwd_dx;
    CUfunction fn_rmsnorm_bwd_dw;
    CUfunction fn_layernorm_fwd;
    CUfunction fn_layernorm_bwd_dx;
    CUfunction fn_layernorm_bwd_dwb;
    CUfunction fn_bn2d_fwd;
    CUfunction fn_bn2d_bwd;
    CUfunction fn_rope_fwd;
    CUfunction fn_rope_bwd;
    CUfunction fn_sdpa_fwd;
    CUfunction fn_sdpa_fwd_tiled;
    CUfunction fn_sdpa_bwd_delta;
    CUfunction fn_sdpa_bwd_dq;
    CUfunction fn_sdpa_bwd_dkv;
    CUfunction fn_qkv_split;
    CUfunction fn_qkv_merge;
    CUfunction fn_im2col_nhwc;
    CUfunction fn_col2im_nhwc;
    CUfunction fn_nhwc_to_nchw_bias;
    CUfunction fn_nchw_to_nhwc;
    CUfunction fn_gap_fwd;
    CUfunction fn_gap_bwd;
    CUfunction fn_emb_fwd;
    CUfunction fn_emb_fwd_f16;
    CUfunction fn_emb_fwd_q8;
    CUfunction fn_emb_fwd_q4;
    CUfunction fn_bf16_to_f16;
    CUfunction fn_bf16_to_f32;
    CUfunction fn_emb_bwd;
    CUfunction fn_ce_fwd_bwd;
    CUfunction fn_gnorm_sq_check;
    CUfunction fn_gunscale_clip;
    CUfunction fn_adamw_step;
    CUfunction fn_adamw_step_cond;
    CUfunction fn_im2col_from_nhwc;
    CUfunction fn_col2im_to_nhwc;
    CUfunction fn_bn2d_nhwc_fwd;
    CUfunction fn_bn2d_nhwc_bwd;
    CUfunction fn_bn_nhwc_fwd_stats;
    CUfunction fn_bn_nhwc_fwd_fin;
    CUfunction fn_bn_nhwc_fwd_apply;
    CUfunction fn_bn_nhwc_bwd_stats;
    CUfunction fn_bn_nhwc_bwd_fin;
    CUfunction fn_bn_nhwc_bwd_apply;
    CUdeviceptr bn_part;
    size_t bn_part_cap;
    CUfunction fn_gap_nhwc_fwd;
    CUfunction fn_gap_nhwc_bwd;
    CUfunction fn_kv_rope_append;
    CUfunction fn_kv_rope_append_freq;
    CUfunction fn_kv_rope_append_freq_f16;
    CUfunction fn_kv_rope_append_freq_i8;
    CUfunction fn_kv_rope_append_freq_q4;
    CUfunction fn_kv_gqa_sdpa;
    CUfunction fn_kv_gqa_sdpa_f16;
    CUfunction fn_kv_gqa_sdpa_i8;
    CUfunction fn_kv_gqa_sdpa_q4;
    CUfunction fn_kv_paged_rope_append;
    CUfunction fn_kv_paged_gqa_sdpa;
    CUmodule e4_mod;
    CUfunction fn_e4_kv_paged_rope_q;
    CUfunction fn_e4_kv_paged_rope_f16;
    CUfunction fn_e4_kv_paged_norm_rope_f16;
    CUfunction fn_e4_kv_paged_rope_i8;
    CUfunction fn_e4_kv_paged_rope_q4;
    CUfunction fn_e4_kv_paged_sdpa_f32;
    CUfunction fn_e4_kv_paged_sdpa_f16;
    CUfunction fn_e4_kv_paged_sdpa_i8;
    CUfunction fn_e4_kv_paged_sdpa_q4;
    CUfunction fn_e4_kv_paged_rope_q_chunk;
    CUfunction fn_e4_kv_paged_rope_chunk_f32;
    CUfunction fn_e4_kv_paged_rope_chunk_f16;
    CUfunction fn_e4_kv_paged_rope_chunk_i8;
    CUfunction fn_e4_kv_paged_rope_chunk_q4;
    CUfunction fn_e4_kv_paged_causal_sdpa_f32;
    CUfunction fn_e4_kv_paged_causal_sdpa_f16;
    CUfunction fn_e4_kv_paged_causal_sdpa_i8;
    CUfunction fn_e4_kv_paged_causal_sdpa_q4;
    CUfunction fn_e4_kv_paged_flash_prefill_f32;
    CUfunction fn_e4_kv_paged_flash_prefill_f16;
    CUfunction fn_e4_kv_paged_flash_prefill_i8;
    CUfunction fn_e4_kv_paged_flash_tc_f16;
    CUfunction fn_e4_kv_paged_flash_tc_i8;
    CUfunction fn_e4_kv_paged_flash_tc_q4;
    CUfunction fn_e4_batched_argmax;
    CUfunction fn_e4_moe_topk_router;
    CUfunction fn_e4_fp8_gemv;
    CUfunction fn_e4_ssm_step;
    CUfunction fn_geglu_fwd;
    CUfunction fn_rmsnorm_unit_offset;
    CUfunction fn_softcap_f32;
    CUfunction fn_moe_topk_router;
    CUfunction fn_deq_fp8_f16;
    CUfunction fn_gemv_fp8_f32;
    CUfunction fn_kv_flash_attn2;
    CUfunction fn_kv_flash_attn2_f16;
    CUfunction fn_kv_flash_attn2_halfout;
    CUfunction fn_kv_norm_rope_f16;
    CUfunction fn_kv_norm_devpos_f16;
    CUfunction fn_kv_norm_cast;
    CUfunction fn_kv_packed_norm_rope;
    CUfunction fn_kv_norm_q16;
    CUfunction fn_kv_flash_q16;
    CUfunction fn_kv_flash_q16_halfout;
    CUfunction fn_kv_flash_q16_full;
    CUfunction fn_kv_angles;
    CUfunction fn_kv_packed_angles;
    CUfunction fn_kv_gate_mma;
    CUfunction fn_kv_qkv_mma;
    CUfunction fn_kv_packed_swiglu;
    CUfunction fn_kv_packed_swiglu_h16;
    CUfunction fn_kv_packed_angles_h16;
    CUfunction fn_gemv_f32;
    CUfunction fn_gemv_f16w;
    CUfunction fn_argmax_f32;
    CUfunction fn_argmax_s1;
    CUfunction fn_argmax_s2;
    CUfunction fn_sample_top_kp;
    CUfunction fn_f32_to_f16_v2;
    CUfunction fn_deq_q8_f16_v4;
    CUfunction fn_deq_q4_f16_v8;
    CUfunction fn_deq_q8_f16_v16;
    CUfunction fn_deq_q4_f16_v32;
    CUfunction fn_gemm_q8;
    CUfunction fn_gemm_q8_w8a16;
    CUfunction fn_gemm_q4;
    CUfunction fn_deq_q8;
    CUfunction fn_deq_q4;
    CUfunction fn_kv_inc_pos;
    CUfunction fn_kv_step_chain;
    CUfunction fn_kv_rope_devpos;
    CUfunction fn_kv_rope_devpos_freq;
    CUfunction fn_kv_rope_devpos_freq_f16;
    CUfunction fn_kv_rope_devpos_freq_i8;
    CUfunction fn_kv_rope_devpos_freq_q4;
    CUfunction fn_kv_sdpa_devpos;
    CUfunction fn_kv_sdpa_devpos_f16;
    CUfunction fn_kv_decode128_f16;
    CUfunction fn_kv_merge128_f16;
    CUfunction fn_kv_sdpa_devpos_i8;
    CUfunction fn_kv_sdpa_devpos_q4;
    CUfunction fn_qkv_f32;
    CUfunction fn_qkv_f16w;
    CUfunction fn_qkv_q8;
    CUfunction fn_qkv_q4;
    CUfunction fn_swiglu_f32;
    CUfunction fn_swiglu_f16w;
    CUfunction fn_swiglu_q8;
    CUfunction fn_swiglu_q4;
    uint64_t f16_hits;
    uint64_t f32_hits;
} MarrowTraining;
static MarrowTraining g_train_devices[MARROW_CUDA_MAX_DEVICES];
#define g_train (g_train_devices[g_active_dev_idx])

static void tr_record_allocation(uint64_t bytes) {
    g_train.live_allocs += 1u;
    g_train.live_bytes += bytes;
    if (g_train.live_bytes > g_train.peak_bytes) g_train.peak_bytes = g_train.live_bytes;
}

static int e4_try_load_cubin(const char* path) {
    if (!path || !path[0]) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return -1; }
    void* buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return -1; }
    CUresult mr = p_cuModuleLoadData(&g_train.e4_mod, buf);
    free(buf);
    if (mr != 0) { g_train.e4_mod = NULL; return -1; }
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_q, g_train.e4_mod, "e4_kv_paged_rope_q_f32") != 0) g_train.fn_e4_kv_paged_rope_q = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_f16, g_train.e4_mod, "e4_kv_paged_rope_append_f16") != 0) g_train.fn_e4_kv_paged_rope_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_norm_rope_f16, g_train.e4_mod, "e4_kv_paged_norm_rope_f16") != 0) g_train.fn_e4_kv_paged_norm_rope_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_i8, g_train.e4_mod, "e4_kv_paged_rope_append_i8") != 0) g_train.fn_e4_kv_paged_rope_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_q4, g_train.e4_mod, "e4_kv_paged_rope_append_q4") != 0) g_train.fn_e4_kv_paged_rope_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_sdpa_f32, g_train.e4_mod, "e4_kv_paged_gqa_sdpa_f32") != 0) g_train.fn_e4_kv_paged_sdpa_f32 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_sdpa_f16, g_train.e4_mod, "e4_kv_paged_gqa_sdpa_f16") != 0) g_train.fn_e4_kv_paged_sdpa_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_sdpa_i8, g_train.e4_mod, "e4_kv_paged_gqa_sdpa_i8") != 0) g_train.fn_e4_kv_paged_sdpa_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_sdpa_q4, g_train.e4_mod, "e4_kv_paged_gqa_sdpa_q4") != 0) g_train.fn_e4_kv_paged_sdpa_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_q_chunk, g_train.e4_mod, "e4_kv_paged_rope_q_chunk_f32") != 0) g_train.fn_e4_kv_paged_rope_q_chunk = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_chunk_f32, g_train.e4_mod, "e4_kv_paged_rope_chunk_f32") != 0) g_train.fn_e4_kv_paged_rope_chunk_f32 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_chunk_f16, g_train.e4_mod, "e4_kv_paged_rope_chunk_f16") != 0) g_train.fn_e4_kv_paged_rope_chunk_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_chunk_i8, g_train.e4_mod, "e4_kv_paged_rope_chunk_i8") != 0) g_train.fn_e4_kv_paged_rope_chunk_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_rope_chunk_q4, g_train.e4_mod, "e4_kv_paged_rope_chunk_q4") != 0) g_train.fn_e4_kv_paged_rope_chunk_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_causal_sdpa_f32, g_train.e4_mod, "e4_kv_paged_causal_sdpa_f32") != 0) g_train.fn_e4_kv_paged_causal_sdpa_f32 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_causal_sdpa_f16, g_train.e4_mod, "e4_kv_paged_causal_sdpa_f16") != 0) g_train.fn_e4_kv_paged_causal_sdpa_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_causal_sdpa_i8, g_train.e4_mod, "e4_kv_paged_causal_sdpa_i8") != 0) g_train.fn_e4_kv_paged_causal_sdpa_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_causal_sdpa_q4, g_train.e4_mod, "e4_kv_paged_causal_sdpa_q4") != 0) g_train.fn_e4_kv_paged_causal_sdpa_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_flash_prefill_f32, g_train.e4_mod, "e4_kv_paged_flash_prefill_f32") != 0) g_train.fn_e4_kv_paged_flash_prefill_f32 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_flash_prefill_f16, g_train.e4_mod, "e4_kv_paged_flash_prefill_f16") != 0) g_train.fn_e4_kv_paged_flash_prefill_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_flash_prefill_i8, g_train.e4_mod, "e4_kv_paged_flash_prefill_i8") != 0) g_train.fn_e4_kv_paged_flash_prefill_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_flash_tc_f16, g_train.e4_mod, "e4_kv_paged_flash_tc_f16") != 0) g_train.fn_e4_kv_paged_flash_tc_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_flash_tc_i8, g_train.e4_mod, "e4_kv_paged_flash_tc_i8") != 0) g_train.fn_e4_kv_paged_flash_tc_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_kv_paged_flash_tc_q4, g_train.e4_mod, "e4_kv_paged_flash_tc_q4") != 0) g_train.fn_e4_kv_paged_flash_tc_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_batched_argmax, g_train.e4_mod, "e4_batched_argmax_f32") != 0) g_train.fn_e4_batched_argmax = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_moe_topk_router, g_train.e4_mod, "e4_moe_topk_router_f32") != 0) g_train.fn_e4_moe_topk_router = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_fp8_gemv, g_train.e4_mod, "e4_fp8_e4m3_gemv_f32") != 0) g_train.fn_e4_fp8_gemv = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_e4_ssm_step, g_train.e4_mod, "e4_ssm_deltanet_step_f32") != 0) g_train.fn_e4_ssm_step = NULL;
    return 0;
}

static void e4_load_module(const char* train_cubin_path, uint64_t path_len) {
    if (g_train.e4_mod) return;
    const char* env_e4 = getenv("MARROW_CUDA_E4_CUBIN");
    if (env_e4 && env_e4[0] && e4_try_load_cubin(env_e4) == 0) return;
    if (train_cubin_path && path_len > 0 && path_len < 1000) {
        char sib[1100];
        memcpy(sib, train_cubin_path, (size_t)path_len);
        sib[path_len] = '\0';
        char* s1 = strrchr(sib, '\\');
        char* s2 = strrchr(sib, '/');
        char* sep = (s2 && (!s1 || s2 > s1)) ? s2 : s1;
        if (sep) {
            sep[1] = '\0';
            strncat(sib, "marrow_cuda_e4_ops.cubin", sizeof(sib) - strlen(sib) - 1);
            if (e4_try_load_cubin(sib) == 0) return;
        }
    }
    if (e4_try_load_cubin("build/marrow_cuda_e4_ops.cubin") == 0) return;
    (void)e4_try_load_cubin("../build/marrow_cuda_e4_ops.cubin");
}

static int32_t tr_load_fn(CUfunction* dst, const char* name) {
    return p_cuModuleGetFunction(dst, g_train.mod, name);
}

static int32_t tr_ensure_tmp(CUdeviceptr* ptr, size_t* cap, size_t need) {
    if (need == 0) return 0;
    if (*cap >= need && *ptr != 0) return 0;
    if (g_train.graph_capturing) return -20;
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
    p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, g_train.stream, params, NULL);
}

static int32_t tr_ensure_stream(void) {
    if (g_train.stream) return 0;
    int32_t rc = marrow_cuda_init();
    if (rc != 0) return rc;
    CUresult result = p_cuStreamCreate(&g_train.stream, CU_STREAM_NON_BLOCKING);
    if (result != 0) {
        log_cu_err("cuStreamCreate(train)", result);
        return -2;
    }
    return 0;
}

MARROW_API int32_t marrow_cuda_train_init(const char* cubin_path, uint64_t path_len) {
    if (g_train.ready) return 0;
    int32_t rc = tr_ensure_stream();
    if (rc != 0) return rc;
    if (!g_train.ws) {
        CUresult wcr = p_cuMemAlloc_v2(&g_train.ws, g_tr_ws_bytes);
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
    CUresult mr = p_cuModuleLoadData(&g_train.mod, data);
    free(data);
    if (mr != 0) {
        if (mr == 209) {
            int sm_maj = 0, sm_min = 0;
            if (p_cuDeviceGetAttribute) {
                p_cuDeviceGetAttribute(&sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_devs[g_active_dev_idx]);
                p_cuDeviceGetAttribute(&sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_devs[g_active_dev_idx]);
            }
            fprintf(stderr, "marrow_cuda: cubin/fatbin has no binary for this GPU (sm_%d%d). Rebuild with: uv run --no-project python tools/build_cuda_train.py --all --arch fatbin\n", sm_maj, sm_min);
        }
        log_cu_err("cuModuleLoadData(train)", mr);
        g_train.mod = NULL;
        return -8;
    }

    int32_t lr = 0;
    lr |= tr_load_fn(&g_train.fn_zero, "t_zero_f32");
    lr |= tr_load_fn(&g_train.fn_add, "t_add_f32");
    lr |= tr_load_fn(&g_train.fn_add_inplace, "t_add_inplace_f32");
    lr |= tr_load_fn(&g_train.fn_scale, "t_scale_f32");
    lr |= tr_load_fn(&g_train.fn_add_row_bias, "t_add_row_bias_f32");
    lr |= tr_load_fn(&g_train.fn_add_chan_bias, "t_add_chan_bias_f32");
    lr |= tr_load_fn(&g_train.fn_sum_rows, "t_sum_rows_f32");
    lr |= tr_load_fn(&g_train.fn_sum_nhw, "t_sum_nhw_f32");
    lr |= tr_load_fn(&g_train.fn_f32_to_f16, "t_f32_to_f16");
    lr |= tr_load_fn(&g_train.fn_f16_to_f32, "t_f16_to_f32");
    lr |= tr_load_fn(&g_train.fn_relu_fwd, "t_relu_fwd");
    lr |= tr_load_fn(&g_train.fn_relu_bwd, "t_relu_bwd");
    lr |= tr_load_fn(&g_train.fn_silu_fwd, "t_silu_fwd");
    lr |= tr_load_fn(&g_train.fn_silu_bwd, "t_silu_bwd");
    lr |= tr_load_fn(&g_train.fn_gelu_fwd, "t_gelu_fwd");
    lr |= tr_load_fn(&g_train.fn_gelu_bwd, "t_gelu_bwd");
    lr |= tr_load_fn(&g_train.fn_swiglu_fwd, "t_swiglu_fwd");
    lr |= tr_load_fn(&g_train.fn_swiglu_bwd, "t_swiglu_bwd");
    lr |= tr_load_fn(&g_train.fn_rmsnorm_fwd, "t_rmsnorm_fwd");
    lr |= tr_load_fn(&g_train.fn_rmsnorm_bwd_dx, "t_rmsnorm_bwd_dx");
    lr |= tr_load_fn(&g_train.fn_rmsnorm_bwd_dw, "t_rmsnorm_bwd_dw");
    lr |= tr_load_fn(&g_train.fn_layernorm_fwd, "t_layernorm_fwd");
    lr |= tr_load_fn(&g_train.fn_layernorm_bwd_dx, "t_layernorm_bwd_dx");
    lr |= tr_load_fn(&g_train.fn_layernorm_bwd_dwb, "t_layernorm_bwd_dwb");
    lr |= tr_load_fn(&g_train.fn_bn2d_fwd, "t_batchnorm2d_fwd");
    lr |= tr_load_fn(&g_train.fn_bn2d_bwd, "t_batchnorm2d_bwd");
    lr |= tr_load_fn(&g_train.fn_rope_fwd, "t_rope_fwd");
    lr |= tr_load_fn(&g_train.fn_rope_bwd, "t_rope_bwd");
    lr |= tr_load_fn(&g_train.fn_sdpa_fwd, "t_sdpa_fwd");
    if (p_cuModuleGetFunction(&g_train.fn_sdpa_fwd_tiled, g_train.mod, "t_sdpa_fwd_tiled") != 0) g_train.fn_sdpa_fwd_tiled = NULL;
    lr |= tr_load_fn(&g_train.fn_sdpa_bwd_delta, "t_sdpa_bwd_delta");
    lr |= tr_load_fn(&g_train.fn_sdpa_bwd_dq, "t_sdpa_bwd_dq");
    lr |= tr_load_fn(&g_train.fn_sdpa_bwd_dkv, "t_sdpa_bwd_dkv");
    lr |= tr_load_fn(&g_train.fn_qkv_split, "t_qkv_split_f32");
    lr |= tr_load_fn(&g_train.fn_qkv_merge, "t_qkv_merge_f32");
    lr |= tr_load_fn(&g_train.fn_im2col_nhwc, "t_im2col_nhwc_f32");
    lr |= tr_load_fn(&g_train.fn_col2im_nhwc, "t_col2im_nhwc_f32");
    lr |= tr_load_fn(&g_train.fn_nhwc_to_nchw_bias, "t_nhwc_to_nchw_bias_f32");
    lr |= tr_load_fn(&g_train.fn_nchw_to_nhwc, "t_nchw_to_nhwc_f32");
    lr |= tr_load_fn(&g_train.fn_gap_fwd, "t_global_avg_pool2d_fwd");
    lr |= tr_load_fn(&g_train.fn_gap_bwd, "t_global_avg_pool2d_bwd");
    lr |= tr_load_fn(&g_train.fn_emb_fwd, "t_embedding_fwd");
    lr |= tr_load_fn(&g_train.fn_emb_fwd_f16, "t_embedding_fwd_f16");
    lr |= tr_load_fn(&g_train.fn_emb_fwd_q8, "t_embedding_fwd_q8");
    lr |= tr_load_fn(&g_train.fn_emb_fwd_q4, "t_embedding_fwd_q4");
    lr |= tr_load_fn(&g_train.fn_bf16_to_f16, "t_bf16_to_f16");
    lr |= tr_load_fn(&g_train.fn_bf16_to_f32, "t_bf16_to_f32");
    lr |= tr_load_fn(&g_train.fn_emb_bwd, "t_embedding_bwd");
    lr |= tr_load_fn(&g_train.fn_ce_fwd_bwd, "t_cross_entropy_fwd_bwd");
    lr |= tr_load_fn(&g_train.fn_gnorm_sq_check, "t_grad_norm_sq_check_f32");
    lr |= tr_load_fn(&g_train.fn_gunscale_clip, "t_grad_unscale_clip_f32");
    lr |= tr_load_fn(&g_train.fn_adamw_step, "t_adamw_step_f32");
    lr |= tr_load_fn(&g_train.fn_adamw_step_cond, "t_adamw_step_cond_f32");
    lr |= tr_load_fn(&g_train.fn_im2col_from_nhwc, "t_im2col_from_nhwc_f32");
    lr |= tr_load_fn(&g_train.fn_col2im_to_nhwc, "t_col2im_to_nhwc_f32");
    lr |= tr_load_fn(&g_train.fn_bn2d_nhwc_fwd, "t_batchnorm2d_nhwc_fwd");
    lr |= tr_load_fn(&g_train.fn_bn2d_nhwc_bwd, "t_batchnorm2d_nhwc_bwd");
    lr |= tr_load_fn(&g_train.fn_bn_nhwc_fwd_stats, "t_bn_nhwc_fwd_stats");
    lr |= tr_load_fn(&g_train.fn_bn_nhwc_fwd_fin, "t_bn_nhwc_fwd_finalize");
    lr |= tr_load_fn(&g_train.fn_bn_nhwc_fwd_apply, "t_bn_nhwc_fwd_apply");
    lr |= tr_load_fn(&g_train.fn_bn_nhwc_bwd_stats, "t_bn_nhwc_bwd_stats");
    lr |= tr_load_fn(&g_train.fn_bn_nhwc_bwd_fin, "t_bn_nhwc_bwd_finalize");
    lr |= tr_load_fn(&g_train.fn_bn_nhwc_bwd_apply, "t_bn_nhwc_bwd_apply");
    lr |= tr_load_fn(&g_train.fn_gap_nhwc_fwd, "t_gap_nhwc_fwd");
    lr |= tr_load_fn(&g_train.fn_gap_nhwc_bwd, "t_gap_nhwc_bwd");
    lr |= tr_load_fn(&g_train.fn_kv_rope_append, "t_kv_rope_append_f32");
    lr |= tr_load_fn(&g_train.fn_kv_gqa_sdpa, "t_kv_gqa_sdpa_f32");
    lr |= tr_load_fn(&g_train.fn_gemv_f32, "t_gemv_f32");
    lr |= tr_load_fn(&g_train.fn_gemv_f16w, "t_gemv_f16w_f32");
    lr |= tr_load_fn(&g_train.fn_argmax_f32, "t_argmax_f32");
    lr |= tr_load_fn(&g_train.fn_argmax_s1, "t_argmax_f32_stage1");
    lr |= tr_load_fn(&g_train.fn_argmax_s2, "t_argmax_f32_stage2");
    lr |= tr_load_fn(&g_train.fn_sample_top_kp, "t_sample_top_k_top_p");
    lr |= tr_load_fn(&g_train.fn_f32_to_f16_v2, "t_f32_to_f16_vec2");
    lr |= tr_load_fn(&g_train.fn_deq_q8_f16_v4, "t_deq_q8_to_f16_vec4");
    lr |= tr_load_fn(&g_train.fn_deq_q4_f16_v8, "t_deq_q4_to_f16_vec8");
    lr |= tr_load_fn(&g_train.fn_deq_q8_f16_v16, "t_deq_q8_to_f16_v16");
    lr |= tr_load_fn(&g_train.fn_deq_q4_f16_v32, "t_deq_q4_to_f16_v32");
    lr |= tr_load_fn(&g_train.fn_gemm_q8, "t_gemm_q8_f32");
    if (p_cuModuleGetFunction(&g_train.fn_gemm_q8_w8a16, g_train.mod, "t_gemm_q8_w8a16_f32") != 0) g_train.fn_gemm_q8_w8a16 = NULL;
    lr |= tr_load_fn(&g_train.fn_gemm_q4, "t_gemm_q4_f32");
    lr |= tr_load_fn(&g_train.fn_deq_q8, "t_deq_q8_to_f32");
    lr |= tr_load_fn(&g_train.fn_deq_q4, "t_deq_q4_to_f32");
    lr |= tr_load_fn(&g_train.fn_kv_inc_pos, "t_kv_inc_pos");
    lr |= tr_load_fn(&g_train.fn_kv_step_chain, "t_kv_step_chain");
    lr |= tr_load_fn(&g_train.fn_kv_rope_devpos, "t_kv_rope_append_devpos_f32");
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_append_freq, g_train.mod, "t_kv_rope_append_freq_f32") != 0) g_train.fn_kv_rope_append_freq = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_devpos_freq, g_train.mod, "t_kv_rope_append_devpos_freq_f32") != 0) g_train.fn_kv_rope_devpos_freq = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_append_freq_f16, g_train.mod, "t_kv_rope_append_freq_f16") != 0) g_train.fn_kv_rope_append_freq_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_devpos_freq_f16, g_train.mod, "t_kv_rope_append_devpos_freq_f16") != 0) g_train.fn_kv_rope_devpos_freq_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_append_freq_i8, g_train.mod, "t_kv_rope_append_freq_i8") != 0) g_train.fn_kv_rope_append_freq_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_devpos_freq_i8, g_train.mod, "t_kv_rope_append_devpos_freq_i8") != 0) g_train.fn_kv_rope_devpos_freq_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_append_freq_q4, g_train.mod, "t_kv_rope_append_freq_q4_sym") != 0) g_train.fn_kv_rope_append_freq_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_rope_devpos_freq_q4, g_train.mod, "t_kv_rope_append_devpos_freq_q4_sym") != 0) g_train.fn_kv_rope_devpos_freq_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_gqa_sdpa_f16, g_train.mod, "t_kv_gqa_sdpa_f16") != 0) g_train.fn_kv_gqa_sdpa_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_sdpa_devpos_f16, g_train.mod, "t_kv_gqa_sdpa_devpos_f16") != 0) g_train.fn_kv_sdpa_devpos_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_decode128_f16, g_train.mod, "t_kv_decode128_f16") != 0) g_train.fn_kv_decode128_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_merge128_f16, g_train.mod, "t_kv_merge128_f16") != 0) g_train.fn_kv_merge128_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_gqa_sdpa_i8, g_train.mod, "t_kv_gqa_sdpa_i8") != 0) g_train.fn_kv_gqa_sdpa_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_gqa_sdpa_q4, g_train.mod, "t_kv_gqa_sdpa_q4_sym") != 0) g_train.fn_kv_gqa_sdpa_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_paged_rope_append, g_train.mod, "t_kv_paged_rope_append_f32") != 0) g_train.fn_kv_paged_rope_append = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_paged_gqa_sdpa, g_train.mod, "t_kv_paged_gqa_sdpa_f32") != 0) g_train.fn_kv_paged_gqa_sdpa = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_geglu_fwd, g_train.mod, "t_geglu_fwd_f32") != 0) g_train.fn_geglu_fwd = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_rmsnorm_unit_offset, g_train.mod, "t_rmsnorm_unit_offset_fwd") != 0) g_train.fn_rmsnorm_unit_offset = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_softcap_f32, g_train.mod, "t_softcap_f32") != 0) g_train.fn_softcap_f32 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_moe_topk_router, g_train.mod, "t_moe_topk_router_f32") != 0) g_train.fn_moe_topk_router = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_deq_fp8_f16, g_train.mod, "t_deq_fp8_f16") != 0) g_train.fn_deq_fp8_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_gemv_fp8_f32, g_train.mod, "t_gemv_fp8_f32") != 0) g_train.fn_gemv_fp8_f32 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_sdpa_devpos_i8, g_train.mod, "t_kv_gqa_sdpa_devpos_i8") != 0) g_train.fn_kv_sdpa_devpos_i8 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_sdpa_devpos_q4, g_train.mod, "t_kv_gqa_sdpa_devpos_q4_sym") != 0) g_train.fn_kv_sdpa_devpos_q4 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_flash_attn2, g_train.mod, "t_kv_flash_attn2_f32") != 0) g_train.fn_kv_flash_attn2 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_flash_attn2_f16, g_train.mod, "t_kv_flash_attn2_f16") != 0) g_train.fn_kv_flash_attn2_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_flash_attn2_halfout, g_train.mod, "t_kv_flash_attn2_halfout") != 0) g_train.fn_kv_flash_attn2_halfout = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_norm_cast, g_train.mod, "t_kv_norm_cast_f16") != 0) g_train.fn_kv_norm_cast = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_packed_norm_rope, g_train.mod, "t_kv_packed_norm_rope_f16") != 0) g_train.fn_kv_packed_norm_rope = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_norm_q16, g_train.mod, "t_kv_norm_rope_q16") != 0) g_train.fn_kv_norm_q16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_flash_q16, g_train.mod, "t_kv_flash_q16") != 0) g_train.fn_kv_flash_q16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_flash_q16_halfout, g_train.mod, "t_kv_flash_q16_halfout") != 0) g_train.fn_kv_flash_q16_halfout = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_flash_q16_full, g_train.mod, "t_kv_flash_q16_full") != 0) g_train.fn_kv_flash_q16_full = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_angles, g_train.mod, "t_kv_angles") != 0) g_train.fn_kv_angles = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_packed_angles, g_train.mod, "t_kv_packed_angles") != 0) g_train.fn_kv_packed_angles = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_gate_mma, g_train.mod, "t_kv_gate_mma_f16") != 0) g_train.fn_kv_gate_mma = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_qkv_mma, g_train.mod, "t_kv_qkv_mma_f16") != 0) g_train.fn_kv_qkv_mma = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_packed_swiglu, g_train.mod, "t_kv_packed_swiglu_f16") != 0) g_train.fn_kv_packed_swiglu = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_packed_swiglu_h16, g_train.mod, "t_kv_packed_swiglu_h16") != 0) g_train.fn_kv_packed_swiglu_h16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_packed_angles_h16, g_train.mod, "t_kv_packed_angles_h16") != 0) g_train.fn_kv_packed_angles_h16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_norm_rope_f16, g_train.mod, "t_kv_norm_rope_f16") != 0) g_train.fn_kv_norm_rope_f16 = NULL;
    if (p_cuModuleGetFunction(&g_train.fn_kv_norm_devpos_f16, g_train.mod, "t_kv_norm_devpos_f16") != 0) g_train.fn_kv_norm_devpos_f16 = NULL;
    e4_load_module(cubin_path, path_len);
    lr |= tr_load_fn(&g_train.fn_kv_sdpa_devpos, "t_kv_gqa_sdpa_devpos_f32");
    lr |= tr_load_fn(&g_train.fn_qkv_f32, "t_gemv_qkv_f32");
    lr |= tr_load_fn(&g_train.fn_qkv_f16w, "t_gemv_qkv_f16w_f32");
    lr |= tr_load_fn(&g_train.fn_qkv_q8, "t_gemv_qkv_q8_f32");
    lr |= tr_load_fn(&g_train.fn_qkv_q4, "t_gemv_qkv_q4_f32");
    lr |= tr_load_fn(&g_train.fn_swiglu_f32, "t_gemv_swiglu_f32");
    lr |= tr_load_fn(&g_train.fn_swiglu_f16w, "t_gemv_swiglu_f16w_f32");
    lr |= tr_load_fn(&g_train.fn_swiglu_q8, "t_gemv_swiglu_q8_f32");
    lr |= tr_load_fn(&g_train.fn_swiglu_q4, "t_gemv_swiglu_q4_f32");
    if (lr != 0) {
        fprintf(stderr, "marrow_cuda: failed loading one or more train kernel symbols\n");
        if (g_train.mod) { p_cuModuleUnload(g_train.mod); g_train.mod = NULL; }
        return -9;
    }
    g_train.ready = 1;
    return 0;
}

static void tr_pool_push(uint64_t ptr, uint64_t bytes, uint64_t base_ptr, uint64_t base_bytes, int32_t in_use) {
    if (g_train.pool_len >= g_train.pool_cap) {
        int32_t new_cap = (g_train.pool_cap == 0) ? TR_POOL_INIT_CAP : (g_train.pool_cap * 2);
        TrBlock* np = (TrBlock*)realloc(g_train.pool, (size_t)new_cap * sizeof(TrBlock));
        if (!np) return;
        g_train.pool = np;
        g_train.pool_cap = new_cap;
    }
    g_train.pool[g_train.pool_len].ptr = ptr;
    g_train.pool[g_train.pool_len].bytes = bytes;
    g_train.pool[g_train.pool_len].base_ptr = base_ptr;
    g_train.pool[g_train.pool_len].base_bytes = base_bytes;
    g_train.pool[g_train.pool_len].in_use = in_use;
    g_train.pool_len += 1;
}

static void dev_release_scratch(void);

static void tr_release_aux_buffers(void) {
    if (g_train.a16 != 0) { p_cuMemFree_v2(g_train.a16); g_train.a16 = 0; g_train.a16_bytes = 0; }
    if (g_train.b16 != 0) { p_cuMemFree_v2(g_train.b16); g_train.b16 = 0; g_train.b16_bytes = 0; }
    if (g_train.c16 != 0) { p_cuMemFree_v2(g_train.c16); g_train.c16 = 0; g_train.c16_bytes = 0; }
    if (g_train.bn_part != 0) { p_cuMemFree_v2(g_train.bn_part); g_train.bn_part = 0; g_train.bn_part_cap = 0; }
    dev_release_scratch();
}

static int32_t tr_pool_has_free_slab(void) {
    for (int32_t i = 0; i < g_train.pool_len; ++i) {
        if (!g_train.pool[i].in_use && g_train.pool[i].ptr == g_train.pool[i].base_ptr && g_train.pool[i].bytes == g_train.pool[i].base_bytes) {
            return 1;
        }
    }
    return 0;
}

static void tr_pool_flush_free_slabs(void) {
    if (g_train.graph_capturing) return;
    if (g_train.stream) p_cuStreamSynchronize(g_train.stream);
    if (g_train.pool_len > 0) {
        int32_t write_idx = 0;
        for (int32_t i = 0; i < g_train.pool_len; ++i) {
            uint64_t bp = g_train.pool[i].base_ptr;
            int32_t busy = 0;
            for (int32_t j = 0; j < g_train.pool_len; ++j) {
                if (g_train.pool[j].base_ptr == bp && g_train.pool[j].in_use) {
                    busy = 1;
                    break;
                }
            }
            if (busy) {
                g_train.pool[write_idx++] = g_train.pool[i];
            } else if (g_train.pool[i].ptr == bp) {
                p_cuMemFree_v2((CUdeviceptr)bp);
            }
        }
        g_train.pool_len = write_idx;
    }
    tr_release_aux_buffers();
}

MARROW_API void marrow_cuda_train_empty_cache(void) {
    if (g_train.graph_capturing) return;
    tr_pool_flush_free_slabs();
}

MARROW_API uint64_t marrow_cuda_train_pool_bytes(void) {
    uint64_t total = 0u;
    for (int32_t i = 0; i < g_train.pool_len; ++i) {
        if (g_train.pool[i].ptr == g_train.pool[i].base_ptr) {
            total += g_train.pool[i].base_bytes;
        }
    }
    return total;
}

MARROW_API int32_t marrow_cuda_train_alloc(uint64_t bytes, uint64_t* out_ptr) {
    if (!g_train.ready) {
        int32_t rc = marrow_cuda_init();
        if (rc != 0) return rc;
    }
    uint64_t need = (bytes == 0u) ? 256u : ((bytes + 255u) & ~((uint64_t)255u));
    int32_t best = -1;
    uint64_t best_sz = UINT64_MAX;
    for (int32_t i = 0; i < g_train.pool_len; ++i) {
        uint64_t bsz = g_train.pool[i].bytes;
        if (!g_train.pool[i].in_use && bsz >= need && bsz < best_sz) {
            /* Prevent a tiny tensor from splitting and pinning a huge free slab. */
            if (bsz <= need * 8u || bsz <= (4u * 1024u * 1024u)) {
                best = i;
                best_sz = bsz;
                if (best_sz == need) break;
            }
        }
    }
    if (best >= 0) {
        uint64_t ptr = g_train.pool[best].ptr;
        uint64_t bp = g_train.pool[best].base_ptr;
        uint64_t bb = g_train.pool[best].base_bytes;
        if (best_sz >= need * 2u && (best_sz - need) >= 4096u) {
            g_train.pool[best].bytes = need;
            g_train.pool[best].in_use = 1;
            tr_pool_push(ptr + need, best_sz - need, bp, bb, 0);
        } else {
            g_train.pool[best].in_use = 1;
        }
        tr_record_allocation(g_train.pool[best].bytes);
        *out_ptr = ptr;
        return 0;
    }
    if (g_train.graph_capturing) return -20;
    if (g_train.pool_len > 0 && p_cuMemGetInfo_v2 && tr_pool_has_free_slab()) {
        size_t free_vram = 0, total_vram = 0;
        if (p_cuMemGetInfo_v2(&free_vram, &total_vram) == 0) {
            if (free_vram < (size_t)need + (256u * 1024u * 1024u)) {
                tr_pool_flush_free_slabs();
            }
        }
    }
    CUdeviceptr dptr = 0;
    CUresult cr = p_cuMemAlloc_v2(&dptr, (size_t)need);
    if (cr != 0) {
        tr_pool_flush_free_slabs();
        cr = p_cuMemAlloc_v2(&dptr, (size_t)need);
    }
    if (cr != 0) { log_cu_err("cuMemAlloc_v2(train)", cr); return cr; }
    tr_pool_push((uint64_t)dptr, need, (uint64_t)dptr, need, 1);
    tr_record_allocation(need);
    *out_ptr = (uint64_t)dptr;
    return 0;
}

MARROW_API void marrow_cuda_train_free(uint64_t ptr) {
    if (ptr == 0) return;
    for (int32_t i = 0; i < g_train.pool_len; ++i) {
        if (g_train.pool[i].ptr == ptr) {
            if (g_train.pool[i].in_use) {
                g_train.pool[i].in_use = 0;
                if (g_train.live_allocs > 0) g_train.live_allocs -= 1u;
                g_train.live_bytes -= g_train.pool[i].bytes;
                // Coalesce adjacent free blocks sharing the same base slab.
                int32_t merged = 1;
                int32_t cur = i;
                while (merged) {
                    merged = 0;
                    uint64_t bp = g_train.pool[cur].base_ptr;
                    for (int32_t j = 0; j < g_train.pool_len; ++j) {
                        if (j == cur || g_train.pool[j].in_use || g_train.pool[j].base_ptr != bp) continue;
                        if (g_train.pool[cur].ptr + g_train.pool[cur].bytes == g_train.pool[j].ptr) {
                            g_train.pool[cur].bytes += g_train.pool[j].bytes;
                            g_train.pool[j] = g_train.pool[g_train.pool_len - 1];
                            g_train.pool_len -= 1;
                            if (cur == g_train.pool_len) cur = j;
                            merged = 1;
                            break;
                        }
                        if (g_train.pool[j].ptr + g_train.pool[j].bytes == g_train.pool[cur].ptr) {
                            g_train.pool[j].bytes += g_train.pool[cur].bytes;
                            g_train.pool[cur] = g_train.pool[g_train.pool_len - 1];
                            g_train.pool_len -= 1;
                            cur = (j == g_train.pool_len) ? cur : j;
                            merged = 1;
                            break;
                        }
                    }
                }
            }
            return;
        }
    }
    CUresult fr = p_cuMemFree_v2((CUdeviceptr)ptr);
    if (fr == 0 && g_train.live_allocs > 0) {
        g_train.live_allocs -= 1u;
    } else if (fr != 0) {
        log_cu_err("cuMemFree_v2(train)", fr);
    }
}

MARROW_API uint64_t marrow_cuda_train_live_allocs(void) {
    return g_train.live_allocs;
}

MARROW_API int32_t marrow_cuda_train_h2d_f32(uint64_t dst, const float* src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    CUresult cr = g_train.stream
        ? p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst, src, (size_t)numel * 4u, g_train.stream)
        : p_cuMemcpyHtoD_v2((CUdeviceptr)dst, src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("h2d_f32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_h2d_u32(uint64_t dst, const uint32_t* src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    CUresult cr = g_train.stream
        ? p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst, src, (size_t)numel * 4u, g_train.stream)
        : p_cuMemcpyHtoD_v2((CUdeviceptr)dst, src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("h2d_u32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_h2d_bytes(uint64_t dst, const uint8_t* src, uint64_t bytes) {
    if (bytes == 0 || !src) return 0;
    if (g_train.graph_capturing) return -21;
    CUresult cr = g_train.stream
        ? p_cuMemcpyHtoDAsync_v2((CUdeviceptr)dst, src, (size_t)bytes, g_train.stream)
        : p_cuMemcpyHtoD_v2((CUdeviceptr)dst, src, (size_t)bytes);
    if (cr != 0) log_cu_err("h2d_bytes", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2h_f32(float* dst, uint64_t src, uint64_t numel) {
    if (numel == 0 || !dst) return 0;
    if (g_train.stream) p_cuStreamSynchronize(g_train.stream);
    CUresult cr = p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("d2h_f32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2h_u32(uint32_t* dst, uint64_t src, uint64_t numel) {
    if (numel == 0 || !dst) return 0;
    if (g_train.stream) p_cuStreamSynchronize(g_train.stream);
    CUresult cr = p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, (size_t)numel * 4u);
    if (cr != 0) log_cu_err("d2h_u32", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2h_bytes(uint8_t* dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0 || !dst) return 0;
    if (g_train.graph_capturing) return -21;
    if (g_train.stream) p_cuStreamSynchronize(g_train.stream);
    CUresult cr = p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, (size_t)bytes);
    if (cr != 0) log_cu_err("d2h_bytes", cr);
    return cr;
}

MARROW_API int32_t marrow_cuda_train_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0 || dst == src) return 0;
    int32_t rc = tr_ensure_stream();
    if (rc != 0) return rc;
    if (!p_cuMemcpyDtoDAsync_v2) return -1;
    return p_cuMemcpyDtoDAsync_v2((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)bytes, g_train.stream);
}

MARROW_API int32_t marrow_cuda_train_sync(void) {
    if (g_train.graph_capturing) return -21;
    if (!g_train.stream) return 0;
    return p_cuStreamSynchronize(g_train.stream);
}

static int32_t marrow_cuda_train_graph_begin_impl(void) {
    int32_t rc = tr_ensure_stream();
    if (rc != 0) return rc;
    if (!p_cuStreamBeginCapture_v2 || !p_cuStreamEndCapture || !p_cuGraphInstantiateWithFlags || !p_cuGraphLaunch) return -10;
    if (g_train.graph_capturing) return -22;
    CUresult sr = p_cuStreamSynchronize(g_train.stream);
    if (sr != 0) return sr;
    CUresult cr = p_cuStreamBeginCapture_v2(g_train.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (cr != 0) return cr;
    g_train.graph_capturing = 1;
    return 0;
}

static int32_t marrow_cuda_train_graph_end_impl(uint64_t* out_exec) {
    if (!out_exec) return -1;
    *out_exec = 0u;
    if (!g_train.graph_capturing) return -23;
    g_train.graph_capturing = 0;
    CUgraph graph = NULL;
    CUresult cr = p_cuStreamEndCapture(g_train.stream, &graph);
    if (cr != 0) return cr;
    CUgraphExec exec = NULL;
    cr = p_cuGraphInstantiateWithFlags(&exec, graph, 0);
    p_cuGraphDestroy(graph);
    if (cr != 0) return cr;
    *out_exec = (uint64_t)(uintptr_t)exec;
    return 0;
}

static int32_t marrow_cuda_train_graph_launch_impl(uint64_t exec) {
    if (!exec) return -1;
    if (!g_train.stream) return -2;
    if (g_train.graph_capturing) return -22;
    return p_cuGraphLaunch((CUgraphExec)(uintptr_t)exec, g_train.stream);
}

static int32_t marrow_cuda_train_graph_destroy_impl(uint64_t exec) {
    if (!exec) return 0;
    return p_cuGraphExecDestroy((CUgraphExec)(uintptr_t)exec);
}

MARROW_API int32_t marrow_cuda_train_event_ms(uint64_t* out_ev) {
    CUevent ev = NULL;
    CUresult cr = p_cuEventCreate(&ev, CU_EVENT_DEFAULT);
    if (cr != 0) return cr;
    cr = p_cuEventRecord(ev, g_train.stream);
    if (cr != 0) {
        p_cuEventDestroy_v2(ev);
        return cr;
    }
    *out_ev = (uint64_t)(uintptr_t)ev;
    return 0;
}

MARROW_API void marrow_cuda_train_discard_event(uint64_t ev) {
    if (ev) p_cuEventDestroy_v2((CUevent)(uintptr_t)ev);
}

MARROW_API int32_t marrow_cuda_train_event_elapsed(uint64_t ev0, uint64_t ev1, double* out_ms) {
    CUevent e0 = (CUevent)(uintptr_t)ev0;
    CUevent e1 = (CUevent)(uintptr_t)ev1;
    CUresult cr = p_cuEventSynchronize(e1);
    float ms = 0.0f;
    if (cr == 0) cr = p_cuEventElapsedTime(&ms, e0, e1);
    p_cuEventDestroy_v2(e0);
    p_cuEventDestroy_v2(e1);
    if (out_ms) *out_ms = (double)ms;
    return cr;
}

typedef struct TrGemmDiskRecord {
    int32_t ta, tb, dt, out_dt, ct;
    uint64_t m, n, k;
    cublasLtMatmulAlgo_t algo;
} TrGemmDiskRecord;

typedef struct TrGemmDiskHeader {
    char magic[4];
    uint32_t version;
    uint32_t sm_key;
    uint32_t library_version;
    uint32_t algo_bytes;
    uint32_t ws_mb;
    uint32_t count;
} TrGemmDiskHeader;

#define TR_DISK_CACHE_MAX 1024
typedef struct {
    TrGemmDiskRecord cache[TR_DISK_CACHE_MAX];
    uint32_t cache_len;
    int cache_loaded;
    int cache_dirty;
    uint64_t cache_hits;
    uint32_t sm_key;
    uint32_t library_version;
    char cache_path[1024];
} MarrowGemmDiskCache;
static MarrowGemmDiskCache g_disk_devices[MARROW_CUDA_MAX_DEVICES];
#define g_disk (g_disk_devices[g_active_dev_idx])

static void tr_init_disk_cache_path(void) {
    const char* env_p = getenv("MARROW_CUBLASLT_CACHE");
    if (env_p && env_p[0]) {
        if (strcmp(env_p, "0") == 0) { g_disk.cache_path[0] = '\0'; return; }
        snprintf(g_disk.cache_path, sizeof(g_disk.cache_path), "%s", env_p);
        return;
    }
#ifdef _WIN32
    const char* lad = getenv("LOCALAPPDATA");
    if (lad && lad[0]) {
        char dirbuf[1000];
        snprintf(dirbuf, sizeof(dirbuf), "%s\\marrow", lad);
        CreateDirectoryA(dirbuf, NULL);
        snprintf(g_disk.cache_path, sizeof(g_disk.cache_path), "%s\\cublaslt_v2.bin", dirbuf);
        return;
    }
#else
    const char* home = getenv("HOME");
    if (home && home[0]) {
        char dirbuf[1000];
        snprintf(dirbuf, sizeof(dirbuf), "%s/.cache", home);
        mkdir(dirbuf, 0755);
        snprintf(dirbuf, sizeof(dirbuf), "%s/.cache/marrow", home);
        mkdir(dirbuf, 0755);
        snprintf(g_disk.cache_path, sizeof(g_disk.cache_path), "%s/cublaslt_v2.bin", dirbuf);
        return;
    }
#endif
    g_disk.cache_path[0] = '\0';
}

static volatile uint32_t g_disk_tmp_seq = 0u;
static void tr_save_disk_cache(void) {
    if (!g_disk.cache_dirty || !g_disk.cache_path[0]) return;
    char tmp_path[1088];
#ifdef _WIN32
    unsigned long pid = (unsigned long)GetCurrentProcessId();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    uint32_t seq = __atomic_add_fetch(&g_disk_tmp_seq, 1u, __ATOMIC_SEQ_CST);
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%lu.%u", g_disk.cache_path, pid, seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) return;
    FILE* f = fopen(tmp_path, "wb");
    if (!f) return;
    TrGemmDiskHeader hdr;
    memcpy(hdr.magic, "MLTC", 4);
    hdr.version = 2u;
    hdr.sm_key = g_disk.sm_key;
    hdr.library_version = g_disk.library_version;
    hdr.algo_bytes = (uint32_t)sizeof(cublasLtMatmulAlgo_t);
    hdr.ws_mb = (uint32_t)(g_tr_ws_bytes / (1024u * 1024u));
    hdr.count = g_disk.cache_len;
    int ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    if (ok && g_disk.cache_len > 0u) {
        ok = (fwrite(g_disk.cache, sizeof(TrGemmDiskRecord), (size_t)g_disk.cache_len, f) == (size_t)g_disk.cache_len);
    }
    if (fclose(f) != 0) ok = 0;
    if (!ok) {
        remove(tmp_path);
        return;
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp_path, g_disk.cache_path, MOVEFILE_REPLACE_EXISTING)) {
        remove(tmp_path);
        return;
    }
#else
    if (rename(tmp_path, g_disk.cache_path) != 0) {
        remove(tmp_path);
        return;
    }
#endif
    g_disk.cache_dirty = 0;
}

static void tr_load_disk_cache(void) {
    if (g_disk.cache_loaded) return;
    g_disk.cache_loaded = 1;
    int major = 0, minor = 0;
    if (!p_cublasLtGetVersion || !p_cuDeviceGetAttribute) return;
    if (p_cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_device) != 0 ||
        p_cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_device) != 0) return;
    g_disk.sm_key = (uint32_t)(major * 100 + minor);
    g_disk.library_version = (uint32_t)p_cublasLtGetVersion();
    tr_init_disk_cache_path();
    if (!g_disk.cache_path[0]) return;
    if (g_dev_count > 1) {
        size_t used = strlen(g_disk.cache_path);
        size_t remaining = sizeof(g_disk.cache_path) - used;
        int written = snprintf(g_disk.cache_path + used, remaining, ".gpu%d", g_active_dev_idx);
        if (written < 0 || (size_t)written >= remaining) {
            g_disk.cache_path[0] = '\0';
            return;
        }
    }
    FILE* f = fopen(g_disk.cache_path, "rb");
    if (!f) return;
    TrGemmDiskHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) == 1 &&
        memcmp(hdr.magic, "MLTC", 4) == 0 &&
        hdr.version == 2u &&
        hdr.sm_key == g_disk.sm_key &&
        hdr.library_version == g_disk.library_version &&
        hdr.algo_bytes == (uint32_t)sizeof(cublasLtMatmulAlgo_t) &&
        hdr.ws_mb == (uint32_t)(g_tr_ws_bytes / (1024u * 1024u)) &&
        hdr.count <= TR_DISK_CACHE_MAX) {
        size_t got = fread(g_disk.cache, sizeof(TrGemmDiskRecord), (size_t)hdr.count, f);
        if (got == (size_t)hdr.count) g_disk.cache_len = hdr.count;
    }
    fclose(f);
}

MARROW_API uint64_t marrow_cuda_train_get_disk_cache_hits(void) { return g_disk.cache_hits; }

static TrGemmCacheEntry* tr_get_gemm_entry(int32_t ta, int32_t tb, uint64_t m, uint64_t n, uint64_t k, int32_t dt, int32_t out_dt, int32_t ct) {
    if (!g_disk.cache_loaded) tr_load_disk_cache();
    g_train.gemm_clock += 1u;
    for (int32_t i = 0; i < TR_GEMM_CACHE_MAX; ++i) {
        TrGemmCacheEntry* e = &g_train.gemm_cache[i];
        if (e->valid && e->ta == ta && e->tb == tb && e->m == m && e->n == n && e->k == k && e->dt == dt && e->out_dt == out_dt && e->ct == ct) {
            e->last_used = g_train.gemm_clock;
            return e;
        }
    }
    int32_t slot = -1;
    uint64_t oldest_tick = UINT64_MAX;
    int32_t oldest_slot = 0;
    for (int32_t i = 0; i < TR_GEMM_CACHE_MAX; ++i) {
        if (!g_train.gemm_cache[i].valid) { slot = i; break; }
        if (g_train.gemm_cache[i].last_used < oldest_tick) {
            oldest_tick = g_train.gemm_cache[i].last_used;
            oldest_slot = i;
        }
    }
    if (slot < 0) {
        slot = oldest_slot;
        TrGemmCacheEntry* ev = &g_train.gemm_cache[slot];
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
    int found_disk = 0;
    cublasLtMatmulAlgo_t disk_algo;
    for (uint32_t di = 0u; di < g_disk.cache_len; ++di) {
        TrGemmDiskRecord* dr = &g_disk.cache[di];
        if (dr->ta == ta && dr->tb == tb && dr->dt == dt && dr->out_dt == out_dt && dr->ct == ct &&
            dr->m == m && dr->n == n && dr->k == k) {
            disk_algo = dr->algo;
            found_disk = 1;
            g_disk.cache_hits += 1u;
            break;
        }
    }
    cublasLtMatmulHeuristicResult_t hres;
    if (found_disk) {
        memset(&hres, 0, sizeof(hres));
        hres.algo = disk_algo;
    } else {
        p_cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_tr_ws_bytes;
        p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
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
        if (g_disk.cache_len < TR_DISK_CACHE_MAX) {
            TrGemmDiskRecord* nr = &g_disk.cache[g_disk.cache_len++];
            nr->ta = ta; nr->tb = tb; nr->dt = dt; nr->out_dt = out_dt; nr->ct = ct;
            nr->m = m; nr->n = n; nr->k = k; nr->algo = hres.algo;
            g_disk.cache_dirty = 1;
            tr_save_disk_cache();
        }
    }
    TrGemmCacheEntry* e = &g_train.gemm_cache[slot];
    e->valid = 1;
    e->ta = ta; e->tb = tb; e->dt = dt; e->out_dt = out_dt; e->ct = ct;
    e->m = m; e->n = n; e->k = k;
    e->last_used = g_train.gemm_clock;
    e->desc = desc; e->lb = lb; e->la = la; e->lc = lc;
    e->algo = hres.algo;
    return e;
}

MARROW_API void marrow_cuda_train_reset_prec_stats(void) { g_train.f16_hits = 0u; g_train.f32_hits = 0u; }
MARROW_API uint64_t marrow_cuda_train_get_f16_hits(void) { return g_train.f16_hits; }
MARROW_API uint64_t marrow_cuda_train_get_f32_hits(void) { return g_train.f32_hits; }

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
        if (tr_ensure_tmp(&g_train.a16, &g_train.a16_bytes, (size_t)na * 2u) == 0 &&
            tr_ensure_tmp(&g_train.b16, &g_train.b16_bytes, (size_t)nb * 2u) == 0) {
            /* Preferred: mixed FP16 inputs -> F32 output (supports beta != 0, skips f16_to_f32). */
            TrGemmCacheEntry* e16 = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
            if (e16) {
                void* pa[3] = { &d_a, &g_train.a16, &na };
                void* pb[3] = { &d_b, &g_train.b16, &nb };
                tr_launch_1d(g_train.fn_f32_to_f16, na, pa);
                tr_launch_1d(g_train.fn_f32_to_f16, nb, pb);
                cublasStatus_t st = p_cublasLtMatmul(
                    g_lt, e16->desc, &alpha,
                    (const void*)(uintptr_t)g_train.b16, e16->lb,
                    (const void*)(uintptr_t)g_train.a16, e16->la,
                    &beta,
                    (const void*)(uintptr_t)d_c, e16->lc,
                    (void*)(uintptr_t)d_c, e16->lc,
                    &e16->algo, (void*)(uintptr_t)g_train.ws, g_tr_ws_bytes, g_train.stream
                );
                if (st == 0) { g_train.f16_hits += 1u; return 0; }
            }
        }
        if (beta == 0.0f) {
            uint64_t nc = m * n;
            if (tr_ensure_tmp(&g_train.a16, &g_train.a16_bytes, (size_t)na * 2u) == 0 &&
                tr_ensure_tmp(&g_train.b16, &g_train.b16_bytes, (size_t)nb * 2u) == 0 &&
                tr_ensure_tmp(&g_train.c16, &g_train.c16_bytes, (size_t)nc * 2u) == 0) {
                TrGemmCacheEntry* e16 = tr_get_gemm_entry(trans_a, trans_b, m, n, k, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F);
                if (e16) {
                    void* pa[3] = { &d_a, &g_train.a16, &na };
                    void* pb[3] = { &d_b, &g_train.b16, &nb };
                    tr_launch_1d(g_train.fn_f32_to_f16, na, pa);
                    tr_launch_1d(g_train.fn_f32_to_f16, nb, pb);
                    cublasStatus_t st = p_cublasLtMatmul(
                        g_lt, e16->desc, &alpha,
                        (const void*)(uintptr_t)g_train.b16, e16->lb,
                        (const void*)(uintptr_t)g_train.a16, e16->la,
                        &beta,
                        (const void*)(uintptr_t)g_train.c16, e16->lc,
                        (void*)(uintptr_t)g_train.c16, e16->lc,
                        &e16->algo, (void*)(uintptr_t)g_train.ws, g_tr_ws_bytes, g_train.stream
                    );
                    if (st == 0) {
                        void* pc[3] = { &g_train.c16, &d_c, &nc };
                        tr_launch_1d(g_train.fn_f16_to_f32, nc, pc);
                        g_train.f16_hits += 1u;
                        return 0;
                    }
                }
            }
        }
    }
    g_train.f32_hits += 1u;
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
        &e->algo, (void*)(uintptr_t)g_train.ws, g_tr_ws_bytes, g_train.stream
    );
}

MARROW_API void marrow_cuda_train_zero(uint64_t out, uint64_t n) {
    void* p[2] = { &out, &n };
    tr_launch_1d(g_train.fn_zero, n, p);
}

MARROW_API void marrow_cuda_train_add(uint64_t a, uint64_t b, uint64_t out, uint64_t n) {
    void* p[4] = { &a, &b, &out, &n };
    tr_launch_1d(g_train.fn_add, n, p);
}

MARROW_API void marrow_cuda_train_add_inplace(uint64_t dst, uint64_t src, uint64_t n) {
    void* p[3] = { &dst, &src, &n };
    tr_launch_1d(g_train.fn_add_inplace, n, p);
}

MARROW_API void marrow_cuda_train_scale(uint64_t inp, uint64_t out, float s, uint64_t n) {
    void* p[4] = { &inp, &out, &s, &n };
    tr_launch_1d(g_train.fn_scale, n, p);
}

MARROW_API void marrow_cuda_train_add_row_bias(uint64_t out, uint64_t bias, uint64_t rows, uint64_t cols) {
    void* p[4] = { &out, &bias, &rows, &cols };
    tr_launch_1d(g_train.fn_add_row_bias, rows * cols, p);
}

MARROW_API void marrow_cuda_train_add_chan_bias(uint64_t out, uint64_t bias, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &out, &bias, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_add_chan_bias, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_sum_rows(uint64_t inp, uint64_t out, uint64_t rows, uint64_t cols) {
    void* p[4] = { &inp, &out, &rows, &cols };
    tr_launch_1d(g_train.fn_sum_rows, cols, p);
}

MARROW_API void marrow_cuda_train_sum_nhw(uint64_t inp, uint64_t out, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &inp, &out, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_sum_nhw, ch, p);
}

MARROW_API void marrow_cuda_train_relu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    void* p[3] = { &x, &y, &n };
    tr_launch_1d(g_train.fn_relu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_relu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    void* p[4] = { &dy, &x, &dx, &n };
    tr_launch_1d(g_train.fn_relu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_silu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    void* p[3] = { &x, &y, &n };
    tr_launch_1d(g_train.fn_silu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_silu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    void* p[4] = { &dy, &x, &dx, &n };
    tr_launch_1d(g_train.fn_silu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_gelu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    void* p[3] = { &x, &y, &n };
    tr_launch_1d(g_train.fn_gelu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_gelu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    void* p[4] = { &dy, &x, &dx, &n };
    tr_launch_1d(g_train.fn_gelu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_swiglu_fwd(uint64_t gate, uint64_t up, uint64_t out, uint64_t n) {
    void* p[4] = { &gate, &up, &out, &n };
    tr_launch_1d(g_train.fn_swiglu_fwd, n, p);
}

MARROW_API void marrow_cuda_train_swiglu_bwd(uint64_t dout, uint64_t gate, uint64_t up, uint64_t d_gate, uint64_t d_up, uint64_t n) {
    void* p[6] = { &dout, &gate, &up, &d_gate, &d_up, &n };
    tr_launch_1d(g_train.fn_swiglu_bwd, n, p);
}

MARROW_API void marrow_cuda_train_rmsnorm_fwd(uint64_t x, uint64_t w, uint64_t y, uint64_t rstd, uint64_t rows, uint64_t cols, float eps) {
    void* p[7] = { &x, &w, &y, &rstd, &rows, &cols, &eps };
    p_cuLaunchKernel(g_train.fn_rmsnorm_fwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_rmsnorm_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t rstd, uint64_t dx, uint64_t dw, uint64_t rows, uint64_t cols) {
    void* p1[7] = { &dy, &x, &w, &rstd, &dx, &rows, &cols };
    p_cuLaunchKernel(g_train.fn_rmsnorm_bwd_dx, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_train.stream, p1, NULL);
    void* p2[6] = { &dy, &x, &rstd, &dw, &rows, &cols };
    if (cols > 0u && rows > 0u) {
        unsigned int gx = (unsigned int)((cols + 31u) / 32u);
        unsigned int gy = (unsigned int)((rows + 31u) / 32u);
        if (gy > 64u) gy = 64u;
        if (gy == 0u) gy = 1u;
        p_cuLaunchKernel(g_train.fn_rmsnorm_bwd_dw, gx, gy, 1, 32, 8, 1, 0, g_train.stream, p2, NULL);
    }
}

MARROW_API void marrow_cuda_train_layernorm_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t y, uint64_t mean_out, uint64_t rstd_out, uint64_t rows, uint64_t cols, float eps) {
    void* p[9] = { &x, &w, &b, &y, &mean_out, &rstd_out, &rows, &cols, &eps };
    p_cuLaunchKernel(g_train.fn_layernorm_fwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_layernorm_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t mean_in, uint64_t rstd_in, uint64_t dx, uint64_t dw, uint64_t db, uint64_t rows, uint64_t cols) {
    void* p1[8] = { &dy, &x, &w, &mean_in, &rstd_in, &dx, &rows, &cols };
    p_cuLaunchKernel(g_train.fn_layernorm_bwd_dx, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_train.stream, p1, NULL);
    void* p2[8] = { &dy, &x, &mean_in, &rstd_in, &dw, &db, &rows, &cols };
    tr_launch_1d(g_train.fn_layernorm_bwd_dwb, cols, p2);
}

MARROW_API void marrow_cuda_train_bn2d_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t rmean, uint64_t rvar, uint64_t y, uint64_t smean, uint64_t srstd, uint64_t batch, uint64_t ch, uint64_t hw, float eps, float momentum, int32_t training) {
    void* p[14] = { &x, &w, &b, &rmean, &rvar, &y, &smean, &srstd, &batch, &ch, &hw, &eps, &momentum, &training };
    p_cuLaunchKernel(g_train.fn_bn2d_fwd, (unsigned int)ch, 1, 1, 256, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_bn2d_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t smean, uint64_t srstd, uint64_t dx, uint64_t dw, uint64_t db, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[11] = { &dy, &x, &w, &smean, &srstd, &dx, &dw, &db, &batch, &ch, &hw };
    p_cuLaunchKernel(g_train.fn_bn2d_bwd, (unsigned int)ch, 1, 1, 256, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_rope_fwd(uint64_t x, uint64_t y, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    uint64_t half = head_dim >> 1;
    if (half == 0u || total_rows == 0u) return;
    void* p[6] = { &x, &y, &total_rows, &seq_len, &head_dim, &theta };
    tr_launch_1d(g_train.fn_rope_fwd, total_rows * half, p);
}

MARROW_API void marrow_cuda_train_rope_bwd(uint64_t dy, uint64_t dx, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    uint64_t half = head_dim >> 1;
    if (half == 0u || total_rows == 0u) return;
    void* p[6] = { &dy, &dx, &total_rows, &seq_len, &head_dim, &theta };
    tr_launch_1d(g_train.fn_rope_bwd, total_rows * half, p);
}

MARROW_API void marrow_cuda_train_sdpa_fwd_win(uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim, int32_t is_causal, float scale, uint64_t window_size) {
    void* p[14] = { &q, &k, &v, &out, &lse, &batch, &heads, &kv_heads, &seq_q, &seq_k, &head_dim, &is_causal, &scale, &window_size };
    if (g_train.fn_sdpa_fwd_tiled && head_dim <= 128u && seq_q >= 8u && seq_k >= 8u) {
        unsigned int q_tiles = (unsigned int)((seq_q + 15u) / 16u);
        unsigned int bh = (unsigned int)(batch * heads);
        p_cuLaunchKernel(g_train.fn_sdpa_fwd_tiled, q_tiles, bh, 1, 512, 1, 1, 0, g_train.stream, p, NULL);
        return;
    }
    uint64_t q_rows = batch * heads * seq_q;
    p_cuLaunchKernel(g_train.fn_sdpa_fwd, (unsigned int)q_rows, 1, 1, 64, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_sdpa_fwd(uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim, int32_t is_causal, float scale) {
    marrow_cuda_train_sdpa_fwd_win(q, k, v, out, lse, batch, heads, kv_heads, seq_q, seq_k, head_dim, is_causal, scale, 0u);
}

MARROW_API void marrow_cuda_train_sdpa_bwd_win(uint64_t dout, uint64_t out, uint64_t q, uint64_t k, uint64_t v, uint64_t lse, uint64_t delta, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim, int32_t is_causal, float scale, uint64_t window_size) {
    uint64_t q_rows = batch * heads * seq_q;
    uint64_t kv_rows = batch * kv_heads * seq_k;
    void* pd[5] = { &dout, &out, &delta, &q_rows, &head_dim };
    tr_launch_1d(g_train.fn_sdpa_bwd_delta, q_rows, pd);
    void* pq2[16] = { &dout, &q, &k, &v, &lse, &delta, &dq, &batch, &heads, &kv_heads, &seq_q, &seq_k, &head_dim, &is_causal, &scale, &window_size };
    p_cuLaunchKernel(g_train.fn_sdpa_bwd_dq, (unsigned int)q_rows, 1, 1, 64, 1, 1, 0, g_train.stream, pq2, NULL);
    void* pkv[17] = { &dout, &q, &k, &v, &lse, &delta, &dk, &dv, &batch, &heads, &kv_heads, &seq_q, &seq_k, &head_dim, &is_causal, &scale, &window_size };
    p_cuLaunchKernel(g_train.fn_sdpa_bwd_dkv, (unsigned int)kv_rows, 1, 1, 64, 1, 1, 0, g_train.stream, pkv, NULL);
}

MARROW_API void marrow_cuda_train_sdpa_bwd(uint64_t dout, uint64_t out, uint64_t q, uint64_t k, uint64_t v, uint64_t lse, uint64_t delta, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim, int32_t is_causal, float scale) {
    marrow_cuda_train_sdpa_bwd_win(dout, out, q, k, v, lse, delta, dq, dk, dv, batch, heads, kv_heads, seq_q, seq_k, head_dim, is_causal, scale, 0u);
}

MARROW_API void marrow_cuda_train_qkv_split(uint64_t inp, uint64_t out, uint64_t batch, uint64_t seq_len, uint64_t heads, uint64_t head_dim) {
    void* p[6] = { &inp, &out, &batch, &seq_len, &heads, &head_dim };
    tr_launch_1d(g_train.fn_qkv_split, batch * seq_len * heads * head_dim, p);
}

MARROW_API void marrow_cuda_train_qkv_merge(uint64_t inp, uint64_t out, uint64_t batch, uint64_t seq_len, uint64_t heads, uint64_t head_dim) {
    void* p[6] = { &inp, &out, &batch, &seq_len, &heads, &head_dim };
    tr_launch_1d(g_train.fn_qkv_merge, batch * seq_len * heads * head_dim, p);
}

MARROW_API void marrow_cuda_train_im2col_nhwc(uint64_t inp, uint64_t col, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    void* p[14] = { &inp, &col, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_train.fn_im2col_nhwc, batch * h_out * w_out * c_in * kh * kw, p);
}

MARROW_API void marrow_cuda_train_col2im_nhwc(uint64_t col, uint64_t dx, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    uint64_t dx_n = batch * c_in * h_in * w_in;
    marrow_cuda_train_zero(dx, dx_n);
    void* p[14] = { &col, &dx, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_train.fn_col2im_nhwc, batch * h_out * w_out * c_in * kh * kw, p);
}

MARROW_API void marrow_cuda_train_nhwc_to_nchw_bias(uint64_t inp, uint64_t bias, int32_t has_bias, uint64_t out, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[7] = { &inp, &bias, &has_bias, &out, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_nhwc_to_nchw_bias, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_nchw_to_nhwc(uint64_t inp, uint64_t out, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &inp, &out, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_nchw_to_nhwc, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_gap_fwd(uint64_t x, uint64_t y, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &x, &y, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_gap_fwd, batch * ch, p);
}

MARROW_API void marrow_cuda_train_gap_bwd(uint64_t dy, uint64_t dx, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &dy, &dx, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_gap_bwd, batch * ch * hw, p);
}

MARROW_API void marrow_cuda_train_emb_fwd(uint64_t weight, uint64_t ids, uint64_t out, uint64_t n_ids, uint64_t dim) {
    void* p[5] = { &weight, &ids, &out, &n_ids, &dim };
    tr_launch_1d(g_train.fn_emb_fwd, n_ids * dim, p);
}

MARROW_API void marrow_cuda_train_emb_bwd(uint64_t dout, uint64_t ids, uint64_t dweight, uint64_t n_ids, uint64_t dim) {
    void* p[5] = { &dout, &ids, &dweight, &n_ids, &dim };
    tr_launch_1d(g_train.fn_emb_bwd, n_ids * dim, p);
}

MARROW_API void marrow_cuda_train_ce_fwd_bwd(uint64_t logits, uint64_t targets, uint64_t dlogits, uint64_t loss_out, uint64_t rows, uint64_t vocab, float loss_scale) {
    uint64_t one = 1u;
    marrow_cuda_train_zero(loss_out, one);
    void* p[7] = { &logits, &targets, &dlogits, &loss_out, &rows, &vocab, &loss_scale };
    p_cuLaunchKernel(g_train.fn_ce_fwd_bwd, (unsigned int)rows, 1, 1, 256, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_grad_norm_sq_check(uint64_t g, uint64_t norm_sq, uint64_t found_inf, uint64_t n) {
    if (n == 0) return;
    unsigned int blocks = (unsigned int)((n + 255u) / 256u);
    if (blocks > 128u) blocks = 128u;
    void* p[4] = { &g, &norm_sq, &found_inf, &n };
    p_cuLaunchKernel(g_train.fn_gnorm_sq_check, blocks, 1, 1, 256, 1, 1, 0, g_train.stream, p, NULL);
}

MARROW_API void marrow_cuda_train_grad_unscale_clip(uint64_t g, float scale, uint64_t n) {
    void* p[3] = { &g, &scale, &n };
    tr_launch_1d(g_train.fn_gunscale_clip, n, p);
}

MARROW_API void marrow_cuda_train_adamw_step(uint64_t p, uint64_t g, uint64_t m, uint64_t v, uint64_t n, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2) {
    void* params[12] = { &p, &g, &m, &v, &n, &lr, &beta1, &beta2, &eps, &wd, &bc1, &bc2 };
    tr_launch_1d(g_train.fn_adamw_step, n, params);
}

MARROW_API void marrow_cuda_train_adamw_step_cond(uint64_t p, uint64_t g, uint64_t m, uint64_t v, uint64_t found_inf, uint64_t n, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2) {
    void* params[13] = { &p, &g, &m, &v, &found_inf, &n, &lr, &beta1, &beta2, &eps, &wd, &bc1, &bc2 };
    tr_launch_1d(g_train.fn_adamw_step_cond, n, params);
}

MARROW_API void marrow_cuda_train_im2col_from_nhwc(uint64_t inp, uint64_t col, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    void* p[14] = { &inp, &col, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_train.fn_im2col_from_nhwc, batch * h_out * w_out * c_in * kh * kw, p);
}

MARROW_API void marrow_cuda_train_col2im_to_nhwc(uint64_t col, uint64_t dx, uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in, uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    void* p[14] = { &col, &dx, &batch, &c_in, &h_in, &w_in, &kh, &kw, &h_out, &w_out, &sh, &sw, &ph, &pw };
    tr_launch_1d(g_train.fn_col2im_to_nhwc, batch * h_in * w_in * c_in, p);
}

MARROW_API void marrow_cuda_train_bn2d_nhwc_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t rmean, uint64_t rvar, uint64_t y, uint64_t smean, uint64_t srstd, uint64_t batch, uint64_t ch, uint64_t hw, float eps, float momentum, int32_t training) {
    if (ch == 0 || hw == 0 || batch == 0) return;
    unsigned int c_tiles = (unsigned int)((ch + 31u) / 32u);
    uint64_t m_total = batch * hw;
    uint32_t splits = (m_total >= 1024u) ? 32u : ((m_total >= 256u) ? 8u : 1u);
    size_t part_floats = (size_t)c_tiles * (size_t)splits * 32u;
    size_t need = (part_floats * 3u + (size_t)ch * 2u) * sizeof(float);
    if (tr_ensure_tmp(&g_train.bn_part, &g_train.bn_part_cap, need) != 0) return;
    uint64_t p_mean = (uint64_t)g_train.bn_part;
    uint64_t p_m2 = p_mean + part_floats * sizeof(float);
    uint64_t p_cnt = p_m2 + part_floats * sizeof(float);
    uint64_t d_scale = p_cnt + part_floats * sizeof(float);
    uint64_t d_shift = d_scale + (size_t)ch * sizeof(float);
    if (training != 0) {
        void* p1[7] = { &x, &p_mean, &p_m2, &p_cnt, &m_total, &ch, &splits };
        p_cuLaunchKernel(g_train.fn_bn_nhwc_fwd_stats, c_tiles, splits, 1, 256, 1, 1, 0, g_train.stream, p1, NULL);
    }
    void* p2[17] = { &p_mean, &p_m2, &p_cnt, &rmean, &rvar, &smean, &srstd, &w, &b, &d_scale, &d_shift, &m_total, &ch, &splits, &eps, &momentum, &training };
    p_cuLaunchKernel(g_train.fn_bn_nhwc_fwd_fin, c_tiles, 1, 1, 32, 1, 1, 0, g_train.stream, p2, NULL);
    uint64_t total = m_total * ch;
    uint32_t ch_u = (uint32_t)ch;
    void* p3[6] = { &x, &d_scale, &d_shift, &y, &total, &ch_u };
    tr_launch_1d(g_train.fn_bn_nhwc_fwd_apply, total, p3);
}

MARROW_API void marrow_cuda_train_bn2d_nhwc_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t smean, uint64_t srstd, uint64_t dx, uint64_t dw, uint64_t db, uint64_t batch, uint64_t ch, uint64_t hw) {
    if (ch == 0 || hw == 0 || batch == 0) return;
    unsigned int c_tiles = (unsigned int)((ch + 31u) / 32u);
    uint64_t m_total = batch * hw;
    uint32_t splits = (m_total >= 1024u) ? 32u : ((m_total >= 256u) ? 8u : 1u);
    size_t part_floats = (size_t)c_tiles * (size_t)splits * 32u;
    size_t need = (part_floats * 2u + (size_t)ch * 2u) * sizeof(float);
    if (tr_ensure_tmp(&g_train.bn_part, &g_train.bn_part_cap, need) != 0) return;
    uint64_t p_s1 = (uint64_t)g_train.bn_part;
    uint64_t p_s2 = p_s1 + part_floats * sizeof(float);
    uint64_t d_sum1 = p_s2 + part_floats * sizeof(float);
    uint64_t d_sum2 = d_sum1 + (size_t)ch * sizeof(float);
    void* p1[9] = { &dy, &x, &smean, &srstd, &p_s1, &p_s2, &m_total, &ch, &splits };
    p_cuLaunchKernel(g_train.fn_bn_nhwc_bwd_stats, c_tiles, splits, 1, 256, 1, 1, 0, g_train.stream, p1, NULL);
    void* p2[8] = { &p_s1, &p_s2, &dw, &db, &d_sum1, &d_sum2, &ch, &splits };
    p_cuLaunchKernel(g_train.fn_bn_nhwc_bwd_fin, c_tiles, 1, 1, 32, 1, 1, 0, g_train.stream, p2, NULL);
    uint64_t total = m_total * ch;
    uint32_t ch_u = (uint32_t)ch;
    float inv_m = 1.0f / (float)m_total;
    void* p3[11] = { &dy, &x, &w, &smean, &srstd, &d_sum1, &d_sum2, &dx, &total, &ch_u, &inv_m };
    tr_launch_1d(g_train.fn_bn_nhwc_bwd_apply, total, p3);
}

MARROW_API void marrow_cuda_train_gap_nhwc_fwd(uint64_t x, uint64_t y, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &x, &y, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_gap_nhwc_fwd, batch * ch, p);
}

MARROW_API void marrow_cuda_train_gap_nhwc_bwd(uint64_t dy, uint64_t dx, uint64_t batch, uint64_t ch, uint64_t hw) {
    void* p[5] = { &dy, &dx, &batch, &ch, &hw };
    tr_launch_1d(g_train.fn_gap_nhwc_bwd, batch * ch * hw, p);
}

#include "cudnn_train.h"
#include "cuda_kv_decode.h"
#include "cuda_kv_paged.h"
#include "cuda_device_ops.h"
