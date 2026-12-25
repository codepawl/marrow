/*
 * Dynamic CUDA Driver API + cublasLt shim for marrow_cuda (zero hardcoded user paths).
 * Windows uses LoadLibraryA/GetProcAddress directly (no <windows.h> needed).
 * Linux uses dlopen/dlsym.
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
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#define CUBLASLT_MATMUL_DESC_TRANSA 3
#define CUBLASLT_MATMUL_DESC_TRANSB 4
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES 1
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

static void* load_cublas_lt(void) {
#ifdef _WIN32
    const char* cuda_path = getenv("CUDA_PATH");
    if (cuda_path && cuda_path[0]) {
        char path_buf[512];
        snprintf(path_buf, sizeof(path_buf), "%s\\bin\\x64\\cublasLt64_13.dll", cuda_path);
        void* mod = shim_dlopen(path_buf);
        if (mod) return mod;
        snprintf(path_buf, sizeof(path_buf), "%s\\bin\\cublasLt64_13.dll", cuda_path);
        mod = shim_dlopen(path_buf);
        if (mod) return mod;
    }
    void* mod = shim_dlopen("cublasLt64_13.dll");
    if (mod) return mod;
    return shim_dlopen("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.5\\bin\\x64\\cublasLt64_13.dll");
#else
    void* mod = shim_dlopen("libcublasLt.so");
    if (mod) return mod;
    return shim_dlopen("libcublasLt.so.13");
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
    if (cr != 0) return cr;
    *out_event = (uint64_t)(uintptr_t)ev;
    return 0;
}

MARROW_API int32_t marrow_cuda_event_destroy(uint64_t ev) {
    if (!ev) return 0;
    return p_cuEventDestroy_v2((CUevent)(uintptr_t)ev);
}

MARROW_API int32_t marrow_cuda_event_record(uint64_t ev, uint64_t stream) {
    return p_cuEventRecord((CUevent)(uintptr_t)ev, (CUstream)(uintptr_t)stream);
}

MARROW_API int32_t marrow_cuda_stream_wait_event(uint64_t stream, uint64_t ev) {
    return p_cuStreamWaitEvent((CUstream)(uintptr_t)stream, (CUevent)(uintptr_t)ev, 0);
}

MARROW_API int32_t marrow_cuda_event_query(uint64_t ev) {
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
