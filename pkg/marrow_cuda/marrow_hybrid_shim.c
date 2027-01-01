/*
 * Native marrow Hybrid Gated DeltaNet + partial-RoPE gated attention (q8_0 KV) engine shim.
 * Supports batched small-m (m=2..8) dp4a GEMM, hybrid CPU+GPU MoE routing (direct GGML AVX2/scalar),
 * and MTP draft-head speculative decoding with true recurrent DeltaNet snapshot/rollback.
 */
#ifdef MARROW_HYBRID_EMBEDDED
#define MH_API static
#if defined(_WIN32)
#define MH_WINCALL __stdcall
#define MH_GENERIC_READ 0x80000000u
#define MH_FILE_SHARE_READ 0x00000001u
#define MH_OPEN_EXISTING 3u
#define MH_FILE_ATTRIBUTE_NORMAL 0x00000080u
#define MH_FILE_FLAG_SEQUENTIAL_SCAN 0x08000000u
#define MH_PAGE_READONLY 0x02u
#define MH_FILE_MAP_READ 0x0004u
#define MH_INVALID_HANDLE ((void*)(intptr_t)-1)
extern void* MH_WINCALL CreateFileA(const char* path, uint32_t access, uint32_t share, void* sec, uint32_t disp, uint32_t flags, void* tmpl);
extern int MH_WINCALL GetFileSizeEx(void* file, int64_t* out_size);
extern void* MH_WINCALL CreateFileMappingA(void* file, void* sec, uint32_t prot, uint32_t max_hi, uint32_t max_lo, const char* name);
extern void* MH_WINCALL MapViewOfFile(void* map, uint32_t access, uint32_t off_hi, uint32_t off_lo, size_t bytes);
extern int MH_WINCALL UnmapViewOfFile(const void* base);
extern int MH_WINCALL CloseHandle(void* handle);
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#define MH_API __declspec(dllexport)
#else
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define MH_API __attribute__((visibility("default")))
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "marrow_cpu_moe.h"

typedef int MhCUresult;
typedef int MhCUdevice;
typedef void* MhCUcontext;
typedef void* MhCUmodule;
typedef void* MhCUfunction;
typedef void* MhCUstream;
typedef uint64_t MhCUdeviceptr;

typedef int MhLtStatus;
typedef void* MhLtHandle;
typedef void* MhLtMatmulDesc;
typedef void* MhLtMatrixLayout;
typedef struct { uint64_t data[8]; } MhLtMatmulAlgo;
typedef struct { MhLtMatmulAlgo algo; size_t workspaceSize; int32_t state; float wavesCount; int32_t reserved[4]; } MhLtHeuristicResult;
typedef void* MhLtPreference;

#define MH_CUDA_R_16F 2
#define MH_CUDA_R_32F 0
#define MH_COMPUTE_32F 68
#define MH_OP_N 0
#define MH_OP_T 1
#define MH_DESC_TRANSA 3
#define MH_DESC_TRANSB 4
#define MH_PREF_MAX_WS 1
#define MH_ARGMAX_PARTS 128
#define MH_BATCH_DP4A_MAX 8

typedef MhCUresult (*mh_fn_cuInit_t)(unsigned int);
typedef MhCUresult (*mh_fn_cuDeviceGet_t)(MhCUdevice*, int);
typedef MhCUresult (*mh_fn_cuPrimaryRetain_t)(MhCUcontext*, MhCUdevice);
typedef MhCUresult (*mh_fn_cuPrimaryRelease_t)(MhCUdevice);
typedef MhCUresult (*mh_fn_cuCtxSetCurrent_t)(MhCUcontext);
typedef MhCUresult (*mh_fn_cuModuleLoad_t)(MhCUmodule*, const char*);
typedef MhCUresult (*mh_fn_cuModuleUnload_t)(MhCUmodule);
typedef MhCUresult (*mh_fn_cuModuleGetFunction_t)(MhCUfunction*, MhCUmodule, const char*);
typedef MhCUresult (*mh_fn_cuMemAlloc_t)(MhCUdeviceptr*, size_t);
typedef MhCUresult (*mh_fn_cuMemFree_t)(MhCUdeviceptr);
typedef MhCUresult (*mh_fn_cuMemcpyHtoD_t)(MhCUdeviceptr, const void*, size_t);
typedef MhCUresult (*mh_fn_cuMemcpyDtoH_t)(void*, MhCUdeviceptr, size_t);
typedef MhCUresult (*mh_fn_cuMemcpyDtoD_t)(MhCUdeviceptr, MhCUdeviceptr, size_t);
typedef MhCUresult (*mh_fn_cuMemcpyDtoDAsync_t)(MhCUdeviceptr, MhCUdeviceptr, size_t, MhCUstream);
typedef MhCUresult (*mh_fn_cuMemsetD8_t)(MhCUdeviceptr, unsigned char, size_t);
typedef MhCUresult (*mh_fn_cuLaunchKernel_t)(MhCUfunction, unsigned int, unsigned int, unsigned int,
                                             unsigned int, unsigned int, unsigned int,
                                             unsigned int, MhCUstream, void**, void**);
typedef MhCUresult (*mh_fn_cuStreamSynchronize_t)(MhCUstream);
typedef MhCUresult (*mh_fn_cuStreamCreate_t)(MhCUstream*, unsigned int);
typedef MhCUresult (*mh_fn_cuStreamDestroy_t)(MhCUstream);
typedef MhCUresult (*mh_fn_cuMemHostAlloc_t)(void**, size_t, unsigned int);
typedef MhCUresult (*mh_fn_cuMemFreeHost_t)(void*);
typedef MhCUresult (*mh_fn_cuMemcpyHtoDAsync_t)(MhCUdeviceptr, const void*, size_t, MhCUstream);
typedef MhCUresult (*mh_fn_cuMemcpyDtoHAsync_t)(void*, MhCUdeviceptr, size_t, MhCUstream);
typedef MhCUresult (*mh_fn_cuStreamBeginCapture_t)(MhCUstream, unsigned int);
typedef MhCUresult (*mh_fn_cuStreamEndCapture_t)(MhCUstream, void**);
typedef MhCUresult (*mh_fn_cuGraphInstantiate_t)(void**, void*, unsigned long long);
typedef MhCUresult (*mh_fn_cuGraphLaunch_t)(void*, MhCUstream);
typedef MhCUresult (*mh_fn_cuGraphExecDestroy_t)(void*);
typedef MhCUresult (*mh_fn_cuGraphDestroy_t)(void*);

typedef MhLtStatus (*mh_fn_ltCreate_t)(MhLtHandle*);
typedef MhLtStatus (*mh_fn_ltDestroy_t)(MhLtHandle);
typedef MhLtStatus (*mh_fn_ltDescCreate_t)(MhLtMatmulDesc*, int, int);
typedef MhLtStatus (*mh_fn_ltDescDestroy_t)(MhLtMatmulDesc);
typedef MhLtStatus (*mh_fn_ltDescSet_t)(MhLtMatmulDesc, int, const void*, size_t);
typedef MhLtStatus (*mh_fn_ltLayoutCreate_t)(MhLtMatrixLayout*, int, uint64_t, uint64_t, int64_t);
typedef MhLtStatus (*mh_fn_ltLayoutDestroy_t)(MhLtMatrixLayout);
typedef MhLtStatus (*mh_fn_ltPrefCreate_t)(MhLtPreference*);
typedef MhLtStatus (*mh_fn_ltPrefDestroy_t)(MhLtPreference);
typedef MhLtStatus (*mh_fn_ltPrefSet_t)(MhLtPreference, int, const void*, size_t);
typedef MhLtStatus (*mh_fn_ltHeuristic_t)(MhLtHandle, MhLtMatmulDesc,
                                          MhLtMatrixLayout, MhLtMatrixLayout,
                                          MhLtMatrixLayout, MhLtMatrixLayout,
                                          MhLtPreference, int,
                                          MhLtHeuristicResult*, int*);
typedef MhLtStatus (*mh_fn_ltMatmul_t)(MhLtHandle, MhLtMatmulDesc, const void*,
                                       const void*, MhLtMatrixLayout,
                                       const void*, MhLtMatrixLayout, const void*,
                                       const void*, MhLtMatrixLayout,
                                       void*, MhLtMatrixLayout,
                                       const MhLtMatmulAlgo*, void*, size_t, MhCUstream);

static int g_mh_ready = 0;
static int g_mh_debug = 0;
static char g_mh_err[1024];
static MhCUdevice g_mh_dev = 0;
static MhCUcontext g_mh_ctx = NULL;
static MhCUmodule g_mod_train = NULL;
static MhCUmodule g_mod_hybrid = NULL;
static MhLtHandle g_mh_lt = NULL;

static mh_fn_cuInit_t mp_cuInit = NULL;
static mh_fn_cuDeviceGet_t mp_cuDeviceGet = NULL;
static mh_fn_cuPrimaryRetain_t mp_cuPrimaryRetain = NULL;
static mh_fn_cuPrimaryRelease_t mp_cuPrimaryRelease = NULL;
static mh_fn_cuCtxSetCurrent_t mp_cuCtxSetCurrent = NULL;
static mh_fn_cuModuleLoad_t mp_cuModuleLoad = NULL;
static mh_fn_cuModuleUnload_t mp_cuModuleUnload = NULL;
static mh_fn_cuModuleGetFunction_t mp_cuModuleGetFunction = NULL;
static mh_fn_cuMemAlloc_t mp_cuMemAlloc = NULL;
static mh_fn_cuMemFree_t mp_cuMemFree = NULL;
static mh_fn_cuMemcpyHtoD_t mp_cuH2D = NULL;
static mh_fn_cuMemcpyDtoH_t mp_cuD2H = NULL;
static mh_fn_cuMemcpyDtoD_t mp_cuDtoD = NULL;
static mh_fn_cuMemcpyDtoDAsync_t mp_cuDtoDAsync = NULL;
static mh_fn_cuMemsetD8_t mp_cuMemsetD8 = NULL;
static mh_fn_cuLaunchKernel_t mp_cuLaunch = NULL;
static mh_fn_cuStreamSynchronize_t mp_cuSync = NULL;
static mh_fn_cuStreamCreate_t mp_cuStreamCreate = NULL;
static mh_fn_cuStreamDestroy_t mp_cuStreamDestroy = NULL;
static mh_fn_cuMemHostAlloc_t mp_cuMemHostAlloc = NULL;
static mh_fn_cuMemFreeHost_t mp_cuMemFreeHost = NULL;
static mh_fn_cuMemcpyHtoDAsync_t mp_cuH2DAsync = NULL;
static mh_fn_cuMemcpyDtoHAsync_t mp_cuD2HAsync = NULL;
static mh_fn_cuStreamBeginCapture_t mp_cuBeginCapture = NULL;
static mh_fn_cuStreamEndCapture_t mp_cuEndCapture = NULL;
static mh_fn_cuGraphInstantiate_t mp_cuGraphInstantiate = NULL;
static mh_fn_cuGraphLaunch_t mp_cuGraphLaunch = NULL;
static mh_fn_cuGraphExecDestroy_t mp_cuGraphExecDestroy = NULL;
static mh_fn_cuGraphDestroy_t mp_cuGraphDestroy = NULL;

static mh_fn_ltCreate_t mp_ltCreate = NULL;
static mh_fn_ltDestroy_t mp_ltDestroy = NULL;
static mh_fn_ltDescCreate_t mp_ltDescCreate = NULL;
static mh_fn_ltDescDestroy_t mp_ltDescDestroy = NULL;
static mh_fn_ltDescSet_t mp_ltDescSet = NULL;
static mh_fn_ltLayoutCreate_t mp_ltLayoutCreate = NULL;
static mh_fn_ltLayoutDestroy_t mp_ltLayoutDestroy = NULL;
static mh_fn_ltPrefCreate_t mp_ltPrefCreate = NULL;
static mh_fn_ltPrefDestroy_t mp_ltPrefDestroy = NULL;
static mh_fn_ltPrefSet_t mp_ltPrefSet = NULL;
static mh_fn_ltHeuristic_t mp_ltHeuristic = NULL;
static mh_fn_ltMatmul_t mp_ltMatmul = NULL;

/* Kernels from marrow_cuda_train_ops.cubin */
static MhCUfunction k_q8_1 = NULL;
static MhCUfunction k_add_rms_q8 = NULL;
static MhCUfunction k_gemv_q4k = NULL;
static MhCUfunction k_gemv_q4k_sw = NULL;
static MhCUfunction k_gemv_q5k = NULL;
static MhCUfunction k_gemv_q6k = NULL;
static MhCUfunction k_gemv_q80 = NULL;
static MhCUfunction k_gemm_q4k = NULL;
static MhCUfunction k_gemm_q5k = NULL;
static MhCUfunction k_gemm_q6k = NULL;
static MhCUfunction k_gemm_q80 = NULL;
static MhCUfunction k_deq_q4k_f16 = NULL;
static MhCUfunction k_deq_q5k_f16 = NULL;
static MhCUfunction k_deq_q6k_f16 = NULL;
static MhCUfunction k_deq_q80_f16 = NULL;
static MhCUfunction k_swiglu_vec4 = NULL;
static MhCUfunction k_f32_to_f16_v2 = NULL;

/* Kernels from marrow_cuda_hybrid_ops.cubin */
static MhCUfunction k_embed = NULL;
static MhCUfunction k_add_ip = NULL;
static MhCUfunction k_rmsnorm = NULL;
static MhCUfunction k_rms_head = NULL;
static MhCUfunction k_split_qg = NULL;
static MhCUfunction k_rope = NULL;
static MhCUfunction k_kv_write_q8 = NULL;
static MhCUfunction k_kv_attn_q8 = NULL;
static MhCUfunction k_conv1d = NULL;
static MhCUfunction k_gdn_seq = NULL;
static MhCUfunction k_gdn_seq_opt = NULL;
static MhCUfunction k_rms_gated = NULL;
static MhCUfunction k_gemv_f32 = NULL;
static MhCUfunction k_gemv_f16w = NULL;
static MhCUfunction k_embed_q4k = NULL;
static MhCUfunction k_embed_q8_0 = NULL;
static MhCUfunction k_argmax = NULL;
static MhCUfunction k_argmax_s1 = NULL;
static MhCUfunction k_argmax_s2 = NULL;
static MhCUfunction k_sig_scale_add = NULL;
static MhCUfunction k_inc_pos = NULL;
static MhCUfunction k_rope_devpos = NULL;
static MhCUfunction k_kv_write_q8_devpos = NULL;
static MhCUfunction k_kv_attn_q8_devpos = NULL;

static void mh_err(const char* msg) {
    if (!msg) g_mh_err[0] = '\0';
    else snprintf(g_mh_err, sizeof(g_mh_err), "%s", msg);
}

static void mh_cleanup_globals(void) {
    if (g_mh_lt && mp_ltDestroy) { mp_ltDestroy(g_mh_lt); g_mh_lt = NULL; }
    if (g_mod_hybrid && mp_cuModuleUnload) { mp_cuModuleUnload(g_mod_hybrid); g_mod_hybrid = NULL; }
    if (g_mod_train && mp_cuModuleUnload) { mp_cuModuleUnload(g_mod_train); g_mod_train = NULL; }
    if (g_mh_ctx && mp_cuPrimaryRelease) { mp_cuPrimaryRelease(g_mh_dev); g_mh_ctx = NULL; }
    g_mh_ready = 0;
}

static void* mh_sym(void* lib, const char* name) {
#ifdef _WIN32
    return lib ? (void*)GetProcAddress(lib, name) : NULL;
#else
    return lib ? dlsym(lib, name) : NULL;
#endif
}

static void* mh_open_lib(const char* name) {
#ifdef _WIN32
    const char* cuda_path = getenv("CUDA_PATH");
    if (cuda_path && cuda_path[0]) {
        char full[1024];
#ifdef MARROW_HYBRID_EMBEDDED
        snprintf(full, sizeof(full), "%s\\bin\\x64\\%s", cuda_path, name);
        void* module = LoadLibraryA(full);
        if (module) return module;
        snprintf(full, sizeof(full), "%s\\bin\\%s", cuda_path, name);
        module = LoadLibraryA(full);
        if (module) return module;
#else
        wchar_t wfull[1024];
        snprintf(full, sizeof(full), "%s\\bin\\x64\\%s", cuda_path, name);
        if (MultiByteToWideChar(CP_UTF8, 0, full, -1, wfull, 1024) > 0) {
            HMODULE module = LoadLibraryExW(wfull, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
            if (module) return (void*)module;
        }
        snprintf(full, sizeof(full), "%s\\bin\\%s", cuda_path, name);
        if (MultiByteToWideChar(CP_UTF8, 0, full, -1, wfull, 1024) > 0) {
            HMODULE module = LoadLibraryExW(wfull, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
            if (module) return (void*)module;
        }
#endif
    }
    return (void*)LoadLibraryA(name);
#else
    return dlopen(name, RTLD_NOW | RTLD_GLOBAL);
#endif
}

static int mh_file_ok(const char* path) {
    if (!path || !path[0]) return 0;
    FILE* file = fopen(path, "rb");
    if (!file) return 0;
    fclose(file);
    return 1;
}

static int mh_exe_dir(char* out, size_t cap) {
#ifdef _WIN32
    uint32_t len = (uint32_t)GetModuleFileNameA(NULL, out, (uint32_t)cap);
    if (len == 0 || len >= (uint32_t)cap) return 0;
    for (uint32_t i = len; i > 0; --i) {
        if (out[i - 1] == '\\' || out[i - 1] == '/') {
            out[i - 1] = '\0';
            return 1;
        }
    }
    return 0;
#else
    ssize_t len = readlink("/proc/self/exe", out, cap - 1);
    if (len <= 0) return 0;
    out[len] = '\0';
    for (ssize_t i = len; i > 0; --i) {
        if (out[i - 1] == '/') {
            out[i - 1] = '\0';
            return 1;
        }
    }
    return 0;
#endif
}

static int mh_find_cubin(const char* fname, const char* env_name, char* out, size_t cap) {
    const char* env_val = getenv(env_name);
    if (env_val && mh_file_ok(env_val)) { snprintf(out, cap, "%s", env_val); return 1; }
    char exe_dir[1024];
    if (mh_exe_dir(exe_dir, sizeof(exe_dir))) {
#ifdef _WIN32
        snprintf(out, cap, "%s\\%s", exe_dir, fname);
        if (mh_file_ok(out)) return 1;
        snprintf(out, cap, "%s\\..\\build\\%s", exe_dir, fname);
        if (mh_file_ok(out)) return 1;
#else
        snprintf(out, cap, "%s/%s", exe_dir, fname);
        if (mh_file_ok(out)) return 1;
        snprintf(out, cap, "%s/../build/%s", exe_dir, fname);
        if (mh_file_ok(out)) return 1;
#endif
    }
#ifdef _WIN32
    snprintf(out, cap, "build\\%s", fname);
    if (mh_file_ok(out)) return 1;
#endif
    snprintf(out, cap, "build/%s", fname);
    if (mh_file_ok(out)) return 1;
    return 0;
}

MH_API int32_t marrow_hybrid_init(void) {
    if (g_mh_ready) {
        if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
        return 0;
    }
    g_mh_debug = (getenv("MH_DEBUG") != NULL) ? 1 : 0;
#ifdef _WIN32
    void* cu = mh_open_lib("nvcuda.dll");
    void* lt = mh_open_lib("cublasLt64_13.dll");
    if (!lt) lt = mh_open_lib("cublasLt64_12.dll");
#else
    void* cu = mh_open_lib("libcuda.so.1");
    void* lt = mh_open_lib("libcublasLt.so");
    if (!lt) lt = mh_open_lib("libcublasLt.so.13");
    if (!lt) lt = mh_open_lib("libcublasLt.so.12");
#endif
    if (!cu || !lt) { mh_err("failed to load CUDA driver or cublasLt"); return -1; }
    mp_cuInit = (mh_fn_cuInit_t)mh_sym(cu, "cuInit");
    mp_cuDeviceGet = (mh_fn_cuDeviceGet_t)mh_sym(cu, "cuDeviceGet");
    mp_cuPrimaryRetain = (mh_fn_cuPrimaryRetain_t)mh_sym(cu, "cuDevicePrimaryCtxRetain");
    mp_cuPrimaryRelease = (mh_fn_cuPrimaryRelease_t)mh_sym(cu, "cuDevicePrimaryCtxRelease_v2");
    if (!mp_cuPrimaryRelease) mp_cuPrimaryRelease = (mh_fn_cuPrimaryRelease_t)mh_sym(cu, "cuDevicePrimaryCtxRelease");
    mp_cuCtxSetCurrent = (mh_fn_cuCtxSetCurrent_t)mh_sym(cu, "cuCtxSetCurrent");
    mp_cuModuleLoad = (mh_fn_cuModuleLoad_t)mh_sym(cu, "cuModuleLoad");
    mp_cuModuleUnload = (mh_fn_cuModuleUnload_t)mh_sym(cu, "cuModuleUnload");
    mp_cuModuleGetFunction = (mh_fn_cuModuleGetFunction_t)mh_sym(cu, "cuModuleGetFunction");
    mp_cuMemAlloc = (mh_fn_cuMemAlloc_t)mh_sym(cu, "cuMemAlloc_v2");
    mp_cuMemFree = (mh_fn_cuMemFree_t)mh_sym(cu, "cuMemFree_v2");
    mp_cuH2D = (mh_fn_cuMemcpyHtoD_t)mh_sym(cu, "cuMemcpyHtoD_v2");
    mp_cuD2H = (mh_fn_cuMemcpyDtoH_t)mh_sym(cu, "cuMemcpyDtoH_v2");
    mp_cuDtoD = (mh_fn_cuMemcpyDtoD_t)mh_sym(cu, "cuMemcpyDtoD_v2");
    mp_cuDtoDAsync = (mh_fn_cuMemcpyDtoDAsync_t)mh_sym(cu, "cuMemcpyDtoDAsync_v2");
    mp_cuMemsetD8 = (mh_fn_cuMemsetD8_t)mh_sym(cu, "cuMemsetD8_v2");
    mp_cuLaunch = (mh_fn_cuLaunchKernel_t)mh_sym(cu, "cuLaunchKernel");
    mp_cuSync = (mh_fn_cuStreamSynchronize_t)mh_sym(cu, "cuStreamSynchronize");
    mp_cuStreamCreate = (mh_fn_cuStreamCreate_t)mh_sym(cu, "cuStreamCreate");
    mp_cuStreamDestroy = (mh_fn_cuStreamDestroy_t)mh_sym(cu, "cuStreamDestroy_v2");
    if (!mp_cuStreamDestroy) mp_cuStreamDestroy = (mh_fn_cuStreamDestroy_t)mh_sym(cu, "cuStreamDestroy");
    mp_cuMemHostAlloc = (mh_fn_cuMemHostAlloc_t)mh_sym(cu, "cuMemHostAlloc");
    mp_cuMemFreeHost = (mh_fn_cuMemFreeHost_t)mh_sym(cu, "cuMemFreeHost");
    mp_cuH2DAsync = (mh_fn_cuMemcpyHtoDAsync_t)mh_sym(cu, "cuMemcpyHtoDAsync_v2");
    mp_cuD2HAsync = (mh_fn_cuMemcpyDtoHAsync_t)mh_sym(cu, "cuMemcpyDtoHAsync_v2");
    mp_cuBeginCapture = (mh_fn_cuStreamBeginCapture_t)mh_sym(cu, "cuStreamBeginCapture_v2");
    mp_cuEndCapture = (mh_fn_cuStreamEndCapture_t)mh_sym(cu, "cuStreamEndCapture");
    mp_cuGraphInstantiate = (mh_fn_cuGraphInstantiate_t)mh_sym(cu, "cuGraphInstantiateWithFlags");
    mp_cuGraphLaunch = (mh_fn_cuGraphLaunch_t)mh_sym(cu, "cuGraphLaunch");
    mp_cuGraphExecDestroy = (mh_fn_cuGraphExecDestroy_t)mh_sym(cu, "cuGraphExecDestroy");
    mp_cuGraphDestroy = (mh_fn_cuGraphDestroy_t)mh_sym(cu, "cuGraphDestroy");

    mp_ltCreate = (mh_fn_ltCreate_t)mh_sym(lt, "cublasLtCreate");
    mp_ltDestroy = (mh_fn_ltDestroy_t)mh_sym(lt, "cublasLtDestroy");
    mp_ltDescCreate = (mh_fn_ltDescCreate_t)mh_sym(lt, "cublasLtMatmulDescCreate");
    mp_ltDescDestroy = (mh_fn_ltDescDestroy_t)mh_sym(lt, "cublasLtMatmulDescDestroy");
    mp_ltDescSet = (mh_fn_ltDescSet_t)mh_sym(lt, "cublasLtMatmulDescSetAttribute");
    mp_ltLayoutCreate = (mh_fn_ltLayoutCreate_t)mh_sym(lt, "cublasLtMatrixLayoutCreate");
    mp_ltLayoutDestroy = (mh_fn_ltLayoutDestroy_t)mh_sym(lt, "cublasLtMatrixLayoutDestroy");
    mp_ltPrefCreate = (mh_fn_ltPrefCreate_t)mh_sym(lt, "cublasLtMatmulPreferenceCreate");
    mp_ltPrefDestroy = (mh_fn_ltPrefDestroy_t)mh_sym(lt, "cublasLtMatmulPreferenceDestroy");
    mp_ltPrefSet = (mh_fn_ltPrefSet_t)mh_sym(lt, "cublasLtMatmulPreferenceSetAttribute");
    mp_ltHeuristic = (mh_fn_ltHeuristic_t)mh_sym(lt, "cublasLtMatmulAlgoGetHeuristic");
    mp_ltMatmul = (mh_fn_ltMatmul_t)mh_sym(lt, "cublasLtMatmul");

    if (!mp_cuInit || !mp_cuDeviceGet || !mp_cuPrimaryRetain || !mp_cuCtxSetCurrent ||
        !mp_cuModuleLoad || !mp_cuModuleGetFunction || !mp_cuMemAlloc || !mp_cuMemFree ||
        !mp_cuH2D || !mp_cuD2H || !mp_cuDtoD || !mp_cuMemsetD8 || !mp_cuLaunch || !mp_cuSync ||
        !mp_cuStreamCreate || !mp_cuStreamDestroy ||
        !mp_ltCreate || !mp_ltDestroy || !mp_ltDescCreate || !mp_ltDescDestroy ||
        !mp_ltDescSet || !mp_ltLayoutCreate || !mp_ltLayoutDestroy ||
        !mp_ltPrefCreate || !mp_ltPrefDestroy || !mp_ltPrefSet ||
        !mp_ltHeuristic || !mp_ltMatmul) {
        mh_err("missing CUDA or cublasLt symbols");
        return -2;
    }
    if (mp_cuInit(0) != 0) { mh_err("cuInit failed"); return -3; }
    if (mp_cuDeviceGet(&g_mh_dev, 0) != 0) { mh_err("cuDeviceGet failed"); return -3; }
    if (mp_cuPrimaryRetain(&g_mh_ctx, g_mh_dev) != 0) { mh_err("cuDevicePrimaryCtxRetain failed"); return -3; }
    if (mp_cuCtxSetCurrent(g_mh_ctx) != 0) { mh_cleanup_globals(); mh_err("cuCtxSetCurrent failed"); return -3; }

    char p_train[1024], p_hyb[1024];
    if (!mh_find_cubin("marrow_cuda_train_ops.cubin", "MARROW_CUDA_CUBIN", p_train, sizeof(p_train))) {
        mh_cleanup_globals(); mh_err("marrow_cuda_train_ops.cubin not found"); return -4;
    }
    if (!mh_find_cubin("marrow_cuda_hybrid_ops.cubin", "MARROW_CUDA_HYBRID_CUBIN", p_hyb, sizeof(p_hyb))) {
        mh_cleanup_globals(); mh_err("marrow_cuda_hybrid_ops.cubin not found"); return -4;
    }
    if (mp_cuModuleLoad(&g_mod_train, p_train) != 0) {
        mh_cleanup_globals(); mh_err("failed loading train_ops cubin"); return -5;
    }
    if (mp_cuModuleLoad(&g_mod_hybrid, p_hyb) != 0) {
        mh_cleanup_globals(); mh_err("failed loading hybrid_ops cubin"); return -5;
    }

    int lr = 0;
    lr |= mp_cuModuleGetFunction(&k_q8_1, g_mod_train, "t_quantize_q8_1_f32");
    lr |= mp_cuModuleGetFunction(&k_add_rms_q8, g_mod_train, "t_add_rms_norm_q8_1_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_q4k, g_mod_train, "t_gemv_q4_k_dp4a_splitk_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_q4k_sw, g_mod_train, "t_gemv_q4_k_swiglu_dp4a_splitk_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_q5k, g_mod_train, "t_gemv_q5_k_dp4a_splitk_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_q6k, g_mod_train, "t_gemv_q6_k_dp4a_splitk_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_q80, g_mod_train, "t_gemv_q8_0_dp4a_splitk_f32");
    lr |= mp_cuModuleGetFunction(&k_gemm_q4k, g_mod_train, "t_gemm_q4_k_dp4a_f32");
    lr |= mp_cuModuleGetFunction(&k_gemm_q5k, g_mod_train, "t_gemm_q5_k_dp4a_f32");
    lr |= mp_cuModuleGetFunction(&k_gemm_q6k, g_mod_train, "t_gemm_q6_k_dp4a_f32");
    lr |= mp_cuModuleGetFunction(&k_gemm_q80, g_mod_train, "t_gemm_q8_0_dp4a_f32");
    lr |= mp_cuModuleGetFunction(&k_deq_q4k_f16, g_mod_train, "t_deq_q4_k_to_f16");
    lr |= mp_cuModuleGetFunction(&k_deq_q5k_f16, g_mod_train, "t_deq_q5_k_to_f16");
    lr |= mp_cuModuleGetFunction(&k_deq_q6k_f16, g_mod_train, "t_deq_q6_k_to_f16");
    lr |= mp_cuModuleGetFunction(&k_deq_q80_f16, g_mod_train, "t_deq_q8_0_to_f16");
    lr |= mp_cuModuleGetFunction(&k_swiglu_vec4, g_mod_train, "t_swiglu_fwd_vec4_f32");
    lr |= mp_cuModuleGetFunction(&k_f32_to_f16_v2, g_mod_train, "t_f32_to_f16_vec2");

    lr |= mp_cuModuleGetFunction(&k_embed, g_mod_hybrid, "h_embed_f32");
    lr |= mp_cuModuleGetFunction(&k_add_ip, g_mod_hybrid, "h_add_inplace_f32");
    lr |= mp_cuModuleGetFunction(&k_rmsnorm, g_mod_hybrid, "h_rmsnorm_f32");
    lr |= mp_cuModuleGetFunction(&k_rms_head, g_mod_hybrid, "h_rms_head_f32");
    lr |= mp_cuModuleGetFunction(&k_split_qg, g_mod_hybrid, "h_split_q_gate");
    lr |= mp_cuModuleGetFunction(&k_rope, g_mod_hybrid, "h_partial_rope");
    lr |= mp_cuModuleGetFunction(&k_kv_write_q8, g_mod_hybrid, "h_kv_write_q8");
    lr |= mp_cuModuleGetFunction(&k_kv_attn_q8, g_mod_hybrid, "h_kv_attn_gated_q8_vec256");
    lr |= mp_cuModuleGetFunction(&k_conv1d, g_mod_hybrid, "h_causal_conv1d_silu_f32");
    lr |= mp_cuModuleGetFunction(&k_gdn_seq, g_mod_hybrid, "h_gated_delta_net_seq_f32");
    lr |= mp_cuModuleGetFunction(&k_gdn_seq_opt, g_mod_hybrid, "h_gated_delta_net_seq_kd128_opt");
    lr |= mp_cuModuleGetFunction(&k_rms_gated, g_mod_hybrid, "h_rms_norm_gated_permute_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_f32, g_mod_hybrid, "h_gemv_f32");
    lr |= mp_cuModuleGetFunction(&k_gemv_f16w, g_mod_hybrid, "h_gemv_f16w_f32");
    lr |= mp_cuModuleGetFunction(&k_embed_q4k, g_mod_hybrid, "h_embed_q4_k");
    lr |= mp_cuModuleGetFunction(&k_embed_q8_0, g_mod_hybrid, "h_embed_q8_0");
    lr |= mp_cuModuleGetFunction(&k_argmax, g_mod_hybrid, "h_argmax_f32");
    lr |= mp_cuModuleGetFunction(&k_argmax_s1, g_mod_hybrid, "h_argmax_stage1_f32");
    lr |= mp_cuModuleGetFunction(&k_argmax_s2, g_mod_hybrid, "h_argmax_stage2_f32");
    lr |= mp_cuModuleGetFunction(&k_sig_scale_add, g_mod_hybrid, "h_sigmoid_scale_add_f32");
    if (mp_cuModuleGetFunction(&k_inc_pos, g_mod_hybrid, "h_inc_pos_i32") != 0) k_inc_pos = NULL;
    if (mp_cuModuleGetFunction(&k_rope_devpos, g_mod_hybrid, "h_partial_rope_devpos") != 0) k_rope_devpos = NULL;
    if (mp_cuModuleGetFunction(&k_kv_write_q8_devpos, g_mod_hybrid, "h_kv_write_q8_devpos") != 0) k_kv_write_q8_devpos = NULL;
    if (mp_cuModuleGetFunction(&k_kv_attn_q8_devpos, g_mod_hybrid, "h_kv_attn_gated_q8_vec256_devpos") != 0) k_kv_attn_q8_devpos = NULL;
    if (lr != 0) { mh_cleanup_globals(); mh_err("missing CUDA kernel functions, rebuild hybrid_ops with the matching runner"); return -6; }
    if (mp_ltCreate(&g_mh_lt) != 0) { mh_cleanup_globals(); mh_err("cublasLtCreate failed"); return -7; }
    g_mh_ready = 1;
    mh_err("");
    return 0;
}

MH_API int32_t marrow_hybrid_last_error(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    size_t n = strlen(g_mh_err);
    size_t copy_len = (dst && cap > 0) ? (n < (size_t)cap ? n : (size_t)cap) : 0u;
    if (out_len) *out_len = (uint64_t)copy_len;
    if (copy_len > 0) memcpy(dst, g_mh_err, copy_len);
    return 0;
}

typedef struct {
    int32_t ggml_type;
    int32_t rows;
    int32_t cols;
    MhCUdeviceptr ptr;
} MhMat;

typedef struct {
    int32_t ggml_type;
    int32_t rows;
    int32_t cols;
    size_t bytes;
    uint8_t* data;
    int32_t is_mmap;
} MhHostMat;

typedef struct {
    int32_t is_linear;
    MhMat in_norm;
    MhMat post_norm;
    MhMat gate_proj;
    MhMat up_proj;
    MhMat down_proj;
    /* MoE (optional) */
    MhMat moe_gate;
    MhMat sh_gate_scalar;
    MhMat sh_gate_proj;
    MhMat sh_up_proj;
    MhMat sh_down_proj;
    MhHostMat exp_gate;
    MhHostMat exp_up;
    MhHostMat exp_down;
    uint64_t prefetched[8];
    size_t expert_stride;
    /* Linear DeltaNet */
    MhMat in_qkv;
    MhMat in_z;
    MhMat in_a;
    MhMat in_b;
    MhMat conv1d;
    MhMat a_log;
    MhMat dt_bias;
    MhMat ssm_norm;
    MhMat out_proj;
    MhCUdeviceptr conv_state;
    MhCUdeviceptr gdn_state;
    MhCUdeviceptr conv_snap;
    MhCUdeviceptr gdn_snap;
    /* Full gated attention */
    MhMat q_proj;
    MhMat k_proj;
    MhMat v_proj;
    MhMat o_proj;
    MhMat q_norm;
    MhMat k_norm;
    MhCUdeviceptr k_cache;
    MhCUdeviceptr k_scales;
    MhCUdeviceptr v_cache;
    MhCUdeviceptr v_scales;
} MhLayer;

typedef struct {
    int32_t max_time;
    int32_t hidden;
    int32_t inter;
    int32_t layers;
    int32_t vocab;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t rotary_dim;
    int32_t lin_k_heads;
    int32_t lin_v_heads;
    int32_t lin_kd;
    int32_t lin_vd;
    int32_t tie_emb;
    int32_t kv_len;
    int32_t snap_kv_len;
    int32_t has_snap;
    /* MoE config */
    int32_t num_experts;
    int32_t top_k;
    int32_t moe_inter;
    int32_t shared_inter;
    float eps;
    MhCUstream stream;
    MhCUdeviceptr rope;
    MhMat embed;
    const uint8_t* embed_source;
    size_t embed_row_bytes;
    uint8_t* embed_ready;
    MhMat final_norm;
    MhMat lm_head;
    /* MTP draft-head (optional) */
    MhMat mtp_enorm;
    MhMat mtp_hnorm;
    MhMat mtp_eh_proj;
    MhMat mtp_norm;
    MhMat mtp_lm_head;
    MhLayer* layer_arr;

    /* GPU scratch */
    MhCUdeviceptr d_ids;
    MhCUdeviceptr d_x;
    MhCUdeviceptr d_norm;
    MhCUdeviceptr d_qkv;
    MhCUdeviceptr d_qkv_act;
    MhCUdeviceptr d_z;
    MhCUdeviceptr d_a;
    MhCUdeviceptr d_b;
    MhCUdeviceptr d_y_tmp;
    MhCUdeviceptr d_q_raw;
    MhCUdeviceptr d_q;
    MhCUdeviceptr d_q_rot;
    MhCUdeviceptr d_k;
    MhCUdeviceptr d_k_rot;
    MhCUdeviceptr d_v;
    MhCUdeviceptr d_gate;
    MhCUdeviceptr d_attn;
    MhCUdeviceptr d_mlp_g;
    MhCUdeviceptr d_mlp_u;
    MhCUdeviceptr d_logits;
    MhCUdeviceptr d_argmax;
    MhCUdeviceptr d_arg_vals;
    MhCUdeviceptr d_arg_ids;
    MhCUdeviceptr d_q8_1;
    MhCUdeviceptr d_a16;
    size_t a16_cap;
    MhCUdeviceptr d_b16;
    size_t b16_cap;
    MhCUdeviceptr d_ws;
    size_t ws_cap;
    /* MTP scratch */
    MhCUdeviceptr d_last_hidden;
    MhCUdeviceptr d_last_hidden_snap;
    MhCUdeviceptr d_mtp_tok;
    MhCUdeviceptr d_mtp_emb;
    MhCUdeviceptr d_mtp_en;
    MhCUdeviceptr d_mtp_hn;
    MhCUdeviceptr d_mtp_cat;
    MhCUdeviceptr d_mtp_h;
    /* MoE scratch */
    MhCUdeviceptr d_moe_logits;
    MhCUdeviceptr d_sh_g;
    MhCUdeviceptr d_sh_u;
    MhCUdeviceptr d_sh_gate;
    float* h_moe_x;
    float* h_moe_logits;
    float* h_moe_out;
    float* h_moe_tmp_g;
    float* h_moe_tmp_u;
    float* h_moe_tmp_d;
    /* CUDA Graph + pinned host staging for single-token decode */
    MhCUdeviceptr d_pos;
    int32_t d_pos_dirty;
    int32_t* h_id_pin;
    int32_t* h_argmax_pin;
    void* graph_decode;
    int32_t graph_decode_warmed;
    int32_t graph_decode_failed;
    MhCUdeviceptr graph_a16;
    MhCUdeviceptr graph_b16;
    /* Shared file mapping for MRW1 and raw GGUF expert weights. */
    McmPrefetch prefetch_experts;
    void* mmap_base;
    size_t mmap_len;
#ifdef _WIN32
    void* mmap_file;
    void* mmap_mapping;
#endif
} MhSession;

static void mh_invalidate_graph(MhSession* s) {
    if (!s) return;
    if (s->graph_decode && mp_cuGraphExecDestroy) {
        mp_cuGraphExecDestroy(s->graph_decode);
    }
    s->graph_decode = NULL;
    s->graph_decode_warmed = 0;
    s->graph_a16 = 0;
    s->graph_b16 = 0;
    s->d_pos_dirty = 1;
}

MH_API void marrow_hybrid_close(uint64_t handle);

static int mh_alloc_zero(MhCUdeviceptr* p, size_t bytes) {
    if (bytes == 0) { *p = 0; return 0; }
    if (mp_cuMemAlloc(p, bytes) != 0) { *p = 0; return -1; }
    if (mp_cuMemsetD8(*p, 0, bytes) != 0) { mp_cuMemFree(*p); *p = 0; return -1; }
    return 0;
}

static void mh_free_mat(MhMat* m) {
    if (m->ptr) { mp_cuMemFree(m->ptr); m->ptr = 0; }
    m->rows = 0; m->cols = 0; m->ggml_type = 0;
}

static void mh_free_host_mat(MhHostMat* m) {
    if (m->data && !m->is_mmap) { free(m->data); }
    m->data = NULL;
    m->bytes = 0; m->rows = 0; m->cols = 0; m->ggml_type = 0; m->is_mmap = 0;
}

static void mh_close_mmap(MhSession* s) {
    if (!s) return;
    free(s->embed_ready);
    s->embed_ready = NULL;
    s->embed_source = NULL;
    s->embed_row_bytes = 0;
#ifdef _WIN32
    if (s->mmap_base) { UnmapViewOfFile(s->mmap_base); s->mmap_base = NULL; }
    if (s->mmap_mapping) { CloseHandle(s->mmap_mapping); s->mmap_mapping = NULL; }
    if (s->mmap_file) { CloseHandle(s->mmap_file); s->mmap_file = NULL; }
#else
    if (s->mmap_base && s->mmap_len > 0) { munmap(s->mmap_base, s->mmap_len); s->mmap_base = NULL; }
#endif
    s->mmap_len = 0;
}

static uint32_t mh_rd_u32(const uint8_t* p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}

static int32_t mh_rd_i32(const uint8_t* p) {
    int32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t mh_rd_u64(const uint8_t* p) {
    uint64_t v = 0;
    memcpy(&v, p, 8);
    return v;
}

static int mh_ensure(MhCUdeviceptr* p, size_t* cap, size_t need) {
    if (need == 0) return 0;
    if (need <= *cap && *p != 0) return 0;
    if (*p) { mp_cuMemFree(*p); *p = 0; *cap = 0; }
    size_t sz = (need + 4095u) & ~((size_t)4095u);
    if (mp_cuMemAlloc(p, sz) != 0) { *p = 0; *cap = 0; return -1; }
    *cap = sz;
    return 0;
}

static MhHostMat* mh_find_host_mat(MhSession* s, const char* name) {
    if (strncmp(name, "model.language_model.layers.", 28) != 0) return NULL;
    const char* p = name + 28;
    char* end = NULL;
    long idx = strtol(p, &end, 10);
    if (end == p || *end != '.' || idx < 0 || idx >= s->layers) return NULL;
    MhLayer* l = &s->layer_arr[idx];
    const char* suf = end + 1;
    if (strcmp(suf, "mlp.experts.gate_proj") == 0) return &l->exp_gate;
    if (strcmp(suf, "mlp.experts.up_proj") == 0) return &l->exp_up;
    if (strcmp(suf, "mlp.experts.down_proj") == 0) return &l->exp_down;
    return NULL;
}

static int mh_expert_shape(const MhSession* s, const char* name, int rows, int cols) {
    int down = strstr(name, ".mlp.experts.down_proj") != NULL;
    int height = down ? s->hidden : s->moe_inter;
    int width = down ? s->moe_inter : s->hidden;
    return cols == width && rows == (int64_t)height * s->num_experts;
}

static MhMat* mh_find_mat(MhSession* s, const char* name) {
    if (strcmp(name, "model.language_model.embed_tokens.weight") == 0) return &s->embed;
    if (strcmp(name, "model.language_model.norm.weight") == 0) return &s->final_norm;
    if (strcmp(name, "lm_head.weight") == 0) return &s->lm_head;
    if (strcmp(name, "mtp.enorm.weight") == 0) return &s->mtp_enorm;
    if (strcmp(name, "mtp.hnorm.weight") == 0) return &s->mtp_hnorm;
    if (strcmp(name, "mtp.eh_proj.weight") == 0) return &s->mtp_eh_proj;
    if (strcmp(name, "mtp.norm.weight") == 0) return &s->mtp_norm;
    if (strcmp(name, "mtp.lm_head.weight") == 0) return &s->mtp_lm_head;
    if (strncmp(name, "model.language_model.layers.", 28) != 0) return NULL;
    const char* p = name + 28;
    char* end = NULL;
    long idx = strtol(p, &end, 10);
    if (end == p || *end != '.' || idx < 0 || idx >= s->layers) return NULL;
    MhLayer* l = &s->layer_arr[idx];
    const char* suf = end + 1;
    if (strcmp(suf, "input_layernorm.weight") == 0) return &l->in_norm;
    if (strcmp(suf, "post_attention_layernorm.weight") == 0) return &l->post_norm;
    if (strcmp(suf, "mlp.gate_proj.weight") == 0) return &l->gate_proj;
    if (strcmp(suf, "mlp.up_proj.weight") == 0) return &l->up_proj;
    if (strcmp(suf, "mlp.down_proj.weight") == 0) return &l->down_proj;
    if (strcmp(suf, "mlp.gate.weight") == 0) return &l->moe_gate;
    if (strcmp(suf, "mlp.shared_expert_gate.weight") == 0) return &l->sh_gate_scalar;
    if (strcmp(suf, "mlp.shared_expert.gate_proj.weight") == 0) return &l->sh_gate_proj;
    if (strcmp(suf, "mlp.shared_expert.up_proj.weight") == 0) return &l->sh_up_proj;
    if (strcmp(suf, "mlp.shared_expert.down_proj.weight") == 0) return &l->sh_down_proj;
    if (strcmp(suf, "linear_attn.in_proj_qkv.weight") == 0) return &l->in_qkv;
    if (strcmp(suf, "linear_attn.in_proj_z.weight") == 0) return &l->in_z;
    if (strcmp(suf, "linear_attn.in_proj_a.weight") == 0) return &l->in_a;
    if (strcmp(suf, "linear_attn.in_proj_b.weight") == 0) return &l->in_b;
    if (strcmp(suf, "linear_attn.conv1d.weight") == 0) return &l->conv1d;
    if (strcmp(suf, "linear_attn.A_log") == 0) return &l->a_log;
    if (strcmp(suf, "linear_attn.dt_bias") == 0) return &l->dt_bias;
    if (strcmp(suf, "linear_attn.norm.weight") == 0) return &l->ssm_norm;
    if (strcmp(suf, "linear_attn.out_proj.weight") == 0) return &l->out_proj;
    if (strcmp(suf, "self_attn.q_proj.weight") == 0) return &l->q_proj;
    if (strcmp(suf, "self_attn.k_proj.weight") == 0) return &l->k_proj;
    if (strcmp(suf, "self_attn.v_proj.weight") == 0) return &l->v_proj;
    if (strcmp(suf, "self_attn.o_proj.weight") == 0) return &l->o_proj;
    if (strcmp(suf, "self_attn.q_norm.weight") == 0) return &l->q_norm;
    if (strcmp(suf, "self_attn.k_norm.weight") == 0) return &l->k_norm;
    return NULL;
}

typedef struct {
    int32_t valid;
    int32_t m;
    int32_t n;
    int32_t k;
    size_t ws_need;
    uint64_t last_use;
    MhLtMatmulDesc desc;
    MhLtMatrixLayout la;
    MhLtMatrixLayout lb;
    MhLtMatrixLayout lc;
    MhLtMatmulAlgo algo;
} MhLtCacheEntry;

#define MH_LT_CACHE_MAX 64
static MhLtCacheEntry g_lt_cache[MH_LT_CACHE_MAX];
static uint64_t g_lt_clock = 0;

static void mh_lt_destroy_entry(MhLtCacheEntry* e) {
    if (e->la) mp_ltLayoutDestroy(e->la);
    if (e->lb) mp_ltLayoutDestroy(e->lb);
    if (e->lc) mp_ltLayoutDestroy(e->lc);
    if (e->desc) mp_ltDescDestroy(e->desc);
    memset(e, 0, sizeof(*e));
}

static int mh_lt_f16_gemm(MhSession* s, int m, int n, int k, MhCUdeviceptr a16, MhCUdeviceptr b16, MhCUdeviceptr c_f32) {
    if (!s->d_ws) { mh_err("cublasLt workspace missing"); return -4; }
    MhLtCacheEntry* e = NULL;
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < MH_LT_CACHE_MAX; ++i) {
        if (g_lt_cache[i].valid && g_lt_cache[i].m == m && g_lt_cache[i].n == n && g_lt_cache[i].k == k) {
            e = &g_lt_cache[i];
            e->last_use = ++g_lt_clock;
            break;
        }
        if (!g_lt_cache[i].valid) { victim = i; oldest = 0; }
        else if (oldest > 0 && g_lt_cache[i].last_use < oldest) { victim = i; oldest = g_lt_cache[i].last_use; }
    }
    if (!e) {
        MhLtMatmulDesc desc = NULL;
        MhLtMatrixLayout la = NULL, lb = NULL, lc = NULL;
        MhLtPreference pref = NULL;
        int32_t op_n = MH_OP_N, op_t = MH_OP_T;
        if (mp_ltDescCreate(&desc, MH_COMPUTE_32F, MH_CUDA_R_32F) != 0) return -1;
        int ok = 1;
        ok = ok && (mp_ltDescSet(desc, MH_DESC_TRANSA, &op_t, sizeof(op_t)) == 0);
        ok = ok && (mp_ltDescSet(desc, MH_DESC_TRANSB, &op_n, sizeof(op_n)) == 0);
        ok = ok && (mp_ltLayoutCreate(&lb, MH_CUDA_R_16F, (uint64_t)k, (uint64_t)n, (int64_t)k) == 0);
        ok = ok && (mp_ltLayoutCreate(&la, MH_CUDA_R_16F, (uint64_t)k, (uint64_t)m, (int64_t)k) == 0);
        ok = ok && (mp_ltLayoutCreate(&lc, MH_CUDA_R_32F, (uint64_t)n, (uint64_t)m, (int64_t)n) == 0);
        ok = ok && (mp_ltPrefCreate(&pref) == 0);
        if (ok) ok = (mp_ltPrefSet(pref, MH_PREF_MAX_WS, &s->ws_cap, sizeof(s->ws_cap)) == 0);
        MhLtHeuristicResult hr;
        memset(&hr, 0, sizeof(hr));
        int returned = 0;
        if (ok) ok = (mp_ltHeuristic(g_mh_lt, desc, lb, la, lc, lc, pref, 1, &hr, &returned) == 0 && returned > 0);
        if (pref) mp_ltPrefDestroy(pref);
        if (!ok) {
            if (la) mp_ltLayoutDestroy(la);
            if (lb) mp_ltLayoutDestroy(lb);
            if (lc) mp_ltLayoutDestroy(lc);
            mp_ltDescDestroy(desc);
            return -2;
        }
        if (g_lt_cache[victim].valid) mh_lt_destroy_entry(&g_lt_cache[victim]);
        e = &g_lt_cache[victim];
        e->valid = 1; e->m = m; e->n = n; e->k = k;
        e->ws_need = hr.workspaceSize;
        e->last_use = ++g_lt_clock;
        e->desc = desc; e->la = la; e->lb = lb; e->lc = lc; e->algo = hr.algo;
    }
    if (e->ws_need > s->ws_cap) { mh_err("cublasLt workspace smaller than algo requirement"); return -5; }
    float alpha = 1.0f, beta = 0.0f;
    return mp_ltMatmul(g_mh_lt, e->desc, &alpha,
                       (const void*)(uintptr_t)b16, e->lb,
                       (const void*)(uintptr_t)a16, e->la,
                       &beta,
                       (const void*)(uintptr_t)c_f32, e->lc,
                       (void*)(uintptr_t)c_f32, e->lc,
                       &e->algo, (void*)(uintptr_t)s->d_ws, s->ws_cap, s->stream);
}

static int mh_launch_q8_1_batch(MhSession* s, MhCUdeviceptr x, int32_t m, int32_t k) {
    if (m <= 0 || m > MH_BATCH_DP4A_MAX || (k & 31) != 0 || k <= 0) {
        mh_err("invalid batch Q8_1 dimensions"); return -1;
    }
    int32_t total_q8 = m * (k >> 5);
    void* qp[3] = { &x, &s->d_q8_1, &total_q8 };
    unsigned int grid = (unsigned int)((total_q8 + 7) / 8);
    if (mp_cuLaunch(k_q8_1, grid, 1, 1, 256, 1, 1, 0, s->stream, qp, NULL) != 0) {
        mh_err("t_quantize_q8_1_f32 launch failed"); return -2;
    }
    return 0;
}

static int mh_launch_argmax(MhSession* s, MhCUdeviceptr logits, int32_t* out_id) {
    if (s->vocab > 4096 && k_argmax_s1 && k_argmax_s2) {
        int32_t parts = MH_ARGMAX_PARTS;
        void* p1[4] = { &logits, &s->d_arg_vals, &s->d_arg_ids, &s->vocab };
        if (mp_cuLaunch(k_argmax_s1, (unsigned int)parts, 1, 1, 256, 1, 1, 0, s->stream, p1, NULL) != 0) return -3;
        void* p2[4] = { &s->d_arg_vals, &s->d_arg_ids, &s->d_argmax, &parts };
        if (mp_cuLaunch(k_argmax_s2, 1, 1, 1, 128, 1, 1, 0, s->stream, p2, NULL) != 0) return -3;
    } else {
        void* ap[3] = { &logits, &s->d_argmax, &s->vocab };
        if (mp_cuLaunch(k_argmax, 1, 1, 1, 256, 1, 1, 0, s->stream, ap, NULL) != 0) return -3;
    }
    if (out_id) {
        if (mp_cuSync(s->stream) != 0) return -3;
        if (mp_cuD2H(out_id, s->d_argmax, sizeof(int32_t)) != 0) return -4;
    }
    return 0;
}

static int mh_linear(MhSession* s, const MhMat* w, int m, MhCUdeviceptr x, MhCUdeviceptr y, int q8_valid) {
    if (!w || !w->ptr) { mh_err("unloaded weight in mh_linear"); return -1; }
    int n = w->rows, k = w->cols;
    if (n <= 0 || k <= 0) { mh_err("invalid weight shape in mh_linear"); return -1; }
    if (w->ggml_type == 1) {
        if (m > MH_BATCH_DP4A_MAX || (m >= 2 && n > 64)) {
            size_t na = (size_t)m * (size_t)k;
            if ((na & 1u) != 0u) { mh_err("odd element count for f32_to_f16_vec2"); return -2; }
            if (mh_ensure(&s->d_a16, &s->a16_cap, na * 2u) != 0) return -2;
            uint64_t n2a = (uint64_t)(na >> 1);
            void* pa[3] = { &x, &s->d_a16, &n2a };
            if (mp_cuLaunch(k_f32_to_f16_v2, (unsigned int)((n2a + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, pa, NULL) != 0) return -4;
            return mh_lt_f16_gemm(s, m, n, k, s->d_a16, w->ptr, y);
        }
        void* p[6] = { (void*)&w->ptr, &x, &y, &m, &n, &k };
        return (mp_cuLaunch(k_gemv_f16w, (unsigned int)((n + 3) / 4), (unsigned int)m, 1, 128, 1, 1, 0, s->stream, p, NULL) == 0) ? 0 : -4;
    }
    if (w->ggml_type == 0) {
        if (m > MH_BATCH_DP4A_MAX) {
            size_t na = (size_t)m * (size_t)k;
            size_t nb = (size_t)n * (size_t)k;
            if (((na | nb) & 1u) != 0u) { mh_err("odd element count for f32_to_f16_vec2"); return -2; }
            if (mh_ensure(&s->d_a16, &s->a16_cap, na * 2u) != 0) return -2;
            if (mh_ensure(&s->d_b16, &s->b16_cap, nb * 2u) != 0) return -2;
            uint64_t n2a = (uint64_t)(na >> 1), n2b = (uint64_t)(nb >> 1);
            void* pa[3] = { &x, &s->d_a16, &n2a };
            void* pb[3] = { (void*)&w->ptr, &s->d_b16, &n2b };
            if (mp_cuLaunch(k_f32_to_f16_v2, (unsigned int)((n2a + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, pa, NULL) != 0) return -4;
            if (mp_cuLaunch(k_f32_to_f16_v2, (unsigned int)((n2b + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, pb, NULL) != 0) return -4;
            return mh_lt_f16_gemm(s, m, n, k, s->d_a16, s->d_b16, y);
        }
        void* p[6] = { (void*)&w->ptr, &x, &y, &m, &n, &k };
        return (mp_cuLaunch(k_gemv_f32, (unsigned int)((n + 3) / 4), (unsigned int)m, 1, 128, 1, 1, 0, s->stream, p, NULL) == 0) ? 0 : -4;
    }
    int blk_e = (w->ggml_type == 8) ? 32 : 256;
    if ((k & (blk_e - 1)) != 0) { mh_err("weight cols not aligned to GGML block size"); return -3; }
    if (m == 1) {
        if (!q8_valid && mh_launch_q8_1_batch(s, x, 1, k) != 0) return -4;
        MhCUfunction fn = (w->ggml_type == 12) ? k_gemv_q4k
                        : (w->ggml_type == 13) ? k_gemv_q5k
                        : (w->ggml_type == 14) ? k_gemv_q6k
                        : (w->ggml_type == 8)  ? k_gemv_q80 : NULL;
        if (!fn) { mh_err("unsupported ggml_type in mh_linear"); return -3; }
        void* gp[5] = { (void*)&w->ptr, &s->d_q8_1, &y, &n, &k };
        return (mp_cuLaunch(fn, (unsigned int)n, 1, 1, 128, 1, 1, 0, s->stream, gp, NULL) == 0) ? 0 : -4;
    }
    if (m >= 2 && m <= MH_BATCH_DP4A_MAX) {
        if (!q8_valid && mh_launch_q8_1_batch(s, x, m, k) != 0) return -4;
        MhCUfunction bfn = (w->ggml_type == 12) ? k_gemm_q4k
                         : (w->ggml_type == 13) ? k_gemm_q5k
                         : (w->ggml_type == 14) ? k_gemm_q6k
                         : (w->ggml_type == 8)  ? k_gemm_q80 : NULL;
        if (bfn) {
            void* gp[6] = { (void*)&w->ptr, &s->d_q8_1, &y, &m, &n, &k };
            return (mp_cuLaunch(bfn, (unsigned int)n, 1, 1, 128, 1, 1, 0, s->stream, gp, NULL) == 0) ? 0 : -4;
        }
    }
    MhCUfunction deq_fn = (w->ggml_type == 12) ? k_deq_q4k_f16
                        : (w->ggml_type == 13) ? k_deq_q5k_f16
                        : (w->ggml_type == 14) ? k_deq_q6k_f16
                        : (w->ggml_type == 8)  ? k_deq_q80_f16 : NULL;
    if (!deq_fn) { mh_err("unsupported ggml_type in deq"); return -3; }
    size_t na = (size_t)m * (size_t)k;
    size_t nb = (size_t)n * (size_t)k;
    if ((na & 1u) != 0u) { mh_err("odd element count for f32_to_f16_vec2"); return -2; }
    if (mh_ensure(&s->d_a16, &s->a16_cap, na * 2u) != 0) return -2;
    if (mh_ensure(&s->d_b16, &s->b16_cap, nb * 2u) != 0) return -2;
    uint64_t n2a = (uint64_t)(na >> 1);
    void* pa[3] = { &x, &s->d_a16, &n2a };
    if (mp_cuLaunch(k_f32_to_f16_v2, (unsigned int)((n2a + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, pa, NULL) != 0) return -4;
    uint64_t blks = (uint64_t)n * ((uint64_t)k / (uint64_t)blk_e);
    void* dp[4] = { (void*)&w->ptr, &s->d_b16, &n, &k };
    if (mp_cuLaunch(deq_fn, (unsigned int)((blks + 3u) / 4u), 1, 1, 128, 1, 1, 0, s->stream, dp, NULL) != 0) return -4;
    return mh_lt_f16_gemm(s, m, n, k, s->d_a16, s->d_b16, y);
}

/* An untied MoE input table is only ever indexed by token ID. Keep
   original device indices and upload each requested row at most once. */
static int mh_ensure_embeddings(MhSession* s, const int32_t* ids, int count) {
    if (!s->embed_source) return 0;
    for (int i = 0; i < count; ++i) {
        int id = ids[i];
        if (id < 0 || id >= s->vocab) return -1;
        if (s->embed_ready[id]) continue;
        size_t pos = (size_t)id * s->embed_row_bytes;
        if (mp_cuH2D(s->embed.ptr + pos, s->embed_source + pos, s->embed_row_bytes) != 0) {
            mh_err("embedding row upload failed");
            return -4;
        }
        s->embed_ready[id] = 1;
    }
    return 0;
}

static int mh_embed_tokens(MhSession* s, MhCUdeviceptr d_ids, int32_t m, MhCUdeviceptr d_out) {
    int32_t h = s->hidden;
    if (s->embed.ggml_type == 12) {
        if ((h & 255) != 0) { mh_err("Q4_K embed requires hidden % 256 == 0"); return -3; }
        void* ep[6] = { &d_ids, &s->embed.ptr, &d_out, &m, &h, &s->vocab };
        return (mp_cuLaunch(k_embed_q4k, (unsigned int)(h >> 8), (unsigned int)m, 1, 32, 1, 1, 0, s->stream, ep, NULL) == 0) ? 0 : -4;
    }
    if (s->embed.ggml_type == 8) {
        if ((h & 31) != 0) { mh_err("Q8_0 embed requires hidden % 32 == 0"); return -3; }
        void* ep[6] = { &d_ids, &s->embed.ptr, &d_out, &m, &h, &s->vocab };
        return (mp_cuLaunch(k_embed_q8_0, (unsigned int)(h >> 5), (unsigned int)m, 1, 32, 1, 1, 0, s->stream, ep, NULL) == 0) ? 0 : -4;
    }
    if (s->embed.ggml_type == 0) {
        size_t tot_emb = (size_t)m * (size_t)h;
        void* ep[6] = { &d_ids, &s->embed.ptr, &d_out, &m, &h, &s->vocab };
        return (mp_cuLaunch(k_embed, (unsigned int)((tot_emb + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, ep, NULL) == 0) ? 0 : -4;
    }
    mh_err("unsupported embed ggml_type (expected F32, Q8_0, or Q4_K)");
    return -3;
}

static int mh_forward_body(MhSession* s, const int32_t* ids, int32_t m) {
    if (m <= 0 || s->kv_len + m > s->max_time) { mh_err("sequence exceeds max_time"); return -1; }
    for (int32_t i = 0; i < m; ++i) {
        if (ids[i] < 0 || ids[i] >= s->vocab) { mh_err("token id out of vocab range"); return -1; }
    }
    if (!s->embed.ptr || !s->final_norm.ptr) { mh_err("missing embed or final_norm weight"); return -1; }
    int32_t base_pos = s->kv_len;
    int32_t h = s->hidden, ff = s->inter;
    int32_t key_dim = s->lin_k_heads * s->lin_kd;
    int32_t val_dim = s->lin_v_heads * s->lin_vd;
    int32_t conv_dim = 2 * key_dim + val_dim;
    int32_t q_dim = s->n_heads * s->head_dim;
    int32_t kv_dim = s->n_kv_heads * s->head_dim;

    if (mp_cuH2D(s->d_ids, ids, (size_t)m * sizeof(int32_t)) != 0) { mh_err("ids H2D failed"); return -4; }
    if (mh_ensure_embeddings(s, ids, m) != 0) return -4;
    if (mh_embed_tokens(s, s->d_ids, m, s->d_x) != 0) return -4;

    int32_t unit1 = 1;
    for (int li = 0; li < s->layers; ++li) {
        MhLayer* l = &s->layer_arr[li];
        if (!l->in_norm.ptr || !l->post_norm.ptr) { mh_err("missing layer norm weight"); return -1; }
        void* np[7] = { &s->d_x, &l->in_norm.ptr, &s->d_norm, &m, &h, &s->eps, &unit1 };
        if (mp_cuLaunch(k_rmsnorm, (unsigned int)m, 1, 1, 256, 1, 1, 0, s->stream, np, NULL) != 0) return -4;

        if (l->is_linear) {
            if (!l->conv1d.ptr || !l->a_log.ptr || !l->dt_bias.ptr || !l->ssm_norm.ptr) {
                mh_err("missing linear attention weight"); return -1;
            }
            int q8_ok = 0;
            if (m <= MH_BATCH_DP4A_MAX && (h & 31) == 0 &&
                (l->in_qkv.ggml_type >= 8 || l->in_z.ggml_type >= 8 || l->in_a.ggml_type >= 8 || l->in_b.ggml_type >= 8)) {
                if (mh_launch_q8_1_batch(s, s->d_norm, m, h) != 0) return -4;
                q8_ok = 1;
            }
            if (mh_linear(s, &l->in_qkv, m, s->d_norm, s->d_qkv, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->in_z, m, s->d_norm, s->d_z, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->in_a, m, s->d_norm, s->d_a, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->in_b, m, s->d_norm, s->d_b, q8_ok) != 0) return -2;
            void* cp[6] = { &s->d_qkv, &l->conv1d.ptr, &l->conv_state, &s->d_qkv_act, &m, &conv_dim };
            if (mp_cuLaunch(k_conv1d, (unsigned int)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, cp, NULL) != 0) return -4;
            if (s->lin_kd == 128 && s->lin_vd == 128 && k_gdn_seq_opt) {
                void* gp[10] = { &s->d_qkv_act, &s->d_a, &s->d_b, &l->a_log.ptr, &l->dt_bias.ptr,
                                 &l->gdn_state, &s->d_y_tmp, &m, &s->lin_k_heads, &s->lin_v_heads };
                if (mp_cuLaunch(k_gdn_seq_opt, (unsigned int)s->lin_v_heads, 4, 1, 128, 1, 1, 0, s->stream, gp, NULL) != 0) return -4;
            } else {
                unsigned int smem = (unsigned int)((2 * s->lin_kd + 64) * sizeof(float));
                unsigned int bdim = (unsigned int)(((s->lin_vd + 31) / 32) * 32);
                void* gp[12] = { &s->d_qkv_act, &s->d_a, &s->d_b, &l->a_log.ptr, &l->dt_bias.ptr,
                                 &l->gdn_state, &s->d_y_tmp, &m, &s->lin_k_heads, &s->lin_v_heads, &s->lin_kd, &s->lin_vd };
                if (mp_cuLaunch(k_gdn_seq, (unsigned int)s->lin_v_heads, 1, 1, bdim, 1, 1, smem, s->stream, gp, NULL) != 0) return -4;
            }
            unsigned int rg_bdim = (unsigned int)(((s->lin_vd + 31) / 32) * 32);
            int32_t perm_k = (l->out_proj.ggml_type >= 8 && s->lin_k_heads > 0 &&
                              s->lin_v_heads > s->lin_k_heads && (s->lin_v_heads % s->lin_k_heads) == 0)
                             ? s->lin_k_heads : 0;
            MhCUdeviceptr rms_out = (perm_k > 0) ? s->d_qkv : s->d_y_tmp;
            void* rgp[8] = { &s->d_y_tmp, &s->d_z, &l->ssm_norm.ptr, &rms_out, &s->lin_v_heads, &s->lin_vd, &s->eps, &perm_k };
            if (mp_cuLaunch(k_rms_gated, (unsigned int)m, (unsigned int)s->lin_v_heads, 1, rg_bdim, 1, 1, 0, s->stream, rgp, NULL) != 0) return -4;
            if (mh_linear(s, &l->out_proj, m, rms_out, s->d_norm, 0) != 0) return -2;
        } else {
            if (!l->q_norm.ptr || !l->k_norm.ptr) { mh_err("missing attention q/k norm weight"); return -1; }
            int q8_ok = 0;
            if (m <= MH_BATCH_DP4A_MAX && (h & 31) == 0 &&
                (l->q_proj.ggml_type >= 8 || l->k_proj.ggml_type >= 8 || l->v_proj.ggml_type >= 8)) {
                if (mh_launch_q8_1_batch(s, s->d_norm, m, h) != 0) return -4;
                q8_ok = 1;
            }
            if (mh_linear(s, &l->q_proj, m, s->d_norm, s->d_q_raw, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->k_proj, m, s->d_norm, s->d_k, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->v_proj, m, s->d_norm, s->d_v, q8_ok) != 0) return -2;
            size_t q_tot = (size_t)m * (size_t)q_dim;
            void* sqp[6] = { &s->d_q_raw, &s->d_q, &s->d_gate, &m, &s->n_heads, &s->head_dim };
            if (mp_cuLaunch(k_split_qg, (unsigned int)((q_tot + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, sqp, NULL) != 0) return -4;
            int32_t qh_tot = m * s->n_heads;
            int32_t kh_tot = m * s->n_kv_heads;
            void* qnp[6] = { &s->d_q, &l->q_norm.ptr, &qh_tot, &s->head_dim, &s->eps, &unit1 };
            void* knp[6] = { &s->d_k, &l->k_norm.ptr, &kh_tot, &s->head_dim, &s->eps, &unit1 };
            if (mp_cuLaunch(k_rms_head, (unsigned int)qh_tot, 1, 1, 256, 1, 1, 0, s->stream, qnp, NULL) != 0) return -4;
            if (mp_cuLaunch(k_rms_head, (unsigned int)kh_tot, 1, 1, 256, 1, 1, 0, s->stream, knp, NULL) != 0) return -4;
            void* rqp[8] = { &s->d_q, &s->d_q_rot, &s->rope, &m, &base_pos, &s->n_heads, &s->head_dim, &s->rotary_dim };
            void* rkp[8] = { &s->d_k, &s->d_k_rot, &s->rope, &m, &base_pos, &s->n_kv_heads, &s->head_dim, &s->rotary_dim };
            if (mp_cuLaunch(k_rope, (unsigned int)((q_tot + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, rqp, NULL) != 0) return -4;
            size_t kv_tot = (size_t)m * (size_t)kv_dim;
            if (mp_cuLaunch(k_rope, (unsigned int)((kv_tot + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, rkp, NULL) != 0) return -4;
            int32_t kw_warps = m * s->n_kv_heads * (s->head_dim >> 5);
            void* kwp[11] = { &s->d_k_rot, &s->d_v, &l->k_cache, &l->k_scales, &l->v_cache, &l->v_scales,
                              &m, &base_pos, &s->max_time, &s->n_kv_heads, &s->head_dim };
            if (mp_cuLaunch(k_kv_write_q8, (unsigned int)((kw_warps + 7) / 8), 1, 1, 256, 1, 1, 0, s->stream, kwp, NULL) != 0) return -4;
            void* ap[11] = { &s->d_q_rot, &l->k_cache, &l->k_scales, &l->v_cache, &l->v_scales,
                             &s->d_gate, &s->d_attn, &base_pos, &s->max_time, &s->n_heads, &s->n_kv_heads };
            if (mp_cuLaunch(k_kv_attn_q8, (unsigned int)m, (unsigned int)s->n_heads, 1, 256, 1, 1, 0, s->stream, ap, NULL) != 0) return -4;
            if (mh_linear(s, &l->o_proj, m, s->d_attn, s->d_norm, 0) != 0) return -2;
        }

        int64_t n_add = (int64_t)m * (int64_t)h;
        void* addp[3] = { &s->d_x, &s->d_norm, &n_add };
        int use_moe = (s->num_experts > 0 && l->exp_gate.data && l->exp_up.data && l->exp_down.data && l->moe_gate.ptr);
        int q8_post = 0;
        if (!use_moe && m == 1 && k_add_rms_q8 && (h & 31) == 0 && (l->gate_proj.ggml_type >= 8 || l->up_proj.ggml_type >= 8)) {
            MhCUdeviceptr null_norm = (l->gate_proj.ggml_type >= 8 && l->up_proj.ggml_type >= 8) ? 0u : s->d_norm;
            void* fp[8] = { &s->d_x, &s->d_norm, &l->post_norm.ptr, &null_norm, &s->d_q8_1, &h, &s->eps, &unit1 };
            if (mp_cuLaunch(k_add_rms_q8, 1, 1, 1, 256, 1, 1, 0, s->stream, fp, NULL) != 0) return -4;
            q8_post = 1;
        } else {
            if (mp_cuLaunch(k_add_ip, (unsigned int)(((uint64_t)n_add + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, addp, NULL) != 0) return -4;
            void* np2[7] = { &s->d_x, &l->post_norm.ptr, &s->d_norm, &m, &h, &s->eps, &unit1 };
            if (mp_cuLaunch(k_rmsnorm, (unsigned int)m, 1, 1, 256, 1, 1, 0, s->stream, np2, NULL) != 0) return -4;
        }

        if (use_moe) {
            /* 1. GPU router projection */
            if (mh_linear(s, &l->moe_gate, m, s->d_norm, s->d_moe_logits, 0) != 0) return -2;
            if (mp_cuSync(s->stream) != 0) return -3;
            /* 2. CPU routed expert evaluation (host RAM weights, zero expert VRAM) */
            if (mp_cuD2H(s->h_moe_x, s->d_norm, (size_t)m * (size_t)h * sizeof(float)) != 0) return -4;
            if (mp_cuD2H(s->h_moe_logits, s->d_moe_logits, (size_t)m * (size_t)s->num_experts * sizeof(float)) != 0) return -4;
            int moe_slots = s->top_k < 64 ? s->top_k : 64;
            int32_t mrc = marrow_cpu_moe_route_and_eval_mt_c(
                m, h, s->num_experts, s->top_k, s->moe_inter,
                s->h_moe_logits, s->h_moe_x, s->h_moe_out,
                l->exp_gate.ggml_type, l->exp_gate.data,
                l->exp_up.ggml_type, l->exp_up.data,
                l->exp_down.ggml_type, l->exp_down.data,
                s->h_moe_tmp_g, s->h_moe_tmp_u, s->h_moe_tmp_d,
                moe_slots, l->exp_gate.is_mmap ? s->prefetch_experts : NULL, l->prefetched, l->expert_stride
            );
            if (mrc != 0) { mh_err("CPU MoE route/eval failed"); return -5; }
            if (mp_cuH2D(s->d_y_tmp, s->h_moe_out, (size_t)m * (size_t)h * sizeof(float)) != 0) return -4;
            /* 3. Optional GPU shared expert */
            if (s->shared_inter > 0 && l->sh_gate_proj.ptr && l->sh_up_proj.ptr && l->sh_down_proj.ptr) {
                MhCUdeviceptr gate_ptr = 0u;
                if (l->sh_gate_scalar.ptr) {
                    if (mh_linear(s, &l->sh_gate_scalar, m, s->d_norm, s->d_sh_gate, 0) != 0) return -2;
                    gate_ptr = s->d_sh_gate;
                }
                if (mh_linear(s, &l->sh_gate_proj, m, s->d_norm, s->d_sh_g, 0) != 0) return -2;
                if (mh_linear(s, &l->sh_up_proj, m, s->d_norm, s->d_sh_u, 0) != 0) return -2;
                uint64_t nsw = (uint64_t)m * (uint64_t)s->shared_inter;
                unsigned int sg = (unsigned int)(((nsw + 3u) / 4u + 255u) / 256u);
                void* svp[4] = { &s->d_sh_g, &s->d_sh_u, &s->d_sh_g, &nsw };
                if (mp_cuLaunch(k_swiglu_vec4, sg, 1, 1, 256, 1, 1, 0, s->stream, svp, NULL) != 0) return -4;
                if (mh_linear(s, &l->sh_down_proj, m, s->d_sh_g, s->d_norm, 0) != 0) return -2;
                void* sp[5] = { &s->d_y_tmp, &s->d_norm, &gate_ptr, &m, &h };
                if (mp_cuLaunch(k_sig_scale_add, (unsigned int)(((uint64_t)n_add + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, sp, NULL) != 0) return -4;
            }
            void* add_moe[3] = { &s->d_x, &s->d_y_tmp, &n_add };
            if (mp_cuLaunch(k_add_ip, (unsigned int)(((uint64_t)n_add + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, add_moe, NULL) != 0) return -4;
        } else {
            if (m == 1 && l->gate_proj.ggml_type == 12 && l->up_proj.ggml_type == 12) {
                if (!l->gate_proj.ptr || !l->up_proj.ptr) { mh_err("missing MLP gate/up weight"); return -1; }
                if (!q8_post && mh_launch_q8_1_batch(s, s->d_norm, 1, h) != 0) return -4;
                void* sp[6] = { &l->gate_proj.ptr, &l->up_proj.ptr, &s->d_q8_1, &s->d_mlp_g, &ff, &h };
                if (mp_cuLaunch(k_gemv_q4k_sw, (unsigned int)ff, 1, 1, 128, 1, 1, 0, s->stream, sp, NULL) != 0) return -4;
            } else {
                int q8_ok = q8_post;
                if (!q8_ok && m <= MH_BATCH_DP4A_MAX && (h & 31) == 0 && (l->gate_proj.ggml_type >= 8 || l->up_proj.ggml_type >= 8)) {
                    if (mh_launch_q8_1_batch(s, s->d_norm, m, h) != 0) return -4;
                    q8_ok = 1;
                }
                if (mh_linear(s, &l->gate_proj, m, s->d_norm, s->d_mlp_g, q8_ok) != 0) return -2;
                if (mh_linear(s, &l->up_proj, m, s->d_norm, s->d_mlp_u, q8_ok) != 0) return -2;
                uint64_t nsw = (uint64_t)m * (uint64_t)ff;
                unsigned int sg = (unsigned int)(((nsw + 3u) / 4u + 255u) / 256u);
                void* svp[4] = { &s->d_mlp_g, &s->d_mlp_u, &s->d_mlp_g, &nsw };
                if (mp_cuLaunch(k_swiglu_vec4, sg, 1, 1, 256, 1, 1, 0, s->stream, svp, NULL) != 0) return -4;
            }
            if (mh_linear(s, &l->down_proj, m, s->d_mlp_g, s->d_norm, 0) != 0) return -2;
            if (mp_cuLaunch(k_add_ip, (unsigned int)(((uint64_t)n_add + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, addp, NULL) != 0) return -4;
        }
    }
    s->kv_len += m;
    return 0;
}

static int mh_project_position(MhSession* s, int32_t pos_idx) {
    int32_t one = 1, unit1 = 1, h = s->hidden;
    MhCUdeviceptr row_x = s->d_x + (size_t)pos_idx * (size_t)h * sizeof(float);
    if (s->d_last_hidden && pos_idx >= 0) {
        if (mp_cuDtoD(s->d_last_hidden, row_x, (size_t)h * sizeof(float)) != 0) return -4;
    }
    void* fnp[7] = { &row_x, &s->final_norm.ptr, &s->d_norm, &one, &h, &s->eps, &unit1 };
    if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, fnp, NULL) != 0) return -4;
    const MhMat* head = s->tie_emb ? &s->embed : &s->lm_head;
    if (mh_linear(s, head, 1, s->d_norm, s->d_logits, 0) != 0) return -3;
    return 0;
}

static int (*mh_p_nvtxRangePushA)(const char*) = NULL;
static int (*mh_p_nvtxRangePop)(void) = NULL;
static int g_mh_nvtx_tried = 0;

static void mh_nvtx_init(void) {
    if (g_mh_nvtx_tried) return;
    g_mh_nvtx_tried = 1;
    void* mod = NULL;
#ifdef _WIN32
    mod = mh_open_lib("nvToolsExt64_1.dll");
    if (!mod) {
        const char* cp = getenv("CUDA_PATH");
        if (cp && cp[0]) {
            char buf[512];
            int n = snprintf(buf, sizeof(buf), "%s\\bin\\nvToolsExt64_1.dll", cp);
            if (n > 0 && (size_t)n < sizeof(buf)) mod = mh_open_lib(buf);
        }
    }
#else
    mod = mh_open_lib("libnvToolsExt.so");
    if (!mod) mod = mh_open_lib("libnvToolsExt.so.1");
#endif
    if (!mod) return;
    mh_p_nvtxRangePushA = (int (*)(const char*))mh_sym(mod, "nvtxRangePushA");
    mh_p_nvtxRangePop = (int (*)(void))mh_sym(mod, "nvtxRangePop");
    if (!mh_p_nvtxRangePushA || !mh_p_nvtxRangePop) {
        mh_p_nvtxRangePushA = NULL;
        mh_p_nvtxRangePop = NULL;
    }
}

static int mh_forward(MhSession* s, const int32_t* ids, int32_t m) {
    mh_nvtx_init();
    if (mh_p_nvtxRangePushA) (void)mh_p_nvtxRangePushA("marrow.hybrid_step");
    int rc = mh_forward_body(s, ids, m);
    if (rc == 0) rc = mh_project_position(s, m - 1);
    if (mh_p_nvtxRangePop) (void)mh_p_nvtxRangePop();
    return rc;
}

static int mh_snapshot_state(MhSession* s) {
    size_t key_dim = (size_t)s->lin_k_heads * (size_t)s->lin_kd;
    size_t val_dim = (size_t)s->lin_v_heads * (size_t)s->lin_vd;
    size_t conv_bytes = (2u * key_dim + val_dim) * 3u * sizeof(float);
    size_t gdn_bytes = (size_t)s->lin_v_heads * (size_t)s->lin_kd * (size_t)s->lin_vd * sizeof(float);
    if (mp_cuSync(s->stream) != 0) return -3;
    for (int i = 0; i < s->layers; ++i) {
        MhLayer* l = &s->layer_arr[i];
        if (!l->is_linear) continue;
        if (!l->conv_snap && mh_alloc_zero(&l->conv_snap, conv_bytes) != 0) return -3;
        if (!l->gdn_snap && mh_alloc_zero(&l->gdn_snap, gdn_bytes) != 0) return -3;
        if (mp_cuDtoD(l->conv_snap, l->conv_state, conv_bytes) != 0) return -4;
        if (mp_cuDtoD(l->gdn_snap, l->gdn_state, gdn_bytes) != 0) return -4;
    }
    if (!s->d_last_hidden_snap && mh_alloc_zero(&s->d_last_hidden_snap, (size_t)s->hidden * sizeof(float)) != 0) return -3;
    if (mp_cuDtoD(s->d_last_hidden_snap, s->d_last_hidden, (size_t)s->hidden * sizeof(float)) != 0) return -4;
    s->snap_kv_len = s->kv_len;
    s->has_snap = 1;
    return 0;
}

static int mh_restore_state(MhSession* s) {
    if (!s->has_snap) { mh_err("no snapshot available for rollback"); return -1; }
    size_t key_dim = (size_t)s->lin_k_heads * (size_t)s->lin_kd;
    size_t val_dim = (size_t)s->lin_v_heads * (size_t)s->lin_vd;
    size_t conv_bytes = (2u * key_dim + val_dim) * 3u * sizeof(float);
    size_t gdn_bytes = (size_t)s->lin_v_heads * (size_t)s->lin_kd * (size_t)s->lin_vd * sizeof(float);
    if (mp_cuSync(s->stream) != 0) return -3;
    for (int i = 0; i < s->layers; ++i) {
        MhLayer* l = &s->layer_arr[i];
        if (!l->is_linear) continue;
        if (mp_cuDtoD(l->conv_state, l->conv_snap, conv_bytes) != 0) return -4;
        if (mp_cuDtoD(l->gdn_state, l->gdn_snap, gdn_bytes) != 0) return -4;
    }
    if (mp_cuDtoD(s->d_last_hidden, s->d_last_hidden_snap, (size_t)s->hidden * sizeof(float)) != 0) return -4;
    s->kv_len = s->snap_kv_len;
    s->d_pos_dirty = 1;
    return 0;
}

MH_API int32_t marrow_hybrid_create(
    uint64_t* out_handle,
    const int32_t* shape,
    uint64_t shape_len,
    const int32_t* layer_is_linear,
    uint64_t linear_len,
    float rms_eps,
    float rope_theta
) {
    if (out_handle) *out_handle = 0;
    if (marrow_hybrid_init() != 0) return -1;
    if (!out_handle || !shape || shape_len < 15u || !layer_is_linear || linear_len < (uint64_t)(shape[3] > 0 ? shape[3] : 1)) {
        mh_err("invalid hybrid create args"); return -1;
    }
    int32_t max_time = shape[0], hidden = shape[1], inter = shape[2], layers = shape[3];
    int32_t vocab = shape[4], n_heads = shape[5], n_kv_heads = shape[6], head_dim = shape[7];
    int32_t rotary_dim = shape[8], lin_k_heads = shape[9], lin_v_heads = shape[10];
    int32_t lin_kd = shape[11], lin_vd = shape[12], conv_k = shape[13], tie_emb = shape[14];
    int32_t num_experts = (shape_len >= 19u) ? shape[15] : 0;
    int32_t top_k = (shape_len >= 19u) ? shape[16] : 0;
    int32_t moe_inter = (shape_len >= 19u) ? shape[17] : 0;
    int32_t shared_inter = (shape_len >= 19u) ? shape[18] : 0;
    if (max_time <= 0 || hidden <= 0 || inter <= 0 || layers <= 0 || vocab <= 0 ||
        n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 ||
        head_dim != 256 || rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
        lin_k_heads <= 0 || lin_v_heads < lin_k_heads || (lin_v_heads % lin_k_heads) != 0 ||
        lin_kd <= 0 || lin_vd <= 0 || lin_vd > 1024 || conv_k != 4 ||
        !(rope_theta > 0.0f) || !(rms_eps >= 0.0f) ||
        (num_experts < 0) ||
        (num_experts > 0 && (top_k <= 0 || top_k > num_experts || top_k > 64 || moe_inter <= 0 || shared_inter < 0))) {
        mh_err("unsupported or invalid hybrid model geometry");
        return -1;
    }
    MhSession* s = (MhSession*)calloc(1, sizeof(MhSession));
    if (!s) { mh_err("calloc MhSession failed"); return -2; }
    s->max_time = max_time; s->hidden = hidden; s->inter = inter;
    s->layers = layers; s->vocab = vocab; s->n_heads = n_heads;
    s->n_kv_heads = n_kv_heads; s->head_dim = head_dim; s->rotary_dim = rotary_dim;
    s->lin_k_heads = lin_k_heads; s->lin_v_heads = lin_v_heads;
    s->lin_kd = lin_kd; s->lin_vd = lin_vd;
    s->tie_emb = tie_emb; s->eps = rms_eps;
    s->num_experts = num_experts; s->top_k = top_k;
    s->moe_inter = moe_inter; s->shared_inter = shared_inter;

    if (mp_cuStreamCreate(&s->stream, 0u) != 0) {
        mh_err("cuStreamCreate failed"); marrow_hybrid_close((uint64_t)(uintptr_t)s); return -3;
    }

    size_t half = (size_t)s->rotary_dim / 2u;
    size_t rope_n = (size_t)s->max_time * (size_t)s->rotary_dim;
    float* hrope = (float*)calloc(rope_n, sizeof(float));
    if (!hrope) { mh_err("calloc rope failed"); marrow_hybrid_close((uint64_t)(uintptr_t)s); return -2; }
    for (int pos = 0; pos < s->max_time; ++pos) {
        float* r = hrope + (size_t)pos * (size_t)s->rotary_dim;
        for (size_t p = 0; p < half; ++p) {
            double ang = (double)pos * pow((double)rope_theta, -((double)(p * 2u)) / (double)s->rotary_dim);
            r[p] = (float)cos(ang); r[p + half] = (float)sin(ang);
        }
    }
    int alloc_err = 0;
    alloc_err |= mh_alloc_zero(&s->rope, rope_n * sizeof(float));
    if (!alloc_err && mp_cuH2D(s->rope, hrope, rope_n * sizeof(float)) != 0) alloc_err = -1;
    free(hrope);

    size_t mt = (size_t)s->max_time, h = (size_t)s->hidden, ff = (size_t)s->inter;
    size_t key_dim = (size_t)s->lin_k_heads * (size_t)s->lin_kd;
    size_t val_dim = (size_t)s->lin_v_heads * (size_t)s->lin_vd;
    size_t conv_dim = 2u * key_dim + val_dim;
    size_t q_dim = (size_t)s->n_heads * (size_t)s->head_dim;
    size_t kv_dim = (size_t)s->n_kv_heads * (size_t)s->head_dim;
    alloc_err |= mh_alloc_zero(&s->d_ids, mt * sizeof(int32_t));
    alloc_err |= mh_alloc_zero(&s->d_pos, sizeof(int32_t));
    s->d_pos_dirty = 1;
    if (mp_cuMemHostAlloc) {
        void* p_id = NULL;
        void* p_ag = NULL;
        if (mp_cuMemHostAlloc(&p_id, sizeof(int32_t), 0u) == 0) s->h_id_pin = (int32_t*)p_id;
        if (mp_cuMemHostAlloc(&p_ag, sizeof(int32_t), 0u) == 0) s->h_argmax_pin = (int32_t*)p_ag;
    }
    alloc_err |= mh_alloc_zero(&s->d_x, mt * h * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_norm, mt * h * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_qkv, mt * conv_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_qkv_act, mt * conv_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_z, mt * val_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_a, mt * (size_t)s->lin_v_heads * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_b, mt * (size_t)s->lin_v_heads * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_y_tmp, mt * (val_dim > h ? val_dim : h) * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_q_raw, mt * q_dim * 2u * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_q, mt * q_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_q_rot, mt * q_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_k, mt * kv_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_k_rot, mt * kv_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_v, mt * kv_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_gate, mt * q_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_attn, mt * q_dim * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mlp_g, mt * ff * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mlp_u, mt * ff * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_logits, (size_t)s->vocab * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_argmax, sizeof(int32_t));
    alloc_err |= mh_alloc_zero(&s->d_arg_vals, MH_ARGMAX_PARTS * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_arg_ids, MH_ARGMAX_PARTS * sizeof(int32_t));
    /* MTP scratch */
    alloc_err |= mh_alloc_zero(&s->d_last_hidden, h * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mtp_tok, sizeof(int32_t));
    alloc_err |= mh_alloc_zero(&s->d_mtp_emb, h * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mtp_en, h * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mtp_hn, h * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mtp_cat, h * 2u * sizeof(float));
    alloc_err |= mh_alloc_zero(&s->d_mtp_h, h * sizeof(float));

    if (s->num_experts > 0) {
        alloc_err |= mh_alloc_zero(&s->d_moe_logits, mt * (size_t)s->num_experts * sizeof(float));
        if (s->shared_inter > 0) {
            alloc_err |= mh_alloc_zero(&s->d_sh_g, mt * (size_t)s->shared_inter * sizeof(float));
            alloc_err |= mh_alloc_zero(&s->d_sh_u, mt * (size_t)s->shared_inter * sizeof(float));
            alloc_err |= mh_alloc_zero(&s->d_sh_gate, mt * sizeof(float));
        }
        int moe_slots = s->top_k < 64 ? s->top_k : 64;
        s->h_moe_x = (float*)calloc(mt * h, sizeof(float));
        s->h_moe_logits = (float*)calloc(mt * (size_t)s->num_experts, sizeof(float));
        s->h_moe_out = (float*)calloc(mt * h, sizeof(float));
        s->h_moe_tmp_g = (float*)calloc((size_t)moe_slots * (size_t)s->moe_inter, sizeof(float));
        s->h_moe_tmp_u = (float*)calloc((size_t)moe_slots * (size_t)s->moe_inter, sizeof(float));
        s->h_moe_tmp_d = (float*)calloc((size_t)moe_slots * h, sizeof(float));
        if (!s->h_moe_x || !s->h_moe_logits || !s->h_moe_out || !s->h_moe_tmp_g || !s->h_moe_tmp_u || !s->h_moe_tmp_d) {
            alloc_err = -1;
        }
    }

    size_t max_k = h > ff ? h : ff;
    if (val_dim > max_k) max_k = val_dim;
    if (q_dim > max_k) max_k = q_dim;
    if (h * 2u > max_k) max_k = h * 2u;
    if ((size_t)s->shared_inter > max_k) max_k = (size_t)s->shared_inter;
    alloc_err |= mh_alloc_zero(&s->d_q8_1, (size_t)MH_BATCH_DP4A_MAX * ((max_k + 31u) / 32u) * 48u);
    s->ws_cap = 16u * 1024u * 1024u;
    if (mp_cuMemAlloc(&s->d_ws, s->ws_cap) != 0) { s->d_ws = 0; s->ws_cap = 0; alloc_err = -1; }

    s->layer_arr = (MhLayer*)calloc((size_t)s->layers, sizeof(MhLayer));
    if (!s->layer_arr) alloc_err = -1;
    for (int i = 0; !alloc_err && i < s->layers; ++i) {
        MhLayer* l = &s->layer_arr[i];
        l->is_linear = layer_is_linear[i] ? 1 : 0;
        if (l->is_linear) {
            alloc_err |= mh_alloc_zero(&l->conv_state, conv_dim * 3u * sizeof(float));
            alloc_err |= mh_alloc_zero(&l->gdn_state, (size_t)s->lin_v_heads * (size_t)s->lin_kd * (size_t)s->lin_vd * sizeof(float));
        } else {
            size_t kc = (size_t)s->n_kv_heads * mt * (size_t)s->head_dim;
            size_t sc = (size_t)s->n_kv_heads * mt * (size_t)(s->head_dim / 32);
            alloc_err |= mh_alloc_zero(&l->k_cache, kc);
            alloc_err |= mh_alloc_zero(&l->v_cache, kc);
            alloc_err |= mh_alloc_zero(&l->k_scales, sc * 2u);
            alloc_err |= mh_alloc_zero(&l->v_scales, sc * 2u);
        }
    }
    if (alloc_err != 0) {
        mh_err("CUDA OOM while allocating hybrid session buffers");
        marrow_hybrid_close((uint64_t)(uintptr_t)s);
        return -3;
    }
    *out_handle = (uint64_t)(uintptr_t)s;
    return 0;
}

MH_API int32_t marrow_hybrid_load_tensor(
    uint64_t handle, const uint8_t* name_ptr, uint64_t name_len,
    int32_t ggml_type, const uint8_t* data, uint64_t byte_len, int32_t rows, int32_t cols
) {
    if (!handle || !name_ptr || name_len == 0 || name_len >= 512 || !data || byte_len == 0 || rows <= 0 || cols <= 0) {
        mh_err("invalid args to marrow_hybrid_load_tensor"); return -1;
    }
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    uint64_t numel = (uint64_t)rows * (uint64_t)cols;
    uint64_t expect_bytes = 0u;
    if (ggml_type == 0) expect_bytes = numel * 4u;
    else if (ggml_type == 1) expect_bytes = numel * 2u;
    else if (ggml_type == 8 && (cols % 32) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 32u) * 34u;
    else if (ggml_type == 12 && (cols % 256) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 256u) * 144u;
    else if (ggml_type == 13 && (cols % 256) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 256u) * 176u;
    else if (ggml_type == 14 && (cols % 256) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 256u) * 210u;
    else { mh_err("unsupported ggml_type or unaligned cols in load_tensor"); return -1; }
    if (byte_len != expect_bytes) { mh_err("tensor byte_len mismatch"); return -1; }

    char name[512];
    memcpy(name, name_ptr, (size_t)name_len); name[name_len] = '\0';
    MhSession* s = (MhSession*)(uintptr_t)handle;

    /* Route 3D MoE expert tensors into host RAM (zero expert VRAM). */
    MhHostMat* hm = mh_find_host_mat(s, name);
    if (hm) {
        if (!mh_expert_shape(s, name, rows, cols)) {
            mh_err("expert dimensions disagree with model shape");
            return -2;
        }
        mh_free_host_mat(hm);
        hm->data = (uint8_t*)malloc((size_t)byte_len);
        if (!hm->data) { mh_err("host OOM for MoE expert tensor"); return -3; }
        memcpy(hm->data, data, (size_t)byte_len);
        hm->bytes = (size_t)byte_len;
        hm->ggml_type = ggml_type;
        hm->rows = rows;
        hm->cols = cols;
        return 0;
    }

    MhMat* m = mh_find_mat(s, name);
    if (!m) { mh_err("unknown hybrid tensor name"); return -2; }
    if (m == &s->embed && ggml_type != 0 && ggml_type != 8 && ggml_type != 12) {
        mh_err("embed_tokens only supports F32, Q8_0, or Q4_K"); return -2;
    }
    mh_free_mat(m);

    if (ggml_type == 0 && cols >= 1024 && (cols % 8) == 0 &&
        (strstr(name, "out_proj.weight") != NULL || strstr(name, "in_proj_a.weight") != NULL || strstr(name, "in_proj_b.weight") != NULL)) {
        MhCUdeviceptr d_tmp = 0;
        if (mp_cuMemAlloc(&d_tmp, (size_t)byte_len) != 0) { mh_err("oom staging f32"); return -3; }
        if (mp_cuH2D(d_tmp, data, (size_t)byte_len) != 0) { mp_cuMemFree(d_tmp); mh_err("h2d staging failed"); return -4; }
        if (mp_cuMemAlloc(&m->ptr, (size_t)(numel * 2u)) != 0) { mp_cuMemFree(d_tmp); mh_err("oom f16"); return -3; }
        uint64_t n2 = numel >> 1;
        void* cp[3] = { &d_tmp, &m->ptr, &n2 };
        MhCUresult lrc = mp_cuLaunch(k_f32_to_f16_v2, (unsigned int)((n2 + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, cp, NULL);
        MhCUresult src = mp_cuSync(s->stream);
        mp_cuMemFree(d_tmp);
        if (lrc != 0 || src != 0) { mh_free_mat(m); mh_err("f32_to_f16 conversion failed"); return -4; }
        m->ggml_type = 1; m->rows = rows; m->cols = cols;
        return 0;
    }
    if (mp_cuMemAlloc(&m->ptr, (size_t)byte_len) != 0) { mh_err("oom uploading tensor"); return -3; }
    if (mp_cuH2D(m->ptr, data, (size_t)byte_len) != 0) { mh_free_mat(m); mh_err("h2d failed"); return -4; }
    m->ggml_type = ggml_type; m->rows = rows; m->cols = cols;
    return 0;
}

enum { MH_PREFETCH_OFF, MH_PREFETCH_GPU, MH_PREFETCH_AUTO, MH_PREFETCH_ROUTED, MH_PREFETCH_ALL };

static int mh_mmap_prefetch_mode(void) {
    const char* v = getenv("MARROW_MMAP_PREFETCH");
    if (!v || !v[0]) return MH_PREFETCH_AUTO;
    if (!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "false")) return MH_PREFETCH_OFF;
    if (!strcmp(v, "gpu")) return MH_PREFETCH_GPU;
    if (!strcmp(v, "all") || !strcmp(v, "1")) return MH_PREFETCH_ALL;
    if (!strcmp(v, "routed")) return MH_PREFETCH_ROUTED;
    return MH_PREFETCH_AUTO;
}

#ifdef _WIN32
typedef struct {
    void* VirtualAddress;
    size_t NumberOfBytes;
} MhMemoryRangeEntry;

typedef struct {
    uint32_t dwLength;
    uint32_t dwMemoryLoad;
    uint64_t ullTotalPhys;
    uint64_t ullAvailPhys;
    uint64_t ullTotalPageFile;
    uint64_t ullAvailPageFile;
    uint64_t ullTotalVirtual;
    uint64_t ullAvailVirtual;
    uint64_t ullAvailExtendedVirtual;
} MhMemoryStatusEx;

typedef int (__stdcall *mh_fn_PrefetchVirtualMemory_t)(void* proc, size_t count, MhMemoryRangeEntry* entries, uint32_t flags);
typedef int (__stdcall *mh_fn_GlobalMemoryStatusEx_t)(MhMemoryStatusEx* status);

static mh_fn_PrefetchVirtualMemory_t mh_get_prefetch_fn(void) {
    static int resolved = 0;
    static mh_fn_PrefetchVirtualMemory_t fn = NULL;
    if (!resolved) {
        resolved = 1;
        void* k32 = (void*)LoadLibraryA("kernel32.dll");
        if (k32) fn = (mh_fn_PrefetchVirtualMemory_t)mh_sym(k32, "PrefetchVirtualMemory");
    }
    return fn;
}

/* Submit only the selected experts as a single scatter read before dispatch. */
static void mh_prefetch_selected(uint64_t* seen, const int* picked, int count,
    const uint8_t* gate, size_t gate_bytes, const uint8_t* up, size_t up_bytes,
    const uint8_t* down, size_t down_bytes) {
    mh_fn_PrefetchVirtualMemory_t pvm = mh_get_prefetch_fn();
    if (!pvm || count < 1 || count > 64) return;
    MhMemoryRangeEntry ranges[3 * 64];
    const uint8_t* data[] = {gate, up, down};
    const size_t sizes[] = {gate_bytes, up_bytes, down_bytes};
    int n = 0;
    for (int k = 0; k < count; ++k) {
        unsigned int e = (unsigned int)picked[k];
        if (e < 512u) {
            uint64_t bit = UINT64_C(1) << (e % 64u);
            if (seen[e / 64u] & bit) continue;
            seen[e / 64u] |= bit;
        }
        for (int mat = 0; mat < (up_bytes ? 3 : 1); ++mat) {
            ranges[n].VirtualAddress = (void*)(data[mat] + (size_t)e * sizes[mat]);
            ranges[n++].NumberOfBytes = sizes[mat];
        }
    }
    if (n) (void)pvm((void*)(intptr_t)-1, (size_t)n, ranges, 0u);
}

static uint64_t mh_total_phys_ram_bytes(void) {
    static int resolved = 0;
    static mh_fn_GlobalMemoryStatusEx_t fn = NULL;
    if (!resolved) {
        resolved = 1;
        void* k32 = (void*)LoadLibraryA("kernel32.dll");
        if (k32) fn = (mh_fn_GlobalMemoryStatusEx_t)mh_sym(k32, "GlobalMemoryStatusEx");
    }
    if (!fn) return 0u;
    MhMemoryStatusEx ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = (uint32_t)sizeof(ms);
    return fn(&ms) ? ms.ullTotalPhys : 0u;
}

static void mh_prefetch_mmap_range(const void* base, size_t len) {
    if (!base || len == 0u) return;
    mh_fn_PrefetchVirtualMemory_t pvm = mh_get_prefetch_fn();
    if (!pvm) return;
    const size_t chunk_max = 512u * 1024u * 1024u;
    const uint8_t* ptr = (const uint8_t*)base;
    size_t rem = len;
    while (rem > 0u) {
        size_t take = (rem < chunk_max) ? rem : chunk_max;
        MhMemoryRangeEntry entry;
        entry.VirtualAddress = (void*)ptr;
        entry.NumberOfBytes = take;
        (void)pvm((void*)(intptr_t)-1, 1u, &entry, 0u);
        ptr += take;
        rem -= take;
    }
}
#else
static uint64_t mh_total_phys_ram_bytes(void) {
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || psize <= 0) return 0u;
    return (uint64_t)pages * (uint64_t)psize;
}

static void mh_prefetch_mmap_range(const void* base, size_t len) {
    if (!base || len == 0u) return;
    (void)madvise((void*)base, len, MADV_WILLNEED);
}
#endif

/* A session owns one file mapping. The loader supplies validated tensor spans. */
static int mh_map_model(MhSession* s, const uint8_t* path_ptr, uint64_t path_len) {
    if (!s || !path_ptr || !path_len || path_len >= 2048 || memchr(path_ptr, 0, (size_t)path_len)) {
        mh_err("invalid hybrid model path");
        return -1;
    }
    char path[2048];
    memcpy(path, path_ptr, (size_t)path_len);
    path[path_len] = '\0';

    void* base = NULL;
    size_t fsize = 0;
#ifdef _WIN32
#ifdef MARROW_HYBRID_EMBEDDED
    void* hfile = CreateFileA(path, MH_GENERIC_READ, MH_FILE_SHARE_READ, NULL, MH_OPEN_EXISTING, MH_FILE_ATTRIBUTE_NORMAL | MH_FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hfile == MH_INVALID_HANDLE) { mh_err("CreateFileA failed for hybrid model"); return -2; }
    int64_t fsz_i64 = 0;
    if (!GetFileSizeEx(hfile, &fsz_i64) || fsz_i64 < 72) {
        CloseHandle(hfile); mh_err("invalid hybrid model file size"); return -2;
    }
    fsize = (size_t)fsz_i64;
    void* hmap = CreateFileMappingA(hfile, NULL, MH_PAGE_READONLY, 0, 0, NULL);
    if (!hmap) { CloseHandle(hfile); mh_err("CreateFileMappingA failed for hybrid model"); return -2; }
    base = MapViewOfFile(hmap, MH_FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hmap); CloseHandle(hfile); mh_err("MapViewOfFile failed for hybrid model"); return -2; }
    s->mmap_file = hfile;
    s->mmap_mapping = hmap;
#else
    HANDLE hfile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hfile == INVALID_HANDLE_VALUE) { mh_err("CreateFileA failed for hybrid model"); return -2; }
    LARGE_INTEGER li;
    if (!GetFileSizeEx(hfile, &li) || li.QuadPart < 72) {
        CloseHandle(hfile); mh_err("invalid hybrid model file size"); return -2;
    }
    fsize = (size_t)li.QuadPart;
    HANDLE hmap = CreateFileMappingA(hfile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hmap) { CloseHandle(hfile); mh_err("CreateFileMappingA failed for hybrid model"); return -2; }
    base = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hmap); CloseHandle(hfile); mh_err("MapViewOfFile failed for hybrid model"); return -2; }
    s->mmap_file = (void*)hfile;
    s->mmap_mapping = (void*)hmap;
#endif
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { mh_err("open failed for hybrid model"); return -2; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 72) {
        close(fd); mh_err("invalid hybrid model file size"); return -2;
    }
    fsize = (size_t)st.st_size;
    base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) { mh_err("mmap failed for hybrid model"); return -2; }
#endif
    s->mmap_base = base;
    s->mmap_len = fsize;

#ifdef _WIN32
    int mode = mh_mmap_prefetch_mode();
    s->prefetch_experts = mode == MH_PREFETCH_AUTO || mode == MH_PREFETCH_ROUTED ? mh_prefetch_selected : NULL;
#endif
    return 0;
}

static int mh_bind_expert(MhSession* s, const char* name, int type, int rows, int cols,
                          uint64_t offset, uint64_t len) {
    MhHostMat* hm = mh_find_host_mat(s, name);
    if (!hm || !mh_expert_shape(s, name, rows, cols) || !len || offset > s->mmap_len ||
        len > s->mmap_len - offset || offset % 4u || marrow_cpu_mat_bytes_c(type, rows, cols) != len) {
        mh_err("invalid mapped expert tensor");
        return -4;
    }
    mh_free_host_mat(hm);
    hm->data = (uint8_t*)s->mmap_base + offset;
    hm->bytes = (size_t)len;
    hm->ggml_type = type;
    hm->rows = rows;
    hm->cols = cols;
    hm->is_mmap = 1;
    return 0;
}

MH_API int32_t marrow_hybrid_load_mrw(
    uint64_t handle, const uint8_t* path_ptr, uint64_t path_len,
    uint64_t toc_offset, uint64_t toc_len, uint64_t n_tensors,
    uint64_t* out_ggml, uint64_t* out_f32
) {
    if (!handle || !path_ptr || path_len == 0 || path_len >= 2048 || toc_len == 0 || n_tensors == 0) {
        mh_err("invalid args to marrow_hybrid_load_mrw"); return -1;
    }
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    mh_close_mmap(s);

    if (mh_map_model(s, path_ptr, path_len)) return -2;
    const size_t fsize = s->mmap_len;
    const uint8_t* raw = (const uint8_t*)s->mmap_base;
    uint32_t version = fsize >= 72 ? mh_rd_u32(raw + 8) : 0;
    int grouped = version == 2;
    if ((version != 1 && !grouped) || (grouped && s->num_experts <= 0) ||
        toc_offset > fsize || toc_len > fsize - toc_offset) {
        mh_close_mmap(s); mh_err("MRW1 TOC out of bounds"); return -3;
    }
    int prefetch_on = mh_mmap_prefetch_mode();
    uint64_t pos = toc_offset;
    uint64_t toc_end = toc_offset + toc_len;
    uint64_t gpu_min = UINT64_MAX, gpu_max = 0u, gpu_bytes = 0u;
    uint64_t moe_min = UINT64_MAX, moe_max = 0u, moe_bytes = 0u;
    int has_gpu = 0, has_moe = 0;
    uint64_t embed_start = 0, embed_end = 0;
    const char embed_key[] = "model.language_model.embed_tokens.weight";
    uint64_t projections = 0, group_start = 0, next_slice = 0;

    /* Pass 1: validate TOC entries and compute GPU/MoE byte spans for sequential prefetch. */
    for (uint64_t i = 0; i < n_tensors; ++i) {
        if (pos + 4u > toc_end) { mh_close_mmap(s); mh_err("truncated MRW1 TOC name_len"); return -3; }
        uint32_t name_len = mh_rd_u32(raw + pos); pos += 4u;
        if (name_len == 0u || name_len >= 512u || pos + name_len + 32u > toc_end) {
            mh_close_mmap(s); mh_err("invalid MRW1 TOC entry"); return -3;
        }
        int lazy_embed = grouped && !s->tie_emb && name_len == sizeof(embed_key) - 1 &&
            memcmp(raw + pos, embed_key, name_len) == 0;
        pos += name_len;
        int32_t ggml_type = mh_rd_i32(raw + pos); pos += 4u;
        int32_t rows = mh_rd_i32(raw + pos); pos += 4u;
        int32_t cols = mh_rd_i32(raw + pos); pos += 4u;
        uint8_t is_host_moe = raw[pos]; pos += 4u;
        uint64_t data_offset = mh_rd_u64(raw + pos); pos += 8u;
        uint64_t data_len = mh_rd_u64(raw + pos); pos += 8u;
        if (rows <= 0 || cols <= 0 || data_offset > fsize || data_len > fsize - data_offset) {
            mh_close_mmap(s); mh_err("MRW1 tensor data out of bounds"); return -3;
        }
        uint64_t numel = (uint64_t)rows * (uint64_t)cols;
        uint64_t expect_bytes = 0u;
        if (ggml_type == 0) expect_bytes = numel * 4u;
        else if (ggml_type == 1) expect_bytes = numel * 2u;
        else if (ggml_type == 8 && (cols % 32) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 32u) * 34u;
        else if (ggml_type == 12 && (cols % 256) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 256u) * 144u;
        else if (ggml_type == 13 && (cols % 256) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 256u) * 176u;
        else if (ggml_type == 14 && (cols % 256) == 0) expect_bytes = (uint64_t)rows * ((uint64_t)cols / 256u) * 210u;
        else { mh_close_mmap(s); mh_err("unsupported ggml_type in MRW1"); return -3; }
        if (data_len != expect_bytes) { mh_close_mmap(s); mh_err("MRW1 tensor byte_len mismatch"); return -3; }
        uint64_t data_end = data_offset + data_len;
        if (lazy_embed) {
            if (rows != s->vocab || cols != s->hidden || embed_end || is_host_moe) {
                mh_close_mmap(s); mh_err("invalid MRW1 input embedding"); return -3;
            }
            embed_start = data_offset;
            embed_end = data_end;
        }
        if (grouped && is_host_moe) {
            /* TOC lengths are logical bytes across every expert, but the
               first three offsets reference adjacent slices of expert 0. */
            uint64_t layer = projections / 3, part = projections % 3;
            if (!part) group_start = next_slice = data_offset;
            if (layer >= (uint64_t)s->layers || data_offset != next_slice ||
                !data_len || data_len % s->num_experts) {
                mh_close_mmap(s); mh_err("invalid MRW1 expert slice"); return -3;
            }
            char name[512];
            memcpy(name, raw + pos - 32 - name_len, name_len);
            name[name_len] = 0;
            MhLayer* l = &s->layer_arr[layer];
            MhHostMat* expected[] = {&l->exp_gate, &l->exp_up, &l->exp_down};
            if (mh_find_host_mat(s, name) != expected[part]) {
                mh_close_mmap(s); mh_err("invalid MRW1 expert order"); return -3;
            }
            next_slice += data_len / s->num_experts;
            if (part == 2) {
                uint64_t stride = next_slice - group_start;
                if (stride > (fsize - group_start) / s->num_experts) {
                    mh_close_mmap(s); mh_err("truncated MRW1 expert group"); return -3;
                }
                l->expert_stride = (size_t)stride;
                data_end = group_start + stride * s->num_experts;
            }
            projections++;
        }
        if (is_host_moe) {
            has_moe = 1;
            if (data_offset < moe_min) moe_min = data_offset;
            if (data_end > moe_max) moe_max = data_end;
            moe_bytes += data_len;
        } else {
            has_gpu = 1;
            if (data_offset < gpu_min) gpu_min = data_offset;
            if (data_end > gpu_max) gpu_max = data_end;
            gpu_bytes += data_len;
        }
    }

    if (grouped && projections != (uint64_t)s->layers * 3u) {
        mh_close_mmap(s); mh_err("missing MRW1 expert group"); return -3;
    }
    const uint64_t gap_allow = 64u * 1024u * 1024u;
    if (prefetch_on && has_gpu && gpu_max > gpu_min && (gpu_max - gpu_min) <= gpu_bytes + gap_allow) {
#if defined(_WIN32) && defined(MARROW_HYBRID_EMBEDDED)
        double before = shim_host_now_ms();
#endif
        if (embed_end && embed_start >= gpu_min && embed_end <= gpu_max) {
            mh_prefetch_mmap_range(raw + gpu_min, (size_t)(embed_start - gpu_min));
            mh_prefetch_mmap_range(raw + embed_end, (size_t)(gpu_max - embed_end));
            gpu_bytes -= embed_end - embed_start;
        } else {
            mh_prefetch_mmap_range(raw + gpu_min, (size_t)(gpu_max - gpu_min));
        }
#if defined(_WIN32) && defined(MARROW_HYBRID_EMBEDDED)
        /* A contiguous read above 16 GiB/s is a cache hint. Avoid hundreds of
           scatter requests on repeat launches. This only changes I/O hints. */
        double elapsed = shim_host_now_ms() - before;
        if (prefetch_on == MH_PREFETCH_AUTO && elapsed > 0.0 &&
            (double)gpu_bytes > elapsed * (16.0 * 1024 * 1024 * 1024 / 1000.0)) {
            s->prefetch_experts = NULL;
        }
#endif
    }

    /* Pass 2: upload GPU-resident tensors and bind host-resident MoE views directly to mmap. */
    pos = toc_offset;
    uint64_t n_ggml = 0;
    uint64_t n_f32 = 0;
    uint64_t n_host_moe = 0;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint32_t name_len = mh_rd_u32(raw + pos); pos += 4u;
        const uint8_t* name_ptr = raw + pos; pos += name_len;
        int32_t ggml_type = mh_rd_i32(raw + pos); pos += 4u;
        int32_t rows = mh_rd_i32(raw + pos); pos += 4u;
        int32_t cols = mh_rd_i32(raw + pos); pos += 4u;
        uint8_t is_host_moe = raw[pos]; pos += 4u;
        uint64_t data_offset = mh_rd_u64(raw + pos); pos += 8u;
        uint64_t data_len = mh_rd_u64(raw + pos); pos += 8u;

        char name[512];
        memcpy(name, name_ptr, name_len); name[name_len] = '\0';
        const uint8_t* tdata = raw + data_offset;
        if (is_host_moe) {
            if (mh_bind_expert(s, name, ggml_type, rows, cols, data_offset, data_len)) {
                mh_close_mmap(s);
                return -4;
            }
            n_host_moe += 1u;
            n_ggml += 1u;
            continue;
        }
        MhMat* m = mh_find_mat(s, name);
        if (!m) { mh_close_mmap(s); mh_err("unknown hybrid tensor in MRW1"); return -4; }
        if (m == &s->embed && ggml_type != 0 && ggml_type != 8 && ggml_type != 12) {
            mh_close_mmap(s); mh_err("embed_tokens only supports F32, Q8_0, or Q4_K"); return -4;
        }
        mh_free_mat(m);
        if (mp_cuMemAlloc(&m->ptr, (size_t)data_len) != 0) { mh_close_mmap(s); mh_err("oom uploading MRW1 tensor"); return -5; }
        if (m == &s->embed && embed_end) {
            s->embed_ready = (uint8_t*)calloc((size_t)s->vocab, 1);
            if (!s->embed_ready) { mh_close_mmap(s); mh_err("oom tracking embeddings"); return -5; }
            s->embed_source = tdata;
            s->embed_row_bytes = (size_t)data_len / s->vocab;
        } else if (mp_cuH2D(m->ptr, tdata, (size_t)data_len) != 0) {
            mh_free_mat(m); mh_close_mmap(s); mh_err("h2d failed for MRW1 tensor"); return -6;
        }
        m->ggml_type = ggml_type; m->rows = rows; m->cols = cols;
        if (ggml_type == 0) n_f32 += 1u;
        else n_ggml += 1u;
    }
    if (n_host_moe == 0u) {
        mh_close_mmap(s);
    } else if (prefetch_on == MH_PREFETCH_ALL && has_moe && moe_max > moe_min) {
        uint64_t ram = mh_total_phys_ram_bytes();
        if (ram && moe_bytes <= (ram * 3u) / 4u) {
            if ((moe_max - moe_min) <= moe_bytes + gap_allow) {
                mh_prefetch_mmap_range(raw + moe_min, (size_t)(moe_max - moe_min));
            } else {
                for (int li = 0; li < s->layers; ++li) {
                    MhLayer* l = &s->layer_arr[li];
                    if (l->expert_stride) {
                        mh_prefetch_mmap_range(l->exp_gate.data, l->expert_stride * s->num_experts);
                        continue;
                    }
                    if (l->exp_gate.is_mmap && l->exp_gate.data) mh_prefetch_mmap_range(l->exp_gate.data, l->exp_gate.bytes);
                    if (l->exp_up.is_mmap && l->exp_up.data) mh_prefetch_mmap_range(l->exp_up.data, l->exp_up.bytes);
                    if (l->exp_down.is_mmap && l->exp_down.data) mh_prefetch_mmap_range(l->exp_down.data, l->exp_down.bytes);
                }
            }
        }
    }
    if (out_ggml) *out_ggml = n_ggml;
    if (out_f32) *out_f32 = n_f32;
    return 0;
}

MH_API int32_t marrow_hybrid_has_mtp(uint64_t handle) {
    if (!handle) return 0;
    MhSession* s = (MhSession*)(uintptr_t)handle;
    return (s->mtp_enorm.ptr && s->mtp_hnorm.ptr && s->mtp_eh_proj.ptr && s->mtp_norm.ptr) ? 1 : 0;
}

MH_API int32_t marrow_hybrid_prefill(uint64_t handle, const int32_t* ids, int32_t count, float* out_logits) {
    if (!handle || !ids || count <= 0) return -1;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    mh_invalidate_graph(s);
    if (mh_forward(s, ids, count) != 0) return -2;
    if (mp_cuSync(s->stream) != 0) { mh_err("prefill sync failed"); return -3; }
    if (out_logits) {
        if (mp_cuD2H(out_logits, s->d_logits, (size_t)s->vocab * sizeof(float)) != 0) {
            mh_err("prefill logits D2H failed"); return -4;
        }
    }
    if (g_mh_debug) {
        float row0[4] = {0, 0, 0, 0};
        mp_cuD2H(row0, s->d_x, sizeof(row0));
        fprintf(stderr, "[MH_DBG] after prefill m=%d x[0..3]=%.4f %.4f %.4f %.4f\n", count, row0[0], row0[1], row0[2], row0[3]);
    }
    return 0;
}

static int mh_forward_decode1_devpos_graph(MhSession* s) {
    int32_t one = 1, unit1 = 1;
    int32_t h = s->hidden, ff = s->inter;
    int32_t key_dim = s->lin_k_heads * s->lin_kd;
    int32_t val_dim = s->lin_v_heads * s->lin_vd;
    int32_t conv_dim = 2 * key_dim + val_dim;
    int32_t q_dim = s->n_heads * s->head_dim;
    int32_t kv_dim = s->n_kv_heads * s->head_dim;

    if (mh_embed_tokens(s, s->d_ids, 1, s->d_x) != 0) return -4;

    for (int li = 0; li < s->layers; ++li) {
        MhLayer* l = &s->layer_arr[li];
        void* np[7] = { &s->d_x, &l->in_norm.ptr, &s->d_norm, &one, &h, &s->eps, &unit1 };
        if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, np, NULL) != 0) return -4;

        if (l->is_linear) {
            int q8_ok = 0;
            if ((h & 31) == 0 && (l->in_qkv.ggml_type >= 8 || l->in_z.ggml_type >= 8 || l->in_a.ggml_type >= 8 || l->in_b.ggml_type >= 8)) {
                if (mh_launch_q8_1_batch(s, s->d_norm, 1, h) != 0) return -4;
                q8_ok = 1;
            }
            if (mh_linear(s, &l->in_qkv, 1, s->d_norm, s->d_qkv, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->in_z, 1, s->d_norm, s->d_z, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->in_a, 1, s->d_norm, s->d_a, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->in_b, 1, s->d_norm, s->d_b, q8_ok) != 0) return -2;
            void* cp[6] = { &s->d_qkv, &l->conv1d.ptr, &l->conv_state, &s->d_qkv_act, &one, &conv_dim };
            if (mp_cuLaunch(k_conv1d, (unsigned int)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, cp, NULL) != 0) return -4;
            if (s->lin_kd == 128 && s->lin_vd == 128 && k_gdn_seq_opt) {
                void* gp[10] = { &s->d_qkv_act, &s->d_a, &s->d_b, &l->a_log.ptr, &l->dt_bias.ptr,
                                 &l->gdn_state, &s->d_y_tmp, &one, &s->lin_k_heads, &s->lin_v_heads };
                if (mp_cuLaunch(k_gdn_seq_opt, (unsigned int)s->lin_v_heads, 4, 1, 128, 1, 1, 0, s->stream, gp, NULL) != 0) return -4;
            } else {
                unsigned int smem = (unsigned int)((2 * s->lin_kd + 64) * sizeof(float));
                unsigned int bdim = (unsigned int)(((s->lin_vd + 31) / 32) * 32);
                void* gp[12] = { &s->d_qkv_act, &s->d_a, &s->d_b, &l->a_log.ptr, &l->dt_bias.ptr,
                                 &l->gdn_state, &s->d_y_tmp, &one, &s->lin_k_heads, &s->lin_v_heads, &s->lin_kd, &s->lin_vd };
                if (mp_cuLaunch(k_gdn_seq, (unsigned int)s->lin_v_heads, 1, 1, bdim, 1, 1, smem, s->stream, gp, NULL) != 0) return -4;
            }
            unsigned int rg_bdim = (unsigned int)(((s->lin_vd + 31) / 32) * 32);
            int32_t perm_k = (l->out_proj.ggml_type >= 8 && s->lin_k_heads > 0 &&
                              s->lin_v_heads > s->lin_k_heads && (s->lin_v_heads % s->lin_k_heads) == 0)
                             ? s->lin_k_heads : 0;
            MhCUdeviceptr rms_out = (perm_k > 0) ? s->d_qkv : s->d_y_tmp;
            void* rgp[8] = { &s->d_y_tmp, &s->d_z, &l->ssm_norm.ptr, &rms_out, &s->lin_v_heads, &s->lin_vd, &s->eps, &perm_k };
            if (mp_cuLaunch(k_rms_gated, 1, (unsigned int)s->lin_v_heads, 1, rg_bdim, 1, 1, 0, s->stream, rgp, NULL) != 0) return -4;
            if (mh_linear(s, &l->out_proj, 1, rms_out, s->d_norm, 0) != 0) return -2;
        } else {
            int q8_ok = 0;
            if ((h & 31) == 0 && (l->q_proj.ggml_type >= 8 || l->k_proj.ggml_type >= 8 || l->v_proj.ggml_type >= 8)) {
                if (mh_launch_q8_1_batch(s, s->d_norm, 1, h) != 0) return -4;
                q8_ok = 1;
            }
            if (mh_linear(s, &l->q_proj, 1, s->d_norm, s->d_q_raw, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->k_proj, 1, s->d_norm, s->d_k, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->v_proj, 1, s->d_norm, s->d_v, q8_ok) != 0) return -2;
            size_t q_tot = (size_t)q_dim;
            void* sqp[6] = { &s->d_q_raw, &s->d_q, &s->d_gate, &one, &s->n_heads, &s->head_dim };
            if (mp_cuLaunch(k_split_qg, (unsigned int)((q_tot + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, sqp, NULL) != 0) return -4;
            void* qnp[6] = { &s->d_q, &l->q_norm.ptr, &s->n_heads, &s->head_dim, &s->eps, &unit1 };
            void* knp[6] = { &s->d_k, &l->k_norm.ptr, &s->n_kv_heads, &s->head_dim, &s->eps, &unit1 };
            if (mp_cuLaunch(k_rms_head, (unsigned int)s->n_heads, 1, 1, 256, 1, 1, 0, s->stream, qnp, NULL) != 0) return -4;
            if (mp_cuLaunch(k_rms_head, (unsigned int)s->n_kv_heads, 1, 1, 256, 1, 1, 0, s->stream, knp, NULL) != 0) return -4;
            void* rqp[7] = { &s->d_q, &s->d_q_rot, &s->rope, &s->d_pos, &s->n_heads, &s->head_dim, &s->rotary_dim };
            void* rkp[7] = { &s->d_k, &s->d_k_rot, &s->rope, &s->d_pos, &s->n_kv_heads, &s->head_dim, &s->rotary_dim };
            if (mp_cuLaunch(k_rope_devpos, (unsigned int)((q_tot + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, rqp, NULL) != 0) return -4;
            size_t kv_tot = (size_t)kv_dim;
            if (mp_cuLaunch(k_rope_devpos, (unsigned int)((kv_tot + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, rkp, NULL) != 0) return -4;
            int32_t kw_warps = s->n_kv_heads * (s->head_dim >> 5);
            void* kwp[10] = { &s->d_k_rot, &s->d_v, &l->k_cache, &l->k_scales, &l->v_cache, &l->v_scales,
                              &s->d_pos, &s->max_time, &s->n_kv_heads, &s->head_dim };
            if (mp_cuLaunch(k_kv_write_q8_devpos, (unsigned int)((kw_warps + 7) / 8), 1, 1, 256, 1, 1, 0, s->stream, kwp, NULL) != 0) return -4;
            void* ap[11] = { &s->d_q_rot, &l->k_cache, &l->k_scales, &l->v_cache, &l->v_scales,
                             &s->d_gate, &s->d_attn, &s->d_pos, &s->max_time, &s->n_heads, &s->n_kv_heads };
            if (mp_cuLaunch(k_kv_attn_q8_devpos, 1, (unsigned int)s->n_heads, 1, 256, 1, 1, 0, s->stream, ap, NULL) != 0) return -4;
            if (mh_linear(s, &l->o_proj, 1, s->d_attn, s->d_norm, 0) != 0) return -2;
        }

        int64_t n_add = (int64_t)h;
        void* addp[3] = { &s->d_x, &s->d_norm, &n_add };
        int q8_post = 0;
        if (k_add_rms_q8 && (h & 31) == 0 && (l->gate_proj.ggml_type >= 8 || l->up_proj.ggml_type >= 8)) {
            MhCUdeviceptr null_norm = (l->gate_proj.ggml_type >= 8 && l->up_proj.ggml_type >= 8) ? 0u : s->d_norm;
            void* fp[8] = { &s->d_x, &s->d_norm, &l->post_norm.ptr, &null_norm, &s->d_q8_1, &h, &s->eps, &unit1 };
            if (mp_cuLaunch(k_add_rms_q8, 1, 1, 1, 256, 1, 1, 0, s->stream, fp, NULL) != 0) return -4;
            q8_post = 1;
        } else {
            if (mp_cuLaunch(k_add_ip, (unsigned int)(((uint64_t)n_add + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, addp, NULL) != 0) return -4;
            void* np2[7] = { &s->d_x, &l->post_norm.ptr, &s->d_norm, &one, &h, &s->eps, &unit1 };
            if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, np2, NULL) != 0) return -4;
        }
        if (l->gate_proj.ggml_type == 12 && l->up_proj.ggml_type == 12) {
            if (!q8_post && mh_launch_q8_1_batch(s, s->d_norm, 1, h) != 0) return -4;
            void* sp[6] = { &l->gate_proj.ptr, &l->up_proj.ptr, &s->d_q8_1, &s->d_mlp_g, &ff, &h };
            if (mp_cuLaunch(k_gemv_q4k_sw, (unsigned int)ff, 1, 1, 128, 1, 1, 0, s->stream, sp, NULL) != 0) return -4;
        } else {
            int q8_ok = q8_post;
            if (!q8_ok && (h & 31) == 0 && (l->gate_proj.ggml_type >= 8 || l->up_proj.ggml_type >= 8)) {
                if (mh_launch_q8_1_batch(s, s->d_norm, 1, h) != 0) return -4;
                q8_ok = 1;
            }
            if (mh_linear(s, &l->gate_proj, 1, s->d_norm, s->d_mlp_g, q8_ok) != 0) return -2;
            if (mh_linear(s, &l->up_proj, 1, s->d_norm, s->d_mlp_u, q8_ok) != 0) return -2;
            uint64_t nsw = (uint64_t)ff;
            unsigned int sg = (unsigned int)(((nsw + 3u) / 4u + 255u) / 256u);
            void* svp[4] = { &s->d_mlp_g, &s->d_mlp_u, &s->d_mlp_g, &nsw };
            if (mp_cuLaunch(k_swiglu_vec4, sg, 1, 1, 256, 1, 1, 0, s->stream, svp, NULL) != 0) return -4;
        }
        if (mh_linear(s, &l->down_proj, 1, s->d_mlp_g, s->d_norm, 0) != 0) return -2;
        if (mp_cuLaunch(k_add_ip, (unsigned int)(((uint64_t)n_add + 255u) / 256u), 1, 1, 256, 1, 1, 0, s->stream, addp, NULL) != 0) return -4;
    }
    {
        int32_t one = 1, unit1 = 1;
        if (s->d_last_hidden && mp_cuDtoDAsync) {
            if (mp_cuDtoDAsync(s->d_last_hidden, s->d_x, (size_t)h * sizeof(float), s->stream) != 0) return -4;
        }
        void* fnp[7] = { &s->d_x, &s->final_norm.ptr, &s->d_norm, &one, &h, &s->eps, &unit1 };
        if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, fnp, NULL) != 0) return -4;
        const MhMat* head = s->tie_emb ? &s->embed : &s->lm_head;
        if (mh_linear(s, head, 1, s->d_norm, s->d_logits, 0) != 0) return -3;
    }
    if (s->vocab > 4096 && k_argmax_s1 && k_argmax_s2) {
        int32_t parts = MH_ARGMAX_PARTS;
        void* p1[4] = { &s->d_logits, &s->d_arg_vals, &s->d_arg_ids, &s->vocab };
        if (mp_cuLaunch(k_argmax_s1, (unsigned int)parts, 1, 1, 256, 1, 1, 0, s->stream, p1, NULL) != 0) return -3;
        void* p2[4] = { &s->d_arg_vals, &s->d_arg_ids, &s->d_argmax, &parts };
        if (mp_cuLaunch(k_argmax_s2, 1, 1, 1, 128, 1, 1, 0, s->stream, p2, NULL) != 0) return -3;
    } else {
        void* ap[3] = { &s->d_logits, &s->d_argmax, &s->vocab };
        if (mp_cuLaunch(k_argmax, 1, 1, 1, 256, 1, 1, 0, s->stream, ap, NULL) != 0) return -3;
    }
    void* ip[1] = { &s->d_pos };
    if (mp_cuLaunch(k_inc_pos, 1, 1, 1, 1, 1, 1, 0, s->stream, ip, NULL) != 0) return -3;
    return 0;
}

MH_API int32_t marrow_hybrid_decode_greedy(uint64_t handle, int32_t token_id, int32_t* out_next) {
    if (out_next) *out_next = 0;
    if (!handle || !out_next) return -1;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    int can_graph = (s->num_experts == 0 && s->d_pos && k_inc_pos && k_rope_devpos &&
                     k_kv_write_q8_devpos && k_kv_attn_q8_devpos &&
                     mp_cuH2DAsync && mp_cuD2HAsync && mp_cuBeginCapture &&
                     mp_cuEndCapture && mp_cuGraphInstantiate && mp_cuGraphLaunch &&
                     mp_cuGraphExecDestroy && mp_cuGraphDestroy &&
                     s->kv_len < s->max_time && token_id >= 0 && token_id < s->vocab &&
                     s->embed.ptr && s->final_norm.ptr);
    if (can_graph && s->graph_decode && (s->graph_a16 != s->d_a16 || s->graph_b16 != s->d_b16)) {
        mh_invalidate_graph(s);
    }
    if (can_graph) {
        if (s->h_id_pin) *s->h_id_pin = token_id;
        if (mp_cuH2DAsync(s->d_ids, s->h_id_pin ? s->h_id_pin : &token_id, sizeof(int32_t), s->stream) != 0) {
            return -4;
        }
        if (s->d_pos_dirty) {
            int32_t pos = s->kv_len;
            if (mp_cuH2D(s->d_pos, &pos, sizeof(int32_t)) != 0) return -4;
            s->d_pos_dirty = 0;
        }
        if (s->graph_decode) {
            if (mp_cuGraphLaunch(s->graph_decode, s->stream) != 0) return -4;
        } else if (s->graph_decode_warmed && !s->graph_decode_failed) {
            if (mp_cuBeginCapture(s->stream, 1u) == 0) {
                int frc = mh_forward_decode1_devpos_graph(s);
                void* gr = NULL;
                MhCUresult ec = mp_cuEndCapture(s->stream, &gr);
                if (frc == 0 && ec == 0 && gr) {
                    void* exec = NULL;
                    MhCUresult ir = mp_cuGraphInstantiate(&exec, gr, 0);
                    mp_cuGraphDestroy(gr);
                    if (ir == 0 && exec) {
                        s->graph_decode = exec;
                        s->graph_a16 = s->d_a16;
                        s->graph_b16 = s->d_b16;
                        if (mp_cuGraphLaunch(s->graph_decode, s->stream) != 0) return -4;
                    } else {
                        s->graph_decode_failed = 1;
                        if (mh_forward_decode1_devpos_graph(s) != 0) return -2;
                    }
                } else {
                    if (gr) mp_cuGraphDestroy(gr);
                    s->graph_decode_failed = 1;
                    if (mh_forward_decode1_devpos_graph(s) != 0) return -2;
                }
            } else {
                s->graph_decode_failed = 1;
                if (mh_forward_decode1_devpos_graph(s) != 0) return -2;
            }
        } else {
            if (mh_forward_decode1_devpos_graph(s) != 0) return -2;
            s->graph_decode_warmed = 1;
        }
        int32_t* dst = s->h_argmax_pin ? s->h_argmax_pin : out_next;
        if (mp_cuD2HAsync(dst, s->d_argmax, sizeof(int32_t), s->stream) != 0) return -4;
        if (mp_cuSync(s->stream) != 0) return -3;
        if (s->h_argmax_pin) *out_next = *s->h_argmax_pin;
        s->kv_len += 1;
        return 0;
    }
    if (mh_forward(s, &token_id, 1) != 0) return -2;
    return mh_launch_argmax(s, s->d_logits, out_next);
}

MH_API int32_t marrow_hybrid_draft_mtp(uint64_t handle, int32_t last_token, int32_t k, int32_t* out_drafts) {
    if (!handle || !out_drafts || k <= 0) return -1;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    if (!marrow_hybrid_has_mtp(handle)) { mh_err("MTP weights not loaded"); return -2; }
    if (last_token < 0 || last_token >= s->vocab) { mh_err("MTP token out of range"); return -1; }
    int32_t one = 1, unit1 = 1, h = s->hidden;
    int32_t cur_tok = last_token;
    MhCUdeviceptr cur_h = s->d_last_hidden;
    const MhMat* head = s->mtp_lm_head.ptr ? &s->mtp_lm_head : (s->tie_emb ? &s->embed : &s->lm_head);
    for (int32_t step = 0; step < k; ++step) {
        if (mp_cuH2D(s->d_mtp_tok, &cur_tok, sizeof(int32_t)) != 0) return -4;
        if (mh_ensure_embeddings(s, &cur_tok, 1) != 0) return -4;
        if (mh_embed_tokens(s, s->d_mtp_tok, 1, s->d_mtp_emb) != 0) return -4;
        void* enp[7] = { &s->d_mtp_emb, &s->mtp_enorm.ptr, &s->d_mtp_en, &one, &h, &s->eps, &unit1 };
        void* hnp[7] = { &cur_h, &s->mtp_hnorm.ptr, &s->d_mtp_hn, &one, &h, &s->eps, &unit1 };
        if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, enp, NULL) != 0) return -4;
        if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, hnp, NULL) != 0) return -4;
        if (mp_cuDtoD(s->d_mtp_cat, s->d_mtp_en, (size_t)h * sizeof(float)) != 0) return -4;
        if (mp_cuDtoD(s->d_mtp_cat + (size_t)h * sizeof(float), s->d_mtp_hn, (size_t)h * sizeof(float)) != 0) return -4;
        if (mh_linear(s, &s->mtp_eh_proj, 1, s->d_mtp_cat, s->d_mtp_h, 0) != 0) return -2;
        void* mnp[7] = { &s->d_mtp_h, &s->mtp_norm.ptr, &s->d_norm, &one, &h, &s->eps, &unit1 };
        if (mp_cuLaunch(k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, s->stream, mnp, NULL) != 0) return -4;
        if (mh_linear(s, head, 1, s->d_norm, s->d_logits, 0) != 0) return -3;
        int32_t next_tok = 0;
        if (mh_launch_argmax(s, s->d_logits, &next_tok) != 0) return -3;
        out_drafts[step] = next_tok;
        cur_tok = next_tok;
        cur_h = s->d_mtp_h;
    }
    return 0;
}

MH_API int32_t marrow_hybrid_verify_greedy(
    uint64_t handle, const int32_t* tokens, int32_t count, int32_t* out_accepted, int32_t* out_tokens
) {
    if (out_accepted) *out_accepted = 0;
    if (!handle || !tokens || count < 1 || !out_accepted || !out_tokens) return -1;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    if (mh_snapshot_state(s) != 0) return -3;
    if (mh_forward_body(s, tokens, count) != 0) { mh_restore_state(s); return -2; }
    int32_t preds[32];
    if (count > 32) { mh_restore_state(s); mh_err("verify count exceeds 32"); return -1; }
    for (int32_t i = 0; i < count; ++i) {
        if (mh_project_position(s, i) != 0) { mh_restore_state(s); return -3; }
        if (mh_launch_argmax(s, s->d_logits, &preds[i]) != 0) { mh_restore_state(s); return -3; }
    }
    int32_t accepted = 0;
    for (int32_t i = 0; i < count - 1; ++i) {
        if (preds[i] == tokens[i + 1]) {
            out_tokens[accepted] = tokens[i + 1];
            accepted++;
        } else {
            break;
        }
    }
    out_tokens[accepted] = preds[accepted];
    *out_accepted = accepted;
    if (accepted < count - 1) {
        if (mh_restore_state(s) != 0) return -3;
        if (mh_forward(s, tokens, accepted + 1) != 0) { s->d_pos_dirty = 1; return -2; }
        if (mh_launch_argmax(s, s->d_logits, &out_tokens[accepted]) != 0) { s->d_pos_dirty = 1; return -3; }
    }
    s->d_pos_dirty = 1;
    if (s->graph_decode && (s->graph_a16 != s->d_a16 || s->graph_b16 != s->d_b16)) {
        mh_invalidate_graph(s);
    }
    return 0;
}

MH_API int32_t marrow_hybrid_rollback(uint64_t handle, int32_t new_kv_len) {
    if (!handle) return -1;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    if (!s->has_snap || new_kv_len != s->snap_kv_len) { mh_err("rollback mismatch with snapshot kv_len"); return -2; }
    mh_invalidate_graph(s);
    return mh_restore_state(s);
}

MH_API int32_t marrow_hybrid_kv_len(uint64_t handle) {
    return handle ? ((MhSession*)(uintptr_t)handle)->kv_len : -1;
}

MH_API int32_t marrow_hybrid_reset(uint64_t handle) {
    if (!handle) return -1;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    mh_invalidate_graph(s);
    s->kv_len = 0;
    s->has_snap = 0;
    s->snap_kv_len = 0;
    size_t key_dim = (size_t)s->lin_k_heads * (size_t)s->lin_kd;
    size_t val_dim = (size_t)s->lin_v_heads * (size_t)s->lin_vd;
    size_t conv_dim = 2u * key_dim + val_dim;
    for (int i = 0; i < s->layers; ++i) {
        MhLayer* l = &s->layer_arr[i];
        if (l->is_linear) {
            if (l->conv_state && mp_cuMemsetD8(l->conv_state, 0, conv_dim * 3u * sizeof(float)) != 0) return -2;
            if (l->gdn_state && mp_cuMemsetD8(l->gdn_state, 0, (size_t)s->lin_v_heads * (size_t)s->lin_kd * (size_t)s->lin_vd * sizeof(float)) != 0) return -2;
        }
    }
    return 0;
}

MH_API void marrow_hybrid_close(uint64_t handle) {
    if (!handle) return;
    if (mp_cuCtxSetCurrent && g_mh_ctx) mp_cuCtxSetCurrent(g_mh_ctx);
    MhSession* s = (MhSession*)(uintptr_t)handle;
    if (s->stream && mp_cuSync) mp_cuSync(s->stream);
    mh_invalidate_graph(s);
    if (s->h_id_pin && mp_cuMemFreeHost) { mp_cuMemFreeHost(s->h_id_pin); s->h_id_pin = NULL; }
    if (s->h_argmax_pin && mp_cuMemFreeHost) { mp_cuMemFreeHost(s->h_argmax_pin); s->h_argmax_pin = NULL; }
    mh_free_mat(&s->embed); mh_free_mat(&s->final_norm); mh_free_mat(&s->lm_head);
    mh_free_mat(&s->mtp_enorm); mh_free_mat(&s->mtp_hnorm); mh_free_mat(&s->mtp_eh_proj);
    mh_free_mat(&s->mtp_norm); mh_free_mat(&s->mtp_lm_head);
    if (s->layer_arr) {
        for (int i = 0; i < s->layers; ++i) {
            MhLayer* l = &s->layer_arr[i];
            mh_free_mat(&l->in_norm); mh_free_mat(&l->post_norm);
            mh_free_mat(&l->gate_proj); mh_free_mat(&l->up_proj); mh_free_mat(&l->down_proj);
            mh_free_mat(&l->moe_gate); mh_free_mat(&l->sh_gate_scalar);
            mh_free_mat(&l->sh_gate_proj); mh_free_mat(&l->sh_up_proj); mh_free_mat(&l->sh_down_proj);
            mh_free_host_mat(&l->exp_gate); mh_free_host_mat(&l->exp_up); mh_free_host_mat(&l->exp_down);
            mh_free_mat(&l->in_qkv); mh_free_mat(&l->in_z); mh_free_mat(&l->in_a); mh_free_mat(&l->in_b);
            mh_free_mat(&l->conv1d); mh_free_mat(&l->a_log); mh_free_mat(&l->dt_bias);
            mh_free_mat(&l->ssm_norm); mh_free_mat(&l->out_proj);
            mh_free_mat(&l->q_proj); mh_free_mat(&l->k_proj); mh_free_mat(&l->v_proj); mh_free_mat(&l->o_proj);
            mh_free_mat(&l->q_norm); mh_free_mat(&l->k_norm);
            if (l->conv_state) mp_cuMemFree(l->conv_state);
            if (l->gdn_state) mp_cuMemFree(l->gdn_state);
            if (l->conv_snap) mp_cuMemFree(l->conv_snap);
            if (l->gdn_snap) mp_cuMemFree(l->gdn_snap);
            if (l->k_cache) mp_cuMemFree(l->k_cache);
            if (l->v_cache) mp_cuMemFree(l->v_cache);
            if (l->k_scales) mp_cuMemFree(l->k_scales);
            if (l->v_scales) mp_cuMemFree(l->v_scales);
        }
        free(s->layer_arr);
    }
    MhCUdeviceptr* ptrs[] = {
        &s->rope, &s->d_ids, &s->d_pos, &s->d_x, &s->d_norm, &s->d_qkv, &s->d_qkv_act, &s->d_z,
        &s->d_a, &s->d_b, &s->d_y_tmp, &s->d_q_raw, &s->d_q, &s->d_q_rot, &s->d_k,
        &s->d_k_rot, &s->d_v, &s->d_gate, &s->d_attn, &s->d_mlp_g, &s->d_mlp_u,
        &s->d_logits, &s->d_argmax, &s->d_arg_vals, &s->d_arg_ids,
        &s->d_q8_1, &s->d_a16, &s->d_b16, &s->d_ws,
        &s->d_last_hidden, &s->d_last_hidden_snap, &s->d_mtp_tok,
        &s->d_mtp_emb, &s->d_mtp_en, &s->d_mtp_hn, &s->d_mtp_cat, &s->d_mtp_h,
        &s->d_moe_logits, &s->d_sh_g, &s->d_sh_u, &s->d_sh_gate
    };
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i) {
        if (*ptrs[i]) { mp_cuMemFree(*ptrs[i]); *ptrs[i] = 0; }
    }
    free(s->h_moe_x); free(s->h_moe_logits); free(s->h_moe_out);
    free(s->h_moe_tmp_g); free(s->h_moe_tmp_u); free(s->h_moe_tmp_d);
    mh_close_mmap(s);
    if (s->stream && mp_cuStreamDestroy) mp_cuStreamDestroy(s->stream);
    free(s);
}
