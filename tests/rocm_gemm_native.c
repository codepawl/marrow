/* Direct HIP / rocBLAS parity test for the host-tensor CLI bridge.
 * Returns 77 when the native backend is unavailable. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define MARROW_API
#ifdef _WIN32
extern void* __stdcall LoadLibraryA(const char*);
extern void* __stdcall GetProcAddress(void*, const char*);
#define shim_dlopen LoadLibraryA
#define shim_dlsym GetProcAddress
#else
#include <dlfcn.h>
static void* shim_dlopen(const char* name) { return dlopen(name, RTLD_NOW | RTLD_GLOBAL); }
#define shim_dlsym dlsym
#endif
#include "../tools/marrow_run/rocm_gemm.h"

static int check_product(int step) {
    int ta = step & 1;
    int tb = (step >> 1) & 1;
    int m = 13 + step;
    int n = 9 + step;
    int k = 19 + step;
    float a[4096], b[4096], c[4096];
    float beta = step % 3 ? 0.5f : 0.0f;
    /* Dyadic values keep every intermediate exactly representable. */
    for (int i = 0; i < 4096; ++i) {
        a[i] = (float)((i % 17) - 8) / 16.0f;
        b[i] = (float)((i % 13) - 6) / 8.0f;
        c[i] = -2.0f;
    }
    if (mr_rocm_gemm(&mr_rocm, ta, tb, m, n, k, 0.75f, a, 51, b, 52, beta, c, 53)) return 1;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < 53; ++j) {
            float want = -2.0f;
            if (j < n) {
                float sum = 0.0f;
                for (int l = 0; l < k; ++l) {
                    sum += a[ta ? l * 51 + i : i * 51 + l] * b[tb ? j * 52 + l : l * 52 + j];
                }
                want = 0.75f * sum - 2.0f * beta;
            }
            if (c[i * 53 + j] != want) {
                fprintf(stderr, "SGEMM %d [%d,%d]: expected %g, received %g\n", step, i, j, want, c[i * 53 + j]);
                return 1;
            }
        }
    }
    return 0;
}

static int check_resident(void) {
    float x[5 * 13], y[5 * 7], w[2][7 * 13];
    uint64_t uploads = 0;
    if (marrow_run_rocm_weight_bytes(&uploads) || uploads) return 1;
    /* Separate slots with the same dimensions must retain different weights. */
    for (int slot = 0; slot < 2; ++slot) {
        for (int i = 0; i < 7 * 13; ++i) w[slot][i] = ((i % 11) - 5 + slot) / 8.0f;
    }
    if (marrow_run_rocm_linear(1, 5, 7, 13, x, w[1], y) != -2) return 1;
    for (int step = 0; step < 4; ++step) {
        int m = step == 0 ? 5 : 1;
        for (int i = 0; i < m * 13; ++i) x[i] = ((i % 9) - 4 + step) / 4.0f;
        for (int slot = 0; slot < 2; ++slot) {
            if (marrow_run_rocm_linear(slot, m, 7, 13, x, w[slot], y)) return 1;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < 7; ++j) {
                    float expected = 0;
                    for (int k = 0; k < 13; ++k) expected += x[i * 13 + k] * w[slot][j * 13 + k];
                    if (y[i * 7 + j] != expected) return 1;
                }
            }
        }
        if (marrow_run_rocm_weight_bytes(&uploads) != sizeof(w) || uploads != 2) return 1;
    }
    if (marrow_run_rocm_linear(1, 1, 6, 13, x, w[1], y) != -2) return 1;
    return 0;
}

int main(void) {
    uint8_t detail[192] = {0};
    if (!marrow_run_has_rocm()) {
        marrow_run_rocm_detail(detail, sizeof(detail));
        fprintf(stderr, "ROCm unavailable: %s\n", (char*)detail);
        return 77;
    }
    for (int i = 0; i < 24; ++i) {
        if (check_product(i)) {
            if (marrow_run_rocm_detail(detail, sizeof(detail))) fprintf(stderr, "%s\n", (char*)detail);
            return 1;
        }
    }
    if (marrow_run_rocm_calls() != 24) return 1;
    puts("PASS 24 native HIP and rocBLAS products with padded rows, transposes and beta");
    if (check_resident() || marrow_run_rocm_calls() != 32) {
        fprintf(stderr, "resident projection test failed\n");
        if (marrow_run_rocm_detail(detail, sizeof(detail))) fprintf(stderr, "%s\n", (char*)detail);
        return 1;
    }
    puts("PASS 8 projections with changing inputs, two uploads and invalid slot rejection");
    return 0;
}
