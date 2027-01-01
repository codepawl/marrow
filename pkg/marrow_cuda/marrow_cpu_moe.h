/*
 * Pure-C portable CPU MoE GEMV & routing helpers with runtime AVX2+FMA dispatch.
 * Zero C++ STL/ABI dependencies so C shims (marrow_hybrid_shim.c) include it directly.
 */
#ifndef MARROW_CPU_MOE_H
#define MARROW_CPU_MOE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#define MCM_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MCM_AVX2_ATTR
#endif
#endif

#if !defined(MARROW_CPU_MOE_NO_THREADS)
#ifdef _WIN32
#ifndef MCM_WINCALL
#define MCM_WINCALL __stdcall
#endif
#if defined(INIT_ONCE_STATIC_INIT)
typedef SRWLOCK McmSrwLock;
typedef CONDITION_VARIABLE McmCondVar;
typedef INIT_ONCE McmInitOnce;
typedef PINIT_ONCE McmInitOncePtr;
#else
typedef struct { void* ptr; } McmSrwLock;
typedef struct { void* ptr; } McmCondVar;
typedef struct { void* ptr; } McmInitOnce;
typedef McmInitOnce* McmInitOncePtr;
typedef uint32_t (MCM_WINCALL *mcm_thread_fn_t)(void*);
typedef int (MCM_WINCALL *mcm_init_once_fn_t)(McmInitOncePtr once, void* param, void** ctx);
#ifdef __cplusplus
extern "C" {
#endif
extern void* MCM_WINCALL CreateThread(void* sec, size_t stack, mcm_thread_fn_t fn, void* param, uint32_t flags, uint32_t* tid);
extern uint32_t MCM_WINCALL GetActiveProcessorCount(uint16_t group_number);
extern void MCM_WINCALL AcquireSRWLockExclusive(McmSrwLock* lock);
extern void MCM_WINCALL ReleaseSRWLockExclusive(McmSrwLock* lock);
extern int MCM_WINCALL SleepConditionVariableSRW(McmCondVar* cv, McmSrwLock* lock, uint32_t ms, uint32_t flags);
extern void MCM_WINCALL WakeConditionVariable(McmCondVar* cv);
extern void MCM_WINCALL WakeAllConditionVariable(McmCondVar* cv);
extern int MCM_WINCALL InitOnceExecuteOnce(McmInitOncePtr once, mcm_init_once_fn_t fn, void* param, void** ctx);
#ifdef __cplusplus
}
#endif
#endif
#else
#include <pthread.h>
#include <unistd.h>
#endif
#endif

static const float kMcmNf4Table[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

static inline uint32_t mcm_read_u32_le(const uint8_t* ptr) {
    uint32_t val;
    memcpy(&val, ptr, sizeof(val));
    return val;
}

static inline uint16_t mcm_read_u16_le(const uint8_t* ptr) {
    uint16_t val;
    memcpy(&val, ptr, sizeof(val));
    return val;
}

static inline float mcm_read_f32_le(const uint8_t* ptr) {
    float val;
    memcpy(&val, ptr, sizeof(val));
    return val;
}

static inline float mcm_bf16_to_f32(uint16_t raw) {
    uint32_t bits = ((uint32_t)raw) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float mcm_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out_bits;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &out_bits, sizeof(out));
    return out;
}

static inline void mcm_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d_out, uint8_t* m_out) {
    if (j < 4) {
        *d_out = (uint8_t)(q[j] & 63u);
        *m_out = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d_out = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m_out = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static inline int32_t marrow_cpu_has_avx2_fma_c(void) {
    static int32_t cached = -1;
    if (cached >= 0) return cached;
#if defined(_MSC_VER) && defined(_M_X64)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) { cached = 0; return 0; }
    int info1[4] = {0, 0, 0, 0};
    __cpuid(info1, 1);
    int has_osxsave = (info1[2] & (1 << 27)) != 0;
    int has_avx = (info1[2] & (1 << 28)) != 0;
    int has_fma = (info1[2] & (1 << 12)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) { cached = 0; return 0; }
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) { cached = 0; return 0; }
    int info7[4] = {0, 0, 0, 0};
    __cpuidex(info7, 7, 0);
    cached = (info7[1] & (1 << 5)) != 0 ? 1 : 0;
    return cached;
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    cached = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    return cached;
#else
    cached = 0;
    return 0;
#endif
}

#if defined(_M_X64) || defined(__x86_64__)
MCM_AVX2_ATTR static inline float mcm_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

MCM_AVX2_ATTR static void mcm_gemv_f32_avx2(const float* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + (size_t)r * (size_t)cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), acc);
        }
        float sum = mcm_hsum256_ps(acc);
        for (; c < cols; ++c) sum += wr[c] * x[c];
        y[r] = sum;
    }
}

MCM_AVX2_ATTR static void mcm_gemv_bf16_avx2(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t)r * (size_t)cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m128i w16 = _mm_loadu_si128((const __m128i*)(wr + c));
            __m256i w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16);
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(w32), _mm256_loadu_ps(x + c), acc);
        }
        float sum = mcm_hsum256_ps(acc);
        for (; c < cols; ++c) sum += mcm_bf16_to_f32(wr[c]) * x[c];
        y[r] = sum;
    }
}

MCM_AVX2_ATTR static void mcm_gemm_marlin_nf4_avx2(
    const uint8_t* codes, const uint16_t* scales,
    const float* const* x_ptrs, float* const* y_ptrs,
    int batch, int rows, int cols
) {
    int num_k_tiles = cols >> 7;
    int num_scales_per_row = cols >> 6;
    for (int r = 0; r < rows; ++r) {
        int rt_local = r >> 3;
        int group_id = r & 7;
        const uint16_t* row_scales = scales + (size_t)r * (size_t)num_scales_per_row;
        __m256 total[4];
        for (int t = 0; t < batch; ++t) total[t] = _mm256_setzero_ps();
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            __m256 vs0 = _mm256_set1_ps(mcm_bf16_to_f32(row_scales[kt * 2]));
            __m256 vs1 = _mm256_set1_ps(mcm_bf16_to_f32(row_scales[kt * 2 + 1]));
            const uint8_t* tile_ptr = codes + ((((size_t)rt_local * (size_t)num_k_tiles + (size_t)kt) * 32u + (size_t)(group_id << 2)) * 16u);
            size_t x_off = (size_t)kt * 128u;
            __m256 a0[4], a1[4];
            for (int t = 0; t < batch; ++t) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); }
            for (int p = 0; p < 4; ++p) {
                uint32_t w0 = mcm_read_u32_le(tile_ptr + (0 + p) * 4);
                uint32_t w1 = mcm_read_u32_le(tile_ptr + (4 + p) * 4);
                uint32_t w2 = mcm_read_u32_le(tile_ptr + (8 + p) * 4);
                uint32_t w3 = mcm_read_u32_le(tile_ptr + (12 + p) * 4);
                size_t base = x_off + (size_t)p * 32u;
                __m256* acc = (p < 2) ? a0 : a1;
                for (int b = 0; b < 4; ++b) {
                    int sh = b * 8;
                    uint32_t b0 = (w0 >> sh) & 0xFFu;
                    uint32_t b1 = (w1 >> sh) & 0xFFu;
                    uint32_t b2 = (w2 >> sh) & 0xFFu;
                    uint32_t b3 = (w3 >> sh) & 0xFFu;
                    float buf[8] = {
                        kMcmNf4Table[b0 >> 4], kMcmNf4Table[b0 & 0x0Fu],
                        kMcmNf4Table[b1 >> 4], kMcmNf4Table[b1 & 0x0Fu],
                        kMcmNf4Table[b2 >> 4], kMcmNf4Table[b2 & 0x0Fu],
                        kMcmNf4Table[b3 >> 4], kMcmNf4Table[b3 & 0x0Fu]
                    };
                    __m256 wv = _mm256_loadu_ps(buf);
                    size_t col = base + (size_t)b * 8u;
                    for (int t = 0; t < batch; ++t) {
                        acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x_ptrs[t] + col), acc[t]);
                    }
                }
            }
            for (int t = 0; t < batch; ++t) {
                total[t] = _mm256_fmadd_ps(vs0, a0[t], _mm256_fmadd_ps(vs1, a1[t], total[t]));
            }
        }
        for (int t = 0; t < batch; ++t) y_ptrs[t][r] = mcm_hsum256_ps(total[t]);
    }
}
MCM_AVX2_ATTR static void mcm_gemv_q8_0_avx2(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        __m256 total = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 34u;
            __m256 vd = _mm256_set1_ps(mcm_f16_to_f32(mcm_read_u16_le(blk)));
            const int8_t* qs = (const int8_t*)(blk + 2);
            const float* xb = x + (size_t)b * 32u;
            __m256 bsum = _mm256_setzero_ps();
            for (int i = 0; i < 32; i += 8) {
                __m128i q8 = _mm_loadl_epi64((const __m128i*)(qs + i));
                __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                bsum = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xb + i), bsum);
            }
            total = _mm256_fmadd_ps(vd, bsum, total);
        }
        y[r] = mcm_hsum256_ps(total);
    }
}

MCM_AVX2_ATTR static void mcm_gemv_q4_k_avx2(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 144u;
    __m256i mask_0f = _mm256_set1_epi32(0x0F);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        __m256 total = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 144u;
            if (b + 1 < n_blocks) {
                _mm_prefetch((const char*)(blk + 144u), _MM_HINT_T0);
                _mm_prefetch((const char*)(blk + 208u), _MM_HINT_T0);
            }
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            float dmin = mcm_f16_to_f32(mcm_read_u16_le(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xb = x + (size_t)b * 256u;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                mcm_get_scale_min_k4(j * 2, scales, &sc1, &m1);
                mcm_get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2);
                __m256 vd1 = _mm256_set1_ps(d * (float)sc1);
                __m256 vm1 = _mm256_set1_ps(dmin * (float)m1);
                __m256 vd2 = _mm256_set1_ps(d * (float)sc2);
                __m256 vm2 = _mm256_set1_ps(dmin * (float)m2);
                const uint8_t* q = qs + j * 32;
                const float* x0 = xb + j * 64;
                const float* x1 = x0 + 32;
                __m256 a_lo = _mm256_setzero_ps();
                __m256 a_hi = _mm256_setzero_ps();
                __m256 s_x0 = _mm256_setzero_ps();
                __m256 s_x1 = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 8) {
                    __m256i q32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q + l)));
                    __m256 lo_f = _mm256_cvtepi32_ps(_mm256_and_si256(q32, mask_0f));
                    __m256 hi_f = _mm256_cvtepi32_ps(_mm256_srli_epi32(q32, 4));
                    __m256 vx0 = _mm256_loadu_ps(x0 + l);
                    __m256 vx1 = _mm256_loadu_ps(x1 + l);
                    a_lo = _mm256_fmadd_ps(lo_f, vx0, a_lo);
                    s_x0 = _mm256_add_ps(s_x0, vx0);
                    a_hi = _mm256_fmadd_ps(hi_f, vx1, a_hi);
                    s_x1 = _mm256_add_ps(s_x1, vx1);
                }
                total = _mm256_fmadd_ps(vd1, a_lo, _mm256_fnmadd_ps(vm1, s_x0, total));
                total = _mm256_fmadd_ps(vd2, a_hi, _mm256_fnmadd_ps(vm2, s_x1, total));
            }
        }
        y[r] = mcm_hsum256_ps(total);
    }
}

MCM_AVX2_ATTR static void mcm_gemv_q5_k_avx2(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 176u;
    __m256i mask_0f = _mm256_set1_epi32(0x0F);
    __m256i v_16 = _mm256_set1_epi32(16);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        __m256 total = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 176u;
            if (b + 1 < n_blocks) {
                _mm_prefetch((const char*)(blk + 176u), _MM_HINT_T0);
                _mm_prefetch((const char*)(blk + 240u), _MM_HINT_T0);
            }
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            float dmin = mcm_f16_to_f32(mcm_read_u16_le(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            const float* xb = x + (size_t)b * 256u;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                mcm_get_scale_min_k4(j * 2, scales, &sc1, &m1);
                mcm_get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2);
                __m256 vd1 = _mm256_set1_ps(d * (float)sc1);
                __m256 vm1 = _mm256_set1_ps(dmin * (float)m1);
                __m256 vd2 = _mm256_set1_ps(d * (float)sc2);
                __m256 vm2 = _mm256_set1_ps(dmin * (float)m2);
                __m256i v_u1 = _mm256_set1_epi32(1 << (j * 2));
                __m256i v_u2 = _mm256_set1_epi32(1 << (j * 2 + 1));
                const uint8_t* q = qs + j * 32;
                const float* x0 = xb + j * 64;
                const float* x1 = x0 + 32;
                __m256 a_lo = _mm256_setzero_ps();
                __m256 a_hi = _mm256_setzero_ps();
                __m256 s_x0 = _mm256_setzero_ps();
                __m256 s_x1 = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 8) {
                    __m256i q32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q + l)));
                    __m256i hb32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qh + l)));
                    __m256i hlo = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(hb32, v_u1), v_u1), v_16);
                    __m256i hhi = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(hb32, v_u2), v_u2), v_16);
                    __m256 lo_f = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(q32, mask_0f), hlo));
                    __m256 hi_f = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(q32, 4), hhi));
                    __m256 vx0 = _mm256_loadu_ps(x0 + l);
                    __m256 vx1 = _mm256_loadu_ps(x1 + l);
                    a_lo = _mm256_fmadd_ps(lo_f, vx0, a_lo);
                    s_x0 = _mm256_add_ps(s_x0, vx0);
                    a_hi = _mm256_fmadd_ps(hi_f, vx1, a_hi);
                    s_x1 = _mm256_add_ps(s_x1, vx1);
                }
                total = _mm256_fmadd_ps(vd1, a_lo, _mm256_fnmadd_ps(vm1, s_x0, total));
                total = _mm256_fmadd_ps(vd2, a_hi, _mm256_fnmadd_ps(vm2, s_x1, total));
            }
        }
        y[r] = mcm_hsum256_ps(total);
    }
}

MCM_AVX2_ATTR static void mcm_gemv_q6_k_avx2(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 210u;
    __m256i mask_0f = _mm256_set1_epi32(0x0F);
    __m256i mask_03 = _mm256_set1_epi32(0x03);
    __m256i v_32 = _mm256_set1_epi32(32);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        __m256 total = _mm256_setzero_ps();
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 210u;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = (const int8_t*)(blk + 192);
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk + 208));
            const float* xb = x + (size_t)b * 256u;
            for (int h = 0; h < 2; ++h) {
                int ob = h * 128;
                for (int sub = 0; sub < 2; ++sub) {
                    int sb = h * 8 + sub;
                    __m256 vs0 = _mm256_set1_ps(d * (float)scales[sb + 0]);
                    __m256 vs1 = _mm256_set1_ps(d * (float)scales[sb + 2]);
                    __m256 vs2 = _mm256_set1_ps(d * (float)scales[sb + 4]);
                    __m256 vs3 = _mm256_set1_ps(d * (float)scales[sb + 6]);
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    for (int k = 0; k < 16; k += 8) {
                        int l = sub * 16 + k;
                        __m256i ql0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(ql + h * 64 + l)));
                        __m256i ql1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(ql + h * 64 + l + 32)));
                        __m256i qh0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qh + h * 32 + l)));
                        __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi32(_mm256_and_si256(qh0, mask_03), 4)), v_32);
                        __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 2), mask_03), 4)), v_32);
                        __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 4), mask_03), 4)), v_32);
                        __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql1, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 6), mask_03), 4)), v_32);
                        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xb + ob + l), a0);
                        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), _mm256_loadu_ps(xb + ob + l + 32), a1);
                        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), _mm256_loadu_ps(xb + ob + l + 64), a2);
                        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q4), _mm256_loadu_ps(xb + ob + l + 96), a3);
                    }
                    total = _mm256_fmadd_ps(vs0, a0, _mm256_fmadd_ps(vs1, a1, _mm256_fmadd_ps(vs2, a2, _mm256_fmadd_ps(vs3, a3, total))));
                }
            }
        }
        y[r] = mcm_hsum256_ps(total);
    }
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
static inline void mcm_gemv_f32_neon(const float* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + (size_t)r * (size_t)cols;
        float32x4_t acc = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 4 <= cols; c += 4) {
            acc = vmlaq_f32(acc, vld1q_f32(wr + c), vld1q_f32(x + c));
        }
        float sum = vaddvq_f32(acc);
        for (; c < cols; ++c) sum += wr[c] * x[c];
        y[r] = sum;
    }
}

static inline void mcm_gemv_q8_0_neon(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
#if defined(__ARM_FEATURE_DOTPROD)
    /* Pre-quantize input activations once to int8 per 32-elem block for SDOT. */
    int8_t* xq = (int8_t*)alloca((size_t)n_blocks * 32u);
    float* xd = (float*)alloca((size_t)n_blocks * sizeof(float));
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { float a = xb[i] < 0 ? -xb[i] : xb[i]; if (a > amax) amax = a; }
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        float inv = d > 0.0f ? 1.0f / d : 0.0f;
        xd[b] = d;
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(xb[i] * inv);
            xq[(size_t)b * 32u + i] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
    }
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 34u;
            float dw = mcm_f16_to_f32(mcm_read_u16_le(blk));
            const int8_t* qs = (const int8_t*)(blk + 2);
            const int8_t* xb_q = xq + (size_t)b * 32u;
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vld1q_s8(qs), vld1q_s8(xb_q));
            acc = vdotq_s32(acc, vld1q_s8(qs + 16), vld1q_s8(xb_q + 16));
            sum += dw * xd[b] * (float)vaddvq_s32(acc);
        }
        y[r] = sum;
    }
    return;
#else
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 34u;
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            const int8_t* qs = (const int8_t*)(blk + 2);
            const float* xb = x + (size_t)b * 32u;
            float32x4_t bacc = vdupq_n_f32(0.0f);
            for (int i = 0; i < 32; i += 8) {
                int8x8_t q8 = vld1_s8(qs + i);
                int16x8_t q16 = vmovl_s8(q8);
                float32x4_t ql = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                float32x4_t qh = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                bacc = vmlaq_f32(bacc, ql, vld1q_f32(xb + i));
                bacc = vmlaq_f32(bacc, qh, vld1q_f32(xb + i + 4));
            }
            sum += d * vaddvq_f32(bacc);
        }
        y[r] = sum;
    }
#endif
}

static inline void mcm_gemv_bf16_neon(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t)r * (size_t)cols;
        float32x4_t acc = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 4 <= cols; c += 4) {
            uint16x4_t h = vld1_u16(wr + c);
            uint32x4_t u = vshlq_n_u32(vmovl_u16(h), 16);
            acc = vmlaq_f32(acc, vreinterpretq_f32_u32(u), vld1q_f32(x + c));
        }
        float sum = vaddvq_f32(acc);
        for (; c < cols; ++c) sum += mcm_bf16_to_f32(wr[c]) * x[c];
        y[r] = sum;
    }
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline void mcm_gemv_f16_neon(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t)r * (size_t)cols;
        float32x4_t acc = vdupq_n_f32(0.0f);
        int c = 0;
        for (; c + 4 <= cols; c += 4) {
            float16x4_t h = vreinterpret_f16_u16(vld1_u16(wr + c));
            acc = vmlaq_f32(acc, vcvt_f32_f16(h), vld1q_f32(x + c));
        }
        float sum = vaddvq_f32(acc);
        for (; c < cols; ++c) sum += mcm_f16_to_f32(wr[c]) * x[c];
        y[r] = sum;
    }
}
#endif

static inline void mcm_gemv_q4_k_neon(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 144u;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 144u;
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            float dmin = mcm_f16_to_f32(mcm_read_u16_le(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xb = x + (size_t)b * 256u;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                mcm_get_scale_min_k4(j * 2, scales, &sc1, &m1);
                mcm_get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2);
                float32x4_t vd1 = vdupq_n_f32(d * (float)sc1);
                float32x4_t vm1 = vdupq_n_f32(dmin * (float)m1);
                float32x4_t vd2 = vdupq_n_f32(d * (float)sc2);
                float32x4_t vm2 = vdupq_n_f32(dmin * (float)m2);
                const uint8_t* q = qs + j * 32;
                const float* x0 = xb + j * 64;
                const float* x1 = x0 + 32;
                for (int l = 0; l < 32; l += 4) {
                    uint32_t wv;
                    memcpy(&wv, q + l, 4);
                    uint32_t lo_i[4] = { wv & 0x0Fu, (wv >> 8) & 0x0Fu, (wv >> 16) & 0x0Fu, (wv >> 24) & 0x0Fu };
                    uint32_t hi_i[4] = { (wv >> 4) & 0x0Fu, (wv >> 12) & 0x0Fu, (wv >> 20) & 0x0Fu, (wv >> 28) & 0x0Fu };
                    float32x4_t ql = vcvtq_f32_u32(vld1q_u32(lo_i));
                    float32x4_t qh = vcvtq_f32_u32(vld1q_u32(hi_i));
                    acc = vmlaq_f32(acc, vsubq_f32(vmulq_f32(vd1, ql), vm1), vld1q_f32(x0 + l));
                    acc = vmlaq_f32(acc, vsubq_f32(vmulq_f32(vd2, qh), vm2), vld1q_f32(x1 + l));
                }
            }
            sum += vaddvq_f32(acc);
        }
        y[r] = sum;
    }
}
#endif

static inline void marrow_cpu_gemv_f32_c(const float* w, const float* x, float* y, int rows, int cols) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) { mcm_gemv_f32_avx2(w, x, y, rows, cols); return; }
#elif defined(__aarch64__) || defined(_M_ARM64)
    mcm_gemv_f32_neon(w, x, y, rows, cols); return;
#endif
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + (size_t)r * (size_t)cols;
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) sum += wr[c] * x[c];
        y[r] = sum;
    }
}

static inline void marrow_cpu_gemv_bf16_c(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) { mcm_gemv_bf16_avx2(w, x, y, rows, cols); return; }
#elif defined(__aarch64__) || defined(_M_ARM64)
    mcm_gemv_bf16_neon(w, x, y, rows, cols); return;
#endif
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t)r * (size_t)cols;
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) sum += mcm_bf16_to_f32(wr[c]) * x[c];
        y[r] = sum;
    }
}

static inline void marrow_cpu_gemv_q8_0_c(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    if (!w_bytes || !x || !y || rows <= 0 || cols <= 0 || (cols & 31) != 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) { mcm_gemv_q8_0_avx2(w_bytes, x, y, rows, cols); return; }
#elif defined(__aarch64__) || defined(_M_ARM64)
    mcm_gemv_q8_0_neon(w_bytes, x, y, rows, cols); return;
#endif
    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 34u;
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            const int8_t* qs = (const int8_t*)(blk + 2);
            const float* xb = x + (size_t)b * 32u;
            float bsum = 0.0f;
            for (int i = 0; i < 32; ++i) bsum += (float)qs[i] * xb[i];
            sum += d * bsum;
        }
        y[r] = sum;
    }
}

static inline void marrow_cpu_gemv_q4_k_c(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    if (!w_bytes || !x || !y || rows <= 0 || cols <= 0 || (cols & 255) != 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) { mcm_gemv_q4_k_avx2(w_bytes, x, y, rows, cols); return; }
#elif defined(__aarch64__) || defined(_M_ARM64)
    mcm_gemv_q4_k_neon(w_bytes, x, y, rows, cols); return;
#endif
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 144u;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 144u;
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            float dmin = mcm_f16_to_f32(mcm_read_u16_le(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xb = x + (size_t)b * 256u;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                mcm_get_scale_min_k4(j * 2, scales, &sc1, &m1);
                mcm_get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2);
                float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
                float d2 = d * (float)sc2, mn2 = dmin * (float)m2;
                const uint8_t* q = qs + j * 32;
                const float* x0 = xb + j * 64;
                const float* x1 = x0 + 32;
                for (int l = 0; l < 32; ++l) {
                    sum += (d1 * (float)(q[l] & 0x0Fu) - mn1) * x0[l];
                    sum += (d2 * (float)(q[l] >> 4) - mn2) * x1[l];
                }
            }
        }
        y[r] = sum;
    }
}

static inline void marrow_cpu_gemv_q5_k_c(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    if (!w_bytes || !x || !y || rows <= 0 || cols <= 0 || (cols & 255) != 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) { mcm_gemv_q5_k_avx2(w_bytes, x, y, rows, cols); return; }
#endif
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 176u;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 176u;
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk));
            float dmin = mcm_f16_to_f32(mcm_read_u16_le(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            const float* xb = x + (size_t)b * 256u;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                mcm_get_scale_min_k4(j * 2, scales, &sc1, &m1);
                mcm_get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2);
                float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
                float d2 = d * (float)sc2, mn2 = dmin * (float)m2;
                const uint8_t* q = qs + j * 32;
                const float* x0 = xb + j * 64;
                const float* x1 = x0 + 32;
                for (int l = 0; l < 32; ++l) {
                    int v1 = (int)(q[l] & 0x0Fu) | (((qh[l] >> (j * 2)) & 1u) << 4);
                    int v2 = (int)(q[l] >> 4) | (((qh[l] >> (j * 2 + 1)) & 1u) << 4);
                    sum += (d1 * (float)v1 - mn1) * x0[l];
                    sum += (d2 * (float)v2 - mn2) * x1[l];
                }
            }
        }
        y[r] = sum;
    }
}

static inline void marrow_cpu_gemv_q6_k_c(const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    if (!w_bytes || !x || !y || rows <= 0 || cols <= 0 || (cols & 255) != 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) { mcm_gemv_q6_k_avx2(w_bytes, x, y, rows, cols); return; }
#endif
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 210u;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + (size_t)r * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wr + (size_t)b * 210u;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = (const int8_t*)(blk + 192);
            float d = mcm_f16_to_f32(mcm_read_u16_le(blk + 208));
            const float* xb = x + (size_t)b * 256u;
            for (int h = 0; h < 2; ++h) {
                for (int l = 0; l < 32; ++l) {
                    int is_off = l >> 4;
                    uint8_t ql0 = ql[h * 64 + l];
                    uint8_t ql1 = ql[h * 64 + l + 32];
                    uint8_t qh0 = qh[h * 32 + l];
                    int q1 = (int)((ql0 & 0x0Fu) | ((qh0 & 3u) << 4)) - 32;
                    int q2 = (int)((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql1 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32;
                    int ob = h * 128;
                    int sb = h * 8 + is_off;
                    sum += d * (float)scales[sb + 0] * (float)q1 * xb[ob + l];
                    sum += d * (float)scales[sb + 2] * (float)q2 * xb[ob + l + 32];
                    sum += d * (float)scales[sb + 4] * (float)q3 * xb[ob + l + 64];
                    sum += d * (float)scales[sb + 6] * (float)q4 * xb[ob + l + 96];
                }
            }
        }
        y[r] = sum;
    }
}

static inline void marrow_cpu_gemm_marlin_nf4_c(
    const uint8_t* codes, const uint16_t* scales,
    const float* const* x_ptrs, float* const* y_ptrs,
    int batch, int rows, int cols
) {
    if (!codes || !scales || !x_ptrs || !y_ptrs || batch <= 0 || batch > 4 || rows <= 0 || cols <= 0 || (cols & 127) != 0) return;
#if defined(_M_X64) || defined(__x86_64__)
    if (marrow_cpu_has_avx2_fma_c()) {
        mcm_gemm_marlin_nf4_avx2(codes, scales, x_ptrs, y_ptrs, batch, rows, cols);
        return;
    }
#endif
    int num_k_tiles = cols >> 7;
    int num_scales_per_row = cols >> 6;
    for (int r = 0; r < rows; ++r) {
        int rt_local = r >> 3;
        int group_id = r & 7;
        const uint16_t* row_scales = scales + (size_t)r * (size_t)num_scales_per_row;
        float total[4] = {0, 0, 0, 0};
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            float s0 = mcm_bf16_to_f32(row_scales[kt * 2]);
            float s1 = mcm_bf16_to_f32(row_scales[kt * 2 + 1]);
            const uint8_t* tile_ptr = codes + ((((size_t)rt_local * (size_t)num_k_tiles + (size_t)kt) * 32u + (size_t)(group_id << 2)) * 16u);
            size_t x_off = (size_t)kt * 128u;
            float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
            for (int p = 0; p < 4; ++p) {
                uint32_t w0 = mcm_read_u32_le(tile_ptr + (0 + p) * 4);
                uint32_t w1 = mcm_read_u32_le(tile_ptr + (4 + p) * 4);
                uint32_t w2 = mcm_read_u32_le(tile_ptr + (8 + p) * 4);
                uint32_t w3 = mcm_read_u32_le(tile_ptr + (12 + p) * 4);
                size_t base = x_off + (size_t)p * 32u;
                float* acc = (p < 2) ? a0 : a1;
                for (int b = 0; b < 4; ++b) {
                    int sh = b * 8;
                    uint32_t b0 = (w0 >> sh) & 0xFFu, b1 = (w1 >> sh) & 0xFFu;
                    uint32_t b2 = (w2 >> sh) & 0xFFu, b3 = (w3 >> sh) & 0xFFu;
                    float wv[8] = {
                        kMcmNf4Table[b0 >> 4], kMcmNf4Table[b0 & 0x0Fu],
                        kMcmNf4Table[b1 >> 4], kMcmNf4Table[b1 & 0x0Fu],
                        kMcmNf4Table[b2 >> 4], kMcmNf4Table[b2 & 0x0Fu],
                        kMcmNf4Table[b3 >> 4], kMcmNf4Table[b3 & 0x0Fu]
                    };
                    size_t col = base + (size_t)b * 8u;
                    for (int t = 0; t < batch; ++t) {
                        for (int lane = 0; lane < 8; ++lane) acc[t] += wv[lane] * x_ptrs[t][col + (size_t)lane];
                    }
                }
            }
            for (int t = 0; t < batch; ++t) total[t] += s0 * a0[t] + s1 * a1[t];
        }
        for (int t = 0; t < batch; ++t) y_ptrs[t][r] = total[t];
    }
}

static inline int32_t marrow_cpu_gemv_dispatch_c(int32_t ggml_type, const uint8_t* w_bytes, const float* x, float* y, int rows, int cols) {
    switch (ggml_type) {
        case 0: marrow_cpu_gemv_f32_c((const float*)w_bytes, x, y, rows, cols); return 0;
        case 1: {
            for (int r = 0; r < rows; ++r) {
                const uint8_t* wr = w_bytes + (size_t)r * (size_t)cols * 2u;
                float sum = 0.0f;
                for (int c = 0; c < cols; ++c) sum += mcm_f16_to_f32(mcm_read_u16_le(wr + (size_t)c * 2u)) * x[c];
                y[r] = sum;
            }
            return 0;
        }
        case 8: marrow_cpu_gemv_q8_0_c(w_bytes, x, y, rows, cols); return 0;
        case 12: marrow_cpu_gemv_q4_k_c(w_bytes, x, y, rows, cols); return 0;
        case 13: marrow_cpu_gemv_q5_k_c(w_bytes, x, y, rows, cols); return 0;
        case 14: marrow_cpu_gemv_q6_k_c(w_bytes, x, y, rows, cols); return 0;
        default: return -1;
    }
}

static inline size_t marrow_cpu_mat_bytes_c(int32_t ggml_type, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0u;
    if (ggml_type == 0) return (size_t)rows * (size_t)cols * 4u;
    if (ggml_type == 1) return (size_t)rows * (size_t)cols * 2u;
    if (ggml_type == 8 && (cols & 31) == 0) return (size_t)rows * ((size_t)cols / 32u) * 34u;
    if (ggml_type == 12 && (cols & 255) == 0) return (size_t)rows * ((size_t)cols / 256u) * 144u;
    if (ggml_type == 13 && (cols & 255) == 0) return (size_t)rows * ((size_t)cols / 256u) * 176u;
    if (ggml_type == 14 && (cols & 255) == 0) return (size_t)rows * ((size_t)cols / 256u) * 210u;
    return 0u;
}

typedef struct {
    int hidden;
    int moe_inter;
    int num_tasks;
    const int* picked;
    const float* row_x;
    int32_t gate_type;
    const uint8_t* gate_data;
    size_t gate_exp_bytes;
    int32_t up_type;
    const uint8_t* up_data;
    size_t up_exp_bytes;
    int32_t down_type;
    const uint8_t* down_data;
    size_t down_exp_bytes;
    float* tmp_g;
    float* tmp_u;
    float* tmp_down;
    volatile int32_t status;
} McmMoeJob;

static inline int32_t mcm_eval_one_expert(const McmMoeJob* job, int ki) {
    int exp_idx = job->picked[ki];
    float* tg = job->tmp_g + (size_t)ki * (size_t)job->moe_inter;
    float* tu = job->tmp_u + (size_t)ki * (size_t)job->moe_inter;
    float* td = job->tmp_down + (size_t)ki * (size_t)job->hidden;
    if (marrow_cpu_gemv_dispatch_c(job->gate_type, job->gate_data + (size_t)exp_idx * job->gate_exp_bytes, job->row_x, tg, job->moe_inter, job->hidden) != 0) return -3;
    if (marrow_cpu_gemv_dispatch_c(job->up_type, job->up_data + (size_t)exp_idx * job->up_exp_bytes, job->row_x, tu, job->moe_inter, job->hidden) != 0) return -3;
    for (int j = 0; j < job->moe_inter; ++j) {
        float gv = tg[j];
        tg[j] = (gv / (1.0f + expf(-gv))) * tu[j];
    }
    if (marrow_cpu_gemv_dispatch_c(job->down_type, job->down_data + (size_t)exp_idx * job->down_exp_bytes, tg, td, job->hidden, job->moe_inter) != 0) return -3;
    return 0;
}

#define MCM_MAX_WORKERS 16

#if !defined(MARROW_CPU_MOE_NO_THREADS)
typedef struct {
    int initialized;
    int num_workers;
    int stop;
    uint64_t generation;
    int next_task;
    int pending;
    const McmMoeJob* current_job;
#ifdef _WIN32
    McmSrwLock mutex;
    McmCondVar cv_start;
    McmCondVar cv_done;
    void* threads[MCM_MAX_WORKERS];
#else
    pthread_mutex_t mutex;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t threads[MCM_MAX_WORKERS];
#endif
} McmMoePool;

static McmMoePool g_mcm_moe_pool;

static int mcm_detect_workers(void) {
    int cpus = 1;
#ifdef _WIN32
    cpus = (int)GetActiveProcessorCount(0xFFFFu);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) cpus = (int)n;
#endif
    if (cpus < 1) cpus = 1;
    if (cpus > MCM_MAX_WORKERS) cpus = MCM_MAX_WORKERS;
    return cpus;
}

#ifdef _WIN32
#if defined(INIT_ONCE_STATIC_INIT)
static unsigned long MCM_WINCALL mcm_pool_worker(void* unused) {
#else
static uint32_t MCM_WINCALL mcm_pool_worker(void* unused) {
#endif
    (void)unused;
    McmMoePool* pool = &g_mcm_moe_pool;
    uint64_t seen_gen = 0;
    for (;;) {
        AcquireSRWLockExclusive(&pool->mutex);
        while (!pool->stop && pool->generation == seen_gen) {
            SleepConditionVariableSRW(&pool->cv_start, &pool->mutex, 0xFFFFFFFFu, 0u);
        }
        if (pool->stop) {
            ReleaseSRWLockExclusive(&pool->mutex);
            return 0u;
        }
        seen_gen = pool->generation;
        const McmMoeJob* job = pool->current_job;
        for (;;) {
            int task = pool->next_task;
            if (task >= job->num_tasks) break;
            pool->next_task = task + 1;
            ReleaseSRWLockExclusive(&pool->mutex);
            int32_t rc = mcm_eval_one_expert(job, task);
            AcquireSRWLockExclusive(&pool->mutex);
            if (rc != 0) ((McmMoeJob*)job)->status = rc;
        }
        pool->pending--;
        if (pool->pending == 0) {
            WakeConditionVariable(&pool->cv_done);
        }
        ReleaseSRWLockExclusive(&pool->mutex);
    }
}
#else
static void* mcm_pool_worker(void* unused) {
    (void)unused;
    McmMoePool* pool = &g_mcm_moe_pool;
    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mutex);
        while (!pool->stop && pool->generation == seen_gen) {
            pthread_cond_wait(&pool->cv_start, &pool->mutex);
        }
        if (pool->stop) {
            pthread_mutex_unlock(&pool->mutex);
            return NULL;
        }
        seen_gen = pool->generation;
        const McmMoeJob* job = pool->current_job;
        for (;;) {
            int task = pool->next_task;
            if (task >= job->num_tasks) break;
            pool->next_task = task + 1;
            pthread_mutex_unlock(&pool->mutex);
            int32_t rc = mcm_eval_one_expert(job, task);
            pthread_mutex_lock(&pool->mutex);
            if (rc != 0) ((McmMoeJob*)job)->status = rc;
        }
        pool->pending--;
        if (pool->pending == 0) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mutex);
    }
}
#endif

#ifdef _WIN32
static McmInitOnce g_mcm_moe_pool_once = { NULL };
static int MCM_WINCALL mcm_pool_init_once_win(McmInitOncePtr once, void* param, void** ctx) {
    (void)once;
    (void)ctx;
    McmMoePool* pool = &g_mcm_moe_pool;
    int target = mcm_detect_workers();
    /* The caller runs tasks too. Waking more threads than routed experts
       adds a barrier at every layer without parallelizing another GEMV. */
    int tasks = *(const int*)param;
    if (target > tasks) target = tasks;
    if (target <= 1) {
        pool->num_workers = 0;
        pool->initialized = 1;
        return 1;
    }
    memset(&pool->mutex, 0, sizeof(pool->mutex));
    memset(&pool->cv_start, 0, sizeof(pool->cv_start));
    memset(&pool->cv_done, 0, sizeof(pool->cv_done));
    int spawned = 0;
    for (int i = 0; i < target - 1; ++i) {
        void* th = CreateThread(NULL, 0, mcm_pool_worker, NULL, 0u, NULL);
        if (!th) break;
        pool->threads[spawned++] = th;
    }
    pool->num_workers = spawned;
    pool->initialized = 1;
    return 1;
}
#else
static pthread_once_t g_mcm_moe_pool_once = PTHREAD_ONCE_INIT;
static void mcm_pool_init_once_posix(void) {
    McmMoePool* pool = &g_mcm_moe_pool;
    int target = mcm_detect_workers();
    if (target <= 1) {
        pool->num_workers = 0;
        pool->initialized = 1;
        return;
    }
    pthread_mutex_init(&pool->mutex, NULL);
    pthread_cond_init(&pool->cv_start, NULL);
    pthread_cond_init(&pool->cv_done, NULL);
    int spawned = 0;
    for (int i = 0; i < target - 1; ++i) {
        if (pthread_create(&pool->threads[spawned], NULL, mcm_pool_worker, NULL) != 0) break;
        spawned++;
    }
    pool->num_workers = spawned;
    pool->initialized = 1;
}
#endif

static inline int mcm_pool_ensure(int tasks) {
#ifdef _WIN32
    InitOnceExecuteOnce(&g_mcm_moe_pool_once, mcm_pool_init_once_win, &tasks, NULL);
#else
    (void)tasks;
    pthread_once(&g_mcm_moe_pool_once, mcm_pool_init_once_posix);
#endif
    return g_mcm_moe_pool.num_workers;
}

static inline int32_t mcm_pool_run_job(McmMoeJob* job) {
    int workers = mcm_pool_ensure(job->num_tasks);
    if (workers <= 0 || job->num_tasks <= 1) {
        for (int ki = 0; ki < job->num_tasks; ++ki) {
            int32_t rc = mcm_eval_one_expert(job, ki);
            if (rc != 0) return rc;
        }
        return 0;
    }
    McmMoePool* pool = &g_mcm_moe_pool;
#ifdef _WIN32
    AcquireSRWLockExclusive(&pool->mutex);
    pool->current_job = job;
    pool->next_task = 0;
    pool->pending = workers;
    pool->generation++;
    WakeAllConditionVariable(&pool->cv_start);
    for (;;) {
        int task = pool->next_task;
        if (task >= job->num_tasks) break;
        pool->next_task = task + 1;
        ReleaseSRWLockExclusive(&pool->mutex);
        int32_t rc = mcm_eval_one_expert(job, task);
        AcquireSRWLockExclusive(&pool->mutex);
        if (rc != 0) job->status = rc;
    }
    while (pool->pending > 0) {
        SleepConditionVariableSRW(&pool->cv_done, &pool->mutex, 0xFFFFFFFFu, 0u);
    }
    int32_t st = job->status;
    ReleaseSRWLockExclusive(&pool->mutex);
    return st;
#else
    pthread_mutex_lock(&pool->mutex);
    pool->current_job = job;
    pool->next_task = 0;
    pool->pending = workers;
    pool->generation++;
    pthread_cond_broadcast(&pool->cv_start);
    for (;;) {
        int task = pool->next_task;
        if (task >= job->num_tasks) break;
        pool->next_task = task + 1;
        pthread_mutex_unlock(&pool->mutex);
        int32_t rc = mcm_eval_one_expert(job, task);
        pthread_mutex_lock(&pool->mutex);
        if (rc != 0) job->status = rc;
    }
    while (pool->pending > 0) {
        pthread_cond_wait(&pool->cv_done, &pool->mutex);
    }
    int32_t st = job->status;
    pthread_mutex_unlock(&pool->mutex);
    return st;
#endif
}
#endif

typedef void (*McmPrefetch)(uint64_t* seen, const int* picked, int count,
    const uint8_t* gate, size_t gate_bytes, const uint8_t* up, size_t up_bytes,
    const uint8_t* down, size_t down_bytes);

static inline int32_t marrow_cpu_moe_route_and_eval_mt_c(
    int m, int hidden, int num_experts, int top_k, int moe_inter,
    const float* logits, const float* x_in, float* y_out,
    int32_t gate_type, const uint8_t* gate_data,
    int32_t up_type, const uint8_t* up_data,
    int32_t down_type, const uint8_t* down_data,
    float* tmp_g, float* tmp_u, float* tmp_down,
    int num_slots, McmPrefetch prefetch, uint64_t* seen, size_t expert_stride
) {
    if (!logits || !x_in || !y_out || !gate_data || !up_data || !down_data || !tmp_g || !tmp_u || !tmp_down) return -1;
    if (m <= 0 || hidden <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts || top_k > 64 || moe_inter <= 0) return -1;
    if (num_slots < 1) num_slots = 1;
    size_t gate_exp_bytes = marrow_cpu_mat_bytes_c(gate_type, moe_inter, hidden);
    size_t up_exp_bytes = marrow_cpu_mat_bytes_c(up_type, moe_inter, hidden);
    size_t down_exp_bytes = marrow_cpu_mat_bytes_c(down_type, hidden, moe_inter);
    if (!gate_exp_bytes || !up_exp_bytes || !down_exp_bytes) return -2;
    /* For interleaved weights the three bases address expert zero and
       every projection advances by the same whole-record stride. */
    if (expert_stride) {
        if (expert_stride != gate_exp_bytes + up_exp_bytes + down_exp_bytes) return -2;
        gate_exp_bytes = up_exp_bytes = down_exp_bytes = expert_stride;
    }

    memset(y_out, 0, (size_t)m * (size_t)hidden * sizeof(float));
    for (int t = 0; t < m; ++t) {
        const float* row_l = logits + (size_t)t * (size_t)num_experts;
        const float* row_x = x_in + (size_t)t * (size_t)hidden;
        float* row_y = y_out + (size_t)t * (size_t)hidden;
        float max_l = row_l[0];
        for (int e = 1; e < num_experts; ++e) if (row_l[e] > max_l) max_l = row_l[e];
        /* Reuse each softmax numerator for all picks, preserving ties and rounding. */
        float cache[512];
        float* scores = num_experts <= 512 ? cache : (float*)malloc((size_t)num_experts * sizeof(float));
        if (!scores) return -2;
        float sum_e = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            scores[e] = expf(row_l[e] - max_l);
            sum_e += scores[e];
        }
        if (!(sum_e > 0.0f)) {
            if (scores != cache) free(scores);
            return -2;
        }
        float inv_e = 1.0f / sum_e;
        for (int e = 0; e < num_experts; ++e) scores[e] *= inv_e;

        int picked[64];
        float weights[64];
        int k_eff = top_k;
        float w_sum = 0.0f;
        for (int ki = 0; ki < k_eff; ++ki) {
            int best_e = -1;
            float best_p = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                float p = scores[e];
                if (p > best_p) { best_p = p; best_e = e; }
            }
            scores[best_e] = -1.0f;
            picked[ki] = best_e;
            weights[ki] = best_p;
            w_sum += best_p;
        }
        if (scores != cache) free(scores);
        if (prefetch) prefetch(seen, picked, k_eff, gate_data, gate_exp_bytes,
                               up_data, expert_stride ? 0 : up_exp_bytes, down_data, expert_stride ? 0 : down_exp_bytes);
        float w_norm = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        if (num_slots >= k_eff && k_eff > 1) {
#if !defined(MARROW_CPU_MOE_NO_THREADS)
            McmMoeJob job;
            job.hidden = hidden;
            job.moe_inter = moe_inter;
            job.num_tasks = k_eff;
            job.picked = picked;
            job.row_x = row_x;
            job.gate_type = gate_type;
            job.gate_data = gate_data;
            job.gate_exp_bytes = gate_exp_bytes;
            job.up_type = up_type;
            job.up_data = up_data;
            job.up_exp_bytes = up_exp_bytes;
            job.down_type = down_type;
            job.down_data = down_data;
            job.down_exp_bytes = down_exp_bytes;
            job.tmp_g = tmp_g;
            job.tmp_u = tmp_u;
            job.tmp_down = tmp_down;
            job.status = 0;
            int32_t prc = mcm_pool_run_job(&job);
            if (prc != 0) return prc;
            for (int ki = 0; ki < k_eff; ++ki) {
                float ew = weights[ki] * w_norm;
                const float* td = tmp_down + (size_t)ki * (size_t)hidden;
                for (int j = 0; j < hidden; ++j) row_y[j] += ew * td[j];
            }
            continue;
#endif
        }
        for (int ki = 0; ki < k_eff; ++ki) {
            int exp_idx = picked[ki];
            float ew = weights[ki] * w_norm;
            if (marrow_cpu_gemv_dispatch_c(gate_type, gate_data + (size_t)exp_idx * gate_exp_bytes, row_x, tmp_g, moe_inter, hidden) != 0) return -3;
            if (marrow_cpu_gemv_dispatch_c(up_type, up_data + (size_t)exp_idx * up_exp_bytes, row_x, tmp_u, moe_inter, hidden) != 0) return -3;
            for (int j = 0; j < moe_inter; ++j) {
                float gv = tmp_g[j];
                tmp_g[j] = (gv / (1.0f + expf(-gv))) * tmp_u[j];
            }
            if (marrow_cpu_gemv_dispatch_c(down_type, down_data + (size_t)exp_idx * down_exp_bytes, tmp_g, tmp_down, hidden, moe_inter) != 0) return -3;
            for (int j = 0; j < hidden; ++j) row_y[j] += ew * tmp_down[j];
        }
    }
    return 0;
}

static inline int32_t marrow_cpu_moe_route_and_eval_c(
    int m, int hidden, int num_experts, int top_k, int moe_inter,
    const float* logits, const float* x_in, float* y_out,
    int32_t gate_type, const uint8_t* gate_data,
    int32_t up_type, const uint8_t* up_data,
    int32_t down_type, const uint8_t* down_data,
    float* tmp_g, float* tmp_u, float* tmp_down
) {
    return marrow_cpu_moe_route_and_eval_mt_c(
        m, hidden, num_experts, top_k, moe_inter,
        logits, x_in, y_out,
        gate_type, gate_data, up_type, up_data, down_type, down_data,
        tmp_g, tmp_u, tmp_down, 1, NULL, NULL, 0
    );
}

#endif /* MARROW_CPU_MOE_H */
