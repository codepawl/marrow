/*
 * Wave E4 CUDA kernels (compiled standalone to build/marrow_cuda_e4_ops.cubin).
 * Keeps train_ops.cu untouched for concurrent session isolation.
 */
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define E4_PAGE_TOKENS 16u

__device__ __forceinline__ float e4_f32_from_fp8_e4m3fn(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf((float)mant, -9);
    } else if (exp == 15u && mant == 7u) {
        return __int_as_float(0x7FC00000);
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float e4_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float e4_block_sum_256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = e4_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = e4_warp_sum(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float e4_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

/* Rotate Q into q_rot for all heads (shared helper for I8 paged KV). */
extern "C" __global__ void e4_kv_paged_rope_q_f32(
    const float* q_in,
    float* q_rot,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = batch_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t b = tmp / heads;
    float pos = (float)slot_pos[b];
    float ang = pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t off = (b * heads + h) * head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j]          = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

/* Paged RoPE + FP16 KV append: 1 thread per (b, h, j < head_dim/2). */
extern "C" __global__ void e4_kv_paged_rope_append_f16(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_rot,
    __half* k_pool,
    __half* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = batch_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t b = tmp / heads;
    uint32_t pos = slot_pos[b];
    float ang = (float)pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t qoff = (b * heads + h) * head_dim;
    float q0 = q_in[qoff + j];
    float q1 = q_in[qoff + j + half_d];
    q_rot[qoff + j]          = q0 * cs - q1 * sn;
    q_rot[qoff + j + half_d] = q0 * sn + q1 * cs;
    if (h < kv_heads) {
        int32_t pb = block_table[b * max_blocks + (uint64_t)(pos / E4_PAGE_TOKENS)];
        if (pb < 0) return;
        uint64_t pit = (uint64_t)(pos % E4_PAGE_TOKENS);
        uint64_t koff = (b * kv_heads + h) * head_dim;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        uint64_t poff = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pit) * head_dim;
        k_pool[poff + j]          = __float2half_rn(k0 * cs - k1 * sn);
        k_pool[poff + j + half_d] = __float2half_rn(k0 * sn + k1 * cs);
        v_pool[poff + j]          = __float2half_rn(v_in[koff + j]);
        v_pool[poff + j + half_d] = __float2half_rn(v_in[koff + j + half_d]);
    }
}

// One warp per head. Reproduce the 128-thread RMSNorm reduction tree,
// then rotate normalized pairs without writing intermediate Q or K rows.
extern "C" __global__ void e4_kv_paged_norm_rope_f16(
    const float* q_in, const float* k_in, const float* v_in, float* q_rot,
    __half* k_pool, __half* v_pool, const int32_t* block_table,
    const uint32_t* slot_pos, const float* inv_freq, uint64_t batch_n,
    uint64_t max_blocks, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    float mscale, const float* q_norm, const float* k_norm, float eps
) {
    const uint32_t lane = threadIdx.x;
    const uint64_t b = blockIdx.y;
    if (b >= batch_n) return;
    const bool key = blockIdx.x >= heads;
    const uint64_t h = key ? blockIdx.x - heads : blockIdx.x;
    const uint64_t off = (b * (key ? kv_heads : heads) + h) * head_dim;
    const float* row = (key ? k_in : q_in) + off;
    const float* weight = key ? k_norm : q_norm;
    float sum[4] = {};
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t d = lane + i * 32u;
        if (d < head_dim) sum[i] = row[d] * row[d];
        if (d + 128u < head_dim) sum[i] = fmaf(row[d + 128u], row[d + 128u], sum[i]);
    }
    float sq = (__fadd_rn(sum[0], sum[2]) + __fadd_rn(sum[1], sum[3]));
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, step);
    }
    const float inv = rsqrtf(sq / (float)head_dim + eps);
    const uint32_t pos = slot_pos[b];
    uint64_t dst = off;
    if (key) {
        int32_t pb = block_table[b * max_blocks + pos / E4_PAGE_TOKENS];
        if (pb < 0) return;
        dst = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pos % E4_PAGE_TOKENS) * head_dim;
    }
    const uint32_t half_d = (uint32_t)head_dim >> 1;
    for (uint32_t j = lane; j < half_d; j += 32u) {
        const float angle = (float)pos * inv_freq[j];
        const float cs = cosf(angle) * mscale;
        const float sn = sinf(angle) * mscale;
        const float x = row[j] * inv * weight[j];
        const float y = row[j + half_d] * inv * weight[j + half_d];
        const float a = x * cs - y * sn;
        // Preserve the distinct Q and K multiply-add order from the
        // unfused CUDA path before rounding keys to half precision.
        const float z = key ? fmaf(x, sn, __fmul_rn(y, cs))
                            : fmaf(y, cs, __fmul_rn(x, sn));
        if (key) {
            k_pool[dst + j] = __float2half_rn(a);
            k_pool[dst + j + half_d] = __float2half_rn(z);
            v_pool[dst + j] = __float2half_rn(v_in[off + j]);
            v_pool[dst + j + half_d] = __float2half_rn(v_in[off + j + half_d]);
        } else {
            q_rot[dst + j] = a;
            q_rot[dst + j + half_d] = z;
        }
    }
}

/* Paged RoPE + per-(page, kv_head, pit) symmetric INT8 KV append. Grid=(batch_n * kv_heads), Block=128. */
extern "C" __global__ void e4_kv_paged_rope_append_i8(
    const float* k_in,
    const float* v_in,
    int8_t* k_pool,
    int8_t* v_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * kv_heads) return;
    uint64_t b = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    uint32_t pos = slot_pos[b];
    int32_t pb = block_table[b * max_blocks + (uint64_t)(pos / E4_PAGE_TOKENS)];
    if (pb < 0) return;
    uint64_t pit = (uint64_t)(pos % E4_PAGE_TOKENS);
    uint64_t half_d = head_dim >> 1;
    uint64_t koff = (b * kv_heads + kh) * head_dim;
    uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + pit;
    uint64_t poff = soff * head_dim;

    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float smem[8];
    __shared__ float s_ks;
    __shared__ float s_vs;

    float kmax = 0.0f;
    float vmax = 0.0f;
    for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
        float ang = (float)pos * inv_freq[j];
        float cs = cosf(ang) * mscale;
        float sn = sinf(ang) * mscale;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j];
        float v1 = v_in[koff + j + half_d];
        if (head_dim <= 256u) {
            sk[j] = rk0; sk[j + half_d] = rk1;
            sv[j] = v0;  sv[j + half_d] = v1;
        }
        kmax = fmaxf(kmax, fmaxf(fabsf(rk0), fabsf(rk1)));
        vmax = fmaxf(vmax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    /* Block max reduction */
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_down_sync(0xFFFFFFFFu, kmax, off));
        vmax = fmaxf(vmax, __shfl_down_sync(0xFFFFFFFFu, vmax, off));
    }
    if (lane == 0) { smem[wid] = kmax; smem[wid + 4] = vmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float km = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        float vm = fmaxf(fmaxf(smem[4], smem[5]), fmaxf(smem[6], smem[7]));
        s_ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        s_vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = s_ks;
        v_scale_pool[soff] = s_vs;
    }
    __syncthreads();
    float ik = 1.0f / s_ks;
    float iv = 1.0f / s_vs;
    if (head_dim <= 256u) {
        for (uint64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            int qk = __float2int_rn(sk[d] * ik);
            int qv = __float2int_rn(sv[d] * iv);
            if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
            if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
            k_pool[poff + d] = (int8_t)qk;
            v_pool[poff + d] = (int8_t)qv;
        }
    } else {
        for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
            float ang = (float)pos * inv_freq[j];
            float cs = cosf(ang) * mscale;
            float sn = sinf(ang) * mscale;
            float k0 = k_in[koff + j];
            float k1 = k_in[koff + j + half_d];
            int qk0 = max(-127, min(127, __float2int_rn((k0 * cs - k1 * sn) * ik)));
            int qk1 = max(-127, min(127, __float2int_rn((k0 * sn + k1 * cs) * ik)));
            int qv0 = max(-127, min(127, __float2int_rn(v_in[koff + j] * iv)));
            int qv1 = max(-127, min(127, __float2int_rn(v_in[koff + j + half_d] * iv)));
            k_pool[poff + j] = (int8_t)qk0;
            k_pool[poff + j + half_d] = (int8_t)qk1;
            v_pool[poff + j] = (int8_t)qv0;
            v_pool[poff + j + half_d] = (int8_t)qv1;
        }
    }
}

/* 8-warp split-KV parallel online-softmax paged GQA SDPA (F32 KV):
 * zero per-token __syncthreads(), 100% active lanes, 1 final merge barrier.
 */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_f32(
    const float* q_rot,
    const float* k_pool,
    const float* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t g = heads / kv_heads;
    uint64_t kh = h / g;
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];

    if (head_dim > 256u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float m = -1.0e30f;
        float l = 0.0f;
        uint64_t d0 = threadIdx.x;
        uint64_t d1 = threadIdx.x + 256u;
        float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
        float q1 = (d1 < head_dim) ? q[d1] : 0.0f;
        for (uint64_t t = start; t < kv_len; ++t) {
            int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
            if (pb < 0) continue;
            uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
            float dot = q0 * ((d0 < head_dim) ? k_pool[poff + d0] : 0.0f) + q1 * ((d1 < head_dim) ? k_pool[poff + d1] : 0.0f);
            for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) dot += q[d] * k_pool[poff + d];
            float score = e4_softcap(e4_block_sum_256(dot, sm_m) * scale, softcap);
            float m_new = fmaxf(m, score);
            float alpha = (m > -1.0e29f) ? __expf(m - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            if (d0 < head_dim) acc0 = acc0 * alpha + p * v_pool[poff + d0];
            if (d1 < head_dim) acc1 = acc1 * alpha + p * v_pool[poff + d1];
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (d0 < head_dim) o[d0] = acc0 * inv_l;
        if (d1 < head_dim) o[d1] = acc1 * inv_l;
        return;
    }

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hd = (uint32_t)head_dim;
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (d < hd) ? q[d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m_w = -1.0e30f;
    float l_w = 0.0f;
    uint64_t first_blk = start / E4_PAGE_TOKENS;
    uint64_t last_blk = (kv_len - 1u) / E4_PAGE_TOKENS;

    for (uint64_t blk = first_blk + (uint64_t)wid; blk <= last_blk; blk += 8u) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t pbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS * head_dim;
        uint64_t t_base = blk * E4_PAGE_TOKENS;
        uint32_t pt_begin = (t_base < start) ? (uint32_t)(start - t_base) : 0u;
        uint32_t pt_end = (t_base + E4_PAGE_TOKENS > kv_len) ? (uint32_t)(kv_len - t_base) : E4_PAGE_TOKENS;
        for (uint32_t pt = pt_begin; pt < pt_end; ++pt) {
            uint64_t poff = pbase + (uint64_t)pt * head_dim;
            float dot = 0.0f;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(q_reg[c], k_pool[poff + d], dot);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(q_reg[c], k_pool[poff + d], dot);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float score = e4_softcap(dot * scale, softcap);
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(p, v_pool[poff + d], acc[c] * alpha);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(p, v_pool[poff + d], acc[c] * alpha);
                }
            }
        }
    }

    if (lane == 0u) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        if (d < hd) sm_o[wid * 256u + d] = acc[c];
    }
    __syncthreads();

    uint32_t d_out = threadIdx.x;
    if (d_out < hd) {
        float mg = -1.0e30f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float ov = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = __expf(sm_m[w] - mg);
                lg += sm_l[w] * factor;
                ov = fmaf(sm_o[w * 256u + d_out], factor, ov);
            }
        }
        o[d_out] = (lg > 0.0f) ? (ov / lg) : 0.0f;
    }
}

/* 8-warp split-KV parallel online-softmax paged GQA SDPA (FP16 KV):
 * zero per-token __syncthreads(), 100% active lanes, 1 final merge barrier.
 */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t g = heads / kv_heads;
    uint64_t kh = h / g;
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];

    if (head_dim > 256u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float m = -1.0e30f;
        float l = 0.0f;
        uint64_t d0 = threadIdx.x;
        uint64_t d1 = threadIdx.x + 256u;
        float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
        float q1 = (d1 < head_dim) ? q[d1] : 0.0f;
        for (uint64_t t = start; t < kv_len; ++t) {
            int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
            if (pb < 0) continue;
            uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
            float dot = q0 * ((d0 < head_dim) ? __half2float(k_pool[poff + d0]) : 0.0f)
                      + q1 * ((d1 < head_dim) ? __half2float(k_pool[poff + d1]) : 0.0f);
            for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) dot += q[d] * __half2float(k_pool[poff + d]);
            float score = e4_softcap(e4_block_sum_256(dot, sm_m) * scale, softcap);
            float m_new = fmaxf(m, score);
            float alpha = (m > -1.0e29f) ? __expf(m - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            if (d0 < head_dim) acc0 = acc0 * alpha + p * __half2float(v_pool[poff + d0]);
            if (d1 < head_dim) acc1 = acc1 * alpha + p * __half2float(v_pool[poff + d1]);
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (d0 < head_dim) o[d0] = acc0 * inv_l;
        if (d1 < head_dim) o[d1] = acc1 * inv_l;
        return;
    }

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hd = (uint32_t)head_dim;
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (d < hd) ? q[d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m_w = -1.0e30f;
    float l_w = 0.0f;
    uint64_t first_blk = start / E4_PAGE_TOKENS;
    uint64_t last_blk = (kv_len - 1u) / E4_PAGE_TOKENS;

    for (uint64_t blk = first_blk + (uint64_t)wid; blk <= last_blk; blk += 8u) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t pbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS * head_dim;
        uint64_t t_base = blk * E4_PAGE_TOKENS;
        uint32_t pt_begin = (t_base < start) ? (uint32_t)(start - t_base) : 0u;
        uint32_t pt_end = (t_base + E4_PAGE_TOKENS > kv_len) ? (uint32_t)(kv_len - t_base) : E4_PAGE_TOKENS;
        for (uint32_t pt = pt_begin; pt < pt_end; ++pt) {
            uint64_t poff = pbase + (uint64_t)pt * head_dim;
            float dot = 0.0f;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(q_reg[c], __half2float(k_pool[poff + d]), dot);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(q_reg[c], __half2float(k_pool[poff + d]), dot);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float score = e4_softcap(dot * scale, softcap);
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(p, __half2float(v_pool[poff + d]), acc[c] * alpha);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(p, __half2float(v_pool[poff + d]), acc[c] * alpha);
                }
            }
        }
    }

    if (lane == 0u) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        if (d < hd) sm_o[wid * 256u + d] = acc[c];
    }
    __syncthreads();

    uint32_t d_out = threadIdx.x;
    if (d_out < hd) {
        float mg = -1.0e30f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float ov = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = __expf(sm_m[w] - mg);
                lg += sm_l[w] * factor;
                ov = fmaf(sm_o[w * 256u + d_out], factor, ov);
            }
        }
        o[d_out] = (lg > 0.0f) ? (ov / lg) : 0.0f;
    }
}

/* 8-warp split-KV parallel online-softmax paged GQA SDPA (INT8 KV):
 * zero per-token __syncthreads(), 100% active lanes, 1 final merge barrier.
 */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t g = heads / kv_heads;
    uint64_t kh = h / g;
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];

    if (head_dim > 256u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float m = -1.0e30f;
        float l = 0.0f;
        uint64_t d0 = threadIdx.x;
        uint64_t d1 = threadIdx.x + 256u;
        float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
        float q1 = (d1 < head_dim) ? q[d1] : 0.0f;
        for (uint64_t t = start; t < kv_len; ++t) {
            int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
            if (pb < 0) continue;
            uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS);
            uint64_t poff = soff * head_dim;
            float ks = k_scale_pool[soff];
            float vs = v_scale_pool[soff];
            float dot = q0 * ((d0 < head_dim) ? ((float)k_pool[poff + d0] * ks) : 0.0f)
                      + q1 * ((d1 < head_dim) ? ((float)k_pool[poff + d1] * ks) : 0.0f);
            for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) dot += q[d] * ((float)k_pool[poff + d] * ks);
            float score = e4_softcap(e4_block_sum_256(dot, sm_m) * scale, softcap);
            float m_new = fmaxf(m, score);
            float alpha = (m > -1.0e29f) ? __expf(m - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            if (d0 < head_dim) acc0 = acc0 * alpha + p * ((float)v_pool[poff + d0] * vs);
            if (d1 < head_dim) acc1 = acc1 * alpha + p * ((float)v_pool[poff + d1] * vs);
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (d0 < head_dim) o[d0] = acc0 * inv_l;
        if (d1 < head_dim) o[d1] = acc1 * inv_l;
        return;
    }

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hd = (uint32_t)head_dim;
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (d < hd) ? q[d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m_w = -1.0e30f;
    float l_w = 0.0f;
    uint64_t first_blk = start / E4_PAGE_TOKENS;
    uint64_t last_blk = (kv_len - 1u) / E4_PAGE_TOKENS;

    for (uint64_t blk = first_blk + (uint64_t)wid; blk <= last_blk; blk += 8u) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t sbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS;
        uint64_t pbase = sbase * head_dim;
        uint64_t t_base = blk * E4_PAGE_TOKENS;
        uint32_t pt_begin = (t_base < start) ? (uint32_t)(start - t_base) : 0u;
        uint32_t pt_end = (t_base + E4_PAGE_TOKENS > kv_len) ? (uint32_t)(kv_len - t_base) : E4_PAGE_TOKENS;
        for (uint32_t pt = pt_begin; pt < pt_end; ++pt) {
            uint64_t soff = sbase + (uint64_t)pt;
            uint64_t poff = pbase + (uint64_t)pt * head_dim;
            float ks = k_scale_pool[soff];
            float vs = v_scale_pool[soff];
            float dot = 0.0f;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(q_reg[c], (float)k_pool[poff + d], dot);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(q_reg[c], (float)k_pool[poff + d], dot);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float score = e4_softcap(dot * (ks * scale), softcap);
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            float pv = p * vs;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(pv, (float)v_pool[poff + d], acc[c] * alpha);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(pv, (float)v_pool[poff + d], acc[c] * alpha);
                }
            }
        }
    }

    if (lane == 0u) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        if (d < hd) sm_o[wid * 256u + d] = acc[c];
    }
    __syncthreads();

    uint32_t d_out = threadIdx.x;
    if (d_out < hd) {
        float mg = -1.0e30f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float ov = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = __expf(sm_m[w] - mg);
                lg += sm_l[w] * factor;
                ov = fmaf(sm_o[w * 256u + d_out], factor, ov);
            }
        }
        o[d_out] = (lg > 0.0f) ? (ov / lg) : 0.0f;
    }
}

/* MoE top-k softmax router: 1 block (32 threads) per token row. */
extern "C" __global__ void e4_moe_topk_router_f32(
    const float* logits,
    int32_t* topk_idx,
    float* topk_weights,
    uint64_t rows,
    uint64_t num_experts,
    uint64_t top_k,
    int32_t renorm
) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || num_experts == 0u || top_k == 0u) return;
    if (threadIdx.x != 0) return;
    const float* row = logits + r * num_experts;
    int32_t* oi = topk_idx + r * top_k;
    float* ow = topk_weights + r * top_k;
    float mx = -1.0e30f;
    for (uint64_t e = 0u; e < num_experts; ++e) {
        if (row[e] > mx) mx = row[e];
    }
    float denom = 0.0f;
    for (uint64_t e = 0u; e < num_experts; ++e) denom += expf(row[e] - mx);
    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    float picked_sum = 0.0f;
    for (uint64_t k = 0u; k < top_k; ++k) {
        float best_v = -1.0e30f;
        int32_t best_e = 0;
        for (uint64_t e = 0u; e < num_experts; ++e) {
            int used = 0;
            for (uint64_t p = 0u; p < k; ++p) {
                if (oi[p] == (int32_t)e) { used = 1; break; }
            }
            if (!used && row[e] > best_v) {
                best_v = row[e];
                best_e = (int32_t)e;
            }
        }
        oi[k] = best_e;
        float w = expf(best_v - mx) * inv_d;
        ow[k] = w;
        picked_sum += w;
    }
    if (renorm && picked_sum > 1e-12f) {
        float inv_p = 1.0f / picked_sum;
        for (uint64_t k = 0u; k < top_k; ++k) ow[k] *= inv_p;
    }
}

/* Native FP8 E4M3FN GEMV: 1 warp per output row, 8 warps per block. */
extern "C" __global__ void e4_fp8_e4m3_gemv_f32(
    const float* x,
    const uint8_t* w_fp8,
    float w_scale,
    float* y,
    uint64_t n,
    uint64_t k,
    int32_t add_to_out
) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (uint64_t)(threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    const uint8_t* wr = w_fp8 + row * k;
    float acc = 0.0f;
    for (uint64_t j = (uint64_t)lane; j < k; j += 32u) {
        acc += e4_f32_from_fp8_e4m3fn(wr[j]) * x[j];
    }
    acc = e4_warp_sum(acc) * w_scale;
    if (lane == 0) {
        y[row] = add_to_out ? (y[row] + acc) : acc;
    }
}

/* Recurrent DeltaNet / Linear-Attention SSM step:
 * S_t = decay * S_{t-1} + outer(k_t, v_t - S_{t-1}^T k_t)
 * y_t = S_t^T q_t
 * Grid = (batch * heads), Block = 128 threads (each handles a slice of d_v columns).
 */
extern "C" __global__ void e4_ssm_deltanet_step_f32(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    float decay,
    float* out,
    uint64_t batch,
    uint64_t heads,
    uint64_t d_k,
    uint64_t d_v
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads) return;
    float* s_bh = state + bh * d_k * d_v;
    const float* q_bh = q + bh * d_k;
    const float* k_bh = k + bh * d_k;
    const float* v_bh = v + bh * d_v;
    float* o_bh = out + bh * d_v;

    for (uint64_t j = (uint64_t)threadIdx.x; j < d_v; j += blockDim.x) {
        float sk = 0.0f;
        for (uint64_t i = 0u; i < d_k; ++i) {
            sk += (decay * s_bh[i * d_v + j]) * k_bh[i];
        }
        float err = v_bh[j] - sk;
        float o = 0.0f;
        for (uint64_t i = 0u; i < d_k; ++i) {
            float ns = decay * s_bh[i * d_v + j] + k_bh[i] * err;
            s_bh[i * d_v + j] = ns;
            o += ns * q_bh[i];
        }
        o_bh[j] = o;
    }
}

/* Chunked paged RoPE for Q only (shared helper for INT8 chunk prefill). */
extern "C" __global__ void e4_kv_paged_rope_q_chunk_f32(
    const float* q_in,
    float* q_rot,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = chunk_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t t = tmp / heads;
    float ang = (float)(start_pos + t) * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t off = (t * heads + h) * head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j]          = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

/* Chunked paged RoPE + F32 KV append for a single slot. */
extern "C" __global__ void e4_kv_paged_rope_chunk_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_rot,
    float* k_pool,
    float* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = chunk_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t t = tmp / heads;
    uint64_t pos = start_pos + t;
    float ang = (float)pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t qoff = (t * heads + h) * head_dim;
    float q0 = q_in[qoff + j];
    float q1 = q_in[qoff + j + half_d];
    q_rot[qoff + j]          = q0 * cs - q1 * sn;
    q_rot[qoff + j + half_d] = q0 * sn + q1 * cs;
    if (h < kv_heads) {
        int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
        if (pb < 0) return;
        uint64_t pit = pos % E4_PAGE_TOKENS;
        uint64_t koff = (t * kv_heads + h) * head_dim;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        uint64_t poff = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pit) * head_dim;
        k_pool[poff + j]          = k0 * cs - k1 * sn;
        k_pool[poff + j + half_d] = k0 * sn + k1 * cs;
        v_pool[poff + j]          = v_in[koff + j];
        v_pool[poff + j + half_d] = v_in[koff + j + half_d];
    }
}

/* Chunked paged RoPE + FP16 KV append for a single slot. */
extern "C" __global__ void e4_kv_paged_rope_chunk_f16(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_rot,
    __half* k_pool,
    __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = chunk_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t t = tmp / heads;
    uint64_t pos = start_pos + t;
    float ang = (float)pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t qoff = (t * heads + h) * head_dim;
    float q0 = q_in[qoff + j];
    float q1 = q_in[qoff + j + half_d];
    q_rot[qoff + j]          = q0 * cs - q1 * sn;
    q_rot[qoff + j + half_d] = q0 * sn + q1 * cs;
    if (h < kv_heads) {
        int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
        if (pb < 0) return;
        uint64_t pit = pos % E4_PAGE_TOKENS;
        uint64_t koff = (t * kv_heads + h) * head_dim;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        uint64_t poff = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pit) * head_dim;
        k_pool[poff + j]          = __float2half_rn(k0 * cs - k1 * sn);
        k_pool[poff + j + half_d] = __float2half_rn(k0 * sn + k1 * cs);
        v_pool[poff + j]          = __float2half_rn(v_in[koff + j]);
        v_pool[poff + j + half_d] = __float2half_rn(v_in[koff + j + half_d]);
    }
}

/* Chunked paged RoPE + symmetric INT8 KV append. Grid=(chunk_n * kv_heads), Block=128. */
extern "C" __global__ void e4_kv_paged_rope_chunk_i8(
    const float* k_in,
    const float* v_in,
    int8_t* k_pool,
    int8_t* v_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= chunk_n * kv_heads) return;
    uint64_t t = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    uint64_t pos = start_pos + t;
    int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
    if (pb < 0) return;
    uint64_t pit = pos % E4_PAGE_TOKENS;
    uint64_t half_d = head_dim >> 1;
    uint64_t koff = (t * kv_heads + kh) * head_dim;
    uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + pit;
    uint64_t poff = soff * head_dim;

    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float smem[8];
    __shared__ float s_ks;
    __shared__ float s_vs;

    float kmax = 0.0f;
    float vmax = 0.0f;
    for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
        float ang = (float)pos * inv_freq[j];
        float cs = cosf(ang) * mscale;
        float sn = sinf(ang) * mscale;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j];
        float v1 = v_in[koff + j + half_d];
        if (head_dim <= 256u) {
            sk[j] = rk0; sk[j + half_d] = rk1;
            sv[j] = v0;  sv[j + half_d] = v1;
        }
        kmax = fmaxf(kmax, fmaxf(fabsf(rk0), fabsf(rk1)));
        vmax = fmaxf(vmax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_down_sync(0xFFFFFFFFu, kmax, off));
        vmax = fmaxf(vmax, __shfl_down_sync(0xFFFFFFFFu, vmax, off));
    }
    if (lane == 0) { smem[wid] = kmax; smem[wid + 4] = vmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float km = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        float vm = fmaxf(fmaxf(smem[4], smem[5]), fmaxf(smem[6], smem[7]));
        s_ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        s_vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = s_ks;
        v_scale_pool[soff] = s_vs;
    }
    __syncthreads();
    float ik = 1.0f / s_ks;
    float iv = 1.0f / s_vs;
    if (head_dim <= 256u) {
        for (uint64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            int qk = __float2int_rn(sk[d] * ik);
            int qv = __float2int_rn(sv[d] * iv);
            if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
            if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
            k_pool[poff + d] = (int8_t)qk;
            v_pool[poff + d] = (int8_t)qv;
        }
    } else {
        for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
            float ang = (float)pos * inv_freq[j];
            float cs = cosf(ang) * mscale;
            float sn = sinf(ang) * mscale;
            float k0 = k_in[koff + j];
            float k1 = k_in[koff + j + half_d];
            int qk0 = max(-127, min(127, __float2int_rn((k0 * cs - k1 * sn) * ik)));
            int qk1 = max(-127, min(127, __float2int_rn((k0 * sn + k1 * cs) * ik)));
            int qv0 = max(-127, min(127, __float2int_rn(v_in[koff + j] * iv)));
            int qv1 = max(-127, min(127, __float2int_rn(v_in[koff + j + half_d] * iv)));
            k_pool[poff + j] = (int8_t)qk0;
            k_pool[poff + j + half_d] = (int8_t)qk1;
            v_pool[poff + j] = (int8_t)qv0;
            v_pool[poff + j + half_d] = (int8_t)qv1;
        }
    }
}

/* Chunked causal paged GQA SDPA (F32 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_f32(
    const float* q_rot,
    const float* k_pool,
    const float* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
        float k0 = (d0 < head_dim) ? k_pool[poff + d0] : 0.0f;
        float k1 = (d1 < head_dim) ? k_pool[poff + d1] : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * k_pool[poff + d];
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * v_pool[poff + d0];
        if (d1 < head_dim) acc1 = acc1 * alpha + p * v_pool[poff + d1];
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* Chunked causal paged GQA SDPA (FP16 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
        float k0 = (d0 < head_dim) ? __half2float(k_pool[poff + d0]) : 0.0f;
        float k1 = (d1 < head_dim) ? __half2float(k_pool[poff + d1]) : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * __half2float(k_pool[poff + d]);
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * __half2float(v_pool[poff + d0]);
        if (d1 < head_dim) acc1 = acc1 * alpha + p * __half2float(v_pool[poff + d1]);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* Chunked causal paged GQA SDPA (INT8 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS);
        uint64_t poff = soff * head_dim;
        float ks = k_scale_pool[soff];
        float vs = v_scale_pool[soff];
        float k0 = (d0 < head_dim) ? ((float)k_pool[poff + d0] * ks) : 0.0f;
        float k1 = (d1 < head_dim) ? ((float)k_pool[poff + d1] * ks) : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * ((float)k_pool[poff + d] * ks);
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * ((float)v_pool[poff + d0] * vs);
        if (d1 < head_dim) acc1 = acc1 * alpha + p * ((float)v_pool[poff + d1] * vs);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* On-GPU batched greedy argmax. Grid=(batch_n), Block=256. Ties break to lowest index. */
extern "C" __global__ void e4_batched_argmax_f32(
    const float* logits,
    uint32_t* out_tokens,
    uint64_t batch_n,
    uint64_t vocab
) {
    uint64_t b = (uint64_t)blockIdx.x;
    if (b >= batch_n || vocab == 0u) return;
    const float* row = logits + b * vocab;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint64_t v = (uint64_t)threadIdx.x; v < vocab; v += 256u) {
        float val = row[v];
        if (val > best_v || (val == best_v && (uint32_t)v < best_i)) {
            best_v = val;
            best_i = (uint32_t)v;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? sv[lane] : -3.402823466e+38f;
        best_i = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_tokens[b] = best_i;
    }
}

/* Tiled paged flash prefill: BR=16 queries share each 16-token KV page in smem.
 * Block=512 (16 warps, 1 warp per query row). Warp-shuffle dot products eliminate
 * per-token block barriers. Requires head_dim <= 256.
 */
template <int DMAX>
__device__ __forceinline__ void e4_paged_flash_warp_step(
    uint32_t lane,
    uint32_t hd,
    uint64_t q_abs,
    uint64_t q_start,
    uint64_t page_base_t,
    const float* __restrict__ sk,
    const float* __restrict__ sv,
    const float q_reg[DMAX],
    float acc[DMAX],
    float& m,
    float& l,
    float scale,
    float softcap,
    int valid_q
) {
    if (!valid_q) return;
    #pragma unroll
    for (uint32_t pt = 0u; pt < E4_PAGE_TOKENS; ++pt) {
        uint64_t t_abs = page_base_t + pt;
        if (t_abs < q_start || t_abs > q_abs) continue;
        const float* krow = sk + (uint64_t)pt * hd;
        const float* vrow = sv + (uint64_t)pt * hd;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < DMAX; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) dot = fmaf(q_reg[c], krow[d], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
        score = e4_softcap(score, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? __expf(m - m_new) : 0.0f;
        float p = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int c = 0; c < DMAX; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) acc[c] = fmaf(p, vrow[d], acc[c] * alpha);
        }
    }
}

extern "C" __global__ void e4_kv_paged_flash_prefill_f32(
    const float* q_rot,
    const float* k_pool,
    const float* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_block = (uint64_t)blockIdx.x * E4_PAGE_TOKENS;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_block >= chunk_n || h >= heads || head_dim > 256u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_idx = q_block + (uint64_t)wid;
    int valid_q = (q_idx < chunk_n);
    uint64_t q_abs = start_pos + q_idx;
    uint64_t q_start = (sliding_window > 0u && (q_abs + 1u) > sliding_window) ? (q_abs + 1u - sliding_window) : 0u;
    uint64_t block_end_q = q_block + E4_PAGE_TOKENS - 1u;
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && (block_min_abs + 1u) > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / E4_PAGE_TOKENS;
    uint64_t last_blk = block_max_abs / E4_PAGE_TOKENS;

    __shared__ float sk[E4_PAGE_TOKENS * 256];
    __shared__ float sv[E4_PAGE_TOKENS * 256];

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (valid_q && d < hd) ? q_rot[(q_idx * heads + h) * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;
    uint32_t total_kv = E4_PAGE_TOKENS * hd;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t pbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS * head_dim;
        for (uint32_t idx = threadIdx.x; idx < total_kv; idx += 512u) {
            sk[idx] = k_pool[pbase + idx];
            sv[idx] = v_pool[pbase + idx];
        }
        __syncthreads();
        if (hd <= 128u) {
            e4_paged_flash_warp_step<4>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        } else {
            e4_paged_flash_warp_step<8>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + (q_idx * heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
    }
}

extern "C" __global__ void e4_kv_paged_flash_prefill_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_block = (uint64_t)blockIdx.x * E4_PAGE_TOKENS;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_block >= chunk_n || h >= heads || head_dim > 256u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_idx = q_block + (uint64_t)wid;
    int valid_q = (q_idx < chunk_n);
    uint64_t q_abs = start_pos + q_idx;
    uint64_t q_start = (sliding_window > 0u && (q_abs + 1u) > sliding_window) ? (q_abs + 1u - sliding_window) : 0u;
    uint64_t block_end_q = q_block + E4_PAGE_TOKENS - 1u;
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && (block_min_abs + 1u) > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / E4_PAGE_TOKENS;
    uint64_t last_blk = block_max_abs / E4_PAGE_TOKENS;

    __shared__ float sk[E4_PAGE_TOKENS * 256];
    __shared__ float sv[E4_PAGE_TOKENS * 256];

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (valid_q && d < hd) ? q_rot[(q_idx * heads + h) * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;
    uint32_t total_kv = E4_PAGE_TOKENS * hd;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t pbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS * head_dim;
        for (uint32_t idx = threadIdx.x; idx < total_kv; idx += 512u) {
            sk[idx] = __half2float(k_pool[pbase + idx]);
            sv[idx] = __half2float(v_pool[pbase + idx]);
        }
        __syncthreads();
        if (hd <= 128u) {
            e4_paged_flash_warp_step<4>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        } else {
            e4_paged_flash_warp_step<8>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + (q_idx * heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
    }
}

extern "C" __global__ void e4_kv_paged_flash_prefill_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_block = (uint64_t)blockIdx.x * E4_PAGE_TOKENS;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_block >= chunk_n || h >= heads || head_dim > 256u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_idx = q_block + (uint64_t)wid;
    int valid_q = (q_idx < chunk_n);
    uint64_t q_abs = start_pos + q_idx;
    uint64_t q_start = (sliding_window > 0u && (q_abs + 1u) > sliding_window) ? (q_abs + 1u - sliding_window) : 0u;
    uint64_t block_end_q = q_block + E4_PAGE_TOKENS - 1u;
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && (block_min_abs + 1u) > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / E4_PAGE_TOKENS;
    uint64_t last_blk = block_max_abs / E4_PAGE_TOKENS;

    __shared__ float sk[E4_PAGE_TOKENS * 256];
    __shared__ float sv[E4_PAGE_TOKENS * 256];
    __shared__ float s_ks[E4_PAGE_TOKENS];
    __shared__ float s_vs[E4_PAGE_TOKENS];

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (valid_q && d < hd) ? q_rot[(q_idx * heads + h) * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;
    uint32_t total_kv = E4_PAGE_TOKENS * hd;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t sbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS;
        uint64_t pbase = sbase * head_dim;
        if (threadIdx.x < E4_PAGE_TOKENS) {
            s_ks[threadIdx.x] = k_scale_pool[sbase + threadIdx.x];
            s_vs[threadIdx.x] = v_scale_pool[sbase + threadIdx.x];
        }
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < total_kv; idx += 512u) {
            uint32_t pt = idx / hd;
            sk[idx] = (float)k_pool[pbase + idx] * s_ks[pt];
            sv[idx] = (float)v_pool[pbase + idx] * s_vs[pt];
        }
        __syncthreads();
        if (hd <= 128u) {
            e4_paged_flash_warp_step<4>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        } else {
            e4_paged_flash_warp_step<8>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + (q_idx * heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ unsigned e4_pack_f16(float x, float y) {
#if __CUDA_ARCH__ >= 800
    unsigned bits;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
#else
    return __half_as_ushort(__float2half_rn(x)) | (unsigned(__half_as_ushort(__float2half_rn(y))) << 16);
#endif
}

__device__ __forceinline__ void e4_mma_f16(
    float4& o, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

/* Tensor Core m16n8k16 paged FlashAttention-2 prefill body (BR=64, BC=16=page, 4 warps, 8.7 KB smem). */
template <int D, bool IS_I8>
__device__ __forceinline__ void e4_paged_fa2_tc_body(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_pool_v,
    const void* __restrict__ v_pool_v,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ row_tbl,
    uint64_t start_pos,
    float* __restrict__ out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    float scale,
    float softcap,
    uint64_t sliding_window,
    uint16_t* __restrict__ k_smem,
    uint16_t* __restrict__ v_smem
) {
    constexpr int BR = 64;
    constexpr int BC = 16;
    constexpr int SMS = D + 8;
    constexpr int VEC_PER_ROW = D / 8;
    constexpr int TOTAL_VECS = BC * VEC_PER_ROW;

    uint32_t q_tile = (uint32_t)(gridDim.x - 1u - blockIdx.x);
    uint32_t h = (uint32_t)blockIdx.y;
    uint64_t q_block = (uint64_t)q_tile * (uint64_t)BR;
    if (q_block >= chunk_n || (uint64_t)h >= heads) return;

    uint32_t kh = h / (uint32_t)(heads / kv_heads);
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = lane >> 2;
    uint32_t a = (lane & 3u) << 1;

    uint64_t sq_base = q_block + (uint64_t)wid * 16u;
    uint64_t sq0 = sq_base + (uint64_t)r;
    uint64_t sq1 = sq_base + (uint64_t)(r + 8u);
    bool vq0 = (sq0 < chunk_n);
    bool vq1 = (sq1 < chunk_n);
    uint64_t q_abs0 = start_pos + sq0;
    uint64_t q_abs1 = start_pos + sq1;
    uint64_t q_start0 = (sliding_window > 0u && q_abs0 + 1u > sliding_window) ? (q_abs0 + 1u - sliding_window) : 0u;
    uint64_t q_start1 = (sliding_window > 0u && q_abs1 + 1u > sliding_window) ? (q_abs1 + 1u - sliding_window) : 0u;

    unsigned q_reg[D / 8][2];
    uint64_t qb0 = (sq0 * heads + (uint64_t)h) * (uint64_t)D;
    uint64_t qb1 = (sq1 * heads + (uint64_t)h) * (uint64_t)D;
    #pragma unroll
    for (int i = 0; i < D / 8; ++i) {
        q_reg[i][0] = vq0 ? e4_pack_f16(q_rot[qb0 + i * 8 + a], q_rot[qb0 + i * 8 + a + 1u]) : 0u;
        q_reg[i][1] = vq1 ? e4_pack_f16(q_rot[qb1 + i * 8 + a], q_rot[qb1 + i * 8 + a + 1u]) : 0u;
    }

    float4 o_acc[D / 8];
    #pragma unroll
    for (int j = 0; j < D / 8; ++j) o_acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float s0 = 0.0f;
    float s1 = 0.0f;

    uint64_t block_end_q = q_block + (uint64_t)(BR - 1);
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && block_min_abs + 1u > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / (uint64_t)BC;
    uint64_t last_blk = block_max_abs / (uint64_t)BC;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t sbase = ((uint64_t)pb * kv_heads + (uint64_t)kh) * (uint64_t)BC;
        uint64_t pbase = sbase * (uint64_t)D;

        if constexpr (!IS_I8) {
            const __half* kp = reinterpret_cast<const __half*>(k_pool_v) + pbase;
            const __half* vp = reinterpret_cast<const __half*>(v_pool_v) + pbase;
            #pragma unroll
            for (uint32_t vidx = tid; vidx < (uint32_t)TOTAL_VECS; vidx += 128u) {
                uint32_t row = vidx / (uint32_t)VEC_PER_ROW;
                uint32_t col8 = (vidx - row * (uint32_t)VEC_PER_ROW) * 8u;
                *reinterpret_cast<uint4*>(k_smem + row * SMS + col8) =
                    *reinterpret_cast<const uint4*>(kp + row * D + col8);
                *reinterpret_cast<uint4*>(v_smem + row * SMS + col8) =
                    *reinterpret_cast<const uint4*>(vp + row * D + col8);
            }
        } else {
            const int8_t* kp = reinterpret_cast<const int8_t*>(k_pool_v) + pbase;
            const int8_t* vp = reinterpret_cast<const int8_t*>(v_pool_v) + pbase;
            #pragma unroll
            for (uint32_t vidx = tid; vidx < (uint32_t)TOTAL_VECS; vidx += 128u) {
                uint32_t row = vidx / (uint32_t)VEC_PER_ROW;
                uint32_t col8 = (vidx - row * (uint32_t)VEC_PER_ROW) * 8u;
                float ks = k_scale_pool[sbase + row];
                float vs = v_scale_pool[sbase + row];
                uint2 kq = *reinterpret_cast<const uint2*>(kp + row * D + col8);
                uint2 vq = *reinterpret_cast<const uint2*>(vp + row * D + col8);
                char4 k0 = *reinterpret_cast<const char4*>(&kq.x);
                char4 k1 = *reinterpret_cast<const char4*>(&kq.y);
                char4 v0 = *reinterpret_cast<const char4*>(&vq.x);
                char4 v1 = *reinterpret_cast<const char4*>(&vq.y);
                *reinterpret_cast<uint4*>(k_smem + row * SMS + col8) = make_uint4(
                    e4_pack_f16((float)k0.x * ks, (float)k0.y * ks),
                    e4_pack_f16((float)k0.z * ks, (float)k0.w * ks),
                    e4_pack_f16((float)k1.x * ks, (float)k1.y * ks),
                    e4_pack_f16((float)k1.z * ks, (float)k1.w * ks));
                *reinterpret_cast<uint4*>(v_smem + row * SMS + col8) = make_uint4(
                    e4_pack_f16((float)v0.x * vs, (float)v0.y * vs),
                    e4_pack_f16((float)v0.z * vs, (float)v0.w * vs),
                    e4_pack_f16((float)v1.x * vs, (float)v1.y * vs),
                    e4_pack_f16((float)v1.z * vs, (float)v1.w * vs));
            }
        }
        __syncthreads();

        float4 logits[2];
        float mt0 = -INFINITY;
        float mt1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int t = 0; t < D / 8; t += 2) {
                const uint16_t* kb = k_smem + (j * 8 + (lane & 7u)) * SMS + t * 8 + (lane & 8u);
                unsigned addr = (unsigned)__cvta_generic_to_shared(kb);
                unsigned b0, b1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                e4_mma_f16(z, q_reg[t][0], q_reg[t][1], q_reg[t + 1][0], q_reg[t + 1][1], b0, b1);
            }
            uint64_t sk_x = blk * (uint64_t)BC + (uint64_t)(j * 8u + a);
            uint64_t sk_y = sk_x + 1u;
            bool m_x = !vq0 || sk_x < q_start0 || sk_x > q_abs0;
            bool m_y = !vq0 || sk_y < q_start0 || sk_y > q_abs0;
            bool m_z = !vq1 || sk_x < q_start1 || sk_x > q_abs1;
            bool m_w = !vq1 || sk_y < q_start1 || sk_y > q_abs1;
            z.x = m_x ? -INFINITY : e4_softcap(z.x * scale, softcap);
            z.y = m_y ? -INFINITY : e4_softcap(z.y * scale, softcap);
            z.z = m_z ? -INFINITY : e4_softcap(z.z * scale, softcap);
            z.w = m_w ? -INFINITY : e4_softcap(z.w * scale, softcap);
            mt0 = fmaxf(mt0, fmaxf(z.x, z.y));
            mt1 = fmaxf(mt1, fmaxf(z.z, z.w));
            logits[j] = z;
        }

        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, off));
        }
        float new_m0 = fmaxf(m0, mt0);
        float new_m1 = fmaxf(m1, mt1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : ((new_m0 == -INFINITY) ? 1.0f : __expf(m0 - new_m0));
        float alpha1 = (m1 == -INFINITY) ? 0.0f : ((new_m1 == -INFINITY) ? 1.0f : __expf(m1 - new_m1));
        s0 *= alpha0;
        s1 *= alpha1;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            o_acc[j].x *= alpha0;
            o_acc[j].y *= alpha0;
            o_acc[j].z *= alpha1;
            o_acc[j].w *= alpha1;
        }
        float st0 = 0.0f;
        float st1 = 0.0f;
        unsigned p_frag[2][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = logits[j];
            float px = (z.x == -INFINITY || new_m0 == -INFINITY) ? 0.0f : __expf(z.x - new_m0);
            float py = (z.y == -INFINITY || new_m0 == -INFINITY) ? 0.0f : __expf(z.y - new_m0);
            float pz = (z.z == -INFINITY || new_m1 == -INFINITY) ? 0.0f : __expf(z.z - new_m1);
            float pw = (z.w == -INFINITY || new_m1 == -INFINITY) ? 0.0f : __expf(z.w - new_m1);
            st0 += px + py;
            st1 += pz + pw;
            p_frag[j][0] = e4_pack_f16(px, py);
            p_frag[j][1] = e4_pack_f16(pz, pw);
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            st0 += __shfl_xor_sync(0xFFFFFFFFu, st0, off);
            st1 += __shfl_xor_sync(0xFFFFFFFFu, st1, off);
        }
        s0 += st0;
        s1 += st1;
        m0 = new_m0;
        m1 = new_m1;

        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const uint16_t* vb = v_smem + (lane & 15u) * SMS + j * 8;
            unsigned addr = (unsigned)__cvta_generic_to_shared(vb);
            unsigned b0, b1;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
            e4_mma_f16(o_acc[j], p_frag[0][0], p_frag[0][1], p_frag[1][0], p_frag[1][1], b0, b1);
        }
        __syncthreads();
    }

    float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
    if (vq0) {
        float* ob = out + qb0;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            *reinterpret_cast<float2*>(ob + j * 8 + a) = make_float2(o_acc[j].x * inv0, o_acc[j].y * inv0);
        }
    }
    if (vq1) {
        float* ob = out + qb1;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            *reinterpret_cast<float2*>(ob + j * 8 + a) = make_float2(o_acc[j].z * inv1, o_acc[j].w * inv1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
e4_kv_paged_flash_tc_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    __shared__ __align__(16) uint16_t smem[2 * 16 * 136];
    uint16_t* ks = smem;
    uint16_t* vs = smem + 16 * 136;
    if (head_dim == 128u) {
        e4_paged_fa2_tc_body<128, false>(
            q_rot, k_pool, v_pool, NULL, NULL, row_tbl, start_pos, out,
            chunk_n, heads, kv_heads, scale, softcap, sliding_window, ks, vs);
    } else if (head_dim == 64u) {
        e4_paged_fa2_tc_body<64, false>(
            q_rot, k_pool, v_pool, NULL, NULL, row_tbl, start_pos, out,
            chunk_n, heads, kv_heads, scale, softcap, sliding_window, ks, vs);
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
e4_kv_paged_flash_tc_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    __shared__ __align__(16) uint16_t smem[2 * 16 * 136];
    uint16_t* ks = smem;
    uint16_t* vs = smem + 16 * 136;
    if (head_dim == 128u) {
        e4_paged_fa2_tc_body<128, true>(
            q_rot, k_pool, v_pool, k_scale_pool, v_scale_pool, row_tbl, start_pos, out,
            chunk_n, heads, kv_heads, scale, softcap, sliding_window, ks, vs);
    } else if (head_dim == 64u) {
        e4_paged_fa2_tc_body<64, true>(
            q_rot, k_pool, v_pool, k_scale_pool, v_scale_pool, row_tbl, start_pos, out,
            chunk_n, heads, kv_heads, scale, softcap, sliding_window, ks, vs);
    }
}

template <int D>
__device__ void e4_paged_fa2_tc_q4_body(
    const float* __restrict__ q_rot,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ row_tbl,
    uint64_t start_pos,
    float* __restrict__ out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    float scale,
    float softcap,
    uint64_t sliding_window,
    uint16_t* k_smem,
    uint16_t* v_smem
) {
    constexpr int BR = 64;
    constexpr int BC = 16;
    constexpr int SMS = D + 8;
    constexpr int VEC_PER_ROW = D / 8;
    constexpr int TOTAL_VECS = BC * VEC_PER_ROW;
    constexpr int GROUPS = D / 32;
    constexpr int ROW_BYTES = D / 2;

    uint32_t q_tile = (uint32_t)(gridDim.x - 1u - blockIdx.x);
    uint32_t h = (uint32_t)blockIdx.y;
    uint64_t q_block = (uint64_t)q_tile * (uint64_t)BR;
    if (q_block >= chunk_n || (uint64_t)h >= heads) return;

    uint32_t kh = h / (uint32_t)(heads / kv_heads);
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = lane >> 2;
    uint32_t a = (lane & 3u) << 1;

    uint64_t sq_base = q_block + (uint64_t)wid * 16u;
    uint64_t sq0 = sq_base + (uint64_t)r;
    uint64_t sq1 = sq_base + (uint64_t)(r + 8u);
    bool vq0 = (sq0 < chunk_n);
    bool vq1 = (sq1 < chunk_n);
    uint64_t q_abs0 = start_pos + sq0;
    uint64_t q_abs1 = start_pos + sq1;
    uint64_t q_start0 = (sliding_window > 0u && q_abs0 + 1u > sliding_window) ? (q_abs0 + 1u - sliding_window) : 0u;
    uint64_t q_start1 = (sliding_window > 0u && q_abs1 + 1u > sliding_window) ? (q_abs1 + 1u - sliding_window) : 0u;

    unsigned q_reg[D / 8][2];
    uint64_t qb0 = (sq0 * heads + (uint64_t)h) * (uint64_t)D;
    uint64_t qb1 = (sq1 * heads + (uint64_t)h) * (uint64_t)D;
    #pragma unroll
    for (int i = 0; i < D / 8; ++i) {
        q_reg[i][0] = vq0 ? e4_pack_f16(q_rot[qb0 + i * 8 + a], q_rot[qb0 + i * 8 + a + 1u]) : 0u;
        q_reg[i][1] = vq1 ? e4_pack_f16(q_rot[qb1 + i * 8 + a], q_rot[qb1 + i * 8 + a + 1u]) : 0u;
    }

    float4 o_acc[D / 8];
    #pragma unroll
    for (int j = 0; j < D / 8; ++j) o_acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float s0 = 0.0f;
    float s1 = 0.0f;

    uint64_t block_end_q = q_block + (uint64_t)(BR - 1);
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && block_min_abs + 1u > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / (uint64_t)BC;
    uint64_t last_blk = block_max_abs / (uint64_t)BC;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t sbase = ((uint64_t)pb * kv_heads + (uint64_t)kh) * (uint64_t)BC;
        const uint8_t* kp = k_pool + sbase * (uint64_t)ROW_BYTES;
        const uint8_t* vp = v_pool + sbase * (uint64_t)ROW_BYTES;
        const float* ksp = k_scale_pool + sbase * (uint64_t)GROUPS;
        const float* vsp = v_scale_pool + sbase * (uint64_t)GROUPS;
        #pragma unroll
        for (uint32_t vidx = tid; vidx < (uint32_t)TOTAL_VECS; vidx += 128u) {
            uint32_t row = vidx / (uint32_t)VEC_PER_ROW;
            uint32_t col8 = (vidx - row * (uint32_t)VEC_PER_ROW) * 8u;
            uint32_t g = col8 >> 5;
            float ks = ksp[row * GROUPS + g];
            float vs = vsp[row * GROUPS + g];
            uint32_t kq = *reinterpret_cast<const uint32_t*>(kp + row * ROW_BYTES + (col8 >> 1));
            uint32_t vq = *reinterpret_cast<const uint32_t*>(vp + row * ROW_BYTES + (col8 >> 1));
            *reinterpret_cast<uint4*>(k_smem + row * SMS + col8) = make_uint4(
                e4_pack_f16((float)((int)((kq >> 0) & 0xFu) - 8) * ks, (float)((int)((kq >> 4) & 0xFu) - 8) * ks),
                e4_pack_f16((float)((int)((kq >> 8) & 0xFu) - 8) * ks, (float)((int)((kq >> 12) & 0xFu) - 8) * ks),
                e4_pack_f16((float)((int)((kq >> 16) & 0xFu) - 8) * ks, (float)((int)((kq >> 20) & 0xFu) - 8) * ks),
                e4_pack_f16((float)((int)((kq >> 24) & 0xFu) - 8) * ks, (float)((int)((kq >> 28) & 0xFu) - 8) * ks));
            *reinterpret_cast<uint4*>(v_smem + row * SMS + col8) = make_uint4(
                e4_pack_f16((float)((int)((vq >> 0) & 0xFu) - 8) * vs, (float)((int)((vq >> 4) & 0xFu) - 8) * vs),
                e4_pack_f16((float)((int)((vq >> 8) & 0xFu) - 8) * vs, (float)((int)((vq >> 12) & 0xFu) - 8) * vs),
                e4_pack_f16((float)((int)((vq >> 16) & 0xFu) - 8) * vs, (float)((int)((vq >> 20) & 0xFu) - 8) * vs),
                e4_pack_f16((float)((int)((vq >> 24) & 0xFu) - 8) * vs, (float)((int)((vq >> 28) & 0xFu) - 8) * vs));
        }
        __syncthreads();

        float4 logits[2];
        float mt0 = -INFINITY;
        float mt1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int t = 0; t < D / 8; t += 2) {
                const uint16_t* kb = k_smem + (j * 8 + (lane & 7u)) * SMS + t * 8 + (lane & 8u);
                unsigned addr = (unsigned)__cvta_generic_to_shared(kb);
                unsigned b0, b1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                e4_mma_f16(z, q_reg[t][0], q_reg[t][1], q_reg[t + 1][0], q_reg[t + 1][1], b0, b1);
            }
            uint64_t sk_x = blk * (uint64_t)BC + (uint64_t)(j * 8u + a);
            uint64_t sk_y = sk_x + 1u;
            z.x = (vq0 && sk_x <= q_abs0 && sk_x >= q_start0) ? e4_softcap(z.x * scale, softcap) : -INFINITY;
            z.y = (vq0 && sk_y <= q_abs0 && sk_y >= q_start0) ? e4_softcap(z.y * scale, softcap) : -INFINITY;
            z.z = (vq1 && sk_x <= q_abs1 && sk_x >= q_start1) ? e4_softcap(z.z * scale, softcap) : -INFINITY;
            z.w = (vq1 && sk_y <= q_abs1 && sk_y >= q_start1) ? e4_softcap(z.w * scale, softcap) : -INFINITY;
            logits[j] = z;
            mt0 = fmaxf(mt0, fmaxf(z.x, z.y));
            mt1 = fmaxf(mt1, fmaxf(z.z, z.w));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float m0_new = fmaxf(m0, mt0);
        float m1_new = fmaxf(m1, mt1);
        float alpha0 = (m0 > -INFINITY) ? __expf(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -INFINITY) ? __expf(m1 - m1_new) : 0.0f;
        if (m0_new == -INFINITY) alpha0 = 0.0f;
        if (m1_new == -INFINITY) alpha1 = 0.0f;
        s0 *= alpha0;
        s1 *= alpha1;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            o_acc[j].x *= alpha0; o_acc[j].y *= alpha0;
            o_acc[j].z *= alpha1; o_acc[j].w *= alpha1;
        }
        unsigned p_frag[2][2];
        float sp0 = 0.0f, sp1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float p00 = (logits[j].x > -INFINITY) ? __expf(logits[j].x - m0_new) : 0.0f;
            float p01 = (logits[j].y > -INFINITY) ? __expf(logits[j].y - m0_new) : 0.0f;
            float p10 = (logits[j].z > -INFINITY) ? __expf(logits[j].z - m1_new) : 0.0f;
            float p11 = (logits[j].w > -INFINITY) ? __expf(logits[j].w - m1_new) : 0.0f;
            sp0 += p00 + p01;
            sp1 += p10 + p11;
            p_frag[j][0] = e4_pack_f16(p00, p01);
            p_frag[j][1] = e4_pack_f16(p10, p11);
        }
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 1);
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 2);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 1);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 2);
        s0 += sp0; s1 += sp1;
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const uint16_t* vb = v_smem + (lane & 15u) * SMS + j * 8;
            unsigned addr = (unsigned)__cvta_generic_to_shared(vb);
            unsigned b0, b1;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
            e4_mma_f16(o_acc[j], p_frag[0][0], p_frag[0][1], p_frag[1][0], p_frag[1][1], b0, b1);
        }
        __syncthreads();
    }

    float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
    if (vq0) {
        float* ob = out + qb0;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            *reinterpret_cast<float2*>(ob + j * 8 + a) = make_float2(o_acc[j].x * inv0, o_acc[j].y * inv0);
        }
    }
    if (vq1) {
        float* ob = out + qb1;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            *reinterpret_cast<float2*>(ob + j * 8 + a) = make_float2(o_acc[j].z * inv1, o_acc[j].w * inv1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
e4_kv_paged_flash_tc_q4(
    const float* q_rot,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    __shared__ __align__(16) uint16_t smem[2 * 16 * 136];
    uint16_t* ks = smem;
    uint16_t* vs = smem + 16 * 136;
    if (head_dim == 128u) {
        e4_paged_fa2_tc_q4_body<128>(
            q_rot, k_pool, v_pool, k_scale_pool, v_scale_pool, row_tbl, start_pos, out,
            chunk_n, heads, kv_heads, scale, softcap, sliding_window, ks, vs);
    } else if (head_dim == 64u) {
        e4_paged_fa2_tc_q4_body<64>(
            q_rot, k_pool, v_pool, k_scale_pool, v_scale_pool, row_tbl, start_pos, out,
            chunk_n, heads, kv_heads, scale, softcap, sliding_window, ks, vs);
    }
}
#endif

/* Paged RoPE + per-(page, kv_head, pit, group32) symmetric Q4_0 KV append. Grid=(batch_n * kv_heads), Block=128. */
extern "C" __global__ void e4_kv_paged_rope_append_q4(
    const float* k_in,
    const float* v_in,
    uint8_t* k_pool,
    uint8_t* v_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * kv_heads || head_dim > 256u || (head_dim & 31u) != 0u) return;
    uint64_t b = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    uint32_t pos = slot_pos[b];
    int32_t pb = block_table[b * max_blocks + (uint64_t)(pos / E4_PAGE_TOKENS)];
    if (pb < 0) return;
    uint64_t pit = (uint64_t)(pos % E4_PAGE_TOKENS);
    uint64_t half_d = head_dim >> 1;
    uint64_t groups = head_dim >> 5;
    uint64_t koff = (b * kv_heads + kh) * head_dim;
    uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + pit;
    uint64_t poff_bytes = soff * (head_dim >> 1);
    uint64_t s_base = soff * groups;

    __shared__ float sk[256];
    __shared__ float sv[256];
    for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
        float ang = (float)pos * inv_freq[j];
        float cs = cosf(ang) * mscale;
        float sn = sinf(ang) * mscale;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        sk[j] = k0 * cs - k1 * sn;
        sk[j + half_d] = k0 * sn + k1 * cs;
        sv[j] = v_in[koff + j];
        sv[j + half_d] = v_in[koff + j + half_d];
    }
    __syncthreads();

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    for (uint64_t g = wid; g < groups; g += 4u) {
        float kval = sk[g * 32u + lane];
        float vval = sv[g * 32u + lane];
        float km = fabsf(kval);
        float vm = fabsf(vval);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
            vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
        }
        float ks = (km > 1e-12f) ? (km / 7.0f) : 1.0f;
        float vs = (vm > 1e-12f) ? (vm / 7.0f) : 1.0f;
        if (lane == 0u) {
            k_scale_pool[s_base + g] = ks;
            v_scale_pool[s_base + g] = vs;
        }
        int qk = max(-8, min(7, __float2int_rn(kval * (1.0f / ks)))) + 8;
        int qv = max(-8, min(7, __float2int_rn(vval * (1.0f / vs)))) + 8;
        int qk_hi = __shfl_down_sync(0xFFFFFFFFu, qk, 1);
        int qv_hi = __shfl_down_sync(0xFFFFFFFFu, qv, 1);
        if ((lane & 1u) == 0u) {
            k_pool[poff_bytes + g * 16u + (lane >> 1)] = (uint8_t)((qk & 0xF) | ((qk_hi & 0xF) << 4));
            v_pool[poff_bytes + g * 16u + (lane >> 1)] = (uint8_t)((qv & 0xF) | ((qv_hi & 0xF) << 4));
        }
    }
}

/* Chunked paged RoPE + symmetric Q4_0 KV append. Grid=(chunk_n * kv_heads), Block=128. */
extern "C" __global__ void e4_kv_paged_rope_chunk_q4(
    const float* k_in,
    const float* v_in,
    uint8_t* k_pool,
    uint8_t* v_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= chunk_n * kv_heads || head_dim > 256u || (head_dim & 31u) != 0u) return;
    uint64_t t = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    uint64_t pos = start_pos + t;
    int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
    if (pb < 0) return;
    uint64_t pit = pos % E4_PAGE_TOKENS;
    uint64_t half_d = head_dim >> 1;
    uint64_t groups = head_dim >> 5;
    uint64_t koff = (t * kv_heads + kh) * head_dim;
    uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + pit;
    uint64_t poff_bytes = soff * (head_dim >> 1);
    uint64_t s_base = soff * groups;

    __shared__ float sk[256];
    __shared__ float sv[256];
    for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
        float ang = (float)pos * inv_freq[j];
        float cs = cosf(ang) * mscale;
        float sn = sinf(ang) * mscale;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        sk[j] = k0 * cs - k1 * sn;
        sk[j + half_d] = k0 * sn + k1 * cs;
        sv[j] = v_in[koff + j];
        sv[j + half_d] = v_in[koff + j + half_d];
    }
    __syncthreads();

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    for (uint64_t g = wid; g < groups; g += 4u) {
        float kval = sk[g * 32u + lane];
        float vval = sv[g * 32u + lane];
        float km = fabsf(kval);
        float vm = fabsf(vval);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
            vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
        }
        float ks = (km > 1e-12f) ? (km / 7.0f) : 1.0f;
        float vs = (vm > 1e-12f) ? (vm / 7.0f) : 1.0f;
        if (lane == 0u) {
            k_scale_pool[s_base + g] = ks;
            v_scale_pool[s_base + g] = vs;
        }
        int qk = max(-8, min(7, __float2int_rn(kval * (1.0f / ks)))) + 8;
        int qv = max(-8, min(7, __float2int_rn(vval * (1.0f / vs)))) + 8;
        int qk_hi = __shfl_down_sync(0xFFFFFFFFu, qk, 1);
        int qv_hi = __shfl_down_sync(0xFFFFFFFFu, qv, 1);
        if ((lane & 1u) == 0u) {
            k_pool[poff_bytes + g * 16u + (lane >> 1)] = (uint8_t)((qk & 0xF) | ((qk_hi & 0xF) << 4));
            v_pool[poff_bytes + g * 16u + (lane >> 1)] = (uint8_t)((qv & 0xF) | ((qv_hi & 0xF) << 4));
        }
    }
}

/* 8-warp split-KV parallel online-softmax paged GQA SDPA (Q4_0 KV). Grid=(batch_n * heads), Block=256. */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_q4(
    const float* q_rot,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads || head_dim > 256u || (head_dim & 31u) != 0u) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hd = (uint32_t)head_dim;
    uint32_t groups = hd >> 5;
    uint32_t row_bytes = hd >> 1;
    uint32_t byte_off = lane >> 1;
    uint32_t nib_sh = (lane & 1u) << 2;
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (d < hd) ? q[d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m_w = -1.0e30f;
    float l_w = 0.0f;
    uint64_t first_blk = start / E4_PAGE_TOKENS;
    uint64_t last_blk = (kv_len - 1u) / E4_PAGE_TOKENS;

    for (uint64_t blk = first_blk + (uint64_t)wid; blk <= last_blk; blk += 8u) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t sbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS;
        uint64_t t_base = blk * E4_PAGE_TOKENS;
        uint32_t pt_begin = (t_base < start) ? (uint32_t)(start - t_base) : 0u;
        uint32_t pt_end = (t_base + E4_PAGE_TOKENS > kv_len) ? (uint32_t)(kv_len - t_base) : E4_PAGE_TOKENS;
        for (uint32_t pt = pt_begin; pt < pt_end; ++pt) {
            uint64_t soff = sbase + (uint64_t)pt;
            uint64_t poff_b = soff * row_bytes;
            uint64_t s_off = soff * groups;
            float dot = 0.0f;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if ((uint32_t)c < groups) {
                        uint8_t kb = k_pool[poff_b + (uint32_t)(c * 16) + byte_off];
                        float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * k_scale_pool[s_off + (uint32_t)c];
                        dot = fmaf(q_reg[c], kv, dot);
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if ((uint32_t)c < groups) {
                        uint8_t kb = k_pool[poff_b + (uint32_t)(c * 16) + byte_off];
                        float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * k_scale_pool[s_off + (uint32_t)c];
                        dot = fmaf(q_reg[c], kv, dot);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float score = e4_softcap(dot * scale, softcap);
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            if (hd <= 128u) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if ((uint32_t)c < groups) {
                        uint8_t vb = v_pool[poff_b + (uint32_t)(c * 16) + byte_off];
                        float vv = (float)((int)((vb >> nib_sh) & 0xFu) - 8) * v_scale_pool[s_off + (uint32_t)c];
                        acc[c] = fmaf(p, vv, acc[c] * alpha);
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if ((uint32_t)c < groups) {
                        uint8_t vb = v_pool[poff_b + (uint32_t)(c * 16) + byte_off];
                        float vv = (float)((int)((vb >> nib_sh) & 0xFu) - 8) * v_scale_pool[s_off + (uint32_t)c];
                        acc[c] = fmaf(p, vv, acc[c] * alpha);
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        if (d < hd) sm_o[wid * 256u + d] = acc[c];
    }
    __syncthreads();

    uint32_t d_out = threadIdx.x;
    if (d_out < hd) {
        float m_tot = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
        }
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float wt = __expf(sm_m[w] - m_tot);
                l_tot += sm_l[w] * wt;
                o_tot += sm_o[w * 256u + d_out] * wt;
            }
        }
        o[d_out] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    }
}

/* Chunked causal paged GQA SDPA (Q4_0 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_q4(
    const float* q_rot,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads || head_dim > 256u || (head_dim & 31u) != 0u) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    uint64_t groups = head_dim >> 5;
    uint64_t row_bytes = head_dim >> 1;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    uint64_t g0 = d0 >> 5;
    uint64_t b0 = d0 >> 1;
    uint32_t sh0 = (uint32_t)((d0 & 1u) << 2);

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS);
        uint64_t poff_b = soff * row_bytes;
        uint64_t s_off = soff * groups;
        float dot = 0.0f;
        if (d0 < head_dim) {
            uint8_t kb = k_pool[poff_b + b0];
            float kv = (float)((int)((kb >> sh0) & 0xFu) - 8) * k_scale_pool[s_off + g0];
            dot = q0 * kv;
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) {
            uint8_t vb = v_pool[poff_b + b0];
            float vv = (float)((int)((vb >> sh0) & 0xFu) - 8) * v_scale_pool[s_off + g0];
            acc = acc * alpha + p * vv;
        }
    }
    if (d0 < head_dim) o[d0] = (l > 0.0f) ? (acc / l) : 0.0f;
}
