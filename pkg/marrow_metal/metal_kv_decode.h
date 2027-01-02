/* GPU-resident single-CB KV-cache decode with FlashDecoding, fused QKV/SwiGLU, and INT8/INT4 on Metal. */
#ifndef MARROW_METAL_KV_DECODE_H
#define MARROW_METAL_KV_DECODE_H

static NSString *const kMarrowMetalKvMslSource = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct KvEmbParams { uint64_t n_ids; uint64_t dim; };
kernel void mt_kv_emb_f32(
    device const float* weight [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant KvEmbParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint tid = ids[r];
    out[gid] = weight[(uint64_t)tid * p.dim + c];
}

kernel void mt_kv_emb_f16(
    device const half* weight [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant KvEmbParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint tid = ids[r];
    out[gid] = (float)weight[(uint64_t)tid * p.dim + c];
}

struct KvEmbQ8Params { uint64_t n_ids; uint64_t dim; };
kernel void mt_kv_emb_q8(
    device const char* q [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvEmbQ8Params& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint tid = ids[r];
    out[gid] = (float)q[(uint64_t)tid * p.dim + c] * scales[tid];
}

struct KvEmbQ4Params { uint64_t n_ids; uint64_t dim; uint64_t group_size; };
kernel void mt_kv_emb_q4(
    device const uchar* packed [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const half* zeros [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant KvEmbQ4Params& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint tid = ids[r];
    uint64_t groups = p.dim / p.group_size;
    uint64_t g = c / p.group_size;
    uchar bv = packed[(uint64_t)tid * (p.dim >> 1) + (c >> 1)];
    float qv = (float)(((c & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4));
    uint64_t si = (uint64_t)tid * groups + g;
    out[gid] = qv * (float)scales[si] + (float)zeros[si];
}

struct KvQkNormParams { uint64_t seq_q; uint64_t heads; uint64_t kv_heads; uint64_t head_dim; float eps; uint32_t _pad; };
kernel void mt_kv_qk_norm(
    device float* q_buf [[buffer(0)]],
    device float* k_buf [[buffer(1)]],
    device const float* q_w [[buffer(2)]],
    device const float* k_w [[buffer(3)]],
    constant KvQkNormParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint64_t q_total = p.seq_q * p.heads;
    uint64_t total = q_total + p.seq_q * p.kv_heads;
    if ((uint64_t)bid >= total) return;
    bool is_q = ((uint64_t)bid < q_total);
    uint64_t row = is_q ? (uint64_t)bid : ((uint64_t)bid - q_total);
    device float* vec = (is_q ? q_buf : k_buf) + row * p.head_dim;
    device const float* w = is_q ? q_w : k_w;
    float s = 0.0f;
    for (uint64_t c = lane; c < p.head_dim; c += 32u) { float v = vec[c]; s += v * v; }
    float inv = rsqrt(simd_sum(s) / (float)p.head_dim + p.eps);
    for (uint64_t c = lane; c < p.head_dim; c += 32u) { vec[c] = vec[c] * inv * w[c]; }
}

struct KvRmsParams { uint64_t rows; uint64_t cols; uint64_t x_offset; float eps; };
kernel void mt_kv_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvRmsParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t r = (uint64_t)bid;
    if (r >= p.rows || p.cols == 0) return;
    uint64_t x_base = p.x_offset + r * p.cols;
    uint64_t y_base = r * p.cols;
    // Fast single-simdgroup float4 path (32 threads): zero smem, zero barriers.
    if (p.rows == 1u && (p.cols & 3u) == 0u) {
        uint64_t c4 = p.cols >> 2;
        device const float4* x4 = (device const float4*)(x + x_base);
        device const float4* w4 = (device const float4*)w;
        device float4* y4 = (device float4*)(y + y_base);
        float s = 0.0f;
        for (uint64_t c = lane; c < c4; c += 32u) {
            float4 v = x4[c];
            s += dot(v, v);
        }
        float inv = rsqrt(simd_sum(s) / (float)p.cols + p.eps);
        for (uint64_t c = lane; c < c4; c += 32u) {
            y4[c] = x4[c] * inv * w4[c];
        }
        return;
    }
    threadgroup float smem[8];
    float s = 0.0f;
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float v = x[x_base + c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(total / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        y[y_base + c] = x[x_base + c] * inv * w[c];
    }
}

kernel void mt_kv_rmsnorm_f32_and_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    device half* y_f16 [[buffer(3)]],
    constant KvRmsParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t r = (uint64_t)bid;
    if (r >= p.rows || p.cols == 0) return;
    uint64_t c4 = p.cols >> 2;
    device const float4* x4 = (device const float4*)(x + p.x_offset + r * p.cols);
    device const float4* w4 = (device const float4*)w;
    device float4* yf4 = (device float4*)(y_f32 + r * p.cols);
    device half4* yh4 = (device half4*)(y_f16 + r * p.cols);
    threadgroup float smem[8];
    float s = 0.0f;
    for (uint64_t c = tid; c < c4; c += 256u) {
        float4 v = x4[c];
        s += dot(v, v);
    }
    s = simd_sum(s);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(total / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint64_t c = tid; c < c4; c += 256u) {
        float4 o = x4[c] * inv * w4[c];
        yf4[c] = o;
        yh4[c] = half4(o);
    }
}

kernel void mt_kv_rmsnorm_unit_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvRmsParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t r = (uint64_t)bid;
    if (r >= p.rows || p.cols == 0) return;
    uint64_t x_base = p.x_offset + r * p.cols;
    uint64_t y_base = r * p.cols;
    threadgroup float smem[8];
    float s = 0.0f;
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float v = x[x_base + c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(total / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        y[y_base + c] = x[x_base + c] * inv * (w[c] + 1.0f);
    }
}

struct KvRmsAddParams { uint64_t rows; uint64_t cols; float eps; int32_t unit_offset; };
kernel void mt_kv_rmsnorm_add_f32(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant KvRmsAddParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t r = (uint64_t)bid;
    if (r >= p.rows || p.cols == 0) return;
    uint64_t base = r * p.cols;
    threadgroup float smem[8];
    float s = 0.0f;
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float v = src[base + c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(total / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float g = p.unit_offset ? (w[c] + 1.0f) : w[c];
        dst[base + c] += src[base + c] * inv * g;
    }
}

struct KvScaleParams { uint64_t n; float scale; uint32_t _pad; };
kernel void mt_kv_scale_f32(
    device float* x [[buffer(0)]],
    constant KvScaleParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((uint64_t)gid < p.n) x[gid] *= p.scale;
}

kernel void mt_kv_swiglu_f32(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((uint64_t)gid < n) {
        float g = gate[gid];
        gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

kernel void mt_kv_swiglu_f32_and_f16(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* gate_f16 [[buffer(2)]],
    constant uint64_t& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t i4 = (uint64_t)gid << 2;
    if (i4 + 4u <= n) {
        float4 g = *((device const float4*)(gate + i4));
        float4 u = *((device const float4*)(up + i4));
        float4 o = (g / (1.0f + fast::exp(-g))) * u;
        *((device float4*)(gate + i4)) = o;
        *((device half4*)(gate_f16 + i4)) = half4(o);
    } else if (i4 < n) {
        for (uint64_t i = i4; i < n; ++i) {
            float g = gate[i];
            float o = (g / (1.0f + fast::exp(-g))) * up[i];
            gate[i] = o;
            gate_f16[i] = (half)o;
        }
    }
}

kernel void mt_kv_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t i4 = (uint64_t)gid << 2;
    if (i4 + 4u <= n) {
        *((device half4*)(dst + i4)) = half4(*((device const float4*)(src + i4)));
    } else if (i4 < n) {
        for (uint64_t i = i4; i < n; ++i) dst[i] = (half)src[i];
    }
}

struct KvBiasParams { uint64_t rows; uint64_t cols; };
kernel void mt_kv_add_row_bias_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant KvBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.rows * p.cols;
    if ((uint64_t)gid < total) {
        x[gid] += bias[(uint64_t)gid % p.cols];
    }
}

struct KvRopeFreqParams {
    uint64_t seq_q;
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t pos_offset;
    uint64_t max_seq;
    float mscale;
};

kernel void mt_kv_rope_append_freq_f32(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device float* k_cache [[buffer(4)]],
    device float* v_cache [[buffer(5)]],
    device const float* inv_freq [[buffer(6)]],
    constant KvRopeFreqParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim / 2u;
    uint64_t idx = (uint64_t)gid;
    uint64_t total_q = p.seq_q * p.heads * half_d;
    if (idx < total_q) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t h = tmp % p.heads;
        uint64_t s = tmp / p.heads;
        uint64_t pos = p.pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = fast::cos(angle) * p.mscale;
        float sn = fast::sin(angle) * p.mscale;
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half_d];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = p.seq_q * p.kv_heads * half_d;
    if (idx < total_kv) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t kh = tmp % p.kv_heads;
        uint64_t s = tmp / p.kv_heads;
        uint64_t pos = p.pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = fast::cos(angle) * p.mscale;
        float sn = fast::sin(angle) * p.mscale;
        uint64_t in_base = (s * p.kv_heads + kh) * p.head_dim;
        uint64_t cache_base = (kh * p.max_seq + pos) * p.head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half_d];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half_d] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half_d] = v_in[in_base + d + half_d];
    }
}

kernel void mt_kv_rope_append_freq_f16(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    device const float* inv_freq [[buffer(6)]],
    constant KvRopeFreqParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim / 2u;
    uint64_t idx = (uint64_t)gid;
    uint64_t total_q = p.seq_q * p.heads * half_d;
    if (idx < total_q) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t h = tmp % p.heads;
        uint64_t s = tmp / p.heads;
        uint64_t pos = p.pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = fast::cos(angle) * p.mscale;
        float sn = fast::sin(angle) * p.mscale;
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half_d];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = p.seq_q * p.kv_heads * half_d;
    if (idx < total_kv) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t kh = tmp % p.kv_heads;
        uint64_t s = tmp / p.kv_heads;
        uint64_t pos = p.pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = fast::cos(angle) * p.mscale;
        float sn = fast::sin(angle) * p.mscale;
        uint64_t in_base = (s * p.kv_heads + kh) * p.head_dim;
        uint64_t cache_base = (kh * p.max_seq + pos) * p.head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half_d];
        k_cache[cache_base + d] = (half)(k0 * cs - k1 * sn);
        k_cache[cache_base + d + half_d] = (half)(k0 * sn + k1 * cs);
        v_cache[cache_base + d] = (half)v_in[in_base + d];
        v_cache[cache_base + d + half_d] = (half)v_in[in_base + d + half_d];
    }
}

kernel void mt_kv_rope_append_tab_f32(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device float* k_cache [[buffer(4)]],
    device float* v_cache [[buffer(5)]],
    device const float* cos_tab [[buffer(6)]],
    device const float* sin_tab [[buffer(7)]],
    constant KvRopeFreqParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim / 2u;
    uint64_t idx = (uint64_t)gid;
    uint64_t total_q = p.seq_q * p.heads * half_d;
    if (idx < total_q) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t h = tmp % p.heads;
        uint64_t s = tmp / p.heads;
        uint64_t pos = p.pos_offset + s;
        uint64_t ti = pos * half_d + d;
        float cs = cos_tab[ti];
        float sn = sin_tab[ti];
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half_d];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = p.seq_q * p.kv_heads * half_d;
    if (idx < total_kv) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t kh = tmp % p.kv_heads;
        uint64_t s = tmp / p.kv_heads;
        uint64_t pos = p.pos_offset + s;
        uint64_t ti = pos * half_d + d;
        float cs = cos_tab[ti];
        float sn = sin_tab[ti];
        uint64_t in_base = (s * p.kv_heads + kh) * p.head_dim;
        uint64_t cache_base = (kh * p.max_seq + pos) * p.head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half_d];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half_d] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half_d] = v_in[in_base + d + half_d];
    }
}

kernel void mt_kv_rope_append_tab_f16(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    device const float* cos_tab [[buffer(6)]],
    device const float* sin_tab [[buffer(7)]],
    constant KvRopeFreqParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim / 2u;
    uint64_t idx = (uint64_t)gid;
    uint64_t total_q = p.seq_q * p.heads * half_d;
    if (idx < total_q) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t h = tmp % p.heads;
        uint64_t s = tmp / p.heads;
        uint64_t pos = p.pos_offset + s;
        uint64_t ti = pos * half_d + d;
        float cs = cos_tab[ti];
        float sn = sin_tab[ti];
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half_d];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = p.seq_q * p.kv_heads * half_d;
    if (idx < total_kv) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t kh = tmp % p.kv_heads;
        uint64_t s = tmp / p.kv_heads;
        uint64_t pos = p.pos_offset + s;
        uint64_t ti = pos * half_d + d;
        float cs = cos_tab[ti];
        float sn = sin_tab[ti];
        uint64_t in_base = (s * p.kv_heads + kh) * p.head_dim;
        uint64_t cache_base = (kh * p.max_seq + pos) * p.head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half_d];
        k_cache[cache_base + d] = (half)(k0 * cs - k1 * sn);
        k_cache[cache_base + d + half_d] = (half)(k0 * sn + k1 * cs);
        v_cache[cache_base + d] = (half)v_in[in_base + d];
        v_cache[cache_base + d + half_d] = (half)v_in[in_base + d + half_d];
    }
}

kernel void mt_kv_rope_append_freq_i8(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device char* k_cache [[buffer(4)]],
    device char* v_cache [[buffer(5)]],
    device float* k_scale [[buffer(6)]],
    device float* v_scale [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    constant KvRopeFreqParams& p [[buffer(9)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t s = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    if (s >= p.seq_q || p.head_dim > 256u) return;
    uint64_t pos = p.pos_offset + s;
    uint64_t half_d = p.head_dim / 2u;
    uint64_t group = p.heads / p.kv_heads;
    for (uint64_t g = 0u; g < group; ++g) {
        uint64_t h = kh * group + g;
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        for (uint64_t d = tid; d < half_d; d += 128u) {
            float angle = (float)pos * inv_freq[d];
            float cs = fast::cos(angle) * p.mscale;
            float sn = fast::sin(angle) * p.mscale;
            float x0 = q_in[in_base + d];
            float x1 = q_in[in_base + d + half_d];
            q_out[out_base + d] = x0 * cs - x1 * sn;
            q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
        }
    }
    threadgroup float k_rot[256];
    threadgroup float v_tmp[256];
    threadgroup float sm_k[4];
    threadgroup float sm_v[4];
    uint64_t kv_in_base = (s * p.kv_heads + kh) * p.head_dim;
    for (uint64_t d = tid; d < half_d; d += 128u) {
        float angle = (float)pos * inv_freq[d];
        float cs = fast::cos(angle) * p.mscale;
        float sn = fast::sin(angle) * p.mscale;
        float k0 = k_in[kv_in_base + d];
        float k1 = k_in[kv_in_base + d + half_d];
        k_rot[d] = k0 * cs - k1 * sn;
        k_rot[d + half_d] = k0 * sn + k1 * cs;
        v_tmp[d] = v_in[kv_in_base + d];
        v_tmp[d + half_d] = v_in[kv_in_base + d + half_d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mk = 0.0f;
    float mv = 0.0f;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        mk = max(mk, fabs(k_rot[d]));
        mv = max(mv, fabs(v_tmp[d]));
    }
    mk = simd_max(mk);
    mv = simd_max(mv);
    if (lane == 0u) { sm_k[sg] = mk; sm_v[sg] = mv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vk = (lane < 4u) ? sm_k[lane] : 0.0f;
        float vv = (lane < 4u) ? sm_v[lane] : 0.0f;
        vk = simd_max(vk);
        vv = simd_max(vv);
        if (lane == 0u) { sm_k[0] = vk; sm_v[0] = vv; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sk = (sm_k[0] > 0.0f) ? (sm_k[0] / 127.0f) : 1.0f;
    float sv = (sm_v[0] > 0.0f) ? (sm_v[0] / 127.0f) : 1.0f;
    float inv_sk = (sm_k[0] > 0.0f) ? (127.0f / sm_k[0]) : 0.0f;
    float inv_sv = (sm_v[0] > 0.0f) ? (127.0f / sm_v[0]) : 0.0f;
    uint64_t sc_idx = kh * p.max_seq + pos;
    if (tid == 0u) {
        k_scale[sc_idx] = sk;
        v_scale[sc_idx] = sv;
    }
    uint64_t cache_base = sc_idx * p.head_dim;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        int qk = clamp((int)rint(k_rot[d] * inv_sk), -127, 127);
        int qv = clamp((int)rint(v_tmp[d] * inv_sv), -127, 127);
        k_cache[cache_base + d] = (char)qk;
        v_cache[cache_base + d] = (char)qv;
    }
}

kernel void mt_kv_rope_append_tab_i8(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device char* k_cache [[buffer(4)]],
    device char* v_cache [[buffer(5)]],
    device float* k_scale [[buffer(6)]],
    device float* v_scale [[buffer(7)]],
    device const float* cos_tab [[buffer(8)]],
    device const float* sin_tab [[buffer(9)]],
    constant KvRopeFreqParams& p [[buffer(10)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t s = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    if (s >= p.seq_q || p.head_dim > 256u) return;
    uint64_t pos = p.pos_offset + s;
    uint64_t half_d = p.head_dim / 2u;
    uint64_t group = p.heads / p.kv_heads;
    uint64_t tab_base = pos * half_d;
    for (uint64_t g = 0u; g < group; ++g) {
        uint64_t h = kh * group + g;
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        for (uint64_t d = tid; d < half_d; d += 128u) {
            float cs = cos_tab[tab_base + d];
            float sn = sin_tab[tab_base + d];
            float x0 = q_in[in_base + d];
            float x1 = q_in[in_base + d + half_d];
            q_out[out_base + d] = x0 * cs - x1 * sn;
            q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
        }
    }
    threadgroup float k_rot[256];
    threadgroup float v_tmp[256];
    threadgroup float sm_k[4];
    threadgroup float sm_v[4];
    uint64_t kv_in_base = (s * p.kv_heads + kh) * p.head_dim;
    for (uint64_t d = tid; d < half_d; d += 128u) {
        float cs = cos_tab[tab_base + d];
        float sn = sin_tab[tab_base + d];
        float k0 = k_in[kv_in_base + d];
        float k1 = k_in[kv_in_base + d + half_d];
        k_rot[d] = k0 * cs - k1 * sn;
        k_rot[d + half_d] = k0 * sn + k1 * cs;
        v_tmp[d] = v_in[kv_in_base + d];
        v_tmp[d + half_d] = v_in[kv_in_base + d + half_d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mk = 0.0f;
    float mv = 0.0f;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        mk = max(mk, fabs(k_rot[d]));
        mv = max(mv, fabs(v_tmp[d]));
    }
    mk = simd_max(mk);
    mv = simd_max(mv);
    if (lane == 0u) { sm_k[sg] = mk; sm_v[sg] = mv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vk = (lane < 4u) ? sm_k[lane] : 0.0f;
        float vv = (lane < 4u) ? sm_v[lane] : 0.0f;
        vk = simd_max(vk);
        vv = simd_max(vv);
        if (lane == 0u) { sm_k[0] = vk; sm_v[0] = vv; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sk = (sm_k[0] > 0.0f) ? (sm_k[0] / 127.0f) : 1.0f;
    float sv = (sm_v[0] > 0.0f) ? (sm_v[0] / 127.0f) : 1.0f;
    float inv_sk = (sm_k[0] > 0.0f) ? (127.0f / sm_k[0]) : 0.0f;
    float inv_sv = (sm_v[0] > 0.0f) ? (127.0f / sm_v[0]) : 0.0f;
    uint64_t sc_idx = kh * p.max_seq + pos;
    if (tid == 0u) {
        k_scale[sc_idx] = sk;
        v_scale[sc_idx] = sv;
    }
    uint64_t cache_base = sc_idx * p.head_dim;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        int qk = clamp((int)rint(k_rot[d] * inv_sk), -127, 127);
        int qv = clamp((int)rint(v_tmp[d] * inv_sv), -127, 127);
        k_cache[cache_base + d] = (char)qk;
        v_cache[cache_base + d] = (char)qv;
    }
}

struct KvRopeQ4Params {
    uint64_t seq_q;
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t pos_offset;
    uint64_t max_seq;
    uint64_t sink_len;
    float mscale;
};

static inline void mt_kv_q4_pack_group(
    threadgroup const float* src,
    device uchar* dst_q,
    device half2* dst_sz,
    uint lane
) {
    float val = src[lane];
    float mn = simd_min(val);
    float mx = simd_max(val);
    float rng = mx - mn;
    float sc = (rng > 1.0e-12f) ? (rng / 15.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (15.0f / rng) : 0.0f;
    uint qv = (uint)clamp((int)rint((val - mn) * inv), 0, 15);
    uint partner = simd_shuffle_down(qv, 16u);
    if (lane < 16u) {
        dst_q[lane] = (uchar)(qv | (partner << 4));
    }
    if (lane == 0u) {
        *dst_sz = half2((half)sc, (half)mn);
    }
}

kernel void mt_kv_rope_append_freq_q4(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device uchar* k_cache [[buffer(4)]],
    device uchar* v_cache [[buffer(5)]],
    device half2* k_scale [[buffer(6)]],
    device half2* v_scale [[buffer(7)]],
    device half* k_sink [[buffer(8)]],
    device half* v_sink [[buffer(9)]],
    device const float* inv_freq [[buffer(10)]],
    constant KvRopeQ4Params& p [[buffer(11)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t s = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    if (s >= p.seq_q || p.head_dim > 256u || (p.head_dim & 31u) != 0u) return;
    uint64_t pos = p.pos_offset + s;
    uint64_t half_d = p.head_dim / 2u;
    uint64_t group = p.heads / p.kv_heads;
    for (uint64_t g = 0u; g < group; ++g) {
        uint64_t h = kh * group + g;
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        for (uint64_t d = tid; d < half_d; d += 128u) {
            float angle = (float)pos * inv_freq[d];
            float cs = fast::cos(angle) * p.mscale;
            float sn = fast::sin(angle) * p.mscale;
            float x0 = q_in[in_base + d];
            float x1 = q_in[in_base + d + half_d];
            q_out[out_base + d] = x0 * cs - x1 * sn;
            q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
        }
    }
    threadgroup float k_rot[256];
    threadgroup float v_tmp[256];
    uint64_t kv_in_base = (s * p.kv_heads + kh) * p.head_dim;
    for (uint64_t d = tid; d < half_d; d += 128u) {
        float angle = (float)pos * inv_freq[d];
        float cs = fast::cos(angle) * p.mscale;
        float sn = fast::sin(angle) * p.mscale;
        float k0 = k_in[kv_in_base + d];
        float k1 = k_in[kv_in_base + d + half_d];
        k_rot[d] = k0 * cs - k1 * sn;
        k_rot[d + half_d] = k0 * sn + k1 * cs;
        v_tmp[d] = v_in[kv_in_base + d];
        v_tmp[d + half_d] = v_in[kv_in_base + d + half_d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pos < p.sink_len) {
        uint64_t sb = (kh * p.sink_len + pos) * p.head_dim;
        for (uint64_t d = tid; d < p.head_dim; d += 128u) {
            k_sink[sb + d] = (half)k_rot[d];
            v_sink[sb + d] = (half)v_tmp[d];
        }
        return;
    }
    uint64_t qpos = pos - p.sink_len;
    uint64_t qmax = p.max_seq - p.sink_len;
    uint64_t n_grp = p.head_dim >> 5;
    uint64_t q_row_off = (kh * qmax + qpos) * (p.head_dim >> 1);
    uint64_t s_row_off = (kh * qmax + qpos) * n_grp;
    for (uint64_t gi = sg; gi < n_grp; gi += 4u) {
        mt_kv_q4_pack_group(k_rot + (gi << 5), k_cache + q_row_off + (gi << 4), k_scale + s_row_off + gi, lane);
        mt_kv_q4_pack_group(v_tmp + (gi << 5), v_cache + q_row_off + (gi << 4), v_scale + s_row_off + gi, lane);
    }
}

kernel void mt_kv_rope_append_tab_q4(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device uchar* k_cache [[buffer(4)]],
    device uchar* v_cache [[buffer(5)]],
    device half2* k_scale [[buffer(6)]],
    device half2* v_scale [[buffer(7)]],
    device half* k_sink [[buffer(8)]],
    device half* v_sink [[buffer(9)]],
    device const float* cos_tab [[buffer(10)]],
    device const float* sin_tab [[buffer(11)]],
    constant KvRopeQ4Params& p [[buffer(12)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t s = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    if (s >= p.seq_q || p.head_dim > 256u || (p.head_dim & 31u) != 0u) return;
    uint64_t pos = p.pos_offset + s;
    uint64_t half_d = p.head_dim / 2u;
    uint64_t group = p.heads / p.kv_heads;
    uint64_t tab_base = pos * half_d;
    for (uint64_t g = 0u; g < group; ++g) {
        uint64_t h = kh * group + g;
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        for (uint64_t d = tid; d < half_d; d += 128u) {
            float cs = cos_tab[tab_base + d];
            float sn = sin_tab[tab_base + d];
            float x0 = q_in[in_base + d];
            float x1 = q_in[in_base + d + half_d];
            q_out[out_base + d] = x0 * cs - x1 * sn;
            q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
        }
    }
    threadgroup float k_rot[256];
    threadgroup float v_tmp[256];
    uint64_t kv_in_base = (s * p.kv_heads + kh) * p.head_dim;
    for (uint64_t d = tid; d < half_d; d += 128u) {
        float cs = cos_tab[tab_base + d];
        float sn = sin_tab[tab_base + d];
        float k0 = k_in[kv_in_base + d];
        float k1 = k_in[kv_in_base + d + half_d];
        k_rot[d] = k0 * cs - k1 * sn;
        k_rot[d + half_d] = k0 * sn + k1 * cs;
        v_tmp[d] = v_in[kv_in_base + d];
        v_tmp[d + half_d] = v_in[kv_in_base + d + half_d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pos < p.sink_len) {
        uint64_t sb = (kh * p.sink_len + pos) * p.head_dim;
        for (uint64_t d = tid; d < p.head_dim; d += 128u) {
            k_sink[sb + d] = (half)k_rot[d];
            v_sink[sb + d] = (half)v_tmp[d];
        }
        return;
    }
    uint64_t qpos = pos - p.sink_len;
    uint64_t qmax = p.max_seq - p.sink_len;
    uint64_t n_grp = p.head_dim >> 5;
    uint64_t q_row_off = (kh * qmax + qpos) * (p.head_dim >> 1);
    uint64_t s_row_off = (kh * qmax + qpos) * n_grp;
    for (uint64_t gi = sg; gi < n_grp; gi += 4u) {
        mt_kv_q4_pack_group(k_rot + (gi << 5), k_cache + q_row_off + (gi << 4), k_scale + s_row_off + gi, lane);
        mt_kv_q4_pack_group(v_tmp + (gi << 5), v_cache + q_row_off + (gi << 4), v_scale + s_row_off + gi, lane);
    }
}

struct KvSdpaQ4Params {
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t seq_q;
    uint64_t head_dim;
    uint64_t pos_offset;
    uint64_t max_seq;
    uint64_t sink_len;
    float scale;
};

kernel void mt_kv_gqa_sdpa_q4(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half2* k_scale [[buffer(3)]],
    device const half2* v_scale [[buffer(4)]],
    device const half* k_sink [[buffer(5)]],
    device const half* v_sink [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant KvSdpaQ4Params& p [[buffer(8)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t gid = (uint64_t)bid;
    uint64_t total = p.heads * p.seq_q;
    if (gid >= total || p.kv_heads == 0 || p.head_dim == 0 || p.head_dim > 256u) return;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale2 = p.scale * LOG2E;
    threadgroup float sm_max[4];
    threadgroup float sm_den[4];
    threadgroup float sm_o[4][256];
    uint64_t sq = gid % p.seq_q;
    uint64_t h = gid / p.seq_q;
    uint64_t kv_h = h / (p.heads / p.kv_heads);
    uint64_t q_base = (h * p.seq_q + sq) * p.head_dim;
    uint64_t out_base = (sq * p.heads + h) * p.head_dim;
    uint64_t valid_len = p.pos_offset + sq + 1u;
    uint64_t n_grp = p.head_dim >> 5;
    uint64_t qmax = p.max_seq - p.sink_len;
    uint64_t half_hd = p.head_dim >> 1;
    uint64_t k_q_base = kv_h * qmax * half_hd;
    uint64_t k_s_base = kv_h * qmax * n_grp;
    uint64_t sink_base = kv_h * p.sink_len * p.head_dim;

    float q_reg[8];
    float o_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint64_t d = (uint64_t)i * 32u + lane;
        q_reg[i] = (d < p.head_dim) ? q[q_base + d] : 0.0f;
        o_reg[i] = 0.0f;
    }
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
        float dot_v = 0.0f;
        if (sk < p.sink_len) {
            uint64_t sr = sink_base + sk * p.head_dim;
            for (uint64_t g = 0u; g < n_grp; ++g) {
                dot_v += q_reg[g] * (float)k_sink[sr + (g << 5) + lane];
            }
        } else {
            uint64_t qpos = sk - p.sink_len;
            uint64_t qrow = k_q_base + qpos * half_hd;
            uint64_t srow = k_s_base + qpos * n_grp;
            for (uint64_t g = 0u; g < n_grp; ++g) {
                half2 sz = k_scale[srow + g];
                uchar packed = k_cache[qrow + (g << 4) + (lane & 15u)];
                uint q4 = (lane < 16u) ? (packed & 0xFu) : (packed >> 4);
                float kv = (float)q4 * (float)sz.x + (float)sz.y;
                dot_v += q_reg[g] * kv;
            }
        }
        float score = simd_sum(dot_v) * scale2;
        float corr = 1.0f;
        float prob = 0.0f;
        if (score > row_max) {
            corr = (row_max > -3.0e38f) ? fast::exp2(row_max - score) : 0.0f;
            row_max = score;
            denom = denom * corr + 1.0f;
            prob = 1.0f;
        } else {
            prob = fast::exp2(score - row_max);
            denom += prob;
        }
        if (sk < p.sink_len) {
            uint64_t sr = sink_base + sk * p.head_dim;
            for (uint64_t g = 0u; g < n_grp; ++g) {
                o_reg[g] = o_reg[g] * corr + prob * (float)v_sink[sr + (g << 5) + lane];
            }
        } else {
            uint64_t qpos = sk - p.sink_len;
            uint64_t qrow = k_q_base + qpos * half_hd;
            uint64_t srow = k_s_base + qpos * n_grp;
            for (uint64_t g = 0u; g < n_grp; ++g) {
                half2 sz = v_scale[srow + g];
                uchar packed = v_cache[qrow + (g << 4) + (lane & 15u)];
                uint q4 = (lane < 16u) ? (packed & 0xFu) : (packed >> 4);
                float vv = (float)q4 * (float)sz.x + (float)sz.y;
                o_reg[g] = o_reg[g] * corr + prob * vv;
            }
        }
    }
    if (lane == 0u) {
        sm_max[sg] = row_max;
        sm_den[sg] = denom;
    }
    for (uint64_t g = 0u; g < n_grp; ++g) {
        sm_o[sg][(g << 5) + lane] = o_reg[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
    float w_sg[4];
    float gd = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        w_sg[i] = (sm_den[i] > 0.0f) ? fast::exp2(sm_max[i] - gm) : 0.0f;
        gd += sm_den[i] * w_sg[i];
    }
    float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        float acc = sm_o[0][d] * w_sg[0] + sm_o[1][d] * w_sg[1] + sm_o[2][d] * w_sg[2] + sm_o[3][d] * w_sg[3];
        out[out_base + d] = acc * inv_d;
    }
}

struct KvRopeParams {
    uint64_t seq_q;
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t pos_offset;
    uint64_t max_seq;
    float theta;
};

kernel void mt_kv_rope_append_f32(
    device const float* q_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device float* k_cache [[buffer(4)]],
    device float* v_cache [[buffer(5)]],
    constant KvRopeParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim / 2u;
    uint64_t idx = (uint64_t)gid;
    uint64_t total_q = p.seq_q * p.heads * half_d;
    if (idx < total_q) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t h = tmp % p.heads;
        uint64_t s = tmp / p.heads;
        uint64_t pos = p.pos_offset + s;
        float freq = pow(p.theta, -2.0f * (float)d / (float)p.head_dim);
        float angle = (float)pos * freq;
        float cs = cos(angle);
        float sn = sin(angle);
        uint64_t in_base = (s * p.heads + h) * p.head_dim;
        uint64_t out_base = (h * p.seq_q + s) * p.head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half_d];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half_d] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = p.seq_q * p.kv_heads * half_d;
    if (idx < total_kv) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t kh = tmp % p.kv_heads;
        uint64_t s = tmp / p.kv_heads;
        uint64_t pos = p.pos_offset + s;
        float freq = pow(p.theta, -2.0f * (float)d / (float)p.head_dim);
        float angle = (float)pos * freq;
        float cs = cos(angle);
        float sn = sin(angle);
        uint64_t in_base = (s * p.kv_heads + kh) * p.head_dim;
        uint64_t cache_base = (kh * p.max_seq + pos) * p.head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half_d];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half_d] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half_d] = v_in[in_base + d + half_d];
    }
}


struct KvSdpaParams {
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t seq_q;
    uint64_t head_dim;
    uint64_t pos_offset;
    uint64_t max_seq;
    float scale;
};

kernel void mt_kv_gqa_sdpa_f16(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSdpaParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t gid = (uint64_t)bid;
    uint64_t total = p.heads * p.seq_q;
    if (gid >= total || p.kv_heads == 0 || p.head_dim == 0) return;
    threadgroup float sm_max[4];
    threadgroup float sm_den[4];
    threadgroup float sm_o[4][256];
    uint64_t sq = gid % p.seq_q;
    uint64_t h = gid / p.seq_q;
    uint64_t kv_h = h / (p.heads / p.kv_heads);
    uint64_t q_base = (h * p.seq_q + sq) * p.head_dim;
    uint64_t out_base = (sq * p.heads + h) * p.head_dim;
    uint64_t kv_base = kv_h * p.max_seq * p.head_dim;
    uint64_t valid_len = p.pos_offset + sq + 1u;

    if (p.head_dim == 32u || p.head_dim == 64u || p.head_dim == 128u) {
        constexpr float LOG2E = 1.4426950408889634f;
        float scale2 = p.scale * LOG2E;
        uint64_t d4 = p.head_dim >> 2;
        bool active_lane = (lane < d4);
        uint64_t d_off = active_lane ? (lane << 2) : 0u;
        float4 qv = active_lane ? *((device const float4*)(q + q_base + d_off)) : float4(0.0f);
        float4 ov = float4(0.0f);
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * p.head_dim;
            float dot_v = active_lane ? dot(qv, float4(*((device const half4*)(k_cache + k_row + d_off)))) : 0.0f;
            float score = simd_sum(dot_v) * scale2;
            float4 vv = active_lane ? float4(*((device const half4*)(v_cache + k_row + d_off))) : float4(0.0f);
            if (score > row_max) {
                float corr = fast::exp2(row_max - score);
                row_max = score;
                denom = denom * corr + 1.0f;
                ov = ov * corr + vv;
            } else {
                float prob = fast::exp2(score - row_max);
                denom += prob;
                ov += prob * vv;
            }
        }
        if (lane == 0u) {
            sm_max[sg] = row_max;
            sm_den[sg] = denom;
        }
        if (active_lane) {
            sm_o[sg][d_off] = ov.x;
            sm_o[sg][d_off + 1u] = ov.y;
            sm_o[sg][d_off + 2u] = ov.z;
            sm_o[sg][d_off + 3u] = ov.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
        float w_sg[4];
        float gd = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            w_sg[i] = (sm_den[i] > 0.0f) ? fast::exp2(sm_max[i] - gm) : 0.0f;
            gd += sm_den[i] * w_sg[i];
        }
        float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
        if (tid < p.head_dim) {
            float acc = sm_o[0][tid] * w_sg[0] + sm_o[1][tid] * w_sg[1] + sm_o[2][tid] * w_sg[2] + sm_o[3][tid] * w_sg[3];
            out[out_base + tid] = acc * inv_d;
        }
        return;
    }

    if (p.head_dim > 256u) {
        float m_local = -1.0e30f;
        float d_local = 0.0f;
        for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
            uint64_t kr = kv_base + sk * p.head_dim;
            float dot_v = 0.0f;
            for (uint64_t d = lane; d < p.head_dim; d += 32u) {
                dot_v += q[q_base + d] * (float)k_cache[kr + d];
            }
            dot_v = simd_sum(dot_v) * p.scale;
            float nm = max(m_local, dot_v);
            float alpha = (m_local > -1.0e29f) ? fast::exp(m_local - nm) : 0.0f;
            d_local = d_local * alpha + fast::exp(dot_v - nm);
            m_local = nm;
        }
        if (lane == 0u) { sm_max[sg] = m_local; sm_den[sg] = d_local; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
        float gd = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            gd += (sm_den[i] > 0.0f) ? (sm_den[i] * fast::exp(sm_max[i] - gm)) : 0.0f;
        }
        float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
        for (uint64_t d_base = 0u; d_base < p.head_dim; d_base += 256u) {
            uint64_t tile = min((uint64_t)256u, p.head_dim - d_base);
            float o_tile[8] = {0,0,0,0,0,0,0,0};
            for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
                uint64_t kr = kv_base + sk * p.head_dim;
                float dot_v = 0.0f;
                for (uint64_t d = lane; d < p.head_dim; d += 32u) {
                    dot_v += q[q_base + d] * (float)k_cache[kr + d];
                }
                float pv = fast::exp(simd_sum(dot_v) * p.scale - gm);
                uint64_t k_idx = 0u;
                for (uint64_t td = lane; td < tile; td += 32u) {
                    o_tile[k_idx] += pv * (float)v_cache[kr + d_base + td];
                    k_idx += 1u;
                }
            }
            uint64_t k_idx = 0u;
            for (uint64_t td = lane; td < tile; td += 32u) { sm_o[sg][td] = o_tile[k_idx]; k_idx += 1u; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint64_t td = tid; td < tile; td += 128u) {
                float acc = sm_o[0][td] + sm_o[1][td] + sm_o[2][td] + sm_o[3][td];
                out[out_base + d_base + td] = acc * inv_d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    float m_local = -1.0e30f;
    float d_local = 0.0f;
    float o_local[8] = {0,0,0,0,0,0,0,0};
    for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
        uint64_t kr = kv_base + sk * p.head_dim;
        float dot_v = 0.0f;
        for (uint64_t d = lane; d < p.head_dim; d += 32u) {
            dot_v += q[q_base + d] * (float)k_cache[kr + d];
        }
        dot_v = simd_sum(dot_v) * p.scale;
        float nm = max(m_local, dot_v);
        float alpha = (m_local > -1.0e29f) ? fast::exp(m_local - nm) : 0.0f;
        float pv = fast::exp(dot_v - nm);
        d_local = d_local * alpha + pv;
        uint64_t k_idx = 0u;
        for (uint64_t d = lane; d < p.head_dim; d += 32u) {
            o_local[k_idx] = o_local[k_idx] * alpha + pv * (float)v_cache[kr + d];
            k_idx += 1u;
        }
        m_local = nm;
    }
    if (lane == 0u) { sm_max[sg] = m_local; sm_den[sg] = d_local; }
    uint64_t k_idx = 0u;
    for (uint64_t d = lane; d < p.head_dim; d += 32u) { sm_o[sg][d] = o_local[k_idx]; k_idx += 1u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
    float gd = 0.0f;
    float w_sg[4];
    for (uint i = 0u; i < 4u; ++i) {
        w_sg[i] = (sm_den[i] > 0.0f) ? fast::exp(sm_max[i] - gm) : 0.0f;
        gd += sm_den[i] * w_sg[i];
    }
    float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 4u; ++i) acc += sm_o[i][d] * w_sg[i];
        out[out_base + d] = acc * inv_d;
    }
}

kernel void mt_kv_gqa_sdpa_i8(
    device const float* q [[buffer(0)]],
    device const char* k_cache [[buffer(1)]],
    device const char* v_cache [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant KvSdpaParams& p [[buffer(6)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t gid = (uint64_t)bid;
    uint64_t total = p.heads * p.seq_q;
    if (gid >= total || p.kv_heads == 0 || p.head_dim == 0) return;
    threadgroup float sm_max[4];
    threadgroup float sm_den[4];
    threadgroup float sm_o[4][256];
    uint64_t sq = gid % p.seq_q;
    uint64_t h = gid / p.seq_q;
    uint64_t kv_h = h / (p.heads / p.kv_heads);
    uint64_t q_base = (h * p.seq_q + sq) * p.head_dim;
    uint64_t out_base = (sq * p.heads + h) * p.head_dim;
    uint64_t sc_base = kv_h * p.max_seq;
    uint64_t kv_base = sc_base * p.head_dim;
    uint64_t valid_len = p.pos_offset + sq + 1u;

    if (p.head_dim == 32u || p.head_dim == 64u || p.head_dim == 128u) {
        constexpr float LOG2E = 1.4426950408889634f;
        float scale2 = p.scale * LOG2E;
        uint64_t d4 = p.head_dim >> 2;
        bool active_lane = (lane < d4);
        uint64_t d_off = active_lane ? (lane << 2) : 0u;
        float4 qv = active_lane ? *((device const float4*)(q + q_base + d_off)) : float4(0.0f);
        float4 ov = float4(0.0f);
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * p.head_dim;
            float ks = k_scale[sc_base + sk];
            float vs = v_scale[sc_base + sk];
            float dot_v = active_lane ? (dot(qv, float4(*((device const char4*)(k_cache + k_row + d_off)))) * ks) : 0.0f;
            float score = simd_sum(dot_v) * scale2;
            float4 vv = active_lane ? (float4(*((device const char4*)(v_cache + k_row + d_off))) * vs) : float4(0.0f);
            if (score > row_max) {
                float corr = fast::exp2(row_max - score);
                row_max = score;
                denom = denom * corr + 1.0f;
                ov = ov * corr + vv;
            } else {
                float prob = fast::exp2(score - row_max);
                denom += prob;
                ov += prob * vv;
            }
        }
        if (lane == 0u) {
            sm_max[sg] = row_max;
            sm_den[sg] = denom;
        }
        if (active_lane) {
            sm_o[sg][d_off] = ov.x;
            sm_o[sg][d_off + 1u] = ov.y;
            sm_o[sg][d_off + 2u] = ov.z;
            sm_o[sg][d_off + 3u] = ov.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
        float w_sg[4];
        float gd = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            w_sg[i] = (sm_den[i] > 0.0f) ? fast::exp2(sm_max[i] - gm) : 0.0f;
            gd += sm_den[i] * w_sg[i];
        }
        float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
        if (tid < p.head_dim) {
            float acc = sm_o[0][tid] * w_sg[0] + sm_o[1][tid] * w_sg[1] + sm_o[2][tid] * w_sg[2] + sm_o[3][tid] * w_sg[3];
            out[out_base + tid] = acc * inv_d;
        }
        return;
    }

    if (p.head_dim > 256u) {
        float m_local = -1.0e30f;
        float d_local = 0.0f;
        for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
            uint64_t kr = kv_base + sk * p.head_dim;
            float ks = k_scale[sc_base + sk];
            float dot_v = 0.0f;
            for (uint64_t d = lane; d < p.head_dim; d += 32u) {
                dot_v += q[q_base + d] * ((float)k_cache[kr + d] * ks);
            }
            dot_v = simd_sum(dot_v) * p.scale;
            float nm = max(m_local, dot_v);
            float alpha = (m_local > -1.0e29f) ? fast::exp(m_local - nm) : 0.0f;
            d_local = d_local * alpha + fast::exp(dot_v - nm);
            m_local = nm;
        }
        if (lane == 0u) { sm_max[sg] = m_local; sm_den[sg] = d_local; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
        float gd = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            gd += (sm_den[i] > 0.0f) ? (sm_den[i] * fast::exp(sm_max[i] - gm)) : 0.0f;
        }
        float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
        for (uint64_t d_base = 0u; d_base < p.head_dim; d_base += 256u) {
            uint64_t tile = min((uint64_t)256u, p.head_dim - d_base);
            float o_tile[8] = {0,0,0,0,0,0,0,0};
            for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
                uint64_t kr = kv_base + sk * p.head_dim;
                float ks = k_scale[sc_base + sk];
                float vs = v_scale[sc_base + sk];
                float dot_v = 0.0f;
                for (uint64_t d = lane; d < p.head_dim; d += 32u) {
                    dot_v += q[q_base + d] * ((float)k_cache[kr + d] * ks);
                }
                float pv = fast::exp(simd_sum(dot_v) * p.scale - gm);
                uint64_t k_idx = 0u;
                for (uint64_t td = lane; td < tile; td += 32u) {
                    o_tile[k_idx] += pv * ((float)v_cache[kr + d_base + td] * vs);
                    k_idx += 1u;
                }
            }
            uint64_t k_idx = 0u;
            for (uint64_t td = lane; td < tile; td += 32u) { sm_o[sg][td] = o_tile[k_idx]; k_idx += 1u; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint64_t td = tid; td < tile; td += 128u) {
                float acc = sm_o[0][td] + sm_o[1][td] + sm_o[2][td] + sm_o[3][td];
                out[out_base + d_base + td] = acc * inv_d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    float m_local = -1.0e30f;
    float d_local = 0.0f;
    float o_local[8] = {0,0,0,0,0,0,0,0};
    for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
        uint64_t kr = kv_base + sk * p.head_dim;
        float ks = k_scale[sc_base + sk];
        float vs = v_scale[sc_base + sk];
        float dot_v = 0.0f;
        for (uint64_t d = lane; d < p.head_dim; d += 32u) {
            dot_v += q[q_base + d] * ((float)k_cache[kr + d] * ks);
        }
        dot_v = simd_sum(dot_v) * p.scale;
        float nm = max(m_local, dot_v);
        float alpha = (m_local > -1.0e29f) ? fast::exp(m_local - nm) : 0.0f;
        float pv = fast::exp(dot_v - nm);
        d_local = d_local * alpha + pv;
        uint64_t k_idx = 0u;
        for (uint64_t d = lane; d < p.head_dim; d += 32u) {
            o_local[k_idx] = o_local[k_idx] * alpha + pv * ((float)v_cache[kr + d] * vs);
            k_idx += 1u;
        }
        m_local = nm;
    }
    if (lane == 0u) { sm_max[sg] = m_local; sm_den[sg] = d_local; }
    uint64_t k_idx = 0u;
    for (uint64_t d = lane; d < p.head_dim; d += 32u) { sm_o[sg][d] = o_local[k_idx]; k_idx += 1u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
    float gd = 0.0f;
    float w_sg[4];
    for (uint i = 0u; i < 4u; ++i) {
        w_sg[i] = (sm_den[i] > 0.0f) ? fast::exp(sm_max[i] - gm) : 0.0f;
        gd += sm_den[i] * w_sg[i];
    }
    float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 4u; ++i) acc += sm_o[i][d] * w_sg[i];
        out[out_base + d] = acc * inv_d;
    }
}

kernel void mt_kv_gqa_sdpa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSdpaParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // 4-SIMD-group (128-thread) FlashDecoding: zero barriers inside key loop, 1 merge at end.
    uint64_t gid = (uint64_t)bid;
    uint64_t total = p.heads * p.seq_q;
    if (gid >= total || p.kv_heads == 0 || p.head_dim == 0) return;
    threadgroup float sm_max[4];
    threadgroup float sm_den[4];
    threadgroup float sm_o[4][128];
    uint64_t sq = gid % p.seq_q;
    uint64_t h = gid / p.seq_q;
    uint64_t group = p.heads / p.kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = (h * p.seq_q + sq) * p.head_dim;
    uint64_t out_base = (sq * p.heads + h) * p.head_dim;
    uint64_t kv_base = kv_h * p.max_seq * p.head_dim;
    uint64_t valid_len = p.pos_offset + sq + 1u;

    if (p.head_dim == 64u || p.head_dim == 128u) {
        // Vectorized float4 + fast::exp2 FlashDecoding (zero branches inside lane dot).
        constexpr float LOG2E = 1.4426950408889634f;
        float scale2 = p.scale * LOG2E;
        uint64_t d4 = p.head_dim >> 2;
        bool active_lane = (lane < d4);
        uint64_t d_off = active_lane ? (lane << 2) : 0u;
        float4 qv = active_lane ? *((device const float4*)(q + q_base + d_off)) : float4(0.0f);
        float4 ov = float4(0.0f);
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * p.head_dim;
            float dot_v = active_lane ? dot(qv, *((device const float4*)(k_cache + k_row + d_off))) : 0.0f;
            float score = simd_sum(dot_v) * scale2;
            float4 vv = active_lane ? *((device const float4*)(v_cache + k_row + d_off)) : float4(0.0f);
            if (score > row_max) {
                float corr = fast::exp2(row_max - score);
                row_max = score;
                denom = denom * corr + 1.0f;
                ov = ov * corr + vv;
            } else {
                float prob = fast::exp2(score - row_max);
                denom += prob;
                ov += prob * vv;
            }
        }
        if (lane == 0u) {
            sm_max[sg] = row_max;
            sm_den[sg] = denom;
        }
        if (active_lane) {
            sm_o[sg][d_off] = ov.x;
            sm_o[sg][d_off + 1u] = ov.y;
            sm_o[sg][d_off + 2u] = ov.z;
            sm_o[sg][d_off + 3u] = ov.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? fast::exp2(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? fast::exp2(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? fast::exp2(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? fast::exp2(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            float acc = sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3;
            out[out_base + tid] = acc * inv;
        }
        return;
    }
    if (p.head_dim <= 128u) {
        float q0 = (lane < p.head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < p.head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < p.head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < p.head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = sg; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * p.head_dim;
            float dot_v = 0.0f;
            if (lane < p.head_dim) dot_v += q0 * k_cache[k_row + lane];
            if (lane + 32u < p.head_dim) dot_v += q1 * k_cache[k_row + lane + 32u];
            if (lane + 64u < p.head_dim) dot_v += q2 * k_cache[k_row + lane + 64u];
            if (lane + 96u < p.head_dim) dot_v += q3 * k_cache[k_row + lane + 96u];
            float score = simd_sum(dot_v) * p.scale;
            float new_max = max(score, row_max);
            float corr = exp(row_max - new_max);
            float prob = exp(score - new_max);
            denom = denom * corr + prob;
            if (lane < p.head_dim) o0 = o0 * corr + prob * v_cache[k_row + lane];
            if (lane + 32u < p.head_dim) o1 = o1 * corr + prob * v_cache[k_row + lane + 32u];
            if (lane + 64u < p.head_dim) o2 = o2 * corr + prob * v_cache[k_row + lane + 64u];
            if (lane + 96u < p.head_dim) o3 = o3 * corr + prob * v_cache[k_row + lane + 96u];
            row_max = new_max;
        }
        if (lane == 0u) {
            sm_max[sg] = row_max;
            sm_den[sg] = denom;
        }
        if (lane < p.head_dim) sm_o[sg][lane] = o0;
        if (lane + 32u < p.head_dim) sm_o[sg][lane + 32u] = o1;
        if (lane + 64u < p.head_dim) sm_o[sg][lane + 64u] = o2;
        if (lane + 96u < p.head_dim) sm_o[sg][lane + 96u] = o3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? exp(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? exp(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? exp(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? exp(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            float acc = sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3;
            out[out_base + tid] = acc * inv;
        }
        return;
    }

    for (uint64_t d = tid; d < p.head_dim; d += 128u) out[out_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * p.head_dim;
        float dot_v = 0.0f;
        for (uint64_t d = tid; d < p.head_dim; d += 128u) dot_v += q[q_base + d] * k_cache[k_row + d];
        dot_v = simd_sum(dot_v);
        if (lane == 0u) sm_max[sg] = dot_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float new_max = max(score, row_max);
        float corr = exp(row_max - new_max);
        float prob = exp(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < p.head_dim; d += 128u) {
            out[out_base + d] = out[out_base + d] * corr + prob * v_cache[k_row + d];
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < p.head_dim; d += 128u) out[out_base + d] *= inv;
}

// Metal 3 simdgroup_half8x8 tiled FlashAttention with FP32 accumulators (BR=32, BC=32).
template <uint HD>
inline void mt_kv_flash_attn_impl(
    device const float* q,
    device const float* k_cache,
    device const float* v_cache,
    device float* out,
    constant KvSdpaParams& p,
    uint2 bid,
    uint tid,
    uint lane,
    uint sg,
    threadgroup half* smQ,
    threadgroup half* smKV,
    threadgroup float* smS,
    threadgroup half* smP
) {
    constexpr uint DS = HD + 8u;
    constexpr uint CHUNKS = HD / 32u;
    constexpr uint NT = HD / 8u;
    uint64_t t0 = (uint64_t)bid.x * 32u;
    uint64_t h = (uint64_t)bid.y;
    if (h >= p.heads || t0 >= p.seq_q) return;
    uint64_t group = p.heads / p.kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_head_base = h * p.seq_q * HD;
    uint64_t kv_head_base = kv_h * p.max_seq * HD;
    uint64_t max_valid = p.pos_offset + min(t0 + 32u, p.seq_q);

    // Cooperative load Q[t0:t0+32, 0:HD] -> smQ (half).
    for (uint i = tid; i < 32u * (HD / 4u); i += 128u) {
        uint r = i / (HD / 4u);
        uint c4 = (i % (HD / 4u)) * 4u;
        uint64_t sq = t0 + r;
        if (sq < p.seq_q) {
            float4 qv = *((device const float4*)(q + q_head_base + sq * HD + c4));
            *((threadgroup half4*)(smQ + r * DS + c4)) = half4(qv);
        } else {
            *((threadgroup half4*)(smQ + r * DS + c4)) = half4(0.0h);
        }
    }

    float row_m[8];
    float row_l[8];
    float row_corr[8];
    for (uint r = 0u; r < 8u; ++r) {
        row_m[r] = -3.4028235e38f;
        row_l[r] = 0.0f;
        row_corr[r] = 0.0f;
    }
    simdgroup_float8x8 o_acc[NT];
    for (uint i = 0u; i < NT; ++i) {
        o_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_r = sg * 8u;
    for (uint64_t bc = 0u; bc < max_valid; bc += 32u) {
        // Load K[bc:bc+32, 0:HD] -> smKV.
        for (uint i = tid; i < 32u * (HD / 4u); i += 128u) {
            uint r = i / (HD / 4u);
            uint c4 = (i % (HD / 4u)) * 4u;
            uint64_t sk = bc + r;
            if (sk < max_valid) {
                float4 kv = *((device const float4*)(k_cache + kv_head_base + sk * HD + c4));
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(kv);
            } else {
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T (8x32 per simdgroup -> 4 float8x8 tiles).
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < HD; kk += 8u) {
            simdgroup_half8x8 qm, km0, km1, km2, km3;
            simdgroup_load(qm, smQ + sg_r * DS + kk, DS);
            simdgroup_load(km0, smKV + 0u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(km1, smKV + 8u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(km2, smKV + 16u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(km3, smKV + 24u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(s0, qm, km0, s0);
            simdgroup_multiply_accumulate(s1, qm, km1, s1);
            simdgroup_multiply_accumulate(s2, qm, km2, s2);
            simdgroup_multiply_accumulate(s3, qm, km3, s3);
        }
        simdgroup_store(s0, smS + sg_r * 36u + 0u, 36u);
        simdgroup_store(s1, smS + sg_r * 36u + 8u, 36u);
        simdgroup_store(s2, smS + sg_r * 36u + 16u, 36u);
        simdgroup_store(s3, smS + sg_r * 36u + 24u, 36u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over 32 columns per lane (1 lane = 1 key col).
        for (uint r = 0u; r < 8u; ++r) {
            uint64_t sq = t0 + sg_r + r;
            uint64_t q_abs = p.pos_offset + sq;
            bool valid_k = (sq < p.seq_q) && (bc + lane <= q_abs) && (bc + lane < max_valid);
            float sc = valid_k ? (smS[(sg_r + r) * 36u + lane] * p.scale) : -INFINITY;
            float m_tile = simd_max(sc);
            float m_new = max(row_m[r], m_tile);
            float corr = (m_new > -3.0e38f && row_m[r] > -3.0e38f) ? exp(row_m[r] - m_new) : 0.0f;
            float pr = valid_k ? exp(sc - m_new) : 0.0f;
            row_l[r] = row_l[r] * corr + simd_sum(pr);
            row_m[r] = m_new;
            row_corr[r] = corr;
            smP[(sg_r + r) * 36u + lane] = (half)pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[bc:bc+32, 0:HD] -> smKV.
        for (uint i = tid; i < 32u * (HD / 4u); i += 128u) {
            uint r = i / (HD / 4u);
            uint c4 = (i % (HD / 4u)) * 4u;
            uint64_t sk = bc + r;
            if (sk < max_valid) {
                float4 vv = *((device const float4*)(v_cache + kv_head_base + sk * HD + c4));
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(vv);
            } else {
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o_acc by row_corr via smS (32-col chunks) and accumulate P @ V.
        for (uint ch = 0u; ch < CHUNKS; ++ch) {
            if (bc > 0u) {
                simdgroup_store(o_acc[ch * 4u + 0u], smS + sg_r * 36u + 0u, 36u);
                simdgroup_store(o_acc[ch * 4u + 1u], smS + sg_r * 36u + 8u, 36u);
                simdgroup_store(o_acc[ch * 4u + 2u], smS + sg_r * 36u + 16u, 36u);
                simdgroup_store(o_acc[ch * 4u + 3u], smS + sg_r * 36u + 24u, 36u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) {
                    smS[(sg_r + r) * 36u + lane] *= row_corr[r];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o_acc[ch * 4u + 0u], smS + sg_r * 36u + 0u, 36u);
                simdgroup_load(o_acc[ch * 4u + 1u], smS + sg_r * 36u + 8u, 36u);
                simdgroup_load(o_acc[ch * 4u + 2u], smS + sg_r * 36u + 16u, 36u);
                simdgroup_load(o_acc[ch * 4u + 3u], smS + sg_r * 36u + 24u, 36u);
            }
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 pm, vm0, vm1, vm2, vm3;
                simdgroup_load(pm, smP + sg_r * 36u + kk, 36u);
                simdgroup_load(vm0, smKV + kk * DS + ch * 32u + 0u, DS);
                simdgroup_load(vm1, smKV + kk * DS + ch * 32u + 8u, DS);
                simdgroup_load(vm2, smKV + kk * DS + ch * 32u + 16u, DS);
                simdgroup_load(vm3, smKV + kk * DS + ch * 32u + 24u, DS);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 0u], pm, vm0, o_acc[ch * 4u + 0u]);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 1u], pm, vm1, o_acc[ch * 4u + 1u]);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 2u], pm, vm2, o_acc[ch * 4u + 2u]);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 3u], pm, vm3, o_acc[ch * 4u + 3u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and write out[sq, h, 0:HD].
    for (uint ch = 0u; ch < CHUNKS; ++ch) {
        simdgroup_store(o_acc[ch * 4u + 0u], smS + sg_r * 36u + 0u, 36u);
        simdgroup_store(o_acc[ch * 4u + 1u], smS + sg_r * 36u + 8u, 36u);
        simdgroup_store(o_acc[ch * 4u + 2u], smS + sg_r * 36u + 16u, 36u);
        simdgroup_store(o_acc[ch * 4u + 3u], smS + sg_r * 36u + 24u, 36u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            uint64_t sq = t0 + sg_r + r;
            if (sq < p.seq_q) {
                float inv = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
                out[(sq * p.heads + h) * HD + ch * 32u + lane] = smS[(sg_r + r) * 36u + lane] * inv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mt_kv_flash_attn_32_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 40u];
    threadgroup half smKV[32u * 40u];
    threadgroup float smS[32u * 36u];
    threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_impl<32u>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP);
}

kernel void mt_kv_flash_attn_64_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 72u];
    threadgroup half smKV[32u * 72u];
    threadgroup float smS[32u * 36u];
    threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_impl<64u>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP);
}

kernel void mt_kv_flash_attn_128_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 136u];
    threadgroup half smKV[32u * 136u];
    threadgroup float smS[32u * 36u];
    threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_impl<128u>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP);
}

// FP16-KV tiled FlashAttention (loads half4 directly into threadgroup half).
// The paged server keeps query rows in token order and stores each KV
// head in 16-token pages. The dense runner keeps all three head-major.
template <uint HD, bool Paged>
inline void mt_kv_flash_attn_f16_impl(
    device const float* q,
    device const half* k_cache,
    device const half* v_cache,
    device float* out,
    constant KvSdpaParams& p,
    uint2 bid,
    uint tid,
    uint lane,
    uint sg,
    threadgroup half* smQ,
    threadgroup half* smKV,
    threadgroup float* smS,
    threadgroup half* smP,
    device const int* pages
) {
    constexpr uint DS = HD + 8u;
    constexpr uint CHUNKS = HD / 32u;
    constexpr uint NT = HD / 8u;
    uint64_t t0 = (uint64_t)bid.x * 32u;
    uint64_t h = (uint64_t)bid.y;
    if (h >= p.heads || t0 >= p.seq_q) return;
    uint64_t group = p.heads / p.kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_head_base = h * (Paged ? 1u : p.seq_q) * HD;
    uint64_t q_stride = (Paged ? p.heads : 1u) * HD;
    uint64_t max_valid = p.pos_offset + min(t0 + 32u, p.seq_q);

    for (uint i = tid; i < 32u * (HD / 4u); i += 128u) {
        uint r = i / (HD / 4u);
        uint c4 = (i % (HD / 4u)) * 4u;
        uint64_t sq = t0 + r;
        if (sq < p.seq_q) {
            float4 qv = *((device const float4*)(q + q_head_base + sq * q_stride + c4));
            *((threadgroup half4*)(smQ + r * DS + c4)) = half4(qv);
        } else {
            *((threadgroup half4*)(smQ + r * DS + c4)) = half4(0.0h);
        }
    }

    float row_m[8];
    float row_l[8];
    float row_corr[8];
    for (uint r = 0u; r < 8u; ++r) {
        row_m[r] = -3.4028235e38f;
        row_l[r] = 0.0f;
        row_corr[r] = 0.0f;
    }
    simdgroup_float8x8 o_acc[NT];
    for (uint i = 0u; i < NT; ++i) {
        o_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_r = sg * 8u;
    for (uint64_t bc = 0u; bc < max_valid; bc += 32u) {
        for (uint i = tid; i < 32u * (HD / 4u); i += 128u) {
            uint r = i / (HD / 4u);
            uint c4 = (i % (HD / 4u)) * 4u;
            uint64_t sk = bc + r;
            if (sk < max_valid) {
                uint64_t row = Paged
                    ? ((uint64_t)pages[sk / 16u] * p.kv_heads + kv_h) * 16u + sk % 16u
                    : kv_h * p.max_seq + sk;
                *((threadgroup half4*)(smKV + r * DS + c4)) = *((device const half4*)(k_cache + row * HD + c4));
            } else {
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < HD; kk += 8u) {
            simdgroup_half8x8 qm, km0, km1, km2, km3;
            simdgroup_load(qm, smQ + sg_r * DS + kk, DS);
            simdgroup_load(km0, smKV + 0u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(km1, smKV + 8u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(km2, smKV + 16u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(km3, smKV + 24u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(s0, qm, km0, s0);
            simdgroup_multiply_accumulate(s1, qm, km1, s1);
            simdgroup_multiply_accumulate(s2, qm, km2, s2);
            simdgroup_multiply_accumulate(s3, qm, km3, s3);
        }
        simdgroup_store(s0, smS + sg_r * 36u + 0u, 36u);
        simdgroup_store(s1, smS + sg_r * 36u + 8u, 36u);
        simdgroup_store(s2, smS + sg_r * 36u + 16u, 36u);
        simdgroup_store(s3, smS + sg_r * 36u + 24u, 36u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint64_t sq = t0 + sg_r + r;
            uint64_t q_abs = p.pos_offset + sq;
            bool valid_k = (sq < p.seq_q) && (bc + lane <= q_abs) && (bc + lane < max_valid);
            float sc = valid_k ? (smS[(sg_r + r) * 36u + lane] * p.scale) : -INFINITY;
            float m_tile = simd_max(sc);
            float m_new = max(row_m[r], m_tile);
            float corr = (m_new > -3.0e38f && row_m[r] > -3.0e38f) ? exp(row_m[r] - m_new) : 0.0f;
            float pr = valid_k ? exp(sc - m_new) : 0.0f;
            row_l[r] = row_l[r] * corr + simd_sum(pr);
            row_m[r] = m_new;
            row_corr[r] = corr;
            smP[(sg_r + r) * 36u + lane] = (half)pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * (HD / 4u); i += 128u) {
            uint r = i / (HD / 4u);
            uint c4 = (i % (HD / 4u)) * 4u;
            uint64_t sk = bc + r;
            if (sk < max_valid) {
                uint64_t row = Paged
                    ? ((uint64_t)pages[sk / 16u] * p.kv_heads + kv_h) * 16u + sk % 16u
                    : kv_h * p.max_seq + sk;
                *((threadgroup half4*)(smKV + r * DS + c4)) = *((device const half4*)(v_cache + row * HD + c4));
            } else {
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ch = 0u; ch < CHUNKS; ++ch) {
            if (bc > 0u) {
                simdgroup_store(o_acc[ch * 4u + 0u], smS + sg_r * 36u + 0u, 36u);
                simdgroup_store(o_acc[ch * 4u + 1u], smS + sg_r * 36u + 8u, 36u);
                simdgroup_store(o_acc[ch * 4u + 2u], smS + sg_r * 36u + 16u, 36u);
                simdgroup_store(o_acc[ch * 4u + 3u], smS + sg_r * 36u + 24u, 36u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) {
                    smS[(sg_r + r) * 36u + lane] *= row_corr[r];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o_acc[ch * 4u + 0u], smS + sg_r * 36u + 0u, 36u);
                simdgroup_load(o_acc[ch * 4u + 1u], smS + sg_r * 36u + 8u, 36u);
                simdgroup_load(o_acc[ch * 4u + 2u], smS + sg_r * 36u + 16u, 36u);
                simdgroup_load(o_acc[ch * 4u + 3u], smS + sg_r * 36u + 24u, 36u);
            }
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 pm, vm0, vm1, vm2, vm3;
                simdgroup_load(pm, smP + sg_r * 36u + kk, 36u);
                simdgroup_load(vm0, smKV + kk * DS + ch * 32u + 0u, DS);
                simdgroup_load(vm1, smKV + kk * DS + ch * 32u + 8u, DS);
                simdgroup_load(vm2, smKV + kk * DS + ch * 32u + 16u, DS);
                simdgroup_load(vm3, smKV + kk * DS + ch * 32u + 24u, DS);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 0u], pm, vm0, o_acc[ch * 4u + 0u]);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 1u], pm, vm1, o_acc[ch * 4u + 1u]);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 2u], pm, vm2, o_acc[ch * 4u + 2u]);
                simdgroup_multiply_accumulate(o_acc[ch * 4u + 3u], pm, vm3, o_acc[ch * 4u + 3u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ch = 0u; ch < CHUNKS; ++ch) {
        simdgroup_store(o_acc[ch * 4u + 0u], smS + sg_r * 36u + 0u, 36u);
        simdgroup_store(o_acc[ch * 4u + 1u], smS + sg_r * 36u + 8u, 36u);
        simdgroup_store(o_acc[ch * 4u + 2u], smS + sg_r * 36u + 16u, 36u);
        simdgroup_store(o_acc[ch * 4u + 3u], smS + sg_r * 36u + 24u, 36u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            uint64_t sq = t0 + sg_r + r;
            if (sq < p.seq_q) {
                float inv = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
                out[(sq * p.heads + h) * HD + ch * 32u + lane] = smS[(sg_r + r) * 36u + lane] * inv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mt_kv_flash_attn_32_f16(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]], constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 40u]; threadgroup half smKV[32u * 40u];
    threadgroup float smS[32u * 36u]; threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_f16_impl<32u, false>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP, nullptr);
}

kernel void mt_kv_flash_attn_64_f16(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]], constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 72u]; threadgroup half smKV[32u * 72u];
    threadgroup float smS[32u * 36u]; threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_f16_impl<64u, false>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP, nullptr);
}

kernel void mt_kv_flash_attn_128_f16(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]], constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 136u]; threadgroup half smKV[32u * 136u];
    threadgroup float smS[32u * 36u]; threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_f16_impl<128u, false>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP, nullptr);
}

kernel void mt_kv_flash_attn_128_paged_f16(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]], constant KvSdpaParams& p [[buffer(4)]],
    device const int* pages [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[32u * 136u]; threadgroup half smKV[32u * 136u];
    threadgroup float smS[32u * 36u]; threadgroup half smP[32u * 36u];
    mt_kv_flash_attn_f16_impl<128u, true>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP, pages);
}

// HD=256 tiled FlashAttention (BR=16, BC=16, 2 simdgroups=64 threads -> ~18.8 KB threadgroup memory).
template <typename KV_T>
inline void mt_kv_fa256_impl(
    device const float* q, device const KV_T* k_cache, device const KV_T* v_cache,
    device float* out, constant KvSdpaParams& p,
    uint2 bid, uint tid, uint lane, uint sg,
    threadgroup half* smQ, threadgroup half* smKV, threadgroup float* smS, threadgroup half* smP
) {
    constexpr uint HD = 256u;
    constexpr uint DS = 264u;
    constexpr uint BR = 16u;
    constexpr uint BC = 16u;
    constexpr uint SS = 20u;
    constexpr uint NTG = 64u;
    constexpr float LOG2E = 1.4426950408889634f;
    uint64_t h = (uint64_t)bid.y;
    uint64_t t0 = (uint64_t)bid.x * BR;
    if (h >= p.heads || t0 >= p.seq_q) return;
    uint64_t g = p.heads / p.kv_heads;
    uint64_t kvh = h / g;
    uint64_t q_stride = p.heads * HD;
    uint64_t kv_base = kvh * p.max_seq * HD;
    uint64_t max_valid = min(p.pos_offset + t0 + BR, p.pos_offset + p.seq_q);
    for (uint i = tid; i < BR * (HD / 4u); i += NTG) {
        uint r = i / (HD / 4u);
        uint c4 = (i % (HD / 4u)) * 4u;
        uint64_t qi = t0 + r;
        if (qi < p.seq_q) {
            device const float4* src = (device const float4*)(q + qi * q_stride + h * HD + c4);
            *((threadgroup half4*)(smQ + r * DS + c4)) = half4(*src);
        } else {
            *((threadgroup half4*)(smQ + r * DS + c4)) = half4(0.0h);
        }
    }
    float row_m[8], row_l[8], row_corr[8];
    for (uint r = 0u; r < 8u; ++r) { row_m[r] = -3.4028235e38f; row_l[r] = 0.0f; row_corr[r] = 0.0f; }
    simdgroup_float8x8 o_acc[32];
    for (uint i = 0u; i < 32u; ++i) o_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_r = sg * 8u;
    uint sgm_r = ((lane >> 1) & 3u) + ((lane >> 4) << 2);
    for (uint64_t bc = 0u; bc < max_valid; bc += BC) {
        for (uint i = tid; i < BC * (HD / 4u); i += NTG) {
            uint r = i / (HD / 4u);
            uint c4 = (i % (HD / 4u)) * 4u;
            uint64_t sk = bc + r;
            if (sk < max_valid) {
                uint64_t idx = kv_base + sk * HD + c4;
                if (sizeof(KV_T) == 2) {
                    *((threadgroup half4*)(smKV + r * DS + c4)) = *((device const half4*)((device const half*)k_cache + idx));
                } else {
                    *((threadgroup half4*)(smKV + r * DS + c4)) = half4(*((device const float4*)((device const float*)k_cache + idx)));
                }
            } else {
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s_acc[2];
        s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < HD; kk += 8u) {
            simdgroup_half8x8 qm, k0, k1;
            simdgroup_load(qm, smQ + sg_r * DS + kk, DS);
            simdgroup_load(k0, smKV + 0u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_load(k1, smKV + 8u * DS + kk, DS, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(s_acc[0], qm, k0, s_acc[0]);
            simdgroup_multiply_accumulate(s_acc[1], qm, k1, s_acc[1]);
        }
        simdgroup_store(s_acc[0], smS + sg_r * SS, SS);
        simdgroup_store(s_acc[1], smS + sg_r * SS + 8u, SS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            uint64_t qi = t0 + sg_r + r;
            uint64_t qpos = p.pos_offset + qi;
            bool row_ok = (qi < p.seq_q);
            bool active = (lane < BC);
            uint64_t sk = bc + lane;
            bool vk = active && row_ok && (sk < max_valid) && (sk <= qpos);
            float sc = vk ? (smS[(sg_r + r) * SS + lane] * p.scale) : -3.4028235e38f;
            float m_tile = simd_max(sc);
            float m_new = max(row_m[r], m_tile);
            float corr = (m_new > -3.0e38f && row_m[r] > -3.0e38f) ? fast::exp2((row_m[r] - m_new) * LOG2E) : 0.0f;
            float pr = (vk && m_new > -3.0e38f) ? fast::exp2((sc - m_new) * LOG2E) : 0.0f;
            row_l[r] = row_l[r] * corr + simd_sum(pr);
            row_m[r] = m_new;
            row_corr[r] = corr;
            if (active) smP[(sg_r + r) * SS + lane] = (half)pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BC * (HD / 4u); i += NTG) {
            uint r = i / (HD / 4u);
            uint c4 = (i % (HD / 4u)) * 4u;
            uint64_t sk = bc + r;
            if (sk < max_valid) {
                uint64_t idx = kv_base + sk * HD + c4;
                if (sizeof(KV_T) == 2) {
                    *((threadgroup half4*)(smKV + r * DS + c4)) = *((device const half4*)((device const half*)v_cache + idx));
                } else {
                    *((threadgroup half4*)(smKV + r * DS + c4)) = half4(*((device const float4*)((device const float*)v_cache + idx)));
                }
            } else {
                *((threadgroup half4*)(smKV + r * DS + c4)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rc = row_corr[sgm_r];
        if (bc > 0u) {
            for (uint i = 0u; i < 32u; ++i) {
                o_acc[i].thread_elements()[0] *= rc;
                o_acc[i].thread_elements()[1] *= rc;
            }
        }
        for (uint kk = 0u; kk < BC; kk += 8u) {
            simdgroup_half8x8 pm;
            simdgroup_load(pm, smP + sg_r * SS + kk, SS);
            for (uint st = 0u; st < 32u; ++st) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, smKV + kk * DS + st * 8u, DS);
                simdgroup_multiply_accumulate(o_acc[st], pm, vm, o_acc[st]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint c0 = 0u; c0 < HD; c0 += 16u) {
        simdgroup_store(o_acc[c0 >> 3], smS + sg_r * SS, SS);
        simdgroup_store(o_acc[(c0 >> 3) + 1u], smS + sg_r * SS + 8u, SS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
            for (uint r = 0u; r < 8u; ++r) {
                uint64_t qi = t0 + sg_r + r;
                if (qi < p.seq_q) {
                    float inv = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
                    out[qi * q_stride + h * HD + c0 + lane] = smS[(sg_r + r) * SS + lane] * inv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mt_kv_flash_attn_256_f32(
    device const float* q [[buffer(0)]], device const float* k_cache [[buffer(1)]], device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]], constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[16u * 264u]; threadgroup half smKV[16u * 264u];
    threadgroup float smS[16u * 20u]; threadgroup half smP[16u * 20u];
    mt_kv_fa256_impl<float>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP);
}

kernel void mt_kv_flash_attn_256_f16(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]], constant KvSdpaParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smQ[16u * 264u]; threadgroup half smKV[16u * 264u];
    threadgroup float smS[16u * 20u]; threadgroup half smP[16u * 20u];
    mt_kv_fa256_impl<half>(q, k_cache, v_cache, out, p, bid, tid, lane, sg, smQ, smKV, smS, smP);
}

// M-invariant FlashDecoding Split-KV (fixed split_tokens=256) for long single-token decode.
struct KvSplitParams { uint64_t heads, kv_heads, head_dim, total_len, max_seq, n_splits; float scale; uint32_t _pad; };
template <typename KV_T>
inline void mt_kv_split_kv_impl(
    device const float* q, device const KV_T* k_cache, device const KV_T* v_cache,
    device float* partials, constant KvSplitParams& p,
    uint2 bid, uint tid, uint lane, uint sg,
    threadgroup float* sm_scores, threadgroup float* sm_max, threadgroup float* sm_sum
) {
    uint64_t h = (uint64_t)bid.x;
    uint64_t sp = (uint64_t)bid.y;
    if (h >= p.heads || sp >= p.n_splits) return;
    uint64_t start = sp * 256u;
    uint64_t end = min(start + 256u, p.total_len);
    uint64_t hd = p.head_dim;
    uint64_t kvh = h / (p.heads / p.kv_heads);
    device const float* qr = q + h * hd;
    device const KV_T* kb = k_cache + kvh * p.max_seq * hd;
    device const KV_T* vb = v_cache + kvh * p.max_seq * hd;
    float local_m = -3.4028235e38f;
    for (uint64_t t = start + tid; t < end; t += 128u) {
        device const KV_T* kr = kb + t * hd;
        float dot = 0.0f;
        for (uint64_t d = 0u; d < hd; ++d) dot += qr[d] * float(kr[d]);
        float s = dot * p.scale;
        sm_scores[t - start] = s;
        if (s > local_m) local_m = s;
    }
    local_m = simd_max(local_m);
    if (lane == 0u) sm_max[sg] = local_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
    float local_l = 0.0f;
    for (uint64_t t = start + tid; t < end; t += 128u) {
        float w = fast::exp2((sm_scores[t - start] - m) * 1.4426950408889634f);
        sm_scores[t - start] = w;
        local_l += w;
    }
    local_l = simd_sum(local_l);
    if (lane == 0u) sm_sum[sg] = local_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
    uint64_t stride = hd + 2u;
    device float* dst = partials + (h * p.n_splits + sp) * stride;
    if (tid == 0u) { dst[0] = m; dst[1] = l; }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint64_t n_tok = end - start;
    for (uint64_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint64_t i = 0u; i < n_tok; ++i) {
            acc += sm_scores[i] * float(vb[(start + i) * hd + d]);
        }
        dst[2u + d] = acc * inv_l;
    }
}

kernel void mt_kv_split_kv_decode_f32(
    device const float* q [[buffer(0)]], device const float* k_cache [[buffer(1)]], device const float* v_cache [[buffer(2)]],
    device float* partials [[buffer(3)]], constant KvSplitParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_scores[256]; threadgroup float sm_max[4]; threadgroup float sm_sum[4];
    mt_kv_split_kv_impl<float>(q, k_cache, v_cache, partials, p, bid, tid, lane, sg, sm_scores, sm_max, sm_sum);
}

kernel void mt_kv_split_kv_decode_f16(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]], device const half* v_cache [[buffer(2)]],
    device float* partials [[buffer(3)]], constant KvSplitParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_scores[256]; threadgroup float sm_max[4]; threadgroup float sm_sum[4];
    mt_kv_split_kv_impl<half>(q, k_cache, v_cache, partials, p, bid, tid, lane, sg, sm_scores, sm_max, sm_sum);
}

kernel void mt_kv_split_kv_combine_f32(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant KvSplitParams& p [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint64_t h = (uint64_t)bid;
    if (h >= p.heads) return;
    uint64_t hd = p.head_dim;
    uint64_t stride = hd + 2u;
    device const float* base = partials + h * p.n_splits * stride;
    float m = -3.4028235e38f;
    float l = 0.0f;
    for (uint64_t s = 0u; s < p.n_splits; ++s) {
        float ms = base[s * stride];
        float ls = base[s * stride + 1u];
        if (ls <= 0.0f) continue;
        float mn = max(m, ms);
        float c0 = (l > 0.0f) ? fast::exp2((m - mn) * 1.4426950408889634f) : 0.0f;
        float c1 = fast::exp2((ms - mn) * 1.4426950408889634f);
        l = l * c0 + ls * c1;
        m = mn;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint64_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint64_t s = 0u; s < p.n_splits; ++s) {
            float ms = base[s * stride];
            float ls = base[s * stride + 1u];
            if (ls <= 0.0f) continue;
            float w = ls * fast::exp2((ms - m) * 1.4426950408889634f);
            acc += w * base[s * stride + 2u + d];
        }
        out[h * hd + d] = acc * inv_l;
    }
}

// Native packed GGML block kernels (Q5_0=6, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14).
inline float mt_gguf_f16(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

inline void mt_gguf_scale_min_k4(uint j, device const uchar* q, thread uchar& d_out, thread uchar& m_out) {
    if (j < 4u) {
        d_out = q[j] & 63u;
        m_out = q[j + 4u] & 63u;
    } else {
        d_out = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        m_out = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline float mt_gguf_val(device const uchar* raw, uint64_t idx, int ggml_type) {
    if (ggml_type == 6) {
        device const uchar* blk = raw + (idx >> 5) * 22u;
        uint j = uint(idx & 31u);
        uint lo = (blk[6u + (j & 15u)] >> ((j >> 4) * 4u)) & 15u;
        uint qh = uint(blk[2]) | (uint(blk[3]) << 8) | (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
        uint hi = ((qh >> j) & 1u) << 4;
        return mt_gguf_f16(blk) * float(int(lo | hi) - 16);
    }
    if (ggml_type == 8) {
        device const uchar* blk = raw + (idx >> 5) * 34u;
        uint j = uint(idx & 31u);
        return mt_gguf_f16(blk) * float((char)blk[2u + j]);
    }
    uint j = uint(idx & 255u);
    uint lane = j & 31u;
    if (ggml_type == 12) {
        device const uchar* blk = raw + (idx >> 8) * 144u;
        uint grp = j >> 5;
        uchar sc, mn;
        mt_gguf_scale_min_k4(grp, blk + 4u, sc, mn);
        uint q = (blk[16u + (grp >> 1) * 32u + lane] >> ((grp & 1u) * 4u)) & 15u;
        return mt_gguf_f16(blk) * float(sc) * float(q) - mt_gguf_f16(blk + 2u) * float(mn);
    }
    if (ggml_type == 13) {
        device const uchar* blk = raw + (idx >> 8) * 176u;
        uint grp = j >> 5;
        uchar sc, mn;
        mt_gguf_scale_min_k4(grp, blk + 4u, sc, mn);
        uint lo = (blk[48u + (grp >> 1) * 32u + lane] >> ((grp & 1u) * 4u)) & 15u;
        uint hi = (blk[16u + lane] >> grp) & 1u;
        return mt_gguf_f16(blk) * float(sc) * float(lo + 16u * hi) - mt_gguf_f16(blk + 2u) * float(mn);
    }
    device const uchar* blk = raw + (idx >> 8) * 210u;
    uint half_i = j >> 7;
    uint grp = (j >> 5) & 3u;
    uint lo = (blk[half_i * 64u + (grp & 1u) * 32u + lane] >> (4u * (grp >> 1))) & 15u;
    uint hi = (blk[128u + half_i * 32u + lane] >> (grp * 2u)) & 3u;
    int sc = int((char)blk[192u + (j >> 4)]);
    return mt_gguf_f16(blk + 208u) * float(sc) * float(int(lo + 16u * hi) - 32);
}

inline float mt_gguf_dot(device const float* x, device const uchar* raw, uint64_t row, uint k, int ggml_type, uint lane) {
    float sum = 0.0f;
    if (ggml_type == 6 || ggml_type == 8) {
        uint stride = (ggml_type == 6) ? 22u : 34u;
        device const uchar* base = raw + row * uint64_t(k >> 5) * uint64_t(stride);
        device const float4* x4 = (device const float4*)x;
        for (uint i = lane; i < (k >> 3); i += 32u) {
            device const uchar* blk = base + (i >> 2) * stride;
            float d = mt_gguf_f16(blk);
            uint j = i & 3u;
            float part = 0.0f;
            float4 a = x4[(i >> 2) * 8u + j];
            float4 b = x4[(i >> 2) * 8u + j + 4u];
            if (ggml_type == 6) {
                device const uchar* q = blk + 6u + 4u * j;
                uint hi = uint(blk[2u + (j >> 1)]) >> ((j & 1u) * 4u);
                uint top = uint(blk[4u + (j >> 1)]) >> ((j & 1u) * 4u);
                for (uint t = 0u; t < 4u; ++t) {
                    int lo = int(q[t] & 15u) + int((hi >> t) & 1u) * 16 - 16;
                    int up = int(q[t] >> 4) + int((top >> t) & 1u) * 16 - 16;
                    part += a[t] * float(lo) + b[t] * float(up);
                }
            } else {
                device const float4* xa = x4 + 2u * i;
                device const char* q = (device const char*)(blk + 2u + j * 8u);
                float4 p0 = xa[0], p1 = xa[1];
                for (uint t = 0u; t < 4u; ++t) {
                    part += p0[t] * float(q[t]) + p1[t] * float(q[t + 4u]);
                }
            }
            sum += part * d;
        }
    } else if (ggml_type == 12) {
        device const uchar* base = raw + row * uint64_t(k >> 8) * 144u;
        for (uint i = 0u; i < k; i += 256u) {
            device const uchar* blk = base + (i >> 8) * 144u;
            float d = mt_gguf_f16(blk);
            float m = mt_gguf_f16(blk + 2u);
            device const uchar* qs = blk + 16u + lane;
            float part = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) {
                uchar sc, mn;
                mt_gguf_scale_min_k4(t, blk + 4u, sc, mn);
                uint q = (qs[32u * (t >> 1)] >> ((t & 1u) * 4u)) & 15u;
                float xv = x[i + t * 32u + lane];
                part = fma(xv, d * float(sc) * float(q) - m * float(mn), part);
            }
            sum += part;
        }
    } else if (ggml_type == 13) {
        device const uchar* base = raw + row * uint64_t(k >> 8) * 176u;
        for (uint i = 0u; i < k; i += 256u) {
            device const uchar* blk = base + (i >> 8) * 176u;
            uint hi = blk[16u + lane];
            float d = mt_gguf_f16(blk);
            float m = mt_gguf_f16(blk + 2u);
            for (uint t = 0u; t < 8u; ++t) {
                uchar sc, mn;
                mt_gguf_scale_min_k4(t, blk + 4u, sc, mn);
                uint lo = (blk[48u + 32u * (t >> 1) + lane] >> ((t & 1u) * 4u)) & 15u;
                uint v = lo + ((hi >> t) & 1u) * 16u;
                sum += x[i + t * 32u + lane] * (d * float(sc) * float(v) - m * float(mn));
            }
        }
    } else {
        device const uchar* base = raw + row * uint64_t(k >> 8) * 210u;
        for (uint i = 0u; i < k; i += 128u) {
            device const uchar* blk = base + (i >> 8) * 210u;
            uint h = (i >> 7) & 1u;
            device const uchar* q = blk + h * 64u + lane;
            uint hi = blk[128u + h * 32u + lane];
            float d = mt_gguf_f16(blk + 208u);
            float part = 0.0f;
            for (uint t = 0u; t < 4u; ++t) {
                uint lo = (q[(t & 1u) * 32u] >> ((t >> 1) * 4u)) & 15u;
                int v = int(lo + ((hi >> (2u * t)) & 3u) * 16u) - 32;
                int sc = int((char)blk[192u + h * 8u + 2u * t + (lane >> 4)]);
                part += x[i + 32u * t + lane] * float(v * sc);
            }
            sum += part * d;
        }
    }
    return simd_sum(sum);
}

struct KvGgufEmbParams { uint64_t n_ids; uint64_t dim; int32_t ggml_type; int32_t _pad; };
kernel void mt_kv_gguf_embed_f32(
    device const uchar* raw [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant KvGgufEmbParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint64_t tid = (uint64_t)ids[r];
    out[gid] = mt_gguf_val(raw, tid * p.dim + c, p.ggml_type);
}

struct KvGgufPrefillParams { uint64_t seq_q; uint64_t n; uint64_t k; int32_t ggml_type; int32_t add_to_out; };
kernel void mt_kv_gguf_prefill_f32(
    device const float* x [[buffer(0)]],
    device const uchar* raw [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvGgufPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half smA[32u * 36u];
    threadgroup half smB[64u * 36u];
    threadgroup float smC[32u * 64u];
    uint64_t n0 = (uint64_t)tgid.x * 64u;
    uint64_t t0 = (uint64_t)tgid.y * 32u;
    uint sg_n = sg * 16u;
    simdgroup_float8x8 acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 2u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;
    uint b_r = tid >> 1;
    uint b_half = (tid & 1u) << 4;
    for (uint64_t kb = 0u; kb < p.k; kb += 32u) {
        uint64_t t_idx = t0 + a_r;
        if (t_idx < p.seq_q) {
            device const float4* xr4 = (device const float4*)(x + t_idx * p.k + kb + a_c);
            *((threadgroup half4*)(smA + a_r * 36u + a_c)) = half4(xr4[0]);
            *((threadgroup half4*)(smA + a_r * 36u + a_c + 4u)) = half4(xr4[1]);
        } else {
            *((threadgroup half4*)(smA + a_r * 36u + a_c)) = half4(0.0h);
            *((threadgroup half4*)(smA + a_r * 36u + a_c + 4u)) = half4(0.0h);
        }
        uint64_t nr = n0 + b_r;
        threadgroup half* dstB = smB + b_r * 36u + b_half;
        if (nr < p.n) {
            if (p.ggml_type == 8) {
                device const uchar* blk = raw + (nr * (p.k >> 5) + (kb >> 5)) * 34u;
                half dh = (half)mt_gguf_f16(blk);
                device const char* q = (device const char*)(blk + 2u + b_half);
                for (uint j = 0u; j < 16u; j += 4u) {
                    *((threadgroup half4*)(dstB + j)) = half4((half)q[j], (half)q[j + 1u], (half)q[j + 2u], (half)q[j + 3u]) * dh;
                }
            } else if (p.ggml_type == 6) {
                device const uchar* blk = raw + (nr * (p.k >> 5) + (kb >> 5)) * 22u;
                float d = mt_gguf_f16(blk);
                uint qh = uint(blk[2u]) | (uint(blk[3u]) << 8) | (uint(blk[4u]) << 16) | (uint(blk[5u]) << 24);
                for (uint j = 0u; j < 16u; ++j) {
                    uint col32 = b_half + j;
                    uint q4 = (col32 < 16u) ? (blk[6u + col32] & 15u) : (blk[6u + col32 - 16u] >> 4);
                    uint hi = (qh >> col32) & 1u;
                    dstB[j] = (half)(d * float(int(q4 + 16u * hi) - 16));
                }
            } else if (p.ggml_type == 12) {
                device const uchar* blk = raw + (nr * (p.k >> 8) + (kb >> 8)) * 144u;
                uint grp = ((uint)kb & 255u) >> 5;
                uchar sc, mn;
                mt_gguf_scale_min_k4(grp, blk + 4u, sc, mn);
                half dh = (half)(mt_gguf_f16(blk) * float(sc));
                half mh = (half)(mt_gguf_f16(blk + 2u) * float(mn));
                device const uchar4* qs4 = (device const uchar4*)(blk + 16u + (grp >> 1) * 32u + b_half);
                uint sh = (grp & 1u) * 4u;
                for (uint q = 0u; q < 4u; ++q) {
                    uchar4 v = qs4[q];
                    *((threadgroup half4*)(dstB + q * 4u)) = half4((half)((v.x >> sh) & 15u), (half)((v.y >> sh) & 15u), (half)((v.z >> sh) & 15u), (half)((v.w >> sh) & 15u)) * dh - mh;
                }
            } else if (p.ggml_type == 13) {
                device const uchar* blk = raw + (nr * (p.k >> 8) + (kb >> 8)) * 176u;
                uint grp = ((uint)kb & 255u) >> 5;
                uchar sc, mn;
                mt_gguf_scale_min_k4(grp, blk + 4u, sc, mn);
                float d = mt_gguf_f16(blk) * float(sc);
                float m = mt_gguf_f16(blk + 2u) * float(mn);
                device const uchar* qs = blk + 48u + (grp >> 1) * 32u + b_half;
                device const uchar* qh = blk + 16u + b_half;
                uint sh = (grp & 1u) * 4u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint lo = (qs[j] >> sh) & 15u;
                    uint hi = (qh[j] >> grp) & 1u;
                    dstB[j] = (half)(d * float(lo + 16u * hi) - m);
                }
            } else {
                device const uchar* blk = raw + (nr * (p.k >> 8) + (kb >> 8)) * 210u;
                uint jj0 = ((uint)kb & 255u) + b_half;
                uint hi_i = jj0 >> 7;
                uint grp = (jj0 >> 5) & 3u;
                uint lane0 = jj0 & 31u;
                float d = mt_gguf_f16(blk + 208u) * float(int((char)blk[192u + (jj0 >> 4)]));
                device const uchar* ql = blk + hi_i * 64u + (grp & 1u) * 32u + lane0;
                device const uchar* qh = blk + 128u + hi_i * 32u + lane0;
                uint sh_l = 4u * (grp >> 1);
                uint sh_h = grp * 2u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint lo = (ql[j] >> sh_l) & 15u;
                    uint hi = (qh[j] >> sh_h) & 3u;
                    dstB[j] = (half)(d * float(int(lo + 16u * hi) - 32));
                }
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) dstB[j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 am[4], bm[2];
            for (uint mi = 0u; mi < 4u; ++mi) simdgroup_load(am[mi], smA + (mi * 8u) * 36u + kk, 36u);
            for (uint ni = 0u; ni < 2u; ++ni) simdgroup_load(bm[ni], smB + (sg_n + ni * 8u) * 36u + kk, 36u, ulong2(0u, 0u), true);
            for (uint mi = 0u; mi < 4u; ++mi) {
                for (uint ni = 0u; ni < 2u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], am[mi], bm[ni], acc[mi][ni]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 2u; ++ni) {
            simdgroup_store(acc[mi][ni], smC + (mi * 8u) * 64u + sg_n + ni * 8u, 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint r = i >> 6;
        uint c = i & 63u;
        uint64_t ti = t0 + r;
        uint64_t nr = n0 + c;
        if (ti < p.seq_q && nr < p.n) {
            uint64_t oi = ti * p.n + nr;
            float val = smC[i];
            y[oi] = (p.add_to_out != 0) ? (y[oi] + val) : val;
        }
    }
}

struct KvGgufGemvParams { uint64_t n; uint64_t k; int32_t ggml_type; int32_t add_to_out; };
kernel void mt_kv_gguf_gemv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* raw [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvGgufGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row = (uint64_t)tgid.x * 4u + (uint64_t)sg;
    if (row >= p.n) return;
    uint64_t tok = (uint64_t)tgid.y;
    float s = mt_gguf_dot(x + tok * p.k, raw, row, uint(p.k), p.ggml_type, lane);
    if (lane == 0u) {
        uint64_t oi = tok * p.n + row;
        y[oi] = (p.add_to_out != 0) ? (y[oi] + s) : s;
    }
}

struct KvGgufQkvParams { uint64_t q_dim; uint64_t dim; uint64_t kv_dim; int32_t tq; int32_t tk; int32_t tv; int32_t _pad; };
kernel void mt_kv_gguf_qkv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const uchar* wk [[buffer(2)]],
    device const uchar* wv [[buffer(3)]],
    device float* oq [[buffer(4)]],
    device float* ok [[buffer(5)]],
    device float* ov [[buffer(6)]],
    constant KvGgufQkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row = (uint64_t)tgid.x * 4u + (uint64_t)sg;
    if (row >= p.q_dim + 2u * p.kv_dim) return;
    uint64_t tok = (uint64_t)tgid.y;
    bool is_q = row < p.q_dim;
    bool is_k = !is_q && row < p.q_dim + p.kv_dim;
    device const uchar* raw = is_q ? wq : (is_k ? wk : wv);
    device float* dst = is_q ? oq : (is_k ? ok : ov);
    uint64_t rr = is_q ? row : (is_k ? (row - p.q_dim) : (row - p.q_dim - p.kv_dim));
    uint64_t out_cols = is_q ? p.q_dim : p.kv_dim;
    int tp = is_q ? p.tq : (is_k ? p.tk : p.tv);
    float s = mt_gguf_dot(x + tok * p.dim, raw, rr, uint(p.dim), tp, lane);
    if (lane == 0u) dst[tok * out_cols + rr] = s;
}

struct KvGgufSwiParams { uint64_t n; uint64_t k; int32_t tg; int32_t tu; };
kernel void mt_kv_gguf_swiglu_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wg [[buffer(1)]],
    device const uchar* wu [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvGgufSwiParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row = (uint64_t)tgid.x * 4u + (uint64_t)sg;
    if (row >= p.n) return;
    uint64_t tok = (uint64_t)tgid.y;
    device const float* xt = x + tok * p.k;
    float g = mt_gguf_dot(xt, wg, row, uint(p.k), p.tg, lane);
    float u = mt_gguf_dot(xt, wu, row, uint(p.k), p.tu, lane);
    if (lane == 0u) out[tok * p.n + row] = (g / (1.0f + exp(-g))) * u;
}

inline float mt_gguf_dot_sh(threadgroup const float* x, device const uchar* raw, uint64_t row, uint k, int ggml_type, uint lane) {
    float sum = 0.0f;
    if (ggml_type == 6 || ggml_type == 8) {
        uint stride = (ggml_type == 6) ? 22u : 34u;
        device const uchar* base = raw + row * uint64_t(k >> 5) * uint64_t(stride);
        threadgroup const float4* x4 = (threadgroup const float4*)x;
        for (uint i = lane; i < (k >> 3); i += 32u) {
            device const uchar* blk = base + (i >> 2) * stride;
            float d = mt_gguf_f16(blk);
            uint j = i & 3u;
            float part = 0.0f;
            if (ggml_type == 6) {
                float4 a = x4[(i >> 2) * 8u + j];
                float4 b = x4[(i >> 2) * 8u + j + 4u];
                device const uchar* q = blk + 6u + 4u * j;
                uint hi = uint(blk[2u + (j >> 1)]) >> ((j & 1u) * 4u);
                uint top = uint(blk[4u + (j >> 1)]) >> ((j & 1u) * 4u);
                for (uint t = 0u; t < 4u; ++t) {
                    int lo = int(q[t] & 15u) + int((hi >> t) & 1u) * 16 - 16;
                    int up = int(q[t] >> 4) + int((top >> t) & 1u) * 16 - 16;
                    part += a[t] * float(lo) + b[t] * float(up);
                }
            } else {
                threadgroup const float4* xa = x4 + 2u * i;
                device const char* q = (device const char*)(blk + 2u + j * 8u);
                float4 p0 = xa[0], p1 = xa[1];
                for (uint t = 0u; t < 4u; ++t) {
                    part += p0[t] * float(q[t]) + p1[t] * float(q[t + 4u]);
                }
            }
            sum += part * d;
        }
    } else if (ggml_type == 12) {
        device const uchar* base = raw + row * uint64_t(k >> 8) * 144u;
        for (uint i = 0u; i < k; i += 256u) {
            device const uchar* blk = base + (i >> 8) * 144u;
            float d = mt_gguf_f16(blk);
            float m = mt_gguf_f16(blk + 2u);
            device const uchar* qs = blk + 16u + lane;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) {
                uchar sc, mn;
                mt_gguf_scale_min_k4(t, blk + 4u, sc, mn);
                uint q = (qs[32u * (t >> 1)] >> ((t & 1u) * 4u)) & 15u;
                sum = fma(x[i + t * 32u + lane], d * float(sc) * float(q) - m * float(mn), sum);
            }
        }
    } else if (ggml_type == 13) {
        device const uchar* base = raw + row * uint64_t(k >> 8) * 176u;
        for (uint i = 0u; i < k; i += 256u) {
            device const uchar* blk = base + (i >> 8) * 176u;
            uint hi = blk[16u + lane];
            float d = mt_gguf_f16(blk);
            float m = mt_gguf_f16(blk + 2u);
            for (uint t = 0u; t < 8u; ++t) {
                uchar sc, mn;
                mt_gguf_scale_min_k4(t, blk + 4u, sc, mn);
                uint lo = (blk[48u + 32u * (t >> 1) + lane] >> ((t & 1u) * 4u)) & 15u;
                uint v = lo + ((hi >> t) & 1u) * 16u;
                sum = fma(x[i + t * 32u + lane], d * float(sc) * float(v) - m * float(mn), sum);
            }
        }
    } else {
        device const uchar* base = raw + row * uint64_t(k >> 8) * 210u;
        for (uint i = 0u; i < k; i += 128u) {
            device const uchar* blk = base + (i >> 8) * 210u;
            uint h = (i >> 7) & 1u;
            device const uchar* q = blk + h * 64u + lane;
            uint hi = blk[128u + h * 32u + lane];
            float d = mt_gguf_f16(blk + 208u);
            float part = 0.0f;
            for (uint t = 0u; t < 4u; ++t) {
                uint lo = (q[(t & 1u) * 32u] >> ((t >> 1) * 4u)) & 15u;
                int v = int(lo + ((hi >> (2u * t)) & 3u) * 16u) - 32;
                int sc = int((char)blk[192u + h * 8u + 2u * t + (lane >> 4)]);
                part += x[i + 32u * t + lane] * float(v * sc);
            }
            sum += part * d;
        }
    }
    return simd_sum(sum);
}

struct KvGgufQkvRmsParams { uint64_t q_dim; uint64_t dim; uint64_t kv_dim; int32_t tq; int32_t tk; int32_t tv; float eps; };
kernel void mt_kv_gguf_qkv_rms_f32(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const uchar* wq [[buffer(2)]],
    device const uchar* wk [[buffer(3)]],
    device const uchar* wv [[buffer(4)]],
    device float* oq [[buffer(5)]],
    device float* ok [[buffer(6)]],
    device float* ov [[buffer(7)]],
    constant KvGgufQkvRmsParams& p [[buffer(8)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint dim4 = (uint)(p.dim >> 2);
    device const float4* x4 = (device const float4*)x;
    device const float4* w4 = (device const float4*)rms_w;
    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 128u) { float4 v = x4[i]; sh_x[i] = v; ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0u) rms_sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((rms_sm[0] + rms_sm[1] + rms_sm[2] + rms_sm[3]) / (float)p.dim + p.eps);
    for (uint i = tid; i < dim4; i += 128u) sh_x[i] = sh_x[i] * inv * w4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t row = (uint64_t)tgid * 4u + (uint64_t)sg;
    if (row >= p.q_dim + 2u * p.kv_dim) return;
    bool is_q = row < p.q_dim;
    bool is_k = !is_q && row < p.q_dim + p.kv_dim;
    device const uchar* raw = is_q ? wq : (is_k ? wk : wv);
    device float* dst = is_q ? oq : (is_k ? ok : ov);
    uint64_t rr = is_q ? row : (is_k ? (row - p.q_dim) : (row - p.q_dim - p.kv_dim));
    int tp = is_q ? p.tq : (is_k ? p.tk : p.tv);
    float s = mt_gguf_dot_sh((threadgroup const float*)sh_x, raw, rr, uint(p.dim), tp, lane);
    if (lane == 0u) dst[rr] = s;
}

struct KvGgufSwiRmsParams { uint64_t n; uint64_t k; int32_t tg; int32_t tu; float eps; uint32_t _pad; };
kernel void mt_kv_gguf_swiglu_rms_f32(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const uchar* wg [[buffer(2)]],
    device const uchar* wu [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant KvGgufSwiRmsParams& p [[buffer(5)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint dim4 = (uint)(p.k >> 2);
    device const float4* x4 = (device const float4*)x;
    device const float4* w4 = (device const float4*)rms_w;
    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 128u) { float4 v = x4[i]; sh_x[i] = v; ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0u) rms_sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((rms_sm[0] + rms_sm[1] + rms_sm[2] + rms_sm[3]) / (float)p.k + p.eps);
    for (uint i = tid; i < dim4; i += 128u) sh_x[i] = sh_x[i] * inv * w4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t row = (uint64_t)tgid * 4u + (uint64_t)sg;
    if (row >= p.n) return;
    threadgroup const float* xt = (threadgroup const float*)sh_x;
    float g = mt_gguf_dot_sh(xt, wg, row, uint(p.k), p.tg, lane);
    float u = mt_gguf_dot_sh(xt, wu, row, uint(p.k), p.tu, lane);
    if (lane == 0u) out[row] = (g / (1.0f + exp(-g))) * u;
}

struct KvGgufGemvRmsParams { uint64_t n; uint64_t k; int32_t ggml_type; int32_t add_to_out; float eps; uint32_t _pad; };
kernel void mt_kv_gguf_gemv_rms_f32(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const uchar* raw [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant KvGgufGemvRmsParams& p [[buffer(4)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint dim4 = (uint)(p.k >> 2);
    device const float4* x4 = (device const float4*)x;
    device const float4* w4 = (device const float4*)rms_w;
    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 128u) { float4 v = x4[i]; sh_x[i] = v; ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0u) rms_sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((rms_sm[0] + rms_sm[1] + rms_sm[2] + rms_sm[3]) / (float)p.k + p.eps);
    for (uint i = tid; i < dim4; i += 128u) sh_x[i] = sh_x[i] * inv * w4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t row = (uint64_t)tgid * 4u + (uint64_t)sg;
    if (row >= p.n) return;
    float s = mt_gguf_dot_sh((threadgroup const float*)sh_x, raw, row, uint(p.k), p.ggml_type, lane);
    if (lane == 0u) y[row] = (p.add_to_out != 0) ? (y[row] + s) : s;
}

struct KvGemvParams { uint64_t n; uint64_t k; int32_t add_to_out; };

kernel void mt_kv_gemv_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    uint64_t row1 = row0 + 1u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.n) return;
    bool has1 = (row1 < p.n);
    device const float* x_row = x + seq * p.k;
    device const float* w_row0 = w + row0 * p.k;
    device const float* w_row1 = has1 ? (w + row1 * p.k) : w_row0;
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((p.k & 3u) == 0u) {
        uint64_t k4 = p.k >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const float4* w40 = (device const float4*)w_row0;
        device const float4* w41 = (device const float4*)w_row1;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            acc0 += dot(xv, w40[i]);
            if (has1) acc1 += dot(xv, w41[i]);
        }
    } else {
        for (uint64_t i = lane; i < p.k; i += 32u) {
            float xv = x_row[i];
            acc0 += xv * w_row0[i];
            if (has1) acc1 += xv * w_row1[i];
        }
    }
    float total0 = simd_sum(acc0);
    float total1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        uint64_t out0 = seq * p.n + row0;
        if (p.add_to_out != 0) y[out0] += total0; else y[out0] = total0;
        if (has1) {
            uint64_t out1 = seq * p.n + row1;
            if (p.add_to_out != 0) y[out1] += total1; else y[out1] = total1;
        }
    }
}

kernel void mt_kv_gemv_f16w_f32(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // K-split across 4 simdgroups, 2 rows/TG, uint4 (half8) loads: ~142 GB/s on M5.
    threadgroup float sm[4][2];
    uint64_t row0 = (uint64_t)tgid.x * 2u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.n) return;
    bool has1 = (row0 + 1u < p.n);
    device const float* x_row = x + seq * p.k;
    device const half* w_row0 = w + row0 * p.k;
    device const half* w_row1 = has1 ? (w + (row0 + 1u) * p.k) : w_row0;
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((p.k & 7u) == 0u) {
        uint64_t k8 = p.k >> 3;
        device const float4* x4 = (device const float4*)x_row;
        device const uint4* w80 = (device const uint4*)w_row0;
        device const uint4* w81 = (device const uint4*)w_row1;
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < k8; i += 128u) {
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            uint4 r0 = w80[i];
            acc0 += dot(xv0, float4(as_type<half4>(r0.xy))) + dot(xv1, float4(as_type<half4>(r0.zw)));
            if (has1) {
                uint4 r1 = w81[i];
                acc1 += dot(xv0, float4(as_type<half4>(r1.xy))) + dot(xv1, float4(as_type<half4>(r1.zw)));
            }
        }
    } else if ((p.k & 3u) == 0u) {
        uint64_t k4 = p.k >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const half4* w40 = (device const half4*)w_row0;
        device const half4* w41 = (device const half4*)w_row1;
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < k4; i += 128u) {
            float4 xv = x4[i];
            acc0 += dot(xv, float4(w40[i]));
            if (has1) acc1 += dot(xv, float4(w41[i]));
        }
    } else {
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < p.k; i += 128u) {
            float xv = x_row[i];
            acc0 += xv * (float)w_row0[i];
            if (has1) acc1 += xv * (float)w_row1[i];
        }
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        sm[sg][0] = t0;
        sm[sg][1] = t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        if (lane == 0u) {
            float s0 = sm[0][0] + sm[1][0] + sm[2][0] + sm[3][0];
            uint64_t out0 = seq * p.n + row0;
            if (p.add_to_out != 0) y[out0] += s0; else y[out0] = s0;
        } else if (lane == 1u && has1) {
            float s1 = sm[0][1] + sm[1][1] + sm[2][1] + sm[3][1];
            uint64_t out1 = seq * p.n + row0 + 1u;
            if (p.add_to_out != 0) y[out1] += s1; else y[out1] = s1;
        }
    }
}

kernel void mt_kv_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    constant uint64_t& vocab [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float best_val[256];
    threadgroup uint best_idx[256];
    float lv = -3.4028235e38f;
    uint li = 0u;
    bool has = false;
    for (uint64_t i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (!has || v > lv || (v == lv && (uint)i < li)) {
            lv = v;
            li = (uint)i;
            has = true;
        }
    }
    best_val[tid] = lv;
    best_idx[tid] = has ? li : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            uint oi = best_idx[tid + s];
            float ov = best_val[tid + s];
            uint ci = best_idx[tid];
            float cv = best_val[tid];
            if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                best_val[tid] = ov;
                best_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_id[0] = (best_idx[0] == 0xffffffffu) ? 0u : best_idx[0];
}

struct KvArgmaxStoreParams { uint64_t vocab; uint64_t hist_idx; };
kernel void mt_kv_argmax_store_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    device uint* out_hist [[buffer(2)]],
    constant KvArgmaxStoreParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float best_val[256];
    threadgroup uint best_idx[256];
    float lv = -3.4028235e38f;
    uint li = 0u;
    bool has = false;
    for (uint64_t i = tid; i < p.vocab; i += 256u) {
        float v = logits[i];
        if (!has || v > lv || (v == lv && (uint)i < li)) {
            lv = v;
            li = (uint)i;
            has = true;
        }
    }
    best_val[tid] = lv;
    best_idx[tid] = has ? li : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            uint oi = best_idx[tid + s];
            float ov = best_val[tid + s];
            uint ci = best_idx[tid];
            float cv = best_val[tid];
            if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                best_val[tid] = ov;
                best_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint best = (best_idx[0] == 0xffffffffu) ? 0u : best_idx[0];
        out_id[0] = best;
        out_hist[p.hist_idx] = best;
    }
}

kernel void mt_kv_gemm_q8_f32(
    device const float* x [[buffer(0)]],
    device const char* qdata [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant KvGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 4u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.n) return;
    bool has1 = (row0 + 1u < p.n);
    bool has2 = (row0 + 2u < p.n);
    bool has3 = (row0 + 3u < p.n);
    device const float* x_row = x + seq * p.k;
    device const char* q_row0 = qdata + row0 * p.k;
    device const char* q_row1 = has1 ? (qdata + (row0 + 1u) * p.k) : q_row0;
    device const char* q_row2 = has2 ? (qdata + (row0 + 2u) * p.k) : q_row0;
    device const char* q_row3 = has3 ? (qdata + (row0 + 3u) * p.k) : q_row0;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if ((p.k & 15u) == 0u) {
        uint64_t k16 = p.k >> 4;
        device const float4* x4 = (device const float4*)x_row;
        device const char4* q40 = (device const char4*)q_row0;
        device const char4* q41 = (device const char4*)q_row1;
        device const char4* q42 = (device const char4*)q_row2;
        device const char4* q43 = (device const char4*)q_row3;
        for (uint64_t i = lane; i < k16; i += 32u) {
            uint64_t j = i << 2;
            float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
            acc0 += dot(xv0, float4(q40[j])) + dot(xv1, float4(q40[j + 1u]))
                  + dot(xv2, float4(q40[j + 2u])) + dot(xv3, float4(q40[j + 3u]));
            if (has1) acc1 += dot(xv0, float4(q41[j])) + dot(xv1, float4(q41[j + 1u]))
                            + dot(xv2, float4(q41[j + 2u])) + dot(xv3, float4(q41[j + 3u]));
            if (has2) acc2 += dot(xv0, float4(q42[j])) + dot(xv1, float4(q42[j + 1u]))
                            + dot(xv2, float4(q42[j + 2u])) + dot(xv3, float4(q42[j + 3u]));
            if (has3) acc3 += dot(xv0, float4(q43[j])) + dot(xv1, float4(q43[j + 1u]))
                            + dot(xv2, float4(q43[j + 2u])) + dot(xv3, float4(q43[j + 3u]));
        }
    } else if ((p.k & 3u) == 0u) {
        uint64_t k4 = p.k >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const char4* q40 = (device const char4*)q_row0;
        device const char4* q41 = (device const char4*)q_row1;
        device const char4* q42 = (device const char4*)q_row2;
        device const char4* q43 = (device const char4*)q_row3;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            acc0 += dot(xv, float4(q40[i]));
            if (has1) acc1 += dot(xv, float4(q41[i]));
            if (has2) acc2 += dot(xv, float4(q42[i]));
            if (has3) acc3 += dot(xv, float4(q43[i]));
        }
    } else {
        for (uint64_t i = lane; i < p.k; i += 32u) {
            float xv = x_row[i];
            acc0 += xv * (float)q_row0[i];
            if (has1) acc1 += xv * (float)q_row1[i];
            if (has2) acc2 += xv * (float)q_row2[i];
            if (has3) acc3 += xv * (float)q_row3[i];
        }
    }
    float t0 = simd_sum(acc0) * scales[row0];
    float t1 = has1 ? (simd_sum(acc1) * scales[row0 + 1u]) : 0.0f;
    float t2 = has2 ? (simd_sum(acc2) * scales[row0 + 2u]) : 0.0f;
    float t3 = has3 ? (simd_sum(acc3) * scales[row0 + 3u]) : 0.0f;
    if (lane == 0u) {
        uint64_t out0 = seq * p.n + row0;
        if (p.add_to_out != 0) y[out0] += t0; else y[out0] = t0;
        if (has1) { if (p.add_to_out != 0) y[out0 + 1u] += t1; else y[out0 + 1u] = t1; }
        if (has2) { if (p.add_to_out != 0) y[out0 + 2u] += t2; else y[out0 + 2u] = t2; }
        if (has3) { if (p.add_to_out != 0) y[out0 + 3u] += t3; else y[out0 + 3u] = t3; }
    }
}

struct KvGemmQ4Params { uint64_t n; uint64_t k; uint64_t group_size; int32_t add_to_out; };

static inline float mt_q4_dot16(float4 xv0, float4 xv1, float4 xv2, float4 xv3, uint2 w64) {
    uint w0 = w64.x;
    uint w1 = w64.y;
    float d0 = dot(xv0, float4((float)(w0 & 0xFu), (float)((w0 >> 4) & 0xFu), (float)((w0 >> 8) & 0xFu), (float)((w0 >> 12) & 0xFu)));
    float d1 = dot(xv1, float4((float)((w0 >> 16) & 0xFu), (float)((w0 >> 20) & 0xFu), (float)((w0 >> 24) & 0xFu), (float)(w0 >> 28)));
    float d2 = dot(xv2, float4((float)(w1 & 0xFu), (float)((w1 >> 4) & 0xFu), (float)((w1 >> 8) & 0xFu), (float)((w1 >> 12) & 0xFu)));
    float d3 = dot(xv3, float4((float)((w1 >> 16) & 0xFu), (float)((w1 >> 20) & 0xFu), (float)((w1 >> 24) & 0xFu), (float)(w1 >> 28)));
    return (d0 + d1) + (d2 + d3);
}

kernel void mt_kv_gemm_q4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant KvGemmQ4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // 4 rows/sg (16 rows/TG) with branchless full-tile fast path: ~147.5 GB/s on M5.
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 4u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.n) return;
    bool full4 = (row0 + 4u <= p.n);
    uint64_t packed_cols = p.k >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.k >> g_shift) : (p.k / p.group_size);
    device const float* x_row = x + seq * p.k;
    device const uchar* p_row0 = packed + row0 * packed_cols;
    device const float* s_row0 = scales + row0 * groups_per_row;
    device const float* z_row0 = zeros + row0 * groups_per_row;
    if (full4 && (p.k & 15u) == 0u && (gs32 & 15u) == 0u) {
        uint k16 = (uint)(p.k >> 4);
        device const float4* x4 = (device const float4*)x_row;
        device const uint2* p80 = (device const uint2*)p_row0;
        device const uint2* p81 = p80 + k16;
        device const uint2* p82 = p81 + k16;
        device const uint2* p83 = p82 + k16;
        device const float* s1 = s_row0 + groups_per_row;
        device const float* s2 = s1 + groups_per_row;
        device const float* s3 = s2 + groups_per_row;
        device const float* z1 = z_row0 + groups_per_row;
        device const float* z2 = z1 + groups_per_row;
        device const float* z3 = z2 + groups_per_row;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint i = lane; i < k16; i += 32u) {
            uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
            uint j = i << 2;
            float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
            float4 s4 = xv0 + xv1 + xv2 + xv3;
            float sx = s4.x + s4.y + s4.z + s4.w;
            acc0 += s_row0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + z_row0[g] * sx;
            acc1 += s1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p81[i]) + z1[g] * sx;
            acc2 += s2[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p82[i]) + z2[g] * sx;
            acc3 += s3[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p83[i]) + z3[g] * sx;
        }
        float t0 = simd_sum(acc0), t1 = simd_sum(acc1), t2 = simd_sum(acc2), t3 = simd_sum(acc3);
        if (lane == 0u) {
            uint64_t out0 = seq * p.n + row0;
            if (p.add_to_out != 0) {
                y[out0] += t0; y[out0 + 1u] += t1; y[out0 + 2u] += t2; y[out0 + 3u] += t3;
            } else {
                y[out0] = t0; y[out0 + 1u] = t1; y[out0 + 2u] = t2; y[out0 + 3u] = t3;
            }
        }
        return;
    }
    bool has1 = (row0 + 1u < p.n);
    bool has2 = (row0 + 2u < p.n);
    bool has3 = (row0 + 3u < p.n);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if ((p.k & 7u) == 0u && (gs32 & 7u) == 0u) {
        uint k8 = (uint)(p.k >> 3);
        device const float4* x4 = (device const float4*)x_row;
        device const uchar4* p40 = (device const uchar4*)p_row0;
        for (uint i = lane; i < k8; i += 32u) {
            uint g = pow2 ? ((i << 3) >> g_shift) : ((i << 3) / gs32);
            float4 xv0 = x4[i * 2u], xv1 = x4[i * 2u + 1u];
            float4 s4 = xv0 + xv1;
            float sx = s4.x + s4.y + s4.z + s4.w;
            uchar4 b0 = p40[i];
            acc0 += s_row0[g] * (dot(xv0, float4((float)(b0.x & 0xFu), (float)(b0.x >> 4), (float)(b0.y & 0xFu), (float)(b0.y >> 4))) + dot(xv1, float4((float)(b0.z & 0xFu), (float)(b0.z >> 4), (float)(b0.w & 0xFu), (float)(b0.w >> 4)))) + z_row0[g] * sx;
            if (has1) { uchar4 b = p40[k8 + i]; acc1 += s_row0[groups_per_row + g] * (dot(xv0, float4((float)(b.x & 0xFu), (float)(b.x >> 4), (float)(b.y & 0xFu), (float)(b.y >> 4))) + dot(xv1, float4((float)(b.z & 0xFu), (float)(b.z >> 4), (float)(b.w & 0xFu), (float)(b.w >> 4)))) + z_row0[groups_per_row + g] * sx; }
            if (has2) { uchar4 b = p40[2u * k8 + i]; acc2 += s_row0[2u * groups_per_row + g] * (dot(xv0, float4((float)(b.x & 0xFu), (float)(b.x >> 4), (float)(b.y & 0xFu), (float)(b.y >> 4))) + dot(xv1, float4((float)(b.z & 0xFu), (float)(b.z >> 4), (float)(b.w & 0xFu), (float)(b.w >> 4)))) + z_row0[2u * groups_per_row + g] * sx; }
            if (has3) { uchar4 b = p40[3u * k8 + i]; acc3 += s_row0[3u * groups_per_row + g] * (dot(xv0, float4((float)(b.x & 0xFu), (float)(b.x >> 4), (float)(b.y & 0xFu), (float)(b.y >> 4))) + dot(xv1, float4((float)(b.z & 0xFu), (float)(b.z >> 4), (float)(b.w & 0xFu), (float)(b.w >> 4)))) + z_row0[3u * groups_per_row + g] * sx; }
        }
    } else {
        for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
            uint64_t col = pair << 1;
            uint64_t g = pow2 ? (col >> g_shift) : (col / p.group_size);
            float x0 = x_row[col], x1 = x_row[col + 1u];
            uchar b0 = p_row0[pair];
            acc0 += x0 * ((float)(b0 & 0xFu) * s_row0[g] + z_row0[g]) + x1 * ((float)(b0 >> 4) * s_row0[g] + z_row0[g]);
            if (has1) { uchar b = p_row0[packed_cols + pair]; acc1 += x0 * ((float)(b & 0xFu) * s_row0[groups_per_row + g] + z_row0[groups_per_row + g]) + x1 * ((float)(b >> 4) * s_row0[groups_per_row + g] + z_row0[groups_per_row + g]); }
            if (has2) { uchar b = p_row0[2u * packed_cols + pair]; acc2 += x0 * ((float)(b & 0xFu) * s_row0[2u * groups_per_row + g] + z_row0[2u * groups_per_row + g]) + x1 * ((float)(b >> 4) * s_row0[2u * groups_per_row + g] + z_row0[2u * groups_per_row + g]); }
            if (has3) { uchar b = p_row0[3u * packed_cols + pair]; acc3 += x0 * ((float)(b & 0xFu) * s_row0[3u * groups_per_row + g] + z_row0[3u * groups_per_row + g]) + x1 * ((float)(b >> 4) * s_row0[3u * groups_per_row + g] + z_row0[3u * groups_per_row + g]); }
        }
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    float t2 = has2 ? simd_sum(acc2) : 0.0f;
    float t3 = has3 ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) {
        uint64_t out0 = seq * p.n + row0;
        if (p.add_to_out != 0) y[out0] += t0; else y[out0] = t0;
        if (has1) { if (p.add_to_out != 0) y[out0 + 1u] += t1; else y[out0 + 1u] = t1; }
        if (has2) { if (p.add_to_out != 0) y[out0 + 2u] += t2; else y[out0 + 2u] = t2; }
        if (has3) { if (p.add_to_out != 0) y[out0 + 3u] += t3; else y[out0 + 3u] = t3; }
    }
}

kernel void mt_kv_gemm_q4_h(
    device const float* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* zeros [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant KvGemmQ4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.n) return;
    bool full2 = (row0 + 2u <= p.n);
    uint64_t packed_cols = p.k >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.k >> g_shift) : (p.k / p.group_size);
    device const float* x_row = x + seq * p.k;
    device const uchar* p_row0 = packed + row0 * packed_cols;
    device const half* s_row0 = scales + row0 * groups_per_row;
    device const half* z_row0 = zeros + row0 * groups_per_row;
    if (full2 && (p.k & 15u) == 0u && (gs32 & 15u) == 0u) {
        uint k16 = (uint)(p.k >> 4);
        device const float4* x4 = (device const float4*)x_row;
        device const uint2* p80 = (device const uint2*)p_row0;
        device const uint2* p81 = p80 + k16;
        device const half* s1 = s_row0 + groups_per_row;
        device const half* z1 = z_row0 + groups_per_row;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (gs32 == 64u && (k16 & 3u) == 0u) {
            for (uint i = lane; i < k16; i += 32u) {
                uint g = i >> 2;
                uint j = i << 2;
                float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
                float4 s4 = xv0 + xv1 + xv2 + xv3;
                float sx = s4.x + s4.y + s4.z + s4.w;
                acc0 += (float)s_row0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + (float)z_row0[g] * sx;
                acc1 += (float)s1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p81[i]) + (float)z1[g] * sx;
            }
        } else {
            for (uint i = lane; i < k16; i += 32u) {
                uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
                uint j = i << 2;
                float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
                float4 s4 = xv0 + xv1 + xv2 + xv3;
                float sx = s4.x + s4.y + s4.z + s4.w;
                acc0 += (float)s_row0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + (float)z_row0[g] * sx;
                acc1 += (float)s1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p81[i]) + (float)z1[g] * sx;
            }
        }
        float t0 = simd_sum(acc0), t1 = simd_sum(acc1);
        if (lane == 0u) {
            uint64_t out0 = seq * p.n + row0;
            if (p.add_to_out != 0) {
                y[out0] += t0; y[out0 + 1u] += t1;
            } else {
                y[out0] = t0; y[out0 + 1u] = t1;
            }
        }
        return;
    }
    bool has1 = (row0 + 1u < p.n);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
        uint64_t col = pair << 1;
        uint64_t g = pow2 ? (col >> g_shift) : (col / p.group_size);
        float x0 = x_row[col], x1 = x_row[col + 1u];
        uchar b0 = p_row0[pair];
        acc0 += x0 * ((float)(b0 & 0xFu) * (float)s_row0[g] + (float)z_row0[g]) + x1 * ((float)(b0 >> 4) * (float)s_row0[g] + (float)z_row0[g]);
        if (has1) { uchar b = p_row0[packed_cols + pair]; acc1 += x0 * ((float)(b & 0xFu) * (float)s_row0[groups_per_row + g] + (float)z_row0[groups_per_row + g]) + x1 * ((float)(b >> 4) * (float)s_row0[groups_per_row + g] + (float)z_row0[groups_per_row + g]); }
    }
    float t0 = simd_sum(acc0), t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        uint64_t out0 = seq * p.n + row0;
        if (p.add_to_out != 0) y[out0] += t0; else y[out0] = t0;
        if (has1) { if (p.add_to_out != 0) y[out0 + 1u] += t1; else y[out0 + 1u] = t1; }
    }
}

struct KvQkvParams { uint64_t dim; uint64_t q_dim; uint64_t kv_dim; uint64_t group_size; };

kernel void mt_kv_qkv_f32(
    device const float* x [[buffer(0)]],
    device const float* wq [[buffer(1)]],
    device const float* wk [[buffer(2)]],
    device const float* wv [[buffer(3)]],
    device float* q_out [[buffer(4)]],
    device float* k_out [[buffer(5)]],
    device float* v_out [[buffer(6)]],
    constant KvQkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row = (uint64_t)tgid.x * 4u + (uint64_t)sg;
    uint64_t seq = (uint64_t)tgid.y;
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    if (row >= total_n) return;
    device const float* x_row = x + seq * p.dim;
    device const float* w_row;
    device float* dst;
    if (row < p.q_dim) { w_row = wq + row * p.dim; dst = q_out + seq * p.q_dim + row; }
    else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; w_row = wk + r * p.dim; dst = k_out + seq * p.kv_dim + r; }
    else { uint64_t r = row - p.q_dim - p.kv_dim; w_row = wv + r * p.dim; dst = v_out + seq * p.kv_dim + r; }
    float acc = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint64_t k4 = p.dim >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const float4* w4 = (device const float4*)w_row;
        for (uint64_t i = lane; i < k4; i += 32u) acc += dot(x4[i], w4[i]);
    } else {
        for (uint64_t i = lane; i < p.dim; i += 32u) acc += x_row[i] * w_row[i];
    }
    float total = simd_sum(acc);
    if (lane == 0u) *dst = total;
}

kernel void mt_kv_qkv_f16w(
    device const float* x [[buffer(0)]],
    device const half* wq [[buffer(1)]],
    device const half* wk [[buffer(2)]],
    device const half* wv [[buffer(3)]],
    device float* q_out [[buffer(4)]],
    device float* k_out [[buffer(5)]],
    device float* v_out [[buffer(6)]],
    constant KvQkvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // K-split across 4 simdgroups, 2 rows/TG, uint4 (half8) loads.
    threadgroup float sm[4][2];
    uint64_t row0 = (uint64_t)tgid.x * 2u;
    uint64_t seq = (uint64_t)tgid.y;
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total_n) return;
    device const float* x_row = x + seq * p.dim;
    device const half* w_row[2];
    device float* dst[2];
    bool has1 = (row0 + 1u < total_n);
    for (uint i = 0u; i < 2u; ++i) {
        uint64_t row = row0 + i;
        if (row >= total_n) { w_row[i] = wq; dst[i] = q_out; continue; }
        if (row < p.q_dim) { w_row[i] = wq + row * p.dim; dst[i] = q_out + seq * p.q_dim + row; }
        else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; w_row[i] = wk + r * p.dim; dst[i] = k_out + seq * p.kv_dim + r; }
        else { uint64_t r = row - p.q_dim - p.kv_dim; w_row[i] = wv + r * p.dim; dst[i] = v_out + seq * p.kv_dim + r; }
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((p.dim & 7u) == 0u) {
        uint64_t k8 = p.dim >> 3;
        device const float4* x4 = (device const float4*)x_row;
        device const uint4* w80 = (device const uint4*)w_row[0];
        device const uint4* w81 = (device const uint4*)w_row[1];
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < k8; i += 128u) {
            float4 xv0 = x4[i * 2u], xv1 = x4[i * 2u + 1u];
            uint4 r0 = w80[i];
            acc0 += dot(xv0, float4(as_type<half4>(r0.xy))) + dot(xv1, float4(as_type<half4>(r0.zw)));
            if (has1) {
                uint4 r1 = w81[i];
                acc1 += dot(xv0, float4(as_type<half4>(r1.xy))) + dot(xv1, float4(as_type<half4>(r1.zw)));
            }
        }
    } else {
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < p.dim; i += 128u) {
            float xv = x_row[i];
            acc0 += xv * (float)w_row[0][i];
            if (has1) acc1 += xv * (float)w_row[1][i];
        }
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) { sm[sg][0] = t0; sm[sg][1] = t1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        if (lane == 0u) *dst[0] = sm[0][0] + sm[1][0] + sm[2][0] + sm[3][0];
        else if (lane == 1u && has1) *dst[1] = sm[0][1] + sm[1][1] + sm[2][1] + sm[3][1];
    }
}

kernel void mt_kv_qkv_q8(
    device const float* x [[buffer(0)]],
    device const char* qq [[buffer(1)]], device const float* sq [[buffer(2)]],
    device const char* qk [[buffer(3)]], device const float* sk [[buffer(4)]],
    device const char* qv [[buffer(5)]], device const float* sv [[buffer(6)]],
    device float* q_out [[buffer(7)]],
    device float* k_out [[buffer(8)]],
    device float* v_out [[buffer(9)]],
    constant KvQkvParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row = (uint64_t)tgid.x * 4u + (uint64_t)sg;
    uint64_t seq = (uint64_t)tgid.y;
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    if (row >= total_n) return;
    device const float* x_row = x + seq * p.dim;
    device const char* q_row;
    float sc;
    device float* dst;
    if (row < p.q_dim) { q_row = qq + row * p.dim; sc = sq[row]; dst = q_out + seq * p.q_dim + row; }
    else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; q_row = qk + r * p.dim; sc = sk[r]; dst = k_out + seq * p.kv_dim + r; }
    else { uint64_t r = row - p.q_dim - p.kv_dim; q_row = qv + r * p.dim; sc = sv[r]; dst = v_out + seq * p.kv_dim + r; }
    float acc = 0.0f;
    if ((p.dim & 15u) == 0u) {
        uint64_t k16 = p.dim >> 4;
        device const float4* x4 = (device const float4*)x_row;
        device const char4* q4 = (device const char4*)q_row;
        for (uint64_t i = lane; i < k16; i += 32u) {
            uint64_t j = i << 2;
            acc += dot(x4[j], float4(q4[j])) + dot(x4[j + 1u], float4(q4[j + 1u]))
                 + dot(x4[j + 2u], float4(q4[j + 2u])) + dot(x4[j + 3u], float4(q4[j + 3u]));
        }
    } else if ((p.dim & 3u) == 0u) {
        uint64_t k4 = p.dim >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const char4* q4 = (device const char4*)q_row;
        for (uint64_t i = lane; i < k4; i += 32u) acc += dot(x4[i], float4(q4[i]));
    } else {
        for (uint64_t i = lane; i < p.dim; i += 32u) acc += x_row[i] * (float)q_row[i];
    }
    float total = simd_sum(acc) * sc;
    if (lane == 0u) *dst = total;
}

kernel void mt_kv_qkv_q4(
    device const float* x [[buffer(0)]],
    device const uchar* pq [[buffer(1)]], device const half* sq [[buffer(2)]], device const half* zq [[buffer(3)]],
    device const uchar* pk [[buffer(4)]], device const half* sk [[buffer(5)]], device const half* zk [[buffer(6)]],
    device const uchar* pv [[buffer(7)]], device const half* sv [[buffer(8)]], device const half* zv [[buffer(9)]],
    device float* q_out [[buffer(10)]],
    device float* k_out [[buffer(11)]],
    device float* v_out [[buffer(12)]],
    constant KvQkvParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 4u;
    uint64_t seq = (uint64_t)tgid.y;
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total_n) return;
    uint64_t packed_cols = p.dim >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.dim >> g_shift) : (p.dim / p.group_size);
    device const float* x_row = x + seq * p.dim;
    device const uchar* p_row[4];
    device const half* s_row[4];
    device const half* z_row[4];
    device float* dst[4];
    bool has[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint64_t row = row0 + i;
        has[i] = (row < total_n);
        if (!has[i]) { p_row[i] = pq; s_row[i] = sq; z_row[i] = zq; dst[i] = q_out; continue; }
        if (row < p.q_dim) { p_row[i] = pq + row * packed_cols; s_row[i] = sq + row * groups_per_row; z_row[i] = zq + row * groups_per_row; dst[i] = q_out + seq * p.q_dim + row; }
        else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; p_row[i] = pk + r * packed_cols; s_row[i] = sk + r * groups_per_row; z_row[i] = zk + r * groups_per_row; dst[i] = k_out + seq * p.kv_dim + r; }
        else { uint64_t r = row - p.q_dim - p.kv_dim; p_row[i] = pv + r * packed_cols; s_row[i] = sv + r * groups_per_row; z_row[i] = zv + r * groups_per_row; dst[i] = v_out + seq * p.kv_dim + r; }
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if ((p.dim & 15u) == 0u && (gs32 & 15u) == 0u) {
        uint k16 = (uint)(p.dim >> 4);
        device const float4* x4 = (device const float4*)x_row;
        device const uint2* p80 = (device const uint2*)p_row[0];
        device const uint2* p81 = (device const uint2*)p_row[1];
        device const uint2* p82 = (device const uint2*)p_row[2];
        device const uint2* p83 = (device const uint2*)p_row[3];
        for (uint i = lane; i < k16; i += 32u) {
            uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
            uint j = i << 2;
            float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
            float4 s4 = xv0 + xv1 + xv2 + xv3;
            float sx = s4.x + s4.y + s4.z + s4.w;
            acc0 += (float)s_row[0][g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + (float)z_row[0][g] * sx;
            if (has[1]) acc1 += (float)s_row[1][g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p81[i]) + (float)z_row[1][g] * sx;
            if (has[2]) acc2 += (float)s_row[2][g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p82[i]) + (float)z_row[2][g] * sx;
            if (has[3]) acc3 += (float)s_row[3][g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p83[i]) + (float)z_row[3][g] * sx;
        }
    } else if ((p.dim & 7u) == 0u && (gs32 & 7u) == 0u) {
        uint k8 = (uint)(p.dim >> 3);
        device const float4* x4 = (device const float4*)x_row;
        device const uchar4* p40 = (device const uchar4*)p_row[0];
        device const uchar4* p41 = (device const uchar4*)p_row[1];
        device const uchar4* p42 = (device const uchar4*)p_row[2];
        device const uchar4* p43 = (device const uchar4*)p_row[3];
        for (uint i = lane; i < k8; i += 32u) {
            uint g = pow2 ? ((i << 3) >> g_shift) : ((i << 3) / gs32);
            float4 xv0 = x4[i * 2u], xv1 = x4[i * 2u + 1u];
            float4 s4 = xv0 + xv1;
            float sx = s4.x + s4.y + s4.z + s4.w;
            uchar4 b0 = p40[i];
            acc0 += (float)s_row[0][g] * (dot(xv0, float4((float)(b0.x & 0xFu), (float)(b0.x >> 4), (float)(b0.y & 0xFu), (float)(b0.y >> 4))) + dot(xv1, float4((float)(b0.z & 0xFu), (float)(b0.z >> 4), (float)(b0.w & 0xFu), (float)(b0.w >> 4)))) + (float)z_row[0][g] * sx;
            if (has[1]) { uchar4 b = p41[i]; acc1 += (float)s_row[1][g] * (dot(xv0, float4((float)(b.x & 0xFu), (float)(b.x >> 4), (float)(b.y & 0xFu), (float)(b.y >> 4))) + dot(xv1, float4((float)(b.z & 0xFu), (float)(b.z >> 4), (float)(b.w & 0xFu), (float)(b.w >> 4)))) + (float)z_row[1][g] * sx; }
            if (has[2]) { uchar4 b = p42[i]; acc2 += (float)s_row[2][g] * (dot(xv0, float4((float)(b.x & 0xFu), (float)(b.x >> 4), (float)(b.y & 0xFu), (float)(b.y >> 4))) + dot(xv1, float4((float)(b.z & 0xFu), (float)(b.z >> 4), (float)(b.w & 0xFu), (float)(b.w >> 4)))) + (float)z_row[2][g] * sx; }
            if (has[3]) { uchar4 b = p43[i]; acc3 += (float)s_row[3][g] * (dot(xv0, float4((float)(b.x & 0xFu), (float)(b.x >> 4), (float)(b.y & 0xFu), (float)(b.y >> 4))) + dot(xv1, float4((float)(b.z & 0xFu), (float)(b.z >> 4), (float)(b.w & 0xFu), (float)(b.w >> 4)))) + (float)z_row[3][g] * sx; }
        }
    } else {
        for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
            uint64_t col = pair << 1;
            uint64_t g = pow2 ? (col >> g_shift) : (col / p.group_size);
            float x0 = x_row[col], x1 = x_row[col + 1u];
            uchar b0 = p_row[0][pair];
            acc0 += x0 * ((float)(b0 & 0xFu) * (float)s_row[0][g] + (float)z_row[0][g]) + x1 * ((float)(b0 >> 4) * (float)s_row[0][g] + (float)z_row[0][g]);
            if (has[1]) { uchar b = p_row[1][pair]; acc1 += x0 * ((float)(b & 0xFu) * (float)s_row[1][g] + (float)z_row[1][g]) + x1 * ((float)(b >> 4) * (float)s_row[1][g] + (float)z_row[1][g]); }
            if (has[2]) { uchar b = p_row[2][pair]; acc2 += x0 * ((float)(b & 0xFu) * (float)s_row[2][g] + (float)z_row[2][g]) + x1 * ((float)(b >> 4) * (float)s_row[2][g] + (float)z_row[2][g]); }
            if (has[3]) { uchar b = p_row[3][pair]; acc3 += x0 * ((float)(b & 0xFu) * (float)s_row[3][g] + (float)z_row[3][g]) + x1 * ((float)(b >> 4) * (float)s_row[3][g] + (float)z_row[3][g]); }
        }
    }
    float t0 = simd_sum(acc0);
    float t1 = has[1] ? simd_sum(acc1) : 0.0f;
    float t2 = has[2] ? simd_sum(acc2) : 0.0f;
    float t3 = has[3] ? simd_sum(acc3) : 0.0f;
    if (lane == 0u) {
        *dst[0] = t0;
        if (has[1]) *dst[1] = t1;
        if (has[2]) *dst[2] = t2;
        if (has[3]) *dst[3] = t3;
    }
}

struct KvSwigluParams { uint64_t hidden; uint64_t dim; uint64_t group_size; };

kernel void mt_kv_swiglu_gemv_f32(
    device const float* x [[buffer(0)]],
    device const float* wg [[buffer(1)]],
    device const float* wu [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSwigluParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row = (uint64_t)tgid.x * 4u + (uint64_t)sg;
    uint64_t seq = (uint64_t)tgid.y;
    if (row >= p.hidden) return;
    device const float* x_row = x + seq * p.dim;
    device const float* g_row = wg + row * p.dim;
    device const float* u_row = wu + row * p.dim;
    float ga = 0.0f, ua = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint64_t k4 = p.dim >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const float4* g4 = (device const float4*)g_row;
        device const float4* u4 = (device const float4*)u_row;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            ga += dot(xv, g4[i]);
            ua += dot(xv, u4[i]);
        }
    } else {
        for (uint64_t i = lane; i < p.dim; i += 32u) {
            float xv = x_row[i];
            ga += xv * g_row[i];
            ua += xv * u_row[i];
        }
    }
    float g_val = simd_sum(ga);
    float u_val = simd_sum(ua);
    if (lane == 0u) out[seq * p.hidden + row] = (g_val / (1.0f + exp(-g_val))) * u_val;
}

kernel void mt_kv_swiglu_gemv_f16w(
    device const float* x [[buffer(0)]],
    device const half* wg [[buffer(1)]],
    device const half* wu [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant KvSwigluParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // K-split across 4 simdgroups, 2 output rows/TG (4 weight rows), uint4 (half8) loads.
    threadgroup float sm_g[4][2];
    threadgroup float sm_u[4][2];
    uint64_t row0 = (uint64_t)tgid.x * 2u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.hidden) return;
    bool has1 = (row0 + 1u < p.hidden);
    device const float* x_row = x + seq * p.dim;
    device const half* g_row0 = wg + row0 * p.dim;
    device const half* u_row0 = wu + row0 * p.dim;
    device const half* g_row1 = has1 ? (wg + (row0 + 1u) * p.dim) : g_row0;
    device const half* u_row1 = has1 ? (wu + (row0 + 1u) * p.dim) : u_row0;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    if ((p.dim & 7u) == 0u) {
        uint64_t k8 = p.dim >> 3;
        device const float4* x4 = (device const float4*)x_row;
        device const uint4* g80 = (device const uint4*)g_row0;
        device const uint4* u80 = (device const uint4*)u_row0;
        device const uint4* g81 = (device const uint4*)g_row1;
        device const uint4* u81 = (device const uint4*)u_row1;
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < k8; i += 128u) {
            float4 xv0 = x4[i * 2u], xv1 = x4[i * 2u + 1u];
            uint4 gr0 = g80[i], ur0 = u80[i];
            ga0 += dot(xv0, float4(as_type<half4>(gr0.xy))) + dot(xv1, float4(as_type<half4>(gr0.zw)));
            ua0 += dot(xv0, float4(as_type<half4>(ur0.xy))) + dot(xv1, float4(as_type<half4>(ur0.zw)));
            if (has1) {
                uint4 gr1 = g81[i], ur1 = u81[i];
                ga1 += dot(xv0, float4(as_type<half4>(gr1.xy))) + dot(xv1, float4(as_type<half4>(gr1.zw)));
                ua1 += dot(xv0, float4(as_type<half4>(ur1.xy))) + dot(xv1, float4(as_type<half4>(ur1.zw)));
            }
        }
    } else {
        for (uint64_t i = (uint64_t)sg * 32u + lane; i < p.dim; i += 128u) {
            float xv = x_row[i];
            ga0 += xv * (float)g_row0[i]; ua0 += xv * (float)u_row0[i];
            if (has1) { ga1 += xv * (float)g_row1[i]; ua1 += xv * (float)u_row1[i]; }
        }
    }
    float g0 = simd_sum(ga0), u0 = simd_sum(ua0);
    float g1 = has1 ? simd_sum(ga1) : 0.0f, u1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0u) {
        sm_g[sg][0] = g0; sm_u[sg][0] = u0;
        sm_g[sg][1] = g1; sm_u[sg][1] = u1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        if (lane == 0u) {
            float gv = sm_g[0][0] + sm_g[1][0] + sm_g[2][0] + sm_g[3][0];
            float uv = sm_u[0][0] + sm_u[1][0] + sm_u[2][0] + sm_u[3][0];
            out[seq * p.hidden + row0] = (gv / (1.0f + exp(-gv))) * uv;
        } else if (lane == 1u && has1) {
            float gv = sm_g[0][1] + sm_g[1][1] + sm_g[2][1] + sm_g[3][1];
            float uv = sm_u[0][1] + sm_u[1][1] + sm_u[2][1] + sm_u[3][1];
            out[seq * p.hidden + row0 + 1u] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

kernel void mt_kv_swiglu_gemv_q8(
    device const float* x [[buffer(0)]],
    device const char* qg [[buffer(1)]], device const float* sg_arr [[buffer(2)]],
    device const char* qu [[buffer(3)]], device const float* su_arr [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant KvSwigluParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.hidden) return;
    bool has1 = (row0 + 1u < p.hidden);
    device const float* x_row = x + seq * p.dim;
    device const char* g_row0 = qg + row0 * p.dim;
    device const char* u_row0 = qu + row0 * p.dim;
    device const char* g_row1 = has1 ? (qg + (row0 + 1u) * p.dim) : g_row0;
    device const char* u_row1 = has1 ? (qu + (row0 + 1u) * p.dim) : u_row0;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    if ((p.dim & 15u) == 0u) {
        uint64_t k16 = p.dim >> 4;
        device const float4* x4 = (device const float4*)x_row;
        device const char4* g40 = (device const char4*)g_row0;
        device const char4* u40 = (device const char4*)u_row0;
        device const char4* g41 = (device const char4*)g_row1;
        device const char4* u41 = (device const char4*)u_row1;
        for (uint64_t i = lane; i < k16; i += 32u) {
            uint64_t j = i << 2;
            float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
            ga0 += dot(xv0, float4(g40[j])) + dot(xv1, float4(g40[j + 1u])) + dot(xv2, float4(g40[j + 2u])) + dot(xv3, float4(g40[j + 3u]));
            ua0 += dot(xv0, float4(u40[j])) + dot(xv1, float4(u40[j + 1u])) + dot(xv2, float4(u40[j + 2u])) + dot(xv3, float4(u40[j + 3u]));
            if (has1) {
                ga1 += dot(xv0, float4(g41[j])) + dot(xv1, float4(g41[j + 1u])) + dot(xv2, float4(g41[j + 2u])) + dot(xv3, float4(g41[j + 3u]));
                ua1 += dot(xv0, float4(u41[j])) + dot(xv1, float4(u41[j + 1u])) + dot(xv2, float4(u41[j + 2u])) + dot(xv3, float4(u41[j + 3u]));
            }
        }
    } else if ((p.dim & 3u) == 0u) {
        uint64_t k4 = p.dim >> 2;
        device const float4* x4 = (device const float4*)x_row;
        device const char4* g40 = (device const char4*)g_row0;
        device const char4* u40 = (device const char4*)u_row0;
        device const char4* g41 = (device const char4*)g_row1;
        device const char4* u41 = (device const char4*)u_row1;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            ga0 += dot(xv, float4(g40[i])); ua0 += dot(xv, float4(u40[i]));
            if (has1) { ga1 += dot(xv, float4(g41[i])); ua1 += dot(xv, float4(u41[i])); }
        }
    } else {
        for (uint64_t i = lane; i < p.dim; i += 32u) {
            float xv = x_row[i];
            ga0 += xv * (float)g_row0[i]; ua0 += xv * (float)u_row0[i];
            if (has1) { ga1 += xv * (float)g_row1[i]; ua1 += xv * (float)u_row1[i]; }
        }
    }
    float g0 = simd_sum(ga0) * sg_arr[row0];
    float u0 = simd_sum(ua0) * su_arr[row0];
    float g1 = has1 ? (simd_sum(ga1) * sg_arr[row0 + 1u]) : 0.0f;
    float u1 = has1 ? (simd_sum(ua1) * su_arr[row0 + 1u]) : 0.0f;
    if (lane == 0u) {
        out[seq * p.hidden + row0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) out[seq * p.hidden + row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

kernel void mt_kv_swiglu_gemv_q4(
    device const float* x [[buffer(0)]],
    device const uchar* pg [[buffer(1)]], device const half* sg_arr [[buffer(2)]], device const half* zg_arr [[buffer(3)]],
    device const uchar* pu [[buffer(4)]], device const half* su_arr [[buffer(5)]], device const half* zu_arr [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant KvSwigluParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // 2 output rows/sg (4 weight rows/sg, matching q4_r4_sg4 147.5 GB/s sweet spot).
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    uint64_t seq = (uint64_t)tgid.y;
    if (row0 >= p.hidden) return;
    bool has1 = (row0 + 1u < p.hidden);
    uint64_t packed_cols = p.dim >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.dim >> g_shift) : (p.dim / p.group_size);
    device const float* x_row = x + seq * p.dim;
    device const uchar* pg_row0 = pg + row0 * packed_cols;
    device const uchar* pu_row0 = pu + row0 * packed_cols;
    device const half* sg_row0 = sg_arr + row0 * groups_per_row;
    device const half* zg_row0 = zg_arr + row0 * groups_per_row;
    device const half* su_row0 = su_arr + row0 * groups_per_row;
    device const half* zu_row0 = zu_arr + row0 * groups_per_row;
    if (has1 && (p.dim & 15u) == 0u && (gs32 & 15u) == 0u) {
        uint k16 = (uint)(p.dim >> 4);
        device const float4* x4 = (device const float4*)x_row;
        device const uint2* pg80 = (device const uint2*)pg_row0;
        device const uint2* pg81 = pg80 + k16;
        device const uint2* pu80 = (device const uint2*)pu_row0;
        device const uint2* pu81 = pu80 + k16;
        device const half* sg1 = sg_row0 + groups_per_row;
        device const half* zg1 = zg_row0 + groups_per_row;
        device const half* su1 = su_row0 + groups_per_row;
        device const half* zu1 = zu_row0 + groups_per_row;
        float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
        for (uint i = lane; i < k16; i += 32u) {
            uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
            uint j = i << 2;
            float4 xv0 = x4[j], xv1 = x4[j + 1u], xv2 = x4[j + 2u], xv3 = x4[j + 3u];
            float4 s4 = xv0 + xv1 + xv2 + xv3;
            float sx = s4.x + s4.y + s4.z + s4.w;
            ga0 += (float)sg_row0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pg80[i]) + (float)zg_row0[g] * sx;
            ua0 += (float)su_row0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pu80[i]) + (float)zu_row0[g] * sx;
            ga1 += (float)sg1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pg81[i]) + (float)zg1[g] * sx;
            ua1 += (float)su1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pu81[i]) + (float)zu1[g] * sx;
        }
        float g0 = simd_sum(ga0), u0 = simd_sum(ua0);
        float g1 = simd_sum(ga1), u1 = simd_sum(ua1);
        if (lane == 0u) {
            uint64_t base = seq * p.hidden + row0;
            out[base] = (g0 / (1.0f + exp(-g0))) * u0;
            out[base + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
        }
        return;
    }
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
        uint64_t col = pair << 1;
        uint64_t g = pow2 ? (col >> g_shift) : (col / p.group_size);
        float x0 = x_row[col], x1 = x_row[col + 1u];
        uchar bg0 = pg_row0[pair], bu0 = pu_row0[pair];
        ga0 += x0 * ((float)(bg0 & 0xFu) * (float)sg_row0[g] + (float)zg_row0[g]) + x1 * ((float)(bg0 >> 4) * (float)sg_row0[g] + (float)zg_row0[g]);
        ua0 += x0 * ((float)(bu0 & 0xFu) * (float)su_row0[g] + (float)zu_row0[g]) + x1 * ((float)(bu0 >> 4) * (float)su_row0[g] + (float)zu_row0[g]);
        if (has1) {
            uchar bg = pg_row0[packed_cols + pair], bu = pu_row0[packed_cols + pair];
            ga1 += x0 * ((float)(bg & 0xFu) * (float)sg_row0[groups_per_row + g] + (float)zg_row0[groups_per_row + g]) + x1 * ((float)(bg >> 4) * (float)sg_row0[groups_per_row + g] + (float)zg_row0[groups_per_row + g]);
            ua1 += x0 * ((float)(bu & 0xFu) * (float)su_row0[groups_per_row + g] + (float)zu_row0[groups_per_row + g]) + x1 * ((float)(bu >> 4) * (float)su_row0[groups_per_row + g] + (float)zu_row0[groups_per_row + g]);
        }
    }
    float g0 = simd_sum(ga0), u0 = simd_sum(ua0);
    float g1 = has1 ? simd_sum(ga1) : 0.0f, u1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0u) {
        uint64_t base = seq * p.hidden + row0;
        out[base] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) out[base + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

struct KvPrefillParams { uint64_t seq_q; uint64_t n; uint64_t k; uint64_t group_size; int32_t add_to_out; };

// Hardware simdgroup_float8x8 32x32x32 shared-memory tiled prefill GEMM (32x weight reuse).
#define MT_PREFILL_BODY(LOAD_W_CODE) \
    threadgroup float smA[32][36]; \
    threadgroup float smB[32][36]; \
    uint64_t n0 = (uint64_t)tgid.x * 32u; \
    uint64_t t0 = (uint64_t)tgid.y * 32u; \
    uint sg_m = (sg >> 1) * 16u; \
    uint sg_n = (sg & 1u) * 16u; \
    uint lr = tid >> 2; \
    uint lc = (tid & 3u) << 3; \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    for (uint64_t kb = 0u; kb < p.k; kb += 32u) { \
        uint64_t tr = t0 + lr; \
        if (tr < p.seq_q) { \
            device const float* xr = x + tr * p.k + kb + lc; \
            for (uint j = 0u; j < 8u; ++j) smA[lr][lc + j] = (kb + lc + j < p.k) ? xr[j] : 0.0f; \
        } else { \
            for (uint j = 0u; j < 8u; ++j) smA[lr][lc + j] = 0.0f; \
        } \
        uint64_t nr = n0 + lr; \
        if (nr < p.n) { \
            LOAD_W_CODE \
        } else { \
            for (uint j = 0u; j < 8u; ++j) smB[lc + j][lr] = 0.0f; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_float8x8 a0, a1, b0, b1; \
            simdgroup_load(a0, &smA[sg_m][kk], 36u); \
            simdgroup_load(a1, &smA[sg_m + 8u][kk], 36u); \
            simdgroup_load(b0, &smB[kk][sg_n], 36u); \
            simdgroup_load(b1, &smB[kk][sg_n + 8u], 36u); \
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00); \
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01); \
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10); \
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    simdgroup_store(acc00, &smA[sg_m][sg_n], 36u); \
    simdgroup_store(acc01, &smA[sg_m][sg_n + 8u], 36u); \
    simdgroup_store(acc10, &smA[sg_m + 8u][sg_n], 36u); \
    simdgroup_store(acc11, &smA[sg_m + 8u][sg_n + 8u], 36u); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint64_t out_t = t0 + lr; \
    if (out_t < p.seq_q) { \
        device float* yr = y + out_t * p.n + n0 + lc; \
        for (uint j = 0u; j < 8u; ++j) { \
            if (n0 + lc + j < p.n) { \
                float v = smA[lr][lc + j]; \
                if (p.add_to_out != 0) yr[j] += v; else yr[j] = v; \
            } \
        } \
    }

kernel void mt_kv_prefill_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    MT_PREFILL_BODY(
        device const float* wr = w + nr * p.k + kb + lc;
        for (uint j = 0u; j < 8u; ++j) smB[lc + j][lr] = (kb + lc + j < p.k) ? wr[j] : 0.0f;
    )
}

// Hardware simdgroup_half8x8 -> simdgroup_float8x8 32x64x32 tiled prefill GEMM (transposed smB for contiguous half4 writes).
#define MT_PREFILL_HALF_BODY(LOAD_W_HALF_CODE) \
    threadgroup float sm_pool[2048]; \
    threadgroup half* smA = (threadgroup half*)sm_pool; \
    threadgroup half* smB = smA + 1280u; \
    uint64_t n0 = (uint64_t)tgid.x * 64u; \
    uint64_t t0 = (uint64_t)tgid.y * 32u; \
    uint sg_m = (sg >> 1) * 16u; \
    uint sg_n = (sg & 1u) * 32u; \
    uint lr = tid >> 2; \
    uint lc = (tid & 3u) << 3; \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    bool k_vec = ((p.k & 7u) == 0u); \
    for (uint64_t kb = 0u; kb < p.k; kb += 32u) { \
        uint64_t tr = t0 + lr; \
        threadgroup half* dstA = smA + lr * 40u + lc; \
        if (tr < p.seq_q) { \
            device const float* xr = x + tr * p.k + kb + lc; \
            if (k_vec && kb + lc + 8u <= p.k) { \
                device const float4* xr4 = (device const float4*)xr; \
                *((threadgroup half4*)dstA) = half4(xr4[0]); \
                *((threadgroup half4*)(dstA + 4u)) = half4(xr4[1]); \
            } else { \
                for (uint j = 0u; j < 8u; ++j) dstA[j] = (kb + lc + j < p.k) ? (half)xr[j] : 0.0h; \
            } \
        } else { \
            *((threadgroup half4*)dstA) = half4(0.0h); \
            *((threadgroup half4*)(dstA + 4u)) = half4(0.0h); \
        } \
        for (uint half_n = 0u; half_n < 64u; half_n += 32u) { \
            uint blr = half_n + lr; \
            uint64_t nr = n0 + blr; \
            threadgroup half* dstB = smB + blr * 40u + lc; \
            if (nr < p.n) { \
                LOAD_W_HALF_CODE \
            } else { \
                *((threadgroup half4*)dstB) = half4(0.0h); \
                *((threadgroup half4*)(dstB + 4u)) = half4(0.0h); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3; \
            simdgroup_load(a0, smA + sg_m * 40u + kk, 40u); \
            simdgroup_load(a1, smA + (sg_m + 8u) * 40u + kk, 40u); \
            simdgroup_load(b0, smB + (sg_n + 0u) * 40u + kk, 40u, ulong2(0u, 0u), true); \
            simdgroup_load(b1, smB + (sg_n + 8u) * 40u + kk, 40u, ulong2(0u, 0u), true); \
            simdgroup_load(b2, smB + (sg_n + 16u) * 40u + kk, 40u, ulong2(0u, 0u), true); \
            simdgroup_load(b3, smB + (sg_n + 24u) * 40u + kk, 40u, ulong2(0u, 0u), true); \
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00); \
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01); \
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02); \
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03); \
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10); \
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11); \
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12); \
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (p.add_to_out == 0 && (n0 + 64u <= p.n) && (t0 + 32u <= p.seq_q)) { \
        device float* yb0 = y + (t0 + sg_m) * p.n + n0 + sg_n; \
        device float* yb1 = yb0 + 8u * p.n; \
        simdgroup_store(acc00, yb0 + 0u, p.n); \
        simdgroup_store(acc01, yb0 + 8u, p.n); \
        simdgroup_store(acc02, yb0 + 16u, p.n); \
        simdgroup_store(acc03, yb0 + 24u, p.n); \
        simdgroup_store(acc10, yb1 + 0u, p.n); \
        simdgroup_store(acc11, yb1 + 8u, p.n); \
        simdgroup_store(acc12, yb1 + 16u, p.n); \
        simdgroup_store(acc13, yb1 + 24u, p.n); \
        return; \
    } \
    simdgroup_store(acc00, sm_pool + sg_m * 64u + sg_n + 0u, 64u); \
    simdgroup_store(acc01, sm_pool + sg_m * 64u + sg_n + 8u, 64u); \
    simdgroup_store(acc02, sm_pool + sg_m * 64u + sg_n + 16u, 64u); \
    simdgroup_store(acc03, sm_pool + sg_m * 64u + sg_n + 24u, 64u); \
    simdgroup_store(acc10, sm_pool + (sg_m + 8u) * 64u + sg_n + 0u, 64u); \
    simdgroup_store(acc11, sm_pool + (sg_m + 8u) * 64u + sg_n + 8u, 64u); \
    simdgroup_store(acc12, sm_pool + (sg_m + 8u) * 64u + sg_n + 16u, 64u); \
    simdgroup_store(acc13, sm_pool + (sg_m + 8u) * 64u + sg_n + 24u, 64u); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint or_base = tid >> 3; \
    uint oc = (tid & 7u) << 3; \
    for (uint r_off = 0u; r_off < 32u; r_off += 16u) { \
        uint rr = r_off + or_base; \
        uint64_t out_t = t0 + rr; \
        if (out_t < p.seq_q) { \
            device float* yr = y + out_t * p.n + n0 + oc; \
            threadgroup float* sr = sm_pool + rr * 64u + oc; \
            for (uint j = 0u; j < 8u; ++j) { \
                if (n0 + oc + j < p.n) { \
                    float v = sr[j]; \
                    if (p.add_to_out != 0) yr[j] += v; else yr[j] = v; \
                } \
            } \
        } \
    }

kernel void mt_kv_prefill_f16w(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    MT_PREFILL_HALF_BODY(
        device const half* wr = w + nr * p.k + kb + lc;
        if (k_vec && kb + lc + 8u <= p.k) {
            device const half4* wr4 = (device const half4*)wr;
            *((threadgroup half4*)dstB) = wr4[0];
            *((threadgroup half4*)(dstB + 4u)) = wr4[1];
        } else {
            for (uint j = 0u; j < 8u; ++j) dstB[j] = (kb + lc + j < p.k) ? wr[j] : 0.0h;
        }
    )
}

kernel void mt_kv_prefill_q8(
    device const float* x [[buffer(0)]],
    device const char* qdata [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant KvPrefillParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    MT_PREFILL_HALF_BODY(
        device const char* qr = qdata + nr * p.k + kb + lc;
        float sc = scales[nr];
        if (k_vec && kb + lc + 8u <= p.k) {
            device const char4* qr4 = (device const char4*)qr;
            *((threadgroup half4*)dstB) = half4(float4(qr4[0]) * sc);
            *((threadgroup half4*)(dstB + 4u)) = half4(float4(qr4[1]) * sc);
        } else {
            for (uint j = 0u; j < 8u; ++j) dstB[j] = (kb + lc + j < p.k) ? (half)((float)qr[j] * sc) : 0.0h;
        }
    )
}

kernel void mt_kv_prefill_q4(
    device const float* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* zeros [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant KvPrefillParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t packed_cols = p.k >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.k >> g_shift) : (p.k / p.group_size);
    bool fast_q4 = ((p.k & 7u) == 0u) && ((gs32 & 7u) == 0u);
    MT_PREFILL_HALF_BODY(
        device const uchar* pr = packed + nr * packed_cols;
        device const half* sr = scales + nr * groups_per_row;
        device const half* zr = zeros + nr * groups_per_row;
        if (fast_q4 && kb + lc + 8u <= p.k) {
            uint64_t col = kb + lc;
            uint64_t g = pow2 ? (col >> g_shift) : (col / p.group_size);
            float sc = (float)sr[g];
            float zv = (float)zr[g];
            uchar4 bv = *((device const uchar4*)(pr + (col >> 1)));
            *((threadgroup half4*)dstB) = half4(float4((float)(bv.x & 0xFu), (float)(bv.x >> 4), (float)(bv.y & 0xFu), (float)(bv.y >> 4)) * sc + zv);
            *((threadgroup half4*)(dstB + 4u)) = half4(float4((float)(bv.z & 0xFu), (float)(bv.z >> 4), (float)(bv.w & 0xFu), (float)(bv.w >> 4)) * sc + zv);
        } else {
            for (uint j = 0u; j < 8u; j += 2u) {
                uint64_t col = kb + lc + j;
                if (col + 1u < p.k) {
                    uint64_t g = pow2 ? (col >> g_shift) : (col / p.group_size);
                    float sc = (float)sr[g];
                    float zv = (float)zr[g];
                    uchar bv = pr[col >> 1];
                    dstB[j] = (half)((float)(bv & 0xFu) * sc + zv);
                    dstB[j + 1u] = (half)((float)(bv >> 4) * sc + zv);
                } else {
                    dstB[j] = 0.0h;
                    dstB[j + 1u] = 0.0h;
                }
            }
        }
    )
}

struct KvGemvRmsParams { uint64_t n; uint64_t k; float eps; int32_t add_to_out; };
struct KvQkvRmsParams { uint64_t dim; uint64_t q_dim; uint64_t kv_dim; uint64_t group_size; float eps; uint32_t _pad; };
struct KvSwigluRmsParams { uint64_t hidden; uint64_t dim; uint64_t group_size; float eps; uint32_t _pad; };

static inline void mt_kv_load_rms_sh_x(
    device const float* x,
    device const float* rms_w,
    threadgroup float4* sh_x,
    threadgroup float* rms_sm,
    uint64_t dim,
    float eps,
    uint tid,
    uint lane,
    uint sg
) {
    uint dim4 = (uint)(dim >> 2);
    device const float4* x4 = (device const float4*)x;
    device const float4* w4 = (device const float4*)rms_w;
    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 128u) {
        float4 v = x4[i];
        sh_x[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) rms_sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((rms_sm[0] + rms_sm[1] + rms_sm[2] + rms_sm[3]) / (float)dim + eps);
    for (uint i = tid; i < dim4; i += 128u) {
        sh_x[i] = sh_x[i] * inv * w4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void mt_kv_gemv_q8_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const char* qdata [[buffer(2)]],
    device const float* scales [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant KvGemvRmsParams& p [[buffer(5)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= p.n) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.k, p.eps, tid, lane, sg);
    if (row0 >= p.n) return;
    bool has1 = (row0 + 1u < p.n);
    uint64_t k4 = p.k >> 2;
    device const char4* q40 = (device const char4*)(qdata + row0 * p.k);
    device const char4* q41 = has1 ? (q40 + k4) : q40;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint64_t i = lane; i < k4; i += 32u) {
        float4 xv = sh_x[i];
        acc0 += dot(xv, float4(q40[i]));
        if (has1) acc1 += dot(xv, float4(q41[i]));
    }
    float s0 = simd_sum(acc0) * scales[row0];
    float s1 = has1 ? (simd_sum(acc1) * scales[row0 + 1u]) : 0.0f;
    if (lane == 0u) {
        if (p.add_to_out != 0) {
            y[row0] += s0;
            if (has1) y[row0 + 1u] += s1;
        } else {
            y[row0] = s0;
            if (has1) y[row0 + 1u] = s1;
        }
    }
}

kernel void mt_kv_qkv_q8_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const char* wq [[buffer(2)]], device const float* sq [[buffer(3)]],
    device const char* wk [[buffer(4)]], device const float* sk [[buffer(5)]],
    device const char* wv [[buffer(6)]], device const float* sv [[buffer(7)]],
    device float* q_out [[buffer(8)]],
    device float* k_out [[buffer(9)]],
    device float* v_out [[buffer(10)]],
    constant KvQkvRmsParams& p [[buffer(11)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= total_n) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= total_n) return;
    device const char* w_row[2];
    float sc[2];
    device float* dst[2];
    bool has1 = (row0 + 1u < total_n);
    for (uint i = 0u; i < 2u; ++i) {
        uint64_t row = row0 + i;
        if (row >= total_n) { w_row[i] = wq; sc[i] = 0.0f; dst[i] = q_out; continue; }
        if (row < p.q_dim) { w_row[i] = wq + row * p.dim; sc[i] = sq[row]; dst[i] = q_out + row; }
        else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; w_row[i] = wk + r * p.dim; sc[i] = sk[r]; dst[i] = k_out + r; }
        else { uint64_t r = row - p.q_dim - p.kv_dim; w_row[i] = wv + r * p.dim; sc[i] = sv[r]; dst[i] = v_out + r; }
    }
    uint64_t k4 = p.dim >> 2;
    device const char4* q40 = (device const char4*)w_row[0];
    device const char4* q41 = (device const char4*)w_row[1];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint64_t i = lane; i < k4; i += 32u) {
        float4 xv = sh_x[i];
        acc0 += dot(xv, float4(q40[i]));
        if (has1) acc1 += dot(xv, float4(q41[i]));
    }
    float t0 = simd_sum(acc0) * sc[0];
    float t1 = has1 ? (simd_sum(acc1) * sc[1]) : 0.0f;
    if (lane == 0u) {
        *dst[0] = t0;
        if (has1) *dst[1] = t1;
    }
}

kernel void mt_kv_gemv_f16w_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant KvGemvRmsParams& p [[buffer(4)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= p.n) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.k, p.eps, tid, lane, sg);
    if (row0 >= p.n) return;
    bool has1 = (row0 + 1u < p.n);
    uint64_t k8 = p.k >> 3;
    device const uint4* w80 = (device const uint4*)(w + row0 * p.k);
    device const uint4* w81 = has1 ? (w80 + k8) : w80;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint64_t i = lane; i < k8; i += 32u) {
        float4 xv0 = sh_x[i * 2u], xv1 = sh_x[i * 2u + 1u];
        uint4 r0 = w80[i];
        acc0 += dot(xv0, float4(as_type<half4>(r0.xy))) + dot(xv1, float4(as_type<half4>(r0.zw)));
        if (has1) {
            uint4 r1 = w81[i];
            acc1 += dot(xv0, float4(as_type<half4>(r1.xy))) + dot(xv1, float4(as_type<half4>(r1.zw)));
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        if (p.add_to_out != 0) {
            y[row0] += s0;
            if (has1) y[row0 + 1u] += s1;
        } else {
            y[row0] = s0;
            if (has1) y[row0 + 1u] = s1;
        }
    }
}

kernel void mt_kv_qkv_f16w_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const half* wq [[buffer(2)]],
    device const half* wk [[buffer(3)]],
    device const half* wv [[buffer(4)]],
    device float* q_out [[buffer(5)]],
    device float* k_out [[buffer(6)]],
    device float* v_out [[buffer(7)]],
    constant KvQkvRmsParams& p [[buffer(8)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= total_n) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= total_n) return;
    device const half* w_row[2];
    device float* dst[2];
    bool has1 = (row0 + 1u < total_n);
    for (uint i = 0u; i < 2u; ++i) {
        uint64_t row = row0 + i;
        if (row >= total_n) { w_row[i] = wq; dst[i] = q_out; continue; }
        if (row < p.q_dim) { w_row[i] = wq + row * p.dim; dst[i] = q_out + row; }
        else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; w_row[i] = wk + r * p.dim; dst[i] = k_out + r; }
        else { uint64_t r = row - p.q_dim - p.kv_dim; w_row[i] = wv + r * p.dim; dst[i] = v_out + r; }
    }
    uint64_t k8 = p.dim >> 3;
    device const uint4* w80 = (device const uint4*)w_row[0];
    device const uint4* w81 = (device const uint4*)w_row[1];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint64_t i = lane; i < k8; i += 32u) {
        float4 xv0 = sh_x[i * 2u], xv1 = sh_x[i * 2u + 1u];
        uint4 r0 = w80[i];
        acc0 += dot(xv0, float4(as_type<half4>(r0.xy))) + dot(xv1, float4(as_type<half4>(r0.zw)));
        if (has1) {
            uint4 r1 = w81[i];
            acc1 += dot(xv0, float4(as_type<half4>(r1.xy))) + dot(xv1, float4(as_type<half4>(r1.zw)));
        }
    }
    float t0 = simd_sum(acc0);
    float t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        *dst[0] = t0;
        if (has1) *dst[1] = t1;
    }
}

kernel void mt_kv_swiglu_gemv_f16w_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const half* wg [[buffer(2)]],
    device const half* wu [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant KvSwigluRmsParams& p [[buffer(5)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= p.hidden) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= p.hidden) return;
    bool has1 = (row0 + 1u < p.hidden);
    uint64_t k8 = p.dim >> 3;
    device const uint4* g80 = (device const uint4*)(wg + row0 * p.dim);
    device const uint4* u80 = (device const uint4*)(wu + row0 * p.dim);
    device const uint4* g81 = has1 ? (g80 + k8) : g80;
    device const uint4* u81 = has1 ? (u80 + k8) : u80;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint64_t i = lane; i < k8; i += 32u) {
        float4 xv0 = sh_x[i * 2u], xv1 = sh_x[i * 2u + 1u];
        uint4 gr0 = g80[i], ur0 = u80[i];
        ga0 += dot(xv0, float4(as_type<half4>(gr0.xy))) + dot(xv1, float4(as_type<half4>(gr0.zw)));
        ua0 += dot(xv0, float4(as_type<half4>(ur0.xy))) + dot(xv1, float4(as_type<half4>(ur0.zw)));
        if (has1) {
            uint4 gr1 = g81[i], ur1 = u81[i];
            ga1 += dot(xv0, float4(as_type<half4>(gr1.xy))) + dot(xv1, float4(as_type<half4>(gr1.zw)));
            ua1 += dot(xv0, float4(as_type<half4>(ur1.xy))) + dot(xv1, float4(as_type<half4>(ur1.zw)));
        }
    }
    float g0 = simd_sum(ga0), u0 = simd_sum(ua0);
    float g1 = has1 ? simd_sum(ga1) : 0.0f, u1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0u) {
        out[row0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) out[row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

kernel void mt_kv_qkv_q4_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const uchar* pq [[buffer(2)]], device const half* sq [[buffer(3)]], device const half* zq [[buffer(4)]],
    device const uchar* pk [[buffer(5)]], device const half* sk [[buffer(6)]], device const half* zk [[buffer(7)]],
    device const uchar* pv [[buffer(8)]], device const half* sv [[buffer(9)]], device const half* zv [[buffer(10)]],
    device float* q_out [[buffer(11)]],
    device float* k_out [[buffer(12)]],
    device float* v_out [[buffer(13)]],
    constant KvQkvRmsParams& p [[buffer(14)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    uint64_t total_n = p.q_dim + 2u * p.kv_dim;
    if ((uint64_t)tgid.x * 8u >= total_n) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= total_n) return;
    uint64_t packed_cols = p.dim >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.dim >> g_shift) : (p.dim / p.group_size);
    device const uchar* p_row[2];
    device const half* s_row[2];
    device const half* z_row[2];
    device float* dst[2];
    bool has[2];
    for (uint i = 0u; i < 2u; ++i) {
        uint64_t row = row0 + i;
        has[i] = (row < total_n);
        if (!has[i]) { p_row[i] = pq; s_row[i] = sq; z_row[i] = zq; dst[i] = q_out; continue; }
        if (row < p.q_dim) { p_row[i] = pq + row * packed_cols; s_row[i] = sq + row * groups_per_row; z_row[i] = zq + row * groups_per_row; dst[i] = q_out + row; }
        else if (row < p.q_dim + p.kv_dim) { uint64_t r = row - p.q_dim; p_row[i] = pk + r * packed_cols; s_row[i] = sk + r * groups_per_row; z_row[i] = zk + r * groups_per_row; dst[i] = k_out + r; }
        else { uint64_t r = row - p.q_dim - p.kv_dim; p_row[i] = pv + r * packed_cols; s_row[i] = sv + r * groups_per_row; z_row[i] = zv + r * groups_per_row; dst[i] = v_out + r; }
    }
    uint k16 = (uint)(p.dim >> 4);
    device const uint2* p80 = (device const uint2*)p_row[0];
    device const uint2* p81 = (device const uint2*)p_row[1];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
        uint j = i << 2;
        float4 xv0 = sh_x[j], xv1 = sh_x[j + 1u], xv2 = sh_x[j + 2u], xv3 = sh_x[j + 3u];
        float4 s4 = xv0 + xv1 + xv2 + xv3;
        float sx = s4.x + s4.y + s4.z + s4.w;
        acc0 += (float)s_row[0][g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + (float)z_row[0][g] * sx;
        if (has[1]) acc1 += (float)s_row[1][g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p81[i]) + (float)z_row[1][g] * sx;
    }
    float t0 = simd_sum(acc0);
    float t1 = has[1] ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        *dst[0] = t0;
        if (has[1]) *dst[1] = t1;
    }
}

kernel void mt_kv_gemv_q4_rms_h(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const uchar* packed [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const half* zeros [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant KvQkvRmsParams& p [[buffer(6)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= p.q_dim) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= p.q_dim) return;
    bool full2 = (row0 + 2u <= p.q_dim);
    uint64_t packed_cols = p.dim >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.dim >> g_shift) : (p.dim / p.group_size);
    uint k16 = (uint)(p.dim >> 4);
    device const uint2* p80 = (device const uint2*)(packed + row0 * packed_cols);
    device const half* s0 = scales + row0 * groups_per_row;
    device const half* z0 = zeros + row0 * groups_per_row;
    bool has1 = (row0 + 1u < p.q_dim);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (full2) {
        device const uint2* p81 = p80 + k16;
        device const half* s1 = s0 + groups_per_row;
        device const half* z1 = z0 + groups_per_row;
        for (uint i = lane; i < k16; i += 32u) {
            uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
            uint j = i << 2;
            float4 xv0 = sh_x[j], xv1 = sh_x[j + 1u], xv2 = sh_x[j + 2u], xv3 = sh_x[j + 3u];
            float4 s4 = xv0 + xv1 + xv2 + xv3;
            float sx = s4.x + s4.y + s4.z + s4.w;
            acc0 += (float)s0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + (float)z0[g] * sx;
            acc1 += (float)s1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p81[i]) + (float)z1[g] * sx;
        }
    } else {
        for (uint i = lane; i < k16; i += 32u) {
            uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
            uint j = i << 2;
            float4 xv0 = sh_x[j], xv1 = sh_x[j + 1u], xv2 = sh_x[j + 2u], xv3 = sh_x[j + 3u];
            float4 s4 = xv0 + xv1 + xv2 + xv3;
            float sx = s4.x + s4.y + s4.z + s4.w;
            acc0 += (float)s0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, p80[i]) + (float)z0[g] * sx;
        }
    }
    float t0 = simd_sum(acc0), t1 = has1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        y[row0] = t0;
        if (has1) y[row0 + 1u] = t1;
    }
}

kernel void mt_kv_swiglu_gemv_q8_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const char* qg [[buffer(2)]], device const float* sg_arr [[buffer(3)]],
    device const char* qu [[buffer(4)]], device const float* su_arr [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant KvSwigluRmsParams& p [[buffer(7)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= p.hidden) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= p.hidden) return;
    bool has1 = (row0 + 1u < p.hidden);
    uint64_t k4 = p.dim >> 2;
    device const char4* g40 = (device const char4*)(qg + row0 * p.dim);
    device const char4* u40 = (device const char4*)(qu + row0 * p.dim);
    device const char4* g41 = has1 ? (g40 + k4) : g40;
    device const char4* u41 = has1 ? (u40 + k4) : u40;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint64_t i = lane; i < k4; i += 32u) {
        float4 xv = sh_x[i];
        ga0 += dot(xv, float4(g40[i]));
        ua0 += dot(xv, float4(u40[i]));
        if (has1) { ga1 += dot(xv, float4(g41[i])); ua1 += dot(xv, float4(u41[i])); }
    }
    float g0 = simd_sum(ga0) * sg_arr[row0], u0 = simd_sum(ua0) * su_arr[row0];
    float g1 = has1 ? (simd_sum(ga1) * sg_arr[row0 + 1u]) : 0.0f;
    float u1 = has1 ? (simd_sum(ua1) * su_arr[row0 + 1u]) : 0.0f;
    if (lane == 0u) {
        out[row0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) out[row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

kernel void mt_kv_swiglu_gemv_q4_rms(
    device const float* x [[buffer(0)]],
    device const float* rms_w [[buffer(1)]],
    device const uchar* pg [[buffer(2)]], device const half* sg_arr [[buffer(3)]], device const half* zg_arr [[buffer(4)]],
    device const uchar* pu [[buffer(5)]], device const half* su_arr [[buffer(6)]], device const half* zu_arr [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant KvSwigluRmsParams& p [[buffer(9)]],
    threadgroup float4* sh_x [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float rms_sm[4];
    uint64_t row0 = ((uint64_t)tgid.x * 4u + (uint64_t)sg) * 2u;
    if ((uint64_t)tgid.x * 8u >= p.hidden) return;
    mt_kv_load_rms_sh_x(x, rms_w, sh_x, rms_sm, p.dim, p.eps, tid, lane, sg);
    if (row0 >= p.hidden) return;
    bool has1 = (row0 + 1u < p.hidden);
    uint64_t packed_cols = p.dim >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.dim >> g_shift) : (p.dim / p.group_size);
    uint k16 = (uint)(p.dim >> 4);
    device const uint2* pg80 = (device const uint2*)(pg + row0 * packed_cols);
    device const uint2* pg81 = has1 ? (pg80 + k16) : pg80;
    device const uint2* pu80 = (device const uint2*)(pu + row0 * packed_cols);
    device const uint2* pu81 = has1 ? (pu80 + k16) : pu80;
    device const half* sg0 = sg_arr + row0 * groups_per_row;
    device const half* zg0 = zg_arr + row0 * groups_per_row;
    device const half* su0 = su_arr + row0 * groups_per_row;
    device const half* zu0 = zu_arr + row0 * groups_per_row;
    device const half* sg1 = has1 ? (sg0 + groups_per_row) : sg0;
    device const half* zg1 = has1 ? (zg0 + groups_per_row) : zg0;
    device const half* su1 = has1 ? (su0 + groups_per_row) : su0;
    device const half* zu1 = has1 ? (zu0 + groups_per_row) : zu0;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        uint g = pow2 ? ((i << 4) >> g_shift) : ((i << 4) / gs32);
        uint j = i << 2;
        float4 xv0 = sh_x[j], xv1 = sh_x[j + 1u], xv2 = sh_x[j + 2u], xv3 = sh_x[j + 3u];
        float4 s4 = xv0 + xv1 + xv2 + xv3;
        float sx = s4.x + s4.y + s4.z + s4.w;
        ga0 += (float)sg0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pg80[i]) + (float)zg0[g] * sx;
        ua0 += (float)su0[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pu80[i]) + (float)zu0[g] * sx;
        if (has1) {
            ga1 += (float)sg1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pg81[i]) + (float)zg1[g] * sx;
            ua1 += (float)su1[g] * mt_q4_dot16(xv0, xv1, xv2, xv3, pu81[i]) + (float)zu1[g] * sx;
        }
    }
    float g0 = simd_sum(ga0), u0 = simd_sum(ua0);
    float g1 = has1 ? simd_sum(ga1) : 0.0f, u1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0u) {
        out[row0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) out[row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}
)MSL";

// Metal 4 NAX prefill kernels (Apple10/M5 only): direct 64x64 FP16 and 32x64x32 K-tiled INT8/INT4.
static NSString *const kMarrowMetalKvNaxMslSource = @R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct KvNaxPrefillParams { uint64_t seq_q; uint64_t n; uint64_t k; uint64_t group_size; int32_t add_to_out; int32_t ggml_type; };

static inline uint2 mt_nax_swizzle_tg(uint2 tgid, uint64_t m, uint64_t n) {
    uint num_n = uint((n + 63u) >> 6);
    uint num_m = uint((m + 63u) >> 6);
    if (num_n == 0u || num_m == 0u) return tgid;
    uint pid = tgid.y * num_n + tgid.x;
    constexpr uint GROUP_N = 8u;
    uint g_size = GROUP_N * num_m;
    uint gid_grp = pid / g_size;
    uint first_n = gid_grp * GROUP_N;
    uint gn = min(num_n - first_n, GROUP_N);
    uint rem = pid - gid_grp * g_size;
    return uint2(first_n + (rem % gn), rem / gn);
}

static inline float mt_nax_gguf_f16(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

static inline void mt_nax_scale_min_k4(uint j, device const uchar* q, thread uchar& d_out, thread uchar& m_out) {
    if (j < 4u) { d_out = q[j] & 63u; m_out = q[j + 4u] & 63u; }
    else { d_out = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4); m_out = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4); }
}

kernel void mt_kv_nax_prefill_f16_64x64(
    device half* x [[buffer(0)]],
    device half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvNaxPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint2 st = mt_nax_swizzle_tg(tgid, p.seq_q, p.n);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(w, dextents<int32_t, 2>(int(p.k), int(p.n)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto mA = A.slice(0, int(st.y * 64u));
    auto mB = B.slice(0, int(st.x * 64u));
    auto mC = C.slice(int(st.x * 64u), int(st.y * 64u));
    op.run(mA, mB, mC);
}

kernel void mt_kv_nax_prefill_f16_64x64_acc(
    device half* x [[buffer(0)]],
    device half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvNaxPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint2 st = mt_nax_swizzle_tg(tgid, p.seq_q, p.n);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(w, dextents<int32_t, 2>(int(p.k), int(p.n)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto mA = A.slice(0, int(st.y * 64u));
    auto mB = B.slice(0, int(st.x * 64u));
    auto mC = C.slice(int(st.x * 64u), int(st.y * 64u));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    cT.load(mC);
    op.run(mA, mB, cT);
    cT.store(mC);
}

static inline void mt_nax_load_q8_tile(
    threadgroup half* smB, device const char* qdata, half sc0, half sc1,
    uint64_t n0, uint64_t p_n, uint64_t p_k, uint64_t kb, uint lr, uint lc, bool k_vec
) {
    for (uint hn = 0u; hn < 64u; hn += 32u) {
        uint64_t nr = n0 + hn + lr;
        threadgroup half* dstB = smB + (hn + lr) * 64u + lc;
        if (nr < p_n) {
            device const char* qr = qdata + nr * p_k + kb + lc;
            half sc = (hn == 0u) ? sc0 : sc1;
            if (k_vec && kb + lc + 16u <= p_k) {
                device const char4* qr4 = (device const char4*)qr;
                *((threadgroup half4*)(dstB + 0u)) = half4(qr4[0]) * sc;
                *((threadgroup half4*)(dstB + 4u)) = half4(qr4[1]) * sc;
                *((threadgroup half4*)(dstB + 8u)) = half4(qr4[2]) * sc;
                *((threadgroup half4*)(dstB + 12u)) = half4(qr4[3]) * sc;
            } else {
                for (uint j = 0u; j < 16u; ++j) dstB[j] = (kb + lc + j < p_k) ? ((half)qr[j] * sc) : 0.0h;
            }
        } else {
            *((threadgroup half4*)(dstB + 0u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 4u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 8u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 12u)) = half4(0.0h);
        }
    }
}

kernel void mt_kv_nax_prefill_q8_32x64(
    device half* x [[buffer(0)]],
    device const char* qdata [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant KvNaxPrefillParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half smB[2][64u * 64u];
    uint2 st = mt_nax_swizzle_tg(tgid, p.seq_q, p.n);
    uint64_t n0 = (uint64_t)st.x * 64u;
    uint64_t t0 = (uint64_t)st.y * 64u;
    uint lr = tid >> 2;
    uint lc = (tid & 3u) << 4;
    bool k_vec = ((p.k & 7u) == 0u);
    half sc0 = (n0 + lr < p.n) ? (half)scales[n0 + lr] : 0.0h;
    half sc1 = (n0 + 32u + lr < p.n) ? (half)scales[n0 + 32u + lr] : 0.0h;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> gA(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB0(smB[0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB1(smB[1], dextents<int32_t, 2>(64, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(gA), decltype(tB0), float>();
    auto mC = C.slice(int(n0), int(t0));
    if (p.add_to_out != 0) {
        cT.load(mC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    if (p.k > 0u) {
        mt_nax_load_q8_tile(smB[0], qdata, sc0, sc1, n0, p.n, p.k, 0u, lr, lc, k_vec);
        for (uint64_t kb = 0u; kb < p.k; kb += 64u) {
            uint cur = (uint)((kb >> 6) & 1u);
            uint nxt = cur ^ 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kb + 64u < p.k) {
                mt_nax_load_q8_tile(smB[nxt], qdata, sc0, sc1, n0, p.n, p.k, kb + 64u, lr, lc, k_vec);
            }
            auto mA = gA.slice(int(kb), int(t0));
            if (cur == 0u) op.run(mA, tB0, cT);
            else op.run(mA, tB1, cT);
        }
    }
    cT.store(mC);
}

static inline void mt_nax_load_q4_tile(
    threadgroup half* smB, device const uchar* packed, device const half* scales, device const half* zeros,
    uint64_t n0, uint64_t p_n, uint64_t p_k, uint64_t kb, uint lr, uint lc,
    uint64_t packed_cols, uint64_t groups_per_row, uint64_t group_size,
    bool pow2, uint g_shift, bool fast_q4, bool gs_wide
) {
    uint64_t col = kb + lc;
    uint64_t g0 = pow2 ? (col >> g_shift) : (col / group_size);
    uint64_t g1 = pow2 ? ((col + 8u) >> g_shift) : ((col + 8u) / group_size);
    for (uint hn = 0u; hn < 64u; hn += 32u) {
        uint64_t nr = n0 + hn + lr;
        threadgroup half* dstB = smB + (hn + lr) * 64u + lc;
        if (nr < p_n) {
            device const uchar* pr = packed + nr * packed_cols;
            device const half* sr = scales + nr * groups_per_row;
            device const half* zr = zeros + nr * groups_per_row;
            if (fast_q4 && col + 16u <= p_k) {
                half sc0 = sr[g0], zv0 = zr[g0];
                half sc1 = gs_wide ? sc0 : sr[g1];
                half zv1 = gs_wide ? zv0 : zr[g1];
                uchar4 bv0 = *((device const uchar4*)(pr + (col >> 1)));
                uchar4 bv1 = *((device const uchar4*)(pr + ((col + 8u) >> 1)));
                *((threadgroup half4*)(dstB + 0u)) = half4((half)(bv0.x & 0xFu), (half)(bv0.x >> 4), (half)(bv0.y & 0xFu), (half)(bv0.y >> 4)) * sc0 + zv0;
                *((threadgroup half4*)(dstB + 4u)) = half4((half)(bv0.z & 0xFu), (half)(bv0.z >> 4), (half)(bv0.w & 0xFu), (half)(bv0.w >> 4)) * sc0 + zv0;
                *((threadgroup half4*)(dstB + 8u)) = half4((half)(bv1.x & 0xFu), (half)(bv1.x >> 4), (half)(bv1.y & 0xFu), (half)(bv1.y >> 4)) * sc1 + zv1;
                *((threadgroup half4*)(dstB + 12u)) = half4((half)(bv1.z & 0xFu), (half)(bv1.z >> 4), (half)(bv1.w & 0xFu), (half)(bv1.w >> 4)) * sc1 + zv1;
            } else {
                for (uint j = 0u; j < 16u; j += 2u) {
                    uint64_t cc = col + j;
                    if (cc + 1u < p_k) {
                        uint64_t g = pow2 ? (cc >> g_shift) : (cc / group_size);
                        half sc = sr[g], zv = zr[g];
                        uchar bv = pr[cc >> 1];
                        dstB[j] = (half)(bv & 0xFu) * sc + zv;
                        dstB[j + 1u] = (half)(bv >> 4) * sc + zv;
                    } else {
                        dstB[j] = 0.0h;
                        dstB[j + 1u] = 0.0h;
                    }
                }
            }
        } else {
            *((threadgroup half4*)(dstB + 0u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 4u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 8u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 12u)) = half4(0.0h);
        }
    }
}

kernel void mt_kv_nax_prefill_q4_32x64(
    device half* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* zeros [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant KvNaxPrefillParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half smB[2][64u * 64u];
    uint2 st = mt_nax_swizzle_tg(tgid, p.seq_q, p.n);
    uint64_t n0 = (uint64_t)st.x * 64u;
    uint64_t t0 = (uint64_t)st.y * 64u;
    uint lr = tid >> 2;
    uint lc = (tid & 3u) << 4;
    uint64_t packed_cols = p.k >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.k >> g_shift) : (p.k / p.group_size);
    bool k_vec = ((p.k & 7u) == 0u);
    bool fast_q4 = k_vec && ((gs32 & 7u) == 0u);
    bool gs_wide = fast_q4 && (gs32 >= 64u) && ((gs32 & 63u) == 0u);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> gA(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB0(smB[0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB1(smB[1], dextents<int32_t, 2>(64, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(gA), decltype(tB0), float>();
    auto mC = C.slice(int(n0), int(t0));
    if (p.add_to_out != 0) {
        cT.load(mC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    if (p.k > 0u) {
        mt_nax_load_q4_tile(smB[0], packed, scales, zeros, n0, p.n, p.k, 0u, lr, lc, packed_cols, groups_per_row, p.group_size, pow2, g_shift, fast_q4, gs_wide);
        for (uint64_t kb = 0u; kb < p.k; kb += 64u) {
            uint cur = (uint)((kb >> 6) & 1u);
            uint nxt = cur ^ 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kb + 64u < p.k) {
                mt_nax_load_q4_tile(smB[nxt], packed, scales, zeros, n0, p.n, p.k, kb + 64u, lr, lc, packed_cols, groups_per_row, p.group_size, pow2, g_shift, fast_q4, gs_wide);
            }
            auto mA = gA.slice(int(kb), int(t0));
            if (cur == 0u) op.run(mA, tB0, cT);
            else op.run(mA, tB1, cT);
        }
    }
    cT.store(mC);
}

static inline void mt_nax_load_gguf_tile(
    threadgroup half* smB, device const uchar* raw, uint64_t n0, uint64_t p_n, uint64_t p_k,
    int ggml_type, uint64_t kb, uint lr, uint lc
) {
    uint64_t col = kb + lc;
    for (uint hn = 0u; hn < 64u; hn += 32u) {
        uint64_t nr = n0 + hn + lr;
        threadgroup half* dstB = smB + (hn + lr) * 64u + lc;
        if (nr < p_n && col + 16u <= p_k) {
            uint b_off = (uint)(col & 31u);
            if (ggml_type == 8) {
                device const uchar* blk = raw + (nr * (p_k >> 5) + (col >> 5)) * 34u;
                half dh = (half)mt_nax_gguf_f16(blk);
                device const char* q = (device const char*)(blk + 2u + b_off);
                for (uint j = 0u; j < 16u; j += 4u) {
                    *((threadgroup half4*)(dstB + j)) = half4((half)q[j], (half)q[j + 1u], (half)q[j + 2u], (half)q[j + 3u]) * dh;
                }
            } else if (ggml_type == 6) {
                device const uchar* blk = raw + (nr * (p_k >> 5) + (col >> 5)) * 22u;
                float d = mt_nax_gguf_f16(blk);
                uint qh = uint(blk[2u]) | (uint(blk[3u]) << 8) | (uint(blk[4u]) << 16) | (uint(blk[5u]) << 24);
                for (uint j = 0u; j < 16u; ++j) {
                    uint col32 = b_off + j;
                    uint q4 = (col32 < 16u) ? (blk[6u + col32] & 15u) : (blk[6u + col32 - 16u] >> 4);
                    uint hi = (qh >> col32) & 1u;
                    dstB[j] = (half)(d * float(int(q4 + 16u * hi) - 16));
                }
            } else if (ggml_type == 12) {
                device const uchar* blk = raw + (nr * (p_k >> 8) + (col >> 8)) * 144u;
                uint grp = ((uint)col & 255u) >> 5;
                uchar sc, mn;
                mt_nax_scale_min_k4(grp, blk + 4u, sc, mn);
                half dh = (half)(mt_nax_gguf_f16(blk) * float(sc));
                half mh = (half)(mt_nax_gguf_f16(blk + 2u) * float(mn));
                device const uchar4* qs4 = (device const uchar4*)(blk + 16u + (grp >> 1) * 32u + b_off);
                uint sh = (grp & 1u) * 4u;
                for (uint q = 0u; q < 4u; ++q) {
                    uchar4 v = qs4[q];
                    *((threadgroup half4*)(dstB + q * 4u)) = half4((half)((v.x >> sh) & 15u), (half)((v.y >> sh) & 15u), (half)((v.z >> sh) & 15u), (half)((v.w >> sh) & 15u)) * dh - mh;
                }
            } else if (ggml_type == 13) {
                device const uchar* blk = raw + (nr * (p_k >> 8) + (col >> 8)) * 176u;
                uint grp = ((uint)col & 255u) >> 5;
                uchar sc, mn;
                mt_nax_scale_min_k4(grp, blk + 4u, sc, mn);
                float d = mt_nax_gguf_f16(blk) * float(sc);
                float m = mt_nax_gguf_f16(blk + 2u) * float(mn);
                device const uchar* qs = blk + 48u + (grp >> 1) * 32u + b_off;
                device const uchar* qh = blk + 16u + b_off;
                uint sh = (grp & 1u) * 4u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint lo = (qs[j] >> sh) & 15u;
                    uint hi = (qh[j] >> grp) & 1u;
                    dstB[j] = (half)(d * float(lo + 16u * hi) - m);
                }
            } else {
                device const uchar* blk = raw + (nr * (p_k >> 8) + (col >> 8)) * 210u;
                uint jj0 = ((uint)col & 255u);
                uint hi_i = jj0 >> 7;
                uint grp = (jj0 >> 5) & 3u;
                uint lane0 = jj0 & 31u;
                float d = mt_nax_gguf_f16(blk + 208u) * float(int((char)blk[192u + (jj0 >> 4)]));
                device const uchar* ql = blk + hi_i * 64u + (grp & 1u) * 32u + lane0;
                device const uchar* qh = blk + 128u + hi_i * 32u + lane0;
                uint sh_l = 4u * (grp >> 1);
                uint sh_h = grp * 2u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint lo = (ql[j] >> sh_l) & 15u;
                    uint hi = (qh[j] >> sh_h) & 3u;
                    dstB[j] = (half)(d * float(int(lo + 16u * hi) - 32));
                }
            }
        } else {
            *((threadgroup half4*)(dstB + 0u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 4u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 8u)) = half4(0.0h);
            *((threadgroup half4*)(dstB + 12u)) = half4(0.0h);
        }
    }
}

kernel void mt_kv_nax_prefill_gguf_64x64(
    device half* x [[buffer(0)]],
    device const uchar* raw [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvNaxPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half smB[2][64u * 64u];
    uint2 st = mt_nax_swizzle_tg(tgid, p.seq_q, p.n);
    uint64_t n0 = (uint64_t)st.x * 64u;
    uint64_t t0 = (uint64_t)st.y * 64u;
    uint lr = tid >> 2;
    uint lc = (tid & 3u) << 4;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> gA(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB0(smB[0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB1(smB[1], dextents<int32_t, 2>(64, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(gA), decltype(tB0), float>();
    auto mC = C.slice(int(n0), int(t0));
    if (p.add_to_out != 0) {
        cT.load(mC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    if (p.k > 0u) {
        mt_nax_load_gguf_tile(smB[0], raw, n0, p.n, p.k, p.ggml_type, 0u, lr, lc);
        for (uint64_t kb = 0u; kb < p.k; kb += 64u) {
            uint cur = (uint)((kb >> 6) & 1u);
            uint nxt = cur ^ 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kb + 64u < p.k) {
                mt_nax_load_gguf_tile(smB[nxt], raw, n0, p.n, p.k, p.ggml_type, kb + 64u, lr, lc);
            }
            auto mA = gA.slice(int(kb), int(t0));
            if (cur == 0u) op.run(mA, tB0, cT);
            else op.run(mA, tB1, cT);
        }
    }
    cT.store(mC);
}

kernel void mt_kv_nax_prefill_f16_32x64(
    device half* x [[buffer(0)]],
    device half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvNaxPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(w, dextents<int32_t, 2>(int(p.k), int(p.n)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto mA = A.slice(0, int(tgid.y * 32u));
    auto mB = B.slice(0, int(tgid.x * 64u));
    auto mC = C.slice(int(tgid.x * 64u), int(tgid.y * 32u));
    op.run(mA, mB, mC);
}

kernel void mt_kv_nax_prefill_f16_32x64_acc(
    device half* x [[buffer(0)]],
    device half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvNaxPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(w, dextents<int32_t, 2>(int(p.k), int(p.n)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto mA = A.slice(0, int(tgid.y * 32u));
    auto mB = B.slice(0, int(tgid.x * 64u));
    auto mC = C.slice(int(tgid.x * 64u), int(tgid.y * 32u));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    cT.load(mC);
    op.run(mA, mB, cT);
    cT.store(mC);
}

kernel void mt_kv_nax_prefill_q8_m32(
    device half* x [[buffer(0)]],
    device const char* qdata [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant KvNaxPrefillParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half smB[2][64u * 64u];
    uint64_t n0 = (uint64_t)tgid.x * 64u;
    uint64_t t0 = (uint64_t)tgid.y * 32u;
    uint lr = tid >> 2;
    uint lc = (tid & 3u) << 4;
    bool k_vec = ((p.k & 7u) == 0u);
    half sc0 = (n0 + lr < p.n) ? (half)scales[n0 + lr] : 0.0h;
    half sc1 = (n0 + 32u + lr < p.n) ? (half)scales[n0 + 32u + lr] : 0.0h;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> gA(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB0(smB[0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB1(smB[1], dextents<int32_t, 2>(64, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(gA), decltype(tB0), float>();
    auto mC = C.slice(int(n0), int(t0));
    if (p.add_to_out != 0) cT.load(mC);
    else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    if (p.k > 0u) {
        mt_nax_load_q8_tile(smB[0], qdata, sc0, sc1, n0, p.n, p.k, 0u, lr, lc, k_vec);
        for (uint64_t kb = 0u; kb < p.k; kb += 64u) {
            uint cur = (uint)((kb >> 6) & 1u);
            uint nxt = cur ^ 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kb + 64u < p.k) mt_nax_load_q8_tile(smB[nxt], qdata, sc0, sc1, n0, p.n, p.k, kb + 64u, lr, lc, k_vec);
            auto mA = gA.slice(int(kb), int(t0));
            if (cur == 0u) op.run(mA, tB0, cT);
            else op.run(mA, tB1, cT);
        }
    }
    cT.store(mC);
}

kernel void mt_kv_nax_prefill_q4_m32(
    device half* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* zeros [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant KvNaxPrefillParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half smB[2][64u * 64u];
    uint64_t n0 = (uint64_t)tgid.x * 64u;
    uint64_t t0 = (uint64_t)tgid.y * 32u;
    uint lr = tid >> 2;
    uint lc = (tid & 3u) << 4;
    uint64_t packed_cols = p.k >> 1;
    uint gs32 = (uint)p.group_size;
    bool pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint g_shift = 0u;
    if (pow2) { uint tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (p.k >> g_shift) : (p.k / p.group_size);
    bool k_vec = ((p.k & 7u) == 0u);
    bool fast_q4 = k_vec && ((gs32 & 7u) == 0u);
    bool gs_wide = fast_q4 && (gs32 >= 64u) && ((gs32 & 63u) == 0u);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> gA(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB0(smB[0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB1(smB[1], dextents<int32_t, 2>(64, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(gA), decltype(tB0), float>();
    auto mC = C.slice(int(n0), int(t0));
    if (p.add_to_out != 0) cT.load(mC);
    else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    if (p.k > 0u) {
        mt_nax_load_q4_tile(smB[0], packed, scales, zeros, n0, p.n, p.k, 0u, lr, lc, packed_cols, groups_per_row, p.group_size, pow2, g_shift, fast_q4, gs_wide);
        for (uint64_t kb = 0u; kb < p.k; kb += 64u) {
            uint cur = (uint)((kb >> 6) & 1u);
            uint nxt = cur ^ 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kb + 64u < p.k) mt_nax_load_q4_tile(smB[nxt], packed, scales, zeros, n0, p.n, p.k, kb + 64u, lr, lc, packed_cols, groups_per_row, p.group_size, pow2, g_shift, fast_q4, gs_wide);
            auto mA = gA.slice(int(kb), int(t0));
            if (cur == 0u) op.run(mA, tB0, cT);
            else op.run(mA, tB1, cT);
        }
    }
    cT.store(mC);
}

kernel void mt_kv_nax_prefill_gguf_m32(
    device half* x [[buffer(0)]],
    device const uchar* raw [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KvNaxPrefillParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half smB[2][64u * 64u];
    uint64_t n0 = (uint64_t)tgid.x * 64u;
    uint64_t t0 = (uint64_t)tgid.y * 32u;
    uint lr = tid >> 2;
    uint lc = (tid & 3u) << 4;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> gA(x, dextents<int32_t, 2>(int(p.k), int(p.seq_q)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB0(smB[0], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB1(smB[1], dextents<int32_t, 2>(64, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(int(p.n), int(p.seq_q)));
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(gA), decltype(tB0), float>();
    auto mC = C.slice(int(n0), int(t0));
    if (p.add_to_out != 0) cT.load(mC);
    else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    if (p.k > 0u) {
        mt_nax_load_gguf_tile(smB[0], raw, n0, p.n, p.k, p.ggml_type, 0u, lr, lc);
        for (uint64_t kb = 0u; kb < p.k; kb += 64u) {
            uint cur = (uint)((kb >> 6) & 1u);
            uint nxt = cur ^ 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kb + 64u < p.k) mt_nax_load_gguf_tile(smB[nxt], raw, n0, p.n, p.k, p.ggml_type, kb + 64u, lr, lc);
            auto mA = gA.slice(int(kb), int(t0));
            if (cur == 0u) op.run(mA, tB0, cT);
            else op.run(mA, tB1, cT);
        }
    }
    cT.store(mC);
}
)MSL";

static id<MTLLibrary> g_mt_kv_nax_lib = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_f16 = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_f16_acc = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_f16_m32 = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_f16_m32_acc = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_q8 = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_q8_m32 = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_q4 = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_q4_m32 = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_gguf = nil;
static id<MTLComputePipelineState> g_mt_kv_nax_prefill_gguf_m32 = nil;

static id<MTLLibrary> g_mt_kv_lib = nil;
static id<MTLComputePipelineState> g_mt_kv_emb_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_emb_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_emb_q8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_emb_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qk_norm_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemm_q4_h_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemv_q4_rms_h_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_q8_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rms_unit_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rms_add_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_scale_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swi_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swi_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rmsnorm_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_f32_to_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_freq_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_freq_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_freq_i8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_tab_f32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_tab_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_tab_i8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_freq_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_rope_append_tab_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_add_row_bias_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gqa_sdpa_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gqa_sdpa_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gqa_sdpa_i8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gqa_sdpa_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa64_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa128_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa32_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa64_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa128_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa128_paged_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_emb_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_gemv_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_gemv_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_prefill_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_qkv_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_qkv_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_swiglu_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gguf_swiglu_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa256_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_fa256_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_split_kv_f32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_split_kv_f16_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_split_kv_combine_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemv_f32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemv_f16w_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_argmax_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_argmax_store_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemm_q8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemm_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_f32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_f16w_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_q8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_f32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_f16w_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_q8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_prefill_f32_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_prefill_f16w_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_prefill_q8_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_prefill_q4_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemv_f16w_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_f16w_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_f16w_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_gemv_q8_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_q8_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_qkv_q4_rms_slot = nil;
static id<MTLComputePipelineState> g_mt_kv_swiglu_q4_rms_slot = nil;

static MarrowBinArchive g_mm_kv_archive = {0};
static MarrowBinArchive g_mm_kv_nax_archive = {0};
static int g_mt_kv_nax_tried = 0;

static id<MTLComputePipelineState> mt_kv_build_pso(NSString *name) {
    return mm_archive_pso(g_mt_kv_lib, &g_mm_kv_archive, name);
}

static void mt_kv_ensure_nax_psos(void) {
    if (g_mt_kv_nax_tried) return;
    g_mt_kv_nax_tried = 1;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        const char *force_m3 = getenv("MARROW_METAL_FORCE_M3");
        const char *mpp_env = getenv("MARROW_METAL_MPP");
        int allow_m4 = !(force_m3 && force_m3[0] == '1') && !(mpp_env && strcmp(mpp_env, "0") == 0);
        if (allow_m4 && g_device && [g_device supportsFamily:MTLGPUFamilyApple10]) {
            NSError *nerr = nil;
            MTLCompileOptions *nopts = [[MTLCompileOptions alloc] init];
            nopts.languageVersion = MTLLanguageVersion4_0;
            g_mt_kv_nax_lib = [g_device newLibraryWithSource:kMarrowMetalKvNaxMslSource options:nopts error:&nerr];
            if (g_mt_kv_nax_lib) {
                mm_archive_open(&g_mm_kv_nax_archive, @"kv_nax", kMarrowMetalKvNaxMslSource, @"msl4");
                g_mt_kv_nax_prefill_f16 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_f16_64x64");
                g_mt_kv_nax_prefill_f16_acc = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_f16_64x64_acc");
                g_mt_kv_nax_prefill_f16_m32 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_f16_32x64");
                g_mt_kv_nax_prefill_f16_m32_acc = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_f16_32x64_acc");
                g_mt_kv_nax_prefill_q8 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_q8_32x64");
                g_mt_kv_nax_prefill_q8_m32 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_q8_m32");
                g_mt_kv_nax_prefill_q4 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_q4_32x64");
                g_mt_kv_nax_prefill_q4_m32 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_q4_m32");
                g_mt_kv_nax_prefill_gguf = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_gguf_64x64");
                g_mt_kv_nax_prefill_gguf_m32 = mm_archive_pso(g_mt_kv_nax_lib, &g_mm_kv_nax_archive, @"mt_kv_nax_prefill_gguf_m32");
                mm_archive_flush_one(&g_mm_kv_nax_archive);
            } else if (nerr) {
                fprintf(stderr, "marrow_mt_kv: Metal 4 NAX prefill unavailable: %s\n", [[nerr localizedDescription] UTF8String]);
            }
        }
    }
#endif
}

static inline id<MTLComputePipelineState> mt_kv_lazy(__strong id<MTLComputePipelineState> *slot, NSString *name) {
    if (!*slot) *slot = mt_kv_build_pso(name);
    return *slot;
}

static int32_t mt_kv_init_pipelines(void) {
    if (g_mt_kv_lib) return 0;
    int32_t rc = marrow_metal_device_ready();
    if (rc != 0) return rc;
    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    g_mt_kv_lib = [g_device newLibraryWithSource:kMarrowMetalKvMslSource options:opts error:&err];
    if (!g_mt_kv_lib) {
        fprintf(stderr, "marrow_mt_kv: MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        return -10;
    }
    mm_archive_open(&g_mm_kv_archive, @"kv", kMarrowMetalKvMslSource, @"");
    return 0;
}

#define g_mt_kv_emb mt_kv_lazy(&g_mt_kv_emb_slot, @"mt_kv_emb_f32")
#define g_mt_kv_emb_f16 mt_kv_lazy(&g_mt_kv_emb_f16_slot, @"mt_kv_emb_f16")
#define g_mt_kv_emb_q8 mt_kv_lazy(&g_mt_kv_emb_q8_slot, @"mt_kv_emb_q8")
#define g_mt_kv_emb_q4 mt_kv_lazy(&g_mt_kv_emb_q4_slot, @"mt_kv_emb_q4")
#define g_mt_kv_qk_norm mt_kv_lazy(&g_mt_kv_qk_norm_slot, @"mt_kv_qk_norm")
#define g_mt_kv_gemm_q4_h mt_kv_lazy(&g_mt_kv_gemm_q4_h_slot, @"mt_kv_gemm_q4_h")
#define g_mt_kv_gemv_q4_rms_h mt_kv_lazy(&g_mt_kv_gemv_q4_rms_h_slot, @"mt_kv_gemv_q4_rms_h")
#define g_mt_kv_swiglu_q8_rms mt_kv_lazy(&g_mt_kv_swiglu_q8_rms_slot, @"mt_kv_swiglu_gemv_q8_rms")
#define g_mt_kv_rms mt_kv_lazy(&g_mt_kv_rms_slot, @"mt_kv_rmsnorm_f32")
#define g_mt_kv_rms_unit mt_kv_lazy(&g_mt_kv_rms_unit_slot, @"mt_kv_rmsnorm_unit_f32")
#define g_mt_kv_rms_add mt_kv_lazy(&g_mt_kv_rms_add_slot, @"mt_kv_rmsnorm_add_f32")
#define g_mt_kv_scale mt_kv_lazy(&g_mt_kv_scale_slot, @"mt_kv_scale_f32")
#define g_mt_kv_swi mt_kv_lazy(&g_mt_kv_swi_slot, @"mt_kv_swiglu_f32")
#define g_mt_kv_swi_f16 mt_kv_lazy(&g_mt_kv_swi_f16_slot, @"mt_kv_swiglu_f32_and_f16")
#define g_mt_kv_rmsnorm_f16 mt_kv_lazy(&g_mt_kv_rmsnorm_f16_slot, @"mt_kv_rmsnorm_f32_and_f16")
#define g_mt_kv_f32_to_f16 mt_kv_lazy(&g_mt_kv_f32_to_f16_slot, @"mt_kv_f32_to_f16")
#define g_mt_kv_rope_append mt_kv_lazy(&g_mt_kv_rope_append_slot, @"mt_kv_rope_append_f32")
#define g_mt_kv_rope_append_freq mt_kv_lazy(&g_mt_kv_rope_append_freq_slot, @"mt_kv_rope_append_freq_f32")
#define g_mt_kv_rope_append_freq_f16 mt_kv_lazy(&g_mt_kv_rope_append_freq_f16_slot, @"mt_kv_rope_append_freq_f16")
#define g_mt_kv_rope_append_freq_i8 mt_kv_lazy(&g_mt_kv_rope_append_freq_i8_slot, @"mt_kv_rope_append_freq_i8")
#define g_mt_kv_rope_append_tab_f32 mt_kv_lazy(&g_mt_kv_rope_append_tab_f32_slot, @"mt_kv_rope_append_tab_f32")
#define g_mt_kv_rope_append_tab_f16 mt_kv_lazy(&g_mt_kv_rope_append_tab_f16_slot, @"mt_kv_rope_append_tab_f16")
#define g_mt_kv_rope_append_tab_i8 mt_kv_lazy(&g_mt_kv_rope_append_tab_i8_slot, @"mt_kv_rope_append_tab_i8")
#define g_mt_kv_rope_append_freq_q4 mt_kv_lazy(&g_mt_kv_rope_append_freq_q4_slot, @"mt_kv_rope_append_freq_q4")
#define g_mt_kv_rope_append_tab_q4 mt_kv_lazy(&g_mt_kv_rope_append_tab_q4_slot, @"mt_kv_rope_append_tab_q4")
#define g_mt_kv_add_row_bias mt_kv_lazy(&g_mt_kv_add_row_bias_slot, @"mt_kv_add_row_bias_f32")
#define g_mt_kv_gqa_sdpa mt_kv_lazy(&g_mt_kv_gqa_sdpa_slot, @"mt_kv_gqa_sdpa_f32")
#define g_mt_kv_gqa_sdpa_f16 mt_kv_lazy(&g_mt_kv_gqa_sdpa_f16_slot, @"mt_kv_gqa_sdpa_f16")
#define g_mt_kv_gqa_sdpa_i8 mt_kv_lazy(&g_mt_kv_gqa_sdpa_i8_slot, @"mt_kv_gqa_sdpa_i8")
#define g_mt_kv_gqa_sdpa_q4 mt_kv_lazy(&g_mt_kv_gqa_sdpa_q4_slot, @"mt_kv_gqa_sdpa_q4")
#define g_mt_kv_fa32 mt_kv_lazy(&g_mt_kv_fa32_slot, @"mt_kv_flash_attn_32_f32")
#define g_mt_kv_fa64 mt_kv_lazy(&g_mt_kv_fa64_slot, @"mt_kv_flash_attn_64_f32")
#define g_mt_kv_fa128 mt_kv_lazy(&g_mt_kv_fa128_slot, @"mt_kv_flash_attn_128_f32")
#define g_mt_kv_fa32_f16 mt_kv_lazy(&g_mt_kv_fa32_f16_slot, @"mt_kv_flash_attn_32_f16")
#define g_mt_kv_fa64_f16 mt_kv_lazy(&g_mt_kv_fa64_f16_slot, @"mt_kv_flash_attn_64_f16")
#define g_mt_kv_fa128_paged_f16 mt_kv_lazy(&g_mt_kv_fa128_paged_f16_slot, @"mt_kv_flash_attn_128_paged_f16")
#define g_mt_kv_fa128_f16 mt_kv_lazy(&g_mt_kv_fa128_f16_slot, @"mt_kv_flash_attn_128_f16")
#define g_mt_kv_fa256 mt_kv_lazy(&g_mt_kv_fa256_slot, @"mt_kv_flash_attn_256_f32")
#define g_mt_kv_fa256_f16 mt_kv_lazy(&g_mt_kv_fa256_f16_slot, @"mt_kv_flash_attn_256_f16")
#define g_mt_kv_split_kv_f32 mt_kv_lazy(&g_mt_kv_split_kv_f32_slot, @"mt_kv_split_kv_decode_f32")
#define g_mt_kv_split_kv_f16 mt_kv_lazy(&g_mt_kv_split_kv_f16_slot, @"mt_kv_split_kv_decode_f16")
#define g_mt_kv_split_kv_combine mt_kv_lazy(&g_mt_kv_split_kv_combine_slot, @"mt_kv_split_kv_combine_f32")
#define g_mt_kv_gguf_emb mt_kv_lazy(&g_mt_kv_gguf_emb_slot, @"mt_kv_gguf_embed_f32")
#define g_mt_kv_gguf_gemv mt_kv_lazy(&g_mt_kv_gguf_gemv_slot, @"mt_kv_gguf_gemv_f32")
#define g_mt_kv_gguf_gemv_rms mt_kv_lazy(&g_mt_kv_gguf_gemv_rms_slot, @"mt_kv_gguf_gemv_rms_f32")
#define g_mt_kv_gguf_prefill mt_kv_lazy(&g_mt_kv_gguf_prefill_slot, @"mt_kv_gguf_prefill_f32")
#define g_mt_kv_gguf_qkv mt_kv_lazy(&g_mt_kv_gguf_qkv_slot, @"mt_kv_gguf_qkv_f32")
#define g_mt_kv_gguf_qkv_rms mt_kv_lazy(&g_mt_kv_gguf_qkv_rms_slot, @"mt_kv_gguf_qkv_rms_f32")
#define g_mt_kv_gguf_swiglu mt_kv_lazy(&g_mt_kv_gguf_swiglu_slot, @"mt_kv_gguf_swiglu_f32")
#define g_mt_kv_gguf_swiglu_rms mt_kv_lazy(&g_mt_kv_gguf_swiglu_rms_slot, @"mt_kv_gguf_swiglu_rms_f32")
#define g_mt_kv_gemv_f32 mt_kv_lazy(&g_mt_kv_gemv_f32_slot, @"mt_kv_gemv_f32")
#define g_mt_kv_gemv_f16w mt_kv_lazy(&g_mt_kv_gemv_f16w_slot, @"mt_kv_gemv_f16w_f32")
#define g_mt_kv_argmax mt_kv_lazy(&g_mt_kv_argmax_slot, @"mt_kv_argmax_f32")
#define g_mt_kv_argmax_store mt_kv_lazy(&g_mt_kv_argmax_store_slot, @"mt_kv_argmax_store_f32")
#define g_mt_kv_gemm_q8 mt_kv_lazy(&g_mt_kv_gemm_q8_slot, @"mt_kv_gemm_q8_f32")
#define g_mt_kv_gemm_q4 mt_kv_lazy(&g_mt_kv_gemm_q4_slot, @"mt_kv_gemm_q4_f32")
#define g_mt_kv_qkv_f32 mt_kv_lazy(&g_mt_kv_qkv_f32_slot, @"mt_kv_qkv_f32")
#define g_mt_kv_qkv_f16w mt_kv_lazy(&g_mt_kv_qkv_f16w_slot, @"mt_kv_qkv_f16w")
#define g_mt_kv_qkv_q8 mt_kv_lazy(&g_mt_kv_qkv_q8_slot, @"mt_kv_qkv_q8")
#define g_mt_kv_qkv_q4 mt_kv_lazy(&g_mt_kv_qkv_q4_slot, @"mt_kv_qkv_q4")
#define g_mt_kv_swiglu_f32 mt_kv_lazy(&g_mt_kv_swiglu_f32_slot, @"mt_kv_swiglu_gemv_f32")
#define g_mt_kv_swiglu_f16w mt_kv_lazy(&g_mt_kv_swiglu_f16w_slot, @"mt_kv_swiglu_gemv_f16w")
#define g_mt_kv_swiglu_q8 mt_kv_lazy(&g_mt_kv_swiglu_q8_slot, @"mt_kv_swiglu_gemv_q8")
#define g_mt_kv_swiglu_q4 mt_kv_lazy(&g_mt_kv_swiglu_q4_slot, @"mt_kv_swiglu_gemv_q4")
#define g_mt_kv_prefill_f32 mt_kv_lazy(&g_mt_kv_prefill_f32_slot, @"mt_kv_prefill_f32")
#define g_mt_kv_prefill_f16w mt_kv_lazy(&g_mt_kv_prefill_f16w_slot, @"mt_kv_prefill_f16w")
#define g_mt_kv_prefill_q8 mt_kv_lazy(&g_mt_kv_prefill_q8_slot, @"mt_kv_prefill_q8")
#define g_mt_kv_prefill_q4 mt_kv_lazy(&g_mt_kv_prefill_q4_slot, @"mt_kv_prefill_q4")
#define g_mt_kv_gemv_f16w_rms mt_kv_lazy(&g_mt_kv_gemv_f16w_rms_slot, @"mt_kv_gemv_f16w_rms")
#define g_mt_kv_qkv_f16w_rms mt_kv_lazy(&g_mt_kv_qkv_f16w_rms_slot, @"mt_kv_qkv_f16w_rms")
#define g_mt_kv_swiglu_f16w_rms mt_kv_lazy(&g_mt_kv_swiglu_f16w_rms_slot, @"mt_kv_swiglu_gemv_f16w_rms")
#define g_mt_kv_gemv_q8_rms mt_kv_lazy(&g_mt_kv_gemv_q8_rms_slot, @"mt_kv_gemv_q8_rms")
#define g_mt_kv_qkv_q8_rms mt_kv_lazy(&g_mt_kv_qkv_q8_rms_slot, @"mt_kv_qkv_q8_rms")
#define g_mt_kv_qkv_q4_rms mt_kv_lazy(&g_mt_kv_qkv_q4_rms_slot, @"mt_kv_qkv_q4_rms")
#define g_mt_kv_swiglu_q4_rms mt_kv_lazy(&g_mt_kv_swiglu_q4_rms_slot, @"mt_kv_swiglu_gemv_q4_rms")

typedef struct {
    int32_t kind; /* 0=F32, 1=FP16, 2=INT8, 3=INT4, 4=GGML_PACKED */
    int32_t ggml_type;
    uint64_t rows;
    uint64_t cols;
    uint64_t group_size;
    uint64_t d_f32;
    uint64_t d_f16;
    uint64_t d_q;
    uint64_t d_scales;
    uint64_t d_zeros;
    uint64_t bytes;
} MetalKvWeight;

typedef struct {
    int32_t active;
    int32_t finalized;
    int32_t paged_only;
    uint64_t act_seq;
    uint64_t depth;
    uint64_t dim;
    uint64_t hidden;
    uint64_t heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t q_dim;
    uint64_t kv_dim;
    uint64_t vocab;
    uint64_t max_seq;
    float eps;
    float theta;
    int32_t mode;
    uint64_t group_size;
    uint64_t pos;
    int32_t tied_lm_head;
    int32_t has_qkv_bias;
    int32_t rope_scale_type;
    float rope_factor;
    float rope_low_freq;
    float rope_high_freq;
    uint64_t rope_orig_ctx;
    float rope_mscale;
    uint64_t d_inv_freq;
    uint64_t d_rope_cos;
    uint64_t d_rope_sin;
    uint64_t rope_table_len;

    uint64_t n_weights;
    MetalKvWeight *weights;
    uint64_t *d_q_norm;
    uint64_t *d_k_norm;
    uint64_t *d_q_bias;
    uint64_t *d_k_bias;
    uint64_t *d_v_bias;
    uint64_t *d_post_attn_norm;
    uint64_t *d_post_ffn_norm;
    int32_t kv_dtype; /* 0=F32, 1=FP16, 2=INT8, 3=Q4_0 */
    uint64_t kv_quant_start;
    int32_t ffn_act; /* 0=SwiGLU, 1=GeGLU */
    int32_t rmsnorm_unit_offset;
    float attn_logit_softcap;
    float final_logit_softcap;
    uint64_t sliding_window;
    uint64_t swa_pattern;
    uint64_t *k_cache;
    uint64_t *v_cache;
    uint64_t *k_scale;
    uint64_t *v_scale;
    uint64_t *k_sink;
    uint64_t *v_sink;
    uint64_t kv_bytes;
    uint64_t weight_bytes;

    uint64_t d_tokens;
    uint64_t d_x;
    uint64_t d_h;
    uint64_t d_x_f16;
    uint64_t d_q_in;
    uint64_t d_k_in;
    uint64_t d_v_in;
    uint64_t d_q_rot;
    uint64_t d_attn_out;
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_logits;
    uint64_t d_argmax;
    uint64_t d_out_tokens;
    uint64_t d_split_kv;
    uint64_t split_kv_bytes;
    void *queue_obj;
} MetalKvSession;

#define METAL_KV_MAX_SESSIONS 32
static MetalKvSession g_mt_kv_sessions[METAL_KV_MAX_SESSIONS];
static int32_t g_mt_kv_default_paged_only = 0;

void marrow_metal_kv_set_default_paged_only(int32_t on) {
    g_mt_kv_default_paged_only = on ? 1 : 0;
}

static id<MTLCommandQueue> mt_kv_queue(const MetalKvSession *s) {
    return (s && s->queue_obj) ? (__bridge id<MTLCommandQueue>)s->queue_obj : g_queue;
}

static MetalKvSession *mt_kv_get(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)METAL_KV_MAX_SESSIONS) return NULL;
    MetalKvSession *s = &g_mt_kv_sessions[handle - 1u];
    return s->active ? s : NULL;
}

static void mt_kv_free_weight(MetalKvWeight *w) {
    if (w->d_f32) { marrow_metal_train_free(w->d_f32); w->d_f32 = 0; }
    if (w->d_f16) { marrow_metal_train_free(w->d_f16); w->d_f16 = 0; }
    if (w->d_q) { marrow_metal_train_free(w->d_q); w->d_q = 0; }
    if (w->d_scales) { marrow_metal_train_free(w->d_scales); w->d_scales = 0; }
    if (w->d_zeros) { marrow_metal_train_free(w->d_zeros); w->d_zeros = 0; }
    w->bytes = 0;
}

static int32_t mt_kv_is_proj(const MetalKvSession *s, uint64_t idx) {
    if (idx == 0u || idx == s->n_weights - 2u) return 0;
    if (idx == s->n_weights - 1u) return 1;
    uint64_t rel = (idx - 1u) % 9u;
    return (rel != 0u && rel != 5u) ? 1 : 0;
}

static void mt_kv_weight_dims(const MetalKvSession *s, uint64_t idx, uint64_t *rows, uint64_t *cols) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    if (idx == 0u) { *rows = s->vocab; *cols = s->dim; return; }
    if (idx == s->n_weights - 2u) { *rows = s->dim; *cols = 1u; return; }
    if (idx == s->n_weights - 1u) { *rows = s->vocab; *cols = s->dim; return; }
    uint64_t rel = (idx - 1u) % 9u;
    switch (rel) {
        case 0u: *rows = s->dim; *cols = 1u; break;
        case 1u: *rows = qd; *cols = s->dim; break;
        case 2u: *rows = s->kv_dim; *cols = s->dim; break;
        case 3u: *rows = s->kv_dim; *cols = s->dim; break;
        case 4u: *rows = s->dim; *cols = qd; break;
        case 5u: *rows = s->dim; *cols = 1u; break;
        case 6u: *rows = s->hidden; *cols = s->dim; break;
        case 7u: *rows = s->hidden; *cols = s->dim; break;
        default: *rows = s->dim; *cols = s->hidden; break;
    }
}

static void mp_close_session_aux_pools(uint64_t sidx);

void marrow_metal_kv_close(uint64_t handle) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s) return;
    mp_close_session_aux_pools((uint64_t)(s - g_mt_kv_sessions));
    if (s->weights) {
        for (uint64_t i = 0; i < s->n_weights; ++i) mt_kv_free_weight(&s->weights[i]);
        free(s->weights);
    }
    if (s->k_cache) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->k_cache[l]) marrow_metal_train_free(s->k_cache[l]);
        }
        free(s->k_cache);
    }
    if (s->v_cache) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->v_cache[l]) marrow_metal_train_free(s->v_cache[l]);
        }
        free(s->v_cache);
    }
    if (s->k_scale) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->k_scale[l]) marrow_metal_train_free(s->k_scale[l]);
        }
        free(s->k_scale);
    }
    if (s->v_scale) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->v_scale[l]) marrow_metal_train_free(s->v_scale[l]);
        }
        free(s->v_scale);
    }
    if (s->k_sink) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->k_sink[l]) marrow_metal_train_free(s->k_sink[l]);
        }
        free(s->k_sink);
    }
    if (s->v_sink) {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (s->v_sink[l]) marrow_metal_train_free(s->v_sink[l]);
        }
        free(s->v_sink);
    }
    if (s->d_q_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_q_norm[l]) marrow_metal_train_free(s->d_q_norm[l]);
        free(s->d_q_norm);
    }
    if (s->d_k_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_k_norm[l]) marrow_metal_train_free(s->d_k_norm[l]);
        free(s->d_k_norm);
    }
    if (s->d_q_bias) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_q_bias[l]) marrow_metal_train_free(s->d_q_bias[l]);
        free(s->d_q_bias);
    }
    if (s->d_k_bias) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_k_bias[l]) marrow_metal_train_free(s->d_k_bias[l]);
        free(s->d_k_bias);
    }
    if (s->d_v_bias) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_v_bias[l]) marrow_metal_train_free(s->d_v_bias[l]);
        free(s->d_v_bias);
    }
    if (s->d_post_attn_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_post_attn_norm[l]) marrow_metal_train_free(s->d_post_attn_norm[l]);
        free(s->d_post_attn_norm);
    }
    if (s->d_post_ffn_norm) {
        for (uint64_t l = 0; l < s->depth; ++l) if (s->d_post_ffn_norm[l]) marrow_metal_train_free(s->d_post_ffn_norm[l]);
        free(s->d_post_ffn_norm);
    }
    if (s->d_inv_freq) marrow_metal_train_free(s->d_inv_freq);
    if (s->d_rope_cos) marrow_metal_train_free(s->d_rope_cos);
    if (s->d_rope_sin) marrow_metal_train_free(s->d_rope_sin);
    if (s->d_tokens) marrow_metal_train_free(s->d_tokens);
    if (s->d_x) marrow_metal_train_free(s->d_x);
    if (s->d_h) marrow_metal_train_free(s->d_h);
    if (s->d_x_f16) marrow_metal_train_free(s->d_x_f16);
    if (s->d_q_in) marrow_metal_train_free(s->d_q_in);
    if (s->d_k_in) marrow_metal_train_free(s->d_k_in);
    if (s->d_v_in) marrow_metal_train_free(s->d_v_in);
    if (s->d_q_rot) marrow_metal_train_free(s->d_q_rot);
    if (s->d_attn_out) marrow_metal_train_free(s->d_attn_out);
    if (s->d_gate) marrow_metal_train_free(s->d_gate);
    if (s->d_up) marrow_metal_train_free(s->d_up);
    if (s->d_logits) marrow_metal_train_free(s->d_logits);
    if (s->d_argmax) marrow_metal_train_free(s->d_argmax);
    if (s->d_out_tokens) marrow_metal_train_free(s->d_out_tokens);
    if (s->d_split_kv) marrow_metal_train_free(s->d_split_kv);
    s->d_split_kv = 0u;
    s->split_kv_bytes = 0u;
    if (s->queue_obj) {
        CFBridgingRelease(s->queue_obj);
        s->queue_obj = NULL;
    }
    memset(s, 0, sizeof(MetalKvSession));
}

int32_t marrow_metal_kv_create(
    uint64_t depth, uint64_t dim, uint64_t hidden,
    uint64_t heads, uint64_t kv_heads, uint64_t vocab,
    float eps, float theta, uint64_t max_seq,
    int32_t mode, uint64_t group_size, uint64_t *out_handle
) {
    @autoreleasepool {
        int32_t irc = mt_kv_init_pipelines();
        if (irc != 0) return irc;
        if (!out_handle || depth == 0u || dim == 0u || hidden == 0u ||
            heads == 0u || kv_heads == 0u || vocab == 0u || max_seq == 0u ||
            (dim % heads) != 0u || (heads % kv_heads) != 0u) {
            return -1;
        }
        int32_t slot = -1;
        for (int32_t i = 0; i < METAL_KV_MAX_SESSIONS; ++i) {
            if (!g_mt_kv_sessions[i].active) { slot = i; break; }
        }
        if (slot < 0) return -2;
        MetalKvSession *s = &g_mt_kv_sessions[slot];
        memset(s, 0, sizeof(MetalKvSession));
        s->active = 1;
        s->paged_only = g_mt_kv_default_paged_only;
        id<MTLCommandQueue> sess_q = [g_device newCommandQueue];
        if (sess_q) {
            s->queue_obj = (void *)CFBridgingRetain(sess_q);
        }
        s->depth = depth;
        s->dim = dim;
        s->hidden = hidden;
        s->heads = heads;
        s->kv_heads = kv_heads;
        s->head_dim = dim / heads;
        s->q_dim = dim;
        s->kv_dim = s->head_dim * kv_heads;
        s->rope_factor = 1.0f;
        s->rope_low_freq = 1.0f;
        s->rope_high_freq = 4.0f;
        s->rope_mscale = 1.0f;
        s->vocab = vocab;
        s->max_seq = max_seq;
        s->eps = eps;
        s->theta = theta;
        s->mode = mode;
        s->group_size = group_size;
        s->n_weights = 3u + 9u * depth;
        s->weights = (MetalKvWeight *)calloc((size_t)s->n_weights, sizeof(MetalKvWeight));
        s->k_cache = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->v_cache = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->k_scale = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->v_scale = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_q_norm = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_k_norm = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_q_bias = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_k_bias = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_v_bias = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_post_attn_norm = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        s->d_post_ffn_norm = (uint64_t *)calloc((size_t)depth, sizeof(uint64_t));
        if (!s->weights || !s->k_cache || !s->v_cache || !s->d_q_norm || !s->d_k_norm || !s->d_q_bias || !s->d_k_bias || !s->d_v_bias || !s->d_post_attn_norm || !s->d_post_ffn_norm) {
            marrow_metal_kv_close((uint64_t)(slot + 1));
            return -3;
        }
        *out_handle = (uint64_t)(slot + 1);
        return 0;
    }
}

int32_t marrow_metal_kv_set_head_dim(uint64_t handle, uint64_t head_dim) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized || head_dim == 0u || (head_dim & 1u) != 0u) return -1;
    s->head_dim = head_dim;
    s->q_dim = s->heads * head_dim;
    s->kv_dim = s->kv_heads * head_dim;
    return 0;
}

int32_t marrow_metal_kv_set_tied_lm_head(uint64_t handle, int32_t tied) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized) return -1;
    s->tied_lm_head = tied ? 1 : 0;
    return 0;
}

int32_t marrow_metal_kv_set_kv_dtype(uint64_t handle, int32_t kv_dtype) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized) return -1;
    if (kv_dtype < 0 || kv_dtype > 3) return -2;
    if (kv_dtype == 3 && ((s->head_dim & 31u) != 0u || s->head_dim > 256u)) return -3;
    s->kv_dtype = kv_dtype;
    return 0;
}

int32_t marrow_metal_kv_set_quant_start(uint64_t handle, uint64_t quant_start) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized) return -1;
    s->kv_quant_start = quant_start;
    return 0;
}

int32_t marrow_metal_kv_set_arch_flags(
    uint64_t handle, int32_t ffn_act, int32_t rmsnorm_unit_offset,
    float attn_logit_softcap, float final_logit_softcap,
    uint64_t sliding_window, uint64_t swa_pattern
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized) return -1;
    s->ffn_act = ffn_act;
    s->rmsnorm_unit_offset = rmsnorm_unit_offset ? 1 : 0;
    s->attn_logit_softcap = attn_logit_softcap;
    s->final_logit_softcap = final_logit_softcap;
    s->sliding_window = sliding_window;
    s->swa_pattern = swa_pattern;
    return 0;
}

int32_t marrow_metal_kv_set_rope_scaling(
    uint64_t handle, int32_t scale_type, float factor, float low_freq, float high_freq, uint64_t orig_ctx
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized) return -1;
    s->rope_scale_type = scale_type;
    s->rope_factor = (factor > 0.0f) ? factor : 1.0f;
    s->rope_low_freq = (low_freq > 0.0f) ? low_freq : 1.0f;
    s->rope_high_freq = (high_freq > 0.0f) ? high_freq : 4.0f;
    s->rope_orig_ctx = orig_ctx;
    return 0;
}

int32_t marrow_metal_kv_set_layer_aux(
    uint64_t handle, uint64_t layer, int32_t aux_kind, const float *data, uint64_t numel
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized || layer >= s->depth || !data || numel == 0u) return -1;
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    uint64_t *slot = NULL;
    uint64_t exp_n = 0u;
    switch (aux_kind) {
        case 0: slot = &s->d_q_norm[layer]; exp_n = s->head_dim; break;
        case 1: slot = &s->d_k_norm[layer]; exp_n = s->head_dim; break;
        case 2: slot = &s->d_q_bias[layer]; exp_n = qd; s->has_qkv_bias = 1; break;
        case 3: slot = &s->d_k_bias[layer]; exp_n = s->kv_dim; s->has_qkv_bias = 1; break;
        case 4: slot = &s->d_v_bias[layer]; exp_n = s->kv_dim; s->has_qkv_bias = 1; break;
        case 5: slot = &s->d_post_attn_norm[layer]; exp_n = s->dim; break;
        case 6: slot = &s->d_post_ffn_norm[layer]; exp_n = s->dim; break;
        default: return -2;
    }
    if (numel != exp_n) return -3;
    if (*slot) marrow_metal_train_free(*slot);
    *slot = 0;
    int32_t rc = marrow_metal_train_alloc(numel * sizeof(float), slot);
    if (rc != 0) return rc;
    rc = marrow_metal_train_h2d_f32(*slot, data, numel);
    if (rc != 0) { marrow_metal_train_free(*slot); *slot = 0; return rc; }
    return 0;
}

int32_t marrow_metal_kv_set_weight_f32(uint64_t handle, uint64_t index, const float *data, uint64_t numel);

int32_t marrow_metal_kv_set_weight_bf16(
    uint64_t handle, uint64_t index, const uint8_t *raw_bf16, uint64_t rows, uint64_t cols
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized || index >= s->n_weights || !raw_bf16) return -1;
    uint64_t numel = rows * cols;
    if (numel == 0u) return -2;
    float *tmp = (float *)malloc((size_t)(numel * sizeof(float)));
    if (!tmp) return -3;
    const uint16_t *src16 = (const uint16_t *)raw_bf16;
    for (uint64_t i = 0; i < numel; ++i) {
        uint32_t bits = ((uint32_t)src16[i]) << 16;
        memcpy(&tmp[i], &bits, sizeof(float));
    }
    int32_t rc = marrow_metal_kv_set_weight_f32(handle, index, tmp, numel);
    free(tmp);
    return rc;
}

int32_t marrow_metal_kv_set_weight_f32(uint64_t handle, uint64_t index, const float *data, uint64_t numel) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || s->finalized || index >= s->n_weights || !data || numel == 0u) return -1;
        MetalKvWeight *w = &s->weights[index];
        mt_kv_free_weight(w);
        uint64_t rows = 0u, cols = 0u;
        mt_kv_weight_dims(s, index, &rows, &cols);
        if (rows * cols != numel) return -2;
        w->rows = rows;
        w->cols = cols;
        w->kind = 0;
        uint64_t bytes = numel * sizeof(float);
        int32_t rc = marrow_metal_train_alloc(bytes, &w->d_f32);
        if (rc != 0) return rc;
        rc = marrow_metal_train_h2d_f32(w->d_f32, data, numel);
        if (rc != 0) { mt_kv_free_weight(w); return rc; }
        w->bytes = bytes;
        if (s->mode == 1 && (mt_kv_is_proj(s, index) || (s->tied_lm_head && index == 0u))) {
            uint64_t f16_bytes = numel * 2u;
            rc = marrow_metal_train_alloc(f16_bytes, &w->d_f16);
            if (rc != 0) { mt_kv_free_weight(w); return rc; }
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:g_mt_kv_f32_to_f16];
            [e setBuffer:mt_buf(w->d_f32) offset:0 atIndex:0];
            [e setBuffer:mt_buf(w->d_f16) offset:0 atIndex:1];
            [e setBytes:&numel length:8 atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)((numel + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { mt_kv_free_weight(w); return -4; }
            marrow_metal_train_free(w->d_f32);
            w->d_f32 = 0;
            w->kind = 1;
            w->bytes = f16_bytes;
        }
        return 0;
    }
}

int32_t marrow_metal_kv_set_weight_i8(
    uint64_t handle, uint64_t index,
    const uint8_t *qdata, uint64_t qlen,
    const float *scales, uint64_t slen,
    uint64_t rows, uint64_t cols
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized || index >= s->n_weights || !qdata || !scales) return -1;
    uint64_t exp_r = 0u, exp_c = 0u;
    mt_kv_weight_dims(s, index, &exp_r, &exp_c);
    if (rows != exp_r || cols != exp_c || qlen != rows * cols || slen != rows) return -2;
    MetalKvWeight *w = &s->weights[index];
    mt_kv_free_weight(w);
    w->rows = rows;
    w->cols = cols;
    w->kind = 2;
    int32_t rc = marrow_metal_train_alloc(qlen, &w->d_q);
    if (rc != 0) return rc;
    rc = marrow_metal_train_alloc(slen * sizeof(float), &w->d_scales);
    if (rc != 0) { mt_kv_free_weight(w); return rc; }
    rc = marrow_metal_train_h2d_bytes(w->d_q, qdata, qlen);
    if (rc != 0) { mt_kv_free_weight(w); return rc; }
    rc = marrow_metal_train_h2d_f32(w->d_scales, scales, slen);
    if (rc != 0) { mt_kv_free_weight(w); return rc; }
    w->bytes = qlen + slen * sizeof(float);
    return 0;
}

int32_t marrow_metal_kv_set_weight_i4(
    uint64_t handle, uint64_t index,
    const uint8_t *packed, uint64_t plen,
    const float *scales, uint64_t slen,
    const float *zeros, uint64_t zlen,
    uint64_t rows, uint64_t cols, uint64_t group_size
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized || index >= s->n_weights || !packed || !scales || !zeros) return -1;
    uint64_t exp_r = 0u, exp_c = 0u;
    mt_kv_weight_dims(s, index, &exp_r, &exp_c);
    if (rows != exp_r || cols != exp_c || group_size == 0u || (group_size & 1u) != 0u || (cols % group_size) != 0u) return -2;
    uint64_t groups = cols / group_size;
    if (plen != rows * (cols / 2u) || slen != rows * groups || zlen != rows * groups) return -3;
    MetalKvWeight *w = &s->weights[index];
    mt_kv_free_weight(w);
    w->rows = rows;
    w->cols = cols;
    w->group_size = group_size;
    w->kind = 3;
    int32_t rc = marrow_metal_train_alloc(plen, &w->d_q);
    if (rc != 0) return rc;
    uint64_t h_bytes = slen * sizeof(uint16_t);
    uint64_t hz_bytes = zlen * sizeof(uint16_t);
    uint16_t *s_h = (uint16_t *)malloc((size_t)h_bytes);
    uint16_t *z_h = (uint16_t *)malloc((size_t)hz_bytes);
    if (!s_h || !z_h) { free(s_h); free(z_h); mt_kv_free_weight(w); return -4; }
    for (uint64_t i = 0u; i < slen; ++i) { __fp16 hv = (__fp16)scales[i]; memcpy(&s_h[i], &hv, 2); }
    for (uint64_t i = 0u; i < zlen; ++i) { __fp16 hv = (__fp16)zeros[i]; memcpy(&z_h[i], &hv, 2); }
    rc = marrow_metal_train_alloc(h_bytes, &w->d_scales);
    if (rc != 0) { free(s_h); free(z_h); mt_kv_free_weight(w); return rc; }
    rc = marrow_metal_train_alloc(hz_bytes, &w->d_zeros);
    if (rc != 0) { free(s_h); free(z_h); mt_kv_free_weight(w); return rc; }
    rc = marrow_metal_train_h2d_bytes(w->d_q, packed, plen);
    if (rc != 0) { free(s_h); free(z_h); mt_kv_free_weight(w); return rc; }
    rc = marrow_metal_train_h2d_bytes(w->d_scales, (const uint8_t *)s_h, h_bytes);
    if (rc != 0) { free(s_h); free(z_h); mt_kv_free_weight(w); return rc; }
    rc = marrow_metal_train_h2d_bytes(w->d_zeros, (const uint8_t *)z_h, hz_bytes);
    free(s_h);
    free(z_h);
    if (rc != 0) { mt_kv_free_weight(w); return rc; }
    w->bytes = plen + h_bytes + hz_bytes;
    return 0;
}

int32_t marrow_metal_kv_set_weight_ggml(
    uint64_t handle, uint64_t index, int32_t ggml_type,
    const uint8_t *raw_bytes, uint64_t byte_len, uint64_t rows, uint64_t cols
) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized || index >= s->n_weights || !raw_bytes) return -1;
    uint64_t blk_elems = 0u, blk_bytes = 0u;
    switch (ggml_type) {
        case 6:  blk_elems = 32u;  blk_bytes = 22u;  break; /* Q5_0 */
        case 8:  blk_elems = 32u;  blk_bytes = 34u;  break; /* Q8_0 */
        case 12: blk_elems = 256u; blk_bytes = 144u; break; /* Q4_K */
        case 13: blk_elems = 256u; blk_bytes = 176u; break; /* Q5_K */
        case 14: blk_elems = 256u; blk_bytes = 210u; break; /* Q6_K */
        default: return -2;
    }
    uint64_t exp_r = 0u, exp_c = 0u;
    mt_kv_weight_dims(s, index, &exp_r, &exp_c);
    if (rows != exp_r || cols != exp_c || (cols % blk_elems) != 0u) return -3;
    uint64_t expected_bytes = rows * (cols / blk_elems) * blk_bytes;
    if (byte_len != expected_bytes) return -4;
    if (!g_mt_kv_gguf_gemv || !g_mt_kv_gguf_emb) return -2;
    MetalKvWeight *w = &s->weights[index];
    mt_kv_free_weight(w);
    int32_t rc = marrow_metal_train_alloc(byte_len, &w->d_q);
    if (rc != 0) return rc;
    rc = marrow_metal_train_h2d_bytes(w->d_q, raw_bytes, byte_len);
    if (rc != 0) { mt_kv_free_weight(w); return rc; }
    w->kind = 4;
    w->ggml_type = ggml_type;
    w->rows = rows;
    w->cols = cols;
    w->group_size = blk_elems;
    w->bytes = byte_len;
    return 0;
}

int32_t marrow_metal_q8_gemm_f32(
    uint64_t d_x, uint64_t d_q, uint64_t d_scales, uint64_t d_y,
    uint64_t m, uint64_t n, uint64_t k, int32_t add_to_out
) {
    @autoreleasepool {
        int32_t irc = mt_kv_init_pipelines();
        if (irc != 0) return irc;
        if (m == 0u || n == 0u || k == 0u) return -1;
        struct { uint64_t n, k; int32_t add_to_out; } p = { n, k, add_to_out };
        id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_mt_kv_gemm_q8];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(d_scales) offset:0 atIndex:2];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 15u) / 16u), (NSUInteger)m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.status == MTLCommandBufferStatusCompleted) ? 0 : -2;
    }
}

int32_t marrow_metal_q4_gemm_f32(
    uint64_t d_x, uint64_t d_packed, uint64_t d_scales, uint64_t d_zeros, uint64_t d_y,
    uint64_t m, uint64_t n, uint64_t k, uint64_t group_size, int32_t add_to_out
) {
    @autoreleasepool {
        int32_t irc = mt_kv_init_pipelines();
        if (irc != 0) return irc;
        if (m == 0u || n == 0u || k == 0u || group_size == 0u || (group_size & 1u) != 0u || (k % group_size) != 0u) return -1;
        struct { uint64_t n, k, group_size; int32_t add_to_out; } p = { n, k, group_size, add_to_out };
        id<MTLCommandBuffer> cb = [g_queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_mt_kv_gemm_q4];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(d_packed) offset:0 atIndex:1];
        [e setBuffer:mt_buf(d_scales) offset:0 atIndex:2];
        [e setBuffer:mt_buf(d_zeros) offset:0 atIndex:3];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:4];
        [e setBytes:&p length:sizeof(p) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 15u) / 16u), (NSUInteger)m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.status == MTLCommandBufferStatusCompleted) ? 0 : -2;
    }
}

int32_t marrow_metal_kv_finalize(uint64_t handle) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->finalized) return -1;
    uint64_t wb = 0u;
    for (uint64_t i = 0; i < s->n_weights; ++i) {
        if (i == s->n_weights - 1u && s->tied_lm_head && s->weights[i].bytes == 0u) continue;
        if (s->weights[i].bytes == 0u) return -2;
        wb += s->weights[i].bytes;
    }
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    /* Per-head norms and projection biases live outside the weight slots. */
    for (uint64_t l = 0; l < s->depth; ++l) {
        if (s->d_q_norm[l]) wb += s->head_dim * sizeof(float);
        if (s->d_k_norm[l]) wb += s->head_dim * sizeof(float);
        if (s->d_q_bias[l]) wb += qd * sizeof(float);
        if (s->d_k_bias[l]) wb += s->kv_dim * sizeof(float);
        if (s->d_v_bias[l]) wb += s->kv_dim * sizeof(float);
        if (s->d_post_attn_norm[l]) wb += s->dim * sizeof(float);
        if (s->d_post_ffn_norm[l]) wb += s->dim * sizeof(float);
    }
    s->weight_bytes = wb;

    uint64_t sink_len = (s->kv_dtype == 3) ? s->kv_quant_start : 0u;
    if (sink_len > s->max_seq) sink_len = s->max_seq;
    s->kv_quant_start = sink_len;
    uint64_t kv_layer_bytes = 0u;
    uint64_t scale_layer_bytes = 0u;
    uint64_t sink_layer_bytes = 0u;
    if (s->kv_dtype == 3) {
        uint64_t qmax = s->max_seq - sink_len;
        if (qmax == 0u) qmax = 1u;
        kv_layer_bytes = s->kv_heads * qmax * (s->head_dim >> 1);
        scale_layer_bytes = s->kv_heads * qmax * (s->head_dim >> 5) * 4u; /* half2 (scale, min) */
        sink_layer_bytes = sink_len * s->kv_heads * s->head_dim * sizeof(uint16_t);
        if (sink_layer_bytes > 0u) {
            s->k_sink = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
            s->v_sink = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        }
    } else {
        uint64_t kv_elem_bytes = (s->kv_dtype == 1) ? sizeof(uint16_t) : ((s->kv_dtype == 2) ? 1u : sizeof(float));
        kv_layer_bytes = s->kv_heads * s->max_seq * s->head_dim * kv_elem_bytes;
        scale_layer_bytes = (s->kv_dtype == 2) ? (s->kv_heads * s->max_seq * sizeof(float)) : 0u;
    }
    if (s->paged_only) {
        s->kv_bytes = 0u;
    } else {
        for (uint64_t l = 0; l < s->depth; ++l) {
            if (marrow_metal_train_alloc(kv_layer_bytes, &s->k_cache[l]) != 0) return -3;
            if (marrow_metal_train_alloc(kv_layer_bytes, &s->v_cache[l]) != 0) return -3;
            if (scale_layer_bytes > 0u) {
                if (marrow_metal_train_alloc(scale_layer_bytes, &s->k_scale[l]) != 0) return -3;
                if (marrow_metal_train_alloc(scale_layer_bytes, &s->v_scale[l]) != 0) return -3;
            }
            if (sink_layer_bytes > 0u) {
                if (marrow_metal_train_alloc(sink_layer_bytes, &s->k_sink[l]) != 0) return -3;
                if (marrow_metal_train_alloc(sink_layer_bytes, &s->v_sink[l]) != 0) return -3;
            }
        }
        s->kv_bytes = s->depth * 2u * (kv_layer_bytes + scale_layer_bytes + sink_layer_bytes);
    }

    uint64_t half_hd = s->head_dim / 2u;
    float *h_inv = (float *)malloc((size_t)(half_hd * sizeof(float)));
    if (!h_inv) return -4;
    const float pi_f = 3.14159265358979323846f;
    float eff_theta = s->theta;
    if (s->rope_scale_type == 4 && s->rope_factor > 1.0f && s->head_dim > 2u) {
        eff_theta = s->theta * powf(s->rope_factor, (float)s->head_dim / (float)(s->head_dim - 2u));
    }
    s->rope_mscale = 1.0f;
    if (s->rope_scale_type == 3 && s->rope_factor > 1.0f) {
        s->rope_mscale = 0.1f * logf(s->rope_factor) + 1.0f;
    }
    for (uint64_t d = 0; d < half_hd; ++d) {
        float freq = powf(eff_theta, -2.0f * (float)d / (float)s->head_dim);
        if (s->rope_scale_type == 1 && s->rope_factor > 0.0f) {
            freq /= s->rope_factor;
        } else if (s->rope_scale_type == 2 && s->rope_orig_ctx > 0u && s->rope_factor > 1.0f) {
            float wavelen = 2.0f * pi_f / freq;
            float low_w = (float)s->rope_orig_ctx / s->rope_low_freq;
            float high_w = (float)s->rope_orig_ctx / s->rope_high_freq;
            if (wavelen > low_w) {
                freq /= s->rope_factor;
            } else if (wavelen >= high_w && low_w > high_w) {
                float smooth = ((float)s->rope_orig_ctx / wavelen - s->rope_low_freq) / (s->rope_high_freq - s->rope_low_freq);
                freq = (1.0f - smooth) * (freq / s->rope_factor) + smooth * freq;
            }
        } else if (s->rope_scale_type == 3 && s->rope_orig_ctx > 0u && s->rope_factor > 1.0f) {
            float beta_slow = (s->rope_low_freq > 0.0f) ? s->rope_low_freq : 1.0f;
            float beta_fast = (s->rope_high_freq > 0.0f) ? s->rope_high_freq : 32.0f;
            float dim_f = (float)s->head_dim;
            float low_d = floorf(dim_f * logf((float)s->rope_orig_ctx / (beta_fast * 2.0f * pi_f)) / (2.0f * logf(eff_theta)));
            float high_d = ceilf(dim_f * logf((float)s->rope_orig_ctx / (beta_slow * 2.0f * pi_f)) / (2.0f * logf(eff_theta)));
            if (low_d < 0.0f) low_d = 0.0f;
            if (high_d > dim_f - 1.0f) high_d = dim_f - 1.0f;
            float ramp = (high_d == low_d) ? 1.0f : ((float)d - low_d) / (high_d - low_d);
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            float interp = 1.0f - ramp;
            freq = (freq / s->rope_factor) * (1.0f - interp) + freq * interp;
        }
        h_inv[d] = freq;
    }
    if (marrow_metal_train_alloc(half_hd * sizeof(float), &s->d_inv_freq) != 0) { free(h_inv); return -4; }
    if (marrow_metal_train_h2d_f32(s->d_inv_freq, h_inv, half_hd) != 0) { free(h_inv); return -4; }
    if (!s->paged_only && s->max_seq <= 16384u && half_hd > 0u) {
        uint64_t tab_n = s->max_seq * half_hd;
        float *h_cos = (float *)malloc((size_t)(tab_n * sizeof(float)));
        float *h_sin = (float *)malloc((size_t)(tab_n * sizeof(float)));
        if (h_cos && h_sin) {
            for (uint64_t pos = 0u; pos < s->max_seq; ++pos) {
                float pf = (float)pos;
                uint64_t base = pos * half_hd;
                for (uint64_t d = 0u; d < half_hd; ++d) {
                    float ang = pf * h_inv[d];
                    h_cos[base + d] = cosf(ang) * s->rope_mscale;
                    h_sin[base + d] = sinf(ang) * s->rope_mscale;
                }
            }
            if (marrow_metal_train_alloc(tab_n * sizeof(float), &s->d_rope_cos) == 0 &&
                marrow_metal_train_alloc(tab_n * sizeof(float), &s->d_rope_sin) == 0 &&
                marrow_metal_train_h2d_f32(s->d_rope_cos, h_cos, tab_n) == 0 &&
                marrow_metal_train_h2d_f32(s->d_rope_sin, h_sin, tab_n) == 0) {
                s->rope_table_len = s->max_seq;
            } else {
                if (s->d_rope_cos) { marrow_metal_train_free(s->d_rope_cos); s->d_rope_cos = 0u; }
                if (s->d_rope_sin) { marrow_metal_train_free(s->d_rope_sin); s->d_rope_sin = 0u; }
                s->rope_table_len = 0u;
            }
        }
        free(h_cos);
        free(h_sin);
    }
    free(h_inv);

    uint64_t act_seq = (s->paged_only && s->max_seq > 512u) ? 512u : s->max_seq;
    s->act_seq = act_seq;
    if (marrow_metal_train_alloc(act_seq * sizeof(uint32_t), &s->d_tokens) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * s->dim * sizeof(float), &s->d_x) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * s->dim * sizeof(float), &s->d_h) != 0) return -4;
    uint64_t max_k = s->dim;
    if (s->hidden > max_k) max_k = s->hidden;
    if (qd > max_k) max_k = qd;
    if (marrow_metal_train_alloc(act_seq * max_k * sizeof(uint16_t), &s->d_x_f16) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * qd * sizeof(float), &s->d_q_in) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * s->kv_dim * sizeof(float), &s->d_k_in) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * s->kv_dim * sizeof(float), &s->d_v_in) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * qd * sizeof(float), &s->d_q_rot) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * qd * sizeof(float), &s->d_attn_out) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * s->hidden * sizeof(float), &s->d_gate) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * s->hidden * sizeof(float), &s->d_up) != 0) return -4;
    if (marrow_metal_train_alloc(s->vocab * sizeof(float), &s->d_logits) != 0) return -4;
    if (marrow_metal_train_alloc(sizeof(uint32_t), &s->d_argmax) != 0) return -4;
    if (marrow_metal_train_alloc(act_seq * sizeof(uint32_t), &s->d_out_tokens) != 0) return -4;

    s->pos = 0u;
    s->finalized = 1;
    return 0;
}

int32_t marrow_metal_kv_reset(uint64_t handle) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || !s->finalized) return -1;
    s->pos = 0u;
    return 0;
}

int32_t marrow_metal_kv_truncate(uint64_t handle, uint64_t new_pos) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || !s->finalized) return -1;
    if (new_pos > s->pos) return -2;
    s->pos = new_pos;
    return 0;
}

static void mt_kv_encode_linear(
    id<MTLComputeCommandEncoder> e,
    const MetalKvWeight *w,
    uint64_t d_x, uint64_t d_x_f16, uint64_t d_y,
    uint64_t seq_q, uint64_t n, uint64_t k,
    int32_t add_to_out, int32_t x_f16_ready
) {
    if (w->kind == 4 && w->d_q != 0u && g_mt_kv_gguf_gemv) {
        int32_t k_ok = ((k & 31u) == 0u) && ((w->ggml_type != 12 && w->ggml_type != 13 && w->ggml_type != 14) || ((k & 255u) == 0u));
        if (seq_q >= 16u && d_x_f16 != 0u && k_ok && ((k & 63u) == 0u)) {
            mt_kv_ensure_nax_psos();
            if (g_mt_kv_nax_prefill_gguf) {
                if (!x_f16_ready) {
                    uint64_t x_n = seq_q * k;
                    [e setComputePipelineState:g_mt_kv_f32_to_f16];
                    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:1];
                    [e setBytes:&x_n length:8 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)((x_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                struct { uint64_t seq_q, n, k, group_size; int32_t add_to_out, ggml_type; } npp = { seq_q, n, k, 0u, add_to_out, w->ggml_type };
                int use_m32 = (seq_q <= 32u && g_mt_kv_nax_prefill_gguf_m32);
                [e setComputePipelineState:(use_m32 ? g_mt_kv_nax_prefill_gguf_m32 : g_mt_kv_nax_prefill_gguf)];
                [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
                [e setBytes:&npp length:sizeof(npp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)(use_m32 ? ((seq_q + 31u) / 32u) : ((seq_q + 63u) / 64u)), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        if (seq_q >= 8u && g_mt_kv_gguf_prefill && k_ok) {
            struct { uint64_t seq_q, n, k; int32_t ggml_type, add_to_out; } gpp = { seq_q, n, k, w->ggml_type, add_to_out };
            [e setComputePipelineState:g_mt_kv_gguf_prefill];
            [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
            [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
            [e setBytes:&gpp length:sizeof(gpp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 63u) / 64u), (NSUInteger)((seq_q + 31u) / 32u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        struct { uint64_t n, k; int32_t ggml_type, add_to_out; } gp = { n, k, w->ggml_type, add_to_out };
        [e setComputePipelineState:g_mt_kv_gguf_gemv];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
        [e setBytes:&gp length:sizeof(gp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)seq_q, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (seq_q >= 8u) {
        if (seq_q >= 16u) mt_kv_ensure_nax_psos();
        NSUInteger gx_p = (NSUInteger)((n + 31u) / 32u);
        NSUInteger gx_p64 = (NSUInteger)((n + 63u) / 64u);
        NSUInteger gy_p = (NSUInteger)((seq_q + 31u) / 32u);
        NSUInteger gy_p64 = (NSUInteger)((seq_q + 63u) / 64u);
        struct { uint64_t seq_q, n, k, group_size; int32_t add_to_out, ggml_type; } pp = { seq_q, n, k, w->group_size, add_to_out, 0 };
        if (w->kind == 2 && w->d_q != 0u && w->d_scales != 0u) {
            if (g_mt_kv_nax_prefill_q8 && d_x_f16 != 0u && seq_q >= 16u) {
                if (!x_f16_ready) {
                    uint64_t x_n = seq_q * k;
                    [e setComputePipelineState:g_mt_kv_f32_to_f16];
                    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:1];
                    [e setBytes:&x_n length:8 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)((x_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                int use_m32 = (seq_q <= 32u && g_mt_kv_nax_prefill_q8_m32);
                [e setComputePipelineState:(use_m32 ? g_mt_kv_nax_prefill_q8_m32 : g_mt_kv_nax_prefill_q8)];
                [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
                [e setBuffer:mt_buf(w->d_scales) offset:0 atIndex:2];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(gx_p64, use_m32 ? gy_p : gy_p64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (g_mt_kv_prefill_q8) {
                [e setComputePipelineState:g_mt_kv_prefill_q8];
                [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
                [e setBuffer:mt_buf(w->d_scales) offset:0 atIndex:2];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:3];
                [e setBytes:&pp length:sizeof(pp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(gx_p64, gy_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        if (w->kind == 3 && w->d_q != 0u && w->d_scales != 0u && w->d_zeros != 0u) {
            if (g_mt_kv_nax_prefill_q4 && d_x_f16 != 0u && seq_q >= 16u) {
                if (!x_f16_ready) {
                    uint64_t x_n = seq_q * k;
                    [e setComputePipelineState:g_mt_kv_f32_to_f16];
                    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:1];
                    [e setBytes:&x_n length:8 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)((x_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                int use_m32 = (seq_q <= 32u && g_mt_kv_nax_prefill_q4_m32);
                [e setComputePipelineState:(use_m32 ? g_mt_kv_nax_prefill_q4_m32 : g_mt_kv_nax_prefill_q4)];
                [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
                [e setBuffer:mt_buf(w->d_scales) offset:0 atIndex:2];
                [e setBuffer:mt_buf(w->d_zeros) offset:0 atIndex:3];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:4];
                [e setBytes:&pp length:sizeof(pp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(gx_p64, use_m32 ? gy_p : gy_p64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (g_mt_kv_prefill_q4) {
                [e setComputePipelineState:g_mt_kv_prefill_q4];
                [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
                [e setBuffer:mt_buf(w->d_scales) offset:0 atIndex:2];
                [e setBuffer:mt_buf(w->d_zeros) offset:0 atIndex:3];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:4];
                [e setBytes:&pp length:sizeof(pp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(gx_p64, gy_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        if (w->kind == 1 && w->d_f16 != 0u) {
            int use_m32 = (seq_q <= 32u && (add_to_out ? g_mt_kv_nax_prefill_f16_m32_acc : g_mt_kv_nax_prefill_f16_m32));
            id<MTLComputePipelineState> nax_pso = use_m32
                ? (add_to_out ? g_mt_kv_nax_prefill_f16_m32_acc : g_mt_kv_nax_prefill_f16_m32)
                : (add_to_out ? g_mt_kv_nax_prefill_f16_acc : g_mt_kv_nax_prefill_f16);
            if (nax_pso && d_x_f16 != 0u && seq_q >= 16u) {
                if (!x_f16_ready) {
                    uint64_t x_n = seq_q * k;
                    [e setComputePipelineState:g_mt_kv_f32_to_f16];
                    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:1];
                    [e setBytes:&x_n length:8 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)((x_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e setComputePipelineState:nax_pso];
                [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_f16) offset:0 atIndex:1];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
                [e setBytes:&pp length:sizeof(pp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(gx_p64, use_m32 ? gy_p : gy_p64, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                g_mt_f16_hits += 1u;
                return;
            }
            if (g_mt_kv_prefill_f16w) {
                [e setComputePipelineState:g_mt_kv_prefill_f16w];
                [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(w->d_f16) offset:0 atIndex:1];
                [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
                [e setBytes:&pp length:sizeof(pp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(gx_p64, gy_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                g_mt_f16_hits += 1u;
                return;
            }
        }
        if (g_mt_kv_prefill_f32 && w->kind == 0) {
            [e setComputePipelineState:g_mt_kv_prefill_f32];
            [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(w->d_f32) offset:0 atIndex:1];
            [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
            [e setBytes:&pp length:sizeof(pp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(gx_p, gy_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            g_mt_f32_hits += 1u;
            return;
        }
    }
    NSUInteger gx2 = (NSUInteger)((n + 1u) / 2u);
    NSUInteger gx16 = (NSUInteger)((n + 15u) / 16u);
    NSUInteger gx8 = (NSUInteger)((n + 7u) / 8u);
    NSUInteger gy = (NSUInteger)seq_q;
    if (w->kind == 2 && w->d_q != 0u && w->d_scales != 0u) {
        struct { uint64_t n, k; int32_t add_to_out; } pq8 = { n, k, add_to_out };
        [e setComputePipelineState:g_mt_kv_gemm_q8];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(w->d_scales) offset:0 atIndex:2];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:3];
        [e setBytes:&pq8 length:sizeof(pq8) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(gx16, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w->kind == 3 && w->d_q != 0u && w->d_scales != 0u && w->d_zeros != 0u) {
        struct { uint64_t n, k, group_size; int32_t add_to_out; } pq4 = { n, k, w->group_size, add_to_out };
        int use_h = (g_mt_kv_gemm_q4_h != nil);
        [e setComputePipelineState:(use_h ? g_mt_kv_gemm_q4_h : g_mt_kv_gemm_q4)];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(w->d_scales) offset:0 atIndex:2];
        [e setBuffer:mt_buf(w->d_zeros) offset:0 atIndex:3];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:4];
        [e setBytes:&pq4 length:sizeof(pq4) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(use_h ? gx8 : gx16, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    struct { uint64_t n, k; int32_t add_to_out; } p = { n, k, add_to_out };
    if (w->kind == 1 && w->d_f16 != 0u) {
        [e setComputePipelineState:g_mt_kv_gemv_f16w];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(w->d_f16) offset:0 atIndex:1];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(gx2, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g_mt_f16_hits += 1u;
        return;
    }
    [e setComputePipelineState:g_mt_kv_gemv_f32];
    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
    [e setBuffer:mt_buf(w->d_f32) offset:0 atIndex:1];
    [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
    [e setBytes:&p length:sizeof(p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(gx8, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    g_mt_f32_hits += 1u;
}

static void mt_kv_encode_qkv(
    id<MTLComputeCommandEncoder> e,
    const MetalKvSession *s,
    const MetalKvWeight *wq, const MetalKvWeight *wk, const MetalKvWeight *wv,
    uint64_t seq_q,
    int32_t x_f16_ready_in
) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    if (seq_q >= 8u || s->has_qkv_bias) {
        if (seq_q >= 16u) mt_kv_ensure_nax_psos();
        int32_t x_f16_ready = x_f16_ready_in;
        if (!x_f16_ready && seq_q >= 16u && s->d_x_f16 != 0u &&
            (((wq->kind == 1 && wq->d_f16 != 0u) || (wk->kind == 1 && wk->d_f16 != 0u) || (wv->kind == 1 && wv->d_f16 != 0u)) && g_mt_kv_nax_prefill_f16 ||
             ((wq->kind == 2 || wk->kind == 2 || wv->kind == 2) && g_mt_kv_nax_prefill_q8) ||
             ((wq->kind == 3 || wk->kind == 3 || wv->kind == 3) && g_mt_kv_nax_prefill_q4) ||
             ((wq->kind == 4 || wk->kind == 4 || wv->kind == 4) && g_mt_kv_nax_prefill_gguf))) {
            uint64_t x_n = seq_q * s->dim;
            [e setComputePipelineState:g_mt_kv_f32_to_f16];
            [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->d_x_f16) offset:0 atIndex:1];
            [e setBytes:&x_n length:8 atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)((x_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            x_f16_ready = 1;
        }
        mt_kv_encode_linear(e, wq, s->d_h, s->d_x_f16, s->d_q_in, seq_q, qd, s->dim, 0, x_f16_ready);
        mt_kv_encode_linear(e, wk, s->d_h, s->d_x_f16, s->d_k_in, seq_q, s->kv_dim, s->dim, 0, x_f16_ready);
        mt_kv_encode_linear(e, wv, s->d_h, s->d_x_f16, s->d_v_in, seq_q, s->kv_dim, s->dim, 0, x_f16_ready);
        return;
    }
    NSUInteger gx = (NSUInteger)((qd + 2u * s->kv_dim + 3u) / 4u);
    NSUInteger gx2 = (NSUInteger)((qd + 2u * s->kv_dim + 1u) / 2u);
    NSUInteger gx16 = (NSUInteger)((qd + 2u * s->kv_dim + 15u) / 16u);
    NSUInteger gy = (NSUInteger)seq_q;
    struct { uint64_t dim, q_dim, kv_dim, group_size; } qp = { s->dim, qd, s->kv_dim, wq->group_size };
    if (wq->kind == 4 && wk->kind == 4 && wv->kind == 4 && g_mt_kv_gguf_qkv) {
        struct { uint64_t q_dim, dim, kv_dim; int32_t tq, tk, tv, _pad; } gqp = {
            qd, s->dim, s->kv_dim, wq->ggml_type, wk->ggml_type, wv->ggml_type, 0
        };
        [e setComputePipelineState:g_mt_kv_gguf_qkv];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wq->d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(wk->d_q) offset:0 atIndex:2];
        [e setBuffer:mt_buf(wv->d_q) offset:0 atIndex:3];
        [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:4];
        [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:5];
        [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:6];
        [e setBytes:&gqp length:sizeof(gqp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wq->kind == 0 && wk->kind == 0 && wv->kind == 0) {
        [e setComputePipelineState:g_mt_kv_qkv_f32];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wq->d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(wk->d_f32) offset:0 atIndex:2];
        [e setBuffer:mt_buf(wv->d_f32) offset:0 atIndex:3];
        [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:4];
        [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:5];
        [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:6];
        [e setBytes:&qp length:sizeof(qp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g_mt_f32_hits += 3u;
        return;
    }
    if (wq->kind == 1 && wk->kind == 1 && wv->kind == 1) {
        [e setComputePipelineState:g_mt_kv_qkv_f16w];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wq->d_f16) offset:0 atIndex:1];
        [e setBuffer:mt_buf(wk->d_f16) offset:0 atIndex:2];
        [e setBuffer:mt_buf(wv->d_f16) offset:0 atIndex:3];
        [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:4];
        [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:5];
        [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:6];
        [e setBytes:&qp length:sizeof(qp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(gx2, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g_mt_f16_hits += 3u;
        return;
    }
    if (wq->kind == 2 && wk->kind == 2 && wv->kind == 2) {
        [e setComputePipelineState:g_mt_kv_qkv_q8];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wq->d_q) offset:0 atIndex:1]; [e setBuffer:mt_buf(wq->d_scales) offset:0 atIndex:2];
        [e setBuffer:mt_buf(wk->d_q) offset:0 atIndex:3]; [e setBuffer:mt_buf(wk->d_scales) offset:0 atIndex:4];
        [e setBuffer:mt_buf(wv->d_q) offset:0 atIndex:5]; [e setBuffer:mt_buf(wv->d_scales) offset:0 atIndex:6];
        [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:7];
        [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:8];
        [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:9];
        [e setBytes:&qp length:sizeof(qp) atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wq->kind == 3 && wk->kind == 3 && wv->kind == 3 &&
        wq->group_size == wk->group_size && wq->group_size == wv->group_size) {
        [e setComputePipelineState:g_mt_kv_qkv_q4];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wq->d_q) offset:0 atIndex:1]; [e setBuffer:mt_buf(wq->d_scales) offset:0 atIndex:2]; [e setBuffer:mt_buf(wq->d_zeros) offset:0 atIndex:3];
        [e setBuffer:mt_buf(wk->d_q) offset:0 atIndex:4]; [e setBuffer:mt_buf(wk->d_scales) offset:0 atIndex:5]; [e setBuffer:mt_buf(wk->d_zeros) offset:0 atIndex:6];
        [e setBuffer:mt_buf(wv->d_q) offset:0 atIndex:7]; [e setBuffer:mt_buf(wv->d_scales) offset:0 atIndex:8]; [e setBuffer:mt_buf(wv->d_zeros) offset:0 atIndex:9];
        [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:10];
        [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:11];
        [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:12];
        [e setBytes:&qp length:sizeof(qp) atIndex:13];
        [e dispatchThreadgroups:MTLSizeMake(gx16, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    mt_kv_encode_linear(e, wq, s->d_h, s->d_x_f16, s->d_q_in, seq_q, s->dim, s->dim, 0, 0);
    mt_kv_encode_linear(e, wk, s->d_h, s->d_x_f16, s->d_k_in, seq_q, s->kv_dim, s->dim, 0, 0);
    mt_kv_encode_linear(e, wv, s->d_h, s->d_x_f16, s->d_v_in, seq_q, s->kv_dim, s->dim, 0, 0);
}

static void mt_kv_encode_swiglu(
    id<MTLComputeCommandEncoder> e,
    const MetalKvSession *s,
    const MetalKvWeight *wg, const MetalKvWeight *wu,
    uint64_t seq_q,
    int32_t x_f16_ready_in
) {
    if (seq_q >= 8u) {
        if (seq_q >= 16u) mt_kv_ensure_nax_psos();
        int32_t x_f16_ready = x_f16_ready_in;
        if (!x_f16_ready && seq_q >= 16u && s->d_x_f16 != 0u &&
            ((((wg->kind == 1 && wg->d_f16 != 0u) || (wu->kind == 1 && wu->d_f16 != 0u)) && g_mt_kv_nax_prefill_f16) ||
             ((wg->kind == 2 || wu->kind == 2) && g_mt_kv_nax_prefill_q8) ||
             ((wg->kind == 3 || wu->kind == 3) && g_mt_kv_nax_prefill_q4) ||
             ((wg->kind == 4 || wu->kind == 4) && g_mt_kv_nax_prefill_gguf))) {
            uint64_t x_n = seq_q * s->dim;
            [e setComputePipelineState:g_mt_kv_f32_to_f16];
            [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->d_x_f16) offset:0 atIndex:1];
            [e setBytes:&x_n length:8 atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)((x_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            x_f16_ready = 1;
        }
        mt_kv_encode_linear(e, wg, s->d_h, s->d_x_f16, s->d_gate, seq_q, s->hidden, s->dim, 0, x_f16_ready);
        mt_kv_encode_linear(e, wu, s->d_h, s->d_x_f16, s->d_up, seq_q, s->hidden, s->dim, 0, x_f16_ready);
        uint64_t sw_n = seq_q * s->hidden;
        if (seq_q >= 16u && s->d_x_f16 != 0u && g_mt_kv_swi_f16) {
            [e setComputePipelineState:g_mt_kv_swi_f16];
            [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->d_up) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->d_x_f16) offset:0 atIndex:2];
            [e setBytes:&sw_n length:8 atIndex:3];
            [e dispatchThreads:MTLSizeMake((NSUInteger)((sw_n + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [e setComputePipelineState:g_mt_kv_swi];
            [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->d_up) offset:0 atIndex:1];
            [e setBytes:&sw_n length:8 atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)sw_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }
    NSUInteger gx = (NSUInteger)((s->hidden + 3u) / 4u);
    NSUInteger gx2 = (NSUInteger)((s->hidden + 1u) / 2u);
    NSUInteger gx8 = (NSUInteger)((s->hidden + 7u) / 8u);
    NSUInteger gy = (NSUInteger)seq_q;
    struct { uint64_t hidden, dim, group_size; } sp = { s->hidden, s->dim, wg->group_size };
    if (wg->kind == 4 && wu->kind == 4 && g_mt_kv_gguf_swiglu) {
        struct { uint64_t n, k; int32_t tg, tu; } gsp = { s->hidden, s->dim, wg->ggml_type, wu->ggml_type };
        [e setComputePipelineState:g_mt_kv_gguf_swiglu];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wg->d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(wu->d_q) offset:0 atIndex:2];
        [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:3];
        [e setBytes:&gsp length:sizeof(gsp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wg->kind == 0 && wu->kind == 0) {
        [e setComputePipelineState:g_mt_kv_swiglu_f32];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wg->d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(wu->d_f32) offset:0 atIndex:2];
        [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:3];
        [e setBytes:&sp length:sizeof(sp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g_mt_f32_hits += 2u;
        return;
    }
    if (wg->kind == 1 && wu->kind == 1) {
        [e setComputePipelineState:g_mt_kv_swiglu_f16w];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wg->d_f16) offset:0 atIndex:1];
        [e setBuffer:mt_buf(wu->d_f16) offset:0 atIndex:2];
        [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:3];
        [e setBytes:&sp length:sizeof(sp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(gx2, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g_mt_f16_hits += 2u;
        return;
    }
    if (wg->kind == 2 && wu->kind == 2) {
        [e setComputePipelineState:g_mt_kv_swiglu_q8];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wg->d_q) offset:0 atIndex:1]; [e setBuffer:mt_buf(wg->d_scales) offset:0 atIndex:2];
        [e setBuffer:mt_buf(wu->d_q) offset:0 atIndex:3]; [e setBuffer:mt_buf(wu->d_scales) offset:0 atIndex:4];
        [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:5];
        [e setBytes:&sp length:sizeof(sp) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(gx8, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wg->kind == 3 && wu->kind == 3 && wg->group_size == wu->group_size) {
        [e setComputePipelineState:g_mt_kv_swiglu_q4];
        [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:0];
        [e setBuffer:mt_buf(wg->d_q) offset:0 atIndex:1]; [e setBuffer:mt_buf(wg->d_scales) offset:0 atIndex:2]; [e setBuffer:mt_buf(wg->d_zeros) offset:0 atIndex:3];
        [e setBuffer:mt_buf(wu->d_q) offset:0 atIndex:4]; [e setBuffer:mt_buf(wu->d_scales) offset:0 atIndex:5]; [e setBuffer:mt_buf(wu->d_zeros) offset:0 atIndex:6];
        [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:7];
        [e setBytes:&sp length:sizeof(sp) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(gx8, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    mt_kv_encode_linear(e, wg, s->d_h, s->d_x_f16, s->d_gate, seq_q, s->hidden, s->dim, 0, 0);
    mt_kv_encode_linear(e, wu, s->d_h, s->d_x_f16, s->d_up, seq_q, s->hidden, s->dim, 0, 0);
    uint64_t sw_n = seq_q * s->hidden;
    [e setComputePipelineState:g_mt_kv_swi];
    [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:0];
    [e setBuffer:mt_buf(s->d_up) offset:0 atIndex:1];
    [e setBytes:&sw_n length:8 atIndex:2];
    [e dispatchThreads:MTLSizeMake((NSUInteger)sw_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void mt_kv_encode_forward_step(
    id<MTLComputeCommandEncoder> e,
    MetalKvSession *s,
    uint64_t d_id_buf,
    uint64_t seq_q,
    uint64_t pos_offset,
    int32_t do_argmax,
    uint64_t d_hist_buf,
    uint64_t hist_idx
) {
        struct { uint64_t n_ids, dim; } ep = { seq_q, s->dim };
        if (s->weights[0].kind == 4 && s->weights[0].d_q != 0u && g_mt_kv_gguf_emb) {
            struct { uint64_t n_ids, dim; int32_t ggml_type, _pad; } egp = { seq_q, s->dim, s->weights[0].ggml_type, 0 };
            [e setComputePipelineState:g_mt_kv_gguf_emb];
            [e setBuffer:mt_buf(s->weights[0].d_q) offset:0 atIndex:0];
            [e setBuffer:mt_buf(d_id_buf) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:2];
            [e setBytes:&egp length:sizeof(egp) atIndex:3];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (s->weights[0].kind == 3 && s->weights[0].d_q != 0u && g_mt_kv_emb_q4) {
            struct { uint64_t n_ids, dim, group_size; } eq4 = { seq_q, s->dim, s->weights[0].group_size };
            [e setComputePipelineState:g_mt_kv_emb_q4];
            [e setBuffer:mt_buf(s->weights[0].d_q) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[0].d_scales) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->weights[0].d_zeros) offset:0 atIndex:2];
            [e setBuffer:mt_buf(d_id_buf) offset:0 atIndex:3];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:4];
            [e setBytes:&eq4 length:sizeof(eq4) atIndex:5];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (s->weights[0].kind == 2 && s->weights[0].d_q != 0u && g_mt_kv_emb_q8) {
            [e setComputePipelineState:g_mt_kv_emb_q8];
            [e setBuffer:mt_buf(s->weights[0].d_q) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[0].d_scales) offset:0 atIndex:1];
            [e setBuffer:mt_buf(d_id_buf) offset:0 atIndex:2];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:3];
            [e setBytes:&ep length:sizeof(ep) atIndex:4];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (s->weights[0].kind == 1 && s->weights[0].d_f16 != 0u && g_mt_kv_emb_f16) {
            [e setComputePipelineState:g_mt_kv_emb_f16];
            [e setBuffer:mt_buf(s->weights[0].d_f16) offset:0 atIndex:0];
            [e setBuffer:mt_buf(d_id_buf) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:2];
            [e setBytes:&ep length:sizeof(ep) atIndex:3];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [e setComputePipelineState:g_mt_kv_emb];
            [e setBuffer:mt_buf(s->weights[0].d_f32) offset:0 atIndex:0];
            [e setBuffer:mt_buf(d_id_buf) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:2];
            [e setBytes:&ep length:sizeof(ep) atIndex:3];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (s->rmsnorm_unit_offset && g_mt_kv_scale) {
            struct { uint64_t n; float scale; uint32_t _pad; } esc = { seq_q * s->dim, sqrtf((float)s->dim), 0u };
            [e setComputePipelineState:g_mt_kv_scale];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
            [e setBytes:&esc length:sizeof(esc) atIndex:1];
            [e dispatchThreads:MTLSizeMake((NSUInteger)esc.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        uint64_t half_d = s->head_dim / 2u;
        uint64_t rope_n = seq_q * s->heads * half_d;
        float scale = 1.0f / sqrtf((float)s->head_dim);

        uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
        int32_t can_fuse_rms = (!s->rmsnorm_unit_offset && seq_q == 1u && (s->dim & 7u) == 0u && s->dim <= 4096u);
        int32_t can_fuse_q4_rms = (!s->rmsnorm_unit_offset && seq_q == 1u && (s->dim & 15u) == 0u && s->dim <= 4096u);
        id<MTLComputePipelineState> rms_pso = (s->rmsnorm_unit_offset && g_mt_kv_rms_unit) ? g_mt_kv_rms_unit : g_mt_kv_rms;
        for (uint64_t l = 0; l < s->depth; ++l) {
            uint64_t b = 1u + 9u * l;
            NSUInteger rms_tg = (!s->rmsnorm_unit_offset && seq_q == 1u && (s->dim & 3u) == 0u) ? 32 : 256;
            struct { uint64_t rows, cols, x_offset; float eps; } rp1 = { seq_q, s->dim, 0u, s->eps };
            const MetalKvWeight *wq = &s->weights[b + 1u];
            const MetalKvWeight *wk = &s->weights[b + 2u];
            const MetalKvWeight *wv = &s->weights[b + 3u];
            if (can_fuse_rms && !s->has_qkv_bias && g_mt_kv_qkv_f16w_rms &&
                wq->kind == 1 && wk->kind == 1 && wv->kind == 1) {
                struct { uint64_t dim, q_dim, kv_dim, group_size; float eps; uint32_t _pad; } qrp = { s->dim, qd, s->kv_dim, 0u, s->eps, 0u };
                NSUInteger gx8 = (NSUInteger)((qd + 2u * s->kv_dim + 7u) / 8u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_qkv_f16w_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wq->d_f16) offset:0 atIndex:2];
                [e setBuffer:mt_buf(wk->d_f16) offset:0 atIndex:3];
                [e setBuffer:mt_buf(wv->d_f16) offset:0 atIndex:4];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:5];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:6];
                [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:7];
                [e setBytes:&qrp length:sizeof(qrp) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                g_mt_f16_hits += 3u;
            } else if (can_fuse_rms && !s->has_qkv_bias && g_mt_kv_qkv_q8_rms &&
                       wq->kind == 2 && wk->kind == 2 && wv->kind == 2 && (s->dim & 3u) == 0u) {
                struct { uint64_t dim, q_dim, kv_dim, group_size; float eps; uint32_t _pad; } qrp = { s->dim, qd, s->kv_dim, 0u, s->eps, 0u };
                NSUInteger gx8 = (NSUInteger)((qd + 2u * s->kv_dim + 7u) / 8u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_qkv_q8_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wq->d_q) offset:0 atIndex:2]; [e setBuffer:mt_buf(wq->d_scales) offset:0 atIndex:3];
                [e setBuffer:mt_buf(wk->d_q) offset:0 atIndex:4]; [e setBuffer:mt_buf(wk->d_scales) offset:0 atIndex:5];
                [e setBuffer:mt_buf(wv->d_q) offset:0 atIndex:6]; [e setBuffer:mt_buf(wv->d_scales) offset:0 atIndex:7];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:8];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:9];
                [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:10];
                [e setBytes:&qrp length:sizeof(qrp) atIndex:11];
                [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (can_fuse_q4_rms && !s->has_qkv_bias && g_mt_kv_gguf_qkv_rms &&
                       wq->kind == 4 && wk->kind == 4 && wv->kind == 4 &&
                       (s->dim & 31u) == 0u &&
                       ((wq->ggml_type != 12 && wq->ggml_type != 13 && wq->ggml_type != 14) || ((s->dim & 255u) == 0u)) &&
                       ((wk->ggml_type != 12 && wk->ggml_type != 13 && wk->ggml_type != 14) || ((s->dim & 255u) == 0u)) &&
                       ((wv->ggml_type != 12 && wv->ggml_type != 13 && wv->ggml_type != 14) || ((s->dim & 255u) == 0u))) {
                struct { uint64_t q_dim, dim, kv_dim; int32_t tq, tk, tv; float eps; } gqrp = { qd, s->dim, s->kv_dim, wq->ggml_type, wk->ggml_type, wv->ggml_type, s->eps };
                NSUInteger gx4 = (NSUInteger)((qd + 2u * s->kv_dim + 3u) / 4u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_gguf_qkv_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wq->d_q) offset:0 atIndex:2];
                [e setBuffer:mt_buf(wk->d_q) offset:0 atIndex:3];
                [e setBuffer:mt_buf(wv->d_q) offset:0 atIndex:4];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:5];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:6];
                [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:7];
                [e setBytes:&gqrp length:sizeof(gqrp) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(gx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (can_fuse_q4_rms && !s->has_qkv_bias && g_mt_kv_qkv_q4_rms &&
                       wq->kind == 3 && wk->kind == 3 && wv->kind == 3 &&
                       wq->group_size == wk->group_size && wq->group_size == wv->group_size &&
                       (wq->group_size & 15u) == 0u) {
                struct { uint64_t dim, q_dim, kv_dim, group_size; float eps; uint32_t _pad; } qrp = { s->dim, qd, s->kv_dim, wq->group_size, s->eps, 0u };
                NSUInteger gx8_q = (NSUInteger)((qd + 2u * s->kv_dim + 7u) / 8u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_qkv_q4_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wq->d_q) offset:0 atIndex:2]; [e setBuffer:mt_buf(wq->d_scales) offset:0 atIndex:3]; [e setBuffer:mt_buf(wq->d_zeros) offset:0 atIndex:4];
                [e setBuffer:mt_buf(wk->d_q) offset:0 atIndex:5]; [e setBuffer:mt_buf(wk->d_scales) offset:0 atIndex:6]; [e setBuffer:mt_buf(wk->d_zeros) offset:0 atIndex:7];
                [e setBuffer:mt_buf(wv->d_q) offset:0 atIndex:8]; [e setBuffer:mt_buf(wv->d_scales) offset:0 atIndex:9]; [e setBuffer:mt_buf(wv->d_zeros) offset:0 atIndex:10];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:11];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:12];
                [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:13];
                [e setBytes:&qrp length:sizeof(qrp) atIndex:14];
                [e dispatchThreadgroups:MTLSizeMake(gx8_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                int32_t qkv_f16_ready = 0;
                if (!s->rmsnorm_unit_offset && seq_q >= 16u && s->d_x_f16 != 0u && (s->dim & 3u) == 0u && g_mt_kv_rmsnorm_f16) {
                    [e setComputePipelineState:g_mt_kv_rmsnorm_f16];
                    [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->weights[b].d_f32) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_x_f16) offset:0 atIndex:3];
                    [e setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    qkv_f16_ready = 1;
                } else {
                    [e setComputePipelineState:rms_pso];
                    [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->weights[b].d_f32) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:2];
                    [e setBytes:&rp1 length:sizeof(rp1) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
                }

                mt_kv_encode_qkv(e, s, wq, wk, wv, seq_q, qkv_f16_ready);
            }

            if (s->d_q_bias && s->d_q_bias[l] && g_mt_kv_add_row_bias) {
                struct { uint64_t rows, cols; } bp = { seq_q, qd };
                [e setComputePipelineState:g_mt_kv_add_row_bias];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_q_bias[l]) offset:0 atIndex:1];
                [e setBytes:&bp length:sizeof(bp) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * qd), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (s->d_k_bias && s->d_k_bias[l] && g_mt_kv_add_row_bias) {
                struct { uint64_t rows, cols; } bp = { seq_q, s->kv_dim };
                [e setComputePipelineState:g_mt_kv_add_row_bias];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_k_bias[l]) offset:0 atIndex:1];
                [e setBytes:&bp length:sizeof(bp) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (s->d_v_bias && s->d_v_bias[l] && g_mt_kv_add_row_bias) {
                struct { uint64_t rows, cols; } bp = { seq_q, s->kv_dim };
                [e setComputePipelineState:g_mt_kv_add_row_bias];
                [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_v_bias[l]) offset:0 atIndex:1];
                [e setBytes:&bp length:sizeof(bp) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)(seq_q * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (s->d_q_norm && s->d_q_norm[l] && s->d_k_norm && s->d_k_norm[l] && g_mt_kv_qk_norm) {
                struct { uint64_t seq_q, heads, kv_heads, head_dim; float eps; uint32_t _pad; } qkp = {
                    seq_q, s->heads, s->kv_heads, s->head_dim, s->eps, 0u
                };
                [e setComputePipelineState:g_mt_kv_qk_norm];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->d_q_norm[l]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(s->d_k_norm[l]) offset:0 atIndex:3];
                [e setBytes:&qkp length:sizeof(qkp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(seq_q * (s->heads + s->kv_heads)), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                if (s->d_q_norm && s->d_q_norm[l]) {
                    uint64_t q_rows = seq_q * s->heads;
                    struct { uint64_t rows, cols, x_offset; float eps; } qnp = { q_rows, s->head_dim, 0u, s->eps };
                    [e setComputePipelineState:g_mt_kv_rms];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_q_norm[l]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:2];
                    [e setBytes:&qnp length:sizeof(qnp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)q_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (s->d_k_norm && s->d_k_norm[l]) {
                    uint64_t k_rows = seq_q * s->kv_heads;
                    struct { uint64_t rows, cols, x_offset; float eps; } knp = { k_rows, s->head_dim, 0u, s->eps };
                    [e setComputePipelineState:g_mt_kv_rms];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_norm[l]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:2];
                    [e setBytes:&knp length:sizeof(knp) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)k_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            if (s->kv_dtype == 3 && s->d_inv_freq && g_mt_kv_rope_append_freq_q4 && g_mt_kv_gqa_sdpa_q4) {
                struct { uint64_t seq_q, heads, kv_heads, head_dim, pos_offset, max_seq, sink_len; float mscale; } rpq4 = {
                    seq_q, s->heads, s->kv_heads, s->head_dim, pos_offset, s->max_seq, s->kv_quant_start, s->rope_mscale
                };
                uint64_t ks_buf = (s->k_sink && s->k_sink[l]) ? s->k_sink[l] : s->d_x;
                uint64_t vs_buf = (s->v_sink && s->v_sink[l]) ? s->v_sink[l] : s->d_x;
                if (s->d_rope_cos && s->d_rope_sin && (pos_offset + seq_q) <= s->rope_table_len && g_mt_kv_rope_append_tab_q4) {
                    [e setComputePipelineState:g_mt_kv_rope_append_tab_q4];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->k_scale[l]) offset:0 atIndex:6];
                    [e setBuffer:mt_buf(s->v_scale[l]) offset:0 atIndex:7];
                    [e setBuffer:mt_buf(ks_buf) offset:0 atIndex:8];
                    [e setBuffer:mt_buf(vs_buf) offset:0 atIndex:9];
                    [e setBuffer:mt_buf(s->d_rope_cos) offset:0 atIndex:10];
                    [e setBuffer:mt_buf(s->d_rope_sin) offset:0 atIndex:11];
                    [e setBytes:&rpq4 length:sizeof(rpq4) atIndex:12];
                } else {
                    [e setComputePipelineState:g_mt_kv_rope_append_freq_q4];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->k_scale[l]) offset:0 atIndex:6];
                    [e setBuffer:mt_buf(s->v_scale[l]) offset:0 atIndex:7];
                    [e setBuffer:mt_buf(ks_buf) offset:0 atIndex:8];
                    [e setBuffer:mt_buf(vs_buf) offset:0 atIndex:9];
                    [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:10];
                    [e setBytes:&rpq4 length:sizeof(rpq4) atIndex:11];
                }
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(seq_q * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                struct { uint64_t heads, kv_heads, seq_q, head_dim, pos_offset, max_seq, sink_len; float scale; } sp4 = {
                    s->heads, s->kv_heads, seq_q, s->head_dim, pos_offset, s->max_seq, s->kv_quant_start, scale
                };
                [e setComputePipelineState:g_mt_kv_gqa_sdpa_q4];
                [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(s->k_scale[l]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(s->v_scale[l]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(ks_buf) offset:0 atIndex:5];
                [e setBuffer:mt_buf(vs_buf) offset:0 atIndex:6];
                [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:7];
                [e setBytes:&sp4 length:sizeof(sp4) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->heads * seq_q), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (s->kv_dtype == 2 && s->d_inv_freq && g_mt_kv_rope_append_freq_i8 && g_mt_kv_gqa_sdpa_i8) {
                struct { uint64_t seq_q, heads, kv_heads, head_dim, pos_offset, max_seq; float mscale; } rpfq = {
                    seq_q, s->heads, s->kv_heads, s->head_dim, pos_offset, s->max_seq, s->rope_mscale
                };
                if (s->d_rope_cos && s->d_rope_sin && (pos_offset + seq_q) <= s->rope_table_len && g_mt_kv_rope_append_tab_i8) {
                    [e setComputePipelineState:g_mt_kv_rope_append_tab_i8];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->k_scale[l]) offset:0 atIndex:6];
                    [e setBuffer:mt_buf(s->v_scale[l]) offset:0 atIndex:7];
                    [e setBuffer:mt_buf(s->d_rope_cos) offset:0 atIndex:8];
                    [e setBuffer:mt_buf(s->d_rope_sin) offset:0 atIndex:9];
                    [e setBytes:&rpfq length:sizeof(rpfq) atIndex:10];
                } else {
                    [e setComputePipelineState:g_mt_kv_rope_append_freq_i8];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->k_scale[l]) offset:0 atIndex:6];
                    [e setBuffer:mt_buf(s->v_scale[l]) offset:0 atIndex:7];
                    [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:8];
                    [e setBytes:&rpfq length:sizeof(rpfq) atIndex:9];
                }
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(seq_q * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                struct { uint64_t heads, kv_heads, seq_q, head_dim, pos_offset, max_seq; float scale; } sp = {
                    s->heads, s->kv_heads, seq_q, s->head_dim, pos_offset, s->max_seq, scale
                };
                [e setComputePipelineState:g_mt_kv_gqa_sdpa_i8];
                [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(s->k_scale[l]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(s->v_scale[l]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:5];
                [e setBytes:&sp length:sizeof(sp) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->heads * seq_q), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (s->kv_dtype == 1 && s->d_inv_freq && g_mt_kv_rope_append_freq_f16 && g_mt_kv_gqa_sdpa_f16) {
                struct { uint64_t seq_q, heads, kv_heads, head_dim, pos_offset, max_seq; float mscale; } rpfq = {
                    seq_q, s->heads, s->kv_heads, s->head_dim, pos_offset, s->max_seq, s->rope_mscale
                };
                if (s->d_rope_cos && s->d_rope_sin && (pos_offset + seq_q) <= s->rope_table_len && g_mt_kv_rope_append_tab_f16) {
                    [e setComputePipelineState:g_mt_kv_rope_append_tab_f16];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->d_rope_cos) offset:0 atIndex:6];
                    [e setBuffer:mt_buf(s->d_rope_sin) offset:0 atIndex:7];
                    [e setBytes:&rpfq length:sizeof(rpfq) atIndex:8];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)rope_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [e setComputePipelineState:g_mt_kv_rope_append_freq_f16];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:6];
                    [e setBytes:&rpfq length:sizeof(rpfq) atIndex:7];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)rope_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                struct { uint64_t heads, kv_heads, seq_q, head_dim, pos_offset, max_seq; float scale; } sp = {
                    s->heads, s->kv_heads, seq_q, s->head_dim, pos_offset, s->max_seq, scale
                };
                id<MTLComputePipelineState> fa_f16_pso = nil;
                NSUInteger fa_br = 32u, fa_ntg = 128u;
                if (seq_q >= 16u) {
                    if (s->head_dim == 32u) fa_f16_pso = g_mt_kv_fa32_f16;
                    else if (s->head_dim == 64u) fa_f16_pso = g_mt_kv_fa64_f16;
                    else if (s->head_dim == 128u) fa_f16_pso = g_mt_kv_fa128_f16;
                    else if (s->head_dim == 256u) { fa_f16_pso = g_mt_kv_fa256_f16; fa_br = 16u; fa_ntg = 64u; }
                }
                uint64_t total_len = pos_offset + seq_q;
                if (fa_f16_pso) {
                    [e setComputePipelineState:fa_f16_pso];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:3];
                    [e setBytes:&sp length:sizeof(sp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + fa_br - 1u) / fa_br), (NSUInteger)s->heads, 1) threadsPerThreadgroup:MTLSizeMake(fa_ntg, 1, 1)];
                } else if (seq_q == 1u && total_len >= 512u && s->head_dim <= 256u && g_mt_kv_split_kv_f16 && g_mt_kv_split_kv_combine) {
                    uint64_t n_splits = (total_len + 255u) / 256u;
                    uint64_t need_b = s->heads * n_splits * (s->head_dim + 2u) * sizeof(float);
                    if (!s->d_split_kv || s->split_kv_bytes < need_b) {
                        uint64_t new_b = need_b < (1u << 20) ? (1u << 20) : (need_b * 2u);
                        if (s->d_split_kv) marrow_metal_train_free(s->d_split_kv);
                        s->d_split_kv = 0u;
                        s->split_kv_bytes = 0u;
                        if (marrow_metal_train_alloc(new_b, &s->d_split_kv) == 0) s->split_kv_bytes = new_b;
                    }
                    if (s->d_split_kv) {
                        struct { uint64_t heads, kv_heads, head_dim, total_len, max_seq, n_splits; float scale; uint32_t _pad; } skp = {
                            s->heads, s->kv_heads, s->head_dim, total_len, s->max_seq, n_splits, scale, 0u
                        };
                        [e setComputePipelineState:g_mt_kv_split_kv_f16];
                        [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                        [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                        [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                        [e setBuffer:mt_buf(s->d_split_kv) offset:0 atIndex:3];
                        [e setBytes:&skp length:sizeof(skp) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)s->heads, (NSUInteger)n_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e setComputePipelineState:g_mt_kv_split_kv_combine];
                        [e setBuffer:mt_buf(s->d_split_kv) offset:0 atIndex:0];
                        [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:1];
                        [e setBytes:&skp length:sizeof(skp) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)s->heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [e setComputePipelineState:g_mt_kv_gqa_sdpa_f16];
                        [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                        [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                        [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                        [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:3];
                        [e setBytes:&sp length:sizeof(sp) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->heads * seq_q), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    [e setComputePipelineState:g_mt_kv_gqa_sdpa_f16];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:3];
                    [e setBytes:&sp length:sizeof(sp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->heads * seq_q), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
            if (s->d_inv_freq && g_mt_kv_rope_append_freq) {
                struct { uint64_t seq_q, heads, kv_heads, head_dim, pos_offset, max_seq; float mscale; } rpfq = {
                    seq_q, s->heads, s->kv_heads, s->head_dim, pos_offset, s->max_seq, s->rope_mscale
                };
                if (s->d_rope_cos && s->d_rope_sin && (pos_offset + seq_q) <= s->rope_table_len && g_mt_kv_rope_append_tab_f32) {
                    [e setComputePipelineState:g_mt_kv_rope_append_tab_f32];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->d_rope_cos) offset:0 atIndex:6];
                    [e setBuffer:mt_buf(s->d_rope_sin) offset:0 atIndex:7];
                    [e setBytes:&rpfq length:sizeof(rpfq) atIndex:8];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)rope_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [e setComputePipelineState:g_mt_kv_rope_append_freq];
                    [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                    [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:6];
                    [e setBytes:&rpfq length:sizeof(rpfq) atIndex:7];
                    [e dispatchThreads:MTLSizeMake((NSUInteger)rope_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                struct { uint64_t seq_q, heads, kv_heads, head_dim, pos_offset, max_seq; float theta; } rpp = {
                    seq_q, s->heads, s->kv_heads, s->head_dim, pos_offset, s->max_seq, s->theta
                };
                [e setComputePipelineState:g_mt_kv_rope_append];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_k_in) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->d_v_in) offset:0 atIndex:2];
                [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:3];
                [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:5];
                [e setBytes:&rpp length:sizeof(rpp) atIndex:6];
                [e dispatchThreads:MTLSizeMake((NSUInteger)rope_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            struct { uint64_t heads, kv_heads, seq_q, head_dim, pos_offset, max_seq; float scale; } sp = {
                s->heads, s->kv_heads, seq_q, s->head_dim, pos_offset, s->max_seq, scale
            };
            id<MTLComputePipelineState> fa_pso = nil;
            NSUInteger fa_br = 32u, fa_ntg = 128u;
            if (seq_q >= 16u) {
                if (s->head_dim == 32u) fa_pso = g_mt_kv_fa32;
                else if (s->head_dim == 64u) fa_pso = g_mt_kv_fa64;
                else if (s->head_dim == 128u) fa_pso = g_mt_kv_fa128;
                else if (s->head_dim == 256u) { fa_pso = g_mt_kv_fa256; fa_br = 16u; fa_ntg = 64u; }
            }
            uint64_t total_len = pos_offset + seq_q;
            if (fa_pso) {
                [e setComputePipelineState:fa_pso];
                [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:3];
                [e setBytes:&sp length:sizeof(sp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((seq_q + fa_br - 1u) / fa_br), (NSUInteger)s->heads, 1) threadsPerThreadgroup:MTLSizeMake(fa_ntg, 1, 1)];
            } else if (seq_q == 1u && total_len >= 512u && s->head_dim <= 256u && g_mt_kv_split_kv_f32 && g_mt_kv_split_kv_combine) {
                uint64_t n_splits = (total_len + 255u) / 256u;
                uint64_t need_b = s->heads * n_splits * (s->head_dim + 2u) * sizeof(float);
                if (!s->d_split_kv || s->split_kv_bytes < need_b) {
                    uint64_t new_b = need_b < (1u << 20) ? (1u << 20) : (need_b * 2u);
                    if (s->d_split_kv) marrow_metal_train_free(s->d_split_kv);
                    s->d_split_kv = 0u;
                    s->split_kv_bytes = 0u;
                    if (marrow_metal_train_alloc(new_b, &s->d_split_kv) == 0) s->split_kv_bytes = new_b;
                }
                if (s->d_split_kv) {
                    struct { uint64_t heads, kv_heads, head_dim, total_len, max_seq, n_splits; float scale; uint32_t _pad; } skp = {
                        s->heads, s->kv_heads, s->head_dim, total_len, s->max_seq, n_splits, scale, 0u
                    };
                    [e setComputePipelineState:g_mt_kv_split_kv_f32];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_split_kv) offset:0 atIndex:3];
                    [e setBytes:&skp length:sizeof(skp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)s->heads, (NSUInteger)n_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e setComputePipelineState:g_mt_kv_split_kv_combine];
                    [e setBuffer:mt_buf(s->d_split_kv) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:1];
                    [e setBytes:&skp length:sizeof(skp) atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)s->heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [e setComputePipelineState:g_mt_kv_gqa_sdpa];
                    [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:3];
                    [e setBytes:&sp length:sizeof(sp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->heads * seq_q), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                [e setComputePipelineState:g_mt_kv_gqa_sdpa];
                [e setBuffer:mt_buf(s->d_q_rot) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->k_cache[l]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->v_cache[l]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(s->d_attn_out) offset:0 atIndex:3];
                [e setBytes:&sp length:sizeof(sp) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(s->heads * seq_q), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            }

            if (s->d_post_attn_norm && s->d_post_attn_norm[l] && g_mt_kv_rms_add) {
                mt_kv_encode_linear(e, &s->weights[b + 4u], s->d_attn_out, s->d_x_f16, s->d_q_in, seq_q, s->dim, qd, 0, 0);
                struct { uint64_t rows, cols; float eps; int32_t unit_offset; } rap = { seq_q, s->dim, s->eps, s->rmsnorm_unit_offset };
                [e setComputePipelineState:g_mt_kv_rms_add];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_post_attn_norm[l]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:2];
                [e setBytes:&rap length:sizeof(rap) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                mt_kv_encode_linear(e, &s->weights[b + 4u], s->d_attn_out, s->d_x_f16, s->d_x, seq_q, s->dim, qd, 1, 0);
            }

            const MetalKvWeight *wg = &s->weights[b + 6u];
            const MetalKvWeight *wu = &s->weights[b + 7u];
            if (can_fuse_rms && g_mt_kv_swiglu_f16w_rms && wg->kind == 1 && wu->kind == 1) {
                struct { uint64_t hidden, dim, group_size; float eps; uint32_t _pad; } srp = { s->hidden, s->dim, 0u, s->eps, 0u };
                NSUInteger gx8 = (NSUInteger)((s->hidden + 7u) / 8u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_swiglu_f16w_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b + 5u].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wg->d_f16) offset:0 atIndex:2];
                [e setBuffer:mt_buf(wu->d_f16) offset:0 atIndex:3];
                [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:4];
                [e setBytes:&srp length:sizeof(srp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                g_mt_f16_hits += 2u;
            } else if (can_fuse_rms && g_mt_kv_swiglu_q8_rms && wg->kind == 2 && wu->kind == 2 && (s->dim & 3u) == 0u) {
                struct { uint64_t hidden, dim, group_size; float eps; uint32_t _pad; } srp = { s->hidden, s->dim, 0u, s->eps, 0u };
                NSUInteger gx8 = (NSUInteger)((s->hidden + 7u) / 8u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_swiglu_q8_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b + 5u].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wg->d_q) offset:0 atIndex:2]; [e setBuffer:mt_buf(wg->d_scales) offset:0 atIndex:3];
                [e setBuffer:mt_buf(wu->d_q) offset:0 atIndex:4]; [e setBuffer:mt_buf(wu->d_scales) offset:0 atIndex:5];
                [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:6];
                [e setBytes:&srp length:sizeof(srp) atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (can_fuse_q4_rms && g_mt_kv_gguf_swiglu_rms &&
                       wg->kind == 4 && wu->kind == 4 &&
                       (s->dim & 31u) == 0u &&
                       ((wg->ggml_type != 12 && wg->ggml_type != 13 && wg->ggml_type != 14) || ((s->dim & 255u) == 0u)) &&
                       ((wu->ggml_type != 12 && wu->ggml_type != 13 && wu->ggml_type != 14) || ((s->dim & 255u) == 0u))) {
                struct { uint64_t n, k; int32_t tg, tu; float eps; uint32_t _pad; } gsrp = { s->hidden, s->dim, wg->ggml_type, wu->ggml_type, s->eps, 0u };
                NSUInteger gx4 = (NSUInteger)((s->hidden + 3u) / 4u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_gguf_swiglu_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b + 5u].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wg->d_q) offset:0 atIndex:2];
                [e setBuffer:mt_buf(wu->d_q) offset:0 atIndex:3];
                [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:4];
                [e setBytes:&gsrp length:sizeof(gsrp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(gx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (can_fuse_q4_rms && g_mt_kv_swiglu_q4_rms &&
                       wg->kind == 3 && wu->kind == 3 && wg->group_size == wu->group_size &&
                       (wg->group_size & 15u) == 0u) {
                struct { uint64_t hidden, dim, group_size; float eps; uint32_t _pad; } srp = { s->hidden, s->dim, wg->group_size, s->eps, 0u };
                NSUInteger gx8 = (NSUInteger)((s->hidden + 7u) / 8u);
                NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
                if (sh_bytes < 16u) sh_bytes = 16u;
                [e setComputePipelineState:g_mt_kv_swiglu_q4_rms];
                [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->weights[b + 5u].d_f32) offset:0 atIndex:1];
                [e setBuffer:mt_buf(wg->d_q) offset:0 atIndex:2]; [e setBuffer:mt_buf(wg->d_scales) offset:0 atIndex:3]; [e setBuffer:mt_buf(wg->d_zeros) offset:0 atIndex:4];
                [e setBuffer:mt_buf(wu->d_q) offset:0 atIndex:5]; [e setBuffer:mt_buf(wu->d_scales) offset:0 atIndex:6]; [e setBuffer:mt_buf(wu->d_zeros) offset:0 atIndex:7];
                [e setBuffer:mt_buf(s->d_gate) offset:0 atIndex:8];
                [e setBytes:&srp length:sizeof(srp) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                int32_t ffn_f16_ready = 0;
                if (!s->rmsnorm_unit_offset && seq_q >= 16u && s->d_x_f16 != 0u && (s->dim & 3u) == 0u && g_mt_kv_rmsnorm_f16) {
                    [e setComputePipelineState:g_mt_kv_rmsnorm_f16];
                    [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->weights[b + 5u].d_f32) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(s->d_x_f16) offset:0 atIndex:3];
                    [e setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ffn_f16_ready = 1;
                } else {
                    [e setComputePipelineState:rms_pso];
                    [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(s->weights[b + 5u].d_f32) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:2];
                    [e setBytes:&rp1 length:sizeof(rp1) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
                }

                mt_kv_encode_swiglu(e, s, wg, wu, seq_q, ffn_f16_ready);
            }

            int32_t wd_f16_ready = (!can_fuse_rms && !can_fuse_q4_rms && seq_q >= 16u && s->d_x_f16 != 0u && g_mt_kv_swi_f16) ? 1 : 0;
            if (s->d_post_ffn_norm && s->d_post_ffn_norm[l] && g_mt_kv_rms_add) {
                mt_kv_encode_linear(e, &s->weights[b + 8u], s->d_gate, s->d_x_f16, s->d_q_in, seq_q, s->dim, s->hidden, 0, wd_f16_ready);
                struct { uint64_t rows, cols; float eps; int32_t unit_offset; } rap = { seq_q, s->dim, s->eps, s->rmsnorm_unit_offset };
                [e setComputePipelineState:g_mt_kv_rms_add];
                [e setBuffer:mt_buf(s->d_q_in) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_post_ffn_norm[l]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:2];
                [e setBytes:&rap length:sizeof(rap) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)seq_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                mt_kv_encode_linear(e, &s->weights[b + 8u], s->d_gate, s->d_x_f16, s->d_x, seq_q, s->dim, s->hidden, 1, wd_f16_ready);
            }
        }

        const MetalKvWeight *w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
            ? &s->weights[0]
            : &s->weights[s->n_weights - 1u];
        if (can_fuse_q4_rms && g_mt_kv_gemv_q4_rms_h && w_lm->kind == 3 && w_lm->d_q != 0u && (w_lm->group_size & 15u) == 0u) {
            struct { uint64_t dim, q_dim, kv_dim, group_size; float eps; uint32_t _pad; } grp = { s->dim, s->vocab, 0u, w_lm->group_size, s->eps, 0u };
            NSUInteger gx8_lm = (NSUInteger)((s->vocab + 7u) / 8u);
            NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
            if (sh_bytes < 16u) sh_bytes = 16u;
            [e setComputePipelineState:g_mt_kv_gemv_q4_rms_h];
            [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
            [e setBuffer:mt_buf(w_lm->d_q) offset:0 atIndex:2];
            [e setBuffer:mt_buf(w_lm->d_scales) offset:0 atIndex:3];
            [e setBuffer:mt_buf(w_lm->d_zeros) offset:0 atIndex:4];
            [e setBuffer:mt_buf(s->d_logits) offset:0 atIndex:5];
            [e setBytes:&grp length:sizeof(grp) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(gx8_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (can_fuse_rms && g_mt_kv_gemv_f16w_rms && w_lm->kind == 1 && w_lm->d_f16 != 0u) {
            struct { uint64_t n, k; float eps; int32_t add_to_out; } grp = { s->vocab, s->dim, s->eps, 0 };
            NSUInteger gx8 = (NSUInteger)((s->vocab + 7u) / 8u);
            NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
            if (sh_bytes < 16u) sh_bytes = 16u;
            [e setComputePipelineState:g_mt_kv_gemv_f16w_rms];
            [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
            [e setBuffer:mt_buf(w_lm->d_f16) offset:0 atIndex:2];
            [e setBuffer:mt_buf(s->d_logits) offset:0 atIndex:3];
            [e setBytes:&grp length:sizeof(grp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            g_mt_f16_hits += 1u;
        } else if (can_fuse_rms && g_mt_kv_gemv_q8_rms && w_lm->kind == 2 && w_lm->d_q != 0u && (s->dim & 3u) == 0u) {
            struct { uint64_t n, k; float eps; int32_t add_to_out; } grp = { s->vocab, s->dim, s->eps, 0 };
            NSUInteger gx8 = (NSUInteger)((s->vocab + 7u) / 8u);
            NSUInteger sh_bytes = (NSUInteger)(((s->dim + 3u) / 4u) * 16u);
            if (sh_bytes < 16u) sh_bytes = 16u;
            [e setComputePipelineState:g_mt_kv_gemv_q8_rms];
            [e setThreadgroupMemoryLength:sh_bytes atIndex:0];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
            [e setBuffer:mt_buf(w_lm->d_q) offset:0 atIndex:2];
            [e setBuffer:mt_buf(w_lm->d_scales) offset:0 atIndex:3];
            [e setBuffer:mt_buf(s->d_logits) offset:0 atIndex:4];
            [e setBytes:&grp length:sizeof(grp) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(gx8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            NSUInteger rpf_tg = (!s->rmsnorm_unit_offset && (s->dim & 3u) == 0u) ? 32 : 256;
            struct { uint64_t rows, cols, x_offset; float eps; } rpf = { 1u, s->dim, (seq_q - 1u) * s->dim, s->eps };
            [e setComputePipelineState:rms_pso];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:2];
            [e setBytes:&rpf length:sizeof(rpf) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpf_tg, 1, 1)];

            mt_kv_encode_linear(e, w_lm, s->d_h, s->d_x_f16, s->d_logits, 1u, s->vocab, s->dim, 0, 0);
        }

        if (do_argmax) {
            if (d_hist_buf != 0u && g_mt_kv_argmax_store) {
                struct { uint64_t vocab, hist_idx; } ap = { s->vocab, hist_idx };
                [e setComputePipelineState:g_mt_kv_argmax_store];
                [e setBuffer:mt_buf(s->d_logits) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_argmax) offset:0 atIndex:1];
                [e setBuffer:mt_buf(d_hist_buf) offset:0 atIndex:2];
                [e setBytes:&ap length:sizeof(ap) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint64_t v = s->vocab;
                [e setComputePipelineState:g_mt_kv_argmax];
                [e setBuffer:mt_buf(s->d_logits) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_argmax) offset:0 atIndex:1];
                [e setBytes:&v length:8 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
}

static int32_t mp_run_arch_single(MetalKvSession *s, const uint32_t *tokens, uint64_t seq_q, int32_t do_argmax);

static int32_t mt_kv_has_arch_overrides(const MetalKvSession *s) {
    return s->ffn_act != 0 || s->rmsnorm_unit_offset != 0 ||
           s->attn_logit_softcap > 0.0f || s->final_logit_softcap > 0.0f ||
           s->sliding_window > 0u;
}

static int32_t mt_kv_run_forward(MetalKvSession *s, const uint32_t *tokens, uint64_t seq_q, int32_t do_argmax) {
    if (s && s->finalized && mt_kv_has_arch_overrides(s)) {
        return mp_run_arch_single(s, tokens, seq_q, do_argmax);
    }
    @autoreleasepool {
        if (!s || !s->finalized || !tokens || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
        memcpy([mt_buf(s->d_tokens) contents], tokens, (size_t)seq_q * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        mt_kv_encode_forward_step(e, s, s->d_tokens, seq_q, s->pos, do_argmax, 0u, 0u);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -5;
        s->pos += seq_q;
        return 0;
    }
}

int32_t marrow_metal_kv_decode_greedy_steps(
    uint64_t handle, uint32_t first_token, uint64_t n_steps, uint32_t *out_tokens
) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || s->paged_only || !s->finalized || !out_tokens || n_steps == 0u || s->pos + n_steps > s->max_seq) return -1;
        if (mt_kv_has_arch_overrides(s)) {
            uint32_t cur = first_token;
            for (uint64_t step = 0; step < n_steps; ++step) {
                uint32_t nxt = 0u;
                int32_t rc = mp_run_arch_single(s, &cur, 1u, 1);
                if (rc != 0) return rc;
                memcpy(&nxt, [mt_buf(s->d_argmax) contents], sizeof(uint32_t));
                out_tokens[step] = nxt;
                cur = nxt;
            }
            return 0;
        }
        memcpy([mt_buf(s->d_tokens) contents], &first_token, sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (uint64_t step = 0; step < n_steps; ++step) {
            uint64_t id_buf = (step == 0u) ? s->d_tokens : s->d_argmax;
            mt_kv_encode_forward_step(e, s, id_buf, 1u, s->pos + step, 1, s->d_out_tokens, step);
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -5;
        memcpy(out_tokens, [mt_buf(s->d_out_tokens) contents], (size_t)n_steps * sizeof(uint32_t));
        s->pos += n_steps;
        return 0;
    }
}

int32_t marrow_metal_kv_verify_greedy(
    uint64_t handle, const uint32_t *tokens, uint64_t seq_q, uint32_t *out_tokens
) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || s->paged_only || !s->finalized || !tokens || !out_tokens || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
        memcpy([mt_buf(s->d_tokens) contents], tokens, (size_t)seq_q * sizeof(uint32_t));
        const MetalKvWeight *w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
            ? &s->weights[0]
            : &s->weights[s->n_weights - 1u];

        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        mt_kv_encode_forward_step(e, s, s->d_tokens, seq_q, s->pos, 0, 0u, 0u);
        NSUInteger rpf_tg = ((s->dim & 3u) == 0u) ? 32 : 256;
        for (uint64_t r = 0; r < seq_q; ++r) {
            struct { uint64_t rows, cols, x_offset; float eps; } rpf = { 1u, s->dim, r * s->dim, s->eps };
            [e setComputePipelineState:g_mt_kv_rms];
            [e setBuffer:mt_buf(s->d_x) offset:0 atIndex:0];
            [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
            [e setBuffer:mt_buf(s->d_h) offset:0 atIndex:2];
            [e setBytes:&rpf length:sizeof(rpf) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(rpf_tg, 1, 1)];
            mt_kv_encode_linear(e, w_lm, s->d_h, s->d_x_f16, s->d_logits, 1u, s->vocab, s->dim, 0, 0);
            if (g_mt_kv_argmax_store) {
                struct { uint64_t vocab, hist_idx; } ap = { s->vocab, r };
                [e setComputePipelineState:g_mt_kv_argmax_store];
                [e setBuffer:mt_buf(s->d_logits) offset:0 atIndex:0];
                [e setBuffer:mt_buf(s->d_argmax) offset:0 atIndex:1];
                [e setBuffer:mt_buf(s->d_out_tokens) offset:0 atIndex:2];
                [e setBytes:&ap length:sizeof(ap) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -5;
        memcpy(out_tokens, [mt_buf(s->d_out_tokens) contents], (size_t)seq_q * sizeof(uint32_t));
        s->pos += seq_q;
        return 0;
    }
}

int32_t marrow_metal_kv_forward_logits(uint64_t handle, const uint32_t *tokens, uint64_t seq_q, float *logits_out) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->paged_only || !logits_out) return -1;
    int32_t rc = mt_kv_run_forward(s, tokens, seq_q, 0);
    if (rc != 0) return rc;
    memcpy(logits_out, [mt_buf(s->d_logits) contents], (size_t)s->vocab * sizeof(float));
    return 0;
}

int32_t marrow_metal_kv_forward_greedy(uint64_t handle, const uint32_t *tokens, uint64_t seq_q, uint32_t *out_token) {
    MetalKvSession *s = mt_kv_get(handle);
    if (!s || s->paged_only || !out_token) return -1;
    int32_t rc = mt_kv_run_forward(s, tokens, seq_q, 1);
    if (rc != 0) return rc;
    memcpy(out_token, [mt_buf(s->d_argmax) contents], sizeof(uint32_t));
    return 0;
}

uint64_t marrow_metal_kv_pos(uint64_t handle) {
    MetalKvSession *s = mt_kv_get(handle);
    return s ? s->pos : 0u;
}

uint64_t marrow_metal_kv_weight_bytes(uint64_t handle) {
    MetalKvSession *s = mt_kv_get(handle);
    return s ? s->weight_bytes : 0u;
}

uint64_t marrow_metal_kv_kv_bytes(uint64_t handle) {
    MetalKvSession *s = mt_kv_get(handle);
    return s ? s->kv_bytes : 0u;
}

#endif
