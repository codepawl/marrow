#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

extern "C" {

__global__ void t_zero_f32(float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.0f;
}

__global__ void t_add_f32(const float* a, const float* b, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void t_add_inplace_f32(float* dst, const float* src, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void t_scale_f32(const float* inp, float* out, float s, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = inp[i] * s;
}

__global__ void t_add_row_bias_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = rows * cols;
    if (i < n) out[i] += bias[i % cols];
}

__global__ void t_add_chan_bias_f32(float* out, const float* bias, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = batch * ch * hw;
    if (i < n) out[i] += bias[(i / hw) % ch];
}

__global__ void t_sum_rows_f32(const float* inp, float* out, uint64_t rows, uint64_t cols) {
    uint64_t c = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (uint64_t r = 0; r < rows; ++r) {
        acc += inp[r * cols + c];
    }
    out[c] = acc;
}

__global__ void t_sum_nhw_f32(const float* inp, float* out, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t c = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float acc = 0.0f;
    for (uint64_t b = 0; b < batch; ++b) {
        uint64_t base = (b * ch + c) * hw;
        for (uint64_t j = 0; j < hw; ++j) acc += inp[base + j];
    }
    out[c] = acc;
}

__global__ void t_f32_to_f16(const float* inp, __half* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(inp[i]);
}

__global__ void t_f16_to_f32(const __half* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(inp[i]);
}

__global__ void t_relu_fwd(const float* x, float* y, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}

__global__ void t_relu_bwd(const float* dy, const float* x, float* dx, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
}

__global__ void t_silu_fwd(const float* x, float* y, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

__global__ void t_silu_bwd(const float* dy, const float* x, float* dx, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float s = 1.0f / (1.0f + expf(-v));
        dx[i] = dy[i] * s * (1.0f + v * (1.0f - s));
    }
}

__global__ void t_gelu_fwd(const float* x, float* y, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

__global__ void t_gelu_bwd(const float* dy, const float* x, float* dx, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float cdf = 0.5f * (1.0f + erff(v * 0.7071067811865475f));
        float pdf = 0.3989422804014327f * expf(-0.5f * v * v);
        dx[i] = dy[i] * (cdf + v * pdf);
    }
}

__global__ void t_swiglu_fwd(const float* gate, const float* up, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sg = g / (1.0f + expf(-g));
        out[i] = sg * up[i];
    }
}

__global__ void t_swiglu_bwd(const float* dout, const float* gate, const float* up, float* d_gate, float* d_up, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        float dy = dout[i];
        float s = 1.0f / (1.0f + expf(-g));
        float sg = g * s;
        d_up[i] = dy * sg;
        d_gate[i] = dy * u * s * (1.0f + g * (1.0f - s));
    }
}

__global__ void t_rmsnorm_fwd(const float* x, const float* w, float* y, float* rstd, uint64_t rows, uint64_t cols, float eps) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || cols == 0) return;
    __shared__ float smem[256];
    uint64_t base = r * cols;
    float sum_sq = 0.0f;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[base + c];
        sum_sq += v * v;
    }
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)cols + eps);
    if (threadIdx.x == 0) rstd[r] = inv;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        y[base + c] = x[base + c] * inv * w[c];
    }
}

__global__ void t_rmsnorm_bwd_dx(const float* dy, const float* x, const float* w, const float* rstd, float* dx, uint64_t rows, uint64_t cols) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || cols == 0) return;
    __shared__ float smem[256];
    uint64_t base = r * cols;
    float inv = rstd[r];
    float dot = 0.0f;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        dot += dy[base + c] * w[c] * x[base + c];
    }
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float coeff = smem[0] * (inv * inv) / (float)cols;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        dx[base + c] = inv * (dy[base + c] * w[c] - x[base + c] * coeff);
    }
}

__global__ void t_rmsnorm_bwd_dw(const float* dy, const float* x, const float* rstd, float* dw, uint64_t rows, uint64_t cols) {
    uint64_t c = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t idx = r * cols + c;
        acc += dy[idx] * x[idx] * rstd[r];
    }
    dw[c] += acc;
}

__global__ void t_layernorm_fwd(const float* x, const float* w, const float* b, float* y, float* mean_out, float* rstd_out, uint64_t rows, uint64_t cols, float eps) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || cols == 0) return;
    __shared__ float smem[256];
    uint64_t base = r * cols;
    float s_val = 0.0f;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) s_val += x[base + c];
    smem[threadIdx.x] = s_val;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)cols;
    __syncthreads();
    float v_val = 0.0f;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = x[base + c] - mean;
        v_val += d * d;
    }
    smem[threadIdx.x] = v_val;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)cols + eps);
    if (threadIdx.x == 0) {
        mean_out[r] = mean;
        rstd_out[r] = inv;
    }
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        y[base + c] = (x[base + c] - mean) * inv * w[c] + b[c];
    }
}

__global__ void t_layernorm_bwd_dx(const float* dy, const float* x, const float* w, const float* mean_in, const float* rstd_in, float* dx, uint64_t rows, uint64_t cols) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || cols == 0) return;
    __shared__ float sm1[256];
    __shared__ float sm2[256];
    uint64_t base = r * cols;
    float mean = mean_in[r];
    float inv = rstd_in[r];
    float s1 = 0.0f, s2 = 0.0f;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float dyw = dy[base + c] * w[c];
        float xhat = (x[base + c] - mean) * inv;
        s1 += dyw;
        s2 += dyw * xhat;
    }
    sm1[threadIdx.x] = s1;
    sm2[threadIdx.x] = s2;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sm1[threadIdx.x] += sm1[threadIdx.x + s];
            sm2[threadIdx.x] += sm2[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_c = 1.0f / (float)cols;
    float m1 = sm1[0] * inv_c;
    float m2 = sm2[0] * inv_c;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float dyw = dy[base + c] * w[c];
        float xhat = (x[base + c] - mean) * inv;
        dx[base + c] = inv * (dyw - m1 - xhat * m2);
    }
}

__global__ void t_layernorm_bwd_dwb(const float* dy, const float* x, const float* mean_in, const float* rstd_in, float* dw, float* db, uint64_t rows, uint64_t cols) {
    uint64_t c = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float aw = 0.0f, ab = 0.0f;
    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t idx = r * cols + c;
        float g = dy[idx];
        aw += g * (x[idx] - mean_in[r]) * rstd_in[r];
        ab += g;
    }
    dw[c] += aw;
    db[c] += ab;
}

__global__ void t_batchnorm2d_fwd(
    const float* x, const float* w, const float* b,
    float* running_mean, float* running_var,
    float* y, float* save_mean, float* save_rstd,
    uint64_t batch, uint64_t ch, uint64_t hw,
    float eps, float momentum, int32_t training
) {
    uint64_t c = (uint64_t)blockIdx.x;
    if (c >= ch || hw == 0) return;
    __shared__ float smem[256];
    uint64_t m_total = batch * hw;
    float mean = running_mean[c];
    float inv = 1.0f;
    if (training != 0) {
        float s_val = 0.0f;
        for (uint64_t idx = threadIdx.x; idx < m_total; idx += blockDim.x) {
            uint64_t n = idx / hw;
            uint64_t j = idx % hw;
            s_val += x[(n * ch + c) * hw + j];
        }
        smem[threadIdx.x] = s_val;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
            __syncthreads();
        }
        mean = smem[0] / (float)m_total;
        __syncthreads();
        float v_val = 0.0f;
        for (uint64_t idx = threadIdx.x; idx < m_total; idx += blockDim.x) {
            uint64_t n = idx / hw;
            uint64_t j = idx % hw;
            float d = x[(n * ch + c) * hw + j] - mean;
            v_val += d * d;
        }
        smem[threadIdx.x] = v_val;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
            __syncthreads();
        }
        float var = smem[0] / (float)m_total;
        inv = rsqrtf(var + eps);
        if (threadIdx.x == 0) {
            save_mean[c] = mean;
            save_rstd[c] = inv;
            float var_unbiased = (m_total > 1) ? (var * ((float)m_total / (float)(m_total - 1))) : var;
            running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c] = (1.0f - momentum) * running_var[c] + momentum * var_unbiased;
        }
    } else {
        inv = rsqrtf(running_var[c] + eps);
        if (threadIdx.x == 0) {
            save_mean[c] = mean;
            save_rstd[c] = inv;
        }
    }
    float wc = w[c];
    float bc = b[c];
    for (uint64_t idx = threadIdx.x; idx < m_total; idx += blockDim.x) {
        uint64_t n = idx / hw;
        uint64_t j = idx % hw;
        uint64_t off = (n * ch + c) * hw + j;
        y[off] = (x[off] - mean) * inv * wc + bc;
    }
}

__global__ void t_batchnorm2d_bwd(
    const float* dy, const float* x, const float* w,
    const float* save_mean, const float* save_rstd,
    float* dx, float* dw, float* db,
    uint64_t batch, uint64_t ch, uint64_t hw
) {
    uint64_t c = (uint64_t)blockIdx.x;
    if (c >= ch || hw == 0) return;
    __shared__ float sm1[256];
    __shared__ float sm2[256];
    uint64_t m_total = batch * hw;
    float mean = save_mean[c];
    float inv = save_rstd[c];
    float s_dy = 0.0f;
    float s_dy_xh = 0.0f;
    for (uint64_t idx = threadIdx.x; idx < m_total; idx += blockDim.x) {
        uint64_t n = idx / hw;
        uint64_t j = idx % hw;
        uint64_t off = (n * ch + c) * hw + j;
        float g = dy[off];
        float xhat = (x[off] - mean) * inv;
        s_dy += g;
        s_dy_xh += g * xhat;
    }
    sm1[threadIdx.x] = s_dy;
    sm2[threadIdx.x] = s_dy_xh;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sm1[threadIdx.x] += sm1[threadIdx.x + s];
            sm2[threadIdx.x] += sm2[threadIdx.x + s];
        }
        __syncthreads();
    }
    float total_dy = sm1[0];
    float total_dy_xh = sm2[0];
    if (threadIdx.x == 0) {
        dw[c] += total_dy_xh;
        db[c] += total_dy;
    }
    float inv_m = 1.0f / (float)m_total;
    float scale_w = w[c] * inv;
    for (uint64_t idx = threadIdx.x; idx < m_total; idx += blockDim.x) {
        uint64_t n = idx / hw;
        uint64_t j = idx % hw;
        uint64_t off = (n * ch + c) * hw + j;
        float xhat = (x[off] - mean) * inv;
        dx[off] = scale_w * (dy[off] - (total_dy + xhat * total_dy_xh) * inv_m);
    }
}

__global__ void t_rope_fwd(const float* x, float* y, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_rows || seq_len == 0 || head_dim < 2) return;
    uint64_t pos = row % seq_len;
    uint64_t half = head_dim / 2;
    uint64_t base = row * head_dim;
    for (uint64_t d = 0; d < half; ++d) {
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = x[base + d];
        float x1 = x[base + d + half];
        y[base + d] = x0 * c - x1 * s;
        y[base + d + half] = x0 * s + x1 * c;
    }
}

__global__ void t_rope_bwd(const float* dy, float* dx, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_rows || seq_len == 0 || head_dim < 2) return;
    uint64_t pos = row % seq_len;
    uint64_t half = head_dim / 2;
    uint64_t base = row * head_dim;
    for (uint64_t d = 0; d < half; ++d) {
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float g0 = dy[base + d];
        float g1 = dy[base + d + half];
        dx[base + d] = g0 * c + g1 * s;
        dx[base + d + half] = -g0 * s + g1 * c;
    }
}

__global__ void t_sdpa_fwd(
    const float* q, const float* k, const float* v,
    float* out, float* lse,
    uint64_t batch, uint64_t heads, uint64_t kv_heads,
    uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, float scale
) {
    // 1 block of 64 threads per (b, h, sq) row — coalesced reads + online softmax.
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * heads * seq_q;
    if (gid >= total || kv_heads == 0 || head_dim == 0) return;
    __shared__ float smem[64];
    uint32_t tid = threadIdx.x;
    uint64_t sq = gid % seq_q;
    uint64_t bh = gid / seq_q;
    uint64_t h = bh % heads;
    uint64_t b = bh / heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = gid * head_dim;
    uint64_t kv_base = (b * kv_heads + kv_h) * seq_k * head_dim;
    uint64_t max_sk = (is_causal != 0 && (sq + 1) < seq_k) ? (sq + 1) : seq_k;

    float q_reg0 = (tid < head_dim) ? q[q_base + tid] : 0.0f;
    float o_reg0 = 0.0f;
    float q_reg1 = (tid + 64u < head_dim) ? q[q_base + tid + 64u] : 0.0f;
    float o_reg1 = 0.0f;
    int fast_d128 = (head_dim <= 128u);
    if (!fast_d128) {
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] = 0.0f;
    }

    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < max_sk; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        if (fast_d128) {
            if (tid < head_dim) dot += q_reg0 * k[k_row + tid];
            if (tid + 64u < head_dim) dot += q_reg1 * k[k_row + tid + 64u];
        } else {
            for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * k[k_row + d];
        }
        smem[tid] = dot;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        float score = smem[0] * scale;
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float p = expf(score - new_max);
        denom = denom * corr + p;
        if (fast_d128) {
            if (tid < head_dim) o_reg0 = o_reg0 * corr + p * v[k_row + tid];
            if (tid + 64u < head_dim) o_reg1 = o_reg1 * corr + p * v[k_row + tid + 64u];
        } else {
            for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
                out[q_base + d] = out[q_base + d] * corr + p * v[k_row + d];
            }
        }
        row_max = new_max;
        __syncthreads();
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    if (fast_d128) {
        if (tid < head_dim) out[q_base + tid] = o_reg0 * inv;
        if (tid + 64u < head_dim) out[q_base + tid + 64u] = o_reg1 * inv;
    } else {
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] *= inv;
    }
    if (tid == 0u) lse[gid] = row_max + logf(denom > 0.0f ? denom : 1.0f);
}

__global__ void t_sdpa_bwd_delta(const float* dout, const float* out, float* delta, uint64_t total_rows, uint64_t head_dim) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_rows) return;
    uint64_t base = gid * head_dim;
    float acc = 0.0f;
    for (uint64_t d = 0; d < head_dim; ++d) acc += dout[base + d] * out[base + d];
    delta[gid] = acc;
}

__global__ void t_sdpa_bwd_dq(
    const float* dout, const float* q, const float* k, const float* v,
    const float* lse, const float* delta, float* dq,
    uint64_t batch, uint64_t heads, uint64_t kv_heads,
    uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, float scale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * heads * seq_q;
    if (gid >= total || kv_heads == 0 || head_dim == 0) return;
    __shared__ float sm_qk[64];
    __shared__ float sm_dv[64];
    uint32_t tid = threadIdx.x;
    uint64_t sq = gid % seq_q;
    uint64_t bh = gid / seq_q;
    uint64_t h = bh % heads;
    uint64_t b = bh / heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = gid * head_dim;
    uint64_t kv_base = (b * kv_heads + kv_h) * seq_k * head_dim;
    uint64_t max_sk = (is_causal != 0 && (sq + 1) < seq_k) ? (sq + 1) : seq_k;
    float row_lse = lse[gid];
    float row_d = delta[gid];

    int fast_d128 = (head_dim <= 128u);
    float q0 = (tid < head_dim) ? q[q_base + tid] : 0.0f;
    float do0 = (tid < head_dim) ? dout[q_base + tid] : 0.0f;
    float dq0 = 0.0f;
    float q1 = (tid + 64u < head_dim) ? q[q_base + tid + 64u] : 0.0f;
    float do1 = (tid + 64u < head_dim) ? dout[q_base + tid + 64u] : 0.0f;
    float dq1 = 0.0f;
    if (!fast_d128) {
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dq[q_base + d] = 0.0f;
    }

    for (uint64_t sk = 0; sk < max_sk; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot_qk = 0.0f;
        float dot_dv = 0.0f;
        if (fast_d128) {
            if (tid < head_dim) {
                dot_qk += q0 * k[k_row + tid];
                dot_dv += do0 * v[k_row + tid];
            }
            if (tid + 64u < head_dim) {
                dot_qk += q1 * k[k_row + tid + 64u];
                dot_dv += do1 * v[k_row + tid + 64u];
            }
        } else {
            for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
                dot_qk += q[q_base + d] * k[k_row + d];
                dot_dv += dout[q_base + d] * v[k_row + d];
            }
        }
        sm_qk[tid] = dot_qk;
        sm_dv[tid] = dot_dv;
        __syncthreads();
        for (uint32_t s = 32u; s > 0u; s >>= 1) {
            if (tid < s) {
                sm_qk[tid] += sm_qk[tid + s];
                sm_dv[tid] += sm_dv[tid + s];
            }
            __syncthreads();
        }
        float p = expf(sm_qk[0] * scale - row_lse);
        float ds = p * (sm_dv[0] - row_d) * scale;
        if (fast_d128) {
            if (tid < head_dim) dq0 += ds * k[k_row + tid];
            if (tid + 64u < head_dim) dq1 += ds * k[k_row + tid + 64u];
        } else {
            for (uint64_t d = tid; d < head_dim; d += blockDim.x) dq[q_base + d] += ds * k[k_row + d];
        }
        __syncthreads();
    }
    if (fast_d128) {
        if (tid < head_dim) dq[q_base + tid] = dq0;
        if (tid + 64u < head_dim) dq[q_base + tid + 64u] = dq1;
    }
}

__global__ void t_sdpa_bwd_dkv(
    const float* dout, const float* q, const float* k, const float* v,
    const float* lse, const float* delta, float* dk, float* dv,
    uint64_t batch, uint64_t heads, uint64_t kv_heads,
    uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, float scale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * kv_heads * seq_k;
    if (gid >= total || kv_heads == 0 || head_dim == 0) return;
    __shared__ float sm_qk[64];
    __shared__ float sm_dv[64];
    uint32_t tid = threadIdx.x;
    uint64_t sk = gid % seq_k;
    uint64_t bkv = gid / seq_k;
    uint64_t kv_h = bkv % kv_heads;
    uint64_t b = bkv / kv_heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_row = gid * head_dim;
    uint64_t min_sq = (is_causal != 0) ? sk : 0;

    int fast_d128 = (head_dim <= 128u);
    float k0 = (tid < head_dim) ? k[kv_row + tid] : 0.0f;
    float v0 = (tid < head_dim) ? v[kv_row + tid] : 0.0f;
    float dk0 = 0.0f, dv0 = 0.0f;
    float k1 = (tid + 64u < head_dim) ? k[kv_row + tid + 64u] : 0.0f;
    float v1 = (tid + 64u < head_dim) ? v[kv_row + tid + 64u] : 0.0f;
    float dk1 = 0.0f, dv1 = 0.0f;
    if (!fast_d128) {
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            dk[kv_row + d] = 0.0f;
            dv[kv_row + d] = 0.0f;
        }
    }

    for (uint64_t g = 0; g < group; ++g) {
        uint64_t h = kv_h * group + g;
        uint64_t q_head = (b * heads + h) * seq_q;
        for (uint64_t sq = min_sq; sq < seq_q; ++sq) {
            uint64_t q_gid = q_head + sq;
            uint64_t q_row = q_gid * head_dim;
            float dot_qk = 0.0f;
            float dot_dv = 0.0f;
            if (fast_d128) {
                if (tid < head_dim) {
                    dot_qk += q[q_row + tid] * k0;
                    dot_dv += dout[q_row + tid] * v0;
                }
                if (tid + 64u < head_dim) {
                    dot_qk += q[q_row + tid + 64u] * k1;
                    dot_dv += dout[q_row + tid + 64u] * v1;
                }
            } else {
                for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
                    dot_qk += q[q_row + d] * k[kv_row + d];
                    dot_dv += dout[q_row + d] * v[kv_row + d];
                }
            }
            sm_qk[tid] = dot_qk;
            sm_dv[tid] = dot_dv;
            __syncthreads();
            for (uint32_t s = 32u; s > 0u; s >>= 1) {
                if (tid < s) {
                    sm_qk[tid] += sm_qk[tid + s];
                    sm_dv[tid] += sm_dv[tid + s];
                }
                __syncthreads();
            }
            float p = expf(sm_qk[0] * scale - lse[q_gid]);
            float ds = p * (sm_dv[0] - delta[q_gid]) * scale;
            if (fast_d128) {
                if (tid < head_dim) {
                    dv0 += p * dout[q_row + tid];
                    dk0 += ds * q[q_row + tid];
                }
                if (tid + 64u < head_dim) {
                    dv1 += p * dout[q_row + tid + 64u];
                    dk1 += ds * q[q_row + tid + 64u];
                }
            } else {
                for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
                    dv[kv_row + d] += p * dout[q_row + d];
                    dk[kv_row + d] += ds * q[q_row + d];
                }
            }
            __syncthreads();
        }
    }
    if (fast_d128) {
        if (tid < head_dim) {
            dk[kv_row + tid] = dk0;
            dv[kv_row + tid] = dv0;
        }
        if (tid + 64u < head_dim) {
            dk[kv_row + tid + 64u] = dk1;
            dv[kv_row + tid + 64u] = dv1;
        }
    }
}

__global__ void t_qkv_split_f32(
    const float* inp, float* out,
    uint64_t batch, uint64_t seq_len, uint64_t heads, uint64_t head_dim
) {
    // [B, S, H*D] -> [B, H, S, D]
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * seq_len * heads * head_dim;
    if (i >= total) return;
    uint64_t d = i % head_dim;
    uint64_t t = i / head_dim;
    uint64_t s = t % seq_len;
    t /= seq_len;
    uint64_t h = t % heads;
    uint64_t b = t / heads;
    uint64_t src_idx = ((b * seq_len + s) * heads + h) * head_dim + d;
    out[i] = inp[src_idx];
}

__global__ void t_qkv_merge_f32(
    const float* inp, float* out,
    uint64_t batch, uint64_t seq_len, uint64_t heads, uint64_t head_dim
) {
    // [B, H, S, D] -> [B, S, H*D]
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * seq_len * heads * head_dim;
    if (i >= total) return;
    uint64_t d = i % head_dim;
    uint64_t t = i / head_dim;
    uint64_t h = t % heads;
    t /= heads;
    uint64_t s = t % seq_len;
    uint64_t b = t / seq_len;
    uint64_t src_idx = ((b * heads + h) * seq_len + s) * head_dim + d;
    out[i] = inp[src_idx];
}

__global__ void t_im2col_nhwc_f32(
    const float* inp, float* col,
    uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in,
    uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w
) {
    // col shape: [batch * h_out * w_out, c_in * kh * kw]
    uint64_t k_dim = c_in * kh * kw;
    uint64_t m_dim = batch * h_out * w_out;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m_dim * k_dim) return;
    uint64_t col_k = idx % k_dim;
    uint64_t col_m = idx / k_dim;
    uint64_t kw_i = col_k % kw;
    uint64_t tk = col_k / kw;
    uint64_t kh_i = tk % kh;
    uint64_t ci = tk / kh;
    uint64_t wo = col_m % w_out;
    uint64_t tm = col_m / w_out;
    uint64_t ho = tm % h_out;
    uint64_t n = tm / h_out;
    int64_t hi = (int64_t)ho * stride_h - pad_h + (int64_t)kh_i;
    int64_t wi = (int64_t)wo * stride_w - pad_w + (int64_t)kw_i;
    float v = 0.0f;
    if (hi >= 0 && hi < (int64_t)h_in && wi >= 0 && wi < (int64_t)w_in) {
        v = inp[((n * c_in + ci) * h_in + (uint64_t)hi) * w_in + (uint64_t)wi];
    }
    col[idx] = v;
}

__global__ void t_col2im_nhwc_f32(
    const float* col, float* dx,
    uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in,
    uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w
) {
    uint64_t k_dim = c_in * kh * kw;
    uint64_t m_dim = batch * h_out * w_out;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m_dim * k_dim) return;
    uint64_t col_k = idx % k_dim;
    uint64_t col_m = idx / k_dim;
    uint64_t kw_i = col_k % kw;
    uint64_t tk = col_k / kw;
    uint64_t kh_i = tk % kh;
    uint64_t ci = tk / kh;
    uint64_t wo = col_m % w_out;
    uint64_t tm = col_m / w_out;
    uint64_t ho = tm % h_out;
    uint64_t n = tm / h_out;
    int64_t hi = (int64_t)ho * stride_h - pad_h + (int64_t)kh_i;
    int64_t wi = (int64_t)wo * stride_w - pad_w + (int64_t)kw_i;
    if (hi >= 0 && hi < (int64_t)h_in && wi >= 0 && wi < (int64_t)w_in) {
        uint64_t off = ((n * c_in + ci) * h_in + (uint64_t)hi) * w_in + (uint64_t)wi;
        atomicAdd(&dx[off], col[idx]);
    }
}

__global__ void t_nhwc_to_nchw_bias_f32(
    const float* inp, const float* bias, int32_t has_bias, float* out,
    uint64_t batch, uint64_t ch, uint64_t hw
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * hw;
    if (i >= total) return;
    uint64_t j = i % hw;
    uint64_t t = i / hw;
    uint64_t c = t % ch;
    uint64_t n = t / ch;
    float v = inp[(n * hw + j) * ch + c];
    if (has_bias != 0) v += bias[c];
    out[i] = v;
}

__global__ void t_nchw_to_nhwc_f32(
    const float* inp, float* out,
    uint64_t batch, uint64_t ch, uint64_t hw
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * hw;
    if (i >= total) return;
    uint64_t c = i % ch;
    uint64_t t = i / ch;
    uint64_t j = t % hw;
    uint64_t n = t / hw;
    out[i] = inp[(n * ch + c) * hw + j];
}

__global__ void t_global_avg_pool2d_fwd(const float* x, float* y, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ch || hw == 0) return;
    uint64_t base = i * hw;
    float acc = 0.0f;
    for (uint64_t j = 0; j < hw; ++j) acc += x[base + j];
    y[i] = acc / (float)hw;
}

__global__ void t_global_avg_pool2d_bwd(const float* dy, float* dx, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ch * hw || hw == 0) return;
    dx[i] = dy[i / hw] / (float)hw;
}

__global__ void t_embedding_fwd(const float* weight, const uint32_t* ids, float* out, uint64_t n_ids, uint64_t dim) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t tok = ids[i / dim];
    uint64_t d = i % dim;
    out[i] = weight[(uint64_t)tok * dim + d];
}

__global__ void t_embedding_bwd(const float* dout, const uint32_t* ids, float* dweight, uint64_t n_ids, uint64_t dim) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t tok = ids[i / dim];
    uint64_t d = i % dim;
    atomicAdd(&dweight[(uint64_t)tok * dim + d], dout[i]);
}

__global__ void t_cross_entropy_fwd_bwd(
    const float* logits, const uint32_t* targets, float* dlogits, float* loss_out,
    uint64_t rows, uint64_t vocab, float loss_scale
) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || vocab == 0) return;
    __shared__ float smem[256];
    uint64_t base = r * vocab;
    float local_max = -3.4028235e38f;
    for (uint64_t v = threadIdx.x; v < vocab; v += blockDim.x) {
        float val = logits[base + v];
        if (val > local_max) local_max = val;
    }
    smem[threadIdx.x] = local_max;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && smem[threadIdx.x + s] > smem[threadIdx.x]) smem[threadIdx.x] = smem[threadIdx.x + s];
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (uint64_t v = threadIdx.x; v < vocab; v += blockDim.x) {
        local_sum += expf(logits[base + v] - row_max);
    }
    smem[threadIdx.x] = local_sum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float denom = smem[0];
    uint32_t tgt = targets[r];
    if (threadIdx.x == 0) {
        float nll = -(logits[base + (uint64_t)tgt] - row_max - logf(denom));
        atomicAdd(loss_out, nll / (float)rows);
    }
    float inv_denom = 1.0f / denom;
    float coeff = loss_scale / (float)rows;
    for (uint64_t v = threadIdx.x; v < vocab; v += blockDim.x) {
        float p = expf(logits[base + v] - row_max) * inv_denom;
        if (v == (uint64_t)tgt) p -= 1.0f;
        dlogits[base + v] = p * coeff;
    }
}

__global__ void t_grad_norm_sq_check_f32(const float* g, float* norm_sq, uint32_t* found_inf, uint64_t n) {
    __shared__ float smem[256];
    float acc = 0.0f;
    uint32_t bad = 0u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = idx; i < n; i += stride) {
        float v = g[i];
        if (!isfinite(v)) bad = 1u;
        else acc += v * v;
    }
    if (bad) atomicExch(found_inf, 1u);
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(norm_sq, smem[0]);
}

__global__ void t_grad_unscale_clip_f32(float* g, float scale, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] *= scale;
}

__global__ void t_adamw_step_f32(
    float* p, const float* g, float* m, float* v,
    uint64_t n, float lr, float beta1, float beta2, float eps,
    float wd, float bc1, float bc2
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float pv = p[i] * (1.0f - lr * wd);
    float gv = g[i];
    float mv = beta1 * m[i] + (1.0f - beta1) * gv;
    float vv = beta2 * v[i] + (1.0f - beta2) * gv * gv;
    m[i] = mv;
    v[i] = vv;
    p[i] = pv - lr * (mv / bc1) / (sqrtf(vv / bc2) + eps);
}

__global__ void t_adamw_step_cond_f32(
    float* p, const float* g, float* m, float* v,
    const uint32_t* found_inf,
    uint64_t n, float lr, float beta1, float beta2, float eps,
    float wd, float bc1, float bc2
) {
    if (found_inf[0] != 0u) return;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float pv = p[i] * (1.0f - lr * wd);
    float gv = g[i];
    float mv = beta1 * m[i] + (1.0f - beta1) * gv;
    float vv = beta2 * v[i] + (1.0f - beta2) * gv * gv;
    m[i] = mv;
    v[i] = vv;
    p[i] = pv - lr * (mv / bc1) / (sqrtf(vv / bc2) + eps);
}

__global__ void t_im2col_from_nhwc_f32(
    const float* inp, float* col,
    uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in,
    uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w
) {
    // inp: [batch, h_in, w_in, c_in]; col: [batch * h_out * w_out, c_in * kh * kw]
    uint32_t k_dim = (uint32_t)(c_in * kh * kw);
    uint32_t m_dim = (uint32_t)(batch * h_out * w_out);
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = m_dim * k_dim;
    if (idx >= total) return;
    uint32_t col_k = idx % k_dim;
    uint32_t col_m = idx / k_dim;
    uint32_t h_u = (uint32_t)h_in;
    uint32_t w_u = (uint32_t)w_in;
    uint32_t ci_u = (uint32_t)c_in;
    if (kh == 3u && kw == 3u && stride_h == 1 && stride_w == 1 && pad_h == 1 && pad_w == 1) {
        uint32_t ci = col_k / 9u;
        uint32_t tap = col_k - ci * 9u;
        uint32_t kh_i = tap / 3u;
        uint32_t kw_i = tap - kh_i * 3u;
        uint32_t wo = col_m % w_u;
        uint32_t tm = col_m / w_u;
        uint32_t ho = tm % h_u;
        uint32_t n = tm / h_u;
        int32_t hi = (int32_t)ho - 1 + (int32_t)kh_i;
        int32_t wi = (int32_t)wo - 1 + (int32_t)kw_i;
        float val = 0.0f;
        if ((uint32_t)hi < h_u && (uint32_t)wi < w_u) {
            val = inp[((n * h_u + (uint32_t)hi) * w_u + (uint32_t)wi) * ci_u + ci];
        }
        col[idx] = val;
        return;
    }
    uint32_t kw_u = (uint32_t)kw;
    uint32_t kh_u = (uint32_t)kh;
    uint32_t ho_u = (uint32_t)h_out;
    uint32_t wo_u = (uint32_t)w_out;
    uint32_t kw_i = col_k % kw_u;
    uint32_t tk = col_k / kw_u;
    uint32_t kh_i = tk % kh_u;
    uint32_t ci = tk / kh_u;
    uint32_t wo = col_m % wo_u;
    uint32_t tm = col_m / wo_u;
    uint32_t ho = tm % ho_u;
    uint32_t n = tm / ho_u;
    int32_t hi = (int32_t)ho * stride_h - pad_h + (int32_t)kh_i;
    int32_t wi = (int32_t)wo * stride_w - pad_w + (int32_t)kw_i;
    float val = 0.0f;
    if ((uint32_t)hi < h_u && (uint32_t)wi < w_u) {
        val = inp[((n * h_u + (uint32_t)hi) * w_u + (uint32_t)wi) * ci_u + ci];
    }
    col[idx] = val;
}

__global__ void t_col2im_to_nhwc_f32(
    const float* col, float* dx,
    uint64_t batch, uint64_t c_in, uint64_t h_in, uint64_t w_in,
    uint64_t kh, uint64_t kw, uint64_t h_out, uint64_t w_out,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w
) {
    // Deterministic gather col2im: zero atomicAdd, zero pre-zeroing!
    uint32_t ci_u = (uint32_t)c_in;
    uint32_t h_u = (uint32_t)h_in;
    uint32_t w_u = (uint32_t)w_in;
    uint32_t total = (uint32_t)batch * h_u * w_u * ci_u;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t ci = idx % ci_u;
    uint32_t tmp = idx / ci_u;
    uint32_t wi = tmp % w_u;
    tmp /= w_u;
    uint32_t hi = tmp % h_u;
    uint32_t n = tmp / h_u;
    if (kh == 3u && kw == 3u && stride_h == 1 && stride_w == 1 && pad_h == 1 && pad_w == 1) {
        uint32_t k_dim = ci_u * 9u;
        uint32_t n_base = n * h_u * w_u;
        uint32_t c_base = ci * 9u;
        float acc = 0.0f;
        #pragma unroll
        for (int32_t kh_i = 0; kh_i < 3; ++kh_i) {
            int32_t ho = (int32_t)hi + 1 - kh_i;
            if ((uint32_t)ho < h_u) {
                uint32_t row_base = (n_base + (uint32_t)ho * w_u) * k_dim + c_base + (uint32_t)kh_i * 3u;
                #pragma unroll
                for (int32_t kw_i = 0; kw_i < 3; ++kw_i) {
                    int32_t wo = (int32_t)wi + 1 - kw_i;
                    if ((uint32_t)wo < w_u) {
                        acc += col[row_base + (uint32_t)wo * k_dim + (uint32_t)kw_i];
                    }
                }
            }
        }
        dx[idx] = acc;
        return;
    }
    uint32_t kh_u = (uint32_t)kh;
    uint32_t kw_u = (uint32_t)kw;
    uint32_t ho_u = (uint32_t)h_out;
    uint32_t wo_u = (uint32_t)w_out;
    uint32_t k_dim = ci_u * kh_u * kw_u;
    uint32_t hw_out = ho_u * wo_u;
    uint32_t c_base = ci * kh_u * kw_u;
    float acc = 0.0f;
    for (uint32_t kh_i = 0u; kh_i < kh_u; ++kh_i) {
        int32_t num_h = (int32_t)hi + pad_h - (int32_t)kh_i;
        if (num_h < 0 || (num_h % stride_h) != 0) continue;
        int32_t ho = num_h / stride_h;
        if ((uint32_t)ho >= ho_u) continue;
        for (uint32_t kw_i = 0u; kw_i < kw_u; ++kw_i) {
            int32_t num_w = (int32_t)wi + pad_w - (int32_t)kw_i;
            if (num_w < 0 || (num_w % stride_w) != 0) continue;
            int32_t wo = num_w / stride_w;
            if ((uint32_t)wo >= wo_u) continue;
            uint32_t col_m = n * hw_out + (uint32_t)ho * wo_u + (uint32_t)wo;
            uint32_t col_k = c_base + kh_i * kw_u + kw_i;
            acc += col[(uint64_t)col_m * (uint64_t)k_dim + (uint64_t)col_k];
        }
    }
    dx[idx] = acc;
}

__device__ __forceinline__ void welford_combine(
    float mean_a, float m2_a, float cnt_a,
    float mean_b, float m2_b, float cnt_b,
    float* out_mean, float* out_m2, float* out_cnt
) {
    float tot = cnt_a + cnt_b;
    if (tot <= 0.0f) {
        *out_mean = 0.0f; *out_m2 = 0.0f; *out_cnt = 0.0f;
        return;
    }
    float delta = mean_b - mean_a;
    *out_mean = mean_a + delta * (cnt_b / tot);
    *out_m2 = m2_a + m2_b + delta * delta * (cnt_a * cnt_b / tot);
    *out_cnt = tot;
}

__global__ void t_bn_nhwc_fwd_stats(
    const float* x,
    float* part_mean, float* part_m2, float* part_cnt,
    uint64_t m_total, uint64_t ch, uint32_t splits
) {
    // Grid: (ceil(ch / 32), splits), Block: 256 (32 ch lanes x 8 row lanes). Coalesced, all SMs active.
    uint32_t c_lane = threadIdx.x & 31u;
    uint32_t r_lane = threadIdx.x >> 5;
    uint32_t c_tile = blockIdx.x;
    uint32_t sp = blockIdx.y;
    uint64_t c = (uint64_t)c_tile * 32u + (uint64_t)c_lane;
    bool active = (c < ch);
    __shared__ float sm_mean[8][32];
    __shared__ float sm_m2[8][32];
    __shared__ float sm_cnt[8][32];
    float mean = 0.0f, m2 = 0.0f, cnt = 0.0f;
    if (active) {
        uint64_t chunk = (m_total + (uint64_t)splits - 1u) / (uint64_t)splits;
        uint64_t m0 = (uint64_t)sp * chunk;
        uint64_t m1 = m0 + chunk;
        if (m1 > m_total) m1 = m_total;
        for (uint64_t m = m0 + r_lane; m < m1; m += 8u) {
            float v = x[m * ch + c];
            cnt += 1.0f;
            float d = v - mean;
            mean += d / cnt;
            float d2 = v - mean;
            m2 += d * d2;
        }
    }
    sm_mean[r_lane][c_lane] = mean;
    sm_m2[r_lane][c_lane] = m2;
    sm_cnt[r_lane][c_lane] = cnt;
    __syncthreads();
    if (r_lane == 0u && active) {
        float bm = sm_mean[0][c_lane];
        float bm2 = sm_m2[0][c_lane];
        float bc = sm_cnt[0][c_lane];
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            welford_combine(bm, bm2, bc, sm_mean[r][c_lane], sm_m2[r][c_lane], sm_cnt[r][c_lane], &bm, &bm2, &bc);
        }
        uint64_t slot = ((uint64_t)c_tile * (uint64_t)splits + (uint64_t)sp) * 32u + (uint64_t)c_lane;
        part_mean[slot] = bm;
        part_m2[slot] = bm2;
        part_cnt[slot] = bc;
    }
}

__global__ void t_bn_nhwc_fwd_finalize(
    const float* part_mean, const float* part_m2, const float* part_cnt,
    float* running_mean, float* running_var,
    float* save_mean, float* save_rstd,
    const float* w, const float* b, float* scale_out, float* shift_out,
    uint64_t m_total, uint64_t ch, uint32_t splits, float eps, float momentum, int32_t training
) {
    uint64_t c = (uint64_t)blockIdx.x * 32u + (uint64_t)threadIdx.x;
    if (c >= ch) return;
    uint32_t c_tile = blockIdx.x;
    uint32_t c_lane = threadIdx.x;
    float mean = running_mean[c];
    float inv = 1.0f;
    if (training != 0) {
        uint64_t base = (uint64_t)c_tile * (uint64_t)splits * 32u + (uint64_t)c_lane;
        float bm = part_mean[base];
        float bm2 = part_m2[base];
        float bc = part_cnt[base];
        for (uint32_t sp = 1u; sp < splits; ++sp) {
            uint64_t slot = base + (uint64_t)sp * 32u;
            welford_combine(bm, bm2, bc, part_mean[slot], part_m2[slot], part_cnt[slot], &bm, &bm2, &bc);
        }
        mean = bm;
        float var = (bc > 0.0f) ? (bm2 / bc) : 0.0f;
        inv = rsqrtf(var + eps);
        save_mean[c] = mean;
        save_rstd[c] = inv;
        float var_unbiased = (m_total > 1u) ? (var * ((float)m_total / (float)(m_total - 1u))) : var;
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
        running_var[c] = (1.0f - momentum) * running_var[c] + momentum * var_unbiased;
    } else {
        inv = rsqrtf(running_var[c] + eps);
        save_mean[c] = mean;
        save_rstd[c] = inv;
    }
    float sc = w[c] * inv;
    scale_out[c] = sc;
    shift_out[c] = b[c] - mean * sc;
}

__global__ void t_bn_nhwc_fwd_apply(
    const float* x, const float* scale_in, const float* shift_in, float* y,
    uint64_t total, uint32_t ch
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (uint32_t)total) return;
    uint32_t c = idx % ch;
    y[idx] = x[idx] * scale_in[c] + shift_in[c];
}

__global__ void t_bn_nhwc_bwd_stats(
    const float* dy, const float* x, const float* save_mean, const float* save_rstd,
    float* part_s1, float* part_s2,
    uint64_t m_total, uint64_t ch, uint32_t splits
) {
    uint32_t c_lane = threadIdx.x & 31u;
    uint32_t r_lane = threadIdx.x >> 5;
    uint32_t c_tile = blockIdx.x;
    uint32_t sp = blockIdx.y;
    uint64_t c = (uint64_t)c_tile * 32u + (uint64_t)c_lane;
    bool active = (c < ch);
    __shared__ float sb1[8][32];
    __shared__ float sb2[8][32];
    float s1 = 0.0f, s2 = 0.0f;
    if (active) {
        float mean = save_mean[c];
        float inv = save_rstd[c];
        uint64_t chunk = (m_total + (uint64_t)splits - 1u) / (uint64_t)splits;
        uint64_t m0 = (uint64_t)sp * chunk;
        uint64_t m1 = m0 + chunk;
        if (m1 > m_total) m1 = m_total;
        for (uint64_t m = m0 + r_lane; m < m1; m += 8u) {
            uint64_t off = m * ch + c;
            float g = dy[off];
            float xhat = (x[off] - mean) * inv;
            s1 += g;
            s2 += g * xhat;
        }
    }
    sb1[r_lane][c_lane] = s1;
    sb2[r_lane][c_lane] = s2;
    __syncthreads();
    if (r_lane == 0u && active) {
        float t1 = 0.0f, t2 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            t1 += sb1[r][c_lane];
            t2 += sb2[r][c_lane];
        }
        uint64_t slot = ((uint64_t)c_tile * (uint64_t)splits + (uint64_t)sp) * 32u + (uint64_t)c_lane;
        part_s1[slot] = t1;
        part_s2[slot] = t2;
    }
}

__global__ void t_bn_nhwc_bwd_finalize(
    const float* part_s1, const float* part_s2,
    float* dw, float* db, float* sum1_out, float* sum2_out,
    uint64_t ch, uint32_t splits
) {
    uint64_t c = (uint64_t)blockIdx.x * 32u + (uint64_t)threadIdx.x;
    if (c >= ch) return;
    uint32_t c_tile = blockIdx.x;
    uint32_t c_lane = threadIdx.x;
    uint64_t base = (uint64_t)c_tile * (uint64_t)splits * 32u + (uint64_t)c_lane;
    float t1 = 0.0f, t2 = 0.0f;
    for (uint32_t sp = 0u; sp < splits; ++sp) {
        uint64_t slot = base + (uint64_t)sp * 32u;
        t1 += part_s1[slot];
        t2 += part_s2[slot];
    }
    db[c] += t1;
    dw[c] += t2;
    sum1_out[c] = t1;
    sum2_out[c] = t2;
}

__global__ void t_bn_nhwc_bwd_apply(
    const float* dy, const float* x, const float* w,
    const float* save_mean, const float* save_rstd,
    const float* sum1_in, const float* sum2_in,
    float* dx, uint64_t total, uint32_t ch, float inv_m
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (uint32_t)total) return;
    uint32_t c = idx % ch;
    float inv = save_rstd[c];
    float xhat = (x[idx] - save_mean[c]) * inv;
    dx[idx] = w[c] * inv * (dy[idx] - (sum1_in[c] + xhat * sum2_in[c]) * inv_m);
}

__global__ void t_batchnorm2d_nhwc_fwd(
    const float* x, const float* w, const float* b,
    float* running_mean, float* running_var,
    float* y, float* save_mean, float* save_rstd,
    uint64_t batch, uint64_t ch, uint64_t hw,
    float eps, float momentum, int32_t training
) {
    // Legacy single-block fallback kept for symbol compatibility.
    uint32_t c_lane = threadIdx.x & 31u;
    uint32_t r_lane = threadIdx.x >> 5;
    uint64_t c = (uint64_t)blockIdx.x * 32u + (uint64_t)c_lane;
    bool active = (c < ch && hw > 0u);
    __shared__ float sm_buf[8][32];
    uint64_t m_total = batch * hw;
    float mean = active ? running_mean[c] : 0.0f;
    float inv = 1.0f;
    if (training != 0) {
        float s_val = 0.0f;
        if (active) {
            for (uint64_t m = r_lane; m < m_total; m += 8u) s_val += x[m * ch + c];
        }
        sm_buf[r_lane][c_lane] = s_val;
        __syncthreads();
        if (r_lane == 0u && active) {
            float total = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) total += sm_buf[r][c_lane];
            sm_buf[0][c_lane] = total / (float)m_total;
        }
        __syncthreads();
        if (active) mean = sm_buf[0][c_lane];
        __syncthreads();
        float v_val = 0.0f;
        if (active) {
            for (uint64_t m = r_lane; m < m_total; m += 8u) {
                float d = x[m * ch + c] - mean;
                v_val += d * d;
            }
        }
        sm_buf[r_lane][c_lane] = v_val;
        __syncthreads();
        if (r_lane == 0u && active) {
            float total_v = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) total_v += sm_buf[r][c_lane];
            float var = total_v / (float)m_total;
            float inv_local = rsqrtf(var + eps);
            sm_buf[0][c_lane] = inv_local;
            save_mean[c] = mean;
            save_rstd[c] = inv_local;
            float var_unbiased = (m_total > 1) ? (var * ((float)m_total / (float)(m_total - 1))) : var;
            running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c] = (1.0f - momentum) * running_var[c] + momentum * var_unbiased;
        }
        __syncthreads();
        if (active) inv = sm_buf[0][c_lane];
    } else if (active) {
        inv = rsqrtf(running_var[c] + eps);
        if (r_lane == 0u) {
            save_mean[c] = mean;
            save_rstd[c] = inv;
        }
    }
    if (active) {
        float scale_v = w[c] * inv;
        float shift_v = b[c] - mean * scale_v;
        for (uint64_t m = r_lane; m < m_total; m += 8u) {
            uint64_t off = m * ch + c;
            y[off] = x[off] * scale_v + shift_v;
        }
    }
}

__global__ void t_batchnorm2d_nhwc_bwd(
    const float* dy, const float* x, const float* w,
    const float* save_mean, const float* save_rstd,
    float* dx, float* dw, float* db,
    uint64_t batch, uint64_t ch, uint64_t hw
) {
    uint32_t c_lane = threadIdx.x & 31u;
    uint32_t r_lane = threadIdx.x >> 5;
    uint64_t c = (uint64_t)blockIdx.x * 32u + (uint64_t)c_lane;
    bool active = (c < ch && hw > 0u);
    __shared__ float sb1[8][32];
    __shared__ float sb2[8][32];
    uint64_t m_total = batch * hw;
    float mean = active ? save_mean[c] : 0.0f;
    float inv = active ? save_rstd[c] : 1.0f;
    float s_dy = 0.0f;
    float s_dy_xh = 0.0f;
    if (active) {
        for (uint64_t m = r_lane; m < m_total; m += 8u) {
            uint64_t off = m * ch + c;
            float g = dy[off];
            float xhat = (x[off] - mean) * inv;
            s_dy += g;
            s_dy_xh += g * xhat;
        }
    }
    sb1[r_lane][c_lane] = s_dy;
    sb2[r_lane][c_lane] = s_dy_xh;
    __syncthreads();
    if (r_lane == 0u && active) {
        float t1 = 0.0f;
        float t2 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            t1 += sb1[r][c_lane];
            t2 += sb2[r][c_lane];
        }
        sb1[0][c_lane] = t1;
        sb2[0][c_lane] = t2;
        dw[c] += t2;
        db[c] += t1;
    }
    __syncthreads();
    if (active) {
        float total_dy = sb1[0][c_lane];
        float total_dy_xh = sb2[0][c_lane];
        float inv_m = 1.0f / (float)m_total;
        float scale_w = w[c] * inv;
        for (uint64_t m = r_lane; m < m_total; m += 8u) {
            uint64_t off = m * ch + c;
            float xhat = (x[off] - mean) * inv;
            dx[off] = scale_w * (dy[off] - (total_dy + xhat * total_dy_xh) * inv_m);
        }
    }
}

__global__ void t_gap_nhwc_fwd(const float* x, float* y, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * ch || hw == 0) return;
    uint64_t c = idx % ch;
    uint64_t n = idx / ch;
    uint64_t base = n * hw * ch + c;
    float acc = 0.0f;
    for (uint64_t j = 0; j < hw; ++j) acc += x[base + j * ch];
    y[idx] = acc / (float)hw;
}

__global__ void t_gap_nhwc_bwd(const float* dy, float* dx, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * hw * ch;
    if (idx >= total || hw == 0) return;
    uint64_t c = idx % ch;
    uint64_t n = idx / (hw * ch);
    dx[idx] = dy[n * ch + c] / (float)hw;
}

} // extern "C"
