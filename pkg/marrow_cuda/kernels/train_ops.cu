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
    uint64_t c = (uint64_t)blockIdx.x * 32u + (uint64_t)threadIdx.x;
    __shared__ float sdw[8][32];
    float acc = 0.0f;
    if (c < cols) {
        uint64_t r_start = (uint64_t)blockIdx.y * 8u + (uint64_t)threadIdx.y;
        uint64_t r_stride = (uint64_t)gridDim.y * 8u;
        for (uint64_t r = r_start; r < rows; r += r_stride) {
            uint64_t idx = r * cols + c;
            acc += dy[idx] * x[idx] * rstd[r];
        }
    }
    sdw[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        float sum = sdw[0][threadIdx.x] + sdw[1][threadIdx.x] + sdw[2][threadIdx.x] + sdw[3][threadIdx.x] +
                    sdw[4][threadIdx.x] + sdw[5][threadIdx.x] + sdw[6][threadIdx.x] + sdw[7][threadIdx.x];
        atomicAdd(&dw[c], sum);
    }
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
    uint64_t half = head_dim >> 1;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_len == 0 || half == 0 || idx >= total_rows * half) return;
    uint64_t row = idx / half;
    uint64_t d = idx % half;
    uint64_t pos = row % seq_len;
    uint64_t base = row * head_dim;
    float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    float x0 = x[base + d];
    float x1 = x[base + d + half];
    y[base + d] = x0 * c - x1 * s;
    y[base + d + half] = x0 * s + x1 * c;
}

__global__ void t_rope_bwd(const float* dy, float* dx, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    uint64_t half = head_dim >> 1;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_len == 0 || half == 0 || idx >= total_rows * half) return;
    uint64_t row = idx / half;
    uint64_t d = idx % half;
    uint64_t pos = row % seq_len;
    uint64_t base = row * head_dim;
    float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    float g0 = dy[base + d];
    float g1 = dy[base + d + half];
    dx[base + d] = g0 * c + g1 * s;
    dx[base + d + half] = -g0 * s + g1 * c;
}

__global__ void t_sdpa_fwd(
    const float* q, const float* k, const float* v,
    float* out, float* lse,
    uint64_t batch, uint64_t heads, uint64_t kv_heads,
    uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, float scale, uint64_t window_size
) {
    // One 64-thread block per (b, h, sq) row with coalesced reads and online softmax.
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
    uint64_t min_sk = (window_size > 0u && (sq + 1u) > window_size) ? (sq + 1u - window_size) : 0u;
    uint64_t max_sk = (is_causal != 0 && (sq + 1u) < seq_k) ? (sq + 1u) : seq_k;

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
    for (uint64_t sk = min_sk; sk < max_sk; ++sk) {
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
    int32_t is_causal, float scale, uint64_t window_size
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * heads * seq_q;
    if (gid >= total || kv_heads == 0 || head_dim == 0) return;
    __shared__ float sm_qk[2];
    __shared__ float sm_dv[2];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint64_t sq = gid % seq_q;
    uint64_t bh = gid / seq_q;
    uint64_t h = bh % heads;
    uint64_t b = bh / heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = gid * head_dim;
    uint64_t kv_base = (b * kv_heads + kv_h) * seq_k * head_dim;
    uint64_t min_sk = (window_size > 0u && (sq + 1u) > window_size) ? (sq + 1u - window_size) : 0u;
    uint64_t max_sk = (is_causal != 0 && (sq + 1u) < seq_k) ? (sq + 1u) : seq_k;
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

    for (uint64_t sk = min_sk; sk < max_sk; ++sk) {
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
        for (int off = 16; off > 0; off >>= 1) {
            dot_qk += __shfl_down_sync(0xffffffffu, dot_qk, off);
            dot_dv += __shfl_down_sync(0xffffffffu, dot_dv, off);
        }
        if (lane == 0u) {
            sm_qk[warp] = dot_qk;
            sm_dv[warp] = dot_dv;
        }
        __syncthreads();
        float sum_qk = sm_qk[0] + sm_qk[1];
        float sum_dv = sm_dv[0] + sm_dv[1];
        float p = expf(sum_qk * scale - row_lse);
        float ds = p * (sum_dv - row_d) * scale;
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
    int32_t is_causal, float scale, uint64_t window_size
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * kv_heads * seq_k;
    if (gid >= total || kv_heads == 0 || head_dim == 0) return;
    __shared__ float sm_qk[2];
    __shared__ float sm_dv[2];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint64_t sk = gid % seq_k;
    uint64_t bkv = gid / seq_k;
    uint64_t kv_h = bkv % kv_heads;
    uint64_t b = bkv / kv_heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_row = gid * head_dim;
    uint64_t min_sq = (is_causal != 0) ? sk : 0u;
    uint64_t max_sq = (window_size > 0u && sk + window_size < seq_q) ? (sk + window_size) : seq_q;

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
        for (uint64_t sq = min_sq; sq < max_sq; ++sq) {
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
            for (int off = 16; off > 0; off >>= 1) {
                dot_qk += __shfl_down_sync(0xffffffffu, dot_qk, off);
                dot_dv += __shfl_down_sync(0xffffffffu, dot_dv, off);
            }
            if (lane == 0u) {
                sm_qk[warp] = dot_qk;
                sm_dv[warp] = dot_dv;
            }
            __syncthreads();
            float sum_qk = sm_qk[0] + sm_qk[1];
            float sum_dv = sm_dv[0] + sm_dv[1];
            float p = expf(sum_qk * scale - lse[q_gid]);
            float ds = p * (sum_dv - delta[q_gid]) * scale;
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

__global__ void t_embedding_fwd_f16(const __half* weight, const uint32_t* ids, float* out, uint64_t n_ids, uint64_t dim) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t tok = ids[i / dim];
    uint64_t d = i % dim;
    out[i] = __half2float(weight[(uint64_t)tok * dim + d]);
}

__global__ void t_embedding_fwd_q8(
    const int8_t* qdata, const float* scales, const uint32_t* ids, float* out, uint64_t n_ids, uint64_t dim
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t tok = ids[i / dim];
    uint64_t d = i % dim;
    out[i] = (float)qdata[tok * dim + d] * scales[tok];
}

__global__ void t_embedding_fwd_q4(
    const uint8_t* packed, const float* scales, const float* zeros,
    const uint32_t* ids, float* out, uint64_t n_ids, uint64_t dim, uint64_t group_size
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t tok = ids[i / dim];
    uint64_t d = i % dim;
    uint8_t byte = packed[tok * (dim >> 1) + (d >> 1)];
    uint32_t q = (d & 1u) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 0xFu);
    uint64_t g = tok * (dim / group_size) + (d / group_size);
    out[i] = (float)q * scales[g] + zeros[g];
}

__global__ void t_bf16_to_f16(const uint16_t* inp, __half* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __uint_as_float(((uint32_t)inp[i]) << 16);
    out[i] = __float2half_rn(v);
}

__global__ void t_bf16_to_f32(const uint16_t* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __uint_as_float(((uint32_t)inp[i]) << 16);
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
    // Issue independent spatial loads ahead of the serial, order-preserving sum.
    #pragma unroll 32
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

__global__ void t_kv_rope_append_f32(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, float* k_cache, float* v_cache,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float theta
) {
    uint64_t half = head_dim / 2u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_q = seq_q * heads * half;
    if (idx < total_q) {
        uint64_t d = idx % half;
        uint64_t tmp = idx / half;
        uint64_t h = tmp % heads;
        uint64_t s = tmp / heads;
        uint64_t pos = pos_offset + s;
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        uint64_t in_base = (s * heads + h) * head_dim;
        uint64_t out_base = (h * seq_q + s) * head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = seq_q * kv_heads * half;
    if (idx < total_kv) {
        uint64_t d = idx % half;
        uint64_t tmp = idx / half;
        uint64_t kh = tmp % kv_heads;
        uint64_t s = tmp / kv_heads;
        uint64_t pos = pos_offset + s;
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        uint64_t in_base = (s * kv_heads + kh) * head_dim;
        uint64_t cache_base = (kh * max_seq + pos) * head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half] = v_in[in_base + d + half];
    }
}

__global__ void t_kv_gqa_sdpa_f32(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    // 4-warp (128-thread) FlashDecoding: each warp processes strided KV positions with zero
    // shared-memory barriers inside the loop, then merges once at the end.
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = heads * seq_q;
    if (gid >= total || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][128];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t sq = gid % seq_q;
    uint64_t h = gid / seq_q;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = (h * seq_q + sq) * head_dim;
    uint64_t out_base = (sq * heads + h) * head_dim;
    uint64_t kv_base = kv_h * max_seq * head_dim;
    uint64_t valid_len = pos_offset + sq + 1u;

    if (head_dim <= 128u) {
        float q0 = (lane < head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * head_dim;
            float dot = 0.0f;
            if (lane < head_dim) dot += q0 * k_cache[k_row + lane];
            if (lane + 32u < head_dim) dot += q1 * k_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) dot += q2 * k_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) dot += q3 * k_cache[k_row + lane + 96u];
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            denom = denom * corr + prob;
            if (lane < head_dim) o0 = o0 * corr + prob * v_cache[k_row + lane];
            if (lane + 32u < head_dim) o1 = o1 * corr + prob * v_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) o2 = o2 * corr + prob * v_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) o3 = o3 * corr + prob * v_cache[k_row + lane + 96u];
            row_max = new_max;
        }
        if (lane == 0u) {
            sm_max[warp] = row_max;
            sm_den[warp] = denom;
        }
        if (lane < head_dim) sm_o[warp][lane] = o0;
        if (lane + 32u < head_dim) sm_o[warp][lane + 32u] = o1;
        if (lane + 64u < head_dim) sm_o[warp][lane + 64u] = o2;
        if (lane + 96u < head_dim) sm_o[warp][lane + 96u] = o3;
        __syncthreads();
        if (tid < head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            float acc = sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3;
            out[out_base + tid] = acc * inv;
        }
        return;
    }

    // Fallback for head_dim > 128
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * k_cache[k_row + d];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[out_base + d] = out[out_base + d] * corr + prob * v_cache[k_row + d];
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] *= inv;
}

__global__ void t_gemv_f32(
    const float* x, const float* w, float* y,
    uint64_t n, uint64_t k, int32_t add_to_out
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row0 = ((uint64_t)blockIdx.x * 4u + (uint64_t)wid) * 2u;
    uint64_t row1 = row0 + 1u;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row0 >= n) return;
    int has1 = (row1 < n);
    const float* x_row = x + seq * k;
    const float* w_row0 = w + row0 * k;
    const float* w_row1 = has1 ? (w + row1 * k) : w_row0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((k & 3u) == 0u) {
        uint64_t k4 = k >> 2;
        const float4* x4 = (const float4*)x_row;
        const float4* w40 = (const float4*)w_row0;
        const float4* w41 = (const float4*)w_row1;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            float4 v0 = w40[i];
            acc0 += xv.x * v0.x + xv.y * v0.y + xv.z * v0.z + xv.w * v0.w;
            if (has1) {
                float4 v1 = w41[i];
                acc1 += xv.x * v1.x + xv.y * v1.y + xv.z * v1.z + xv.w * v1.w;
            }
        }
    } else {
        for (uint64_t i = lane; i < k; i += 32u) {
            float xv = x_row[i];
            acc0 += xv * w_row0[i];
            if (has1) acc1 += xv * w_row1[i];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    if (lane == 0u) {
        uint64_t out0 = seq * n + row0;
        if (add_to_out != 0) y[out0] += acc0;
        else y[out0] = acc0;
        if (has1) {
            uint64_t out1 = seq * n + row1;
            if (add_to_out != 0) y[out1] += acc1;
            else y[out1] = acc1;
        }
    }
}

__global__ void t_gemv_f16w_f32(
    const float* x, const __half* w, float* y,
    uint64_t n, uint64_t k, int32_t add_to_out
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row0 = ((uint64_t)blockIdx.x * 4u + (uint64_t)wid) * 2u;
    uint64_t row1 = row0 + 1u;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row0 >= n) return;
    int has1 = (row1 < n);
    const float* x_row = x + seq * k;
    const __half* w_row0 = w + row0 * k;
    const __half* w_row1 = has1 ? (w + row1 * k) : w_row0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((k & 7u) == 0u) {
        uint64_t k8 = k >> 3;
        const float4* x4 = (const float4*)x_row;
        const uint4* w80 = (const uint4*)w_row0;
        const uint4* w81 = (const uint4*)w_row1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        #pragma unroll 2
#endif
        for (uint64_t i = lane; i < k8; i += 32u) {
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            uint4 r0 = w80[i];
            float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
            float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.z));
            float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.w));
            acc0 += xv0.x * a0.x + xv0.y * a0.y + xv0.z * b0.x + xv0.w * b0.y
                  + xv1.x * c0.x + xv1.y * c0.y + xv1.z * d0.x + xv1.w * d0.y;
            if (has1) {
                uint4 r1 = w81[i];
                float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
                float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
                float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.z));
                float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.w));
                acc1 += xv0.x * a1.x + xv0.y * a1.y + xv0.z * b1.x + xv0.w * b1.y
                      + xv1.x * c1.x + xv1.y * c1.y + xv1.z * d1.x + xv1.w * d1.y;
            }
        }
    } else if ((k & 3u) == 0u) {
        uint64_t k4 = k >> 2;
        const float4* x4 = (const float4*)x_row;
        const uint2* w40 = (const uint2*)w_row0;
        const uint2* w41 = (const uint2*)w_row1;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            uint2 r0 = w40[i];
            float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
            acc0 += xv.x * a0.x + xv.y * a0.y + xv.z * b0.x + xv.w * b0.y;
            if (has1) {
                uint2 r1 = w41[i];
                float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
                float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
                acc1 += xv.x * a1.x + xv.y * a1.y + xv.z * b1.x + xv.w * b1.y;
            }
        }
    } else {
        for (uint64_t i = lane; i < k; i += 32u) {
            float xv = x_row[i];
            acc0 += xv * __half2float(w_row0[i]);
            if (has1) acc1 += xv * __half2float(w_row1[i]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    if (lane == 0u) {
        uint64_t out0 = seq * n + row0;
        if (add_to_out != 0) y[out0] += acc0;
        else y[out0] = acc0;
        if (has1) {
            uint64_t out1 = seq * n + row1;
            if (add_to_out != 0) y[out1] += acc1;
            else y[out1] = acc1;
        }
    }
}

__global__ void t_argmax_f32(const float* logits, uint32_t* out_id, uint64_t vocab) {
    __shared__ float best_val[256];
    __shared__ uint32_t best_idx[256];
    uint32_t tid = threadIdx.x;
    float lv = -3.4028235e38f;
    uint32_t li = 0u;
    int has = 0;
    for (uint64_t i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (!has || v > lv || (v == lv && (uint32_t)i < li)) {
            lv = v;
            li = (uint32_t)i;
            has = 1;
        }
    }
    best_val[tid] = lv;
    best_idx[tid] = has ? li : 0xffffffffu;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            uint32_t oi = best_idx[tid + s];
            float ov = best_val[tid + s];
            uint32_t ci = best_idx[tid];
            float cv = best_val[tid];
            if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                best_val[tid] = ov;
                best_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_id[0] = (best_idx[0] == 0xffffffffu) ? 0u : best_idx[0];
}

__global__ void t_deq_q8_to_f32(const int8_t* qdata, const float* scales, float* out, uint64_t n, uint64_t k) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = n * k;
    if (idx < total) {
        uint64_t r = idx / k;
        out[idx] = (float)qdata[idx] * scales[r];
    }
}

__global__ void t_deq_q4_to_f32(
    const uint8_t* packed, const float* scales, const float* zeros,
    float* out, uint64_t n, uint64_t k, uint64_t group_size
) {
    uint64_t pair = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t half_k = k >> 1;
    uint64_t total_pairs = n * half_k;
    if (pair >= total_pairs) return;
    uint64_t r = pair / half_k;
    uint64_t c = (pair % half_k) << 1;
    uint64_t g = c / group_size;
    uint64_t groups_per_row = k / group_size;
    float s = scales[r * groups_per_row + g];
    float z = zeros[r * groups_per_row + g];
    uint8_t b = packed[pair];
    uint64_t base = r * k + c;
    out[base] = (float)(b & 0xFu) * s + z;
    out[base + 1u] = (float)(b >> 4) * s + z;
}

__global__ void t_gemm_q8_f32(
    const float* x, const int8_t* qdata, const float* scales, float* y,
    uint64_t n, uint64_t k, int32_t add_to_out
) {
    // 4 warps (128 threads) per block, 2 output rows per warp = 8 rows per block.
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row0 = ((uint64_t)blockIdx.x * 4u + (uint64_t)wid) * 2u;
    uint64_t row1 = row0 + 1u;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row0 >= n) return;
    int has1 = (row1 < n);
    const float* x_row = x + seq * k;
    const int8_t* q_row0 = qdata + row0 * k;
    const int8_t* q_row1 = has1 ? (qdata + row1 * k) : q_row0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((k & 15u) == 0u) {
        uint64_t k16 = k >> 4;
        const float4* x4 = (const float4*)x_row;
        const uint4* q16_0 = (const uint4*)q_row0;
        const uint4* q16_1 = (const uint4*)q_row1;
        for (uint64_t i = lane; i < k16; i += 32u) {
            float4 x0 = x4[i * 4u + 0u];
            float4 x1 = x4[i * 4u + 1u];
            float4 x2 = x4[i * 4u + 2u];
            float4 x3 = x4[i * 4u + 3u];
            uint4 v0 = q16_0[i];
            char4 c0a = *reinterpret_cast<const char4*>(&v0.x);
            char4 c0b = *reinterpret_cast<const char4*>(&v0.y);
            char4 c0c = *reinterpret_cast<const char4*>(&v0.z);
            char4 c0d = *reinterpret_cast<const char4*>(&v0.w);
            acc0 += x0.x * (float)c0a.x + x0.y * (float)c0a.y + x0.z * (float)c0a.z + x0.w * (float)c0a.w
                  + x1.x * (float)c0b.x + x1.y * (float)c0b.y + x1.z * (float)c0b.z + x1.w * (float)c0b.w
                  + x2.x * (float)c0c.x + x2.y * (float)c0c.y + x2.z * (float)c0c.z + x2.w * (float)c0c.w
                  + x3.x * (float)c0d.x + x3.y * (float)c0d.y + x3.z * (float)c0d.z + x3.w * (float)c0d.w;
            if (has1) {
                uint4 v1 = q16_1[i];
                char4 c1a = *reinterpret_cast<const char4*>(&v1.x);
                char4 c1b = *reinterpret_cast<const char4*>(&v1.y);
                char4 c1c = *reinterpret_cast<const char4*>(&v1.z);
                char4 c1d = *reinterpret_cast<const char4*>(&v1.w);
                acc1 += x0.x * (float)c1a.x + x0.y * (float)c1a.y + x0.z * (float)c1a.z + x0.w * (float)c1a.w
                      + x1.x * (float)c1b.x + x1.y * (float)c1b.y + x1.z * (float)c1b.z + x1.w * (float)c1b.w
                      + x2.x * (float)c1c.x + x2.y * (float)c1c.y + x2.z * (float)c1c.z + x2.w * (float)c1c.w
                      + x3.x * (float)c1d.x + x3.y * (float)c1d.y + x3.z * (float)c1d.z + x3.w * (float)c1d.w;
            }
        }
    } else if ((k & 3u) == 0u) {
        uint64_t k4 = k >> 2;
        const float4* x4 = (const float4*)x_row;
        const char4* q40 = (const char4*)q_row0;
        const char4* q41 = (const char4*)q_row1;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            char4 v0 = q40[i];
            acc0 += xv.x * (float)v0.x + xv.y * (float)v0.y + xv.z * (float)v0.z + xv.w * (float)v0.w;
            if (has1) {
                char4 v1 = q41[i];
                acc1 += xv.x * (float)v1.x + xv.y * (float)v1.y + xv.z * (float)v1.z + xv.w * (float)v1.w;
            }
        }
    } else {
        for (uint64_t i = lane; i < k; i += 32u) {
            float xv = x_row[i];
            acc0 += xv * (float)q_row0[i];
            if (has1) acc1 += xv * (float)q_row1[i];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    if (lane == 0u) {
        uint64_t out0 = seq * n + row0;
        float val0 = acc0 * scales[row0];
        if (add_to_out != 0) y[out0] += val0;
        else y[out0] = val0;
        if (has1) {
            uint64_t out1 = seq * n + row1;
            float val1 = acc1 * scales[row1];
            if (add_to_out != 0) y[out1] += val1;
            else y[out1] = val1;
        }
    }
}

__global__ void t_gemm_q4_f32(
    const float* x, const uint8_t* packed, const float* scales, const float* zeros, float* y,
    uint64_t n, uint64_t k, uint64_t group_size, int32_t add_to_out
) {
    // 4 warps (128 threads) per block, 2 output rows per warp = 8 rows per block.
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row0 = ((uint64_t)blockIdx.x * 4u + (uint64_t)wid) * 2u;
    uint64_t row1 = row0 + 1u;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row0 >= n) return;
    int has1 = (row1 < n);
    uint64_t packed_cols = k >> 1;
    uint32_t gs32 = (uint32_t)group_size;
    int pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint32_t g_shift = 0u;
    if (pow2) {
        uint32_t tmp = gs32;
        while (tmp > 1u) { tmp >>= 1; g_shift += 1u; }
    }
    uint64_t groups_per_row = pow2 ? (k >> g_shift) : (k / group_size);
    const float* x_row = x + seq * k;
    const uint8_t* p_row0 = packed + row0 * packed_cols;
    const uint8_t* p_row1 = has1 ? (packed + row1 * packed_cols) : p_row0;
    const float* s_row0 = scales + row0 * groups_per_row;
    const float* s_row1 = has1 ? (scales + row1 * groups_per_row) : s_row0;
    const float* z_row0 = zeros + row0 * groups_per_row;
    const float* z_row1 = has1 ? (zeros + row1 * groups_per_row) : z_row0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((k & 7u) == 0u && (gs32 & 7u) == 0u) {
        uint32_t k8 = (uint32_t)(k >> 3);
        const float4* x4 = (const float4*)x_row;
        const uint32_t* p32_0 = (const uint32_t*)p_row0;
        const uint32_t* p32_1 = (const uint32_t*)p_row1;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint32_t g = pow2 ? ((i << 3) >> g_shift) : ((i << 3) / gs32);
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            float sx = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
            uint32_t w0 = p32_0[i];
            float d0 = xv0.x * (float)(w0 & 0xFu) + xv0.y * (float)((w0 >> 4) & 0xFu)
                     + xv0.z * (float)((w0 >> 8) & 0xFu) + xv0.w * (float)((w0 >> 12) & 0xFu)
                     + xv1.x * (float)((w0 >> 16) & 0xFu) + xv1.y * (float)((w0 >> 20) & 0xFu)
                     + xv1.z * (float)((w0 >> 24) & 0xFu) + xv1.w * (float)((w0 >> 28) & 0xFu);
            acc0 += s_row0[g] * d0 + z_row0[g] * sx;
            if (has1) {
                uint32_t w1 = p32_1[i];
                float d1 = xv0.x * (float)(w1 & 0xFu) + xv0.y * (float)((w1 >> 4) & 0xFu)
                         + xv0.z * (float)((w1 >> 8) & 0xFu) + xv0.w * (float)((w1 >> 12) & 0xFu)
                         + xv1.x * (float)((w1 >> 16) & 0xFu) + xv1.y * (float)((w1 >> 20) & 0xFu)
                         + xv1.z * (float)((w1 >> 24) & 0xFu) + xv1.w * (float)((w1 >> 28) & 0xFu);
                acc1 += s_row1[g] * d1 + z_row1[g] * sx;
            }
        }
    } else {
        for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
            uint64_t col = pair << 1;
            uint64_t g = pow2 ? (col >> g_shift) : (col / group_size);
            float x0 = x_row[col];
            float x1 = x_row[col + 1u];
            uint8_t b0 = p_row0[pair];
            acc0 += x0 * ((float)(b0 & 0xFu) * s_row0[g] + z_row0[g]) + x1 * ((float)(b0 >> 4) * s_row0[g] + z_row0[g]);
            if (has1) {
                uint8_t b1 = p_row1[pair];
                acc1 += x0 * ((float)(b1 & 0xFu) * s_row1[g] + z_row1[g]) + x1 * ((float)(b1 >> 4) * s_row1[g] + z_row1[g]);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    if (lane == 0u) {
        uint64_t out0 = seq * n + row0;
        if (add_to_out != 0) y[out0] += acc0;
        else y[out0] = acc0;
        if (has1) {
            uint64_t out1 = seq * n + row1;
            if (add_to_out != 0) y[out1] += acc1;
            else y[out1] = acc1;
        }
    }
}

__global__ void t_kv_inc_pos(uint64_t* d_pos) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        d_pos[0] += 1u;
    }
}

__global__ void t_kv_step_chain(const uint32_t* d_argmax, uint32_t* d_tokens, uint32_t* d_out_tokens, uint64_t step_idx) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        uint32_t t = d_argmax[0];
        d_tokens[0] = t;
        d_out_tokens[step_idx] = t;
    }
}

__global__ void t_kv_rope_append_devpos_f32(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, float* k_cache, float* v_cache,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq, float theta
) {
    uint64_t half = head_dim / 2u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t pos = d_pos[0];
    uint64_t total_q = heads * half;
    if (idx < total_q) {
        uint64_t d = idx % half;
        uint64_t h = idx / half;
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        uint64_t base = h * head_dim;
        float x0 = q_in[base + d];
        float x1 = q_in[base + d + half];
        q_out[base + d] = x0 * cs - x1 * sn;
        q_out[base + d + half] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = kv_heads * half;
    if (idx < total_kv) {
        uint64_t d = idx % half;
        uint64_t kh = idx / half;
        float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
        float angle = (float)pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        uint64_t in_base = kh * head_dim;
        uint64_t cache_base = (kh * max_seq + pos) * head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half] = v_in[in_base + d + half];
    }
}

__global__ void t_kv_gqa_sdpa_devpos_f32(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq, float scale
) {
    // 4-warp (128-thread) FlashDecoding for seq_q == 1 with device-resident pos.
    uint64_t h = (uint64_t)blockIdx.x;
    if (h >= heads || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][128];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = h * head_dim;
    uint64_t kv_base = kv_h * max_seq * head_dim;
    uint64_t valid_len = d_pos[0] + 1u;

    if (head_dim <= 128u) {
        float q0 = (lane < head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * head_dim;
            float dot = 0.0f;
            if (lane < head_dim) dot += q0 * k_cache[k_row + lane];
            if (lane + 32u < head_dim) dot += q1 * k_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) dot += q2 * k_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) dot += q3 * k_cache[k_row + lane + 96u];
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            denom = denom * corr + prob;
            if (lane < head_dim) o0 = o0 * corr + prob * v_cache[k_row + lane];
            if (lane + 32u < head_dim) o1 = o1 * corr + prob * v_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) o2 = o2 * corr + prob * v_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) o3 = o3 * corr + prob * v_cache[k_row + lane + 96u];
            row_max = new_max;
        }
        if (lane == 0u) {
            sm_max[warp] = row_max;
            sm_den[warp] = denom;
        }
        if (lane < head_dim) sm_o[warp][lane] = o0;
        if (lane + 32u < head_dim) sm_o[warp][lane + 32u] = o1;
        if (lane + 64u < head_dim) sm_o[warp][lane + 64u] = o2;
        if (lane + 96u < head_dim) sm_o[warp][lane + 96u] = o3;
        __syncthreads();
        if (tid < head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            float acc = sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3;
            out[q_base + tid] = acc * inv;
        }
        return;
    }

    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * k_cache[k_row + d];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[q_base + d] = out[q_base + d] * corr + prob * v_cache[k_row + d];
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] *= inv;
}

__global__ void t_gemv_qkv_f32(
    const float* x, const float* wq, const float* wk, const float* wv,
    float* q_out, float* k_out, float* v_out,
    uint64_t q_dim, uint64_t dim, uint64_t kv_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t total_n = q_dim + 2u * kv_dim;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= total_n) return;
    const float* x_row = x + seq * dim;
    const float* w_row;
    float* dst;
    if (row < q_dim) { w_row = wq + row * dim; dst = q_out + seq * q_dim + row; }
    else if (row < q_dim + kv_dim) { uint64_t r = row - q_dim; w_row = wk + r * dim; dst = k_out + seq * kv_dim + r; }
    else { uint64_t r = row - q_dim - kv_dim; w_row = wv + r * dim; dst = v_out + seq * kv_dim + r; }
    float acc = 0.0f;
    if ((dim & 3u) == 0u) {
        uint64_t k4 = dim >> 2;
        const float4* x4 = (const float4*)x_row;
        const float4* w4 = (const float4*)w_row;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            float4 wv4 = w4[i];
            acc += xv.x * wv4.x + xv.y * wv4.y + xv.z * wv4.z + xv.w * wv4.w;
        }
    } else {
        for (uint64_t i = lane; i < dim; i += 32u) acc += x_row[i] * w_row[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0u) *dst = acc;
}

__global__ void t_gemv_qkv_f16w_f32(
    const float* x, const __half* wq, const __half* wk, const __half* wv,
    float* q_out, float* k_out, float* v_out,
    uint64_t q_dim, uint64_t dim, uint64_t kv_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t total_n = q_dim + 2u * kv_dim;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= total_n) return;
    const float* x_row = x + seq * dim;
    const __half* w_row;
    float* dst;
    if (row < q_dim) { w_row = wq + row * dim; dst = q_out + seq * q_dim + row; }
    else if (row < q_dim + kv_dim) { uint64_t r = row - q_dim; w_row = wk + r * dim; dst = k_out + seq * kv_dim + r; }
    else { uint64_t r = row - q_dim - kv_dim; w_row = wv + r * dim; dst = v_out + seq * kv_dim + r; }
    float acc = 0.0f;
    if ((dim & 7u) == 0u) {
        uint64_t k8 = dim >> 3;
        const float4* x4 = (const float4*)x_row;
        const uint4* w8 = (const uint4*)w_row;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        #pragma unroll 2
#endif
        for (uint64_t i = lane; i < k8; i += 32u) {
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            uint4 r0 = w8[i];
            float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
            float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.z));
            float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.w));
            acc += xv0.x * a0.x + xv0.y * a0.y + xv0.z * b0.x + xv0.w * b0.y
                 + xv1.x * c0.x + xv1.y * c0.y + xv1.z * d0.x + xv1.w * d0.y;
        }
    } else {
        for (uint64_t i = lane; i < dim; i += 32u) acc += x_row[i] * __half2float(w_row[i]);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0u) *dst = acc;
}

__global__ void t_gemv_qkv_q8_f32(
    const float* x,
    const int8_t* qq, const float* sq,
    const int8_t* qk, const float* sk,
    const int8_t* qv, const float* sv,
    float* q_out, float* k_out, float* v_out,
    uint64_t q_dim, uint64_t dim, uint64_t kv_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t total_n = q_dim + 2u * kv_dim;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= total_n) return;
    const float* x_row = x + seq * dim;
    const int8_t* q_row;
    float sc;
    float* dst;
    if (row < q_dim) { q_row = qq + row * dim; sc = sq[row]; dst = q_out + seq * q_dim + row; }
    else if (row < q_dim + kv_dim) { uint64_t r = row - q_dim; q_row = qk + r * dim; sc = sk[r]; dst = k_out + seq * kv_dim + r; }
    else { uint64_t r = row - q_dim - kv_dim; q_row = qv + r * dim; sc = sv[r]; dst = v_out + seq * kv_dim + r; }
    float acc = 0.0f;
    if ((dim & 15u) == 0u) {
        uint64_t k16 = dim >> 4;
        const float4* x4 = (const float4*)x_row;
        const uint4* q16 = (const uint4*)q_row;
        for (uint64_t i = lane; i < k16; i += 32u) {
            float4 x0 = x4[i * 4u + 0u];
            float4 x1 = x4[i * 4u + 1u];
            float4 x2 = x4[i * 4u + 2u];
            float4 x3 = x4[i * 4u + 3u];
            uint4 v0 = q16[i];
            char4 ca = *reinterpret_cast<const char4*>(&v0.x);
            char4 cb = *reinterpret_cast<const char4*>(&v0.y);
            char4 cc = *reinterpret_cast<const char4*>(&v0.z);
            char4 cd = *reinterpret_cast<const char4*>(&v0.w);
            acc += x0.x * (float)ca.x + x0.y * (float)ca.y + x0.z * (float)ca.z + x0.w * (float)ca.w
                 + x1.x * (float)cb.x + x1.y * (float)cb.y + x1.z * (float)cb.z + x1.w * (float)cb.w
                 + x2.x * (float)cc.x + x2.y * (float)cc.y + x2.z * (float)cc.z + x2.w * (float)cc.w
                 + x3.x * (float)cd.x + x3.y * (float)cd.y + x3.z * (float)cd.z + x3.w * (float)cd.w;
        }
    } else if ((dim & 3u) == 0u) {
        uint64_t k4 = dim >> 2;
        const float4* x4 = (const float4*)x_row;
        const char4* q4 = (const char4*)q_row;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            char4 v0 = q4[i];
            acc += xv.x * (float)v0.x + xv.y * (float)v0.y + xv.z * (float)v0.z + xv.w * (float)v0.w;
        }
    } else {
        for (uint64_t i = lane; i < dim; i += 32u) acc += x_row[i] * (float)q_row[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0u) *dst = acc * sc;
}

__global__ void t_gemv_qkv_q4_f32(
    const float* x,
    const uint8_t* pq, const float* sq, const float* zq,
    const uint8_t* pk, const float* sk, const float* zk,
    const uint8_t* pv, const float* sv, const float* zv,
    float* q_out, float* k_out, float* v_out,
    uint64_t q_dim, uint64_t dim, uint64_t kv_dim, uint64_t group_size
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t total_n = q_dim + 2u * kv_dim;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= total_n) return;
    uint64_t packed_cols = dim >> 1;
    uint32_t gs32 = (uint32_t)group_size;
    int pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint32_t g_shift = 0u;
    if (pow2) { uint32_t tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (dim >> g_shift) : (dim / group_size);
    const float* x_row = x + seq * dim;
    const uint8_t* p_row;
    const float* s_row;
    const float* z_row;
    float* dst;
    if (row < q_dim) {
        p_row = pq + row * packed_cols; s_row = sq + row * groups_per_row; z_row = zq + row * groups_per_row;
        dst = q_out + seq * q_dim + row;
    } else if (row < q_dim + kv_dim) {
        uint64_t r = row - q_dim;
        p_row = pk + r * packed_cols; s_row = sk + r * groups_per_row; z_row = zk + r * groups_per_row;
        dst = k_out + seq * kv_dim + r;
    } else {
        uint64_t r = row - q_dim - kv_dim;
        p_row = pv + r * packed_cols; s_row = sv + r * groups_per_row; z_row = zv + r * groups_per_row;
        dst = v_out + seq * kv_dim + r;
    }
    float acc = 0.0f;
    if ((dim & 7u) == 0u && (gs32 & 7u) == 0u) {
        uint32_t k8 = (uint32_t)(dim >> 3);
        const float4* x4 = (const float4*)x_row;
        const uint32_t* p32 = (const uint32_t*)p_row;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint32_t g = pow2 ? ((i << 3) >> g_shift) : ((i << 3) / gs32);
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            float sx = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
            uint32_t w0 = p32[i];
            float d0 = xv0.x * (float)(w0 & 0xFu) + xv0.y * (float)((w0 >> 4) & 0xFu)
                     + xv0.z * (float)((w0 >> 8) & 0xFu) + xv0.w * (float)((w0 >> 12) & 0xFu)
                     + xv1.x * (float)((w0 >> 16) & 0xFu) + xv1.y * (float)((w0 >> 20) & 0xFu)
                     + xv1.z * (float)((w0 >> 24) & 0xFu) + xv1.w * (float)((w0 >> 28) & 0xFu);
            acc += s_row[g] * d0 + z_row[g] * sx;
        }
    } else {
        for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
            uint64_t col = pair << 1;
            uint64_t g = pow2 ? (col >> g_shift) : (col / group_size);
            uint8_t b0 = p_row[pair];
            acc += x_row[col] * ((float)(b0 & 0xFu) * s_row[g] + z_row[g])
                 + x_row[col + 1u] * ((float)(b0 >> 4) * s_row[g] + z_row[g]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0u) *dst = acc;
}

__global__ void t_gemv_swiglu_f32(
    const float* x, const float* w_gate, const float* w_up, float* out,
    uint64_t hidden, uint64_t dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= hidden) return;
    const float* x_row = x + seq * dim;
    const float* wg_row = w_gate + row * dim;
    const float* wu_row = w_up + row * dim;
    float ga = 0.0f, ua = 0.0f;
    if ((dim & 3u) == 0u) {
        uint64_t k4 = dim >> 2;
        const float4* x4 = (const float4*)x_row;
        const float4* g4 = (const float4*)wg_row;
        const float4* u4 = (const float4*)wu_row;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            float4 gv = g4[i];
            float4 uv = u4[i];
            ga += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
            ua += xv.x * uv.x + xv.y * uv.y + xv.z * uv.z + xv.w * uv.w;
        }
    } else {
        for (uint64_t i = lane; i < dim; i += 32u) {
            float xv = x_row[i];
            ga += xv * wg_row[i];
            ua += xv * wu_row[i];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, off);
        ua += __shfl_down_sync(0xffffffffu, ua, off);
    }
    if (lane == 0u) {
        float sg = ga / (1.0f + expf(-ga));
        out[seq * hidden + row] = sg * ua;
    }
}

__global__ void t_gemv_swiglu_f16w_f32(
    const float* x, const __half* w_gate, const __half* w_up, float* out,
    uint64_t hidden, uint64_t dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= hidden) return;
    const float* x_row = x + seq * dim;
    const __half* wg_row = w_gate + row * dim;
    const __half* wu_row = w_up + row * dim;
    float ga = 0.0f, ua = 0.0f;
    if ((dim & 7u) == 0u) {
        uint64_t k8 = dim >> 3;
        const float4* x4 = (const float4*)x_row;
        const uint4* g8 = (const uint4*)wg_row;
        const uint4* u8 = (const uint4*)wu_row;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        #pragma unroll 2
#endif
        for (uint64_t i = lane; i < k8; i += 32u) {
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            uint4 rg = g8[i];
            float2 ga0 = __half22float2(*reinterpret_cast<const __half2*>(&rg.x));
            float2 gb0 = __half22float2(*reinterpret_cast<const __half2*>(&rg.y));
            float2 gc0 = __half22float2(*reinterpret_cast<const __half2*>(&rg.z));
            float2 gd0 = __half22float2(*reinterpret_cast<const __half2*>(&rg.w));
            ga += xv0.x * ga0.x + xv0.y * ga0.y + xv0.z * gb0.x + xv0.w * gb0.y
                + xv1.x * gc0.x + xv1.y * gc0.y + xv1.z * gd0.x + xv1.w * gd0.y;
            uint4 ru = u8[i];
            float2 ua0 = __half22float2(*reinterpret_cast<const __half2*>(&ru.x));
            float2 ub0 = __half22float2(*reinterpret_cast<const __half2*>(&ru.y));
            float2 uc0 = __half22float2(*reinterpret_cast<const __half2*>(&ru.z));
            float2 ud0 = __half22float2(*reinterpret_cast<const __half2*>(&ru.w));
            ua += xv0.x * ua0.x + xv0.y * ua0.y + xv0.z * ub0.x + xv0.w * ub0.y
                + xv1.x * uc0.x + xv1.y * uc0.y + xv1.z * ud0.x + xv1.w * ud0.y;
        }
    } else {
        for (uint64_t i = lane; i < dim; i += 32u) {
            float xv = x_row[i];
            ga += xv * __half2float(wg_row[i]);
            ua += xv * __half2float(wu_row[i]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, off);
        ua += __shfl_down_sync(0xffffffffu, ua, off);
    }
    if (lane == 0u) {
        float sg = ga / (1.0f + expf(-ga));
        out[seq * hidden + row] = sg * ua;
    }
}

__global__ void t_gemv_swiglu_q8_f32(
    const float* x,
    const int8_t* qg, const float* sg_arr,
    const int8_t* qu, const float* su_arr,
    float* out, uint64_t hidden, uint64_t dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= hidden) return;
    const float* x_row = x + seq * dim;
    const int8_t* g_row = qg + row * dim;
    const int8_t* u_row = qu + row * dim;
    float ga = 0.0f, ua = 0.0f;
    if ((dim & 15u) == 0u) {
        uint64_t k16 = dim >> 4;
        const float4* x4 = (const float4*)x_row;
        const uint4* g16 = (const uint4*)g_row;
        const uint4* u16 = (const uint4*)u_row;
        for (uint64_t i = lane; i < k16; i += 32u) {
            float4 x0 = x4[i * 4u + 0u]; float4 x1 = x4[i * 4u + 1u];
            float4 x2 = x4[i * 4u + 2u]; float4 x3 = x4[i * 4u + 3u];
            uint4 vg = g16[i];
            char4 ga0 = *reinterpret_cast<const char4*>(&vg.x);
            char4 gb0 = *reinterpret_cast<const char4*>(&vg.y);
            char4 gc0 = *reinterpret_cast<const char4*>(&vg.z);
            char4 gd0 = *reinterpret_cast<const char4*>(&vg.w);
            ga += x0.x * (float)ga0.x + x0.y * (float)ga0.y + x0.z * (float)ga0.z + x0.w * (float)ga0.w
                + x1.x * (float)gb0.x + x1.y * (float)gb0.y + x1.z * (float)gb0.z + x1.w * (float)gb0.w
                + x2.x * (float)gc0.x + x2.y * (float)gc0.y + x2.z * (float)gc0.z + x2.w * (float)gc0.w
                + x3.x * (float)gd0.x + x3.y * (float)gd0.y + x3.z * (float)gd0.z + x3.w * (float)gd0.w;
            uint4 vu = u16[i];
            char4 ua0 = *reinterpret_cast<const char4*>(&vu.x);
            char4 ub0 = *reinterpret_cast<const char4*>(&vu.y);
            char4 uc0 = *reinterpret_cast<const char4*>(&vu.z);
            char4 ud0 = *reinterpret_cast<const char4*>(&vu.w);
            ua += x0.x * (float)ua0.x + x0.y * (float)ua0.y + x0.z * (float)ua0.z + x0.w * (float)ua0.w
                + x1.x * (float)ub0.x + x1.y * (float)ub0.y + x1.z * (float)ub0.z + x1.w * (float)ub0.w
                + x2.x * (float)uc0.x + x2.y * (float)uc0.y + x2.z * (float)uc0.z + x2.w * (float)uc0.w
                + x3.x * (float)ud0.x + x3.y * (float)ud0.y + x3.z * (float)ud0.z + x3.w * (float)ud0.w;
        }
    } else if ((dim & 3u) == 0u) {
        uint64_t k4 = dim >> 2;
        const float4* x4 = (const float4*)x_row;
        const char4* g4 = (const char4*)g_row;
        const char4* u4 = (const char4*)u_row;
        for (uint64_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            char4 gv = g4[i];
            char4 uv = u4[i];
            ga += xv.x * (float)gv.x + xv.y * (float)gv.y + xv.z * (float)gv.z + xv.w * (float)gv.w;
            ua += xv.x * (float)uv.x + xv.y * (float)uv.y + xv.z * (float)uv.z + xv.w * (float)uv.w;
        }
    } else {
        for (uint64_t i = lane; i < dim; i += 32u) {
            float xv = x_row[i];
            ga += xv * (float)g_row[i];
            ua += xv * (float)u_row[i];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, off);
        ua += __shfl_down_sync(0xffffffffu, ua, off);
    }
    if (lane == 0u) {
        float g_val = ga * sg_arr[row];
        float u_val = ua * su_arr[row];
        out[seq * hidden + row] = (g_val / (1.0f + expf(-g_val))) * u_val;
    }
}

__global__ void t_gemv_swiglu_q4_f32(
    const float* x,
    const uint8_t* pg, const float* sg_arr, const float* zg_arr,
    const uint8_t* pu, const float* su_arr, const float* zu_arr,
    float* out, uint64_t hidden, uint64_t dim, uint64_t group_size
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint64_t row = (uint64_t)blockIdx.x * 4u + (uint64_t)wid;
    uint64_t seq = (uint64_t)blockIdx.y;
    if (row >= hidden) return;
    uint64_t packed_cols = dim >> 1;
    uint32_t gs32 = (uint32_t)group_size;
    int pow2 = ((gs32 & (gs32 - 1u)) == 0u);
    uint32_t g_shift = 0u;
    if (pow2) { uint32_t tmp = gs32; while (tmp > 1u) { tmp >>= 1; g_shift += 1u; } }
    uint64_t groups_per_row = pow2 ? (dim >> g_shift) : (dim / group_size);
    const float* x_row = x + seq * dim;
    const uint8_t* pg_row = pg + row * packed_cols;
    const uint8_t* pu_row = pu + row * packed_cols;
    const float* sg_row = sg_arr + row * groups_per_row;
    const float* zg_row = zg_arr + row * groups_per_row;
    const float* su_row = su_arr + row * groups_per_row;
    const float* zu_row = zu_arr + row * groups_per_row;
    float ga = 0.0f, ua = 0.0f;
    if ((dim & 7u) == 0u && (gs32 & 7u) == 0u) {
        uint32_t k8 = (uint32_t)(dim >> 3);
        const float4* x4 = (const float4*)x_row;
        const uint32_t* pg32 = (const uint32_t*)pg_row;
        const uint32_t* pu32 = (const uint32_t*)pu_row;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint32_t g = pow2 ? ((i << 3) >> g_shift) : ((i << 3) / gs32);
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            float sx = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
            uint32_t wg = pg32[i];
            float dg = xv0.x * (float)(wg & 0xFu) + xv0.y * (float)((wg >> 4) & 0xFu)
                     + xv0.z * (float)((wg >> 8) & 0xFu) + xv0.w * (float)((wg >> 12) & 0xFu)
                     + xv1.x * (float)((wg >> 16) & 0xFu) + xv1.y * (float)((wg >> 20) & 0xFu)
                     + xv1.z * (float)((wg >> 24) & 0xFu) + xv1.w * (float)((wg >> 28) & 0xFu);
            ga += sg_row[g] * dg + zg_row[g] * sx;
            uint32_t wu = pu32[i];
            float du = xv0.x * (float)(wu & 0xFu) + xv0.y * (float)((wu >> 4) & 0xFu)
                     + xv0.z * (float)((wu >> 8) & 0xFu) + xv0.w * (float)((wu >> 12) & 0xFu)
                     + xv1.x * (float)((wu >> 16) & 0xFu) + xv1.y * (float)((wu >> 20) & 0xFu)
                     + xv1.z * (float)((wu >> 24) & 0xFu) + xv1.w * (float)((wu >> 28) & 0xFu);
            ua += su_row[g] * du + zu_row[g] * sx;
        }
    } else {
        for (uint64_t pair = lane; pair < packed_cols; pair += 32u) {
            uint64_t col = pair << 1;
            uint64_t g = pow2 ? (col >> g_shift) : (col / group_size);
            float x0 = x_row[col];
            float x1 = x_row[col + 1u];
            uint8_t bg = pg_row[pair];
            uint8_t bu = pu_row[pair];
            ga += x0 * ((float)(bg & 0xFu) * sg_row[g] + zg_row[g]) + x1 * ((float)(bg >> 4) * sg_row[g] + zg_row[g]);
            ua += x0 * ((float)(bu & 0xFu) * su_row[g] + zu_row[g]) + x1 * ((float)(bu >> 4) * su_row[g] + zu_row[g]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, off);
        ua += __shfl_down_sync(0xffffffffu, ua, off);
    }
    if (lane == 0u) {
        out[seq * hidden + row] = (ga / (1.0f + expf(-ga))) * ua;
    }
}

__global__ void t_f32_to_f16_vec2(const float2* __restrict__ src, __half2* __restrict__ dst, uint64_t n2) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 v = src[idx];
        dst[idx] = __floats2half2_rn(v.x, v.y);
    }
}

__global__ void t_deq_q8_to_f16_vec4(
    const char4* __restrict__ q4,
    const float* __restrict__ scales,
    __half2* __restrict__ out_h2,
    uint64_t n,
    uint64_t k
) {
    uint64_t k4 = k >> 2;
    uint64_t total = n * k4;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t row = idx / k4;
    float s = scales[row];
    char4 v = q4[idx];
    uint64_t out_idx = idx << 1;
    out_h2[out_idx + 0u] = __floats2half2_rn((float)v.x * s, (float)v.y * s);
    out_h2[out_idx + 1u] = __floats2half2_rn((float)v.z * s, (float)v.w * s);
}

__global__ void t_deq_q4_to_f16_vec8(
    const uint32_t* __restrict__ packed4,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    __half2* __restrict__ out_h2,
    uint32_t n,
    uint32_t k,
    uint32_t gs,
    uint32_t gs_shift,
    int32_t is_pow2
) {
    uint32_t k_div8 = k >> 3;
    uint32_t total = n * k_div8;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t row = idx / k_div8;
    uint32_t col8 = (idx - row * k_div8) << 3;
    uint32_t groups = is_pow2 ? (k >> gs_shift) : (k / gs);
    uint32_t g = row * groups + (is_pow2 ? (col8 >> gs_shift) : (col8 / gs));
    float s = scales[g];
    float z = zeros[g];
    uint32_t v = packed4[idx];

    __half2 h0 = __floats2half2_rn((float)((v >> 0) & 0xFu) * s + z, (float)((v >> 4) & 0xFu) * s + z);
    __half2 h1 = __floats2half2_rn((float)((v >> 8) & 0xFu) * s + z, (float)((v >> 12) & 0xFu) * s + z);
    __half2 h2 = __floats2half2_rn((float)((v >> 16) & 0xFu) * s + z, (float)((v >> 20) & 0xFu) * s + z);
    __half2 h3 = __floats2half2_rn((float)((v >> 24) & 0xFu) * s + z, (float)((v >> 28) & 0xFu) * s + z);

    uint32_t out_idx = idx << 2;
    out_h2[out_idx + 0u] = h0;
    out_h2[out_idx + 1u] = h1;
    out_h2[out_idx + 2u] = h2;
    out_h2[out_idx + 3u] = h3;
}

__global__ void t_deq_q8_to_f16_v16(
    const uint4* __restrict__ q16,
    const float* __restrict__ scales,
    uint4* __restrict__ out_u4,
    uint32_t n,
    uint32_t k_div16
) {
    uint32_t row = blockIdx.y;
    uint32_t col16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col16 >= k_div16) return;
    uint64_t idx = (uint64_t)row * (uint64_t)k_div16 + (uint64_t)col16;
    float s = scales[row];
    uint4 qv = q16[idx];
    char4 c0 = *reinterpret_cast<const char4*>(&qv.x);
    char4 c1 = *reinterpret_cast<const char4*>(&qv.y);
    char4 c2 = *reinterpret_cast<const char4*>(&qv.z);
    char4 c3 = *reinterpret_cast<const char4*>(&qv.w);
    uint4 r0, r1;
    __half2 h0 = __floats2half2_rn((float)c0.x * s, (float)c0.y * s);
    __half2 h1 = __floats2half2_rn((float)c0.z * s, (float)c0.w * s);
    __half2 h2 = __floats2half2_rn((float)c1.x * s, (float)c1.y * s);
    __half2 h3 = __floats2half2_rn((float)c1.z * s, (float)c1.w * s);
    r0.x = *reinterpret_cast<const uint32_t*>(&h0);
    r0.y = *reinterpret_cast<const uint32_t*>(&h1);
    r0.z = *reinterpret_cast<const uint32_t*>(&h2);
    r0.w = *reinterpret_cast<const uint32_t*>(&h3);
    __half2 h4 = __floats2half2_rn((float)c2.x * s, (float)c2.y * s);
    __half2 h5 = __floats2half2_rn((float)c2.z * s, (float)c2.w * s);
    __half2 h6 = __floats2half2_rn((float)c3.x * s, (float)c3.y * s);
    __half2 h7 = __floats2half2_rn((float)c3.z * s, (float)c3.w * s);
    r1.x = *reinterpret_cast<const uint32_t*>(&h4);
    r1.y = *reinterpret_cast<const uint32_t*>(&h5);
    r1.z = *reinterpret_cast<const uint32_t*>(&h6);
    r1.w = *reinterpret_cast<const uint32_t*>(&h7);
    out_u4[idx * 2u + 0u] = r0;
    out_u4[idx * 2u + 1u] = r1;
}

__device__ __forceinline__ uint4 q4_word_to_u4_f16(uint32_t v, float s, float z) {
    uint4 r;
    __half2 h0 = __floats2half2_rn((float)((v >> 0) & 0xFu) * s + z, (float)((v >> 4) & 0xFu) * s + z);
    __half2 h1 = __floats2half2_rn((float)((v >> 8) & 0xFu) * s + z, (float)((v >> 12) & 0xFu) * s + z);
    __half2 h2 = __floats2half2_rn((float)((v >> 16) & 0xFu) * s + z, (float)((v >> 20) & 0xFu) * s + z);
    __half2 h3 = __floats2half2_rn((float)((v >> 24) & 0xFu) * s + z, (float)((v >> 28) & 0xFu) * s + z);
    r.x = *reinterpret_cast<const uint32_t*>(&h0);
    r.y = *reinterpret_cast<const uint32_t*>(&h1);
    r.z = *reinterpret_cast<const uint32_t*>(&h2);
    r.w = *reinterpret_cast<const uint32_t*>(&h3);
    return r;
}

__global__ void t_deq_q4_to_f16_v32(
    const uint4* __restrict__ p16,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    uint4* __restrict__ out_u4,
    uint32_t n,
    uint32_t k_div32,
    uint32_t groups_per_row,
    uint32_t gs_div32,
    uint32_t gs_div32_shift,
    int32_t is_pow2
) {
    uint32_t row = blockIdx.y;
    uint32_t col32 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col32 >= k_div32) return;
    uint64_t idx = (uint64_t)row * (uint64_t)k_div32 + (uint64_t)col32;
    uint32_t g = row * groups_per_row + (is_pow2 ? (col32 >> gs_div32_shift) : (col32 / gs_div32));
    float s = scales[g];
    float z = zeros[g];
    uint4 pv = p16[idx];
    uint64_t out_base = idx * 4u;
    out_u4[out_base + 0u] = q4_word_to_u4_f16(pv.x, s, z);
    out_u4[out_base + 1u] = q4_word_to_u4_f16(pv.y, s, z);
    out_u4[out_base + 2u] = q4_word_to_u4_f16(pv.z, s, z);
    out_u4[out_base + 3u] = q4_word_to_u4_f16(pv.w, s, z);
}

__global__ void t_argmax_f32_stage1(
    const float* __restrict__ logits,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    uint64_t vocab
) {
    __shared__ float best_val[256];
    __shared__ uint32_t best_idx[256];
    uint32_t tid = threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    float lv = -3.4028235e38f;
    uint32_t li = 0u;
    int has = 0;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        float v = logits[i];
        if (!has || v > lv || (v == lv && (uint32_t)i < li)) {
            lv = v;
            li = (uint32_t)i;
            has = 1;
        }
    }
    best_val[tid] = lv;
    best_idx[tid] = has ? li : 0xffffffffu;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            uint32_t oi = best_idx[tid + s];
            float ov = best_val[tid + s];
            uint32_t ci = best_idx[tid];
            float cv = best_val[tid];
            if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                best_val[tid] = ov;
                best_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        partial_vals[blockIdx.x] = best_val[0];
        partial_idxs[blockIdx.x] = best_idx[0];
    }
}

__global__ void t_argmax_f32_stage2(
    const float* __restrict__ partial_vals,
    const uint32_t* __restrict__ partial_idxs,
    uint32_t* __restrict__ out_id,
    uint32_t count
) {
    __shared__ float best_val[256];
    __shared__ uint32_t best_idx[256];
    uint32_t tid = threadIdx.x;
    float lv = -3.4028235e38f;
    uint32_t li = 0xffffffffu;
    for (uint32_t i = tid; i < count; i += blockDim.x) {
        uint32_t oi = partial_idxs[i];
        float ov = partial_vals[i];
        if (oi != 0xffffffffu && (li == 0xffffffffu || ov > lv || (ov == lv && oi < li))) {
            lv = ov;
            li = oi;
        }
    }
    best_val[tid] = lv;
    best_idx[tid] = li;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            uint32_t oi = best_idx[tid + s];
            float ov = best_val[tid + s];
            uint32_t ci = best_idx[tid];
            float cv = best_val[tid];
            if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                best_val[tid] = ov;
                best_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_id[0] = (best_idx[0] == 0xffffffffu) ? 0u : best_idx[0];
}

__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t offset) {
    uint32_t c0 = (uint32_t)(offset & 0xffffffffu);
    uint32_t c1 = (uint32_t)(offset >> 32);
    uint32_t c2 = 0u, c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xffffffffu);
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        uint32_t lo0 = 0xD2511F53u * c0;
        uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        uint32_t lo1 = 0xCD9E8D57u * c2;
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

__global__ void t_sample_top_k_top_p(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_id,
    uint64_t vocab,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint64_t seed,
    uint64_t offset
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float top_vals[64];
    __shared__ uint32_t top_idxs[64];
    __shared__ float top_probs[64];

    uint32_t tid = threadIdx.x;
    uint32_t eff_k = (top_k == 0u || top_k > 64u) ? 64u : top_k;
    if ((uint64_t)eff_k > vocab) eff_k = (uint32_t)vocab;
    float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    if (temperature <= 1e-6f || eff_k == 1u) {
        float lv = -3.4028235e38f;
        uint32_t li = 0xffffffffu;
        for (uint64_t i = tid; i < vocab; i += 256u) {
            float v = logits[i];
            if (li == 0xffffffffu || v > lv || (v == lv && (uint32_t)i < li)) {
                lv = v; li = (uint32_t)i;
            }
        }
        s_val[tid] = lv; s_idx[tid] = li;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                uint32_t oi = s_idx[tid + s]; float ov = s_val[tid + s];
                uint32_t ci = s_idx[tid]; float cv = s_val[tid];
                if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                    s_val[tid] = ov; s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) out_id[0] = (s_idx[0] == 0xffffffffu) ? 0u : s_idx[0];
        return;
    }

    for (uint32_t k = 0u; k < eff_k; ++k) {
        float lv = -3.4028235e38f;
        uint32_t li = 0xffffffffu;
        for (uint64_t i = tid; i < vocab; i += 256u) {
            int taken = 0;
            for (uint32_t p = 0u; p < k; ++p) {
                if (top_idxs[p] == (uint32_t)i) { taken = 1; break; }
            }
            if (taken) continue;
            float v = logits[i];
            if (li == 0xffffffffu || v > lv || (v == lv && (uint32_t)i < li)) {
                lv = v; li = (uint32_t)i;
            }
        }
        s_val[tid] = lv; s_idx[tid] = li;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                uint32_t oi = s_idx[tid + s]; float ov = s_val[tid + s];
                uint32_t ci = s_idx[tid]; float cv = s_val[tid];
                if (oi != 0xffffffffu && (ci == 0xffffffffu || ov > cv || (ov == cv && oi < ci))) {
                    s_val[tid] = ov; s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            top_vals[k] = s_val[0] * inv_t;
            top_idxs[k] = s_idx[0];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float max_v = top_vals[0];
        float sum_exp = 0.0f;
        for (uint32_t k = 0u; k < eff_k; ++k) {
            if (top_idxs[k] == 0xffffffffu) { top_probs[k] = 0.0f; continue; }
            float e = expf(top_vals[k] - max_v);
            top_probs[k] = e;
            sum_exp += e;
        }
        float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (uint32_t k = 0u; k < eff_k; ++k) top_probs[k] *= inv_s;

        float eff_p = (top_p <= 0.0f || top_p > 1.0f) ? 1.0f : top_p;
        float cum = 0.0f;
        uint32_t keep = eff_k;
        for (uint32_t k = 0u; k < eff_k; ++k) {
            cum += top_probs[k];
            if (cum >= eff_p) { keep = k + 1u; break; }
        }
        float kept_sum = 0.0f;
        for (uint32_t k = 0u; k < keep; ++k) kept_sum += top_probs[k];
        float r = philox_uniform(seed, offset) * kept_sum;
        float acc = 0.0f;
        uint32_t chosen = top_idxs[0];
        for (uint32_t k = 0u; k < keep; ++k) {
            acc += top_probs[k];
            if (r <= acc) { chosen = top_idxs[k]; break; }
        }
        out_id[0] = (chosen == 0xffffffffu) ? 0u : chosen;
    }
}

__global__ void t_kv_rope_append_freq_f32(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, float* k_cache, float* v_cache,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t half = head_dim / 2u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_q = seq_q * heads * half;
    if (idx < total_q) {
        uint64_t d = idx % half;
        uint64_t tmp = idx / half;
        uint64_t h = tmp % heads;
        uint64_t s = tmp / heads;
        uint64_t pos = pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t in_base = (s * heads + h) * head_dim;
        uint64_t out_base = (h * seq_q + s) * head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = seq_q * kv_heads * half;
    if (idx < total_kv) {
        uint64_t d = idx % half;
        uint64_t tmp = idx / half;
        uint64_t kh = tmp % kv_heads;
        uint64_t s = tmp / kv_heads;
        uint64_t pos = pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t in_base = (s * kv_heads + kh) * head_dim;
        uint64_t cache_base = (kh * max_seq + pos) * head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half] = v_in[in_base + d + half];
    }
}

__global__ void t_kv_rope_append_devpos_freq_f32(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, float* k_cache, float* v_cache,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t half = head_dim / 2u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t pos = d_pos[0];
    uint64_t total_q = heads * half;
    if (idx < total_q) {
        uint64_t d = idx % half;
        uint64_t h = idx / half;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t base = h * head_dim;
        float x0 = q_in[base + d];
        float x1 = q_in[base + d + half];
        q_out[base + d] = x0 * cs - x1 * sn;
        q_out[base + d + half] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = kv_heads * half;
    if (idx < total_kv) {
        uint64_t d = idx % half;
        uint64_t kh = idx / half;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t in_base = kh * head_dim;
        uint64_t cache_base = (kh * max_seq + pos) * head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_cache[cache_base + d] = k0 * cs - k1 * sn;
        k_cache[cache_base + d + half] = k0 * sn + k1 * cs;
        v_cache[cache_base + d] = v_in[in_base + d];
        v_cache[cache_base + d + half] = v_in[in_base + d + half];
    }
}

/* One warp per token and head. Reduce in the same column order as
 * t_rmsnorm_fwd, then rotate directly into the query or cache layout. */
__device__ __forceinline__ void kv_packed_block(unsigned& group, unsigned& head, bool adjacent) {
    group = blockIdx.x;
    head = blockIdx.y;
#if __CUDA_ARCH__ == 750
    // Adjacent heads share projection rows and rotary data on Turing.
    if (adjacent && gridDim.x <= UINT32_MAX / gridDim.y) {
        unsigned index = blockIdx.y * gridDim.x + blockIdx.x;
        group = index / gridDim.y;
        head = index % gridDim.y;
    }
#endif
}

__device__ __forceinline__ void kv_norm_rope_f16_body(
    const float* q, const float* k, const float* v, float* rot,
    __half* kc, __half* vc, uint64_t seq, uint64_t heads, uint64_t kv_heads,
    uint64_t dim, uint64_t offset, uint64_t capacity, const float* freq, float mscale,
    const float* qw, const float* kw, float eps, uint64_t packed_heads, bool device_pos = false,
    bool half_q = false, bool use_table = false
) {
    uint32_t lane = threadIdx.x & 31u;
    unsigned group, head;
    kv_packed_block(group, head, half_q && dim == 128u);
    uint64_t token = group * 4ull + (threadIdx.x >> 5);
    if (token >= seq) return;
    bool is_key = head >= heads;
    uint64_t h = is_key ? head - heads : head;
    uint64_t pos = offset + token;
    uint64_t stride_heads = packed_heads ? packed_heads : (is_key ? kv_heads : heads);
    uint64_t src = (token * stride_heads + h) * dim + lane;
    const float* in = (is_key ? k : q) + src;
    const float* weight = (is_key ? kw : qw) + lane;
    float x[4] = {in[0], in[32], 0.f, 0.f};
    if (dim == 128u) {
        x[2] = in[64];
        x[3] = in[96];
    }
    float even = __fmul_rn(x[0], x[0]) + __fmul_rn(x[2], x[2]);
    float odd = __fmul_rn(x[1], x[1]) + __fmul_rn(x[3], x[3]);
    float sum = even + odd;
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, i);
    float inv = rsqrtf(__shfl_sync(0xffffffffu, sum, 0) / (float)dim + eps);
    uint32_t stride = (uint32_t)dim / 64u;
    uint64_t dst = is_key ? (h * capacity + pos) * dim : (h * seq + token) * dim;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        if (i >= stride) break;
        uint32_t j = i + stride;
        float a = x[i] * inv * weight[i * 32];
        float b = x[j] * inv * weight[j * 32];
        float cs, sn;
        if (use_table) {
            uint64_t index = token * dim + lane + i * 32u;
            cs = freq[index];
            sn = freq[index + dim / 2u];
        } else {
            float angle = (float)pos * freq[lane + i * 32];
            cs = cosf(angle) * mscale;
            sn = sinf(angle) * mscale;
        }
        float lo = a * cs - b * sn;
        // Match the FMA operand order of each unfused RoPE kernel.
        float hi = device_pos ? __fmaf_rn(a, sn, __fmul_rn(b, cs)) : b * cs + a * sn;
        if (is_key) {
            kc[dst + lane + i * 32] = __float2half_rn(lo);
            kc[dst + lane + j * 32] = __float2half_rn(hi);
            vc[dst + lane + i * 32] = __float2half_rn(v[src + i * 32]);
            vc[dst + lane + j * 32] = __float2half_rn(v[src + j * 32]);
        } else if (half_q) {
            __half* dest = reinterpret_cast<__half*>(rot);
            dest[dst + lane + i * 32] = __float2half_rn(lo);
            dest[dst + lane + j * 32] = __float2half_rn(hi);
        } else {
            rot[dst + lane + i * 32] = lo;
            rot[dst + lane + j * 32] = hi;
        }
    }
}

__global__ void t_kv_norm_rope_f16(
    const float* q, const float* k, const float* v, float* rot,
    __half* kc, __half* vc, uint64_t seq, uint64_t heads, uint64_t kv_heads,
    uint64_t dim, uint64_t offset, uint64_t capacity, const float* freq, float mscale,
    const float* qw, const float* kw, float eps
) {
    kv_norm_rope_f16_body(q, k, v, rot, kc, vc, seq, heads, kv_heads, dim, offset,
                          capacity, freq, mscale, qw, kw, eps, 0);
}

/* Read the changing position on device so graph replay sees the latest KV
 * offset. One warp handles one Q or KV head for a single generated token. */
__global__ void t_kv_norm_devpos_f16(
    const float* q, const float* k, const float* v, float* rot,
    __half* kc, __half* vc, uint64_t heads, uint64_t kv_heads,
    uint64_t dim, const uint64_t* d_pos, uint64_t capacity, const float* freq,
    float mscale, const float* qw, const float* kw, float eps
) {
    kv_norm_rope_f16_body(q, k, v, rot, kc, vc, 1u, heads, kv_heads, dim, *d_pos,
                          capacity, freq, mscale, qw, kw, eps, 0, true);
}

/* Same 256-thread sum order as t_rmsnorm_fwd. Warp zero reduces the
 * partials, then each thread stores the rounded GEMM input directly. */
__global__ void t_kv_norm_cast_f16(
    const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ y,
    uint64_t cols, float eps
) {
    __shared__ float partial[256];
    __shared__ float inv;
    unsigned t = threadIdx.x;
    uint64_t base = (uint64_t)blockIdx.x * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    if (cols == 1024u) {
        float v[4], scale[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned j = t + 256u * i;
            v[i] = x[base + j];
            scale[i] = w[j];
        }
        float squares = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) squares += v[i] * v[i];
        partial[t] = squares;
        __syncthreads();
        unsigned lane = t & 31u;
        float even = (partial[lane] + partial[lane + 128u]) + (partial[lane + 64u] + partial[lane + 192u]);
        float odd = (partial[lane + 32u] + partial[lane + 160u]) + (partial[lane + 96u] + partial[lane + 224u]);
        float total = even + odd;
        #pragma unroll
        for (int d = 16; d; d >>= 1) total += __shfl_down_sync(0xffffffffu, total, d);
        float rms = rsqrtf(__shfl_sync(0xffffffffu, total, 0) * (1.f / 1024.f) + eps);
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            y[base + t + 256u * i] = __float2half_rn(v[i] * rms * scale[i]);
        return;
    }
#endif
    // Cache short rows in registers across the reduction. Keep both
    // the 256-thread sum order and the generic path for wider rows.
    float values[4];
    float sum = 0.f;
    if (cols <= 1024u) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned c = t + i * 256u;
            if (c < cols) {
                values[i] = x[base + c];
                sum += values[i] * values[i];
            }
        }
    } else {
        for (uint64_t c = t; c < cols; c += 256u) {
            float v = x[base + c];
            sum += v * v;
        }
    }
    partial[t] = sum;
    __syncthreads();
    if (t < 32u) {
        float even = (partial[t] + partial[t + 128u]) + (partial[t + 64u] + partial[t + 192u]);
        float odd = (partial[t + 32u] + partial[t + 160u]) + (partial[t + 96u] + partial[t + 224u]);
        float total = even + odd;
        #pragma unroll
        for (int i = 16; i; i >>= 1) total += __shfl_down_sync(0xffffffffu, total, i);
        if (t == 0) inv = rsqrtf(total / (float)cols + eps);
    }
    __syncthreads();
    if (cols <= 1024u) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned c = t + i * 256u;
            if (c < cols) y[base + c] = __float2half_rn(values[i] * inv * w[c]);
        }
        return;
    }
    for (uint64_t c = t; c < cols; c += 256u) {
        y[base + c] = __float2half_rn(x[base + c] * inv * w[c]);
    }
}

__global__ void t_kv_packed_norm_rope_f16(
    const float* qkv, float* rot, __half* kc, __half* vc,
    uint64_t seq, uint64_t heads, uint64_t kv_heads, uint64_t dim,
    uint64_t offset, uint64_t capacity, const float* freq, float mscale,
    const float* qw, const float* kw, float eps
) {
    const float* k = qkv + heads * dim;
    kv_norm_rope_f16_body(qkv, k, k + kv_heads * dim, rot, kc, vc, seq, heads, kv_heads, dim,
                          offset, capacity, freq, mscale, qw, kw, eps, heads + 2u * kv_heads);
}

// Reuse the same sines and cosines across all heads and layers of one prompt.
__global__ void t_kv_angles(float* table, const float* freq, uint64_t dim, uint64_t offset, float scale) {
    unsigned i = threadIdx.x;
    uint64_t token = blockIdx.x;
    float angle = (float)(offset + token) * freq[i];
    table[token * dim + i] = cosf(angle) * scale;
    table[token * dim + dim / 2u + i] = sinf(angle) * scale;
}

__global__ void t_kv_packed_angles(
    const float* qkv, float* rot, __half* kc, __half* vc,
    uint64_t seq, uint64_t heads, uint64_t kv_heads, uint64_t dim,
    uint64_t offset, uint64_t capacity, const float* freq, float mscale,
    const float* qw, const float* kw, float eps
) {
    const float* k = qkv + heads * dim;
    kv_norm_rope_f16_body(qkv, k, k + kv_heads * dim, rot, kc, vc, seq, heads, kv_heads, dim,
                          offset, capacity, freq, mscale, qw, kw, eps, heads + 2u * kv_heads, false, true, true);
}

// Only the Tensor Core path consumes these queries. Round after RoPE,
// at the same point in the calculation as the FP32 query loader.
__global__ void t_kv_norm_rope_q16(
    const float* qkv, float* rot, __half* kc, __half* vc,
    uint64_t seq, uint64_t heads, uint64_t kv_heads, uint64_t dim,
    uint64_t offset, uint64_t capacity, const float* freq, float mscale,
    const float* qw, const float* kw, float eps
) {
    const float* k = qkv + heads * dim;
#if __CUDA_ARCH__ == 750
    // Specialize the two rotary pairs when no angle table is available.
    if (dim == 128u) {
        kv_norm_rope_f16_body(qkv, k, k + kv_heads * dim, rot, kc, vc, seq, heads, kv_heads, 128u,
                              offset, capacity, freq, mscale, qw, kw, eps, heads + 2u * kv_heads, false, true);
        return;
    }
#endif
    kv_norm_rope_f16_body(qkv, k, k + kv_heads * dim, rot, kc, vc, seq, heads, kv_heads, dim,
                          offset, capacity, freq, mscale, qw, kw, eps, heads + 2u * kv_heads, false, true);
}

// Gate and up are float4 vectors. Store four rounded outputs with one
// aligned 64-bit write so adjacent lanes touch contiguous eight-byte slots.
__device__ __forceinline__ uint2 kv_swiglu_half4(float4 g, float4 u) {
    float x = (g.x / (1.f + expf(-g.x))) * u.x;
    float y = (g.y / (1.f + expf(-g.y))) * u.y;
    float z = (g.z / (1.f + expf(-g.z))) * u.z;
    float w = (g.w / (1.f + expf(-g.w))) * u.w;
    __half2 xy = __floats2half2_rn(x, y);
    __half2 zw = __floats2half2_rn(z, w);
    uint2 result;
    memcpy(&result.x, &xy, sizeof(xy));
    memcpy(&result.y, &zw, sizeof(zw));
    return result;
}

__global__ void t_kv_packed_swiglu_f16(
    const float4* __restrict__ pair, uint2* __restrict__ out, uint32_t width
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    uint64_t row = (uint64_t)blockIdx.y * width;
    uint64_t src = row * 2u + col;
    out[row + col] = kv_swiglu_half4(pair[src], pair[src + width]);
}

/* Vectorized 128-bit FP16 packed Gate+Up SwiGLU -> FP16 output (width8 = hidden / 8). */
__global__ void t_kv_packed_swiglu_h16(
    const uint4* __restrict__ pair, uint4* __restrict__ out, uint32_t width8
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width8) return;
    uint64_t row = (uint64_t)blockIdx.y * width8;
    uint4 gq = pair[row * 2u + col];
    uint4 uq = pair[row * 2u + width8 + col];
    const __half2* g2 = reinterpret_cast<const __half2*>(&gq);
    const __half2* u2 = reinterpret_cast<const __half2*>(&uq);
    uint4 res;
    __half2* o2 = reinterpret_cast<__half2*>(&res);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gv = __half22float2(g2[i]);
        float2 uv = __half22float2(u2[i]);
        float ox = (gv.x / (1.f + expf(-gv.x))) * uv.x;
        float oy = (gv.y / (1.f + expf(-gv.y))) * uv.y;
        o2[i] = __floats2half2_rn(ox, oy);
    }
    out[row + col] = res;
}

/* Fused head RMSNorm + RoPE from packed FP16 QKV using precomputed angle table.
 * dim == 128 uses coalesced __half2 loads/stores (2 x 128B transactions per warp). */
__global__ void t_kv_packed_angles_h16(
    const __half* __restrict__ qkv, __half* __restrict__ rot,
    __half* __restrict__ kc, __half* __restrict__ vc,
    uint64_t seq, uint64_t heads, uint64_t kv_heads, uint64_t dim,
    uint64_t offset, uint64_t capacity, const float* __restrict__ freq, float mscale,
    const float* __restrict__ qw, const float* __restrict__ kw, float eps
) {
    (void)mscale;
    uint32_t lane = threadIdx.x & 31u;
    unsigned group, head;
    kv_packed_block(group, head, dim == 128u);
    uint64_t token = group * 4ull + (threadIdx.x >> 5);
    if (token >= seq) return;
    bool is_key = head >= heads;
    uint64_t h = is_key ? head - heads : head;
    uint64_t pos = offset + token;
    uint64_t stride_heads = heads + 2u * kv_heads;
    uint64_t dst = is_key ? (h * capacity + pos) * dim : (h * seq + token) * dim;
    if (dim == 128u) {
        const __half2* in2 = reinterpret_cast<const __half2*>(
            qkv + (token * stride_heads + (is_key ? heads + h : h)) * 128u);
        const float2* wt2 = reinterpret_cast<const float2*>(is_key ? kw : qw);
        const float2* fr2 = reinterpret_cast<const float2*>(freq + token * 128u);
        __half2 h_lo = in2[lane];
        __half2 h_hi = in2[lane + 32u];
        float2 a = __half22float2(h_lo);
        float2 b = __half22float2(h_hi);
        float sum = (a.x * a.x + b.x * b.x) + (a.y * a.y + b.y * b.y);
        #pragma unroll
        for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, i);
        float inv = rsqrtf(__shfl_sync(0xffffffffu, sum, 0) * (1.f / 128.f) + eps);
        float2 w0 = wt2[lane];
        float2 w1 = wt2[lane + 32u];
        float2 cs = fr2[lane];
        float2 sn = fr2[lane + 32u];
        float ax = a.x * inv * w0.x, ay = a.y * inv * w0.y;
        float bx = b.x * inv * w1.x, by = b.y * inv * w1.y;
        __half2 out_lo = __floats2half2_rn(ax * cs.x - bx * sn.x, ay * cs.y - by * sn.y);
        __half2 out_hi = __floats2half2_rn(bx * cs.x + ax * sn.x, by * cs.y + ay * sn.y);
        if (is_key) {
            const __half2* v2 = reinterpret_cast<const __half2*>(
                qkv + (token * stride_heads + heads + kv_heads + h) * 128u);
            __half2* kc2 = reinterpret_cast<__half2*>(kc + dst);
            __half2* vc2 = reinterpret_cast<__half2*>(vc + dst);
            kc2[lane] = out_lo;
            kc2[lane + 32u] = out_hi;
            vc2[lane] = v2[lane];
            vc2[lane + 32u] = v2[lane + 32u];
        } else {
            __half2* rot2 = reinterpret_cast<__half2*>(rot + dst);
            rot2[lane] = out_lo;
            rot2[lane + 32u] = out_hi;
        }
        return;
    }
    const __half* base_in = qkv + (token * stride_heads + (is_key ? heads + h : h)) * dim + lane;
    const __half* base_v = qkv + (token * stride_heads + heads + kv_heads + h) * dim + lane;
    const float* weight = (is_key ? kw : qw) + lane;
    float x0 = __half2float(base_in[0]);
    float x1 = __half2float(base_in[32]);
    float sum = __fmul_rn(x0, x0) + __fmul_rn(x1, x1);
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, i);
    float inv = rsqrtf(__shfl_sync(0xffffffffu, sum, 0) / (float)dim + eps);
    float a = x0 * inv * weight[0];
    float b = x1 * inv * weight[32];
    uint64_t index = token * dim + lane;
    float cs = freq[index];
    float sn = freq[index + dim / 2u];
    float lo = a * cs - b * sn;
    float hi = b * cs + a * sn;
    if (is_key) {
        kc[dst + lane] = __float2half_rn(lo);
        kc[dst + lane + 32] = __float2half_rn(hi);
        vc[dst + lane] = base_v[0];
        vc[dst + lane + 32] = base_v[32];
    } else {
        rot[dst + lane] = __float2half_rn(lo);
        rot[dst + lane + 32] = __float2half_rn(hi);
    }
}

__global__ void t_kv_rope_append_freq_f16(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, __half* k_cache, __half* v_cache,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t half = head_dim / 2u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_q = seq_q * heads * half;
    if (idx < total_q) {
        uint64_t d = idx % half;
        uint64_t tmp = idx / half;
        uint64_t h = tmp % heads;
        uint64_t s = tmp / heads;
        uint64_t pos = pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t in_base = (s * heads + h) * head_dim;
        uint64_t out_base = (h * seq_q + s) * head_dim;
        float x0 = q_in[in_base + d];
        float x1 = q_in[in_base + d + half];
        q_out[out_base + d] = x0 * cs - x1 * sn;
        q_out[out_base + d + half] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = seq_q * kv_heads * half;
    if (idx < total_kv) {
        uint64_t d = idx % half;
        uint64_t tmp = idx / half;
        uint64_t kh = tmp % kv_heads;
        uint64_t s = tmp / kv_heads;
        uint64_t pos = pos_offset + s;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t in_base = (s * kv_heads + kh) * head_dim;
        uint64_t cache_base = (kh * max_seq + pos) * head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_cache[cache_base + d] = __float2half_rn(k0 * cs - k1 * sn);
        k_cache[cache_base + d + half] = __float2half_rn(k0 * sn + k1 * cs);
        v_cache[cache_base + d] = __float2half_rn(v_in[in_base + d]);
        v_cache[cache_base + d + half] = __float2half_rn(v_in[in_base + d + half]);
    }
}

__global__ void t_kv_rope_append_devpos_freq_f16(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, __half* k_cache, __half* v_cache,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t half = head_dim / 2u;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t pos = d_pos[0];
    uint64_t total_q = heads * half;
    if (idx < total_q) {
        uint64_t d = idx % half;
        uint64_t h = idx / half;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t base = h * head_dim;
        float x0 = q_in[base + d];
        float x1 = q_in[base + d + half];
        q_out[base + d] = x0 * cs - x1 * sn;
        q_out[base + d + half] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = kv_heads * half;
    if (idx < total_kv) {
        uint64_t d = idx % half;
        uint64_t kh = idx / half;
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t in_base = kh * head_dim;
        uint64_t cache_base = (kh * max_seq + pos) * head_dim;
        float k0 = k_in[in_base + d];
        float k1 = k_in[in_base + d + half];
        k_cache[cache_base + d] = __float2half_rn(k0 * cs - k1 * sn);
        k_cache[cache_base + d + half] = __float2half_rn(k0 * sn + k1 * cs);
        v_cache[cache_base + d] = __float2half_rn(v_in[in_base + d]);
        v_cache[cache_base + d + half] = __float2half_rn(v_in[in_base + d + half]);
    }
}

__device__ __forceinline__ float kv_warp_max_abs(float v) {
    v = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, v, off);
        if (other > v) v = other;
    }
    return __shfl_sync(0xffffffffu, v, 0);
}

__global__ void t_kv_rope_append_freq_i8(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, int8_t* k_cache, int8_t* v_cache,
    float* k_scale, float* v_scale,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    // 1 warp (32 threads) per (s, head): handles Q rotation for h < heads and KV quantize for h < kv_heads.
    uint64_t gid = (uint64_t)blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (gid >= seq_q * heads) return;
    uint64_t h = gid % heads;
    uint64_t s = gid / heads;
    uint64_t pos = pos_offset + s;
    uint64_t half = head_dim / 2u;

    uint64_t q_in_base = (s * heads + h) * head_dim;
    uint64_t q_out_base = (h * seq_q + s) * head_dim;
    for (uint64_t d = lane; d < half; d += 32u) {
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        float x0 = q_in[q_in_base + d];
        float x1 = q_in[q_in_base + d + half];
        q_out[q_out_base + d] = x0 * cs - x1 * sn;
        q_out[q_out_base + d + half] = x0 * sn + x1 * cs;
    }

    if (h < kv_heads) {
        uint64_t in_base = (s * kv_heads + h) * head_dim;
        uint64_t cache_base = (h * max_seq + pos) * head_dim;
        uint64_t scale_idx = h * max_seq + pos;
        float k_max = 0.0f;
        float v_max = 0.0f;
        for (uint64_t d = lane; d < half; d += 32u) {
            float angle = (float)pos * inv_freq[d];
            float cs = cosf(angle) * mscale;
            float sn = sinf(angle) * mscale;
            float k0 = k_in[in_base + d];
            float k1 = k_in[in_base + d + half];
            float rk0 = fabsf(k0 * cs - k1 * sn);
            float rk1 = fabsf(k0 * sn + k1 * cs);
            if (rk0 > k_max) k_max = rk0;
            if (rk1 > k_max) k_max = rk1;
            float rv0 = fabsf(v_in[in_base + d]);
            float rv1 = fabsf(v_in[in_base + d + half]);
            if (rv0 > v_max) v_max = rv0;
            if (rv1 > v_max) v_max = rv1;
        }
        k_max = kv_warp_max_abs(k_max);
        v_max = kv_warp_max_abs(v_max);
        float ks = (k_max > 0.0f) ? (k_max / 127.0f) : 1.0f;
        float vs = (v_max > 0.0f) ? (v_max / 127.0f) : 1.0f;
        float inv_ks = (k_max > 0.0f) ? (127.0f / k_max) : 0.0f;
        float inv_vs = (v_max > 0.0f) ? (127.0f / v_max) : 0.0f;
        if (lane == 0u) {
            k_scale[scale_idx] = ks;
            v_scale[scale_idx] = vs;
        }
        for (uint64_t d = lane; d < half; d += 32u) {
            float angle = (float)pos * inv_freq[d];
            float cs = cosf(angle) * mscale;
            float sn = sinf(angle) * mscale;
            float k0 = k_in[in_base + d];
            float k1 = k_in[in_base + d + half];
            int qk0 = __float2int_rn((k0 * cs - k1 * sn) * inv_ks);
            int qk1 = __float2int_rn((k0 * sn + k1 * cs) * inv_ks);
            int qv0 = __float2int_rn(v_in[in_base + d] * inv_vs);
            int qv1 = __float2int_rn(v_in[in_base + d + half] * inv_vs);
            k_cache[cache_base + d] = (int8_t)((qk0 > 127) ? 127 : ((qk0 < -127) ? -127 : qk0));
            k_cache[cache_base + d + half] = (int8_t)((qk1 > 127) ? 127 : ((qk1 < -127) ? -127 : qk1));
            v_cache[cache_base + d] = (int8_t)((qv0 > 127) ? 127 : ((qv0 < -127) ? -127 : qv0));
            v_cache[cache_base + d + half] = (int8_t)((qv1 > 127) ? 127 : ((qv1 < -127) ? -127 : qv1));
        }
    }
}

__device__ __forceinline__ void kv_quant_q4_pack_row(
    const float* vals, uint8_t* dst_bytes, float* dst_scales, uint64_t head_dim, uint32_t lane
) {
    uint64_t n_blocks = head_dim / 32u;
    for (uint64_t b = 0u; b < n_blocks; ++b) {
        float x = vals[b * 32u + lane];
        float amax = kv_warp_max_abs(fabsf(x));
        float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        if (lane == 0u) dst_scales[b] = sc;
        int q = __float2int_rn(x * inv);
        if (q < -8) q = -8;
        if (q > 7) q = 7;
        uint32_t u = (uint32_t)(q + 8);
        uint32_t hi_u = __shfl_down_sync(0xffffffffu, u, 16);
        if (lane < 16u) {
            dst_bytes[b * 16u + lane] = (uint8_t)((u & 0xFu) | ((hi_u & 0xFu) << 4));
        }
    }
}

__global__ void t_kv_rope_append_freq_q4_sym(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scale, float* v_scale,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (gid >= seq_q * heads || head_dim > 512u || (head_dim & 31u) != 0u) return;
    __shared__ float sm_k[512];
    __shared__ float sm_v[512];
    uint64_t h = gid % heads;
    uint64_t s = gid / heads;
    uint64_t pos = pos_offset + s;
    uint64_t half = head_dim / 2u;

    uint64_t q_in_base = (s * heads + h) * head_dim;
    uint64_t q_out_base = (h * seq_q + s) * head_dim;
    for (uint64_t d = lane; d < half; d += 32u) {
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        float x0 = q_in[q_in_base + d];
        float x1 = q_in[q_in_base + d + half];
        q_out[q_out_base + d] = x0 * cs - x1 * sn;
        q_out[q_out_base + d + half] = x0 * sn + x1 * cs;
    }
    if (h < kv_heads) {
        uint64_t in_base = (s * kv_heads + h) * head_dim;
        uint64_t cache_base = ((h * max_seq + pos) * head_dim) / 2u;
        uint64_t sc_base = (h * max_seq + pos) * (head_dim / 32u);
        for (uint64_t d = lane; d < half; d += 32u) {
            float angle = (float)pos * inv_freq[d];
            float cs = cosf(angle) * mscale;
            float sn = sinf(angle) * mscale;
            float k0 = k_in[in_base + d];
            float k1 = k_in[in_base + d + half];
            sm_k[d] = k0 * cs - k1 * sn;
            sm_k[d + half] = k0 * sn + k1 * cs;
            sm_v[d] = v_in[in_base + d];
            sm_v[d + half] = v_in[in_base + d + half];
        }
        __syncwarp();
        kv_quant_q4_pack_row(sm_k, k_cache + cache_base, k_scale + sc_base, head_dim, lane);
        kv_quant_q4_pack_row(sm_v, v_cache + cache_base, v_scale + sc_base, head_dim, lane);
    }
}

__global__ void t_kv_rope_append_devpos_freq_q4_sym(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scale, float* v_scale,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t h = (uint64_t)blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (h >= heads || head_dim > 512u || (head_dim & 31u) != 0u) return;
    __shared__ float sm_k[512];
    __shared__ float sm_v[512];
    uint64_t pos = d_pos[0];
    uint64_t half = head_dim / 2u;
    uint64_t base = h * head_dim;
    for (uint64_t d = lane; d < half; d += 32u) {
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        float x0 = q_in[base + d];
        float x1 = q_in[base + d + half];
        q_out[base + d] = x0 * cs - x1 * sn;
        q_out[base + d + half] = x0 * sn + x1 * cs;
    }
    if (h < kv_heads) {
        uint64_t cache_base = ((h * max_seq + pos) * head_dim) / 2u;
        uint64_t sc_base = (h * max_seq + pos) * (head_dim / 32u);
        for (uint64_t d = lane; d < half; d += 32u) {
            float angle = (float)pos * inv_freq[d];
            float cs = cosf(angle) * mscale;
            float sn = sinf(angle) * mscale;
            float k0 = k_in[base + d];
            float k1 = k_in[base + d + half];
            sm_k[d] = k0 * cs - k1 * sn;
            sm_k[d + half] = k0 * sn + k1 * cs;
            sm_v[d] = v_in[base + d];
            sm_v[d + half] = v_in[base + d + half];
        }
        __syncwarp();
        kv_quant_q4_pack_row(sm_k, k_cache + cache_base, k_scale + sc_base, head_dim, lane);
        kv_quant_q4_pack_row(sm_v, v_cache + cache_base, v_scale + sc_base, head_dim, lane);
    }
}

__device__ __forceinline__ float kv_deq_q4_elem(const uint8_t* row_bytes, const float* row_scales, uint64_t d) {
    uint64_t b = d >> 5;
    uint64_t r = d & 31u;
    uint8_t packed = row_bytes[b * 16u + (r & 15u)];
    int q = (int)((r < 16u) ? (packed & 0xFu) : (packed >> 4)) - 8;
    return (float)q * row_scales[b];
}

__global__ void t_kv_gqa_sdpa_q4_sym(
    const float* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scale, const float* v_scale, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = heads * seq_q;
    if (gid >= total || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][256];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t sq = gid % seq_q;
    uint64_t h = gid / seq_q;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = (h * seq_q + sq) * head_dim;
    uint64_t out_base = (sq * heads + h) * head_dim;
    uint64_t n_blocks = head_dim / 32u;
    uint64_t kv_byte_base = (kv_h * max_seq * head_dim) / 2u;
    uint64_t sc_base = kv_h * max_seq * n_blocks;
    uint64_t valid_len = pos_offset + sq + 1u;

    if (head_dim <= 256u) {
        float o_reg[8];
        for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            const uint8_t* kr = k_cache + kv_byte_base + (sk * head_dim) / 2u;
            const uint8_t* vr = v_cache + kv_byte_base + (sk * head_dim) / 2u;
            const float* ks = k_scale + sc_base + sk * n_blocks;
            const float* vs = v_scale + sc_base + sk * n_blocks;
            float dot = 0.0f;
            for (uint64_t b = 0u; b < n_blocks; ++b) {
                uint64_t d = b * 32u + lane;
                dot += q[q_base + d] * kv_deq_q4_elem(kr, ks, d);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            denom = denom * corr + prob;
            for (uint64_t b = 0u; b < n_blocks; ++b) {
                uint64_t d = b * 32u + lane;
                o_reg[b] = o_reg[b] * corr + prob * kv_deq_q4_elem(vr, vs, d);
            }
            row_max = new_max;
        }
        if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
        for (uint64_t b = 0u; b < n_blocks; ++b) sm_o[warp][b * 32u + lane] = o_reg[b];
        __syncthreads();
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            out[out_base + d] = (sm_o[0][d] * c0 + sm_o[1][d] * c1 + sm_o[2][d] * c2 + sm_o[3][d] * c3) * inv;
        }
        return;
    }
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        const uint8_t* kr = k_cache + kv_byte_base + (sk * head_dim) / 2u;
        const uint8_t* vr = v_cache + kv_byte_base + (sk * head_dim) / 2u;
        const float* ks = k_scale + sc_base + sk * n_blocks;
        const float* vs = v_scale + sc_base + sk * n_blocks;
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * kv_deq_q4_elem(kr, ks, d);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[out_base + d] = out[out_base + d] * corr + prob * kv_deq_q4_elem(vr, vs, d);
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] *= inv;
}

__global__ void t_kv_gqa_sdpa_devpos_q4_sym(
    const float* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scale, const float* v_scale, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq, float scale
) {
    uint64_t h = (uint64_t)blockIdx.x;
    if (h >= heads || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][256];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = h * head_dim;
    uint64_t n_blocks = head_dim / 32u;
    uint64_t kv_byte_base = (kv_h * max_seq * head_dim) / 2u;
    uint64_t sc_base = kv_h * max_seq * n_blocks;
    uint64_t valid_len = d_pos[0] + 1u;

    if (head_dim <= 256u) {
        float o_reg[8];
        for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            const uint8_t* kr = k_cache + kv_byte_base + (sk * head_dim) / 2u;
            const uint8_t* vr = v_cache + kv_byte_base + (sk * head_dim) / 2u;
            const float* ks = k_scale + sc_base + sk * n_blocks;
            const float* vs = v_scale + sc_base + sk * n_blocks;
            float dot = 0.0f;
            for (uint64_t b = 0u; b < n_blocks; ++b) {
                uint64_t d = b * 32u + lane;
                dot += q[q_base + d] * kv_deq_q4_elem(kr, ks, d);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            denom = denom * corr + prob;
            for (uint64_t b = 0u; b < n_blocks; ++b) {
                uint64_t d = b * 32u + lane;
                o_reg[b] = o_reg[b] * corr + prob * kv_deq_q4_elem(vr, vs, d);
            }
            row_max = new_max;
        }
        if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
        for (uint64_t b = 0u; b < n_blocks; ++b) sm_o[warp][b * 32u + lane] = o_reg[b];
        __syncthreads();
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            out[q_base + d] = (sm_o[0][d] * c0 + sm_o[1][d] * c1 + sm_o[2][d] * c2 + sm_o[3][d] * c3) * inv;
        }
        return;
    }
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        const uint8_t* kr = k_cache + kv_byte_base + (sk * head_dim) / 2u;
        const uint8_t* vr = v_cache + kv_byte_base + (sk * head_dim) / 2u;
        const float* ks = k_scale + sc_base + sk * n_blocks;
        const float* vs = v_scale + sc_base + sk * n_blocks;
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * kv_deq_q4_elem(kr, ks, d);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[q_base + d] = out[q_base + d] * corr + prob * kv_deq_q4_elem(vr, vs, d);
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] *= inv;
}

__global__ void t_kv_rope_append_devpos_freq_i8(
    const float* q_in, const float* k_in, const float* v_in,
    float* q_out, int8_t* k_cache, int8_t* v_cache,
    float* k_scale, float* v_scale,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq,
    const float* inv_freq, float mscale
) {
    uint64_t h = (uint64_t)blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (h >= heads) return;
    uint64_t pos = d_pos[0];
    uint64_t half = head_dim / 2u;
    uint64_t base = h * head_dim;
    for (uint64_t d = lane; d < half; d += 32u) {
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        float x0 = q_in[base + d];
        float x1 = q_in[base + d + half];
        q_out[base + d] = x0 * cs - x1 * sn;
        q_out[base + d + half] = x0 * sn + x1 * cs;
    }
    if (h < kv_heads) {
        uint64_t cache_base = (h * max_seq + pos) * head_dim;
        uint64_t scale_idx = h * max_seq + pos;
        float k_max = 0.0f;
        float v_max = 0.0f;
        for (uint64_t d = lane; d < half; d += 32u) {
            float angle = (float)pos * inv_freq[d];
            float cs = cosf(angle) * mscale;
            float sn = sinf(angle) * mscale;
            float k0 = k_in[base + d];
            float k1 = k_in[base + d + half];
            float rk0 = fabsf(k0 * cs - k1 * sn);
            float rk1 = fabsf(k0 * sn + k1 * cs);
            if (rk0 > k_max) k_max = rk0;
            if (rk1 > k_max) k_max = rk1;
            float rv0 = fabsf(v_in[base + d]);
            float rv1 = fabsf(v_in[base + d + half]);
            if (rv0 > v_max) v_max = rv0;
            if (rv1 > v_max) v_max = rv1;
        }
        k_max = kv_warp_max_abs(k_max);
        v_max = kv_warp_max_abs(v_max);
        float ks = (k_max > 0.0f) ? (k_max / 127.0f) : 1.0f;
        float vs = (v_max > 0.0f) ? (v_max / 127.0f) : 1.0f;
        float inv_ks = (k_max > 0.0f) ? (127.0f / k_max) : 0.0f;
        float inv_vs = (v_max > 0.0f) ? (127.0f / v_max) : 0.0f;
        if (lane == 0u) {
            k_scale[scale_idx] = ks;
            v_scale[scale_idx] = vs;
        }
        for (uint64_t d = lane; d < half; d += 32u) {
            float angle = (float)pos * inv_freq[d];
            float cs = cosf(angle) * mscale;
            float sn = sinf(angle) * mscale;
            float k0 = k_in[base + d];
            float k1 = k_in[base + d + half];
            int qk0 = __float2int_rn((k0 * cs - k1 * sn) * inv_ks);
            int qk1 = __float2int_rn((k0 * sn + k1 * cs) * inv_ks);
            int qv0 = __float2int_rn(v_in[base + d] * inv_vs);
            int qv1 = __float2int_rn(v_in[base + d + half] * inv_vs);
            k_cache[cache_base + d] = (int8_t)((qk0 > 127) ? 127 : ((qk0 < -127) ? -127 : qk0));
            k_cache[cache_base + d + half] = (int8_t)((qk1 > 127) ? 127 : ((qk1 < -127) ? -127 : qk1));
            v_cache[cache_base + d] = (int8_t)((qv0 > 127) ? 127 : ((qv0 < -127) ? -127 : qv0));
            v_cache[cache_base + d + half] = (int8_t)((qv1 > 127) ? 127 : ((qv1 < -127) ? -127 : qv1));
        }
    }
}

__global__ void t_kv_gqa_sdpa_f16(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = heads * seq_q;
    if (gid >= total || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][128];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t sq = gid % seq_q;
    uint64_t h = gid / seq_q;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = (h * seq_q + sq) * head_dim;
    uint64_t out_base = (sq * heads + h) * head_dim;
    uint64_t kv_base = kv_h * max_seq * head_dim;
    uint64_t valid_len = pos_offset + sq + 1u;

    if (head_dim <= 128u) {
        float q0 = (lane < head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * head_dim;
            float dot = 0.0f;
            if (lane < head_dim) dot += q0 * __half2float(k_cache[k_row + lane]);
            if (lane + 32u < head_dim) dot += q1 * __half2float(k_cache[k_row + lane + 32u]);
            if (lane + 64u < head_dim) dot += q2 * __half2float(k_cache[k_row + lane + 64u]);
            if (lane + 96u < head_dim) dot += q3 * __half2float(k_cache[k_row + lane + 96u]);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            denom = denom * corr + prob;
            if (lane < head_dim) o0 = o0 * corr + prob * __half2float(v_cache[k_row + lane]);
            if (lane + 32u < head_dim) o1 = o1 * corr + prob * __half2float(v_cache[k_row + lane + 32u]);
            if (lane + 64u < head_dim) o2 = o2 * corr + prob * __half2float(v_cache[k_row + lane + 64u]);
            if (lane + 96u < head_dim) o3 = o3 * corr + prob * __half2float(v_cache[k_row + lane + 96u]);
            row_max = new_max;
        }
        if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
        if (lane < head_dim) sm_o[warp][lane] = o0;
        if (lane + 32u < head_dim) sm_o[warp][lane + 32u] = o1;
        if (lane + 64u < head_dim) sm_o[warp][lane + 64u] = o2;
        if (lane + 96u < head_dim) sm_o[warp][lane + 96u] = o3;
        __syncthreads();
        if (tid < head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            out[out_base + tid] = (sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3) * inv;
        }
        return;
    }
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * __half2float(k_cache[k_row + d]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[out_base + d] = out[out_base + d] * corr + prob * __half2float(v_cache[k_row + d]);
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] *= inv;
}

// Preserve the 16-strip online softmax for each head. On Turing each
// query pair requests the same KV columns in both halves of a warp.
extern "C++" {
template <int Pack>
__device__ __forceinline__ void kv_decode128_group(
    const float* q, const __half* k, const __half* v, float* out,
    uint64_t heads, uint64_t kv_heads,
    const uint64_t* d_pos, uint64_t max_seq, float scale
) {
    constexpr int Strips = 16;
    __shared__ float partial[Pack][Strips][128];
    __shared__ float mx[Pack][Strips];
    __shared__ float den[Pack][Strips];
    __shared__ float factors[Pack][Strips];
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    unsigned head = blockIdx.x * Pack;
    uint64_t group = Pack == 2 ? blockIdx.x : head / (heads / kv_heads);
    uint64_t base = group * max_seq;
    uint64_t len = *d_pos + 1u;
    // Each query owns a full warp or a half warp. For pairs, form the
    // original XOR-16 sum locally before the remaining shuffle steps.
    constexpr unsigned Width = 32 / Pack;
    unsigned query = lane / Width;
    unsigned col = lane % Width;
    float4 x[Pack], acc[Pack] = {};
    float m = -INFINITY;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Pack; ++i) {
        unsigned index = (head + query) * 32u + col + i * Width;
        x[i] = reinterpret_cast<const float4*>(q)[index];
    }
    #pragma unroll 4
    for (uint64_t row = blockIdx.y * Strips + warp; row < len; row += gridDim.y * Strips) {
        uint64_t at = (base + row) * 32u + col;
        float dots[Pack];
        #pragma unroll
        for (int i = 0; i < Pack; ++i) {
            uint2 key = reinterpret_cast<const uint2*>(k)[at + i * Width];
            float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&key.x));
            float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&key.y));
            dots[i] = x[i].x * ka.x + x[i].y * ka.y + x[i].z * kb.x + x[i].w * kb.y;
        }
        float dot = dots[0];
        if (Pack == 2) dot += dots[Pack - 1];
        #pragma unroll
        for (int step = Width / 2; step; step >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, step);
        float score = dot * scale;
        float next = fmaxf(score, m);
        float corr = __expf(m - next);
        float p = __expf(score - next);
        sum = sum * corr + p;
        #pragma unroll
        for (int i = 0; i < Pack; ++i) {
            // Round the weighted value before the fused add, as in the single-head kernel.
            uint2 val = reinterpret_cast<const uint2*>(v)[at + i * Width];
            float2 va = __half22float2(*reinterpret_cast<const __half2*>(&val.x));
            float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&val.y));
            acc[i].x = __fmaf_rn(acc[i].x, corr, __fmul_rn(p, va.x));
            acc[i].y = __fmaf_rn(acc[i].y, corr, __fmul_rn(p, va.y));
            acc[i].z = __fmaf_rn(acc[i].z, corr, __fmul_rn(p, vb.x));
            acc[i].w = __fmaf_rn(acc[i].w, corr, __fmul_rn(p, vb.y));
        }
        m = next;
    }
    if (col == 0) {
        mx[query][warp] = m;
        den[query][warp] = sum;
    }
    #pragma unroll
    for (int i = 0; i < Pack; ++i) {
        unsigned offset = col + i * Width;
        partial[query][warp][offset] = acc[i].x;
        partial[query][warp][offset + 32] = acc[i].y;
        partial[query][warp][offset + 64] = acc[i].z;
        partial[query][warp][offset + 96] = acc[i].w;
    }
    __syncthreads();
    if (warp < Pack) {
        float top = lane < Strips ? mx[warp][lane] : -INFINITY;
        for (int i = 8; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, i));
        float gain = lane < Strips && top != -INFINITY ? __expf(mx[warp][lane] - top) : 0.f;
        float total = lane < Strips ? gain * den[warp][lane] : 0.f;
        for (int i = 8; i; i >>= 1) total += __shfl_xor_sync(0xffffffffu, total, i);
        if (lane < Strips) factors[warp][lane] = total > 0.f ? gain / total : 0.f;
        if (gridDim.y > 1 && lane == 0) {
            uint64_t start = ((uint64_t)(head + warp) * gridDim.y + blockIdx.y) * 132u;
            out[start + 128u] = top;
            out[start + 129u] = total;
        }
    }
    __syncthreads();
    if (threadIdx.x < 128u * Pack) {
        unsigned h = threadIdx.x / 128u;
        unsigned col = threadIdx.x % 128u;
        float z = 0.f;
        #pragma unroll
        for (int i = 0; i < Strips; ++i) z += partial[h][i][col] * factors[h][i];
        uint64_t start = ((uint64_t)(head + h) * gridDim.y + blockIdx.y) * 132u;
        uint64_t at = gridDim.y == 1 ? (uint64_t)(head + h) * 128u : start;
        out[at + lane * 4u + (warp % 4u)] = z;
    }
}
} // extern "C++"

__global__ void t_kv_decode128_f16(
    const float* q, const __half* k, const __half* v, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq, float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    // Keep the existing one-block-per-query launch ABI. Only the first
    // kv_heads blocks own pairs in the eight-split path.
    if (heads == 2u * kv_heads && gridDim.y == 8u) {
        if (blockIdx.x < kv_heads) {
            kv_decode128_group<2>(q, k, v, out, heads, kv_heads, d_pos, max_seq, scale);
        }
        return;
    }
#endif
    kv_decode128_group<1>(q, k, v, out, heads, kv_heads, d_pos, max_seq, scale);
}

/* Merge the eight per-head online softmax results on the session stream.
 * The per-split maximum and denominator recover the mass of the original
 * rows, including the final partial strip. */
__global__ void t_kv_merge128_f16(const float* parts, float* out) {
    constexpr unsigned Splits = 8;
    const float* base = parts + (uint64_t)blockIdx.x * Splits * 132u;
    unsigned lane = threadIdx.x;
    __shared__ float factors[Splits];
    if (lane < 32u) {
        float local = lane < Splits ? base[lane * 132u + 128u] : -INFINITY;
        float top = local;
        for (int i = 4; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, i));
        float mass = lane < Splits ? __expf(local - top) * base[lane * 132u + 129u] : 0.f;
        float total = mass;
        for (int i = 4; i; i >>= 1) total += __shfl_xor_sync(0xffffffffu, total, i);
        if (lane < Splits) factors[lane] = mass / total;
    }
    __syncthreads();
    float z = 0.f;
    #pragma unroll
    for (int i = 0; i < Splits; ++i) z += base[i * 132u + lane] * factors[i];
    out[blockIdx.x * 128u + lane] = z;
}

__global__ void t_kv_gqa_sdpa_devpos_f16(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq, float scale
) {
    uint64_t h = (uint64_t)blockIdx.x;
    if (h >= heads || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][128];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = h * head_dim;
    uint64_t kv_base = kv_h * max_seq * head_dim;
    uint64_t valid_len = d_pos[0] + 1u;

    if (head_dim <= 128u) {
        float q0 = (lane < head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * head_dim;
            float dot = 0.0f;
            if (lane < head_dim) dot += q0 * __half2float(k_cache[k_row + lane]);
            if (lane + 32u < head_dim) dot += q1 * __half2float(k_cache[k_row + lane + 32u]);
            if (lane + 64u < head_dim) dot += q2 * __half2float(k_cache[k_row + lane + 64u]);
            if (lane + 96u < head_dim) dot += q3 * __half2float(k_cache[k_row + lane + 96u]);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            denom = denom * corr + prob;
            if (lane < head_dim) o0 = o0 * corr + prob * __half2float(v_cache[k_row + lane]);
            if (lane + 32u < head_dim) o1 = o1 * corr + prob * __half2float(v_cache[k_row + lane + 32u]);
            if (lane + 64u < head_dim) o2 = o2 * corr + prob * __half2float(v_cache[k_row + lane + 64u]);
            if (lane + 96u < head_dim) o3 = o3 * corr + prob * __half2float(v_cache[k_row + lane + 96u]);
            row_max = new_max;
        }
        if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
        if (lane < head_dim) sm_o[warp][lane] = o0;
        if (lane + 32u < head_dim) sm_o[warp][lane + 32u] = o1;
        if (lane + 64u < head_dim) sm_o[warp][lane + 64u] = o2;
        if (lane + 96u < head_dim) sm_o[warp][lane + 96u] = o3;
        __syncthreads();
        if (tid < head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            out[q_base + tid] = (sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3) * inv;
        }
        return;
    }
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * __half2float(k_cache[k_row + d]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[q_base + d] = out[q_base + d] * corr + prob * __half2float(v_cache[k_row + d]);
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] *= inv;
}

__global__ void t_kv_gqa_sdpa_i8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = heads * seq_q;
    if (gid >= total || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][128];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t sq = gid % seq_q;
    uint64_t h = gid / seq_q;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = (h * seq_q + sq) * head_dim;
    uint64_t out_base = (sq * heads + h) * head_dim;
    uint64_t kv_base = kv_h * max_seq * head_dim;
    uint64_t sc_base = kv_h * max_seq;
    uint64_t valid_len = pos_offset + sq + 1u;

    if (head_dim <= 128u) {
        float q0 = (lane < head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * head_dim;
            float ks = k_scale[sc_base + sk];
            float vs = v_scale[sc_base + sk];
            float dot = 0.0f;
            if (lane < head_dim) dot += q0 * (float)k_cache[k_row + lane];
            if (lane + 32u < head_dim) dot += q1 * (float)k_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) dot += q2 * (float)k_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) dot += q3 * (float)k_cache[k_row + lane + 96u];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * ks * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            float pvs = prob * vs;
            denom = denom * corr + prob;
            if (lane < head_dim) o0 = o0 * corr + pvs * (float)v_cache[k_row + lane];
            if (lane + 32u < head_dim) o1 = o1 * corr + pvs * (float)v_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) o2 = o2 * corr + pvs * (float)v_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) o3 = o3 * corr + pvs * (float)v_cache[k_row + lane + 96u];
            row_max = new_max;
        }
        if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
        if (lane < head_dim) sm_o[warp][lane] = o0;
        if (lane + 32u < head_dim) sm_o[warp][lane + 32u] = o1;
        if (lane + 64u < head_dim) sm_o[warp][lane + 64u] = o2;
        if (lane + 96u < head_dim) sm_o[warp][lane + 96u] = o3;
        __syncthreads();
        if (tid < head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            out[out_base + tid] = (sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3) * inv;
        }
        return;
    }
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float ks = k_scale[sc_base + sk];
        float vs = v_scale[sc_base + sk];
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * (float)k_cache[k_row + d];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * ks * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        float pvs = prob * vs;
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[out_base + d] = out[out_base + d] * corr + pvs * (float)v_cache[k_row + d];
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[out_base + d] *= inv;
}

__global__ void t_kv_gqa_sdpa_devpos_i8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    const uint64_t* d_pos, uint64_t max_seq, float scale
) {
    uint64_t h = (uint64_t)blockIdx.x;
    if (h >= heads || kv_heads == 0u || head_dim == 0u) return;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][128];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = h * head_dim;
    uint64_t kv_base = kv_h * max_seq * head_dim;
    uint64_t sc_base = kv_h * max_seq;
    uint64_t valid_len = d_pos[0] + 1u;

    if (head_dim <= 128u) {
        float q0 = (lane < head_dim) ? q[q_base + lane] : 0.0f;
        float q1 = (lane + 32u < head_dim) ? q[q_base + lane + 32u] : 0.0f;
        float q2 = (lane + 64u < head_dim) ? q[q_base + lane + 64u] : 0.0f;
        float q3 = (lane + 96u < head_dim) ? q[q_base + lane + 96u] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float row_max = -3.4028235e38f;
        float denom = 0.0f;
        for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
            uint64_t k_row = kv_base + sk * head_dim;
            float ks = k_scale[sc_base + sk];
            float vs = v_scale[sc_base + sk];
            float dot = 0.0f;
            if (lane < head_dim) dot += q0 * (float)k_cache[k_row + lane];
            if (lane + 32u < head_dim) dot += q1 * (float)k_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) dot += q2 * (float)k_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) dot += q3 * (float)k_cache[k_row + lane + 96u];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * ks * scale;
            float new_max = (score > row_max) ? score : row_max;
            float corr = expf(row_max - new_max);
            float prob = expf(score - new_max);
            float pvs = prob * vs;
            denom = denom * corr + prob;
            if (lane < head_dim) o0 = o0 * corr + pvs * (float)v_cache[k_row + lane];
            if (lane + 32u < head_dim) o1 = o1 * corr + pvs * (float)v_cache[k_row + lane + 32u];
            if (lane + 64u < head_dim) o2 = o2 * corr + pvs * (float)v_cache[k_row + lane + 64u];
            if (lane + 96u < head_dim) o3 = o3 * corr + pvs * (float)v_cache[k_row + lane + 96u];
            row_max = new_max;
        }
        if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
        if (lane < head_dim) sm_o[warp][lane] = o0;
        if (lane + 32u < head_dim) sm_o[warp][lane + 32u] = o1;
        if (lane + 64u < head_dim) sm_o[warp][lane + 64u] = o2;
        if (lane + 96u < head_dim) sm_o[warp][lane + 96u] = o3;
        __syncthreads();
        if (tid < head_dim) {
            float g_max = sm_max[0];
            if (sm_den[1] > 0.0f && sm_max[1] > g_max) g_max = sm_max[1];
            if (sm_den[2] > 0.0f && sm_max[2] > g_max) g_max = sm_max[2];
            if (sm_den[3] > 0.0f && sm_max[3] > g_max) g_max = sm_max[3];
            float c0 = (sm_den[0] > 0.0f) ? expf(sm_max[0] - g_max) : 0.0f;
            float c1 = (sm_den[1] > 0.0f) ? expf(sm_max[1] - g_max) : 0.0f;
            float c2 = (sm_den[2] > 0.0f) ? expf(sm_max[2] - g_max) : 0.0f;
            float c3 = (sm_den[3] > 0.0f) ? expf(sm_max[3] - g_max) : 0.0f;
            float g_den = sm_den[0] * c0 + sm_den[1] * c1 + sm_den[2] * c2 + sm_den[3] * c3;
            float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
            out[q_base + tid] = (sm_o[0][tid] * c0 + sm_o[1][tid] * c1 + sm_o[2][tid] * c2 + sm_o[3][tid] * c3) * inv;
        }
        return;
    }
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] = 0.0f;
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = 0; sk < valid_len; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float ks = k_scale[sc_base + sk];
        float vs = v_scale[sc_base + sk];
        float dot = 0.0f;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) dot += q[q_base + d] * (float)k_cache[k_row + d];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0u) sm_max[warp] = dot;
        __syncthreads();
        float score = (sm_max[0] + sm_max[1] + sm_max[2] + sm_max[3]) * ks * scale;
        __syncthreads();
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float prob = expf(score - new_max);
        float pvs = prob * vs;
        denom = denom * corr + prob;
        for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
            out[q_base + d] = out[q_base + d] * corr + pvs * (float)v_cache[k_row + d];
        }
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += blockDim.x) out[q_base + d] *= inv;
}

#include "device_ops.inc.cu"
#include "affine_scan.inc.cu"
#include "linear_attn.inc.cu"

} // extern "C"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
__device__ __forceinline__ void kv_tile_ld(unsigned* f, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void kv_tile_mma(float4& sum, unsigned a, unsigned b, unsigned c) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w) : "r"(a), "r"(b), "r"(c));
}

// Each block multiplies a 128 by K input tile by 128 packed weight rows.
// Gate/up places 64 columns from each projection in a warp pair. QKV
// keeps one full head per warp so RMSNorm needs no shared reduction.
template <bool Gate, typename Accumulators>
__device__ __forceinline__ void kv_project_tile(
    const uint4* x, const uint4* w, unsigned k, unsigned hidden, Accumulators& sums
) {
    constexpr unsigned M = 128;
    constexpr unsigned STAGE = (M + 128) * 4;
    __shared__ __align__(128) uint4 tile[STAGE * 2];
    constexpr unsigned R = Gate ? 4 : 2;
    constexpr unsigned N = Gate ? 8 : 16;
    unsigned t = threadIdx.x;
    unsigned row = t / 4;
    unsigned col = t % 4;
    unsigned stride = k / 8;
    // Consecutive blocks read one panel of both weight matrices.
    unsigned block = blockIdx.y * gridDim.x + blockIdx.x;
    unsigned m0 = block % gridDim.y * M;
    unsigned n0 = block / gridDim.y * (Gate ? 64 : 128);
    // XOR the vector column to spread shared loads across banks.
    unsigned slot = row * 4 + (col ^ ((row / 2) % 4));
    const uint4* a = x + (m0 + row) * stride + col;
    const uint4* b = w + (n0 + row) * stride + col;
    uint4 va[M / 32], vb[4];
    #pragma unroll
    for (int i = 0; i < M / 32; ++i) va[i] = a[i * 32 * stride];
    #pragma unroll
    for (int i = 0; i < 4; ++i) vb[i] = b[(Gate ? i % 2 * 32 + i / 2 * hidden : i * 32) * stride];
    unsigned lane = t % 32;
    unsigned warp_m = Gate ? (t / 64) * 64 : (t / 32) * 32;
    unsigned warp_n = Gate ? (t / 32 % 2) * 32 : 0;
    unsigned shift = lane * 4 + ((lane / 2) % 4);
    unsigned abase = (unsigned)__cvta_generic_to_shared(tile + warp_m * 4 + shift);
    unsigned bbase = (unsigned)__cvta_generic_to_shared(tile + (M + warp_n) * 4 + shift);
    // Each stage holds 32 input columns. Load the next into registers
    // while multiplying the current stage, then swap shared buffers.
    #pragma unroll 1
    for (unsigned step = 0; step < stride; step += 4) {
        unsigned stage = ((step / 4) % 2) * STAGE;
        #pragma unroll
        for (int i = 0; i < M / 32; ++i) tile[stage + slot + i * 128] = va[i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) tile[stage + slot + M * 4 + i * 128] = vb[i];
        __syncthreads();
        if (step + 4 < stride) {
            #pragma unroll
            for (int i = 0; i < M / 32; ++i) va[i] = a[i * 32 * stride + step + 4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) vb[i] = b[(Gate ? i % 2 * 32 + i / 2 * hidden : i * 32) * stride + step + 4];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned aa[R * 2], bb[N];
            #pragma unroll
            for (int i = 0; i < R / 2; ++i)
                kv_tile_ld(aa + i * 4, (abase + stage * 16 + i * 2048) ^ (j * 16));
            #pragma unroll
            for (int i = 0; i < N / 4; ++i)
                kv_tile_ld(bb + i * 4, (bbase + stage * 16 + i * (Gate ? 4096 : 2048)) ^ (j * 16));
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                #pragma unroll
                for (int n = 0; n < N; ++n) {
                    int id = (i % 2) ? N - 1 - n : n;
                    kv_tile_mma(sums[i][id], aa[2 * i], aa[2 * i + 1], bb[id]);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) t_kv_gate_mma_f16(
    const uint4* __restrict__ x, const uint4* __restrict__ w, __half2* __restrict__ y,
    unsigned k, unsigned hidden
) {
    float4 sums[4][8] = {};
    kv_project_tile<true>(x, w, k, hidden, sums);
    unsigned block = blockIdx.y * gridDim.x + blockIdx.x;
    unsigned m0 = block % gridDim.y * 128;
    unsigned n0 = block / gridDim.y * 64;
    unsigned lane = threadIdx.x % 32;
    unsigned warp_m = (threadIdx.x / 64) * 64;
    unsigned warp_n = (threadIdx.x / 32 % 2) * 32;
    unsigned col = lane % 4;
    // Each lane owns two adjacent columns in two rows eight rows apart.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 g = sums[i][j], up = sums[i][4 + j];
            uint2 result = kv_swiglu_half4(g, up);
            unsigned m = m0 + warp_m + i * 16 + lane / 4;
            unsigned n = n0 + warp_n + j * 8 + col * 2;
            unsigned* dst = reinterpret_cast<unsigned*>(y) + (m * hidden + n) / 2;
            dst[0] = result.x;
            dst[4 * hidden] = result.y;
        }
    }
}

// First combine columns separated by 64 and 32 as in kv_norm_rope_f16_body.
// Then reduce the remaining groups in descending stride order.
__device__ __forceinline__ float kv_square_sum(float a, float b, float c, float d) {
    return (__fmul_rn(a, a) + __fmul_rn(c, c)) + (__fmul_rn(b, b) + __fmul_rn(d, d));
}

__device__ __forceinline__ float kv_head_scale(const float2* v, float eps) {
    float2 mag[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        mag[j].x = kv_square_sum(v[j].x, v[j + 4].x, v[j + 8].x, v[j + 12].x);
        mag[j].y = kv_square_sum(v[j].y, v[j + 4].y, v[j + 8].y, v[j + 12].y);
    }
    float a = (mag[0].x + mag[2].x) + (mag[1].x + mag[3].x);
    float b = (mag[0].y + mag[2].y) + (mag[1].y + mag[3].y);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    return rsqrtf((a + b) / 128.f + eps);
}

extern "C" __global__ void __launch_bounds__(128, 2) t_kv_qkv_mma_f16(
    const uint4* __restrict__ x, const uint4* __restrict__ w, __half* __restrict__ q,
    __half* __restrict__ kc, __half* __restrict__ vc, unsigned k, unsigned seq,
    unsigned heads, unsigned kv_heads, unsigned offset, unsigned capacity,
    const float* freq, const float* qw, const float* kw, float eps
) {
    float4 sums[2][16] = {};
    kv_project_tile<false>(x, w, k, 0, sums);
    unsigned block = blockIdx.y * gridDim.x + blockIdx.x;
    unsigned head = block / gridDim.y;
    unsigned first = (block % gridDim.y) * 128 + (threadIdx.x / 32) * 32;
    unsigned lane = threadIdx.x % 32;
    unsigned col = lane % 4;
    bool key = head >= heads;
    bool value = head >= heads + kv_heads;
    unsigned h = key ? head - heads : head;
    if (value) h -= kv_heads;
    const float2* weight = reinterpret_cast<const float2*>(key ? kw : qw);
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        unsigned token = first + row * 8 + lane / 4;
        unsigned dst = (key ? h * capacity + offset + token : h * seq + token) * 64 + col;
        float2 v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float4 part = sums[row / 2][j];
            v[j] = row % 2 == 0 ? make_float2(part.x, part.y) : make_float2(part.z, part.w);
        }
        if (value) {
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                reinterpret_cast<__half2*>(vc)[dst + j * 4] = __floats2half2_rn(v[j].x, v[j].y);
            continue;
        }
        float inv = kv_head_scale(v, eps);
        const float2* angle = reinterpret_cast<const float2*>(freq + token * 128);
        __half2* out = reinterpret_cast<__half2*>(key ? kc : q) + dst;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned z = 4 * j + col;
            float2 cs = angle[z], sn = angle[z + 32];
            float a = v[j].x * inv * weight[z].x;
            float b = v[j].y * inv * weight[z].y;
            float c = v[j + 8].x * inv * weight[z + 32].x;
            float d = v[j + 8].y * inv * weight[z + 32].y;
            // Round the sine term first in both halves, matching packed RoPE.
            out[4 * j] = __floats2half2_rn(__fmaf_rn(a, cs.x, -__fmul_rn(c, sn.x)),
                                           __fmaf_rn(b, cs.y, -__fmul_rn(d, sn.y)));
            out[4 * j + 32] = __floats2half2_rn(__fmaf_rn(c, cs.x, __fmul_rn(a, sn.x)),
                                                __fmaf_rn(d, cs.y, __fmul_rn(b, sn.y)));
        }
    }
}
#endif

/* Keep small projection matrices in this module. C is row-major A B^T.
 * The host checks the K and N tile alignment, M can end mid-tile. */
extern "C" __global__ void t_prefill_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c, unsigned m, unsigned n, unsigned k, int residual
) {
    __shared__ float sa[16][34], sb[16][34];
    unsigned t = threadIdx.x;
    unsigned row = blockIdx.y * 32;
    unsigned col = blockIdx.x * 32;
    unsigned r = t >> 2;
    unsigned p = (t & 3) * 4;
    unsigned y = t >> 4;
    unsigned x = t & 15;
    float acc[4][2] = {};
    for (unsigned base = 0; base < k; base += 16) {
        float4 u = make_float4(0, 0, 0, 0);
        if (row + r < m) u = *reinterpret_cast<const float4*>(a + (row + r) * k + base + p);
        float4 v = *reinterpret_cast<const float4*>(b + (col + r) * k + base + p);
        sa[p][r] = u.x;
        sa[p + 1][r] = u.y;
        sa[p + 2][r] = u.z;
        sa[p + 3][r] = u.w;
        sb[p][r] = v.x;
        sb[p + 1][r] = v.y;
        sb[p + 2][r] = v.z;
        sb[p + 3][r] = v.w;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float l = sb[i][x];
            float h = sb[i][x + 16];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float f = sa[i][y + j * 8];
                acc[j][0] = fmaf(f, l, acc[j][0]);
                acc[j][1] = fmaf(f, h, acc[j][1]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned i = row + y + j * 8;
        if (i < m) {
            float* out = c + i * n + col + x;
            out[0] = residual ? out[0] + acc[j][0] : acc[j][0];
            out[16] = residual ? out[16] + acc[j][1] : acc[j][1];
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ unsigned kv_fa2_pack_f16(float x, float y) {
#if __CUDA_ARCH__ >= 800
    unsigned bits;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
#else
    return __half_as_ushort(__float2half_rn(x)) | (unsigned(__half_as_ushort(__float2half_rn(y))) << 16);
#endif
}

__device__ __forceinline__ void kv_fa2_mma_f16(float4 &o, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    // Turing consumes the same fragment in two groups of eight columns.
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void t_unpack_i8x4_to_f16x2(uint32_t w4, uint32_t& h01, uint32_t& h23) {
    uint32_t u = w4 ^ 0x80808080u;
    uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140u);
    uint32_t hi = __byte_perm(u, 0x64646464u, 0x4342u);
    const uint32_t bias_bits = 0x64806480u; /* 1152.0h */
    __half2 sub = *reinterpret_cast<const __half2*>(&bias_bits);
    __half2 r01 = __hsub2(*reinterpret_cast<const __half2*>(&lo), sub);
    __half2 r23 = __hsub2(*reinterpret_cast<const __half2*>(&hi), sub);
    h01 = *reinterpret_cast<const uint32_t*>(&r01);
    h23 = *reinterpret_cast<const uint32_t*>(&r23);
}

/* Fused W8A16 Tensor Core GEMM for small batches (seq_q = 2..32) on per-channel INT8 weights.
 * Reads INT8 weights once (1 B/param instead of 5 B/param dequant+re-read). Requires k % 32 == 0.
 * Grid: ((n + 63)/64, (seq_q + 15)/16, 1), Block: (128, 1, 1).
 */
extern "C" __global__ void __launch_bounds__(128, 4)
t_gemm_q8_w8a16_f32(
    const __half* __restrict__ a16,
    const int8_t* __restrict__ qdata,
    const float* __restrict__ scales,
    float* __restrict__ y,
    uint32_t seq_q,
    uint32_t n,
    uint32_t k,
    int32_t add_to_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = lane >> 2;
    uint32_t h = lane & 3u;
    uint32_t row0 = (uint32_t)blockIdx.y * 16u;
    uint32_t col0 = (uint32_t)blockIdx.x * 64u;
    if (row0 >= seq_q || col0 >= n) return;

    __shared__ __align__(16) uint16_t sm_a[16][40];
    __shared__ __align__(16) int8_t sm_b[64][32];

    float4 c0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint32_t a_r = tid >> 3;
    uint32_t a_c = (tid & 7u) << 2;
    uint32_t ga_r = row0 + a_r;
    uint32_t b_r = tid >> 1;
    uint32_t b_c = (tid & 1u) << 4;
    uint32_t gb_r = col0 + b_r;
    uint32_t br0 = wid * 16u + r;
    uint32_t br1 = br0 + 8u;

    for (uint32_t kb = 0u; kb < k; kb += 32u) {
        if (ga_r < seq_q) {
            *reinterpret_cast<uint2*>(&sm_a[a_r][a_c]) =
                *reinterpret_cast<const uint2*>(a16 + (uint64_t)ga_r * k + kb + a_c);
        } else {
            *reinterpret_cast<uint2*>(&sm_a[a_r][a_c]) = make_uint2(0u, 0u);
        }
        if (gb_r < n) {
            *reinterpret_cast<uint4*>(&sm_b[b_r][b_c]) =
                *reinterpret_cast<const uint4*>(qdata + (uint64_t)gb_r * k + kb + b_c);
        } else {
            *reinterpret_cast<uint4*>(&sm_b[b_r][b_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ksub = 0u; ksub < 32u; ksub += 16u) {
            uint32_t k_lo = ksub + (h << 1);
            uint32_t k_hi = k_lo + 8u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[r][k_lo]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[r + 8u][k_lo]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[r][k_hi]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[r + 8u][k_hi]);

            uint16_t v0 = *reinterpret_cast<const uint16_t*>(&sm_b[br0][k_lo]);
            uint16_t v1 = *reinterpret_cast<const uint16_t*>(&sm_b[br0][k_hi]);
            uint32_t b0, b1;
            t_unpack_i8x4_to_f16x2((uint32_t)v0 | ((uint32_t)v1 << 16), b0, b1);
            kv_fa2_mma_f16(c0, a0, a1, a2, a3, b0, b1);

            uint16_t u0 = *reinterpret_cast<const uint16_t*>(&sm_b[br1][k_lo]);
            uint16_t u1 = *reinterpret_cast<const uint16_t*>(&sm_b[br1][k_hi]);
            uint32_t b2, b3;
            t_unpack_i8x4_to_f16x2((uint32_t)u0 | ((uint32_t)u1 << 16), b2, b3);
            kv_fa2_mma_f16(c1, a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    uint32_t wc = col0 + wid * 16u;
    uint32_t c_idx0 = wc + (h << 1);
    uint32_t c_idx1 = c_idx0 + 1u;
    uint32_t c_idx2 = wc + 8u + (h << 1);
    uint32_t c_idx3 = c_idx2 + 1u;
    float s0 = (c_idx0 < n) ? scales[c_idx0] : 0.0f;
    float s1 = (c_idx1 < n) ? scales[c_idx1] : 0.0f;
    float s2 = (c_idx2 < n) ? scales[c_idx2] : 0.0f;
    float s3 = (c_idx3 < n) ? scales[c_idx3] : 0.0f;

    uint32_t y0 = row0 + r;
    if (y0 < seq_q) {
        uint64_t rb = (uint64_t)y0 * n;
        if (c_idx0 < n) y[rb + c_idx0] = add_to_out ? (y[rb + c_idx0] + c0.x * s0) : (c0.x * s0);
        if (c_idx1 < n) y[rb + c_idx1] = add_to_out ? (y[rb + c_idx1] + c0.y * s1) : (c0.y * s1);
        if (c_idx2 < n) y[rb + c_idx2] = add_to_out ? (y[rb + c_idx2] + c1.x * s2) : (c1.x * s2);
        if (c_idx3 < n) y[rb + c_idx3] = add_to_out ? (y[rb + c_idx3] + c1.y * s3) : (c1.y * s3);
    }
    uint32_t y1 = row0 + r + 8u;
    if (y1 < seq_q) {
        uint64_t rb = (uint64_t)y1 * n;
        if (c_idx0 < n) y[rb + c_idx0] = add_to_out ? (y[rb + c_idx0] + c0.z * s0) : (c0.z * s0);
        if (c_idx1 < n) y[rb + c_idx1] = add_to_out ? (y[rb + c_idx1] + c0.w * s1) : (c0.w * s1);
        if (c_idx2 < n) y[rb + c_idx2] = add_to_out ? (y[rb + c_idx2] + c1.z * s2) : (c1.z * s2);
        if (c_idx3 < n) y[rb + c_idx3] = add_to_out ? (y[rb + c_idx3] + c1.w * s3) : (c1.w * s3);
    }
}
#endif

#if __CUDA_ARCH__ >= 800
/* Each warp handles a 16x16 tile. Inputs are adjacent pairs of half values.
 * Accumulate the entire K dimension in FP32 before adding the residual. */
extern "C" __global__ void t_prefill_f16(
    const unsigned* __restrict__ a, const unsigned* __restrict__ b,
    float* __restrict__ c, unsigned m, unsigned n, unsigned k, int residual
) {
    unsigned lane = threadIdx.x & 31;
    unsigned r = lane >> 2;
    unsigned h = lane & 3;
    unsigned row = blockIdx.y * 16;
    unsigned col = blockIdx.x * 32 + (threadIdx.x >> 5) * 16;
    unsigned stride = k >> 1;
    unsigned ia = (row + r) * stride + h;
    unsigned ib = (col + r) * stride + h;
    unsigned next = stride * 8;
    bool top = row + r < m;
    bool bottom = row + r + 8 < m;
    float4 left = make_float4(0, 0, 0, 0);
    float4 right = make_float4(0, 0, 0, 0);
    #pragma unroll 4
    for (unsigned p = 0; p < stride; p += 8) {
        unsigned x0 = top ? a[ia + p] : 0;
        unsigned x1 = bottom ? a[ia + p + next] : 0;
        unsigned x2 = top ? a[ia + p + 4] : 0;
        unsigned x3 = bottom ? a[ia + p + 4 + next] : 0;
        kv_fa2_mma_f16(left, x0, x1, x2, x3, b[ib + p], b[ib + p + 4]);
        kv_fa2_mma_f16(right, x0, x1, x2, x3, b[ib + p + next], b[ib + p + next + 4]);
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        unsigned y = row + r + i * 8;
        if (y < m) {
            float* out = c + y * n + col + h * 2;
            float2 l = i ? make_float2(left.z, left.w) : make_float2(left.x, left.y);
            float2 u = i ? make_float2(right.z, right.w) : make_float2(right.x, right.y);
            if (residual) {
                l.x += out[0];
                l.y += out[1];
                u.x += out[8];
                u.y += out[9];
            }
            *reinterpret_cast<float2*>(out) = l;
            *reinterpret_cast<float2*>(out + 8) = u;
        }
    }
}

#endif

#if __CUDA_ARCH__ >= 800
// A warp moves 32 aligned vectors. For a partial tile use a valid source
// address and request a zero-fill, leaving unused KV positions unread.
template <int D, int BC>
__device__ __forceinline__ void kv_fa2_stage(
    uint16_t* dst, const __half* src, uint32_t base, uint32_t end
) {
    constexpr int VECS = D / 8;
    #pragma unroll
    for (int i = 0; i < BC * VECS; i += 128) {
        unsigned vec = i + threadIdx.x;
        unsigned row = vec / VECS;
        unsigned col = (vec % VECS) * 8;
        unsigned dest = (unsigned)__cvta_generic_to_shared(dst + row * (D + 8) + col);
        bool live = base + row < end;
        const __half* source = src + (uint64_t)(live ? base + row : base) * D + col;
        int bytes = live ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(dest), "l"(source), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

template <int D, int BC, bool FullTiles = false, typename Cache, typename Out, typename Query>
__device__ __forceinline__ void kv_fa2_body(
    const Query* __restrict__ q,
    const Cache* __restrict__ k_cache,
    const Cache* __restrict__ v_cache,
    Out* __restrict__ out,
    uint16_t* __restrict__ k_smem,
    uint16_t* __restrict__ v_smem,
    uint32_t heads, uint32_t kv_heads, uint32_t seq_q,
    uint32_t pos_offset, uint32_t max_seq, float scale
) {
    constexpr int NUM_WARPS = 4;
    constexpr int BR = 64;
    constexpr int SMS = D + 8;
    uint32_t q_tiles = (seq_q + BR - 1u) / BR;
    uint32_t gid = blockIdx.x;
    uint32_t q_tile = gid % q_tiles;
    // Run the longest causal blocks first. Keep neighboring heads on
    // the same rows of the cache to increase reuse across GQA groups.
    uint32_t h = gid / q_tiles;
    if constexpr (sizeof(Cache) == 2) {
        q_tile = q_tiles - 1u - gid / heads;
        h = gid % heads;
    }
    if (h >= heads) return;
    uint32_t group = heads / kv_heads;
    uint32_t kv_h = h / group;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = lane >> 2;
    uint32_t a = (lane & 3u) << 1;

    uint32_t sq_base = q_tile * BR + wid * 16u;
    uint32_t sq0 = sq_base + r;
    uint32_t sq1 = sq_base + r + 8u;
    bool vq0 = FullTiles || (sq0 < seq_q);
    bool vq1 = FullTiles || (sq1 < seq_q);

    const Query* q_head = q + (uint64_t)h * seq_q * D;
    const Cache* k_head = k_cache + (uint64_t)kv_h * max_seq * D;
    const Cache* v_head = v_cache + (uint64_t)kv_h * max_seq * D;

    constexpr int Q_CACHE = (D <= 128) ? (D / 8) : 1;
    unsigned q_reg[Q_CACHE][2];
    if constexpr (D <= 128) {
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            if constexpr (sizeof(Query) == 2) {
                const unsigned* pairs = reinterpret_cast<const unsigned*>(q_head);
                q_reg[i][0] = vq0 ? pairs[((uint64_t)sq0 * D + i * 8 + a) / 2u] : 0u;
                q_reg[i][1] = vq1 ? pairs[((uint64_t)sq1 * D + i * 8 + a) / 2u] : 0u;
            } else {
                q_reg[i][0] = vq0 ? kv_fa2_pack_f16(q_head[(uint64_t)sq0 * D + i * 8 + a], q_head[(uint64_t)sq0 * D + i * 8 + a + 1]) : 0u;
                q_reg[i][1] = vq1 ? kv_fa2_pack_f16(q_head[(uint64_t)sq1 * D + i * 8 + a], q_head[(uint64_t)sq1 * D + i * 8 + a + 1]) : 0u;
            }
        }
    } else {
        (void)q_reg;
    }

    float4 o_acc[D / 8];
    #pragma unroll
    for (int j = 0; j < D / 8; ++j) o_acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    float m0 = -INFINITY, m1 = -INFINITY;
    float s0 = 0.f, s1 = 0.f;

    uint32_t block_q_end = min(seq_q, (q_tile + 1u) * BR);
    uint32_t max_sk = FullTiles ? pos_offset + (q_tile + 1u) * BR : min(max_seq, pos_offset + block_q_end);
#if __CUDA_ARCH__ >= 800
    constexpr bool pipeline = sizeof(Cache) == 2;
    if constexpr (pipeline) {
        if (max_sk) kv_fa2_stage<D, BC>(k_smem, k_head, 0, max_sk);
    }
#else
    constexpr bool pipeline = false;
#endif
    for (uint32_t k0 = 0u; k0 < max_sk; k0 += BC) {
#if __CUDA_ARCH__ >= 800
        if constexpr (pipeline) {
            // Finish K for this tile and the preceding V reads. Stage V
            // while the warps multiply Q and K in the other shared buffer.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            kv_fa2_stage<D, BC>(v_smem, v_head, k0, max_sk);
        }
#endif
        constexpr int VEC_PER_ROW = D / 8;
        constexpr int TOTAL_VECS = BC * VEC_PER_ROW;
        for (uint32_t vidx = tid; !pipeline && vidx < (uint32_t)TOTAL_VECS; vidx += NUM_WARPS * 32u) {
            uint32_t row = vidx / VEC_PER_ROW;
            uint32_t col8 = (vidx - row * VEC_PER_ROW) * 8u;
            uint32_t sk = k0 + row;
            uint16_t* kd = k_smem + row * SMS + col8;
            uint16_t* vd = v_smem + row * SMS + col8;
            if (!FullTiles && sk >= max_sk) {
                *reinterpret_cast<uint4*>(kd) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(vd) = make_uint4(0u, 0u, 0u, 0u);
            } else if constexpr (sizeof(Cache) == 2) {
                uint64_t src = (uint64_t)sk * D + col8;
                *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(k_head + src);
                *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(v_head + src);
            } else {
                const float4* kf = reinterpret_cast<const float4*>(k_head + (uint64_t)sk * D + col8);
                const float4* vf = reinterpret_cast<const float4*>(v_head + (uint64_t)sk * D + col8);
                float4 k0v = kf[0], k1v = kf[1];
                float4 v0v = vf[0], v1v = vf[1];
                *reinterpret_cast<uint4*>(kd) = make_uint4(
                    kv_fa2_pack_f16(k0v.x, k0v.y), kv_fa2_pack_f16(k0v.z, k0v.w),
                    kv_fa2_pack_f16(k1v.x, k1v.y), kv_fa2_pack_f16(k1v.z, k1v.w));
                *reinterpret_cast<uint4*>(vd) = make_uint4(
                    kv_fa2_pack_f16(v0v.x, v0v.y), kv_fa2_pack_f16(v0v.z, v0v.w),
                    kv_fa2_pack_f16(v1v.x, v1v.y), kv_fa2_pack_f16(v1v.z, v1v.w));
            }
        }
        if constexpr (!pipeline) __syncthreads();

        float4 logits[BC / 8];
        float mt0 = -INFINITY, mt1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int t = 0; t < D / 8; t += 2) {
                unsigned a0, a1, a2, a3;
                if constexpr (D <= 128) {
                    a0 = q_reg[t][0]; a1 = q_reg[t][1]; a2 = q_reg[t + 1][0]; a3 = q_reg[t + 1][1];
                } else {
                    a0 = vq0 ? kv_fa2_pack_f16(q_head[(uint64_t)sq0 * D + t * 8 + a], q_head[(uint64_t)sq0 * D + t * 8 + a + 1]) : 0u;
                    a1 = vq1 ? kv_fa2_pack_f16(q_head[(uint64_t)sq1 * D + t * 8 + a], q_head[(uint64_t)sq1 * D + t * 8 + a + 1]) : 0u;
                    a2 = vq0 ? kv_fa2_pack_f16(q_head[(uint64_t)sq0 * D + (t + 1) * 8 + a], q_head[(uint64_t)sq0 * D + (t + 1) * 8 + a + 1]) : 0u;
                    a3 = vq1 ? kv_fa2_pack_f16(q_head[(uint64_t)sq1 * D + (t + 1) * 8 + a], q_head[(uint64_t)sq1 * D + (t + 1) * 8 + a + 1]) : 0u;
                }
                if constexpr (sizeof(Cache) == 2) {
                    // Repeat the two 8 by 8 row addresses in both half warps.
                    // SM75 requires all lanes to supply a valid address.
                    const uint16_t* kb = k_smem + (j * 8 + (lane & 7u)) * SMS + t * 8 + (lane & 8u);
                    unsigned addr = (unsigned)__cvta_generic_to_shared(kb);
                    unsigned b0, b1;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                    kv_fa2_mma_f16(z, a0, a1, a2, a3, b0, b1);
                } else {
                    const uint16_t* kb = k_smem + (j * 8 + r) * SMS + t * 8 + a;
                    kv_fa2_mma_f16(z, a0, a1, a2, a3,
                        *reinterpret_cast<const unsigned*>(kb),
                        *reinterpret_cast<const unsigned*>(kb + 8));
                }
            }
            uint32_t sk_x = k0 + j * 8u + a;
            uint32_t sk_y = sk_x + 1u;
            // For a live query the causal limit is already below max_sk.
            // Padded query rows have no stores, but still join all warp ops.
            bool m_x = sk_x > pos_offset + sq0;
            bool m_y = sk_y > pos_offset + sq0;
            bool m_z = sk_x > pos_offset + sq1;
            bool m_w = sk_y > pos_offset + sq1;
            if constexpr (sizeof(Cache) != 2) {
                m_x |= !vq0 || sk_x >= max_sk;
                m_y |= !vq0 || sk_y >= max_sk;
                m_z |= !vq1 || sk_x >= max_sk;
                m_w |= !vq1 || sk_y >= max_sk;
            }
            z.x = m_x ? -INFINITY : z.x * scale;
            z.y = m_y ? -INFINITY : z.y * scale;
            z.z = m_z ? -INFINITY : z.z * scale;
            z.w = m_w ? -INFINITY : z.w * scale;
            mt0 = fmaxf(mt0, fmaxf(z.x, z.y));
            mt1 = fmaxf(mt1, fmaxf(z.z, z.w));
            logits[j] = z;
        }
#if __CUDA_ARCH__ >= 800
        if constexpr (pipeline) {
            // Finish V and all shared K reads before staging the next K.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k0 + BC < max_sk) kv_fa2_stage<D, BC>(k_smem, k_head, k0 + BC, max_sk);
        }
#endif
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
        }
        float new_m0 = fmaxf(m0, mt0);
        float new_m1 = fmaxf(m1, mt1);
        float alpha0, alpha1;
        if constexpr (sizeof(Cache) == 2) {
            // Key zero is always visible in the first tile. A masked
            // logit is -infinity and exponentiates directly to zero.
            alpha0 = __expf(m0 - new_m0);
            alpha1 = __expf(m1 - new_m1);
        } else {
            alpha0 = (m0 == -INFINITY) ? 0.f : ((new_m0 == -INFINITY) ? 1.f : __expf(m0 - new_m0));
            alpha1 = (m1 == -INFINITY) ? 0.f : ((new_m1 == -INFINITY) ? 1.f : __expf(m1 - new_m1));
        }
        s0 *= alpha0;
        s1 *= alpha1;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            o_acc[j].x *= alpha0; o_acc[j].y *= alpha0;
            o_acc[j].z *= alpha1; o_acc[j].w *= alpha1;
        }
        float st0 = 0.f, st1 = 0.f;
        unsigned p_frag[BC / 8][2];
        #pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            float4 z = logits[j];
            float px, py, pz, pw;
            if constexpr (sizeof(Cache) == 2) {
                px = __expf(z.x - new_m0);
                py = __expf(z.y - new_m0);
                pz = __expf(z.z - new_m1);
                pw = __expf(z.w - new_m1);
            } else {
                px = (z.x == -INFINITY || new_m0 == -INFINITY) ? 0.f : __expf(z.x - new_m0);
                py = (z.y == -INFINITY || new_m0 == -INFINITY) ? 0.f : __expf(z.y - new_m0);
                pz = (z.z == -INFINITY || new_m1 == -INFINITY) ? 0.f : __expf(z.z - new_m1);
                pw = (z.w == -INFINITY || new_m1 == -INFINITY) ? 0.f : __expf(z.w - new_m1);
            }
            st0 += px + py; st1 += pz + pw;
            p_frag[j][0] = kv_fa2_pack_f16(px, py);
            p_frag[j][1] = kv_fa2_pack_f16(pz, pw);
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            st0 += __shfl_xor_sync(0xffffffffu, st0, off);
            st1 += __shfl_xor_sync(0xffffffffu, st1, off);
        }
        s0 += st0; s1 += st1; m0 = new_m0; m1 = new_m1;

        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            if constexpr (sizeof(Cache) == 2 && BC == 32) {
                // Lane i supplies row i of a 32 by 8 V tile. The transposed
                // load packs two consecutive rows per MMA operand.
                const uint16_t* vb = v_smem + lane * SMS + j * 8;
                unsigned addr = (unsigned)__cvta_generic_to_shared(vb);
                unsigned b0, b1, b2, b3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr) : "memory");
                kv_fa2_mma_f16(o_acc[j], p_frag[0][0], p_frag[0][1], p_frag[1][0], p_frag[1][1], b0, b1);
                kv_fa2_mma_f16(o_acc[j], p_frag[2][0], p_frag[2][1], p_frag[3][0], p_frag[3][1], b2, b3);
            } else {
                #pragma unroll
                for (int i = 0; i < BC / 8; i += 2) {
                    const uint16_t* vb = v_smem + (i * 8 + a) * SMS + j * 8 + r;
                    unsigned b0 = unsigned(vb[0]) | (unsigned(vb[SMS]) << 16);
                    unsigned b1 = unsigned(vb[8 * SMS]) | (unsigned(vb[9 * SMS]) << 16);
                    kv_fa2_mma_f16(o_acc[j], p_frag[i][0], p_frag[i][1], p_frag[i + 1][0], p_frag[i + 1][1], b0, b1);
                }
            }
        }
        if constexpr (!pipeline) __syncthreads();
    }

    float inv0 = (s0 > 0.f) ? (1.f / s0) : 0.f;
    float inv1 = (s1 > 0.f) ? (1.f / s1) : 0.f;
#if __CUDA_ARCH__ == 750
    if constexpr (sizeof(Cache) == 2 && sizeof(Query) == 2 && sizeof(Out) == 2 &&
                  BC == 32 && D == 128) {
        if (!(reinterpret_cast<uintptr_t>(out) & 15u)) {
            uint16_t* tile = (wid < 2 ? k_smem : v_smem);
            unsigned offset = ((wid % 2u) * 16u + r) * SMS + a;
            #pragma unroll
            for (int j = 0; j < D / 8; ++j) {
                uint16_t* dst = tile + offset + j * 8;
                *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(o_acc[j].x * inv0, o_acc[j].y * inv0);
                *reinterpret_cast<__half2*>(dst + 8 * SMS) = __floats2half2_rn(o_acc[j].z * inv1, o_acc[j].w * inv1);
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned row = q_tile * BR + i * 8u + tid / 16u;
                if (row < seq_q) {
                    unsigned col = (tid % 16u) * 8u;
                    unsigned local = (i % 4) * 8u + tid / 16u;
                    const uint16_t* src = (i < 4 ? k_smem : v_smem) + local * SMS + col;
                    uint64_t dest = ((uint64_t)row * heads + h) * D + col;
                    *reinterpret_cast<uint4*>(out + dest) = *reinterpret_cast<const uint4*>(src);
                }
            }
            return;
        }
    }
#endif
    if (vq0) {
        uint64_t ob = ((uint64_t)sq0 * heads + h) * D;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            if constexpr (sizeof(Out) == 2) {
                *reinterpret_cast<__half2*>(out + ob + j * 8 + a) = __floats2half2_rn(o_acc[j].x * inv0, o_acc[j].y * inv0);
            } else {
                *reinterpret_cast<float2*>(out + ob + j * 8 + a) = make_float2(o_acc[j].x * inv0, o_acc[j].y * inv0);
            }
        }
    }
    if (vq1) {
        uint64_t ob = ((uint64_t)sq1 * heads + h) * D;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            if constexpr (sizeof(Out) == 2) {
                *reinterpret_cast<__half2*>(out + ob + j * 8 + a) = __floats2half2_rn(o_acc[j].z * inv1, o_acc[j].w * inv1);
            } else {
                *reinterpret_cast<float2*>(out + ob + j * 8 + a) = make_float2(o_acc[j].z * inv1, o_acc[j].w * inv1);
            }
        }
    }
}

template <typename Query, typename Output>
__device__ __forceinline__ void kv_flash_cached(
    const Query* q, const __half* k_cache, const __half* v_cache, Output* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    __shared__ __align__(16) uint16_t smem[2 * 4352];
    if (head_dim == 128) {
        kv_fa2_body<128, 32>(q, k_cache, v_cache, out, smem, smem + 4352,
            heads, kv_heads, seq_q, pos_offset, max_seq, scale);
    } else if (head_dim == 64) {
        kv_fa2_body<64, 32>(q, k_cache, v_cache, out, smem, smem + 4352,
            heads, kv_heads, seq_q, pos_offset, max_seq, scale);
    }
}

extern "C" __global__ void t_kv_flash_attn2_f16(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    kv_flash_cached(q, k_cache, v_cache, out, heads, kv_heads, seq_q,
                    head_dim, pos_offset, max_seq, scale);
}

extern "C" __global__ void t_kv_flash_attn2_halfout(
    const float* q, const __half* k_cache, const __half* v_cache, __half* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    kv_flash_cached(q, k_cache, v_cache, out, heads, kv_heads, seq_q,
                    head_dim, pos_offset, max_seq, scale);
}

extern "C" __global__ void t_kv_flash_q16(
    const __half* q, const __half* k_cache, const __half* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    kv_flash_cached(q, k_cache, v_cache, out, heads, kv_heads, seq_q,
                    head_dim, pos_offset, max_seq, scale);
}

#if __CUDA_ARCH__ == 750
// Keep the aligned specialization separate so partial tiles retain
// their original kernel and register footprint.
extern "C" __global__ void t_kv_flash_q16_full(
    const __half* q, const __half* k_cache, const __half* v_cache, __half* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    __shared__ __align__(16) uint16_t smem[2 * 4352];
    kv_fa2_body<128, 32, true>(q, k_cache, v_cache, out, smem, smem + 4352,
        heads, kv_heads, seq_q, pos_offset, max_seq, scale);
}
#endif

extern "C" __global__ void t_kv_flash_q16_halfout(
    const __half* q, const __half* k_cache, const __half* v_cache, __half* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    kv_flash_cached(q, k_cache, v_cache, out, heads, kv_heads, seq_q,
                    head_dim, pos_offset, max_seq, scale);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
extern "C" __global__ void t_kv_flash_attn2_f32(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq, float scale
) {
    __shared__ __align__(16) uint16_t smem[2 * 4352];
    uint16_t* ks = smem;
    uint16_t* vs = smem + 4352;
    switch ((uint32_t)head_dim) {
    case 32: kv_fa2_body<32, 32>(q, k_cache, v_cache, out, ks, vs, (uint32_t)heads, (uint32_t)kv_heads, (uint32_t)seq_q, (uint32_t)pos_offset, (uint32_t)max_seq, scale); break;
    case 64: kv_fa2_body<64, 32>(q, k_cache, v_cache, out, ks, vs, (uint32_t)heads, (uint32_t)kv_heads, (uint32_t)seq_q, (uint32_t)pos_offset, (uint32_t)max_seq, scale); break;
    case 128: kv_fa2_body<128, 32>(q, k_cache, v_cache, out, ks, vs, (uint32_t)heads, (uint32_t)kv_heads, (uint32_t)seq_q, (uint32_t)pos_offset, (uint32_t)max_seq, scale); break;
    case 256: kv_fa2_body<256, 16>(q, k_cache, v_cache, out, ks, vs, (uint32_t)heads, (uint32_t)kv_heads, (uint32_t)seq_q, (uint32_t)pos_offset, (uint32_t)max_seq, scale); break;
    }
}
#endif

/* --- Wave C3: Paged KV-cache decode kernels (PAGE_TOKENS = 16) --- */
#define MARROW_KV_PAGE_TOKENS 16u

extern "C" __global__ void t_kv_paged_rope_append_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_out,
    float* k_pool,
    float* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_q = batch * heads * half_d;
    if (idx < total_q) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t h = tmp % heads;
        uint64_t b = tmp / heads;
        uint32_t pos = slot_pos[b];
        float angle = (float)pos * inv_freq[d];
        float cs = cosf(angle) * mscale;
        float sn = sinf(angle) * mscale;
        uint64_t base = (b * heads + h) * head_dim;
        float x0 = q_in[base + d];
        float x1 = q_in[base + d + half_d];
        q_out[base + d] = x0 * cs - x1 * sn;
        q_out[base + d + half_d] = x0 * sn + x1 * cs;
    }
    uint64_t total_kv = batch * kv_heads * half_d;
    if (idx < total_kv) {
        uint64_t d = idx % half_d;
        uint64_t tmp = idx / half_d;
        uint64_t kh = tmp % kv_heads;
        uint64_t b = tmp / kv_heads;
        uint32_t pos = slot_pos[b];
        uint64_t lblk = (uint64_t)(pos / MARROW_KV_PAGE_TOKENS);
        uint64_t poff = (uint64_t)(pos % MARROW_KV_PAGE_TOKENS);
        if (lblk < max_blocks) {
            int32_t pblk = block_table[b * max_blocks + lblk];
            if (pblk >= 0) {
                float angle = (float)pos * inv_freq[d];
                float cs = cosf(angle) * mscale;
                float sn = sinf(angle) * mscale;
                uint64_t in_base = (b * kv_heads + kh) * head_dim;
                uint64_t pool_base = (((uint64_t)pblk * kv_heads + kh) * MARROW_KV_PAGE_TOKENS + poff) * head_dim;
                float k0 = k_in[in_base + d];
                float k1 = k_in[in_base + d + half_d];
                k_pool[pool_base + d] = k0 * cs - k1 * sn;
                k_pool[pool_base + d + half_d] = k0 * sn + k1 * cs;
                v_pool[pool_base + d] = v_in[in_base + d];
                v_pool[pool_base + d + half_d] = v_in[in_base + d + half_d];
            }
        }
    }
}

extern "C" __global__ void t_kv_paged_gqa_sdpa_f32(
    const float* q,
    const float* k_pool,
    const float* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    if (b >= batch) return;
    uint32_t pos = slot_pos[b];
    uint64_t kv_len = (uint64_t)pos + 1u;
    uint64_t group = heads / kv_heads;
    uint64_t kh = h / group;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    const float* qh = q + (b * heads + h) * head_dim;
    float* oh = out + (b * heads + h) * head_dim;

    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    float local_max = -1.0e30f;
    for (uint64_t sk = tid; sk < kv_len; sk += blockDim.x) {
        uint64_t lblk = sk / MARROW_KV_PAGE_TOKENS;
        uint64_t poff = sk % MARROW_KV_PAGE_TOKENS;
        if (lblk >= max_blocks) continue;
        int32_t pblk = block_table[b * max_blocks + lblk];
        if (pblk < 0) continue;
        const float* kp = k_pool + (((uint64_t)pblk * kv_heads + kh) * MARROW_KV_PAGE_TOKENS + poff) * head_dim;
        float dot = 0.0f;
        for (uint64_t d = 0u; d < head_dim; ++d) dot += qh[d] * kp[d];
        float sc = dot * scale;
        if (sc > local_max) local_max = sc;
    }
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    if (lane == 0u) s_red[wid] = local_max;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_red[lane] : -1.0e30f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0u) s_max = v;
    }
    __syncthreads();
    float mval = s_max;

    float local_sum = 0.0f;
    for (uint64_t sk = tid; sk < kv_len; sk += blockDim.x) {
        uint64_t lblk = sk / MARROW_KV_PAGE_TOKENS;
        uint64_t poff = sk % MARROW_KV_PAGE_TOKENS;
        if (lblk >= max_blocks) continue;
        int32_t pblk = block_table[b * max_blocks + lblk];
        if (pblk < 0) continue;
        const float* kp = k_pool + (((uint64_t)pblk * kv_heads + kh) * MARROW_KV_PAGE_TOKENS + poff) * head_dim;
        float dot = 0.0f;
        for (uint64_t d = 0u; d < head_dim; ++d) dot += qh[d] * kp[d];
        local_sum += __expf(dot * scale - mval);
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    if (lane == 0u) s_red[wid] = local_sum;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0u) s_sum = v;
    }
    __syncthreads();
    float inv_sum = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;

    for (uint64_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint64_t sk = 0u; sk < kv_len; ++sk) {
            uint64_t lblk = sk / MARROW_KV_PAGE_TOKENS;
            uint64_t poff = sk % MARROW_KV_PAGE_TOKENS;
            if (lblk >= max_blocks) continue;
            int32_t pblk = block_table[b * max_blocks + lblk];
            if (pblk < 0) continue;
            const float* kp = k_pool + (((uint64_t)pblk * kv_heads + kh) * MARROW_KV_PAGE_TOKENS + poff) * head_dim;
            const float* vp = v_pool + (((uint64_t)pblk * kv_heads + kh) * MARROW_KV_PAGE_TOKENS + poff) * head_dim;
            float dot = 0.0f;
            for (uint64_t c = 0u; c < head_dim; ++c) dot += qh[c] * kp[c];
            acc += (__expf(dot * scale - mval) * inv_sum) * vp[d];
        }
        oh[d] = acc;
    }
}

/* --- Wave C4: GeGLU, unit-offset RMSNorm, softcap, MoE top-k router, FP8 E4M3 --- */
extern "C" __global__ void t_geglu_fwd_f32(
    const float* gate, const float* up, float* out, uint64_t n
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + tanhf(inner));
        out[i] = gelu * up[i];
    }
}

extern "C" __global__ void t_rmsnorm_unit_offset_fwd(
    const float* x, const float* w, float* y, float* rstd,
    uint64_t rows, uint64_t cols, float eps
) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float* yr = y + r * cols;
    float sq = 0.0f;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_red[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0u) s_red[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    if (threadIdx.x == 0u && rstd) rstd[r] = inv;
    for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        yr[c] = xr[c] * inv * (1.0f + w[c]);
    }
}

extern "C" __global__ void t_softcap_f32(float* x, uint64_t n, float cap) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && cap > 0.0f) {
        x[i] = cap * tanhf(x[i] / cap);
    }
}

extern "C" __global__ void t_moe_topk_router_f32(
    const float* logits, uint32_t* out_idx, float* out_w,
    uint64_t tokens, uint64_t n_experts, uint64_t top_k
) {
    uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || n_experts == 0u || top_k == 0u) return;
    const float* row = logits + t * n_experts;
    uint32_t* oi = out_idx + t * top_k;
    float* ow = out_w + t * top_k;
    uint64_t k = (top_k < n_experts) ? top_k : n_experts;
    float mval = -1.0e30f;
    for (uint64_t s = 0u; s < k; ++s) {
        uint64_t best_e = 0u;
        float best_v = -1.0e30f;
        for (uint64_t e = 0u; e < n_experts; ++e) {
            int skip = 0;
            for (uint64_t p = 0u; p < s; ++p) if (oi[p] == (uint32_t)e) { skip = 1; break; }
            if (!skip && row[e] > best_v) { best_v = row[e]; best_e = e; }
        }
        oi[s] = (uint32_t)best_e;
        ow[s] = best_v;
        if (best_v > mval) mval = best_v;
    }
    float sum = 0.0f;
    for (uint64_t s = 0u; s < k; ++s) {
        float ex = __expf(ow[s] - mval);
        ow[s] = ex;
        sum += ex;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint64_t s = 0u; s < k; ++s) ow[s] *= inv;
}

__device__ __forceinline__ float dev_fp8_e4m3_to_f32(uint8_t raw) {
    uint32_t sign = (raw >> 7) & 1u;
    uint32_t exp = (raw >> 3) & 0xFu;
    uint32_t man = raw & 7u;
    if (exp == 0xFu && man == 7u) return 0.0f;
    float sf = sign ? -1.0f : 1.0f;
    if (exp == 0u) return sf * ((float)man / 512.0f);
    uint32_t bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(bits);
}

extern "C" __global__ void t_deq_fp8_f16(
    const uint8_t* w_fp8, float scale, uint16_t* out_f16, uint64_t n
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = dev_fp8_e4m3_to_f32(w_fp8[i]) * scale;
        out_f16[i] = __half_as_ushort(__float2half(v));
    }
}

extern "C" __global__ void t_gemv_fp8_f32(
    const float* x, const uint8_t* w_fp8, float scale, float* y,
    uint64_t n_out, uint64_t k_in, int32_t add_to_out
) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 4);
    uint64_t row_seq = (uint64_t)blockIdx.y;
    if (row >= n_out) return;
    uint32_t lane = threadIdx.x & 15u;
    const float* xr = x + row_seq * k_in;
    const uint8_t* wr = w_fp8 + row * k_in;
    float acc = 0.0f;
    for (uint64_t k = lane; k < k_in; k += 16u) {
        acc += xr[k] * dev_fp8_e4m3_to_f32(wr[k]);
    }
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0u) {
        float val = acc * scale;
        if (add_to_out) y[row_seq * n_out + row] += val;
        else y[row_seq * n_out + row] = val;
    }
}

// ---------------------------------------------------------------------------
// Native quantized dp4a / split-K GEMV & vectorized SwiGLU kernels (sm_61+)
// ---------------------------------------------------------------------------
struct alignas(16) MarrowBlockQ8_1 {
    int32_t qs[8];
    float d;
    float s;
    float pad0;
    float pad1;
};

__device__ __forceinline__ float marrow_warp_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float marrow_f16_ptr_to_f32(const uint8_t* ptr) {
    __half_raw raw;
    raw.x = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ void marrow_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ void marrow_get_scale_min_k4_u32(
    int j, uint32_t s0, uint32_t s1, uint32_t s2, uint8_t& d, uint8_t& m
) {
    if (j < 4) {
        const int sh = j << 3;
        d = (uint8_t)((s0 >> sh) & 63u);
        m = (uint8_t)((s1 >> sh) & 63u);
    } else {
        const int sh = (j - 4) << 3;
        const uint32_t b_hi = (s2 >> sh) & 0xFFu;
        const uint32_t b_d = (s0 >> sh) & 0xFFu;
        const uint32_t b_m = (s1 >> sh) & 0xFFu;
        d = (uint8_t)((b_hi & 0x0Fu) | ((b_d >> 6) << 4));
        m = (uint8_t)((b_hi >> 4) | ((b_m >> 6) << 4));
    }
}

// Keep GGUF scales per block. Decode multiplies by the original floating
// activations, while prefill expands one matrix at a time for cuBLAS.
__device__ __forceinline__ float packed_gguf_value(const uint8_t* raw, uint64_t i, int type) {
    int lane = i & 31;
    if (type == 8) { // Q8_0
        const uint8_t* block = raw + (i >> 5) * 34;
        return marrow_f16_ptr_to_f32(block) * (int8_t)block[2 + lane];
    }
    if (type == 6) { // Q5_0
        const uint8_t* block = raw + (i >> 5) * 22;
        int lo = (block[6 + (lane & 15)] >> ((lane >> 4) * 4)) & 15;
        int hi = (block[2 + (lane >> 3)] >> (lane & 7)) & 1;
        return marrow_f16_ptr_to_f32(block) * (lo + 16 * hi - 16);
    }
    int j = i & 255;
    if (type == 12) { // Q4_K
        const uint8_t* block = raw + (i >> 8) * 144;
        int g = j >> 6;
        int is_hi = (j >> 5) & 1;
        uint8_t scale, minimum;
        marrow_get_scale_min_k4(g * 2 + is_hi, block + 4, scale, minimum);
        uint8_t qb = block[16 + g * 32 + lane];
        int q = is_hi ? (qb >> 4) : (qb & 15);
        return marrow_f16_ptr_to_f32(block) * (float)scale * (float)q
            - marrow_f16_ptr_to_f32(block + 2) * (float)minimum;
    }
    if (type == 13) { // Q5_K
        const uint8_t* block = raw + (i >> 8) * 176;
        int group = j >> 5;
        int lo = (block[48 + (group >> 1) * 32 + lane] >> (4 * (group & 1))) & 15;
        int hi = (block[16 + lane] >> group) & 1;
        uint8_t scale, minimum;
        marrow_get_scale_min_k4(group, block + 4, scale, minimum);
        return marrow_f16_ptr_to_f32(block) * scale * (lo + 16 * hi)
            - marrow_f16_ptr_to_f32(block + 2) * minimum;
    }
    // Q6_K
    const uint8_t* block = raw + (i >> 8) * 210;
    int half_index = j >> 7;
    int group = (j >> 5) & 3;
    int lo = (block[half_index * 64 + (group & 1) * 32 + lane] >> (4 * (group >> 1))) & 15;
    int hi = (block[128 + half_index * 32 + lane] >> (group * 2)) & 3;
    return marrow_f16_ptr_to_f32(block + 208) * (int8_t)block[192 + (j >> 4)] * (lo + 16 * hi - 32);
}

extern "C" __global__ void t_gguf_unpack_f16(const uint8_t* raw, __half* out, uint64_t count, int type) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half_rn(packed_gguf_value(raw, i, type));
}

extern "C" __global__ void t_gguf_embed_f32(
    const uint8_t* raw, const uint32_t* ids, float* out, uint64_t count, uint64_t dim, int type, int tied
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * dim) return;
    float v = packed_gguf_value(raw, ids[i / dim] * dim + i % dim, type);
    out[i] = tied ? __half2float(__float2half_rn(v)) : v;
}

// Four lanes cover a 32-value block. GGUF block headers have only
// two-byte alignment, so the integer loads must not assume four or eight.
__device__ __forceinline__ float gguf_dot(
    const float* x, const uint8_t* raw, uint64_t row, uint32_t k, int type
) {
    unsigned lane = threadIdx.x & 31;
    float sum = 0.0f;
    if (type == 6 || type == 8) {
        unsigned stride = type == 6 ? 22 : 34;
        const uint8_t* base = raw + row * (k >> 5) * stride;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (unsigned i = lane; i < k / 8; i += 32) {
            const uint8_t* block = base + (i >> 2) * stride;
            float d = marrow_f16_ptr_to_f32(block);
            unsigned j = i & 3;
            float part = 0.0f;
            if (type == 6) {
                float4 a = x4[(i >> 2) * 8 + j];
                float4 b = x4[(i >> 2) * 8 + j + 4];
                const uint8_t* q = block + 6 + 4 * j;
                unsigned hi = block[2 + (j >> 1)] >> ((j & 1) * 4);
                unsigned top = block[4 + (j >> 1)] >> ((j & 1) * 4);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int lo = (q[t] & 15) + ((hi >> t) & 1) * 16 - 16;
                    int up = (q[t] >> 4) + ((top >> t) & 1) * 16 - 16;
                    part += reinterpret_cast<const float*>(&a)[t] * lo + reinterpret_cast<const float*>(&b)[t] * up;
                }
            } else {
                float4 a = x4[2 * i];
                float4 b = x4[2 * i + 1];
                const int8_t* q = reinterpret_cast<const int8_t*>(block + 2 + j * 8);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    part += reinterpret_cast<const float*>(&a)[t] * q[t] + reinterpret_cast<const float*>(&b)[t] * q[t + 4];
                }
            }
            sum = fmaf(part, d, sum);
        }
    } else if (type == 14) {
        const uint8_t* base = raw + row * (k >> 8) * 210;
        for (unsigned i = 0; i < k; i += 128) {
            const uint8_t* block = base + (i >> 8) * 210;
            unsigned h = (i >> 7) & 1;
            const uint8_t* q = block + h * 64 + lane;
            unsigned hi = block[128 + h * 32 + lane];
            float d = marrow_f16_ptr_to_f32(block + 208);
            float part = 0.0f;
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                int lo = (q[(t & 1) * 32] >> ((t >> 1) * 4)) & 15;
                int v = lo + ((hi >> (2 * t)) & 3) * 16 - 32;
                int sc = (int8_t)block[192 + h * 8 + 2 * t + (lane >> 4)];
                part = fmaf(x[i + 32 * t + lane], v * sc, part);
            }
            sum = fmaf(part, d, sum);
        }
    } else {
        // Q5_K shares one high-bit byte and two half factors across
        // eight groups at the same lane in a 256-value block.
        const uint8_t* base = raw + row * (k >> 8) * 176;
        for (unsigned i = 0; i < k; i += 256) {
            const uint8_t* block = base + (i >> 8) * 176;
            unsigned hi = block[16 + lane];
            float d = marrow_f16_ptr_to_f32(block);
            float m = marrow_f16_ptr_to_f32(block + 2);
            #pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                uint8_t scale, minimum;
                marrow_get_scale_min_k4(t, block + 4, scale, minimum);
                int lo = (block[48 + 32 * (t >> 1) + lane] >> ((t & 1) * 4)) & 15;
                int v = lo + ((hi >> t) & 1) * 16;
                sum = fmaf(x[i + t * 32 + lane], d * scale * v - m * minimum, sum);
            }
        }
    }
    for (int step = 16; step; step >>= 1) sum += __shfl_down_sync(0xffffffff, sum, step);
    return sum;
}

extern "C" __global__ void t_gguf_gemv_f32(
    const float* x, const uint8_t* raw, float* out, uint64_t n, uint64_t k, int type, int add
) {
    uint64_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n) return;
    float sum = gguf_dot(x + blockIdx.y * k, raw, row, k, type);
    if (!(threadIdx.x & 31)) {
        uint64_t i = blockIdx.y * n + row;
        out[i] = add ? out[i] + sum : sum;
    }
}

extern "C" __global__ void t_gguf_qkv_f32(
    const float* x, const uint8_t* q, const uint8_t* k, const uint8_t* v, float* oq, float* ok, float* ov,
    uint64_t qd, uint64_t dim, uint64_t kv, int tq, int tk, int tv
) {
    uint64_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= qd + 2 * kv) return;
    bool query = row < qd;
    bool key = row < qd + kv;
    const uint8_t* raw = query ? q : key ? k : v;
    float* dst = query ? oq : key ? ok : ov;
    row -= query ? 0 : key ? qd : qd + kv;
    float sum = gguf_dot(x + blockIdx.y * dim, raw, row, dim, query ? tq : key ? tk : tv);
    if (!(threadIdx.x & 31)) dst[blockIdx.y * (query ? qd : kv) + row] = sum;
}

extern "C" __global__ void t_gguf_swiglu_f32(
    const float* x, const uint8_t* gate, const uint8_t* up, float* out, uint64_t n, uint64_t k, int tg, int tu
) {
    uint64_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n) return;
    float g = gguf_dot(x + blockIdx.y * k, gate, row, k, tg);
    float u = gguf_dot(x + blockIdx.y * k, up, row, k, tu);
    if (!(threadIdx.x & 31)) out[blockIdx.y * n + row] = (g / (1.0f + expf(-g))) * u;
}

extern "C" __global__ void t_quantize_q8_1_f32(
    const float* __restrict__ x,
    MarrowBlockQ8_1* __restrict__ out,
    int32_t total_blocks
) {
    const int32_t warps_per_blk = max(1, (int32_t)(blockDim.x >> 5));
    const int32_t warp_in_blk = (int32_t)(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int32_t blk = (int32_t)blockIdx.x * warps_per_blk + warp_in_blk;
    if (blk >= total_blocks) return;
    const float v = __ldg(x + (uint64_t)blk * 32u + lane);
    float amax = fabsf(v);
    int bad = isfinite(v) ? 0 : 1;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        bad |= __shfl_xor_sync(0xffffffffu, bad, offset);
    }
    const float d = (bad || amax <= 0.0f) ? 0.0f : (amax * (1.0f / 127.0f));
    const float inv_d = (!bad && amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    const int q = bad ? 0 : max(-127, min(127, __float2int_rn(v * inv_d)));
    int sum_q = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, offset);
    }
    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3u) == 0u) {
        out[blk].qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0u) {
        out[blk].d = bad ? NAN : d;
        out[blk].s = bad ? NAN : (d * (float)sum_q);
    }
}

// One Q8_0 dot product step. Grouped projections retain the original reduction order.
static __device__ __forceinline__ float marrow_q8_step(
    const uint8_t* blk, int sub, int2 xv, float dx, float acc
) {
    const float dw = marrow_f16_ptr_to_f32(blk);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub * 8);
    const int wq0 = (int)((uint32_t)__ldcs(w16 + 0) | ((uint32_t)__ldcs(w16 + 1) << 16));
    const int wq1 = (int)((uint32_t)__ldcs(w16 + 2) | ((uint32_t)__ldcs(w16 + 3) << 16));
    int dot = __dp4a(wq0, xv.x, 0);
    dot = __dp4a(wq1, xv.y, dot);
    return fmaf(dw * dx, (float)dot, acc);
}

template<bool SwiGLU>
static __device__ __forceinline__ void marrow_q8_project(
    const uint8_t* w, const uint8_t* up, const MarrowBlockQ8_1* xq,
    float* y, int row, int cols
) {
    __shared__ float smem[SwiGLU ? 8 : 4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 3;
    const int blocks = cols >> 5;
    const size_t base = (size_t)row * blocks;
    float a = 0.0f, u = 0.0f;
    for (int b = warp * 8 + (lane >> 2); b < blocks; b += 32) {
        const size_t off = (base + b) * 34u;
        const MarrowBlockQ8_1* bx = xq + b;
        const float dx = __ldg(&bx->d);
        const int2 xv = __ldg(reinterpret_cast<const int2*>(bx->qs + sub * 2));
        a = marrow_q8_step(w + off, sub, xv, dx, a);
        if (SwiGLU) u = marrow_q8_step(up + off, sub, xv, dx, u);
    }
    a = marrow_warp_sum_f32(a);
    if (SwiGLU) u = marrow_warp_sum_f32(u);
    if (!lane) {
        smem[warp] = a;
        if (SwiGLU) smem[4 + warp] = u;
    }
    __syncthreads();
    if (!threadIdx.x) {
        float gate = smem[0] + smem[1] + smem[2] + smem[3];
        if (SwiGLU) {
            float value = smem[4] + smem[5] + smem[6] + smem[7];
            gate = (gate / (1.0f + __expf(-gate))) * value;
        }
        y[row] = gate;
    }
}

// Native GGML Q4_K (256 elems, 144 B) split-K dp4a GEMV (4 warps per row).
extern "C" __global__ void __launch_bounds__(128, 4)
t_gemv_q4_k_dp4a_splitk_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t rows, int32_t cols
) {
    __shared__ float smem[4];
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const int num_blocks = cols >> 8;
    const size_t row_bytes = (size_t)num_blocks * 144u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const MarrowBlockQ8_1* bx0 = xq + (size_t)blk_idx * 8u + sb0;
            const MarrowBlockQ8_1* bx1 = xq + (size_t)blk_idx * 8u + sb1;
            const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
            const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
            const float dx0 = __ldg(&bx0->d);
            const float dx1 = __ldg(&bx1->d);
            const float sx0 = (half == 0) ? __ldg(&bx0->s) : 0.0f;
            const float sx1 = (half == 0) ? __ldg(&bx1->s) : 0.0f;
            const uint8_t* blk = w_row + (size_t)blk_idx * 144u;
            const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + chunk * 32 + half * 16));
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hdr);
            __half2_raw dm_raw;
            dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
            dm_raw.y = (unsigned short)(hdr.x >> 16);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
            uint8_t sc0, m0, sc1, m1;
            marrow_get_scale_min_k4(sb0, hb + 4, sc0, m0);
            marrow_get_scale_min_k4(sb1, hb + 4, sc1, m1);
            int s0 = 0, s1 = 0;
            s0 = __dp4a((int)(qv.x & 0x0F0F0F0Fu), x_lo.x, s0);
            s0 = __dp4a((int)(qv.y & 0x0F0F0F0Fu), x_lo.y, s0);
            s0 = __dp4a((int)(qv.z & 0x0F0F0F0Fu), x_lo.z, s0);
            s0 = __dp4a((int)(qv.w & 0x0F0F0F0Fu), x_lo.w, s0);
            s1 = __dp4a((int)((qv.x >> 4) & 0x0F0F0F0Fu), x_hi.x, s1);
            s1 = __dp4a((int)((qv.y >> 4) & 0x0F0F0F0Fu), x_hi.y, s1);
            s1 = __dp4a((int)((qv.z >> 4) & 0x0F0F0F0Fu), x_hi.z, s1);
            s1 = __dp4a((int)((qv.w >> 4) & 0x0F0F0F0Fu), x_hi.w, s1);
            acc = fmaf(dm.x, (float)sc0 * dx0 * (float)s0 + (float)sc1 * dx1 * (float)s1, acc);
            if (half == 0) acc = fmaf(-dm.y, (float)m0 * sx0 + (float)m1 * sx1, acc);
        }
    }
    acc = marrow_warp_sum_f32(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        y[row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// Fused native GGML Q4_K gate + up + fast SwiGLU (4 warps per row).
extern "C" __global__ void __launch_bounds__(128, 4)
t_gemv_q4_k_swiglu_dp4a_splitk_f32(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t rows, int32_t cols
) {
    __shared__ float smem_g[4];
    __shared__ float smem_u[4];
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const int num_blocks = cols >> 8;
    const size_t row_bytes = (size_t)num_blocks * 144u;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const MarrowBlockQ8_1* bx0 = xq + (size_t)blk_idx * 8u + sb0;
            const MarrowBlockQ8_1* bx1 = xq + (size_t)blk_idx * 8u + sb1;
            const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
            const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
            const float dx0 = __ldg(&bx0->d);
            const float dx1 = __ldg(&bx1->d);
            const float sx0 = (half == 0) ? __ldg(&bx0->s) : 0.0f;
            const float sx1 = (half == 0) ? __ldg(&bx1->s) : 0.0f;
            const size_t off = (size_t)row * row_bytes + (size_t)blk_idx * 144u;
            auto eval_one = [&](const uint8_t* blk, float& acc) {
                const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
                const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + chunk * 32 + half * 16));
                const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hdr);
                __half2_raw dm_raw;
                dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
                dm_raw.y = (unsigned short)(hdr.x >> 16);
                const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
                uint8_t sc0, m0, sc1, m1;
                marrow_get_scale_min_k4(sb0, hb + 4, sc0, m0);
                marrow_get_scale_min_k4(sb1, hb + 4, sc1, m1);
                int s0 = 0, s1 = 0;
                s0 = __dp4a((int)(qv.x & 0x0F0F0F0Fu), x_lo.x, s0);
                s0 = __dp4a((int)(qv.y & 0x0F0F0F0Fu), x_lo.y, s0);
                s0 = __dp4a((int)(qv.z & 0x0F0F0F0Fu), x_lo.z, s0);
                s0 = __dp4a((int)(qv.w & 0x0F0F0F0Fu), x_lo.w, s0);
                s1 = __dp4a((int)((qv.x >> 4) & 0x0F0F0F0Fu), x_hi.x, s1);
                s1 = __dp4a((int)((qv.y >> 4) & 0x0F0F0F0Fu), x_hi.y, s1);
                s1 = __dp4a((int)((qv.z >> 4) & 0x0F0F0F0Fu), x_hi.z, s1);
                s1 = __dp4a((int)((qv.w >> 4) & 0x0F0F0F0Fu), x_hi.w, s1);
                acc = fmaf(dm.x, (float)sc0 * dx0 * (float)s0 + (float)sc1 * dx1 * (float)s1, acc);
                if (half == 0) acc = fmaf(-dm.y, (float)m0 * sx0 + (float)m1 * sx1, acc);
            };
            eval_one(wg + off, acc_g);
            eval_one(wu + off, acc_u);
        }
    }
    acc_g = marrow_warp_sum_f32(acc_g);
    acc_u = marrow_warp_sum_f32(acc_u);
    if (lane == 0) {
        smem_g[warp] = acc_g;
        smem_u[warp] = acc_u;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float g = smem_g[0] + smem_g[1] + smem_g[2] + smem_g[3];
        const float u = smem_u[0] + smem_u[1] + smem_u[2] + smem_u[3];
        y[row] = (g / (1.0f + __expf(-g))) * u;
    }
}

// Vectorized SwiGLU forward (float4 + __expf). Allows gate == out in-place.
extern "C" __global__ void t_swiglu_fwd_vec4_f32(
    const float* gate,
    const float* __restrict__ up,
    float* out,
    uint64_t n
) {
    const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = n >> 2;
    if (idx4 < n4) {
        const float4 g = reinterpret_cast<const float4*>(gate)[idx4];
        const float4 u = reinterpret_cast<const float4*>(up)[idx4];
        float4 o;
        o.x = (g.x / (1.0f + __expf(-g.x))) * u.x;
        o.y = (g.y / (1.0f + __expf(-g.y))) * u.y;
        o.z = (g.z / (1.0f + __expf(-g.z))) * u.z;
        o.w = (g.w / (1.0f + __expf(-g.w))) * u.w;
        reinterpret_cast<float4*>(out)[idx4] = o;
    }
    if (idx4 == 0u) {
        for (uint64_t i = n4 << 2; i < n; ++i) {
            const float gv = gate[i];
            out[i] = (gv / (1.0f + __expf(-gv))) * up[i];
        }
    }
}

// Native GGML Q5_K (256 elems, 176 B) split-K dp4a GEMV (4 warps per row).
extern "C" __global__ void __launch_bounds__(128, 4)
t_gemv_q5_k_dp4a_splitk_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t rows, int32_t cols
) {
    __shared__ float smem[4];
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const uint32_t qh_sh_lo = (uint32_t)(chunk * 2);
    const uint32_t qh_sh_hi = (uint32_t)(chunk * 2 + 1);
    const int num_blocks = cols >> 8;
    const size_t row_bytes = (size_t)num_blocks * 176u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const MarrowBlockQ8_1* bx0 = xq + (size_t)blk_idx * 8u + sb0;
            const MarrowBlockQ8_1* bx1 = xq + (size_t)blk_idx * 8u + sb1;
            const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
            const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
            const float dx0 = __ldg(&bx0->d);
            const float dx1 = __ldg(&bx1->d);
            const float sx0 = (half == 0) ? __ldg(&bx0->s) : 0.0f;
            const float sx1 = (half == 0) ? __ldg(&bx1->s) : 0.0f;
            const uint8_t* blk = w_row + (size_t)blk_idx * 176u;
            const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
            const uint4 hv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + half * 16));
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 48 + chunk * 32 + half * 16));
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hdr);
            __half2_raw dm_raw;
            dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
            dm_raw.y = (unsigned short)(hdr.x >> 16);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
            uint8_t sc0, m0, sc1, m1;
            marrow_get_scale_min_k4(sb0, hb + 4, sc0, m0);
            marrow_get_scale_min_k4(sb1, hb + 4, sc1, m1);
            int s0 = 0, s1 = 0;
            s0 = __dp4a((int)((qv.x & 0x0F0F0F0Fu) | (((hv.x >> qh_sh_lo) & 0x01010101u) << 4)), x_lo.x, s0);
            s0 = __dp4a((int)((qv.y & 0x0F0F0F0Fu) | (((hv.y >> qh_sh_lo) & 0x01010101u) << 4)), x_lo.y, s0);
            s0 = __dp4a((int)((qv.z & 0x0F0F0F0Fu) | (((hv.z >> qh_sh_lo) & 0x01010101u) << 4)), x_lo.z, s0);
            s0 = __dp4a((int)((qv.w & 0x0F0F0F0Fu) | (((hv.w >> qh_sh_lo) & 0x01010101u) << 4)), x_lo.w, s0);
            s1 = __dp4a((int)(((qv.x >> 4) & 0x0F0F0F0Fu) | (((hv.x >> qh_sh_hi) & 0x01010101u) << 4)), x_hi.x, s1);
            s1 = __dp4a((int)(((qv.y >> 4) & 0x0F0F0F0Fu) | (((hv.y >> qh_sh_hi) & 0x01010101u) << 4)), x_hi.y, s1);
            s1 = __dp4a((int)(((qv.z >> 4) & 0x0F0F0F0Fu) | (((hv.z >> qh_sh_hi) & 0x01010101u) << 4)), x_hi.z, s1);
            s1 = __dp4a((int)(((qv.w >> 4) & 0x0F0F0F0Fu) | (((hv.w >> qh_sh_hi) & 0x01010101u) << 4)), x_hi.w, s1);
            acc = fmaf(dm.x, (float)sc0 * dx0 * (float)s0 + (float)sc1 * dx1 * (float)s1, acc);
            if (half == 0) acc = fmaf(-dm.y, (float)m0 * sx0 + (float)m1 * sx1, acc);
        }
    }
    acc = marrow_warp_sum_f32(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        y[row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// Native GGML Q6_K (256 elems, 210 B) split-K dp4a GEMV (4 warps per row).
// Uses unsigned-to-signed conversion via -32 * sum(x_q8_1) or direct int8 packing.
extern "C" __global__ void __launch_bounds__(128, 4)
t_gemv_q6_k_dp4a_splitk_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t rows, int32_t cols
) {
    __shared__ float smem[4];
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;      // 0..3 blocks/iter/warp
    const int lane_in_blk = lane & 7;   // 0..7 -> 1 of 8 32-elem sub-blocks? Actually 2 halves * 4 sub (8 elems each)
    const int half = lane_in_blk >> 2;  // 0..1 (128 elems)
    const int sub = lane_in_blk & 3;    // 0..3 -> 8-elem slice in each 32-elem quarter
    const int l0 = sub * 8;             // 0, 8, 16, 24
    const int is = l0 >> 4;             // 0 or 1
    const int num_blocks = cols >> 8;
    const size_t row_bytes = (size_t)num_blocks * 210u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const int ones = 0x01010101;

    float acc = 0.0f;
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const uint8_t* blk = w_row + (size_t)blk_idx * 210u;
            const uint8_t* ql_base = blk + half * 64 + l0;
            const uint8_t* qh_base = blk + 128 + half * 32 + l0;
            const int8_t* sc_base = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const float d = marrow_f16_ptr_to_f32(blk + 208);

            const MarrowBlockQ8_1* bx0 = xq + (size_t)blk_idx * 8u + half * 4 + 0;
            const MarrowBlockQ8_1* bx1 = xq + (size_t)blk_idx * 8u + half * 4 + 1;
            const MarrowBlockQ8_1* bx2 = xq + (size_t)blk_idx * 8u + half * 4 + 2;
            const MarrowBlockQ8_1* bx3 = xq + (size_t)blk_idx * 8u + half * 4 + 3;
            const int2 x0 = __ldg(reinterpret_cast<const int2*>(bx0->qs + sub * 2));
            const int2 x1 = __ldg(reinterpret_cast<const int2*>(bx1->qs + sub * 2));
            const int2 x2 = __ldg(reinterpret_cast<const int2*>(bx2->qs + sub * 2));
            const int2 x3 = __ldg(reinterpret_cast<const int2*>(bx3->qs + sub * 2));

            // 8 bytes contiguous (2-byte aligned since 210 is even)
            const uint16_t ql_a0 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 0));
            const uint16_t ql_a1 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 2));
            const uint16_t ql_a2 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 4));
            const uint16_t ql_a3 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 6));
            const uint16_t ql_b0 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 32));
            const uint16_t ql_b1 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 34));
            const uint16_t ql_b2 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 36));
            const uint16_t ql_b3 = __ldcs(reinterpret_cast<const uint16_t*>(ql_base + 38));
            const uint16_t qh_0 = __ldcs(reinterpret_cast<const uint16_t*>(qh_base + 0));
            const uint16_t qh_1 = __ldcs(reinterpret_cast<const uint16_t*>(qh_base + 2));
            const uint16_t qh_2 = __ldcs(reinterpret_cast<const uint16_t*>(qh_base + 4));
            const uint16_t qh_3 = __ldcs(reinterpret_cast<const uint16_t*>(qh_base + 6));

            const uint32_t ql0_lo = (uint32_t)ql_a0 | ((uint32_t)ql_a1 << 16);
            const uint32_t ql0_hi = (uint32_t)ql_a2 | ((uint32_t)ql_a3 << 16);
            const uint32_t ql1_lo = (uint32_t)ql_b0 | ((uint32_t)ql_b1 << 16);
            const uint32_t ql1_hi = (uint32_t)ql_b2 | ((uint32_t)ql_b3 << 16);
            const uint32_t qh_lo = (uint32_t)qh_0 | ((uint32_t)qh_1 << 16);
            const uint32_t qh_hi = (uint32_t)qh_2 | ((uint32_t)qh_3 << 16);

            // Pack unsigned 6-bit quants [0..63] into bytes, then subtract 32*sum(xq) via __dp4a(ones, xq).
            const int u0a = (int)((ql0_lo & 0x0F0F0F0Fu) | ((qh_lo & 0x03030303u) << 4));
            const int u0b = (int)((ql0_hi & 0x0F0F0F0Fu) | ((qh_hi & 0x03030303u) << 4));
            const int u1a = (int)((ql1_lo & 0x0F0F0F0Fu) | (((qh_lo >> 2) & 0x03030303u) << 4));
            const int u1b = (int)((ql1_hi & 0x0F0F0F0Fu) | (((qh_hi >> 2) & 0x03030303u) << 4));
            const int u2a = (int)(((ql0_lo >> 4) & 0x0F0F0F0Fu) | (((qh_lo >> 4) & 0x03030303u) << 4));
            const int u2b = (int)(((ql0_hi >> 4) & 0x0F0F0F0Fu) | (((qh_hi >> 4) & 0x03030303u) << 4));
            const int u3a = (int)(((ql1_lo >> 4) & 0x0F0F0F0Fu) | (((qh_lo >> 6) & 0x03030303u) << 4));
            const int u3b = (int)(((ql1_hi >> 4) & 0x0F0F0F0Fu) | (((qh_hi >> 6) & 0x03030303u) << 4));

            int s0 = __dp4a(u0a, x0.x, __dp4a(u0b, x0.y, 0)) - 32 * __dp4a(ones, x0.x, __dp4a(ones, x0.y, 0));
            int s1 = __dp4a(u1a, x1.x, __dp4a(u1b, x1.y, 0)) - 32 * __dp4a(ones, x1.x, __dp4a(ones, x1.y, 0));
            int s2 = __dp4a(u2a, x2.x, __dp4a(u2b, x2.y, 0)) - 32 * __dp4a(ones, x2.x, __dp4a(ones, x2.y, 0));
            int s3 = __dp4a(u3a, x3.x, __dp4a(u3b, x3.y, 0)) - 32 * __dp4a(ones, x3.x, __dp4a(ones, x3.y, 0));

            const float sc0 = (float)__ldg(sc_base + is + 0) * __ldg(&bx0->d);
            const float sc1 = (float)__ldg(sc_base + is + 2) * __ldg(&bx1->d);
            const float sc2 = (float)__ldg(sc_base + is + 4) * __ldg(&bx2->d);
            const float sc3 = (float)__ldg(sc_base + is + 6) * __ldg(&bx3->d);
            acc = fmaf(d, fmaf(sc0, (float)s0, fmaf(sc1, (float)s1, fmaf(sc2, (float)s2, sc3 * (float)s3))), acc);
        }
    }
    acc = marrow_warp_sum_f32(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        y[row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// Native GGML Q8_0 (32 elems, 34 B) coalesced split-K dp4a GEMV (4 warps per row, 4 lanes per block).
extern "C" __global__ void __launch_bounds__(128, 4)
t_gemv_q8_0_dp4a_splitk_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t rows, int32_t cols
) {
    if ((int)blockIdx.x < rows) marrow_q8_project<false>(w, nullptr, xq, y, blockIdx.x, cols);
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_q8_grouped_qkv(const uint8_t* q, const uint8_t* k, const uint8_t* v,
    const MarrowBlockQ8_1* x, float* qo, float* ko, float* vo, int nq, int nk, int cols
) {
    int r = blockIdx.x;
    if (r < nq) marrow_q8_project<false>(q, nullptr, x, qo, r, cols);
    else if (r < nq + nk) marrow_q8_project<false>(k, nullptr, x, ko, r - nq, cols);
    else if (r < nq + 2 * nk) marrow_q8_project<false>(v, nullptr, x, vo, r - nq - nk, cols);
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_q8_fused_swiglu(const uint8_t* gate, const uint8_t* up, const MarrowBlockQ8_1* x,
    float* out, int cols
) {
    marrow_q8_project<true>(gate, up, x, out, blockIdx.x, cols);
}

// Fast native GGML dequant-to-FP16 kernels with contiguous 512B uint4 warp stores.
extern "C" __global__ void __launch_bounds__(128, 4)
t_deq_q4_k_to_f16(
    const uint8_t* __restrict__ w, __half* __restrict__ dst, int32_t rows, int32_t cols
) {
    const uint64_t num_blocks = (uint64_t)(cols >> 8);
    const uint64_t total_blocks = (uint64_t)rows * num_blocks;
    const uint64_t block_index = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int sb = lane >> 2;
    const int g = sb >> 1;
    const int is_hi = sb & 1;
    const int j8 = (lane & 3) << 3;
    const uint8_t* blk = w + (size_t)block_index * 144u;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
    __half2_raw dm_raw;
    dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
    dm_raw.y = (unsigned short)(hdr.x >> 16);
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
    uint8_t sc = 0, mn = 0;
    marrow_get_scale_min_k4_u32(sb, hdr.y, hdr.z, hdr.w, sc, mn);
    const float d = dm.x * (float)sc;
    const float neg_m = -dm.y * (float)mn;
    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(blk + 16 + g * 32 + j8));
    const uint32_t sh = is_hi ? 4u : 0u;
    const uint32_t w0 = (q8.x >> sh) & 0x0F0F0F0Fu;
    const uint32_t w1 = (q8.y >> sh) & 0x0F0F0F0Fu;
    __half2 h0 = __floats2half2_rn(fmaf(d, (float)(w0 & 0xFFu), neg_m), fmaf(d, (float)((w0 >> 8) & 0xFFu), neg_m));
    __half2 h1 = __floats2half2_rn(fmaf(d, (float)((w0 >> 16) & 0xFFu), neg_m), fmaf(d, (float)(w0 >> 24), neg_m));
    __half2 h2 = __floats2half2_rn(fmaf(d, (float)(w1 & 0xFFu), neg_m), fmaf(d, (float)((w1 >> 8) & 0xFFu), neg_m));
    __half2 h3 = __floats2half2_rn(fmaf(d, (float)((w1 >> 16) & 0xFFu), neg_m), fmaf(d, (float)(w1 >> 24), neg_m));
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&h2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst + (size_t)block_index * 256u)[lane] = out_v;
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_deq_q5_k_to_f16(
    const uint8_t* __restrict__ w, __half* __restrict__ dst, int32_t rows, int32_t cols
) {
    const uint64_t num_blocks = (uint64_t)(cols >> 8);
    const uint64_t total_blocks = (uint64_t)rows * num_blocks;
    const uint64_t block_index = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int sb = lane >> 2;
    const int g = sb >> 1;
    const int is_hi = sb & 1;
    const int j8 = (lane & 3) << 3;
    const uint8_t* blk = w + (size_t)block_index * 176u;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
    __half2_raw dm_raw;
    dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
    dm_raw.y = (unsigned short)(hdr.x >> 16);
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
    uint8_t sc = 0, mn = 0;
    marrow_get_scale_min_k4_u32(sb, hdr.y, hdr.z, hdr.w, sc, mn);
    const float d = dm.x * (float)sc;
    const float neg_m = -dm.y * (float)mn;
    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(blk + 48 + g * 32 + j8));
    const uint2 h8 = __ldg(reinterpret_cast<const uint2*>(blk + 16 + j8));
    const uint32_t sh = is_hi ? 4u : 0u;
    const uint32_t w0 = ((q8.x >> sh) & 0x0F0F0F0Fu) | (((h8.x >> sb) & 0x01010101u) << 4);
    const uint32_t w1 = ((q8.y >> sh) & 0x0F0F0F0Fu) | (((h8.y >> sb) & 0x01010101u) << 4);
    __half2 h0 = __floats2half2_rn(fmaf(d, (float)(w0 & 0xFFu), neg_m), fmaf(d, (float)((w0 >> 8) & 0xFFu), neg_m));
    __half2 h1 = __floats2half2_rn(fmaf(d, (float)((w0 >> 16) & 0xFFu), neg_m), fmaf(d, (float)(w0 >> 24), neg_m));
    __half2 h2 = __floats2half2_rn(fmaf(d, (float)(w1 & 0xFFu), neg_m), fmaf(d, (float)((w1 >> 8) & 0xFFu), neg_m));
    __half2 h3 = __floats2half2_rn(fmaf(d, (float)((w1 >> 16) & 0xFFu), neg_m), fmaf(d, (float)(w1 >> 24), neg_m));
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&h2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst + (size_t)block_index * 256u)[lane] = out_v;
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_deq_q6_k_to_f16(
    const uint8_t* __restrict__ w, __half* __restrict__ dst, int32_t rows, int32_t cols
) {
    const uint64_t num_blocks = (uint64_t)(cols >> 8);
    const uint64_t total_blocks = (uint64_t)rows * num_blocks;
    const uint64_t block_index = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int h = lane >> 4;
    const int chunk = (lane >> 2) & 3;
    const int j8 = (lane & 3) << 3;
    const int is_off = j8 >> 4;
    const uint8_t* blk = w + (size_t)block_index * 210u;
    const uint8_t* qlp = blk + h * 64 + (chunk & 1) * 32 + j8;
    const uint8_t* qhp = blk + 128 + h * 32 + j8;
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = marrow_f16_ptr_to_f32(blk + 208);
    const float ds = d * (float)__ldg(scales + h * 8 + is_off + chunk * 2);
    const uint32_t ql_lo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qlp + 0)) |
                           ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qlp + 2)) << 16);
    const uint32_t ql_hi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qlp + 4)) |
                           ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qlp + 6)) << 16);
    const uint32_t qh_lo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qhp + 0)) |
                           ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qhp + 2)) << 16);
    const uint32_t qh_hi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qhp + 4)) |
                           ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(qhp + 6)) << 16);
    const uint32_t ql_sh = (uint32_t)((chunk >> 1) << 2);
    const uint32_t qh_sh = (uint32_t)(chunk << 1);
    const uint32_t u_lo = ((ql_lo >> ql_sh) & 0x0F0F0F0Fu) | (((qh_lo >> qh_sh) & 0x03030303u) << 4);
    const uint32_t u_hi = ((ql_hi >> ql_sh) & 0x0F0F0F0Fu) | (((qh_hi >> qh_sh) & 0x03030303u) << 4);
    __half2 h0 = __floats2half2_rn(ds * (float)((int)(u_lo & 0xFFu) - 32), ds * (float)((int)((u_lo >> 8) & 0xFFu) - 32));
    __half2 h1 = __floats2half2_rn(ds * (float)((int)((u_lo >> 16) & 0xFFu) - 32), ds * (float)((int)(u_lo >> 24) - 32));
    __half2 h2 = __floats2half2_rn(ds * (float)((int)(u_hi & 0xFFu) - 32), ds * (float)((int)((u_hi >> 8) & 0xFFu) - 32));
    __half2 h3 = __floats2half2_rn(ds * (float)((int)((u_hi >> 16) & 0xFFu) - 32), ds * (float)((int)(u_hi >> 24) - 32));
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&h2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst + (size_t)block_index * 256u)[lane] = out_v;
}

extern "C" __global__ void t_deq_q8_0_to_f16(
    const uint8_t* __restrict__ w, __half* __restrict__ dst, int32_t rows, int32_t cols
) {
    const uint64_t num_blocks = (uint64_t)(cols >> 5);
    const uint64_t total_blocks = (uint64_t)rows * num_blocks;
    const uint64_t block_index = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = (int)(threadIdx.x & 31u);
    const uint8_t* blk = w + (size_t)block_index * 34u;
    const float d = marrow_f16_ptr_to_f32(blk);
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    dst[(size_t)block_index * 32u + lane] = __float2half_rn(d * (float)q);
}

// Fused residual-add + RMSNorm + Q8_1 pack (1 block per row, blockDim.x = 256).
// Safe when norm_out == nullptr and vectorized with float4 when cols % 4 == 0.
extern "C" __global__ void t_add_rms_norm_q8_1_f32(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ norm_out,
    MarrowBlockQ8_1* __restrict__ q8_out,
    int32_t cols, float eps, int32_t unit_offset
) {
    __shared__ float s_sum[8];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* rr = residual + (size_t)row * (size_t)cols;
    const float* xr = x + (size_t)row * (size_t)cols;
    float* nr = norm_out ? (norm_out + (size_t)row * (size_t)cols) : nullptr;
    float sq = 0.0f;
    if ((cols & 3) == 0 && ((((uintptr_t)rr | (uintptr_t)xr) & 15u) == 0u)) {
        float4* rr4 = reinterpret_cast<float4*>(rr);
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const int cols4 = cols >> 2;
        for (int c4 = tid; c4 < cols4; c4 += 256) {
            const float4 rv = rr4[c4];
            const float4 xv = __ldg(xr4 + c4);
            const float4 v = make_float4(rv.x + xv.x, rv.y + xv.y, rv.z + xv.z, rv.w + xv.w);
            rr4[c4] = v;
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float v = rr[c] + xr[c];
            rr[c] = v;
            sq = fmaf(v, v, sq);
        }
    }
    sq = marrow_warp_sum_f32(sq);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = marrow_warp_sum_f32(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)cols + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    const int n_q8 = cols >> 5;
    MarrowBlockQ8_1* qr = q8_out ? (q8_out + (size_t)row * (size_t)n_q8) : nullptr;
    for (int b = warp; b < n_q8; b += 8) {
        const int c = b * 32 + lane;
        const float wv = unit_offset ? (1.0f + __ldg(w + c)) : __ldg(w + c);
        const float yv = rr[c] * inv * wv;
        if (nr) nr[c] = yv;
        if (qr) {
            float amax = fabsf(yv);
            int bad = isfinite(yv) ? 0 : 1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                bad |= __shfl_xor_sync(0xffffffffu, bad, off);
            }
            const float d = (bad || amax <= 0.0f) ? 0.0f : (amax * (1.0f / 127.0f));
            const float id = (!bad && amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
            const int q = bad ? 0 : max(-127, min(127, __float2int_rn(yv * id)));
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
            const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
            const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
            if ((lane & 3) == 0) qr[b].qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            if (lane == 0) { qr[b].d = bad ? NAN : d; qr[b].s = bad ? NAN : (d * (float)sum_q); }
        }
    }
    if (nr) {
        for (int c = (n_q8 << 5) + tid; c < cols; c += 256) {
            const float wv = unit_offset ? (1.0f + __ldg(w + c)) : __ldg(w + c);
            nr[c] = rr[c] * inv * wv;
        }
    }
}

// ---------------------------------------------------------------------------
// Batched small-m (m = 1..8) split-K dp4a GEMM kernels (reads weight ONCE).
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(128, 4)
t_gemm_q4_k_dp4a_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem[4][8];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 8;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 8) ? 8 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const int num_blocks = cols >> 8;
    const size_t xq_stride = (size_t)(cols >> 5);
    const size_t row_bytes = (size_t)num_blocks * 144u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const uint8_t* blk = w_row + (size_t)blk_idx * 144u;
            const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + chunk * 32 + half * 16));
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hdr);
            __half2_raw dm_raw;
            dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
            dm_raw.y = (unsigned short)(hdr.x >> 16);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
            uint8_t sc0, m0, sc1, m1;
            marrow_get_scale_min_k4(sb0, hb + 4, sc0, m0);
            marrow_get_scale_min_k4(sb1, hb + 4, sc1, m1);
            const float fsc0 = dm.x * (float)sc0;
            const float fsc1 = dm.x * (float)sc1;
            const float fm0 = -dm.y * (float)m0;
            const float fm1 = -dm.y * (float)m1;
            const int q0x = (int)(qv.x & 0x0F0F0F0Fu), q0y = (int)(qv.y & 0x0F0F0F0Fu);
            const int q0z = (int)(qv.z & 0x0F0F0F0Fu), q0w = (int)(qv.w & 0x0F0F0F0Fu);
            const int q1x = (int)((qv.x >> 4) & 0x0F0F0F0Fu), q1y = (int)((qv.y >> 4) & 0x0F0F0F0Fu);
            const int q1z = (int)((qv.z >> 4) & 0x0F0F0F0Fu), q1w = (int)((qv.w >> 4) & 0x0F0F0F0Fu);
            const size_t x_blk = (size_t)blk_idx * 8u;
            for (int t = 0; t < m_tile; ++t) {
                const MarrowBlockQ8_1* bx0 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb0;
                const MarrowBlockQ8_1* bx1 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb1;
                const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
                const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
                int s0 = 0, s1 = 0;
                s0 = __dp4a(q0x, x_lo.x, s0); s0 = __dp4a(q0y, x_lo.y, s0);
                s0 = __dp4a(q0z, x_lo.z, s0); s0 = __dp4a(q0w, x_lo.w, s0);
                s1 = __dp4a(q1x, x_hi.x, s1); s1 = __dp4a(q1y, x_hi.y, s1);
                s1 = __dp4a(q1z, x_hi.z, s1); s1 = __dp4a(q1w, x_hi.w, s1);
                acc[t] = fmaf(fsc0 * __ldg(&bx0->d), (float)s0, fmaf(fsc1 * __ldg(&bx1->d), (float)s1, acc[t]));
                if (half == 0) {
                    acc[t] = fmaf(fm0, __ldg(&bx0->s), fmaf(fm1, __ldg(&bx1->s), acc[t]));
                }
            }
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum = marrow_warp_sum_f32(acc[t]);
        if (lane == 0) smem[warp][t] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_gemm_q4_k_dp4a_m16_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem[4][16];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 16;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 16) ? 16 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const int num_blocks = cols >> 8;
    const size_t xq_stride = (size_t)(cols >> 5);
    const size_t row_bytes = (size_t)num_blocks * 144u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const uint8_t* blk = w_row + (size_t)blk_idx * 144u;
            const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + chunk * 32 + half * 16));
            __half2_raw dm_raw;
            dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
            dm_raw.y = (unsigned short)(hdr.x >> 16);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
            uint8_t sc0, m0, sc1, m1;
            marrow_get_scale_min_k4_u32(sb0, hdr.y, hdr.z, hdr.w, sc0, m0);
            marrow_get_scale_min_k4_u32(sb1, hdr.y, hdr.z, hdr.w, sc1, m1);
            const float fsc0 = dm.x * (float)sc0;
            const float fsc1 = dm.x * (float)sc1;
            const float fm0 = -dm.y * (float)m0;
            const float fm1 = -dm.y * (float)m1;
            const int q0x = (int)(qv.x & 0x0F0F0F0Fu), q0y = (int)(qv.y & 0x0F0F0F0Fu);
            const int q0z = (int)(qv.z & 0x0F0F0F0Fu), q0w = (int)(qv.w & 0x0F0F0F0Fu);
            const int q1x = (int)((qv.x >> 4) & 0x0F0F0F0Fu), q1y = (int)((qv.y >> 4) & 0x0F0F0F0Fu);
            const int q1z = (int)((qv.z >> 4) & 0x0F0F0F0Fu), q1w = (int)((qv.w >> 4) & 0x0F0F0F0Fu);
            const size_t x_blk = (size_t)blk_idx * 8u;
            for (int t = 0; t < m_tile; ++t) {
                const MarrowBlockQ8_1* bx0 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb0;
                const MarrowBlockQ8_1* bx1 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb1;
                const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
                const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
                int s0 = 0, s1 = 0;
                s0 = __dp4a(q0x, x_lo.x, s0); s0 = __dp4a(q0y, x_lo.y, s0);
                s0 = __dp4a(q0z, x_lo.z, s0); s0 = __dp4a(q0w, x_lo.w, s0);
                s1 = __dp4a(q1x, x_hi.x, s1); s1 = __dp4a(q1y, x_hi.y, s1);
                s1 = __dp4a(q1z, x_hi.z, s1); s1 = __dp4a(q1w, x_hi.w, s1);
                acc[t] = fmaf(fsc0 * __ldg(&bx0->d), (float)s0, fmaf(fsc1 * __ldg(&bx1->d), (float)s1, acc[t]));
                if (half == 0) {
                    acc[t] = fmaf(fm0, __ldg(&bx0->s), fmaf(fm1, __ldg(&bx1->s), acc[t]));
                }
            }
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum = marrow_warp_sum_f32(acc[t]);
        if (lane == 0) smem[warp][t] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
t_gemm_q4_k_swiglu_dp4a_f32(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem_g[4][8];
    __shared__ float smem_u[4][8];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 8;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 8) ? 8 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const int num_blocks = cols >> 8;
    const size_t xq_stride = (size_t)(cols >> 5);
    const size_t row_bytes = (size_t)num_blocks * 144u;
    const uint8_t* wg_row = wg + (size_t)row * row_bytes;
    const uint8_t* wu_row = wu + (size_t)row * row_bytes;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const size_t x_blk = (size_t)blk_idx * 8u;
            const size_t boff = (size_t)blk_idx * 144u;
            auto eval_mat = [&](const uint8_t* blk, float acc[8]) {
                const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
                const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + chunk * 32 + half * 16));
                const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hdr);
                __half2_raw dm_raw;
                dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
                dm_raw.y = (unsigned short)(hdr.x >> 16);
                const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
                uint8_t sc0, m0, sc1, m1;
                marrow_get_scale_min_k4(sb0, hb + 4, sc0, m0);
                marrow_get_scale_min_k4(sb1, hb + 4, sc1, m1);
                const float fsc0 = dm.x * (float)sc0;
                const float fsc1 = dm.x * (float)sc1;
                const float fm0 = -dm.y * (float)m0;
                const float fm1 = -dm.y * (float)m1;
                const int q0x = (int)(qv.x & 0x0F0F0F0Fu), q0y = (int)(qv.y & 0x0F0F0F0Fu);
                const int q0z = (int)(qv.z & 0x0F0F0F0Fu), q0w = (int)(qv.w & 0x0F0F0F0Fu);
                const int q1x = (int)((qv.x >> 4) & 0x0F0F0F0Fu), q1y = (int)((qv.y >> 4) & 0x0F0F0F0Fu);
                const int q1z = (int)((qv.z >> 4) & 0x0F0F0F0Fu), q1w = (int)((qv.w >> 4) & 0x0F0F0F0Fu);
                for (int t = 0; t < m_tile; ++t) {
                    const MarrowBlockQ8_1* bx0 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb0;
                    const MarrowBlockQ8_1* bx1 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb1;
                    const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
                    const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
                    int s0 = 0, s1 = 0;
                    s0 = __dp4a(q0x, x_lo.x, s0); s0 = __dp4a(q0y, x_lo.y, s0);
                    s0 = __dp4a(q0z, x_lo.z, s0); s0 = __dp4a(q0w, x_lo.w, s0);
                    s1 = __dp4a(q1x, x_hi.x, s1); s1 = __dp4a(q1y, x_hi.y, s1);
                    s1 = __dp4a(q1z, x_hi.z, s1); s1 = __dp4a(q1w, x_hi.w, s1);
                    acc[t] = fmaf(fsc0 * __ldg(&bx0->d), (float)s0, fmaf(fsc1 * __ldg(&bx1->d), (float)s1, acc[t]));
                    if (half == 0) {
                        acc[t] = fmaf(fm0, __ldg(&bx0->s), fmaf(fm1, __ldg(&bx1->s), acc[t]));
                    }
                }
            };
            eval_mat(wg_row + boff, acc_g);
            eval_mat(wu_row + boff, acc_u);
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum_g = marrow_warp_sum_f32(acc_g[t]);
        const float sum_u = marrow_warp_sum_f32(acc_u[t]);
        if (lane == 0) {
            smem_g[warp][t] = sum_g;
            smem_u[warp][t] = sum_u;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        const float g = smem_g[0][lane] + smem_g[1][lane] + smem_g[2][lane] + smem_g[3][lane];
        const float u = smem_u[0][lane] + smem_u[1][lane] + smem_u[2][lane] + smem_u[3][lane];
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = (g / (1.0f + __expf(-g))) * u;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_gemm_q5_k_dp4a_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem[4][8];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 8;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 8) ? 8 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int chunk = lane_in_blk >> 1;
    const int half = lane_in_blk & 1;
    const int sb0 = chunk * 2;
    const int sb1 = sb0 + 1;
    const uint32_t qh_sh_lo = (uint32_t)(chunk * 2);
    const uint32_t qh_sh_hi = (uint32_t)(chunk * 2 + 1);
    const int num_blocks = cols >> 8;
    const size_t xq_stride = (size_t)(cols >> 5);
    const size_t row_bytes = (size_t)num_blocks * 176u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const uint8_t* blk = w_row + (size_t)blk_idx * 176u;
            const uint4 hdr = __ldcs(reinterpret_cast<const uint4*>(blk));
            const uint4 hv = __ldcs(reinterpret_cast<const uint4*>(blk + 16 + half * 16));
            const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(blk + 48 + chunk * 32 + half * 16));
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hdr);
            __half2_raw dm_raw;
            dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
            dm_raw.y = (unsigned short)(hdr.x >> 16);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
            uint8_t sc0, m0, sc1, m1;
            marrow_get_scale_min_k4(sb0, hb + 4, sc0, m0);
            marrow_get_scale_min_k4(sb1, hb + 4, sc1, m1);
            const float fsc0 = dm.x * (float)sc0, fsc1 = dm.x * (float)sc1;
            const float fm0 = -dm.y * (float)m0, fm1 = -dm.y * (float)m1;
            const int q0x = (int)((qv.x & 0x0F0F0F0Fu) | (((hv.x >> qh_sh_lo) & 0x01010101u) << 4));
            const int q0y = (int)((qv.y & 0x0F0F0F0Fu) | (((hv.y >> qh_sh_lo) & 0x01010101u) << 4));
            const int q0z = (int)((qv.z & 0x0F0F0F0Fu) | (((hv.z >> qh_sh_lo) & 0x01010101u) << 4));
            const int q0w = (int)((qv.w & 0x0F0F0F0Fu) | (((hv.w >> qh_sh_lo) & 0x01010101u) << 4));
            const int q1x = (int)(((qv.x >> 4) & 0x0F0F0F0Fu) | (((hv.x >> qh_sh_hi) & 0x01010101u) << 4));
            const int q1y = (int)(((qv.y >> 4) & 0x0F0F0F0Fu) | (((hv.y >> qh_sh_hi) & 0x01010101u) << 4));
            const int q1z = (int)(((qv.z >> 4) & 0x0F0F0F0Fu) | (((hv.z >> qh_sh_hi) & 0x01010101u) << 4));
            const int q1w = (int)(((qv.w >> 4) & 0x0F0F0F0Fu) | (((hv.w >> qh_sh_hi) & 0x01010101u) << 4));
            const size_t x_blk = (size_t)blk_idx * 8u;
            for (int t = 0; t < m_tile; ++t) {
                const MarrowBlockQ8_1* bx0 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb0;
                const MarrowBlockQ8_1* bx1 = xq + (size_t)(m_base + t) * xq_stride + x_blk + sb1;
                const int4 x_lo = __ldg(reinterpret_cast<const int4*>(bx0->qs + half * 4));
                const int4 x_hi = __ldg(reinterpret_cast<const int4*>(bx1->qs + half * 4));
                int s0 = 0, s1 = 0;
                s0 = __dp4a(q0x, x_lo.x, s0); s0 = __dp4a(q0y, x_lo.y, s0);
                s0 = __dp4a(q0z, x_lo.z, s0); s0 = __dp4a(q0w, x_lo.w, s0);
                s1 = __dp4a(q1x, x_hi.x, s1); s1 = __dp4a(q1y, x_hi.y, s1);
                s1 = __dp4a(q1z, x_hi.z, s1); s1 = __dp4a(q1w, x_hi.w, s1);
                acc[t] = fmaf(fsc0 * __ldg(&bx0->d), (float)s0, fmaf(fsc1 * __ldg(&bx1->d), (float)s1, acc[t]));
                if (half == 0) {
                    acc[t] = fmaf(fm0, __ldg(&bx0->s), fmaf(fm1, __ldg(&bx1->s), acc[t]));
                }
            }
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum = marrow_warp_sum_f32(acc[t]);
        if (lane == 0) smem[warp][t] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_gemm_q6_k_dp4a_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem[4][8];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 8;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 8) ? 8 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int half = lane_in_blk >> 2;
    const int sub = lane_in_blk & 3;
    const int l0 = sub * 8;
    const int is = l0 >> 4;
    const int num_blocks = cols >> 8;
    const size_t xq_stride = (size_t)(cols >> 5);
    const size_t row_bytes = (size_t)num_blocks * 210u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const int ones = 0x01010101;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const uint8_t* blk = w_row + (size_t)blk_idx * 210u;
            const uint8_t* ql_base = blk + half * 64 + l0;
            const uint8_t* qh_base = blk + 128 + half * 32 + l0;
            const int8_t* sc_base = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const float d = marrow_f16_ptr_to_f32(blk + 208);

            const uint32_t ql0_lo = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 0)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 2)) << 16);
            const uint32_t ql0_hi = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 4)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 6)) << 16);
            const uint32_t ql1_lo = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 32)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 34)) << 16);
            const uint32_t ql1_hi = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 36)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 38)) << 16);
            const uint32_t qh_lo = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 0)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 2)) << 16);
            const uint32_t qh_hi = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 4)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 6)) << 16);

            const int u0a = (int)((ql0_lo & 0x0F0F0F0Fu) | ((qh_lo & 0x03030303u) << 4));
            const int u0b = (int)((ql0_hi & 0x0F0F0F0Fu) | ((qh_hi & 0x03030303u) << 4));
            const int u1a = (int)((ql1_lo & 0x0F0F0F0Fu) | (((qh_lo >> 2) & 0x03030303u) << 4));
            const int u1b = (int)((ql1_hi & 0x0F0F0F0Fu) | (((qh_hi >> 2) & 0x03030303u) << 4));
            const int u2a = (int)(((ql0_lo >> 4) & 0x0F0F0F0Fu) | (((qh_lo >> 4) & 0x03030303u) << 4));
            const int u2b = (int)(((ql0_hi >> 4) & 0x0F0F0F0Fu) | (((qh_hi >> 4) & 0x03030303u) << 4));
            const int u3a = (int)(((ql1_lo >> 4) & 0x0F0F0F0Fu) | (((qh_lo >> 6) & 0x03030303u) << 4));
            const int u3b = (int)(((ql1_hi >> 4) & 0x0F0F0F0Fu) | (((qh_hi >> 6) & 0x03030303u) << 4));

            const float wsc0 = d * (float)__ldg(sc_base + is + 0);
            const float wsc1 = d * (float)__ldg(sc_base + is + 2);
            const float wsc2 = d * (float)__ldg(sc_base + is + 4);
            const float wsc3 = d * (float)__ldg(sc_base + is + 6);
            const size_t x_blk = (size_t)blk_idx * 8u + (size_t)half * 4u;
            for (int t = 0; t < m_tile; ++t) {
                const MarrowBlockQ8_1* bx0 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 0;
                const MarrowBlockQ8_1* bx1 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 1;
                const MarrowBlockQ8_1* bx2 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 2;
                const MarrowBlockQ8_1* bx3 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 3;
                const int2 x0 = __ldg(reinterpret_cast<const int2*>(bx0->qs + sub * 2));
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(bx1->qs + sub * 2));
                const int2 x2 = __ldg(reinterpret_cast<const int2*>(bx2->qs + sub * 2));
                const int2 x3 = __ldg(reinterpret_cast<const int2*>(bx3->qs + sub * 2));
                int s0 = __dp4a(u0a, x0.x, __dp4a(u0b, x0.y, 0)) - 32 * __dp4a(ones, x0.x, __dp4a(ones, x0.y, 0));
                int s1 = __dp4a(u1a, x1.x, __dp4a(u1b, x1.y, 0)) - 32 * __dp4a(ones, x1.x, __dp4a(ones, x1.y, 0));
                int s2 = __dp4a(u2a, x2.x, __dp4a(u2b, x2.y, 0)) - 32 * __dp4a(ones, x2.x, __dp4a(ones, x2.y, 0));
                int s3 = __dp4a(u3a, x3.x, __dp4a(u3b, x3.y, 0)) - 32 * __dp4a(ones, x3.x, __dp4a(ones, x3.y, 0));
                acc[t] = fmaf(wsc0 * __ldg(&bx0->d), (float)s0,
                         fmaf(wsc1 * __ldg(&bx1->d), (float)s1,
                         fmaf(wsc2 * __ldg(&bx2->d), (float)s2,
                         fmaf(wsc3 * __ldg(&bx3->d), (float)s3, acc[t]))));
            }
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum = marrow_warp_sum_f32(acc[t]);
        if (lane == 0) smem[warp][t] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
t_gemm_q6_k_dp4a_m16_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem[4][16];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 16;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 16) ? 16 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_off = lane >> 3;
    const int lane_in_blk = lane & 7;
    const int half = lane_in_blk >> 2;
    const int sub = lane_in_blk & 3;
    const int l0 = sub * 8;
    const int is = l0 >> 4;
    const int num_blocks = cols >> 8;
    const size_t xq_stride = (size_t)(cols >> 5);
    const size_t row_bytes = (size_t)num_blocks * 210u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const int ones = 0x01010101;

    float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 4; b < num_blocks; b += 16) {
        const int blk_idx = b + blk_off;
        if (blk_idx < num_blocks) {
            const uint8_t* blk = w_row + (size_t)blk_idx * 210u;
            const uint8_t* ql_base = blk + half * 64 + l0;
            const uint8_t* qh_base = blk + 128 + half * 32 + l0;
            const int8_t* sc_base = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const float d = marrow_f16_ptr_to_f32(blk + 208);

            const uint32_t ql0_lo = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 0)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 2)) << 16);
            const uint32_t ql0_hi = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 4)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 6)) << 16);
            const uint32_t ql1_lo = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 32)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 34)) << 16);
            const uint32_t ql1_hi = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 36)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(ql_base + 38)) << 16);
            const uint32_t qh_lo = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 0)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 2)) << 16);
            const uint32_t qh_hi = (uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 4)) | ((uint32_t)__ldcs(reinterpret_cast<const uint16_t*>(qh_base + 6)) << 16);

            const int u0a = (int)((ql0_lo & 0x0F0F0F0Fu) | ((qh_lo & 0x03030303u) << 4));
            const int u0b = (int)((ql0_hi & 0x0F0F0F0Fu) | ((qh_hi & 0x03030303u) << 4));
            const int u1a = (int)((ql1_lo & 0x0F0F0F0Fu) | (((qh_lo >> 2) & 0x03030303u) << 4));
            const int u1b = (int)((ql1_hi & 0x0F0F0F0Fu) | (((qh_hi >> 2) & 0x03030303u) << 4));
            const int u2a = (int)(((ql0_lo >> 4) & 0x0F0F0F0Fu) | (((qh_lo >> 4) & 0x03030303u) << 4));
            const int u2b = (int)(((ql0_hi >> 4) & 0x0F0F0F0Fu) | (((qh_hi >> 4) & 0x03030303u) << 4));
            const int u3a = (int)(((ql1_lo >> 4) & 0x0F0F0F0Fu) | (((qh_lo >> 6) & 0x03030303u) << 4));
            const int u3b = (int)(((ql1_hi >> 4) & 0x0F0F0F0Fu) | (((qh_hi >> 6) & 0x03030303u) << 4));

            const float wsc0 = d * (float)__ldg(sc_base + is + 0);
            const float wsc1 = d * (float)__ldg(sc_base + is + 2);
            const float wsc2 = d * (float)__ldg(sc_base + is + 4);
            const float wsc3 = d * (float)__ldg(sc_base + is + 6);
            const size_t x_blk = (size_t)blk_idx * 8u + (size_t)half * 4u;
            for (int t = 0; t < m_tile; ++t) {
                const MarrowBlockQ8_1* bx0 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 0;
                const MarrowBlockQ8_1* bx1 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 1;
                const MarrowBlockQ8_1* bx2 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 2;
                const MarrowBlockQ8_1* bx3 = xq + (size_t)(m_base + t) * xq_stride + x_blk + 3;
                const int2 x0 = __ldg(reinterpret_cast<const int2*>(bx0->qs + sub * 2));
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(bx1->qs + sub * 2));
                const int2 x2 = __ldg(reinterpret_cast<const int2*>(bx2->qs + sub * 2));
                const int2 x3 = __ldg(reinterpret_cast<const int2*>(bx3->qs + sub * 2));
                int s0 = __dp4a(u0a, x0.x, __dp4a(u0b, x0.y, 0)) - 32 * __dp4a(ones, x0.x, __dp4a(ones, x0.y, 0));
                int s1 = __dp4a(u1a, x1.x, __dp4a(u1b, x1.y, 0)) - 32 * __dp4a(ones, x1.x, __dp4a(ones, x1.y, 0));
                int s2 = __dp4a(u2a, x2.x, __dp4a(u2b, x2.y, 0)) - 32 * __dp4a(ones, x2.x, __dp4a(ones, x2.y, 0));
                int s3 = __dp4a(u3a, x3.x, __dp4a(u3b, x3.y, 0)) - 32 * __dp4a(ones, x3.x, __dp4a(ones, x3.y, 0));
                acc[t] = fmaf(wsc0 * __ldg(&bx0->d), (float)s0,
                         fmaf(wsc1 * __ldg(&bx1->d), (float)s1,
                         fmaf(wsc2 * __ldg(&bx2->d), (float)s2,
                         fmaf(wsc3 * __ldg(&bx3->d), (float)s3, acc[t]))));
            }
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum = marrow_warp_sum_f32(acc[t]);
        if (lane == 0) smem[warp][t] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_gemm_q8_0_dp4a_f32(
    const uint8_t* __restrict__ w,
    const MarrowBlockQ8_1* __restrict__ xq,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    __shared__ float smem[4][8];
    const int row = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 8;
    const int m_rem = m - m_base;
    const int m_tile = (m_rem > 8) ? 8 : m_rem;
    if (row >= rows || m <= 0 || m_tile <= 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;
    const int num_blocks = cols >> 5;
    const size_t xq_stride = (size_t)num_blocks;
    const size_t row_bytes = (size_t)num_blocks * 34u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = warp * 8 + blk_in_warp; b < num_blocks; b += 32) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = marrow_f16_ptr_to_f32(blk);
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub * 8);
        const int wq0 = (int)((uint32_t)__ldcs(w16 + 0) | ((uint32_t)__ldcs(w16 + 1) << 16));
        const int wq1 = (int)((uint32_t)__ldcs(w16 + 2) | ((uint32_t)__ldcs(w16 + 3) << 16));
        for (int t = 0; t < m_tile; ++t) {
            const MarrowBlockQ8_1* bx = xq + (size_t)(m_base + t) * xq_stride + b;
            const int2 xv = __ldg(reinterpret_cast<const int2*>(bx->qs + sub * 2));
            int dot = __dp4a(wq0, xv.x, 0);
            dot = __dp4a(wq1, xv.y, dot);
            acc[t] = fmaf(dw * __ldg(&bx->d), (float)dot, acc[t]);
        }
    }
    for (int t = 0; t < m_tile; ++t) {
        const float sum = marrow_warp_sum_f32(acc[t]);
        if (lane == 0) smem[warp][t] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < m_tile) {
        y[(size_t)(m_base + lane) * (size_t)rows + (size_t)row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

/* Fused Q/K RMSNorm + RoPE + FP16 KV-cache append in a single launch. */
extern "C" __global__ void __launch_bounds__(128, 4)
t_fused_qk_norm_rope_f16(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    float* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    float eps, float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t total_heads = heads + kv_heads;
    uint64_t s = bid / total_heads;
    uint64_t hh = bid % total_heads;
    if (s >= seq_q || head_dim > 256u) return;
    uint64_t half_d = head_dim >> 1;
    uint64_t pos = pos_offset + s;
    __shared__ float buf[256];
    __shared__ float sm_sum[4];
    int is_k = (hh >= heads);
    uint64_t h_idx = is_k ? (hh - heads) : hh;
    const float* src = is_k ? (k_in + (s * kv_heads + h_idx) * head_dim)
                            : (q_in + (s * heads + h_idx) * head_dim);
    const float* nw = is_k ? k_norm_w : q_norm_w;
    float acc = 0.0f;
    for (uint64_t d = tid; d < head_dim; d += 128u) {
        float x = src[d];
        buf[d] = x;
        acc += x * x;
    }
    acc = marrow_warp_sum_f32(acc);
    if ((tid & 31u) == 0u) sm_sum[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) sm_sum[0] = rsqrtf((sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3]) / (float)head_dim + eps);
    __syncthreads();
    float rstd = sm_sum[0];
    for (uint64_t d = tid; d < head_dim; d += 128u) {
        buf[d] = buf[d] * rstd * (nw ? nw[d] : 1.0f);
    }
    __syncthreads();
    for (uint64_t d = tid; d < half_d; d += 128u) {
        float ang = (float)pos * inv_freq[d];
        float cs = __cosf(ang) * mscale;
        float sn = __sinf(ang) * mscale;
        float x0 = buf[d];
        float x1 = buf[d + half_d];
        float r0 = x0 * cs - x1 * sn;
        float r1 = x0 * sn + x1 * cs;
        if (is_k) {
            uint64_t cb = (h_idx * max_seq + pos) * head_dim;
            k_cache[cb + d] = __float2half_rn(r0);
            k_cache[cb + d + half_d] = __float2half_rn(r1);
            const float* vp = v_in + (s * kv_heads + h_idx) * head_dim;
            v_cache[cb + d] = __float2half_rn(vp[d]);
            v_cache[cb + d + half_d] = __float2half_rn(vp[d + half_d]);
        } else {
            uint64_t ob = (h_idx * seq_q + s) * head_dim;
            q_out[ob + d] = r0;
            q_out[ob + d + half_d] = r1;
        }
    }
}

/* Register-dequantized W4A16 tiled prefill GEMM (no intermediate FP16 weight buffer). */
extern "C" __global__ void __launch_bounds__(128, 2)
t_marlin_w4a16_prefill(
    const float* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ y,
    uint64_t seq_q, uint64_t n, uint64_t k, uint64_t group_size, int32_t add_to_out
) {
    uint64_t row = (uint64_t)blockIdx.y * 16u + (uint64_t)(threadIdx.x >> 3);
    uint64_t col = (uint64_t)blockIdx.x * 8u + (uint64_t)(threadIdx.x & 7u);
    int valid_col = (col < n);
    __shared__ float sm_x[16][32];
    uint64_t tx = threadIdx.x & 31u;
    uint64_t ty = threadIdx.x >> 5;
    uint64_t k_half = k >> 1;
    uint64_t n_grp = k / group_size;
    const uint8_t* w_row = valid_col ? (packed + col * k_half) : NULL;
    const float* s_row = valid_col ? (scales + col * n_grp) : NULL;
    const float* z_row = valid_col ? (zeros + col * n_grp) : NULL;
    float acc = 0.0f;
    for (uint64_t kb = 0; kb < k; kb += 32u) {
        for (uint64_t r = ty; r < 16u; r += 4u) {
            uint64_t gr = (uint64_t)blockIdx.y * 16u + r;
            sm_x[r][tx] = (gr < seq_q && kb + tx < k) ? x[gr * k + kb + tx] : 0.0f;
        }
        __syncthreads();
        if (row < seq_q && valid_col) {
            uint64_t lr = threadIdx.x >> 3;
            for (uint64_t kk = 0; kk < 32u; kk += 2u) {
                uint64_t gk = kb + kk;
                if (gk + 1u < k) {
                    uint8_t bv = w_row[gk >> 1];
                    uint64_t g0 = gk / group_size;
                    float sc = s_row[g0];
                    float zv = z_row[g0];
                    float w0 = (float)(bv & 0x0Fu) * sc + zv;
                    float w1 = (float)(bv >> 4) * sc + zv;
                    acc = fmaf(sm_x[lr][kk], w0, acc);
                    acc = fmaf(sm_x[lr][kk + 1u], w1, acc);
                }
            }
        }
        __syncthreads();
    }
    if (row < seq_q && valid_col) {
        uint64_t out_i = row * n + col;
        y[out_i] = add_to_out ? (y[out_i] + acc) : acc;
    }
}

/* Asymmetric Q4_0 KIVI KV-cache (half2 scale/min per 32 dims + optional FP16 sink tokens). */
__device__ __forceinline__ void t_q4_pack_group(
    const float* src, uint8_t* dst_q, __half2* dst_sz, uint32_t lane
) {
    float v = src[lane];
    float mn = v, mx = v;
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    float rng = mx - mn;
    float sc = (rng > 1.0e-12f) ? (rng / 15.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (15.0f / rng) : 0.0f;
    uint32_t qv = (uint32_t)min(max((int)rintf((v - mn) * inv), 0), 15);
    uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, qv, 16);
    if (lane < 16u) dst_q[lane] = (uint8_t)(qv | (hi << 4));
    if (lane == 0u) *dst_sz = __floats2half2_rn(sc, mn);
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_kv_rope_append_freq_q4(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ q_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    __half2* __restrict__ k_scale,
    __half2* __restrict__ v_scale,
    __half* __restrict__ k_sink,
    __half* __restrict__ v_sink,
    const float* __restrict__ inv_freq,
    uint64_t seq_q, uint64_t heads, uint64_t kv_heads,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    uint64_t sink_len, float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint64_t s = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    if (s >= seq_q || head_dim > 256u || (head_dim & 31u) != 0u) return;
    uint64_t pos = pos_offset + s;
    uint64_t half_d = head_dim >> 1;
    uint64_t group = heads / kv_heads;
    for (uint64_t g = 0; g < group; ++g) {
        uint64_t h = kh * group + g;
        uint64_t ib = (s * heads + h) * head_dim;
        uint64_t ob = (h * seq_q + s) * head_dim;
        for (uint64_t d = tid; d < half_d; d += 128u) {
            float ang = (float)pos * inv_freq[d];
            float cs = __cosf(ang) * mscale;
            float sn = __sinf(ang) * mscale;
            float x0 = q_in[ib + d];
            float x1 = q_in[ib + d + half_d];
            q_out[ob + d] = x0 * cs - x1 * sn;
            q_out[ob + d + half_d] = x0 * sn + x1 * cs;
        }
    }
    __shared__ float k_rot[256];
    __shared__ float v_tmp[256];
    uint64_t kb = (s * kv_heads + kh) * head_dim;
    for (uint64_t d = tid; d < half_d; d += 128u) {
        float ang = (float)pos * inv_freq[d];
        float cs = __cosf(ang) * mscale;
        float sn = __sinf(ang) * mscale;
        float k0 = k_in[kb + d];
        float k1 = k_in[kb + d + half_d];
        k_rot[d] = k0 * cs - k1 * sn;
        k_rot[d + half_d] = k0 * sn + k1 * cs;
        v_tmp[d] = v_in[kb + d];
        v_tmp[d + half_d] = v_in[kb + d + half_d];
    }
    __syncthreads();
    if (pos < sink_len) {
        uint64_t sb = (kh * sink_len + pos) * head_dim;
        for (uint64_t d = tid; d < head_dim; d += 128u) {
            k_sink[sb + d] = __float2half_rn(k_rot[d]);
            v_sink[sb + d] = __float2half_rn(v_tmp[d]);
        }
        return;
    }
    uint64_t qpos = pos - sink_len;
    uint64_t qmax = max_seq - sink_len;
    uint64_t n_grp = head_dim >> 5;
    uint64_t q_row = (kh * qmax + qpos) * half_d;
    uint64_t s_row = (kh * qmax + qpos) * n_grp;
    for (uint64_t gi = warp; gi < n_grp; gi += 4u) {
        t_q4_pack_group(k_rot + (gi << 5), k_cache + q_row + (gi << 4), k_scale + s_row + gi, lane);
        t_q4_pack_group(v_tmp + (gi << 5), v_cache + q_row + (gi << 4), v_scale + s_row + gi, lane);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
t_kv_gqa_sdpa_q4(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const __half2* __restrict__ k_scale,
    const __half2* __restrict__ v_scale,
    const __half* __restrict__ k_sink,
    const __half* __restrict__ v_sink,
    float* __restrict__ out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q,
    uint64_t head_dim, uint64_t pos_offset, uint64_t max_seq,
    uint64_t sink_len, float scale
) {
    uint64_t gid = (uint64_t)blockIdx.x;
    if (gid >= heads * seq_q || kv_heads == 0 || head_dim == 0 || head_dim > 256u) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    __shared__ float sm_max[4];
    __shared__ float sm_den[4];
    __shared__ float sm_o[4][256];
    uint64_t sq = gid % seq_q;
    uint64_t h = gid / seq_q;
    uint64_t kv_h = h / (heads / kv_heads);
    uint64_t q_base = (h * seq_q + sq) * head_dim;
    uint64_t out_base = (sq * heads + h) * head_dim;
    uint64_t valid_len = pos_offset + sq + 1u;
    uint64_t n_grp = head_dim >> 5;
    uint64_t qmax = max_seq - sink_len;
    uint64_t half_hd = head_dim >> 1;
    uint64_t k_q_base = kv_h * qmax * half_hd;
    uint64_t k_s_base = kv_h * qmax * n_grp;
    uint64_t sink_base = kv_h * sink_len * head_dim;
    const float LOG2E = 1.4426950408889634f;
    float scale2 = scale * LOG2E;

    float q_reg[8];
    float o_reg[8];
    for (uint32_t i = 0; i < 8; ++i) {
        uint64_t d = (uint64_t)i * 32u + lane;
        q_reg[i] = (d < head_dim) ? q[q_base + d] : 0.0f;
        o_reg[i] = 0.0f;
    }
    float row_max = -3.4028235e38f;
    float denom = 0.0f;
    for (uint64_t sk = warp; sk < valid_len; sk += 4u) {
        float dot_v = 0.0f;
        if (sk < sink_len) {
            uint64_t sr = sink_base + sk * head_dim;
            for (uint64_t g = 0; g < n_grp; ++g) dot_v += q_reg[g] * __half2float(k_sink[sr + (g << 5) + lane]);
        } else {
            uint64_t qp = sk - sink_len;
            uint64_t qr = k_q_base + qp * half_hd;
            uint64_t sr = k_s_base + qp * n_grp;
            for (uint64_t g = 0; g < n_grp; ++g) {
                float2 sz = __half22float2(k_scale[sr + g]);
                uint8_t pk = k_cache[qr + (g << 4) + (lane & 15u)];
                uint32_t q4 = (lane < 16u) ? (pk & 0x0Fu) : (pk >> 4);
                dot_v += q_reg[g] * ((float)q4 * sz.x + sz.y);
            }
        }
        float score = marrow_warp_sum_f32(dot_v) * scale2;
        float corr = 1.0f, prob = 0.0f;
        if (score > row_max) {
            corr = (row_max > -3.0e38f) ? exp2f(row_max - score) : 0.0f;
            row_max = score;
            denom = denom * corr + 1.0f;
            prob = 1.0f;
        } else {
            prob = exp2f(score - row_max);
            denom += prob;
        }
        if (sk < sink_len) {
            uint64_t sr = sink_base + sk * head_dim;
            for (uint64_t g = 0; g < n_grp; ++g) o_reg[g] = o_reg[g] * corr + prob * __half2float(v_sink[sr + (g << 5) + lane]);
        } else {
            uint64_t qp = sk - sink_len;
            uint64_t qr = k_q_base + qp * half_hd;
            uint64_t sr = k_s_base + qp * n_grp;
            for (uint64_t g = 0; g < n_grp; ++g) {
                float2 sz = __half22float2(v_scale[sr + g]);
                uint8_t pk = v_cache[qr + (g << 4) + (lane & 15u)];
                uint32_t q4 = (lane < 16u) ? (pk & 0x0Fu) : (pk >> 4);
                o_reg[g] = o_reg[g] * corr + prob * ((float)q4 * sz.x + sz.y);
            }
        }
    }
    if (lane == 0u) { sm_max[warp] = row_max; sm_den[warp] = denom; }
    for (uint64_t g = 0; g < n_grp; ++g) sm_o[warp][(g << 5) + lane] = o_reg[g];
    __syncthreads();
    float gm = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    float w_sg[4];
    float gd = 0.0f;
    for (int i = 0; i < 4; ++i) {
        w_sg[i] = (sm_den[i] > 0.0f) ? exp2f(sm_max[i] - gm) : 0.0f;
        gd += sm_den[i] * w_sg[i];
    }
    float inv_d = (gd > 0.0f) ? (1.0f / gd) : 0.0f;
    for (uint64_t d = tid; d < head_dim; d += 128u) {
        float acc = sm_o[0][d] * w_sg[0] + sm_o[1][d] * w_sg[1] + sm_o[2][d] * w_sg[2] + sm_o[3][d] * w_sg[3];
        out[out_base + d] = acc * inv_d;
    }
}

/* Native IQ4_XS (GGML type 23, 136 bytes per 256 elements) LUT & kernels. */
__device__ __constant__ float TR_IQ4NL_VALS[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

extern "C" __global__ void t_deq_iq4_xs_to_f16(
    const uint8_t* raw,
    __half* out_f16,
    int32_t n,
    int32_t k
) {
    int32_t n_blks_row = k >> 8;
    int32_t total_blks = n * n_blks_row;
    int32_t warp_id = (int32_t)(blockIdx.x * 4u + (threadIdx.x >> 5));
    int32_t lane = (int32_t)(threadIdx.x & 31);
    if (warp_id >= total_blks) return;
    int32_t row = warp_id / n_blks_row;
    int32_t bi = warp_id % n_blks_row;
    const uint8_t* blk = raw + (size_t)warp_id * 136u;
    __half dh;
    uint16_t dbits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    dh = *reinterpret_cast<const __half*>(&dbits);
    float d = __half2float(dh);
    uint16_t sh_all = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    __half* out_row = out_f16 + (size_t)row * (size_t)k + (size_t)bi * 256u;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        uint8_t sl = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu;
        uint8_t sh = (uint8_t)(((sh_all >> (2 * ib)) & 3u) << 4);
        int32_t ls = (int32_t)(sl | sh) - 32;
        float dl = d * (float)ls;
        uint8_t bv = qs[ib * 16 + (lane & 15)];
        float qv = (lane < 16) ? TR_IQ4NL_VALS[bv & 0x0Fu] : TR_IQ4NL_VALS[bv >> 4];
        out_row[ib * 32 + lane] = __float2half_rn(dl * qv);
    }
}

extern "C" __global__ void t_gemv_iq4_xs_f32(
    const uint8_t* raw,
    const float* x,
    float* y,
    int32_t n,
    int32_t k
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= n) return;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t wid = tid >> 5;
    int32_t lane = tid & 31;
    int32_t n_blks_row = k >> 8;
    const uint8_t* row_ptr = raw + (size_t)row * (size_t)n_blks_row * 136u;
    float acc = 0.0f;
    for (int32_t bi = wid; bi < n_blks_row; bi += 4) {
        const uint8_t* blk = row_ptr + (size_t)bi * 136u;
        uint16_t dbits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        __half dh = *reinterpret_cast<const __half*>(&dbits);
        float d = __half2float(dh);
        uint16_t sh_all = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* x_blk = x + (size_t)bi * 256u;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sl = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu;
            uint8_t sh = (uint8_t)(((sh_all >> (2 * ib)) & 3u) << 4);
            int32_t ls = (int32_t)(sl | sh) - 32;
            float dl = d * (float)ls;
            uint8_t bv = qs[ib * 16 + (lane & 15)];
            float qv = (lane < 16) ? TR_IQ4NL_VALS[bv & 0x0Fu] : TR_IQ4NL_VALS[bv >> 4];
            acc = fmaf(dl * qv, x_blk[ib * 32 + lane], acc);
        }
    }
    acc = marrow_warp_sum_f32(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) y[row] = sm[0] + sm[1] + sm[2] + sm[3];
}

/* Fast tiled SDPA forward (causal & non-causal, head_dim <= 128).
 * Grid=((seq_q + 15) / 16, batch * heads), Block=512 (16 warps, 1 warp/query row).
 * Zero per-token __syncthreads(); 16 queries share each BK=16 K/V tile in smem.
 */
extern "C" __global__ void t_sdpa_fwd_tiled(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse,
    uint64_t batch,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t seq_q,
    uint64_t seq_k,
    uint64_t head_dim,
    int32_t is_causal,
    float scale,
    uint64_t window_size
) {
    uint64_t q_block = (uint64_t)blockIdx.x * 16u;
    uint64_t bh = (uint64_t)blockIdx.y;
    if (q_block >= seq_q || bh >= batch * heads || head_dim > 128u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_base = (bh * seq_q) * head_dim;
    uint64_t kv_base = ((b * kv_heads + kh) * seq_k) * head_dim;

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t qi = q_block + (uint64_t)wid;
    int valid_q = (qi < seq_q);

    uint64_t max_k = seq_k;
    if (is_causal) {
        uint64_t end_q = q_block + 15u;
        if (end_q >= seq_q) end_q = seq_q - 1u;
        uint64_t lim = end_q + 1u;
        if (lim < max_k) max_k = lim;
    }
    uint64_t min_k = 0u;
    if (window_size > 0u && q_block + 1u > window_size) {
        min_k = q_block + 1u - window_size;
    }
    uint64_t q_hi = is_causal ? qi : (seq_k - 1u);
    uint64_t q_lo = (window_size > 0u && qi + 1u > window_size) ? (qi + 1u - window_size) : 0u;

    __shared__ float sk[16 * 128];
    __shared__ float sv[16 * 128];

    float qr[4];
    float acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        qr[c] = (valid_q && d < hd) ? q[q_base + qi * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;

    uint64_t start_tile = (min_k / 16u) * 16u;
    for (uint64_t kt = start_tile; kt < max_k; kt += 16u) {
        uint32_t tile_n = (uint32_t)((kt + 16u <= seq_k) ? 16u : (seq_k - kt));
        uint32_t total = tile_n * hd;
        for (uint32_t idx = threadIdx.x; idx < total; idx += 512u) {
            sk[idx] = k[kv_base + kt * head_dim + idx];
            sv[idx] = v[kv_base + kt * head_dim + idx];
        }
        __syncthreads();
        if (valid_q) {
            for (uint32_t pt = 0u; pt < tile_n; ++pt) {
                uint64_t ki = kt + (uint64_t)pt;
                if (ki < q_lo || ki > q_hi) continue;
                const float* krow = sk + (uint64_t)pt * hd;
                const float* vrow = sv + (uint64_t)pt * hd;
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) dot = fmaf(qr[c], krow[d], dot);
                }
                dot = marrow_warp_sum_f32(dot);
                float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
                float m_new = fmaxf(m, score);
                float alpha = (m > -1.0e29f) ? __expf(m - m_new) : 0.0f;
                float p = __expf(score - m_new);
                l = l * alpha + p;
                m = m_new;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t d = lane + (uint32_t)(c * 32);
                    if (d < hd) acc[c] = fmaf(p, vrow[d], acc[c] * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + q_base + qi * head_dim;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
        if (lane == 0u && lse) {
            lse[bh * seq_q + qi] = m + logf(fmaxf(l, 1.0e-30f));
        }
    }
}
