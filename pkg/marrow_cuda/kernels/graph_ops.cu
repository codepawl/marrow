// Self-contained CUDA C kernels for marrow device-resident CUDAGraph execution (SM 8.6+).
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = other > val ? other : val;
    }
    return val;
}

extern "C" __global__ void k_f32_to_f16(const float* src, __half* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

extern "C" __global__ void k_f16_to_f32(const __half* src, float* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" __global__ void k_copy_f32(const float* src, float* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void k_embedding_f32(
    const float* weight,
    const int64_t* indices,
    float* out,
    uint64_t num_idx,
    uint64_t dim
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = num_idx * dim;
    if (idx < total) {
        uint64_t row = idx / dim;
        uint64_t col = idx - row * dim;
        int64_t tok = indices[row];
        out[idx] = weight[(uint64_t)tok * dim + col];
    }
}

extern "C" __global__ void k_add_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_sub_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_mul_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_div_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] / b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_broadcast_bin_f32(
    const float* a, const float* b, float* out,
    uint64_t n,
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t op_kind
) {
    uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= n) return;
    uint32_t rem = (uint32_t)linear;
    uint32_t i3 = rem % d3; rem /= d3;
    uint32_t i2 = rem % d2; rem /= d2;
    uint32_t i1 = rem % d1; rem /= d1;
    uint32_t i0 = rem;
    uint64_t ai = (uint64_t)i0 * a0 + (uint64_t)i1 * a1 + (uint64_t)i2 * a2 + (uint64_t)i3 * a3;
    uint64_t bi = (uint64_t)i0 * b0 + (uint64_t)i1 * b1 + (uint64_t)i2 * b2 + (uint64_t)i3 * b3;
    float av = a[ai];
    float bv = b[bi];
    if (op_kind == 0u) out[linear] = av + bv;
    else if (op_kind == 1u) out[linear] = av - bv;
    else if (op_kind == 2u) out[linear] = av * bv;
    else out[linear] = av / bv;
}

extern "C" __global__ void k_scalar_f32(const float* a, float* out, uint64_t n, float s, uint32_t op_kind) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    if (op_kind == 0u) out[i] = v + s;
    else if (op_kind == 1u) out[i] = v - s;
    else if (op_kind == 2u) out[i] = v * s;
    else out[i] = v / s;
}

extern "C" __global__ void k_add_bias_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) out[i] += bias[i % cols];
}

extern "C" __global__ void k_add_bias_relu_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) {
        float v = out[i] + bias[i % cols];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

extern "C" __global__ void k_add_bias_gelu_erf_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) {
        float v = out[i] + bias[i % cols];
        out[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

extern "C" __global__ void k_add_bias_gelu_tanh_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) {
        float v = out[i] + bias[i % cols];
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

extern "C" __global__ void k_silu_mul_f32(const float* gate, const float* up, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void k_add_row_bias_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) out[i] += bias[i / cols];
}

extern "C" __global__ void k_relu_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = inp[i]; out[i] = v > 0.0f ? v : 0.0f; }
}

extern "C" __global__ void k_silu_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = inp[i]; out[i] = v / (1.0f + expf(-v)); }
}

extern "C" __global__ void k_gelu_erf_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = inp[i];
        out[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

extern "C" __global__ void k_gelu_tanh_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = inp[i];
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

extern "C" __global__ void k_neg_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -inp[i];
}

extern "C" __global__ void k_sqrt_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sqrtf(inp[i]);
}

extern "C" __global__ void k_rmsnorm_f32(
    const float* inp, const float* w, float* out,
    uint32_t rows, uint32_t cols, float eps, uint32_t has_w
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float* x = inp + (uint64_t)row * cols;
    float* y = out + (uint64_t)row * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[c];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = sum_sq;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = rsqrtf(val / (float)cols + eps);
    }
    __syncthreads();
    float inv = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        y[c] = has_w ? (x[c] * inv * w[c]) : (x[c] * inv);
    }
}

extern "C" __global__ void k_layernorm_f32(
    const float* inp, const float* w, const float* b, float* out,
    uint32_t rows, uint32_t cols, float eps, uint32_t has_w, uint32_t has_b
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float* x = inp + (uint64_t)row * cols;
    float* y = out + (uint64_t)row * cols;
    float s = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) s += x[c];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = val / (float)cols;
    }
    __syncthreads();
    float mean = shared[0];
    __syncthreads();
    float vs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = x[c] - mean;
        vs += d * d;
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0u) shared[wid] = vs;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = rsqrtf(val / (float)cols + eps);
    }
    __syncthreads();
    float rstd = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float nv = (x[c] - mean) * rstd;
        if (has_w) nv *= w[c];
        if (has_b) nv += b[c];
        y[c] = nv;
    }
}

extern "C" __global__ void k_batchnorm_eval_f32(
    const float* inp, const float* scale, const float* shift, float* out,
    uint64_t total, uint64_t channels, uint64_t spatial
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        uint64_t c = (i / spatial) % channels;
        out[i] = fmaf(inp[i], scale[c], shift[c]);
    }
}

extern "C" __global__ void k_softmax_causal_f32(
    float* data, uint32_t rows, uint32_t cols, uint32_t seq_q, uint32_t is_causal
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    float* r = data + (uint64_t)row * cols;
    uint32_t sq = row % seq_q;
    uint32_t limit = (is_causal && (sq + 1u) < cols) ? (sq + 1u) : cols;
    float rmax = -3.402823466e+38f;
    for (uint32_t c = threadIdx.x; c < limit; c += blockDim.x) {
        float v = r[c];
        if (v > rmax) rmax = v;
    }
    rmax = warp_reduce_max(rmax);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = rmax;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : -3.402823466e+38f;
        val = warp_reduce_max(val);
        if (lane == 0u) shared[0] = val;
    }
    __syncthreads();
    float gmax = shared[0];
    __syncthreads();
    float denom = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = (c < limit) ? expf(r[c] - gmax) : 0.0f;
        r[c] = e;
        denom += e;
    }
    denom = warp_reduce_sum(denom);
    if (lane == 0u) shared[wid] = denom;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = 1.0f / val;
    }
    __syncthreads();
    float inv = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        r[c] *= inv;
    }
}

extern "C" __global__ void k_im2col_f32(
    const float* inp, float* col,
    uint32_t c_in, uint32_t h_in, uint32_t w_in,
    uint32_t kh, uint32_t kw,
    int32_t sh, int32_t sw, int32_t ph, int32_t pw, int32_t dh, int32_t dw,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t hw_out = (uint64_t)h_out * w_out;
    uint64_t k_dim = (uint64_t)c_in * kh * kw;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k_dim * hw_out) return;
    uint64_t kr = idx / hw_out;
    uint64_t hw = idx - kr * hw_out;
    uint32_t oh = (uint32_t)(hw / w_out);
    uint32_t ow = (uint32_t)(hw - (uint64_t)oh * w_out);
    uint32_t kx = (uint32_t)(kr % kw);
    uint64_t tmp = kr / kw;
    uint32_t ky = (uint32_t)(tmp % kh);
    uint32_t ic = (uint32_t)(tmp / kh);
    int32_t ih = (int32_t)oh * sh - ph + (int32_t)ky * dh;
    int32_t iw = (int32_t)ow * sw - pw + (int32_t)kx * dw;
    if (ih >= 0 && ih < (int32_t)h_in && iw >= 0 && iw < (int32_t)w_in) {
        col[idx] = inp[((uint64_t)ic * h_in + (uint32_t)ih) * w_in + (uint32_t)iw];
    } else {
        col[idx] = 0.0f;
    }
}

extern "C" __global__ void k_max_pool2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    float best = -3.402823466e+38f;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    for (uint32_t ky = 0u; ky < kh; ++ky) {
        int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)ph;
        if (ih < 0 || ih >= (int32_t)h_in) continue;
        for (uint32_t kx = 0u; kx < kw; ++kx) {
            int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pw;
            if (iw < 0 || iw >= (int32_t)w_in) continue;
            float v = inp[base + (uint64_t)ih * w_in + (uint32_t)iw];
            if (v > best) best = v;
        }
    }
    out[idx] = best;
}

extern "C" __global__ void k_mean_spatial_f32(
    const float* inp, float* out, uint32_t batch_channels, uint32_t spatial
) {
    uint32_t bc = blockIdx.x;
    if (bc >= batch_channels) return;
    const float* src = inp + (uint64_t)bc * spatial;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < spatial; i += blockDim.x) s += src[i];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) out[bc] = val / (float)spatial;
    }
}

extern "C" __global__ void k_sum_last_f32(
    const float* inp, float* out, uint32_t rows, uint32_t cols
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* src = inp + (uint64_t)r * cols;
    float s = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) s += src[c];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) out[r] = val;
    }
}

extern "C" __global__ void k_permute_4d_f32(
    const float* inp, float* out,
    uint64_t total,
    uint32_t od0, uint32_t od1, uint32_t od2, uint32_t od3,
    uint32_t is0, uint32_t is1, uint32_t is2, uint32_t is3
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t t = (uint32_t)idx;
    uint32_t i3 = t % od3; t /= od3;
    uint32_t i2 = t % od2; t /= od2;
    uint32_t i1 = t % od1; t /= od1;
    uint32_t i0 = t;
    uint64_t src_idx = (uint64_t)i0 * is0 + (uint64_t)i1 * is1 + (uint64_t)i2 * is2 + (uint64_t)i3 * is3;
    out[idx] = inp[src_idx];
}

extern "C" __global__ void k_slice_last_f32(
    const float* inp, float* out, uint64_t rows, uint64_t in_cols, uint64_t start, uint64_t out_cols
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * out_cols;
    if (idx < total) {
        uint64_t r = idx / out_cols;
        uint64_t c = idx - r * out_cols;
        out[idx] = inp[r * in_cols + start + c];
    }
}

extern "C" __global__ void k_select_dim1_f32(
    const float* inp, float* out, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t sel_idx
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = d0 * d2;
    if (idx < total) {
        uint64_t i0 = idx / d2;
        uint64_t i2 = idx - i0 * d2;
        out[idx] = inp[(i0 * d1 + sel_idx) * d2 + i2];
    }
}

extern "C" __global__ void k_cat2_last_f32(
    const float* a, const float* b, float* out, uint64_t rows, uint64_t cols_a, uint64_t cols_b
) {
    uint64_t out_cols = cols_a + cols_b;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * out_cols;
    if (idx < total) {
        uint64_t r = idx / out_cols;
        uint64_t c = idx - r * out_cols;
        out[idx] = (c < cols_a) ? a[r * cols_a + c] : b[r * cols_b + (c - cols_a)];
    }
}

extern "C" __global__ void k_expand_kv_gqa_f32(
    const float* inp, float* out, uint32_t batch, uint32_t kv_heads, uint32_t rep, uint32_t seq, uint32_t dim
) {
    uint64_t total = (uint64_t)batch * kv_heads * rep * seq * dim;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t d = (uint32_t)(t % dim); t /= dim;
    uint32_t s = (uint32_t)(t % seq); t /= seq;
    uint32_t r = (uint32_t)(t % rep); t /= rep;
    uint32_t kh = (uint32_t)(t % kv_heads); t /= kv_heads;
    uint32_t b = (uint32_t)t;
    (void)r;
    uint64_t src_idx = (((uint64_t)b * kv_heads + kh) * seq + s) * dim + d;
    out[idx] = inp[src_idx];
}

extern "C" __global__ void k_sigmoid_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f / (1.0f + expf(-inp[i]));
}

extern "C" __global__ void k_tanh_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tanhf(inp[i]);
}

extern "C" __global__ void k_rsqrt_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = rsqrtf(inp[i]);
}

extern "C" __global__ void k_exp_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = expf(inp[i]);
}

extern "C" __global__ void k_pow_scalar_f32(const float* inp, float* out, uint64_t n, float exponent) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = powf(inp[i], exponent);
}

extern "C" __global__ void k_permute5d_f32(
    const float* inp, float* out,
    uint64_t total,
    uint32_t od0, uint32_t od1, uint32_t od2, uint32_t od3, uint32_t od4,
    uint32_t is0, uint32_t is1, uint32_t is2, uint32_t is3, uint32_t is4
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t t = (uint32_t)idx;
    uint32_t i4 = t % od4; t /= od4;
    uint32_t i3 = t % od3; t /= od3;
    uint32_t i2 = t % od2; t /= od2;
    uint32_t i1 = t % od1; t /= od1;
    uint32_t i0 = t;
    uint64_t src_idx = (uint64_t)i0 * is0 + (uint64_t)i1 * is1 + (uint64_t)i2 * is2 + (uint64_t)i3 * is3 + (uint64_t)i4 * is4;
    out[idx] = inp[src_idx];
}

extern "C" __global__ void k_slice_3d_f32(
    const float* inp, float* out,
    uint64_t outer, uint64_t in_dim, uint64_t inner,
    uint64_t start, uint64_t step, uint64_t out_dim
) {
    uint64_t total = outer * out_dim * inner;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t in_off = idx % inner;
    uint64_t tmp = idx / inner;
    uint64_t od = tmp % out_dim;
    uint64_t o_idx = tmp / out_dim;
    uint64_t src_d = start + od * step;
    out[idx] = inp[(o_idx * in_dim + src_d) * inner + in_off];
}

extern "C" __global__ void k_copy_strided_3d_f32(
    const float* src, float* dst,
    uint64_t outer, uint64_t src_dim, uint64_t dst_dim, uint64_t dst_offset, uint64_t inner
) {
    uint64_t total = outer * src_dim * inner;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t in_off = idx % inner;
    uint64_t tmp = idx / inner;
    uint64_t sd = tmp % src_dim;
    uint64_t o_idx = tmp / src_dim;
    dst[(o_idx * dst_dim + dst_offset + sd) * inner + in_off] = src[idx];
}

extern "C" __global__ void k_reduce_axis_f32(
    const float* inp, float* out,
    uint64_t outer, uint64_t axis_len, uint64_t inner, uint32_t is_mean
) {
    uint64_t total = outer * inner;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t o_idx = idx / inner;
    uint64_t in_off = idx - o_idx * inner;
    uint64_t base = o_idx * axis_len * inner + in_off;
    float acc = 0.0f;
    for (uint64_t a = 0u; a < axis_len; ++a) {
        acc += inp[base + a * inner];
    }
    out[idx] = is_mean ? (acc / (float)axis_len) : acc;
}

extern "C" __global__ void k_softmax_masked_f32(
    float* data,
    const float* mask_f,
    const uint8_t* mask_b,
    uint32_t rows, uint32_t cols, uint32_t is_causal,
    uint32_t has_mask, uint32_t mask_is_bool,
    uint32_t batch_idx, uint32_t head_idx,
    uint32_t ms0, uint32_t ms1, uint32_t ms2, uint32_t ms3
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    float* row_ptr = data + (uint64_t)row * cols;
    uint32_t limit = (is_causal && (row + 1u) < cols) ? (row + 1u) : cols;
    uint64_t mask_row_base = (uint64_t)batch_idx * ms0 + (uint64_t)head_idx * ms1 + (uint64_t)row * ms2;
    float rmax = -3.402823466e+38f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float val = -3.402823466e+38f;
        if (c < limit) {
            val = row_ptr[c];
            if (has_mask) {
                uint64_t m_idx = mask_row_base + (uint64_t)c * ms3;
                if (mask_is_bool) {
                    if (mask_b[m_idx] == 0u) val = -3.402823466e+38f;
                } else {
                    val += mask_f[m_idx];
                }
            }
        }
        row_ptr[c] = val;
        if (val > rmax) rmax = val;
    }
    rmax = warp_reduce_max(rmax);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = rmax;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : -3.402823466e+38f;
        val = warp_reduce_max(val);
        if (lane == 0u) shared[0] = val;
    }
    __syncthreads();
    float gmax = shared[0];
    __syncthreads();
    float denom = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float cur = row_ptr[c];
        float e = (cur < -1.0e30f) ? 0.0f : expf(cur - gmax);
        row_ptr[c] = e;
        denom += e;
    }
    denom = warp_reduce_sum(denom);
    if (lane == 0u) shared[wid] = denom;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = (val > 0.0f) ? (1.0f / val) : 0.0f;
    }
    __syncthreads();
    float inv = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        row_ptr[c] *= inv;
    }
}

extern "C" __global__ void k_avg_pool2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    float sum = 0.0f;
    uint32_t count = 0u;
    for (uint32_t ky = 0u; ky < kh; ++ky) {
        int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)ph;
        for (uint32_t kx = 0u; kx < kw; ++kx) {
            int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pw;
            if (ih >= 0 && ih < (int32_t)h_in && iw >= 0 && iw < (int32_t)w_in) {
                sum += inp[base + (uint64_t)ih * w_in + (uint32_t)iw];
            }
            count += 1u;
        }
    }
    out[idx] = count > 0u ? (sum / (float)count) : 0.0f;
}

extern "C" __global__ void k_adaptive_avg_pool2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    uint32_t ih0 = (oh * h_in) / h_out;
    uint32_t ih1 = ((oh + 1u) * h_in + h_out - 1u) / h_out;
    uint32_t iw0 = (ow * w_in) / w_out;
    uint32_t iw1 = ((ow + 1u) * w_in + w_out - 1u) / w_out;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    float sum = 0.0f;
    uint32_t count = 0u;
    for (uint32_t ih = ih0; ih < ih1; ++ih) {
        for (uint32_t iw = iw0; iw < iw1; ++iw) {
            sum += inp[base + (uint64_t)ih * w_in + iw];
            count += 1u;
        }
    }
    out[idx] = count > 0u ? (sum / (float)count) : 0.0f;
}

extern "C" __global__ void k_upsample_nearest2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    uint32_t ih = (uint32_t)((uint64_t)oh * h_in / h_out);
    uint32_t iw = (uint32_t)((uint64_t)ow * w_in / w_out);
    if (ih >= h_in) ih = h_in - 1u;
    if (iw >= w_in) iw = w_in - 1u;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    out[idx] = inp[base + (uint64_t)ih * w_in + iw];
}

extern "C" __global__ void k_upsample_bilinear2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t h_out, uint32_t w_out, uint32_t align_corners
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    float h_real, w_real;
    if (align_corners) {
        h_real = (h_out > 1u) ? ((float)oh * (float)(h_in - 1u) / (float)(h_out - 1u)) : 0.0f;
        w_real = (w_out > 1u) ? ((float)ow * (float)(w_in - 1u) / (float)(w_out - 1u)) : 0.0f;
    } else {
        float h_scale = (float)h_in / (float)h_out;
        float w_scale = (float)w_in / (float)w_out;
        h_real = fmaxf(0.0f, h_scale * ((float)oh + 0.5f) - 0.5f);
        w_real = fmaxf(0.0f, w_scale * ((float)ow + 0.5f) - 0.5f);
    }
    int32_t h0 = (int32_t)floorf(h_real);
    int32_t w0 = (int32_t)floorf(w_real);
    if (h0 < 0) h0 = 0;
    if (w0 < 0) w0 = 0;
    int32_t h1 = (h0 + 1 < (int32_t)h_in) ? (h0 + 1) : ((int32_t)h_in - 1);
    int32_t w1 = (w0 + 1 < (int32_t)w_in) ? (w0 + 1) : ((int32_t)w_in - 1);
    float lh = h_real - (float)h0;
    float lw = w_real - (float)w0;
    if (lh < 0.0f) lh = 0.0f;
    if (lw < 0.0f) lw = 0.0f;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    float v00 = inp[base + (uint64_t)h0 * w_in + (uint32_t)w0];
    float v01 = inp[base + (uint64_t)h0 * w_in + (uint32_t)w1];
    float v10 = inp[base + (uint64_t)h1 * w_in + (uint32_t)w0];
    float v11 = inp[base + (uint64_t)h1 * w_in + (uint32_t)w1];
    float top = v00 + lw * (v01 - v00);
    float bot = v10 + lw * (v11 - v10);
    out[idx] = top + lh * (bot - top);
}

extern "C" __global__ void k_group_norm_f32(
    const float* inp, const float* w, const float* b, float* out,
    uint32_t batch, uint32_t channels, uint32_t spatial, uint32_t groups,
    float eps, uint32_t has_w, uint32_t has_b
) {
    uint32_t bg = blockIdx.x;
    if (bg >= batch * groups) return;
    uint32_t n = bg / groups;
    uint32_t g = bg - n * groups;
    uint32_t c_per_g = channels / groups;
    uint32_t group_elems = c_per_g * spatial;
    const float* x = inp + ((uint64_t)n * channels + (uint64_t)g * c_per_g) * spatial;
    float* y = out + ((uint64_t)n * channels + (uint64_t)g * c_per_g) * spatial;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_elems; i += blockDim.x) s += x[i];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = val / (float)group_elems;
    }
    __syncthreads();
    float mean = shared[0];
    __syncthreads();
    float vs = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        float diff = x[i] - mean;
        vs += diff * diff;
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0u) shared[wid] = vs;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = rsqrtf(val / (float)group_elems + eps);
    }
    __syncthreads();
    float rstd = shared[0];
    for (uint32_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        uint32_t c = g * c_per_g + (i / spatial);
        float nv = (x[i] - mean) * rstd;
        if (has_w) nv *= w[c];
        if (has_b) nv += b[c];
        y[i] = nv;
    }
}

extern "C" __global__ void k_where_f32(
    const uint8_t* cond, const float* a, const float* b, float* out,
    uint64_t n, uint64_t c_len, uint64_t a_len, uint64_t b_len
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint8_t flag = cond[c_len == n ? i : (i % c_len)];
        out[i] = flag ? a[a_len == n ? i : (i % a_len)] : b[b_len == n ? i : (i % b_len)];
    }
}

extern "C" __global__ void k_sdpa_flash_f32(
    const float* q, const float* k, const float* v, float* out,
    uint64_t batch, uint64_t heads, uint64_t kv_heads,
    uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    uint32_t is_causal, float scale
) {
    // 1 block of 64 threads (2 warps) per (b, h, sq) row with online softmax + warp shuffle.
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * heads * seq_q;
    if (gid >= total || kv_heads == 0 || head_dim == 0 || head_dim > 128) return;
    __shared__ float warp_sums[2];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint64_t sq = gid % seq_q;
    uint64_t bh = gid / seq_q;
    uint64_t h = bh % heads;
    uint64_t b = bh / heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = gid * head_dim;
    uint64_t kv_base = (b * kv_heads + kv_h) * seq_k * head_dim;
    uint64_t max_sk = (is_causal != 0u && (sq + 1) < seq_k) ? (sq + 1) : seq_k;

    float q0 = (tid < head_dim) ? q[q_base + tid] : 0.0f;
    float q1 = (tid + 64u < head_dim) ? q[q_base + tid + 64u] : 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float row_max = -3.402823466e+38f;
    float denom = 0.0f;

    for (uint64_t sk = 0; sk < max_sk; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        if (tid < head_dim) dot += q0 * k[k_row + tid];
        if (tid + 64u < head_dim) dot += q1 * k[k_row + tid + 64u];
        dot = warp_reduce_sum(dot);
        if (lane == 0u) warp_sums[wid] = dot;
        __syncthreads();
        float total_dot = warp_sums[0] + warp_sums[1];
        __syncthreads();
        float score = total_dot * scale;
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float p = expf(score - new_max);
        denom = denom * corr + p;
        if (tid < head_dim) o0 = o0 * corr + p * v[k_row + tid];
        if (tid + 64u < head_dim) o1 = o1 * corr + p * v[k_row + tid + 64u];
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    if (tid < head_dim) out[q_base + tid] = o0 * inv;
    if (tid + 64u < head_dim) out[q_base + tid + 64u] = o1 * inv;
}
