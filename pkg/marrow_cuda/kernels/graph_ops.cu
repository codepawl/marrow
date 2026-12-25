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
