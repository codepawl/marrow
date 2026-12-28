// Unified GPU-native device-dispatch kernels for F32 (0), F16 (1), and BF16 (2).
// Included inside `extern "C"` in `train_ops.cu` and compiled into `marrow_cuda_train_ops.cubin`.

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding) >> 16);
}

__device__ __forceinline__ float dev_load_f(const void* ptr, uint64_t idx, int32_t dt) {
    if (dt == 0) return ((const float*)ptr)[idx];
    if (dt == 1) return __half2float(((const __half*)ptr)[idx]);
    return dev_bf16_to_f32(((const uint16_t*)ptr)[idx]);
}

__device__ __forceinline__ void dev_store_f(void* ptr, uint64_t idx, float val, int32_t dt) {
    if (dt == 0) ((float*)ptr)[idx] = val;
    else if (dt == 1) ((__half*)ptr)[idx] = __float2half_rn(val);
    else ((uint16_t*)ptr)[idx] = dev_f32_to_bf16(val);
}

__device__ __forceinline__ float dev_load_any(const void* ptr, uint64_t idx, int32_t dt) {
    if (dt == 0) return ((const float*)ptr)[idx];
    if (dt == 1) return __half2float(((const __half*)ptr)[idx]);
    if (dt == 2) return dev_bf16_to_f32(((const uint16_t*)ptr)[idx]);
    if (dt == 3) return (float)((const int64_t*)ptr)[idx];
    if (dt == 4) return (float)((const int32_t*)ptr)[idx];
    if (dt == 5) return (float)((const uint32_t*)ptr)[idx];
    if (dt == 6) return (float)((const uint8_t*)ptr)[idx];
    if (dt == 7) return ((const uint8_t*)ptr)[idx] != 0u ? 1.0f : 0.0f;
    if (dt == 8) return (float)((const double*)ptr)[idx];
    return 0.0f;
}

__device__ __forceinline__ void dev_store_any(void* ptr, uint64_t idx, float val, int32_t dt) {
    if (dt == 0) ((float*)ptr)[idx] = val;
    else if (dt == 1) ((__half*)ptr)[idx] = __float2half_rn(val);
    else if (dt == 2) ((uint16_t*)ptr)[idx] = dev_f32_to_bf16(val);
    else if (dt == 3) ((int64_t*)ptr)[idx] = (int64_t)val;
    else if (dt == 4) ((int32_t*)ptr)[idx] = (int32_t)val;
    else if (dt == 5) ((uint32_t*)ptr)[idx] = (uint32_t)val;
    else if (dt == 6) ((uint8_t*)ptr)[idx] = (uint8_t)val;
    else if (dt == 7) ((uint8_t*)ptr)[idx] = (val != 0.0f) ? 1u : 0u;
    else if (dt == 8) ((double*)ptr)[idx] = (double)val;
}

__device__ __forceinline__ float dev_sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_unary_fwd_f(int32_t op, float x, float p0, float p1) {
    switch (op) {
        case 0: return -x;
        case 1: return fabsf(x);
        case 2: return expf(x);
        case 3: return logf(x);
        case 4: return sqrtf(x);
        case 5: return rsqrtf(x);
        case 6: return sinf(x);
        case 7: return cosf(x);
        case 8: return tanhf(x);
        case 9: return dev_sigmoid_f(x);
        case 10: return x > 0.0f ? x : 0.0f;
        case 11: return fminf(fmaxf(x, 0.0f), 6.0f);
        case 12: return x * dev_sigmoid_f(x);
        case 13: return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
        case 14: {
            float k = 0.7978845608028654f;
            float u = k * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanhf(u));
        }
        case 15: return x > 0.0f ? x : p0 * x;
        case 16: return x > 0.0f ? x : p0 * (expf(x) - 1.0f);
        case 17: return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
        case 18: return fminf(fmaxf((x + 3.0f) * (1.0f / 6.0f), 0.0f), 1.0f);
        case 19: {
            float sp = log1pf(expf(x));
            return x * tanhf(sp);
        }
        case 20: {
            float bx = x * p0;
            return (bx > p1) ? x : ((fmaxf(bx, 0.0f) + log1pf(expf(-fabsf(bx)))) / p0);
        }
        case 21: return powf(x, p0);
        case 22: return x + p0;
        case 23: return x * p0;
        case 24:
        case 31: return fminf(fmaxf(x, p0), p1);
        case 25: return 1.0f / x;
        case 26: return expm1f(x);
        case 27: return log1pf(x);
        case 28: return erff(x);
        case 29: return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case 30: return (x > 0.0f) ? 1.0f : 0.0f;
        default: return x;
    }
}

__device__ __forceinline__ float dev_unary_bwd_f(int32_t op, float g, float x, float y, float p0, float p1) {
    switch (op) {
        case 0: return -g;
        case 1: return (x > 0.0f) ? g : ((x < 0.0f) ? -g : 0.0f);
        case 2: return g * y;
        case 3: return g / x;
        case 4: return 0.5f * g / y;
        case 5: return -0.5f * g * y * y * y;
        case 6: return g * cosf(x);
        case 7: return -g * sinf(x);
        case 8: return g * (1.0f - y * y);
        case 9: return g * y * (1.0f - y);
        case 10: return x > 0.0f ? g : 0.0f;
        case 11: return (x > 0.0f && x < 6.0f) ? g : 0.0f;
        case 12: {
            float sig = dev_sigmoid_f(x);
            return g * sig * (1.0f + x * (1.0f - sig));
        }
        case 13: {
            float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865475244f));
            float pdf = 0.3989422804014327f * expf(-0.5f * x * x);
            return g * (cdf + x * pdf);
        }
        case 14: {
            float k = 0.7978845608028654f;
            float u = k * (x + 0.044715f * x * x * x);
            float t = tanhf(u);
            float du = k * (1.0f + 0.134145f * x * x);
            return g * (0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du);
        }
        case 15: return x > 0.0f ? g : g * p0;
        case 16: return x > 0.0f ? g : g * p0 * expf(x);
        case 17: {
            if (x <= -3.0f) return 0.0f;
            if (x >= 3.0f) return g;
            return g * (2.0f * x + 3.0f) * (1.0f / 6.0f);
        }
        case 18: return (x > -3.0f && x < 3.0f) ? g * (1.0f / 6.0f) : 0.0f;
        case 19: {
            float ex = expf(x);
            float sp = log1pf(ex);
            float t = tanhf(sp);
            float sig = dev_sigmoid_f(x);
            return g * (t + x * (1.0f - t * t) * sig);
        }
        case 20: {
            float bx = x * p0;
            return g * ((bx > p1) ? 1.0f : dev_sigmoid_f(bx));
        }
        case 21: return p0 == 0.0f ? 0.0f : g * p0 * powf(x, p0 - 1.0f);
        case 22: return g;
        case 23: return g * p0;
        case 24: return (x >= p0 && x <= p1) ? g : 0.0f;
        case 31: return (x > p0 && x < p1) ? g : 0.0f;
        case 25: return -g / (x * x);
        case 26: return g * expf(x);
        case 27: return g / (1.0f + x);
        case 28: return g * 1.1283791670955126f * expf(-x * x);
        default: return 0.0f;
    }
}

__device__ __forceinline__ float dev_bin_f(int32_t op, float a, float b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        case 3: return a / b;
        case 4: return fmaxf(a, b);
        case 5: return fminf(a, b);
        case 6: return powf(a, b);
        case 7: return (a == b) ? 1.0f : 0.0f;
        case 8: return (a < b) ? 1.0f : 0.0f;
        case 9: return (a > b) ? 1.0f : 0.0f;
        default: return a + b;
    }
}

__global__ void d_fill_any(void* dst, uint64_t n, float val, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dev_store_any(dst, i, val, dt);
}

__global__ void d_flag_nonfinite(const void* src, unsigned int* flag, uint64_t n, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(dev_load_any(src, i, dt))) {
        atomicExch(flag, 0x3f800000u);
    }
}

__global__ void d_cast_any(const void* src, void* dst, uint64_t n, int32_t src_dt, int32_t dst_dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (src_dt >= 3 && src_dt <= 7 && dst_dt >= 3 && dst_dt <= 7) {
            int64_t value = src_dt == 3 ? ((const int64_t*)src)[i]
                          : src_dt == 4 ? (int64_t)((const int32_t*)src)[i]
                          : src_dt == 5 ? (int64_t)((const uint32_t*)src)[i]
                                        : (int64_t)((const uint8_t*)src)[i];
            if (dst_dt == 3) ((int64_t*)dst)[i] = value;
            else if (dst_dt == 4) ((int32_t*)dst)[i] = (int32_t)value;
            else if (dst_dt == 5) ((uint32_t*)dst)[i] = (uint32_t)value;
            else if (dst_dt == 6) ((uint8_t*)dst)[i] = (uint8_t)value;
            else ((uint8_t*)dst)[i] = value != 0;
            return;
        }
        float v = dev_load_any(src, i, src_dt);
        dev_store_any(dst, i, v, dst_dt);
    }
}

struct DevStridedParams {
    uint64_t numel;
    int64_t rank;
    int64_t off_a;
    int64_t off_b;
    int64_t off_c;
    int64_t shape[8];
    int64_t st_a[8];
    int64_t st_b[8];
    int64_t st_c[8];
};

// Shape-only copies must preserve every bit, including 64-bit indices.
__device__ __forceinline__ void dev_copy_element(const void* src, uint64_t from, void* dst, uint64_t to, int32_t dt) {
    if (dt == 0 || dt == 4 || dt == 5) ((uint32_t*)dst)[to] = ((const uint32_t*)src)[from];
    else if (dt == 1 || dt == 2) ((uint16_t*)dst)[to] = ((const uint16_t*)src)[from];
    else if (dt == 3 || dt == 8) ((uint64_t*)dst)[to] = ((const uint64_t*)src)[from];
    else ((uint8_t*)dst)[to] = ((const uint8_t*)src)[from];
}

__global__ void d_copy_contiguous(const void* src, void* dst, DevStridedParams p, int32_t dt) {
    uint64_t lin = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= p.numel) return;
    int64_t rem = (int64_t)lin;
    int64_t off = p.off_a;
    for (int64_t d = p.rank - 1; d >= 0; --d) {
        int64_t s = p.shape[d];
        int64_t idx = rem % s;
        rem /= s;
        off += idx * p.st_a[d];
    }
    dev_copy_element(src, (uint64_t)off, dst, lin, dt);
}

__global__ void d_unary_fwd(const void* src, void* dst, uint64_t n, int32_t op, float p0, float p1, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = dev_load_f(src, i, dt);
        dev_store_f(dst, i, dev_unary_fwd_f(op, x, p0, p1), dt);
    }
}

__global__ void d_unary_bwd(const void* g, const void* x, const void* y, void* dx, uint64_t n, int32_t op, float p0, float p1, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = dev_load_f(g, i, dt);
        float xv = x ? dev_load_f(x, i, dt) : 0.0f;
        float yv = y ? dev_load_f(y, i, dt) : 0.0f;
        dev_store_f(dx, i, dev_unary_bwd_f(op, gv, xv, yv, p0, p1), dt);
    }
}

__global__ void d_binary_contig(const void* a, const void* b, void* out, uint64_t n, int32_t op, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = dev_load_f(a, i, dt);
        float bv = dev_load_f(b, i, dt);
        dev_store_f(out, i, dev_bin_f(op, av, bv), dt);
    }
}

__global__ void d_binary_bcast(const void* a, const void* b, void* out, DevStridedParams p, int32_t op, int32_t dt) {
    uint64_t lin = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= p.numel) return;
    int64_t rem = (int64_t)lin;
    int64_t ia = p.off_a;
    int64_t ib = p.off_b;
    for (int64_t d = p.rank - 1; d >= 0; --d) {
        int64_t s = p.shape[d];
        int64_t idx = rem % s;
        rem /= s;
        ia += idx * p.st_a[d];
        ib += idx * p.st_b[d];
    }
    float av = dev_load_f(a, (uint64_t)ia, dt);
    float bv = dev_load_f(b, (uint64_t)ib, dt);
    dev_store_f(out, lin, dev_bin_f(op, av, bv), dt);
}

__global__ void d_where_contig(const void* cond, const void* a, const void* b, void* out, uint64_t n, int32_t cond_dt, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float cv = dev_load_any(cond, i, cond_dt);
        float v = (cv != 0.0f) ? dev_load_f(a, i, dt) : dev_load_f(b, i, dt);
        dev_store_f(out, i, v, dt);
    }
}

__global__ void d_where_bcast(const void* cond, const void* a, const void* b, void* out, DevStridedParams p, int32_t cond_dt, int32_t dt) {
    uint64_t lin = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= p.numel) return;
    int64_t rem = (int64_t)lin;
    int64_t ic = p.off_c, ia = p.off_a, ib = p.off_b;
    for (int64_t d = p.rank - 1; d >= 0; --d) {
        int64_t s = p.shape[d];
        int64_t idx = rem % s;
        rem /= s;
        ic += idx * p.st_c[d];
        ia += idx * p.st_a[d];
        ib += idx * p.st_b[d];
    }
    float cv = dev_load_any(cond, (uint64_t)ic, cond_dt);
    float v = (cv != 0.0f) ? dev_load_f(a, (uint64_t)ia, dt) : dev_load_f(b, (uint64_t)ib, dt);
    dev_store_f(out, lin, v, dt);
}

__global__ void d_softmax_axis_f32(const void* inp, void* out, uint64_t outer, uint64_t dim_size, uint64_t inner, int32_t log_mode, int32_t dt) {
    uint64_t row = (uint64_t)blockIdx.x;
    if (row >= outer * inner) return;
    uint64_t o = row / inner;
    uint64_t inn = row % inner;
    uint64_t base = o * dim_size * inner + inn;
    uint32_t tid = threadIdx.x;
    __shared__ float sm[256];

    float lmax = -3.4028235e38f;
    for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
        float v = dev_load_f(inp, base + d * inner, dt);
        if (v > lmax) lmax = v;
    }
    sm[tid] = lmax;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s && sm[tid + s] > sm[tid]) sm[tid] = sm[tid + s];
        __syncthreads();
    }
    float gmax = sm[0];

    float lsum = 0.0f;
    for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
        lsum += expf(dev_load_f(inp, base + d * inner, dt) - gmax);
    }
    sm[tid] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float gsum = sm[0];
    if (log_mode != 0) {
        float log_den = gmax + logf(gsum);
        for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
            dev_store_f(out, base + d * inner, dev_load_f(inp, base + d * inner, dt) - log_den, dt);
        }
    } else {
        float inv = 1.0f / gsum;
        for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
            dev_store_f(out, base + d * inner, expf(dev_load_f(inp, base + d * inner, dt) - gmax) * inv, dt);
        }
    }
}

__global__ void d_softmax_bwd_f32(const void* dy, const void* y, void* dx, uint64_t outer, uint64_t dim_size, uint64_t inner, int32_t dt) {
    uint64_t row = (uint64_t)blockIdx.x;
    if (row >= outer * inner) return;
    uint64_t o = row / inner;
    uint64_t inn = row % inner;
    uint64_t base = o * dim_size * inner + inn;
    uint32_t tid = threadIdx.x;
    __shared__ float sm[256];
    float ldot = 0.0f;
    for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
        uint64_t idx = base + d * inner;
        ldot += dev_load_f(dy, idx, dt) * dev_load_f(y, idx, dt);
    }
    sm[tid] = ldot;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float gdot = sm[0];
    for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
        uint64_t idx = base + d * inner;
        float yv = dev_load_f(y, idx, dt);
        dev_store_f(dx, idx, yv * (dev_load_f(dy, idx, dt) - gdot), dt);
    }
}

// One block handles one label vector. Return the first invalid ID in input
// order so malformed input produces the same error as the CPU backend.
__global__ void d_class_count(const int64_t* ids, int64_t* summary, int64_t size,
                              int64_t classes, int64_t skip, int64_t enabled) {
    __shared__ int64_t counts[256];
    __shared__ int64_t first[256];
    unsigned int t = threadIdx.x;
    int64_t n = 0, invalid = size;
    for (int64_t i = t; i < size; i += blockDim.x) {
        int64_t id = ids[i];
        if (enabled && id == skip) continue;
        if (id < 0 || id >= classes) {
            invalid = i;
            break;
        }
        ++n;
    }
    counts[t] = n;
    first[t] = invalid;
    __syncthreads();
    for (unsigned int d = blockDim.x / 2; d != 0; d >>= 1) {
        if (t < d) {
            counts[t] += counts[t + d];
            if (first[t + d] < first[t]) first[t] = first[t + d];
        }
        __syncthreads();
    }
    if (t == 0) {
        summary[0] = first[0] == size ? counts[0] : -1;
        summary[1] = first[0] == size ? 0 : ids[first[0]];
    }
}

__global__ void d_ce_fwd_bwd_ext(
    const void* logits, const int64_t* targets, void* dlogits, float* loss_out,
    uint64_t rows, uint64_t vocab, int64_t ignore_index, int32_t need_dlogits,
    float label_smoothing, float loss_scale, float valid_count, int32_t dt
) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows) return;
    uint32_t tid = threadIdx.x;
    int64_t tgt = targets[r];
    uint64_t base = r * vocab;
    if (tgt == ignore_index || tgt < 0 || (uint64_t)tgt >= vocab) {
        if (need_dlogits != 0) {
            for (uint64_t c = tid; c < vocab; c += blockDim.x) dev_store_f(dlogits, base + c, 0.0f, dt);
        }
        return;
    }
    __shared__ float sm[256];
    float lmax = -3.4028235e38f;
    for (uint64_t c = tid; c < vocab; c += blockDim.x) {
        float v = dev_load_f(logits, base + c, dt);
        if (v > lmax) lmax = v;
    }
    sm[tid] = lmax;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s && sm[tid + s] > sm[tid]) sm[tid] = sm[tid + s];
        __syncthreads();
    }
    float gmax = sm[0];
    float lsum = 0.0f;
    float lsum_logits = 0.0f;
    for (uint64_t c = tid; c < vocab; c += blockDim.x) {
        float v = dev_load_f(logits, base + c, dt);
        lsum += expf(v - gmax);
        lsum_logits += v;
    }
    sm[tid] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float gsum = sm[0];
    float log_den = gmax + logf(gsum);
    float inv_c = 1.0f / (float)vocab;
    float inv_valid = (valid_count > 0.0f) ? (1.0f / valid_count) : 0.0f;

    if (label_smoothing > 0.0f) {
        sm[tid] = lsum_logits;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) sm[tid] += sm[tid + s];
            __syncthreads();
        }
        if (tid == 0u) {
            float nll = -(dev_load_f(logits, base + (uint64_t)tgt, dt) - log_den);
            float smooth = -(sm[0] * inv_c - log_den);
            atomicAdd(loss_out, ((1.0f - label_smoothing) * nll + label_smoothing * smooth) * inv_valid);
        }
    } else if (tid == 0u) {
        atomicAdd(loss_out, (log_den - dev_load_f(logits, base + (uint64_t)tgt, dt)) * inv_valid);
    }

    if (need_dlogits != 0) {
        float inv_s = 1.0f / gsum;
        float sc = loss_scale * inv_valid;
        for (uint64_t c = tid; c < vocab; c += blockDim.x) {
            float prob = expf(dev_load_f(logits, base + c, dt) - gmax) * inv_s;
            float one_hot = ((int64_t)c == tgt) ? 1.0f : 0.0f;
            float tp = (1.0f - label_smoothing) * one_hot + label_smoothing * inv_c;
            dev_store_f(dlogits, base + c, (prob - tp) * sc, dt);
        }
    }
}

__global__ void d_emb_fwd_i64(const void* w, const int64_t* ids, void* out, uint64_t n_ids, uint64_t dim, uint64_t vocab, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t r = i / dim;
    uint64_t c = i % dim;
    int64_t tok = ids[r];
    float val = (tok >= 0 && (uint64_t)tok < vocab) ? dev_load_f(w, (uint64_t)tok * dim + c, dt) : 0.0f;
    dev_store_f(out, i, val, dt);
}

__global__ void d_emb_bwd_i64(const void* dout, const int64_t* ids, float* dw_f32, uint64_t n_ids, uint64_t dim, uint64_t vocab, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids * dim) return;
    uint64_t r = i / dim;
    uint64_t c = i % dim;
    int64_t tok = ids[r];
    if (tok >= 0 && (uint64_t)tok < vocab) atomicAdd(&dw_f32[(uint64_t)tok * dim + c], dev_load_f(dout, i, dt));
}

__global__ void d_groupnorm_fwd_f32(
    const float* x, const float* w, const float* b, float* y, float* mean_out, float* rstd_out,
    uint64_t batch, uint64_t ch, uint64_t hw, uint64_t groups, int32_t has_w, int32_t has_b, float eps
) {
    uint64_t bg = (uint64_t)blockIdx.x;
    if (bg >= batch * groups) return;
    uint64_t bi = bg / groups;
    uint64_t gi = bg % groups;
    uint64_t cpg = ch / groups;
    uint64_t span = cpg * hw;
    uint64_t base = (bi * ch + gi * cpg) * hw;
    uint32_t tid = threadIdx.x;
    __shared__ float sm[256];

    float ls = 0.0f;
    for (uint64_t k = tid; k < span; k += blockDim.x) ls += x[base + k];
    sm[tid] = ls;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)span;

    float lv = 0.0f;
    for (uint64_t k = tid; k < span; k += blockDim.x) {
        float d = x[base + k] - mean;
        lv += d * d;
    }
    sm[tid] = lv;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float rstd = rsqrtf(sm[0] / (float)span + eps);
    if (tid == 0u) {
        if (mean_out) mean_out[bg] = mean;
        if (rstd_out) rstd_out[bg] = rstd;
    }
    for (uint64_t k = tid; k < span; k += blockDim.x) {
        uint64_t c = gi * cpg + (k / hw);
        float nv = (x[base + k] - mean) * rstd;
        if (has_w) nv *= w[c];
        if (has_b) nv += b[c];
        y[base + k] = nv;
    }
}

__global__ void d_groupnorm_bwd_f32(
    const float* dy, const float* x, const float* w, const float* mean_in, const float* rstd_in,
    float* dx, float* dw, float* db,
    uint64_t batch, uint64_t ch, uint64_t hw, uint64_t groups,
    int32_t has_w, int32_t need_dx, int32_t need_dw, int32_t need_db
) {
    uint64_t bg = (uint64_t)blockIdx.x;
    if (bg >= batch * groups) return;
    uint64_t bi = bg / groups;
    uint64_t gi = bg % groups;
    uint64_t cpg = ch / groups;
    uint64_t span = cpg * hw;
    uint64_t base = (bi * ch + gi * cpg) * hw;
    float mean = mean_in[bg];
    float rstd = rstd_in[bg];
    uint32_t tid = threadIdx.x;
    __shared__ float sm1[256];
    __shared__ float sm2[256];

    float l1 = 0.0f, l2 = 0.0f;
    for (uint64_t k = tid; k < span; k += blockDim.x) {
        uint64_t c = gi * cpg + (k / hw);
        float gval = dy[base + k];
        float xhat = (x[base + k] - mean) * rstd;
        float wc = has_w ? w[c] : 1.0f;
        l1 += gval * wc;
        l2 += gval * wc * xhat;
    }
    sm1[tid] = l1; sm2[tid] = l2;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { sm1[tid] += sm1[tid + s]; sm2[tid] += sm2[tid + s]; }
        __syncthreads();
    }
    float inv_span = 1.0f / (float)span;
    float c1 = sm1[0] * inv_span;
    float c2 = sm2[0] * inv_span;

    if (need_dx && dx) {
        for (uint64_t k = tid; k < span; k += blockDim.x) {
            uint64_t c = gi * cpg + (k / hw);
            float gval = dy[base + k];
            float xhat = (x[base + k] - mean) * rstd;
            float wc = has_w ? w[c] : 1.0f;
            dx[base + k] = (gval * wc - c1 - xhat * c2) * rstd;
        }
    }
    if ((need_dw && dw) || (need_db && db)) {
        for (uint64_t lc = tid; lc < cpg; lc += blockDim.x) {
            uint64_t c = gi * cpg + lc;
            uint64_t cbase = (bi * ch + c) * hw;
            float sdw = 0.0f, sdb = 0.0f;
            for (uint64_t p = 0; p < hw; ++p) {
                float gv = dy[cbase + p];
                sdw += gv * (x[cbase + p] - mean) * rstd;
                sdb += gv;
            }
            if (need_dw && dw) atomicAdd(&dw[c], sdw);
            if (need_db && db) atomicAdd(&db[c], sdb);
        }
    }
}

__global__ void d_rope_offset_f32(
    const void* x, void* y, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim,
    int64_t pos_offset, float theta, int32_t backward, int32_t dt
) {
    uint64_t half = head_dim >> 1;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_rows * half) return;
    uint64_t row = idx / half;
    uint64_t d = idx % half;
    uint64_t pos = (row % seq_len) + (uint64_t)pos_offset;
    float freq = powf(theta, -2.0f * (float)d / (float)head_dim);
    float angle = (float)pos * freq;
    float cs = cosf(angle);
    float sn = sinf(angle);
    if (backward != 0) sn = -sn;
    uint64_t base = row * head_dim;
    float x0 = dev_load_f(x, base + d, dt);
    float x1 = dev_load_f(x, base + d + half, dt);
    dev_store_f(y, base + d, x0 * cs - x1 * sn, dt);
    dev_store_f(y, base + d + half, x0 * sn + x1 * cs, dt);
}

#include "masked_sdpa.inc.cu"

__global__ void d_conv2d_fwd_f32(
    const float* x, const float* w, const float* b, float* y,
    uint64_t batch, uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t co, uint64_t ho, uint64_t wo, uint64_t kh, uint64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw,
    uint64_t groups, int32_t has_b
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * co * ho * wo;
    if (idx >= total) return;
    uint64_t ow = idx % wo;
    uint64_t tmp = idx / wo;
    uint64_t oh = tmp % ho;
    tmp /= ho;
    uint64_t oc = tmp % co;
    uint64_t n = tmp / co;
    uint64_t cipg = ci / groups;
    uint64_t copg = co / groups;
    uint64_t g = oc / copg;
    uint64_t ic0 = g * cipg;
    float acc = (has_b && b) ? b[oc] : 0.0f;
    for (uint64_t icr = 0; icr < cipg; ++icr) {
        uint64_t ic = ic0 + icr;
        for (uint64_t ky = 0; ky < kh; ++ky) {
            int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky * dh;
            if (ih < 0 || ih >= (int64_t)hi) continue;
            for (uint64_t kx = 0; kx < kw; ++kx) {
                int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx * dw;
                if (iw < 0 || iw >= (int64_t)wi) continue;
                acc += x[((n * ci + ic) * hi + (uint64_t)ih) * wi + (uint64_t)iw]
                     * w[((oc * cipg + icr) * kh + ky) * kw + kx];
            }
        }
    }
    y[idx] = acc;
}

__global__ void d_conv2d_bwd_f32(
    const float* dy, const float* x, const float* w, float* dx, float* dwt, float* db,
    uint64_t batch, uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t co, uint64_t ho, uint64_t wo, uint64_t kh, uint64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw,
    uint64_t groups, int32_t need_dx, int32_t need_dw, int32_t need_db
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * co * ho * wo;
    if (idx >= total) return;
    uint64_t ow = idx % wo;
    uint64_t tmp = idx / wo;
    uint64_t oh = tmp % ho;
    tmp /= ho;
    uint64_t oc = tmp % co;
    uint64_t n = tmp / co;
    float g = dy[idx];
    if (need_db && db) atomicAdd(&db[oc], g);
    uint64_t cipg = ci / groups;
    uint64_t copg = co / groups;
    uint64_t gr = oc / copg;
    uint64_t ic0 = gr * cipg;
    for (uint64_t icr = 0; icr < cipg; ++icr) {
        uint64_t ic = ic0 + icr;
        for (uint64_t ky = 0; ky < kh; ++ky) {
            int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky * dh;
            if (ih < 0 || ih >= (int64_t)hi) continue;
            for (uint64_t kx = 0; kx < kw; ++kx) {
                int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx * dw;
                if (iw < 0 || iw >= (int64_t)wi) continue;
                uint64_t xi = ((n * ci + ic) * hi + (uint64_t)ih) * wi + (uint64_t)iw;
                uint64_t wi_idx = ((oc * cipg + icr) * kh + ky) * kw + kx;
                if (need_dx && dx) atomicAdd(&dx[xi], g * w[wi_idx]);
                if (need_dw && dwt) atomicAdd(&dwt[wi_idx], g * x[xi]);
            }
        }
    }
}

__global__ void d_conv_tr2d_fwd_f32(
    const float* x, const float* w, const float* b, float* y,
    uint64_t batch, uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t co, uint64_t ho, uint64_t wo, uint64_t kh, uint64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw,
    uint64_t groups, int32_t has_b
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ci * hi * wi;
    if (idx >= total) return;
    uint64_t iw = idx % wi;
    uint64_t tmp = idx / wi;
    uint64_t ih = tmp % hi;
    tmp /= hi;
    uint64_t ic = tmp % ci;
    uint64_t n = tmp / ci;
    uint64_t cipg = ci / groups;
    uint64_t copg = co / groups;
    uint64_t gr = ic / cipg;
    uint64_t oc0 = gr * copg;
    float xv = x[idx];
    for (uint64_t ocr = 0; ocr < copg; ++ocr) {
        uint64_t oc = oc0 + ocr;
        for (uint64_t ky = 0; ky < kh; ++ky) {
            int64_t oh = (int64_t)ih * sh - ph + (int64_t)ky * dh;
            if (oh < 0 || oh >= (int64_t)ho) continue;
            for (uint64_t kx = 0; kx < kw; ++kx) {
                int64_t ow = (int64_t)iw * sw - pw + (int64_t)kx * dw;
                if (ow < 0 || ow >= (int64_t)wo) continue;
                uint64_t wi_idx = ((ic * copg + ocr) * kh + ky) * kw + kx;
                uint64_t yi = ((n * co + oc) * ho + (uint64_t)oh) * wo + (uint64_t)ow;
                atomicAdd(&y[yi], xv * w[wi_idx]);
            }
        }
    }
    (void)has_b; (void)b;
}

__global__ void d_add_chan_bias_f32(float* y, const float* b, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * hw;
    if (i < total) y[i] += b[(i / hw) % ch];
}

__global__ void d_conv_tr2d_bwd_f32(
    const float* dy, const float* x, const float* w, float* dx, float* dwt, float* db,
    uint64_t batch, uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t co, uint64_t ho, uint64_t wo, uint64_t kh, uint64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw,
    uint64_t groups, int32_t need_dx, int32_t need_dw, int32_t need_db
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ci * hi * wi;
    if (idx >= total) return;
    uint64_t iw = idx % wi;
    uint64_t tmp = idx / wi;
    uint64_t ih = tmp % hi;
    tmp /= hi;
    uint64_t ic = tmp % ci;
    uint64_t n = tmp / ci;
    uint64_t cipg = ci / groups;
    uint64_t copg = co / groups;
    uint64_t gr = ic / cipg;
    uint64_t oc0 = gr * copg;
    float xv = x[idx];
    float dx_acc = 0.0f;
    for (uint64_t ocr = 0; ocr < copg; ++ocr) {
        uint64_t oc = oc0 + ocr;
        for (uint64_t ky = 0; ky < kh; ++ky) {
            int64_t oh = (int64_t)ih * sh - ph + (int64_t)ky * dh;
            if (oh < 0 || oh >= (int64_t)ho) continue;
            for (uint64_t kx = 0; kx < kw; ++kx) {
                int64_t ow = (int64_t)iw * sw - pw + (int64_t)kx * dw;
                if (ow < 0 || ow >= (int64_t)wo) continue;
                uint64_t wi_idx = ((ic * copg + ocr) * kh + ky) * kw + kx;
                uint64_t yi = ((n * co + oc) * ho + (uint64_t)oh) * wo + (uint64_t)ow;
                float g = dy[yi];
                if (need_dx && dx) dx_acc += g * w[wi_idx];
                if (need_dw && dwt) atomicAdd(&dwt[wi_idx], xv * g);
            }
        }
    }
    if (need_dx && dx) dx[idx] = dx_acc;
    (void)need_db; (void)db;
}

__global__ void d_sum_nhw_init_f32(const float* dy, float* db, uint64_t batch, uint64_t ch, uint64_t hw) {
    uint64_t c = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float s = 0.0f;
    for (uint64_t n = 0; n < batch; ++n) {
        uint64_t base = (n * ch + c) * hw;
        for (uint64_t p = 0; p < hw; ++p) s += dy[base + p];
    }
    db[c] = s;
}

__global__ void d_pool2d_fwd_f32(
    const float* x, float* y, int64_t* idx_out,
    int32_t kind, uint64_t batch, uint64_t ch, uint64_t hi, uint64_t wi, uint64_t ho, uint64_t wo,
    uint64_t kh, uint64_t kw, int64_t sh, int64_t sw, int64_t ph, int64_t pw
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * ho * wo;
    if (i >= total) return;
    uint64_t ow = i % wo;
    uint64_t tmp = i / wo;
    uint64_t oh = tmp % ho;
    tmp /= ho;
    uint64_t c = tmp % ch;
    uint64_t n = tmp / ch;
    uint64_t base = (n * ch + c) * hi * wi;
    if (kind == 2) {
        uint64_t h0 = (oh * hi) / ho;
        uint64_t h1 = ((oh + 1u) * hi + ho - 1u) / ho;
        uint64_t w0 = (ow * wi) / wo;
        uint64_t w1 = ((ow + 1u) * wi + wo - 1u) / wo;
        float s = 0.0f;
        uint64_t cnt = 0u;
        for (uint64_t ih = h0; ih < h1; ++ih) {
            for (uint64_t iw = w0; iw < w1; ++iw) {
                s += x[base + ih * wi + iw];
                cnt += 1u;
            }
        }
        y[i] = (cnt > 0u) ? (s / (float)cnt) : 0.0f;
        return;
    }
    if (kind == 0) {
        float best = -3.4028235e38f;
        int64_t best_i = 0;
        for (uint64_t ky = 0; ky < kh; ++ky) {
            int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky;
            if (ih < 0 || ih >= (int64_t)hi) continue;
            for (uint64_t kx = 0; kx < kw; ++kx) {
                int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx;
                if (iw < 0 || iw >= (int64_t)wi) continue;
                int64_t pos = (int64_t)((uint64_t)ih * wi + (uint64_t)iw);
                float v = x[base + (uint64_t)pos];
                if (v > best) { best = v; best_i = pos; }
            }
        }
        y[i] = best;
        if (idx_out) idx_out[i] = best_i;
    } else {
        float s = 0.0f;
        uint64_t cnt = 0u;
        for (uint64_t ky = 0; ky < kh; ++ky) {
            int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky;
            if (ih < 0 || ih >= (int64_t)hi) continue;
            for (uint64_t kx = 0; kx < kw; ++kx) {
                int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx;
                if (iw < 0 || iw >= (int64_t)wi) continue;
                s += x[base + (uint64_t)ih * wi + (uint64_t)iw];
                cnt += 1u;
            }
        }
        y[i] = (cnt > 0u) ? (s / (float)cnt) : 0.0f;
    }
}

__global__ void d_pool2d_bwd_f32(
    const float* dy, const int64_t* idx_in, float* dx,
    int32_t kind, uint64_t batch, uint64_t ch, uint64_t hi, uint64_t wi, uint64_t ho, uint64_t wo,
    uint64_t kh, uint64_t kw, int64_t sh, int64_t sw, int64_t ph, int64_t pw
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * ho * wo;
    if (i >= total) return;
    uint64_t ow = i % wo;
    uint64_t tmp = i / wo;
    uint64_t oh = tmp % ho;
    tmp /= ho;
    uint64_t c = tmp % ch;
    uint64_t n = tmp / ch;
    uint64_t base = (n * ch + c) * hi * wi;
    float g = dy[i];
    if (kind == 0) {
        if (idx_in && (uint64_t)idx_in[i] < hi * wi) {
            atomicAdd(&dx[base + (uint64_t)idx_in[i]], g);
        }
        return;
    }
    if (kind == 2) {
        uint64_t h0 = (oh * hi) / ho;
        uint64_t h1 = ((oh + 1u) * hi + ho - 1u) / ho;
        uint64_t w0 = (ow * wi) / wo;
        uint64_t w1 = ((ow + 1u) * wi + wo - 1u) / wo;
        float cnt = (float)((h1 - h0) * (w1 - w0));
        float share = (cnt > 0.0f) ? (g / cnt) : 0.0f;
        for (uint64_t ih = h0; ih < h1; ++ih) {
            for (uint64_t iw = w0; iw < w1; ++iw) {
                atomicAdd(&dx[base + ih * wi + iw], share);
            }
        }
        return;
    }
    uint64_t cnt = 0u;
    for (uint64_t ky = 0; ky < kh; ++ky) {
        int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky;
        if (ih < 0 || ih >= (int64_t)hi) continue;
        for (uint64_t kx = 0; kx < kw; ++kx) {
            int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx;
            if (iw < 0 || iw >= (int64_t)wi) continue;
            cnt += 1u;
        }
    }
    if (cnt == 0u) return;
    float share = g / (float)cnt;
    for (uint64_t ky = 0; ky < kh; ++ky) {
        int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky;
        if (ih < 0 || ih >= (int64_t)hi) continue;
        for (uint64_t kx = 0; kx < kw; ++kx) {
            int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx;
            if (iw < 0 || iw >= (int64_t)wi) continue;
            atomicAdd(&dx[base + (uint64_t)ih * wi + (uint64_t)iw], share);
        }
    }
}

__global__ void d_upsample2d_fwd_f32(
    const float* x, float* y,
    int32_t kind, uint64_t batch, uint64_t ch, uint64_t hi, uint64_t wi, uint64_t ho, uint64_t wo, int32_t align_corners
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * ho * wo;
    if (i >= total) return;
    uint64_t ow = i % wo;
    uint64_t tmp = i / wo;
    uint64_t oh = tmp % ho;
    tmp /= ho;
    uint64_t c = tmp % ch;
    uint64_t n = tmp / ch;
    uint64_t base = (n * ch + c) * hi * wi;
    if (kind == 0) {
        uint64_t ih = (oh * hi) / ho;
        uint64_t iw = (ow * wi) / wo;
        y[i] = x[base + ih * wi + iw];
        return;
    }
    float fy = (align_corners && ho > 1u)
        ? ((float)oh * (float)(hi - 1u) / (float)(ho - 1u))
        : (fmaxf(0.0f, ((float)oh + 0.5f) * (float)hi / (float)ho - 0.5f));
    float fx = (align_corners && wo > 1u)
        ? ((float)ow * (float)(wi - 1u) / (float)(wo - 1u))
        : (fmaxf(0.0f, ((float)ow + 0.5f) * (float)wi / (float)wo - 0.5f));
    uint64_t y0 = (uint64_t)floorf(fy);
    uint64_t x0 = (uint64_t)floorf(fx);
    uint64_t y1 = (y0 + 1u < hi) ? (y0 + 1u) : (hi - 1u);
    uint64_t x1 = (x0 + 1u < wi) ? (x0 + 1u) : (wi - 1u);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    float v00 = x[base + y0 * wi + x0];
    float v01 = x[base + y0 * wi + x1];
    float v10 = x[base + y1 * wi + x0];
    float v11 = x[base + y1 * wi + x1];
    y[i] = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
}

__global__ void d_upsample2d_bwd_f32(
    const float* dy, float* dx,
    int32_t kind, uint64_t batch, uint64_t ch, uint64_t hi, uint64_t wi, uint64_t ho, uint64_t wo, int32_t align_corners
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * ch * ho * wo;
    if (i >= total) return;
    uint64_t ow = i % wo;
    uint64_t tmp = i / wo;
    uint64_t oh = tmp % ho;
    tmp /= ho;
    uint64_t c = tmp % ch;
    uint64_t n = tmp / ch;
    uint64_t base = (n * ch + c) * hi * wi;
    float g = dy[i];
    if (kind == 0) {
        uint64_t ih = (oh * hi) / ho;
        uint64_t iw = (ow * wi) / wo;
        atomicAdd(&dx[base + ih * wi + iw], g);
        return;
    }
    float fy = (align_corners && ho > 1u)
        ? ((float)oh * (float)(hi - 1u) / (float)(ho - 1u))
        : (fmaxf(0.0f, ((float)oh + 0.5f) * (float)hi / (float)ho - 0.5f));
    float fx = (align_corners && wo > 1u)
        ? ((float)ow * (float)(wi - 1u) / (float)(wo - 1u))
        : (fmaxf(0.0f, ((float)ow + 0.5f) * (float)wi / (float)wo - 0.5f));
    uint64_t y0 = (uint64_t)floorf(fy);
    uint64_t x0 = (uint64_t)floorf(fx);
    uint64_t y1 = (y0 + 1u < hi) ? (y0 + 1u) : (hi - 1u);
    uint64_t x1 = (x0 + 1u < wi) ? (x0 + 1u) : (wi - 1u);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    atomicAdd(&dx[base + y0 * wi + x0], g * (1.0f - wy) * (1.0f - wx));
    atomicAdd(&dx[base + y0 * wi + x1], g * (1.0f - wy) * wx);
    atomicAdd(&dx[base + y1 * wi + x0], g * wy * (1.0f - wx));
    atomicAdd(&dx[base + y1 * wi + x1], g * wy * wx);
}

__global__ void d_reduce_axis_f32(
    const void* inp, void* out, int64_t* idx_out,
    int32_t kind, uint64_t outer, uint64_t dim_size, uint64_t inner, int32_t dt
) {
    uint64_t row = (uint64_t)blockIdx.x;
    uint64_t total = outer * inner;
    if (row >= total) return;
    uint64_t o = row / inner;
    uint64_t inn = row % inner;
    uint64_t base = o * dim_size * inner + inn;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    __shared__ float sm_v[8];
    __shared__ int64_t sm_i[8];

    if (kind == 0 || kind == 1) {
        float s = 0.0f;
        for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
            s += dev_load_f(inp, base + d * inner, dt);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0u) sm_v[warp] = s;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < 8u) ? sm_v[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0u && out) {
                dev_store_f(out, row, (kind == 1 && dim_size > 0u) ? (v / (float)dim_size) : v, dt);
            }
        }
    } else {
        int32_t pick_min = (kind == 3);
        float best = pick_min ? 3.4028235e38f : -3.4028235e38f;
        int64_t bi = 0;
        int32_t has_val = 0;
        for (uint64_t d = tid; d < dim_size; d += blockDim.x) {
            float v = dev_load_f(inp, base + d * inner, dt);
            if (!has_val || (pick_min ? (v < best) : (v > best))) {
                best = v; bi = (int64_t)d; has_val = 1;
            }
        }
        if (!has_val) { best = pick_min ? 3.4028235e38f : -3.4028235e38f; bi = 0; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, off);
            int64_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (pick_min ? (ov < best || (ov == best && oi < bi)) : (ov > best || (ov == best && oi < bi))) {
                best = ov; bi = oi;
            }
        }
        if (lane == 0u) { sm_v[warp] = best; sm_i[warp] = bi; }
        __syncthreads();
        if (warp == 0u) {
            float bv = (lane < 8u) ? sm_v[lane] : (pick_min ? 3.4028235e38f : -3.4028235e38f);
            int64_t bi2 = (lane < 8u) ? sm_i[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int64_t oi = __shfl_down_sync(0xffffffffu, bi2, off);
                if (pick_min ? (ov < bv || (ov == bv && oi < bi2)) : (ov > bv || (ov == bv && oi < bi2))) {
                    bv = ov; bi2 = oi;
                }
            }
            if (lane == 0u) {
                if (out) dev_store_f(out, row, bv, dt);
                if (idx_out) idx_out[row] = bi2;
            }
        }
    }
}

__global__ void d_cat_slice_f32(const void* src, void* dst, uint64_t outer, uint64_t src_d, uint64_t dst_d, uint64_t dst_off, uint64_t inner, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = outer * src_d * inner;
    if (i >= total) return;
    uint64_t inn = i % inner;
    uint64_t tmp = i / inner;
    uint64_t sd = tmp % src_d;
    uint64_t o = tmp / src_d;
    uint64_t di = (o * dst_d + dst_off + sd) * inner + inn;
    dev_copy_element(src, i, dst, di, dt);
}

__global__ void d_slice_copy_typed(const void* src, void* dst, int32_t mode, uint64_t outer,
                                   uint64_t full_d, uint64_t slice_d, int64_t start,
                                   int64_t step, uint64_t inner, int32_t dt) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = outer * slice_d * inner;
    if (i >= total) return;
    uint64_t inn = i % inner;
    uint64_t tmp = i / inner;
    uint64_t sd = tmp % slice_d;
    uint64_t o = tmp / slice_d;
    int64_t fd = start + (int64_t)sd * step;
    if (fd < 0 || fd >= (int64_t)full_d) return;
    uint64_t fi = (o * full_d + (uint64_t)fd) * inner + inn;
    dev_copy_element(src, mode == 0 ? fi : i, dst, mode == 0 ? i : fi, dt);
}

__global__ void d_index_copy_typed(const void* inp, const int64_t* idx, void* out, uint64_t outer, uint64_t inp_d, uint64_t idx_d, uint64_t inner, int32_t dt, int32_t select) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outer * idx_d * inner) return;
    uint64_t row = i / inner;
    int64_t k = idx[select ? row % idx_d : i];
    if (k >= 0 && (uint64_t)k < inp_d) {
        uint64_t src = ((row / idx_d) * inp_d + (uint64_t)k) * inner + i % inner;
        dev_copy_element(inp, src, out, i, dt);
    }
}

__global__ void d_scatter_add_f32(const float* src, const int64_t* idx, float* dst, int32_t mode, uint64_t outer, uint64_t dst_d, uint64_t idx_d, uint64_t inner) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = outer * idx_d * inner;
    if (i >= total) return;
    uint64_t inn = i % inner;
    uint64_t tmp = i / inner;
    uint64_t d = tmp % idx_d;
    uint64_t o = tmp / idx_d;
    int64_t k = (mode == 0) ? idx[i] : idx[d];
    if (k >= 0 && (uint64_t)k < dst_d) atomicAdd(&dst[(o * dst_d + (uint64_t)k) * inner + inn], src[i]);
}

__global__ void d_topk_f32(const float* inp, float* out_v, int64_t* out_i, uint64_t outer, uint64_t dim_size, uint64_t k, uint64_t inner, int32_t largest) {
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = outer * inner;
    if (row >= total) return;
    uint64_t o = row / inner;
    uint64_t inn = row % inner;
    uint64_t base = o * dim_size * inner + inn;
    uint64_t eff_k = (k < dim_size) ? k : dim_size;
    for (uint64_t r = 0; r < eff_k; ++r) {
        float best = largest ? -3.4028235e38f : 3.4028235e38f;
        int64_t bi = -1;
        for (uint64_t d = 0; d < dim_size; ++d) {
            int used = 0;
            for (uint64_t p = 0; p < r; ++p) {
                if (out_i[(o * eff_k + p) * inner + inn] == (int64_t)d) { used = 1; break; }
            }
            if (used) continue;
            float v = inp[base + d * inner];
            if (bi < 0 || (largest ? (v > best) : (v < best))) { best = v; bi = (int64_t)d; }
        }
        uint64_t oi = (o * eff_k + r) * inner + inn;
        out_v[oi] = best;
        out_i[oi] = bi;
    }
}

__global__ void d_adamw_typed(
    void* p, const void* g, float* m, float* v, uint64_t n, int32_t dt,
    int32_t decoupled, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float pv = dev_load_f(p, i, dt);
    float gv = dev_load_f(g, i, dt);
    if (decoupled != 0 && wd != 0.0f) {
        pv *= (1.0f - lr * wd);
    } else if (wd != 0.0f) {
        gv += wd * pv;
    }
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float mh = mi / bc1;
    float vh = vi / bc2;
    pv -= lr * mh / (sqrtf(vh) + eps);
    dev_store_f(p, i, pv, dt);
}

__global__ void d_sgd_typed(
    void* p, const void* g, float* vel, uint64_t n, int32_t dt,
    int32_t has_vel, int32_t nesterov, float lr, float mom, float damp, float wd
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float pv = dev_load_f(p, i, dt);
    float gv = dev_load_f(g, i, dt);
    if (wd != 0.0f) gv += wd * pv;
    if (mom != 0.0f && vel != nullptr) {
        float b = has_vel ? (mom * vel[i] + (1.0f - damp) * gv) : gv;
        vel[i] = b;
        gv = nesterov ? (gv + mom * b) : b;
    }
    pv -= lr * gv;
    dev_store_f(p, i, pv, dt);
}

__global__ void d_norm_sq_f32(const float* x, float* out_sq, uint64_t n) {
    __shared__ float sm[256];
    uint32_t tid = threadIdx.x;
    float ls = 0.0f;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + tid; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        float v = x[i];
        ls += v * v;
    }
    sm[tid] = ls;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0u) atomicAdd(out_sq, sm[0]);
}

__global__ void d_scale_by_inv_sqrt_f32(float* x, const float* norm_sq, uint64_t n, float eps) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv = 1.0f / (sqrtf(norm_sq[0]) + eps);
        x[i] *= inv;
    }
}

__global__ void d_muon_update_typed(void* p, const float* u, uint64_t n, int32_t dt, float lr, float wd, float scale) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float pv = dev_load_f(p, i, dt);
    if (wd != 0.0f) pv *= (1.0f - lr * wd);
    pv -= lr * scale * u[i];
    dev_store_f(p, i, pv, dt);
}

__global__ void d_linear_comb_f32(const float* a, const float* b, float* out, uint64_t n, float sa, float sb) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sa * a[i] + sb * b[i];
}

__device__ __constant__ float D_NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

__global__ void d_dequant_4bit_kernel(
    const uint8_t* packed,
    const float* scales,
    const float* zeros,
    void* out,
    uint64_t rows,
    uint64_t cols,
    uint64_t group_size,
    int32_t is_nf4,
    int32_t out_dt
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (idx >= total) return;
    uint64_t r = idx / cols;
    uint64_t c = idx - r * cols;
    uint64_t g = c / group_size;
    uint64_t groups_per_row = cols / group_size;
    uint64_t s_idx = r * groups_per_row + g;
    uint8_t bv = packed[r * (cols >> 1) + (c >> 1)];
    uint32_t q = ((c & 1u) == 0u) ? (uint32_t)(bv & 0x0Fu) : (uint32_t)(bv >> 4);
    float scale = scales[s_idx];
    float val = is_nf4 ? (D_NF4_LUT[q] * scale) : ((float)q * scale + (zeros ? zeros[s_idx] : 0.0f));
    dev_store_f(out, idx, val, out_dt);
}

__global__ void d_im2col_f32(
    const float* x, float* col,
    uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t ho, uint64_t wo, uint64_t kh, uint64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw
) {
    uint64_t hw_o = ho * wo;
    uint64_t k_dim = ci * kh * kw;
    uint64_t total = k_dim * hw_o;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t col_i = idx % hw_o;
    uint64_t k_i = idx / hw_o;
    uint64_t ow = col_i % wo;
    uint64_t oh = col_i / wo;
    uint64_t kx = k_i % kw;
    uint64_t tmp = k_i / kw;
    uint64_t ky = tmp % kh;
    uint64_t ic = tmp / kh;
    int64_t ih = (int64_t)oh * sh - ph + (int64_t)ky * dh;
    int64_t iw = (int64_t)ow * sw - pw + (int64_t)kx * dw;
    if (ih >= 0 && ih < (int64_t)hi && iw >= 0 && iw < (int64_t)wi) {
        col[idx] = x[(ic * hi + (uint64_t)ih) * wi + (uint64_t)iw];
    } else {
        col[idx] = 0.0f;
    }
}

__global__ void d_col2im_f32(
    const float* col, float* dx,
    uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t ho, uint64_t wo, uint64_t kh, uint64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw
) {
    uint64_t total = ci * hi * wi;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t iw = idx % wi;
    uint64_t tmp = idx / wi;
    uint64_t ih = tmp % hi;
    uint64_t ic = tmp / hi;
    uint64_t hw_o = ho * wo;
    float acc = 0.0f;
    for (uint64_t ky = 0; ky < kh; ++ky) {
        int64_t h_num = (int64_t)ih + ph - (int64_t)ky * dh;
        if (h_num < 0 || (h_num % sh) != 0) continue;
        int64_t oh = h_num / sh;
        if (oh < 0 || oh >= (int64_t)ho) continue;
        for (uint64_t kx = 0; kx < kw; ++kx) {
            int64_t w_num = (int64_t)iw + pw - (int64_t)kx * dw;
            if (w_num < 0 || (w_num % sw) != 0) continue;
            int64_t ow = w_num / sw;
            if (ow < 0 || ow >= (int64_t)wo) continue;
            uint64_t k_i = (ic * kh + ky) * kw + kx;
            acc += col[k_i * hw_o + (uint64_t)oh * wo + (uint64_t)ow];
        }
    }
    dx[idx] = acc;
}
