// One warp owns a query. Singleton mask axes have stride zero, including omitted
// leading axes. Only K/V gradients are shared across queries and GQA heads.
__device__ __forceinline__ float masked_sdpa_dot(
    const float* a, const float* b, uint64_t width, unsigned lane
) {
    float dot = 0.0f;
    for (uint64_t d = lane; d < width; d += 32) dot += a[d] * b[d];
    for (int delta = 16; delta; delta >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, delta);
    }
    return dot;
}

__global__ void d_sdpa_masked(
    const float* q, const float* k, const float* v, const void* mask,
    const float* dout, float* result, float* dk, float* dv, float* lse,
    uint64_t rows, uint64_t heads, uint64_t kv_heads, uint64_t sq,
    uint64_t sk, uint64_t width, int32_t causal, float scale, int32_t mask_dt,
    uint64_t stride_b, uint64_t stride_h, uint64_t stride_q, uint64_t stride_k
) {
    const uint64_t row = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    const uint64_t batch = row / sq / heads;
    const uint64_t head = row / sq % heads;
    const uint64_t i = row % sq;
    const uint64_t end = causal && i + 1 < sk ? i + 1 : sk;
    const uint64_t mask_base = batch * stride_b + head * stride_h + i * stride_q;
    const uint64_t kv_base = (batch * kv_heads + head / (heads / kv_heads)) * sk * width;
    q += row * width;
    result += row * width;
    if (dout) dout += row * width;
    for (uint64_t d = lane; d < width; d += 32) result[d] = 0.0f;

    // Forward accumulates the weighted V directly. Backward computes the
    // softmax dot product in the first pass and all three gradients in the second.
    float maximum = -3.4028235e38f;
    float denom = 0.0f;
    float weighted_dp = 0.0f;
    const int passes = dout ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
        for (uint64_t j = 0; j < end; ++j) {
            const float m = dev_load_any(mask, mask_base + j * stride_k, mask_dt);
            if (mask_dt == 7 && m == 0.0f) continue;
            const uint64_t off = kv_base + j * width;
            const float score = masked_sdpa_dot(q, k + off, width, lane) * scale
                              + (mask_dt == 7 ? 0.0f : m);
            if (score < -1.0e30f) continue;
            const float dp = dout ? masked_sdpa_dot(dout, v + off, width, lane) : 0.0f;
            if (pass == 0) {
                const float next = fmaxf(maximum, score);
                const float adjust = expf(maximum - next);
                const float weight = expf(score - next);
                maximum = next;
                denom = denom * adjust + weight;
                if (dout) {
                    weighted_dp = weighted_dp * adjust + weight * dp;
                } else {
                    for (uint64_t d = lane; d < width; d += 32) {
                        result[d] = result[d] * adjust + weight * v[off + d];
                    }
                }
            } else {
                const float prob = expf(score - maximum) / denom;
                const float ds = prob * (dp - weighted_dp / denom) * scale;
                for (uint64_t d = lane; d < width; d += 32) {
                    result[d] += ds * k[off + d];
                    atomicAdd(dk + off + d, ds * q[d]);
                    atomicAdd(dv + off + d, prob * dout[d]);
                }
            }
        }
        if (denom == 0.0f) break;
    }
    if (!dout) {
        if (lane == 0 && lse) lse[row] = denom > 0.0f ? maximum + logf(denom) : maximum;
        if (denom > 0.0f) {
            for (uint64_t d = lane; d < width; d += 32) result[d] /= denom;
        }
    }
}
