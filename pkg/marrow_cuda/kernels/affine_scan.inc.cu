// Included inside extern "C" in train_ops.cu. One thread follows one channel in time.
__global__ void d_affine_scan_f32(const float* decay, const float* drive, float* state,
                                  uint64_t lanes, uint64_t time, uint64_t width, uint64_t stride) {
    const uint64_t lane = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    const uint64_t start = (lane / width) * time;
    const uint64_t col = lane % width;
    uint64_t i = start * width + col;
    uint64_t k = start * stride + (stride == 1 ? 0 : col);
    float s = drive[i];
    state[i] = s;
    for (uint64_t t = 1; t < time; ++t) {
        i += width;
        k += stride;
        s = fmaf(decay[k], s, drive[i]);
        state[i] = s;
    }
}

// Reverse time gives d_drive[t] = grad[t] + decay[t+1] * d_drive[t+1].
// For a shared decay, reduce d_drive[t] * state[t-1] over channels in a second pass.
__global__ void d_affine_scan_bwd_f32(const float* decay, const float* state, const float* grad,
                                      float* da, float* db, uint64_t lanes, uint64_t time,
                                      uint64_t width, uint64_t stride) {
    const uint64_t lane = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    const uint64_t end = (lane / width + 1) * time;
    const uint64_t col = lane % width;
    uint64_t i = end * width + col;
    uint64_t k = end * stride + (stride == 1 ? 0 : col);
    float carry = 0.0f;
    for (uint64_t t = time; t > 0; --t) {
        i -= width;
        k -= stride;
        const float g = grad[i] + carry;
        db[i] = g;
        if (stride == width) da[k] = t == 1 ? 0.0f : g * state[i - width];
        if (t > 1) carry = g * decay[k];
    }
}

// A warp owns one (batch, time) pair. Fixed reduction order avoids atomic contention.
__global__ void d_affine_scan_reduce_f32(const float* state, const float* db, float* da,
                                         uint64_t rows, uint64_t time, uint64_t width) {
    const uint64_t row = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x & 31;
    float sum = 0.0f;
    if (row % time) {
        for (uint64_t c = lane; c < width; c += 32) {
            const uint64_t i = row * width + c;
            sum = fmaf(db[i], state[i - width], sum);
        }
        for (unsigned s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
    }
    if (lane == 0) da[row] = sum;
}
