// SPDX-License-Identifier: MIT
// Native marrow CUDA kernels for hybrid Gated DeltaNet + partial-RoPE gated attention + q8_0 KV.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>

__device__ __forceinline__ float mh_warp_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

extern "C" __global__ void h_embed_f32(
    const int32_t* __restrict__ ids,
    const float* __restrict__ table,
    float* __restrict__ out,
    int32_t n_toks, int32_t hidden, int32_t vocab
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)n_toks * (size_t)hidden;
    if (idx >= total) return;
    const size_t row = idx / (size_t)hidden;
    const size_t col = idx % (size_t)hidden;
    const int32_t id = ids[row];
    out[idx] = (id >= 0 && id < vocab) ? table[(size_t)id * (size_t)hidden + col] : 0.0f;
}

extern "C" __global__ void h_add_inplace_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    int64_t n
) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if ((int64_t)i < n) y[i] += x[i];
}

extern "C" __global__ void h_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t m, int32_t cols, float eps, int32_t unit_offset
) {
    __shared__ float s_sum[8];
    const int row = (int)blockIdx.x;
    if (row >= m) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + (size_t)row * (size_t)cols;
    float* orow = out + (size_t)row * (size_t)cols;
    float sq = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    sq = mh_warp_sum(sq);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = mh_warp_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)cols + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int c = tid; c < cols; c += 256) {
        const float wv = unit_offset ? (1.0f + w[c]) : w[c];
        orow[c] = xr[c] * inv * wv;
    }
}

extern "C" __global__ void h_rms_head_f32(
    float* __restrict__ x,
    const float* __restrict__ w,
    int32_t total_heads, int32_t head_dim, float eps, int32_t unit_offset
) {
    __shared__ float s_sum[8];
    const int h = (int)blockIdx.x;
    if (h >= total_heads) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = (int)blockDim.x >> 5;
    float* xr = x + (size_t)h * (size_t)head_dim;
    float sq = 0.0f;
    for (int c = tid; c < head_dim; c += (int)blockDim.x) {
        const float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    sq = mh_warp_sum(sq);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < n_warps; ++k) tot += s_sum[k];
    const float inv = rsqrtf(tot / (float)head_dim + eps);
    for (int c = tid; c < head_dim; c += (int)blockDim.x) {
        const float wv = unit_offset ? (1.0f + w[c]) : w[c];
        xr[c] = xr[c] * inv * wv;
    }
}

extern "C" __global__ void h_split_q_gate(
    const float* __restrict__ q_raw,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int32_t m, int32_t heads, int32_t d
) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)m * (size_t)heads * (size_t)d;
    if (i >= total) return;
    const size_t j = i % (size_t)d;
    const size_t row_head = i / (size_t)d;
    const size_t src = row_head * (size_t)(2 * d);
    q_out[i] = q_raw[src + j];
    gate_out[i] = q_raw[src + (size_t)d + j];
}

extern "C" __global__ void h_partial_rope(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ rope,
    int32_t m, int32_t base_pos, int32_t heads, int32_t d, int32_t rotary_dim
) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)m * (size_t)heads * (size_t)d;
    if (i >= total) return;
    const int32_t j = (int32_t)(i % (size_t)d);
    if (j >= rotary_dim) {
        out[i] = in[i];
        return;
    }
    const size_t row = i / ((size_t)heads * (size_t)d);
    const size_t pos = (size_t)base_pos + row;
    const int32_t half = rotary_dim >> 1;
    const int64_t shift = (j < half) ? (int64_t)half : -(int64_t)half;
    const int32_t jh = (j < half) ? j : (j - half);
    const float cv = rope[pos * (size_t)rotary_dim + (size_t)jh];
    const float sv = rope[pos * (size_t)rotary_dim + (size_t)(jh + half)] * (shift > 0 ? -1.0f : 1.0f);
    out[i] = cv * in[i] + sv * in[(int64_t)i + shift];
}

extern "C" __global__ void h_kv_write_q8(
    const float* __restrict__ k_rot,
    const float* __restrict__ v_in,
    int8_t* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ k_scales,
    int8_t* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ v_scales,
    int32_t m, int32_t base_pos, int32_t max_time, int32_t kv_heads, int32_t d
) {
    const int groups_per_head = d >> 5;
    if (groups_per_head <= 0) return;
    const int warp = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    const int total_warps = m * kv_heads * groups_per_head;
    if (warp >= total_warps) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int group_idx = warp % groups_per_head;
    const int head = (warp / groups_per_head) % kv_heads;
    const int row = warp / (kv_heads * groups_per_head);
    const int j = group_idx * 32 + lane;
    const int pos = base_pos + row;
    const size_t src = ((size_t)row * (size_t)kv_heads + (size_t)head) * (size_t)d + (size_t)j;
    const float kv = k_rot[src];
    const float vv = v_in[src];
    float k_max = fabsf(kv);
    float v_max = fabsf(vv);
    int k_bad = isfinite(kv) ? 0 : 1;
    int v_bad = isfinite(vv) ? 0 : 1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_max = fmaxf(k_max, __shfl_xor_sync(0xffffffffu, k_max, off));
        v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffffu, v_max, off));
        k_bad |= __shfl_xor_sync(0xffffffffu, k_bad, off);
        v_bad |= __shfl_xor_sync(0xffffffffu, v_bad, off);
    }
    const float ks = (!k_bad && k_max > 0.0f) ? (k_max / 127.0f) : 0.0f;
    const float vs = (!v_bad && v_max > 0.0f) ? (v_max / 127.0f) : 0.0f;
    const float ki = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    const float vi = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
    int qk = k_bad ? 0 : __float2int_rn(kv * ki);
    int qv = v_bad ? 0 : __float2int_rn(vv * vi);
    qk = (qk < -127) ? -127 : ((qk > 127) ? 127 : qk);
    qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
    const size_t dst = ((size_t)head * (size_t)max_time + (size_t)pos) * (size_t)d + (size_t)j;
    k_cache[dst] = (int8_t)qk;
    v_cache[dst] = (int8_t)qv;
    if (lane == 0) {
        const size_t sd = ((size_t)head * (size_t)max_time + (size_t)pos) * (size_t)groups_per_head + (size_t)group_idx;
        k_scales[sd] = __float2bfloat16_rn(k_bad ? NAN : ks);
        v_scales[sd] = __float2bfloat16_rn(v_bad ? NAN : vs);
    }
}

extern "C" __global__ void h_kv_attn_gated_q8_vec256(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ k_scales,
    const int8_t* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ v_scales,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int32_t base_pos, int32_t max_time, int32_t heads, int32_t kv_heads
) {
    constexpr int D = 256;
    constexpr int STRIDE = 260; // +4 float pad avoids 8-way shared memory bank conflicts
    constexpr int GROUPS = 8;
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8 * STRIDE];

    const int q_row = (int)blockIdx.x;
    const int head = (int)blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int end = base_pos + q_row + 1;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int group = lane >> 2;
    const float scale = 0.0625f;

    const float4* q4 = reinterpret_cast<const float4*>(q + ((size_t)q_row * (size_t)heads + (size_t)head) * D);
    const float4 q0r = __ldg(q4 + lane * 2);
    const float4 q1r = __ldg(q4 + lane * 2 + 1);
    const float q0 = q0r.x * scale, q1 = q0r.y * scale, q2 = q0r.z * scale, q3 = q0r.w * scale;
    const float q4v = q1r.x * scale, q5 = q1r.y * scale, q6 = q1r.z * scale, q7 = q1r.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int2* k_base = reinterpret_cast<const int2*>(k_cache + (size_t)kv_head * (size_t)max_time * D);
    const __nv_bfloat16* ks_base = k_scales + (size_t)kv_head * (size_t)max_time * GROUPS;
    const int2* v_base = reinterpret_cast<const int2*>(v_cache + (size_t)kv_head * (size_t)max_time * D);
    const __nv_bfloat16* vs_base = v_scales + (size_t)kv_head * (size_t)max_time * GROUPS;

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    for (int kp = warp; kp < end; kp += 8) {
        const int2 kv = __ldg(k_base + (size_t)kp * 32u + lane);
        const float ks = __bfloat162float(__ldg(ks_base + (size_t)kp * GROUPS + group));
        const int kx = kv.x, ky = kv.y;
        float dot = fmaf(q0, (float)(int8_t)(kx & 0xFF),
                    fmaf(q1, (float)(int8_t)((kx >> 8) & 0xFF),
                    fmaf(q2, (float)(int8_t)((kx >> 16) & 0xFF),
                         q3 * (float)(int8_t)(kx >> 24))));
        dot = fmaf(q4v, (float)(int8_t)(ky & 0xFF),
              fmaf(q5, (float)(int8_t)((ky >> 8) & 0xFF),
              fmaf(q6, (float)(int8_t)((ky >> 16) & 0xFF),
              fmaf(q7, (float)(int8_t)(ky >> 24), dot))));
        dot = mh_warp_sum(dot * ks);
        const float next_max = fmaxf(max_score, dot);
        const float alpha = (sum_exp > 0.0f) ? __expf(max_score - next_max) : 0.0f;
        const float weight = __expf(dot - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const int2 vv = __ldg(v_base + (size_t)kp * 32u + lane);
        const float wv = weight * __bfloat162float(__ldg(vs_base + (size_t)kp * GROUPS + group));
        const int vx = vv.x, vy = vv.y;
        a0 = fmaf(wv, (float)(int8_t)(vx & 0xFF), a0 * alpha);
        a1 = fmaf(wv, (float)(int8_t)((vx >> 8) & 0xFF), a1 * alpha);
        a2 = fmaf(wv, (float)(int8_t)((vx >> 16) & 0xFF), a2 * alpha);
        a3 = fmaf(wv, (float)(int8_t)(vx >> 24), a3 * alpha);
        a4 = fmaf(wv, (float)(int8_t)(vy & 0xFF), a4 * alpha);
        a5 = fmaf(wv, (float)(int8_t)((vy >> 8) & 0xFF), a5 * alpha);
        a6 = fmaf(wv, (float)(int8_t)((vy >> 16) & 0xFF), a6 * alpha);
        a7 = fmaf(wv, (float)(int8_t)(vy >> 24), a7 * alpha);
    }
    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    float4* s_acc4 = reinterpret_cast<float4*>(s_acc + warp * STRIDE);
    s_acc4[lane * 2] = make_float4(a0, a1, a2, a3);
    s_acc4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    __syncthreads();
    if (warp == 0) {
        float gmax = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_sum[w] > 0.0f) gmax = fmaxf(gmax, s_max[w]);
        float gsum = 0.0f;
        float fac[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            fac[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - gmax) : 0.0f;
            gsum += s_sum[w] * fac[w];
        }
        const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        float4 m0 = make_float4(0, 0, 0, 0), m1 = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f = fac[w];
            if (f != 0.0f) {
                const float4* wa = reinterpret_cast<const float4*>(s_acc + w * STRIDE);
                const float4 v0 = wa[lane * 2], v1 = wa[lane * 2 + 1];
                m0.x = fmaf(v0.x, f, m0.x); m0.y = fmaf(v0.y, f, m0.y);
                m0.z = fmaf(v0.z, f, m0.z); m0.w = fmaf(v0.w, f, m0.w);
                m1.x = fmaf(v1.x, f, m1.x); m1.y = fmaf(v1.y, f, m1.y);
                m1.z = fmaf(v1.z, f, m1.z); m1.w = fmaf(v1.w, f, m1.w);
            }
        }
        float4* out4 = reinterpret_cast<float4*>(out + ((size_t)q_row * (size_t)heads + (size_t)head) * D);
        const float4* g4 = reinterpret_cast<const float4*>(gate + ((size_t)q_row * (size_t)heads + (size_t)head) * D);
        const float4 g0 = __ldg(g4 + lane * 2), g1 = __ldg(g4 + lane * 2 + 1);
        out4[lane * 2] = make_float4(
            m0.x * inv / (1.0f + __expf(-g0.x)),
            m0.y * inv / (1.0f + __expf(-g0.y)),
            m0.z * inv / (1.0f + __expf(-g0.z)),
            m0.w * inv / (1.0f + __expf(-g0.w)));
        out4[lane * 2 + 1] = make_float4(
            m1.x * inv / (1.0f + __expf(-g1.x)),
            m1.y * inv / (1.0f + __expf(-g1.y)),
            m1.z * inv / (1.0f + __expf(-g1.z)),
            m1.w * inv / (1.0f + __expf(-g1.w)));
    }
}

extern "C" __global__ void h_causal_conv1d_silu_f32(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ state,
    float* __restrict__ out,
    int32_t m, int32_t conv_dim
) {
    const int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (ch >= conv_dim) return;
    float s0 = state[(size_t)ch * 3 + 0];
    float s1 = state[(size_t)ch * 3 + 1];
    float s2 = state[(size_t)ch * 3 + 2];
    const float w0 = weight[(size_t)ch * 4 + 0];
    const float w1 = weight[(size_t)ch * 4 + 1];
    const float w2 = weight[(size_t)ch * 4 + 2];
    const float w3 = weight[(size_t)ch * 4 + 3];
    for (int t = 0; t < m; ++t) {
        const size_t off = (size_t)t * (size_t)conv_dim + (size_t)ch;
        const float cur = in[off];
        const float cv = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        out[off] = cv / (1.0f + __expf(-cv));
        s0 = s1; s1 = s2; s2 = cur;
    }
    state[(size_t)ch * 3 + 0] = s0;
    state[(size_t)ch * 3 + 1] = s1;
    state[(size_t)ch * 3 + 2] = s2;
}

extern "C" __global__ void h_gated_delta_net_seq_f32(
    const float* __restrict__ qkv_act,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    int32_t m, int32_t num_k_heads, int32_t num_v_heads,
    int32_t head_k_dim, int32_t head_v_dim
) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_k_dim;
    float* s_rq = smem + 2 * head_k_dim;
    float* s_rk = s_rq + 32;

    const int hv = (int)blockIdx.x;
    const int j = (int)threadIdx.x;
    if (hv >= num_v_heads) return;
    const bool active = (j < head_v_dim);
    const int hk = hv / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * head_k_dim;
    const int val_dim = num_v_heads * head_v_dim;
    const int conv_dim = 2 * key_dim + val_dim;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const float q_dim_scale = rsqrtf((float)head_k_dim);
    const float neg_exp_a = -expf(a_log[hv]);
    const float bias_h = dt_bias[hv];
    float* sh = state + (size_t)hv * (size_t)head_k_dim * (size_t)head_v_dim + (size_t)j;

    for (int t = 0; t < m; ++t) {
        const float* row = qkv_act + (size_t)t * (size_t)conv_dim;
        const float* qp = row + (size_t)hk * (size_t)head_k_dim;
        const float* kp = row + key_dim + (size_t)hk * (size_t)head_k_dim;
        const float vv = active ? row[2 * key_dim + (size_t)hv * (size_t)head_v_dim + (size_t)j] : 0.0f;
        float qsq = 0.0f, ksq = 0.0f;
        if (active) {
            for (int i = j; i < head_k_dim; i += head_v_dim) {
                const float qv = qp[i], kv = kp[i];
                s_q[i] = qv; s_k[i] = kv;
                qsq = fmaf(qv, qv, qsq); ksq = fmaf(kv, kv, ksq);
            }
        }
        qsq = mh_warp_sum(qsq); ksq = mh_warp_sum(ksq);
        if (lane == 0 && warp < 32) { s_rq[warp] = qsq; s_rk[warp] = ksq; }
        __syncthreads();
        float tq = 0.0f, tk = 0.0f;
        for (int w = 0; w < n_warps && w < 32; ++w) { tq += s_rq[w]; tk += s_rk[w]; }
        const float qs = rsqrtf(tq + 1e-6f) * q_dim_scale;
        const float ks = rsqrtf(tk + 1e-6f);
        if (active) {
            for (int i = j; i < head_k_dim; i += head_v_dim) { s_q[i] *= qs; s_k[i] *= ks; }
        }
        __syncthreads();
        if (active) {
            const float av = a_in[(size_t)t * (size_t)num_v_heads + (size_t)hv] + bias_h;
            const float sp = (av > 20.0f) ? av : log1pf(expf(av));
            const float decay = expf(neg_exp_a * sp);
            const float beta = 1.0f / (1.0f + expf(-b_in[(size_t)t * (size_t)num_v_heads + (size_t)hv]));
            float kv_mem = 0.0f;
            for (int i = 0; i < head_k_dim; ++i) {
                const float sv = sh[(size_t)i * (size_t)head_v_dim] * decay;
                sh[(size_t)i * (size_t)head_v_dim] = sv;
                kv_mem = fmaf(sv, s_k[i], kv_mem);
            }
            const float delta = (vv - kv_mem) * beta;
            float acc = 0.0f;
            for (int i = 0; i < head_k_dim; ++i) {
                const float sv = fmaf(s_k[i], delta, sh[(size_t)i * (size_t)head_v_dim]);
                sh[(size_t)i * (size_t)head_v_dim] = sv;
                acc = fmaf(sv, s_q[i], acc);
            }
            out[((size_t)t * (size_t)num_v_heads + (size_t)hv) * (size_t)head_v_dim + (size_t)j] = acc;
        }
        __syncthreads();
    }
}

extern "C" __global__ void h_rms_norm_gated_permute_f32(
    const float* x,
    const float* __restrict__ z,
    const float* __restrict__ w,
    float* out,
    int32_t num_v_heads, int32_t head_v_dim, float eps, int32_t perm_k_heads
) {
    __shared__ float s_sum[32];
    const int row = (int)blockIdx.x;
    const int hv = (int)blockIdx.y;
    const int j = (int)threadIdx.x;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int n_warps = ((int)blockDim.x + 31) >> 5;
    const size_t base = ((size_t)row * (size_t)num_v_heads + (size_t)hv) * (size_t)head_v_dim;
    const float val = (j < head_v_dim) ? x[base + j] : 0.0f;
    float sq = mh_warp_sum(val * val);
    if (lane == 0 && warp < 32) s_sum[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < n_warps && k < 32; ++k) tot += s_sum[k];
    const float inv = rsqrtf(tot / (float)head_v_dim + eps);
    if (j < head_v_dim) {
        int dst_hv = hv;
        if (perm_k_heads > 0 && num_v_heads > perm_k_heads && (num_v_heads % perm_k_heads) == 0) {
            const int ratio = num_v_heads / perm_k_heads;
            dst_hv = (hv % ratio) * perm_k_heads + (hv / ratio);
        }
        const size_t dst_base = ((size_t)row * (size_t)num_v_heads + (size_t)dst_hv) * (size_t)head_v_dim;
        const float g = z[base + j];
        out[dst_base + j] = val * inv * w[j] * (g / (1.0f + __expf(-g)));
    }
}

extern "C" __global__ void h_gemv_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    const int row = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    const int t = (int)blockIdx.y;
    if (row >= rows || t >= m) return;
    const int lane = (int)(threadIdx.x & 31u);
    const float* wr = w + (size_t)row * (size_t)cols;
    const float* xr = x + (size_t)t * (size_t)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc = fmaf(wr[c], xr[c], acc);
    acc = mh_warp_sum(acc);
    if (lane == 0) y[(size_t)t * (size_t)rows + (size_t)row] = acc;
}

extern "C" __global__ void h_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_id,
    int32_t n
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = (int)threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_idx[0];
}

extern "C" __global__ void h_argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int32_t n
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = (int)threadIdx.x;
    const int bid = (int)blockIdx.x;
    const int stride_total = (int)gridDim.x * 256;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = bid * 256 + tid; i < n; i += stride_total) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial_vals[bid] = s_val[0];
        partial_ids[bid] = s_idx[0];
    }
}

extern "C" __global__ void h_argmax_stage2_f32(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_id,
    int32_t n_parts
) {
    __shared__ float s_val[128];
    __shared__ int32_t s_idx[128];
    const int tid = (int)threadIdx.x;
    float best_v = (tid < n_parts) ? partial_vals[tid] : -FLT_MAX;
    int32_t best_i = (tid < n_parts) ? partial_ids[tid] : 0;
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_idx[0];
}

__device__ __forceinline__ void mh_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63u; m = q[j + 4] & 63u; }
    else { d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Direct Q4_K token embedding lookup (saves 3.50 GB VRAM on Qwen3.5-9B vs F32 table).
extern "C" __global__ void h_embed_q4_k(
    const int32_t* __restrict__ ids,
    const uint8_t* __restrict__ table_q4k,
    float* __restrict__ out,
    int32_t n_toks, int32_t hidden, int32_t vocab
) {
    const int tok_idx = (int)blockIdx.y;
    const int blk_in_row = (int)blockIdx.x;
    const int lane = (int)(threadIdx.x & 31u);
    const int num_blocks = hidden >> 8;
    if (tok_idx >= n_toks || blk_in_row >= num_blocks) return;
    const int32_t id = ids[tok_idx];
    float* dst = out + ((size_t)tok_idx * (size_t)num_blocks + (size_t)blk_in_row) * 256u;
    if (id < 0 || id >= vocab) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            dst[g * 64 + lane] = 0.0f;
            dst[g * 64 + 32 + lane] = 0.0f;
        }
        return;
    }
    const uint8_t* blk = table_q4k + ((size_t)id * (size_t)num_blocks + (size_t)blk_in_row) * 144u;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
    __half2_raw dm_raw;
    dm_raw.x = (unsigned short)(hdr.x & 0xFFFFu);
    dm_raw.y = (unsigned short)(hdr.x >> 16);
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(&hdr) + 4;
    const uint8_t* quants = blk + 16;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t s1 = 0, m1 = 0, s2 = 0, m2 = 0;
        mh_get_scale_min_k4(g * 2, scales, s1, m1);
        mh_get_scale_min_k4(g * 2 + 1, scales, s2, m2);
        const uint8_t qb = __ldg(quants + g * 32 + lane);
        dst[g * 64 + lane] = fmaf(dm.x * (float)s1, (float)(qb & 0x0Fu), -dm.y * (float)m1);
        dst[g * 64 + 32 + lane] = fmaf(dm.x * (float)s2, (float)(qb >> 4), -dm.y * (float)m2);
    }
}

// Vectorized FP16-weight GEMV (uint4 when cols % 8 == 0 and aligned; safe scalar fallback otherwise).
extern "C" __global__ void h_gemv_f16w_f32(
    const __half* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t m, int32_t rows, int32_t cols
) {
    const int row = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    const int t = (int)blockIdx.y;
    if (row >= rows || t >= m) return;
    const int lane = (int)(threadIdx.x & 31u);
    const __half* w_row = w + (size_t)row * (size_t)cols;
    const float* x_row = x + (size_t)t * (size_t)cols;
    float acc = 0.0f;
    if ((cols & 7) == 0 && ((((uintptr_t)w_row | (uintptr_t)x_row) & 15u) == 0u)) {
        const int k8 = cols >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (int i = lane; i < k8; i += 32) {
            const uint4 raw = __ldcs(w8 + i);
            const float4 x0 = __ldg(x4 + i * 2);
            const float4 x1 = __ldg(x4 + i * 2 + 1);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            acc = fmaf(a.x, x0.x, fmaf(a.y, x0.y, fmaf(b.x, x0.z, fmaf(b.y, x0.w, acc))));
            acc = fmaf(c.x, x1.x, fmaf(c.y, x1.y, fmaf(d.x, x1.z, fmaf(d.y, x1.w, acc))));
        }
    } else {
        for (int i = lane; i < cols; i += 32) {
            acc = fmaf(__half2float(__ldcs(w_row + i)), __ldg(x_row + i), acc);
        }
    }
    acc = mh_warp_sum(acc);
    if (lane == 0) y[(size_t)t * (size_t)rows + (size_t)row] = acc;
}

// Register-resident multi-token Gated DeltaNet for prefill (kd == vd == 128).
// Loads state[hv, :, j] ONCE into registers across all m tokens, writes ONCE at the end.
// Grid: (num_v_heads, 4), Block: 128 threads (4 warps x 32 lanes).
extern "C" __global__ void __launch_bounds__(128, 4) h_gated_delta_net_seq_kd128_opt(
    const float* __restrict__ qkv_act,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    int32_t m, int32_t num_k_heads, int32_t num_v_heads
) {
    __shared__ float s_q[128], s_k[128], s_rq[4], s_rk[4], s_kvp[128], s_accp[128];
    const int hv = (int)blockIdx.x;
    const int j_tile = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j = j_tile * 32 + lane;
    const int hk = hv / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const int conv_dim = 2 * key_dim + val_dim;
    const float q_dim_scale = rsqrtf(128.0f);
    const float neg_exp_a = -expf(__ldg(a_log + hv));
    const float bias_h = __ldg(dt_bias + hv);
    const int ist = warp * 32;

    float* sc = state + (size_t)hv * 16384u + (size_t)j;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = sc[(size_t)(ist + r) * 128u];
    }

    for (int t = 0; t < m; ++t) {
        const float* row = qkv_act + (size_t)t * (size_t)conv_dim;
        const float qv = __ldg(row + (size_t)hk * 128u + tid);
        const float kv = __ldg(row + (size_t)key_dim + (size_t)hk * 128u + tid);
        float qsq = mh_warp_sum(qv * qv);
        float ksq = mh_warp_sum(kv * kv);
        if (lane == 0) { s_rq[warp] = qsq; s_rk[warp] = ksq; }
        __syncthreads();
        const float qs = rsqrtf(s_rq[0] + s_rq[1] + s_rq[2] + s_rq[3] + 1e-6f) * q_dim_scale;
        const float ks = rsqrtf(s_rk[0] + s_rk[1] + s_rk[2] + s_rk[3] + 1e-6f);
        s_q[tid] = qv * qs;
        s_k[tid] = kv * ks;
        __syncthreads();

        const float av = __ldg(a_in + (size_t)t * (size_t)num_v_heads + (size_t)hv) + bias_h;
        const float sp = (av > 20.0f) ? av : log1pf(expf(av));
        const float decay = expf(neg_exp_a * sp);
        const float beta = 1.0f / (1.0f + expf(-__ldg(b_in + (size_t)t * (size_t)num_v_heads + (size_t)hv)));
        const float vv = __ldg(row + (size_t)(2 * key_dim) + (size_t)hv * 128u + j);

        float kvp = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            kvp = fmaf(sv, s_k[ist + r], kvp);
        }
        s_kvp[warp * 32 + lane] = kvp;
        __syncthreads();
        const float kv_mem = s_kvp[lane] + s_kvp[32 + lane] + s_kvp[64 + lane] + s_kvp[96 + lane];
        const float delta = (vv - kv_mem) * beta;

        float accp = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float sv = fmaf(s_k[ist + r], delta, s_reg[r]);
            s_reg[r] = sv;
            accp = fmaf(sv, s_q[ist + r], accp);
        }
        s_accp[warp * 32 + lane] = accp;
        __syncthreads();
        if (warp == 0) {
            out[((size_t)t * (size_t)num_v_heads + (size_t)hv) * 128u + (size_t)j] =
                s_accp[lane] + s_accp[32 + lane] + s_accp[64 + lane] + s_accp[96 + lane];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        sc[(size_t)(ist + r) * 128u] = s_reg[r];
    }
}

// Direct Q8_0 token embedding lookup (34 bytes per 32 elements: FP16 scale + 32 int8 quants).
// Avoids CPU F32 dequant on startup and saves ~1.5 GB VRAM on Qwen3.5-35B-A3B.
extern "C" __global__ void h_embed_q8_0(
    const int32_t* __restrict__ ids,
    const uint8_t* __restrict__ table_q8_0,
    float* __restrict__ out,
    int32_t n_toks, int32_t hidden, int32_t vocab
) {
    const int tok_idx = (int)blockIdx.y;
    const int blk_in_row = (int)blockIdx.x;
    const int lane = (int)(threadIdx.x & 31u);
    const int num_blocks = hidden >> 5;
    if (tok_idx >= n_toks || blk_in_row >= num_blocks) return;
    const int32_t id = ids[tok_idx];
    float* dst = out + ((size_t)tok_idx * (size_t)num_blocks + (size_t)blk_in_row) * 32u;
    if (id < 0 || id >= vocab) {
        dst[lane] = 0.0f;
        return;
    }
    const uint8_t* blk = table_q8_0 + ((size_t)id * (size_t)num_blocks + (size_t)blk_in_row) * 34u;
    __half_raw d_raw;
    d_raw.x = (unsigned short)((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_raw));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    dst[lane] = d * (float)q;
}

// out[t, j] += sigmoid(gate[t]) * sh[t, j] (used for MoE shared expert gating).
extern "C" __global__ void h_sigmoid_scale_add_f32(
    float* __restrict__ out,
    const float* __restrict__ sh,
    const float* __restrict__ gate,
    int32_t m, int32_t cols
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)m * (size_t)cols;
    if (idx >= total) return;
    const size_t row = idx / (size_t)cols;
    const float g = gate ? gate[row] : 0.0f;
    const float sc = gate ? (1.0f / (1.0f + __expf(-g))) : 1.0f;
    out[idx] += sc * sh[idx];
}

/* Device-position single-token variants for CUDA Graph capture in marrow_hybrid_shim.c. */
extern "C" __global__ void h_inc_pos_i32(int32_t* d_pos) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_pos[0] += 1;
    }
}

extern "C" __global__ void h_partial_rope_devpos(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ rope,
    const int32_t* __restrict__ d_pos,
    int32_t heads, int32_t d, int32_t rotary_dim
) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)heads * (size_t)d;
    if (i >= total) return;
    const int32_t j = (int32_t)(i % (size_t)d);
    if (j >= rotary_dim) {
        out[i] = in[i];
        return;
    }
    const size_t pos = (size_t)d_pos[0];
    const int32_t half = rotary_dim >> 1;
    const int64_t shift = (j < half) ? (int64_t)half : -(int64_t)half;
    const int32_t jh = (j < half) ? j : (j - half);
    const float cv = rope[pos * (size_t)rotary_dim + (size_t)jh];
    const float sv = rope[pos * (size_t)rotary_dim + (size_t)(jh + half)] * (shift > 0 ? -1.0f : 1.0f);
    out[i] = cv * in[i] + sv * in[(int64_t)i + shift];
}

extern "C" __global__ void h_kv_write_q8_devpos(
    const float* __restrict__ k_rot,
    const float* __restrict__ v_in,
    int8_t* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ k_scales,
    int8_t* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ v_scales,
    const int32_t* __restrict__ d_pos,
    int32_t max_time, int32_t kv_heads, int32_t d
) {
    const int groups_per_head = d >> 5;
    if (groups_per_head <= 0) return;
    const int warp = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    const int total_warps = kv_heads * groups_per_head;
    if (warp >= total_warps) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int group_idx = warp % groups_per_head;
    const int head = warp / groups_per_head;
    const int j = group_idx * 32 + lane;
    const int pos = d_pos[0];
    const size_t src = (size_t)head * (size_t)d + (size_t)j;
    const float kv = k_rot[src];
    const float vv = v_in[src];
    float k_max = fabsf(kv);
    float v_max = fabsf(vv);
    int k_bad = isfinite(kv) ? 0 : 1;
    int v_bad = isfinite(vv) ? 0 : 1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_max = fmaxf(k_max, __shfl_xor_sync(0xffffffffu, k_max, off));
        v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffffu, v_max, off));
        k_bad |= __shfl_xor_sync(0xffffffffu, k_bad, off);
        v_bad |= __shfl_xor_sync(0xffffffffu, v_bad, off);
    }
    const float ks = (!k_bad && k_max > 0.0f) ? (k_max / 127.0f) : 0.0f;
    const float vs = (!v_bad && v_max > 0.0f) ? (v_max / 127.0f) : 0.0f;
    const float ki = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    const float vi = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
    int qk = k_bad ? 0 : __float2int_rn(kv * ki);
    int qv = v_bad ? 0 : __float2int_rn(vv * vi);
    qk = (qk < -127) ? -127 : ((qk > 127) ? 127 : qk);
    qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
    const size_t dst = ((size_t)head * (size_t)max_time + (size_t)pos) * (size_t)d + (size_t)j;
    k_cache[dst] = (int8_t)qk;
    v_cache[dst] = (int8_t)qv;
    if (lane == 0) {
        const size_t sd = ((size_t)head * (size_t)max_time + (size_t)pos) * (size_t)groups_per_head + (size_t)group_idx;
        k_scales[sd] = __float2bfloat16_rn(k_bad ? NAN : ks);
        v_scales[sd] = __float2bfloat16_rn(v_bad ? NAN : vs);
    }
}

extern "C" __global__ void h_kv_attn_gated_q8_vec256_devpos(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ k_scales,
    const int8_t* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ v_scales,
    const float* __restrict__ gate,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int32_t max_time, int32_t heads, int32_t kv_heads
) {
    constexpr int D = 256;
    constexpr int STRIDE = 260;
    constexpr int GROUPS = 8;
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8 * STRIDE];

    const int head = (int)blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int end = d_pos[0] + 1;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int group = lane >> 2;
    const float scale = 0.0625f;

    const float4* q4 = reinterpret_cast<const float4*>(q + (size_t)head * D);
    const float4 q0r = __ldg(q4 + lane * 2);
    const float4 q1r = __ldg(q4 + lane * 2 + 1);
    const float q0 = q0r.x * scale, q1 = q0r.y * scale, q2 = q0r.z * scale, q3 = q0r.w * scale;
    const float q4v = q1r.x * scale, q5 = q1r.y * scale, q6 = q1r.z * scale, q7 = q1r.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int2* k_base = reinterpret_cast<const int2*>(k_cache + (size_t)kv_head * (size_t)max_time * D);
    const __nv_bfloat16* ks_base = k_scales + (size_t)kv_head * (size_t)max_time * GROUPS;
    const int2* v_base = reinterpret_cast<const int2*>(v_cache + (size_t)kv_head * (size_t)max_time * D);
    const __nv_bfloat16* vs_base = v_scales + (size_t)kv_head * (size_t)max_time * GROUPS;

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    for (int kp = warp; kp < end; kp += 8) {
        const int2 kv = __ldg(k_base + (size_t)kp * 32u + lane);
        const float ks = __bfloat162float(__ldg(ks_base + (size_t)kp * GROUPS + group));
        const int kx = kv.x, ky = kv.y;
        float dot = fmaf(q0, (float)(int8_t)(kx & 0xFF),
                    fmaf(q1, (float)(int8_t)((kx >> 8) & 0xFF),
                    fmaf(q2, (float)(int8_t)((kx >> 16) & 0xFF),
                         q3 * (float)(int8_t)(kx >> 24))));
        dot = fmaf(q4v, (float)(int8_t)(ky & 0xFF),
              fmaf(q5, (float)(int8_t)((ky >> 8) & 0xFF),
              fmaf(q6, (float)(int8_t)((ky >> 16) & 0xFF),
              fmaf(q7, (float)(int8_t)(ky >> 24), dot))));
        dot = mh_warp_sum(dot * ks);
        const float next_max = fmaxf(max_score, dot);
        const float alpha = (sum_exp > 0.0f) ? __expf(max_score - next_max) : 0.0f;
        const float weight = __expf(dot - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const int2 vv = __ldg(v_base + (size_t)kp * 32u + lane);
        const float wv = weight * __bfloat162float(__ldg(vs_base + (size_t)kp * GROUPS + group));
        const int vx = vv.x, vy = vv.y;
        a0 = fmaf(wv, (float)(int8_t)(vx & 0xFF), a0 * alpha);
        a1 = fmaf(wv, (float)(int8_t)((vx >> 8) & 0xFF), a1 * alpha);
        a2 = fmaf(wv, (float)(int8_t)((vx >> 16) & 0xFF), a2 * alpha);
        a3 = fmaf(wv, (float)(int8_t)(vx >> 24), a3 * alpha);
        a4 = fmaf(wv, (float)(int8_t)(vy & 0xFF), a4 * alpha);
        a5 = fmaf(wv, (float)(int8_t)((vy >> 8) & 0xFF), a5 * alpha);
        a6 = fmaf(wv, (float)(int8_t)((vy >> 16) & 0xFF), a6 * alpha);
        a7 = fmaf(wv, (float)(int8_t)(vy >> 24), a7 * alpha);
    }
    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    float4* s_acc4 = reinterpret_cast<float4*>(s_acc + warp * STRIDE);
    s_acc4[lane * 2] = make_float4(a0, a1, a2, a3);
    s_acc4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    __syncthreads();
    if (warp == 0) {
        float gmax = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_sum[w] > 0.0f) gmax = fmaxf(gmax, s_max[w]);
        float gsum = 0.0f;
        float fac[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            fac[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - gmax) : 0.0f;
            gsum += s_sum[w] * fac[w];
        }
        const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        float4 m0 = make_float4(0, 0, 0, 0), m1 = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f = fac[w];
            if (f != 0.0f) {
                const float4* wa = reinterpret_cast<const float4*>(s_acc + w * STRIDE);
                const float4 v0 = wa[lane * 2], v1 = wa[lane * 2 + 1];
                m0.x = fmaf(v0.x, f, m0.x); m0.y = fmaf(v0.y, f, m0.y);
                m0.z = fmaf(v0.z, f, m0.z); m0.w = fmaf(v0.w, f, m0.w);
                m1.x = fmaf(v1.x, f, m1.x); m1.y = fmaf(v1.y, f, m1.y);
                m1.z = fmaf(v1.z, f, m1.z); m1.w = fmaf(v1.w, f, m1.w);
            }
        }
        float4* out4 = reinterpret_cast<float4*>(out + (size_t)head * D);
        const float4* g4 = reinterpret_cast<const float4*>(gate + (size_t)head * D);
        const float4 g0 = __ldg(g4 + lane * 2), g1 = __ldg(g4 + lane * 2 + 1);
        out4[lane * 2] = make_float4(
            m0.x * inv / (1.0f + __expf(-g0.x)),
            m0.y * inv / (1.0f + __expf(-g0.y)),
            m0.z * inv / (1.0f + __expf(-g0.z)),
            m0.w * inv / (1.0f + __expf(-g0.w)));
        out4[lane * 2 + 1] = make_float4(
            m1.x * inv / (1.0f + __expf(-g1.x)),
            m1.y * inv / (1.0f + __expf(-g1.y)),
            m1.z * inv / (1.0f + __expf(-g1.z)),
            m1.w * inv / (1.0f + __expf(-g1.w)));
    }
}
