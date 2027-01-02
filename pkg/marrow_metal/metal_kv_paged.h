/* Paged KV-cache batched decode pool on Metal (PAGE_TOKENS=16, max_batch=32) with F32/FP16/INT8 KV,
 * CoW fork refcounting, O(kv_len * d) online-softmax GQA SDPA, modern arch flags (GeGLU,
 * unit-offset RMSNorm, attn/final softcap, sliding_window/swa_pattern), and hidden-state embeddings.
 */
#ifndef MARROW_METAL_KV_PAGED_H
#define MARROW_METAL_KV_PAGED_H

#define METAL_KV_PAGE_TOKENS 16u
#define METAL_KV_MAX_BATCH 32u
#define METAL_KV_MAX_PAGED_POOLS 8
#define METAL_KV_PREFILL_CHUNK 512u

static NSString *const kMarrowMetalPagedMsl = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint MP_PAGE_TOKENS = 16u;

static inline float mp_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanh(x / cap)) : x;
}

static inline float mp_gelu_tanh(float x) {
    float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(c));
}

struct MpEmbP { uint64_t n_ids; uint64_t dim; uint64_t group_size; uint32_t kind; uint32_t _pad; };
kernel void mp_emb_any(
    device const void *w [[buffer(0)]],
    device const void *scales [[buffer(1)]],
    device const void *zeros [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant MpEmbP &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint64_t tid = (uint64_t)ids[r];
    if (p.kind == 1u) {
        out[gid] = (float)((device const half *)w)[tid * p.dim + c];
    } else if (p.kind == 2u) {
        out[gid] = (float)((device const char *)w)[tid * p.dim + c] * ((device const float *)scales)[tid];
    } else if (p.kind == 3u) {
        uint64_t groups = p.dim / p.group_size;
        uint64_t g = c / p.group_size;
        uchar bv = ((device const uchar *)w)[tid * (p.dim >> 1) + (c >> 1)];
        float qv = (float)(((c & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4));
        uint64_t si = tid * groups + g;
        out[gid] = qv * (float)((device const half *)scales)[si] + (float)((device const half *)zeros)[si];
    } else {
        out[gid] = ((device const float *)w)[tid * p.dim + c];
    }
}

struct MpRmsP { uint64_t rows; uint64_t cols; float eps; int32_t unit_offset; };
kernel void mp_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MpRmsP &p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t r = (uint64_t)bid;
    if (r >= p.rows || p.cols == 0u) return;
    threadgroup float sm[8];
    uint64_t base = r * p.cols;
    float s = 0.0f;
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float v = x[base + c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[0] = rsqrt(t / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float g = p.unit_offset ? (w[c] + 1.0f) : w[c];
        y[base + c] = x[base + c] * inv * g;
    }
}

struct MpBiasP { uint64_t rows; uint64_t cols; };
kernel void mp_add_bias(
    device float *x [[buffer(0)]],
    device const float *b [[buffer(1)]],
    constant MpBiasP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.rows * p.cols;
    if ((uint64_t)gid >= total) return;
    x[gid] += b[(uint64_t)gid % p.cols];
}

struct MpLinP { uint64_t m; uint64_t n; uint64_t k; uint64_t group_size; uint32_t kind; int32_t add_to_out; };
kernel void mp_linear_any(
    device const float *x [[buffer(0)]],
    device const void *w [[buffer(1)]],
    device const void *scales [[buffer(2)]],
    device const void *zeros [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant MpLinP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint64_t n_tiles = (p.n + 3u) >> 2;
    uint64_t bm = (uint64_t)tgid / n_tiles;
    uint64_t row = ((uint64_t)tgid % n_tiles) * 4u + (uint64_t)(tid >> 5);
    if (bm >= p.m || row >= p.n) return;
    device const float *xr = x + bm * p.k;
    float acc = 0.0f;
    if ((p.k & 3u) == 0u) {
        uint64_t k4 = p.k >> 2;
        device const float4 *x4 = (device const float4 *)xr;
        if (p.kind == 1u) {
            device const half4 *w4 = (device const half4 *)(((device const half *)w) + row * p.k);
            for (uint64_t j = (uint64_t)lane; j < k4; j += 32u) acc += dot(x4[j], float4(w4[j]));
        } else if (p.kind == 2u) {
            device const char4 *w4 = (device const char4 *)(((device const char *)w) + row * p.k);
            float sc = ((device const float *)scales)[row];
            for (uint64_t j = (uint64_t)lane; j < k4; j += 32u) acc += dot(x4[j], float4(w4[j]));
            acc *= sc;
        } else if (p.kind == 3u && (p.group_size & 3u) == 0u) {
            uint64_t groups = p.k / p.group_size;
            uint64_t gs4 = p.group_size >> 2;
            device const uchar2 *w2 = (device const uchar2 *)(((device const uchar *)w) + row * (p.k >> 1));
            device const half *sr = ((device const half *)scales) + row * groups;
            device const half *zr = ((device const half *)zeros) + row * groups;
            for (uint64_t j = (uint64_t)lane; j < k4; j += 32u) {
                uint64_t g = j / gs4;
                uchar2 bv = w2[j];
                float4 wv = float4((float)(bv.x & 0xFu), (float)(bv.x >> 4), (float)(bv.y & 0xFu), (float)(bv.y >> 4));
                acc += dot(x4[j], wv * (float)sr[g] + (float)zr[g]);
            }
        } else if (p.kind == 3u) {
            uint64_t groups = p.k / p.group_size;
            device const uchar *wr = ((device const uchar *)w) + row * (p.k >> 1);
            device const half *sr = ((device const half *)scales) + row * groups;
            device const half *zr = ((device const half *)zeros) + row * groups;
            for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) {
                uint64_t g = j / p.group_size;
                uchar bv = wr[j >> 1];
                float qv = (float)(((j & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4));
                acc += xr[j] * (qv * (float)sr[g] + (float)zr[g]);
            }
        } else {
            device const float4 *w4 = (device const float4 *)(((device const float *)w) + row * p.k);
            for (uint64_t j = (uint64_t)lane; j < k4; j += 32u) acc += dot(x4[j], w4[j]);
        }
    } else if (p.kind == 1u) {
        device const half *wr = ((device const half *)w) + row * p.k;
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) acc += xr[j] * (float)wr[j];
    } else if (p.kind == 2u) {
        device const char *wr = ((device const char *)w) + row * p.k;
        float sc = ((device const float *)scales)[row];
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) acc += xr[j] * (float)wr[j];
        acc *= sc;
    } else if (p.kind == 3u) {
        uint64_t groups = p.k / p.group_size;
        device const uchar *wr = ((device const uchar *)w) + row * (p.k >> 1);
        device const half *sr = ((device const half *)scales) + row * groups;
        device const half *zr = ((device const half *)zeros) + row * groups;
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) {
            uint64_t g = j / p.group_size;
            uchar bv = wr[j >> 1];
            float qv = (float)(((j & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4));
            acc += xr[j] * (qv * (float)sr[g] + (float)zr[g]);
        }
    } else {
        device const float *wr = ((device const float *)w) + row * p.k;
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) acc += xr[j] * wr[j];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        uint64_t oi = bm * p.n + row;
        y[oi] = p.add_to_out ? (y[oi] + acc) : acc;
    }
}

struct MpActP { uint64_t n; int32_t act; int32_t _pad; };
kernel void mp_gated_act(
    device float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    constant MpActP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((uint64_t)gid >= p.n) return;
    float g = gate[gid];
    float a = (p.act == 1) ? mp_gelu_tanh(g) : (g / (1.0f + exp(-g)));
    gate[gid] = a * up[gid];
}

struct MpSoftcapP { uint64_t n; float cap; uint32_t _pad; };
kernel void mp_softcap_vec(
    device float *x [[buffer(0)]],
    constant MpSoftcapP &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((uint64_t)gid >= p.n || p.cap <= 0.0f) return;
    x[gid] = p.cap * tanh(x[gid] / p.cap);
}

struct MpRopeP {
    uint64_t batch_n; uint64_t max_blocks; uint64_t heads; uint64_t kv_heads; uint64_t head_dim;
    float mscale; uint32_t kv_dtype;
};
kernel void mp_paged_rope_q(
    device const float *q_in [[buffer(0)]],
    device float *q_rot [[buffer(1)]],
    device const uint *slot_pos [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    constant MpRopeP &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim >> 1;
    uint64_t total = p.batch_n * p.heads * half_d;
    if ((uint64_t)gid >= total) return;
    uint64_t j = (uint64_t)gid % half_d;
    uint64_t tmp = (uint64_t)gid / half_d;
    uint64_t h = tmp % p.heads;
    uint64_t b = tmp / p.heads;
    float ang = (float)slot_pos[b] * inv_freq[j];
    float cs = cos(ang) * p.mscale;
    float sn = sin(ang) * p.mscale;
    uint64_t off = (b * p.heads + h) * p.head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j] = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

kernel void mp_paged_kv_append(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device void *k_pool [[buffer(2)]],
    device void *v_pool [[buffer(3)]],
    device float *k_scale_pool [[buffer(4)]],
    device float *v_scale_pool [[buffer(5)]],
    device const int *block_table [[buffer(6)]],
    device const uint *slot_pos [[buffer(7)]],
    device const float *inv_freq [[buffer(8)]],
    constant MpRopeP &p [[buffer(9)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if ((uint64_t)bid >= p.batch_n * p.kv_heads) return;
    uint64_t b = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    uint pos = slot_pos[b];
    int pb = block_table[b * p.max_blocks + (uint64_t)(pos / MP_PAGE_TOKENS)];
    if (pb < 0) return;
    uint64_t pit = (uint64_t)(pos % MP_PAGE_TOKENS);
    uint64_t half_d = p.head_dim >> 1;
    uint64_t koff = (b * p.kv_heads + kh) * p.head_dim;
    uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + pit;
    uint64_t poff = soff * p.head_dim;

    if (p.kv_dtype != 2u) {
        for (uint64_t j = tid; j < half_d; j += 128u) {
            float ang = (float)pos * inv_freq[j];
            float cs = cos(ang) * p.mscale;
            float sn = sin(ang) * p.mscale;
            float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
            float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
            float v0 = v_in[koff + j], v1 = v_in[koff + j + half_d];
            if (p.kv_dtype == 1u) {
                ((device half *)k_pool)[poff + j] = (half)rk0;
                ((device half *)k_pool)[poff + j + half_d] = (half)rk1;
                ((device half *)v_pool)[poff + j] = (half)v0;
                ((device half *)v_pool)[poff + j + half_d] = (half)v1;
            } else {
                ((device float *)k_pool)[poff + j] = rk0;
                ((device float *)k_pool)[poff + j + half_d] = rk1;
                ((device float *)v_pool)[poff + j] = v0;
                ((device float *)v_pool)[poff + j + half_d] = v1;
            }
        }
        return;
    }
    threadgroup float sm[8];
    threadgroup float sk[256];
    threadgroup float sv[256];
    float kmax = 0.0f, vmax = 0.0f;
    for (uint64_t j = tid; j < half_d; j += 128u) {
        float ang = (float)pos * inv_freq[j];
        float cs = cos(ang) * p.mscale;
        float sn = sin(ang) * p.mscale;
        float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j], v1 = v_in[koff + j + half_d];
        if (p.head_dim <= 256u) { sk[j] = rk0; sk[j + half_d] = rk1; sv[j] = v0; sv[j + half_d] = v1; }
        kmax = max(kmax, max(fabs(rk0), fabs(rk1)));
        vmax = max(vmax, max(fabs(v0), fabs(v1)));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    if (lane == 0u) { sm[sg] = kmax; sm[sg + 4u] = vmax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float km = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float vm = max(max(sm[4], sm[5]), max(sm[6], sm[7]));
        float ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        float vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = ks; v_scale_pool[soff] = vs;
        sm[0] = ks; sm[1] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ik = 1.0f / sm[0];
    float iv = 1.0f / sm[1];
    if (p.head_dim <= 256u) {
        for (uint64_t d = tid; d < p.head_dim; d += 128u) {
            int qk = clamp((int)rint(sk[d] * ik), -127, 127);
            int qv = clamp((int)rint(sv[d] * iv), -127, 127);
            ((device char *)k_pool)[poff + d] = (char)qk;
            ((device char *)v_pool)[poff + d] = (char)qv;
        }
    } else {
        for (uint64_t j = tid; j < half_d; j += 128u) {
            float ang = (float)pos * inv_freq[j];
            float cs = cos(ang) * p.mscale;
            float sn = sin(ang) * p.mscale;
            float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
            float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
            ((device char *)k_pool)[poff + j] = (char)clamp((int)rint(rk0 * ik), -127, 127);
            ((device char *)k_pool)[poff + j + half_d] = (char)clamp((int)rint(rk1 * ik), -127, 127);
            ((device char *)v_pool)[poff + j] = (char)clamp((int)rint(v_in[koff + j] * iv), -127, 127);
            ((device char *)v_pool)[poff + j + half_d] = (char)clamp((int)rint(v_in[koff + j + half_d] * iv), -127, 127);
        }
    }
}

struct MpSdpaP {
    uint64_t batch_n; uint64_t max_blocks; uint64_t heads; uint64_t kv_heads; uint64_t head_dim;
    uint64_t sliding_window; float scale; float softcap; uint32_t kv_dtype; uint32_t _pad;
};
kernel void mp_paged_gqa_sdpa(
    device const float *q_rot [[buffer(0)]],
    device const void *k_pool [[buffer(1)]],
    device const void *v_pool [[buffer(2)]],
    device const float *k_scale_pool [[buffer(3)]],
    device const float *v_scale_pool [[buffer(4)]],
    device const int *block_table [[buffer(5)]],
    device const uint *slot_pos [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant MpSdpaP &p [[buffer(8)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if ((uint64_t)bid >= p.batch_n * p.heads) return;
    uint64_t b = (uint64_t)bid / p.heads;
    uint64_t h = (uint64_t)bid % p.heads;
    uint64_t kh = h / (p.heads / p.kv_heads);
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (p.sliding_window > 0u && kv_len > p.sliding_window) ? (kv_len - p.sliding_window) : 0u;
    device const float *q = q_rot + (b * p.heads + h) * p.head_dim;
    device float *o = out + (b * p.heads + h) * p.head_dim;
    device const int *row_tbl = block_table + b * p.max_blocks;

    threadgroup float _unused_sm[1];
    (void)_unused_sm;
    constexpr float LOG2E = 1.4426950408889634f;
    float q_r[8];
    float acc[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
        q_r[i] = (d < p.head_dim) ? q[d] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -1.0e30f, l = 0.0f;
    uint n_chunks = (uint)((p.head_dim + 31u) >> 5);
    if (n_chunks > 8u) n_chunks = 8u;

    for (uint64_t t = start; t < kv_len; ++t) {
        int pb = row_tbl[t / MP_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + (t % MP_PAGE_TOKENS);
        uint64_t poff = soff * p.head_dim;
        float ks = (p.kv_dtype == 2u) ? k_scale_pool[soff] : 1.0f;
        float vs = (p.kv_dtype == 2u) ? v_scale_pool[soff] : 1.0f;
        float dot = 0.0f;
        if (p.kv_dtype == 1u) {
            device const half *kp = (device const half *)k_pool + poff;
            for (uint i = 0u; i < n_chunks; ++i) {
                uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                if (d < p.head_dim) dot += q_r[i] * (float)kp[d];
            }
        } else if (p.kv_dtype == 2u) {
            device const char *kp = (device const char *)k_pool + poff;
            for (uint i = 0u; i < n_chunks; ++i) {
                uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                if (d < p.head_dim) dot += q_r[i] * ((float)kp[d] * ks);
            }
        } else {
            device const float *kp = (device const float *)k_pool + poff;
            for (uint i = 0u; i < n_chunks; ++i) {
                uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                if (d < p.head_dim) dot += q_r[i] * kp[d];
            }
        }
        dot = simd_sum(dot);
        float score = mp_softcap(dot * p.scale, p.softcap);
        float m_new = max(m, score);
        float alpha = (m > -1.0e29f) ? fast::exp2((m - m_new) * LOG2E) : 0.0f;
        float pr = fast::exp2((score - m_new) * LOG2E);
        l = l * alpha + pr;
        m = m_new;
        if (p.kv_dtype == 1u) {
            device const half *vp = (device const half *)v_pool + poff;
            for (uint i = 0u; i < n_chunks; ++i) {
                uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                if (d < p.head_dim) acc[i] = acc[i] * alpha + pr * (float)vp[d];
            }
        } else if (p.kv_dtype == 2u) {
            device const char *vp = (device const char *)v_pool + poff;
            for (uint i = 0u; i < n_chunks; ++i) {
                uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                if (d < p.head_dim) acc[i] = acc[i] * alpha + pr * ((float)vp[d] * vs);
            }
        } else {
            device const float *vp = (device const float *)v_pool + poff;
            for (uint i = 0u; i < n_chunks; ++i) {
                uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                if (d < p.head_dim) acc[i] = acc[i] * alpha + pr * vp[d];
            }
        }
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint i = 0u; i < n_chunks; ++i) {
        uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
        if (d < p.head_dim) o[d] = acc[i] * inv_l;
    }
}

struct MpChunkRopeP {
    uint64_t seq_q; uint64_t pos0; uint64_t heads; uint64_t kv_heads; uint64_t head_dim;
    float mscale; uint32_t kv_dtype;
};
kernel void mp_paged_rope_q_chunk(
    device const float *q_in [[buffer(0)]],
    device float *q_rot [[buffer(1)]],
    device const float *inv_freq [[buffer(2)]],
    constant MpChunkRopeP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim >> 1;
    uint64_t total = p.seq_q * p.heads * half_d;
    if ((uint64_t)gid >= total) return;
    uint64_t j = (uint64_t)gid % half_d;
    uint64_t tmp = (uint64_t)gid / half_d;
    uint64_t h = tmp % p.heads;
    uint64_t t = tmp / p.heads;
    float ang = (float)(p.pos0 + t) * inv_freq[j];
    float cs = cos(ang) * p.mscale;
    float sn = sin(ang) * p.mscale;
    uint64_t off = (t * p.heads + h) * p.head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j] = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

kernel void mp_paged_kv_append_chunk(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device void *k_pool [[buffer(2)]],
    device void *v_pool [[buffer(3)]],
    device float *k_scale_pool [[buffer(4)]],
    device float *v_scale_pool [[buffer(5)]],
    device const int *slot_blocks [[buffer(6)]],
    device const float *inv_freq [[buffer(7)]],
    constant MpChunkRopeP &p [[buffer(8)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if ((uint64_t)bid >= p.seq_q * p.kv_heads) return;
    uint64_t t = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    uint64_t pos = p.pos0 + t;
    int pb = slot_blocks[pos / MP_PAGE_TOKENS];
    if (pb < 0) return;
    uint64_t pit = pos % MP_PAGE_TOKENS;
    uint64_t half_d = p.head_dim >> 1;
    uint64_t koff = (t * p.kv_heads + kh) * p.head_dim;
    uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + pit;
    uint64_t poff = soff * p.head_dim;
    if (p.kv_dtype != 2u) {
        for (uint64_t j = tid; j < half_d; j += 128u) {
            float ang = (float)pos * inv_freq[j];
            float cs = cos(ang) * p.mscale;
            float sn = sin(ang) * p.mscale;
            float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
            float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
            float v0 = v_in[koff + j], v1 = v_in[koff + j + half_d];
            if (p.kv_dtype == 1u) {
                ((device half *)k_pool)[poff + j] = (half)rk0;
                ((device half *)k_pool)[poff + j + half_d] = (half)rk1;
                ((device half *)v_pool)[poff + j] = (half)v0;
                ((device half *)v_pool)[poff + j + half_d] = (half)v1;
            } else {
                ((device float *)k_pool)[poff + j] = rk0;
                ((device float *)k_pool)[poff + j + half_d] = rk1;
                ((device float *)v_pool)[poff + j] = v0;
                ((device float *)v_pool)[poff + j + half_d] = v1;
            }
        }
        return;
    }
    threadgroup float sm[8];
    threadgroup float sk[256];
    threadgroup float sv[256];
    float kmax = 0.0f, vmax = 0.0f;
    for (uint64_t j = tid; j < half_d; j += 128u) {
        float ang = (float)pos * inv_freq[j];
        float cs = cos(ang) * p.mscale;
        float sn = sin(ang) * p.mscale;
        float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j], v1 = v_in[koff + j + half_d];
        if (p.head_dim <= 256u) { sk[j] = rk0; sk[j + half_d] = rk1; sv[j] = v0; sv[j + half_d] = v1; }
        kmax = max(kmax, max(fabs(rk0), fabs(rk1)));
        vmax = max(vmax, max(fabs(v0), fabs(v1)));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    if (lane == 0u) { sm[sg] = kmax; sm[sg + 4u] = vmax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float km = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float vm = max(max(sm[4], sm[5]), max(sm[6], sm[7]));
        float ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        float vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = ks; v_scale_pool[soff] = vs;
        sm[0] = ks; sm[1] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ik = 1.0f / sm[0];
    float iv = 1.0f / sm[1];
    if (p.head_dim <= 256u) {
        for (uint64_t d = tid; d < p.head_dim; d += 128u) {
            ((device char *)k_pool)[poff + d] = (char)clamp((int)rint(sk[d] * ik), -127, 127);
            ((device char *)v_pool)[poff + d] = (char)clamp((int)rint(sv[d] * iv), -127, 127);
        }
    } else {
        for (uint64_t j = tid; j < half_d; j += 128u) {
            float ang = (float)pos * inv_freq[j];
            float cs = cos(ang) * p.mscale;
            float sn = sin(ang) * p.mscale;
            float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
            float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
            ((device char *)k_pool)[poff + j] = (char)clamp((int)rint(rk0 * ik), -127, 127);
            ((device char *)k_pool)[poff + j + half_d] = (char)clamp((int)rint(rk1 * ik), -127, 127);
            ((device char *)v_pool)[poff + j] = (char)clamp((int)rint(v_in[koff + j] * iv), -127, 127);
            ((device char *)v_pool)[poff + j + half_d] = (char)clamp((int)rint(v_in[koff + j + half_d] * iv), -127, 127);
        }
    }
}

struct MpChunkSdpaP {
    uint64_t seq_q; uint64_t pos0; uint64_t heads; uint64_t kv_heads; uint64_t head_dim;
    uint64_t sliding_window; float scale; float softcap; uint32_t kv_dtype; uint32_t _pad;
};
kernel void mp_paged_causal_sdpa_chunk(
    device const float *q_rot [[buffer(0)]],
    device const void *k_pool [[buffer(1)]],
    device const void *v_pool [[buffer(2)]],
    device const float *k_scale_pool [[buffer(3)]],
    device const float *v_scale_pool [[buffer(4)]],
    device const int *slot_blocks [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant MpChunkSdpaP &p [[buffer(7)]],
    uint bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if ((uint64_t)bid >= p.seq_q * p.heads) return;
    uint64_t q_idx = (uint64_t)bid / p.heads;
    uint64_t h = (uint64_t)bid % p.heads;
    uint64_t kh = h / (p.heads / p.kv_heads);
    uint64_t kv_len = p.pos0 + q_idx + 1u;
    uint64_t start = (p.sliding_window > 0u && kv_len > p.sliding_window) ? (kv_len - p.sliding_window) : 0u;
    device const float *q = q_rot + (q_idx * p.heads + h) * p.head_dim;
    device float *o = out + (q_idx * p.heads + h) * p.head_dim;
    constexpr float LOG2E = 1.4426950408889634f;
    float m = -1.0e30f, l = 0.0f;

    if (p.head_dim <= 256u) {
        uint n_chunks = (uint)((p.head_dim + 31u) >> 5);
        float q_r[8];
        float acc[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
            q_r[i] = (d < p.head_dim) ? q[d] : 0.0f;
            acc[i] = 0.0f;
        }
        for (uint64_t t = start; t < kv_len; ++t) {
            int pb = slot_blocks[t / MP_PAGE_TOKENS];
            if (pb < 0) continue;
            uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + (t % MP_PAGE_TOKENS);
            uint64_t poff = soff * p.head_dim;
            float ks = (p.kv_dtype == 2u) ? k_scale_pool[soff] : 1.0f;
            float vs = (p.kv_dtype == 2u) ? v_scale_pool[soff] : 1.0f;
            float dot = 0.0f;
            if (p.kv_dtype == 1u) {
                device const half *kp = (device const half *)k_pool + poff;
                for (uint i = 0u; i < n_chunks; ++i) {
                    uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                    if (d < p.head_dim) dot += q_r[i] * (float)kp[d];
                }
            } else if (p.kv_dtype == 2u) {
                device const char *kp = (device const char *)k_pool + poff;
                for (uint i = 0u; i < n_chunks; ++i) {
                    uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                    if (d < p.head_dim) dot += q_r[i] * ((float)kp[d] * ks);
                }
            } else {
                device const float *kp = (device const float *)k_pool + poff;
                for (uint i = 0u; i < n_chunks; ++i) {
                    uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                    if (d < p.head_dim) dot += q_r[i] * kp[d];
                }
            }
            dot = simd_sum(dot);
            float score = mp_softcap(dot * p.scale, p.softcap);
            float m_new = max(m, score);
            float alpha = (m > -1.0e29f) ? fast::exp2((m - m_new) * LOG2E) : 0.0f;
            float pr = fast::exp2((score - m_new) * LOG2E);
            l = l * alpha + pr;
            m = m_new;
            if (p.kv_dtype == 1u) {
                device const half *vp = (device const half *)v_pool + poff;
                for (uint i = 0u; i < n_chunks; ++i) {
                    uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                    if (d < p.head_dim) acc[i] = acc[i] * alpha + pr * (float)vp[d];
                }
            } else if (p.kv_dtype == 2u) {
                device const char *vp = (device const char *)v_pool + poff;
                for (uint i = 0u; i < n_chunks; ++i) {
                    uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                    if (d < p.head_dim) acc[i] = acc[i] * alpha + pr * ((float)vp[d] * vs);
                }
            } else {
                device const float *vp = (device const float *)v_pool + poff;
                for (uint i = 0u; i < n_chunks; ++i) {
                    uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
                    if (d < p.head_dim) acc[i] = acc[i] * alpha + pr * vp[d];
                }
            }
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint i = 0u; i < n_chunks; ++i) {
            uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
            if (d < p.head_dim) o[d] = acc[i] * inv_l;
        }
    } else {
        for (uint64_t d = lane; d < p.head_dim; d += 32u) o[d] = 0.0f;
        for (uint64_t t = start; t < kv_len; ++t) {
            int pb = slot_blocks[t / MP_PAGE_TOKENS];
            if (pb < 0) continue;
            uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + (t % MP_PAGE_TOKENS);
            uint64_t poff = soff * p.head_dim;
            float ks = (p.kv_dtype == 2u) ? k_scale_pool[soff] : 1.0f;
            float vs = (p.kv_dtype == 2u) ? v_scale_pool[soff] : 1.0f;
            float dot = 0.0f;
            for (uint64_t d = lane; d < p.head_dim; d += 32u) {
                float kv = (p.kv_dtype == 1u) ? (float)((device const half *)k_pool)[poff + d] :
                           (p.kv_dtype == 2u) ? ((float)((device const char *)k_pool)[poff + d] * ks) :
                           ((device const float *)k_pool)[poff + d];
                dot += q[d] * kv;
            }
            dot = simd_sum(dot);
            float score = mp_softcap(dot * p.scale, p.softcap);
            float m_new = max(m, score);
            float alpha = (m > -1.0e29f) ? fast::exp2((m - m_new) * LOG2E) : 0.0f;
            float pr = fast::exp2((score - m_new) * LOG2E);
            l = l * alpha + pr;
            m = m_new;
            for (uint64_t d = lane; d < p.head_dim; d += 32u) {
                float vv = (p.kv_dtype == 1u) ? (float)((device const half *)v_pool)[poff + d] :
                           (p.kv_dtype == 2u) ? ((float)((device const char *)v_pool)[poff + d] * vs) :
                           ((device const float *)v_pool)[poff + d];
                o[d] = o[d] * alpha + pr * vv;
            }
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint64_t d = lane; d < p.head_dim; d += 32u) o[d] *= inv_l;
    }
}

// M-invariant Split-K paged decode (fixed split_tokens=256).
struct MpSplitSdpaP {
    uint64_t batch_n; uint64_t max_blocks; uint64_t heads; uint64_t kv_heads;
    uint64_t head_dim; uint64_t sliding_window; uint64_t n_splits;
    float scale; float softcap; uint32_t kv_dtype; uint32_t _pad;
};
kernel void mp_paged_gqa_sdpa_split(
    device const float *q_rot [[buffer(0)]],
    device const void *k_pool [[buffer(1)]],
    device const void *v_pool [[buffer(2)]],
    device const float *k_scale_pool [[buffer(3)]],
    device const float *v_scale_pool [[buffer(4)]],
    device const int *block_table [[buffer(5)]],
    device const uint *slot_pos [[buffer(6)]],
    device float *partials [[buffer(7)]],
    constant MpSplitSdpaP &p [[buffer(8)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint64_t bh = (uint64_t)bid.x;
    uint64_t sp = (uint64_t)bid.y;
    if (bh >= p.batch_n * p.heads || sp >= p.n_splits) return;
    uint64_t b = bh / p.heads;
    uint64_t h = bh % p.heads;
    uint64_t kh = h / (p.heads / p.kv_heads);
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start_all = (p.sliding_window > 0u && kv_len > p.sliding_window) ? (kv_len - p.sliding_window) : 0u;
    uint64_t t0 = sp * 256u;
    uint64_t t1 = min(t0 + 256u, kv_len);
    uint64_t stride = p.head_dim + 2u;
    device float *dst = partials + (bh * p.n_splits + sp) * stride;
    if (t1 <= start_all || t0 >= kv_len) {
        if (lane == 0u) { dst[0] = -1.0e30f; dst[1] = 0.0f; }
        return;
    }
    uint64_t s0 = max(t0, start_all);
    device const float *q = q_rot + bh * p.head_dim;
    device const int *row_tbl = block_table + b * p.max_blocks;
    constexpr float LOG2E = 1.4426950408889634f;
    uint n_chunks = (uint)((p.head_dim + 31u) >> 5);
    float q_r[8], acc[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
        q_r[i] = (d < p.head_dim) ? q[d] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -1.0e30f, l = 0.0f;
    for (uint64_t t = s0; t < t1; ++t) {
        int pb = row_tbl[t / MP_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + (t % MP_PAGE_TOKENS);
        uint64_t poff = soff * p.head_dim;
        float ks = (p.kv_dtype == 2u) ? k_scale_pool[soff] : 1.0f;
        float vs = (p.kv_dtype == 2u) ? v_scale_pool[soff] : 1.0f;
        float dot = 0.0f;
        for (uint i = 0u; i < n_chunks; ++i) {
            uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
            if (d < p.head_dim) {
                float kv = (p.kv_dtype == 1u) ? (float)((device const half *)k_pool)[poff + d] :
                           (p.kv_dtype == 2u) ? ((float)((device const char *)k_pool)[poff + d] * ks) :
                           ((device const float *)k_pool)[poff + d];
                dot += q_r[i] * kv;
            }
        }
        dot = simd_sum(dot);
        float score = mp_softcap(dot * p.scale, p.softcap);
        float m_new = max(m, score);
        float alpha = (m > -1.0e29f) ? fast::exp2((m - m_new) * LOG2E) : 0.0f;
        float pr = fast::exp2((score - m_new) * LOG2E);
        l = l * alpha + pr;
        m = m_new;
        for (uint i = 0u; i < n_chunks; ++i) {
            uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
            if (d < p.head_dim) {
                float vv = (p.kv_dtype == 1u) ? (float)((device const half *)v_pool)[poff + d] :
                           (p.kv_dtype == 2u) ? ((float)((device const char *)v_pool)[poff + d] * vs) :
                           ((device const float *)v_pool)[poff + d];
                acc[i] = acc[i] * alpha + pr * vv;
            }
        }
    }
    if (lane == 0u) { dst[0] = m; dst[1] = l; }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint i = 0u; i < n_chunks; ++i) {
        uint64_t d = (uint64_t)lane + (uint64_t)i * 32u;
        if (d < p.head_dim) dst[2u + d] = acc[i] * inv_l;
    }
}

kernel void mp_paged_gqa_sdpa_combine(
    device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MpSplitSdpaP &p [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint64_t bh = (uint64_t)bid;
    if (bh >= p.batch_n * p.heads) return;
    uint64_t stride = p.head_dim + 2u;
    device const float *base = partials + bh * p.n_splits * stride;
    constexpr float LOG2E = 1.4426950408889634f;
    float m = -1.0e30f, l = 0.0f;
    for (uint64_t s = 0u; s < p.n_splits; ++s) {
        float ms = base[s * stride];
        float ls = base[s * stride + 1u];
        if (ls <= 0.0f) continue;
        float mn = max(m, ms);
        float c0 = (l > 0.0f) ? fast::exp2((m - mn) * LOG2E) : 0.0f;
        float c1 = fast::exp2((ms - mn) * LOG2E);
        l = l * c0 + ls * c1;
        m = mn;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float *o = out + bh * p.head_dim;
    for (uint64_t d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint64_t s = 0u; s < p.n_splits; ++s) {
            float ms = base[s * stride];
            float ls = base[s * stride + 1u];
            if (ls <= 0.0f) continue;
            acc += (ls * fast::exp2((ms - m) * LOG2E)) * base[s * stride + 2u + d];
        }
        o[d] = acc * inv_l;
    }
}
)MSL";

static int g_mp_ready = 0;
static id<MTLLibrary> g_mp_lib = nil;
static id<MTLComputePipelineState> g_mp_emb = nil;
static id<MTLComputePipelineState> g_mp_rms = nil;
static id<MTLComputePipelineState> g_mp_bias = nil;
static id<MTLComputePipelineState> g_mp_lin = nil;
static id<MTLComputePipelineState> g_mp_act = nil;
static id<MTLComputePipelineState> g_mp_softcap = nil;
static id<MTLComputePipelineState> g_mp_rope_q = nil;
static id<MTLComputePipelineState> g_mp_kv_append = nil;
static id<MTLComputePipelineState> g_mp_sdpa = nil;
static id<MTLComputePipelineState> g_mp_rope_q_chunk = nil;
static id<MTLComputePipelineState> g_mp_kv_append_chunk = nil;
static id<MTLComputePipelineState> g_mp_sdpa_chunk = nil;
static id<MTLComputePipelineState> g_mp_sdpa_split = nil;
static id<MTLComputePipelineState> g_mp_sdpa_combine = nil;

static MarrowBinArchive g_mm_paged_archive = {0};

static int32_t mp_ensure_init(void) {
    if (g_mp_ready) return 0;
    int32_t rc = marrow_metal_device_ready();
    if (rc != 0) return rc;
    NSError *err = nil;
    g_mp_lib = [g_device newLibraryWithSource:kMarrowMetalPagedMsl options:nil error:&err];
    if (!g_mp_lib) {
        fprintf(stderr, "marrow_metal_paged: MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        return -10;
    }
    mm_archive_open(&g_mm_paged_archive, @"paged", kMarrowMetalPagedMsl, @"");
    id<MTLComputePipelineState> (^make_pso)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
        return mm_archive_pso(g_mp_lib, &g_mm_paged_archive, name);
    };
    g_mp_emb = make_pso(@"mp_emb_any");
    g_mp_rms = make_pso(@"mp_rmsnorm");
    g_mp_bias = make_pso(@"mp_add_bias");
    g_mp_lin = make_pso(@"mp_linear_any");
    g_mp_act = make_pso(@"mp_gated_act");
    g_mp_softcap = make_pso(@"mp_softcap_vec");
    g_mp_rope_q = make_pso(@"mp_paged_rope_q");
    g_mp_kv_append = make_pso(@"mp_paged_kv_append");
    g_mp_sdpa = make_pso(@"mp_paged_gqa_sdpa");
    g_mp_rope_q_chunk = make_pso(@"mp_paged_rope_q_chunk");
    g_mp_kv_append_chunk = make_pso(@"mp_paged_kv_append_chunk");
    g_mp_sdpa_chunk = make_pso(@"mp_paged_causal_sdpa_chunk");
    g_mp_sdpa_split = make_pso(@"mp_paged_gqa_sdpa_split");
    g_mp_sdpa_combine = make_pso(@"mp_paged_gqa_sdpa_combine");
    mm_archive_flush_one(&g_mm_paged_archive);
    if (!g_mp_emb || !g_mp_rms || !g_mp_lin || !g_mp_rope_q || !g_mp_kv_append || !g_mp_sdpa ||
        !g_mp_rope_q_chunk || !g_mp_kv_append_chunk || !g_mp_sdpa_chunk) return -11;
    g_mp_ready = 1;
    return 0;
}

typedef struct {
    int32_t active;
    int32_t kv_dtype;
    uint64_t session_handle;
    uint64_t max_batch;
    uint64_t max_seq;
    uint64_t max_blocks_per_seq;
    uint64_t total_pages;
    uint64_t resident_pages;
    uint64_t pages_used;
    uint64_t depth;
    uint64_t kv_heads;
    uint64_t head_dim;

    uint64_t *k_pool;
    uint64_t *v_pool;
    uint64_t *k_scale_pool;
    uint64_t *v_scale_pool;
    int32_t *h_block_table;
    uint32_t *h_slot_pos;
    uint32_t *h_page_refcount;
    int32_t *h_tbl_tmp;
    uint32_t *h_pos_tmp;
    uint64_t d_block_table;
    uint64_t d_slot_pos;
    uint64_t d_tokens;
    uint64_t d_x;
    uint64_t d_h;
    uint64_t d_q_in;
    uint64_t d_k_in;
    uint64_t d_v_in;
    uint64_t d_q_rot;
    uint64_t d_attn_out;
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_logits;
    uint64_t d_dummy;
    uint64_t d_split_kv;
    uint64_t split_kv_bytes;
    uint64_t chunk_cap;
    uint64_t c_tokens;
    uint64_t c_x;
    uint64_t c_x_f16;
    uint64_t c_h;
    uint64_t c_q_in;
    uint64_t c_k_in;
    uint64_t c_v_in;
    uint64_t c_q_rot;
    uint64_t c_attn_out;
    uint64_t c_gate;
    uint64_t c_up;
} MetalKvPagedPool;

static MetalKvPagedPool g_mt_kv_paged[METAL_KV_MAX_PAGED_POOLS];
static uint64_t g_mt_embed_pools[METAL_KV_MAX_SESSIONS];
static uint64_t g_mt_arch_pools[METAL_KV_MAX_SESSIONS];
static uint64_t g_mt_raw_pools[METAL_KV_MAX_SESSIONS];

static MetalKvPagedPool *mp_get_pool(uint64_t h) {
    if (h == 0u || h > (uint64_t)METAL_KV_MAX_PAGED_POOLS) return NULL;
    MetalKvPagedPool *p = &g_mt_kv_paged[h - 1u];
    return p->active ? p : NULL;
}

static uint64_t mp_elem_bytes(int32_t dt) {
    if (dt == 1) return 2u;
    if (dt == 2) return 1u;
    return 4u;
}

/* Grow only between synchronous submissions, before changing any block table.
   Replace one buffer at a time so the old and new pools never coexist in full.
   On failure, larger buffers still contain their original page prefixes. */
static int32_t mp_grow_buffer(uint64_t handle, uint64_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> old = mt_buf(handle);
        if (!old) return -53;
        if (old.length >= bytes) return 0;
        if (bytes > g_device.maxBufferLength) return -53;
        id<MTLBuffer> buf = [g_device newBufferWithLength:(NSUInteger)bytes
                                               options:MTLResourceStorageModeShared];
        if (!buf) return -53;
        memcpy(buf.contents, old.contents, old.length);
        MtSlot *slot = &g_mt_slots[handle - 1u];
        id previous = (__bridge_transfer id)slot->buf;
        (void)previous;
        slot->buf = (__bridge_retained void *)buf;
        slot->bytes = bytes;
        return 0;
    }
}

static int32_t mp_reserve_pages(MetalKvPagedPool *p, uint64_t extra) {
    if (p->pages_used > p->total_pages || extra > p->total_pages - p->pages_used) return -6;
    uint64_t need = p->pages_used + extra;
    if (need <= p->resident_pages) return 0;
    uint64_t target = p->resident_pages * 2u;
    if (target < need) target = need;
    if (target > p->total_pages) target = p->total_pages;
    uint64_t rows = target * p->kv_heads * METAL_KV_PAGE_TOKENS;
    uint64_t bytes = rows * p->head_dim * mp_elem_bytes(p->kv_dtype);
    for (uint64_t l = 0; l < p->depth; ++l) {
        if (mp_grow_buffer(p->k_pool[l], bytes) || mp_grow_buffer(p->v_pool[l], bytes)) return -53;
        if (p->kv_dtype == 2 &&
            (mp_grow_buffer(p->k_scale_pool[l], rows * sizeof(float)) ||
             mp_grow_buffer(p->v_scale_pool[l], rows * sizeof(float)))) return -53;
    }
    p->resident_pages = target;
    return 0;
}

static int32_t mp_alloc_page(MetalKvPagedPool *p) {
    for (uint64_t i = 0u; i < p->resident_pages; ++i) {
        if (p->h_page_refcount[i] == 0u) {
            p->h_page_refcount[i] = 1u;
            p->pages_used += 1u;
            return (int32_t)i;
        }
    }
    return -1;
}

static int32_t mp_command_error(NSError *error) {
    if ([error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
        error.code == MTLCommandBufferErrorOutOfMemory) return -52;
    return -51;
}

static int32_t mp_submit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return 0;
    NSError *error = cb.error;
    if (error) fprintf(stderr, "marrow_metal_paged: %s\n", error.localizedDescription.UTF8String);
    return mp_command_error(error);
}

/* The GPU reads the new table during decode. A failed blit must not leave
   the next request pointing at a partial copy. Unwind repeated slots last first. */
static void mp_rollback_pages(MetalKvPagedPool *p, const uint64_t *slots,
                              const int32_t *previous, uint64_t count) {
    while (count > 0u) {
        uint64_t b = --count;
        uint64_t sl = slots[b];
        uint64_t block = p->h_slot_pos[sl] / METAL_KV_PAGE_TOKENS;
        int32_t *entry = &p->h_block_table[sl * p->max_blocks_per_seq + block];
        if (*entry == previous[b]) continue;
        if (--p->h_page_refcount[*entry] == 0u) p->pages_used--;
        if (previous[b] >= 0) p->h_page_refcount[previous[b]]++;
        *entry = previous[b];
    }
}

static void mp_free_slot_pages(MetalKvPagedPool *p, uint64_t slot) {
    if (slot >= p->max_batch) return;
    uint64_t base = slot * p->max_blocks_per_seq;
    for (uint64_t b = 0u; b < p->max_blocks_per_seq; ++b) {
        int32_t pb = p->h_block_table[base + b];
        if (pb >= 0 && (uint64_t)pb < p->total_pages) {
            if (p->h_page_refcount[pb] > 0u) {
                p->h_page_refcount[pb] -= 1u;
                if (p->h_page_refcount[pb] == 0u && p->pages_used > 0u) p->pages_used -= 1u;
            }
        }
        p->h_block_table[base + b] = -1;
    }
    p->h_slot_pos[slot] = 0u;
}

void marrow_metal_kv_batch_close(uint64_t pool_handle) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p) return;
    if (p->k_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->k_pool[l]) marrow_metal_train_free(p->k_pool[l]); free(p->k_pool); }
    if (p->v_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->v_pool[l]) marrow_metal_train_free(p->v_pool[l]); free(p->v_pool); }
    if (p->k_scale_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->k_scale_pool[l]) marrow_metal_train_free(p->k_scale_pool[l]); free(p->k_scale_pool); }
    if (p->v_scale_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->v_scale_pool[l]) marrow_metal_train_free(p->v_scale_pool[l]); free(p->v_scale_pool); }
    if (p->h_block_table) free(p->h_block_table);
    if (p->h_slot_pos) free(p->h_slot_pos);
    if (p->h_page_refcount) free(p->h_page_refcount);
    if (p->h_tbl_tmp) free(p->h_tbl_tmp);
    if (p->h_pos_tmp) free(p->h_pos_tmp);
    if (p->d_block_table) marrow_metal_train_free(p->d_block_table);
    if (p->d_slot_pos) marrow_metal_train_free(p->d_slot_pos);
    if (p->d_tokens) marrow_metal_train_free(p->d_tokens);
    if (p->d_x) marrow_metal_train_free(p->d_x);
    if (p->d_h) marrow_metal_train_free(p->d_h);
    if (p->d_q_in) marrow_metal_train_free(p->d_q_in);
    if (p->d_k_in) marrow_metal_train_free(p->d_k_in);
    if (p->d_v_in) marrow_metal_train_free(p->d_v_in);
    if (p->d_q_rot) marrow_metal_train_free(p->d_q_rot);
    if (p->d_attn_out) marrow_metal_train_free(p->d_attn_out);
    if (p->d_gate) marrow_metal_train_free(p->d_gate);
    if (p->d_up) marrow_metal_train_free(p->d_up);
    if (p->d_logits) marrow_metal_train_free(p->d_logits);
    if (p->d_dummy) marrow_metal_train_free(p->d_dummy);
    if (p->c_tokens) marrow_metal_train_free(p->c_tokens);
    if (p->c_x) marrow_metal_train_free(p->c_x);
    if (p->c_x_f16) marrow_metal_train_free(p->c_x_f16);
    if (p->d_split_kv) marrow_metal_train_free(p->d_split_kv);
    p->d_split_kv = 0u;
    p->split_kv_bytes = 0u;
    if (p->c_h) marrow_metal_train_free(p->c_h);
    if (p->c_q_in) marrow_metal_train_free(p->c_q_in);
    if (p->c_k_in) marrow_metal_train_free(p->c_k_in);
    if (p->c_v_in) marrow_metal_train_free(p->c_v_in);
    if (p->c_q_rot) marrow_metal_train_free(p->c_q_rot);
    if (p->c_attn_out) marrow_metal_train_free(p->c_attn_out);
    if (p->c_gate) marrow_metal_train_free(p->c_gate);
    if (p->c_up) marrow_metal_train_free(p->c_up);
    memset(p, 0, sizeof(MetalKvPagedPool));
}

static void mp_close_session_aux_pools(uint64_t sidx) {
    if (sidx >= (uint64_t)METAL_KV_MAX_SESSIONS) return;
    if (g_mt_embed_pools[sidx]) { marrow_metal_kv_batch_close(g_mt_embed_pools[sidx]); g_mt_embed_pools[sidx] = 0u; }
    if (g_mt_arch_pools[sidx]) { marrow_metal_kv_batch_close(g_mt_arch_pools[sidx]); g_mt_arch_pools[sidx] = 0u; }
    if (g_mt_raw_pools[sidx]) { marrow_metal_kv_batch_close(g_mt_raw_pools[sidx]); g_mt_raw_pools[sidx] = 0u; }
}

int32_t marrow_metal_kv_batch_create(
    uint64_t session_handle, uint64_t max_batch, uint64_t max_seq, uint64_t total_pages, uint64_t *out_pool
) {
    @autoreleasepool {
        if (mp_ensure_init() != 0) return -1;
        MetalKvSession *s = mt_kv_get(session_handle);
        if (!s || !s->finalized || !out_pool) return -1;
        if (max_batch == 0u || max_batch > METAL_KV_MAX_BATCH || max_seq == 0u || max_seq > 32768u) return -2;
        uint64_t max_blocks = (max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
        const int automatic = total_pages == 0u;
        if (automatic) total_pages = max_batch * max_blocks;
        int32_t idx = -1;
        for (int32_t i = 0; i < METAL_KV_MAX_PAGED_POOLS; ++i) {
            if (!g_mt_kv_paged[i].active) { idx = i; break; }
        }
        if (idx < 0) return -3;
        MetalKvPagedPool *p = &g_mt_kv_paged[idx];
        memset(p, 0, sizeof(MetalKvPagedPool));
        p->active = 1;
        /* Paged pool supports F32 (0), FP16 (1), and INT8 (2), mapping Q4_0 (3) to INT8 like CUDA. */
        int32_t eff_dt = (s->kv_dtype == 1) ? 1 : ((s->kv_dtype == 2 || s->kv_dtype == 3) ? 2 : 0);
        p->kv_dtype = eff_dt;
        p->session_handle = session_handle;
        p->max_batch = max_batch;
        p->max_seq = max_seq;
        p->max_blocks_per_seq = max_blocks;
        p->total_pages = total_pages;
        /* Automatic pools start with up to 8192 tokens shared across slots.
           Explicit budgets (including single-sequence raw pools) stay eager. */
        const uint64_t initial = 8192u / METAL_KV_PAGE_TOKENS;
        p->resident_pages = automatic && total_pages > initial ? initial : total_pages;
        p->depth = s->depth;
        p->kv_heads = s->kv_heads;
        p->head_dim = s->head_dim;

        p->k_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        p->v_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        if (p->kv_dtype == 2) {
            p->k_scale_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
            p->v_scale_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        }
        p->h_block_table = (int32_t *)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
        p->h_slot_pos = (uint32_t *)calloc((size_t)max_batch, sizeof(uint32_t));
        p->h_page_refcount = (uint32_t *)calloc((size_t)total_pages, sizeof(uint32_t));
        p->h_tbl_tmp = (int32_t *)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
        p->h_pos_tmp = (uint32_t *)calloc((size_t)max_batch, sizeof(uint32_t));
        if (!p->k_pool || !p->v_pool || !p->h_block_table || !p->h_slot_pos || !p->h_page_refcount || !p->h_tbl_tmp || !p->h_pos_tmp ||
            (p->kv_dtype == 2 && (!p->k_scale_pool || !p->v_scale_pool))) {
            marrow_metal_kv_batch_close((uint64_t)(idx + 1));
            return -4;
        }
        for (uint64_t i = 0u; i < max_batch * max_blocks; ++i) p->h_block_table[i] = -1;

        uint64_t layer_elems = p->resident_pages * s->kv_heads * METAL_KV_PAGE_TOKENS * s->head_dim;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        uint64_t scale_elems = p->resident_pages * s->kv_heads * METAL_KV_PAGE_TOKENS;
        uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
        int32_t rc = 0;
        for (uint64_t l = 0u; l < s->depth; ++l) {
            rc |= marrow_metal_train_alloc(layer_elems * eb, &p->k_pool[l]);
            rc |= marrow_metal_train_alloc(layer_elems * eb, &p->v_pool[l]);
            if (p->kv_dtype == 2) {
                rc |= marrow_metal_train_alloc(scale_elems * sizeof(float), &p->k_scale_pool[l]);
                rc |= marrow_metal_train_alloc(scale_elems * sizeof(float), &p->v_scale_pool[l]);
            }
        }
        rc |= marrow_metal_train_alloc(max_batch * max_blocks * sizeof(int32_t), &p->d_block_table);
        rc |= marrow_metal_train_alloc(max_batch * sizeof(uint32_t), &p->d_slot_pos);
        rc |= marrow_metal_train_alloc(max_batch * sizeof(uint32_t), &p->d_tokens);
        rc |= marrow_metal_train_alloc(max_batch * s->dim * sizeof(float), &p->d_x);
        rc |= marrow_metal_train_alloc(max_batch * s->dim * sizeof(float), &p->d_h);
        rc |= marrow_metal_train_alloc(max_batch * qd * sizeof(float), &p->d_q_in);
        rc |= marrow_metal_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_k_in);
        rc |= marrow_metal_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_v_in);
        rc |= marrow_metal_train_alloc(max_batch * qd * sizeof(float), &p->d_q_rot);
        rc |= marrow_metal_train_alloc(max_batch * qd * sizeof(float), &p->d_attn_out);
        rc |= marrow_metal_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_gate);
        rc |= marrow_metal_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_up);
        rc |= marrow_metal_train_alloc(max_batch * s->vocab * sizeof(float), &p->d_logits);
        rc |= marrow_metal_train_alloc(64u, &p->d_dummy);
        if (rc != 0) {
            marrow_metal_kv_batch_close((uint64_t)(idx + 1));
            return -5;
        }
        *out_pool = (uint64_t)(idx + 1);
        return 0;
    }
}

int32_t marrow_metal_kv_batch_reset_slot(uint64_t pool_handle, uint64_t slot) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p || slot >= p->max_batch) return -1;
    mp_free_slot_pages(p, slot);
    return 0;
}

int32_t marrow_metal_kv_batch_fork_slot(uint64_t pool_handle, uint64_t src_slot, uint64_t dst_slot) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p || src_slot >= p->max_batch || dst_slot >= p->max_batch) return -1;
    if (src_slot == dst_slot) return 0;
    mp_free_slot_pages(p, dst_slot);
    uint64_t sb = src_slot * p->max_blocks_per_seq;
    uint64_t db = dst_slot * p->max_blocks_per_seq;
    for (uint64_t b = 0u; b < p->max_blocks_per_seq; ++b) {
        int32_t pb = p->h_block_table[sb + b];
        p->h_block_table[db + b] = pb;
        if (pb >= 0 && (uint64_t)pb < p->total_pages) p->h_page_refcount[pb] += 1u;
    }
    p->h_slot_pos[dst_slot] = p->h_slot_pos[src_slot];
    return 0;
}

uint64_t marrow_metal_kv_batch_slot_pos(uint64_t pool_handle, uint64_t slot) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p || slot >= p->max_batch) return 0u;
    return (uint64_t)p->h_slot_pos[slot];
}

void marrow_metal_kv_batch_stats(uint64_t pool_handle, uint64_t *out_used, uint64_t *out_total) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (out_used) *out_used = p ? p->pages_used : 0u;
    if (out_total) *out_total = p ? p->total_pages : 0u;
}

static void mp_encode_linear(
    id<MTLComputeCommandEncoder> e,
    const MetalKvWeight *w,
    uint64_t d_x, uint64_t d_y, uint64_t dummy,
    uint64_t m, uint64_t n, uint64_t k, int32_t add_to_out
) {
    if (m >= 8u && w->kind <= 4 && g_mt_kv_lib != nil) {
        mt_kv_encode_linear(e, w, d_x, 0u, d_y, m, n, k, add_to_out, 0);
        return;
    }
    if (w->kind == 4 && w->d_q != 0u && g_mt_kv_gguf_gemv) {
        struct { uint64_t n, k; int32_t ggml_type, add_to_out; } gp = { n, k, w->ggml_type, add_to_out };
        [e setComputePipelineState:g_mt_kv_gguf_gemv];
        [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(w->d_q) offset:0 atIndex:1];
        [e setBuffer:mt_buf(d_y) offset:0 atIndex:2];
        [e setBytes:&gp length:sizeof(gp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 3u) / 4u), (NSUInteger)m, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    id<MTLBuffer> bw = (w->kind == 1) ? mt_buf(w->d_f16) : (w->kind >= 2) ? mt_buf(w->d_q) : mt_buf(w->d_f32);
    id<MTLBuffer> bs = (w->kind >= 2 && w->d_scales) ? mt_buf(w->d_scales) : mt_buf(dummy);
    id<MTLBuffer> bz = (w->kind == 3 && w->d_zeros) ? mt_buf(w->d_zeros) : mt_buf(dummy);
    struct { uint64_t m, n, k, gs; uint32_t kind; int32_t add; } lp = { m, n, k, w->group_size ? w->group_size : 1u, (uint32_t)w->kind, add_to_out };
    [e setComputePipelineState:g_mp_lin];
    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
    [e setBuffer:bw offset:0 atIndex:1];
    [e setBuffer:bs offset:0 atIndex:2];
    [e setBuffer:bz offset:0 atIndex:3];
    [e setBuffer:mt_buf(d_y) offset:0 atIndex:4];
    [e setBytes:&lp length:sizeof(lp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(((n + 3u) / 4u) * m), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int32_t mp_encode_batch_body(
    id<MTLComputeCommandEncoder> e,
    MetalKvPagedPool *p, const MetalKvSession *s, uint64_t batch_n, int32_t run_final_norm
) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    const MetalKvWeight *we = &s->weights[0];
    if (we->kind == 4 && we->d_q != 0u && g_mt_kv_gguf_emb) {
        struct { uint64_t n_ids, dim; int32_t ggml_type, _pad; } egp = { batch_n, s->dim, we->ggml_type, 0 };
        [e setComputePipelineState:g_mt_kv_gguf_emb];
        [e setBuffer:mt_buf(we->d_q) offset:0 atIndex:0];
        [e setBuffer:mt_buf(p->d_tokens) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:2];
        [e setBytes:&egp length:sizeof(egp) atIndex:3];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        id<MTLBuffer> bwe = (we->kind == 1) ? mt_buf(we->d_f16) : (we->kind >= 2) ? mt_buf(we->d_q) : mt_buf(we->d_f32);
        id<MTLBuffer> bse = (we->kind >= 2 && we->d_scales) ? mt_buf(we->d_scales) : mt_buf(p->d_dummy);
        id<MTLBuffer> bze = (we->kind == 3 && we->d_zeros) ? mt_buf(we->d_zeros) : mt_buf(p->d_dummy);
        struct { uint64_t n_ids, dim, gs; uint32_t kind, pad; } ep = { batch_n, s->dim, we->group_size ? we->group_size : 1u, (uint32_t)we->kind, 0u };
        [e setComputePipelineState:g_mp_emb];
        [e setBuffer:bwe offset:0 atIndex:0]; [e setBuffer:bse offset:0 atIndex:1]; [e setBuffer:bze offset:0 atIndex:2];
        [e setBuffer:mt_buf(p->d_tokens) offset:0 atIndex:3]; [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:4];
        [e setBytes:&ep length:sizeof(ep) atIndex:5];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (s->rmsnorm_unit_offset && g_mt_kv_scale) {
        struct { uint64_t n; float scale; uint32_t _pad; } esc = { batch_n * s->dim, sqrtf((float)s->dim), 0u };
        [e setComputePipelineState:g_mt_kv_scale];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0];
        [e setBytes:&esc length:sizeof(esc) atIndex:1];
        [e dispatchThreads:MTLSizeMake((NSUInteger)esc.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    float scale = 1.0f / sqrtf((float)s->head_dim);
    for (uint64_t l = 0u; l < s->depth; ++l) {
        uint64_t bw = 1u + l * 9u;
        struct { uint64_t rows, cols; float eps; int32_t uoff; } rp = { batch_n, s->dim, s->eps, s->rmsnorm_unit_offset };
        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[bw].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        mp_encode_linear(e, &s->weights[bw + 1u], p->d_h, p->d_q_in, p->d_dummy, batch_n, qd, s->dim, 0);
        mp_encode_linear(e, &s->weights[bw + 2u], p->d_h, p->d_k_in, p->d_dummy, batch_n, s->kv_dim, s->dim, 0);
        mp_encode_linear(e, &s->weights[bw + 3u], p->d_h, p->d_v_in, p->d_dummy, batch_n, s->kv_dim, s->dim, 0);

        if (s->d_q_bias[l]) {
            struct { uint64_t r, c; } bp = { batch_n, qd };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_q_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * qd), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_k_bias[l]) {
            struct { uint64_t r, c; } bp = { batch_n, s->kv_dim };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_k_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_v_bias[l]) {
            struct { uint64_t r, c; } bp = { batch_n, s->kv_dim };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->d_v_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_v_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_q_norm[l]) {
            struct { uint64_t rows, cols; float eps; int32_t uoff; } qnp = { batch_n * s->heads, s->head_dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mp_rms]; [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_q_norm[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:2]; [e setBytes:&qnp length:sizeof(qnp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_k_norm[l]) {
            struct { uint64_t rows, cols; float eps; int32_t uoff; } knp = { batch_n * s->kv_heads, s->head_dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mp_rms]; [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_k_norm[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:2]; [e setBytes:&knp length:sizeof(knp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        struct { uint64_t bn, mb, h, kvh, hd; float ms; uint32_t dt; } rqp = { batch_n, p->max_blocks_per_seq, s->heads, s->kv_heads, s->head_dim, s->rope_mscale, (uint32_t)p->kv_dtype };
        [e setComputePipelineState:g_mp_rope_q];
        [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->d_q_rot) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:2]; [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:3];
        [e setBytes:&rqp length:sizeof(rqp) atIndex:4];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->heads * (s->head_dim >> 1)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> bks = (p->kv_dtype == 2) ? mt_buf(p->k_scale_pool[l]) : mt_buf(p->d_dummy);
        id<MTLBuffer> bvs = (p->kv_dtype == 2) ? mt_buf(p->v_scale_pool[l]) : mt_buf(p->d_dummy);
        [e setComputePipelineState:g_mp_kv_append];
        [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->d_v_in) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:2]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:3];
        [e setBuffer:bks offset:0 atIndex:4]; [e setBuffer:bvs offset:0 atIndex:5];
        [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:6]; [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:7];
        [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:8]; [e setBytes:&rqp length:sizeof(rqp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint64_t eff_win = 0u;
        if (s->sliding_window > 0u) {
            int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
            if (is_local) eff_win = s->sliding_window;
        }
        struct { uint64_t bn, mb, h, kvh, hd, win; float sc, cap; uint32_t dt, pad; } sp = {
            batch_n, p->max_blocks_per_seq, s->heads, s->kv_heads, s->head_dim, eff_win, scale, s->attn_logit_softcap, (uint32_t)p->kv_dtype, 0u
        };
        uint64_t max_kv_len = 0u;
        for (uint64_t b = 0u; b < batch_n; ++b) {
            uint64_t kl = (uint64_t)p->h_pos_tmp[b] + 1u;
            if (kl > max_kv_len) max_kv_len = kl;
        }
        if (batch_n <= 4u && max_kv_len >= 512u && s->head_dim <= 256u && g_mp_sdpa_split && g_mp_sdpa_combine) {
            uint64_t n_splits = (max_kv_len + 255u) / 256u;
            uint64_t need_b = batch_n * s->heads * n_splits * (s->head_dim + 2u) * sizeof(float);
            if (!p->d_split_kv || p->split_kv_bytes < need_b) {
                uint64_t new_b = need_b < (1u << 20) ? (1u << 20) : (need_b * 2u);
                if (p->d_split_kv) marrow_metal_train_free(p->d_split_kv);
                p->d_split_kv = 0u;
                p->split_kv_bytes = 0u;
                if (marrow_metal_train_alloc(new_b, &p->d_split_kv) == 0) p->split_kv_bytes = new_b;
            }
            if (p->d_split_kv) {
                struct { uint64_t bn, mb, h, kvh, hd, win, ns; float sc, cap; uint32_t dt, pad; } ssp = {
                    batch_n, p->max_blocks_per_seq, s->heads, s->kv_heads, s->head_dim, eff_win, n_splits, scale, s->attn_logit_softcap, (uint32_t)p->kv_dtype, 0u
                };
                [e setComputePipelineState:g_mp_sdpa_split];
                [e setBuffer:mt_buf(p->d_q_rot) offset:0 atIndex:0];
                [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:2];
                [e setBuffer:bks offset:0 atIndex:3]; [e setBuffer:bvs offset:0 atIndex:4];
                [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:5]; [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:6];
                [e setBuffer:mt_buf(p->d_split_kv) offset:0 atIndex:7]; [e setBytes:&ssp length:sizeof(ssp) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), (NSUInteger)n_splits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e setComputePipelineState:g_mp_sdpa_combine];
                [e setBuffer:mt_buf(p->d_split_kv) offset:0 atIndex:0];
                [e setBuffer:mt_buf(p->d_attn_out) offset:0 atIndex:1]; [e setBytes:&ssp length:sizeof(ssp) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [e setComputePipelineState:g_mp_sdpa];
                [e setBuffer:mt_buf(p->d_q_rot) offset:0 atIndex:0];
                [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:2];
                [e setBuffer:bks offset:0 atIndex:3]; [e setBuffer:bvs offset:0 atIndex:4];
                [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:5]; [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:6];
                [e setBuffer:mt_buf(p->d_attn_out) offset:0 atIndex:7]; [e setBytes:&sp length:sizeof(sp) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        } else {
            [e setComputePipelineState:g_mp_sdpa];
            [e setBuffer:mt_buf(p->d_q_rot) offset:0 atIndex:0];
            [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:2];
            [e setBuffer:bks offset:0 atIndex:3]; [e setBuffer:bvs offset:0 atIndex:4];
            [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:5]; [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:6];
            [e setBuffer:mt_buf(p->d_attn_out) offset:0 atIndex:7]; [e setBytes:&sp length:sizeof(sp) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        if (s->d_post_attn_norm && s->d_post_attn_norm[l] && g_mt_kv_rms_add) {
            mp_encode_linear(e, &s->weights[bw + 4u], p->d_attn_out, p->d_q_in, p->d_dummy, batch_n, s->dim, qd, 0);
            struct { uint64_t rows, cols; float eps; int32_t uoff; } rap = { batch_n, s->dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mt_kv_rms_add];
            [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_post_attn_norm[l]) offset:0 atIndex:1];
            [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:2]; [e setBytes:&rap length:sizeof(rap) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            mp_encode_linear(e, &s->weights[bw + 4u], p->d_attn_out, p->d_x, p->d_dummy, batch_n, s->dim, qd, 1);
        }

        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[bw + 5u].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        mp_encode_linear(e, &s->weights[bw + 6u], p->d_h, p->d_gate, p->d_dummy, batch_n, s->hidden, s->dim, 0);
        mp_encode_linear(e, &s->weights[bw + 7u], p->d_h, p->d_up, p->d_dummy, batch_n, s->hidden, s->dim, 0);
        struct { uint64_t n; int32_t act, pad; } ap = { batch_n * s->hidden, s->ffn_act, 0 };
        [e setComputePipelineState:g_mp_act];
        [e setBuffer:mt_buf(p->d_gate) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->d_up) offset:0 atIndex:1];
        [e setBytes:&ap length:sizeof(ap) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)ap.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (s->d_post_ffn_norm && s->d_post_ffn_norm[l] && g_mt_kv_rms_add) {
            mp_encode_linear(e, &s->weights[bw + 8u], p->d_gate, p->d_q_in, p->d_dummy, batch_n, s->dim, s->hidden, 0);
            struct { uint64_t rows, cols; float eps; int32_t uoff; } rap = { batch_n, s->dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mt_kv_rms_add];
            [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_post_ffn_norm[l]) offset:0 atIndex:1];
            [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:2]; [e setBytes:&rap length:sizeof(rap) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            mp_encode_linear(e, &s->weights[bw + 8u], p->d_gate, p->d_x, p->d_dummy, batch_n, s->dim, s->hidden, 1);
        }
    }
    if (run_final_norm) {
        struct { uint64_t rows, cols; float eps; int32_t uoff; } rpf = { batch_n, s->dim, s->eps, s->rmsnorm_unit_offset };
        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2]; [e setBytes:&rpf length:sizeof(rpf) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 0;
}

/* Pre-validate every slot and check page capacity before mutating h_block_table / h_page_refcount. */
static int32_t mp_prevalidate_batch_pages(MetalKvPagedPool *p, const uint64_t *slots, uint64_t batch_n) {
    uint64_t need_pages = 0u;
    int32_t cow_pages[METAL_KV_MAX_BATCH];
    uint64_t cow_count = 0u;
    for (uint64_t b = 0u; b < batch_n; ++b) {
        uint64_t sl = slots[b];
        if (sl >= p->max_batch) return -4;
        uint32_t pos = p->h_slot_pos[sl];
        if ((uint64_t)pos >= p->max_seq) return -5;
        uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
        if (lblk >= p->max_blocks_per_seq) return -5;
        int32_t cur_p = p->h_block_table[sl * p->max_blocks_per_seq + lblk];
        if (cur_p < 0) {
            int dup_alloc = 0;
            for (uint64_t k = 0u; k < b; ++k) {
                if (slots[k] == sl) { dup_alloc = 1; break; }
            }
            if (!dup_alloc) need_pages += 1u;
        } else if ((uint64_t)cur_p < p->total_pages && p->h_page_refcount[cur_p] > 1u) {
            int dup_slot = 0;
            for (uint64_t k = 0u; k < b; ++k) {
                if (slots[k] == sl) { dup_slot = 1; break; }
            }
            if (!dup_slot) {
                uint32_t prior_splits = 0u;
                for (uint64_t c = 0u; c < cow_count; ++c) {
                    if (cow_pages[c] == cur_p) prior_splits += 1u;
                }
                if (p->h_page_refcount[cur_p] > prior_splits + 1u) {
                    cow_pages[cow_count++] = cur_p;
                    need_pages += 1u;
                }
            }
        }
    }
    return mp_reserve_pages(p, need_pages);
}

int32_t marrow_metal_kv_batch_decode_step(
    uint64_t pool_handle, const uint32_t *tokens, const uint64_t *slots, uint64_t batch_n, float *logits_out
) {
    @autoreleasepool {
        MetalKvPagedPool *p = mp_get_pool(pool_handle);
        if (!p || !tokens || !slots || !logits_out || batch_n == 0u || batch_n > p->max_batch) return -1;
        MetalKvSession *s = mt_kv_get(p->session_handle);
        if (!s || !s->finalized) return -2;
        int32_t vrc = mp_prevalidate_batch_pages(p, slots, batch_n);
        if (vrc != 0) return vrc;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        int32_t previous[METAL_KV_MAX_BATCH];
        id<MTLBlitCommandEncoder> cow_blit = nil;
        for (uint64_t b = 0u; b < batch_n; ++b) {
            uint64_t sl = slots[b];
            uint32_t pos = p->h_slot_pos[sl];
            uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
            int32_t *row = &p->h_block_table[sl * p->max_blocks_per_seq];
            previous[b] = row[lblk];
            if (row[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) {
                    if (cow_blit) [cow_blit endEncoding];
                    mp_rollback_pages(p, slots, previous, b);
                    return -6;
                }
                row[lblk] = np;
            } else if (p->h_page_refcount[row[lblk]] > 1u) {
                int32_t old_p = row[lblk];
                int32_t new_p = mp_alloc_page(p);
                if (new_p < 0) {
                    if (cow_blit) [cow_blit endEncoding];
                    mp_rollback_pages(p, slots, previous, b);
                    return -6;
                }
                uint64_t page_bytes = p->kv_heads * METAL_KV_PAGE_TOKENS * p->head_dim * eb;
                uint64_t so = (uint64_t)old_p * page_bytes;
                uint64_t doff = (uint64_t)new_p * page_bytes;
                if (!cow_blit) cow_blit = [cb blitCommandEncoder];
                for (uint64_t l = 0u; l < p->depth; ++l) {
                    [cow_blit copyFromBuffer:mt_buf(p->k_pool[l]) sourceOffset:so toBuffer:mt_buf(p->k_pool[l]) destinationOffset:doff size:page_bytes];
                    [cow_blit copyFromBuffer:mt_buf(p->v_pool[l]) sourceOffset:so toBuffer:mt_buf(p->v_pool[l]) destinationOffset:doff size:page_bytes];
                    if (p->kv_dtype == 2) {
                        uint64_t sbytes = p->kv_heads * METAL_KV_PAGE_TOKENS * sizeof(float);
                        uint64_t sso = (uint64_t)old_p * sbytes;
                        uint64_t sdo = (uint64_t)new_p * sbytes;
                        [cow_blit copyFromBuffer:mt_buf(p->k_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->k_scale_pool[l]) destinationOffset:sdo size:sbytes];
                        [cow_blit copyFromBuffer:mt_buf(p->v_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->v_scale_pool[l]) destinationOffset:sdo size:sbytes];
                    }
                }
                p->h_page_refcount[old_p] -= 1u;
                row[lblk] = new_p;
            }
            memcpy(&p->h_tbl_tmp[b * p->max_blocks_per_seq], row, (size_t)p->max_blocks_per_seq * sizeof(int32_t));
            p->h_pos_tmp[b] = pos;
        }
        if (cow_blit) [cow_blit endEncoding];
        memcpy([mt_buf(p->d_block_table) contents], p->h_tbl_tmp, (size_t)(batch_n * p->max_blocks_per_seq * sizeof(int32_t)));
        memcpy([mt_buf(p->d_slot_pos) contents], p->h_pos_tmp, (size_t)(batch_n * sizeof(uint32_t)));
        memcpy([mt_buf(p->d_tokens) contents], tokens, (size_t)(batch_n * sizeof(uint32_t)));

        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        mp_encode_batch_body(e, p, s, batch_n, 1);
        const MetalKvWeight *w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
            ? &s->weights[0] : &s->weights[s->n_weights - 1u];
        mp_encode_linear(e, w_lm, p->d_h, p->d_logits, p->d_dummy, batch_n, s->vocab, s->dim, 0);
        if (s->final_logit_softcap > 0.0f && g_mp_softcap) {
            struct { uint64_t n; float cap; uint32_t pad; } scp = { batch_n * s->vocab, s->final_logit_softcap, 0u };
            [e setComputePipelineState:g_mp_softcap];
            [e setBuffer:mt_buf(p->d_logits) offset:0 atIndex:0];
            [e setBytes:&scp length:sizeof(scp) atIndex:1];
            [e dispatchThreads:MTLSizeMake((NSUInteger)scp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding];
        int32_t result = mp_submit(cb);
        if (result != 0) {
            mp_rollback_pages(p, slots, previous, batch_n);
            return result;
        }
        memcpy(logits_out, [mt_buf(p->d_logits) contents], (size_t)(batch_n * s->vocab * sizeof(float)));
        for (uint64_t b = 0u; b < batch_n; ++b) p->h_slot_pos[slots[b]] += 1u;
        return 0;
    }
}

int32_t marrow_metal_kv_batch_prefill_slot(
    uint64_t pool_handle, uint64_t slot, const uint32_t *tokens, uint64_t seq_q
);

int32_t marrow_metal_kv_forward_hidden(
    uint64_t handle, const uint32_t *tokens, uint64_t seq_q, float *hidden_out
) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || !s->finalized || !tokens || !hidden_out || seq_q == 0u || seq_q > s->max_seq) return -1;
        if (mp_ensure_init() != 0) return -2;
        uint64_t sidx = (uint64_t)(s - g_mt_kv_sessions);
        if (sidx >= (uint64_t)METAL_KV_MAX_SESSIONS) return -3;
        uint64_t embed_pool = g_mt_embed_pools[sidx];
        if (embed_pool) {
            MetalKvPagedPool *existing = mp_get_pool(embed_pool);
            if (!existing || existing->session_handle != (sidx + 1u) || existing->max_seq < s->max_seq) {
                marrow_metal_kv_batch_close(embed_pool);
                embed_pool = 0u;
                g_mt_embed_pools[sidx] = 0u;
            }
        }
        int32_t rc = 0;
        if (!embed_pool) {
            uint64_t nblocks = (s->max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
            rc = marrow_metal_kv_batch_create(sidx + 1u, 1u, s->max_seq, nblocks + 2u, &embed_pool);
            if (rc != 0) return rc;
            g_mt_embed_pools[sidx] = embed_pool;
        }
        marrow_metal_kv_batch_reset_slot(embed_pool, 0u);
        rc = marrow_metal_kv_batch_prefill_slot(embed_pool, 0u, tokens, seq_q);
        if (rc != 0) return rc;
        MetalKvPagedPool *p = mp_get_pool(embed_pool);
        if (!p) return -4;
        /* Final RMSNorm on last token hidden state (stored in p->d_x after prefill). */
        struct { uint64_t rows, cols; float eps; int32_t uoff; } rpf = { 1u, s->dim, s->eps, s->rmsnorm_unit_offset };
        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0];
        [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2];
        [e setBytes:&rpf length:sizeof(rpf) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        int32_t result = mp_submit(cb);
        if (result != 0) return result;
        memcpy(hidden_out, [mt_buf(p->d_h) contents], (size_t)(s->dim * sizeof(float)));
        double norm_sq = 0.0;
        for (uint64_t i = 0u; i < s->dim; ++i) norm_sq += (double)hidden_out[i] * (double)hidden_out[i];
        if (norm_sq > 1e-18) {
            float inv = (float)(1.0 / sqrt(norm_sq));
            for (uint64_t i = 0u; i < s->dim; ++i) hidden_out[i] *= inv;
        }
        return 0;
    }
}

/* Single-sequence arch-override forward path on Metal (GeGLU, unit-offset RMSNorm, softcap, SWA). */
static int32_t mp_run_arch_single(MetalKvSession *s, const uint32_t *tokens, uint64_t seq_q, int32_t do_argmax) {
    @autoreleasepool {
        if (!s || !s->finalized || !tokens || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
        if (mp_ensure_init() != 0) return -2;
        uint64_t arch_pool = 0u;
        int32_t rc = 0;
        /* Reuse a persistent pool per session in g_mt_arch_pools[32]. */
        uint64_t sidx = (uint64_t)(s - g_mt_kv_sessions);
        if (sidx >= (uint64_t)METAL_KV_MAX_SESSIONS) return -3;
        arch_pool = g_mt_arch_pools[sidx];
        if (arch_pool) {
            MetalKvPagedPool *existing = mp_get_pool(arch_pool);
            if (!existing || existing->session_handle != (sidx + 1u) || existing->max_seq < s->max_seq) {
                marrow_metal_kv_batch_close(arch_pool);
                arch_pool = 0u;
                g_mt_arch_pools[sidx] = 0u;
            }
        }
        if (!arch_pool) {
            uint64_t nblocks = (s->max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
            rc = marrow_metal_kv_batch_create(sidx + 1u, 1u, s->max_seq, nblocks + 1u, &arch_pool);
            if (rc != 0) return rc;
            g_mt_arch_pools[sidx] = arch_pool;
        }
        if (s->pos == 0u) {
            marrow_metal_kv_batch_reset_slot(arch_pool, 0u);
        }
        /* Sync truncation if caller truncated session pos below pool pos. */
        MetalKvPagedPool *p = mp_get_pool(arch_pool);
        if (p && p->h_slot_pos[0] > (uint32_t)s->pos) {
            p->h_slot_pos[0] = (uint32_t)s->pos;
        }
        uint64_t slot0 = 0u;
        float *logits_tmp = (float *)malloc((size_t)s->vocab * sizeof(float));
        if (!logits_tmp) return -4;
        if (seq_q >= 8u) {
            rc = marrow_metal_kv_batch_prefill_slot(arch_pool, 0u, tokens, seq_q - 1u);
            if (rc == 0) {
                rc = marrow_metal_kv_batch_decode_step(arch_pool, &tokens[seq_q - 1u], &slot0, 1u, logits_tmp);
            }
        } else {
            for (uint64_t t = 0u; t < seq_q; ++t) {
                rc = marrow_metal_kv_batch_decode_step(arch_pool, &tokens[t], &slot0, 1u, logits_tmp);
                if (rc != 0) break;
            }
        }
        if (rc == 0) {
            memcpy([mt_buf(s->d_logits) contents], logits_tmp, (size_t)s->vocab * sizeof(float));
            if (do_argmax) {
                if (g_mt_kv_argmax && s->d_argmax) {
                    struct { uint64_t n; } ap = { s->vocab };
                    id<MTLCommandBuffer> acb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> ae = [acb computeCommandEncoder];
                    [ae setComputePipelineState:g_mt_kv_argmax];
                    [ae setBuffer:mt_buf(s->d_logits) offset:0 atIndex:0];
                    [ae setBuffer:mt_buf(s->d_argmax) offset:0 atIndex:1];
                    [ae setBytes:&ap length:sizeof(ap) atIndex:2];
                    [ae dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [ae endEncoding];
                    rc = mp_submit(acb);
                } else {
                    uint32_t best = 0u;
                    float best_v = -1.0e38f;
                    for (uint64_t i = 0u; i < s->vocab; ++i) {
                        if (logits_tmp[i] > best_v) { best_v = logits_tmp[i]; best = (uint32_t)i; }
                    }
                    memcpy([mt_buf(s->d_argmax) contents], &best, sizeof(uint32_t));
                }
            }
            if (rc == 0) s->pos += seq_q;
        }
        free(logits_tmp);
        return rc;
    }
}

static int32_t mp_ensure_chunk_bufs(MetalKvPagedPool *p, const MetalKvSession *s, uint64_t need_c);
static void mp_encode_chunk_body(id<MTLComputeCommandEncoder> e, MetalKvPagedPool *p, const MetalKvSession *s, uint64_t c, uint64_t pos0);

/* Runs embedding + layers 0..s->depth-1 (NO final RMSNorm, NO LM head, NO L2-norm)
 * for tokens[0..seq_q-1], writing [seq_q, dim] raw hidden states into hidden_out. */
int32_t marrow_metal_kv_e4_forward_raw_hidden(
    uint64_t handle, const uint32_t *tokens, uint64_t seq_q, float *hidden_out
) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || !s->finalized || !tokens || !hidden_out || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
        if (mp_ensure_init() != 0) return -2;
        uint64_t sidx = (uint64_t)(s - g_mt_kv_sessions);
        if (sidx >= (uint64_t)METAL_KV_MAX_SESSIONS) return -3;
        uint64_t raw_pool = g_mt_raw_pools[sidx];
        if (raw_pool) {
            MetalKvPagedPool *existing = mp_get_pool(raw_pool);
            if (!existing || existing->session_handle != (sidx + 1u) || existing->max_seq < s->max_seq) {
                marrow_metal_kv_batch_close(raw_pool);
                raw_pool = 0u;
                g_mt_raw_pools[sidx] = 0u;
            }
        }
        int32_t rc = 0;
        if (!raw_pool) {
            uint64_t nblocks = (s->max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
            rc = marrow_metal_kv_batch_create(sidx + 1u, 1u, s->max_seq, nblocks + 2u, &raw_pool);
            if (rc != 0) return rc;
            g_mt_raw_pools[sidx] = raw_pool;
        }
        if (s->pos == 0u) marrow_metal_kv_batch_reset_slot(raw_pool, 0u);
        MetalKvPagedPool *p = mp_get_pool(raw_pool);
        if (!p) return -4;
        uint64_t max_c = (seq_q < (uint64_t)METAL_KV_PREFILL_CHUNK) ? seq_q : (uint64_t)METAL_KV_PREFILL_CHUNK;
        if (max_c >= 2u && mp_ensure_chunk_bufs(p, s, max_c) == 0) {
            uint64_t done = 0u;
            while (done < seq_q) {
                uint64_t c = (seq_q - done < max_c) ? (seq_q - done) : max_c;
                uint64_t pos0 = (uint64_t)p->h_slot_pos[0];
                if (pos0 + c > p->max_seq) return -5;
                for (uint64_t t = 0u; t < c; ++t) {
                    uint64_t lblk = (pos0 + t) / METAL_KV_PAGE_TOKENS;
                    if (p->h_block_table[lblk] < 0) {
                        int32_t np = mp_alloc_page(p);
                        if (np < 0) return -6;
                        p->h_block_table[lblk] = np;
                    }
                }
                memcpy([mt_buf(p->d_block_table) contents], p->h_block_table, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)));
                memcpy([mt_buf(p->c_tokens) contents], tokens + done, (size_t)(c * sizeof(uint32_t)));
                id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                mp_encode_chunk_body(e, p, s, c, pos0);
                [e endEncoding];
                int32_t result = mp_submit(cb);
                if (result != 0) return result;
                memcpy(hidden_out + done * s->dim, [mt_buf(p->c_x) contents], (size_t)(c * s->dim * sizeof(float)));
                p->h_slot_pos[0] = (uint32_t)(pos0 + c);
                s->pos = (uint64_t)p->h_slot_pos[0];
                done += c;
            }
            return 0;
        }
        for (uint64_t t = 0u; t < seq_q; ++t) {
            uint32_t pos = p->h_slot_pos[0];
            if ((uint64_t)pos >= p->max_seq) return -5;
            uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
            if (p->h_block_table[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) return -6;
                p->h_block_table[lblk] = np;
            }
            memcpy([mt_buf(p->d_block_table) contents], p->h_block_table, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)));
            memcpy([mt_buf(p->d_slot_pos) contents], &pos, sizeof(uint32_t));
            memcpy([mt_buf(p->d_tokens) contents], &tokens[t], sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            mp_encode_batch_body(e, p, s, 1u, 0);
            [e endEncoding];
            int32_t result = mp_submit(cb);
            if (result != 0) return result;
            memcpy(hidden_out + t * s->dim, [mt_buf(p->d_x) contents], (size_t)(s->dim * sizeof(float)));
            p->h_slot_pos[0] = pos + 1u;
            s->pos = (uint64_t)p->h_slot_pos[0];
        }
        return 0;
    }
}

int32_t marrow_metal_kv_batch_step_no_logits(
    uint64_t pool_handle, const uint32_t *tokens, const uint64_t *slots, uint64_t batch_n
) {
    @autoreleasepool {
        MetalKvPagedPool *p = mp_get_pool(pool_handle);
        if (!p || !tokens || !slots || batch_n == 0u || batch_n > p->max_batch) return -1;
        MetalKvSession *s = mt_kv_get(p->session_handle);
        if (!s || !s->finalized) return -2;
        int32_t vrc = mp_prevalidate_batch_pages(p, slots, batch_n);
        if (vrc != 0) return vrc;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        for (uint64_t b = 0u; b < batch_n; ++b) {
            uint64_t sl = slots[b];
            uint32_t pos = p->h_slot_pos[sl];
            uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
            int32_t *row = &p->h_block_table[sl * p->max_blocks_per_seq];
            if (row[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) return -6;
                row[lblk] = np;
            } else if (p->h_page_refcount[row[lblk]] > 1u) {
                int32_t old_p = row[lblk];
                int32_t new_p = mp_alloc_page(p);
                if (new_p < 0) return -6;
                uint64_t page_bytes = p->kv_heads * METAL_KV_PAGE_TOKENS * p->head_dim * eb;
                uint64_t so = (uint64_t)old_p * page_bytes;
                uint64_t doff = (uint64_t)new_p * page_bytes;
                id<MTLCommandBuffer> bcb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                for (uint64_t l = 0u; l < p->depth; ++l) {
                    [blit copyFromBuffer:mt_buf(p->k_pool[l]) sourceOffset:so toBuffer:mt_buf(p->k_pool[l]) destinationOffset:doff size:page_bytes];
                    [blit copyFromBuffer:mt_buf(p->v_pool[l]) sourceOffset:so toBuffer:mt_buf(p->v_pool[l]) destinationOffset:doff size:page_bytes];
                    if (p->kv_dtype == 2) {
                        uint64_t sbytes = p->kv_heads * METAL_KV_PAGE_TOKENS * sizeof(float);
                        uint64_t sso = (uint64_t)old_p * sbytes;
                        uint64_t sdo = (uint64_t)new_p * sbytes;
                        [blit copyFromBuffer:mt_buf(p->k_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->k_scale_pool[l]) destinationOffset:sdo size:sbytes];
                        [blit copyFromBuffer:mt_buf(p->v_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->v_scale_pool[l]) destinationOffset:sdo size:sbytes];
                    }
                }
                [blit endEncoding];
                int32_t copy_result = mp_submit(bcb);
                if (copy_result != 0) {
                    p->h_page_refcount[new_p] = 0u;
                    p->pages_used--;
                    return copy_result;
                }
                p->h_page_refcount[old_p] -= 1u;
                row[lblk] = new_p;
            }
            memcpy(&p->h_tbl_tmp[b * p->max_blocks_per_seq], row, (size_t)p->max_blocks_per_seq * sizeof(int32_t));
            p->h_pos_tmp[b] = pos;
        }
        memcpy([mt_buf(p->d_block_table) contents], p->h_tbl_tmp, (size_t)(batch_n * p->max_blocks_per_seq * sizeof(int32_t)));
        memcpy([mt_buf(p->d_slot_pos) contents], p->h_pos_tmp, (size_t)(batch_n * sizeof(uint32_t)));
        memcpy([mt_buf(p->d_tokens) contents], tokens, (size_t)(batch_n * sizeof(uint32_t)));
        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        mp_encode_batch_body(e, p, s, batch_n, 0);
        [e endEncoding];
        int32_t result = mp_submit(cb);
        if (result != 0) return result;
        for (uint64_t b = 0u; b < batch_n; ++b) p->h_slot_pos[slots[b]] += 1u;
        return 0;
    }
}

static int32_t mp_ensure_chunk_bufs(MetalKvPagedPool *p, const MetalKvSession *s, uint64_t need_c) {
    if (p->chunk_cap >= need_c) return 0;
    uint64_t cap = 128u;
    while (cap < need_c) cap *= 2u;
    if (p->c_tokens) { marrow_metal_train_free(p->c_tokens); p->c_tokens = 0u; }
    if (p->c_x) { marrow_metal_train_free(p->c_x); p->c_x = 0u; }
    if (p->c_x_f16) { marrow_metal_train_free(p->c_x_f16); p->c_x_f16 = 0u; }
    if (p->c_h) { marrow_metal_train_free(p->c_h); p->c_h = 0u; }
    if (p->c_q_in) { marrow_metal_train_free(p->c_q_in); p->c_q_in = 0u; }
    if (p->c_k_in) { marrow_metal_train_free(p->c_k_in); p->c_k_in = 0u; }
    if (p->c_v_in) { marrow_metal_train_free(p->c_v_in); p->c_v_in = 0u; }
    if (p->c_q_rot) { marrow_metal_train_free(p->c_q_rot); p->c_q_rot = 0u; }
    if (p->c_attn_out) { marrow_metal_train_free(p->c_attn_out); p->c_attn_out = 0u; }
    if (p->c_gate) { marrow_metal_train_free(p->c_gate); p->c_gate = 0u; }
    if (p->c_up) { marrow_metal_train_free(p->c_up); p->c_up = 0u; }
    p->chunk_cap = 0u;
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    int32_t rc = 0;
    rc |= marrow_metal_train_alloc(cap * sizeof(uint32_t), &p->c_tokens);
    rc |= marrow_metal_train_alloc(cap * s->dim * sizeof(float), &p->c_x);
    rc |= marrow_metal_train_alloc(cap * s->dim * sizeof(float), &p->c_h);
    rc |= marrow_metal_train_alloc(cap * qd * sizeof(float), &p->c_q_in);
    rc |= marrow_metal_train_alloc(cap * s->kv_dim * sizeof(float), &p->c_k_in);
    rc |= marrow_metal_train_alloc(cap * s->kv_dim * sizeof(float), &p->c_v_in);
    rc |= marrow_metal_train_alloc(cap * qd * sizeof(float), &p->c_q_rot);
    rc |= marrow_metal_train_alloc(cap * qd * sizeof(float), &p->c_attn_out);
    rc |= marrow_metal_train_alloc(cap * s->hidden * sizeof(float), &p->c_gate);
    rc |= marrow_metal_train_alloc(cap * s->hidden * sizeof(float), &p->c_up);
    uint64_t max_in = s->dim;
    if (qd > max_in) max_in = qd;
    if (s->hidden > max_in) max_in = s->hidden;
    rc |= marrow_metal_train_alloc(cap * max_in * sizeof(uint16_t), &p->c_x_f16);
    if (rc != 0) return -53;
    p->chunk_cap = cap;
    return 0;
}

static void mp_encode_chunk_linear(
    id<MTLComputeCommandEncoder> e,
    const MetalKvWeight *w,
    uint64_t d_x, uint64_t d_x_f16, uint64_t d_y, uint64_t dummy,
    uint64_t m, uint64_t n, uint64_t k, int32_t add_to_out, int32_t x_f16_ready
) {
    if (m >= 8u && g_mt_kv_lib != nil) {
        uint64_t xf = 0u;
        if (m >= 16u && d_x_f16 && g_mt_kv_f32_to_f16 && (w->kind >= 1 && w->kind <= 4)) {
            if (!x_f16_ready) {
                uint64_t xn = m * k;
                [e setComputePipelineState:g_mt_kv_f32_to_f16];
                [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
                [e setBuffer:mt_buf(d_x_f16) offset:0 atIndex:1];
                [e setBytes:&xn length:sizeof(xn) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)((xn + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            xf = d_x_f16;
        }
        mt_kv_encode_linear(e, w, d_x, xf, d_y, m, n, k, add_to_out, xf ? 1 : 0);
        return;
    }
    mp_encode_linear(e, w, d_x, d_y, dummy, m, n, k, add_to_out);
}

static void mp_encode_chunk_body(
    id<MTLComputeCommandEncoder> e,
    MetalKvPagedPool *p, const MetalKvSession *s, uint64_t c, uint64_t pos0
) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    const MetalKvWeight *we = &s->weights[0];
    if (we->kind == 4 && we->d_q != 0u && g_mt_kv_gguf_emb) {
        struct { uint64_t n_ids, dim; int32_t ggml_type, _pad; } egp = { c, s->dim, we->ggml_type, 0 };
        [e setComputePipelineState:g_mt_kv_gguf_emb];
        [e setBuffer:mt_buf(we->d_q) offset:0 atIndex:0];
        [e setBuffer:mt_buf(p->c_tokens) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:2];
        [e setBytes:&egp length:sizeof(egp) atIndex:3];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(c * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        id<MTLBuffer> bwe = (we->kind == 1) ? mt_buf(we->d_f16) : (we->kind >= 2) ? mt_buf(we->d_q) : mt_buf(we->d_f32);
        id<MTLBuffer> bse = (we->kind >= 2 && we->d_scales) ? mt_buf(we->d_scales) : mt_buf(p->d_dummy);
        id<MTLBuffer> bze = (we->kind == 3 && we->d_zeros) ? mt_buf(we->d_zeros) : mt_buf(p->d_dummy);
        struct { uint64_t n_ids, dim, gs; uint32_t kind, pad; } ep = { c, s->dim, we->group_size ? we->group_size : 1u, (uint32_t)we->kind, 0u };
        [e setComputePipelineState:g_mp_emb];
        [e setBuffer:bwe offset:0 atIndex:0]; [e setBuffer:bse offset:0 atIndex:1]; [e setBuffer:bze offset:0 atIndex:2];
        [e setBuffer:mt_buf(p->c_tokens) offset:0 atIndex:3]; [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:4];
        [e setBytes:&ep length:sizeof(ep) atIndex:5];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(c * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (s->rmsnorm_unit_offset && g_mt_kv_scale) {
        struct { uint64_t n; float scale; uint32_t _pad; } esc = { c * s->dim, sqrtf((float)s->dim), 0u };
        [e setComputePipelineState:g_mt_kv_scale];
        [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:0];
        [e setBytes:&esc length:sizeof(esc) atIndex:1];
        [e dispatchThreads:MTLSizeMake((NSUInteger)esc.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    float scale = 1.0f / sqrtf((float)s->head_dim);
    struct { uint64_t sq, p0, h, kvh, hd; float ms; uint32_t dt; } rqp = {
        c, pos0, s->heads, s->kv_heads, s->head_dim, s->rope_mscale, (uint32_t)p->kv_dtype
    };
    for (uint64_t l = 0u; l < s->depth; ++l) {
        uint64_t bw = 1u + l * 9u;
        struct { uint64_t rows, cols; float eps; int32_t uoff; } rp = { c, s->dim, s->eps, s->rmsnorm_unit_offset };
        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[bw].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->c_h) offset:0 atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)c, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        int32_t qkv_xf_ready = 0;
        if (c >= 16u && p->c_x_f16 != 0u && g_mt_kv_f32_to_f16 &&
            (s->weights[bw + 1u].kind >= 1 && s->weights[bw + 1u].kind <= 4)) {
            uint64_t xn = c * s->dim;
            [e setComputePipelineState:g_mt_kv_f32_to_f16];
            [e setBuffer:mt_buf(p->c_h) offset:0 atIndex:0];
            [e setBuffer:mt_buf(p->c_x_f16) offset:0 atIndex:1];
            [e setBytes:&xn length:sizeof(xn) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)((xn + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            qkv_xf_ready = 1;
        }
        mp_encode_chunk_linear(e, &s->weights[bw + 1u], p->c_h, p->c_x_f16, p->c_q_in, p->d_dummy, c, qd, s->dim, 0, qkv_xf_ready);
        mp_encode_chunk_linear(e, &s->weights[bw + 2u], p->c_h, p->c_x_f16, p->c_k_in, p->d_dummy, c, s->kv_dim, s->dim, 0, qkv_xf_ready);
        mp_encode_chunk_linear(e, &s->weights[bw + 3u], p->c_h, p->c_x_f16, p->c_v_in, p->d_dummy, c, s->kv_dim, s->dim, 0, qkv_xf_ready);

        if (s->d_q_bias[l]) {
            struct { uint64_t r, c; } bp = { c, qd };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->c_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_q_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(c * qd), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_k_bias[l]) {
            struct { uint64_t r, c; } bp = { c, s->kv_dim };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->c_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_k_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(c * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_v_bias[l]) {
            struct { uint64_t r, c; } bp = { c, s->kv_dim };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->c_v_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_v_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(c * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_q_norm[l]) {
            struct { uint64_t rows, cols; float eps; int32_t uoff; } qnp = { c * s->heads, s->head_dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mp_rms]; [e setBuffer:mt_buf(p->c_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_q_norm[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->c_q_in) offset:0 atIndex:2]; [e setBytes:&qnp length:sizeof(qnp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(c * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_k_norm[l]) {
            struct { uint64_t rows, cols; float eps; int32_t uoff; } knp = { c * s->kv_heads, s->head_dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mp_rms]; [e setBuffer:mt_buf(p->c_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_k_norm[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->c_k_in) offset:0 atIndex:2]; [e setBytes:&knp length:sizeof(knp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(c * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [e setComputePipelineState:g_mp_rope_q_chunk];
        [e setBuffer:mt_buf(p->c_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->c_q_rot) offset:0 atIndex:1];
        [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:2]; [e setBytes:&rqp length:sizeof(rqp) atIndex:3];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(c * s->heads * (s->head_dim >> 1)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> bks = (p->kv_dtype == 2) ? mt_buf(p->k_scale_pool[l]) : mt_buf(p->d_dummy);
        id<MTLBuffer> bvs = (p->kv_dtype == 2) ? mt_buf(p->v_scale_pool[l]) : mt_buf(p->d_dummy);
        [e setComputePipelineState:g_mp_kv_append_chunk];
        [e setBuffer:mt_buf(p->c_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->c_v_in) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:2]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:3];
        [e setBuffer:bks offset:0 atIndex:4]; [e setBuffer:bvs offset:0 atIndex:5];
        [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:6]; [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:7];
        [e setBytes:&rqp length:sizeof(rqp) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(c * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint64_t eff_win = 0u;
        if (s->sliding_window > 0u) {
            int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
            if (is_local) eff_win = s->sliding_window;
        }
        // Use the runner's tiled attention without copying or flattening the page pool.
        id<MTLComputePipelineState> flash = nil;
        if (c >= 16u && p->kv_dtype == 1 && s->head_dim == 128u &&
            !eff_win && s->attn_logit_softcap <= 0.f && METAL_KV_PAGE_TOKENS == 16u) {
            flash = g_mt_kv_fa128_paged_f16;
        }
        if (flash) {
            struct { uint64_t h, kvh, sq, hd, p0, max_seq; float sc; } sp = {
                s->heads, s->kv_heads, c, s->head_dim, pos0, p->max_seq, scale
            };
            [e setComputePipelineState:flash];
            [e setBuffer:mt_buf(p->c_q_rot) offset:0 atIndex:0];
            [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:1];
            [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:2];
            [e setBuffer:mt_buf(p->c_attn_out) offset:0 atIndex:3];
            [e setBytes:&sp length:sizeof(sp) atIndex:4];
            [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((c + 31u) / 32u), (NSUInteger)s->heads, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            struct { uint64_t sq, p0, h, kvh, hd, win; float sc, cap; uint32_t dt, pad; } sp = {
                c, pos0, s->heads, s->kv_heads, s->head_dim, eff_win, scale, s->attn_logit_softcap, (uint32_t)p->kv_dtype, 0u
            };
            [e setComputePipelineState:g_mp_sdpa_chunk];
            [e setBuffer:mt_buf(p->c_q_rot) offset:0 atIndex:0];
            [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:2];
            [e setBuffer:bks offset:0 atIndex:3]; [e setBuffer:bvs offset:0 atIndex:4];
            [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:5];
            [e setBuffer:mt_buf(p->c_attn_out) offset:0 atIndex:6]; [e setBytes:&sp length:sizeof(sp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(c * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        if (s->d_post_attn_norm && s->d_post_attn_norm[l] && g_mt_kv_rms_add) {
            mp_encode_chunk_linear(e, &s->weights[bw + 4u], p->c_attn_out, p->c_x_f16, p->c_q_in, p->d_dummy, c, s->dim, qd, 0, 0);
            struct { uint64_t rows, cols; float eps; int32_t uoff; } rap = { c, s->dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mt_kv_rms_add];
            [e setBuffer:mt_buf(p->c_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_post_attn_norm[l]) offset:0 atIndex:1];
            [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:2]; [e setBytes:&rap length:sizeof(rap) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)c, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            mp_encode_chunk_linear(e, &s->weights[bw + 4u], p->c_attn_out, p->c_x_f16, p->c_x, p->d_dummy, c, s->dim, qd, 1, 0);
        }

        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[bw + 5u].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->c_h) offset:0 atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)c, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        int32_t ffn_xf_ready = 0;
        if (c >= 16u && p->c_x_f16 != 0u && g_mt_kv_f32_to_f16 &&
            (s->weights[bw + 6u].kind >= 1 && s->weights[bw + 6u].kind <= 4)) {
            uint64_t xn = c * s->dim;
            [e setComputePipelineState:g_mt_kv_f32_to_f16];
            [e setBuffer:mt_buf(p->c_h) offset:0 atIndex:0];
            [e setBuffer:mt_buf(p->c_x_f16) offset:0 atIndex:1];
            [e setBytes:&xn length:sizeof(xn) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)((xn + 3u) >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ffn_xf_ready = 1;
        }
        mp_encode_chunk_linear(e, &s->weights[bw + 6u], p->c_h, p->c_x_f16, p->c_gate, p->d_dummy, c, s->hidden, s->dim, 0, ffn_xf_ready);
        mp_encode_chunk_linear(e, &s->weights[bw + 7u], p->c_h, p->c_x_f16, p->c_up, p->d_dummy, c, s->hidden, s->dim, 0, ffn_xf_ready);
        struct { uint64_t n; int32_t act, pad; } ap = { c * s->hidden, s->ffn_act, 0 };
        [e setComputePipelineState:g_mp_act];
        [e setBuffer:mt_buf(p->c_gate) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->c_up) offset:0 atIndex:1];
        [e setBytes:&ap length:sizeof(ap) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)ap.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (s->d_post_ffn_norm && s->d_post_ffn_norm[l] && g_mt_kv_rms_add) {
            mp_encode_chunk_linear(e, &s->weights[bw + 8u], p->c_gate, p->c_x_f16, p->c_q_in, p->d_dummy, c, s->dim, s->hidden, 0, 0);
            struct { uint64_t rows, cols; float eps; int32_t uoff; } rap = { c, s->dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mt_kv_rms_add];
            [e setBuffer:mt_buf(p->c_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_post_ffn_norm[l]) offset:0 atIndex:1];
            [e setBuffer:mt_buf(p->c_x) offset:0 atIndex:2]; [e setBytes:&rap length:sizeof(rap) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)c, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            mp_encode_chunk_linear(e, &s->weights[bw + 8u], p->c_gate, p->c_x_f16, p->c_x, p->d_dummy, c, s->dim, s->hidden, 1, 0);
        }
    }
}

int32_t marrow_metal_kv_batch_prefill_slot(
    uint64_t pool_handle, uint64_t slot, const uint32_t *tokens, uint64_t seq_q
) {
    @autoreleasepool {
        MetalKvPagedPool *p = mp_get_pool(pool_handle);
        if (!p || !tokens || seq_q == 0u || slot >= p->max_batch) return -1;
        MetalKvSession *s = mt_kv_get(p->session_handle);
        if (!s || !s->finalized) return -2;
        if ((uint64_t)p->h_slot_pos[slot] + seq_q > p->max_seq) return -5;
        uint64_t max_c = (seq_q < (uint64_t)METAL_KV_PREFILL_CHUNK) ? seq_q : (uint64_t)METAL_KV_PREFILL_CHUNK;
        if (max_c == 1u) {
            return marrow_metal_kv_batch_step_no_logits(pool_handle, tokens, &slot, 1u);
        }
        int32_t crc = mp_ensure_chunk_bufs(p, s, max_c);
        if (crc != 0) return crc;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        int32_t *row = &p->h_block_table[slot * p->max_blocks_per_seq];
        /* Pre-validate page capacity for the entire prefill range before any mutation. */
        uint64_t p_start = (uint64_t)p->h_slot_pos[slot];
        uint64_t first_blk = p_start / METAL_KV_PAGE_TOKENS;
        uint64_t last_blk = (p_start + seq_q - 1u) / METAL_KV_PAGE_TOKENS;
        if (last_blk >= p->max_blocks_per_seq) return -5;
        uint64_t need_pages = 0u;
        for (uint64_t lblk = first_blk; lblk <= last_blk; ++lblk) {
            if (row[lblk] < 0 || p->h_page_refcount[row[lblk]] > 1u) need_pages += 1u;
        }
        int32_t reserve = mp_reserve_pages(p, need_pages);
        if (reserve != 0) return reserve;
        uint64_t off = 0u;
        while (off < seq_q) {
            uint64_t c = seq_q - off;
            if (c > (uint64_t)METAL_KV_PREFILL_CHUNK) c = (uint64_t)METAL_KV_PREFILL_CHUNK;
            uint64_t pos0 = (uint64_t)p->h_slot_pos[slot];
            for (uint64_t t = 0u; t < c; ++t) {
                uint64_t lblk = (pos0 + t) / METAL_KV_PAGE_TOKENS;
                if (row[lblk] < 0) {
                    int32_t np = mp_alloc_page(p);
                    if (np < 0) return -6;
                    row[lblk] = np;
                } else if (p->h_page_refcount[row[lblk]] > 1u) {
                    int32_t old_p = row[lblk];
                    int32_t new_p = mp_alloc_page(p);
                    if (new_p < 0) return -6;
                    uint64_t page_bytes = p->kv_heads * METAL_KV_PAGE_TOKENS * p->head_dim * eb;
                    uint64_t so = (uint64_t)old_p * page_bytes;
                    uint64_t doff = (uint64_t)new_p * page_bytes;
                    id<MTLCommandBuffer> bcb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
                    id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                    for (uint64_t l = 0u; l < p->depth; ++l) {
                        [blit copyFromBuffer:mt_buf(p->k_pool[l]) sourceOffset:so toBuffer:mt_buf(p->k_pool[l]) destinationOffset:doff size:page_bytes];
                        [blit copyFromBuffer:mt_buf(p->v_pool[l]) sourceOffset:so toBuffer:mt_buf(p->v_pool[l]) destinationOffset:doff size:page_bytes];
                        if (p->kv_dtype == 2) {
                            uint64_t sbytes = p->kv_heads * METAL_KV_PAGE_TOKENS * sizeof(float);
                            uint64_t sso = (uint64_t)old_p * sbytes;
                            uint64_t sdo = (uint64_t)new_p * sbytes;
                            [blit copyFromBuffer:mt_buf(p->k_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->k_scale_pool[l]) destinationOffset:sdo size:sbytes];
                            [blit copyFromBuffer:mt_buf(p->v_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->v_scale_pool[l]) destinationOffset:sdo size:sbytes];
                        }
                    }
                    [blit endEncoding];
                    int32_t copy_result = mp_submit(bcb);
                    if (copy_result != 0) {
                        p->h_page_refcount[new_p] = 0u;
                        p->pages_used--;
                        return copy_result;
                    }
                    p->h_page_refcount[old_p] -= 1u;
                    row[lblk] = new_p;
                }
            }
            memcpy([mt_buf(p->d_block_table) contents], row, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)));
            memcpy([mt_buf(p->c_tokens) contents], tokens + off, (size_t)(c * sizeof(uint32_t)));
            id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            mp_encode_chunk_body(e, p, s, c, pos0);
            [e endEncoding];
            int32_t result = mp_submit(cb);
            if (result != 0) return result;
            p->h_slot_pos[slot] += (uint32_t)c;
            off += c;
            if (off == seq_q) {
                /* Mirror last token hidden state into p->d_x for embeddings callers. */
                const float *last_h = ((const float *)[mt_buf(p->c_x) contents]) + (c - 1u) * s->dim;
                memcpy([mt_buf(p->d_x) contents], last_h, (size_t)(s->dim * sizeof(float)));
            }
        }
        return 0;
    }
}

#endif
