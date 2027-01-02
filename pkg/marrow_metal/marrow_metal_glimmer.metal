// Dedicated Apple Silicon Metal kernels for Muse Glimmer 1.5 30B.
// Zero-copy mmap friendly: every weight matrix passes (span_buf, byte_off) so
// arbitrary GGUF/MRW1 offsets (including 210-byte Q6_K rows) never violate
// Metal setBuffer offset alignment.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if !defined(MARROW_NO_NAX)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant float GLIMMER_ACT_SCALE_MIN = 5.9604645e-8f;

// ---------------------------------------------------------------------------
// GGML dequantization helpers (exact llama.cpp layouts, unaligned-byte safe)
// ---------------------------------------------------------------------------

static inline ushort load_u16_ua(device const uchar* p) {
    return (ushort)p[0] | ((ushort)p[1] << 8);
}

static inline float load_f16_ua(device const uchar* p) {
    return (float)as_type<half>(load_u16_ua(p));
}

static inline float load_f32_ua(device const uchar* p) {
    uint b = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
    return as_type<float>(b);
}

static inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4u) {
        d = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        d = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

static inline ulong ggml_row_stride_bytes(uint ggml_type, uint cols) {
    switch (ggml_type) {
        case 0u:  return (ulong)cols * 4ul;
        case 1u:  return (ulong)cols * 2ul;
        case 8u:  return (ulong)(cols / 32u) * 34ul;
        case 12u: return (ulong)(cols / 256u) * 144ul;
        case 14u: return (ulong)(cols / 256u) * 210ul;
        case 100u: return (ulong)(cols / 256u) * 136ul;
        case 101u: return (ulong)(cols / 256u) * 32ul;
        default:  return 0ul;
    }
}

// Planar MRW_TYPE_Q4_G256 (100) element helper (for embedding lookup on G256 packs).
static inline float q4_g256_elem(device const uchar* qs_base, device const float2* sc_base, uint n_cols, uint row, uint e) {
    uint nb = n_cols >> 8;
    uint b = e >> 8;
    uint r = e & 255u;
    uint g = r >> 6;
    uint sub = (r >> 5) & 7u;
    uint l = r & 31u;
    ulong blk_idx = (ulong)row * (ulong)nb + (ulong)b;
    uchar qb = qs_base[blk_idx * 128ul + (ulong)(g * 32u + l)];
    float q = (float)((sub & 1u) == 0u ? (qb & 0xFu) : (qb >> 4));
    float2 sc = sc_base[blk_idx];
    return sc.x * q - sc.y;
}

// ---------------------------------------------------------------------------
// 1. Embedding lookup + optional weightless RMSNorm (`muse-glimmer` norm=None)
// ---------------------------------------------------------------------------

struct GlimmerEmbParams {
    ulong w_off;
    uint ggml_type;
    uint seq_q;
    uint dim;
    uint apply_norm;
    float eps;
    uint n_rows;
};

kernel void glm_embed_norm(
    device const uchar* w_base [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlimmerEmbParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (bid >= p.seq_q) return;
    uint tok = ids[bid];
    ulong row_stride = ggml_row_stride_bytes(p.ggml_type, p.dim);
    device const uchar* row = w_base + p.w_off + (ulong)tok * row_stride;
    device float* dst = out + (ulong)bid * (ulong)p.dim;

    float sq = 0.0f;
    if (p.ggml_type == 100u) {
        uint nb = p.dim >> 8;
        device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.n_rows * (ulong)nb * 128ul);
        device const uchar* qs_base = w_base + p.w_off;
        for (uint e = tid; e < p.dim; e += 256u) {
            float val = q4_g256_elem(qs_base, sc_base, p.dim, tok, e);
            dst[e] = val;
            sq += val * val;
        }
    } else if (p.ggml_type == 12u) {
        uint nb = p.dim / 256u;
        for (uint e = tid; e < p.dim; e += 256u) {
            uint b = e >> 8;
            uint r = e & 255u;
            uint g = r >> 6;          // 0..3 (64 elems each)
            uint sub = (r >> 5) & 7u; // 0..7 (32 elems each)
            uint l = r & 31u;
            device const uchar* blk = row + (ulong)b * 144ul;
            float d = load_f16_ua(blk);
            float dmin = load_f16_ua(blk + 2u);
            uchar sc_u, m_u;
            get_scale_min_k4(sub, blk + 4u, sc_u, m_u);
            uchar qbyte = blk[16u + g * 32u + l];
            float q = (float)((sub & 1u) == 0u ? (qbyte & 0xFu) : (qbyte >> 4));
            float val = d * (float)sc_u * q - dmin * (float)m_u;
            dst[e] = val;
            sq += val * val;
        }
        (void)nb;
    } else if (p.ggml_type == 8u) {
        for (uint e = tid; e < p.dim; e += 256u) {
            uint b = e >> 5;
            uint l = e & 31u;
            device const uchar* blk = row + (ulong)b * 34ul;
            float d = load_f16_ua(blk);
            char q = (char)blk[2u + l];
            float val = d * (float)q;
            dst[e] = val;
            sq += val * val;
        }
    } else if (p.ggml_type == 14u) {
        for (uint e = tid; e < p.dim; e += 256u) {
            uint b = e >> 8;
            uint r = e & 255u;
            uint n = r >> 7;          // 0 or 1 (128 elems)
            uint m = r & 127u;
            uint q_idx = m >> 5;      // 0..3 (32 elems)
            uint l = m & 31u;
            device const uchar* blk = row + (ulong)b * 210ul;
            device const uchar* ql = blk + n * 64u;
            device const uchar* qh = blk + 128u + n * 32u;
            device const char* sc = (device const char*)(blk + 192u) + n * 8u;
            float d = load_f16_ua(blk + 208u);
            uchar qlb = ql[l + ((q_idx & 1u) ? 32u : 0u)];
            uchar qn = (q_idx >= 2u) ? (qlb >> 4) : (qlb & 0xFu);
            uchar qhb = (qh[l] >> (q_idx * 2u)) & 3u;
            int q = (int)(qn | (qhb << 4)) - 32;
            uint is = l >> 4;
            float val = d * (float)sc[is + q_idx * 2u] * (float)q;
            dst[e] = val;
            sq += val * val;
        }
    } else if (p.ggml_type == 1u) {
        for (uint e = tid; e < p.dim; e += 256u) {
            float val = load_f16_ua(row + (ulong)e * 2ul);
            dst[e] = val;
            sq += val * val;
        }
    } else {
        for (uint e = tid; e < p.dim; e += 256u) {
            float val = load_f32_ua(row + (ulong)e * 4ul);
            dst[e] = val;
            sq += val * val;
        }
    }

    if (p.apply_norm == 0u) return;

    threadgroup float sm[8];
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[0] = rsqrt(t / (float)p.dim + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint e = tid; e < p.dim; e += 256u) {
        dst[e] *= inv;
    }
}

// ---------------------------------------------------------------------------
// 2. RMSNorm + optional residual add + optional per-token INT8 activation quant
// ---------------------------------------------------------------------------

struct GlimmerRmsParams {
    ulong w_off;
    uint rows;
    uint cols;
    float eps;
    uint add_residual;
    uint quant_act; // 0 = none, 1 = symmetric per-token INT8 (f16 scale)
    uint _pad;
};

kernel void glm_rmsnorm_f32(
    device float* x [[buffer(0)]],
    device const uchar* w_base [[buffer(1)]],
    device float* y [[buffer(2)]],
    device char* y_q [[buffer(3)]],
    device float* y_scale [[buffer(4)]],
    constant GlimmerRmsParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (bid >= p.rows) return;
    ulong base = (ulong)bid * (ulong)p.cols;
    device float* xr = x + base;
    device float* yr = y + base;
    device const uchar* wptr = w_base + p.w_off;

    threadgroup float sm[8];
    float sq = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        float v = xr[c];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[0] = rsqrt(t / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];

    float amax = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        float g = load_f32_ua(wptr + (ulong)c * 4ul);
        float out_v = xr[c] * inv * g;
        float stored = (p.add_residual != 0u) ? (yr[c] + out_v) : out_v;
        yr[c] = stored;
        amax = max(amax, fabs(stored));
    }

    if (p.quant_act == 0u) return;
    amax = simd_max(amax);
    if (lane == 0u) sm[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_max(t);
        if (lane == 0u) {
            float raw = max(t / 127.0f, GLIMMER_ACT_SCALE_MIN);
            float sc = (float)((half)raw);
            if (!isfinite(sc)) sc = 65504.0f;
            sm[0] = sc;
            y_scale[bid] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = sm[0];
    float inv_sc = 1.0f / sc;
    device char* qr = y_q + base;
    for (uint c = tid; c < p.cols; c += 256u) {
        float qf = rint(yr[c] * inv_sc);
        qf = clamp(qf, -127.0f, 127.0f);
        qr[c] = (char)qf;
    }
}

// Standalone per-token symmetric INT8 activation quantizer (for gated attn out / SwiGLU out).
struct GlimmerQuantActParams {
    uint rows;
    uint cols;
};

kernel void glm_quant_act_i8(
    device const float* x [[buffer(0)]],
    device char* q_out [[buffer(1)]],
    device float* scales_out [[buffer(2)]],
    constant GlimmerQuantActParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (bid >= p.rows) return;
    ulong base = (ulong)bid * (ulong)p.cols;
    device const float* xr = x + base;
    threadgroup float sm[8];
    float amax = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        amax = max(amax, fabs(xr[c]));
    }
    amax = simd_max(amax);
    if (lane == 0u) sm[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_max(t);
        if (lane == 0u) {
            float raw = max(t / 127.0f, GLIMMER_ACT_SCALE_MIN);
            float sc = (float)((half)raw);
            if (!isfinite(sc)) sc = 65504.0f;
            sm[0] = sc;
            scales_out[bid] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / sm[0];
    device char* qr = q_out + base;
    for (uint c = tid; c < p.cols; c += 256u) {
        qr[c] = (char)clamp(rint(xr[c] * inv_sc), -127.0f, 127.0f);
    }
}

// ---------------------------------------------------------------------------
// 3. Quantized Linear GEMV / GEMM (Q4_K, Q8_0, Q6_K, F16, F32)
//    High-bandwidth simdgroup reduction with 4 rows per threadgroup (128 threads).
//    Supports act_quant=0 (float) and act_quant=1 (exact INT8 per-token x).
// ---------------------------------------------------------------------------

struct GlimmerMatParams {
    ulong w_off;
    uint ggml_type;
    uint m;
    uint n;
    uint k;
    uint act_quant; // 0 = float x, 1 = int8 (x_q, x_scale)
    float out_scale; // applied before optional softcap (1.0 for normal linear, logit_scale for lm_head)
    float softcap;   // > 0 applies cap * tanh(v / cap)
    uint _pad;
};

// Fast 4-lanes-per-superblock Q4_K dot for M=1 decode (maximizes DRAM occupancy & coalescing)
static inline float glm_dot_q4_k_f32_fast(device const uchar* row, device const float* x, uint k, uint lane) {
    uint nb = k >> 8;
    uint bi = lane >> 2;  // 0..7
    uint g  = lane & 3u;  // 0..3 (each lane handles one 64-elem pair of sub-blocks)
    float sum = 0.0f;
    for (uint b = bi; b < nb; b += 8u) {
        device const uchar* blk = row + (ulong)b * 144ul;
        float d = load_f16_ua(blk);
        float dmin = load_f16_ua(blk + 2u);
        device const uchar* sc_ptr = blk + 4u;
        uchar sc0, m0, sc1, m1;
        get_scale_min_k4(g * 2u, sc_ptr, sc0, m0);
        get_scale_min_k4(g * 2u + 1u, sc_ptr, sc1, m1);
        device const uchar* qg = blk + 16u + g * 32u;
        device const float* x0 = x + b * 256u + g * 64u;
        device const float* x1 = x0 + 32u;
        float s0 = 0.0f, sx0 = 0.0f, s1 = 0.0f, sx1 = 0.0f;
        for (uint l = 0u; l < 32u; ++l) {
            uchar qb = qg[l];
            float xv0 = x0[l];
            float xv1 = x1[l];
            s0 += (float)(qb & 0xFu) * xv0;
            sx0 += xv0;
            s1 += (float)(qb >> 4) * xv1;
            sx1 += xv1;
        }
        sum += d * ((float)sc0 * s0 + (float)sc1 * s1) - dmin * ((float)m0 * sx0 + (float)m1 * sx1);
    }
    return simd_sum(sum);
}

static inline float glm_dot_q4_k_i8_fast(device const uchar* row, device const char* xq, float xsc, uint k, uint lane) {
    uint nb = k >> 8;
    uint bi = lane >> 2;
    uint g  = lane & 3u;
    float sum = 0.0f;
    for (uint b = bi; b < nb; b += 8u) {
        device const uchar* blk = row + (ulong)b * 144ul;
        float d = load_f16_ua(blk);
        float dmin = load_f16_ua(blk + 2u);
        device const uchar* sc_ptr = blk + 4u;
        uchar sc0, m0, sc1, m1;
        get_scale_min_k4(g * 2u, sc_ptr, sc0, m0);
        get_scale_min_k4(g * 2u + 1u, sc_ptr, sc1, m1);
        device const uchar* qg = blk + 16u + g * 32u;
        device const char* x0 = xq + b * 256u + g * 64u;
        device const char* x1 = x0 + 32u;
        int s0 = 0, sx0 = 0, s1 = 0, sx1 = 0;
        for (uint l = 0u; l < 32u; ++l) {
            uchar qb = qg[l];
            int xv0 = (int)x0[l];
            int xv1 = (int)x1[l];
            s0 += (int)(qb & 0xFu) * xv0;
            sx0 += xv0;
            s1 += (int)(qb >> 4) * xv1;
            sx1 += xv1;
        }
        sum += d * (float)((int)sc0 * s0 + (int)sc1 * s1) - dmin * (float)((int)m0 * sx0 + (int)m1 * sx1);
    }
    return simd_sum(sum) * xsc;
}

static inline float glm_dot_q8_0(device const uchar* row, device const float* x, device const char* xq, float xsc, uint act_q, uint k, uint lane) {
    uint nb = k >> 5;
    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* blk = row + (ulong)b * 34ul;
        float d = load_f16_ua(blk);
        device const char* qs = (device const char*)(blk + 2u);
        if (act_q != 0u) {
            device const char* xb = xq + b * 32u;
            int s = 0;
            for (uint l = 0u; l < 32u; ++l) s += (int)qs[l] * (int)xb[l];
            sum += d * (float)s;
        } else {
            device const float* xb = x + b * 32u;
            float s = 0.0f;
            for (uint l = 0u; l < 32u; ++l) s += (float)qs[l] * xb[l];
            sum += d * s;
        }
    }
    return simd_sum(sum) * (act_q != 0u ? xsc : 1.0f);
}

static inline float glm_dot_q6_k(device const uchar* row, device const float* x, device const char* xq, float xsc, uint act_q, uint k, uint lane) {
    uint nb = k >> 8;
    uint bi = lane >> 1;   // 0..15
    uint half_i = lane & 1u; // 0 or 1 (128 elems per half)
    float sum = 0.0f;
    for (uint b = bi; b < nb; b += 16u) {
        device const uchar* blk = row + (ulong)b * 210ul;
        device const uchar* ql = blk + half_i * 64u;
        device const uchar* qh = blk + 128u + half_i * 32u;
        device const char* sc = (device const char*)(blk + 192u) + half_i * 8u;
        float d = load_f16_ua(blk + 208u);
        float bsum = 0.0f;
        uint xbase = b * 256u + half_i * 128u;
        if (act_q != 0u) {
            device const char* xb = xq + xbase;
            for (uint l = 0u; l < 32u; ++l) {
                uint is = l >> 4;
                int q1 = (int)((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32u] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                bsum += (float)(
                    (int)sc[is] * q1 * (int)xb[l]
                    + (int)sc[is + 2u] * q2 * (int)xb[l + 32u]
                    + (int)sc[is + 4u] * q3 * (int)xb[l + 64u]
                    + (int)sc[is + 6u] * q4 * (int)xb[l + 96u]
                );
            }
        } else {
            device const float* xb = x + xbase;
            for (uint l = 0u; l < 32u; ++l) {
                uint is = l >> 4;
                int q1 = (int)((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32u] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                bsum += (float)sc[is] * (float)q1 * xb[l]
                      + (float)sc[is + 2u] * (float)q2 * xb[l + 32u]
                      + (float)sc[is + 4u] * (float)q3 * xb[l + 64u]
                      + (float)sc[is + 6u] * (float)q4 * xb[l + 96u];
            }
        }
        sum += d * bsum;
    }
    return simd_sum(sum) * (act_q != 0u ? xsc : 1.0f);
}

// Each threadgroup computes 4 output rows x 1 input row (128 threads = 4 simdgroups).
// Grid: ((n + 3) / 4, m, 1), TG: (128, 1, 1).
kernel void glm_linear_ggml(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GlimmerMatParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = bid.x * 4u + sg;
    uint m_idx = bid.y;
    if (r >= p.n || m_idx >= p.m) return;

    ulong row_stride = ggml_row_stride_bytes(p.ggml_type, p.k);
    device const uchar* row = w_base + p.w_off + (ulong)r * row_stride;
    device const float* xf = x_f32 + (ulong)m_idx * (ulong)p.k;
    device const char* xqb = x_q + (ulong)m_idx * (ulong)p.k;
    float sc = (p.act_quant != 0u) ? x_sc[m_idx] : 1.0f;

    float acc = 0.0f;
    if (p.ggml_type == 12u) {
        acc = (p.act_quant != 0u)
            ? glm_dot_q4_k_i8_fast(row, xqb, sc, p.k, lane)
            : glm_dot_q4_k_f32_fast(row, xf, p.k, lane);
    } else if (p.ggml_type == 8u) {
        acc = glm_dot_q8_0(row, xf, xqb, sc, p.act_quant, p.k, lane);
    } else if (p.ggml_type == 14u) {
        acc = glm_dot_q6_k(row, xf, xqb, sc, p.act_quant, p.k, lane);
    } else if (p.ggml_type == 1u) {
        float s = 0.0f;
        for (uint c = lane; c < p.k; c += 32u) {
            float wv = load_f16_ua(row + (ulong)c * 2ul);
            float xv = (p.act_quant != 0u) ? ((float)xqb[c] * sc) : xf[c];
            s += wv * xv;
        }
        acc = simd_sum(s);
    } else {
        float s = 0.0f;
        for (uint c = lane; c < p.k; c += 32u) {
            float wv = load_f32_ua(row + (ulong)c * 4ul);
            float xv = (p.act_quant != 0u) ? ((float)xqb[c] * sc) : xf[c];
            s += wv * xv;
        }
        acc = simd_sum(s);
    }

    if (lane == 0u) {
        acc *= p.out_scale;
        if (p.softcap > 0.0f) {
            acc = p.softcap * tanh(acc / p.softcap);
        }
        y[(ulong)m_idx * (ulong)p.n + (ulong)r] = acc;
    }
}

// Fast batched Q4_K linear for prefill (processes 4 output rows across up to 8 input tokens per weight read).
// Grid: ((n + 3) / 4, (m + 7) / 8, 1), TG: (128, 1, 1).
kernel void glm_linear_q4_k_batch(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GlimmerMatParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = bid.x * 4u + sg;
    uint m0 = bid.y * 8u;
    if (r >= p.n || m0 >= p.m) return;
    uint m_cnt = min(8u, p.m - m0);

    ulong row_stride = (ulong)(p.k >> 8) * 144ul;
    device const uchar* row = w_base + p.w_off + (ulong)r * row_stride;
    uint nb = p.k >> 8;
    uint bi = lane >> 2;
    uint g  = lane & 3u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = bi; b < nb; b += 8u) {
        device const uchar* blk = row + (ulong)b * 144ul;
        float d = load_f16_ua(blk);
        float dmin = load_f16_ua(blk + 2u);
        device const uchar* sc_ptr = blk + 4u;
        uchar sc0, m_0, sc1, m_1;
        get_scale_min_k4(g * 2u, sc_ptr, sc0, m_0);
        get_scale_min_k4(g * 2u + 1u, sc_ptr, sc1, m_1);
        float d0 = d * (float)sc0;
        float n0 = dmin * (float)m_0;
        float d1 = d * (float)sc1;
        float n1 = dmin * (float)m_1;
        device const uchar* qg = blk + 16u + g * 32u;
        uchar qloc[32];
        for (uint l = 0u; l < 32u; ++l) qloc[l] = qg[l];
        uint xoff = b * 256u + g * 64u;
        if (p.act_quant != 0u) {
            for (uint t = 0u; t < m_cnt; ++t) {
                device const char* x0 = x_q + (ulong)(m0 + t) * (ulong)p.k + xoff;
                device const char* x1 = x0 + 32u;
                int s0 = 0, sx0 = 0, s1 = 0, sx1 = 0;
                for (uint l = 0u; l < 32u; ++l) {
                    uchar qb = qloc[l];
                    int xv0 = (int)x0[l];
                    int xv1 = (int)x1[l];
                    s0 += (int)(qb & 0xFu) * xv0;
                    sx0 += xv0;
                    s1 += (int)(qb >> 4) * xv1;
                    sx1 += xv1;
                }
                acc[t] += d * (float)((int)sc0 * s0 + (int)sc1 * s1) - dmin * (float)((int)m_0 * sx0 + (int)m_1 * sx1);
            }
        } else {
            for (uint t = 0u; t < m_cnt; ++t) {
                device const float* x0 = x_f32 + (ulong)(m0 + t) * (ulong)p.k + xoff;
                device const float* x1 = x0 + 32u;
                float s0 = 0.0f, sx0 = 0.0f, s1 = 0.0f, sx1 = 0.0f;
                for (uint l = 0u; l < 32u; ++l) {
                    uchar qb = qloc[l];
                    float xv0 = x0[l];
                    float xv1 = x1[l];
                    s0 += (float)(qb & 0xFu) * xv0;
                    sx0 += xv0;
                    s1 += (float)(qb >> 4) * xv1;
                    sx1 += xv1;
                }
                acc[t] += d0 * s0 - n0 * sx0 + d1 * s1 - n1 * sx1;
            }
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float val = simd_sum(acc[t]);
        if (lane == 0u) {
            if (p.act_quant != 0u) val *= x_sc[m0 + t];
            val *= p.out_scale;
            if (p.softcap > 0.0f) val = p.softcap * tanh(val / p.softcap);
            y[(ulong)(m0 + t) * (ulong)p.n + (ulong)r] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Per-head QK RMSNorm + optional interleaved RoPE + Hybrid KV store
//    SWA layers: FP16 ring buffer of length `sliding_window` (slot = pos % swa)
//    Global layers: kv_dtype=0 FP16, kv_dtype=1 asymmetric INT4 gs=32
// ---------------------------------------------------------------------------

struct GlimmerQkRopeKvParams {
    ulong qnorm_off;
    ulong knorm_off;
    uint seq_q;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rope_dim;
    uint apply_rope;      // 1 on SWA layers, 0 on Global NoPE layers
    uint is_swa;
    uint sliding_window;
    uint kv_ring_len;
    uint kv_dtype;        // 0 = FP16, 1 = fractional_q4 gs=32 (global only)
    float eps;
    float rope_theta;
};

kernel void glm_qk_norm_rope_kv(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const uchar* qn_base [[buffer(3)]],
    device const uchar* kn_base [[buffer(13)]],
    device half* kv_k_f16 [[buffer(4)]],
    device half* kv_v_f16 [[buffer(5)]],
    device uchar* kv_k_q4 [[buffer(6)]],
    device half* kv_k_sc [[buffer(7)]],
    device half* kv_k_off [[buffer(8)]],
    device uchar* kv_v_q4 [[buffer(9)]],
    device half* kv_v_sc [[buffer(10)]],
    device half* kv_v_off [[buffer(11)]],
    constant GlimmerQkRopeKvParams& p [[buffer(12)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = bid.y;
    uint h_idx = bid.x;
    if (t >= p.seq_q) return;
    uint total_h = p.n_heads + p.n_kv_heads;
    if (h_idx >= total_h) return;

    bool is_q = (h_idx < p.n_heads);
    uint local_h = is_q ? h_idx : (h_idx - p.n_heads);
    uint hd = p.head_dim;
    device float* vec = is_q
        ? (q + (ulong)t * (ulong)(p.n_heads * hd) + (ulong)local_h * hd)
        : (k + (ulong)t * (ulong)(p.n_kv_heads * hd) + (ulong)local_h * hd);
    device const uchar* nw = is_q ? (qn_base + p.qnorm_off) : (kn_base + p.knorm_off);

    // RMSNorm per head
    float sq = 0.0f;
    for (uint c = lane; c < hd; c += 32u) {
        float val = vec[c];
        sq += val * val;
    }
    float inv = rsqrt(simd_sum(sq) / (float)hd + p.eps);
    for (uint c = lane; c < hd; c += 32u) {
        vec[c] = vec[c] * inv * load_f32_ua(nw + (ulong)c * 4ul);
    }
    simdgroup_barrier(mem_flags::mem_device);

    // Interleaved RoPE (GGML_ROPE_TYPE_NORMAL): pairs (2i, 2i+1) on SWA layers ONLY.
    if (p.apply_rope != 0u) {
        float pos_f = (float)(p.start_pos + t);
        uint n_pairs = p.rope_dim >> 1;
        for (uint i = lane; i < n_pairs; i += 32u) {
            float freq = pow(p.rope_theta, -2.0f * (float)i / (float)p.rope_dim);
            float ang = pos_f * freq;
            float s = sin(ang);
            float c = cos(ang);
            float x0 = vec[2u * i];
            float x1 = vec[2u * i + 1u];
            vec[2u * i] = x0 * c - x1 * s;
            vec[2u * i + 1u] = x0 * s + x1 * c;
        }
        simdgroup_barrier(mem_flags::mem_device);
    }

    if (is_q) return;

    // Write K and V into hybrid cache slot.
    uint pos = p.start_pos + t;
    uint ring = (p.kv_ring_len > 0u) ? p.kv_ring_len : p.sliding_window;
    uint slot = (p.is_swa != 0u) ? (pos % ring) : pos;
    uint kv_dim = p.n_kv_heads * hd;
    device const float* vvec = v + (ulong)t * (ulong)kv_dim + (ulong)local_h * hd;

    if (p.is_swa != 0u || p.kv_dtype == 0u) {
        ulong dst_base = (ulong)slot * (ulong)kv_dim + (ulong)local_h * hd;
        for (uint c = lane; c < hd; c += 32u) {
            kv_k_f16[dst_base + c] = (half)vec[c];
            kv_v_f16[dst_base + c] = (half)vvec[c];
        }
    } else {
        // Global asymmetric INT4 (fractional_q4, group_size = 32) per Meta QAT spec.
        uint n_grp = hd >> 5;
        uint total_grp = p.n_kv_heads * n_grp;
        for (uint g = 0u; g < n_grp; ++g) {
            uint c = g * 32u + lane;
            float kv = vec[c];
            float vv = vvec[c];
            float k_lo = simd_min(kv);
            float k_hi = simd_max(kv);
            float v_lo = simd_min(vv);
            float v_hi = simd_max(vv);

            float k_span = (k_hi - k_lo > 0.0f) ? (k_hi - k_lo) : fabs(k_hi);
            float v_span = (v_hi - v_lo > 0.0f) ? (v_hi - v_lo) : fabs(v_hi);
            float k_sc = (float)((half)max(k_span / 15.0f, GLIMMER_ACT_SCALE_MIN));
            float v_sc = (float)((half)max(v_span / 15.0f, GLIMMER_ACT_SCALE_MIN));
            float k_of = (float)((half)(k_lo / k_sc));
            float v_of = (float)((half)(v_lo / v_sc));

            uint kq = (uint)clamp(rint(kv / k_sc - k_of), 0.0f, 15.0f);
            uint vq = (uint)clamp(rint(vv / v_sc - v_of), 0.0f, 15.0f);
            uint kq_hi = simd_shuffle_down(kq, 16u);
            uint vq_hi = simd_shuffle_down(vq, 16u);

            ulong gidx = (ulong)slot * (ulong)total_grp + (ulong)(local_h * n_grp + g);
            if (lane < 16u) {
                kv_k_q4[gidx * 16ul + lane] = (uchar)(kq | (kq_hi << 4));
                kv_v_q4[gidx * 16ul + lane] = (uchar)(vq | (vq_hi << 4));
            }
            if (lane == 0u) {
                kv_k_sc[gidx] = (half)k_sc;
                kv_k_off[gidx] = (half)k_of;
                kv_v_sc[gidx] = (half)v_sc;
                kv_v_off[gidx] = (half)v_of;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. GQA 16:1 Causal Attention + Fused Sigmoid Output Gate
//    a = attn * sigmoid(gate)
//    Grid: (n_heads, seq_q, 1), TG: (32, 1, 1) (4 dims per lane for head_dim=128)
// ---------------------------------------------------------------------------

struct GlimmerAttnParams {
    uint seq_q;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint is_swa;
    uint sliding_window;
    uint kv_dtype; // 0 = FP16, 1 = fractional_q4 gs=32 (global only)
    float kq_scale;
    uint kv_ring_len;
};

kernel void glm_gqa_attn_gated(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const half* kv_k_f16 [[buffer(2)]],
    device const half* kv_v_f16 [[buffer(3)]],
    device const uchar* kv_k_q4 [[buffer(4)]],
    device const half* kv_k_sc [[buffer(5)]],
    device const half* kv_k_off [[buffer(6)]],
    device const uchar* kv_v_q4 [[buffer(7)]],
    device const half* kv_v_sc [[buffer(8)]],
    device const half* kv_v_off [[buffer(9)]],
    device float* attn_out [[buffer(10)]],
    constant GlimmerAttnParams& p [[buffer(11)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = bid.x;
    uint t = bid.y;
    if (h >= p.n_heads || t >= p.seq_q) return;

    uint hd = p.head_dim; // 128
    uint group = p.n_heads / p.n_kv_heads;
    uint kvh = h / group;
    uint q_dim = p.n_heads * hd;
    uint kv_dim = p.n_kv_heads * hd;
    uint pos = p.start_pos + t;
    uint first = 0u;
    if (p.is_swa != 0u && pos + 1u > p.sliding_window) {
        first = pos + 1u - p.sliding_window;
    }

    device const float* qh = q + (ulong)t * (ulong)q_dim + (ulong)h * hd;
    device const float* gh = gate + (ulong)t * (ulong)q_dim + (ulong)h * hd;
    device float* oh = attn_out + (ulong)t * (ulong)q_dim + (ulong)h * hd;

    // Each lane owns 4 dims: lane, lane+32, lane+64, lane+96 (for hd=128).
    uint n_vec = hd >> 5;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0u; g < n_vec; ++g) {
        q_reg[g] = qh[g * 32u + lane];
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    uint total_grp = p.n_kv_heads * n_vec;
    bool use_f16 = (p.is_swa != 0u || p.kv_dtype == 0u);

    uint ring = (p.kv_ring_len > 0u) ? p.kv_ring_len : p.sliding_window;
    for (uint kp = first; kp <= pos; ++kp) {
        uint slot = (p.is_swa != 0u) ? (kp % ring) : kp;
        float dot = 0.0f;
        float v_reg[4];
        if (use_f16) {
            ulong base = (ulong)slot * (ulong)kv_dim + (ulong)kvh * hd;
            for (uint g = 0u; g < n_vec; ++g) {
                uint c = g * 32u + lane;
                dot += q_reg[g] * (float)kv_k_f16[base + c];
                v_reg[g] = (float)kv_v_f16[base + c];
            }
        } else {
            for (uint g = 0u; g < n_vec; ++g) {
                ulong gidx = (ulong)slot * (ulong)total_grp + (ulong)(kvh * n_vec + g);
                float k_sc = (float)kv_k_sc[gidx];
                float k_of = (float)kv_k_off[gidx];
                float v_sc = (float)kv_v_sc[gidx];
                float v_of = (float)kv_v_off[gidx];
                uint bi = lane & 15u;
                uchar kb = kv_k_q4[gidx * 16ul + bi];
                uchar vb = kv_v_q4[gidx * 16ul + bi];
                float kq = (float)((lane < 16u) ? (kb & 0xFu) : (kb >> 4));
                float vq = (float)((lane < 16u) ? (vb & 0xFu) : (vb >> 4));
                dot += q_reg[g] * ((kq + k_of) * k_sc);
                v_reg[g] = (vq + v_of) * v_sc;
            }
        }
        float score = simd_sum(dot) * p.kq_scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float beta = exp(score - m_new);
        l_run = l_run * alpha + beta;
        for (uint g = 0u; g < n_vec; ++g) {
            acc[g] = acc[g] * alpha + beta * v_reg[g];
        }
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint g = 0u; g < n_vec; ++g) {
        uint c = g * 32u + lane;
        float sig = 1.0f / (1.0f + exp(-gh[c]));
        oh[c] = (acc[g] * inv_l) * sig;
    }
}

// ---------------------------------------------------------------------------
// 6. SwiGLU + Residual add
// ---------------------------------------------------------------------------

struct GlimmerElemParams {
    uint count;
};

kernel void glm_swiglu_inplace(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant GlimmerElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = gate[gid];
    float s = g / (1.0f + exp(-g));
    gate[gid] = s * up[gid];
}

// ---------------------------------------------------------------------------
// 7. 2-Stage Parallel Argmax for vocab = 202,048
// ---------------------------------------------------------------------------

struct GlimmerArgmaxParams {
    uint n;
};

kernel void glm_argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_idx [[buffer(2)]],
    constant GlimmerArgmaxParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint base = bid * 1024u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < 1024u; i += 256u) {
        uint idx = base + i;
        if (idx < p.n) {
            float v = logits[idx];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sv[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = (lane < 8u) ? sv[lane] : -INFINITY;
        uint bi = (lane < 8u) ? si[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            part_val[bid] = bv;
            part_idx[bid] = bi;
        }
    }
}

kernel void glm_argmax_stage2(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant GlimmerArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = part_val[i];
        uint idx = part_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sv[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = (lane < 8u) ? sv[lane] : -INFINITY;
        uint bi = (lane < 8u) ? si[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            out_tok[0] = bi;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Planar MRW_TYPE_Q4_G256 (100) High-Bandwidth Kernels + Metal 4 NAX GEMM
//    + Shared-KV GQA-16 Attention + 2-Stage 1-Bit Coarse -> Exact Refine LM Head
// ---------------------------------------------------------------------------

struct GlimmerBlkSumParams {
    uint m;
    uint k;
    uint act_quant; // 0 = float x, 1 = int8 x_q
    uint _pad;
};

// Computes sum(x[t, b*256 .. b*256+255]) once per block so Q4_G256 decode never
// accumulates sum(x) inside the weight-streaming inner loop.
// Grid: ((k/256 + 7)/8, m, 1), TG: (256, 1, 1) (1 simdgroup per 256-elem block).
kernel void glm_block_sums(
    device const float* x_f32 [[buffer(0)]],
    device const char* x_q [[buffer(1)]],
    device float* xblk_sum [[buffer(2)]],
    constant GlimmerBlkSumParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint nb = p.k >> 8;
    uint b = bid.x * 8u + sg;
    uint t = bid.y;
    if (b >= nb || t >= p.m) return;
    ulong base = (ulong)t * (ulong)p.k + (ulong)(b << 8);
    float s = 0.0f;
    if (p.act_quant != 0u) {
        device const char4* xv = (device const char4*)(x_q + base);
        char4 a = xv[lane];
        char4 c = xv[lane + 32u];
        int is = (int)a.x + (int)a.y + (int)a.z + (int)a.w
               + (int)c.x + (int)c.y + (int)c.z + (int)c.w;
        s = (float)is;
    } else {
        device const float4* xv = (device const float4*)(x_f32 + base);
        float4 a = xv[lane];
        float4 c = xv[lane + 32u];
        s = (a.x + a.y + a.z + a.w) + (c.x + c.y + c.z + c.w);
    }
    s = simd_sum(s);
    if (lane == 0u) {
        xblk_sum[(ulong)t * (ulong)nb + (ulong)b] = s;
    }
}

static inline float dot_u32_f4(uint w_lo, uint w_hi, float4 x0, float4 x1) {
    float4 ql = float4(float(w_lo & 0xFu), float((w_lo >> 8) & 0xFu), float((w_lo >> 16) & 0xFu), float((w_lo >> 24) & 0xFu));
    float4 qh = float4(float(w_hi & 0xFu), float((w_hi >> 8) & 0xFu), float((w_hi >> 16) & 0xFu), float((w_hi >> 24) & 0xFu));
    return dot(ql, x0) + dot(qh, x1);
}

static inline int dot_u32_c4(uint w_lo, uint w_hi, char4 x0, char4 x1) {
    return int(w_lo & 0xFu) * int(x0.x)
         + int((w_lo >> 8) & 0xFu) * int(x0.y)
         + int((w_lo >> 16) & 0xFu) * int(x0.z)
         + int((w_lo >> 24) & 0xFu) * int(x0.w)
         + int(w_hi & 0xFu) * int(x1.x)
         + int((w_hi >> 8) & 0xFu) * int(x1.y)
         + int((w_hi >> 16) & 0xFu) * int(x1.z)
         + int((w_hi >> 24) & 0xFu) * int(x1.w);
}

// High-bandwidth vectorized Q4_G256 GEMV (8 lanes/super-block, 4 super-blocks/iter/sg,
// 100% coalesced 16-byte uint4 weight loads, zero sx accumulation in inner loop).
// Grid: ((n + 7) / 8, m, 1), TG: (256, 1, 1) (8 rows per TG).
kernel void glm_linear_q4_g256_vec(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device const float* xblk_sum [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant GlimmerMatParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = bid.x * 8u + sg;
    uint m_idx = bid.y;
    if (r >= p.n || m_idx >= p.m) return;

    uint nb = p.k >> 8;
    device const uint4* qs_u4 = (device const uint4*)(w_base + p.w_off);
    device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.n * (ulong)nb * 128ul);
    ulong row_u4 = (ulong)r * (ulong)(nb << 3);
    ulong row_sc = (ulong)r * (ulong)nb;

    uint bi = lane >> 3;     // 0..3 (4 blocks per simdgroup iteration)
    uint u  = lane & 7u;     // 0..7 (uint4 inside 128 B block)
    uint g  = u >> 1;        // 0..3
    uint hf = u & 1u;        // 0 (l=0..15) or 1 (l=16..31)
    uint x_off_in_blk = g * 64u + hf * 16u;

    device const float* x_row_f = x_f32 + (ulong)m_idx * (ulong)p.k;
    device const char*  x_row_q = x_q   + (ulong)m_idx * (ulong)p.k;
    device const float* bs_row  = xblk_sum + (ulong)m_idx * (ulong)nb;

    float acc = 0.0f;
    if (p.act_quant != 0u) {
        for (uint b = bi; b < nb; b += 4u) {
            uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
            float2 sc = sc_base[row_sc + (ulong)b];
            device const char4* x0 = (device const char4*)(x_row_q + (b << 8) + x_off_in_blk);
            device const char4* x1 = x0 + 8u;
            int idot = dot_u32_c4(qw.x & 0x0F0F0F0Fu, (qw.x >> 4) & 0x0F0F0F0Fu, x0[0], x1[0])
                     + dot_u32_c4(qw.y & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu, x0[1], x1[1])
                     + dot_u32_c4(qw.z & 0x0F0F0F0Fu, (qw.z >> 4) & 0x0F0F0F0Fu, x0[2], x1[2])
                     + dot_u32_c4(qw.w & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu, x0[3], x1[3]);
            acc += sc.x * (float)idot;
            if (u == 0u) acc -= sc.y * bs_row[b];
        }
        acc = simd_sum(acc) * x_sc[m_idx];
    } else {
        for (uint b = bi; b < nb; b += 4u) {
            uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
            float2 sc = sc_base[row_sc + (ulong)b];
            device const float4* x0 = (device const float4*)(x_row_f + (b << 8) + x_off_in_blk);
            device const float4* x1 = x0 + 8u;
            float fdot = dot_u32_f4(qw.x & 0x0F0F0F0Fu, (qw.x >> 4) & 0x0F0F0F0Fu, x0[0], x1[0])
                       + dot_u32_f4(qw.y & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu, x0[1], x1[1])
                       + dot_u32_f4(qw.z & 0x0F0F0F0Fu, (qw.z >> 4) & 0x0F0F0F0Fu, x0[2], x1[2])
                       + dot_u32_f4(qw.w & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu, x0[3], x1[3]);
            acc += sc.x * fdot;
            if (u == 0u) acc -= sc.y * bs_row[b];
        }
        acc = simd_sum(acc);
    }

    if (lane == 0u) {
        acc *= p.out_scale;
        if (p.softcap > 0.0f) acc = p.softcap * tanh(acc / p.softcap);
        y[(ulong)m_idx * (ulong)p.n + (ulong)r] = acc;
    }
}

// Batched Q4_G256 kernel for M = 2..15 (reads each weight uint4 ONCE per 8 tokens).
// Grid: ((n + 3) / 4, (m + 7) / 8, 1), TG: (128, 1, 1).
kernel void glm_linear_q4_g256_batch8(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device const float* xblk_sum [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant GlimmerMatParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = bid.x * 4u + sg;
    uint m0 = bid.y * 8u;
    if (r >= p.n || m0 >= p.m) return;
    uint m_cnt = min(8u, p.m - m0);

    uint nb = p.k >> 8;
    device const uint4* qs_u4 = (device const uint4*)(w_base + p.w_off);
    device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.n * (ulong)nb * 128ul);
    ulong row_u4 = (ulong)r * (ulong)(nb << 3);
    ulong row_sc = (ulong)r * (ulong)nb;

    uint bi = lane >> 3;
    uint u  = lane & 7u;
    uint g  = u >> 1;
    uint hf = u & 1u;
    uint x_off_in_blk = g * 64u + hf * 16u;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint b = bi; b < nb; b += 4u) {
        uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
        float2 sc = sc_base[row_sc + (ulong)b];
        uint l0 = qw.x & 0x0F0F0F0Fu, h0 = (qw.x >> 4) & 0x0F0F0F0Fu;
        uint l1 = qw.y & 0x0F0F0F0Fu, h1 = (qw.y >> 4) & 0x0F0F0F0Fu;
        uint l2 = qw.z & 0x0F0F0F0Fu, h2 = (qw.z >> 4) & 0x0F0F0F0Fu;
        uint l3 = qw.w & 0x0F0F0F0Fu, h3 = (qw.w >> 4) & 0x0F0F0F0Fu;
        uint xbase = (b << 8) + x_off_in_blk;
        if (p.act_quant != 0u) {
            for (uint t = 0u; t < m_cnt; ++t) {
                device const char4* x0 = (device const char4*)(x_q + (ulong)(m0 + t) * (ulong)p.k + xbase);
                device const char4* x1 = x0 + 8u;
                int idot = dot_u32_c4(l0, h0, x0[0], x1[0]) + dot_u32_c4(l1, h1, x0[1], x1[1])
                         + dot_u32_c4(l2, h2, x0[2], x1[2]) + dot_u32_c4(l3, h3, x0[3], x1[3]);
                acc[t] += sc.x * (float)idot;
                if (u == 0u) acc[t] -= sc.y * xblk_sum[(ulong)(m0 + t) * (ulong)nb + (ulong)b];
            }
        } else {
            for (uint t = 0u; t < m_cnt; ++t) {
                device const float4* x0 = (device const float4*)(x_f32 + (ulong)(m0 + t) * (ulong)p.k + xbase);
                device const float4* x1 = x0 + 8u;
                float fdot = dot_u32_f4(l0, h0, x0[0], x1[0]) + dot_u32_f4(l1, h1, x0[1], x1[1])
                           + dot_u32_f4(l2, h2, x0[2], x1[2]) + dot_u32_f4(l3, h3, x0[3], x1[3]);
                acc[t] += sc.x * fdot;
                if (u == 0u) acc[t] -= sc.y * xblk_sum[(ulong)(m0 + t) * (ulong)nb + (ulong)b];
            }
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float val = simd_sum(acc[t]);
        if (lane == 0u) {
            if (p.act_quant != 0u) val *= x_sc[m0 + t];
            val *= p.out_scale;
            if (p.softcap > 0.0f) val = p.softcap * tanh(val / p.softcap);
            y[(ulong)(m0 + t) * (ulong)p.n + (ulong)r] = val;
        }
    }
}

#if !defined(MARROW_NO_NAX)
// Metal 4.0 NAX register-accumulator (cooperative_tensor) + uint4-dequant GEMM for Q4_G256.
// Tile: BM x 64 (C = A[BM, K] * B[N, K]^T). C stays 100% in NAX hardware registers (0 B TG mem)!
// Padded stride NAX_LD = 72 halfs (144 B) breaks 8-way shared-memory bank conflicts.
template <int BM>
static inline void glm_q4_g256_nax_impl(
    device const uchar* w_base,
    device const float* x_f32,
    device const char* x_q,
    device const float* x_sc,
    device float* y,
    constant GlimmerMatParams& p,
    threadgroup half* A_tile, // [BM, NAX_LD]
    threadgroup half* B_tile, // [64, NAX_LD] (row = n_local, col = k_local)
    uint2 bid,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NAX_LD = 72;
    uint m0 = bid.y * uint(BM);
    uint n0 = bid.x * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    uint nb = p.k >> 8;
    device const uint4* qs_u4 = (device const uint4*)(w_base + p.w_off);
    device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.n * (ulong)nb * 128ul);

    const array<int, 2> sa = {1, NAX_LD};
    const array<int, 2> sb = {1, NAX_LD};
    auto ta = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(A_tile, extents<int, BK, BM>(), sa);
    auto tb = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(B_tile, extents<int, BK, BN>(), sb);
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k; k0 += uint(BK)) {
        uint blk_in_row = k0 >> 8;
        uint g_in_blk = (k0 >> 6) & 3u;

        // Vectorized float4 / char4 -> half4 load of A_tile [BM, NAX_LD] (16 vec4 per row).
        for (uint i = tid; i < uint(BM * 16); i += 128u) {
            uint mr = i >> 4;
            uint kc4 = (i & 15u) << 2;
            uint gm = m0 + mr;
            threadgroup half4* dst = (threadgroup half4*)(A_tile + mr * uint(NAX_LD) + kc4);
            if (gm < p.m) {
                ulong xoff = (ulong)gm * (ulong)p.k + k0 + kc4;
                if (p.act_quant != 0u) {
                    float sc = x_sc[gm];
                    char4 cv = *(device const char4*)(x_q + xoff);
                    *dst = half4(float4(cv) * sc);
                } else {
                    float4 fv = *(device const float4*)(x_f32 + xoff);
                    *dst = half4(fv);
                }
            } else {
                *dst = half4(0.0f);
            }
        }

        // Vectorized uint4 -> half4 FMA dequant of B_tile [64, NAX_LD]: 1 uint4 per thread!
        {
            uint nr = tid >> 1;      // 0..63
            uint hf = tid & 1u;      // 0 (l=0..15) or 1 (l=16..31)
            uint gn = n0 + nr;
            uint base_lo = nr * uint(NAX_LD) + hf * 16u;
            uint base_hi = base_lo + 32u;
            if (gn < p.n) {
                ulong blk_idx = (ulong)gn * (ulong)nb + (ulong)blk_in_row;
                uint4 qw = qs_u4[blk_idx * 8ul + (ulong)(g_in_blk * 2u + hf)];
                float2 sc = sc_base[blk_idx];
                half s_h = half(sc.x);
                half neg_m_h = half(-sc.y);
                uint words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint w = words[wi];
                    half4 q_lo = half4(half(w & 0xFu), half((w >> 8) & 0xFu), half((w >> 16) & 0xFu), half((w >> 24) & 0xFu));
                    half4 q_hi = half4(half((w >> 4) & 0xFu), half((w >> 12) & 0xFu), half((w >> 20) & 0xFu), half((w >> 28) & 0xFu));
                    *(threadgroup half4*)(B_tile + base_lo + wi * 4u) = fma(q_lo, s_h, neg_m_h);
                    *(threadgroup half4*)(B_tile + base_hi + wi * 4u) = fma(q_hi, s_h, neg_m_h);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    *(threadgroup half4*)(B_tile + base_lo + wi * 4u) = half4(0.0f);
                    *(threadgroup half4*)(B_tile + base_hi + wi * 4u) = half4(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(ta, tb, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store directly from registers to device memory (with optional out_scale + softcap).
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                float v = cT[i] * p.out_scale;
                if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
                y[(ulong)gm * (ulong)p.n + (ulong)gn] = v;
            }
        }
    }
}

kernel void glm_linear_q4_g256_nax_16(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GlimmerMatParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tile[16 * 72];
    threadgroup half B_tile[64 * 72];
    glm_q4_g256_nax_impl<16>(w_base, x_f32, x_q, x_sc, y, p, A_tile, B_tile, bid, tid);
}

kernel void glm_linear_q4_g256_nax_32(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GlimmerMatParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tile[32 * 72];
    threadgroup half B_tile[64 * 72];
    glm_q4_g256_nax_impl<32>(w_base, x_f32, x_q, x_sc, y, p, A_tile, B_tile, bid, tid);
}

kernel void glm_linear_q4_g256_nax_64(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant GlimmerMatParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tile[64 * 72];
    threadgroup half B_tile[64 * 72];
    glm_q4_g256_nax_impl<64>(w_base, x_f32, x_q, x_sc, y, p, A_tile, B_tile, bid, tid);
}
#endif // !MARROW_NO_NAX

// Shared-KV GQA-16 FlashAttention (1 TG per (kv_head, seq_q), 4 simdgroups = 128 threads).
// Loads each KV token once into threadgroup memory and reuses across all group Q heads!
// Grid: (n_kv_heads, seq_q, 1), TG: (128, 1, 1).
kernel void glm_gqa_attn_gated_shared(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const half* kv_k_f16 [[buffer(2)]],
    device const half* kv_v_f16 [[buffer(3)]],
    device const uchar* kv_k_q4 [[buffer(4)]],
    device const half* kv_k_sc [[buffer(5)]],
    device const half* kv_k_off [[buffer(6)]],
    device const uchar* kv_v_q4 [[buffer(7)]],
    device const half* kv_v_sc [[buffer(8)]],
    device const half* kv_v_off [[buffer(9)]],
    device float* attn_out [[buffer(10)]],
    constant GlimmerAttnParams& p [[buffer(11)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = bid.x;
    uint t = bid.y;
    if (kvh >= p.n_kv_heads || t >= p.seq_q) return;

    uint hd = p.head_dim; // 128
    uint group = p.n_heads / p.n_kv_heads; // 16 for Glimmer 30B
    uint q_dim = p.n_heads * hd;
    uint kv_dim = p.n_kv_heads * hd;
    uint pos = p.start_pos + t;
    uint first = (p.is_swa != 0u && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
    uint n_vec = hd >> 5;
    uint total_grp = p.n_kv_heads * n_vec;
    bool use_f16 = (p.is_swa != 0u || p.kv_dtype == 0u);

    constexpr uint TILE_K = 16u;
    threadgroup float sk[TILE_K * 128u];
    threadgroup float sv[TILE_K * 128u];

    // Each simdgroup handles `q_per_sg` Q heads (4 for GQA-16 / 4 sgs).
    uint q_per_sg = (group + 3u) >> 2;
    float q_reg[4][4];
    float acc[4][4];
    float m_run[4];
    float l_run[4];
    for (uint qk = 0u; qk < q_per_sg; ++qk) {
        uint lh = sg * q_per_sg + qk;
        m_run[qk] = -INFINITY;
        l_run[qk] = 0.0f;
        for (uint g = 0u; g < n_vec; ++g) {
            acc[qk][g] = 0.0f;
            q_reg[qk][g] = (lh < group) ? q[(ulong)t * (ulong)q_dim + (ulong)(kvh * group + lh) * hd + g * 32u + lane] : 0.0f;
        }
    }

    uint ring = (p.kv_ring_len > 0u) ? p.kv_ring_len : p.sliding_window;
    for (uint kb = first; kb <= pos; kb += TILE_K) {
        uint kt_cnt = min(TILE_K, pos + 1u - kb);
        // Cooperative load of K/V tile into shared memory (128 threads).
        for (uint kt = sg; kt < kt_cnt; kt += 4u) {
            uint kp = kb + kt;
            uint slot = (p.is_swa != 0u) ? (kp % ring) : kp;
            if (use_f16) {
                ulong base = (ulong)slot * (ulong)kv_dim + (ulong)kvh * hd;
                for (uint g = 0u; g < n_vec; ++g) {
                    uint c = g * 32u + lane;
                    sk[kt * 128u + c] = (float)kv_k_f16[base + c];
                    sv[kt * 128u + c] = (float)kv_v_f16[base + c];
                }
            } else {
                for (uint g = 0u; g < n_vec; ++g) {
                    ulong gidx = (ulong)slot * (ulong)total_grp + (ulong)(kvh * n_vec + g);
                    float k_sc = (float)kv_k_sc[gidx];
                    float k_of = (float)kv_k_off[gidx];
                    float v_sc = (float)kv_v_sc[gidx];
                    float v_of = (float)kv_v_off[gidx];
                    uint bi = lane & 15u;
                    uchar kb_u = kv_k_q4[gidx * 16ul + bi];
                    uchar vb_u = kv_v_q4[gidx * 16ul + bi];
                    float kq = (float)((lane < 16u) ? (kb_u & 0xFu) : (kb_u >> 4));
                    float vq = (float)((lane < 16u) ? (vb_u & 0xFu) : (vb_u >> 4));
                    sk[kt * 128u + g * 32u + lane] = (kq + k_of) * k_sc;
                    sv[kt * 128u + g * 32u + lane] = (vq + v_of) * v_sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt = 0u; kt < kt_cnt; ++kt) {
            float k_r[4], v_r[4];
            for (uint g = 0u; g < n_vec; ++g) {
                uint c = g * 32u + lane;
                k_r[g] = sk[kt * 128u + c];
                v_r[g] = sv[kt * 128u + c];
            }
            for (uint qk = 0u; qk < q_per_sg; ++qk) {
                if (sg * q_per_sg + qk >= group) continue;
                float dot = q_reg[qk][0] * k_r[0] + q_reg[qk][1] * k_r[1] + q_reg[qk][2] * k_r[2] + q_reg[qk][3] * k_r[3];
                float score = simd_sum(dot) * p.kq_scale;
                float m_new = max(m_run[qk], score);
                float alpha = (m_run[qk] == -INFINITY) ? 0.0f : exp(m_run[qk] - m_new);
                float beta = exp(score - m_new);
                l_run[qk] = l_run[qk] * alpha + beta;
                for (uint g = 0u; g < n_vec; ++g) {
                    acc[qk][g] = acc[qk][g] * alpha + beta * v_r[g];
                }
                m_run[qk] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint qk = 0u; qk < q_per_sg; ++qk) {
        uint lh = sg * q_per_sg + qk;
        if (lh >= group) continue;
        float inv_l = (l_run[qk] > 0.0f) ? (1.0f / l_run[qk]) : 0.0f;
        uint h = kvh * group + lh;
        ulong base = (ulong)t * (ulong)q_dim + (ulong)h * hd;
        for (uint g = 0u; g < n_vec; ++g) {
            uint c = g * 32u + lane;
            float sig = 1.0f / (1.0f + exp(-gate[base + c]));
            attn_out[base + c] = (acc[qk][g] * inv_l) * sig;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. 2-Stage 1-Bit Sign Coarse Screen -> Exact Q4_G256 Refine LM Head
//    Scans 160 MB head1b matrix (vs 930 MB Q4_G256) and emits top-4 candidates
//    per 1024-row TG (792 candidates total for vocab=202,048), then refines
//    exact Q4_G256 dot product + logit_scale + softcap + argmax.
// ---------------------------------------------------------------------------

struct GlimmerHead1bParams {
    ulong h1b_off;
    uint vocab;
    uint dim;
    uint cand_per_tg;
    uint n_tgs;
};

// 4-bit Float-LUT 1-bit sign(W) . float32(x) coarse screen (preserves 100% of activation magnitudes!).
// Grid: ((vocab + 1023) / 1024, 1, 1), TG: (256, 1, 1).
kernel void glm_lm_head_1bit_stage1(
    device const uchar* h1b_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device int* cand_score [[buffer(2)]],
    device uint* cand_idx [[buffer(3)]],
    constant GlimmerHead1bParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n_steps = p.dim >> 6; // 64 cols per uint2 (104 for dim=6656)
    device const uint2* h1b_u2 = (device const uint2*)(h1b_base + p.h1b_off);
    threadgroup float lut[256];
    threadgroup float best_v[8];
    threadgroup uint best_i[8];
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint win_id_bc;
    if (tid < 8u) { best_v[tid] = -INFINITY; best_i[tid] = 0u; }

    uint nib = tid >> 4;
    uint pat = tid & 15u;
    float4 sv = float4(
        (pat & 1u) ? 1.0f : -1.0f,
        (pat & 2u) ? 1.0f : -1.0f,
        (pat & 4u) ? 1.0f : -1.0f,
        (pat & 8u) ? 1.0f : -1.0f
    );
    uint k_tg = min(p.cand_per_tg, 8u);

    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        uint r = bid + (chunk * 256u + tid) * p.n_tgs;
        bool valid_r = (r < p.vocab);
        float acc = 0.0f;
        for (uint s = 0u; s < n_steps; ++s) {
            float4 xv = *(device const float4*)(x_f32 + (s << 6) + (nib << 2));
            lut[tid] = dot(xv, sv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                uint2 wv = h1b_u2[(ulong)r * (ulong)n_steps + (ulong)s];
                uint wx = wv.x, wy = wv.y;
                acc += lut[0u + (wx & 15u)]        + lut[16u + ((wx >> 4) & 15u)]
                     + lut[32u + ((wx >> 8) & 15u)] + lut[48u + ((wx >> 12) & 15u)]
                     + lut[64u + ((wx >> 16) & 15u)] + lut[80u + ((wx >> 20) & 15u)]
                     + lut[96u + ((wx >> 24) & 15u)] + lut[112u + (wx >> 28)]
                     + lut[128u + (wy & 15u)]       + lut[144u + ((wy >> 4) & 15u)]
                     + lut[160u + ((wy >> 8) & 15u)] + lut[176u + ((wy >> 12) & 15u)]
                     + lut[192u + ((wy >> 16) & 15u)] + lut[208u + ((wy >> 20) & 15u)]
                     + lut[224u + ((wy >> 24) & 15u)] + lut[240u + (wy >> 28)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float my_v = valid_r ? acc : -INFINITY;
        uint my_i = r;
        for (uint pick = 0u; pick < k_tg; ++pick) {
            float bv = my_v;
            uint bi = my_i;
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sg_v[sg] = bv; sg_i[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float gv = (lane < 8u) ? sg_v[lane] : -INFINITY;
                uint gi = (lane < 8u) ? sg_i[lane] : 0u;
                for (ushort off = 4; off > 0; off >>= 1) {
                    float ov = simd_shuffle_down(gv, off);
                    uint oi = simd_shuffle_down(gi, off);
                    if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                }
                if (lane == 0u) {
                    win_id_bc = gi;
                    if (gv > best_v[0]) {
                        best_v[0] = gv; best_i[0] = gi;
                        for (uint kk = 0u; kk + 1u < k_tg; ++kk) {
                            if (best_v[kk] > best_v[kk + 1u]) {
                                float tv = best_v[kk]; best_v[kk] = best_v[kk + 1u]; best_v[kk + 1u] = tv;
                                uint ti = best_i[kk]; best_i[kk] = best_i[kk + 1u]; best_i[kk + 1u] = ti;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r && my_i == win_id_bc) my_v = -INFINITY;
        }
    }

    if (tid < k_tg) {
        uint out_base = bid * p.cand_per_tg;
        cand_score[out_base + tid] = int(best_v[tid] * 100.0f);
        cand_idx[out_base + tid] = best_i[tid];
    }
}

struct GlimmerRefineParams {
    ulong w_off;
    uint vocab;
    uint dim;
    uint n_cands;
    uint act_quant;
    float out_scale;
    float softcap;
};

// Exact Q4_G256 refinement over n_cands candidates + argmax in a single pass.
// Grid: (n_cands_groups, 1, 1) -> stage 1 writes exact scores to cand_logit; stage 2 argmax picks winner!
kernel void glm_lm_head_refine_g256(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device const float* xblk_sum [[buffer(4)]],
    device const uint* cand_idx [[buffer(5)]],
    device float* cand_logit [[buffer(6)]],
    constant GlimmerRefineParams& p [[buffer(7)]],
    uint bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ci = bid * 4u + sg;
    if (ci >= p.n_cands) return;
    uint r = cand_idx[ci];
    if (r >= p.vocab) {
        if (lane == 0u) cand_logit[ci] = -INFINITY;
        return;
    }
    uint nb = p.dim >> 8;
    device const uint4* qs_u4 = (device const uint4*)(w_base + p.w_off);
    device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.vocab * (ulong)nb * 128ul);
    ulong row_u4 = (ulong)r * (ulong)(nb << 3);
    ulong row_sc = (ulong)r * (ulong)nb;

    uint bi = lane >> 3;
    uint u  = lane & 7u;
    uint g  = u >> 1;
    uint hf = u & 1u;
    uint x_off_in_blk = g * 64u + hf * 16u;

    float acc = 0.0f;
    if (p.act_quant != 0u) {
        for (uint b = bi; b < nb; b += 4u) {
            uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
            float2 sc = sc_base[row_sc + (ulong)b];
            device const char4* x0 = (device const char4*)(x_q + (b << 8) + x_off_in_blk);
            device const char4* x1 = x0 + 8u;
            int idot = dot_u32_c4(qw.x & 0x0F0F0F0Fu, (qw.x >> 4) & 0x0F0F0F0Fu, x0[0], x1[0])
                     + dot_u32_c4(qw.y & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu, x0[1], x1[1])
                     + dot_u32_c4(qw.z & 0x0F0F0F0Fu, (qw.z >> 4) & 0x0F0F0F0Fu, x0[2], x1[2])
                     + dot_u32_c4(qw.w & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu, x0[3], x1[3]);
            acc += sc.x * (float)idot;
            if (u == 0u) acc -= sc.y * xblk_sum[b];
        }
        acc = simd_sum(acc) * x_sc[0];
    } else {
        for (uint b = bi; b < nb; b += 4u) {
            uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
            float2 sc = sc_base[row_sc + (ulong)b];
            device const float4* x0 = (device const float4*)(x_f32 + (b << 8) + x_off_in_blk);
            device const float4* x1 = x0 + 8u;
            float fdot = dot_u32_f4(qw.x & 0x0F0F0F0Fu, (qw.x >> 4) & 0x0F0F0F0Fu, x0[0], x1[0])
                       + dot_u32_f4(qw.y & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu, x0[1], x1[1])
                       + dot_u32_f4(qw.z & 0x0F0F0F0Fu, (qw.z >> 4) & 0x0F0F0F0Fu, x0[2], x1[2])
                       + dot_u32_f4(qw.w & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu, x0[3], x1[3]);
            acc += sc.x * fdot;
            if (u == 0u) acc -= sc.y * xblk_sum[b];
        }
        acc = simd_sum(acc);
    }
    if (lane == 0u) {
        acc *= p.out_scale;
        if (p.softcap > 0.0f) acc = p.softcap * tanh(acc / p.softcap);
        cand_logit[ci] = acc;
    }
}

kernel void glm_lm_head_argmax_cands(
    device const float* cand_logit [[buffer(0)]],
    device const uint* cand_idx [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant GlimmerArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = cand_logit[i];
        uint idx = cand_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = (lane < 8u) ? sv[lane] : -INFINITY;
        uint bi = (lane < 8u) ? si[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) out_tok[0] = bi;
    }
}

// ---------------------------------------------------------------------------
// 10. Batched 2-stage 1-bit LM head (M = 1..16, reads 160 MB head1b ONCE!)
//     + DFlash-2 Target Tap Capture & Native Non-Causal Block Diffusion Kernels
// ---------------------------------------------------------------------------

struct GlimmerHead1bBatchParams {
    ulong h1b_off;
    uint vocab;
    uint dim;
    uint m;
    uint cand_per_tg; // e.g. 4
    uint n_tgs;
    uint _pad;
};

// Batched 4-bit Float-LUT 1-bit sign(W) . float32(x) coarse screen (m <= 16).
// Grid: (n_tgs, 1, 1), TG: (256, 1, 1).
// Writes cand_idx[pos * n_tgs * cand_per_tg + bid * cand_per_tg + k].
kernel void glm_lm_head_1bit_stage1_batch(
    device const uchar* h1b_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device uint* cand_idx [[buffer(2)]],
    constant GlimmerHead1bBatchParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n_steps = p.dim >> 6; // 104
    uint m_cnt = min(p.m, 16u);
    uint n_q = (m_cnt + 3u) >> 2;
    uint k_tg = min(p.cand_per_tg, 4u);
    device const uint2* h1b_u2 = (device const uint2*)(h1b_base + p.h1b_off);

    threadgroup half4 lut[256][4];
    threadgroup float best_v[16][4];
    threadgroup uint best_i[16][4];
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint win_id_bc;
    if (tid < 64u) {
        best_v[tid >> 2][tid & 3u] = -INFINITY;
        best_i[tid >> 2][tid & 3u] = 0u;
    }

    uint nib = tid >> 4;
    uint pat = tid & 15u;
    float4 sv = float4(
        (pat & 1u) ? 1.0f : -1.0f,
        (pat & 2u) ? 1.0f : -1.0f,
        (pat & 4u) ? 1.0f : -1.0f,
        (pat & 8u) ? 1.0f : -1.0f
    );
    uint x_off_col = nib << 2;

    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        uint r = bid + (chunk * 256u + tid) * p.n_tgs;
        bool valid_r = (r < p.vocab);
        float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };

        for (uint s = 0u; s < n_steps; ++s) {
            uint col_base = (s << 6) + x_off_col;
            for (uint q = 0u; q < n_q; ++q) {
                uint t0 = q * 4u;
                float d0 = (t0 + 0u < m_cnt) ? dot(*(device const float4*)(x_f32 + (ulong)(t0 + 0u) * (ulong)p.dim + col_base), sv) : 0.0f;
                float d1 = (t0 + 1u < m_cnt) ? dot(*(device const float4*)(x_f32 + (ulong)(t0 + 1u) * (ulong)p.dim + col_base), sv) : 0.0f;
                float d2 = (t0 + 2u < m_cnt) ? dot(*(device const float4*)(x_f32 + (ulong)(t0 + 2u) * (ulong)p.dim + col_base), sv) : 0.0f;
                float d3 = (t0 + 3u < m_cnt) ? dot(*(device const float4*)(x_f32 + (ulong)(t0 + 3u) * (ulong)p.dim + col_base), sv) : 0.0f;
                lut[tid][q] = half4(half(d0), half(d1), half(d2), half(d3));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                uint2 wv = h1b_u2[(ulong)r * (ulong)n_steps + (ulong)s];
                uint wx = wv.x, wy = wv.y;
                uint idx_arr[16] = {
                    0u + (wx & 15u),         16u + ((wx >> 4) & 15u),
                    32u + ((wx >> 8) & 15u), 48u + ((wx >> 12) & 15u),
                    64u + ((wx >> 16) & 15u), 80u + ((wx >> 20) & 15u),
                    96u + ((wx >> 24) & 15u), 112u + (wx >> 28),
                    128u + (wy & 15u),        144u + ((wy >> 4) & 15u),
                    160u + ((wy >> 8) & 15u), 176u + ((wy >> 12) & 15u),
                    192u + ((wy >> 16) & 15u), 208u + ((wy >> 20) & 15u),
                    224u + ((wy >> 24) & 15u), 240u + (wy >> 28)
                };
                for (uint q = 0u; q < n_q; ++q) {
                    float4 sum_q = acc[q];
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 16u; ++k) {
                        sum_q += float4(lut[idx_arr[k]][q]);
                    }
                    acc[q] = sum_q;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint t = 0u; t < m_cnt; ++t) {
            float my_v = valid_r ? acc[t >> 2][t & 3u] : -INFINITY;
            uint my_i = r;
            for (uint pick = 0u; pick < k_tg; ++pick) {
                float bv = my_v;
                uint bi = my_i;
                for (ushort off = 16; off > 0; off >>= 1) {
                    float ov = simd_shuffle_down(bv, off);
                    uint oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) { sg_v[sg] = bv; sg_i[sg] = bi; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float gv = (lane < 8u) ? sg_v[lane] : -INFINITY;
                    uint gi = (lane < 8u) ? sg_i[lane] : 0u;
                    for (ushort off = 4; off > 0; off >>= 1) {
                        float ov = simd_shuffle_down(gv, off);
                        uint oi = simd_shuffle_down(gi, off);
                        if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                    }
                    if (lane == 0u) {
                        win_id_bc = gi;
                        if (gv > best_v[t][0]) {
                            best_v[t][0] = gv; best_i[t][0] = gi;
                            for (uint kk = 0u; kk + 1u < k_tg; ++kk) {
                                if (best_v[t][kk] > best_v[t][kk + 1u]) {
                                    float tv = best_v[t][kk]; best_v[t][kk] = best_v[t][kk + 1u]; best_v[t][kk + 1u] = tv;
                                    uint ti = best_i[t][kk]; best_i[t][kk] = best_i[t][kk + 1u]; best_i[t][kk + 1u] = ti;
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (valid_r && my_i == win_id_bc) my_v = -INFINITY;
            }
        }
    }

    uint stride_m = p.n_tgs * p.cand_per_tg;
    if (tid < m_cnt * k_tg) {
        uint t = tid / k_tg;
        uint k = tid - t * k_tg;
        cand_idx[t * stride_m + bid * p.cand_per_tg + k] = best_i[t][k];
    }
}

struct GlimmerRefineBatchParams {
    ulong w_off;
    uint vocab;
    uint dim;
    uint n_cands;
    uint m;
    uint act_quant;
    float out_scale;
    float softcap;
};

// Grid: ((n_cands + 3) / 4, m, 1), TG: (128, 1, 1).
kernel void glm_lm_head_refine_g256_batch(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device const char* x_q [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device const float* xblk_sum [[buffer(4)]],
    device const uint* cand_idx [[buffer(5)]],
    device float* cand_logit [[buffer(6)]],
    constant GlimmerRefineBatchParams& p [[buffer(7)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ci = bid.x * 4u + sg;
    uint t = bid.y;
    if (ci >= p.n_cands || t >= p.m) return;
    ulong c_off = (ulong)t * (ulong)p.n_cands + (ulong)ci;
    uint r = cand_idx[c_off];
    if (r >= p.vocab) {
        if (lane == 0u) cand_logit[c_off] = -INFINITY;
        return;
    }
    uint nb = p.dim >> 8;
    device const uint4* qs_u4 = (device const uint4*)(w_base + p.w_off);
    device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.vocab * (ulong)nb * 128ul);
    ulong row_u4 = (ulong)r * (ulong)(nb << 3);
    ulong row_sc = (ulong)r * (ulong)nb;

    uint bi = lane >> 3;
    uint u  = lane & 7u;
    uint g  = u >> 1;
    uint hf = u & 1u;
    uint x_off_in_blk = g * 64u + hf * 16u;
    device const float* xf = x_f32 + (ulong)t * (ulong)p.dim;
    device const char*  xq = x_q   + (ulong)t * (ulong)p.dim;
    device const float* bs = xblk_sum + (ulong)t * (ulong)nb;

    float acc = 0.0f;
    if (p.act_quant != 0u) {
        for (uint b = bi; b < nb; b += 4u) {
            uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
            float2 sc = sc_base[row_sc + (ulong)b];
            device const char4* x0 = (device const char4*)(xq + (b << 8) + x_off_in_blk);
            device const char4* x1 = x0 + 8u;
            int idot = dot_u32_c4(qw.x & 0x0F0F0F0Fu, (qw.x >> 4) & 0x0F0F0F0Fu, x0[0], x1[0])
                     + dot_u32_c4(qw.y & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu, x0[1], x1[1])
                     + dot_u32_c4(qw.z & 0x0F0F0F0Fu, (qw.z >> 4) & 0x0F0F0F0Fu, x0[2], x1[2])
                     + dot_u32_c4(qw.w & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu, x0[3], x1[3]);
            acc += sc.x * (float)idot;
            if (u == 0u) acc -= sc.y * bs[b];
        }
        acc = simd_sum(acc) * x_sc[t];
    } else {
        for (uint b = bi; b < nb; b += 4u) {
            uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
            float2 sc = sc_base[row_sc + (ulong)b];
            device const float4* x0 = (device const float4*)(xf + (b << 8) + x_off_in_blk);
            device const float4* x1 = x0 + 8u;
            float fdot = dot_u32_f4(qw.x & 0x0F0F0F0Fu, (qw.x >> 4) & 0x0F0F0F0Fu, x0[0], x1[0])
                       + dot_u32_f4(qw.y & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu, x0[1], x1[1])
                       + dot_u32_f4(qw.z & 0x0F0F0F0Fu, (qw.z >> 4) & 0x0F0F0F0Fu, x0[2], x1[2])
                       + dot_u32_f4(qw.w & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu, x0[3], x1[3]);
            acc += sc.x * fdot;
            if (u == 0u) acc -= sc.y * bs[b];
        }
        acc = simd_sum(acc);
    }
    if (lane == 0u) {
        acc *= p.out_scale;
        if (p.softcap > 0.0f) acc = p.softcap * tanh(acc / p.softcap);
        cand_logit[c_off] = acc;
    }
}

struct GlimmerArgmaxBatchParams {
    uint n;
    uint m;
};

// Grid: (m, 1, 1), TG: (256, 1, 1).
kernel void glm_lm_head_argmax_batch(
    device const float* cand_logit [[buffer(0)]],
    device const uint* cand_idx [[buffer(1)]],
    device uint* out_toks [[buffer(2)]],
    constant GlimmerArgmaxBatchParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (bid >= p.m) return;
    ulong base = (ulong)bid * (ulong)p.n;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = cand_logit[base + i];
        uint idx = cand_idx[base + i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = (lane < 8u) ? sv[lane] : -INFINITY;
        uint bi = (lane < 8u) ? si[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) out_toks[bid] = bi;
    }
}

// Target tap capture for DFlash-2 (copies hidden state after layers [1, 13, 25, 37, 49]).
struct GlimmerTapParams {
    uint seq_q;
    uint dim;
    uint n_taps;
    uint tap_idx;
};

kernel void glm_copy_taps(
    device const float* x [[buffer(0)]],
    device float* taps [[buffer(1)]],
    constant GlimmerTapParams& p [[buffer(2)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    uint t = bid.y;
    if (t >= p.seq_q) return;
    uint tid = tid2.x;
    ulong src_base = (ulong)t * (ulong)p.dim;
    ulong dst_base = (ulong)t * (ulong)(p.n_taps * p.dim) + (ulong)p.tap_idx * (ulong)p.dim;
    for (uint c = bid.x * 256u + tid; c < p.dim; c += 256u * 32u) {
        taps[dst_base + c] = x[src_base + c];
    }
}

// DFlash-2 exact dynamic grouped conv (matches ggml-org/llama.cpp src/models/dflash2.cpp).
// out[pos, h] = sum_{tap=0}^{min(K-1, pos)} hidden[pos-tap, h] * (base[side,tap,h] + dynamic[pos,side,tap,h/gs])
struct DFlashConvParams {
    ulong base_off;
    uint block_size;
    uint hidden_size;
    uint kernel_size;
    uint group_size;
    uint side; // 0 = pre-op, 1 = post-op
    uint _pad;
};

kernel void glm_dflash2_conv(
    device const float* hidden [[buffer(0)]],
    device const float* dynamic [[buffer(1)]],
    device const uchar* base_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DFlashConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    if (h >= p.hidden_size || pos >= p.block_size) return;

    uint n_groups = p.hidden_size / p.group_size;
    uint g = h / p.group_size;
    uint dyn_stride = 2u * p.kernel_size * n_groups;
    device const float* base_f = (device const float*)(base_w + p.base_off);

    uint max_tap = min(p.kernel_size - 1u, pos);
    float acc = 0.0f;
    for (uint tap = 0u; tap <= max_tap; ++tap) {
        float hv = hidden[(ulong)(pos - tap) * (ulong)p.hidden_size + (ulong)h];
        float bv = base_f[(ulong)p.side * (ulong)(p.kernel_size * p.hidden_size) + (ulong)tap * (ulong)p.hidden_size + (ulong)h];
        float dv = dynamic[(ulong)pos * (ulong)dyn_stride + (ulong)p.side * (ulong)(p.kernel_size * n_groups) + (ulong)tap * (ulong)n_groups + (ulong)g];
        acc += hv * (bv + dv);
    }
    out[(ulong)pos * (ulong)p.hidden_size + (ulong)h] = acc;
}

// DFlash-2 QK RMSNorm + NeoX split-half RoPE + optional FP16 ring KV store.
struct DFlashQkNeoxParams {
    ulong qnorm_off;
    ulong knorm_off;
    uint seq_q;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rope_dim;
    uint sliding_window;
    uint mode; // 0 = inject_only (K/V -> ctx ring, no Q), 1 = draft_block (K/V -> blk scratch, Q/K normed+RoPE'd)
    float eps;
    float rope_theta;
};

kernel void glm_qk_norm_neox_rope_kv(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const uchar* qn_base [[buffer(3)]],
    device const uchar* kn_base [[buffer(4)]],
    device half* ctx_k [[buffer(5)]],
    device half* ctx_v [[buffer(6)]],
    device half* blk_k [[buffer(7)]],
    device half* blk_v [[buffer(8)]],
    constant DFlashQkNeoxParams& p [[buffer(9)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = bid.y;
    uint h_idx = bid.x;
    if (t >= p.seq_q) return;
    bool is_q = (p.mode == 1u) && (h_idx < p.n_heads);
    uint local_h = (p.mode == 1u) ? (is_q ? h_idx : (h_idx - p.n_heads)) : h_idx;
    if (p.mode == 0u && local_h >= p.n_kv_heads) return;
    if (p.mode == 1u && !is_q && local_h >= p.n_kv_heads) return;

    uint hd = p.head_dim;
    device float* vec = is_q
        ? (q + (ulong)t * (ulong)(p.n_heads * hd) + (ulong)local_h * hd)
        : (k + (ulong)t * (ulong)(p.n_kv_heads * hd) + (ulong)local_h * hd);
    device const uchar* nw = is_q ? (qn_base + p.qnorm_off) : (kn_base + p.knorm_off);

    float sq = 0.0f;
    for (uint c = lane; c < hd; c += 32u) { float val = vec[c]; sq += val * val; }
    float inv = rsqrt(simd_sum(sq) / (float)hd + p.eps);
    for (uint c = lane; c < hd; c += 32u) { vec[c] = vec[c] * inv * load_f32_ua(nw + (ulong)c * 4ul); }
    simdgroup_barrier(mem_flags::mem_device);

    // NeoX split-half RoPE: pairs (i, i + half_d)
    float pos_f = (float)(p.start_pos + t);
    uint half_d = p.rope_dim >> 1;
    for (uint i = lane; i < half_d; i += 32u) {
        float freq = pow(p.rope_theta, -2.0f * (float)i / (float)p.rope_dim);
        float ang = pos_f * freq;
        float s = sin(ang), c = cos(ang);
        float x0 = vec[i];
        float x1 = vec[i + half_d];
        vec[i] = x0 * c - x1 * s;
        vec[i + half_d] = x0 * s + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_device);

    if (is_q) return;

    uint kv_dim = p.n_kv_heads * hd;
    device const float* vvec = v + (ulong)t * (ulong)kv_dim + (ulong)local_h * hd;
    if (p.mode == 0u) {
        uint slot = (p.start_pos + t) % p.sliding_window;
        ulong dst = (ulong)slot * (ulong)kv_dim + (ulong)local_h * hd;
        for (uint c = lane; c < hd; c += 32u) {
            ctx_k[dst + c] = (half)vec[c];
            ctx_v[dst + c] = (half)vvec[c];
        }
    } else {
        ulong dst = (ulong)t * (ulong)kv_dim + (ulong)local_h * hd;
        for (uint c = lane; c < hd; c += 32u) {
            blk_k[dst + c] = (half)vec[c];
            blk_v[dst + c] = (half)vvec[c];
        }
    }
}

// DFlash-2 non-causal GQA-4 attention over [committed ctx ring (ctx_len), block KV (block_size)].
// Grid: (n_heads, block_size, 1), TG: (32, 1, 1).
struct DFlashAttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint ctx_len;
    uint sliding_window;
    uint block_size;
    float kq_scale;
    uint kv_ring_len;
};

kernel void glm_dflash_noncausal_attn(
    device const float* q [[buffer(0)]],
    device const half* ctx_k [[buffer(1)]],
    device const half* ctx_v [[buffer(2)]],
    device const half* blk_k [[buffer(3)]],
    device const half* blk_v [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant DFlashAttnParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = bid.x;
    uint t = bid.y;
    if (h >= p.n_heads || t >= p.block_size) return;

    uint hd = p.head_dim; // 128
    uint group = p.n_heads / p.n_kv_heads;
    uint kvh = h / group;
    uint q_dim = p.n_heads * hd;
    uint kv_dim = p.n_kv_heads * hd;
    uint n_vec = hd >> 5;

    device const float* qh = q + (ulong)t * (ulong)q_dim + (ulong)h * hd;
    float q_reg[4] = {0,0,0,0};
    float acc[4] = {0,0,0,0};
    for (uint g = 0u; g < n_vec; ++g) q_reg[g] = qh[g * 32u + lane];

    float m_run = -INFINITY, l_run = 0.0f;
    uint first = (p.ctx_len > p.sliding_window) ? (p.ctx_len - p.sliding_window) : 0u;

    // 1. Attend committed context KV
    for (uint kp = first; kp < p.ctx_len; ++kp) {
        uint slot = kp % p.sliding_window;
        ulong base = (ulong)slot * (ulong)kv_dim + (ulong)kvh * hd;
        float dot = 0.0f;
        float vr[4];
        for (uint g = 0u; g < n_vec; ++g) {
            uint c = g * 32u + lane;
            dot += q_reg[g] * (float)ctx_k[base + c];
            vr[g] = (float)ctx_v[base + c];
        }
        float score = simd_sum(dot) * p.kq_scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float beta = exp(score - m_new);
        l_run = l_run * alpha + beta;
        for (uint g = 0u; g < n_vec; ++g) acc[g] = acc[g] * alpha + beta * vr[g];
        m_run = m_new;
    }

    // 2. Attend ALL block tokens (non-causal)
    for (uint bt = 0u; bt < p.block_size; ++bt) {
        ulong base = (ulong)bt * (ulong)kv_dim + (ulong)kvh * hd;
        float dot = 0.0f;
        float vr[4];
        for (uint g = 0u; g < n_vec; ++g) {
            uint c = g * 32u + lane;
            dot += q_reg[g] * (float)blk_k[base + c];
            vr[g] = (float)blk_v[base + c];
        }
        float score = simd_sum(dot) * p.kq_scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float beta = exp(score - m_new);
        l_run = l_run * alpha + beta;
        for (uint g = 0u; g < n_vec; ++g) acc[g] = acc[g] * alpha + beta * vr[g];
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device float* oh = attn_out + (ulong)t * (ulong)q_dim + (ulong)h * hd;
    for (uint g = 0u; g < n_vec; ++g) oh[g * 32u + lane] = acc[g] * inv_l;
}

// Fast batched FP16 linear for DFlash-2 conv_proj and selector_hidden tensors.
// Grid: ((n + 3) / 4, (m + 7) / 8, 1), TG: (128, 1, 1).
kernel void glm_linear_f16_batch(
    device const uchar* w_base [[buffer(0)]],
    device const float* x_f32 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlimmerMatParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = bid.x * 4u + sg;
    uint m0 = bid.y * 8u;
    if (r >= p.n || m0 >= p.m) return;
    uint m_cnt = min(8u, p.m - m0);
    device const half* wrow = (device const half*)(w_base + p.w_off) + (ulong)r * (ulong)p.k;
    float acc[8] = {0,0,0,0,0,0,0,0};
    uint k4 = p.k >> 2;
    device const half4* w4 = (device const half4*)wrow;
    for (uint c = lane; c < k4; c += 32u) {
        float4 wv = float4(w4[c]);
        for (uint t = 0u; t < m_cnt; ++t) {
            float4 xv = ((device const float4*)(x_f32 + (ulong)(m0 + t) * (ulong)p.k))[c];
            acc[t] += dot(wv, xv);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float val = simd_sum(acc[t]);
        if (lane == 0u) y[(ulong)(m0 + t) * (ulong)p.n + (ulong)r] = val;
    }
}

// Residual add inplace: x[i] += y[i]
kernel void glm_add_inplace(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    constant GlimmerElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) x[gid] += y[gid];
}

// ---------------------------------------------------------------------------
// 11. Prefill & Verify Optimizations:
//     - FP16 activation staging with zero-padded tail rows (`glm_act_to_h16`, `glm_swiglu_to_h16`)
//     - High-BW streaming `M=2..4` Q4_G256 kernel (`glm_linear_q4_g256_stream4_h16`)
//     - Metal 4 NAX `64x64`/`32x64` sg2 devA+tgB (`12.8 TFLOPS`, 8 KB TG, M-inner grid)
//     - Metal 4 NAX `16x16x32` register-direct (`0 B` TG, `0` barriers, `100-110 GB/s` for `M=5..24`)
//     - Fused Q+K+V+Gate and FFN Gate+Up dispatches (eliminating small-N K/V starvation)
//     - Metal 4 NAX GQA-16 Prefill FlashAttention (`4` query pos x `16` Q heads/TG, 27-34x faster)
// ---------------------------------------------------------------------------

struct GlimmerActH16Params {
    uint m;
    uint m_pad;
    uint k;
    uint act_quant;
};

// Converts [m, k] float32 (or int8 * x_sc) -> [m_pad, k] half with zero-padded tail rows.
// Grid: ((k/4 + 255) / 256, m_pad, 1) -> dispatchThreads((k/4), m_pad, 1), TG (256, 1, 1).
kernel void glm_act_to_h16(
    device const float* x_f32 [[buffer(0)]],
    device const char* x_q [[buffer(1)]],
    device const float* x_sc [[buffer(2)]],
    device half* y_h16 [[buffer(3)]],
    constant GlimmerActH16Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k4 = p.k >> 2;
    uint c4 = gid.x;
    uint r = gid.y;
    if (c4 >= k4 || r >= p.m_pad) return;
    ulong off4 = (ulong)r * (ulong)k4 + (ulong)c4;
    device half4* dst = ((device half4*)y_h16) + off4;
    if (r < p.m) {
        if (p.act_quant != 0u) {
            float sc = x_sc[r];
            char4 cv = ((device const char4*)x_q)[off4];
            *dst = half4(float4(cv) * sc);
        } else {
            float4 fv = ((device const float4*)x_f32)[off4];
            *dst = half4(fv);
        }
    } else {
        *dst = half4(0.0h);
    }
}

// Fused SwiGLU -> half with zero-padded tail rows (avoids 20 MB float write + reread for ffn_down).
kernel void glm_swiglu_to_h16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out_h16 [[buffer(2)]],
    constant GlimmerActH16Params& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k4 = p.k >> 2;
    uint c4 = gid.x;
    uint r = gid.y;
    if (c4 >= k4 || r >= p.m_pad) return;
    ulong off4 = (ulong)r * (ulong)k4 + (ulong)c4;
    device half4* dst = ((device half4*)out_h16) + off4;
    if (r < p.m) {
        float4 g = ((device const float4*)gate)[off4];
        float4 u = ((device const float4*)up)[off4];
        float4 s = g / (1.0f + exp(-g));
        *dst = half4(s * u);
    } else {
        *dst = half4(0.0h);
    }
}

static inline void glm_dequant_u32_pair(uint w, half s, half neg_m, thread half4& lo_out, thread half4& hi_out) {
    uchar4 lo_b = as_type<uchar4>(w & 0x0F0F0F0Fu);
    uchar4 hi_b = as_type<uchar4>((w >> 4) & 0x0F0F0F0Fu);
    lo_out = fma(half4(lo_b), s, neg_m);
    hi_out = fma(half4(hi_b), s, neg_m);
}

// High-BW streaming Q4_G256 GEMM for M = 2..4 (zero TG mem, zero barriers, works on Metal 3.2 & 4.0).
// Grid: ((m + 3) / 4, (n + 7) / 8, 1), TG: (256, 1, 1).
kernel void glm_linear_q4_g256_stream4_h16(
    device const uchar* w_base [[buffer(0)]],
    device const half* x_h16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlimmerMatParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m0 = bid.x * 4u;
    uint r = bid.y * 8u + sg;
    if (r >= p.n || m0 >= p.m) return;
    uint m_cnt = min(4u, p.m - m0);

    uint nb = p.k >> 8;
    device const uint4* qs_u4 = (device const uint4*)(w_base + p.w_off);
    device const float2* sc_base = (device const float2*)(w_base + p.w_off + (ulong)p.n * (ulong)nb * 128ul);
    ulong row_u4 = (ulong)r * (ulong)(nb << 3);
    ulong row_sc = (ulong)r * (ulong)nb;

    uint bi = lane >> 3;
    uint u  = lane & 7u;
    uint g  = u >> 1;
    uint hf = u & 1u;
    uint x_off = g * 64u + hf * 16u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = bi; b < nb; b += 4u) {
        uint4 qw = qs_u4[row_u4 + (ulong)(b << 3) + u];
        float2 sc = sc_base[row_sc + (ulong)b];
        half s_h = half(sc.x), nm_h = half(-sc.y);
        half4 l0, h0, l1, h1, l2, h2, l3, h3;
        glm_dequant_u32_pair(qw.x, s_h, nm_h, l0, h0);
        glm_dequant_u32_pair(qw.y, s_h, nm_h, l1, h1);
        glm_dequant_u32_pair(qw.z, s_h, nm_h, l2, h2);
        glm_dequant_u32_pair(qw.w, s_h, nm_h, l3, h3);

        uint xbase = (b << 8) + x_off;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const half4* x0 = (device const half4*)(x_h16 + (ulong)(m0 + t) * (ulong)p.k + xbase);
            device const half4* x1 = x0 + 8u;
            acc[t] += dot(float4(l0), float4(x0[0])) + dot(float4(h0), float4(x1[0]))
                    + dot(float4(l1), float4(x0[1])) + dot(float4(h1), float4(x1[1]))
                    + dot(float4(l2), float4(x0[2])) + dot(float4(h2), float4(x1[2]))
                    + dot(float4(l3), float4(x0[3])) + dot(float4(h3), float4(x1[3]));
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float val = simd_sum(acc[t]);
        if (lane == 0u) {
            val *= p.out_scale;
            if (p.softcap > 0.0f) val = p.softcap * tanh(val / p.softcap);
            y[(ulong)(m0 + t) * (ulong)p.n + (ulong)r] = val;
        }
    }
}

#if !defined(MARROW_NO_NAX)
// ---------------------------------------------------------------------------
// Metal 4.0 NAX High-Throughput Q4_G256 GEMM (devA half + 8 KB tgB, sg=2)
// Grid: ((m + BM - 1) / BM, (n + 63) / 64, 1) [M-inner for SLC weight reuse!], TG: (64, 1, 1).
// ---------------------------------------------------------------------------
template <int BM>
static inline void glm_q4_g256_nax_sg2_h16_core(
    device const uchar* w_ptr,
    device half* x_h16,
    device float* y,
    uint m, uint n, uint k,
    float out_scale, float softcap,
    uint m0, uint n0,
    threadgroup half* B_tile,
    uint tid
) {
    constexpr int BN = 64;
    constexpr int BK = 64;
    if (m0 >= m || n0 >= n) return;

    uint nb = k >> 8;
    device const uint4* qs_u4 = (device const uint4*)w_ptr;
    device const float2* sc_base = (device const float2*)(w_ptr + (ulong)n * (ulong)nb * 128ul);

    const array<int, 2> sb = {1, BK};
    const array<int, 2> sa = {1, int(k)};
    auto tb = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(B_tile, extents<int, BK, BN>(), sb);
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<2>> mm;
    auto ta_d = tensor<device half, extents<int, BK, BM>, tensor_inline>(x_h16, extents<int, BK, BM>(), sa);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(ta_d), decltype(tb), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint blk = 0u; blk < nb; ++blk) {
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 4u; ++g) {
            uint k0 = (blk << 8) + (g << 6);
            #pragma clang loop unroll(full)
            for (uint i = tid; i < 128u; i += 64u) {
                uint nr = i >> 1;
                uint hf = i & 1u;
                uint gn = n0 + nr;
                uint base_lo = nr * 64u + hf * 16u;
                uint base_hi = base_lo + 32u;
                if (gn < n) {
                    ulong blk_idx = (ulong)gn * (ulong)nb + (ulong)blk;
                    uint4 qw = qs_u4[blk_idx * 8ul + (ulong)(g * 2u + hf)];
                    float2 sc = sc_base[blk_idx];
                    half s_h = half(sc.x);
                    half nm_h = half(-sc.y);
                    half4 l0, h0, l1, h1, l2, h2, l3, h3;
                    glm_dequant_u32_pair(qw.x, s_h, nm_h, l0, h0);
                    glm_dequant_u32_pair(qw.y, s_h, nm_h, l1, h1);
                    glm_dequant_u32_pair(qw.z, s_h, nm_h, l2, h2);
                    glm_dequant_u32_pair(qw.w, s_h, nm_h, l3, h3);
                    *(threadgroup half4*)(B_tile + base_lo + 0u)  = l0;
                    *(threadgroup half4*)(B_tile + base_lo + 4u)  = l1;
                    *(threadgroup half4*)(B_tile + base_lo + 8u)  = l2;
                    *(threadgroup half4*)(B_tile + base_lo + 12u) = l3;
                    *(threadgroup half4*)(B_tile + base_hi + 0u)  = h0;
                    *(threadgroup half4*)(B_tile + base_hi + 4u)  = h1;
                    *(threadgroup half4*)(B_tile + base_hi + 8u)  = h2;
                    *(threadgroup half4*)(B_tile + base_hi + 12u) = h3;
                } else {
                    #pragma clang loop unroll(full)
                    for (uint wi = 0u; wi < 4u; ++wi) {
                        *(threadgroup half4*)(B_tile + base_lo + wi * 4u) = half4(0.0h);
                        *(threadgroup half4*)(B_tile + base_hi + wi * 4u) = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto ta = tensor<device half, extents<int, BK, BM>, tensor_inline>(
                x_h16 + (ulong)m0 * (ulong)k + (ulong)k0, extents<int, BK, BM>(), sa
            );
            mm.run(ta, tb, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < m && gn < n) {
                float v = cT[i] * out_scale;
                if (softcap > 0.0f) v = softcap * tanh(v / softcap);
                y[(ulong)gm * (ulong)n + (ulong)gn] = v;
            }
        }
    }
}

kernel void glm_linear_q4_g256_nax_64_h16(
    device const uchar* w_base [[buffer(0)]],
    device half* x_h16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlimmerMatParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half B_tile[64 * 64]; // 8 KB
    glm_q4_g256_nax_sg2_h16_core<64>(
        w_base + p.w_off, x_h16, y, p.m, p.n, p.k, p.out_scale, p.softcap,
        bid.x * 64u, bid.y * 64u, B_tile, tid
    );
}

kernel void glm_linear_q4_g256_nax_32_h16(
    device const uchar* w_base [[buffer(0)]],
    device half* x_h16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlimmerMatParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half B_tile[64 * 64]; // 8 KB
    glm_q4_g256_nax_sg2_h16_core<32>(
        w_base + p.w_off, x_h16, y, p.m, p.n, p.k, p.out_scale, p.softcap,
        bid.x * 32u, bid.y * 64u, B_tile, tid
    );
}

// ---------------------------------------------------------------------------
// Metal 4.0 NAX Register-Direct 16x16x32 Q4_G256 GEMM for M = 5..24 (0 B TG, 0 barriers!)
// Grid: ((m + 15) / 16, (n + 63) / 64, 1), TG: (128, 1, 1) (4 independent sgs, 16 N-rows each).
// ---------------------------------------------------------------------------
struct GlmNaxFrag {
    static inline short2 coord(ushort lane) {
        const short qid = lane >> 2;
        const short fm = (qid & 4) | ((lane >> 1) & 3);
        const short fn = ((qid & 2) | (lane & 1)) * 4;
        return short2(fn, fm);
    }
    static inline void load_a16x16(thread vec<half, 8>& dst, device const half* src, uint ld, int n_rows, short2 sc) {
        device const half* p0 = src + (ulong)sc.y * ld + (ulong)sc.x;
        int lim = n_rows - int(sc.y);
        half4 v0 = (0 < lim) ? *(device const half4*)p0 : half4(0.0h);
        half4 v1 = (8 < lim) ? *(device const half4*)(p0 + 8ul * ld) : half4(0.0h);
        dst[0]=v0.x; dst[1]=v0.y; dst[2]=v0.z; dst[3]=v0.w;
        dst[4]=v1.x; dst[5]=v1.y; dst[6]=v1.z; dst[7]=v1.w;
    }
    static inline void mma_16x16x32(
        thread vec<float, 8>& c,
        const thread vec<half, 8>& a0, const thread vec<half, 8>& a1,
        const thread vec<half, 8>& b0, const thread vec<half, 8>& b1
    ) {
        constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto cta = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto ctb = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto ctc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(cta)>, remove_addrspace_t<decltype(ctb)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cta[i] = a0[i]; cta[8 + i] = a1[i];
            ctb[i] = b0[i]; ctb[8 + i] = b1[i];
            ctc[i] = c[i];
        }
        op.run(cta, ctb, ctc);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) { c[i] = ctc[i]; }
    }
    template <bool TB>
    static inline void mma_16x32x16(
        thread vec<float, 8>& c0, thread vec<float, 8>& c1,
        const thread vec<half, 8>& a, const thread vec<half, 8>& b0, const thread vec<half, 8>& b1
    ) {
        constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto cta = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto ctb = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto ctc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(cta)>, remove_addrspace_t<decltype(ctb)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cta[i] = a[i]; ctb[i] = b0[i]; ctb[8 + i] = b1[i];
            ctc[i] = c0[i]; ctc[8 + i] = c1[i];
        }
        op.run(cta, ctb, ctc);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) { c0[i] = ctc[i]; c1[i] = ctc[8 + i]; }
    }
    static inline void load_tg16x16(thread vec<half, 8>& dst, threadgroup const half* src, int ld, short2 sc) {
        threadgroup const half* p0 = src + sc.y * ld + sc.x;
        half4 v0 = *(threadgroup const half4*)p0;
        half4 v1 = *(threadgroup const half4*)(p0 + 8 * ld);
        dst[0]=v0.x; dst[1]=v0.y; dst[2]=v0.z; dst[3]=v0.w;
        dst[4]=v1.x; dst[5]=v1.y; dst[6]=v1.z; dst[7]=v1.w;
    }
    static inline void row_max_acc(const thread vec<float, 8>& x, thread float* out) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = max(max(x[i * 4 + 0], x[i * 4 + 1]), max(x[i * 4 + 2], x[i * 4 + 3]));
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            out[i] = max(out[i], m);
        }
    }
    static inline void row_sum_acc(const thread vec<float, 8>& x, thread float* out) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float s = (x[i * 4 + 0] + x[i * 4 + 1]) + (x[i * 4 + 2] + x[i * 4 + 3]);
            s += simd_shuffle_xor(s, ushort(1));
            s += simd_shuffle_xor(s, ushort(8));
            out[i] += s;
        }
    }
};

static inline void glm_q4_g256_nax_reg16_h16_core(
    device const uchar* w_ptr,
    device const half* x_h16,
    device float* y,
    uint m, uint n, uint k,
    float out_scale, float softcap,
    uint m0, uint n0,
    uint lane
) {
    if (m0 >= m || n0 >= n) return;
    const short2 sc = GlmNaxFrag::coord(ushort(lane));
    uint r0 = n0 + uint(sc.y);
    uint r1 = n0 + uint(sc.y) + 8u;
    bool v0 = (r0 < n), v1 = (r1 < n);
    uint nb = k >> 8;
    device const float2* sc_base = (device const float2*)(w_ptr + (ulong)n * (ulong)nb * 128ul);
    ulong qs_rs = (ulong)nb * 128ul;
    uint fn = uint(sc.x);
    int lim_m = int(m) - int(m0);

    vec<float, 8> c(0.0f);
    for (uint blk = 0u; blk < nb; ++blk) {
        float2 s0 = v0 ? sc_base[(ulong)r0 * nb + blk] : float2(0.0f);
        float2 s1 = v1 ? sc_base[(ulong)r1 * nb + blk] : float2(0.0f);
        half sh0 = half(s0.x), mh0 = half(-s0.y);
        half sh1 = half(s1.x), mh1 = half(-s1.y);
        device const uchar* q0 = w_ptr + (ulong)r0 * qs_rs + (ulong)blk * 128ul;
        device const uchar* q1 = w_ptr + (ulong)r1 * qs_rs + (ulong)blk * 128ul;

        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 4u; ++g) {
            uint k_sub = (blk << 8) + (g << 6);
            uint goff = g * 32u + fn;
            uint wa0 = v0 ? *(device const uint*)(q0 + goff) : 0u;
            uint wb0 = v0 ? *(device const uint*)(q0 + goff + 16u) : 0u;
            uint wa1 = v1 ? *(device const uint*)(q1 + goff) : 0u;
            uint wb1 = v1 ? *(device const uint*)(q1 + goff + 16u) : 0u;

            half4 la0, ha0, la1, ha1, lb0, hb0, lb1, hb1;
            glm_dequant_u32_pair(wa0, sh0, mh0, la0, ha0);
            glm_dequant_u32_pair(wa1, sh1, mh1, la1, ha1);
            glm_dequant_u32_pair(wb0, sh0, mh0, lb0, hb0);
            glm_dequant_u32_pair(wb1, sh1, mh1, lb1, hb1);

            vec<half, 8> a0, a1, a2, a3;
            GlmNaxFrag::load_a16x16(a0, x_h16 + (ulong)m0 * k + k_sub, k, lim_m, sc);
            GlmNaxFrag::load_a16x16(a1, x_h16 + (ulong)m0 * k + k_sub + 16u, k, lim_m, sc);
            GlmNaxFrag::mma_16x16x32(
                c, a0, a1,
                vec<half, 8>(la0.x, la0.y, la0.z, la0.w, la1.x, la1.y, la1.z, la1.w),
                vec<half, 8>(lb0.x, lb0.y, lb0.z, lb0.w, lb1.x, lb1.y, lb1.z, lb1.w)
            );
            GlmNaxFrag::load_a16x16(a2, x_h16 + (ulong)m0 * k + k_sub + 32u, k, lim_m, sc);
            GlmNaxFrag::load_a16x16(a3, x_h16 + (ulong)m0 * k + k_sub + 48u, k, lim_m, sc);
            GlmNaxFrag::mma_16x16x32(
                c, a2, a3,
                vec<half, 8>(ha0.x, ha0.y, ha0.z, ha0.w, ha1.x, ha1.y, ha1.z, ha1.w),
                vec<half, 8>(hb0.x, hb0.y, hb0.z, hb0.w, hb1.x, hb1.y, hb1.z, hb1.w)
            );
        }
    }

    int lim_n = int(n) - int(n0);
    auto post = [&](float v) -> float {
        v *= out_scale;
        if (softcap > 0.0f) v = softcap * tanh(v / softcap);
        return v;
    };
    device float* dst = y + (ulong)m0 * n + n0;
    if (int(sc.y) < lim_m) {
        if (int(sc.x) + 3 < lim_n) {
            *(device float4*)(dst + (ulong)sc.y * n + (ulong)sc.x) = float4(post(c[0]), post(c[1]), post(c[2]), post(c[3]));
        } else {
            for (short j = 0; j < 4; ++j) if (int(sc.x) + j < lim_n) dst[(ulong)sc.y * n + (ulong)(sc.x + j)] = post(c[j]);
        }
    }
    if (int(sc.y) + 8 < lim_m) {
        if (int(sc.x) + 3 < lim_n) {
            *(device float4*)(dst + (ulong)(sc.y + 8) * n + (ulong)sc.x) = float4(post(c[4]), post(c[5]), post(c[6]), post(c[7]));
        } else {
            for (short j = 0; j < 4; ++j) if (int(sc.x) + j < lim_n) dst[(ulong)(sc.y + 8) * n + (ulong)(sc.x + j)] = post(c[4 + j]);
        }
    }
}

kernel void glm_linear_q4_g256_nax_reg16_h16(
    device const uchar* w_base [[buffer(0)]],
    device const half* x_h16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlimmerMatParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    glm_q4_g256_nax_reg16_h16_core(
        w_base + p.w_off, x_h16, y, p.m, p.n, p.k, p.out_scale, p.softcap,
        bid.x * 16u, (bid.y * 4u + sg) * 16u, lane
    );
}

// ---------------------------------------------------------------------------
// Fused Q+K+V+Gate & FFN Gate+Up Q4_G256 NAX kernels (eliminates small-N K/V starvation)
// ---------------------------------------------------------------------------
struct GlimmerQkvgParams {
    ulong w_off_q;
    ulong w_off_k;
    ulong w_off_v;
    ulong w_off_g;
    uint m;
    uint k;
    uint n_q;
    uint n_k;
    uint n_v;
    uint n_g;
    uint tiles_q;
    uint tiles_k;
    uint tiles_v;
    uint tiles_g;
};

template <int BM>
static inline void glm_qkvg_nax_sg2_impl(
    device const uchar* w_base,
    device half* x_h16,
    device float* y_q,
    device float* y_k,
    device float* y_v,
    device float* y_g,
    constant GlimmerQkvgParams& p,
    threadgroup half* B_tile,
    uint2 bid,
    uint tid
) {
    uint ty = bid.y;
    ulong w_off;
    device float* y_out;
    uint n_cur, n0;
    if (ty < p.tiles_q) {
        w_off = p.w_off_q; y_out = y_q; n_cur = p.n_q; n0 = ty * 64u;
    } else if (ty < p.tiles_q + p.tiles_k) {
        w_off = p.w_off_k; y_out = y_k; n_cur = p.n_k; n0 = (ty - p.tiles_q) * 64u;
    } else if (ty < p.tiles_q + p.tiles_k + p.tiles_v) {
        w_off = p.w_off_v; y_out = y_v; n_cur = p.n_v; n0 = (ty - p.tiles_q - p.tiles_k) * 64u;
    } else {
        w_off = p.w_off_g; y_out = y_g; n_cur = p.n_g; n0 = (ty - p.tiles_q - p.tiles_k - p.tiles_v) * 64u;
    }
    glm_q4_g256_nax_sg2_h16_core<BM>(
        w_base + w_off, x_h16, y_out, p.m, n_cur, p.k, 1.0f, 0.0f,
        bid.x * uint(BM), n0, B_tile, tid
    );
}

kernel void glm_linear_q4_g256_nax_qkvg_64_h16(
    device const uchar* w_base [[buffer(0)]],
    device half* x_h16 [[buffer(1)]],
    device float* y_q [[buffer(2)]],
    device float* y_k [[buffer(3)]],
    device float* y_v [[buffer(4)]],
    device float* y_g [[buffer(5)]],
    constant GlimmerQkvgParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half B_tile[64 * 64];
    glm_qkvg_nax_sg2_impl<64>(w_base, x_h16, y_q, y_k, y_v, y_g, p, B_tile, bid, tid);
}

kernel void glm_linear_q4_g256_nax_qkvg_32_h16(
    device const uchar* w_base [[buffer(0)]],
    device half* x_h16 [[buffer(1)]],
    device float* y_q [[buffer(2)]],
    device float* y_k [[buffer(3)]],
    device float* y_v [[buffer(4)]],
    device float* y_g [[buffer(5)]],
    constant GlimmerQkvgParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half B_tile[64 * 64];
    glm_qkvg_nax_sg2_impl<32>(w_base, x_h16, y_q, y_k, y_v, y_g, p, B_tile, bid, tid);
}

kernel void glm_linear_q4_g256_nax_qkvg_reg16_h16(
    device const uchar* w_base [[buffer(0)]],
    device const half* x_h16 [[buffer(1)]],
    device float* y_q [[buffer(2)]],
    device float* y_k [[buffer(3)]],
    device float* y_v [[buffer(4)]],
    device float* y_g [[buffer(5)]],
    constant GlimmerQkvgParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ty = bid.y;
    ulong w_off;
    device float* y_out;
    uint n_cur, n0;
    if (ty < p.tiles_q) {
        w_off = p.w_off_q; y_out = y_q; n_cur = p.n_q; n0 = ty * 64u + sg * 16u;
    } else if (ty < p.tiles_q + p.tiles_k) {
        w_off = p.w_off_k; y_out = y_k; n_cur = p.n_k; n0 = (ty - p.tiles_q) * 64u + sg * 16u;
    } else if (ty < p.tiles_q + p.tiles_k + p.tiles_v) {
        w_off = p.w_off_v; y_out = y_v; n_cur = p.n_v; n0 = (ty - p.tiles_q - p.tiles_k) * 64u + sg * 16u;
    } else {
        w_off = p.w_off_g; y_out = y_g; n_cur = p.n_g; n0 = (ty - p.tiles_q - p.tiles_k - p.tiles_v) * 64u + sg * 16u;
    }
    glm_q4_g256_nax_reg16_h16_core(
        w_base + w_off, x_h16, y_out, p.m, n_cur, p.k, 1.0f, 0.0f,
        bid.x * 16u, n0, lane
    );
}

struct GlimmerGuParams {
    ulong w_off_g;
    ulong w_off_u;
    uint m;
    uint n;
    uint k;
    uint _pad;
};

kernel void glm_linear_q4_g256_nax_gu_64_h16(
    device const uchar* w_base [[buffer(0)]],
    device half* x_h16 [[buffer(1)]],
    device float* y_g [[buffer(2)]],
    device float* y_u [[buffer(3)]],
    constant GlimmerGuParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half B_tile[64 * 64];
    uint tile_n = bid.y >> 1;
    bool is_up = ((bid.y & 1u) != 0u);
    glm_q4_g256_nax_sg2_h16_core<64>(
        w_base + (is_up ? p.w_off_u : p.w_off_g), x_h16, is_up ? y_u : y_g,
        p.m, p.n, p.k, 1.0f, 0.0f, bid.x * 64u, tile_n * 64u, B_tile, tid
    );
}

kernel void glm_linear_q4_g256_nax_gu_32_h16(
    device const uchar* w_base [[buffer(0)]],
    device half* x_h16 [[buffer(1)]],
    device float* y_g [[buffer(2)]],
    device float* y_u [[buffer(3)]],
    constant GlimmerGuParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half B_tile[64 * 64];
    uint tile_n = bid.y >> 1;
    bool is_up = ((bid.y & 1u) != 0u);
    glm_q4_g256_nax_sg2_h16_core<32>(
        w_base + (is_up ? p.w_off_u : p.w_off_g), x_h16, is_up ? y_u : y_g,
        p.m, p.n, p.k, 1.0f, 0.0f, bid.x * 32u, tile_n * 64u, B_tile, tid
    );
}

kernel void glm_linear_q4_g256_nax_gu_reg16_h16(
    device const uchar* w_base [[buffer(0)]],
    device const half* x_h16 [[buffer(1)]],
    device float* y_g [[buffer(2)]],
    device float* y_u [[buffer(3)]],
    constant GlimmerGuParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_n = bid.y >> 1;
    bool is_up = ((bid.y & 1u) != 0u);
    glm_q4_g256_nax_reg16_h16_core(
        w_base + (is_up ? p.w_off_u : p.w_off_g), x_h16, is_up ? y_u : y_g,
        p.m, p.n, p.k, 1.0f, 0.0f, bid.x * 16u, tile_n * 64u + sg * 16u, lane
    );
}

// ---------------------------------------------------------------------------
// Metal 4.0 NAX GQA-16 Prefill FlashAttention + Fused Sigmoid Gate
// Requires group == 16 && head_dim == 128.
// Grid: (n_kv_heads, (seq_q + 3) / 4, 1), TG: (128, 1, 1) (4 query positions x 16 Q heads/TG).
// ---------------------------------------------------------------------------
kernel void glm_gqa_attn_gated_prefill_nax(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const half* kv_k_f16 [[buffer(2)]],
    device const half* kv_v_f16 [[buffer(3)]],
    device const uchar* kv_k_q4 [[buffer(4)]],
    device const half* kv_k_sc [[buffer(5)]],
    device const half* kv_k_off [[buffer(6)]],
    device const uchar* kv_v_q4 [[buffer(7)]],
    device const half* kv_v_sc [[buffer(8)]],
    device const half* kv_v_off [[buffer(9)]],
    device float* attn_out [[buffer(10)]],
    constant GlimmerAttnParams& p [[buffer(11)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_INF = -3.4028235e38f;
    constexpr uint BK = 32u;

    uint kvh = bid.x;
    uint t0 = bid.y * 4u;
    if (kvh >= p.n_kv_heads || t0 >= p.seq_q) return;
    uint t = t0 + sg;
    bool valid_t = (t < p.seq_q);

    uint t_last = min(t0 + 3u, p.seq_q - 1u);
    uint pos_min = p.start_pos + t0;
    uint pos_max = p.start_pos + t_last;
    uint pos = p.start_pos + t;
    uint first_min = (p.is_swa != 0u && pos_min + 1u > p.sliding_window) ? (pos_min + 1u - p.sliding_window) : 0u;
    uint first_t   = (p.is_swa != 0u && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;

    uint q_dim = p.n_heads * 128u;
    uint kv_dim = p.n_kv_heads * 128u;
    uint total_grp = p.n_kv_heads * 4u;
    bool use_f16 = (p.is_swa != 0u || p.kv_dtype == 0u);
    uint ring = (p.kv_ring_len > 0u) ? p.kv_ring_len : p.sliding_window;

    threadgroup half sk[BK * 128u]; // 8 KB
    threadgroup half sv[BK * 128u]; // 8 KB

    const short2 sc = GlmNaxFrag::coord(ushort(lane));
    float scale2 = p.kq_scale * LOG2E;

    // Load Q[t, kvh*16 .. kvh*16+15, 0..127] into 8 register fragments (apply scale2 in FP32 after QK^T).
    vec<half, 8> q_reg[8];
    vec<float, 8> o_acc[8];
    #pragma clang loop unroll(full)
    for (int id = 0; id < 8; ++id) {
        o_acc[id] = vec<float, 8>(0.0f);
        if (valid_t) {
            device const float* qp = q + (ulong)t * q_dim + (ulong)(kvh * 16u + uint(sc.y)) * 128ul + uint(id * 16 + sc.x);
            float4 v0 = *(device const float4*)qp;
            float4 v1 = *(device const float4*)(qp + 8ul * 128ul);
            q_reg[id] = vec<half, 8>(half(v0.x), half(v0.y), half(v0.z), half(v0.w), half(v1.x), half(v1.y), half(v1.z), half(v1.w));
        } else {
            q_reg[id] = vec<half, 8>(0.0h);
        }
    }

    float max_score[2] = { NEG_INF, NEG_INF };
    float sum_score[2] = { 0.0f, 0.0f };

    for (uint kb = first_min; kb <= pos_max; kb += BK) {
        uint kt_cnt = min(BK, pos_max + 1u - kb);
        for (uint kt = sg; kt < kt_cnt; kt += 4u) {
            uint kp = kb + kt;
            uint slot = (p.is_swa != 0u) ? (kp % ring) : kp;
            if (use_f16) {
                ulong base = (ulong)slot * kv_dim + (ulong)kvh * 128ul;
                *(threadgroup half4*)(sk + kt * 128u + lane * 4u) = *(device const half4*)(kv_k_f16 + base + lane * 4u);
                *(threadgroup half4*)(sv + kt * 128u + lane * 4u) = *(device const half4*)(kv_v_f16 + base + lane * 4u);
            } else {
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    ulong gidx = (ulong)slot * total_grp + (ulong)(kvh * 4u + g);
                    float k_sc = (float)kv_k_sc[gidx], k_of = (float)kv_k_off[gidx];
                    float v_sc = (float)kv_v_sc[gidx], v_of = (float)kv_v_off[gidx];
                    uint bi = lane & 15u;
                    uchar kb_u = kv_k_q4[gidx * 16ul + bi], vb_u = kv_v_q4[gidx * 16ul + bi];
                    float kq = (float)((lane < 16u) ? (kb_u & 0xFu) : (kb_u >> 4));
                    float vq = (float)((lane < 16u) ? (vb_u & 0xFu) : (vb_u >> 4));
                    sk[kt * 128u + g * 32u + lane] = half((kq + k_of) * k_sc);
                    sv[kt * 128u + g * 32u + lane] = half((vq + v_of) * v_sc);
                }
            }
        }
        if (kt_cnt < BK) {
            for (uint kt = kt_cnt + sg; kt < BK; kt += 4u) {
                *(threadgroup half4*)(sk + kt * 128u + lane * 4u) = half4(0.0h);
                *(threadgroup half4*)(sv + kt * 128u + lane * 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_t && kb <= pos && kb + BK > first_t) {
            vec<float, 8> s0(0.0f), s1(0.0f);
            #pragma clang loop unroll(full)
            for (int id = 0; id < 8; ++id) {
                vec<half, 8> k0, k1;
                GlmNaxFrag::load_tg16x16(k0, sk + id * 16, 128, sc);
                GlmNaxFrag::load_tg16x16(k1, sk + 16 * 128 + id * 16, 128, sc);
                GlmNaxFrag::mma_16x32x16<true>(s0, s1, q_reg[id], k0, k1);
            }
            s0 *= scale2;
            s1 *= scale2;

            if (kb < first_t || kb + BK - 1u > pos) {
                #pragma clang loop unroll(full)
                for (short jj = 0; jj < 4; ++jj) {
                    uint kp0 = kb + uint(sc.x + jj);
                    uint kp1 = kp0 + 16u;
                    if (kp0 < first_t || kp0 > pos) { s0[jj] = NEG_INF; s0[4 + jj] = NEG_INF; }
                    if (kp1 < first_t || kp1 > pos) { s1[jj] = NEG_INF; s1[4 + jj] = NEG_INF; }
                }
            }

            float new_max[2] = { max_score[0], max_score[1] };
            GlmNaxFrag::row_max_acc(s0, new_max);
            GlmNaxFrag::row_max_acc(s1, new_max);

            float factor[2];
            #pragma clang loop unroll(full)
            for (short ii = 0; ii < 2; ++ii) {
                float nm = new_max[ii];
                float nm_safe = (nm > -3.0e38f) ? nm : 0.0f;
                factor[ii] = (nm > -3.0e38f && max_score[ii] > -3.0e38f) ? fast::exp2(max_score[ii] - nm) : 0.0f;
                max_score[ii] = nm;
                sum_score[ii] *= factor[ii];
                #pragma clang loop unroll(full)
                for (short jj = 0; jj < 4; ++jj) {
                    short loc = ii * 4 + jj;
                    s0[loc] = fast::exp2(s0[loc] - nm_safe);
                    s1[loc] = fast::exp2(s1[loc] - nm_safe);
                }
            }
            GlmNaxFrag::row_sum_acc(s0, sum_score);
            GlmNaxFrag::row_sum_acc(s1, sum_score);

            #pragma clang loop unroll(full)
            for (int id = 0; id < 8; ++id) {
                #pragma clang loop unroll(full)
                for (short ii = 0; ii < 2; ++ii) {
                    float fc = factor[ii];
                    #pragma clang loop unroll(full)
                    for (short jj = 0; jj < 4; ++jj) o_acc[id][ii * 4 + jj] *= fc;
                }
            }

            vec<half, 8> p0, p1;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) { p0[i] = half(s0[i]); p1[i] = half(s1[i]); }

            #pragma clang loop unroll(full)
            for (int id = 0; id < 8; id += 2) {
                vec<half, 8> v0, v1;
                GlmNaxFrag::load_tg16x16(v0, sv + id * 16, 128, sc);
                GlmNaxFrag::load_tg16x16(v1, sv + (id + 1) * 16, 128, sc);
                GlmNaxFrag::mma_16x32x16<false>(o_acc[id], o_acc[id + 1], p0, v0, v1);

                GlmNaxFrag::load_tg16x16(v0, sv + 16 * 128 + id * 16, 128, sc);
                GlmNaxFrag::load_tg16x16(v1, sv + 16 * 128 + (id + 1) * 16, 128, sc);
                GlmNaxFrag::mma_16x32x16<false>(o_acc[id], o_acc[id + 1], p1, v0, v1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_t) {
        float inv0 = (sum_score[0] > 0.0f) ? (1.0f / sum_score[0]) : 0.0f;
        float inv1 = (sum_score[1] > 0.0f) ? (1.0f / sum_score[1]) : 0.0f;
        ulong base0 = (ulong)t * q_dim + (ulong)(kvh * 16u + uint(sc.y)) * 128ul;
        ulong base1 = base0 + 8ul * 128ul;
        #pragma clang loop unroll(full)
        for (int id = 0; id < 8; ++id) {
            uint col = uint(id * 16 + sc.x);
            float4 g0 = *(device const float4*)(gate + base0 + col);
            float4 g1 = *(device const float4*)(gate + base1 + col);
            float4 s0 = 1.0f / (1.0f + exp(-g0));
            float4 s1 = 1.0f / (1.0f + exp(-g1));
            float4 o0 = float4(o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3]) * inv0 * s0;
            float4 o1 = float4(o_acc[id][4], o_acc[id][5], o_acc[id][6], o_acc[id][7]) * inv1 * s1;
            *(device float4*)(attn_out + base0 + col) = o0;
            *(device float4*)(attn_out + base1 + col) = o1;
        }
    }
}
#endif // !MARROW_NO_NAX
