/*
 * Unified Metal device-dispatch executor (`marrow_metal_dev_exec` / `marrow_metal_dev_sync`).
 * Included at the bottom of `metal_shim.m`.
 * Handles F32 (0), F16 (1), and BF16 (2, stored as uint16 bit-patterns for universal MSL compat).
 */

static int g_mdev_ready = 0;
static id<MTLLibrary> g_mdev_lib = nil;
static id<MTLBuffer> g_mdev_scratch = nil;
static size_t g_mdev_scratch_off = 0;

static id<MTLComputePipelineState> g_mpso_fill = nil;
static id<MTLComputePipelineState> g_mpso_cast = nil;
static id<MTLComputePipelineState> g_mpso_copy_contig = nil;
static id<MTLComputePipelineState> g_mpso_unary_fwd = nil;
static id<MTLComputePipelineState> g_mpso_unary_bwd = nil;
static id<MTLComputePipelineState> g_mpso_bin_contig = nil;
static id<MTLComputePipelineState> g_mpso_bin_bcast = nil;
static id<MTLComputePipelineState> g_mpso_where_contig = nil;
static id<MTLComputePipelineState> g_mpso_where_bcast = nil;
static id<MTLComputePipelineState> g_mpso_add_row_bias = nil;
static id<MTLComputePipelineState> g_mpso_sum_rows = nil;
static id<MTLComputePipelineState> g_mpso_rmsnorm_fwd = nil;
static id<MTLComputePipelineState> g_mpso_rmsnorm_bwd = nil;
static id<MTLComputePipelineState> g_mpso_layernorm_fwd = nil;
static id<MTLComputePipelineState> g_mpso_layernorm_bwd = nil;
static id<MTLComputePipelineState> g_mpso_bn2d_fwd = nil;
static id<MTLComputePipelineState> g_mpso_bn2d_bwd = nil;
static id<MTLComputePipelineState> g_mpso_gn_fwd = nil;
static id<MTLComputePipelineState> g_mpso_gn_bwd = nil;
static id<MTLComputePipelineState> g_mpso_softmax_axis = nil;
static id<MTLComputePipelineState> g_mpso_softmax_bwd = nil;
static id<MTLComputePipelineState> g_mpso_ce_ext = nil;
static id<MTLComputePipelineState> g_mpso_emb_fwd = nil;
static id<MTLComputePipelineState> g_mpso_emb_bwd = nil;
static id<MTLComputePipelineState> g_mpso_rope = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd = nil;
static id<MTLComputePipelineState> g_mpso_conv2d_fwd = nil;
static id<MTLComputePipelineState> g_mpso_conv2d_bwd = nil;
static id<MTLComputePipelineState> g_mpso_conv_tr2d_fwd = nil;
static id<MTLComputePipelineState> g_mpso_conv_tr2d_bwd = nil;
static id<MTLComputePipelineState> g_mpso_add_chan_bias = nil;
static id<MTLComputePipelineState> g_mpso_sum_nhw = nil;
static id<MTLComputePipelineState> g_mpso_pool2d_fwd = nil;
static id<MTLComputePipelineState> g_mpso_pool2d_bwd = nil;
static id<MTLComputePipelineState> g_mpso_upsample_fwd = nil;
static id<MTLComputePipelineState> g_mpso_upsample_bwd = nil;
static id<MTLComputePipelineState> g_mpso_reduce_axis = nil;
static id<MTLComputePipelineState> g_mpso_cat_slice = nil;
static id<MTLComputePipelineState> g_mpso_slice_copy = nil;
static id<MTLComputePipelineState> g_mpso_gather = nil;
static id<MTLComputePipelineState> g_mpso_index_select = nil;
static id<MTLComputePipelineState> g_mpso_scatter_add = nil;
static id<MTLComputePipelineState> g_mpso_topk = nil;
static id<MTLComputePipelineState> g_mpso_adamw = nil;
static id<MTLComputePipelineState> g_mpso_sgd = nil;
static id<MTLComputePipelineState> g_mpso_linear_comb = nil;
static id<MTLComputePipelineState> g_mpso_norm_sq = nil;
static id<MTLComputePipelineState> g_mpso_scale_inv_sqrt = nil;
static id<MTLComputePipelineState> g_mpso_muon_update = nil;
static id<MTLComputePipelineState> g_mpso_dequant_4bit = nil;
static id<MTLComputePipelineState> g_mpso_gemm_typed = nil;
static id<MTLComputePipelineState> g_mpso_moe_router = nil;
static id<MTLComputePipelineState> g_mpso_fp8_gemv = nil;
static id<MTLComputePipelineState> g_mpso_ssm_step = nil;

static NSString *const kMarrowDevOpsMsl = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"static inline float d_bf16_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }\n"
"static inline ushort d_f32_to_bf16(float x) {\n"
"    uint bits = as_type<uint>(x);\n"
"    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) return ushort((bits >> 16) | 0x0040u);\n"
"    uint r = 0x7FFFu + ((bits >> 16) & 1u);\n"
"    return ushort((bits + r) >> 16);\n"
"}\n"
"static inline float d_load_f(device const void* p, ulong i, int dt) {\n"
"    if (dt == 0) return ((device const float*)p)[i];\n"
"    if (dt == 1) return float(((device const half*)p)[i]);\n"
"    return d_bf16_to_f32(((device const ushort*)p)[i]);\n"
"}\n"
"static inline void d_store_f(device void* p, ulong i, float v, int dt) {\n"
"    if (dt == 0) ((device float*)p)[i] = v;\n"
"    else if (dt == 1) ((device half*)p)[i] = half(v);\n"
"    else ((device ushort*)p)[i] = d_f32_to_bf16(v);\n"
"}\n"
"static inline float d_load_any(device const void* p, ulong i, int dt) {\n"
"    if (dt == 0) return ((device const float*)p)[i];\n"
"    if (dt == 1) return float(((device const half*)p)[i]);\n"
"    if (dt == 2) return d_bf16_to_f32(((device const ushort*)p)[i]);\n"
"    if (dt == 3) return float(((device const long*)p)[i]);\n"
"    if (dt == 4) return float(((device const int*)p)[i]);\n"
"    if (dt == 5) return float(((device const uint*)p)[i]);\n"
"    if (dt == 6) return float(((device const uchar*)p)[i]);\n"
"    if (dt == 7) return ((device const uchar*)p)[i] != 0 ? 1.0f : 0.0f;\n"
"    return 0.0f;\n"
"}\n"
"static inline void d_store_any(device void* p, ulong i, float v, int dt) {\n"
"    if (dt == 0) ((device float*)p)[i] = v;\n"
"    else if (dt == 1) ((device half*)p)[i] = half(v);\n"
"    else if (dt == 2) ((device ushort*)p)[i] = d_f32_to_bf16(v);\n"
"    else if (dt == 3) ((device long*)p)[i] = long(v);\n"
"    else if (dt == 4) ((device int*)p)[i] = int(v);\n"
"    else if (dt == 5) ((device uint*)p)[i] = uint(v);\n"
"    else if (dt == 6) ((device uchar*)p)[i] = uchar(v);\n"
"    else if (dt == 7) ((device uchar*)p)[i] = (v != 0.0f) ? 1 : 0;\n"
"}\n"
"static inline float d_sig(float x) { return 1.0f / (1.0f + exp(-x)); }\n"
"static inline float d_erf(float x) {\n"
"    float s = x < 0.0f ? -1.0f : 1.0f; float a = fabs(x);\n"
"    float t = 1.0f / (1.0f + 0.3275911f * a);\n"
"    float y = 1.0f - (((((1.061405429f*t - 1.453152027f)*t) + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f)*t*exp(-a*a);\n"
"    return s * y;\n"
"}\n"
"static inline void atomic_add_f(device atomic_float* ptr, float val) {\n"
"    atomic_fetch_add_explicit(ptr, val, memory_order_relaxed);\n"
"}\n"
"static inline float d_unary_fwd(int op, float x, float p0, float p1) {\n"
"    switch (op) {\n"
"        case 0: return -x; case 1: return fabs(x); case 2: return exp(x); case 3: return log(x);\n"
"        case 4: return sqrt(x); case 5: return rsqrt(x); case 6: return sin(x); case 7: return cos(x);\n"
"        case 8: return tanh(x); case 9: return d_sig(x); case 10: return x > 0.0f ? x : 0.0f;\n"
"        case 11: return clamp(x, 0.0f, 6.0f); case 12: return x * d_sig(x);\n"
"        case 13: return 0.5f * x * (1.0f + d_erf(x * 0.7071067811865475f));\n"
"        case 14: { float k=0.7978845608028654f; return 0.5f*x*(1.0f+tanh(k*(x+0.044715f*x*x*x))); }\n"
"        case 15: return x > 0.0f ? x : p0*x; case 16: return x > 0.0f ? x : p0*(exp(x)-1.0f);\n"
"        case 17: return x * clamp(x+3.0f, 0.0f, 6.0f) * (1.0f/6.0f);\n"
"        case 18: return clamp((x+3.0f)*(1.0f/6.0f), 0.0f, 1.0f);\n"
"        case 19: return x * tanh(log(1.0f + exp(x)));\n"
"        case 20: { float bx=x*p0; return bx>p1 ? x : (max(bx,0.0f)+log(1.0f+exp(-fabs(bx))))/p0; }\n"
"        case 21: return pow(x, p0); case 22: return x+p0; case 23: return x*p0;\n"
"        case 24: case 31: return clamp(x, p0, p1); case 25: return 1.0f/x;\n"
"        case 26: return exp(x)-1.0f; case 27: return log(1.0f+x); case 28: return d_erf(x);\n"
"        case 29: return x>0.0f ? 1.0f : (x<0.0f ? -1.0f : 0.0f);\n"
"        case 30: return x>0.0f ? 1.0f : 0.0f;\n"
"        default: return x;\n"
"    }\n"
"}\n"
"static inline float d_unary_bwd(int op, float g, float x, float y, float p0, float p1) {\n"
"    switch (op) {\n"
"        case 0: return -g; case 1: return x>0.0f ? g : (x<0.0f ? -g : 0.0f);\n"
"        case 2: return g*y; case 3: return g/x; case 4: return 0.5f*g/y;\n"
"        case 5: return -0.5f*g*y*y*y; case 6: return g*cos(x); case 7: return -g*sin(x);\n"
"        case 8: return g*(1.0f-y*y); case 9: return g*y*(1.0f-y);\n"
"        case 10: return x>0.0f ? g : 0.0f; case 11: return (x>0.0f && x<6.0f) ? g : 0.0f;\n"
"        case 12: { float s=d_sig(x); return g*s*(1.0f+x*(1.0f-s)); }\n"
"        case 13: { float cdf=0.5f*(1.0f+d_erf(x*0.7071067811865475f)); float pdf=0.3989422804014327f*exp(-0.5f*x*x); return g*(cdf+x*pdf); }\n"
"        case 14: { float k=0.7978845608028654f; float t=tanh(k*(x+0.044715f*x*x*x)); float du=k*(1.0f+0.134145f*x*x); return g*(0.5f*(1.0f+t)+0.5f*x*(1.0f-t*t)*du); }\n"
"        case 15: return x>0.0f ? g : g*p0; case 16: return x>0.0f ? g : g*p0*exp(x);\n"
"        case 17: return x<=-3.0f ? 0.0f : (x>=3.0f ? g : g*(2.0f*x+3.0f)*(1.0f/6.0f));\n"
"        case 18: return (x>-3.0f && x<3.0f) ? g*(1.0f/6.0f) : 0.0f;\n"
"        case 19: { float t=tanh(log(1.0f+exp(x))); return g*(t+x*(1.0f-t*t)*d_sig(x)); }\n"
"        case 20: { float bx=x*p0; return g*(bx>p1 ? 1.0f : d_sig(bx)); }\n"
"        case 21: return p0 == 0.0f ? 0.0f : g*p0*pow(x, p0-1.0f); case 22: return g; case 23: return g*p0;\n"
"        case 24: return (x>=p0 && x<=p1) ? g : 0.0f; case 25: return -g/(x*x);\n"
"        case 31: return (x>p0 && x<p1) ? g : 0.0f;\n"
"        case 26: return g*exp(x); case 27: return g/(1.0f+x);\n"
"        case 28: return g*1.1283791670955126f*exp(-x*x);\n"
"        default: return 0.0f;\n"
"    }\n"
"}\n"
"static inline float d_bin_f(int op, float a, float b) {\n"
"    switch (op) {\n"
"        case 0: return a+b; case 1: return a-b; case 2: return a*b; case 3: return a/b;\n"
"        case 4: return max(a,b); case 5: return min(a,b); case 6: return pow(a,b);\n"
"        case 7: return a==b ? 1.0f : 0.0f; case 8: return a<b ? 1.0f : 0.0f;\n"
"        case 9: return a>b ? 1.0f : 0.0f; default: return a+b;\n"
"    }\n"
"}\n"
"struct StridedP { ulong numel; long rank; long off_a, off_b, off_c; long shape[8]; long st_a[8]; long st_b[8]; long st_c[8]; };\n"
"struct ScalarP { ulong n; int op; int dt; int dt2; float p0; float p1; };\n"
"kernel void md_fill(device void* dst [[buffer(0)]], constant ScalarP& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < p.n) d_store_any(dst, ulong(i), p.p0, p.dt);\n"
"}\n"
"kernel void md_cast(device const void* src [[buffer(0)]], device void* dst [[buffer(1)]], constant ScalarP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.n) return;\n"
"    if (p.dt >= 3 && p.dt <= 7 && p.dt2 >= 3 && p.dt2 <= 7) {\n"
"        long v = p.dt == 3 ? ((device const long*)src)[i] : p.dt == 4 ? long(((device const int*)src)[i]) : p.dt == 5 ? long(((device const uint*)src)[i]) : long(((device const uchar*)src)[i]);\n"
"        if (p.dt2 == 3) ((device long*)dst)[i] = v;\n"
"        else if (p.dt2 == 4) ((device int*)dst)[i] = int(v);\n"
"        else if (p.dt2 == 5) ((device uint*)dst)[i] = uint(v);\n"
"        else ((device uchar*)dst)[i] = p.dt2 == 7 ? uchar(v != 0) : uchar(v);\n"
"        return;\n"
"    }\n"
"    d_store_any(dst, ulong(i), d_load_any(src, ulong(i), p.dt), p.dt2);\n"
"}\n"
"static inline void d_copy_element(device const void* src, ulong si, device void* dst, ulong di, int dt) {\n"
"    if (dt == 0 || dt == 4 || dt == 5) ((device uint*)dst)[di] = ((device const uint*)src)[si];\n"
"    else if (dt == 1 || dt == 2) ((device ushort*)dst)[di] = ((device const ushort*)src)[si];\n"
"    else if (dt == 3 || dt == 8) ((device ulong*)dst)[di] = ((device const ulong*)src)[si];\n"
"    else ((device uchar*)dst)[di] = ((device const uchar*)src)[si];\n"
"}\n"
"kernel void md_copy_contig(device const void* src [[buffer(0)]], device void* dst [[buffer(1)]], constant StridedP& p [[buffer(2)]], constant int& dt [[buffer(3)]], uint lin [[thread_position_in_grid]]) {\n"
"    if (ulong(lin) >= p.numel) return;\n"
"    long rem = long(lin); long off = p.off_a;\n"
"    for (long d = p.rank - 1; d >= 0; --d) { long s = p.shape[d]; long idx = rem % s; rem /= s; off += idx * p.st_a[d]; }\n"
"    d_copy_element(src, ulong(off), dst, ulong(lin), dt);\n"
"}\n"
"kernel void md_unary_fwd(device const void* src [[buffer(0)]], device void* dst [[buffer(1)]], constant ScalarP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < p.n) d_store_f(dst, ulong(i), d_unary_fwd(p.op, d_load_f(src, ulong(i), p.dt), p.p0, p.p1), p.dt);\n"
"}\n"
"kernel void md_unary_bwd(device const void* g [[buffer(0)]], device const void* x [[buffer(1)]], device const void* y [[buffer(2)]], device void* dx [[buffer(3)]], constant ScalarP& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.n) return;\n"
"    float gv = d_load_f(g, ulong(i), p.dt);\n"
"    float xv = (p.dt2 & 1) ? d_load_f(x, ulong(i), p.dt) : 0.0f;\n"
"    float yv = (p.dt2 & 2) ? d_load_f(y, ulong(i), p.dt) : 0.0f;\n"
"    d_store_f(dx, ulong(i), d_unary_bwd(p.op, gv, xv, yv, p.p0, p.p1), p.dt);\n"
"}\n"
"kernel void md_bin_contig(device const void* a [[buffer(0)]], device const void* b [[buffer(1)]], device void* out [[buffer(2)]], constant ScalarP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < p.n) d_store_f(out, ulong(i), d_bin_f(p.op, d_load_f(a, ulong(i), p.dt), d_load_f(b, ulong(i), p.dt)), p.dt);\n"
"}\n"
"kernel void md_bin_bcast(device const void* a [[buffer(0)]], device const void* b [[buffer(1)]], device void* out [[buffer(2)]], constant StridedP& p [[buffer(3)]], constant int2& opdt [[buffer(4)]], uint lin [[thread_position_in_grid]]) {\n"
"    if (ulong(lin) >= p.numel) return;\n"
"    long rem = long(lin); long ia = p.off_a, ib = p.off_b;\n"
"    for (long d = p.rank - 1; d >= 0; --d) { long s = p.shape[d]; long idx = rem % s; rem /= s; ia += idx * p.st_a[d]; ib += idx * p.st_b[d]; }\n"
"    d_store_f(out, ulong(lin), d_bin_f(opdt.x, d_load_f(a, ulong(ia), opdt.y), d_load_f(b, ulong(ib), opdt.y)), opdt.y);\n"
"}\n"
"kernel void md_where_contig(device const void* c [[buffer(0)]], device const void* a [[buffer(1)]], device const void* b [[buffer(2)]], device void* out [[buffer(3)]], constant ScalarP& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < p.n) d_store_f(out, ulong(i), (d_load_any(c, ulong(i), p.dt2) != 0.0f) ? d_load_f(a, ulong(i), p.dt) : d_load_f(b, ulong(i), p.dt), p.dt);\n"
"}\n"
"kernel void md_where_bcast(device const void* c [[buffer(0)]], device const void* a [[buffer(1)]], device const void* b [[buffer(2)]], device void* out [[buffer(3)]], constant StridedP& p [[buffer(4)]], constant int2& dts [[buffer(5)]], uint lin [[thread_position_in_grid]]) {\n"
"    if (ulong(lin) >= p.numel) return;\n"
"    long rem = long(lin); long ic = p.off_c, ia = p.off_a, ib = p.off_b;\n"
"    for (long d = p.rank - 1; d >= 0; --d) { long s = p.shape[d]; long idx = rem % s; rem /= s; ic += idx * p.st_c[d]; ia += idx * p.st_a[d]; ib += idx * p.st_b[d]; }\n"
"    d_store_f(out, ulong(lin), (d_load_any(c, ulong(ic), dts.x) != 0.0f) ? d_load_f(a, ulong(ia), dts.y) : d_load_f(b, ulong(ib), dts.y), dts.y);\n"
"}\n"
"struct GemmP { ulong batch, m, n, k; long sa, sb, sc; int ta, tb, dt; float alpha, beta; };\n"
"kernel void md_gemm_typed(device const void* a [[buffer(0)]], device const void* b [[buffer(1)]], device void* c [[buffer(2)]], constant GemmP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong total = p.batch * p.m * p.n;\n"
"    if (ulong(gid) >= total) return;\n"
"    ulong col = ulong(gid) % p.n;\n"
"    ulong tmp = ulong(gid) / p.n;\n"
"    ulong row = tmp % p.m;\n"
"    ulong bi = tmp / p.m;\n"
"    long ab = long(bi) * p.sa, bb = long(bi) * p.sb, cb = long(bi) * p.sc;\n"
"    float acc = 0.0f;\n"
"    for (ulong t = 0; t < p.k; ++t) {\n"
"        ulong ai = ulong(ab) + (p.ta ? (t * p.m + row) : (row * p.k + t));\n"
"        ulong bi_i = ulong(bb) + (p.tb ? (col * p.k + t) : (t * p.n + col));\n"
"        acc += d_load_f(a, ai, p.dt) * d_load_f(b, bi_i, p.dt);\n"
"    }\n"
"    ulong ci = ulong(cb) + row * p.n + col;\n"
"    float prev = (p.beta != 0.0f) ? d_load_f(c, ci, p.dt) * p.beta : 0.0f;\n"
"    d_store_f(c, ci, prev + p.alpha * acc, p.dt);\n"
"}\n"
"struct RowColP { ulong rows, cols; int has_w, has_b, need_dx, need_dw, need_db; float eps; };\n"
"kernel void md_add_row_bias(device void* out [[buffer(0)]], device const void* bias [[buffer(1)]], constant RowColP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong tot = p.rows * p.cols; if (ulong(i) >= tot) return;\n"
"    d_store_f(out, ulong(i), d_load_f(out, ulong(i), p.has_w) + d_load_f(bias, ulong(i) % p.cols, p.has_w), p.has_w);\n"
"}\n"
"kernel void md_sum_rows(device const void* inp [[buffer(0)]], device void* out [[buffer(1)]], constant RowColP& p [[buffer(2)]], uint c [[thread_position_in_grid]]) {\n"
"    if (ulong(c) >= p.cols) return; float s = 0.0f;\n"
"    for (ulong r = 0; r < p.rows; ++r) s += d_load_f(inp, r * p.cols + ulong(c), p.has_w);\n"
"    d_store_f(out, ulong(c), s, p.has_w);\n"
"}\n"
"kernel void md_rmsnorm_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device void* y [[buffer(2)]], device float* rs [[buffer(3)]], constant RowColP& p [[buffer(4)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; ulong b = ulong(r) * p.cols; threadgroup float sm[4]; float sq = 0.0f;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) { float v = d_load_f(x, b+c, p.need_dx); sq += v*v; }\n"
"    sq = simd_sum(sq); if (lane == 0u) sm[sg] = sq; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = rsqrt(tv / float(p.cols) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = sm[0];\n"
"    if (p.need_dw && tid == 0u) rs[r] = inv;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) { float v = d_load_f(x, b+c, p.need_dx)*inv; if (p.has_w) v *= d_load_f(w, c, p.need_dx); d_store_f(y, b+c, v, p.need_dx); }\n"
"}\n"
"kernel void md_rmsnorm_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* rs [[buffer(3)]], device void* dx [[buffer(4)]], device atomic_float* dw [[buffer(5)]], constant RowColP& p [[buffer(6)]], uint r [[thread_position_in_grid]]) {\n"
"    if (ulong(r) >= p.rows) return; ulong b = ulong(r) * p.cols; float inv = rs[r]; float dot = 0.0f;\n"
"    for (ulong c = 0; c < p.cols; ++c) {\n"
"        float g = d_load_f(dy, b+c, p.has_b); float xv = d_load_f(x, b+c, p.has_b); float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"        dot += g * wc * xv;\n"
"        if (p.need_dw) atomic_add_f(&dw[c], g * xv * inv);\n"
"    }\n"
"    if (p.need_dx) {\n"
"        float coeff = inv*inv*inv*dot / float(p.cols);\n"
"        for (ulong c = 0; c < p.cols; ++c) {\n"
"            float g = d_load_f(dy, b+c, p.has_b); float xv = d_load_f(x, b+c, p.has_b); float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"            d_store_f(dx, b+c, g*wc*inv - xv*coeff, p.has_b);\n"
"        }\n"
"    }\n"
"}\n"
"kernel void md_layernorm_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device void* y [[buffer(3)]], device float* mo [[buffer(4)]], device float* ro [[buffer(5)]], constant RowColP& p [[buffer(6)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; ulong b = ulong(r) * p.cols; threadgroup float sm[4]; float s = 0.0f;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) s += d_load_f(x, b+c, p.need_dx);\n"
"    s = simd_sum(s); if (lane == 0u) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = tv / float(p.cols); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float m = sm[0]; float vs = 0.0f;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) { float d = d_load_f(x, b+c, p.need_dx)-m; vs += d*d; }\n"
"    vs = simd_sum(vs); if (lane == 0u) sm[sg] = vs; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = rsqrt(tv / float(p.cols) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = sm[0];\n"
"    if (p.need_dw && tid == 0u) { mo[r] = m; ro[r] = inv; }\n"
"    for (ulong c = tid; c < p.cols; c += 128u) {\n"
"        float nv = (d_load_f(x, b+c, p.need_dx)-m)*inv;\n"
"        if (p.has_w) nv *= d_load_f(w, c, p.need_dx); if (p.has_b) nv += d_load_f(bi, c, p.need_dx);\n"
"        d_store_f(y, b+c, nv, p.need_dx);\n"
"    }\n"
"}\n"
"kernel void md_layernorm_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* mi [[buffer(3)]], device const float* ri [[buffer(4)]], device void* dx [[buffer(5)]], device atomic_float* dw [[buffer(6)]], device atomic_float* db [[buffer(7)]], constant RowColP& p [[buffer(8)]], uint r [[thread_position_in_grid]]) {\n"
"    if (ulong(r) >= p.rows) return; ulong b = ulong(r) * p.cols; float m = mi[r]; float inv = ri[r];\n"
"    float s1 = 0.0f, s2 = 0.0f;\n"
"    for (ulong c = 0; c < p.cols; ++c) {\n"
"        float g = d_load_f(dy, b+c, p.has_b); float xh = (d_load_f(x, b+c, p.has_b)-m)*inv; float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"        s1 += g*wc; s2 += g*wc*xh;\n"
"        if (p.need_dw) atomic_add_f(&dw[c], g*xh); if (p.need_db) atomic_add_f(&db[c], g);\n"
"    }\n"
"    if (p.need_dx) {\n"
"        float inv_n = 1.0f / float(p.cols);\n"
"        for (ulong c = 0; c < p.cols; ++c) {\n"
"            float g = d_load_f(dy, b+c, p.has_b); float xh = (d_load_f(x, b+c, p.has_b)-m)*inv; float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"            d_store_f(dx, b+c, (g*wc - s1*inv_n - xh*s2*inv_n)*inv, p.has_b);\n"
"        }\n"
"    }\n"
"}\n"
"struct Norm4P { ulong batch, ch, hw, groups; int has_w, has_b, has_rm, training, dt, need_dx, need_dw, need_db; float eps, mom; };\n"
"kernel void md_bn2d_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device float* rm [[buffer(3)]], device float* rv [[buffer(4)]], device void* y [[buffer(5)]], device float* sm [[buffer(6)]], device float* sr [[buffer(7)]], constant Norm4P& p [[buffer(8)]], uint c [[thread_position_in_grid]]) {\n"
"    if (ulong(c) >= p.ch) return; float n = float(p.batch * p.hw);\n"
"    float m, var;\n"
"    if (p.training) {\n"
"        float s = 0.0f;\n"
"        for (ulong b = 0; b < p.batch; ++b) { ulong bs=(b*p.ch+c)*p.hw; for (ulong k = 0; k < p.hw; ++k) s += d_load_f(x, bs+k, p.dt); }\n"
"        m = s / n; float vs = 0.0f;\n"
"        for (ulong b = 0; b < p.batch; ++b) { ulong bs=(b*p.ch+c)*p.hw; for (ulong k = 0; k < p.hw; ++k) { float d=d_load_f(x,bs+k,p.dt)-m; vs += d*d; } }\n"
"        var = vs / n;\n"
"        if (p.has_rm) { rm[c] = (1.0f-p.mom)*rm[c] + p.mom*m; rv[c] = (1.0f-p.mom)*rv[c] + p.mom*var*(n/max(1.0f,n-1.0f)); }\n"
"    } else { m = rm[c]; var = rv[c]; }\n"
"    float inv = rsqrt(var + p.eps); if (p.need_dw) { sm[c] = m; sr[c] = inv; }\n"
"    float wc = p.has_w ? d_load_f(w, c, p.dt) : 1.0f; float bc = p.has_b ? d_load_f(bi, c, p.dt) : 0.0f;\n"
"    for (ulong b = 0; b < p.batch; ++b) { ulong bs=(b*p.ch+c)*p.hw; for (ulong k = 0; k < p.hw; ++k) d_store_f(y, bs+k, (d_load_f(x,bs+k,p.dt)-m)*inv*wc+bc, p.dt); }\n"
"}\n"
"kernel void md_bn2d_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* sm [[buffer(3)]], device const float* sr [[buffer(4)]], device void* dx [[buffer(5)]], device float* dw [[buffer(6)]], device float* db [[buffer(7)]], constant Norm4P& p [[buffer(8)]], uint c [[thread_position_in_grid]]) {\n"
"    if (ulong(c) >= p.ch) return; float m = sm[c]; float inv = sr[c]; float n = float(p.batch * p.hw);\n"
"    float sdy = 0.0f, sdyx = 0.0f;\n"
"    for (ulong b = 0; b < p.batch; ++b) { ulong bs=(b*p.ch+c)*p.hw; for (ulong k = 0; k < p.hw; ++k) { float g=d_load_f(dy,bs+k,p.dt); float xh=(d_load_f(x,bs+k,p.dt)-m)*inv; sdy += g; sdyx += g*xh; } }\n"
"    if (p.need_dw) dw[c] = sdyx; if (p.need_db) db[c] = sdy;\n"
"    if (p.need_dx) {\n"
"        float wc = p.has_w ? d_load_f(w, c, p.dt) : 1.0f;\n"
"        for (ulong b = 0; b < p.batch; ++b) { ulong bs=(b*p.ch+c)*p.hw; for (ulong k = 0; k < p.hw; ++k) {\n"
"            float g=d_load_f(dy,bs+k,p.dt); float xh=(d_load_f(x,bs+k,p.dt)-m)*inv;\n"
"            d_store_f(dx, bs+k, wc*inv*(g - sdy/n - xh*sdyx/n), p.dt);\n"
"        } }\n"
"    }\n"
"}\n"
"kernel void md_gn_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device void* y [[buffer(3)]], device float* mo [[buffer(4)]], device float* ro [[buffer(5)]], constant Norm4P& p [[buffer(6)]], uint bg [[thread_position_in_grid]]) {\n"
"    if (ulong(bg) >= p.batch * p.groups) return;\n"
"    ulong b = ulong(bg) / p.groups; ulong g = ulong(bg) % p.groups; ulong cpg = p.ch / p.groups; ulong span = cpg * p.hw; ulong base = (b*p.ch + g*cpg)*p.hw;\n"
"    float s = 0.0f; for (ulong k = 0; k < span; ++k) s += d_load_f(x, base+k, p.dt);\n"
"    float m = s / float(span); float vs = 0.0f;\n"
"    for (ulong k = 0; k < span; ++k) { float d = d_load_f(x, base+k, p.dt)-m; vs += d*d; }\n"
"    float inv = rsqrt(vs / float(span) + p.eps); mo[bg] = m; ro[bg] = inv;\n"
"    for (ulong k = 0; k < span; ++k) { ulong c = g*cpg + k/p.hw; float nv = (d_load_f(x,base+k,p.dt)-m)*inv; if (p.has_w) nv *= d_load_f(w,c,p.dt); if (p.has_b) nv += d_load_f(bi,c,p.dt); d_store_f(y, base+k, nv, p.dt); }\n"
"}\n"
"kernel void md_gn_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* mi [[buffer(3)]], device const float* ri [[buffer(4)]], device void* dx [[buffer(5)]], device atomic_float* dw [[buffer(6)]], device atomic_float* db [[buffer(7)]], constant Norm4P& p [[buffer(8)]], uint bg [[thread_position_in_grid]]) {\n"
"    if (ulong(bg) >= p.batch * p.groups) return;\n"
"    ulong b = ulong(bg) / p.groups; ulong g = ulong(bg) % p.groups; ulong cpg = p.ch / p.groups; ulong span = cpg * p.hw; ulong base = (b*p.ch + g*cpg)*p.hw;\n"
"    float m = mi[bg]; float inv = ri[bg]; float s1 = 0.0f, s2 = 0.0f;\n"
"    for (ulong k = 0; k < span; ++k) {\n"
"        ulong c = g*cpg + k/p.hw; float gv = d_load_f(dy,base+k,p.dt); float xh = (d_load_f(x,base+k,p.dt)-m)*inv; float wc = p.has_w ? d_load_f(w,c,p.dt) : 1.0f;\n"
"        s1 += gv*wc; s2 += gv*wc*xh;\n"
"        if (p.need_dw) atomic_add_f(&dw[c], gv*xh); if (p.need_db) atomic_add_f(&db[c], gv);\n"
"    }\n"
"    if (p.need_dx) {\n"
"        float inv_s = 1.0f / float(span);\n"
"        for (ulong k = 0; k < span; ++k) {\n"
"            ulong c = g*cpg + k/p.hw; float gv = d_load_f(dy,base+k,p.dt); float xh = (d_load_f(x,base+k,p.dt)-m)*inv; float wc = p.has_w ? d_load_f(w,c,p.dt) : 1.0f;\n"
"            d_store_f(dx, base+k, (gv*wc - s1*inv_s - xh*s2*inv_s)*inv, p.dt);\n"
"        }\n"
"    }\n"
"}\n"
"struct AxisP { ulong outer, dim_size, inner, k; int kind, dt; };\n"
"kernel void md_softmax_axis(device const void* inp [[buffer(0)]], device void* out [[buffer(1)]], constant AxisP& p [[buffer(2)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(row) >= p.outer * p.inner) return;\n"
"    ulong o = ulong(row) / p.inner; ulong inn = ulong(row) % p.inner; ulong base = o * p.dim_size * p.inner + inn; threadgroup float sm_b[4];\n"
"    float mx = -3.4028235e38f; for (ulong d = tid; d < p.dim_size; d += 128u) { float v = d_load_f(inp, base+d*p.inner, p.dt); if (v > mx) mx = v; }\n"
"    mx = simd_max(mx); if (lane == 0u) sm_b[sg] = mx; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm_b[lane] : -3.4028235e38f; tv = simd_max(tv); if (lane == 0u) sm_b[0] = tv; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gmax = sm_b[0];\n"
"    float sm = 0.0f; for (ulong d = tid; d < p.dim_size; d += 128u) sm += exp(d_load_f(inp, base+d*p.inner, p.dt) - gmax);\n"
"    sm = simd_sum(sm); if (lane == 0u) sm_b[sg] = sm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm_b[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm_b[0] = tv; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gsum = sm_b[0];\n"
"    if (p.kind) { float ld = gmax + log(gsum); for (ulong d = tid; d < p.dim_size; d += 128u) d_store_f(out, base+d*p.inner, d_load_f(inp,base+d*p.inner,p.dt)-ld, p.dt); }\n"
"    else { float inv = 1.0f/gsum; for (ulong d = tid; d < p.dim_size; d += 128u) d_store_f(out, base+d*p.inner, exp(d_load_f(inp,base+d*p.inner,p.dt)-gmax)*inv, p.dt); }\n"
"}\n"
"kernel void md_softmax_bwd(device const void* dy [[buffer(0)]], device const void* y [[buffer(1)]], device void* dx [[buffer(2)]], constant AxisP& p [[buffer(3)]], uint row [[thread_position_in_grid]]) {\n"
"    if (ulong(row) >= p.outer * p.inner) return;\n"
"    ulong o = ulong(row) / p.inner; ulong inn = ulong(row) % p.inner; ulong base = o * p.dim_size * p.inner + inn;\n"
"    float dot = 0.0f; for (ulong d = 0; d < p.dim_size; ++d) dot += d_load_f(dy, base+d*p.inner, p.dt) * d_load_f(y, base+d*p.inner, p.dt);\n"
"    for (ulong d = 0; d < p.dim_size; ++d) { ulong i = base+d*p.inner; d_store_f(dx, i, d_load_f(y,i,p.dt)*(d_load_f(dy,i,p.dt)-dot), p.dt); }\n"
"}\n"
"struct CeP { ulong rows, vocab; long ignore_idx; int need_dl, dt; float ls, lscale, valid_cnt; };\n"
"kernel void md_ce_ext(device const void* logits [[buffer(0)]], device const long* targets [[buffer(1)]], device void* dlogits [[buffer(2)]], device atomic_float* loss_out [[buffer(3)]], constant CeP& p [[buffer(4)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; long tgt = targets[r]; ulong base = ulong(r) * p.vocab; threadgroup float sm_b[4]; threadgroup float sl_b[4];\n"
"    if (tgt == p.ignore_idx || tgt < 0 || ulong(tgt) >= p.vocab) {\n"
"        if (p.need_dl) for (ulong c = tid; c < p.vocab; c += 128u) d_store_f(dlogits, base+c, 0.0f, p.dt); return;\n"
"    }\n"
"    float mx = -3.4028235e38f; for (ulong c = tid; c < p.vocab; c += 128u) { float v = d_load_f(logits, base+c, p.dt); if (v > mx) mx = v; }\n"
"    mx = simd_max(mx); if (lane == 0u) sm_b[sg] = mx; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm_b[lane] : -3.4028235e38f; tv = simd_max(tv); if (lane == 0u) sm_b[0] = tv; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gmax = sm_b[0];\n"
"    float sm = 0.0f, sl = 0.0f; for (ulong c = tid; c < p.vocab; c += 128u) { float v = d_load_f(logits, base+c, p.dt); sm += exp(v - gmax); sl += v; }\n"
"    sm = simd_sum(sm); sl = simd_sum(sl); if (lane == 0u) { sm_b[sg] = sm; sl_b[sg] = sl; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm_b[lane] : 0.0f; float tl = (lane < 4u) ? sl_b[lane] : 0.0f; tv = simd_sum(tv); tl = simd_sum(tl); if (lane == 0u) { sm_b[0] = tv; sl_b[0] = tl; } }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gsum = sm_b[0]; float glogits = sl_b[0];\n"
"    float ld = gmax + log(gsum); float inv_c = 1.0f / float(p.vocab); float inv_v = p.valid_cnt > 0.0f ? 1.0f/p.valid_cnt : 0.0f;\n"
"    if (tid == 0u) {\n"
"        float nll = -(d_load_f(logits, base+ulong(tgt), p.dt) - ld);\n"
"        float smooth = -(glogits*inv_c - ld);\n"
"        atomic_add_f(loss_out, ((1.0f-p.ls)*nll + p.ls*smooth)*inv_v);\n"
"    }\n"
"    if (p.need_dl) {\n"
"        float inv_s = 1.0f/gsum; float sc = p.lscale*inv_v;\n"
"        for (ulong c = tid; c < p.vocab; c += 128u) {\n"
"            float pr = exp(d_load_f(logits, base+c, p.dt)-gmax)*inv_s;\n"
"            float oh = (long(c) == tgt) ? 1.0f : 0.0f;\n"
"            d_store_f(dlogits, base+c, (pr - ((1.0f-p.ls)*oh + p.ls*inv_c))*sc, p.dt);\n"
"        }\n"
"    }\n"
"}\n"
"struct EmbP { ulong n_ids, dim, vocab; int dt; };\n"
"kernel void md_emb_fwd(device const void* w [[buffer(0)]], device const long* ids [[buffer(1)]], device void* out [[buffer(2)]], constant EmbP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.n_ids * p.dim) return;\n"
"    ulong r = ulong(i) / p.dim; ulong c = ulong(i) % p.dim; long t = ids[r];\n"
"    d_store_f(out, ulong(i), (t>=0 && ulong(t)<p.vocab) ? d_load_f(w, ulong(t)*p.dim+c, p.dt) : 0.0f, p.dt);\n"
"}\n"
"kernel void md_emb_bwd(device const void* dout [[buffer(0)]], device const long* ids [[buffer(1)]], device atomic_float* dw [[buffer(2)]], constant EmbP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.n_ids * p.dim) return;\n"
"    ulong r = ulong(i) / p.dim; ulong c = ulong(i) % p.dim; long t = ids[r];\n"
"    if (t>=0 && ulong(t)<p.vocab) atomic_add_f(&dw[ulong(t)*p.dim+c], d_load_f(dout, ulong(i), p.dt));\n"
"}\n"
"struct RopeP { ulong total_rows, seq_len, head_dim; long pos_off; int bwd, dt; float theta; };\n"
"kernel void md_rope(device const void* x [[buffer(0)]], device void* y [[buffer(1)]], constant RopeP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong half_d = p.head_dim >> 1; if (ulong(i) >= p.total_rows * half_d) return;\n"
"    ulong r = ulong(i) / half_d; ulong d = ulong(i) % half_d; ulong pos = (r % p.seq_len) + ulong(p.pos_off);\n"
"    float ang = float(pos) * pow(p.theta, -2.0f * float(d) / float(p.head_dim));\n"
"    float cs = cos(ang); float sn = p.bwd ? -sin(ang) : sin(ang); ulong bs = r * p.head_dim;\n"
"    float x0 = d_load_f(x, bs+d, p.dt); float x1 = d_load_f(x, bs+d+half_d, p.dt);\n"
"    d_store_f(y, bs+d, x0*cs - x1*sn, p.dt); d_store_f(y, bs+d+half_d, x0*sn + x1*cs, p.dt);\n"
"}\n"
"struct SdpaP { ulong batch, heads, kvh, sq, sk, hd; int causal, has_mask, write_lse, dt; float scale; int mask_dt; ulong sb, sh, si, sj; };\n"
"static inline float md_sdpa_score(float score, device const void* m, constant SdpaP& p, ulong b, ulong h, ulong i, ulong j) {\n"
"    if (!p.has_mask) return score;\n"
"    float bias = d_load_any(m, b*p.sb + h*p.sh + i*p.si + j*p.sj, p.mask_dt);\n"
"    if (p.mask_dt == 7) return bias != 0.0f ? score : -3.4028235e38f;\n"
"    return score + bias;\n"
"}\n"
"kernel void md_sdpa_fwd(device const void* q [[buffer(0)]], device const void* k [[buffer(1)]], device const void* v [[buffer(2)]], device const void* m [[buffer(3)]], device void* out [[buffer(4)]], device float* lse [[buffer(5)]], constant SdpaP& p [[buffer(6)]], uint row [[thread_position_in_grid]]) {\n"
"    if (ulong(row) >= p.batch * p.heads * p.sq) return;\n"
"    ulong sq = ulong(row) % p.sq; ulong bh = ulong(row) / p.sq; ulong h = bh % p.heads; ulong b = bh / p.heads;\n"
"    ulong kvh = h / (p.heads / p.kvh); ulong qo = ulong(row) * p.hd; ulong kvb = (b*p.kvh + kvh)*p.sk*p.hd;\n"
"    ulong mk = (p.causal && (sq+1)<p.sk) ? (sq+1) : p.sk;\n"
"    float mx = -3.4028235e38f;\n"
"    for (ulong sk = 0; sk < mk; ++sk) {\n"
"        float dot = 0.0f; for (ulong d = 0; d < p.hd; ++d) dot += d_load_f(q, qo+d, p.dt) * d_load_f(k, kvb+sk*p.hd+d, p.dt);\n"
"        float sc = md_sdpa_score(dot * p.scale, m, p, b, h, sq, sk);\n"
"        if (p.has_mask && sc < -1.0e30f) continue;\n"
"        if (sc > mx) mx = sc;\n"
"    }\n"
"    float den = 0.0f; for (ulong d = 0; d < p.hd; ++d) d_store_f(out, qo+d, 0.0f, p.dt);\n"
"    for (ulong sk = 0; sk < mk; ++sk) {\n"
"        float dot = 0.0f; for (ulong d = 0; d < p.hd; ++d) dot += d_load_f(q, qo+d, p.dt) * d_load_f(k, kvb+sk*p.hd+d, p.dt);\n"
"        float sc = md_sdpa_score(dot * p.scale, m, p, b, h, sq, sk);\n"
"        if (p.has_mask && sc < -1.0e30f) continue;\n"
"        float pr = exp(sc - mx); den += pr;\n"
"        for (ulong d = 0; d < p.hd; ++d) d_store_f(out, qo+d, d_load_f(out, qo+d, p.dt) + pr*d_load_f(v, kvb+sk*p.hd+d, p.dt), p.dt);\n"
"    }\n"
"    float inv = den > 0.0f ? 1.0f/den : 0.0f;\n"
"    for (ulong d = 0; d < p.hd; ++d) d_store_f(out, qo+d, d_load_f(out, qo+d, p.dt)*inv, p.dt);\n"
"    if (p.write_lse != 0) lse[row] = den > 0.0f ? mx + log(den) : mx;\n"
"}\n"
"kernel void md_sdpa_bwd(device const void* dout [[buffer(0)]], device const void* out [[buffer(1)]], device const void* q [[buffer(2)]], device const void* k [[buffer(3)]], device const void* v [[buffer(4)]], device const float* lse [[buffer(5)]], device float* dq [[buffer(6)]], device atomic_float* dk [[buffer(7)]], device atomic_float* dv [[buffer(8)]], constant SdpaP& p [[buffer(9)]], device const void* m [[buffer(10)]], uint row [[thread_position_in_grid]]) {\n"
"    if (ulong(row) >= p.batch * p.heads * p.sq) return;\n"
"    ulong sq = ulong(row) % p.sq; ulong bh = ulong(row) / p.sq; ulong h = bh % p.heads; ulong b = bh / p.heads;\n"
"    ulong kvh = h / (p.heads / p.kvh); ulong qo = ulong(row) * p.hd; ulong kvb = (b*p.kvh + kvh)*p.sk*p.hd;\n"
"    ulong mk = (p.causal && (sq+1)<p.sk) ? (sq+1) : p.sk; float l = lse[row];\n"
"    float delta = 0.0f; for (ulong d = 0; d < p.hd; ++d) delta += d_load_f(dout,qo+d,p.dt)*d_load_f(out,qo+d,p.dt);\n"
"    for (ulong d = 0; d < p.hd; ++d) dq[qo+d] = 0.0f;\n"
"    for (ulong sk = 0; sk < mk; ++sk) {\n"
"        float dot = 0.0f; for (ulong d = 0; d < p.hd; ++d) dot += d_load_f(q,qo+d,p.dt)*d_load_f(k,kvb+sk*p.hd+d,p.dt);\n"
"        float sc = md_sdpa_score(dot * p.scale, m, p, b, h, sq, sk);\n"
"        if (p.has_mask && sc < -1.0e30f) continue;\n"
"        float pr = exp(sc - l);\n"
"        float dp = 0.0f; for (ulong d = 0; d < p.hd; ++d) dp += d_load_f(dout,qo+d,p.dt)*d_load_f(v,kvb+sk*p.hd+d,p.dt);\n"
"        float ds = pr * (dp - delta) * p.scale;\n"
"        for (ulong d = 0; d < p.hd; ++d) {\n"
"            dq[qo+d] += ds * d_load_f(k,kvb+sk*p.hd+d,p.dt);\n"
"            atomic_add_f(&dk[kvb+sk*p.hd+d], ds * d_load_f(q,qo+d,p.dt));\n"
"            atomic_add_f(&dv[kvb+sk*p.hd+d], pr * d_load_f(dout,qo+d,p.dt));\n"
"        }\n"
"    }\n"
"}\n"
"struct ConvP { ulong b, ci, hi, wi, co, ho, wo, kh, kw, groups; long sh, sw, ph, pw, dh, dw; int has_b, need_dx, need_dw, need_db, dt; };\n"
"kernel void md_conv2d_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device void* y [[buffer(3)]], constant ConvP& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.co*p.ho*p.wo) return;\n"
"    ulong ow = ulong(i)%p.wo; ulong t = ulong(i)/p.wo; ulong oh = t%p.ho; t/=p.ho; ulong oc = t%p.co; ulong n = t/p.co;\n"
"    ulong cipg = p.ci/p.groups; ulong copg = p.co/p.groups; ulong ic0 = (oc/copg)*cipg;\n"
"    float acc = p.has_b ? d_load_f(bi, oc, p.dt) : 0.0f;\n"
"    for (ulong icr=0; icr<cipg; ++icr) for (ulong ky=0; ky<p.kh; ++ky) {\n"
"        long ih = long(oh)*p.sh - p.ph + long(ky)*p.dh; if (ih<0 || ih>=long(p.hi)) continue;\n"
"        for (ulong kx=0; kx<p.kw; ++kx) {\n"
"            long iw = long(ow)*p.sw - p.pw + long(kx)*p.dw; if (iw<0 || iw>=long(p.wi)) continue;\n"
"            acc += d_load_f(x, ((n*p.ci+ic0+icr)*p.hi+ulong(ih))*p.wi+ulong(iw), p.dt) * d_load_f(w, ((oc*cipg+icr)*p.kh+ky)*p.kw+kx, p.dt);\n"
"        }\n"
"    }\n"
"    d_store_f(y, ulong(i), acc, p.dt);\n"
"}\n"
"kernel void md_conv2d_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device atomic_float* dx [[buffer(3)]], device atomic_float* dw [[buffer(4)]], device atomic_float* db [[buffer(5)]], constant ConvP& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.co*p.ho*p.wo) return;\n"
"    ulong ow = ulong(i)%p.wo; ulong t = ulong(i)/p.wo; ulong oh = t%p.ho; t/=p.ho; ulong oc = t%p.co; ulong n = t/p.co;\n"
"    float g = d_load_f(dy, ulong(i), p.dt); if (p.need_db) atomic_add_f(&db[oc], g);\n"
"    ulong cipg = p.ci/p.groups; ulong copg = p.co/p.groups; ulong ic0 = (oc/copg)*cipg;\n"
"    for (ulong icr=0; icr<cipg; ++icr) for (ulong ky=0; ky<p.kh; ++ky) {\n"
"        long ih = long(oh)*p.sh - p.ph + long(ky)*p.dh; if (ih<0 || ih>=long(p.hi)) continue;\n"
"        for (ulong kx=0; kx<p.kw; ++kx) {\n"
"            long iw = long(ow)*p.sw - p.pw + long(kx)*p.dw; if (iw<0 || iw>=long(p.wi)) continue;\n"
"            ulong xi = ((n*p.ci+ic0+icr)*p.hi+ulong(ih))*p.wi+ulong(iw);\n"
"            ulong wi_i = ((oc*cipg+icr)*p.kh+ky)*p.kw+kx;\n"
"            if (p.need_dx) atomic_add_f(&dx[xi], g * d_load_f(w, wi_i, p.dt));\n"
"            if (p.need_dw) atomic_add_f(&dw[wi_i], g * d_load_f(x, xi, p.dt));\n"
"        }\n"
"    }\n"
"}\n"
"kernel void md_conv_tr2d_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device atomic_float* y [[buffer(3)]], constant ConvP& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.ci*p.hi*p.wi) return;\n"
"    ulong iw = ulong(i)%p.wi; ulong t = ulong(i)/p.wi; ulong ih = t%p.hi; t/=p.hi; ulong ic = t%p.ci; ulong n = t/p.ci;\n"
"    ulong cipg = p.ci/p.groups; ulong copg = p.co/p.groups; ulong oc0 = (ic/cipg)*copg; float xv = d_load_f(x, ulong(i), p.dt);\n"
"    for (ulong ocr=0; ocr<copg; ++ocr) { ulong oc = oc0+ocr;\n"
"        for (ulong ky=0; ky<p.kh; ++ky) { long oh = long(ih)*p.sh - p.ph + long(ky)*p.dh; if (oh<0 || oh>=long(p.ho)) continue;\n"
"            for (ulong kx=0; kx<p.kw; ++kx) { long ow = long(iw)*p.sw - p.pw + long(kx)*p.dw; if (ow<0 || ow>=long(p.wo)) continue;\n"
"                atomic_add_f(&y[((n*p.co+oc)*p.ho+ulong(oh))*p.wo+ulong(ow)], xv * d_load_f(w, ((ic*copg+ocr)*p.kh+ky)*p.kw+kx, p.dt));\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"kernel void md_conv_tr2d_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device float* dx [[buffer(3)]], device atomic_float* dw [[buffer(4)]], device atomic_float* db [[buffer(5)]], constant ConvP& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.ci*p.hi*p.wi) return;\n"
"    ulong iw = ulong(i)%p.wi; ulong t = ulong(i)/p.wi; ulong ih = t%p.hi; t/=p.hi; ulong ic = t%p.ci; ulong n = t/p.ci;\n"
"    ulong cipg = p.ci/p.groups; ulong copg = p.co/p.groups; ulong oc0 = (ic/cipg)*copg; float xv = d_load_f(x, ulong(i), p.dt); float dxa = 0.0f;\n"
"    for (ulong ocr=0; ocr<copg; ++ocr) { ulong oc = oc0+ocr;\n"
"        for (ulong ky=0; ky<p.kh; ++ky) { long oh = long(ih)*p.sh - p.ph + long(ky)*p.dh; if (oh<0 || oh>=long(p.ho)) continue;\n"
"            for (ulong kx=0; kx<p.kw; ++kx) { long ow = long(iw)*p.sw - p.pw + long(kx)*p.dw; if (ow<0 || ow>=long(p.wo)) continue;\n"
"                ulong wi_i = ((ic*copg+ocr)*p.kh+ky)*p.kw+kx; ulong yi = ((n*p.co+oc)*p.ho+ulong(oh))*p.wo+ulong(ow);\n"
"                float g = d_load_f(dy, yi, p.dt);\n"
"                if (p.need_dx) dxa += g * d_load_f(w, wi_i, p.dt);\n"
"                if (p.need_dw) atomic_add_f(&dw[wi_i], xv * g);\n"
"            }\n"
"        }\n"
"    }\n"
"    if (p.need_dx) dx[i] = dxa;\n"
"}\n"
"kernel void md_add_chan_bias(device float* y [[buffer(0)]], device const void* bi [[buffer(1)]], constant ConvP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong hw = p.ho * p.wo; ulong tot = p.b * p.co * hw; if (ulong(i) >= tot) return;\n"
"    ulong c = (ulong(i) / hw) % p.co;\n"
"    y[i] += d_load_f(bi, c, p.dt);\n"
"}\n"
"kernel void md_sum_nhw(device const void* dy [[buffer(0)]], device float* db [[buffer(1)]], constant ConvP& p [[buffer(2)]], uint c [[thread_position_in_grid]]) {\n"
"    if (ulong(c) >= p.co) return;\n"
"    ulong hw = p.ho * p.wo; float s = 0.0f;\n"
"    for (ulong n = 0; n < p.b; ++n) { ulong bs = (n * p.co + ulong(c)) * hw; for (ulong k = 0; k < hw; ++k) s += d_load_f(dy, bs + k, p.dt); }\n"
"    db[c] = s;\n"
"}\n"
"struct PoolP { int kind, dt, ac, pad; ulong b, ch, hi, wi, ho, wo, kh, kw; long sh, sw, ph, pw; };\n"
"kernel void md_pool2d_fwd(device const void* x [[buffer(0)]], device void* y [[buffer(1)]], device long* idx [[buffer(2)]], constant PoolP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.ch*p.ho*p.wo) return;\n"
"    ulong ow=ulong(i)%p.wo; ulong t=ulong(i)/p.wo; ulong oh=t%p.ho; t/=p.ho; ulong c=t%p.ch; ulong n=t/p.ch; ulong bs=(n*p.ch+c)*p.hi*p.wi;\n"
"    if (p.kind==2) {\n"
"        ulong h0=(oh*p.hi)/p.ho, h1=((oh+1)*p.hi+p.ho-1)/p.ho, w0=(ow*p.wi)/p.wo, w1=((ow+1)*p.wi+p.wo-1)/p.wo;\n"
"        float s=0; ulong cnt=0; for (ulong ih=h0; ih<h1; ++ih) for (ulong iw=w0; iw<w1; ++iw) { s+=d_load_f(x,bs+ih*p.wi+iw,p.dt); cnt++; }\n"
"        d_store_f(y, ulong(i), cnt?s/float(cnt):0.0f, p.dt); return;\n"
"    }\n"
"    if (p.kind==0) {\n"
"        float best=-3.4028235e38f; long bi=0;\n"
"        for (ulong ky=0; ky<p.kh; ++ky) { long ih=long(oh)*p.sh-p.ph+long(ky); if (ih<0||ih>=long(p.hi)) continue;\n"
"            for (ulong kx=0; kx<p.kw; ++kx) { long iw=long(ow)*p.sw-p.pw+long(kx); if (iw<0||iw>=long(p.wi)) continue;\n"
"                long pos=long(ulong(ih)*p.wi+ulong(iw)); float v=d_load_f(x,bs+ulong(pos),p.dt); if (v>best) { best=v; bi=pos; } } }\n"
"        d_store_f(y, ulong(i), best, p.dt); idx[i] = bi;\n"
"    } else {\n"
"        float s=0; ulong cnt=0;\n"
"        for (ulong ky=0; ky<p.kh; ++ky) { long ih=long(oh)*p.sh-p.ph+long(ky); if (ih<0||ih>=long(p.hi)) continue;\n"
"            for (ulong kx=0; kx<p.kw; ++kx) { long iw=long(ow)*p.sw-p.pw+long(kx); if (iw<0||iw>=long(p.wi)) continue;\n"
"                s+=d_load_f(x,bs+ulong(ih)*p.wi+ulong(iw),p.dt); cnt++; } }\n"
"        d_store_f(y, ulong(i), cnt?s/float(cnt):0.0f, p.dt);\n"
"    }\n"
"}\n"
"kernel void md_pool2d_bwd(device const void* dy [[buffer(0)]], device const long* idx [[buffer(1)]], device atomic_float* dx [[buffer(2)]], constant PoolP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.ch*p.ho*p.wo) return;\n"
"    ulong ow=ulong(i)%p.wo; ulong t=ulong(i)/p.wo; ulong oh=t%p.ho; t/=p.ho; ulong c=t%p.ch; ulong n=t/p.ch; ulong bs=(n*p.ch+c)*p.hi*p.wi;\n"
"    float g = d_load_f(dy, ulong(i), p.dt);\n"
"    if (p.kind==0) {\n"
"        if (ulong(idx[i]) < p.hi*p.wi) atomic_add_f(&dx[bs+ulong(idx[i])], g);\n"
"        return;\n"
"    }\n"
"    if (p.kind==2) {\n"
"        ulong h0=(oh*p.hi)/p.ho, h1=((oh+1)*p.hi+p.ho-1)/p.ho, w0=(ow*p.wi)/p.wo, w1=((ow+1)*p.wi+p.wo-1)/p.wo;\n"
"        float sh=g/float(max(1ul,(h1-h0)*(w1-w0))); for (ulong ih=h0; ih<h1; ++ih) for (ulong iw=w0; iw<w1; ++iw) atomic_add_f(&dx[bs+ih*p.wi+iw], sh); return;\n"
"    }\n"
"    ulong cnt=0; for (ulong ky=0; ky<p.kh; ++ky) { long ih=long(oh)*p.sh-p.ph+long(ky); if (ih<0||ih>=long(p.hi)) continue; for (ulong kx=0; kx<p.kw; ++kx) { long iw=long(ow)*p.sw-p.pw+long(kx); if (iw<0||iw>=long(p.wi)) continue; cnt++; } }\n"
"    if (!cnt) return; float sh=g/float(cnt);\n"
"    for (ulong ky=0; ky<p.kh; ++ky) { long ih=long(oh)*p.sh-p.ph+long(ky); if (ih<0||ih>=long(p.hi)) continue; for (ulong kx=0; kx<p.kw; ++kx) { long iw=long(ow)*p.sw-p.pw+long(kx); if (iw<0||iw>=long(p.wi)) continue; atomic_add_f(&dx[bs+ulong(ih)*p.wi+ulong(iw)], sh); } }\n"
"}\n"
"kernel void md_upsample_fwd(device const void* x [[buffer(0)]], device void* y [[buffer(1)]], constant PoolP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.ch*p.ho*p.wo) return;\n"
"    ulong ow=ulong(i)%p.wo; ulong t=ulong(i)/p.wo; ulong oh=t%p.ho; t/=p.ho; ulong c=t%p.ch; ulong n=t/p.ch; ulong bs=(n*p.ch+c)*p.hi*p.wi;\n"
"    if (p.kind==0) { d_store_f(y, ulong(i), d_load_f(x, bs+((oh*p.hi)/p.ho)*p.wi+(ow*p.wi)/p.wo, p.dt), p.dt); return; }\n"
"    float fy=(p.ac&&p.ho>1) ? float(oh)*float(p.hi-1)/float(p.ho-1) : max(0.0f,(float(oh)+0.5f)*float(p.hi)/float(p.ho)-0.5f);\n"
"    float fx=(p.ac&&p.wo>1) ? float(ow)*float(p.wi-1)/float(p.wo-1) : max(0.0f,(float(ow)+0.5f)*float(p.wi)/float(p.wo)-0.5f);\n"
"    ulong y0=ulong(floor(fy)), x0=ulong(floor(fx)), y1=min(y0+1,p.hi-1), x1=min(x0+1,p.wi-1); float wy=fy-float(y0), wx=fx-float(x0);\n"
"    float v=(1-wy)*((1-wx)*d_load_f(x,bs+y0*p.wi+x0,p.dt)+wx*d_load_f(x,bs+y0*p.wi+x1,p.dt))+wy*((1-wx)*d_load_f(x,bs+y1*p.wi+x0,p.dt)+wx*d_load_f(x,bs+y1*p.wi+x1,p.dt));\n"
"    d_store_f(y, ulong(i), v, p.dt);\n"
"}\n"
"kernel void md_upsample_bwd(device const void* dy [[buffer(0)]], device atomic_float* dx [[buffer(1)]], constant PoolP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.b*p.ch*p.ho*p.wo) return;\n"
"    ulong ow=ulong(i)%p.wo; ulong t=ulong(i)/p.wo; ulong oh=t%p.ho; t/=p.ho; ulong c=t%p.ch; ulong n=t/p.ch; ulong bs=(n*p.ch+c)*p.hi*p.wi; float g=d_load_f(dy,ulong(i),p.dt);\n"
"    if (p.kind==0) { atomic_add_f(&dx[bs+((oh*p.hi)/p.ho)*p.wi+(ow*p.wi)/p.wo], g); return; }\n"
"    float fy=(p.ac&&p.ho>1) ? float(oh)*float(p.hi-1)/float(p.ho-1) : max(0.0f,(float(oh)+0.5f)*float(p.hi)/float(p.ho)-0.5f);\n"
"    float fx=(p.ac&&p.wo>1) ? float(ow)*float(p.wi-1)/float(p.wo-1) : max(0.0f,(float(ow)+0.5f)*float(p.wi)/float(p.wo)-0.5f);\n"
"    ulong y0=ulong(floor(fy)), x0=ulong(floor(fx)), y1=min(y0+1,p.hi-1), x1=min(x0+1,p.wi-1); float wy=fy-float(y0), wx=fx-float(x0);\n"
"    atomic_add_f(&dx[bs+y0*p.wi+x0], g*(1-wy)*(1-wx)); atomic_add_f(&dx[bs+y0*p.wi+x1], g*(1-wy)*wx);\n"
"    atomic_add_f(&dx[bs+y1*p.wi+x0], g*wy*(1-wx)); atomic_add_f(&dx[bs+y1*p.wi+x1], g*wy*wx);\n"
"}\n"
"kernel void md_reduce_axis(device const void* inp [[buffer(0)]], device void* out [[buffer(1)]], device long* idx [[buffer(2)]], constant AxisP& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(row) >= p.outer * p.inner) return;\n"
"    ulong o=ulong(row)/p.inner, inn=ulong(row)%p.inner, bs=o*p.dim_size*p.inner+inn;\n"
"    threadgroup float sm_v[4]; threadgroup long sm_i[4];\n"
"    if (p.kind==0 || p.kind==1) {\n"
"        float s=0; for (ulong d=tid; d<p.dim_size; d+=128u) s+=d_load_f(inp,bs+d*p.inner,p.dt);\n"
"        s = simd_sum(s); if (lane == 0u) sm_v[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? sm_v[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) d_store_f(out, ulong(row), (p.kind==1&&p.dim_size)?tv/float(p.dim_size):tv, p.dt); }\n"
"    } else {\n"
"        bool pick_min = (p.kind == 3); float bv = pick_min ? 3.4028235e38f : -3.4028235e38f; long bi = 0; bool has_v = false;\n"
"        for (ulong d=tid; d<p.dim_size; d+=128u) { float v=d_load_f(inp,bs+d*p.inner,p.dt); if (!has_v || (pick_min ? (v<bv) : (v>bv))) { bv=v; bi=long(d); has_v=true; } }\n"
"        for (ushort off = 16; off > 0; off >>= 1) { float ov = simd_shuffle_down(bv, off); uint lo = simd_shuffle_down(uint(ulong(bi)), off); uint hi = simd_shuffle_down(uint(ulong(bi) >> 32), off); long oi = long(ulong(lo) | (ulong(hi) << 32)); if (pick_min ? (ov<bv||(ov==bv&&oi<bi)) : (ov>bv||(ov==bv&&oi<bi))) { bv=ov; bi=oi; } }\n"
"        if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid == 0u) {\n"
"            float fb = sm_v[0]; long fi = sm_i[0];\n"
"            for (int k=1; k<4; ++k) { if (pick_min ? (sm_v[k]<fb||(sm_v[k]==fb&&sm_i[k]<fi)) : (sm_v[k]>fb||(sm_v[k]==fb&&sm_i[k]<fi))) { fb=sm_v[k]; fi=sm_i[k]; } }\n"
"            if (p.kind==2 || p.kind==3) d_store_f(out,ulong(row),fb,p.dt);\n"
"            idx[row]=fi;\n"
"        }\n"
"    }\n"
"}\n"
"struct CopySliceP { ulong outer, d0, d1, off, inner; long start, step; int mode, dt; };\n"
"kernel void md_cat_slice(device const void* src [[buffer(0)]], device void* dst [[buffer(1)]], constant CopySliceP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.outer*p.d0*p.inner) return;\n"
"    ulong inn=ulong(i)%p.inner, t=ulong(i)/p.inner, sd=t%p.d0, o=t/p.d0, di=(o*p.d1+p.off+sd)*p.inner+inn;\n"
"    d_copy_element(src, ulong(i), dst, di, p.dt);\n"
"}\n"
"kernel void md_slice_copy(device const void* src [[buffer(0)]], device void* dst [[buffer(1)]], constant CopySliceP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.outer*p.d1*p.inner) return;\n"
"    ulong inn=ulong(i)%p.inner, t=ulong(i)/p.inner, sd=t%p.d1, o=t/p.d1; long fd=p.start+long(sd)*p.step;\n"
"    if (fd<0 || fd>=long(p.d0)) return; ulong fi=(o*p.d0+ulong(fd))*p.inner+inn;\n"
"    d_copy_element(src, p.mode == 0 ? fi : ulong(i), dst, p.mode == 0 ? ulong(i) : fi, p.dt);\n"
"}\n"
"kernel void md_gather(device const void* inp [[buffer(0)]], device const long* idx [[buffer(1)]], device void* out [[buffer(2)]], constant CopySliceP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.outer*p.d1*p.inner) return;\n"
"    ulong inn=ulong(i)%p.inner, t=ulong(i)/p.inner, o=t/p.d1; long k=idx[i];\n"
"    if (k>=0 && ulong(k)<p.d0) d_copy_element(inp,(o*p.d0+ulong(k))*p.inner+inn,out,ulong(i),p.dt);\n"
"}\n"
"kernel void md_index_select(device const void* inp [[buffer(0)]], device const long* idx [[buffer(1)]], device void* out [[buffer(2)]], constant CopySliceP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.outer*p.d1*p.inner) return;\n"
"    ulong inn=ulong(i)%p.inner, t=ulong(i)/p.inner, d=t%p.d1, o=t/p.d1; long k=idx[d];\n"
"    if (k>=0 && ulong(k)<p.d0) d_copy_element(inp,(o*p.d0+ulong(k))*p.inner+inn,out,ulong(i),p.dt);\n"
"}\n"
"kernel void md_scatter_add(device const void* src [[buffer(0)]], device const long* idx [[buffer(1)]], device atomic_float* dst [[buffer(2)]], constant CopySliceP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= p.outer*p.d1*p.inner) return;\n"
"    ulong inn=ulong(i)%p.inner, t=ulong(i)/p.inner, d=t%p.d1, o=t/p.d1; long k=p.mode==0 ? idx[i] : idx[d];\n"
"    if (k>=0 && ulong(k)<p.d0) atomic_add_f(&dst[(o*p.d0+ulong(k))*p.inner+inn], d_load_f(src, ulong(i), p.dt));\n"
"}\n"
"kernel void md_topk(device const void* inp [[buffer(0)]], device void* ov [[buffer(1)]], device long* oi [[buffer(2)]], constant AxisP& p [[buffer(3)]], uint row [[thread_position_in_grid]]) {\n"
"    if (ulong(row) >= p.outer*p.inner) return;\n"
"    ulong o=ulong(row)/p.inner, inn=ulong(row)%p.inner, bs=o*p.dim_size*p.inner+inn, ek=min(p.k,p.dim_size);\n"
"    for (ulong r=0; r<ek; ++r) {\n"
"        float best=p.kind ? -3.4028235e38f : 3.4028235e38f; long bi=-1;\n"
"        for (ulong d=0; d<p.dim_size; ++d) {\n"
"            bool used=false; for (ulong q=0; q<r; ++q) if (oi[(o*ek+q)*p.inner+inn]==long(d)) { used=true; break; }\n"
"            if (used) continue; float v=d_load_f(inp,bs+d*p.inner,p.dt);\n"
"            if (bi<0 || (p.kind ? (v>best) : (v<best))) { best=v; bi=long(d); }\n"
"        }\n"
"        ulong out_i=(o*ek+r)*p.inner+inn; d_store_f(ov, out_i, best, p.dt); oi[out_i]=bi;\n"
"    }\n"
"}\n"
"struct OptP { ulong n; int dt, f0, f1; float a, b, c, d, e, f, g; };\n"
"kernel void md_adamw(device void* p [[buffer(0)]], device const void* g [[buffer(1)]], device float* m [[buffer(2)]], device float* v [[buffer(3)]], constant OptP& op [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= op.n) return;\n"
"    float pv = d_load_f(p, ulong(i), op.dt); float gv = d_load_f(g, ulong(i), op.dt);\n"
"    if (op.f0 && op.e != 0.0f) pv *= (1.0f - op.a * op.e); else if (op.e != 0.0f) gv += op.e * pv;\n"
"    float mi = op.b*m[i] + (1.0f-op.b)*gv; float vi = op.c*v[i] + (1.0f-op.c)*gv*gv; m[i]=mi; v[i]=vi;\n"
"    pv -= op.a * (mi/op.f) / (sqrt(vi/op.g) + op.d);\n"
"    d_store_f(p, ulong(i), pv, op.dt);\n"
"}\n"
"kernel void md_sgd(device void* p [[buffer(0)]], device const void* g [[buffer(1)]], device float* vel [[buffer(2)]], constant OptP& op [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= op.n) return;\n"
"    float pv = d_load_f(p, ulong(i), op.dt); float gv = d_load_f(g, ulong(i), op.dt);\n"
"    if (op.d != 0.0f) gv += op.d * pv;\n"
"    if (op.b != 0.0f) { float b = op.f0 ? (op.b*vel[i] + (1.0f-op.c)*gv) : gv; vel[i]=b; gv = op.f1 ? (gv + op.b*b) : b; }\n"
"    d_store_f(p, ulong(i), pv - op.a * gv, op.dt);\n"
"}\n"
"kernel void md_linear_comb(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant OptP& op [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < op.n) out[i] = op.a * a[i] + op.b * b[i];\n"
"}\n"
"kernel void md_norm_sq(device const float* x [[buffer(0)]], device atomic_float* out [[buffer(1)]], constant ulong& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < n) { float v = x[i]; atomic_add_f(out, v * v); }\n"
"}\n"
"kernel void md_scale_inv_sqrt(device float* x [[buffer(0)]], device const float* nsq [[buffer(1)]], constant OptP& op [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) < op.n) x[i] *= 1.0f / (sqrt(nsq[0]) + op.a);\n"
"}\n"
"kernel void md_muon_update(device void* p [[buffer(0)]], device const float* u [[buffer(1)]], constant OptP& op [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= op.n) return; float pv = d_load_f(p, ulong(i), op.dt);\n"
"    if (op.b != 0.0f) pv *= (1.0f - op.a * op.b);\n"
"    d_store_f(p, ulong(i), pv - op.a * op.c * u[i], op.dt);\n"
"}\n"
"constant float D_NF4_LUT[16] = {\n"
"    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,\n"
"    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,\n"
"    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,\n"
"    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f\n"
"};\n"
"struct Deq4P { ulong rows, cols, group_size; int is_nf4, out_dt, has_zeros, pad; };\n"
"kernel void md_dequant_4bit(device const uchar* packed [[buffer(0)]], device const float* scales [[buffer(1)]], device const float* zeros [[buffer(2)]], device void* out [[buffer(3)]], constant Deq4P& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong total = p.rows * p.cols;\n"
"    if (ulong(i) >= total) return;\n"
"    ulong r = ulong(i) / p.cols;\n"
"    ulong c = ulong(i) - r * p.cols;\n"
"    ulong g = c / p.group_size;\n"
"    ulong s_idx = r * (p.cols / p.group_size) + g;\n"
"    uchar bv = packed[r * (p.cols >> 1) + (c >> 1)];\n"
"    uint q = ((c & 1ul) == 0ul) ? uint(bv & 0x0Fu) : uint(bv >> 4);\n"
"    float sc = scales[s_idx];\n"
"    float val = (p.is_nf4 != 0) ? (D_NF4_LUT[q] * sc) : (float(q) * sc + ((p.has_zeros != 0) ? zeros[s_idx] : 0.0f));\n"
"    d_store_f(out, ulong(i), val, p.out_dt);\n"
"}\n"
"static inline float d_fp8_e4m3fn(uchar b) {\n"
"    uint s = (b >> 7) & 1u; uint e = (b >> 3) & 0xFu; uint m = b & 0x7u;\n"
"    float v = 0.0f;\n"
"    if (e == 0u) v = ldexp(float(m), -9);\n"
"    else if (e == 15u && m == 7u) return as_type<float>(0x7FC00000u);\n"
"    else v = ldexp(1.0f + float(m) * 0.125f, int(e) - 7);\n"
"    return s ? -v : v;\n"
"}\n"
"struct MoeP { ulong rows, num_experts, top_k; int renorm, pad; };\n"
"kernel void md_moe_topk_router(device const float* logits [[buffer(0)]], device int* idx [[buffer(1)]], device float* wt [[buffer(2)]], constant MoeP& p [[buffer(3)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    if (ulong(bid) >= p.rows || tid != 0u || p.num_experts == 0ul || p.top_k == 0ul) return;\n"
"    device const float* row = logits + ulong(bid) * p.num_experts;\n"
"    device int* oi = idx + ulong(bid) * p.top_k;\n"
"    device float* ow = wt + ulong(bid) * p.top_k;\n"
"    float mx = -1.0e30f; for (ulong e = 0ul; e < p.num_experts; ++e) mx = max(mx, row[e]);\n"
"    float den = 0.0f; for (ulong e = 0ul; e < p.num_experts; ++e) den += exp(row[e] - mx);\n"
"    float inv_d = (den > 0.0f) ? (1.0f / den) : 0.0f; float psum = 0.0f;\n"
"    for (ulong k = 0ul; k < p.top_k; ++k) {\n"
"        float bv = -1.0e30f; int be = 0;\n"
"        for (ulong e = 0ul; e < p.num_experts; ++e) {\n"
"            bool used = false; for (ulong q = 0ul; q < k; ++q) if (oi[q] == int(e)) { used = true; break; }\n"
"            if (!used && row[e] > bv) { bv = row[e]; be = int(e); }\n"
"        }\n"
"        oi[k] = be; float w = exp(bv - mx) * inv_d; ow[k] = w; psum += w;\n"
"    }\n"
"    if (p.renorm && psum > 1e-12f) { float inv_p = 1.0f / psum; for (ulong k = 0ul; k < p.top_k; ++k) ow[k] *= inv_p; }\n"
"}\n"
"struct Fp8P { ulong n, k; float scale; int add_to_out; };\n"
"kernel void md_fp8_e4m3_gemv(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device float* y [[buffer(2)]], constant Fp8P& p [[buffer(3)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
"    ulong row = ulong(bid) * 4ul + ulong(tid >> 5);\n"
"    if (row >= p.n) return;\n"
"    device const uchar* wr = w + row * p.k;\n"
"    float acc = 0.0f;\n"
"    for (ulong j = ulong(lane); j < p.k; j += 32ul) acc += d_fp8_e4m3fn(wr[j]) * x[j];\n"
"    acc = simd_sum(acc) * p.scale;\n"
"    if (lane == 0u) y[row] = p.add_to_out ? (y[row] + acc) : acc;\n"
"}\n"
"struct SsmP { ulong batch, heads, d_k, d_v; float decay; uint pad; };\n"
"kernel void md_ssm_deltanet_step(device float* state [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device float* out [[buffer(4)]], constant SsmP& p [[buffer(5)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.batch * p.heads) return;\n"
"    device float* s_bh = state + bh * p.d_k * p.d_v;\n"
"    device const float* q_bh = q + bh * p.d_k;\n"
"    device const float* k_bh = k + bh * p.d_k;\n"
"    device const float* v_bh = v + bh * p.d_v;\n"
"    device float* o_bh = out + bh * p.d_v;\n"
"    for (ulong j = ulong(tid); j < p.d_v; j += 128ul) {\n"
"        float sk = 0.0f; for (ulong i = 0ul; i < p.d_k; ++i) sk += (p.decay * s_bh[i * p.d_v + j]) * k_bh[i];\n"
"        float err = v_bh[j] - sk; float o = 0.0f;\n"
"        for (ulong i = 0ul; i < p.d_k; ++i) { float ns = p.decay * s_bh[i * p.d_v + j] + k_bh[i] * err; s_bh[i * p.d_v + j] = ns; o += ns * q_bh[i]; }\n"
"        o_bh[j] = o;\n"
"    }\n"
"}\n"
;

static id<MTLComputePipelineState> mdev_pso(const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [g_mdev_lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "marrow_metal: missing dev_op kernel %s\n", name); return nil; }
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) fprintf(stderr, "marrow_metal: PSO fail %s: %s\n", name, [[err localizedDescription] UTF8String]);
    return pso;
}

static int32_t mdev_ensure_init(void) {
    if (g_mdev_ready) return 0;
    int32_t rc = marrow_metal_init();
    if (rc != 0) return rc;
    NSError *err = nil;
    g_mdev_lib = [g_device newLibraryWithSource:kMarrowDevOpsMsl options:nil error:&err];
    if (!g_mdev_lib) {
        fprintf(stderr, "marrow_metal: dev_ops MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        return -10;
    }
    g_mpso_fill = mdev_pso("md_fill");
    g_mpso_cast = mdev_pso("md_cast");
    g_mpso_copy_contig = mdev_pso("md_copy_contig");
    g_mpso_unary_fwd = mdev_pso("md_unary_fwd");
    g_mpso_unary_bwd = mdev_pso("md_unary_bwd");
    g_mpso_bin_contig = mdev_pso("md_bin_contig");
    g_mpso_bin_bcast = mdev_pso("md_bin_bcast");
    g_mpso_where_contig = mdev_pso("md_where_contig");
    g_mpso_where_bcast = mdev_pso("md_where_bcast");
    g_mpso_gemm_typed = mdev_pso("md_gemm_typed");
    g_mpso_add_row_bias = mdev_pso("md_add_row_bias");
    g_mpso_sum_rows = mdev_pso("md_sum_rows");
    g_mpso_rmsnorm_fwd = mdev_pso("md_rmsnorm_fwd");
    g_mpso_rmsnorm_bwd = mdev_pso("md_rmsnorm_bwd");
    g_mpso_layernorm_fwd = mdev_pso("md_layernorm_fwd");
    g_mpso_layernorm_bwd = mdev_pso("md_layernorm_bwd");
    g_mpso_bn2d_fwd = mdev_pso("md_bn2d_fwd");
    g_mpso_bn2d_bwd = mdev_pso("md_bn2d_bwd");
    g_mpso_gn_fwd = mdev_pso("md_gn_fwd");
    g_mpso_gn_bwd = mdev_pso("md_gn_bwd");
    g_mpso_softmax_axis = mdev_pso("md_softmax_axis");
    g_mpso_softmax_bwd = mdev_pso("md_softmax_bwd");
    g_mpso_ce_ext = mdev_pso("md_ce_ext");
    g_mpso_emb_fwd = mdev_pso("md_emb_fwd");
    g_mpso_emb_bwd = mdev_pso("md_emb_bwd");
    g_mpso_rope = mdev_pso("md_rope");
    g_mpso_sdpa_fwd = mdev_pso("md_sdpa_fwd");
    g_mpso_sdpa_bwd = mdev_pso("md_sdpa_bwd");
    g_mpso_conv2d_fwd = mdev_pso("md_conv2d_fwd");
    g_mpso_conv2d_bwd = mdev_pso("md_conv2d_bwd");
    g_mpso_conv_tr2d_fwd = mdev_pso("md_conv_tr2d_fwd");
    g_mpso_conv_tr2d_bwd = mdev_pso("md_conv_tr2d_bwd");
    g_mpso_add_chan_bias = mdev_pso("md_add_chan_bias");
    g_mpso_sum_nhw = mdev_pso("md_sum_nhw");
    g_mpso_pool2d_fwd = mdev_pso("md_pool2d_fwd");
    g_mpso_pool2d_bwd = mdev_pso("md_pool2d_bwd");
    g_mpso_upsample_fwd = mdev_pso("md_upsample_fwd");
    g_mpso_upsample_bwd = mdev_pso("md_upsample_bwd");
    g_mpso_reduce_axis = mdev_pso("md_reduce_axis");
    g_mpso_cat_slice = mdev_pso("md_cat_slice");
    g_mpso_slice_copy = mdev_pso("md_slice_copy");
    g_mpso_gather = mdev_pso("md_gather");
    g_mpso_index_select = mdev_pso("md_index_select");
    g_mpso_scatter_add = mdev_pso("md_scatter_add");
    g_mpso_topk = mdev_pso("md_topk");
    g_mpso_adamw = mdev_pso("md_adamw");
    g_mpso_sgd = mdev_pso("md_sgd");
    g_mpso_linear_comb = mdev_pso("md_linear_comb");
    g_mpso_norm_sq = mdev_pso("md_norm_sq");
    g_mpso_scale_inv_sqrt = mdev_pso("md_scale_inv_sqrt");
    g_mpso_muon_update = mdev_pso("md_muon_update");
    g_mpso_dequant_4bit = mdev_pso("md_dequant_4bit");
    g_mpso_moe_router = mdev_pso("md_moe_topk_router");
    g_mpso_fp8_gemv = mdev_pso("md_fp8_e4m3_gemv");
    g_mpso_ssm_step = mdev_pso("md_ssm_deltanet_step");
    if (!g_mpso_fill || !g_mpso_gemm_typed || !g_mpso_conv2d_bwd || !g_mpso_sdpa_bwd || !g_mpso_adamw) {
        return -11;
    }
    g_mdev_ready = 1;
    return 0;
}

static id<MTLBuffer> mdev_scratch_ensure(size_t need) {
    if (g_mdev_scratch && [g_mdev_scratch length] >= need) return g_mdev_scratch;
    size_t sz = need < (16u << 20) ? (16u << 20) : ((need * 2u + 4095u) & ~((size_t)4095u));
    g_mdev_scratch = [g_device newBufferWithLength:sz options:MTLResourceStorageModeShared];
    return g_mdev_scratch;
}

static size_t mdev_scratch_alloc(size_t bytes) {
    size_t off = g_mdev_scratch_off;
    size_t sz = (bytes > 0 ? bytes : 16u);
    g_mdev_scratch_off += (sz + 255u) & ~((size_t)255u);
    return off;
}

typedef struct { uint64_t n; int32_t op, dt, dt2; float p0, p1; } MDevScalarP;
typedef struct { uint64_t numel; int64_t rank, off_a, off_b, off_c, shape[8], st_a[8], st_b[8], st_c[8]; } MDevStridedP;
typedef struct { uint64_t batch, m, n, k; int64_t sa, sb, sc; int32_t ta, tb, dt; float alpha, beta; } MDevGemmP;
typedef struct { uint64_t rows, cols; int32_t has_w, has_b, need_dx, need_dw, need_db; float eps; } MDevRowColP;
typedef struct { uint64_t batch, ch, hw, groups; int32_t has_w, has_b, has_rm, training, dt, need_dx, need_dw, need_db; float eps, mom; } MDevNorm4P;
typedef struct { uint64_t outer, dim_size, inner, k; int32_t kind, dt; } MDevAxisP;
typedef struct { uint64_t rows, vocab; int64_t ignore_idx; int32_t need_dl, dt; float ls, lscale, valid_cnt; } MDevCeP;
typedef struct { uint64_t n_ids, dim, vocab; int32_t dt; } MDevEmbP;
typedef struct { uint64_t total_rows, seq_len, head_dim; int64_t pos_off; int32_t bwd, dt; float theta; } MDevRopeP;
typedef struct { uint64_t batch, heads, kvh, sq, sk, hd; int32_t causal, has_mask, write_lse, dt; float scale; int32_t mask_dt; uint64_t sb, sh, si, sj; } MDevSdpaP;

static MDevSdpaP mdev_sdpa_params(const int64_t* ints, uint64_t n, int32_t dtype, float scale, int write_lse) {
    MDevSdpaP p = {
        (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2],
        (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5],
        (int32_t)ints[6], n > 7 ? (int32_t)ints[7] : 0, write_lse, dtype, scale,
        n >= 13 ? (int32_t)ints[8] : dtype, n >= 13 ? (uint64_t)ints[9] : 0,
        n >= 13 ? (uint64_t)ints[10] : 0, n >= 13 ? (uint64_t)ints[11] : (uint64_t)ints[4],
        n >= 13 ? (uint64_t)ints[12] : 1
    };
    return p;
}
typedef struct { uint64_t b, ci, hi, wi, co, ho, wo, kh, kw, groups; int64_t sh, sw, ph, pw, dh, dw; int32_t has_b, need_dx, need_dw, need_db, dt; } MDevConvP;
typedef struct { int32_t kind, dt, ac, pad; uint64_t b, ch, hi, wi, ho, wo, kh, kw; int64_t sh, sw, ph, pw; } MDevPoolP;
typedef struct { uint64_t outer, d0, d1, off, inner; int64_t start, step; int32_t mode, dt; } MDevCopySliceP;
typedef struct { uint64_t n; int32_t dt, f0, f1; float a, b, c, d, e, f, g; } MDevOptP;

static id<MTLBuffer> mdev_buf_or_zero(uint64_t h) {
    id<MTLBuffer> b = mt_buf(h);
    if (b) return b;
    return mdev_scratch_ensure(1024u);
}

static void mdev_cast_buf(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst, size_t doff, uint64_t n, int32_t s_dt, int32_t d_dt) {
    if (n == 0) return;
    MDevScalarP p = { n, 0, s_dt, d_dt, 0.0f, 0.0f };
    [e setBuffer:src offset:soff atIndex:0];
    [e setBuffer:dst offset:doff atIndex:1];
    [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mpso_cast, n);
}

static void mdev_zero_f32(id<MTLComputeCommandEncoder> e, id<MTLBuffer> dst, size_t doff, uint64_t n) {
    if (n == 0) return;
    MDevScalarP p = { n, 0, 0, 0, 0.0f, 0.0f };
    [e setBuffer:dst offset:doff atIndex:0];
    [e setBytes:&p length:sizeof(p) atIndex:1];
    mt_disp_1d(e, g_mpso_fill, n);
}

static void mdev_disp_tg(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pso, uint64_t n_groups) {
    if (n_groups == 0 || !pso) return;
    [e setComputePipelineState:pso];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void mdev_mps_gemm_offset(
    id<MTLBuffer> buf_a, NSUInteger off_a,
    id<MTLBuffer> buf_b, NSUInteger off_b,
    id<MTLBuffer> buf_c, NSUInteger off_c,
    int32_t ta, int32_t tb, uint64_t m, uint64_t n, uint64_t k,
    float alpha, float beta, int32_t is_f16
) {
    MtGemmCacheEntry *ge = mt_get_gemm_entry(ta, tb, m, n, k, alpha, beta, is_f16);
    if (!ge) return;
    MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a offset:off_a descriptor:(__bridge MPSMatrixDescriptor *)ge->da];
    MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b offset:off_b descriptor:(__bridge MPSMatrixDescriptor *)ge->db];
    MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c offset:off_c descriptor:(__bridge MPSMatrixDescriptor *)ge->dc];
    [(__bridge MPSMatrixMultiplication *)ge->mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
}

static id<MTLBuffer> mdev_ensure_cb(void) {
    if (!g_mt_cb) g_mt_cb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
    return nil;
}

int32_t marrow_metal_dev_sync(void) {
    return mt_flush_cb();
}

int32_t marrow_metal_dev_exec(
    int32_t op_id, int32_t dtype_code,
    const uint64_t *ptrs, uint64_t n_ptrs,
    const int64_t *ints, uint64_t n_ints,
    const float *floats, uint64_t n_floats
) {
    @autoreleasepool {
        int32_t rc = mdev_ensure_init();
        if (rc != 0) return rc;
        mdev_ensure_cb();
        g_mdev_scratch_off = 0;
        (void)n_ptrs; (void)n_ints; (void)n_floats;

        switch (op_id) {
            case 1: { /* FILL */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevScalarP p = { (uint64_t)ints[0], 0, dtype_code, 0, floats[0], 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBytes:&p length:sizeof(p) atIndex:1];
                mt_disp_1d(e, g_mpso_fill, p.n);
                return 0;
            }
            case 2: { /* CAST */
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_cast_buf(e, mt_buf(ptrs[0]), 0, mt_buf(ptrs[1]), 0, (uint64_t)ints[0], (int32_t)ints[1], (int32_t)ints[2]);
                return 0;
            }
            case 3: { /* COPY_CONTIGUOUS */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevStridedP p; memset(&p, 0, sizeof(p));
                p.numel = (uint64_t)ints[0]; p.rank = ints[1]; p.off_a = ints[2];
                for (int d = 0; d < 8; ++d) p.shape[d] = ints[3 + d];
                for (int d = 0; d < 8; ++d) p.st_a[d] = ints[11 + d];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                [e setBytes:&dtype_code length:4 atIndex:3];
                mt_disp_1d(e, g_mpso_copy_contig, p.numel);
                return 0;
            }
            case 4: { /* UNARY */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevScalarP p = { (uint64_t)ints[1], (int32_t)ints[0], dtype_code, 0, n_floats > 0 ? floats[0] : 0.0f, n_floats > 1 ? floats[1] : 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_unary_fwd, p.n);
                return 0;
            }
            case 5: { /* UNARY_BWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                int32_t flags = (ptrs[1] ? 1 : 0) | (ptrs[2] ? 2 : 0);
                MDevScalarP p = { (uint64_t)ints[1], (int32_t)ints[0], dtype_code, flags, n_floats > 0 ? floats[0] : 0.0f, n_floats > 1 ? floats[1] : 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBytes:&p length:sizeof(p) atIndex:4];
                mt_disp_1d(e, g_mpso_unary_bwd, p.n);
                return 0;
            }
            case 6: { /* BINARY */
                id<MTLComputeCommandEncoder> e = mt_enc();
                uint64_t n = (uint64_t)ints[1];
                int32_t sub = (int32_t)ints[0];
                if (ints[2] == 0) {
                    MDevScalarP p = { n, sub, dtype_code, 0, 0.0f, 0.0f };
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                    [e setBytes:&p length:sizeof(p) atIndex:3];
                    mt_disp_1d(e, g_mpso_bin_contig, n);
                } else {
                    MDevStridedP p; memset(&p, 0, sizeof(p));
                    p.numel = n; p.rank = ints[2]; p.off_a = ints[3]; p.off_b = ints[4];
                    for (int d = 0; d < 8; ++d) p.shape[d] = ints[5 + d];
                    for (int d = 0; d < 8; ++d) p.st_a[d] = ints[13 + d];
                    for (int d = 0; d < 8; ++d) p.st_b[d] = ints[21 + d];
                    int32_t opdt[2] = { sub, dtype_code };
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                    [e setBytes:&p length:sizeof(p) atIndex:3];
                    [e setBytes:opdt length:sizeof(opdt) atIndex:4];
                    mt_disp_1d(e, g_mpso_bin_bcast, n);
                }
                return 0;
            }
            case 7: { /* WHERE */
                id<MTLComputeCommandEncoder> e = mt_enc();
                uint64_t n = (uint64_t)ints[0];
                int32_t cdt = (int32_t)ints[1];
                if (ints[2] == 0) {
                    MDevScalarP p = { n, 0, dtype_code, cdt, 0.0f, 0.0f };
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                    [e setBytes:&p length:sizeof(p) atIndex:4];
                    mt_disp_1d(e, g_mpso_where_contig, n);
                } else {
                    MDevStridedP p; memset(&p, 0, sizeof(p));
                    p.numel = n; p.rank = ints[2];
                    for (int d = 0; d < 8; ++d) p.shape[d] = ints[3 + d];
                    for (int d = 0; d < 8; ++d) p.st_c[d] = ints[11 + d];
                    for (int d = 0; d < 8; ++d) p.st_a[d] = ints[19 + d];
                    for (int d = 0; d < 8; ++d) p.st_b[d] = ints[27 + d];
                    int32_t dts[2] = { cdt, dtype_code };
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                    [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                    [e setBytes:&p length:sizeof(p) atIndex:4];
                    [e setBytes:dts length:sizeof(dts) atIndex:5];
                    mt_disp_1d(e, g_mpso_where_bcast, n);
                }
                return 0;
            }
            case 8: /* GEMM */
            case 9: { /* BMM */
                int64_t batch = (op_id == 9) ? ints[0] : 1;
                int32_t ta = (int32_t)((op_id == 9) ? ints[1] : ints[0]);
                int32_t tb = (int32_t)((op_id == 9) ? ints[2] : ints[1]);
                uint64_t m = (uint64_t)((op_id == 9) ? ints[3] : ints[2]);
                uint64_t n = (uint64_t)((op_id == 9) ? ints[4] : ints[3]);
                uint64_t k = (uint64_t)((op_id == 9) ? ints[5] : ints[4]);
                int64_t sa = (op_id == 9) ? ints[6] : 0;
                int64_t sb = (op_id == 9) ? ints[7] : 0;
                int64_t sc = (op_id == 9) ? ints[8] : 0;
                float alpha = n_floats > 0 ? floats[0] : 1.0f;
                float beta = n_floats > 1 ? floats[1] : 0.0f;
                if (op_id == 9 && (dtype_code == 0 || dtype_code == 1) && m * n * k >= 4096ULL) {
                    mt_end_enc();
                    int32_t is_f16 = (dtype_code == 1) ? 1 : 0;
                    NSUInteger esz = is_f16 ? 2u : 4u;
                    id<MTLBuffer> ba = mt_buf(ptrs[0]), bb = mt_buf(ptrs[1]), bc = mt_buf(ptrs[2]);
                    for (int64_t bi = 0; bi < batch; ++bi) {
                        mdev_mps_gemm_offset(ba, (NSUInteger)(bi * sa) * esz, bb, (NSUInteger)(bi * sb) * esz, bc, (NSUInteger)(bi * sc) * esz, ta, tb, m, n, k, alpha, beta, is_f16);
                    }
                    return 0;
                }
                if (op_id == 8 && (dtype_code == 0 || dtype_code == 1)) {
                    mt_end_enc();
                    int32_t is_f16 = (dtype_code == 1) ? 1 : 0;
                    NSUInteger ar = ta ? (NSUInteger)k : (NSUInteger)m;
                    NSUInteger ac = ta ? (NSUInteger)m : (NSUInteger)k;
                    NSUInteger br = tb ? (NSUInteger)n : (NSUInteger)k;
                    NSUInteger bc = tb ? (NSUInteger)k : (NSUInteger)n;
                    MtGemmCacheEntry *ge = mt_get_gemm_entry(ta, tb, m, n, k, alpha, beta, is_f16);
                    if (ge) {
                        MPSMatrix *ma = mt_get_cached_mat(mt_buf(ptrs[0]), ar, ac, is_f16, (__bridge MPSMatrixDescriptor *)ge->da);
                        MPSMatrix *mb = mt_get_cached_mat(mt_buf(ptrs[1]), br, bc, is_f16, (__bridge MPSMatrixDescriptor *)ge->db);
                        MPSMatrix *mc = mt_get_cached_mat(mt_buf(ptrs[2]), (NSUInteger)m, (NSUInteger)n, is_f16, (__bridge MPSMatrixDescriptor *)ge->dc);
                        [(__bridge MPSMatrixMultiplication *)ge->mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
                        return 0;
                    }
                }
                if (dtype_code == 2 && m * n * k >= 65536ULL) {
                    /* Fast path: upcast BF16 to F32 scratch, run MPS, downcast */
                    uint64_t na = (uint64_t)batch * m * k, nb = (uint64_t)batch * k * n, nc = (uint64_t)batch * m * n;
                    if (batch == 1) {
                        id<MTLBuffer> sc_buf = mdev_scratch_ensure((na + nb + nc) * 4u + 1024u);
                        size_t oa = mdev_scratch_alloc(na * 4u);
                        size_t ob = mdev_scratch_alloc(nb * 4u);
                        size_t oc = mdev_scratch_alloc(nc * 4u);
                        id<MTLComputeCommandEncoder> e = mt_enc();
                        mdev_cast_buf(e, mt_buf(ptrs[0]), 0, sc_buf, oa, na, 2, 0);
                        mdev_cast_buf(e, mt_buf(ptrs[1]), 0, sc_buf, ob, nb, 2, 0);
                        if (beta != 0.0f) mdev_cast_buf(e, mt_buf(ptrs[2]), 0, sc_buf, oc, nc, 2, 0);
                        mt_end_enc();
                        NSUInteger ar = ta ? (NSUInteger)k : (NSUInteger)m;
                        NSUInteger ac = ta ? (NSUInteger)m : (NSUInteger)k;
                        NSUInteger br = tb ? (NSUInteger)n : (NSUInteger)k;
                        NSUInteger bc = tb ? (NSUInteger)k : (NSUInteger)n;
                        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:ar columns:ac rowBytes:ac * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:br columns:bc rowBytes:bc * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:sc_buf offset:oa descriptor:da];
                        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:sc_buf offset:ob descriptor:db];
                        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:sc_buf offset:oc descriptor:dc];
                        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_device transposeLeft:(ta!=0) transposeRight:(tb!=0) resultRows:(NSUInteger)m resultColumns:(NSUInteger)n interiorColumns:(NSUInteger)k alpha:alpha beta:beta];
                        [mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
                        id<MTLComputeCommandEncoder> e2 = mt_enc();
                        mdev_cast_buf(e2, sc_buf, oc, mt_buf(ptrs[2]), 0, nc, 0, 2);
                        return 0;
                    }
                }
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevGemmP p = { (uint64_t)batch, m, n, k, sa, sb, sc, ta, tb, dtype_code, alpha, beta };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_gemm_typed, (uint64_t)batch * m * n);
                return 0;
            }
            case 10: { /* ADD_ROW_BIAS */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevRowColP p = { (uint64_t)ints[0], (uint64_t)ints[1], dtype_code, 0, 0, 0, 0, 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_add_row_bias, p.rows * p.cols);
                return 0;
            }
            case 11: { /* SUM_ROWS */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevRowColP p = { (uint64_t)ints[0], (uint64_t)ints[1], dtype_code, 0, 0, 0, 0, 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_sum_rows, p.cols);
                return 0;
            }
            case 12: { /* RMSNORM_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevRowColP p = { (uint64_t)ints[0], (uint64_t)ints[1], (int32_t)ints[2], 0, dtype_code, ptrs[3] ? 1 : 0, 0, floats[0] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mdev_buf_or_zero(ptrs[3]) offset:0 atIndex:3];
                [e setBytes:&p length:sizeof(p) atIndex:4];
                mdev_disp_tg(e, g_mpso_rmsnorm_fwd, p.rows);
                return 0;
            }
            case 13: { /* RMSNORM_BWD */
                uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
                float eps = n_floats > 0 ? floats[0] : 1e-5f;
                size_t rs_need = ptrs[3] ? 0u : ((rows * 4u + 255u) & ~((size_t)255u));
                size_t tmp_y_need = ptrs[3] ? 0u : ((rows * cols * 4u + 255u) & ~((size_t)255u));
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(cols * 4u + rs_need + tmp_y_need + 512u);
                size_t od = mdev_scratch_alloc(cols * 4u);
                id<MTLBuffer> rs_buf = mt_buf(ptrs[3]);
                size_t rs_off = 0u;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (!rs_buf) {
                    rs_buf = sc_buf;
                    rs_off = mdev_scratch_alloc(rows * 4u);
                    size_t ty_off = mdev_scratch_alloc(rows * cols * 4u);
                    MDevRowColP fp = { rows, cols, (int32_t)ints[2], 0, dtype_code, 1, 0, eps };
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:0];
                    [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:1];
                    [e setBuffer:sc_buf offset:ty_off atIndex:2];
                    [e setBuffer:rs_buf offset:rs_off atIndex:3];
                    [e setBytes:&fp length:sizeof(fp) atIndex:4];
                    mdev_disp_tg(e, g_mpso_rmsnorm_fwd, rows);
                }
                mdev_zero_f32(e, sc_buf, od, cols);
                MDevRowColP p = { rows, cols, (int32_t)ints[2], dtype_code, (int32_t)ints[3], (int32_t)ints[4], 0, eps };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:rs_buf offset:rs_off atIndex:3];
                [e setBuffer:mdev_buf_or_zero(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:sc_buf offset:od atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                mt_disp_1d(e, g_mpso_rmsnorm_bwd, rows);
                if (ints[4] && ptrs[5]) mdev_cast_buf(e, sc_buf, od, mt_buf(ptrs[5]), 0, cols, 0, dtype_code);
                return 0;
            }
            case 14: { /* LAYERNORM_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevRowColP p = { (uint64_t)ints[0], (uint64_t)ints[1], (int32_t)ints[2], (int32_t)ints[3], dtype_code, (ptrs[4] && ptrs[5]) ? 1 : 0, 0, floats[0] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mdev_buf_or_zero(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mdev_buf_or_zero(ptrs[5]) offset:0 atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                mdev_disp_tg(e, g_mpso_layernorm_fwd, p.rows);
                return 0;
            }
            case 15: { /* LAYERNORM_BWD */
                uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1];
                float eps = n_floats > 0 ? floats[0] : 1e-5f;
                int need_stats = (!ptrs[3] || !ptrs[4]);
                size_t extra_stats = need_stats ? (((rows * 8u + 512u) + (rows * cols * 4u + 255u)) & ~((size_t)255u)) : 0u;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(cols * 8u + extra_stats + 1024u);
                size_t odw = mdev_scratch_alloc(cols * 4u), odb = mdev_scratch_alloc(cols * 4u);
                id<MTLBuffer> m_buf = mt_buf(ptrs[3]), r_buf = mt_buf(ptrs[4]);
                size_t m_off = 0u, r_off = 0u;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (need_stats) {
                    m_buf = sc_buf; r_buf = sc_buf;
                    m_off = mdev_scratch_alloc(rows * 4u);
                    r_off = mdev_scratch_alloc(rows * 4u);
                    size_t ty_off = mdev_scratch_alloc(rows * cols * 4u);
                    MDevRowColP fp = { rows, cols, 0, 0, dtype_code, 1, 0, eps };
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:0];
                    [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:1];
                    [e setBuffer:mdev_buf_or_zero(0) offset:0 atIndex:2];
                    [e setBuffer:sc_buf offset:ty_off atIndex:3];
                    [e setBuffer:m_buf offset:m_off atIndex:4];
                    [e setBuffer:r_buf offset:r_off atIndex:5];
                    [e setBytes:&fp length:sizeof(fp) atIndex:6];
                    mdev_disp_tg(e, g_mpso_layernorm_fwd, rows);
                }
                mdev_zero_f32(e, sc_buf, odw, cols); mdev_zero_f32(e, sc_buf, odb, cols);
                MDevRowColP p = { rows, cols, (int32_t)ints[2], dtype_code, (int32_t)ints[3], (int32_t)ints[4], (int32_t)ints[5], eps };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:m_buf offset:m_off atIndex:3];
                [e setBuffer:r_buf offset:r_off atIndex:4];
                [e setBuffer:mdev_buf_or_zero(ptrs[5]) offset:0 atIndex:5];
                [e setBuffer:sc_buf offset:odw atIndex:6];
                [e setBuffer:sc_buf offset:odb atIndex:7];
                [e setBytes:&p length:sizeof(p) atIndex:8];
                mt_disp_1d(e, g_mpso_layernorm_bwd, rows);
                if (ints[4] && ptrs[6]) mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[6]), 0, cols, 0, dtype_code);
                if (ints[5] && ptrs[7]) mdev_cast_buf(e, sc_buf, odb, mt_buf(ptrs[7]), 0, cols, 0, dtype_code);
                return 0;
            }
            case 16: { /* BATCHNORM2D_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevNorm4P p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], 1, (int32_t)ints[3], (int32_t)ints[4], (int32_t)ints[5], (int32_t)ints[6], dtype_code, 0, (ptrs[6]&&ptrs[7])?1:0, 0, floats[0], n_floats>1?floats[1]:0.1f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mdev_buf_or_zero(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mdev_buf_or_zero(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:5];
                [e setBuffer:mdev_buf_or_zero(ptrs[6]) offset:0 atIndex:6];
                [e setBuffer:mdev_buf_or_zero(ptrs[7]) offset:0 atIndex:7];
                [e setBytes:&p length:sizeof(p) atIndex:8];
                mt_disp_1d(e, g_mpso_bn2d_fwd, p.ch);
                return 0;
            }
            case 17: { /* BATCHNORM2D_BWD */
                uint64_t ch = (uint64_t)ints[1];
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(ch * 8u + 512u);
                size_t odw = mdev_scratch_alloc(ch * 4u), odb = mdev_scratch_alloc(ch * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevNorm4P p = { (uint64_t)ints[0], ch, (uint64_t)ints[2], 1, (int32_t)ints[3], 0, 0, 0, dtype_code, (int32_t)ints[4], (int32_t)ints[5], (int32_t)ints[6], 0.0f, 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mdev_buf_or_zero(ptrs[5]) offset:0 atIndex:5];
                [e setBuffer:sc_buf offset:odw atIndex:6];
                [e setBuffer:sc_buf offset:odb atIndex:7];
                [e setBytes:&p length:sizeof(p) atIndex:8];
                mt_disp_1d(e, g_mpso_bn2d_bwd, ch);
                if (ints[5] && ptrs[6]) mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[6]), 0, ch, 0, dtype_code);
                if (ints[6] && ptrs[7]) mdev_cast_buf(e, sc_buf, odb, mt_buf(ptrs[7]), 0, ch, 0, dtype_code);
                return 0;
            }
            case 18: { /* GROUPNORM_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevNorm4P p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (int32_t)ints[4], (int32_t)ints[5], 0, 0, dtype_code, 0, 0, 0, floats[0], 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                mt_disp_1d(e, g_mpso_gn_fwd, p.batch * p.groups);
                return 0;
            }
            case 19: { /* GROUPNORM_BWD */
                uint64_t ch = (uint64_t)ints[1];
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(ch * 8u + 512u);
                size_t odw = mdev_scratch_alloc(ch * 4u), odb = mdev_scratch_alloc(ch * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, odw, ch); mdev_zero_f32(e, sc_buf, odb, ch);
                MDevNorm4P p = { (uint64_t)ints[0], ch, (uint64_t)ints[2], (uint64_t)ints[3], (int32_t)ints[4], 0, 0, 0, dtype_code, (int32_t)ints[5], (int32_t)ints[6], (int32_t)ints[7], 0.0f, 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mdev_buf_or_zero(ptrs[5]) offset:0 atIndex:5];
                [e setBuffer:sc_buf offset:odw atIndex:6];
                [e setBuffer:sc_buf offset:odb atIndex:7];
                [e setBytes:&p length:sizeof(p) atIndex:8];
                mt_disp_1d(e, g_mpso_gn_bwd, p.batch * p.groups);
                if (ints[6] && ptrs[6]) mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[6]), 0, ch, 0, dtype_code);
                if (ints[7] && ptrs[7]) mdev_cast_buf(e, sc_buf, odb, mt_buf(ptrs[7]), 0, ch, 0, dtype_code);
                return 0;
            }
            case 20:
            case 22: { /* SOFTMAX_FWD / LOG_SOFTMAX_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevAxisP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], 0, op_id == 22 ? 1 : 0, dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mdev_disp_tg(e, g_mpso_softmax_axis, p.outer * p.inner);
                return 0;
            }
            case 21: { /* SOFTMAX_BWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevAxisP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], 0, 0, dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_softmax_bwd, p.outer * p.inner);
                return 0;
            }
            case 23: { /* CROSS_ENTROPY_FWD_BWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, mt_buf(ptrs[3]), 0, 1u);
                uint64_t rows = (uint64_t)ints[0];
                MDevCeP p = { rows, (uint64_t)ints[1], ints[2], (int32_t)ints[3], dtype_code, n_floats>0?floats[0]:0.0f, n_floats>1?floats[1]:1.0f, n_floats>2?floats[2]:(float)rows };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBytes:&p length:sizeof(p) atIndex:4];
                mdev_disp_tg(e, g_mpso_ce_ext, rows);
                return 0;
            }
            case 24: { /* EMBEDDING_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevEmbP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_emb_fwd, p.n_ids * p.dim);
                return 0;
            }
            case 25: { /* EMBEDDING_BWD */
                uint64_t n_ids = (uint64_t)ints[0], dim = (uint64_t)ints[1], vocab = (uint64_t)ints[2];
                uint64_t wn = vocab * dim;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(wn * 4u + 256u);
                size_t odw = mdev_scratch_alloc(wn * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, odw, wn);
                MDevEmbP p = { n_ids, dim, vocab, dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:sc_buf offset:odw atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_emb_bwd, n_ids * dim);
                mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[2]), 0, wn, 0, dtype_code);
                return 0;
            }
            case 26:
            case 27: { /* ROPE_FWD / ROPE_BWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevRopeP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], ints[3], op_id == 27 ? 1 : 0, dtype_code, floats[0] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_rope, p.total_rows * (p.head_dim >> 1));
                return 0;
            }
            case 28: { /* SDPA_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevSdpaP p = mdev_sdpa_params(ints, n_ints, dtype_code, floats[0], ptrs[5] ? 1 : 0);
                id<MTLBuffer> lse_b = ptrs[5] ? mt_buf(ptrs[5]) : mdev_scratch_ensure(p.batch * p.heads * p.sq * 4u + 256u);
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mdev_buf_or_zero(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:lse_b offset:0 atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                mt_disp_1d(e, g_mpso_sdpa_fwd, p.batch * p.heads * p.sq);
                return 0;
            }
            case 29: { /* SDPA_BWD */
                MDevSdpaP p = mdev_sdpa_params(ints, n_ints, dtype_code, floats[0], 1);
                if (p.has_mask && n_ptrs < 10) return -1;
                uint64_t b=(uint64_t)ints[0], h=(uint64_t)ints[1], kvh=(uint64_t)ints[2], sq=(uint64_t)ints[3], sk=(uint64_t)ints[4], hd=(uint64_t)ints[5];
                uint64_t qn = b*h*sq*hd, kvn = b*kvh*sk*hd;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure((qn + kvn * 2u) * 4u + 1024u);
                size_t odq = mdev_scratch_alloc(qn * 4u), odk = mdev_scratch_alloc(kvn * 4u), odv = mdev_scratch_alloc(kvn * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, odk, kvn); mdev_zero_f32(e, sc_buf, odv, kvn);
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:5];
                [e setBuffer:sc_buf offset:odq atIndex:6];
                [e setBuffer:sc_buf offset:odk atIndex:7];
                [e setBuffer:sc_buf offset:odv atIndex:8];
                [e setBytes:&p length:sizeof(p) atIndex:9];
                [e setBuffer:mdev_buf_or_zero(p.has_mask ? ptrs[9] : 0) offset:0 atIndex:10];
                mt_disp_1d(e, g_mpso_sdpa_bwd, b * h * sq);
                if (ptrs[6]) mdev_cast_buf(e, sc_buf, odq, mt_buf(ptrs[6]), 0, qn, 0, dtype_code);
                if (ptrs[7]) mdev_cast_buf(e, sc_buf, odk, mt_buf(ptrs[7]), 0, kvn, 0, dtype_code);
                if (ptrs[8]) mdev_cast_buf(e, sc_buf, odv, mt_buf(ptrs[8]), 0, kvn, 0, dtype_code);
                return 0;
            }
            case 30: { /* CONV2D_FWD */
                uint64_t b=(uint64_t)ints[0], ci=(uint64_t)ints[1], hi=(uint64_t)ints[2], wi=(uint64_t)ints[3], co=(uint64_t)ints[4], kh=(uint64_t)ints[5], kw=(uint64_t)ints[6];
                int64_t sh=ints[7], sw=ints[8], ph=ints[9], pw=ints[10], dh=ints[11], dw=ints[12];
                uint64_t ho = (uint64_t)(((int64_t)hi + 2*ph - dh*((int64_t)kh-1) - 1)/sh + 1);
                uint64_t wo = (uint64_t)(((int64_t)wi + 2*pw - dw*((int64_t)kw-1) - 1)/sw + 1);
                MDevConvP p = { b, ci, hi, wi, co, ho, wo, kh, kw, (uint64_t)ints[13], sh, sw, ph, pw, dh, dw, (int32_t)ints[14], 0, 0, 0, dtype_code };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBytes:&p length:sizeof(p) atIndex:4];
                mt_disp_1d(e, g_mpso_conv2d_fwd, b * co * ho * wo);
                return 0;
            }
            case 31: { /* CONV2D_BWD */
                uint64_t b=(uint64_t)ints[0], ci=(uint64_t)ints[1], hi=(uint64_t)ints[2], wi=(uint64_t)ints[3], co=(uint64_t)ints[4], kh=(uint64_t)ints[5], kw=(uint64_t)ints[6];
                int64_t sh=ints[7], sw=ints[8], ph=ints[9], pw=ints[10], dh=ints[11], dw=ints[12];
                uint64_t gr=(uint64_t)ints[13];
                uint64_t ho = (uint64_t)(((int64_t)hi + 2*ph - dh*((int64_t)kh-1) - 1)/sh + 1);
                uint64_t wo = (uint64_t)(((int64_t)wi + 2*pw - dw*((int64_t)kw-1) - 1)/sw + 1);
                uint64_t xn=b*ci*hi*wi, wn=co*(ci/gr)*kh*kw;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure((xn + wn + co) * 4u + 1024u);
                size_t odx=mdev_scratch_alloc(xn*4u), odw=mdev_scratch_alloc(wn*4u), odb=mdev_scratch_alloc(co*4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (ints[14]) mdev_zero_f32(e, sc_buf, odx, xn);
                if (ints[15]) mdev_zero_f32(e, sc_buf, odw, wn);
                if (ints[16]) mdev_zero_f32(e, sc_buf, odb, co);
                MDevConvP p = { b, ci, hi, wi, co, ho, wo, kh, kw, gr, sh, sw, ph, pw, dh, dw, 0, (int32_t)ints[14], (int32_t)ints[15], (int32_t)ints[16], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:sc_buf offset:odx atIndex:3];
                [e setBuffer:sc_buf offset:odw atIndex:4];
                [e setBuffer:sc_buf offset:odb atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                mt_disp_1d(e, g_mpso_conv2d_bwd, b * co * ho * wo);
                if (ints[14] && ptrs[3]) mdev_cast_buf(e, sc_buf, odx, mt_buf(ptrs[3]), 0, xn, 0, dtype_code);
                if (ints[15] && ptrs[4]) mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[4]), 0, wn, 0, dtype_code);
                if (ints[16] && ptrs[5]) mdev_cast_buf(e, sc_buf, odb, mt_buf(ptrs[5]), 0, co, 0, dtype_code);
                return 0;
            }
            case 32: { /* CONV_TRANSPOSE2D_FWD */
                uint64_t b=(uint64_t)ints[0], ci=(uint64_t)ints[1], hi=(uint64_t)ints[2], wi=(uint64_t)ints[3], co=(uint64_t)ints[4], kh=(uint64_t)ints[5], kw=(uint64_t)ints[6];
                int64_t sh=ints[7], sw=ints[8], ph=ints[9], pw=ints[10], dh=ints[11], dw=ints[12];
                uint64_t ho = n_ints >= 17 ? (uint64_t)ints[15] : (uint64_t)(((int64_t)hi-1)*sh - 2*ph + dh*((int64_t)kh-1) + 1);
                uint64_t wo = n_ints >= 17 ? (uint64_t)ints[16] : (uint64_t)(((int64_t)wi-1)*sw - 2*pw + dw*((int64_t)kw-1) + 1);
                uint64_t yn = b*co*ho*wo;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(yn * 4u + 256u);
                size_t oy = mdev_scratch_alloc(yn * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, oy, yn);
                MDevConvP p = { b, ci, hi, wi, co, ho, wo, kh, kw, (uint64_t)ints[13], sh, sw, ph, pw, dh, dw, (int32_t)ints[14], 0, 0, 0, dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:sc_buf offset:oy atIndex:3];
                [e setBytes:&p length:sizeof(p) atIndex:4];
                mt_disp_1d(e, g_mpso_conv_tr2d_fwd, b * ci * hi * wi);
                if (ints[14] && ptrs[2]) {
                    [e setBuffer:sc_buf offset:oy atIndex:0];
                    [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:1];
                    [e setBytes:&p length:sizeof(p) atIndex:2];
                    mt_disp_1d(e, g_mpso_add_chan_bias, yn);
                }
                mdev_cast_buf(e, sc_buf, oy, mt_buf(ptrs[3]), 0, yn, 0, dtype_code);
                return 0;
            }
            case 33: { /* CONV_TRANSPOSE2D_BWD */
                uint64_t b=(uint64_t)ints[0], ci=(uint64_t)ints[1], hi=(uint64_t)ints[2], wi=(uint64_t)ints[3], co=(uint64_t)ints[4], kh=(uint64_t)ints[5], kw=(uint64_t)ints[6];
                int64_t sh=ints[7], sw=ints[8], ph=ints[9], pw=ints[10], dh=ints[11], dw=ints[12];
                uint64_t gr=(uint64_t)ints[13];
                uint64_t ho = n_ints >= 19 ? (uint64_t)ints[17] : (uint64_t)(((int64_t)hi-1)*sh - 2*ph + dh*((int64_t)kh-1) + 1);
                uint64_t wo = n_ints >= 19 ? (uint64_t)ints[18] : (uint64_t)(((int64_t)wi-1)*sw - 2*pw + dw*((int64_t)kw-1) + 1);
                uint64_t xn=b*ci*hi*wi, wn=ci*(co/gr)*kh*kw;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure((xn + wn + co) * 4u + 1024u);
                size_t odx=mdev_scratch_alloc(xn*4u), odw=mdev_scratch_alloc(wn*4u), odb=mdev_scratch_alloc(co*4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (ints[15]) mdev_zero_f32(e, sc_buf, odw, wn);
                MDevConvP p = { b, ci, hi, wi, co, ho, wo, kh, kw, gr, sh, sw, ph, pw, dh, dw, 0, (int32_t)ints[14], (int32_t)ints[15], (int32_t)ints[16], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:sc_buf offset:odx atIndex:3];
                [e setBuffer:sc_buf offset:odw atIndex:4];
                [e setBuffer:sc_buf offset:odb atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                mt_disp_1d(e, g_mpso_conv_tr2d_bwd, xn);
                if (ints[16] && ptrs[5]) {
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:sc_buf offset:odb atIndex:1];
                    [e setBytes:&p length:sizeof(p) atIndex:2];
                    mt_disp_1d(e, g_mpso_sum_nhw, co);
                    mdev_cast_buf(e, sc_buf, odb, mt_buf(ptrs[5]), 0, co, 0, dtype_code);
                }
                if (ints[14] && ptrs[3]) mdev_cast_buf(e, sc_buf, odx, mt_buf(ptrs[3]), 0, xn, 0, dtype_code);
                if (ints[15] && ptrs[4]) mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[4]), 0, wn, 0, dtype_code);
                return 0;
            }
            case 34: { /* POOL2D_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevPoolP p = { (int32_t)ints[0], dtype_code, 0, 0, (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5], (uint64_t)ints[6], (uint64_t)ints[7], (uint64_t)ints[8], ints[9], ints[10], ints[11], ints[12] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_pool2d_fwd, p.b * p.ch * p.ho * p.wo);
                return 0;
            }
            case 35: { /* POOL2D_BWD */
                uint64_t xn=(uint64_t)ints[1]*(uint64_t)ints[2]*(uint64_t)ints[3]*(uint64_t)ints[4];
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(xn * 4u + 256u);
                size_t odx = mdev_scratch_alloc(xn * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, odx, xn);
                MDevPoolP p = { (int32_t)ints[0], dtype_code, 0, 0, (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5], (uint64_t)ints[6], (uint64_t)ints[7], (uint64_t)ints[8], ints[9], ints[10], ints[11], ints[12] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:sc_buf offset:odx atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_pool2d_bwd, p.b * p.ch * p.ho * p.wo);
                mdev_cast_buf(e, sc_buf, odx, mt_buf(ptrs[2]), 0, xn, 0, dtype_code);
                return 0;
            }
            case 36: { /* UPSAMPLE2D_FWD */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevPoolP p = { (int32_t)ints[0], dtype_code, (int32_t)ints[7], 0, (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5], (uint64_t)ints[6], 0, 0, 0, 0, 0, 0 };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_upsample_fwd, p.b * p.ch * p.ho * p.wo);
                return 0;
            }
            case 37: { /* UPSAMPLE2D_BWD */
                uint64_t xn=(uint64_t)ints[1]*(uint64_t)ints[2]*(uint64_t)ints[3]*(uint64_t)ints[4];
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(xn * 4u + 256u);
                size_t odx = mdev_scratch_alloc(xn * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, odx, xn);
                MDevPoolP p = { (int32_t)ints[0], dtype_code, (int32_t)ints[7], 0, (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5], (uint64_t)ints[6], 0, 0, 0, 0, 0, 0 };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:sc_buf offset:odx atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_upsample_bwd, p.b * p.ch * p.ho * p.wo);
                mdev_cast_buf(e, sc_buf, odx, mt_buf(ptrs[1]), 0, xn, 0, dtype_code);
                return 0;
            }
            case 38: { /* REDUCE_AXIS */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevAxisP p = { (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], 0, (int32_t)ints[0], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mdev_buf_or_zero(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mdev_disp_tg(e, g_mpso_reduce_axis, p.outer * p.inner);
                return 0;
            }
            case 39: { /* CAT */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevCopySliceP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (uint64_t)ints[4], 0, 1, 0, dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_cat_slice, p.outer * p.d0 * p.inner);
                return 0;
            }
            case 40: { /* SLICE_COPY */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevCopySliceP p = { (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], 0, (uint64_t)ints[6], ints[4], ints[5], (int32_t)ints[0], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&p length:sizeof(p) atIndex:2];
                mt_disp_1d(e, g_mpso_slice_copy, p.outer * p.d1 * p.inner);
                return 0;
            }
            case 41: /* GATHER */
            case 42: { /* INDEX_SELECT */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevCopySliceP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], 0, (uint64_t)ints[3], 0, 1, 0, dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, (op_id == 41) ? g_mpso_gather : g_mpso_index_select, p.outer * p.d1 * p.inner);
                return 0;
            }
            case 43: { /* SCATTER_ADD */
                uint64_t dst_n = (uint64_t)ints[1] * (uint64_t)ints[2] * (uint64_t)ints[4];
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(dst_n * 4u + 256u);
                size_t od = mdev_scratch_alloc(dst_n * 4u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_zero_f32(e, sc_buf, od, dst_n);
                MDevCopySliceP p = { (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], 0, (uint64_t)ints[4], 0, 1, (int32_t)ints[0], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:sc_buf offset:od atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_scatter_add, p.outer * p.d1 * p.inner);
                mdev_cast_buf(e, sc_buf, od, mt_buf(ptrs[2]), 0, dst_n, 0, dtype_code);
                return 0;
            }
            case 44: { /* TOPK */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevAxisP p = { (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[3], (uint64_t)ints[2], (int32_t)ints[4], dtype_code };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                mt_disp_1d(e, g_mpso_topk, p.outer * p.inner);
                return 0;
            }
            case 45: { /* ADAMW_STEP */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevOptP op = { (uint64_t)ints[0], dtype_code, (int32_t)ints[1], 0, floats[0], floats[1], floats[2], floats[3], floats[4], floats[5], floats[6] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBytes:&op length:sizeof(op) atIndex:4];
                mt_disp_1d(e, g_mpso_adamw, op.n);
                return 0;
            }
            case 46: { /* SGD_STEP */
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevOptP op = { (uint64_t)ints[0], dtype_code, (int32_t)ints[1], (int32_t)ints[2], floats[0], floats[1], floats[2], floats[3], 0.0f, 0.0f, 0.0f };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&op length:sizeof(op) atIndex:3];
                mt_disp_1d(e, g_mpso_sgd, op.n);
                return 0;
            }
            case 47: { /* MUON_STEP */
                uint64_t rows = (uint64_t)ints[0], cols = (uint64_t)ints[1], n = rows * cols;
                int32_t ns_steps = (int32_t)ints[2];
                float lr = floats[0], beta = floats[1], wd = floats[2];
                uint64_t tall = rows > cols ? 1u : 0u;
                uint64_t sq_dim = tall ? cols : rows, sq_n = sq_dim * sq_dim;
                id<MTLBuffer> sc_buf = mdev_scratch_ensure((n * 3u + sq_n * 2u) * 4u + 2048u);
                size_t ogf = mdev_scratch_alloc(n * 4u), ox = mdev_scratch_alloc(n * 4u), oxn = mdev_scratch_alloc(n * 4u);
                size_t oa = mdev_scratch_alloc(sq_n * 4u), ob = mdev_scratch_alloc(sq_n * 4u), ons = mdev_scratch_alloc(64u);
                id<MTLComputeCommandEncoder> e = mt_enc();
                mdev_cast_buf(e, mt_buf(ptrs[1]), 0, sc_buf, ogf, n, dtype_code, 0);
                MDevOptP lcp = { n, 0, 0, 0, beta, 1.0f, 0, 0, 0, 0, 0 };
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:0]; [e setBuffer:sc_buf offset:ogf atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2]; [e setBytes:&lcp length:sizeof(lcp) atIndex:3];
                mt_disp_1d(e, g_mpso_linear_comb, n);
                MDevOptP np = { n, 0, 0, 0, 1.0f, beta, 0, 0, 0, 0, 0 };
                [e setBuffer:sc_buf offset:ogf atIndex:0]; [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:1];
                [e setBuffer:sc_buf offset:ox atIndex:2]; [e setBytes:&np length:sizeof(np) atIndex:3];
                mt_disp_1d(e, g_mpso_linear_comb, n);
                mdev_zero_f32(e, sc_buf, ons, 1u);
                [e setBuffer:sc_buf offset:ox atIndex:0]; [e setBuffer:sc_buf offset:ons atIndex:1]; [e setBytes:&n length:8 atIndex:2];
                mt_disp_1d(e, g_mpso_norm_sq, n);
                MDevOptP sip = { n, 0, 0, 0, 1e-7f, 0, 0, 0, 0, 0, 0 };
                [e setBuffer:sc_buf offset:ox atIndex:0]; [e setBuffer:sc_buf offset:ons atIndex:1]; [e setBytes:&sip length:sizeof(sip) atIndex:2];
                mt_disp_1d(e, g_mpso_scale_inv_sqrt, n);
                for (int32_t s = 0; s < ns_steps; ++s) {
                    if (sq_dim >= 32u) {
                        mt_end_enc();
                        mdev_mps_gemm_offset(sc_buf, ox, sc_buf, ox, sc_buf, oa, tall?1:0, tall?0:1, sq_dim, sq_dim, tall?rows:cols, 1.0f, 0.0f, 0);
                        mdev_mps_gemm_offset(sc_buf, oa, sc_buf, oa, sc_buf, ob, 0, 0, sq_dim, sq_dim, sq_dim, 2.0315f, 0.0f, 0);
                        e = mt_enc();
                        MDevOptP bp = { sq_n, 0, 0, 0, -4.7750f, 1.0f, 0, 0, 0, 0, 0 };
                        [e setBuffer:sc_buf offset:oa atIndex:0]; [e setBuffer:sc_buf offset:ob atIndex:1]; [e setBuffer:sc_buf offset:ob atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                        mt_disp_1d(e, g_mpso_linear_comb, sq_n);
                        mt_end_enc();
                        if (tall) mdev_mps_gemm_offset(sc_buf, ox, sc_buf, ob, sc_buf, oxn, 0, 0, rows, cols, sq_dim, 1.0f, 0.0f, 0);
                        else mdev_mps_gemm_offset(sc_buf, ob, sc_buf, ox, sc_buf, oxn, 0, 0, rows, cols, sq_dim, 1.0f, 0.0f, 0);
                        e = mt_enc();
                        MDevOptP xp = { n, 0, 0, 0, 3.4445f, 1.0f, 0, 0, 0, 0, 0 };
                        [e setBuffer:sc_buf offset:ox atIndex:0]; [e setBuffer:sc_buf offset:oxn atIndex:1]; [e setBuffer:sc_buf offset:ox atIndex:2]; [e setBytes:&xp length:sizeof(xp) atIndex:3];
                        mt_disp_1d(e, g_mpso_linear_comb, n);
                    } else {
                        MDevGemmP g1 = { 1, sq_dim, sq_dim, tall?rows:cols, 0, 0, 0, tall?1:0, tall?0:1, 0, 1.0f, 0.0f };
                        [e setBuffer:sc_buf offset:ox atIndex:0]; [e setBuffer:sc_buf offset:ox atIndex:1]; [e setBuffer:sc_buf offset:oa atIndex:2]; [e setBytes:&g1 length:sizeof(g1) atIndex:3];
                        mt_disp_1d(e, g_mpso_gemm_typed, sq_n);
                        MDevGemmP g2 = { 1, sq_dim, sq_dim, sq_dim, 0, 0, 0, 0, 0, 0, 2.0315f, 0.0f };
                        [e setBuffer:sc_buf offset:oa atIndex:0]; [e setBuffer:sc_buf offset:oa atIndex:1]; [e setBuffer:sc_buf offset:ob atIndex:2]; [e setBytes:&g2 length:sizeof(g2) atIndex:3];
                        mt_disp_1d(e, g_mpso_gemm_typed, sq_n);
                        MDevOptP bp = { sq_n, 0, 0, 0, -4.7750f, 1.0f, 0, 0, 0, 0, 0 };
                        [e setBuffer:sc_buf offset:oa atIndex:0]; [e setBuffer:sc_buf offset:ob atIndex:1]; [e setBuffer:sc_buf offset:ob atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                        mt_disp_1d(e, g_mpso_linear_comb, sq_n);
                        MDevGemmP g3 = { 1, rows, cols, sq_dim, 0, 0, 0, 0, 0, 0, 1.0f, 0.0f };
                        if (tall) { [e setBuffer:sc_buf offset:ox atIndex:0]; [e setBuffer:sc_buf offset:ob atIndex:1]; }
                        else { [e setBuffer:sc_buf offset:ob atIndex:0]; [e setBuffer:sc_buf offset:ox atIndex:1]; }
                        [e setBuffer:sc_buf offset:oxn atIndex:2]; [e setBytes:&g3 length:sizeof(g3) atIndex:3];
                        mt_disp_1d(e, g_mpso_gemm_typed, n);
                        MDevOptP xp = { n, 0, 0, 0, 3.4445f, 1.0f, 0, 0, 0, 0, 0 };
                        [e setBuffer:sc_buf offset:ox atIndex:0]; [e setBuffer:sc_buf offset:oxn atIndex:1]; [e setBuffer:sc_buf offset:ox atIndex:2]; [e setBytes:&xp length:sizeof(xp) atIndex:3];
                        mt_disp_1d(e, g_mpso_linear_comb, n);
                    }
                }
                float ratio = rows > cols ? sqrtf((float)rows / (float)cols) : 1.0f;
                MDevOptP up = { n, dtype_code, 0, 0, lr, wd, ratio, 0, 0, 0, 0 };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0]; [e setBuffer:sc_buf offset:ox atIndex:1]; [e setBytes:&up length:sizeof(up) atIndex:2];
                mt_disp_1d(e, g_mpso_muon_update, n);
                return 0;
            }
            case 48: { /* DEQUANT_4BIT */
                struct { uint64_t rows, cols, group_size; int32_t is_nf4, out_dt, has_zeros, pad; } dp = {
                    (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2],
                    (int32_t)ints[3], dtype_code, ptrs[2] != 0 ? 1 : 0, 0
                };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBytes:&dp length:sizeof(dp) atIndex:4];
                mt_disp_1d(e, g_mpso_dequant_4bit, dp.rows * dp.cols);
                return 0;
            }
            case 53: { /* MOE_TOPK_ROUTER */
                if (!g_mpso_moe_router || n_ptrs < 3 || n_ints < 4) return -1;
                struct { uint64_t rows, num_experts, top_k; int32_t renorm, pad; } mp = {
                    (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], (int32_t)ints[3], 0
                };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_moe_router];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&mp length:sizeof(mp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)mp.rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                return 0;
            }
            case 54: { /* FP8_GEMV (E4M3FN) */
                if (!g_mpso_fp8_gemv || n_ptrs < 3 || n_ints < 3 || n_floats < 1) return -1;
                struct { uint64_t n, k; float scale; int32_t add_to_out; } fp = {
                    (uint64_t)ints[0], (uint64_t)ints[1], floats[0], (int32_t)ints[2]
                };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_fp8_gemv];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBytes:&fp length:sizeof(fp) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((fp.n + 3u) / 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return 0;
            }
            case 55: { /* SSM_STEP (DeltaNet recurrent state update) */
                if (!g_mpso_ssm_step || n_ptrs < 5 || n_ints < 4 || n_floats < 1) return -1;
                struct { uint64_t batch, heads, d_k, d_v; float decay; uint32_t pad; } sp = {
                    (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], floats[0], 0u
                };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_ssm_step];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBytes:&sp length:sizeof(sp) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(sp.batch * sp.heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return 0;
            }
            default:
                return -1;
        }
    }
}
