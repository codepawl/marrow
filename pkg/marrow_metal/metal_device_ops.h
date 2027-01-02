/*
 * Unified Metal device-dispatch executor (`marrow_metal_dev_exec` / `marrow_metal_dev_sync`).
 * Included at the bottom of `metal_shim.m`.
 * Handles F32 (0), F16 (1), and BF16 (2, stored as uint16 bit-patterns for universal MSL compat).
 */

static int g_mdev_ready = 0;
static id<MTLLibrary> g_mdev_lib = nil;
static id<MTLBuffer> g_mdev_scratch = nil;
static size_t g_mdev_scratch_off = 0;

static id<MTLComputePipelineState> g_mpso_fill_slot = nil;
static id<MTLComputePipelineState> g_mpso_cast_slot = nil;
static id<MTLComputePipelineState> g_mpso_copy_contig_slot = nil;
static id<MTLComputePipelineState> g_mpso_unary_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_unary_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_bin_contig_slot = nil;
static id<MTLComputePipelineState> g_mpso_bin_bcast_slot = nil;
static id<MTLComputePipelineState> g_mpso_where_contig_slot = nil;
static id<MTLComputePipelineState> g_mpso_where_bcast_slot = nil;
static id<MTLComputePipelineState> g_mpso_add_row_bias_slot = nil;
static id<MTLComputePipelineState> g_mpso_sum_rows_slot = nil;
static id<MTLComputePipelineState> g_mpso_rmsnorm_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_rmsnorm_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_rmsnorm_bwd_dw_slot = nil;
static id<MTLComputePipelineState> g_mpso_rmsnorm_bwd_fused_slot = nil;
static id<MTLComputePipelineState> g_mpso_layernorm_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_layernorm_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_layernorm_bwd_dwdb_slot = nil;
static id<MTLComputePipelineState> g_mpso_layernorm_bwd_fused_slot = nil;
static id<MTLComputePipelineState> g_mpso_norm_reduce_partial_slot = nil;
static id<MTLComputePipelineState> g_mpso_bn2d_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_bn2d_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_gn_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_gn_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_softmax_axis_slot = nil;
static id<MTLComputePipelineState> g_mpso_softmax_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_ce_ext_slot = nil;
static id<MTLComputePipelineState> g_mpso_emb_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_emb_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_rope_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_fa32_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_fa64_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_fa128_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_fa32_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_fa64_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_fwd_fa128_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_delta_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_fa32_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_fa64_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_fa128_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_fa32_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_fa64_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dq_fa128_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_fa32_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_fa64_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_fa128_f32_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_fa32_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_fa64_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_bwd_dkv_fa128_f16_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_vjp_ds_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_vjp_ds4_slot = nil;
static id<MTLComputePipelineState> g_mpso_sdpa_vjp_tile_slot = nil;
static id<MTLComputePipelineState> g_mpso_conv2d_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_conv2d_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_im2col_2d_slot = nil;
static id<MTLComputePipelineState> g_mpso_col2im_2d_slot = nil;
static id<MTLComputePipelineState> g_mpso_conv_tr2d_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_conv_tr2d_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_add_chan_bias_slot = nil;
static id<MTLComputePipelineState> g_mpso_add_chan_bias_dt_slot = nil;
static id<MTLComputePipelineState> g_mpso_sum_nhw_slot = nil;
static id<MTLComputePipelineState> g_mpso_pool2d_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_pool2d_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_upsample_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_upsample_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_reduce_axis_slot = nil;
static id<MTLComputePipelineState> g_mpso_cat_slice_slot = nil;
static id<MTLComputePipelineState> g_mpso_slice_copy_slot = nil;
static id<MTLComputePipelineState> g_mpso_gather_slot = nil;
static id<MTLComputePipelineState> g_mpso_index_select_slot = nil;
static id<MTLComputePipelineState> g_mpso_scatter_add_slot = nil;
static id<MTLComputePipelineState> g_mpso_topk_slot = nil;
static id<MTLComputePipelineState> g_mpso_adamw_slot = nil;
static id<MTLComputePipelineState> g_mpso_adamw8bit_slot = nil;
static id<MTLComputePipelineState> g_mpso_sgd_slot = nil;
static id<MTLComputePipelineState> g_mpso_linear_comb_slot = nil;
static id<MTLComputePipelineState> g_mpso_norm_sq_slot = nil;
static id<MTLComputePipelineState> g_mpso_scale_inv_sqrt_slot = nil;
static id<MTLComputePipelineState> g_mpso_muon_update_slot = nil;
static id<MTLComputePipelineState> g_mpso_dequant_4bit_slot = nil;
static id<MTLComputePipelineState> g_mpso_gemm_typed_slot = nil;
static id<MTLComputePipelineState> g_mpso_moe_router_slot = nil;
static id<MTLComputePipelineState> g_mpso_fp8_gemv_slot = nil;
static id<MTLComputePipelineState> g_mpso_ssm_step_slot = nil;
static id<MTLComputePipelineState> g_mpso_affine_scan_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_affine_scan_bwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_affine_scan_reduce_slot = nil;
static id<MTLComputePipelineState> g_mpso_cconv_fwd_slot = nil;
static id<MTLComputePipelineState> g_mpso_cconv_bwd_dx_slot = nil;
static id<MTLComputePipelineState> g_mpso_cconv_bwd_dw_slot = nil;
static id<MTLComputePipelineState> g_mpso_gdn_fwd_d64_slot = nil;
static id<MTLComputePipelineState> g_mpso_gdn_fwd_gen_slot = nil;
static id<MTLComputePipelineState> g_mpso_gdn_bwd_d64_slot = nil;
static id<MTLComputePipelineState> g_mpso_gdn_bwd_gen_slot = nil;
static id<MTLComputePipelineState> g_mpso_mom_gdn_fwd_d32_slot = nil;
static id<MTLComputePipelineState> g_mpso_mom_gdn_fwd_gen_slot = nil;
static id<MTLComputePipelineState> g_mpso_mom_gdn_bwd_d32_slot = nil;
static id<MTLComputePipelineState> g_mpso_mom_gdn_bwd_gen_slot = nil;
static id<MTLComputePipelineState> g_mpso_sp_gdn_fwd_gen_slot = nil;
static id<MTLComputePipelineState> g_mpso_sp_gdn_bwd_gen_slot = nil;
static id<MTLComputePipelineState> g_mpso_flag_nonfinite_slot = nil;
static id<MTLComputePipelineState> g_mpso_class_count_slot = nil;

static NSString *const kMarrowDevOpsMsl = @
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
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
"static inline float4 d_load_f4(device const void* p, ulong i4, int dt) {\n"
"    if (dt == 0) return ((device const float4*)p)[i4];\n"
"    if (dt == 1) return float4(((device const half4*)p)[i4]);\n"
"    ushort4 u = ((device const ushort4*)p)[i4];\n"
"    return float4(d_bf16_to_f32(u.x), d_bf16_to_f32(u.y), d_bf16_to_f32(u.z), d_bf16_to_f32(u.w));\n"
"}\n"
"static inline void d_store_f4(device void* p, ulong i4, float4 v, int dt) {\n"
"    if (dt == 0) ((device float4*)p)[i4] = v;\n"
"    else if (dt == 1) ((device half4*)p)[i4] = half4(v);\n"
"    else ((device ushort4*)p)[i4] = ushort4(d_f32_to_bf16(v.x), d_f32_to_bf16(v.y), d_f32_to_bf16(v.z), d_f32_to_bf16(v.w));\n"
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
"    if (ulong(r) >= p.rows) return; threadgroup float sm[4];\n"
"    if ((p.cols & 3ul) == 0ul && p.cols <= 2048ul) {\n"
"        ulong c4n = p.cols >> 2; ulong b4 = ulong(r) * c4n; int dt = p.need_dx;\n"
"        float4 xv[4]; float sq = 0.0f; uint cnt = 0u;\n"
"        if (dt == 0) {\n"
"            device const float4* xf = (device const float4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = xf[c4]; xv[cnt++] = v; sq += dot(v, v); }\n"
"        } else if (dt == 1) {\n"
"            device const half4* xf = (device const half4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = float4(xf[c4]); xv[cnt++] = v; sq += dot(v, v); }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = d_load_f4(x, b4 + c4, dt); xv[cnt++] = v; sq += dot(v, v); }\n"
"        }\n"
"        sq = simd_sum(sq); if (lane == 0u) sm[sg] = sq; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = rsqrt(tv / float(p.cols) + p.eps); }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup); float inv = sm[0];\n"
"        if (p.need_dw && tid == 0u) rs[r] = inv;\n"
"        uint j = 0u;\n"
"        if (dt == 0) {\n"
"            device const float4* wf = (device const float4*)w; device float4* yf = (device float4*)y + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = xv[j++] * inv; if (p.has_w) v *= wf[c4]; yf[c4] = v; }\n"
"        } else if (dt == 1) {\n"
"            device const half4* wf = (device const half4*)w; device half4* yf = (device half4*)y + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = xv[j++] * inv; if (p.has_w) v *= float4(wf[c4]); yf[c4] = half4(v); }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = xv[j++] * inv; if (p.has_w) v *= d_load_f4(w, c4, dt); d_store_f4(y, b4 + c4, v, dt); }\n"
"        }\n"
"        return;\n"
"    }\n"
"    ulong b = ulong(r) * p.cols; float sq = 0.0f;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) { float v = d_load_f(x, b+c, p.need_dx); sq += v*v; }\n"
"    sq = simd_sum(sq); if (lane == 0u) sm[sg] = sq; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = rsqrt(tv / float(p.cols) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = sm[0];\n"
"    if (p.need_dw && tid == 0u) rs[r] = inv;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) { float v = d_load_f(x, b+c, p.need_dx)*inv; if (p.has_w) v *= d_load_f(w, c, p.need_dx); d_store_f(y, b+c, v, p.need_dx); }\n"
"}\n"
"kernel void md_rmsnorm_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* rs [[buffer(3)]], device void* dx [[buffer(4)]], device atomic_float* dw [[buffer(5)]], constant RowColP& p [[buffer(6)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; float inv = rs[r]; threadgroup float sm[4];\n"
"    if (!p.need_dw && (p.cols & 3ul) == 0ul && p.cols <= 2048ul) {\n"
"        if (!p.need_dx) return;\n"
"        ulong c4n = p.cols >> 2; ulong b4 = ulong(r) * c4n; int dt = p.has_b;\n"
"        float4 gv[4], xv[4], wv[4]; float dotv = 0.0f; uint cnt = 0u;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"            float4 g = d_load_f4(dy, b4 + c4, dt); float4 x_ = d_load_f4(x, b4 + c4, dt); float4 wc = p.has_w ? d_load_f4(w, c4, dt) : float4(1.0f);\n"
"            gv[cnt] = g; xv[cnt] = x_; wv[cnt] = wc; cnt++; dotv += dot(g * wc, x_);\n"
"        }\n"
"        dotv = simd_sum(dotv); if (lane == 0u) sm[sg] = dotv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = tv; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float coeff = inv * inv * inv * sm[0] / float(p.cols); uint j = 0u;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { d_store_f4(dx, b4 + c4, gv[j] * wv[j] * inv - xv[j] * coeff, dt); j++; }\n"
"        return;\n"
"    }\n"
"    ulong b = ulong(r) * p.cols; float dotv = 0.0f;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) {\n"
"        float g = d_load_f(dy, b+c, p.has_b); float xv = d_load_f(x, b+c, p.has_b); float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"        dotv += g * wc * xv;\n"
"        if (p.need_dw) atomic_add_f(&dw[c], g * xv * inv);\n"
"    }\n"
"    dotv = simd_sum(dotv); if (lane == 0u) sm[sg] = dotv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = tv; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (p.need_dx) {\n"
"        float coeff = inv*inv*inv*sm[0] / float(p.cols);\n"
"        for (ulong c = tid; c < p.cols; c += 128u) {\n"
"            float g = d_load_f(dy, b+c, p.has_b); float xv = d_load_f(x, b+c, p.has_b); float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"            d_store_f(dx, b+c, g*wc*inv - xv*coeff, p.has_b);\n"
"        }\n"
"    }\n"
"}\n"
"kernel void md_rmsnorm_bwd_dw(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const float* rs [[buffer(2)]], device void* dw [[buffer(3)]], constant RowColP& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    int dt = p.has_b;\n"
"    if ((p.cols & 3ul) == 0ul) {\n"
"        uint lx = tid & 7u; uint ly = tid >> 3; ulong c4n = p.cols >> 2; ulong c4 = ulong(tg) * 8ul + ulong(lx);\n"
"        float4 acc = float4(0.0f);\n"
"        if (c4 < c4n) {\n"
"            for (ulong r = ulong(ly); r < p.rows; r += 16ul) {\n"
"                ulong idx4 = r * c4n + c4;\n"
"                acc = fma(d_load_f4(dy, idx4, dt) * d_load_f4(x, idx4, dt), float4(rs[r]), acc);\n"
"            }\n"
"        }\n"
"        threadgroup float4 sm4[16][8]; sm4[ly][lx] = acc;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (ly == 0u && c4 < c4n) {\n"
"            float4 s = float4(0.0f);\n"
"            for (uint i = 0u; i < 16u; ++i) s += sm4[i][lx];\n"
"            d_store_f4(dw, c4, s, dt);\n"
"        }\n"
"        return;\n"
"    }\n"
"    uint lx = tid & 31u; uint ly = tid >> 5; ulong c = ulong(tg) * 32ul + ulong(lx);\n"
"    float acc = 0.0f;\n"
"    if (c < p.cols) {\n"
"        for (ulong r = ulong(ly); r < p.rows; r += 4ul) {\n"
"            ulong idx = r * p.cols + c;\n"
"            acc = fma(d_load_f(dy, idx, dt) * d_load_f(x, idx, dt), rs[r], acc);\n"
"        }\n"
"    }\n"
"    threadgroup float sm[4][32]; sm[ly][lx] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (ly == 0u && c < p.cols) {\n"
"        float s = (sm[0][lx] + sm[1][lx]) + (sm[2][lx] + sm[3][lx]);\n"
"        d_store_f(dw, c, s, dt);\n"
"    }\n"
"}\n"
"kernel void md_layernorm_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device void* y [[buffer(3)]], device float* mo [[buffer(4)]], device float* ro [[buffer(5)]], constant RowColP& p [[buffer(6)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; threadgroup float sm[4];\n"
"    if ((p.cols & 3ul) == 0ul && p.cols <= 2048ul) {\n"
"        ulong c4n = p.cols >> 2; ulong b4 = ulong(r) * c4n; int dt = p.need_dx;\n"
"        float4 xv[4]; float s = 0.0f; uint cnt = 0u;\n"
"        if (dt == 0) {\n"
"            device const float4* xf = (device const float4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = xf[c4]; xv[cnt++] = v; s += (v.x + v.y) + (v.z + v.w); }\n"
"        } else if (dt == 1) {\n"
"            device const half4* xf = (device const half4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = float4(xf[c4]); xv[cnt++] = v; s += (v.x + v.y) + (v.z + v.w); }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 v = d_load_f4(x, b4 + c4, dt); xv[cnt++] = v; s += (v.x + v.y) + (v.z + v.w); }\n"
"        }\n"
"        s = simd_sum(s); if (lane == 0u) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = tv / float(p.cols); }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup); float m = sm[0]; float vs = 0.0f;\n"
"        for (uint j = 0u; j < cnt; ++j) { float4 d = xv[j] - m; xv[j] = d; vs += dot(d, d); }\n"
"        vs = simd_sum(vs); if (lane == 0u) sm[sg] = vs; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = rsqrt(tv / float(p.cols) + p.eps); }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup); float inv = sm[0];\n"
"        if (p.need_dw && tid == 0u) { mo[r] = m; ro[r] = inv; }\n"
"        uint j = 0u;\n"
"        if (dt == 0) {\n"
"            device const float4* wf = (device const float4*)w; device const float4* bf = (device const float4*)bi; device float4* yf = (device float4*)y + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 nv = xv[j++] * inv; if (p.has_w) nv *= wf[c4]; if (p.has_b) nv += bf[c4]; yf[c4] = nv; }\n"
"        } else if (dt == 1) {\n"
"            device const half4* wf = (device const half4*)w; device const half4* bf = (device const half4*)bi; device half4* yf = (device half4*)y + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { float4 nv = xv[j++] * inv; if (p.has_w) nv *= float4(wf[c4]); if (p.has_b) nv += float4(bf[c4]); yf[c4] = half4(nv); }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 nv = xv[j++] * inv;\n"
"                if (p.has_w) nv *= d_load_f4(w, c4, dt); if (p.has_b) nv += d_load_f4(bi, c4, dt);\n"
"                d_store_f4(y, b4 + c4, nv, dt);\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    ulong b = ulong(r) * p.cols; float s = 0.0f;\n"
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
"kernel void md_layernorm_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* mi [[buffer(3)]], device const float* ri [[buffer(4)]], device void* dx [[buffer(5)]], device atomic_float* dw [[buffer(6)]], device atomic_float* db [[buffer(7)]], constant RowColP& p [[buffer(8)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; float m = mi[r]; float inv = ri[r]; threadgroup float sm1[4]; threadgroup float sm2[4];\n"
"    if (!p.need_dw && !p.need_db && (p.cols & 3ul) == 0ul && p.cols <= 2048ul) {\n"
"        if (!p.need_dx) return;\n"
"        ulong c4n = p.cols >> 2; ulong b4 = ulong(r) * c4n; int dt = p.has_b;\n"
"        float4 gwv[4], xhv[4]; float s1 = 0.0f, s2 = 0.0f; uint cnt = 0u;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"            float4 g = d_load_f4(dy, b4 + c4, dt); float4 xh = (d_load_f4(x, b4 + c4, dt) - m) * inv;\n"
"            float4 gw = p.has_w ? (g * d_load_f4(w, c4, dt)) : g;\n"
"            gwv[cnt] = gw; xhv[cnt] = xh; cnt++;\n"
"            s1 += (gw.x + gw.y) + (gw.z + gw.w); s2 += dot(gw, xh);\n"
"        }\n"
"        s1 = simd_sum(s1); s2 = simd_sum(s2); if (lane == 0u) { sm1[sg] = s1; sm2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float t1 = (lane < 4u) ? sm1[lane] : 0.0f; float t2 = (lane < 4u) ? sm2[lane] : 0.0f; t1 = simd_sum(t1); t2 = simd_sum(t2); if (lane == 0u) { sm1[0] = t1; sm2[0] = t2; } }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float inv_n = 1.0f / float(p.cols); float m1 = sm1[0] * inv_n; float m2 = sm2[0] * inv_n; uint j = 0u;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { d_store_f4(dx, b4 + c4, (gwv[j] - m1 - xhv[j] * m2) * inv, dt); j++; }\n"
"        return;\n"
"    }\n"
"    ulong b = ulong(r) * p.cols; float s1 = 0.0f, s2 = 0.0f;\n"
"    for (ulong c = tid; c < p.cols; c += 128u) {\n"
"        float g = d_load_f(dy, b+c, p.has_b); float xh = (d_load_f(x, b+c, p.has_b)-m)*inv; float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"        s1 += g*wc; s2 += g*wc*xh;\n"
"        if (p.need_dw) atomic_add_f(&dw[c], g*xh); if (p.need_db) atomic_add_f(&db[c], g);\n"
"    }\n"
"    s1 = simd_sum(s1); s2 = simd_sum(s2); if (lane == 0u) { sm1[sg] = s1; sm2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float t1 = (lane < 4u) ? sm1[lane] : 0.0f; float t2 = (lane < 4u) ? sm2[lane] : 0.0f; t1 = simd_sum(t1); t2 = simd_sum(t2); if (lane == 0u) { sm1[0] = t1; sm2[0] = t2; } }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (p.need_dx) {\n"
"        float inv_n = 1.0f / float(p.cols); float gs1 = sm1[0]; float gs2 = sm2[0];\n"
"        for (ulong c = tid; c < p.cols; c += 128u) {\n"
"            float g = d_load_f(dy, b+c, p.has_b); float xh = (d_load_f(x, b+c, p.has_b)-m)*inv; float wc = p.has_w ? d_load_f(w, c, p.has_b) : 1.0f;\n"
"            d_store_f(dx, b+c, (g*wc - gs1*inv_n - xh*gs2*inv_n)*inv, p.has_b);\n"
"        }\n"
"    }\n"
"}\n"
"kernel void md_layernorm_bwd_dwdb(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const float* mi [[buffer(2)]], device const float* ri [[buffer(3)]], device void* dw [[buffer(4)]], device void* db [[buffer(5)]], constant RowColP& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    int dt = p.has_b;\n"
"    if ((p.cols & 3ul) == 0ul) {\n"
"        uint lx = tid & 7u; uint ly = tid >> 3; ulong c4n = p.cols >> 2; ulong c4 = ulong(tg) * 8ul + ulong(lx);\n"
"        float4 sw = float4(0.0f), sb = float4(0.0f);\n"
"        if (c4 < c4n) {\n"
"            for (ulong r = ulong(ly); r < p.rows; r += 16ul) {\n"
"                ulong idx4 = r * c4n + c4; float4 g = d_load_f4(dy, idx4, dt);\n"
"                if (p.need_dw) { float4 xh = (d_load_f4(x, idx4, dt) - mi[r]) * ri[r]; sw = fma(g, xh, sw); }\n"
"                if (p.need_db) sb += g;\n"
"            }\n"
"        }\n"
"        threadgroup float4 smw4[16][8]; threadgroup float4 smb4[16][8];\n"
"        smw4[ly][lx] = sw; smb4[ly][lx] = sb;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (ly == 0u && c4 < c4n) {\n"
"            if (p.need_dw) { float4 tw = float4(0.0f); for (uint i = 0u; i < 16u; ++i) tw += smw4[i][lx]; d_store_f4(dw, c4, tw, dt); }\n"
"            if (p.need_db) { float4 tb = float4(0.0f); for (uint i = 0u; i < 16u; ++i) tb += smb4[i][lx]; d_store_f4(db, c4, tb, dt); }\n"
"        }\n"
"        return;\n"
"    }\n"
"    uint lx = tid & 31u; uint ly = tid >> 5; ulong c = ulong(tg) * 32ul + ulong(lx);\n"
"    float sw = 0.0f, sb = 0.0f;\n"
"    if (c < p.cols) {\n"
"        for (ulong r = ulong(ly); r < p.rows; r += 4ul) {\n"
"            ulong idx = r * p.cols + c; float g = d_load_f(dy, idx, dt);\n"
"            if (p.need_dw) { float xh = (d_load_f(x, idx, dt) - mi[r]) * ri[r]; sw = fma(g, xh, sw); }\n"
"            if (p.need_db) sb += g;\n"
"        }\n"
"    }\n"
"    threadgroup float smw[4][32]; threadgroup float smb[4][32];\n"
"    smw[ly][lx] = sw; smb[ly][lx] = sb;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (ly == 0u && c < p.cols) {\n"
"        if (p.need_dw) { float tw = (smw[0][lx]+smw[1][lx])+(smw[2][lx]+smw[3][lx]); d_store_f(dw, c, tw, dt); }\n"
"        if (p.need_db) { float tb = (smb[0][lx]+smb[1][lx])+(smb[2][lx]+smb[3][lx]); d_store_f(db, c, tb, dt); }\n"
"    }\n"
"}\n"
"struct NormFusedP { ulong rows, cols, num_groups, rows_per_group; int has_w, dt, need_dw, need_db; float eps; int pad; };\n"
"kernel void md_rmsnorm_bwd_fused(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* rs [[buffer(3)]], device void* dx [[buffer(4)]], device float4* pdw [[buffer(5)]], constant NormFusedP& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    ulong c4n = p.cols >> 2; int dt = p.dt;\n"
"    float4 wv[4]; float4 dw_acc[4]; uint wcnt = 0u;\n"
"    for (uint k = 0u; k < 4u; ++k) dw_acc[k] = float4(0.0f);\n"
"    if (dt == 0) {\n"
"        device const float4* wf = (device const float4*)w;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { wv[wcnt++] = p.has_w ? wf[c4] : float4(1.0f); }\n"
"    } else if (dt == 1) {\n"
"        device const half4* wf = (device const half4*)w;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { wv[wcnt++] = p.has_w ? float4(wf[c4]) : float4(1.0f); }\n"
"    } else {\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { wv[wcnt++] = p.has_w ? d_load_f4(w, c4, dt) : float4(1.0f); }\n"
"    }\n"
"    threadgroup float sm[4];\n"
"    ulong r0 = ulong(tg) * p.rows_per_group;\n"
"    ulong r1 = min(p.rows, r0 + p.rows_per_group);\n"
"    float inv_cols = 1.0f / float(p.cols);\n"
"    for (ulong r = r0; r < r1; ++r) {\n"
"        float inv = rs[r]; float4 inv4 = float4(inv); ulong b4 = r * c4n;\n"
"        float4 gv[4], xv[4]; float dotv = 0.0f; uint cnt = 0u;\n"
"        if (dt == 0) {\n"
"            device const float4* gf = (device const float4*)dy + b4;\n"
"            device const float4* xf = (device const float4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 g = gf[c4]; float4 xv_ = xf[c4]; float4 wc = wv[cnt];\n"
"                gv[cnt] = g; xv[cnt] = xv_;\n"
"                dotv += dot(g * wc, xv_);\n"
"                dw_acc[cnt] = fma(g * xv_, inv4, dw_acc[cnt]);\n"
"                cnt++;\n"
"            }\n"
"        } else if (dt == 1) {\n"
"            device const half4* gf = (device const half4*)dy + b4;\n"
"            device const half4* xf = (device const half4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 g = float4(gf[c4]); float4 xv_ = float4(xf[c4]); float4 wc = wv[cnt];\n"
"                gv[cnt] = g; xv[cnt] = xv_;\n"
"                dotv += dot(g * wc, xv_);\n"
"                dw_acc[cnt] = fma(g * xv_, inv4, dw_acc[cnt]);\n"
"                cnt++;\n"
"            }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 g = d_load_f4(dy, b4 + c4, dt); float4 xv_ = d_load_f4(x, b4 + c4, dt); float4 wc = wv[cnt];\n"
"                gv[cnt] = g; xv[cnt] = xv_;\n"
"                dotv += dot(g * wc, xv_);\n"
"                dw_acc[cnt] = fma(g * xv_, inv4, dw_acc[cnt]);\n"
"                cnt++;\n"
"            }\n"
"        }\n"
"        dotv = simd_sum(dotv); if (lane == 0u) sm[sg] = dotv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm[0] = tv; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float coeff = inv * inv * inv * sm[0] * inv_cols;\n"
"        uint j = 0u;\n"
"        if (dt == 0) {\n"
"            device float4* dxf = (device float4*)dx + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { dxf[c4] = gv[j] * wv[j] * inv - xv[j] * coeff; j++; }\n"
"        } else if (dt == 1) {\n"
"            device half4* dxf = (device half4*)dx + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { dxf[c4] = half4(gv[j] * wv[j] * inv - xv[j] * coeff); j++; }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { d_store_f4(dx, b4 + c4, gv[j] * wv[j] * inv - xv[j] * coeff, dt); j++; }\n"
"        }\n"
"    }\n"
"    ulong pb4 = ulong(tg) * c4n; uint j = 0u;\n"
"    for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { pdw[pb4 + c4] = dw_acc[j++]; }\n"
"}\n"
"kernel void md_layernorm_bwd_fused(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* mi [[buffer(3)]], device const float* ri [[buffer(4)]], device void* dx [[buffer(5)]], device float4* pdw [[buffer(6)]], device float4* pdb [[buffer(7)]], constant NormFusedP& p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    ulong c4n = p.cols >> 2; int dt = p.dt;\n"
"    float4 wv[4]; float4 dw_acc[4]; float4 db_acc[4]; uint wcnt = 0u;\n"
"    for (uint k = 0u; k < 4u; ++k) { dw_acc[k] = float4(0.0f); db_acc[k] = float4(0.0f); }\n"
"    if (dt == 0) {\n"
"        device const float4* wf = (device const float4*)w;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { wv[wcnt++] = p.has_w ? wf[c4] : float4(1.0f); }\n"
"    } else if (dt == 1) {\n"
"        device const half4* wf = (device const half4*)w;\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { wv[wcnt++] = p.has_w ? float4(wf[c4]) : float4(1.0f); }\n"
"    } else {\n"
"        for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { wv[wcnt++] = p.has_w ? d_load_f4(w, c4, dt) : float4(1.0f); }\n"
"    }\n"
"    threadgroup float sm1[4]; threadgroup float sm2[4];\n"
"    ulong r0 = ulong(tg) * p.rows_per_group;\n"
"    ulong r1 = min(p.rows, r0 + p.rows_per_group);\n"
"    float inv_cols = 1.0f / float(p.cols);\n"
"    for (ulong r = r0; r < r1; ++r) {\n"
"        float m = mi[r]; float inv = ri[r]; ulong b4 = r * c4n;\n"
"        float4 gwv[4], xhv[4]; float s1 = 0.0f, s2 = 0.0f; uint cnt = 0u;\n"
"        if (dt == 0) {\n"
"            device const float4* gf = (device const float4*)dy + b4;\n"
"            device const float4* xf = (device const float4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 g = gf[c4]; float4 xh = (xf[c4] - m) * inv; float4 gw = g * wv[cnt];\n"
"                gwv[cnt] = gw; xhv[cnt] = xh;\n"
"                s1 += (gw.x + gw.y) + (gw.z + gw.w); s2 += dot(gw, xh);\n"
"                if (p.need_dw) dw_acc[cnt] = fma(g, xh, dw_acc[cnt]);\n"
"                if (p.need_db) db_acc[cnt] += g;\n"
"                cnt++;\n"
"            }\n"
"        } else if (dt == 1) {\n"
"            device const half4* gf = (device const half4*)dy + b4;\n"
"            device const half4* xf = (device const half4*)x + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 g = float4(gf[c4]); float4 xh = (float4(xf[c4]) - m) * inv; float4 gw = g * wv[cnt];\n"
"                gwv[cnt] = gw; xhv[cnt] = xh;\n"
"                s1 += (gw.x + gw.y) + (gw.z + gw.w); s2 += dot(gw, xh);\n"
"                if (p.need_dw) dw_acc[cnt] = fma(g, xh, dw_acc[cnt]);\n"
"                if (p.need_db) db_acc[cnt] += g;\n"
"                cnt++;\n"
"            }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) {\n"
"                float4 g = d_load_f4(dy, b4 + c4, dt); float4 xh = (d_load_f4(x, b4 + c4, dt) - m) * inv; float4 gw = g * wv[cnt];\n"
"                gwv[cnt] = gw; xhv[cnt] = xh;\n"
"                s1 += (gw.x + gw.y) + (gw.z + gw.w); s2 += dot(gw, xh);\n"
"                if (p.need_dw) dw_acc[cnt] = fma(g, xh, dw_acc[cnt]);\n"
"                if (p.need_db) db_acc[cnt] += g;\n"
"                cnt++;\n"
"            }\n"
"        }\n"
"        s1 = simd_sum(s1); s2 = simd_sum(s2);\n"
"        if (lane == 0u) { sm1[sg] = s1; sm2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float t1 = (lane < 4u) ? sm1[lane] : 0.0f; float t2 = (lane < 4u) ? sm2[lane] : 0.0f; t1 = simd_sum(t1); t2 = simd_sum(t2); if (lane == 0u) { sm1[0] = t1; sm2[0] = t2; } }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float m1 = sm1[0] * inv_cols; float m2 = sm2[0] * inv_cols; uint j = 0u;\n"
"        if (dt == 0) {\n"
"            device float4* dxf = (device float4*)dx + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { dxf[c4] = (gwv[j] - m1 - xhv[j] * m2) * inv; j++; }\n"
"        } else if (dt == 1) {\n"
"            device half4* dxf = (device half4*)dx + b4;\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { dxf[c4] = half4((gwv[j] - m1 - xhv[j] * m2) * inv); j++; }\n"
"        } else {\n"
"            for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { d_store_f4(dx, b4 + c4, (gwv[j] - m1 - xhv[j] * m2) * inv, dt); j++; }\n"
"        }\n"
"    }\n"
"    ulong pb4 = ulong(tg) * c4n;\n"
"    if (p.need_dw) { uint j = 0u; for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { pdw[pb4 + c4] = dw_acc[j++]; } }\n"
"    if (p.need_db) { uint j = 0u; for (ulong c4 = tid; c4 < c4n; c4 += 128ul) { pdb[pb4 + c4] = db_acc[j++]; } }\n"
"}\n"
"kernel void md_norm_reduce_partial(device const float4* pin [[buffer(0)]], device void* out [[buffer(1)]], constant NormFusedP& p [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    uint lx = tid & 7u; uint ly = tid >> 3; ulong c4n = p.cols >> 2; ulong c4 = ulong(tg) * 8ul + ulong(lx);\n"
"    float4 acc = float4(0.0f);\n"
"    if (c4 < c4n) {\n"
"        for (ulong r = ulong(ly); r < p.num_groups; r += 16ul) { acc += pin[r * c4n + c4]; }\n"
"    }\n"
"    threadgroup float4 sm4[16][8]; sm4[ly][lx] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (ly == 0u && c4 < c4n) {\n"
"        float4 s = float4(0.0f);\n"
"        for (uint i = 0u; i < 16u; ++i) s += sm4[i][lx];\n"
"        d_store_f4(out, c4, s, p.dt);\n"
"    }\n"
"}\n"
"struct Norm4P { ulong batch, ch, hw, groups; int has_w, has_b, has_rm, training, dt, need_dx, need_dw, need_db; float eps, mom; };\n"
"kernel void md_bn2d_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device float* rm [[buffer(3)]], device float* rv [[buffer(4)]], device void* y [[buffer(5)]], device float* sm [[buffer(6)]], device float* sr [[buffer(7)]], constant Norm4P& p [[buffer(8)]], uint c [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(c) >= p.ch) return; float n = float(p.batch * p.hw);\n"
"    threadgroup float tsm[4]; float m, var;\n"
"    if (p.training) {\n"
"        float s = 0.0f;\n"
"        for (ulong i = tid; i < p.batch * p.hw; i += 128u) { ulong b = i / p.hw; ulong k = i % p.hw; s += d_load_f(x, (b*p.ch+c)*p.hw+k, p.dt); }\n"
"        s = simd_sum(s); if (lane == 0u) tsm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? tsm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) tsm[0] = tv / n; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup); m = tsm[0]; float vs = 0.0f;\n"
"        for (ulong i = tid; i < p.batch * p.hw; i += 128u) { ulong b = i / p.hw; ulong k = i % p.hw; float d = d_load_f(x, (b*p.ch+c)*p.hw+k, p.dt) - m; vs += d*d; }\n"
"        vs = simd_sum(vs); if (lane == 0u) tsm[sg] = vs; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (sg == 0u) { float tv = (lane < 4u) ? tsm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) tsm[0] = tv / n; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup); var = tsm[0];\n"
"        if (p.has_rm && tid == 0u) { rm[c] = (1.0f-p.mom)*rm[c] + p.mom*m; rv[c] = (1.0f-p.mom)*rv[c] + p.mom*var*(n/max(1.0f,n-1.0f)); }\n"
"    } else { m = rm[c]; var = rv[c]; }\n"
"    float inv = rsqrt(var + p.eps); if (p.need_dw && tid == 0u) { sm[c] = m; sr[c] = inv; }\n"
"    float wc = p.has_w ? d_load_f(w, c, p.dt) : 1.0f; float bc = p.has_b ? d_load_f(bi, c, p.dt) : 0.0f;\n"
"    for (ulong i = tid; i < p.batch * p.hw; i += 128u) { ulong b = i / p.hw; ulong k = i % p.hw; ulong idx = (b*p.ch+c)*p.hw+k; d_store_f(y, idx, (d_load_f(x,idx,p.dt)-m)*inv*wc+bc, p.dt); }\n"
"}\n"
"kernel void md_bn2d_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* sm [[buffer(3)]], device const float* sr [[buffer(4)]], device void* dx [[buffer(5)]], device float* dw [[buffer(6)]], device float* db [[buffer(7)]], constant Norm4P& p [[buffer(8)]], uint c [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(c) >= p.ch) return; float m = sm[c]; float inv = sr[c]; float n = float(p.batch * p.hw);\n"
"    threadgroup float sm1[4]; threadgroup float sm2[4];\n"
"    float sdy = 0.0f, sdyx = 0.0f; ulong nhw = p.batch * p.hw;\n"
"    for (ulong i = tid; i < nhw; i += 128u) {\n"
"        ulong b = i / p.hw; ulong k = i % p.hw; ulong idx = (b * p.ch + c) * p.hw + k;\n"
"        float g = d_load_f(dy, idx, p.dt); float xh = (d_load_f(x, idx, p.dt) - m) * inv;\n"
"        sdy += g; sdyx += g * xh;\n"
"    }\n"
"    sdy = simd_sum(sdy); sdyx = simd_sum(sdyx);\n"
"    if (lane == 0u) { sm1[sg] = sdy; sm2[sg] = sdyx; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float t1 = (lane < 4u) ? sm1[lane] : 0.0f; float t2 = (lane < 4u) ? sm2[lane] : 0.0f; t1 = simd_sum(t1); t2 = simd_sum(t2); if (lane == 0u) { sm1[0] = t1; sm2[0] = t2; } }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float g_sdy = sm1[0]; float g_sdyx = sm2[0];\n"
"    if (tid == 0u) { if (p.need_dw) dw[c] = g_sdyx; if (p.need_db) db[c] = g_sdy; }\n"
"    if (p.need_dx) {\n"
"        float wc = p.has_w ? d_load_f(w, c, p.dt) : 1.0f; float inv_n = 1.0f / n;\n"
"        for (ulong i = tid; i < nhw; i += 128u) {\n"
"            ulong b = i / p.hw; ulong k = i % p.hw; ulong idx = (b * p.ch + c) * p.hw + k;\n"
"            float g = d_load_f(dy, idx, p.dt); float xh = (d_load_f(x, idx, p.dt) - m) * inv;\n"
"            d_store_f(dx, idx, wc * inv * (g - g_sdy * inv_n - xh * g_sdyx * inv_n), p.dt);\n"
"        }\n"
"    }\n"
"}\n"
"kernel void md_gn_fwd(device const void* x [[buffer(0)]], device const void* w [[buffer(1)]], device const void* bi [[buffer(2)]], device void* y [[buffer(3)]], device float* mo [[buffer(4)]], device float* ro [[buffer(5)]], constant Norm4P& p [[buffer(6)]], uint bg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(bg) >= p.batch * p.groups) return;\n"
"    ulong b = ulong(bg) / p.groups; ulong g = ulong(bg) % p.groups; ulong cpg = p.ch / p.groups; ulong span = cpg * p.hw; ulong base = (b*p.ch + g*cpg)*p.hw;\n"
"    threadgroup float tsm[4];\n"
"    float s = 0.0f; for (ulong k = tid; k < span; k += 128u) s += d_load_f(x, base+k, p.dt);\n"
"    s = simd_sum(s); if (lane == 0u) tsm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? tsm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) tsm[0] = tv / float(span); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float m = tsm[0]; float vs = 0.0f;\n"
"    for (ulong k = tid; k < span; k += 128u) { float d = d_load_f(x, base+k, p.dt)-m; vs += d*d; }\n"
"    vs = simd_sum(vs); if (lane == 0u) tsm[sg] = vs; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? tsm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) tsm[0] = rsqrt(tv / float(span) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = tsm[0];\n"
"    if (tid == 0u) { mo[bg] = m; ro[bg] = inv; }\n"
"    for (ulong k = tid; k < span; k += 128u) { ulong c = g*cpg + k/p.hw; float nv = (d_load_f(x,base+k,p.dt)-m)*inv; if (p.has_w) nv *= d_load_f(w,c,p.dt); if (p.has_b) nv += d_load_f(bi,c,p.dt); d_store_f(y, base+k, nv, p.dt); }\n"
"}\n"
"kernel void md_gn_bwd(device const void* dy [[buffer(0)]], device const void* x [[buffer(1)]], device const void* w [[buffer(2)]], device const float* mi [[buffer(3)]], device const float* ri [[buffer(4)]], device void* dx [[buffer(5)]], device atomic_float* dw [[buffer(6)]], device atomic_float* db [[buffer(7)]], constant Norm4P& p [[buffer(8)]], uint bg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(bg) >= p.batch * p.groups) return;\n"
"    ulong b = ulong(bg) / p.groups; ulong g = ulong(bg) % p.groups; ulong cpg = p.ch / p.groups; ulong span = cpg * p.hw; ulong base = (b*p.ch + g*cpg)*p.hw;\n"
"    float m = mi[bg]; float inv = ri[bg]; threadgroup float sm1[4]; threadgroup float sm2[4]; float s1 = 0.0f, s2 = 0.0f;\n"
"    for (ulong k = tid; k < span; k += 128u) {\n"
"        ulong c = g*cpg + k/p.hw; float gv = d_load_f(dy,base+k,p.dt); float xh = (d_load_f(x,base+k,p.dt)-m)*inv; float wc = p.has_w ? d_load_f(w,c,p.dt) : 1.0f;\n"
"        s1 += gv*wc; s2 += gv*wc*xh;\n"
"        if (p.need_dw) atomic_add_f(&dw[c], gv*xh); if (p.need_db) atomic_add_f(&db[c], gv);\n"
"    }\n"
"    s1 = simd_sum(s1); s2 = simd_sum(s2); if (lane == 0u) { sm1[sg] = s1; sm2[sg] = s2; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float t1 = (lane < 4u) ? sm1[lane] : 0.0f; float t2 = (lane < 4u) ? sm2[lane] : 0.0f; t1 = simd_sum(t1); t2 = simd_sum(t2); if (lane == 0u) { sm1[0] = t1; sm2[0] = t2; } }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (p.need_dx) {\n"
"        float inv_s = 1.0f / float(span); float gs1 = sm1[0]; float gs2 = sm2[0];\n"
"        for (ulong k = tid; k < span; k += 128u) {\n"
"            ulong c = g*cpg + k/p.hw; float gv = d_load_f(dy,base+k,p.dt); float xh = (d_load_f(x,base+k,p.dt)-m)*inv; float wc = p.has_w ? d_load_f(w,c,p.dt) : 1.0f;\n"
"            d_store_f(dx, base+k, (gv*wc - gs1*inv_s - xh*gs2*inv_s)*inv, p.dt);\n"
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
"kernel void md_softmax_bwd(device const void* dy [[buffer(0)]], device const void* y [[buffer(1)]], device void* dx [[buffer(2)]], constant AxisP& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(row) >= p.outer * p.inner) return;\n"
"    ulong o = ulong(row) / p.inner; ulong inn = ulong(row) % p.inner; ulong base = o * p.dim_size * p.inner + inn; threadgroup float sm_b[4];\n"
"    float dot = 0.0f; for (ulong d = tid; d < p.dim_size; d += 128u) dot += d_load_f(dy, base+d*p.inner, p.dt) * d_load_f(y, base+d*p.inner, p.dt);\n"
"    dot = simd_sum(dot); if (lane == 0u) sm_b[sg] = dot; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm_b[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) sm_b[0] = tv; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gdot = sm_b[0];\n"
"    for (ulong d = tid; d < p.dim_size; d += 128u) { ulong i = base+d*p.inner; d_store_f(dx, i, d_load_f(y,i,p.dt)*(d_load_f(dy,i,p.dt)-gdot), p.dt); }\n"
"}\n"
"struct CeP { ulong rows, vocab; long ignore_idx; int need_dl, dt; float ls, lscale, valid_cnt; };\n"
"kernel void md_ce_ext(device const void* logits [[buffer(0)]], device const long* targets [[buffer(1)]], device void* dlogits [[buffer(2)]], device atomic_float* loss_out [[buffer(3)]], constant CeP& p [[buffer(4)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint ntg [[threads_per_threadgroup]]) {\n"
"    if (ulong(r) >= p.rows) return; long tgt = targets[r]; ulong base = ulong(r) * p.vocab; threadgroup float sm_m[8]; threadgroup float sm_b[8]; threadgroup float sl_b[8];\n"
"    constexpr float LOG2E = 1.4426950408889634f;\n"
"    bool aligned4 = ((p.vocab & 3ul) == 0ul);\n"
"    ulong v4 = aligned4 ? (p.vocab >> 2) : 0ul;\n"
"    ulong tail0 = v4 << 2;\n"
"    if (tgt == p.ignore_idx || tgt < 0 || ulong(tgt) >= p.vocab) {\n"
"        if (p.need_dl) {\n"
"            if (aligned4 && p.dt == 0) { device float4* d4 = (device float4*)((device float*)dlogits + base); for (ulong c4 = tid; c4 < v4; c4 += ntg) d4[c4] = float4(0.0f); }\n"
"            else if (aligned4 && p.dt == 1) { device half4* d4 = (device half4*)((device half*)dlogits + base); for (ulong c4 = tid; c4 < v4; c4 += ntg) d4[c4] = half4(0.0h); }\n"
"            else if (aligned4 && p.dt == 2) { device ushort4* d4 = (device ushort4*)((device ushort*)dlogits + base); for (ulong c4 = tid; c4 < v4; c4 += ntg) d4[c4] = ushort4(0u); }\n"
"            for (ulong c = tail0 + tid; c < p.vocab; c += ntg) d_store_f(dlogits, base+c, 0.0f, p.dt);\n"
"        }\n"
"        return;\n"
"    }\n"
"    float mx = -3.4028235e38f; float sm = 0.0f; float sl = 0.0f; bool need_ls = (p.ls != 0.0f);\n"
"    if (aligned4 && p.dt == 0) {\n"
"        device const float4* l4 = (device const float4*)((device const float*)logits + base);\n"
"        for (ulong c4 = tid; c4 < v4; c4 += ntg) {\n"
"            float4 v = l4[c4]; float vm = max(max(v.x, v.y), max(v.z, v.w));\n"
"            if (vm > mx) { sm = (mx > -3.0e38f) ? sm * fast::exp2((mx - vm) * LOG2E) : 0.0f; mx = vm; }\n"
"            float4 e = fast::exp2((v - mx) * LOG2E); sm += (e.x + e.y) + (e.z + e.w);\n"
"            if (need_ls) sl += (v.x + v.y) + (v.z + v.w);\n"
"        }\n"
"    } else if (aligned4 && p.dt == 1) {\n"
"        device const half4* l4 = (device const half4*)((device const half*)logits + base);\n"
"        for (ulong c4 = tid; c4 < v4; c4 += ntg) {\n"
"            float4 v = float4(l4[c4]); float vm = max(max(v.x, v.y), max(v.z, v.w));\n"
"            if (vm > mx) { sm = (mx > -3.0e38f) ? sm * fast::exp2((mx - vm) * LOG2E) : 0.0f; mx = vm; }\n"
"            float4 e = fast::exp2((v - mx) * LOG2E); sm += (e.x + e.y) + (e.z + e.w);\n"
"            if (need_ls) sl += (v.x + v.y) + (v.z + v.w);\n"
"        }\n"
"    } else if (aligned4 && p.dt == 2) {\n"
"        device const ushort4* l4 = (device const ushort4*)((device const ushort*)logits + base);\n"
"        for (ulong c4 = tid; c4 < v4; c4 += ntg) {\n"
"            ushort4 raw = l4[c4];\n"
"            float4 v = float4(d_bf16_to_f32(raw.x), d_bf16_to_f32(raw.y), d_bf16_to_f32(raw.z), d_bf16_to_f32(raw.w));\n"
"            float vm = max(max(v.x, v.y), max(v.z, v.w));\n"
"            if (vm > mx) { sm = (mx > -3.0e38f) ? sm * fast::exp2((mx - vm) * LOG2E) : 0.0f; mx = vm; }\n"
"            float4 e = fast::exp2((v - mx) * LOG2E); sm += (e.x + e.y) + (e.z + e.w);\n"
"            if (need_ls) sl += (v.x + v.y) + (v.z + v.w);\n"
"        }\n"
"    } else {\n"
"        for (ulong c = tid; c < tail0; c += ntg) {\n"
"            float v = d_load_f(logits, base+c, p.dt);\n"
"            if (v > mx) { sm = (mx > -3.0e38f) ? sm * fast::exp2((mx - v) * LOG2E) : 0.0f; mx = v; }\n"
"            sm += fast::exp2((v - mx) * LOG2E); if (need_ls) sl += v;\n"
"        }\n"
"    }\n"
"    for (ulong c = tail0 + tid; c < p.vocab; c += ntg) {\n"
"        float v = d_load_f(logits, base+c, p.dt);\n"
"        if (v > mx) { sm = (mx > -3.0e38f) ? sm * fast::exp2((mx - v) * LOG2E) : 0.0f; mx = v; }\n"
"        sm += fast::exp2((v - mx) * LOG2E); if (need_ls) sl += v;\n"
"    }\n"
"    float sgm = simd_max(mx);\n"
"    float sgs = simd_sum((sgm > -3.0e38f && mx > -3.0e38f) ? sm * fast::exp2((mx - sgm) * LOG2E) : 0.0f);\n"
"    float sgl = need_ls ? simd_sum(sl) : 0.0f;\n"
"    uint nsg = ntg >> 5;\n"
"    if (lane == 0u) { sm_m[sg] = sgm; sm_b[sg] = sgs; sl_b[sg] = sgl; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        float lm = (lane < nsg) ? sm_m[lane] : -3.4028235e38f;\n"
"        float gm = simd_max(lm);\n"
"        float ls = (lane < nsg && gm > -3.0e38f && lm > -3.0e38f) ? sm_b[lane] * fast::exp2((lm - gm) * LOG2E) : 0.0f;\n"
"        float gs = simd_sum(ls);\n"
"        float ll = (need_ls && lane < nsg) ? sl_b[lane] : 0.0f;\n"
"        float gl = need_ls ? simd_sum(ll) : 0.0f;\n"
"        if (lane == 0u) { sm_m[0] = gm; sm_b[0] = gs; sl_b[0] = gl; }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gmax = sm_m[0]; float gsum = sm_b[0]; float glogits = sl_b[0];\n"
"    float ld = gmax + log(gsum); float inv_c = 1.0f / float(p.vocab); float inv_v = p.valid_cnt > 0.0f ? 1.0f/p.valid_cnt : 0.0f;\n"
"    if (tid == 0u) {\n"
"        float nll = -(d_load_f(logits, base+ulong(tgt), p.dt) - ld);\n"
"        float smooth = -(glogits*inv_c - ld);\n"
"        atomic_add_f(loss_out, ((1.0f-p.ls)*nll + p.ls*smooth)*inv_v);\n"
"    }\n"
"    if (p.need_dl) {\n"
"        float inv_s = 1.0f/gsum; float sc = p.lscale*inv_v; float base_oh = p.ls * inv_c; float wt_oh = 1.0f - p.ls;\n"
"        ulong tgt4 = ulong(tgt) >> 2; ulong tgt_rem = ulong(tgt) & 3u;\n"
"        if (aligned4 && p.dt == 0) {\n"
"            device const float4* l4 = (device const float4*)((device const float*)logits + base);\n"
"            device float4* d4 = (device float4*)((device float*)dlogits + base);\n"
"            for (ulong c4 = tid; c4 < v4; c4 += ntg) {\n"
"                float4 pr = fast::exp2((l4[c4] - gmax) * LOG2E) * inv_s - base_oh;\n"
"                if (c4 == tgt4) pr[tgt_rem] -= wt_oh;\n"
"                d4[c4] = pr * sc;\n"
"            }\n"
"        } else if (aligned4 && p.dt == 1) {\n"
"            device const half4* l4 = (device const half4*)((device const half*)logits + base);\n"
"            device half4* d4 = (device half4*)((device half*)dlogits + base);\n"
"            for (ulong c4 = tid; c4 < v4; c4 += ntg) {\n"
"                float4 pr = fast::exp2((float4(l4[c4]) - gmax) * LOG2E) * inv_s - base_oh;\n"
"                if (c4 == tgt4) pr[tgt_rem] -= wt_oh;\n"
"                d4[c4] = half4(pr * sc);\n"
"            }\n"
"        } else if (aligned4 && p.dt == 2) {\n"
"            device const ushort4* l4 = (device const ushort4*)((device const ushort*)logits + base);\n"
"            device ushort4* d4 = (device ushort4*)((device ushort*)dlogits + base);\n"
"            for (ulong c4 = tid; c4 < v4; c4 += ntg) {\n"
"                ushort4 raw = l4[c4];\n"
"                float4 v = float4(d_bf16_to_f32(raw.x), d_bf16_to_f32(raw.y), d_bf16_to_f32(raw.z), d_bf16_to_f32(raw.w));\n"
"                float4 pr = fast::exp2((v - gmax) * LOG2E) * inv_s - base_oh;\n"
"                if (c4 == tgt4) pr[tgt_rem] -= wt_oh;\n"
"                pr *= sc;\n"
"                d4[c4] = ushort4(d_f32_to_bf16(pr.x), d_f32_to_bf16(pr.y), d_f32_to_bf16(pr.z), d_f32_to_bf16(pr.w));\n"
"            }\n"
"        } else {\n"
"            for (ulong c = tid; c < tail0; c += ntg) {\n"
"                float pr = fast::exp2((d_load_f(logits, base+c, p.dt)-gmax)*LOG2E)*inv_s;\n"
"                float oh = (long(c) == tgt) ? 1.0f : 0.0f;\n"
"                d_store_f(dlogits, base+c, (pr - (wt_oh*oh + base_oh))*sc, p.dt);\n"
"            }\n"
"        }\n"
"        for (ulong c = tail0 + tid; c < p.vocab; c += ntg) {\n"
"            float pr = fast::exp2((d_load_f(logits, base+c, p.dt)-gmax)*LOG2E)*inv_s;\n"
"            float oh = (long(c) == tgt) ? 1.0f : 0.0f;\n"
"            d_store_f(dlogits, base+c, (pr - (wt_oh*oh + base_oh))*sc, p.dt);\n"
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
"struct SdpaP { ulong batch, heads, kvh, sq, sk, hd; int causal, has_mask, write_lse, dt; float scale; int mask_dt; ulong sb, sh, si, sj, window_size; };\n"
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
"    ulong min_k = (p.window_size > 0ul && (sq + 1ul) > p.window_size) ? (sq + 1ul - p.window_size) : 0ul;\n"
"    ulong mk = (p.causal && (sq+1)<p.sk) ? (sq+1) : p.sk;\n"
"    float mx = -3.4028235e38f;\n"
"    for (ulong sk = min_k; sk < mk; ++sk) {\n"
"        float dot = 0.0f; for (ulong d = 0; d < p.hd; ++d) dot += d_load_f(q, qo+d, p.dt) * d_load_f(k, kvb+sk*p.hd+d, p.dt);\n"
"        float sc = md_sdpa_score(dot * p.scale, m, p, b, h, sq, sk);\n"
"        if (p.has_mask && sc < -1.0e30f) continue;\n"
"        if (sc > mx) mx = sc;\n"
"    }\n"
"    float den = 0.0f; for (ulong d = 0; d < p.hd; ++d) d_store_f(out, qo+d, 0.0f, p.dt);\n"
"    for (ulong sk = min_k; sk < mk; ++sk) {\n"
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
"kernel void md_sdpa_bwd_delta(device const void* dout [[buffer(0)]], device const void* out [[buffer(1)]], device float* delta [[buffer(2)]], constant SdpaP& p [[buffer(3)]], uint bid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {\n"
"    ulong row = ulong(bid); if (row >= p.batch * p.heads * p.sq) return;\n"
"    float acc = 0.0f;\n"
"    if ((p.hd & 3ul) == 0ul) {\n"
"        ulong hd4 = p.hd >> 2; ulong qo4 = row * hd4;\n"
"        if (p.dt == 0) {\n"
"            device const float4* dof = (device const float4*)dout + qo4;\n"
"            device const float4* of = (device const float4*)out + qo4;\n"
"            for (ulong d4 = ulong(lane); d4 < hd4; d4 += 32ul) acc += dot(dof[d4], of[d4]);\n"
"        } else {\n"
"            for (ulong d4 = ulong(lane); d4 < hd4; d4 += 32ul) acc += dot(d_load_f4(dout, qo4 + d4, p.dt), d_load_f4(out, qo4 + d4, p.dt));\n"
"        }\n"
"    } else {\n"
"        ulong qo = row * p.hd;\n"
"        for (ulong d = ulong(lane); d < p.hd; d += 32) acc += d_load_f(dout, qo+d, p.dt) * d_load_f(out, qo+d, p.dt);\n"
"    }\n"
"    float s = simd_sum(acc); if (lane == 0) delta[row] = s;\n"
"}\n"
"kernel void md_sdpa_bwd_dq(device const void* dout [[buffer(0)]], device const void* q [[buffer(1)]], device const void* k [[buffer(2)]], device const void* v [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]], device void* dq [[buffer(6)]], constant SdpaP& p [[buffer(7)]], device const void* m [[buffer(8)]], uint bid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {\n"
"    ulong row = ulong(bid); if (row >= p.batch * p.heads * p.sq || p.kvh == 0 || p.hd == 0) return;\n"
"    ulong sq = row % p.sq; ulong bh = row / p.sq; ulong h = bh % p.heads; ulong b = bh / p.heads;\n"
"    ulong kvh = h / (p.heads / p.kvh); ulong qo = row * p.hd; ulong kvb = (b*p.kvh + kvh)*p.sk*p.hd;\n"
"    ulong min_k = (p.window_size > 0ul && (sq + 1ul) > p.window_size) ? (sq + 1ul - p.window_size) : 0ul;\n"
"    ulong mk = (p.causal && (sq+1)<p.sk) ? (sq+1) : p.sk; float l = lse[row]; float rd = delta[row];\n"
"    bool in_reg = (p.hd <= 128);\n"
"    float q0 = (ulong(lane)<p.hd) ? d_load_f(q, qo+lane, p.dt) : 0.0f;\n"
"    float q1 = (ulong(lane+32)<p.hd) ? d_load_f(q, qo+lane+32, p.dt) : 0.0f;\n"
"    float q2 = (ulong(lane+64)<p.hd) ? d_load_f(q, qo+lane+64, p.dt) : 0.0f;\n"
"    float q3 = (ulong(lane+96)<p.hd) ? d_load_f(q, qo+lane+96, p.dt) : 0.0f;\n"
"    float do0 = (ulong(lane)<p.hd) ? d_load_f(dout, qo+lane, p.dt) : 0.0f;\n"
"    float do1 = (ulong(lane+32)<p.hd) ? d_load_f(dout, qo+lane+32, p.dt) : 0.0f;\n"
"    float do2 = (ulong(lane+64)<p.hd) ? d_load_f(dout, qo+lane+64, p.dt) : 0.0f;\n"
"    float do3 = (ulong(lane+96)<p.hd) ? d_load_f(dout, qo+lane+96, p.dt) : 0.0f;\n"
"    float dq0=0.0f, dq1=0.0f, dq2=0.0f, dq3=0.0f;\n"
"    if (!in_reg) { for (ulong d = ulong(lane); d < p.hd; d += 32) d_store_f(dq, qo+d, 0.0f, p.dt); }\n"
"    for (ulong sk = min_k; sk < mk; ++sk) {\n"
"        ulong kr = kvb + sk * p.hd; float dqk = 0.0f; float ddv = 0.0f;\n"
"        if (in_reg) {\n"
"            if (ulong(lane)<p.hd) { dqk += q0*d_load_f(k, kr+lane, p.dt); ddv += do0*d_load_f(v, kr+lane, p.dt); }\n"
"            if (ulong(lane+32)<p.hd) { dqk += q1*d_load_f(k, kr+lane+32, p.dt); ddv += do1*d_load_f(v, kr+lane+32, p.dt); }\n"
"            if (ulong(lane+64)<p.hd) { dqk += q2*d_load_f(k, kr+lane+64, p.dt); ddv += do2*d_load_f(v, kr+lane+64, p.dt); }\n"
"            if (ulong(lane+96)<p.hd) { dqk += q3*d_load_f(k, kr+lane+96, p.dt); ddv += do3*d_load_f(v, kr+lane+96, p.dt); }\n"
"        } else { for (ulong d = ulong(lane); d < p.hd; d += 32) { dqk += d_load_f(q, qo+d, p.dt)*d_load_f(k, kr+d, p.dt); ddv += d_load_f(dout, qo+d, p.dt)*d_load_f(v, kr+d, p.dt); } }\n"
"        float sc = md_sdpa_score(simd_sum(dqk) * p.scale, m, p, b, h, sq, sk);\n"
"        if (p.has_mask && sc < -1.0e30f) continue;\n"
"        float pr = exp(sc - l); float ds = pr * (simd_sum(ddv) - rd) * p.scale;\n"
"        if (in_reg) {\n"
"            if (ulong(lane)<p.hd) dq0 += ds*d_load_f(k, kr+lane, p.dt);\n"
"            if (ulong(lane+32)<p.hd) dq1 += ds*d_load_f(k, kr+lane+32, p.dt);\n"
"            if (ulong(lane+64)<p.hd) dq2 += ds*d_load_f(k, kr+lane+64, p.dt);\n"
"            if (ulong(lane+96)<p.hd) dq3 += ds*d_load_f(k, kr+lane+96, p.dt);\n"
"        } else { for (ulong d = ulong(lane); d < p.hd; d += 32) d_store_f(dq, qo+d, d_load_f(dq, qo+d, p.dt) + ds*d_load_f(k, kr+d, p.dt), p.dt); }\n"
"    }\n"
"    if (in_reg) {\n"
"        if (ulong(lane)<p.hd) d_store_f(dq, qo+lane, dq0, p.dt);\n"
"        if (ulong(lane+32)<p.hd) d_store_f(dq, qo+lane+32, dq1, p.dt);\n"
"        if (ulong(lane+64)<p.hd) d_store_f(dq, qo+lane+64, dq2, p.dt);\n"
"        if (ulong(lane+96)<p.hd) d_store_f(dq, qo+lane+96, dq3, p.dt);\n"
"    }\n"
"}\n"
"kernel void md_sdpa_bwd_dkv(device const void* dout [[buffer(0)]], device const void* q [[buffer(1)]], device const void* k [[buffer(2)]], device const void* v [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]], device void* dk [[buffer(6)]], device void* dv [[buffer(7)]], constant SdpaP& p [[buffer(8)]], device const void* m [[buffer(9)]], uint bid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {\n"
"    ulong row = ulong(bid); if (row >= p.batch * p.kvh * p.sk || p.kvh == 0 || p.hd == 0) return;\n"
"    ulong sk = row % p.sk; ulong bkv = row / p.sk; ulong kvh = bkv % p.kvh; ulong b = bkv / p.kvh;\n"
"    ulong group = p.heads / p.kvh; ulong kvr = row * p.hd; ulong min_sq = p.causal ? sk : 0ul;\n"
"    ulong max_sq = (p.window_size > 0ul && sk + p.window_size < p.sq) ? (sk + p.window_size) : p.sq;\n"
"    bool in_reg = (p.hd <= 128);\n"
"    float k0 = (ulong(lane)<p.hd) ? d_load_f(k, kvr+lane, p.dt) : 0.0f;\n"
"    float k1 = (ulong(lane+32)<p.hd) ? d_load_f(k, kvr+lane+32, p.dt) : 0.0f;\n"
"    float k2 = (ulong(lane+64)<p.hd) ? d_load_f(k, kvr+lane+64, p.dt) : 0.0f;\n"
"    float k3 = (ulong(lane+96)<p.hd) ? d_load_f(k, kvr+lane+96, p.dt) : 0.0f;\n"
"    float v0 = (ulong(lane)<p.hd) ? d_load_f(v, kvr+lane, p.dt) : 0.0f;\n"
"    float v1 = (ulong(lane+32)<p.hd) ? d_load_f(v, kvr+lane+32, p.dt) : 0.0f;\n"
"    float v2 = (ulong(lane+64)<p.hd) ? d_load_f(v, kvr+lane+64, p.dt) : 0.0f;\n"
"    float v3 = (ulong(lane+96)<p.hd) ? d_load_f(v, kvr+lane+96, p.dt) : 0.0f;\n"
"    float dk0=0.0f, dk1=0.0f, dk2=0.0f, dk3=0.0f, dv0=0.0f, dv1=0.0f, dv2=0.0f, dv3=0.0f;\n"
"    if (!in_reg) { for (ulong d = ulong(lane); d < p.hd; d += 32) { d_store_f(dk, kvr+d, 0.0f, p.dt); d_store_f(dv, kvr+d, 0.0f, p.dt); } }\n"
"    for (ulong g = 0; g < group; ++g) {\n"
"        ulong h = kvh * group + g; ulong qh = (b * p.heads + h) * p.sq;\n"
"        for (ulong sq = min_sq; sq < max_sq; ++sq) {\n"
"            ulong qid = qh + sq; ulong qr = qid * p.hd; float dqk = 0.0f; float ddv = 0.0f;\n"
"            if (in_reg) {\n"
"                if (ulong(lane)<p.hd) { dqk += d_load_f(q, qr+lane, p.dt)*k0; ddv += d_load_f(dout, qr+lane, p.dt)*v0; }\n"
"                if (ulong(lane+32)<p.hd) { dqk += d_load_f(q, qr+lane+32, p.dt)*k1; ddv += d_load_f(dout, qr+lane+32, p.dt)*v1; }\n"
"                if (ulong(lane+64)<p.hd) { dqk += d_load_f(q, qr+lane+64, p.dt)*k2; ddv += d_load_f(dout, qr+lane+64, p.dt)*v2; }\n"
"                if (ulong(lane+96)<p.hd) { dqk += d_load_f(q, qr+lane+96, p.dt)*k3; ddv += d_load_f(dout, qr+lane+96, p.dt)*v3; }\n"
"            } else { for (ulong d = ulong(lane); d < p.hd; d += 32) { dqk += d_load_f(q, qr+d, p.dt)*d_load_f(k, kvr+d, p.dt); ddv += d_load_f(dout, qr+d, p.dt)*d_load_f(v, kvr+d, p.dt); } }\n"
"            float sc = md_sdpa_score(simd_sum(dqk) * p.scale, m, p, b, h, sq, sk);\n"
"            if (p.has_mask && sc < -1.0e30f) continue;\n"
"            float pr = exp(sc - lse[qid]); float ds = pr * (simd_sum(ddv) - delta[qid]) * p.scale;\n"
"            if (in_reg) {\n"
"                if (ulong(lane)<p.hd) { dv0 += pr*d_load_f(dout, qr+lane, p.dt); dk0 += ds*d_load_f(q, qr+lane, p.dt); }\n"
"                if (ulong(lane+32)<p.hd) { dv1 += pr*d_load_f(dout, qr+lane+32, p.dt); dk1 += ds*d_load_f(q, qr+lane+32, p.dt); }\n"
"                if (ulong(lane+64)<p.hd) { dv2 += pr*d_load_f(dout, qr+lane+64, p.dt); dk2 += ds*d_load_f(q, qr+lane+64, p.dt); }\n"
"                if (ulong(lane+96)<p.hd) { dv3 += pr*d_load_f(dout, qr+lane+96, p.dt); dk3 += ds*d_load_f(q, qr+lane+96, p.dt); }\n"
"            } else { for (ulong d = ulong(lane); d < p.hd; d += 32) { d_store_f(dv, kvr+d, d_load_f(dv, kvr+d, p.dt)+pr*d_load_f(dout, qr+d, p.dt), p.dt); d_store_f(dk, kvr+d, d_load_f(dk, kvr+d, p.dt)+ds*d_load_f(q, qr+d, p.dt), p.dt); } }\n"
"        }\n"
"    }\n"
"    if (in_reg) {\n"
"        if (ulong(lane)<p.hd) { d_store_f(dk, kvr+lane, dk0, p.dt); d_store_f(dv, kvr+lane, dv0, p.dt); }\n"
"        if (ulong(lane+32)<p.hd) { d_store_f(dk, kvr+lane+32, dk1, p.dt); d_store_f(dv, kvr+lane+32, dv1, p.dt); }\n"
"        if (ulong(lane+64)<p.hd) { d_store_f(dk, kvr+lane+64, dk2, p.dt); d_store_f(dv, kvr+lane+64, dv2, p.dt); }\n"
"        if (ulong(lane+96)<p.hd) { d_store_f(dk, kvr+lane+96, dk3, p.dt); d_store_f(dv, kvr+lane+96, dv3, p.dt); }\n"
"    }\n"
"}\n"
"template <typename T, uint HD, uint BR, uint BC>\n"
"inline void md_fa_fwd_impl(\n"
"    device const void* q, device const void* k, device const void* v, device const void* m,\n"
"    device void* out, device float* lse, constant SdpaP& p,\n"
"    uint2 bid, uint tid, uint lane, uint sg,\n"
"    threadgroup T* smQ, threadgroup T* smKV, threadgroup float* smS, threadgroup T* smP\n"
") {\n"
"    constexpr uint DS = HD + (sizeof(T) == 2 ? 8u : 4u);\n"
"    constexpr uint SS = BC + 4u;\n"
"    constexpr uint NTG = (BR / 8u) * 32u;\n"
"    constexpr uint NT = HD / 8u;\n"
"    constexpr uint CT = BC / 8u;\n"
"    constexpr float LOG2E = 1.4426950408889634f;\n"
"    ulong bh = ulong(bid.y);\n"
"    ulong t0 = ulong(bid.x) * BR;\n"
"    if (bh >= p.batch * p.heads || t0 >= p.sq) return;\n"
"    ulong h = bh % p.heads;\n"
"    ulong b = bh / p.heads;\n"
"    ulong kvh = h / (p.heads / p.kvh);\n"
"    ulong q_hb = bh * p.sq * HD;\n"
"    ulong kv_hb = (b * p.kvh + kvh) * p.sk * HD;\n"
"    ulong min_valid = (p.window_size > 0ul && t0 + 1ul > p.window_size) ? (t0 + 1ul - p.window_size) : 0ul;\n"
"    ulong k_start = (min_valid / BC) * BC;\n"
"    ulong max_valid = p.causal ? min(t0 + BR, p.sk) : p.sk;\n"
"    for (uint i = tid; i < BR * (HD / 4u); i += NTG) {\n"
"        uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u;\n"
"        ulong sq = t0 + r;\n"
"        if (sq < p.sq) {\n"
"            ulong base = q_hb + sq * HD + c4;\n"
"            if (p.dt == 0) { float4 qv = *((device const float4*)((device const float*)q + base)); for (uint j = 0; j < 4; ++j) smQ[r * DS + c4 + j] = (T)qv[j]; }\n"
"            else if (p.dt == 1) { half4 qv = *((device const half4*)((device const half*)q + base)); for (uint j = 0; j < 4; ++j) smQ[r * DS + c4 + j] = (T)qv[j]; }\n"
"            else { for (uint j = 0; j < 4; ++j) smQ[r * DS + c4 + j] = (T)d_load_f(q, base + j, p.dt); }\n"
"        } else {\n"
"            for (uint j = 0; j < 4; ++j) smQ[r * DS + c4 + j] = (T)0;\n"
"        }\n"
"    }\n"
"    float row_m[8], row_l[8], row_corr[8];\n"
"    for (uint r = 0; r < 8u; ++r) { row_m[r] = -3.4028235e38f; row_l[r] = 0.0f; row_corr[r] = 0.0f; }\n"
"    simdgroup_matrix<float, 8, 8> o_acc[NT];\n"
"    for (uint i = 0; i < NT; ++i) o_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    uint sg_r = sg * 8u;\n"
"    for (ulong bc = k_start; bc < max_valid; bc += BC) {\n"
"        for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"            uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u;\n"
"            ulong sk = bc + r;\n"
"            if (sk < max_valid) {\n"
"                ulong base = kv_hb + sk * HD + c4;\n"
"                if (p.dt == 0) { float4 kv = *((device const float4*)((device const float*)k + base)); for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)kv[j]; }\n"
"                else if (p.dt == 1) { half4 kv = *((device const half4*)((device const half*)k + base)); for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)kv[j]; }\n"
"                else { for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)d_load_f(k, base + j, p.dt); }\n"
"            } else {\n"
"                for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)0;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        simdgroup_matrix<float, 8, 8> s_acc[CT];\n"
"        for (uint ci = 0; ci < CT; ++ci) s_acc[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"        for (uint kk = 0; kk < HD; kk += 8u) {\n"
"            simdgroup_matrix<T, 8, 8> qm;\n"
"            simdgroup_load(qm, smQ + sg_r * DS + kk, DS);\n"
"            for (uint ci = 0; ci < CT; ++ci) {\n"
"                simdgroup_matrix<T, 8, 8> km;\n"
"                simdgroup_load(km, smKV + (ci * 8u) * DS + kk, DS, ulong2(0u, 0u), true);\n"
"                simdgroup_multiply_accumulate(s_acc[ci], qm, km, s_acc[ci]);\n"
"            }\n"
"        }\n"
"        for (uint ci = 0; ci < CT; ++ci) simdgroup_store(s_acc[ci], smS + sg_r * SS + ci * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint r = 0; r < 8u; ++r) {\n"
"            ulong sq = t0 + sg_r + r;\n"
"            bool row_ok = (sq < p.sq);\n"
"            float m_tile = -3.4028235e38f;\n"
"            if (BC == 32u) {\n"
"                ulong sk = bc + lane;\n"
"                bool vk = row_ok && (sk < max_valid) && (!p.causal || sk <= sq) && (p.window_size == 0ul || sk + p.window_size > sq);\n"
"                float sc = vk ? md_sdpa_score(smS[(sg_r + r) * SS + lane] * p.scale, m, p, b, h, sq, sk) : -3.4028235e38f;\n"
"                if (p.has_mask && sc < -1.0e30f) vk = false;\n"
"                m_tile = simd_max(vk ? sc : -3.4028235e38f);\n"
"                float m_new = max(row_m[r], m_tile);\n"
"                float corr = (m_new > -3.0e38f && row_m[r] > -3.0e38f) ? fast::exp2((row_m[r] - m_new) * LOG2E) : 0.0f;\n"
"                float pr = (vk && m_new > -3.0e38f) ? fast::exp2((sc - m_new) * LOG2E) : 0.0f;\n"
"                row_l[r] = row_l[r] * corr + simd_sum(pr);\n"
"                row_m[r] = m_new; row_corr[r] = corr;\n"
"                smP[(sg_r + r) * SS + lane] = (T)pr;\n"
"            } else {\n"
"                bool active = (lane < BC);\n"
"                ulong sk = bc + lane;\n"
"                bool vk = active && row_ok && (sk < max_valid) && (!p.causal || sk <= sq) && (p.window_size == 0ul || sk + p.window_size > sq);\n"
"                float sc = vk ? md_sdpa_score(smS[(sg_r + r) * SS + lane] * p.scale, m, p, b, h, sq, sk) : -3.4028235e38f;\n"
"                if (p.has_mask && sc < -1.0e30f) vk = false;\n"
"                m_tile = simd_max(vk ? sc : -3.4028235e38f);\n"
"                float m_new = max(row_m[r], m_tile);\n"
"                float corr = (m_new > -3.0e38f && row_m[r] > -3.0e38f) ? fast::exp2((row_m[r] - m_new) * LOG2E) : 0.0f;\n"
"                float pr = (vk && m_new > -3.0e38f) ? fast::exp2((sc - m_new) * LOG2E) : 0.0f;\n"
"                row_l[r] = row_l[r] * corr + simd_sum(pr);\n"
"                row_m[r] = m_new; row_corr[r] = corr;\n"
"                if (active) smP[(sg_r + r) * SS + lane] = (T)pr;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"            uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u;\n"
"            ulong sk = bc + r;\n"
"            if (sk < max_valid) {\n"
"                ulong base = kv_hb + sk * HD + c4;\n"
"                if (p.dt == 0) { float4 vv = *((device const float4*)((device const float*)v + base)); for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)vv[j]; }\n"
"                else if (p.dt == 1) { half4 vv = *((device const half4*)((device const half*)v + base)); for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)vv[j]; }\n"
"                else { for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)d_load_f(v, base + j, p.dt); }\n"
"            } else {\n"
"                for (uint j = 0; j < 4; ++j) smKV[r * DS + c4 + j] = (T)0;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        constexpr uint ST_BLK = (BC == 32u) ? 32u : 16u;\n"
"        constexpr uint ST_T = ST_BLK / 8u;\n"
"        uint sgm_r = ((lane >> 1) & 3u) + ((lane >> 4) << 2);\n"
"        float rc = row_corr[sgm_r];\n"
"        for (uint c0 = 0; c0 < HD; c0 += ST_BLK) {\n"
"            if (bc > k_start) {\n"
"                for (uint st = 0; st < ST_T; ++st) {\n"
"                    o_acc[(c0 / 8u) + st].thread_elements()[0] *= rc;\n"
"                    o_acc[(c0 / 8u) + st].thread_elements()[1] *= rc;\n"
"                }\n"
"            }\n"
"            for (uint kk = 0; kk < BC; kk += 8u) {\n"
"                simdgroup_matrix<T, 8, 8> pm;\n"
"                simdgroup_load(pm, smP + sg_r * SS + kk, SS);\n"
"                for (uint st = 0; st < ST_T; ++st) {\n"
"                    simdgroup_matrix<T, 8, 8> vm;\n"
"                    simdgroup_load(vm, smKV + kk * DS + c0 + st * 8u, DS);\n"
"                    simdgroup_multiply_accumulate(o_acc[(c0 / 8u) + st], pm, vm, o_acc[(c0 / 8u) + st]);\n"
"                }\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    constexpr uint ST_BLK = (BC == 32u) ? 32u : 16u;\n"
"    constexpr uint ST_T = ST_BLK / 8u;\n"
"    for (uint c0 = 0; c0 < HD; c0 += ST_BLK) {\n"
"        for (uint st = 0; st < ST_T; ++st) simdgroup_store(o_acc[(c0 / 8u) + st], smS + sg_r * SS + st * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (lane < ST_BLK) {\n"
"            for (uint r = 0; r < 8u; ++r) {\n"
"                ulong sq = t0 + sg_r + r;\n"
"                if (sq < p.sq) {\n"
"                    float inv = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;\n"
"                    d_store_f(out, q_hb + sq * HD + c0 + lane, smS[(sg_r + r) * SS + lane] * inv, p.dt);\n"
"                }\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (p.write_lse != 0 && lane == 0u) {\n"
"        for (uint r = 0; r < 8u; ++r) {\n"
"            ulong sq = t0 + sg_r + r;\n"
"            if (sq < p.sq) lse[bh * p.sq + sq] = (row_l[r] > 0.0f) ? (row_m[r] + log(row_l[r])) : row_m[r];\n"
"        }\n"
"    }\n"
"}\n"
"#define DEFINE_MD_FA_FWD(NAME, T, HD, BR, BC) \\\n"
"kernel void NAME(device const void* q [[buffer(0)]], device const void* k [[buffer(1)]], device const void* v [[buffer(2)]], device const void* m [[buffer(3)]], device void* out [[buffer(4)]], device float* lse [[buffer(5)]], constant SdpaP& p [[buffer(6)]], uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \\\n"
"    constexpr uint DS = (HD) + (sizeof(T) == 2 ? 8u : 4u); \\\n"
"    threadgroup T smQ[(BR) * DS]; threadgroup T smKV[(BC) * DS]; threadgroup float smS[(BR) * ((BC) + 4u)]; threadgroup T smP[(BR) * ((BC) + 4u)]; \\\n"
"    md_fa_fwd_impl<T, HD, BR, BC>(q, k, v, m, out, lse, p, bid, tid, lane, sg, smQ, smKV, smS, smP); \\\n"
"}\n"
"DEFINE_MD_FA_FWD(md_sdpa_fwd_fa32_f32, float, 32u, 32u, 32u)\n"
"DEFINE_MD_FA_FWD(md_sdpa_fwd_fa64_f32, float, 64u, 32u, 32u)\n"
"DEFINE_MD_FA_FWD(md_sdpa_fwd_fa128_f32, float, 128u, 32u, 16u)\n"
"DEFINE_MD_FA_FWD(md_sdpa_fwd_fa32_f16, half, 32u, 32u, 32u)\n"
"DEFINE_MD_FA_FWD(md_sdpa_fwd_fa64_f16, half, 64u, 32u, 32u)\n"
"DEFINE_MD_FA_FWD(md_sdpa_fwd_fa128_f16, half, 128u, 32u, 32u)\n"
"template <typename T, uint HD, uint BR, uint BC, bool SPLIT_KV>\n"
"inline void md_fa_bwd_dq_impl(\n"
"    device const void* dout, device const void* q, device const void* k, device const void* v,\n"
"    device const float* lse, device const float* delta, device void* dq, constant SdpaP& p, device const void* m,\n"
"    uint2 bid, uint tid, uint lane, uint sg,\n"
"    threadgroup T* smQ, threadgroup T* smDO, threadgroup T* smK, threadgroup T* smV, threadgroup float* smS, threadgroup T* smP\n"
") {\n"
"    constexpr uint DS = HD + (sizeof(T) == 2 ? 8u : 4u);\n"
"    constexpr uint SS = BC + 4u;\n"
"    constexpr uint NTG = (BR / 8u) * 32u;\n"
"    constexpr uint NT = HD / 8u;\n"
"    constexpr uint CT = BC / 8u;\n"
"    constexpr float LOG2E = 1.4426950408889634f;\n"
"    ulong bh = ulong(bid.y); ulong t0 = ulong(bid.x) * BR;\n"
"    if (bh >= p.batch * p.heads || t0 >= p.sq) return;\n"
"    ulong h = bh % p.heads; ulong b = bh / p.heads;\n"
"    ulong kvh = h / (p.heads / p.kvh);\n"
"    ulong q_hb = bh * p.sq * HD; ulong kv_hb = (b * p.kvh + kvh) * p.sk * HD;\n"
"    ulong min_valid = (p.window_size > 0ul && t0 + 1ul > p.window_size) ? (t0 + 1ul - p.window_size) : 0ul;\n"
"    ulong k_start = (min_valid / BC) * BC;\n"
"    ulong max_valid = p.causal ? min(t0 + BR, p.sk) : p.sk;\n"
"    for (uint i = tid; i < BR * (HD / 4u); i += NTG) {\n"
"        uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sq = t0 + r;\n"
"        if (sq < p.sq) {\n"
"            ulong base = q_hb + sq * HD + c4;\n"
"            if (p.dt == 0) { float4 qv = *((device const float4*)((device const float*)q + base)); float4 dv = *((device const float4*)((device const float*)dout + base)); for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)qv[j]; smDO[r*DS+c4+j]=(T)dv[j]; } }\n"
"            else if (p.dt == 1) { half4 qv = *((device const half4*)((device const half*)q + base)); half4 dv = *((device const half4*)((device const half*)dout + base)); for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)qv[j]; smDO[r*DS+c4+j]=(T)dv[j]; } }\n"
"            else { for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)d_load_f(q,base+j,p.dt); smDO[r*DS+c4+j]=(T)d_load_f(dout,base+j,p.dt); } }\n"
"        } else {\n"
"            for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)0; smDO[r*DS+c4+j]=(T)0; }\n"
"        }\n"
"    }\n"
"    uint sg_r = sg * 8u;\n"
"    float r_lse[8], r_del[8];\n"
"    for (uint r = 0; r < 8u; ++r) { ulong sq = t0 + sg_r + r; r_lse[r] = (sq < p.sq) ? lse[bh * p.sq + sq] : 0.0f; r_del[r] = (sq < p.sq) ? delta[bh * p.sq + sq] : 0.0f; }\n"
"    simdgroup_matrix<float, 8, 8> dq_acc[NT];\n"
"    for (uint i = 0; i < NT; ++i) dq_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    for (ulong bc = k_start; bc < max_valid; bc += BC) {\n"
"        for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"            uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sk = bc + r;\n"
"            if (sk < max_valid) {\n"
"                ulong base = kv_hb + sk * HD + c4;\n"
"                if (p.dt == 0) {\n"
"                    float4 kv = *((device const float4*)((device const float*)k + base)); for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)kv[j];\n"
"                    if (SPLIT_KV) { float4 vv = *((device const float4*)((device const float*)v + base)); for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                } else if (p.dt == 1) {\n"
"                    half4 kv = *((device const half4*)((device const half*)k + base)); for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)kv[j];\n"
"                    if (SPLIT_KV) { half4 vv = *((device const half4*)((device const half*)v + base)); for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                } else {\n"
"                    for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)d_load_f(k,base+j,p.dt);\n"
"                    if (SPLIT_KV) { for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)d_load_f(v,base+j,p.dt); }\n"
"                }\n"
"            } else { for (uint j = 0; j < 4; ++j) { smK[r*DS+c4+j]=(T)0; if (SPLIT_KV) smV[r*DS+c4+j]=(T)0; } }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        simdgroup_matrix<float, 8, 8> s_acc[CT];\n"
"        for (uint ci = 0; ci < CT; ++ci) s_acc[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"        for (uint kk = 0; kk < HD; kk += 8u) {\n"
"            simdgroup_matrix<T, 8, 8> qm; simdgroup_load(qm, smQ + sg_r * DS + kk, DS);\n"
"            for (uint ci = 0; ci < CT; ++ci) { simdgroup_matrix<T, 8, 8> km; simdgroup_load(km, smK + ci*8u*DS + kk, DS, ulong2(0,0), true); simdgroup_multiply_accumulate(s_acc[ci], qm, km, s_acc[ci]); }\n"
"        }\n"
"        for (uint ci = 0; ci < CT; ++ci) simdgroup_store(s_acc[ci], smS + sg_r * SS + ci * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (lane < BC) {\n"
"            ulong sk = bc + lane;\n"
"            for (uint r = 0; r < 8u; ++r) {\n"
"                ulong sq = t0 + sg_r + r;\n"
"                bool vk = (sq < p.sq) && (sk < max_valid) && (!p.causal || sk <= sq) && (p.window_size == 0ul || sk + p.window_size > sq);\n"
"                float sc = vk ? md_sdpa_score(smS[(sg_r + r) * SS + lane] * p.scale, m, p, b, h, sq, sk) : -3.4028235e38f;\n"
"                if (p.has_mask && sc < -1.0e30f) vk = false;\n"
"                float pr = vk ? fast::exp2((sc - r_lse[r]) * LOG2E) : 0.0f;\n"
"                smP[(sg_r + r) * SS + lane] = (T)pr;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (!SPLIT_KV) {\n"
"            for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"                uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sk = bc + r;\n"
"                if (sk < max_valid) {\n"
"                    ulong base = kv_hb + sk * HD + c4;\n"
"                    if (p.dt == 0) { float4 vv = *((device const float4*)((device const float*)v + base)); for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                    else if (p.dt == 1) { half4 vv = *((device const half4*)((device const half*)v + base)); for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                    else { for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)d_load_f(v,base+j,p.dt); }\n"
"                } else { for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)0; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        for (uint ci = 0; ci < CT; ++ci) s_acc[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"        for (uint kk = 0; kk < HD; kk += 8u) {\n"
"            simdgroup_matrix<T, 8, 8> dm; simdgroup_load(dm, smDO + sg_r * DS + kk, DS);\n"
"            for (uint ci = 0; ci < CT; ++ci) { simdgroup_matrix<T, 8, 8> vm; simdgroup_load(vm, smV + ci*8u*DS + kk, DS, ulong2(0,0), true); simdgroup_multiply_accumulate(s_acc[ci], dm, vm, s_acc[ci]); }\n"
"        }\n"
"        for (uint ci = 0; ci < CT; ++ci) simdgroup_store(s_acc[ci], smS + sg_r * SS + ci * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (lane < BC) {\n"
"            for (uint r = 0; r < 8u; ++r) {\n"
"                float pr = float(smP[(sg_r + r) * SS + lane]);\n"
"                float dS = pr * (smS[(sg_r + r) * SS + lane] - r_del[r]);\n"
"                smP[(sg_r + r) * SS + lane] = (T)dS;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (!SPLIT_KV) {\n"
"            for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"                uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sk = bc + r;\n"
"                if (sk < max_valid) {\n"
"                    ulong base = kv_hb + sk * HD + c4;\n"
"                    if (p.dt == 0) { float4 kv = *((device const float4*)((device const float*)k + base)); for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)kv[j]; }\n"
"                    else if (p.dt == 1) { half4 kv = *((device const half4*)((device const half*)k + base)); for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)kv[j]; }\n"
"                    else { for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)d_load_f(k,base+j,p.dt); }\n"
"                } else { for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)0; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        for (uint kk = 0; kk < BC; kk += 8u) {\n"
"            simdgroup_matrix<T, 8, 8> dsm; simdgroup_load(dsm, smP + sg_r * SS + kk, SS);\n"
"            for (uint ci = 0; ci < NT; ++ci) {\n"
"                simdgroup_matrix<T, 8, 8> km; simdgroup_load(km, smK + kk * DS + ci * 8u, DS);\n"
"                simdgroup_multiply_accumulate(dq_acc[ci], dsm, km, dq_acc[ci]);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    constexpr uint ST_BLK = (BC == 32u) ? 32u : 16u;\n"
"    constexpr uint ST_T = ST_BLK / 8u;\n"
"    for (uint c0 = 0; c0 < HD; c0 += ST_BLK) {\n"
"        for (uint st = 0; st < ST_T; ++st) simdgroup_store(dq_acc[(c0 / 8u) + st], smS + sg_r * SS + st * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (lane < ST_BLK) {\n"
"            for (uint r = 0; r < 8u; ++r) {\n"
"                ulong sq = t0 + sg_r + r;\n"
"                if (sq < p.sq) d_store_f(dq, q_hb + sq * HD + c0 + lane, smS[(sg_r + r) * SS + lane] * p.scale, p.dt);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"#define DEFINE_MD_FA_BWD_DQ(NAME, T, HD, BR, BC, SKV) \\\n"
"kernel void NAME(device const void* dout [[buffer(0)]], device const void* q [[buffer(1)]], device const void* k [[buffer(2)]], device const void* v [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]], device void* dq [[buffer(6)]], constant SdpaP& p [[buffer(7)]], device const void* m [[buffer(8)]], uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \\\n"
"    constexpr uint DS = (HD) + (sizeof(T) == 2 ? 8u : 4u); \\\n"
"    threadgroup T smQ[(BR) * DS]; threadgroup T smDO[(BR) * DS]; threadgroup T smK[(BC) * DS]; threadgroup T smV[(SKV) ? ((BC) * DS) : 1u]; threadgroup float smS[(BR) * ((BC) + 4u)]; threadgroup T smP[(BR) * ((BC) + 4u)]; \\\n"
"    md_fa_bwd_dq_impl<T, HD, BR, BC, SKV>(dout, q, k, v, lse, delta, dq, p, m, bid, tid, lane, sg, smQ, smDO, smK, (SKV) ? smV : smK, smS, smP); \\\n"
"}\n"
"DEFINE_MD_FA_BWD_DQ(md_sdpa_bwd_dq_fa32_f32, float, 32u, 32u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DQ(md_sdpa_bwd_dq_fa64_f32, float, 64u, 16u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DQ(md_sdpa_bwd_dq_fa128_f32, float, 128u, 16u, 16u, false)\n"
"DEFINE_MD_FA_BWD_DQ(md_sdpa_bwd_dq_fa32_f16, half, 32u, 32u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DQ(md_sdpa_bwd_dq_fa64_f16, half, 64u, 32u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DQ(md_sdpa_bwd_dq_fa128_f16, half, 128u, 16u, 32u, true)\n"
"template <typename T, uint HD, uint BR, uint BC, bool SPLIT_KV>\n"
"inline void md_fa_bwd_dkv_impl(\n"
"    device const void* dout, device const void* q, device const void* k, device const void* v,\n"
"    device const float* lse, device const float* delta, device void* dk, device void* dv,\n"
"    constant SdpaP& p, device const void* m,\n"
"    uint2 bid, uint tid, uint lane, uint sg,\n"
"    threadgroup T* smQ, threadgroup T* smDO, threadgroup T* smK, threadgroup T* smV, threadgroup float* smS, threadgroup T* smP\n"
") {\n"
"    constexpr uint DS = HD + (sizeof(T) == 2 ? 8u : 4u);\n"
"    constexpr uint SS = BC + 4u;\n"
"    constexpr uint NSG = BC / 8u;\n"
"    constexpr uint NTG = NSG * 32u;\n"
"    constexpr uint NT = HD / 8u;\n"
"    constexpr uint RT = BR / 8u;\n"
"    constexpr float LOG2E = 1.4426950408889634f;\n"
"    ulong bkv = ulong(bid.y); ulong k0 = ulong(bid.x) * BC;\n"
"    if (bkv >= p.batch * p.kvh || k0 >= p.sk) return;\n"
"    ulong kvh = bkv % p.kvh; ulong b = bkv / p.kvh;\n"
"    ulong group = p.heads / p.kvh; ulong kv_hb = bkv * p.sk * HD;\n"
"    ulong min_br = p.causal ? (k0 / BR) * BR : 0u;\n"
"    ulong max_br = (p.window_size > 0ul && k0 + BC - 1ul + p.window_size < p.sq) ? (k0 + BC - 1ul + p.window_size) : p.sq;\n"
"    uint sg_k = sg * 8u;\n"
"    if (SPLIT_KV) {\n"
"        for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"            uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sk = k0 + r;\n"
"            if (sk < p.sk) {\n"
"                ulong base = kv_hb + sk * HD + c4;\n"
"                if (p.dt == 0) {\n"
"                    float4 kv = *((device const float4*)((device const float*)k + base)); float4 vv = *((device const float4*)((device const float*)v + base));\n"
"                    for (uint j = 0; j < 4; ++j) { smK[r*DS+c4+j]=(T)kv[j]; smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                } else if (p.dt == 1) {\n"
"                    half4 kv = *((device const half4*)((device const half*)k + base)); half4 vv = *((device const half4*)((device const half*)v + base));\n"
"                    for (uint j = 0; j < 4; ++j) { smK[r*DS+c4+j]=(T)kv[j]; smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                } else {\n"
"                    for (uint j = 0; j < 4; ++j) { smK[r*DS+c4+j]=(T)d_load_f(k,base+j,p.dt); smV[r*DS+c4+j]=(T)d_load_f(v,base+j,p.dt); }\n"
"                }\n"
"            } else { for (uint j = 0; j < 4; ++j) { smK[r*DS+c4+j]=(T)0; smV[r*DS+c4+j]=(T)0; } }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    simdgroup_matrix<float, 8, 8> dk_acc[NT], dv_acc[NT];\n"
"    for (uint i = 0; i < NT; ++i) { dk_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); dv_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }\n"
"    for (ulong g = 0; g < group; ++g) {\n"
"        ulong h = kvh * group + g; ulong bh = b * p.heads + h; ulong q_hb = bh * p.sq * HD;\n"
"        for (ulong br = min_br; br < max_br; br += BR) {\n"
"            for (uint i = tid; i < BR * (HD / 4u); i += NTG) {\n"
"                uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sq = br + r;\n"
"                if (sq < p.sq) {\n"
"                    ulong base = q_hb + sq * HD + c4;\n"
"                    if (p.dt == 0) { float4 qv = *((device const float4*)((device const float*)q + base)); float4 dv4 = *((device const float4*)((device const float*)dout + base)); for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)qv[j]; smDO[r*DS+c4+j]=(T)dv4[j]; } }\n"
"                    else if (p.dt == 1) { half4 qv = *((device const half4*)((device const half*)q + base)); half4 dv4 = *((device const half4*)((device const half*)dout + base)); for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)qv[j]; smDO[r*DS+c4+j]=(T)dv4[j]; } }\n"
"                    else { for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)d_load_f(q,base+j,p.dt); smDO[r*DS+c4+j]=(T)d_load_f(dout,base+j,p.dt); } }\n"
"                } else { for (uint j = 0; j < 4; ++j) { smQ[r*DS+c4+j]=(T)0; smDO[r*DS+c4+j]=(T)0; } }\n"
"            }\n"
"            if (!SPLIT_KV) {\n"
"                for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"                    uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sk = k0 + r;\n"
"                    if (sk < p.sk) {\n"
"                        ulong base = kv_hb + sk * HD + c4;\n"
"                        if (p.dt == 0) { float4 kv = *((device const float4*)((device const float*)k + base)); for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)kv[j]; }\n"
"                        else if (p.dt == 1) { half4 kv = *((device const half4*)((device const half*)k + base)); for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)kv[j]; }\n"
"                        else { for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)d_load_f(k,base+j,p.dt); }\n"
"                    } else { for (uint j = 0; j < 4; ++j) smK[r*DS+c4+j]=(T)0; }\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            // All NSG simdgroups active: each owns column tile ci=sg across all RT row tiles.\n"
"            simdgroup_matrix<float, 8, 8> s_acc[RT];\n"
"            for (uint ri = 0; ri < RT; ++ri) s_acc[ri] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"            for (uint kk = 0; kk < HD; kk += 8u) {\n"
"                simdgroup_matrix<T, 8, 8> km; simdgroup_load(km, smK + sg_k * DS + kk, DS, ulong2(0,0), true);\n"
"                for (uint ri = 0; ri < RT; ++ri) { simdgroup_matrix<T, 8, 8> qm; simdgroup_load(qm, smQ + (ri * 8u) * DS + kk, DS); simdgroup_multiply_accumulate(s_acc[ri], qm, km, s_acc[ri]); }\n"
"            }\n"
"            for (uint ri = 0; ri < RT; ++ri) simdgroup_store(s_acc[ri], smS + (ri * 8u) * SS + sg_k, SS);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (lane < BC) {\n"
"                ulong sk = k0 + lane;\n"
"                for (uint r = sg; r < BR; r += NSG) {\n"
"                    ulong sq = br + r;\n"
"                    bool vk = (sq < p.sq) && (sk < p.sk) && (!p.causal || sk <= sq) && (p.window_size == 0ul || sk + p.window_size > sq);\n"
"                    float sc = vk ? md_sdpa_score(smS[r * SS + lane] * p.scale, m, p, b, h, sq, sk) : -3.4028235e38f;\n"
"                    if (p.has_mask && sc < -1.0e30f) vk = false;\n"
"                    float lv = (sq < p.sq) ? lse[bh * p.sq + sq] : 0.0f;\n"
"                    smP[r * SS + lane] = (T)(vk ? fast::exp2((sc - lv) * LOG2E) : 0.0f);\n"
"                }\n"
"            }\n"
"            if (!SPLIT_KV) {\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"                for (uint i = tid; i < BC * (HD / 4u); i += NTG) {\n"
"                    uint r = i / (HD / 4u); uint c4 = (i % (HD / 4u)) * 4u; ulong sk = k0 + r;\n"
"                    if (sk < p.sk) {\n"
"                        ulong base = kv_hb + sk * HD + c4;\n"
"                        if (p.dt == 0) { float4 vv = *((device const float4*)((device const float*)v + base)); for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                        else if (p.dt == 1) { half4 vv = *((device const half4*)((device const half*)v + base)); for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)vv[j]; }\n"
"                        else { for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)d_load_f(v,base+j,p.dt); }\n"
"                    } else { for (uint j = 0; j < 4; ++j) smV[r*DS+c4+j]=(T)0; }\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            simdgroup_matrix<float, 8, 8> dp_acc[RT];\n"
"            for (uint ri = 0; ri < RT; ++ri) dp_acc[ri] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"            for (uint kk = 0; kk < HD; kk += 8u) {\n"
"                simdgroup_matrix<T, 8, 8> vm; simdgroup_load(vm, smV + sg_k * DS + kk, DS, ulong2(0,0), true);\n"
"                for (uint ri = 0; ri < RT; ++ri) { simdgroup_matrix<T, 8, 8> dm; simdgroup_load(dm, smDO + (ri * 8u) * DS + kk, DS); simdgroup_multiply_accumulate(dp_acc[ri], dm, vm, dp_acc[ri]); }\n"
"            }\n"
"            for (uint ri = 0; ri < RT; ++ri) simdgroup_store(dp_acc[ri], smS + (ri * 8u) * SS + sg_k, SS);\n"
"            // Overlap dV = P^T @ dO before overwriting smP with dS (smP is read-only here!).\n"
"            for (uint kk = 0; kk < BR; kk += 8u) {\n"
"                simdgroup_matrix<T, 8, 8> pt; simdgroup_load(pt, smP + kk * SS + sg_k, SS, ulong2(0,0), true);\n"
"                for (uint ci = 0; ci < NT; ++ci) { simdgroup_matrix<T, 8, 8> dm; simdgroup_load(dm, smDO + kk * DS + ci * 8u, DS); simdgroup_multiply_accumulate(dv_acc[ci], pt, dm, dv_acc[ci]); }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (lane < BC) {\n"
"                for (uint r = sg; r < BR; r += NSG) {\n"
"                    ulong sq = br + r;\n"
"                    float dl = (sq < p.sq) ? delta[bh * p.sq + sq] : 0.0f;\n"
"                    float pr = float(smP[r * SS + lane]);\n"
"                    smP[r * SS + lane] = (T)(pr * (smS[r * SS + lane] - dl));\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            for (uint kk = 0; kk < BR; kk += 8u) {\n"
"                simdgroup_matrix<T, 8, 8> dst; simdgroup_load(dst, smP + kk * SS + sg_k, SS, ulong2(0,0), true);\n"
"                for (uint ci = 0; ci < NT; ++ci) { simdgroup_matrix<T, 8, 8> qm; simdgroup_load(qm, smQ + kk * DS + ci * 8u, DS); simdgroup_multiply_accumulate(dk_acc[ci], dst, qm, dk_acc[ci]); }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"    }\n"
"    constexpr uint ST_BLK = (BR == 32u && BC == 32u) ? 32u : 16u;\n"
"    constexpr uint ST_T = ST_BLK / 8u;\n"
"    for (uint c0 = 0; c0 < HD; c0 += ST_BLK) {\n"
"        for (uint st = 0; st < ST_T; ++st) simdgroup_store(dk_acc[(c0 / 8u) + st], smS + sg_k * SS + st * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (lane < ST_BLK) { for (uint r = 0; r < 8u; ++r) { ulong sk = k0 + sg_k + r; if (sk < p.sk) d_store_f(dk, kv_hb + sk * HD + c0 + lane, smS[(sg_k + r) * SS + lane] * p.scale, p.dt); } }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint st = 0; st < ST_T; ++st) simdgroup_store(dv_acc[(c0 / 8u) + st], smS + sg_k * SS + st * 8u, SS);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (lane < ST_BLK) { for (uint r = 0; r < 8u; ++r) { ulong sk = k0 + sg_k + r; if (sk < p.sk) d_store_f(dv, kv_hb + sk * HD + c0 + lane, smS[(sg_k + r) * SS + lane], p.dt); } }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"#define DEFINE_MD_FA_BWD_DKV(NAME, T, HD, BR, BC, SKV) \\\n"
"kernel void NAME(device const void* dout [[buffer(0)]], device const void* q [[buffer(1)]], device const void* k [[buffer(2)]], device const void* v [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]], device void* dk [[buffer(6)]], device void* dv [[buffer(7)]], constant SdpaP& p [[buffer(8)]], device const void* m [[buffer(9)]], uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \\\n"
"    constexpr uint DS = (HD) + (sizeof(T) == 2 ? 8u : 4u); \\\n"
"    threadgroup T smQ[(BR) * DS]; threadgroup T smDO[(BR) * DS]; threadgroup T smK[(BC) * DS]; threadgroup T smV[(SKV) ? ((BC) * DS) : 1u]; threadgroup float smS[((BR) > (BC) ? (BR) : (BC)) * ((BC) + 4u)]; threadgroup T smP[(BR) * ((BC) + 4u)]; \\\n"
"    md_fa_bwd_dkv_impl<T, HD, BR, BC, SKV>(dout, q, k, v, lse, delta, dk, dv, p, m, bid, tid, lane, sg, smQ, smDO, smK, (SKV) ? smV : smK, smS, smP); \\\n"
"}\n"
"DEFINE_MD_FA_BWD_DKV(md_sdpa_bwd_dkv_fa32_f32, float, 32u, 32u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DKV(md_sdpa_bwd_dkv_fa64_f32, float, 64u, 16u, 32u, false)\n"
"DEFINE_MD_FA_BWD_DKV(md_sdpa_bwd_dkv_fa128_f32, float, 128u, 16u, 16u, false)\n"
"DEFINE_MD_FA_BWD_DKV(md_sdpa_bwd_dkv_fa32_f16, half, 32u, 32u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DKV(md_sdpa_bwd_dkv_fa64_f16, half, 64u, 32u, 32u, true)\n"
"DEFINE_MD_FA_BWD_DKV(md_sdpa_bwd_dkv_fa128_f16, half, 128u, 16u, 32u, true)\n"
"struct ConvP { ulong b, ci, hi, wi, co, ho, wo, kh, kw, groups; long sh, sw, ph, pw, dh, dw; int has_b, need_dx, need_dw, need_db, dt; };\n"
"kernel void md_im2col_2d(device const void* x [[buffer(0)]], device void* col [[buffer(1)]], constant ConvP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong k_dim = p.ci * p.kh * p.kw; ulong hw = p.ho * p.wo; ulong tot = k_dim * hw;\n"
"    if (ulong(i) >= tot) return;\n"
"    ulong p_idx = ulong(i) % hw; ulong r = ulong(i) / hw;\n"
"    ulong ow = p_idx % p.wo; ulong oh = p_idx / p.wo;\n"
"    ulong kw_i = r % p.kw; ulong tmp = r / p.kw; ulong kh_i = tmp % p.kh; ulong ic = tmp / p.kh;\n"
"    long ih = long(oh)*p.sh - p.ph + long(kh_i)*p.dh;\n"
"    long iw = long(ow)*p.sw - p.pw + long(kw_i)*p.dw;\n"
"    float v = (ih >= 0 && ih < long(p.hi) && iw >= 0 && iw < long(p.wi)) ? d_load_f(x, (ic*p.hi + ulong(ih))*p.wi + ulong(iw), p.dt) : 0.0f;\n"
"    d_store_f(col, ulong(i), v, p.dt);\n"
"}\n"
"kernel void md_col2im_2d(device const void* col [[buffer(0)]], device atomic_float* dx [[buffer(1)]], constant ConvP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong k_dim = p.ci * p.kh * p.kw; ulong hw = p.ho * p.wo; ulong tot = k_dim * hw;\n"
"    if (ulong(i) >= tot) return;\n"
"    ulong p_idx = ulong(i) % hw; ulong r = ulong(i) / hw;\n"
"    ulong ow = p_idx % p.wo; ulong oh = p_idx / p.wo;\n"
"    ulong kw_i = r % p.kw; ulong tmp = r / p.kw; ulong kh_i = tmp % p.kh; ulong ic = tmp / p.kh;\n"
"    long ih = long(oh)*p.sh - p.ph + long(kh_i)*p.dh;\n"
"    long iw = long(ow)*p.sw - p.pw + long(kw_i)*p.dw;\n"
"    if (ih >= 0 && ih < long(p.hi) && iw >= 0 && iw < long(p.wi)) {\n"
"        atomic_add_f(&dx[(ic*p.hi + ulong(ih))*p.wi + ulong(iw)], d_load_f(col, ulong(i), p.dt));\n"
"    }\n"
"}\n"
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
"kernel void md_add_chan_bias_dt(device void* y [[buffer(0)]], device const void* bi [[buffer(1)]], constant ConvP& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    ulong hw = p.ho * p.wo; ulong tot = p.b * p.co * hw; if (ulong(i) >= tot) return;\n"
"    ulong c = (ulong(i) / hw) % p.co;\n"
"    d_store_f(y, ulong(i), d_load_f(y, ulong(i), p.dt) + d_load_f(bi, c, p.dt), p.dt);\n"
"}\n"
"kernel void md_sum_nhw(device const void* dy [[buffer(0)]], device float* db [[buffer(1)]], constant ConvP& p [[buffer(2)]], uint c [[thread_position_in_grid]]) {\n"
"    if (ulong(c) >= p.co) return;\n"
"    ulong hw = p.ho * p.wo; float s = 0.0f;\n"
"    for (ulong n = 0; n < p.b; ++n) { ulong bs = (n * p.co + ulong(c)) * hw; for (ulong k = 0; k < hw; ++k) s += d_load_f(dy, bs + k, p.dt); }\n"
"    db[c] = s;\n"
"}\n"
"struct PoolP { int kind, dt, ac, has_idx; ulong b, ch, hi, wi, ho, wo, kh, kw; long sh, sw, ph, pw; };\n"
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
"        d_store_f(y, ulong(i), best, p.dt); if (p.has_idx) idx[i] = bi;\n"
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
"            if (p.k != 0ul) idx[row]=fi;\n"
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
"kernel void md_adamw(device void* p [[buffer(0)]], device const void* g [[buffer(1)]], device float* m [[buffer(2)]], device float* v [[buffer(3)]], device float* master [[buffer(4)]], constant OptP& op [[buffer(5)]], uint i [[thread_position_in_grid]]) {\n"
"    if (ulong(i) >= op.n) return;\n"
"    float pv = op.f1 ? master[i] : d_load_f(p, ulong(i), op.dt); float gv = d_load_f(g, ulong(i), op.dt);\n"
"    if (op.f0 && op.e != 0.0f) pv *= (1.0f - op.a * op.e); else if (op.e != 0.0f) gv += op.e * pv;\n"
"    float mi = op.b*m[i] + (1.0f-op.b)*gv; float vi = op.c*v[i] + (1.0f-op.c)*gv*gv; m[i]=mi; v[i]=vi;\n"
"    pv -= op.a * (mi/op.f) / (sqrt(vi/op.g) + op.d);\n"
"    if (op.f1) master[i] = pv;\n"
"    d_store_f(p, ulong(i), pv, op.dt);\n"
"}\n"
"inline uchar md_q8_nearest(float x, threadgroup const float* qmap) {\n"
"    int lo = 0, hi = 255;\n"
"    while (lo < hi) { int mid = (lo + hi) >> 1; if (qmap[mid] < x) lo = mid + 1; else hi = mid; }\n"
"    if (lo > 0 && fabs(x - qmap[lo - 1]) <= fabs(qmap[lo] - x)) return uchar(lo - 1);\n"
"    return uchar(lo);\n"
"}\n"
"kernel void md_adamw8bit(device void* p [[buffer(0)]], device const void* g [[buffer(1)]], device uchar* mq [[buffer(2)]], device uchar* vq [[buffer(3)]], device float* ms [[buffer(4)]], device float* vs [[buffer(5)]], device const float* qmaps [[buffer(6)]], constant OptP& op [[buffer(7)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float sm_qms[256]; threadgroup float sm_qmu[256];\n"
"    threadgroup float sm_am[8]; threadgroup float sm_av[8];\n"
"    sm_qms[tid] = qmaps[tid]; sm_qmu[tid] = qmaps[256u + tid];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    ulong bs = ulong(op.f0); ulong idx = ulong(bid) * bs + ulong(tid);\n"
"    bool valid = (ulong(tid) < bs && idx < op.n);\n"
"    float msc = ms[bid]; float vsc = vs[bid];\n"
"    float mj = 0.0f, vj = 0.0f, am_m = 0.0f, am_v = 0.0f;\n"
"    if (valid) {\n"
"        float pv = d_load_f(p, idx, op.dt); float gv = d_load_f(g, idx, op.dt);\n"
"        float om = sm_qms[mq[idx]] * msc; float ov = sm_qmu[vq[idx]] * vsc;\n"
"        mj = op.b * om + (1.0f - op.b) * gv; vj = op.c * ov + (1.0f - op.c) * gv * gv;\n"
"        float decay = 1.0f - op.a * op.e;\n"
"        float step_sz = op.a * op.g / op.f;\n"
"        float eps_s = op.d * op.g;\n"
"        pv = pv * decay - step_sz * (mj / (sqrt(vj) + eps_s));\n"
"        d_store_f(p, idx, pv, op.dt);\n"
"        am_m = fabs(mj); am_v = vj;\n"
"    }\n"
"    am_m = simd_max(am_m); am_v = simd_max(am_v);\n"
"    if (lane == 0u) { sm_am[sg] = am_m; sm_av[sg] = am_v; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) {\n"
"        float bm = (lane < 8u) ? sm_am[lane] : 0.0f; float bv = (lane < 8u) ? sm_av[lane] : 0.0f;\n"
"        bm = simd_max(bm); bv = simd_max(bv);\n"
"        if (lane == 0u) { sm_am[0] = bm; sm_av[0] = bv; }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float nmsc = (sm_am[0] > 0.0f) ? sm_am[0] : 1.0f;\n"
"    float nvsc = (sm_av[0] > 0.0f) ? sm_av[0] : 1.0f;\n"
"    if (tid == 0u) { ms[bid] = nmsc; vs[bid] = nvsc; }\n"
"    if (valid) {\n"
"        mq[idx] = md_q8_nearest(mj / nmsc, sm_qms);\n"
"        vq[idx] = md_q8_nearest(vj / nvsc, sm_qmu);\n"
"    }\n"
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
"kernel void md_class_count(device const long* ids [[buffer(0)]], device long* out [[buffer(1)]], constant long& count [[buffer(2)]], constant long& vocab [[buffer(3)]], constant long& skip [[buffer(4)]], constant long& enabled [[buffer(5)]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup uint sg_ok[8];\n"
"    threadgroup long sg_bad_pos[8];\n"
"    threadgroup long sg_bad_val[8];\n"
"    uint local_ok = 0u;\n"
"    long local_bad_pos = -1;\n"
"    long local_bad_val = 0;\n"
"    for (long i = long(tid); i < count; i += 256) {\n"
"        long t = ids[i];\n"
"        if (enabled != 0 && t == skip) continue;\n"
"        if (t < 0 || t >= vocab) {\n"
"            if (local_bad_pos < 0 || i < local_bad_pos) { local_bad_pos = i; local_bad_val = t; }\n"
"        } else {\n"
"            local_ok += 1u;\n"
"        }\n"
"    }\n"
"    local_ok = simd_sum(local_ok);\n"
"    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
"        uint plo = simd_shuffle_down(uint(ulong(local_bad_pos)), off);\n"
"        uint phi = simd_shuffle_down(uint(ulong(local_bad_pos) >> 32), off);\n"
"        long op = long(ulong(plo) | (ulong(phi) << 32));\n"
"        uint vlo = simd_shuffle_down(uint(ulong(local_bad_val)), off);\n"
"        uint vhi = simd_shuffle_down(uint(ulong(local_bad_val) >> 32), off);\n"
"        long ov = long(ulong(vlo) | (ulong(vhi) << 32));\n"
"        if (op >= 0 && (local_bad_pos < 0 || op < local_bad_pos)) { local_bad_pos = op; local_bad_val = ov; }\n"
"    }\n"
"    if (lane == 0u) { sg_ok[sg] = local_ok; sg_bad_pos[sg] = local_bad_pos; sg_bad_val[sg] = local_bad_val; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        long total = 0, bad_pos = -1, bad_val = 0;\n"
"        for (uint s = 0u; s < 8u; ++s) {\n"
"            total += long(sg_ok[s]);\n"
"            if (sg_bad_pos[s] >= 0 && (bad_pos < 0 || sg_bad_pos[s] < bad_pos)) { bad_pos = sg_bad_pos[s]; bad_val = sg_bad_val[s]; }\n"
"        }\n"
"        if (bad_pos >= 0) { out[0] = -1; out[1] = bad_val; }\n"
"        else { out[0] = total; out[1] = 0; }\n"
"    }\n"
"}\n"
"struct ScanP { ulong lanes; ulong rows; ulong time; ulong width; ulong stride; };\n"
"kernel void md_affine_scan_f32(device const float* decay [[buffer(0)]], device const float* drive [[buffer(1)]], device float* state [[buffer(2)]], constant ScanP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong lane = ulong(gid); if (lane >= p.lanes) return;\n"
"    ulong start = (lane / p.width) * p.time;\n"
"    ulong col = lane % p.width;\n"
"    ulong i = start * p.width + col;\n"
"    ulong k = start * p.stride + ((p.stride == 1ul) ? 0ul : col);\n"
"    float s = drive[i]; state[i] = s;\n"
"    for (ulong t = 1ul; t < p.time; ++t) { i += p.width; k += p.stride; s = fma(decay[k], s, drive[i]); state[i] = s; }\n"
"}\n"
"kernel void md_affine_scan_bwd_f32(device const float* decay [[buffer(0)]], device const float* state [[buffer(1)]], device const float* grad [[buffer(2)]], device float* da [[buffer(3)]], device float* db [[buffer(4)]], constant ScanP& p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong lane = ulong(gid); if (lane >= p.lanes) return;\n"
"    ulong end = (lane / p.width + 1ul) * p.time;\n"
"    ulong col = lane % p.width;\n"
"    ulong i = end * p.width + col;\n"
"    ulong k = end * p.stride + ((p.stride == 1ul) ? 0ul : col);\n"
"    float carry = 0.0f;\n"
"    for (ulong t = p.time; t > 0ul; --t) {\n"
"        i -= p.width; k -= p.stride;\n"
"        float g = grad[i] + carry; db[i] = g;\n"
"        if (p.stride == p.width) da[k] = (t == 1ul) ? 0.0f : (g * state[i - p.width]);\n"
"        if (t > 1ul) carry = g * decay[k];\n"
"    }\n"
"}\n"
"kernel void md_affine_scan_reduce_f32(device const float* state [[buffer(0)]], device const float* db [[buffer(1)]], device float* da [[buffer(2)]], constant ScanP& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"    if (ulong(row) >= p.rows) return;\n"
"    threadgroup float sm[4]; float sum = 0.0f;\n"
"    if (ulong(row) % p.time != 0ul) {\n"
"        for (ulong c = ulong(tid); c < p.width; c += 128ul) { ulong i = ulong(row) * p.width + c; sum = fma(db[i], state[i - p.width], sum); }\n"
"    }\n"
"    sum = simd_sum(sum); if (lane == 0u) sm[sg] = sum; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sg == 0u) { float tv = (lane < 4u) ? sm[lane] : 0.0f; tv = simd_sum(tv); if (lane == 0u) da[row] = tv; }\n"
"}\n"
"struct CConvP { ulong b, t, c, k; int has_b, use_silu, need_dw, need_db; };\n"
"static inline float la_silu_f(float x) { return x / (1.0f + exp(-x)); }\n"
"static inline float la_silu_b(float dy, float x) { float s = 1.0f / (1.0f + exp(-x)); return dy * s * (1.0f + x * (1.0f - s)); }\n"
"static inline float la_decay(float lg) { return (lg <= -88.0f) ? 0.0f : exp(lg < 0.0f ? lg : 0.0f); }\n"
"kernel void md_causal_conv1d_fwd_f32(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]], device float* y [[buffer(3)]], constant CConvP& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong idx = ulong(gid); ulong total = p.b * p.t * p.c; if (idx >= total || p.c == 0ul || p.k == 0ul) return;\n"
"    ulong c = idx % p.c; ulong bt = idx / p.c; ulong t = bt % p.t; ulong bi = bt / p.t;\n"
"    float acc = p.has_b ? b[c] : 0.0f; ulong wb = c * p.k; ulong xb = bi * p.t;\n"
"    for (ulong j = 0ul; j < p.k; ++j) { long st = long(t) - long(p.k - 1ul - j); if (st >= 0l) acc += w[wb + j] * x[(xb + ulong(st)) * p.c + c]; }\n"
"    y[idx] = p.use_silu ? la_silu_f(acc) : acc;\n"
"}\n"
"kernel void md_causal_conv1d_bwd_dx_f32(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device const float* b [[buffer(3)]], device float* dx [[buffer(4)]], constant CConvP& p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong idx = ulong(gid); ulong total = p.b * p.t * p.c; if (idx >= total || p.c == 0ul || p.k == 0ul) return;\n"
"    ulong c = idx % p.c; ulong bt = idx / p.c; ulong t = bt % p.t; ulong bi = bt / p.t;\n"
"    ulong wb = c * p.k; ulong xb = bi * p.t; float acc = 0.0f;\n"
"    for (ulong j = 0ul; j < p.k; ++j) {\n"
"        ulong ot = t + (p.k - 1ul - j);\n"
"        if (ot < p.t) {\n"
"            float dpre = dy[(xb + ot) * p.c + c];\n"
"            if (p.use_silu) {\n"
"                float pre = p.has_b ? b[c] : 0.0f;\n"
"                for (ulong m = 0ul; m < p.k; ++m) { long mt = long(ot) - long(p.k - 1ul - m); if (mt >= 0l) pre += w[wb + m] * x[(xb + ulong(mt)) * p.c + c]; }\n"
"                dpre = la_silu_b(dpre, pre);\n"
"            }\n"
"            acc += w[wb + j] * dpre;\n"
"        }\n"
"    }\n"
"    dx[idx] = acc;\n"
"}\n"
"kernel void md_causal_conv1d_bwd_dw_f32(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device const float* b [[buffer(3)]], device float* dw [[buffer(4)]], device float* db [[buffer(5)]], constant CConvP& p [[buffer(6)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    ulong c = ulong(bid); if (c >= p.c || p.k == 0ul || p.k > 8ul) return;\n"
"    threadgroup float sm[9][128]; ulong nbt = p.b * p.t; ulong wb = c * p.k;\n"
"    float aw[8]; for (int j = 0; j < 8; ++j) aw[j] = 0.0f; float ab = 0.0f;\n"
"    for (ulong bt = ulong(tid); bt < nbt; bt += 128ul) {\n"
"        ulong bi = bt / p.t; ulong t = bt % p.t; ulong xb = bi * p.t;\n"
"        float dpre = dy[bt * p.c + c];\n"
"        if (p.use_silu) {\n"
"            float pre = p.has_b ? b[c] : 0.0f;\n"
"            for (ulong m = 0ul; m < p.k; ++m) { long mt = long(t) - long(p.k - 1ul - m); if (mt >= 0l) pre += w[wb + m] * x[(xb + ulong(mt)) * p.c + c]; }\n"
"            dpre = la_silu_b(dpre, pre);\n"
"        }\n"
"        if (p.need_db) ab += dpre;\n"
"        if (p.need_dw) { for (ulong j = 0ul; j < p.k; ++j) { long st = long(t) - long(p.k - 1ul - j); if (st >= 0l) aw[j] += dpre * x[(xb + ulong(st)) * p.c + c]; } }\n"
"    }\n"
"    for (ulong j = 0ul; j < p.k; ++j) sm[j][tid] = aw[j]; sm[8][tid] = ab;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 64u; s > 0u; s >>= 1) { if (tid < s) { for (ulong j = 0ul; j < p.k; ++j) sm[j][tid] += sm[j][tid + s]; sm[8][tid] += sm[8][tid + s]; } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    if (tid == 0u) { if (p.need_dw) { for (ulong j = 0ul; j < p.k; ++j) dw[wb + j] = sm[j][0]; } if (p.need_db && p.has_b) db[c] = sm[8][0]; }\n"
"}\n"
"struct GdnP { ulong b, t, h, d; int has_init, shift_key, save_ckpts, has_dout, has_dfinal, has_dinit, pad0, pad1; };\n"
"kernel void md_gdn_chunk_fwd_d64_f32(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* init_s [[buffer(5)]], device float* out [[buffer(6)]], device float* final_s [[buffer(7)]], device float* ckpts [[buffer(8)]], constant GdnP& p [[buffer(9)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul || p.d > 64ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong r = ulong(tid); bool act = (r < p.d);\n"
"    threadgroup float sq[64]; threadgroup float sk[64]; float sr[64];\n"
"    ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    if (act) { if (p.has_init) { ulong sb = bh * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) sr[c] = init_s[sb + c]; } else { for (ulong c = 0ul; c < p.d; ++c) sr[c] = 0.0f; } }\n"
"    for (ulong t = 0ul; t < p.t; ++t) {\n"
"        if (p.save_ckpts && (t & 15ul) == 0ul && act) { ulong cb = (bh * nck + (t >> 4)) * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) ckpts[cb + c] = sr[c]; }\n"
"        ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"        if (act) { sq[r] = q[qb + r]; sk[r] = (p.shift_key != 0) ? ((t == 0ul) ? 0.0f : k[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r]) : k[qb + r]; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (act) {\n"
"            float gt = la_decay(log_g[gi]); float eb = (p.shift_key != 0 && t == 0ul) ? 0.0f : beta[gi];\n"
"            float kvm = 0.0f; for (ulong c = 0ul; c < p.d; ++c) { float sd = gt * sr[c]; sr[c] = sd; kvm += sd * sk[c]; }\n"
"            float dl = eb * (v[qb + r] - kvm); float ov = 0.0f;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float sn = sr[c] + dl * sk[c]; sr[c] = sn; ov += sn * sq[c]; }\n"
"            out[qb + r] = ov;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (act) { ulong fb = bh * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) final_s[fb + c] = sr[c]; }\n"
"}\n"
"kernel void md_gdn_chunk_fwd_gen_f32(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* init_s [[buffer(5)]], device float* out [[buffer(6)]], device float* final_s [[buffer(7)]], device float* ckpts [[buffer(8)]], constant GdnP& p [[buffer(9)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    device float* sm = final_s + bh * dd;\n"
"    if (p.has_init) { for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sm[i] = init_s[bh * dd + i]; }\n"
"    else { for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sm[i] = 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_device);\n"
"    for (ulong t = 0ul; t < p.t; ++t) {\n"
"        if (p.save_ckpts && (t & 15ul) == 0ul) { device float* ck = ckpts + (bh * nck + (t >> 4)) * dd; for (ulong i = ulong(tid); i < dd; i += ulong(nt)) ck[i] = sm[i]; }\n"
"        ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"        float gt = la_decay(log_g[gi]); float eb = (p.shift_key != 0 && t == 0ul) ? 0.0f : beta[gi];\n"
"        int zk = (p.shift_key != 0 && t == 0ul) ? 1 : 0;\n"
"        ulong kb = (p.shift_key != 0 && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"        for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"            float kvm = 0.0f; device float* row = sm + r * p.d;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float sd = gt * row[c]; row[c] = sd; if (!zk) kvm += sd * k[kb + c]; }\n"
"            float dl = eb * (v[qb + r] - kvm); float ov = 0.0f;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float sn = row[c] + (zk ? 0.0f : (dl * k[kb + c])); row[c] = sn; ov += sn * q[qb + c]; }\n"
"            out[qb + r] = ov;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_device);\n"
"    }\n"
"}\n"
"kernel void md_gdn_chunk_bwd_d64_f32(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* ckpts [[buffer(5)]], device const float* dout [[buffer(6)]], device const float* dfinal [[buffer(7)]], device float* dq [[buffer(8)]], device float* dk [[buffer(9)]], device float* dv [[buffer(10)]], device float* dlog_g [[buffer(11)]], device float* dbeta [[buffer(12)]], device float* dinit [[buffer(13)]], device float* chunk_sc [[buffer(14)]], constant GdnP& p [[buffer(15)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul || p.d > 64ul || p.t == 0ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong r = ulong(tid); bool act = (r < p.d);\n"
"    ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    threadgroup float sS[4096];\n"
"    threadgroup float sq[64]; threadgroup float sx[64]; threadgroup float sv[64]; threadgroup float sdo[64];\n"
"    threadgroup float sdl[64]; threadgroup float sdkv[64]; threadgroup float serr[64]; threadgroup float sred[64];\n"
"    device float* my_b = chunk_sc + bh * 17ul * dd;\n"
"    device float* dS = my_b + 16ul * dd;\n"
"    if (act) {\n"
"        if (p.has_dfinal) { ulong fb = bh * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) dS[r * p.d + c] = dfinal[fb + c]; }\n"
"        else { for (ulong c = 0ul; c < p.d; ++c) dS[r * p.d + c] = 0.0f; }\n"
"        if (p.shift_key != 0) dk[((bi * p.t + (p.t - 1ul)) * p.h + hi) * p.d + r] = 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"    for (long cid = long(nck) - 1l; cid >= 0l; --cid) {\n"
"        ulong t0 = ulong(cid) * 16ul; ulong t1 = (t0 + 16ul < p.t) ? (t0 + 16ul) : p.t; ulong clen = t1 - t0;\n"
"        if (act) { ulong cb = (bh * nck + ulong(cid)) * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) sS[r * p.d + c] = ckpts[cb + c]; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (ulong tc = 0ul; tc < clen; ++tc) {\n"
"            ulong t = t0 + tc; ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            if (act) { device float* spd = my_b + tc * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) spd[c] = sS[r * p.d + c]; sx[r] = (p.shift_key != 0) ? ((t == 0ul) ? 0.0f : k[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r]) : k[qb + r]; }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float gt = la_decay(log_g[gi]); float eb = (p.shift_key != 0 && t == 0ul) ? 0.0f : beta[gi];\n"
"                float kvm = 0.0f; for (ulong c = 0ul; c < p.d; ++c) { float sd = gt * sS[r * p.d + c]; sS[r * p.d + c] = sd; kvm += sd * sx[c]; }\n"
"                float dl = eb * (v[qb + r] - kvm); for (ulong c = 0ul; c < p.d; ++c) sS[r * p.d + c] += dl * sx[c];\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        for (long tc = long(clen) - 1l; tc >= 0l; --tc) {\n"
"            ulong t = t0 + ulong(tc); ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            float lg = log_g[gi]; float gt = la_decay(lg); float eb = (p.shift_key != 0 && t == 0ul) ? 0.0f : beta[gi];\n"
"            device const float* sp = my_b + ulong(tc) * dd;\n"
"            if (act) { sq[r] = q[qb + r]; sv[r] = v[qb + r]; sdo[r] = p.has_dout ? dout[qb + r] : 0.0f; sx[r] = (p.shift_key != 0) ? ((t == 0ul) ? 0.0f : k[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r]) : k[qb + r]; }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float kvm = 0.0f; for (ulong c = 0ul; c < p.d; ++c) kvm += (gt * sp[r * p.d + c]) * sx[c];\n"
"                float ev = sv[r] - kvm; serr[r] = ev; sdl[r] = eb * ev;\n"
"                float dor = sdo[r]; for (ulong c = 0ul; c < p.d; ++c) dS[r * p.d + c] += dor * sq[c];\n"
"                float dqv = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) dqv += sS[rr * p.d + r] * sdo[rr];\n"
"                dq[qb + r] = dqv;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (act) { float ddl = 0.0f; for (ulong c = 0ul; c < p.d; ++c) ddl += dS[r * p.d + c] * sx[c]; dv[qb + r] = eb * ddl; sdkv[r] = -eb * ddl; sred[r] = ddl * serr[r]; }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) s += sred[rr]; dbeta[gi] = (p.shift_key != 0 && t == 0ul) ? 0.0f : s; }\n"
"            if (act) {\n"
"                float dxv = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) dxv += dS[rr * p.d + r] * sdl[rr] + (gt * sp[rr * p.d + r]) * sdkv[rr];\n"
"                if (p.shift_key != 0) { if (t > 0ul) dk[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r] = dxv; } else { dk[qb + r] = dxv; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float dlgr = 0.0f; float dkvr = sdkv[r];\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float dsd = dS[r * p.d + c] + dkvr * sx[c]; float spv = sp[r * p.d + c]; dlgr += dsd * spv; dS[r * p.d + c] = gt * dsd; sS[r * p.d + c] = spv; }\n"
"                sred[r] = dlgr;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) s += sred[rr]; dlog_g[gi] = (gt > 0.0f && lg <= 0.0f) ? (gt * s) : 0.0f; }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"    }\n"
"    if (p.has_dinit && act) { ulong ib = bh * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) dinit[ib + c] = dS[r * p.d + c]; }\n"
"}\n"
"kernel void md_gdn_chunk_bwd_gen_f32(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* ckpts [[buffer(5)]], device const float* dout [[buffer(6)]], device const float* dfinal [[buffer(7)]], device float* dq [[buffer(8)]], device float* dk [[buffer(9)]], device float* dv [[buffer(10)]], device float* dlog_g [[buffer(11)]], device float* dbeta [[buffer(12)]], device float* dinit [[buffer(13)]], device float* chunk_sc [[buffer(14)]], constant GdnP& p [[buffer(15)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul || p.t == 0ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    threadgroup float sdb[128]; threadgroup float sdlg[128];\n"
"    device float* my_b = chunk_sc + bh * 18ul * dd; device float* scur = my_b + 16ul * dd; device float* sds = my_b + 17ul * dd;\n"
"    if (p.has_dfinal) { for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sds[i] = dfinal[bh * dd + i]; } else { for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sds[i] = 0.0f; }\n"
"    if (p.shift_key != 0) { for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) dk[((bi * p.t + (p.t - 1ul)) * p.h + hi) * p.d + r] = 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_device);\n"
"    for (long cid = long(nck) - 1l; cid >= 0l; --cid) {\n"
"        ulong t0 = ulong(cid) * 16ul; ulong t1 = (t0 + 16ul < p.t) ? (t0 + 16ul) : p.t; ulong clen = t1 - t0;\n"
"        for (ulong i = ulong(tid); i < dd; i += ulong(nt)) scur[i] = ckpts[(bh * nck + ulong(cid)) * dd + i];\n"
"        threadgroup_barrier(mem_flags::mem_device);\n"
"        for (ulong tc = 0ul; tc < clen; ++tc) {\n"
"            ulong t = t0 + tc; ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            device float* sp = my_b + tc * dd; for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sp[i] = scur[i];\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float gt = la_decay(log_g[gi]); float eb = (p.shift_key != 0 && t == 0ul) ? 0.0f : beta[gi];\n"
"            int zk = (p.shift_key != 0 && t == 0ul) ? 1 : 0;\n"
"            ulong kb = (p.shift_key != 0 && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float kvm = 0.0f; device float* row = scur + r * p.d;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float sd = gt * row[c]; row[c] = sd; if (!zk) kvm += sd * k[kb + c]; }\n"
"                float dl = eb * (v[qb + r] - kvm); for (ulong c = 0ul; c < p.d; ++c) row[c] += zk ? 0.0f : (dl * k[kb + c]);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"        }\n"
"        for (long tc = long(clen) - 1l; tc >= 0l; --tc) {\n"
"            ulong t = t0 + ulong(tc); ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            float lg = log_g[gi]; float gt = la_decay(lg); float eb = (p.shift_key != 0 && t == 0ul) ? 0.0f : beta[gi];\n"
"            int zk = (p.shift_key != 0 && t == 0ul) ? 1 : 0;\n"
"            ulong kb = (p.shift_key != 0 && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"            device const float* sp = my_b + ulong(tc) * dd;\n"
"            for (ulong c = ulong(tid); c < p.d; c += ulong(nt)) { float dqv = 0.0f; for (ulong r = 0ul; r < p.d; ++r) { dqv += scur[r * p.d + c] * (p.has_dout ? dout[qb + r] : 0.0f); } dq[qb + c] = dqv; }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) { float dor = p.has_dout ? dout[qb + r] : 0.0f; for (ulong c = 0ul; c < p.d; ++c) sds[r * p.d + c] += dor * q[qb + c]; }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float dba = 0.0f;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float kvm = 0.0f; float ddl = 0.0f;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float xc = zk ? 0.0f : k[kb + c]; kvm += (gt * sp[r * p.d + c]) * xc; ddl += sds[r * p.d + c] * xc; }\n"
"                dv[qb + r] = eb * ddl; dba += ddl * (v[qb + r] - kvm);\n"
"            }\n"
"            sdb[tid] = dba; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (uint j = 0u; j < nt; ++j) s += sdb[j]; dbeta[gi] = zk ? 0.0f : s; }\n"
"            for (ulong c = ulong(tid); c < p.d; c += ulong(nt)) {\n"
"                float dxv = 0.0f;\n"
"                if (!zk) { for (ulong r = 0ul; r < p.d; ++r) { float kvm = 0.0f; float ddl = 0.0f; for (ulong j = 0ul; j < p.d; ++j) { float xj = k[kb + j]; kvm += (gt * sp[r * p.d + j]) * xj; ddl += sds[r * p.d + j] * xj; } dxv += sds[r * p.d + c] * (eb * (v[qb + r] - kvm)) + (gt * sp[r * p.d + c]) * (-eb * ddl); } }\n"
"                if (p.shift_key != 0) { if (t > 0ul) dk[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + c] = dxv; } else { dk[qb + c] = dxv; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float dlga = 0.0f;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float ddl = 0.0f; if (!zk) { for (ulong c = 0ul; c < p.d; ++c) ddl += sds[r * p.d + c] * k[kb + c]; }\n"
"                float dkvr = -eb * ddl;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float xc = zk ? 0.0f : k[kb + c]; float dsd = sds[r * p.d + c] + dkvr * xc; float spv = sp[r * p.d + c]; dlga += dsd * spv; sds[r * p.d + c] = gt * dsd; scur[r * p.d + c] = spv; }\n"
"            }\n"
"            sdlg[tid] = dlga; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (uint j = 0u; j < nt; ++j) s += sdlg[j]; dlog_g[gi] = (gt > 0.0f && lg <= 0.0f) ? (gt * s) : 0.0f; }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"        }\n"
"    }\n"
"    if (p.has_dinit) { for (ulong i = ulong(tid); i < dd; i += ulong(nt)) dinit[bh * dd + i] = sds[i]; }\n"
"}\n"
"struct MomGdnP { ulong b, t, h, d; int has_is, has_im, shift_key, save_ck, save_rn, has_dout, has_dfs, has_dfm, has_dis, has_dim, pad0, pad1; };\n"
"kernel void md_mom_gdn_chunk_fwd_d32_f32(\n"
"    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],\n"
"    device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* theta [[buffer(5)]],\n"
"    device const float* init_s [[buffer(6)]], device const float* init_m [[buffer(7)]],\n"
"    device float* out [[buffer(8)]], device float* final_s [[buffer(9)]], device float* final_m [[buffer(10)]],\n"
"    device float* s_ck [[buffer(11)]], device float* m_ck [[buffer(12)]], device float* r_norm [[buffer(13)]],\n"
"    constant MomGdnP& p [[buffer(14)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul || p.d > 32ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong r = ulong(tid); bool act = (r < p.d);\n"
"    threadgroup float sq[32]; threadgroup float sk[32]; threadgroup float sred[32];\n"
"    float srow[32]; float mrow[32]; ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    if (act) {\n"
"        ulong base = bh * dd + r * p.d;\n"
"        for (ulong c = 0ul; c < p.d; ++c) { srow[c] = p.has_is ? init_s[base + c] : 0.0f; mrow[c] = p.has_im ? init_m[base + c] : 0.0f; }\n"
"    }\n"
"    for (ulong t = 0ul; t < p.t; ++t) {\n"
"        if (p.save_ck && (t & 15ul) == 0ul && act) {\n"
"            ulong cb = (bh * nck + (t >> 4)) * dd + r * p.d;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { s_ck[cb + c] = srow[c]; m_ck[cb + c] = mrow[c]; }\n"
"        }\n"
"        ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"        if (act) { sq[r] = q[qb + r]; sk[r] = p.shift_key ? ((t == 0ul) ? 0.0f : k[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r]) : k[qb + r]; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (act) {\n"
"            float gt = la_decay(log_g[gi]);\n"
"            float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi];\n"
"            float eth = (p.shift_key && t == 0ul) ? 0.0f : theta[gi];\n"
"            float kvm = 0.0f; for (ulong c = 0ul; c < p.d; ++c) kvm += srow[c] * sk[c];\n"
"            float err = v[qb + r] - kvm; if (p.save_rn) sred[r] = err * err;\n"
"            float dl = eb * err; float ov = 0.0f;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float mn = eth * mrow[c] + dl * sk[c]; float sn = gt * srow[c] + mn; mrow[c] = mn; srow[c] = sn; ov += sn * sq[c]; }\n"
"            out[qb + r] = ov;\n"
"        }\n"
"        if (p.save_rn) {\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (r == 0ul) { float ss = 0.0f; for (ulong i = 0ul; i < p.d; ++i) ss += sred[i]; r_norm[gi] = sqrt(ss + 1.0e-12f); }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (act) { ulong fb = bh * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) { final_s[fb + c] = srow[c]; final_m[fb + c] = mrow[c]; } }\n"
"}\n"
"kernel void md_mom_gdn_chunk_fwd_gen_f32(\n"
"    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],\n"
"    device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* theta [[buffer(5)]],\n"
"    device const float* init_s [[buffer(6)]], device const float* init_m [[buffer(7)]],\n"
"    device float* out [[buffer(8)]], device float* final_s [[buffer(9)]], device float* final_m [[buffer(10)]],\n"
"    device float* s_ck [[buffer(11)]], device float* m_ck [[buffer(12)]], device float* r_norm [[buffer(13)]],\n"
"    constant MomGdnP& p [[buffer(14)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    threadgroup float sred[128];\n"
"    device float* smat = final_s + bh * dd; device float* mmat = final_m + bh * dd;\n"
"    for (ulong i = ulong(tid); i < dd; i += ulong(nt)) { smat[i] = p.has_is ? init_s[bh * dd + i] : 0.0f; mmat[i] = p.has_im ? init_m[bh * dd + i] : 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_device);\n"
"    for (ulong t = 0ul; t < p.t; ++t) {\n"
"        if (p.save_ck && (t & 15ul) == 0ul) {\n"
"            ulong cb = (bh * nck + (t >> 4)) * dd;\n"
"            for (ulong i = ulong(tid); i < dd; i += ulong(nt)) { s_ck[cb + i] = smat[i]; m_ck[cb + i] = mmat[i]; }\n"
"        }\n"
"        ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"        float gt = la_decay(log_g[gi]);\n"
"        float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi];\n"
"        float eth = (p.shift_key && t == 0ul) ? 0.0f : theta[gi];\n"
"        ulong kb = (p.shift_key && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"        bool zk = (p.shift_key != 0 && t == 0ul); float rna = 0.0f;\n"
"        for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"            float kvm = 0.0f; device float* sr = smat + r * p.d; device float* mr = mmat + r * p.d;\n"
"            if (!zk) { for (ulong c = 0ul; c < p.d; ++c) kvm += sr[c] * k[kb + c]; }\n"
"            float err = v[qb + r] - kvm; if (p.save_rn) rna += err * err;\n"
"            float dl = eb * err; float ov = 0.0f;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float xc = zk ? 0.0f : k[kb + c]; float mn = eth * mr[c] + dl * xc; float sn = gt * sr[c] + mn; mr[c] = mn; sr[c] = sn; ov += sn * q[qb + c]; }\n"
"            out[qb + r] = ov;\n"
"        }\n"
"        if (p.save_rn) {\n"
"            sred[tid] = rna; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float ss = 0.0f; for (uint j = 0u; j < nt; ++j) ss += sred[j]; r_norm[gi] = sqrt(ss + 1.0e-12f); }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_device);\n"
"    }\n"
"}\n"
"kernel void md_mom_gdn_chunk_bwd_d32_f32(\n"
"    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],\n"
"    device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* theta [[buffer(5)]],\n"
"    device const float* s_ck [[buffer(6)]], device const float* m_ck [[buffer(7)]],\n"
"    device const float* dout [[buffer(8)]], device const float* dfs [[buffer(9)]], device const float* dfm [[buffer(10)]],\n"
"    device float* dq [[buffer(11)]], device float* dk [[buffer(12)]], device float* dv [[buffer(13)]],\n"
"    device float* dlog_g [[buffer(14)]], device float* dbeta [[buffer(15)]], device float* dtheta [[buffer(16)]],\n"
"    device float* dis [[buffer(17)]], device float* dim [[buffer(18)]], device float* chunk_sc [[buffer(19)]],\n"
"    constant MomGdnP& p [[buffer(20)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul || p.d > 32ul || p.t == 0ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong r = ulong(tid); bool act = (r < p.d);\n"
"    ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    threadgroup float sS[1024]; threadgroup float sdS[1024]; threadgroup float sdM[1024];\n"
"    threadgroup float sq[32]; threadgroup float sx[32]; threadgroup float sv[32]; threadgroup float sdo[32];\n"
"    threadgroup float sdl[32]; threadgroup float sdkv[32]; threadgroup float serr[32]; threadgroup float sred[32];\n"
"    if (act) {\n"
"        ulong fb = bh * dd + r * p.d;\n"
"        for (ulong c = 0ul; c < p.d; ++c) { sdS[r * p.d + c] = p.has_dfs ? dfs[fb + c] : 0.0f; sdM[r * p.d + c] = p.has_dfm ? dfm[fb + c] : 0.0f; }\n"
"        if (p.shift_key) dk[((bi * p.t + (p.t - 1ul)) * p.h + hi) * p.d + r] = 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    device float* my_s = chunk_sc + bh * 32ul * dd; device float* my_m = my_s + 16ul * dd;\n"
"    float mcur[32];\n"
"    for (long cid = long(nck) - 1l; cid >= 0l; --cid) {\n"
"        ulong t0 = ulong(cid) * 16ul; ulong t1 = min(t0 + 16ul, p.t); ulong clen = t1 - t0;\n"
"        if (act) { ulong cb = (bh * nck + ulong(cid)) * dd + r * p.d; for (ulong c = 0ul; c < p.d; ++c) { sS[r * p.d + c] = s_ck[cb + c]; mcur[c] = m_ck[cb + c]; } }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (ulong tc = 0ul; tc < clen; ++tc) {\n"
"            ulong t = t0 + tc; ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            if (act) {\n"
"                device float* spd = my_s + tc * dd + r * p.d; device float* mpd = my_m + tc * dd + r * p.d;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { spd[c] = sS[r * p.d + c]; mpd[c] = mcur[c]; }\n"
"                sx[r] = p.shift_key ? ((t == 0ul) ? 0.0f : k[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r]) : k[qb + r];\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float gt = la_decay(log_g[gi]); float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi]; float eth = (p.shift_key && t == 0ul) ? 0.0f : theta[gi];\n"
"                float kvm = 0.0f; for (ulong c = 0ul; c < p.d; ++c) kvm += sS[r * p.d + c] * sx[c];\n"
"                float dl = eb * (v[qb + r] - kvm);\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float mn = eth * mcur[c] + dl * sx[c]; mcur[c] = mn; sS[r * p.d + c] = gt * sS[r * p.d + c] + mn; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        for (long tc = long(clen) - 1l; tc >= 0l; --tc) {\n"
"            ulong t = t0 + ulong(tc); ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            float lg = log_g[gi]; float gt = la_decay(lg);\n"
"            float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi]; float eth = (p.shift_key && t == 0ul) ? 0.0f : theta[gi];\n"
"            device const float* sp = my_s + ulong(tc) * dd; device const float* mp = my_m + ulong(tc) * dd;\n"
"            if (act) {\n"
"                sq[r] = q[qb + r]; sv[r] = v[qb + r]; sdo[r] = p.has_dout ? dout[qb + r] : 0.0f;\n"
"                sx[r] = p.shift_key ? ((t == 0ul) ? 0.0f : k[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r]) : k[qb + r];\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float kvm = 0.0f; float dor = sdo[r];\n"
"                for (ulong c = 0ul; c < p.d; ++c) { kvm += sp[r * p.d + c] * sx[c]; sdS[r * p.d + c] += dor * sq[c]; }\n"
"                float ev = sv[r] - kvm; serr[r] = ev; sdl[r] = eb * ev;\n"
"                float dqv = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) dqv += sS[rr * p.d + r] * sdo[rr];\n"
"                dq[qb + r] = dqv;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float dlgr = 0.0f; float dthr = 0.0f;\n"
"                for (ulong c = 0ul; c < p.d; ++c) {\n"
"                    float dsv = sdS[r * p.d + c]; dlgr += dsv * sp[r * p.d + c];\n"
"                    float dmt = sdM[r * p.d + c] + dsv; sdM[r * p.d + c] = dmt; sdS[r * p.d + c] = gt * dsv;\n"
"                    dthr += dmt * mp[r * p.d + c];\n"
"                }\n"
"                sred[r] = dlgr; mcur[0] = dthr;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (r == 0ul) { float s = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) s += sred[rr]; dlog_g[gi] = (gt > 0.0f && lg <= 0.0f) ? (gt * s) : 0.0f; }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) sred[r] = mcur[0];\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (r == 0ul) { float s = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) s += sred[rr]; dtheta[gi] = (p.shift_key && t == 0ul) ? 0.0f : s; }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float ddl = 0.0f; for (ulong c = 0ul; c < p.d; ++c) ddl += sdM[r * p.d + c] * sx[c];\n"
"                dv[qb + r] = eb * ddl; sdkv[r] = -eb * ddl; sred[r] = ddl * serr[r];\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (r == 0ul) { float s = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) s += sred[rr]; dbeta[gi] = (p.shift_key && t == 0ul) ? 0.0f : s; }\n"
"            if (act) {\n"
"                float dxv = 0.0f; for (ulong rr = 0ul; rr < p.d; ++rr) dxv += sdM[rr * p.d + r] * sdl[rr] + sp[rr * p.d + r] * sdkv[rr];\n"
"                if (p.shift_key) { if (t > 0ul) dk[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + r] = dxv; } else { dk[qb + r] = dxv; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (act) {\n"
"                float dkvr = sdkv[r];\n"
"                for (ulong c = 0ul; c < p.d; ++c) { sdS[r * p.d + c] += dkvr * sx[c]; sdM[r * p.d + c] *= eth; sS[r * p.d + c] = sp[r * p.d + c]; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"    }\n"
"    if (act) {\n"
"        ulong ib = bh * dd + r * p.d;\n"
"        for (ulong c = 0ul; c < p.d; ++c) { if (p.has_dis) dis[ib + c] = sdS[r * p.d + c]; if (p.has_dim) dim[ib + c] = sdM[r * p.d + c]; }\n"
"    }\n"
"}\n"
"kernel void md_mom_gdn_chunk_bwd_gen_f32(\n"
"    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],\n"
"    device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* theta [[buffer(5)]],\n"
"    device const float* s_ck [[buffer(6)]], device const float* m_ck [[buffer(7)]],\n"
"    device const float* dout [[buffer(8)]], device const float* dfs [[buffer(9)]], device const float* dfm [[buffer(10)]],\n"
"    device float* dq [[buffer(11)]], device float* dk [[buffer(12)]], device float* dv [[buffer(13)]],\n"
"    device float* dlog_g [[buffer(14)]], device float* dbeta [[buffer(15)]], device float* dtheta [[buffer(16)]],\n"
"    device float* dis [[buffer(17)]], device float* dim [[buffer(18)]], device float* chunk_sc [[buffer(19)]],\n"
"    constant MomGdnP& p [[buffer(20)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {\n"
"    ulong bh = ulong(bid); if (bh >= p.b * p.h || p.d == 0ul || p.t == 0ul) return;\n"
"    ulong bi = bh / p.h; ulong hi = bh % p.h; ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    threadgroup float sr1[128]; threadgroup float sr2[128];\n"
"    device float* my_b = chunk_sc + bh * 36ul * dd;\n"
"    device float* my_s = my_b; device float* my_m = my_b + 16ul * dd;\n"
"    device float* scur = my_b + 32ul * dd; device float* mcur = my_b + 33ul * dd;\n"
"    device float* sds = my_b + 34ul * dd; device float* sdm = my_b + 35ul * dd;\n"
"    for (ulong i = ulong(tid); i < dd; i += ulong(nt)) { sds[i] = p.has_dfs ? dfs[bh * dd + i] : 0.0f; sdm[i] = p.has_dfm ? dfm[bh * dd + i] : 0.0f; }\n"
"    if (p.shift_key) { for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) dk[((bi * p.t + (p.t - 1ul)) * p.h + hi) * p.d + r] = 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_device);\n"
"    for (long cid = long(nck) - 1l; cid >= 0l; --cid) {\n"
"        ulong t0 = ulong(cid) * 16ul; ulong t1 = min(t0 + 16ul, p.t); ulong clen = t1 - t0;\n"
"        ulong cb = (bh * nck + ulong(cid)) * dd;\n"
"        for (ulong i = ulong(tid); i < dd; i += ulong(nt)) { scur[i] = s_ck[cb + i]; mcur[i] = m_ck[cb + i]; }\n"
"        threadgroup_barrier(mem_flags::mem_device);\n"
"        for (ulong tc = 0ul; tc < clen; ++tc) {\n"
"            ulong t = t0 + tc; ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            device float* sp = my_s + tc * dd; device float* mp = my_m + tc * dd;\n"
"            for (ulong i = ulong(tid); i < dd; i += ulong(nt)) { sp[i] = scur[i]; mp[i] = mcur[i]; }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float gt = la_decay(log_g[gi]); float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi]; float eth = (p.shift_key && t == 0ul) ? 0.0f : theta[gi];\n"
"            ulong kb = (p.shift_key && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"            bool zk = (p.shift_key != 0 && t == 0ul);\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float kvm = 0.0f; device float* sr = scur + r * p.d; device float* mr = mcur + r * p.d;\n"
"                if (!zk) { for (ulong c = 0ul; c < p.d; ++c) kvm += sr[c] * k[kb + c]; }\n"
"                float dl = eb * (v[qb + r] - kvm);\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float xc = zk ? 0.0f : k[kb + c]; float mn = eth * mr[c] + dl * xc; mr[c] = mn; sr[c] = gt * sr[c] + mn; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"        }\n"
"        for (long tc = long(clen) - 1l; tc >= 0l; --tc) {\n"
"            ulong t = t0 + ulong(tc); ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = (bi * p.t + t) * p.h + hi;\n"
"            float lg = log_g[gi]; float gt = la_decay(lg);\n"
"            float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi]; float eth = (p.shift_key && t == 0ul) ? 0.0f : theta[gi];\n"
"            device const float* sp = my_s + ulong(tc) * dd; device const float* mp = my_m + ulong(tc) * dd;\n"
"            ulong kb = (p.shift_key && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"            bool zk = (p.shift_key != 0 && t == 0ul);\n"
"            for (ulong c = ulong(tid); c < p.d; c += ulong(nt)) {\n"
"                float dqv = 0.0f; for (ulong r = 0ul; r < p.d; ++r) dqv += scur[r * p.d + c] * (p.has_dout ? dout[qb + r] : 0.0f);\n"
"                dq[qb + c] = dqv;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float dlga = 0.0f; float dtha = 0.0f;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float dor = p.has_dout ? dout[qb + r] : 0.0f;\n"
"                device float* dsr = sds + r * p.d; device float* dmr = sdm + r * p.d;\n"
"                device const float* spr = sp + r * p.d; device const float* mpr = mp + r * p.d;\n"
"                for (ulong c = 0ul; c < p.d; ++c) {\n"
"                    float dsv = dsr[c] + dor * q[qb + c]; dlga += dsv * spr[c];\n"
"                    float dmt = dmr[c] + dsv; dmr[c] = dmt; dsr[c] = gt * dsv; dtha += dmt * mpr[c];\n"
"                }\n"
"            }\n"
"            sr1[tid] = dlga; sr2[tid] = dtha; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) {\n"
"                float s1 = 0.0f; float s2 = 0.0f; for (uint j = 0u; j < nt; ++j) { s1 += sr1[j]; s2 += sr2[j]; }\n"
"                dlog_g[gi] = (gt > 0.0f && lg <= 0.0f) ? (gt * s1) : 0.0f;\n"
"                dtheta[gi] = (p.shift_key && t == 0ul) ? 0.0f : s2;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float dba = 0.0f;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float kvm = 0.0f; float ddl = 0.0f;\n"
"                device const float* spr = sp + r * p.d; device const float* dmr = sdm + r * p.d;\n"
"                if (!zk) { for (ulong c = 0ul; c < p.d; ++c) { float xc = k[kb + c]; kvm += spr[c] * xc; ddl += dmr[c] * xc; } }\n"
"                dv[qb + r] = eb * ddl; dba += ddl * (v[qb + r] - kvm);\n"
"            }\n"
"            sr1[tid] = dba; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (uint j = 0u; j < nt; ++j) s += sr1[j]; dbeta[gi] = (p.shift_key && t == 0ul) ? 0.0f : s; }\n"
"            for (ulong c = ulong(tid); c < p.d; c += ulong(nt)) {\n"
"                float dxv = 0.0f;\n"
"                if (!zk) {\n"
"                    for (ulong r = 0ul; r < p.d; ++r) {\n"
"                        float kvm = 0.0f; float ddl = 0.0f;\n"
"                        device const float* spr = sp + r * p.d; device const float* dmr = sdm + r * p.d;\n"
"                        for (ulong j = 0ul; j < p.d; ++j) { float xj = k[kb + j]; kvm += spr[j] * xj; ddl += dmr[j] * xj; }\n"
"                        dxv += dmr[c] * (eb * (v[qb + r] - kvm)) + spr[c] * (-eb * ddl);\n"
"                    }\n"
"                }\n"
"                if (p.shift_key) { if (t > 0ul) dk[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + c] = dxv; } else { dk[qb + c] = dxv; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float ddl = 0.0f; device const float* spr = sp + r * p.d; device float* dsr = sds + r * p.d; device float* dmr = sdm + r * p.d;\n"
"                if (!zk) { for (ulong c = 0ul; c < p.d; ++c) ddl += dmr[c] * k[kb + c]; }\n"
"                float dkvr = -eb * ddl;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float xc = zk ? 0.0f : k[kb + c]; dsr[c] += dkvr * xc; dmr[c] *= eth; scur[r * p.d + c] = spr[c]; }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"        }\n"
"    }\n"
"    for (ulong i = ulong(tid); i < dd; i += ulong(nt)) { if (p.has_dis) dis[bh * dd + i] = sds[i]; if (p.has_dim) dim[bh * dd + i] = sdm[i]; }\n"
"}\n"
"struct SpGdnP { ulong b, t, h, eb, d; int has_init, shift_key, save_ck, has_dout, has_dfinal, has_dinit, pad0; };\n"
"kernel void md_sp_gdn_seq_fwd_gen_f32(\n"
"    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],\n"
"    device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* rw [[buffer(5)]],\n"
"    device const float* init_s [[buffer(6)]], device atomic_float* out [[buffer(7)]], device float* final_s [[buffer(8)]],\n"
"    device float* ckpts [[buffer(9)]], constant SpGdnP& p [[buffer(10)]],\n"
"    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {\n"
"    ulong bhe = ulong(bid); if (bhe >= p.b * p.h * p.eb || p.d == 0ul) return;\n"
"    ulong e = bhe % p.eb; ulong bh = bhe / p.eb; ulong bi = bh / p.h; ulong hi = bh % p.h;\n"
"    ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    device float* smat = final_s + bhe * dd;\n"
"    for (ulong i = ulong(tid); i < dd; i += ulong(nt)) smat[i] = p.has_init ? init_s[bhe * dd + i] : 0.0f;\n"
"    threadgroup_barrier(mem_flags::mem_device);\n"
"    for (ulong t = 0ul; t < p.t; ++t) {\n"
"        if (p.save_ck && (t & 15ul) == 0ul) { device float* ck = ckpts + (bhe * nck + (t >> 4)) * dd; for (ulong i = ulong(tid); i < dd; i += ulong(nt)) ck[i] = smat[i]; }\n"
"        ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = ((bi * p.t + t) * p.h + hi) * p.eb + e;\n"
"        float gt = la_decay(log_g[gi]); float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi]; float rwv = rw[gi];\n"
"        bool zk = (p.shift_key != 0 && t == 0ul);\n"
"        ulong kb = (p.shift_key && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"        for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"            device float* row = smat + r * p.d; float kvm = 0.0f;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float sd = gt * row[c]; row[c] = sd; if (!zk) kvm += sd * k[kb + c]; }\n"
"            float dl = eb * (v[qb + r] - kvm); float ov = 0.0f;\n"
"            for (ulong c = 0ul; c < p.d; ++c) { float sn = row[c] + (zk ? 0.0f : (dl * k[kb + c])); row[c] = sn; ov += sn * q[qb + c]; }\n"
"            if (rwv != 0.0f) atomic_add_f(&out[qb + r], rwv * ov);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_device);\n"
"    }\n"
"}\n"
"kernel void md_sp_gdn_seq_bwd_gen_f32(\n"
"    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],\n"
"    device const float* log_g [[buffer(3)]], device const float* beta [[buffer(4)]], device const float* rw [[buffer(5)]],\n"
"    device const float* ckpts [[buffer(6)]], device const float* dout [[buffer(7)]], device const float* dfinal [[buffer(8)]],\n"
"    device atomic_float* dq [[buffer(9)]], device atomic_float* dk [[buffer(10)]], device atomic_float* dv [[buffer(11)]],\n"
"    device float* dlog_g [[buffer(12)]], device float* dbeta [[buffer(13)]], device float* drw [[buffer(14)]],\n"
"    device float* dinit [[buffer(15)]], device float* chunk_sc [[buffer(16)]], constant SpGdnP& p [[buffer(17)]],\n"
"    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {\n"
"    ulong bhe = ulong(bid); if (bhe >= p.b * p.h * p.eb || p.d == 0ul || p.t == 0ul) return;\n"
"    ulong e = bhe % p.eb; ulong bh = bhe / p.eb; ulong bi = bh / p.h; ulong hi = bh % p.h;\n"
"    ulong dd = p.d * p.d; ulong nck = (p.t + 15ul) / 16ul;\n"
"    threadgroup float sdb[128]; threadgroup float sdlg[128]; threadgroup float sdrw[128];\n"
"    device float* my_b = chunk_sc + bhe * 18ul * dd; device float* scur = my_b + 16ul * dd; device float* sds = my_b + 17ul * dd;\n"
"    for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sds[i] = p.has_dfinal ? dfinal[bhe * dd + i] : 0.0f;\n"
"    threadgroup_barrier(mem_flags::mem_device);\n"
"    for (long cid = long(nck) - 1l; cid >= 0l; --cid) {\n"
"        ulong t0 = ulong(cid) * 16ul; ulong t1 = min(t0 + 16ul, p.t); ulong clen = t1 - t0;\n"
"        for (ulong i = ulong(tid); i < dd; i += ulong(nt)) scur[i] = ckpts[(bhe * nck + ulong(cid)) * dd + i];\n"
"        threadgroup_barrier(mem_flags::mem_device);\n"
"        for (ulong tc = 0ul; tc < clen; ++tc) {\n"
"            ulong t = t0 + tc; ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = ((bi * p.t + t) * p.h + hi) * p.eb + e;\n"
"            device float* sp = my_b + tc * dd;\n"
"            for (ulong i = ulong(tid); i < dd; i += ulong(nt)) sp[i] = scur[i];\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            float gt = la_decay(log_g[gi]); float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi];\n"
"            bool zk = (p.shift_key != 0 && t == 0ul);\n"
"            ulong kb = (p.shift_key && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                device float* row = scur + r * p.d; float kvm = 0.0f;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float sd = gt * row[c]; row[c] = sd; if (!zk) kvm += sd * k[kb + c]; }\n"
"                float dl = eb * (v[qb + r] - kvm);\n"
"                for (ulong c = 0ul; c < p.d; ++c) row[c] += zk ? 0.0f : (dl * k[kb + c]);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"        }\n"
"        for (long tc = long(clen) - 1l; tc >= 0l; --tc) {\n"
"            ulong t = t0 + ulong(tc); ulong qb = ((bi * p.t + t) * p.h + hi) * p.d; ulong gi = ((bi * p.t + t) * p.h + hi) * p.eb + e;\n"
"            float lg = log_g[gi]; float gt = la_decay(lg); float eb = (p.shift_key && t == 0ul) ? 0.0f : beta[gi];\n"
"            float rwv = p.has_dout ? rw[gi] : 0.0f;\n"
"            device const float* sp = my_b + ulong(tc) * dd;\n"
"            bool zk = (p.shift_key != 0 && t == 0ul);\n"
"            ulong kb = (p.shift_key && t > 0ul) ? (((bi * p.t + (t - 1ul)) * p.h + hi) * p.d) : qb;\n"
"            float drwa = 0.0f; float dba = 0.0f; float dlga = 0.0f;\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                if (p.has_dout) { float oe = 0.0f; for (ulong c = 0ul; c < p.d; ++c) oe += scur[r * p.d + c] * q[qb + c]; drwa += dout[qb + r] * oe; }\n"
"                float dor = p.has_dout ? (rwv * dout[qb + r]) : 0.0f;\n"
"                for (ulong c = 0ul; c < p.d; ++c) sds[r * p.d + c] += dor * q[qb + c];\n"
"            }\n"
"            sdrw[tid] = drwa; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (uint j = 0u; j < nt; ++j) s += sdrw[j]; drw[gi] = p.has_dout ? s : 0.0f; }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            for (ulong c = ulong(tid); c < p.d; c += ulong(nt)) {\n"
"                if (rwv != 0.0f) { float dqv = 0.0f; for (ulong r = 0ul; r < p.d; ++r) dqv += scur[r * p.d + c] * (p.has_dout ? (rwv * dout[qb + r]) : 0.0f); atomic_add_f(&dq[qb + c], dqv); }\n"
"            }\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float kvm = 0.0f; float ddl = 0.0f;\n"
"                if (!zk) { for (ulong c = 0ul; c < p.d; ++c) { kvm += (gt * sp[r * p.d + c]) * k[kb + c]; ddl += sds[r * p.d + c] * k[kb + c]; } }\n"
"                float dvv = eb * ddl; if (dvv != 0.0f) atomic_add_f(&dv[qb + r], dvv); dba += ddl * (v[qb + r] - kvm);\n"
"            }\n"
"            sdb[tid] = dba; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (uint j = 0u; j < nt; ++j) s += sdb[j]; dbeta[gi] = (p.shift_key && t == 0ul) ? 0.0f : s; }\n"
"            for (ulong c = ulong(tid); c < p.d; c += ulong(nt)) {\n"
"                float dxv = 0.0f;\n"
"                if (!zk) {\n"
"                    for (ulong r = 0ul; r < p.d; ++r) {\n"
"                        float kvm = 0.0f; float ddl = 0.0f;\n"
"                        for (ulong j = 0ul; j < p.d; ++j) { kvm += (gt * sp[r * p.d + j]) * k[kb + j]; ddl += sds[r * p.d + j] * k[kb + j]; }\n"
"                        dxv += sds[r * p.d + c] * (eb * (v[qb + r] - kvm)) + (gt * sp[r * p.d + c]) * (-eb * ddl);\n"
"                    }\n"
"                }\n"
"                if (dxv != 0.0f) {\n"
"                    if (p.shift_key) { if (t > 0ul) atomic_add_f(&dk[((bi * p.t + (t - 1ul)) * p.h + hi) * p.d + c], dxv); }\n"
"                    else atomic_add_f(&dk[qb + c], dxv);\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"            for (ulong r = ulong(tid); r < p.d; r += ulong(nt)) {\n"
"                float ddl = 0.0f; if (!zk) { for (ulong c = 0ul; c < p.d; ++c) ddl += sds[r * p.d + c] * k[kb + c]; }\n"
"                float dkvr = -eb * ddl;\n"
"                for (ulong c = 0ul; c < p.d; ++c) { float dsd = sds[r * p.d + c] + dkvr * (zk ? 0.0f : k[kb + c]); float spv = sp[r * p.d + c]; dlga += dsd * spv; sds[r * p.d + c] = gt * dsd; scur[r * p.d + c] = spv; }\n"
"            }\n"
"            sdlg[tid] = dlga; threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
"            if (tid == 0u) { float s = 0.0f; for (uint j = 0u; j < nt; ++j) s += sdlg[j]; dlog_g[gi] = (gt > 0.0f && lg <= 0.0f) ? (gt * s) : 0.0f; }\n"
"            threadgroup_barrier(mem_flags::mem_device);\n"
"        }\n"
"    }\n"
"    if (p.has_dinit) { for (ulong i = ulong(tid); i < dd; i += ulong(nt)) dinit[bhe * dd + i] = sds[i]; }\n"
"}\n"
"struct VjpDsP { ulong bh, bq, bk, sq, sk, i0, j0; int causal, dt, pad0, pad1; };\n"
"kernel void md_sdpa_vjp_ds(device const void* S [[buffer(0)]], device const void* dP [[buffer(1)]], device const float* lse [[buffer(2)]], device const float* odo [[buffer(3)]], device void* dS_out [[buffer(4)]], device void* P_out [[buffer(5)]], constant VjpDsP& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {\n"
"    ulong col = ulong(gid.x); ulong row = ulong(gid.y); ulong bh = ulong(gid.z);\n"
"    if (col >= p.bk || row >= p.bq || bh >= p.bh) return;\n"
"    ulong sq_i = p.i0 + row; ulong sk_j = p.j0 + col;\n"
"    ulong idx = (bh * p.bq + row) * p.bk + col;\n"
"    if (sq_i >= p.sq || sk_j >= p.sk) { d_store_f(dS_out, idx, 0.0f, p.dt); d_store_f(P_out, idx, 0.0f, p.dt); return; }\n"
"    ulong qi = bh * p.sq + sq_i;\n"
"    float l = lse[qi];\n"
"    bool dead = (l < 0.0f) && (isinf(l) || l < -3.0e38f);\n"
"    bool masked = dead || (p.causal != 0 && sk_j > sq_i);\n"
"    float pv = masked ? 0.0f : fast::exp2((d_load_f(S, idx, p.dt) - l) * 1.4426950408889634f);\n"
"    float dsv = pv * (d_load_f(dP, idx, p.dt) - odo[qi]);\n"
"    d_store_f(dS_out, idx, dsv, p.dt);\n"
"    d_store_f(P_out, idx, pv, p.dt);\n"
"}\n"
"kernel void md_sdpa_vjp_ds4(device const void* S [[buffer(0)]], device const void* dP [[buffer(1)]], device const float* lse [[buffer(2)]], device const float* odo [[buffer(3)]], device void* dS_out [[buffer(4)]], device void* P_out [[buffer(5)]], constant VjpDsP& p [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {\n"
"    ulong bk4 = p.bk >> 2; ulong c4 = ulong(gid.x); ulong row = ulong(gid.y); ulong bh = ulong(gid.z);\n"
"    if (c4 >= bk4 || row >= p.bq || bh >= p.bh) return;\n"
"    ulong sq_i = p.i0 + row; ulong col0 = c4 << 2; ulong sk_j0 = p.j0 + col0;\n"
"    ulong idx4 = (bh * p.bq + row) * bk4 + c4;\n"
"    if (sq_i >= p.sq || sk_j0 >= p.sk || (p.causal != 0 && sk_j0 > sq_i)) { d_store_f4(dS_out, idx4, float4(0.0f), p.dt); d_store_f4(P_out, idx4, float4(0.0f), p.dt); return; }\n"
"    ulong qi = bh * p.sq + sq_i;\n"
"    float l = lse[qi]; float od = odo[qi];\n"
"    bool dead = (l < 0.0f) && (isinf(l) || l < -3.0e38f);\n"
"    float4 sv = d_load_f4(S, idx4, p.dt); float4 dpv = d_load_f4(dP, idx4, p.dt);\n"
"    float4 pv = float4(0.0f);\n"
"    if (!dead) {\n"
"        if ((p.causal == 0 || sk_j0 + 3ul <= sq_i) && sk_j0 + 4ul <= p.sk) {\n"
"            pv = fast::exp2((sv - l) * 1.4426950408889634f);\n"
"        } else {\n"
"            if (sk_j0 + 0ul < p.sk && !(p.causal != 0 && sk_j0 + 0ul > sq_i)) pv.x = fast::exp2((sv.x - l) * 1.4426950408889634f);\n"
"            if (sk_j0 + 1ul < p.sk && !(p.causal != 0 && sk_j0 + 1ul > sq_i)) pv.y = fast::exp2((sv.y - l) * 1.4426950408889634f);\n"
"            if (sk_j0 + 2ul < p.sk && !(p.causal != 0 && sk_j0 + 2ul > sq_i)) pv.z = fast::exp2((sv.z - l) * 1.4426950408889634f);\n"
"            if (sk_j0 + 3ul < p.sk && !(p.causal != 0 && sk_j0 + 3ul > sq_i)) pv.w = fast::exp2((sv.w - l) * 1.4426950408889634f);\n"
"        }\n"
"    }\n"
"    d_store_f4(dS_out, idx4, pv * (dpv - od), p.dt);\n"
"    d_store_f4(P_out, idx4, pv, p.dt);\n"
"}\n"
"struct VjpTileP { ulong n_batch, tile_rows, full_rows, row_off, hd; int mode, accum, dt; };\n"
"kernel void md_sdpa_vjp_tile(device void* full_buf [[buffer(0)]], device void* tile_buf [[buffer(1)]], constant VjpTileP& p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {\n"
"    ulong c = ulong(gid.x); ulong r = ulong(gid.y); ulong b = ulong(gid.z);\n"
"    if (c >= p.hd || r >= p.tile_rows || b >= p.n_batch) return;\n"
"    ulong fi = (b * p.full_rows + p.row_off + r) * p.hd + c;\n"
"    ulong ti = (b * p.tile_rows + r) * p.hd + c;\n"
"    if (p.mode == 0) {\n"
"        if (p.dt == 0) ((device float*)tile_buf)[ti] = ((device const float*)full_buf)[fi];\n"
"        else ((device half*)tile_buf)[ti] = ((device const half*)full_buf)[fi];\n"
"    } else if (p.mode == 1) {\n"
"        if (p.dt == 0) ((device float*)full_buf)[fi] = ((device const float*)tile_buf)[ti];\n"
"        else ((device half*)full_buf)[fi] = ((device const half*)tile_buf)[ti];\n"
"    } else {\n"
"        float v = d_load_f(tile_buf, ti, p.dt);\n"
"        if (p.accum != 0) v += d_load_f(full_buf, fi, p.dt);\n"
"        d_store_f(full_buf, fi, v, p.dt);\n"
"    }\n"
"}\n"
"struct FlagP { ulong n; int dt; int pad; };\n"
"kernel void md_flag_nonfinite(device const void* src [[buffer(0)]], device atomic_uint* flag [[buffer(1)]], constant FlagP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < p.n && !isfinite(d_load_any(src, ulong(gid), p.dt))) atomic_exchange_explicit(flag, 0x3f800000u, memory_order_relaxed);\n"
"}\n"
;

static MarrowBinArchive g_mm_dev_archive = {0};

static id<MTLComputePipelineState> mdev_pso(const char *name) {
    id<MTLComputePipelineState> pso = mm_archive_pso(g_mdev_lib, &g_mm_dev_archive, [NSString stringWithUTF8String:name]);
    if (!pso) fprintf(stderr, "marrow_metal: PSO fail %s\n", name);
    return pso;
}

static inline id<MTLComputePipelineState> mdev_lazy(__strong id<MTLComputePipelineState> *slot, const char *name) {
    if (!*slot) *slot = mdev_pso(name);
    return *slot;
}

static int32_t mdev_ensure_init(void) {
    if (g_mdev_ready) return 0;
    int32_t rc = marrow_metal_device_ready();
    if (rc != 0) return rc;
    NSError *err = nil;
    g_mdev_lib = [g_device newLibraryWithSource:kMarrowDevOpsMsl options:nil error:&err];
    if (!g_mdev_lib) {
        fprintf(stderr, "marrow_metal: dev_ops MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        return -10;
    }
    mm_archive_open(&g_mm_dev_archive, @"dev_ops", kMarrowDevOpsMsl, @"");
    g_mdev_ready = 1;
    return 0;
}

#define g_mpso_fill mdev_lazy(&g_mpso_fill_slot, "md_fill")
#define g_mpso_cast mdev_lazy(&g_mpso_cast_slot, "md_cast")
#define g_mpso_copy_contig mdev_lazy(&g_mpso_copy_contig_slot, "md_copy_contig")
#define g_mpso_unary_fwd mdev_lazy(&g_mpso_unary_fwd_slot, "md_unary_fwd")
#define g_mpso_unary_bwd mdev_lazy(&g_mpso_unary_bwd_slot, "md_unary_bwd")
#define g_mpso_bin_contig mdev_lazy(&g_mpso_bin_contig_slot, "md_bin_contig")
#define g_mpso_bin_bcast mdev_lazy(&g_mpso_bin_bcast_slot, "md_bin_bcast")
#define g_mpso_where_contig mdev_lazy(&g_mpso_where_contig_slot, "md_where_contig")
#define g_mpso_where_bcast mdev_lazy(&g_mpso_where_bcast_slot, "md_where_bcast")
#define g_mpso_gemm_typed mdev_lazy(&g_mpso_gemm_typed_slot, "md_gemm_typed")
#define g_mpso_add_row_bias mdev_lazy(&g_mpso_add_row_bias_slot, "md_add_row_bias")
#define g_mpso_sum_rows mdev_lazy(&g_mpso_sum_rows_slot, "md_sum_rows")
#define g_mpso_rmsnorm_fwd mdev_lazy(&g_mpso_rmsnorm_fwd_slot, "md_rmsnorm_fwd")
#define g_mpso_rmsnorm_bwd mdev_lazy(&g_mpso_rmsnorm_bwd_slot, "md_rmsnorm_bwd")
#define g_mpso_rmsnorm_bwd_dw mdev_lazy(&g_mpso_rmsnorm_bwd_dw_slot, "md_rmsnorm_bwd_dw")
#define g_mpso_rmsnorm_bwd_fused mdev_lazy(&g_mpso_rmsnorm_bwd_fused_slot, "md_rmsnorm_bwd_fused")
#define g_mpso_layernorm_fwd mdev_lazy(&g_mpso_layernorm_fwd_slot, "md_layernorm_fwd")
#define g_mpso_layernorm_bwd mdev_lazy(&g_mpso_layernorm_bwd_slot, "md_layernorm_bwd")
#define g_mpso_layernorm_bwd_dwdb mdev_lazy(&g_mpso_layernorm_bwd_dwdb_slot, "md_layernorm_bwd_dwdb")
#define g_mpso_layernorm_bwd_fused mdev_lazy(&g_mpso_layernorm_bwd_fused_slot, "md_layernorm_bwd_fused")
#define g_mpso_norm_reduce_partial mdev_lazy(&g_mpso_norm_reduce_partial_slot, "md_norm_reduce_partial")
#define g_mpso_bn2d_fwd mdev_lazy(&g_mpso_bn2d_fwd_slot, "md_bn2d_fwd")
#define g_mpso_bn2d_bwd mdev_lazy(&g_mpso_bn2d_bwd_slot, "md_bn2d_bwd")
#define g_mpso_gn_fwd mdev_lazy(&g_mpso_gn_fwd_slot, "md_gn_fwd")
#define g_mpso_gn_bwd mdev_lazy(&g_mpso_gn_bwd_slot, "md_gn_bwd")
#define g_mpso_softmax_axis mdev_lazy(&g_mpso_softmax_axis_slot, "md_softmax_axis")
#define g_mpso_softmax_bwd mdev_lazy(&g_mpso_softmax_bwd_slot, "md_softmax_bwd")
#define g_mpso_ce_ext mdev_lazy(&g_mpso_ce_ext_slot, "md_ce_ext")
#define g_mpso_emb_fwd mdev_lazy(&g_mpso_emb_fwd_slot, "md_emb_fwd")
#define g_mpso_emb_bwd mdev_lazy(&g_mpso_emb_bwd_slot, "md_emb_bwd")
#define g_mpso_rope mdev_lazy(&g_mpso_rope_slot, "md_rope")
#define g_mpso_sdpa_fwd mdev_lazy(&g_mpso_sdpa_fwd_slot, "md_sdpa_fwd")
#define g_mpso_sdpa_fwd_fa32_f32 mdev_lazy(&g_mpso_sdpa_fwd_fa32_f32_slot, "md_sdpa_fwd_fa32_f32")
#define g_mpso_sdpa_fwd_fa64_f32 mdev_lazy(&g_mpso_sdpa_fwd_fa64_f32_slot, "md_sdpa_fwd_fa64_f32")
#define g_mpso_sdpa_fwd_fa128_f32 mdev_lazy(&g_mpso_sdpa_fwd_fa128_f32_slot, "md_sdpa_fwd_fa128_f32")
#define g_mpso_sdpa_fwd_fa32_f16 mdev_lazy(&g_mpso_sdpa_fwd_fa32_f16_slot, "md_sdpa_fwd_fa32_f16")
#define g_mpso_sdpa_fwd_fa64_f16 mdev_lazy(&g_mpso_sdpa_fwd_fa64_f16_slot, "md_sdpa_fwd_fa64_f16")
#define g_mpso_sdpa_fwd_fa128_f16 mdev_lazy(&g_mpso_sdpa_fwd_fa128_f16_slot, "md_sdpa_fwd_fa128_f16")
#define g_mpso_sdpa_bwd_delta mdev_lazy(&g_mpso_sdpa_bwd_delta_slot, "md_sdpa_bwd_delta")
#define g_mpso_sdpa_bwd_dq mdev_lazy(&g_mpso_sdpa_bwd_dq_slot, "md_sdpa_bwd_dq")
#define g_mpso_sdpa_bwd_dkv mdev_lazy(&g_mpso_sdpa_bwd_dkv_slot, "md_sdpa_bwd_dkv")
#define g_mpso_sdpa_bwd_dq_fa32_f32 mdev_lazy(&g_mpso_sdpa_bwd_dq_fa32_f32_slot, "md_sdpa_bwd_dq_fa32_f32")
#define g_mpso_sdpa_bwd_dq_fa64_f32 mdev_lazy(&g_mpso_sdpa_bwd_dq_fa64_f32_slot, "md_sdpa_bwd_dq_fa64_f32")
#define g_mpso_sdpa_bwd_dq_fa128_f32 mdev_lazy(&g_mpso_sdpa_bwd_dq_fa128_f32_slot, "md_sdpa_bwd_dq_fa128_f32")
#define g_mpso_sdpa_bwd_dq_fa32_f16 mdev_lazy(&g_mpso_sdpa_bwd_dq_fa32_f16_slot, "md_sdpa_bwd_dq_fa32_f16")
#define g_mpso_sdpa_bwd_dq_fa64_f16 mdev_lazy(&g_mpso_sdpa_bwd_dq_fa64_f16_slot, "md_sdpa_bwd_dq_fa64_f16")
#define g_mpso_sdpa_bwd_dq_fa128_f16 mdev_lazy(&g_mpso_sdpa_bwd_dq_fa128_f16_slot, "md_sdpa_bwd_dq_fa128_f16")
#define g_mpso_sdpa_bwd_dkv_fa32_f32 mdev_lazy(&g_mpso_sdpa_bwd_dkv_fa32_f32_slot, "md_sdpa_bwd_dkv_fa32_f32")
#define g_mpso_sdpa_bwd_dkv_fa64_f32 mdev_lazy(&g_mpso_sdpa_bwd_dkv_fa64_f32_slot, "md_sdpa_bwd_dkv_fa64_f32")
#define g_mpso_sdpa_bwd_dkv_fa128_f32 mdev_lazy(&g_mpso_sdpa_bwd_dkv_fa128_f32_slot, "md_sdpa_bwd_dkv_fa128_f32")
#define g_mpso_sdpa_bwd_dkv_fa32_f16 mdev_lazy(&g_mpso_sdpa_bwd_dkv_fa32_f16_slot, "md_sdpa_bwd_dkv_fa32_f16")
#define g_mpso_sdpa_bwd_dkv_fa64_f16 mdev_lazy(&g_mpso_sdpa_bwd_dkv_fa64_f16_slot, "md_sdpa_bwd_dkv_fa64_f16")
#define g_mpso_sdpa_bwd_dkv_fa128_f16 mdev_lazy(&g_mpso_sdpa_bwd_dkv_fa128_f16_slot, "md_sdpa_bwd_dkv_fa128_f16")
#define g_mpso_sdpa_vjp_ds mdev_lazy(&g_mpso_sdpa_vjp_ds_slot, "md_sdpa_vjp_ds")
#define g_mpso_sdpa_vjp_ds4 mdev_lazy(&g_mpso_sdpa_vjp_ds4_slot, "md_sdpa_vjp_ds4")
#define g_mpso_sdpa_vjp_tile mdev_lazy(&g_mpso_sdpa_vjp_tile_slot, "md_sdpa_vjp_tile")
#define g_mpso_conv2d_fwd mdev_lazy(&g_mpso_conv2d_fwd_slot, "md_conv2d_fwd")
#define g_mpso_conv2d_bwd mdev_lazy(&g_mpso_conv2d_bwd_slot, "md_conv2d_bwd")
#define g_mpso_im2col_2d mdev_lazy(&g_mpso_im2col_2d_slot, "md_im2col_2d")
#define g_mpso_col2im_2d mdev_lazy(&g_mpso_col2im_2d_slot, "md_col2im_2d")
#define g_mpso_conv_tr2d_fwd mdev_lazy(&g_mpso_conv_tr2d_fwd_slot, "md_conv_tr2d_fwd")
#define g_mpso_conv_tr2d_bwd mdev_lazy(&g_mpso_conv_tr2d_bwd_slot, "md_conv_tr2d_bwd")
#define g_mpso_add_chan_bias mdev_lazy(&g_mpso_add_chan_bias_slot, "md_add_chan_bias")
#define g_mpso_add_chan_bias_dt mdev_lazy(&g_mpso_add_chan_bias_dt_slot, "md_add_chan_bias_dt")
#define g_mpso_sum_nhw mdev_lazy(&g_mpso_sum_nhw_slot, "md_sum_nhw")
#define g_mpso_pool2d_fwd mdev_lazy(&g_mpso_pool2d_fwd_slot, "md_pool2d_fwd")
#define g_mpso_pool2d_bwd mdev_lazy(&g_mpso_pool2d_bwd_slot, "md_pool2d_bwd")
#define g_mpso_upsample_fwd mdev_lazy(&g_mpso_upsample_fwd_slot, "md_upsample_fwd")
#define g_mpso_upsample_bwd mdev_lazy(&g_mpso_upsample_bwd_slot, "md_upsample_bwd")
#define g_mpso_reduce_axis mdev_lazy(&g_mpso_reduce_axis_slot, "md_reduce_axis")
#define g_mpso_cat_slice mdev_lazy(&g_mpso_cat_slice_slot, "md_cat_slice")
#define g_mpso_slice_copy mdev_lazy(&g_mpso_slice_copy_slot, "md_slice_copy")
#define g_mpso_gather mdev_lazy(&g_mpso_gather_slot, "md_gather")
#define g_mpso_index_select mdev_lazy(&g_mpso_index_select_slot, "md_index_select")
#define g_mpso_scatter_add mdev_lazy(&g_mpso_scatter_add_slot, "md_scatter_add")
#define g_mpso_topk mdev_lazy(&g_mpso_topk_slot, "md_topk")
#define g_mpso_adamw mdev_lazy(&g_mpso_adamw_slot, "md_adamw")
#define g_mpso_adamw8bit mdev_lazy(&g_mpso_adamw8bit_slot, "md_adamw8bit")
#define g_mpso_sgd mdev_lazy(&g_mpso_sgd_slot, "md_sgd")
#define g_mpso_linear_comb mdev_lazy(&g_mpso_linear_comb_slot, "md_linear_comb")
#define g_mpso_norm_sq mdev_lazy(&g_mpso_norm_sq_slot, "md_norm_sq")
#define g_mpso_scale_inv_sqrt mdev_lazy(&g_mpso_scale_inv_sqrt_slot, "md_scale_inv_sqrt")
#define g_mpso_muon_update mdev_lazy(&g_mpso_muon_update_slot, "md_muon_update")
#define g_mpso_dequant_4bit mdev_lazy(&g_mpso_dequant_4bit_slot, "md_dequant_4bit")
#define g_mpso_moe_router mdev_lazy(&g_mpso_moe_router_slot, "md_moe_topk_router")
#define g_mpso_fp8_gemv mdev_lazy(&g_mpso_fp8_gemv_slot, "md_fp8_e4m3_gemv")
#define g_mpso_ssm_step mdev_lazy(&g_mpso_ssm_step_slot, "md_ssm_deltanet_step")
#define g_mpso_affine_scan_fwd mdev_lazy(&g_mpso_affine_scan_fwd_slot, "md_affine_scan_f32")
#define g_mpso_affine_scan_bwd mdev_lazy(&g_mpso_affine_scan_bwd_slot, "md_affine_scan_bwd_f32")
#define g_mpso_affine_scan_reduce mdev_lazy(&g_mpso_affine_scan_reduce_slot, "md_affine_scan_reduce_f32")
#define g_mpso_cconv_fwd mdev_lazy(&g_mpso_cconv_fwd_slot, "md_causal_conv1d_fwd_f32")
#define g_mpso_cconv_bwd_dx mdev_lazy(&g_mpso_cconv_bwd_dx_slot, "md_causal_conv1d_bwd_dx_f32")
#define g_mpso_cconv_bwd_dw mdev_lazy(&g_mpso_cconv_bwd_dw_slot, "md_causal_conv1d_bwd_dw_f32")
#define g_mpso_gdn_fwd_d64 mdev_lazy(&g_mpso_gdn_fwd_d64_slot, "md_gdn_chunk_fwd_d64_f32")
#define g_mpso_gdn_fwd_gen mdev_lazy(&g_mpso_gdn_fwd_gen_slot, "md_gdn_chunk_fwd_gen_f32")
#define g_mpso_gdn_bwd_d64 mdev_lazy(&g_mpso_gdn_bwd_d64_slot, "md_gdn_chunk_bwd_d64_f32")
#define g_mpso_gdn_bwd_gen mdev_lazy(&g_mpso_gdn_bwd_gen_slot, "md_gdn_chunk_bwd_gen_f32")
#define g_mpso_mom_gdn_fwd_d32 mdev_lazy(&g_mpso_mom_gdn_fwd_d32_slot, "md_mom_gdn_chunk_fwd_d32_f32")
#define g_mpso_mom_gdn_fwd_gen mdev_lazy(&g_mpso_mom_gdn_fwd_gen_slot, "md_mom_gdn_chunk_fwd_gen_f32")
#define g_mpso_mom_gdn_bwd_d32 mdev_lazy(&g_mpso_mom_gdn_bwd_d32_slot, "md_mom_gdn_chunk_bwd_d32_f32")
#define g_mpso_mom_gdn_bwd_gen mdev_lazy(&g_mpso_mom_gdn_bwd_gen_slot, "md_mom_gdn_chunk_bwd_gen_f32")
#define g_mpso_sp_gdn_fwd_gen mdev_lazy(&g_mpso_sp_gdn_fwd_gen_slot, "md_sp_gdn_seq_fwd_gen_f32")
#define g_mpso_sp_gdn_bwd_gen mdev_lazy(&g_mpso_sp_gdn_bwd_gen_slot, "md_sp_gdn_seq_bwd_gen_f32")
#define g_mpso_flag_nonfinite mdev_lazy(&g_mpso_flag_nonfinite_slot, "md_flag_nonfinite")
#define g_mpso_class_count mdev_lazy(&g_mpso_class_count_slot, "md_class_count")

static void mdev_release_scratch(void) {
    g_mdev_scratch = nil;
    g_mdev_scratch_off = 0;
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
typedef struct { uint64_t rows, cols, num_groups, rows_per_group; int32_t has_w, dt, need_dw, need_db; float eps; int32_t pad; } MDevNormFusedP;
typedef struct { uint64_t batch, ch, hw, groups; int32_t has_w, has_b, has_rm, training, dt, need_dx, need_dw, need_db; float eps, mom; } MDevNorm4P;
typedef struct { uint64_t outer, dim_size, inner, k; int32_t kind, dt; } MDevAxisP;
typedef struct { uint64_t rows, vocab; int64_t ignore_idx; int32_t need_dl, dt; float ls, lscale, valid_cnt; } MDevCeP;
typedef struct { uint64_t n_ids, dim, vocab; int32_t dt; } MDevEmbP;
typedef struct { uint64_t total_rows, seq_len, head_dim; int64_t pos_off; int32_t bwd, dt; float theta; } MDevRopeP;
typedef struct { uint64_t batch, heads, kvh, sq, sk, hd; int32_t causal, has_mask, write_lse, dt; float scale; int32_t mask_dt; uint64_t sb, sh, si, sj, window_size, nax_q_base; } MDevSdpaP;

static MDevSdpaP mdev_sdpa_params(const int64_t* ints, uint64_t n, int32_t dtype, float scale, int write_lse) {
    MDevSdpaP p = {
        (uint64_t)ints[0], (uint64_t)ints[1], (uint64_t)ints[2],
        (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5],
        (int32_t)ints[6], n > 7 ? (int32_t)ints[7] : 0, write_lse, dtype, scale,
        n >= 13 ? (int32_t)ints[8] : dtype, n >= 13 ? (uint64_t)ints[9] : 0,
        n >= 13 ? (uint64_t)ints[10] : 0, n >= 13 ? (uint64_t)ints[11] : (uint64_t)ints[4],
        n >= 13 ? (uint64_t)ints[12] : 1,
        (n >= 14 && ints[13] > 0) ? (uint64_t)ints[13] : 0u, 0u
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

static void mdev_mps_bmm_strided(
    id<MTLBuffer> buf_a, NSUInteger off_a, NSUInteger row_bytes_a, NSUInteger mat_bytes_a,
    id<MTLBuffer> buf_b, NSUInteger off_b, NSUInteger row_bytes_b, NSUInteger mat_bytes_b,
    id<MTLBuffer> buf_c, NSUInteger off_c, NSUInteger row_bytes_c, NSUInteger mat_bytes_c,
    NSUInteger batches, int32_t ta, int32_t tb,
    NSUInteger m, NSUInteger n, NSUInteger k,
    float alpha, float beta, int32_t is_f16
) {
    MPSDataType dt = is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    NSUInteger ar = ta ? k : m, ac = ta ? m : k;
    NSUInteger br = tb ? n : k, bc = tb ? k : n;
    if (batches > 1 && (mat_bytes_a != ar * row_bytes_a || mat_bytes_b != br * row_bytes_b || mat_bytes_c != m * row_bytes_c)) {
        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:ar columns:ac rowBytes:row_bytes_a dataType:dt];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:br columns:bc rowBytes:row_bytes_b dataType:dt];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n rowBytes:row_bytes_c dataType:dt];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_device transposeLeft:(ta!=0) transposeRight:(tb!=0) resultRows:m resultColumns:n interiorColumns:k alpha:alpha beta:beta];
        for (NSUInteger bi = 0; bi < batches; ++bi) {
            MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a offset:off_a + bi * mat_bytes_a descriptor:da];
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b offset:off_b + bi * mat_bytes_b descriptor:db];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c offset:off_c + bi * mat_bytes_c descriptor:dc];
            [mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        }
        return;
    }
    MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:ar columns:ac matrices:batches rowBytes:row_bytes_a matrixBytes:mat_bytes_a dataType:dt];
    MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:br columns:bc matrices:batches rowBytes:row_bytes_b matrixBytes:mat_bytes_b dataType:dt];
    MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n matrices:batches rowBytes:row_bytes_c matrixBytes:mat_bytes_c dataType:dt];
    MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a offset:off_a descriptor:da];
    MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b offset:off_b descriptor:db];
    MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c offset:off_c descriptor:dc];
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_device transposeLeft:(ta!=0) transposeRight:(tb!=0) resultRows:m resultColumns:n interiorColumns:k alpha:alpha beta:beta];
    mm.batchStart = 0;
    mm.batchSize = batches;
    [mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
}

#include "metal_sdpa_nax.h"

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
                    /* Fast path: upcast BF16 to F32 scratch, run MPS GEMM/BMM, downcast */
                    uint64_t na = (uint64_t)batch * m * k, nb = (uint64_t)batch * k * n, nc = (uint64_t)batch * m * n;
                    int contig_bmm = (batch == 1) || (sa == (int64_t)(m * k) && sb == (int64_t)(k * n) && sc == (int64_t)(m * n));
                    if (contig_bmm) {
                        id<MTLBuffer> sc_buf = mdev_scratch_ensure((na + nb + nc) * 4u + 1024u);
                        size_t oa = mdev_scratch_alloc(na * 4u);
                        size_t ob = mdev_scratch_alloc(nb * 4u);
                        size_t oc = mdev_scratch_alloc(nc * 4u);
                        id<MTLComputeCommandEncoder> e = mt_enc();
                        mdev_cast_buf(e, mt_buf(ptrs[0]), 0, sc_buf, oa, na, 2, 0);
                        mdev_cast_buf(e, mt_buf(ptrs[1]), 0, sc_buf, ob, nb, 2, 0);
                        if (beta != 0.0f) mdev_cast_buf(e, mt_buf(ptrs[2]), 0, sc_buf, oc, nc, 2, 0);
                        mt_end_enc();
                        NSUInteger ac = ta ? (NSUInteger)m : (NSUInteger)k;
                        NSUInteger bc = tb ? (NSUInteger)k : (NSUInteger)n;
                        mdev_mps_bmm_strided(
                            sc_buf, oa, ac * 4u, (NSUInteger)(m * k) * 4u,
                            sc_buf, ob, bc * 4u, (NSUInteger)(k * n) * 4u,
                            sc_buf, oc, (NSUInteger)n * 4u, (NSUInteger)(m * n) * 4u,
                            (NSUInteger)batch, ta, tb, (NSUInteger)m, (NSUInteger)n, (NSUInteger)k,
                            alpha, beta, 0);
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
                int need_dx = (int32_t)ints[3], need_dw = (int32_t)ints[4];
                int use_fused_bwd = (need_dx && need_dw && ptrs[4] && ptrs[5] && (cols & 3u) == 0u && cols <= 2048u && rows >= 32u);
                int use_split_dw = (!use_fused_bwd && need_dw && ptrs[5] && rows >= 8u);
                uint64_t f_ng = use_fused_bwd ? ((rows >= 512u) ? 64u : ((rows + 15u) / 16u)) : 0u;
                uint64_t f_rpg = use_fused_bwd ? ((rows + f_ng - 1u) / f_ng) : 0u;
                size_t rs_need = ptrs[3] ? 0u : ((rows * 4u + 255u) & ~((size_t)255u));
                size_t tmp_y_need = ptrs[3] ? 0u : ((rows * cols * 4u + 255u) & ~((size_t)255u));
                size_t dw_sc_need = use_fused_bwd ? ((f_ng * cols * 4u + 255u) & ~((size_t)255u)) : ((need_dw && !use_split_dw) ? (cols * 4u) : 0u);
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(dw_sc_need + rs_need + tmp_y_need + 512u);
                size_t od = use_fused_bwd ? mdev_scratch_alloc(f_ng * cols * 4u) : ((need_dw && !use_split_dw) ? mdev_scratch_alloc(cols * 4u) : 0u);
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
                if (use_fused_bwd) {
                    MDevNormFusedP fp = { rows, cols, f_ng, f_rpg, (int32_t)ints[2], dtype_code, 1, 0, eps, 0 };
                    [e setComputePipelineState:g_mpso_rmsnorm_bwd_fused];
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                    [e setBuffer:rs_buf offset:rs_off atIndex:3];
                    [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                    [e setBuffer:sc_buf offset:od atIndex:5];
                    [e setBytes:&fp length:sizeof(fp) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)f_ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e setComputePipelineState:g_mpso_norm_reduce_partial];
                    [e setBuffer:sc_buf offset:od atIndex:0];
                    [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:1];
                    [e setBytes:&fp length:sizeof(fp) atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(((cols >> 2) + 7u) / 8u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return 0;
                }
                if (need_dw && !use_split_dw) mdev_zero_f32(e, sc_buf, od, cols);
                if (need_dx || (need_dw && !use_split_dw)) {
                    MDevRowColP p = { rows, cols, (int32_t)ints[2], dtype_code, need_dx, use_split_dw ? 0 : need_dw, 0, eps };
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                    [e setBuffer:rs_buf offset:rs_off atIndex:3];
                    [e setBuffer:mdev_buf_or_zero(ptrs[4]) offset:0 atIndex:4];
                    [e setBuffer:use_split_dw ? mdev_buf_or_zero(0) : sc_buf offset:od atIndex:5];
                    [e setBytes:&p length:sizeof(p) atIndex:6];
                    mdev_disp_tg(e, g_mpso_rmsnorm_bwd, rows);
                }
                if (use_split_dw) {
                    MDevRowColP dp = { rows, cols, (int32_t)ints[2], dtype_code, 0, 1, 0, eps };
                    [e setComputePipelineState:g_mpso_rmsnorm_bwd_dw];
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:rs_buf offset:rs_off atIndex:2];
                    [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:3];
                    [e setBytes:&dp length:sizeof(dp) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((cols + 31u) / 32u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (need_dw && ptrs[5]) {
                    mdev_cast_buf(e, sc_buf, od, mt_buf(ptrs[5]), 0, cols, 0, dtype_code);
                }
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
                int need_dx = (int32_t)ints[3], need_dw = (int32_t)ints[4], need_db = (int32_t)ints[5];
                int use_fused_bwd = (need_dx && (need_dw || need_db) && ptrs[5] && (!need_dw || ptrs[6]) && (!need_db || ptrs[7]) && (cols & 3u) == 0u && cols <= 2048u && rows >= 32u);
                int use_split = (!use_fused_bwd && (need_dw || need_db) && rows >= 8u && (!need_dw || ptrs[6]) && (!need_db || ptrs[7]));
                uint64_t f_ng = use_fused_bwd ? ((rows >= 512u) ? 64u : ((rows + 15u) / 16u)) : 0u;
                uint64_t f_rpg = use_fused_bwd ? ((rows + f_ng - 1u) / f_ng) : 0u;
                int need_stats = (!ptrs[3] || !ptrs[4]);
                size_t extra_stats = need_stats ? (((rows * 8u + 512u) + (rows * cols * 4u + 255u)) & ~((size_t)255u)) : 0u;
                size_t dwb_sc = use_fused_bwd ? ((((need_dw ? f_ng * cols * 4u : 0u) + 255u) & ~((size_t)255u)) + (((need_db ? f_ng * cols * 4u : 0u) + 255u) & ~((size_t)255u))) : (use_split ? 0u : (cols * 8u));
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(dwb_sc + extra_stats + 1024u);
                size_t odw = use_fused_bwd ? (need_dw ? mdev_scratch_alloc(f_ng * cols * 4u) : 0u) : (use_split ? 0u : mdev_scratch_alloc(cols * 4u));
                size_t odb = use_fused_bwd ? (need_db ? mdev_scratch_alloc(f_ng * cols * 4u) : 0u) : (use_split ? 0u : mdev_scratch_alloc(cols * 4u));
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
                if (use_fused_bwd) {
                    MDevNormFusedP fp = { rows, cols, f_ng, f_rpg, (int32_t)ints[2], dtype_code, need_dw, need_db, eps, 0 };
                    [e setComputePipelineState:g_mpso_layernorm_bwd_fused];
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                    [e setBuffer:m_buf offset:m_off atIndex:3];
                    [e setBuffer:r_buf offset:r_off atIndex:4];
                    [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:5];
                    [e setBuffer:need_dw ? sc_buf : mdev_buf_or_zero(0) offset:odw atIndex:6];
                    [e setBuffer:need_db ? sc_buf : mdev_buf_or_zero(0) offset:odb atIndex:7];
                    [e setBytes:&fp length:sizeof(fp) atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)f_ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e setComputePipelineState:g_mpso_norm_reduce_partial];
                    [e setBytes:&fp length:sizeof(fp) atIndex:2];
                    if (need_dw) {
                        [e setBuffer:sc_buf offset:odw atIndex:0];
                        [e setBuffer:mt_buf(ptrs[6]) offset:0 atIndex:1];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(((cols >> 2) + 7u) / 8u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (need_db) {
                        [e setBuffer:sc_buf offset:odb atIndex:0];
                        [e setBuffer:mt_buf(ptrs[7]) offset:0 atIndex:1];
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(((cols >> 2) + 7u) / 8u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    return 0;
                }
                if (!use_split) { mdev_zero_f32(e, sc_buf, odw, cols); mdev_zero_f32(e, sc_buf, odb, cols); }
                if (need_dx || !use_split) {
                    MDevRowColP p = { rows, cols, (int32_t)ints[2], dtype_code, need_dx, use_split ? 0 : need_dw, use_split ? 0 : need_db, eps };
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mdev_buf_or_zero(ptrs[2]) offset:0 atIndex:2];
                    [e setBuffer:m_buf offset:m_off atIndex:3];
                    [e setBuffer:r_buf offset:r_off atIndex:4];
                    [e setBuffer:mdev_buf_or_zero(ptrs[5]) offset:0 atIndex:5];
                    [e setBuffer:use_split ? mdev_buf_or_zero(0) : sc_buf offset:odw atIndex:6];
                    [e setBuffer:use_split ? mdev_buf_or_zero(0) : sc_buf offset:odb atIndex:7];
                    [e setBytes:&p length:sizeof(p) atIndex:8];
                    mdev_disp_tg(e, g_mpso_layernorm_bwd, rows);
                }
                if (use_split) {
                    MDevRowColP dp = { rows, cols, (int32_t)ints[2], dtype_code, 0, need_dw, need_db, eps };
                    [e setComputePipelineState:g_mpso_layernorm_bwd_dwdb];
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:m_buf offset:m_off atIndex:2];
                    [e setBuffer:r_buf offset:r_off atIndex:3];
                    [e setBuffer:mdev_buf_or_zero(ptrs[6]) offset:0 atIndex:4];
                    [e setBuffer:mdev_buf_or_zero(ptrs[7]) offset:0 atIndex:5];
                    [e setBytes:&dp length:sizeof(dp) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((cols + 31u) / 32u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    if (need_dw && ptrs[6]) mdev_cast_buf(e, sc_buf, odw, mt_buf(ptrs[6]), 0, cols, 0, dtype_code);
                    if (need_db && ptrs[7]) mdev_cast_buf(e, sc_buf, odb, mt_buf(ptrs[7]), 0, cols, 0, dtype_code);
                }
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
                mdev_disp_tg(e, g_mpso_bn2d_fwd, p.ch);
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
                mdev_disp_tg(e, g_mpso_bn2d_bwd, ch);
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
                mdev_disp_tg(e, g_mpso_gn_fwd, p.batch * p.groups);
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
                mdev_disp_tg(e, g_mpso_gn_bwd, p.batch * p.groups);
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
                mdev_disp_tg(e, g_mpso_softmax_bwd, p.outer * p.inner);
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
                [e setComputePipelineState:g_mpso_ce_ext];
                NSUInteger ce_ntg = (p.vocab >= 8192u) ? 256u : 128u;
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(ce_ntg, 1, 1)];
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
                MDevSdpaP p = mdev_sdpa_params(ints, n_ints, dtype_code, floats[0], ptrs[5] ? 1 : 0);
                // The no-LSE kernels still need a valid binding, but never write it.
                id<MTLBuffer> lse_b = ptrs[5] ? mt_buf(ptrs[5]) : mdev_scratch_ensure(sizeof(float));
                if (!lse_b) return -1;
                if (p.has_mask == 0 && p.window_size == 0u && (p.sq >= 16u || p.sk >= 16u)) {
                    uint64_t nax_bq = 64u;
                    id<MTLComputePipelineState> nax_pso = mdev_pick_nax_sdpa_fwd(dtype_code, p.hd, p.sq, p.sk, p.causal, p.write_lse, &nax_bq);
                    if (nax_pso) {
                        // A causal query cannot see later keys. Run complete HD128
                        // tiles with the aligned pipeline and keep the real head
                        // strides in p. The bounds-checked pipeline owns the tail.
                        id<MTLComputePipelineState> tail = nil;
                        uint64_t main_rows = p.sq;
                        uint64_t prefix = p.sq & ~31ull;
                        if (p.causal && p.hd == 128u && (dtype_code == 0 || dtype_code == 1) &&
                            nax_bq == 64u && prefix >= 128u && p.sk >= prefix) {
                            uint64_t width;
                            id<MTLComputePipelineState> full = mdev_pick_nax_sdpa_fwd(
                                dtype_code, p.hd, prefix, prefix, p.causal, p.write_lse, &width);
                            if (full && width == 32u) {
                                if (prefix < p.sq) tail = nax_pso;
                                nax_pso = full;
                                nax_bq = width;
                                main_rows = prefix;
                            }
                        }
                        id<MTLComputeCommandEncoder> e = mt_enc();
                        [e setComputePipelineState:nax_pso];
                        [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                        [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                        [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                        [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:3];
                        [e setBuffer:lse_b offset:0 atIndex:4];
                        [e setBytes:&p length:sizeof(p) atIndex:5];
                        // The aligned causal kernels run the longest rows first.
                        // Adjacent heads share K/V and finish similar amounts of work.
                        NSUInteger tiles = (main_rows + nax_bq - 1u) / nax_bq;
                        NSUInteger heads = p.batch * p.heads;
                        // Four SIMD groups can share the same key/value rows.
                        // Each pair of threadgroups covers 32 rows of four heads.
                        bool grouped = p.causal && nax_bq == 32u && dtype_code == 0 &&
                            p.hd == 128u && p.kvh && (p.heads / p.kvh) % 4u == 0u;
                        MTLSize grid = p.causal && nax_bq == 32u
                            ? MTLSizeMake(grouped ? heads / 2 : heads, tiles, 1) : MTLSizeMake(tiles, heads, 1);
                        [e dispatchThreadgroups:grid
                            threadsPerThreadgroup:MTLSizeMake(grouped ? 128u : (nax_bq / 16u) * 32u, 1, 1)];
                        if (tail) {
                            p.nax_q_base = main_rows;
                            [e setComputePipelineState:tail];
                            [e setBytes:&p length:sizeof(p) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(1, heads, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        return 0;
                    }
                }
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mdev_buf_or_zero(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:lse_b offset:0 atIndex:5];
                [e setBytes:&p length:sizeof(p) atIndex:6];
                id<MTLComputePipelineState> fa_pso = nil;
                uint64_t br = 32u, ntg = 128u;
                if (p.sq >= 16u || p.sk >= 16u) {
                    if (dtype_code == 0 || dtype_code == 2) {
                        if (p.hd == 32u) fa_pso = g_mpso_sdpa_fwd_fa32_f32;
                        else if (p.hd == 64u) fa_pso = g_mpso_sdpa_fwd_fa64_f32;
                        else if (p.hd == 128u) fa_pso = g_mpso_sdpa_fwd_fa128_f32;
                    } else if (dtype_code == 1) {
                        if (p.hd == 32u) fa_pso = g_mpso_sdpa_fwd_fa32_f16;
                        else if (p.hd == 64u) fa_pso = g_mpso_sdpa_fwd_fa64_f16;
                        else if (p.hd == 128u) fa_pso = g_mpso_sdpa_fwd_fa128_f16;
                    }
                }
                if (fa_pso) {
                    [e setComputePipelineState:fa_pso];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((p.sq + br - 1u) / br), (NSUInteger)(p.batch * p.heads), 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)ntg, 1, 1)];
                } else {
                    mt_disp_1d(e, g_mpso_sdpa_fwd, p.batch * p.heads * p.sq);
                }
                return 0;
            }
            case 29: { /* SDPA_BWD (non-atomic tiled FlashAttention-2 with fallback) */
                MDevSdpaP p = mdev_sdpa_params(ints, n_ints, dtype_code, floats[0], 1);
                if (p.has_mask && n_ptrs < 10) return -1;
                uint64_t b=(uint64_t)ints[0], h=(uint64_t)ints[1], kvh=(uint64_t)ints[2], sq=(uint64_t)ints[3], sk=(uint64_t)ints[4], hd=(uint64_t)ints[5];
                uint64_t q_rows = b*h*sq, kv_rows = b*kvh*sk;
                uint64_t qn = q_rows*hd, kvn = kv_rows*hd;
                uint64_t bh = b * h, bkvh = b * kvh, group = h / kvh;
                int use_vjp = ((dtype_code == 0 || dtype_code == 1) && !p.has_mask && p.window_size == 0u && sq >= 32u && sk >= 32u && hd >= 32u) ? 1 : 0;
                uint64_t vjp_bq = (sq < 256u) ? sq : 256u;
                uint64_t vjp_bk = (sk < 256u) ? sk : 256u;
                int vjp_tiled = (vjp_bq < sq || vjp_bk < sk) ? 1 : 0;
                size_t vjp_esz = (dtype_code == 1) ? 2u : 4u;
                size_t vjp_mat_b = use_vjp ? (size_t)(bh * vjp_bq * vjp_bk) * vjp_esz : 0u;
                size_t vjp_qt_b = (use_vjp && vjp_tiled) ? (size_t)(bh * vjp_bq * hd) * vjp_esz : 0u;
                size_t vjp_kvt_b = (use_vjp && vjp_tiled) ? (size_t)(bkvh * vjp_bk * hd) * vjp_esz : 0u;
                size_t base_need = (size_t)(q_rows * 4u + 2048u) + (ptrs[6] ? 0u : (size_t)(qn * vjp_esz)) + (ptrs[7] ? 0u : (size_t)(kvn * vjp_esz)) + (ptrs[8] ? 0u : (size_t)(kvn * vjp_esz));
                size_t total_need = base_need + (use_vjp ? (4u * ((vjp_mat_b + 255u) & ~((size_t)255u)) + 3u * ((vjp_qt_b + 255u) & ~((size_t)255u)) + 4u * ((vjp_kvt_b + 255u) & ~((size_t)255u))) : 0u);
                id<MTLBuffer> sc_buf = mdev_scratch_ensure(total_need);
                size_t odel = mdev_scratch_alloc(q_rows * 4u);
                size_t odq = 0, odk = 0, odv = 0;
                if (!ptrs[6]) { odq = mdev_scratch_alloc(qn * (dtype_code == 0 ? 4u : 2u)); }
                if (!ptrs[7]) { odk = mdev_scratch_alloc(kvn * (dtype_code == 0 ? 4u : 2u)); }
                if (!ptrs[8]) { odv = mdev_scratch_alloc(kvn * (dtype_code == 0 ? 4u : 2u)); }
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_sdpa_bwd_delta];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:sc_buf offset:odel atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)q_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (use_vjp) {
                    int32_t is_f16 = (dtype_code == 1) ? 1 : 0;
                    size_t esz = vjp_esz;
                    uint64_t bq = vjp_bq, bk = vjp_bk;
                    size_t o_s = mdev_scratch_alloc(vjp_mat_b);
                    size_t o_dp = mdev_scratch_alloc(vjp_mat_b);
                    size_t o_ds = mdev_scratch_alloc(vjp_mat_b);
                    size_t o_p = mdev_scratch_alloc(vjp_mat_b);
                    size_t o_qt = vjp_tiled ? mdev_scratch_alloc(vjp_qt_b) : 0u;
                    size_t o_dot = vjp_tiled ? mdev_scratch_alloc(vjp_qt_b) : 0u;
                    size_t o_dqt = vjp_tiled ? mdev_scratch_alloc(vjp_qt_b) : 0u;
                    size_t o_kt = vjp_tiled ? mdev_scratch_alloc(vjp_kvt_b) : 0u;
                    size_t o_vt = vjp_tiled ? mdev_scratch_alloc(vjp_kvt_b) : 0u;
                    size_t o_dkt = vjp_tiled ? mdev_scratch_alloc(vjp_kvt_b) : 0u;
                    size_t o_dvt = vjp_tiled ? mdev_scratch_alloc(vjp_kvt_b) : 0u;
                    id<MTLBuffer> b_do = mt_buf(ptrs[0]);
                    id<MTLBuffer> b_q = mt_buf(ptrs[2]);
                    id<MTLBuffer> b_k = mt_buf(ptrs[3]);
                    id<MTLBuffer> b_v = mt_buf(ptrs[4]);
                    id<MTLBuffer> b_lse = mt_buf(ptrs[5]);
                    id<MTLBuffer> b_dq = ptrs[6] ? mt_buf(ptrs[6]) : sc_buf;
                    size_t off_dq0 = ptrs[6] ? 0u : odq;
                    id<MTLBuffer> b_dk = ptrs[7] ? mt_buf(ptrs[7]) : sc_buf;
                    size_t off_dk0 = ptrs[7] ? 0u : odk;
                    id<MTLBuffer> b_dv = ptrs[8] ? mt_buf(ptrs[8]) : sc_buf;
                    size_t off_dv0 = ptrs[8] ? 0u : odv;
                    NSUInteger rb_q = (NSUInteger)(hd * esz);
                    MTLSize tg_t = MTLSizeMake((NSUInteger)((hd >= 32u) ? 32u : hd), 8, 1);
                    if (p.causal && vjp_tiled && sk > sq) {
                        MDevScalarP zp = { kvn, 0, dtype_code, 0, 0.0f, 0.0f };
                        [e setBuffer:b_dk offset:off_dk0 atIndex:0];
                        [e setBytes:&zp length:sizeof(zp) atIndex:1];
                        mt_disp_1d(e, g_mpso_fill, kvn);
                        [e setBuffer:b_dv offset:off_dv0 atIndex:0];
                        [e setBytes:&zp length:sizeof(zp) atIndex:1];
                        mt_disp_1d(e, g_mpso_fill, kvn);
                    }
                    mt_end_enc();
                    for (uint64_t i0 = 0; i0 < sq; i0 += bq) {
                        uint64_t cur_bq = (i0 + bq <= sq) ? bq : (sq - i0);
                        NSUInteger gsq = (NSUInteger)(group * cur_bq);
                        NSUInteger gmb_q = (NSUInteger)(gsq * hd * esz);
                        if (vjp_tiled) {
                            id<MTLComputeCommandEncoder> ep = mt_enc();
                            struct { uint64_t n_batch, tile_rows, full_rows, row_off, hd; int32_t mode, accum, dt; } tp = {
                                bh, cur_bq, sq, i0, hd, 0, 0, dtype_code
                            };
                            [ep setComputePipelineState:g_mpso_sdpa_vjp_tile];
                            [ep setBytes:&tp length:sizeof(tp) atIndex:2];
                            [ep setBuffer:b_q offset:0 atIndex:0];
                            [ep setBuffer:sc_buf offset:o_qt atIndex:1];
                            [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bq, (NSUInteger)bh) threadsPerThreadgroup:tg_t];
                            [ep setBuffer:b_do offset:0 atIndex:0];
                            [ep setBuffer:sc_buf offset:o_dot atIndex:1];
                            [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bq, (NSUInteger)bh) threadsPerThreadgroup:tg_t];
                            mt_end_enc();
                        }
                        id<MTLBuffer> q_src = vjp_tiled ? sc_buf : b_q;
                        size_t q_off = vjp_tiled ? o_qt : 0u;
                        id<MTLBuffer> do_src = vjp_tiled ? sc_buf : b_do;
                        size_t do_off = vjp_tiled ? o_dot : 0u;
                        id<MTLBuffer> dq_dst = vjp_tiled ? sc_buf : b_dq;
                        size_t dq_off = vjp_tiled ? o_dqt : off_dq0;
                        int first_j = 1;
                        for (uint64_t j0 = 0; j0 < sk; j0 += bk) {
                            if (p.causal && j0 >= i0 + cur_bq) break;
                            uint64_t cur_bk = (j0 + bk <= sk) ? bk : (sk - j0);
                            int first_i = p.causal ? ((i0 == 0) || (j0 >= i0)) : (i0 == 0);
                            NSUInteger rbs = (NSUInteger)(cur_bk * esz);
                            NSUInteger gmb_s = (NSUInteger)(gsq * cur_bk * esz);
                            NSUInteger mb_kv_t = (NSUInteger)(cur_bk * hd * esz);
                            if (vjp_tiled) {
                                id<MTLComputeCommandEncoder> ep = mt_enc();
                                struct { uint64_t n_batch, tile_rows, full_rows, row_off, hd; int32_t mode, accum, dt; } tp = {
                                    bkvh, cur_bk, sk, j0, hd, 0, 0, dtype_code
                                };
                                [ep setComputePipelineState:g_mpso_sdpa_vjp_tile];
                                [ep setBytes:&tp length:sizeof(tp) atIndex:2];
                                [ep setBuffer:b_k offset:0 atIndex:0];
                                [ep setBuffer:sc_buf offset:o_kt atIndex:1];
                                [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bk, (NSUInteger)bkvh) threadsPerThreadgroup:tg_t];
                                [ep setBuffer:b_v offset:0 atIndex:0];
                                [ep setBuffer:sc_buf offset:o_vt atIndex:1];
                                [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bk, (NSUInteger)bkvh) threadsPerThreadgroup:tg_t];
                                mt_end_enc();
                            }
                            id<MTLBuffer> k_src = vjp_tiled ? sc_buf : b_k;
                            size_t k_off = vjp_tiled ? o_kt : 0u;
                            id<MTLBuffer> v_src = vjp_tiled ? sc_buf : b_v;
                            size_t v_off = vjp_tiled ? o_vt : 0u;
                            id<MTLBuffer> dk_dst = vjp_tiled ? sc_buf : b_dk;
                            size_t dk_off = vjp_tiled ? o_dkt : off_dk0;
                            id<MTLBuffer> dv_dst = vjp_tiled ? sc_buf : b_dv;
                            size_t dv_off = vjp_tiled ? o_dvt : off_dv0;
                            mdev_mps_bmm_strided(
                                q_src, q_off, rb_q, gmb_q,
                                k_src, k_off, rb_q, mb_kv_t,
                                sc_buf, o_s, rbs, gmb_s,
                                (NSUInteger)bkvh, 0, 1, gsq, (NSUInteger)cur_bk, (NSUInteger)hd,
                                p.scale, 0.0f, is_f16);
                            mdev_mps_bmm_strided(
                                do_src, do_off, rb_q, gmb_q,
                                v_src, v_off, rb_q, mb_kv_t,
                                sc_buf, o_dp, rbs, gmb_s,
                                (NSUInteger)bkvh, 0, 1, gsq, (NSUInteger)cur_bk, (NSUInteger)hd,
                                1.0f, 0.0f, is_f16);
                            id<MTLComputeCommandEncoder> eds = mt_enc();
                            struct { uint64_t bh, bq, bk, sq, sk, i0, j0; int32_t causal, dt, pad0, pad1; } dp = {
                                bh, cur_bq, cur_bk, sq, sk, i0, j0, p.causal, dtype_code, 0, 0
                            };
                            if ((cur_bk & 3u) == 0u) {
                                uint64_t bk4 = cur_bk >> 2;
                                [eds setComputePipelineState:g_mpso_sdpa_vjp_ds4];
                                [eds setBuffer:sc_buf offset:o_s atIndex:0];
                                [eds setBuffer:sc_buf offset:o_dp atIndex:1];
                                [eds setBuffer:b_lse offset:0 atIndex:2];
                                [eds setBuffer:sc_buf offset:odel atIndex:3];
                                [eds setBuffer:sc_buf offset:o_ds atIndex:4];
                                [eds setBuffer:sc_buf offset:o_p atIndex:5];
                                [eds setBytes:&dp length:sizeof(dp) atIndex:6];
                                [eds dispatchThreads:MTLSizeMake((NSUInteger)bk4, (NSUInteger)cur_bq, (NSUInteger)bh)
                                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)((bk4 >= 32u) ? 32u : bk4), 8, 1)];
                            } else {
                                [eds setComputePipelineState:g_mpso_sdpa_vjp_ds];
                                [eds setBuffer:sc_buf offset:o_s atIndex:0];
                                [eds setBuffer:sc_buf offset:o_dp atIndex:1];
                                [eds setBuffer:b_lse offset:0 atIndex:2];
                                [eds setBuffer:sc_buf offset:odel atIndex:3];
                                [eds setBuffer:sc_buf offset:o_ds atIndex:4];
                                [eds setBuffer:sc_buf offset:o_p atIndex:5];
                                [eds setBytes:&dp length:sizeof(dp) atIndex:6];
                                [eds dispatchThreads:MTLSizeMake((NSUInteger)cur_bk, (NSUInteger)cur_bq, (NSUInteger)bh)
                                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)((cur_bk >= 32u) ? 32u : cur_bk), 8, 1)];
                            }
                            mt_end_enc();
                            mdev_mps_bmm_strided(
                                sc_buf, o_ds, rbs, gmb_s,
                                k_src, k_off, rb_q, mb_kv_t,
                                dq_dst, dq_off, rb_q, gmb_q,
                                (NSUInteger)bkvh, 0, 0, gsq, (NSUInteger)hd, (NSUInteger)cur_bk,
                                p.scale, first_j ? 0.0f : 1.0f, is_f16);
                            mdev_mps_bmm_strided(
                                sc_buf, o_p, rbs, gmb_s,
                                do_src, do_off, rb_q, gmb_q,
                                dv_dst, dv_off, rb_q, mb_kv_t,
                                (NSUInteger)bkvh, 1, 0, (NSUInteger)cur_bk, (NSUInteger)hd, gsq,
                                1.0f, (vjp_tiled || first_i) ? 0.0f : 1.0f, is_f16);
                            mdev_mps_bmm_strided(
                                sc_buf, o_ds, rbs, gmb_s,
                                q_src, q_off, rb_q, gmb_q,
                                dk_dst, dk_off, rb_q, mb_kv_t,
                                (NSUInteger)bkvh, 1, 0, (NSUInteger)cur_bk, (NSUInteger)hd, gsq,
                                p.scale, (vjp_tiled || first_i) ? 0.0f : 1.0f, is_f16);
                            if (vjp_tiled) {
                                id<MTLComputeCommandEncoder> ep = mt_enc();
                                struct { uint64_t n_batch, tile_rows, full_rows, row_off, hd; int32_t mode, accum, dt; } tp = {
                                    bkvh, cur_bk, sk, j0, hd, 2, first_i ? 0 : 1, dtype_code
                                };
                                [ep setComputePipelineState:g_mpso_sdpa_vjp_tile];
                                [ep setBytes:&tp length:sizeof(tp) atIndex:2];
                                [ep setBuffer:b_dv offset:off_dv0 atIndex:0];
                                [ep setBuffer:sc_buf offset:o_dvt atIndex:1];
                                [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bk, (NSUInteger)bkvh) threadsPerThreadgroup:tg_t];
                                [ep setBuffer:b_dk offset:off_dk0 atIndex:0];
                                [ep setBuffer:sc_buf offset:o_dkt atIndex:1];
                                [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bk, (NSUInteger)bkvh) threadsPerThreadgroup:tg_t];
                                mt_end_enc();
                            }
                            first_j = 0;
                        }
                        if (vjp_tiled) {
                            id<MTLComputeCommandEncoder> ep = mt_enc();
                            struct { uint64_t n_batch, tile_rows, full_rows, row_off, hd; int32_t mode, accum, dt; } tp = {
                                bh, cur_bq, sq, i0, hd, 1, 0, dtype_code
                            };
                            [ep setComputePipelineState:g_mpso_sdpa_vjp_tile];
                            [ep setBytes:&tp length:sizeof(tp) atIndex:2];
                            [ep setBuffer:b_dq offset:off_dq0 atIndex:0];
                            [ep setBuffer:sc_buf offset:o_dqt atIndex:1];
                            [ep dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)cur_bq, (NSUInteger)bh) threadsPerThreadgroup:tg_t];
                            mt_end_enc();
                        }
                    }
                    return 0;
                }
                id<MTLComputePipelineState> dq_pso = nil, dkv_pso = nil;
                uint64_t dq_br = 32u, dq_ntg = 128u, dkv_bc = 32u, dkv_ntg = 128u;
                if (sq >= 16u || sk >= 16u) {
                    if (dtype_code == 0 || dtype_code == 2) {
                        if (hd == 32u) { dq_pso = g_mpso_sdpa_bwd_dq_fa32_f32; dkv_pso = g_mpso_sdpa_bwd_dkv_fa32_f32; }
                        else if (hd == 64u) { dq_pso = g_mpso_sdpa_bwd_dq_fa64_f32; dkv_pso = g_mpso_sdpa_bwd_dkv_fa64_f32; dq_br = 16u; dq_ntg = 64u; }
                        else if (hd == 128u) { dq_pso = g_mpso_sdpa_bwd_dq_fa128_f32; dkv_pso = g_mpso_sdpa_bwd_dkv_fa128_f32; dq_br = 16u; dq_ntg = 64u; dkv_bc = 16u; dkv_ntg = 64u; }
                    } else if (dtype_code == 1) {
                        if (hd == 32u) { dq_pso = g_mpso_sdpa_bwd_dq_fa32_f16; dkv_pso = g_mpso_sdpa_bwd_dkv_fa32_f16; }
                        else if (hd == 64u) { dq_pso = g_mpso_sdpa_bwd_dq_fa64_f16; dkv_pso = g_mpso_sdpa_bwd_dkv_fa64_f16; }
                        else if (hd == 128u) { dq_pso = g_mpso_sdpa_bwd_dq_fa128_f16; dkv_pso = g_mpso_sdpa_bwd_dkv_fa128_f16; dq_br = 16u; dq_ntg = 64u; dkv_bc = 32u; dkv_ntg = 128u; }
                    }
                }
                [e setComputePipelineState:dq_pso ? dq_pso : g_mpso_sdpa_bwd_dq];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:4];
                [e setBuffer:sc_buf offset:odel atIndex:5];
                [e setBuffer:ptrs[6] ? mt_buf(ptrs[6]) : sc_buf offset:ptrs[6] ? 0 : odq atIndex:6];
                [e setBytes:&p length:sizeof(p) atIndex:7];
                [e setBuffer:mdev_buf_or_zero(p.has_mask ? ptrs[9] : 0) offset:0 atIndex:8];
                if (dq_pso) {
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((sq + dq_br - 1u) / dq_br), (NSUInteger)(b * h), 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)dq_ntg, 1, 1)];
                } else {
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)q_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [e setComputePipelineState:dkv_pso ? dkv_pso : g_mpso_sdpa_bwd_dkv];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:4];
                [e setBuffer:sc_buf offset:odel atIndex:5];
                [e setBuffer:ptrs[7] ? mt_buf(ptrs[7]) : sc_buf offset:ptrs[7] ? 0 : odk atIndex:6];
                [e setBuffer:ptrs[8] ? mt_buf(ptrs[8]) : sc_buf offset:ptrs[8] ? 0 : odv atIndex:7];
                [e setBytes:&p length:sizeof(p) atIndex:8];
                [e setBuffer:mdev_buf_or_zero(p.has_mask ? ptrs[9] : 0) offset:0 atIndex:9];
                if (dkv_pso) {
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((sk + dkv_bc - 1u) / dkv_bc), (NSUInteger)(b * kvh), 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)dkv_ntg, 1, 1)];
                } else {
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)kv_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                return 0;
            }
            case 30: { /* CONV2D_FWD */
                uint64_t b=(uint64_t)ints[0], ci=(uint64_t)ints[1], hi=(uint64_t)ints[2], wi=(uint64_t)ints[3], co=(uint64_t)ints[4], kh=(uint64_t)ints[5], kw=(uint64_t)ints[6];
                int64_t sh=ints[7], sw=ints[8], ph=ints[9], pw=ints[10], dh=ints[11], dw=ints[12];
                uint64_t gr=(uint64_t)ints[13];
                uint64_t ho = (uint64_t)(((int64_t)hi + 2*ph - dh*((int64_t)kh-1) - 1)/sh + 1);
                uint64_t wo = (uint64_t)(((int64_t)wi + 2*pw - dw*((int64_t)kw-1) - 1)/sw + 1);
                MDevConvP p = { b, ci, hi, wi, co, ho, wo, kh, kw, gr, sh, sw, ph, pw, dh, dw, (int32_t)ints[14], 0, 0, 0, dtype_code };
                uint64_t k_dim = ci * kh * kw, hw = ho * wo;
                if (gr == 1u && (dtype_code == 0 || dtype_code == 1) && k_dim >= 16u && hw >= 16u) {
                    int32_t is_f16 = (dtype_code == 1) ? 1 : 0;
                    size_t esz = is_f16 ? 2u : 4u;
                    id<MTLBuffer> bx = mt_buf(ptrs[0]), bw = mt_buf(ptrs[1]), by = mt_buf(ptrs[3]);
                    id<MTLBuffer> sc_buf = mdev_scratch_ensure(k_dim * hw * esz + 1024u);
                    size_t o_col = mdev_scratch_alloc(k_dim * hw * esz);
                    size_t x_sb = (size_t)(ci * hi * wi) * esz;
                    size_t y_sb = (size_t)(co * hw) * esz;
                    for (uint64_t bi = 0; bi < b; ++bi) {
                        id<MTLComputeCommandEncoder> e = mt_enc();
                        [e setBuffer:bx offset:(NSUInteger)(bi * x_sb) atIndex:0];
                        [e setBuffer:sc_buf offset:o_col atIndex:1];
                        [e setBytes:&p length:sizeof(p) atIndex:2];
                        mt_disp_1d(e, g_mpso_im2col_2d, k_dim * hw);
                        mt_end_enc();
                        mdev_mps_gemm_offset(bw, 0, sc_buf, o_col, by, (NSUInteger)(bi * y_sb), 0, 0, co, hw, k_dim, 1.0f, 0.0f, is_f16);
                    }
                    if (ints[14] && ptrs[2]) {
                        id<MTLComputeCommandEncoder> eb = mt_enc();
                        [eb setBuffer:by offset:0 atIndex:0];
                        [eb setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:1];
                        [eb setBytes:&p length:sizeof(p) atIndex:2];
                        mt_disp_1d(eb, g_mpso_add_chan_bias_dt, b * co * hw);
                    }
                    return 0;
                }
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
                uint64_t k_dim = ci * kh * kw, hw = ho * wo;
                if (gr == 1u && (dtype_code == 0 || dtype_code == 1) && k_dim >= 16u && hw >= 16u) {
                    int32_t is_f16 = (dtype_code == 1) ? 1 : 0;
                    size_t esz = is_f16 ? 2u : 4u;
                    size_t col_b = (size_t)(k_dim * hw) * esz;
                    size_t need = (size_t)((xn + co) * 4u + 2048u) + 2u * ((col_b + 255u) & ~((size_t)255u));
                    id<MTLBuffer> sc_buf = mdev_scratch_ensure(need);
                    size_t odx = mdev_scratch_alloc(xn * 4u);
                    size_t odb = mdev_scratch_alloc(co * 4u);
                    size_t o_col = mdev_scratch_alloc(col_b);
                    size_t o_dcol = ints[14] ? mdev_scratch_alloc(col_b) : 0u;
                    MDevConvP p = { b, ci, hi, wi, co, ho, wo, kh, kw, gr, sh, sw, ph, pw, dh, dw, 0, (int32_t)ints[14], (int32_t)ints[15], (int32_t)ints[16], dtype_code };
                    id<MTLBuffer> bdy = mt_buf(ptrs[0]), bx = mt_buf(ptrs[1]), bw = mt_buf(ptrs[2]);
                    size_t x_sb = (size_t)(ci * hi * wi) * esz;
                    size_t y_sb = (size_t)(co * hw) * esz;
                    if (ints[14]) { id<MTLComputeCommandEncoder> ez = mt_enc(); mdev_zero_f32(ez, sc_buf, odx, xn); mt_end_enc(); }
                    for (uint64_t bi = 0; bi < b; ++bi) {
                        if (ints[15] && ptrs[4]) {
                            id<MTLComputeCommandEncoder> ei = mt_enc();
                            [ei setBuffer:bx offset:(NSUInteger)(bi * x_sb) atIndex:0];
                            [ei setBuffer:sc_buf offset:o_col atIndex:1];
                            [ei setBytes:&p length:sizeof(p) atIndex:2];
                            mt_disp_1d(ei, g_mpso_im2col_2d, k_dim * hw);
                            mt_end_enc();
                            mdev_mps_gemm_offset(bdy, (NSUInteger)(bi * y_sb), sc_buf, o_col, mt_buf(ptrs[4]), 0, 0, 1, co, k_dim, hw, 1.0f, bi == 0 ? 0.0f : 1.0f, is_f16);
                        }
                        if (ints[14] && ptrs[3]) {
                            mdev_mps_gemm_offset(bw, 0, bdy, (NSUInteger)(bi * y_sb), sc_buf, o_dcol, 1, 0, k_dim, hw, co, 1.0f, 0.0f, is_f16);
                            id<MTLComputeCommandEncoder> ec = mt_enc();
                            [ec setBuffer:sc_buf offset:o_dcol atIndex:0];
                            [ec setBuffer:sc_buf offset:odx + bi * (size_t)(ci * hi * wi) * 4u atIndex:1];
                            [ec setBytes:&p length:sizeof(p) atIndex:2];
                            mt_disp_1d(ec, g_mpso_col2im_2d, k_dim * hw);
                            mt_end_enc();
                        }
                    }
                    id<MTLComputeCommandEncoder> ef = mt_enc();
                    if (ints[14] && ptrs[3]) mdev_cast_buf(ef, sc_buf, odx, mt_buf(ptrs[3]), 0, xn, 0, dtype_code);
                    if (ints[16] && ptrs[5]) {
                        [ef setBuffer:bdy offset:0 atIndex:0];
                        [ef setBuffer:sc_buf offset:odb atIndex:1];
                        [ef setBytes:&p length:sizeof(p) atIndex:2];
                        mt_disp_1d(ef, g_mpso_sum_nhw, co);
                        mdev_cast_buf(ef, sc_buf, odb, mt_buf(ptrs[5]), 0, co, 0, dtype_code);
                    }
                    return 0;
                }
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
                MDevPoolP p = { (int32_t)ints[0], dtype_code, 0, ptrs[2] ? 1 : 0, (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], (uint64_t)ints[4], (uint64_t)ints[5], (uint64_t)ints[6], (uint64_t)ints[7], (uint64_t)ints[8], ints[9], ints[10], ints[11], ints[12] };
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
                MDevAxisP p = { (uint64_t)ints[1], (uint64_t)ints[2], (uint64_t)ints[3], ptrs[2] ? 1ul : 0ul, (int32_t)ints[0], dtype_code };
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
                int32_t has_master = (n_ptrs >= 5 && ptrs[4] != 0 && n_ints >= 3 && ints[2] != 0) ? 1 : 0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                MDevOptP op = { (uint64_t)ints[0], dtype_code, (int32_t)ints[1], has_master, floats[0], floats[1], floats[2], floats[3], floats[4], floats[5], floats[6] };
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mdev_buf_or_zero(has_master ? ptrs[4] : 0) offset:0 atIndex:4];
                [e setBytes:&op length:sizeof(op) atIndex:5];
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
            case 56: /* AFFINE_SCAN_FWD */
            case 57: { /* AFFINE_SCAN_BWD */
                if (dtype_code != 0 || n_ptrs != (op_id == 56 ? 3u : 5u) || n_ints != 4u) return -1;
                if (ints[0] <= 0 || ints[1] <= 0 || ints[2] <= 0 || (ints[3] != 1 && ints[3] != ints[2])) return -1;
                uint64_t n = (uint64_t)ints[0], time = (uint64_t)ints[1];
                uint64_t width = (uint64_t)ints[2], stride = (uint64_t)ints[3];
                uint64_t lanes = n * width, rows = n * time;
                struct { uint64_t lanes, rows, time, width, stride; } sp = { lanes, rows, time, width, stride };
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (op_id == 56) {
                    if (!g_mpso_affine_scan_fwd) return -11;
                    [e setComputePipelineState:g_mpso_affine_scan_fwd];
                    [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                    [e setBytes:&sp length:sizeof(sp) atIndex:3];
                    mt_disp_1d(e, g_mpso_affine_scan_fwd, lanes);
                    return 0;
                }
                if (!g_mpso_affine_scan_bwd || !g_mpso_affine_scan_reduce) return -11;
                [e setComputePipelineState:g_mpso_affine_scan_bwd];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBytes:&sp length:sizeof(sp) atIndex:5];
                mt_disp_1d(e, g_mpso_affine_scan_bwd, lanes);
                if (stride != width) {
                    [e setComputePipelineState:g_mpso_affine_scan_reduce];
                    [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:0];
                    [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:1];
                    [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:2];
                    [e setBytes:&sp length:sizeof(sp) atIndex:3];
                    mdev_disp_tg(e, g_mpso_affine_scan_reduce, rows);
                }
                return 0;
            }
            case 62: { /* CLASS_COUNT */
                if (!g_mpso_class_count || n_ptrs != 2u || n_ints != 4u || ints[0] < 0 || ints[1] < 0) return -1;
                int64_t count = ints[0], vocab = ints[1], skip = ints[2], enabled = ints[3];
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_class_count];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&count length:sizeof(count) atIndex:2];
                [e setBytes:&vocab length:sizeof(vocab) atIndex:3];
                [e setBytes:&skip length:sizeof(skip) atIndex:4];
                [e setBytes:&enabled length:sizeof(enabled) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return 0;
            }
            case 63: { /* FLAG_NONFINITE */
                if (!g_mpso_flag_nonfinite || n_ptrs != 2u || n_ints != 1u || ints[0] < 0 || dtype_code < 0 || dtype_code > 2) return -1;
                uint64_t n = (uint64_t)ints[0];
                if (n == 0u) return 0;
                struct { uint64_t n; int32_t dt, pad; } fp = { n, dtype_code, 0 };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_flag_nonfinite];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBytes:&fp length:sizeof(fp) atIndex:2];
                mt_disp_1d(e, g_mpso_flag_nonfinite, n);
                return 0;
            }
            case 64: { /* ADAMW8BIT_STEP */
                if (!g_mpso_adamw8bit || n_ptrs < 7 || n_ints < 2 || n_floats < 7) return -1;
                uint64_t n = (uint64_t)ints[0];
                uint64_t bs = (uint64_t)ints[1];
                if (bs == 0u || bs > 256u) bs = 256u;
                if (n == 0u) return 0;
                uint64_t nb = (n + bs - 1u) / bs;
                MDevOptP op = { n, dtype_code, (int32_t)bs, 0, floats[0], floats[1], floats[2], floats[3], floats[4], floats[5], floats[6] };
                id<MTLComputeCommandEncoder> e = mt_enc();
                [e setComputePipelineState:g_mpso_adamw8bit];
                [e setBuffer:mt_buf(ptrs[0]) offset:0 atIndex:0];
                [e setBuffer:mt_buf(ptrs[1]) offset:0 atIndex:1];
                [e setBuffer:mt_buf(ptrs[2]) offset:0 atIndex:2];
                [e setBuffer:mt_buf(ptrs[3]) offset:0 atIndex:3];
                [e setBuffer:mt_buf(ptrs[4]) offset:0 atIndex:4];
                [e setBuffer:mt_buf(ptrs[5]) offset:0 atIndex:5];
                [e setBuffer:mt_buf(ptrs[6]) offset:0 atIndex:6];
                [e setBytes:&op length:sizeof(op) atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return 0;
            }
            case 65: /* EMPTY_CACHE */
                marrow_metal_train_empty_cache();
                return 0;
            case 66: { /* CAUSAL_CONV1D_FWD */
                if (!g_mpso_cconv_fwd || n_ptrs < 4 || n_ints < 6) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], c = (uint64_t)ints[2], k = (uint64_t)ints[3];
                int32_t has_b = (int32_t)ints[4], use_silu = (int32_t)ints[5];
                uint64_t total = b * t * c; if (!total || !k || k > 8u) return total ? -1 : 0;
                struct { uint64_t b, t, c, k; int32_t has_b, use_silu, need_dw, need_db; } cp = { b, t, c, k, has_b, use_silu, 0, 0 };
                size_t need = (dtype_code != 0) ? (2u * ((total * 4u + 255u) & ~255u) + ((c * k * 4u + 255u) & ~255u) + (has_b ? ((c * 4u + 255u) & ~255u) : 0u)) : 0u;
                id<MTLBuffer> sc = need ? mdev_scratch_ensure(need + 256u) : mdev_buf_or_zero(0);
                id<MTLBuffer> bx = mt_buf(ptrs[0]); size_t ox = 0;
                id<MTLBuffer> bw = mt_buf(ptrs[1]); size_t ow = 0;
                id<MTLBuffer> bb = (has_b && ptrs[2]) ? mt_buf(ptrs[2]) : sc; size_t ob = 0;
                id<MTLBuffer> by = mt_buf(ptrs[3]); size_t oy = 0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    ox = mdev_scratch_alloc(total * 4u); mdev_cast_buf(e, mt_buf(ptrs[0]), 0, sc, ox, total, dtype_code, 0); bx = sc;
                    ow = mdev_scratch_alloc(c * k * 4u); mdev_cast_buf(e, mt_buf(ptrs[1]), 0, sc, ow, c * k, dtype_code, 0); bw = sc;
                    if (has_b && ptrs[2]) { ob = mdev_scratch_alloc(c * 4u); mdev_cast_buf(e, mt_buf(ptrs[2]), 0, sc, ob, c, dtype_code, 0); bb = sc; }
                    oy = mdev_scratch_alloc(total * 4u); by = sc;
                }
                [e setComputePipelineState:g_mpso_cconv_fwd];
                [e setBuffer:bx offset:ox atIndex:0];
                [e setBuffer:bw offset:ow atIndex:1];
                [e setBuffer:bb offset:ob atIndex:2];
                [e setBuffer:by offset:oy atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                mt_disp_1d(e, g_mpso_cconv_fwd, total);
                if (dtype_code != 0) mdev_cast_buf(e, sc, oy, mt_buf(ptrs[3]), 0, total, 0, dtype_code);
                return 0;
            }
            case 67: { /* CAUSAL_CONV1D_BWD */
                if (!g_mpso_cconv_bwd_dx || !g_mpso_cconv_bwd_dw || n_ptrs < 7 || n_ints < 9) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], c = (uint64_t)ints[2], k = (uint64_t)ints[3];
                int32_t has_b = (int32_t)ints[4], use_silu = (int32_t)ints[5];
                int32_t need_dx = (int32_t)ints[6], need_dw = (int32_t)ints[7], need_db = (int32_t)ints[8];
                uint64_t total = b * t * c; if (!total || !k || k > 8u) return total ? -1 : 0;
                struct { uint64_t b, t, c, k; int32_t has_b, use_silu, need_dw, need_db; } cp = { b, t, c, k, has_b, use_silu, need_dw, need_db };
                size_t need = (dtype_code != 0) ? (3u * ((total * 4u + 255u) & ~255u) + 2u * ((c * k * 4u + 255u) & ~255u) + (has_b ? 2u * ((c * 4u + 255u) & ~255u) : 0u)) : 0u;
                id<MTLBuffer> sc = need ? mdev_scratch_ensure(need + 256u) : mdev_buf_or_zero(0);
                id<MTLBuffer> bdy = mt_buf(ptrs[0]); size_t ody = 0;
                id<MTLBuffer> bx = mt_buf(ptrs[1]); size_t ox = 0;
                id<MTLBuffer> bw = mt_buf(ptrs[2]); size_t ow = 0;
                id<MTLBuffer> bb = (has_b && ptrs[3]) ? mt_buf(ptrs[3]) : sc; size_t ob = 0;
                id<MTLBuffer> bdx = (need_dx && ptrs[4]) ? mt_buf(ptrs[4]) : sc; size_t odx = 0;
                id<MTLBuffer> bdw = (need_dw && ptrs[5]) ? mt_buf(ptrs[5]) : sc; size_t odw = 0;
                id<MTLBuffer> bdb = (need_db && has_b && ptrs[6]) ? mt_buf(ptrs[6]) : sc; size_t odb = 0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    ody = mdev_scratch_alloc(total * 4u); mdev_cast_buf(e, mt_buf(ptrs[0]), 0, sc, ody, total, dtype_code, 0); bdy = sc;
                    ox = mdev_scratch_alloc(total * 4u); mdev_cast_buf(e, mt_buf(ptrs[1]), 0, sc, ox, total, dtype_code, 0); bx = sc;
                    ow = mdev_scratch_alloc(c * k * 4u); mdev_cast_buf(e, mt_buf(ptrs[2]), 0, sc, ow, c * k, dtype_code, 0); bw = sc;
                    if (has_b && ptrs[3]) { ob = mdev_scratch_alloc(c * 4u); mdev_cast_buf(e, mt_buf(ptrs[3]), 0, sc, ob, c, dtype_code, 0); bb = sc; }
                    if (need_dx && ptrs[4]) { odx = mdev_scratch_alloc(total * 4u); bdx = sc; }
                    if (need_dw && ptrs[5]) { odw = mdev_scratch_alloc(c * k * 4u); bdw = sc; }
                    if (need_db && has_b && ptrs[6]) { odb = mdev_scratch_alloc(c * 4u); bdb = sc; }
                }
                if (need_dx && ptrs[4]) {
                    [e setComputePipelineState:g_mpso_cconv_bwd_dx];
                    [e setBuffer:bdy offset:ody atIndex:0]; [e setBuffer:bx offset:ox atIndex:1];
                    [e setBuffer:bw offset:ow atIndex:2]; [e setBuffer:bb offset:ob atIndex:3];
                    [e setBuffer:bdx offset:odx atIndex:4]; [e setBytes:&cp length:sizeof(cp) atIndex:5];
                    mt_disp_1d(e, g_mpso_cconv_bwd_dx, total);
                    if (dtype_code != 0) mdev_cast_buf(e, sc, odx, mt_buf(ptrs[4]), 0, total, 0, dtype_code);
                }
                if ((need_dw && ptrs[5]) || (need_db && has_b && ptrs[6])) {
                    [e setComputePipelineState:g_mpso_cconv_bwd_dw];
                    [e setBuffer:bdy offset:ody atIndex:0]; [e setBuffer:bx offset:ox atIndex:1];
                    [e setBuffer:bw offset:ow atIndex:2]; [e setBuffer:bb offset:ob atIndex:3];
                    [e setBuffer:bdw offset:odw atIndex:4]; [e setBuffer:bdb offset:odb atIndex:5];
                    [e setBytes:&cp length:sizeof(cp) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)c, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (dtype_code != 0 && need_dw && ptrs[5]) mdev_cast_buf(e, sc, odw, mt_buf(ptrs[5]), 0, c * k, 0, dtype_code);
                    if (dtype_code != 0 && need_db && has_b && ptrs[6]) mdev_cast_buf(e, sc, odb, mt_buf(ptrs[6]), 0, c, 0, dtype_code);
                }
                return 0;
            }
            case 68: { /* GDN_CHUNK_FWD */
                if (n_ptrs < 9 || n_ints < 7) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], h = (uint64_t)ints[2], d = (uint64_t)ints[3];
                int32_t has_init = (int32_t)ints[4], shift_key = (int32_t)ints[5], save_ckpts = (int32_t)ints[6];
                uint64_t bh = b * h, qn = b * t * h * d, gbn = b * t * h, sn = bh * d * d;
                if (!bh || !d) return 0;
                id<MTLComputePipelineState> pso = (d <= 64u) ? g_mpso_gdn_fwd_d64 : g_mpso_gdn_fwd_gen;
                if (!pso) return -11;
                NSUInteger ntg = (d <= 32u) ? 32u : ((d <= 64u) ? 64u : 128u);
                struct { uint64_t b, t, h, d; int32_t has_init, shift_key, save_ckpts, has_dout, has_dfinal, has_dinit, pad0, pad1; } gp = { b, t, h, d, has_init, shift_key, save_ckpts, 0, 0, 0, 0, 0 };
                size_t need = (dtype_code != 0) ? (4u * ((qn * 4u + 255u) & ~255u) + 2u * ((gbn * 4u + 255u) & ~255u) + (has_init ? ((sn * 4u + 255u) & ~255u) : 0u) + ((sn * 4u + 255u) & ~255u)) : 0u;
                id<MTLBuffer> sc = need ? mdev_scratch_ensure(need + 256u) : mdev_buf_or_zero(0);
                id<MTLBuffer> bq = mt_buf(ptrs[0]), bk = mt_buf(ptrs[1]), bv = mt_buf(ptrs[2]);
                id<MTLBuffer> blg = mt_buf(ptrs[3]), bbt = mt_buf(ptrs[4]);
                id<MTLBuffer> bi = (has_init && ptrs[5]) ? mt_buf(ptrs[5]) : sc;
                id<MTLBuffer> bo = mt_buf(ptrs[6]), bfs = mt_buf(ptrs[7]);
                id<MTLBuffer> bck = (save_ckpts && ptrs[8]) ? mt_buf(ptrs[8]) : sc;
                size_t oq=0, ok=0, ov=0, olg=0, obt=0, oi=0, oo=0, ofs=0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    oq=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bq,0,sc,oq,qn,dtype_code,0); bq=sc;
                    ok=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bk,0,sc,ok,qn,dtype_code,0); bk=sc;
                    ov=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bv,0,sc,ov,qn,dtype_code,0); bv=sc;
                    olg=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,blg,0,sc,olg,gbn,dtype_code,0); blg=sc;
                    obt=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bbt,0,sc,obt,gbn,dtype_code,0); bbt=sc;
                    if (has_init && ptrs[5]) { oi=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bi,0,sc,oi,sn,dtype_code,0); bi=sc; }
                    oo=mdev_scratch_alloc(qn*4u); bo=sc; ofs=mdev_scratch_alloc(sn*4u); bfs=sc;
                }
                [e setComputePipelineState:pso];
                [e setBuffer:bq offset:oq atIndex:0]; [e setBuffer:bk offset:ok atIndex:1];
                [e setBuffer:bv offset:ov atIndex:2]; [e setBuffer:blg offset:olg atIndex:3];
                [e setBuffer:bbt offset:obt atIndex:4]; [e setBuffer:bi offset:oi atIndex:5];
                [e setBuffer:bo offset:oo atIndex:6]; [e setBuffer:bfs offset:ofs atIndex:7];
                [e setBuffer:bck offset:0 atIndex:8]; [e setBytes:&gp length:sizeof(gp) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)bh, 1, 1) threadsPerThreadgroup:MTLSizeMake(ntg, 1, 1)];
                if (dtype_code != 0) {
                    mdev_cast_buf(e, sc, oo, mt_buf(ptrs[6]), 0, qn, 0, dtype_code);
                    mdev_cast_buf(e, sc, ofs, mt_buf(ptrs[7]), 0, sn, 0, dtype_code);
                }
                return 0;
            }
            case 69: { /* GDN_CHUNK_BWD */
                if (n_ptrs < 14 || n_ints < 8) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], h = (uint64_t)ints[2], d = (uint64_t)ints[3];
                int32_t has_dout = (int32_t)ints[4], has_dfinal = (int32_t)ints[5], has_dinit = (int32_t)ints[6], shift_key = (int32_t)ints[7];
                uint64_t bh = b * h, qn = b * t * h * d, gbn = b * t * h, sn = bh * d * d;
                if (!bh || !d || !t) return 0;
                id<MTLComputePipelineState> pso = (d <= 64u) ? g_mpso_gdn_bwd_d64 : g_mpso_gdn_bwd_gen;
                if (!pso) return -11;
                NSUInteger ntg = (d <= 32u) ? 32u : ((d <= 64u) ? 64u : 128u);
                uint64_t slots = (d <= 64u) ? 17u : 18u;
                size_t chunk_b = ((size_t)(bh * slots * d * d) * 4u + 255u) & ~255u;
                size_t need = chunk_b + ((dtype_code != 0) ? (7u * ((qn * 4u + 255u) & ~255u) + 4u * ((gbn * 4u + 255u) & ~255u) + (has_dfinal ? ((sn * 4u + 255u) & ~255u) : 0u) + (has_dinit ? ((sn * 4u + 255u) & ~255u) : 0u)) : 0u);
                id<MTLBuffer> sc = mdev_scratch_ensure(need + 256u);
                struct { uint64_t b, t, h, d; int32_t has_init, shift_key, save_ckpts, has_dout, has_dfinal, has_dinit, pad0, pad1; } gp = { b, t, h, d, 0, shift_key, 0, has_dout, has_dfinal, has_dinit, 0, 0 };
                id<MTLBuffer> bq=mt_buf(ptrs[0]), bk=mt_buf(ptrs[1]), bv=mt_buf(ptrs[2]), blg=mt_buf(ptrs[3]), bbt=mt_buf(ptrs[4]), bck=mt_buf(ptrs[5]);
                id<MTLBuffer> bdo=(has_dout && ptrs[6])?mt_buf(ptrs[6]):sc, bdf=(has_dfinal && ptrs[7])?mt_buf(ptrs[7]):sc;
                id<MTLBuffer> bdq=mt_buf(ptrs[8]), bdk=mt_buf(ptrs[9]), bdv=mt_buf(ptrs[10]), bdlg=mt_buf(ptrs[11]), bdbt=mt_buf(ptrs[12]);
                id<MTLBuffer> bdi=(has_dinit && ptrs[13])?mt_buf(ptrs[13]):sc;
                size_t oq=0,ok=0,ov=0,olg=0,obt=0,odo=0,odf=0,odq=0,odk=0,odv=0,odlg=0,odbt=0,odi=0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    oq=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bq,0,sc,oq,qn,dtype_code,0); bq=sc;
                    ok=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bk,0,sc,ok,qn,dtype_code,0); bk=sc;
                    ov=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bv,0,sc,ov,qn,dtype_code,0); bv=sc;
                    olg=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,blg,0,sc,olg,gbn,dtype_code,0); blg=sc;
                    obt=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bbt,0,sc,obt,gbn,dtype_code,0); bbt=sc;
                    if (has_dout && ptrs[6]) { odo=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bdo,0,sc,odo,qn,dtype_code,0); bdo=sc; }
                    if (has_dfinal && ptrs[7]) { odf=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bdf,0,sc,odf,sn,dtype_code,0); bdf=sc; }
                    odq=mdev_scratch_alloc(qn*4u); bdq=sc; odk=mdev_scratch_alloc(qn*4u); bdk=sc; odv=mdev_scratch_alloc(qn*4u); bdv=sc;
                    odlg=mdev_scratch_alloc(gbn*4u); bdlg=sc; odbt=mdev_scratch_alloc(gbn*4u); bdbt=sc;
                    if (has_dinit && ptrs[13]) { odi=mdev_scratch_alloc(sn*4u); bdi=sc; }
                }
                size_t och = mdev_scratch_alloc(chunk_b);
                [e setComputePipelineState:pso];
                [e setBuffer:bq offset:oq atIndex:0]; [e setBuffer:bk offset:ok atIndex:1];
                [e setBuffer:bv offset:ov atIndex:2]; [e setBuffer:blg offset:olg atIndex:3];
                [e setBuffer:bbt offset:obt atIndex:4]; [e setBuffer:bck offset:0 atIndex:5];
                [e setBuffer:bdo offset:odo atIndex:6]; [e setBuffer:bdf offset:odf atIndex:7];
                [e setBuffer:bdq offset:odq atIndex:8]; [e setBuffer:bdk offset:odk atIndex:9];
                [e setBuffer:bdv offset:odv atIndex:10]; [e setBuffer:bdlg offset:odlg atIndex:11];
                [e setBuffer:bdbt offset:odbt atIndex:12]; [e setBuffer:bdi offset:odi atIndex:13];
                [e setBuffer:sc offset:och atIndex:14]; [e setBytes:&gp length:sizeof(gp) atIndex:15];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)bh, 1, 1) threadsPerThreadgroup:MTLSizeMake(ntg, 1, 1)];
                if (dtype_code != 0) {
                    mdev_cast_buf(e,sc,odq,mt_buf(ptrs[8]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odk,mt_buf(ptrs[9]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odv,mt_buf(ptrs[10]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odlg,mt_buf(ptrs[11]),0,gbn,0,dtype_code);
                    mdev_cast_buf(e,sc,odbt,mt_buf(ptrs[12]),0,gbn,0,dtype_code);
                    if (has_dinit && ptrs[13]) mdev_cast_buf(e,sc,odi,mt_buf(ptrs[13]),0,sn,0,dtype_code);
                }
                return 0;
            }
            case 70: { /* MOM_GDN_CHUNK_FWD */
                if (n_ptrs < 14 || n_ints < 9) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], h = (uint64_t)ints[2], d = (uint64_t)ints[3];
                int32_t has_is = (int32_t)ints[4], has_im = (int32_t)ints[5], shift_key = (int32_t)ints[6];
                int32_t save_ck = (int32_t)ints[7], save_rn = (int32_t)ints[8];
                uint64_t bh = b * h, qn = b * t * h * d, gbn = b * t * h, sn = bh * d * d;
                if (!bh || !d) return 0;
                id<MTLComputePipelineState> pso = (d <= 32u) ? g_mpso_mom_gdn_fwd_d32 : g_mpso_mom_gdn_fwd_gen;
                if (!pso) return -11;
                NSUInteger ntg = (d <= 32u) ? 32u : 128u;
                struct { uint64_t b, t, h, d; int32_t has_is, has_im, shift_key, save_ck, save_rn, has_dout, has_dfs, has_dfm, has_dis, has_dim, pad0, pad1; } mp = { b, t, h, d, has_is, has_im, shift_key, save_ck, save_rn, 0, 0, 0, 0, 0, 0, 0 };
                size_t need = (dtype_code != 0) ? (4u * ((qn * 4u + 255u) & ~255u) + 4u * ((gbn * 4u + 255u) & ~255u) + (has_is ? ((sn * 4u + 255u) & ~255u) : 0u) + (has_im ? ((sn * 4u + 255u) & ~255u) : 0u) + 2u * ((sn * 4u + 255u) & ~255u)) : 0u;
                id<MTLBuffer> sc = need ? mdev_scratch_ensure(need + 256u) : mdev_buf_or_zero(0);
                id<MTLBuffer> bq=mt_buf(ptrs[0]), bk=mt_buf(ptrs[1]), bv=mt_buf(ptrs[2]), blg=mt_buf(ptrs[3]), bbt=mt_buf(ptrs[4]), bth=mt_buf(ptrs[5]);
                id<MTLBuffer> bis=(has_is && ptrs[6])?mt_buf(ptrs[6]):sc, bim=(has_im && ptrs[7])?mt_buf(ptrs[7]):sc;
                id<MTLBuffer> bo=mt_buf(ptrs[8]), bfs=mt_buf(ptrs[9]), bfm=mt_buf(ptrs[10]);
                id<MTLBuffer> bsck=(save_ck && ptrs[11])?mt_buf(ptrs[11]):sc, bmck=(save_ck && ptrs[12])?mt_buf(ptrs[12]):sc;
                id<MTLBuffer> brn=(save_rn && ptrs[13])?mt_buf(ptrs[13]):sc;
                size_t oq=0,ok=0,ov=0,olg=0,obt=0,oth=0,ois=0,oim=0,oo=0,ofs=0,ofm=0,orn=0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    oq=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bq,0,sc,oq,qn,dtype_code,0); bq=sc;
                    ok=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bk,0,sc,ok,qn,dtype_code,0); bk=sc;
                    ov=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bv,0,sc,ov,qn,dtype_code,0); bv=sc;
                    olg=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,blg,0,sc,olg,gbn,dtype_code,0); blg=sc;
                    obt=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bbt,0,sc,obt,gbn,dtype_code,0); bbt=sc;
                    oth=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bth,0,sc,oth,gbn,dtype_code,0); bth=sc;
                    if (has_is && ptrs[6]) { ois=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bis,0,sc,ois,sn,dtype_code,0); bis=sc; }
                    if (has_im && ptrs[7]) { oim=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bim,0,sc,oim,sn,dtype_code,0); bim=sc; }
                    oo=mdev_scratch_alloc(qn*4u); bo=sc; ofs=mdev_scratch_alloc(sn*4u); bfs=sc; ofm=mdev_scratch_alloc(sn*4u); bfm=sc;
                    if (save_rn && ptrs[13]) { orn=mdev_scratch_alloc(gbn*4u); brn=sc; }
                }
                [e setComputePipelineState:pso];
                [e setBuffer:bq offset:oq atIndex:0]; [e setBuffer:bk offset:ok atIndex:1]; [e setBuffer:bv offset:ov atIndex:2];
                [e setBuffer:blg offset:olg atIndex:3]; [e setBuffer:bbt offset:obt atIndex:4]; [e setBuffer:bth offset:oth atIndex:5];
                [e setBuffer:bis offset:ois atIndex:6]; [e setBuffer:bim offset:oim atIndex:7];
                [e setBuffer:bo offset:oo atIndex:8]; [e setBuffer:bfs offset:ofs atIndex:9]; [e setBuffer:bfm offset:ofm atIndex:10];
                [e setBuffer:bsck offset:0 atIndex:11]; [e setBuffer:bmck offset:0 atIndex:12]; [e setBuffer:brn offset:orn atIndex:13];
                [e setBytes:&mp length:sizeof(mp) atIndex:14];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)bh, 1, 1) threadsPerThreadgroup:MTLSizeMake(ntg, 1, 1)];
                if (dtype_code != 0) {
                    mdev_cast_buf(e,sc,oo,mt_buf(ptrs[8]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,ofs,mt_buf(ptrs[9]),0,sn,0,dtype_code);
                    mdev_cast_buf(e,sc,ofm,mt_buf(ptrs[10]),0,sn,0,dtype_code);
                    if (save_rn && ptrs[13]) mdev_cast_buf(e,sc,orn,mt_buf(ptrs[13]),0,gbn,0,dtype_code);
                }
                return 0;
            }
            case 71: { /* MOM_GDN_CHUNK_BWD */
                if (n_ptrs < 19 || n_ints < 10) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], h = (uint64_t)ints[2], d = (uint64_t)ints[3];
                int32_t has_dout = (int32_t)ints[4], has_dfs = (int32_t)ints[5], has_dfm = (int32_t)ints[6];
                int32_t has_dis = (int32_t)ints[7], has_dim = (int32_t)ints[8], shift_key = (int32_t)ints[9];
                uint64_t bh = b * h, qn = b * t * h * d, gbn = b * t * h, sn = bh * d * d;
                if (!bh || !d || !t) return 0;
                id<MTLComputePipelineState> pso = (d <= 32u) ? g_mpso_mom_gdn_bwd_d32 : g_mpso_mom_gdn_bwd_gen;
                if (!pso) return -11;
                NSUInteger ntg = (d <= 32u) ? 32u : 128u;
                uint64_t slots = (d <= 32u) ? 32u : 36u;
                size_t chunk_b = ((size_t)(bh * slots * d * d) * 4u + 255u) & ~255u;
                size_t need = chunk_b + ((dtype_code != 0) ? (7u * ((qn * 4u + 255u) & ~255u) + 6u * ((gbn * 4u + 255u) & ~255u) + (has_dfs ? ((sn * 4u + 255u) & ~255u) : 0u) + (has_dfm ? ((sn * 4u + 255u) & ~255u) : 0u) + (has_dis ? ((sn * 4u + 255u) & ~255u) : 0u) + (has_dim ? ((sn * 4u + 255u) & ~255u) : 0u)) : 0u);
                id<MTLBuffer> sc = mdev_scratch_ensure(need + 256u);
                struct { uint64_t b, t, h, d; int32_t has_is, has_im, shift_key, save_ck, save_rn, has_dout, has_dfs, has_dfm, has_dis, has_dim, pad0, pad1; } mp = { b, t, h, d, 0, 0, shift_key, 0, 0, has_dout, has_dfs, has_dfm, has_dis, has_dim, 0, 0 };
                id<MTLBuffer> bq=mt_buf(ptrs[0]), bk=mt_buf(ptrs[1]), bv=mt_buf(ptrs[2]), blg=mt_buf(ptrs[3]), bbt=mt_buf(ptrs[4]), bth=mt_buf(ptrs[5]);
                id<MTLBuffer> bsck=mt_buf(ptrs[6]), bmck=mt_buf(ptrs[7]);
                id<MTLBuffer> bdo=(has_dout && ptrs[8])?mt_buf(ptrs[8]):sc, bdfs=(has_dfs && ptrs[9])?mt_buf(ptrs[9]):sc, bdfm=(has_dfm && ptrs[10])?mt_buf(ptrs[10]):sc;
                id<MTLBuffer> bdq=mt_buf(ptrs[11]), bdk=mt_buf(ptrs[12]), bdv=mt_buf(ptrs[13]), bdlg=mt_buf(ptrs[14]), bdbt=mt_buf(ptrs[15]), bdth=mt_buf(ptrs[16]);
                id<MTLBuffer> bdis=(has_dis && ptrs[17])?mt_buf(ptrs[17]):sc, bdim=(has_dim && ptrs[18])?mt_buf(ptrs[18]):sc;
                size_t oq=0,ok=0,ov=0,olg=0,obt=0,oth=0,odo=0,odfs=0,odfm=0,odq=0,odk=0,odv=0,odlg=0,odbt=0,odth=0,odis=0,odim=0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    oq=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bq,0,sc,oq,qn,dtype_code,0); bq=sc;
                    ok=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bk,0,sc,ok,qn,dtype_code,0); bk=sc;
                    ov=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bv,0,sc,ov,qn,dtype_code,0); bv=sc;
                    olg=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,blg,0,sc,olg,gbn,dtype_code,0); blg=sc;
                    obt=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bbt,0,sc,obt,gbn,dtype_code,0); bbt=sc;
                    oth=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bth,0,sc,oth,gbn,dtype_code,0); bth=sc;
                    if (has_dout && ptrs[8]) { odo=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bdo,0,sc,odo,qn,dtype_code,0); bdo=sc; }
                    if (has_dfs && ptrs[9]) { odfs=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bdfs,0,sc,odfs,sn,dtype_code,0); bdfs=sc; }
                    if (has_dfm && ptrs[10]) { odfm=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bdfm,0,sc,odfm,sn,dtype_code,0); bdfm=sc; }
                    odq=mdev_scratch_alloc(qn*4u); bdq=sc; odk=mdev_scratch_alloc(qn*4u); bdk=sc; odv=mdev_scratch_alloc(qn*4u); bdv=sc;
                    odlg=mdev_scratch_alloc(gbn*4u); bdlg=sc; odbt=mdev_scratch_alloc(gbn*4u); bdbt=sc; odth=mdev_scratch_alloc(gbn*4u); bdth=sc;
                    if (has_dis && ptrs[17]) { odis=mdev_scratch_alloc(sn*4u); bdis=sc; }
                    if (has_dim && ptrs[18]) { odim=mdev_scratch_alloc(sn*4u); bdim=sc; }
                }
                size_t och = mdev_scratch_alloc(chunk_b);
                [e setComputePipelineState:pso];
                [e setBuffer:bq offset:oq atIndex:0]; [e setBuffer:bk offset:ok atIndex:1]; [e setBuffer:bv offset:ov atIndex:2];
                [e setBuffer:blg offset:olg atIndex:3]; [e setBuffer:bbt offset:obt atIndex:4]; [e setBuffer:bth offset:oth atIndex:5];
                [e setBuffer:bsck offset:0 atIndex:6]; [e setBuffer:bmck offset:0 atIndex:7];
                [e setBuffer:bdo offset:odo atIndex:8]; [e setBuffer:bdfs offset:odfs atIndex:9]; [e setBuffer:bdfm offset:odfm atIndex:10];
                [e setBuffer:bdq offset:odq atIndex:11]; [e setBuffer:bdk offset:odk atIndex:12]; [e setBuffer:bdv offset:odv atIndex:13];
                [e setBuffer:bdlg offset:odlg atIndex:14]; [e setBuffer:bdbt offset:odbt atIndex:15]; [e setBuffer:bdth offset:odth atIndex:16];
                [e setBuffer:bdis offset:odis atIndex:17]; [e setBuffer:bdim offset:odim atIndex:18];
                [e setBuffer:sc offset:och atIndex:19]; [e setBytes:&mp length:sizeof(mp) atIndex:20];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)bh, 1, 1) threadsPerThreadgroup:MTLSizeMake(ntg, 1, 1)];
                if (dtype_code != 0) {
                    mdev_cast_buf(e,sc,odq,mt_buf(ptrs[11]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odk,mt_buf(ptrs[12]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odv,mt_buf(ptrs[13]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odlg,mt_buf(ptrs[14]),0,gbn,0,dtype_code);
                    mdev_cast_buf(e,sc,odbt,mt_buf(ptrs[15]),0,gbn,0,dtype_code);
                    mdev_cast_buf(e,sc,odth,mt_buf(ptrs[16]),0,gbn,0,dtype_code);
                    if (has_dis && ptrs[17]) mdev_cast_buf(e,sc,odis,mt_buf(ptrs[17]),0,sn,0,dtype_code);
                    if (has_dim && ptrs[18]) mdev_cast_buf(e,sc,odim,mt_buf(ptrs[18]),0,sn,0,dtype_code);
                }
                return 0;
            }
            case 72: { /* SPARSE_GDN_FWD */
                if (n_ptrs < 10 || n_ints < 8) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], h = (uint64_t)ints[2], eb = (uint64_t)ints[3], d = (uint64_t)ints[4];
                int32_t has_init = (int32_t)ints[5], shift_key = (int32_t)ints[6], save_ck = (int32_t)ints[7];
                uint64_t bhe = b * h * eb, qn = b * t * h * d, gbn = b * t * h * eb, sn = bhe * d * d;
                if (!bhe || !d) return 0;
                id<MTLComputePipelineState> pso = g_mpso_sp_gdn_fwd_gen;
                if (!pso) return -11;
                struct { uint64_t b, t, h, eb, d; int32_t has_init, shift_key, save_ck, has_dout, has_dfinal, has_dinit, pad0; } sp = { b, t, h, eb, d, has_init, shift_key, save_ck, 0, 0, 0, 0 };
                size_t need = (dtype_code != 0) ? (4u * ((qn * 4u + 255u) & ~255u) + 3u * ((gbn * 4u + 255u) & ~255u) + (has_init ? ((sn * 4u + 255u) & ~255u) : 0u) + ((sn * 4u + 255u) & ~255u)) : 0u;
                id<MTLBuffer> sc = need ? mdev_scratch_ensure(need + 256u) : mdev_buf_or_zero(0);
                id<MTLBuffer> bq=mt_buf(ptrs[0]), bk=mt_buf(ptrs[1]), bv=mt_buf(ptrs[2]), blg=mt_buf(ptrs[3]), bbt=mt_buf(ptrs[4]), brw=mt_buf(ptrs[5]);
                id<MTLBuffer> bi=(has_init && ptrs[6])?mt_buf(ptrs[6]):sc, bo=mt_buf(ptrs[7]), bfs=mt_buf(ptrs[8]), bck=(save_ck && ptrs[9])?mt_buf(ptrs[9]):sc;
                size_t oq=0,ok=0,ov=0,olg=0,obt=0,orw=0,oi=0,oo=0,ofs=0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    oq=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bq,0,sc,oq,qn,dtype_code,0); bq=sc;
                    ok=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bk,0,sc,ok,qn,dtype_code,0); bk=sc;
                    ov=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bv,0,sc,ov,qn,dtype_code,0); bv=sc;
                    olg=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,blg,0,sc,olg,gbn,dtype_code,0); blg=sc;
                    obt=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bbt,0,sc,obt,gbn,dtype_code,0); bbt=sc;
                    orw=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,brw,0,sc,orw,gbn,dtype_code,0); brw=sc;
                    if (has_init && ptrs[6]) { oi=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bi,0,sc,oi,sn,dtype_code,0); bi=sc; }
                    oo=mdev_scratch_alloc(qn*4u); bo=sc; ofs=mdev_scratch_alloc(sn*4u); bfs=sc;
                }
                mdev_zero_f32(e, bo, oo, qn);
                [e setComputePipelineState:pso];
                [e setBuffer:bq offset:oq atIndex:0]; [e setBuffer:bk offset:ok atIndex:1]; [e setBuffer:bv offset:ov atIndex:2];
                [e setBuffer:blg offset:olg atIndex:3]; [e setBuffer:bbt offset:obt atIndex:4]; [e setBuffer:brw offset:orw atIndex:5];
                [e setBuffer:bi offset:oi atIndex:6]; [e setBuffer:bo offset:oo atIndex:7]; [e setBuffer:bfs offset:ofs atIndex:8];
                [e setBuffer:bck offset:0 atIndex:9]; [e setBytes:&sp length:sizeof(sp) atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)bhe, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (dtype_code != 0) {
                    mdev_cast_buf(e,sc,oo,mt_buf(ptrs[7]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,ofs,mt_buf(ptrs[8]),0,sn,0,dtype_code);
                }
                return 0;
            }
            case 73: { /* SPARSE_GDN_BWD */
                if (n_ptrs < 16 || n_ints < 9) return -1;
                uint64_t b = (uint64_t)ints[0], t = (uint64_t)ints[1], h = (uint64_t)ints[2], eb = (uint64_t)ints[3], d = (uint64_t)ints[4];
                int32_t has_dout = (int32_t)ints[5], has_dfinal = (int32_t)ints[6], has_dinit = (int32_t)ints[7], shift_key = (int32_t)ints[8];
                uint64_t bhe = b * h * eb, qn = b * t * h * d, gbn = b * t * h * eb, sn = bhe * d * d;
                if (!bhe || !d || !t) return 0;
                id<MTLComputePipelineState> pso = g_mpso_sp_gdn_bwd_gen;
                if (!pso) return -11;
                size_t chunk_b = ((size_t)(bhe * 18u * d * d) * 4u + 255u) & ~255u;
                size_t need = chunk_b + ((dtype_code != 0) ? (7u * ((qn * 4u + 255u) & ~255u) + 6u * ((gbn * 4u + 255u) & ~255u) + (has_dfinal ? ((sn * 4u + 255u) & ~255u) : 0u) + (has_dinit ? ((sn * 4u + 255u) & ~255u) : 0u)) : 0u);
                id<MTLBuffer> sc = mdev_scratch_ensure(need + 256u);
                struct { uint64_t b, t, h, eb, d; int32_t has_init, shift_key, save_ck, has_dout, has_dfinal, has_dinit, pad0; } sp = { b, t, h, eb, d, 0, shift_key, 0, has_dout, has_dfinal, has_dinit, 0 };
                id<MTLBuffer> bq=mt_buf(ptrs[0]), bk=mt_buf(ptrs[1]), bv=mt_buf(ptrs[2]), blg=mt_buf(ptrs[3]), bbt=mt_buf(ptrs[4]), brw=mt_buf(ptrs[5]), bck=mt_buf(ptrs[6]);
                id<MTLBuffer> bdo=(has_dout && ptrs[7])?mt_buf(ptrs[7]):sc, bdf=(has_dfinal && ptrs[8])?mt_buf(ptrs[8]):sc;
                id<MTLBuffer> bdq=mt_buf(ptrs[9]), bdk=mt_buf(ptrs[10]), bdv=mt_buf(ptrs[11]), bdlg=mt_buf(ptrs[12]), bdbt=mt_buf(ptrs[13]), bdrw=mt_buf(ptrs[14]);
                id<MTLBuffer> bdi=(has_dinit && ptrs[15])?mt_buf(ptrs[15]):sc;
                size_t oq=0,ok=0,ov=0,olg=0,obt=0,orw=0,odo=0,odf=0,odq=0,odk=0,odv=0,odlg=0,odbt=0,odrw=0,odi=0;
                id<MTLComputeCommandEncoder> e = mt_enc();
                if (dtype_code != 0) {
                    oq=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bq,0,sc,oq,qn,dtype_code,0); bq=sc;
                    ok=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bk,0,sc,ok,qn,dtype_code,0); bk=sc;
                    ov=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bv,0,sc,ov,qn,dtype_code,0); bv=sc;
                    olg=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,blg,0,sc,olg,gbn,dtype_code,0); blg=sc;
                    obt=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,bbt,0,sc,obt,gbn,dtype_code,0); bbt=sc;
                    orw=mdev_scratch_alloc(gbn*4u); mdev_cast_buf(e,brw,0,sc,orw,gbn,dtype_code,0); brw=sc;
                    if (has_dout && ptrs[7]) { odo=mdev_scratch_alloc(qn*4u); mdev_cast_buf(e,bdo,0,sc,odo,qn,dtype_code,0); bdo=sc; }
                    if (has_dfinal && ptrs[8]) { odf=mdev_scratch_alloc(sn*4u); mdev_cast_buf(e,bdf,0,sc,odf,sn,dtype_code,0); bdf=sc; }
                    odq=mdev_scratch_alloc(qn*4u); bdq=sc; odk=mdev_scratch_alloc(qn*4u); bdk=sc; odv=mdev_scratch_alloc(qn*4u); bdv=sc;
                    odlg=mdev_scratch_alloc(gbn*4u); bdlg=sc; odbt=mdev_scratch_alloc(gbn*4u); bdbt=sc; odrw=mdev_scratch_alloc(gbn*4u); bdrw=sc;
                    if (has_dinit && ptrs[15]) { odi=mdev_scratch_alloc(sn*4u); bdi=sc; }
                }
                mdev_zero_f32(e, bdq, odq, qn);
                mdev_zero_f32(e, bdk, odk, qn);
                mdev_zero_f32(e, bdv, odv, qn);
                size_t och = mdev_scratch_alloc(chunk_b);
                [e setComputePipelineState:pso];
                [e setBuffer:bq offset:oq atIndex:0]; [e setBuffer:bk offset:ok atIndex:1]; [e setBuffer:bv offset:ov atIndex:2];
                [e setBuffer:blg offset:olg atIndex:3]; [e setBuffer:bbt offset:obt atIndex:4]; [e setBuffer:brw offset:orw atIndex:5];
                [e setBuffer:bck offset:0 atIndex:6]; [e setBuffer:bdo offset:odo atIndex:7]; [e setBuffer:bdf offset:odf atIndex:8];
                [e setBuffer:bdq offset:odq atIndex:9]; [e setBuffer:bdk offset:odk atIndex:10]; [e setBuffer:bdv offset:odv atIndex:11];
                [e setBuffer:bdlg offset:odlg atIndex:12]; [e setBuffer:bdbt offset:odbt atIndex:13]; [e setBuffer:bdrw offset:odrw atIndex:14];
                [e setBuffer:bdi offset:odi atIndex:15]; [e setBuffer:sc offset:och atIndex:16]; [e setBytes:&sp length:sizeof(sp) atIndex:17];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)bhe, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (dtype_code != 0) {
                    mdev_cast_buf(e,sc,odq,mt_buf(ptrs[9]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odk,mt_buf(ptrs[10]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odv,mt_buf(ptrs[11]),0,qn,0,dtype_code);
                    mdev_cast_buf(e,sc,odlg,mt_buf(ptrs[12]),0,gbn,0,dtype_code);
                    mdev_cast_buf(e,sc,odbt,mt_buf(ptrs[13]),0,gbn,0,dtype_code);
                    mdev_cast_buf(e,sc,odrw,mt_buf(ptrs[14]),0,gbn,0,dtype_code);
                    if (has_dinit && ptrs[15]) mdev_cast_buf(e,sc,odi,mt_buf(ptrs[15]),0,sn,0,dtype_code);
                }
                return 0;
            }
            default:
                return -1;
        }
    }
}
