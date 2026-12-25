// Objective-C ARC shim for Apple Silicon Metal + MPSMatrixMultiplication + MSL compute kernels.
// Concurrency / device contract: global runtime state (`g_device`, `g_queue`, `g_mt_cb`,
// `g_mt_enc`, `g_mt_slots`, `g_mt_gemm_cache`, `g_mt_mat_cache`) targets single-process,
// single-thread, single-GPU execution on the default Metal device. Callers sharing across
// host threads must serialize externally.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_library = nil;
static id<MTLComputePipelineState> g_pso_add = nil;
static id<MTLComputePipelineState> g_pso_rmsnorm = nil;
static id<MTLComputePipelineState> g_pso_softmax = nil;
static id<MTLComputePipelineState> g_pso_rope = nil;
static id<MTLComputePipelineState> g_pso_flash_attn = nil;

static NSString *const kMarrowMslSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"kernel void k_vec_add_f32(\n"
"    device const float* a [[buffer(0)]],\n"
"    device const float* b [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant uint& n [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < n) {\n"
"        out[gid] = a[gid] + b[gid];\n"
"    }\n"
"}\n"
"\n"
"kernel void k_rmsnorm_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device const float* w [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant uint& rows [[buffer(3)]],\n"
"    constant uint& cols [[buffer(4)]],\n"
"    constant float& eps [[buffer(5)]],\n"
"    uint row [[thread_position_in_grid]]) {\n"
"    if (row >= rows || cols == 0) return;\n"
"    uint base = row * cols;\n"
"    float sum_sq = 0.0f;\n"
"    for (uint c = 0; c < cols; ++c) {\n"
"        float v = inp[base + c];\n"
"        sum_sq += v * v;\n"
"    }\n"
"    float inv = rsqrt(sum_sq / float(cols) + eps);\n"
"    for (uint c = 0; c < cols; ++c) {\n"
"        out[base + c] = inp[base + c] * inv * w[c];\n"
"    }\n"
"}\n"
"\n"
"kernel void k_softmax_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant uint& rows [[buffer(2)]],\n"
"    constant uint& cols [[buffer(3)]],\n"
"    uint row [[thread_position_in_grid]]) {\n"
"    if (row >= rows || cols == 0) return;\n"
"    uint base = row * cols;\n"
"    float row_max = inp[base];\n"
"    for (uint c = 1; c < cols; ++c) {\n"
"        float v = inp[base + c];\n"
"        if (v > row_max) row_max = v;\n"
"    }\n"
"    float denom = 0.0f;\n"
"    for (uint c = 0; c < cols; ++c) {\n"
"        float e = exp(inp[base + c] - row_max);\n"
"        out[base + c] = e;\n"
"        denom += e;\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    for (uint c = 0; c < cols; ++c) {\n"
"        out[base + c] *= inv;\n"
"    }\n"
"}\n"
"\n"
"kernel void k_rope_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant uint& total_rows [[buffer(2)]],\n"
"    constant uint& seq_len [[buffer(3)]],\n"
"    constant uint& head_dim [[buffer(4)]],\n"
"    constant float& theta [[buffer(5)]],\n"
"    uint row [[thread_position_in_grid]]) {\n"
"    if (row >= total_rows || seq_len == 0 || head_dim < 2) return;\n"
"    uint seq_pos = row % seq_len;\n"
"    uint half_dim = head_dim / 2;\n"
"    uint base = row * head_dim;\n"
"    for (uint d = 0; d < half_dim; ++d) {\n"
"        float freq = pow(theta, -2.0f * float(d) / float(head_dim));\n"
"        float angle = float(seq_pos) * freq;\n"
"        float c = cos(angle);\n"
"        float s = sin(angle);\n"
"        float x0 = inp[base + d];\n"
"        float x1 = inp[base + d + half_dim];\n"
"        out[base + d] = x0 * c - x1 * s;\n"
"        out[base + d + half_dim] = x0 * s + x1 * c;\n"
"    }\n"
"}\n"
"\n"
"struct FlashAttnParams {\n"
"    uint heads;\n"
"    uint kv_heads;\n"
"    uint seq_q;\n"
"    uint seq_k;\n"
"    uint head_dim;\n"
"    uint is_causal;\n"
"    uint use_block_mask;\n"
"    uint block_size;\n"
"    float scale;\n"
"};\n"
"\n"
"kernel void k_flash_attn_f32(\n"
"    device const float* q [[buffer(0)]],\n"
"    device const float* k [[buffer(1)]],\n"
"    device const float* v [[buffer(2)]],\n"
"    device const uint* mask [[buffer(3)]],\n"
"    device float* out [[buffer(4)]],\n"
"    constant FlashAttnParams& p [[buffer(5)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint total = p.heads * p.seq_q;\n"
"    if (gid >= total || p.kv_heads == 0 || p.head_dim == 0) return;\n"
"    uint h = gid / p.seq_q;\n"
"    uint sq = gid % p.seq_q;\n"
"    uint group = p.heads / p.kv_heads;\n"
"    uint kv_h = h / group;\n"
"    uint q_row = (h * p.seq_q + sq) * p.head_dim;\n"
"    uint k_head = kv_h * p.seq_k * p.head_dim;\n"
"    uint v_head = kv_h * p.seq_k * p.head_dim;\n"
"    uint max_sk = (p.is_causal != 0 && (sq + 1) < p.seq_k) ? (sq + 1) : p.seq_k;\n"
"    uint k_blocks = (p.block_size > 0) ? ((p.seq_k + p.block_size - 1) / p.block_size) : 1;\n"
"\n"
"    for (uint d = 0; d < p.head_dim; ++d) {\n"
"        out[q_row + d] = 0.0f;\n"
"    }\n"
"    float row_max = -3.4028235e38f;\n"
"    float denom = 0.0f;\n"
"    for (uint sk = 0; sk < max_sk; ++sk) {\n"
"        if (p.use_block_mask != 0 && p.block_size > 0) {\n"
"            uint qb = sq / p.block_size;\n"
"            uint kb = sk / p.block_size;\n"
"            if (mask[qb * k_blocks + kb] == 0) continue;\n"
"        }\n"
"        uint k_row = k_head + sk * p.head_dim;\n"
"        uint v_row = v_head + sk * p.head_dim;\n"
"        float dot = 0.0f;\n"
"        for (uint d = 0; d < p.head_dim; ++d) {\n"
"            dot += q[q_row + d] * k[k_row + d];\n"
"        }\n"
"        float score = dot * p.scale;\n"
"        float new_max = score > row_max ? score : row_max;\n"
"        float corr = exp(row_max - new_max);\n"
"        float w = exp(score - new_max);\n"
"        denom = denom * corr + w;\n"
"        for (uint d = 0; d < p.head_dim; ++d) {\n"
"            out[q_row + d] = out[q_row + d] * corr + w * v[v_row + d];\n"
"        }\n"
"        row_max = new_max;\n"
"    }\n"
"    if (denom > 0.0f) {\n"
"        float inv = 1.0f / denom;\n"
"        for (uint d = 0; d < p.head_dim; ++d) {\n"
"            out[q_row + d] *= inv;\n"
"        }\n"
"    }\n"
"}\n";

typedef struct FlashAttnParamsC {
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t seq_q;
    uint32_t seq_k;
    uint32_t head_dim;
    uint32_t is_causal;
    uint32_t use_block_mask;
    uint32_t block_size;
    float scale;
} FlashAttnParamsC;

static uint16_t f32_to_f16(float value) {
    _Float16 h = (_Float16)value;
    uint16_t bits = 0;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float f16_to_f32(uint16_t bits) {
    _Float16 h = 0;
    memcpy(&h, &bits, sizeof(bits));
    return (float)h;
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu && mant != 0u) {
        return 0x7FC0u;
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return (uint16_t)(rounded >> 16);
}

static float bf16_to_f32(uint16_t bits) {
    uint32_t wide = ((uint32_t)bits) << 16;
    float out = 0.0f;
    memcpy(&out, &wide, sizeof(out));
    return out;
}

static id<MTLComputePipelineState> build_pso(NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "marrow_metal: missing MSL function %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "marrow_metal: pipeline compile failed for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

int32_t marrow_metal_init(void) {
    @autoreleasepool {
        if (g_device && g_queue && g_pso_flash_attn) {
            return 0;
        }
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            return -1;
        }
        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            return -2;
        }
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        g_library = [g_device newLibraryWithSource:kMarrowMslSource options:opts error:&err];
        if (!g_library) {
            fprintf(stderr, "marrow_metal: MSL compile error: %s\n",
                    [[err localizedDescription] UTF8String]);
            return -3;
        }
        g_pso_add = build_pso(@"k_vec_add_f32");
        g_pso_rmsnorm = build_pso(@"k_rmsnorm_f32");
        g_pso_softmax = build_pso(@"k_softmax_f32");
        g_pso_rope = build_pso(@"k_rope_f32");
        g_pso_flash_attn = build_pso(@"k_flash_attn_f32");
        if (!g_pso_add || !g_pso_rmsnorm || !g_pso_softmax || !g_pso_rope || !g_pso_flash_attn) {
            return -4;
        }
        return 0;
    }
}

int32_t marrow_metal_device_info(uint64_t *out_max_mem_mb, int32_t *out_unified) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) {
            return rc;
        }
        if (out_max_mem_mb) {
            *out_max_mem_mb = (uint64_t)([g_device recommendedMaxWorkingSetSize] / (1024ULL * 1024ULL));
        }
        if (out_unified) {
            *out_unified = [g_device hasUnifiedMemory] ? 1 : 0;
        }
        return 0;
    }
}

int32_t marrow_metal_device_name(uint8_t *out_buf, uint64_t cap, uint64_t *out_len) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) {
            return rc;
        }
        const char *name = [[g_device name] UTF8String];
        if (!name) {
            name = "Apple Metal Device";
        }
        uint64_t n = (uint64_t)strlen(name);
        if (out_len) {
            *out_len = n;
        }
        if (out_buf && cap > 0) {
            uint64_t copy_n = n < cap ? n : cap;
            memcpy(out_buf, name, (size_t)copy_n);
        }
        return 0;
    }
}

static id<MTLBuffer> g_gemm_buf_a = nil;
static id<MTLBuffer> g_gemm_buf_b = nil;
static id<MTLBuffer> g_gemm_buf_c = nil;
static NSUInteger g_gemm_cap_a = 0;
static NSUInteger g_gemm_cap_b = 0;
static NSUInteger g_gemm_cap_c = 0;

static id<MTLBuffer> ensure_metal_buf(__strong id<MTLBuffer> *slot, NSUInteger *cap, NSUInteger need) {
    if (*slot && need <= *cap) {
        return *slot;
    }
    NSUInteger alloc_sz = (need < 65536) ? 65536 : need;
    id<MTLBuffer> buf = [g_device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!buf) {
        return nil;
    }
    *slot = buf;
    *cap = alloc_sz;
    return buf;
}

int32_t marrow_metal_gemm_f32(
    int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const float *a, int64_t lda,
    const float *b, int64_t ldb,
    float beta,
    float *c, int64_t ldc
) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) {
            return rc;
        }
        if (m <= 0 || n <= 0 || k <= 0) {
            return 0;
        }
        NSUInteger a_rows = trans_a ? (NSUInteger)k : (NSUInteger)m;
        NSUInteger a_cols = trans_a ? (NSUInteger)m : (NSUInteger)k;
        NSUInteger b_rows = trans_b ? (NSUInteger)n : (NSUInteger)k;
        NSUInteger b_cols = trans_b ? (NSUInteger)k : (NSUInteger)n;
        NSUInteger a_rb = (NSUInteger)lda * sizeof(float);
        NSUInteger b_rb = (NSUInteger)ldb * sizeof(float);
        NSUInteger c_rb = (NSUInteger)ldc * sizeof(float);
        NSUInteger a_bytes = a_rows * a_rb;
        NSUInteger b_bytes = b_rows * b_rb;
        NSUInteger c_bytes = (NSUInteger)m * c_rb;

        id<MTLBuffer> buf_a = ensure_metal_buf(&g_gemm_buf_a, &g_gemm_cap_a, a_bytes);
        id<MTLBuffer> buf_b = ensure_metal_buf(&g_gemm_buf_b, &g_gemm_cap_b, b_bytes);
        id<MTLBuffer> buf_c = ensure_metal_buf(&g_gemm_buf_c, &g_gemm_cap_c, c_bytes);
        if (!buf_a || !buf_b || !buf_c) {
            return -5;
        }
        memcpy([buf_a contents], a, (size_t)a_bytes);
        memcpy([buf_b contents], b, (size_t)b_bytes);
        if (beta != 0.0f) {
            memcpy([buf_c contents], c, (size_t)c_bytes);
        }

        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:a_rb dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:b_rb dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:c_rb dataType:MPSDataTypeFloat32];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c descriptor:dc];

        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
                transposeLeft:(trans_a != 0)
               transposeRight:(trans_b != 0)
                   resultRows:(NSUInteger)m
                resultColumns:(NSUInteger)n
              interiorColumns:(NSUInteger)k
                        alpha:(double)alpha
                         beta:(double)beta];
        if (!mm) {
            return -6;
        }
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -7;
        }
        memcpy(c, [buf_c contents], (size_t)((NSUInteger)m * c_rb));
        return 0;
    }
}

int32_t marrow_metal_gemm_lowp(
    int32_t dtype_code, int32_t trans_a, int32_t trans_b,
    int64_t m, int64_t n, int64_t k,
    const float *a, const float *b, float *c
) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) {
            return rc;
        }
        if (m <= 0 || n <= 0 || k <= 0) {
            return 0;
        }
        NSUInteger a_rows = trans_a ? (NSUInteger)k : (NSUInteger)m;
        NSUInteger a_cols = trans_a ? (NSUInteger)m : (NSUInteger)k;
        NSUInteger b_rows = trans_b ? (NSUInteger)n : (NSUInteger)k;
        NSUInteger b_cols = trans_b ? (NSUInteger)k : (NSUInteger)n;
        NSUInteger a_elems = a_rows * a_cols;
        NSUInteger b_elems = b_rows * b_cols;
        NSUInteger c_elems = (NSUInteger)m * (NSUInteger)n;

        MPSDataType dt = (dtype_code == 1) ? MPSDataTypeBFloat16 : MPSDataTypeFloat16;
        id<MTLBuffer> buf_a = [g_device newBufferWithLength:a_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [g_device newBufferWithLength:b_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_c = [g_device newBufferWithLength:c_elems * sizeof(float) options:MTLResourceStorageModeShared];
        if (!buf_a || !buf_b || !buf_c) {
            return -5;
        }
        uint16_t *pa = (uint16_t *)[buf_a contents];
        uint16_t *pb = (uint16_t *)[buf_b contents];
        if (dtype_code == 1) {
            for (NSUInteger i = 0; i < a_elems; ++i) pa[i] = f32_to_bf16(a[i]);
            for (NSUInteger i = 0; i < b_elems; ++i) pb[i] = f32_to_bf16(b[i]);
        } else {
            for (NSUInteger i = 0; i < a_elems; ++i) pa[i] = f32_to_f16(a[i]);
            for (NSUInteger i = 0; i < b_elems; ++i) pb[i] = f32_to_f16(b[i]);
        }

        if (dtype_code == 1) {
            // MPSMatrixMultiplication asserts on MPSDataTypeBFloat16; route BF16 through MPSGraph.
            MPSGraph *graph = [[MPSGraph alloc] init];
            MPSGraphTensor *ta = [graph placeholderWithShape:@[@(a_rows), @(a_cols)] dataType:MPSDataTypeBFloat16 name:@"a"];
            MPSGraphTensor *tb = [graph placeholderWithShape:@[@(b_rows), @(b_cols)] dataType:MPSDataTypeBFloat16 name:@"b"];
            MPSGraphTensor *left = trans_a ? [graph transposeTensor:ta dimension:-2 withDimension:-1 name:@"ta"] : ta;
            MPSGraphTensor *right = trans_b ? [graph transposeTensor:tb dimension:-2 withDimension:-1 name:@"tb"] : tb;
            MPSGraphTensor *tc = [graph matrixMultiplicationWithPrimaryTensor:left secondaryTensor:right name:@"c"];
            id<MTLBuffer> buf_cl = [g_device newBufferWithLength:c_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            if (!buf_cl) {
                return -7;
            }
            MPSGraphTensorData *da = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_a shape:@[@(a_rows), @(a_cols)] dataType:MPSDataTypeBFloat16];
            MPSGraphTensorData *db = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_b shape:@[@(b_rows), @(b_cols)] dataType:MPSDataTypeBFloat16];
            MPSGraphTensorData *dc = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_cl shape:@[@((NSUInteger)m), @((NSUInteger)n)] dataType:MPSDataTypeBFloat16];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
            [graph encodeToCommandBuffer:mcb
                                   feeds:@{ ta: da, tb: db }
                        targetOperations:nil
                       resultsDictionary:@{ tc: dc }
                     executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            if ([mcb status] != MTLCommandBufferStatusCompleted) {
                return -8;
            }
            const uint16_t *pc = (const uint16_t *)[buf_cl contents];
            for (NSUInteger i = 0; i < c_elems; ++i) c[i] = bf16_to_f32(pc[i]);
            return 0;
        }

        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:a_cols * sizeof(uint16_t) dataType:dt];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:b_cols * sizeof(uint16_t) dataType:dt];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c descriptor:dc];

        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
                transposeLeft:(trans_a != 0)
               transposeRight:(trans_b != 0)
                   resultRows:(NSUInteger)m
                resultColumns:(NSUInteger)n
              interiorColumns:(NSUInteger)k
                        alpha:1.0
                         beta:0.0];
        if (!mm) {
            return -6;
        }
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusCompleted) {
            memcpy(c, [buf_c contents], (size_t)(c_elems * sizeof(float)));
            return 0;
        }
        // Fallback when MPS requires matching low-precision output buffer.
        id<MTLBuffer> buf_cl = [g_device newBufferWithLength:c_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        if (!buf_cl) {
            return -7;
        }
        MPSMatrixDescriptor *dcl = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * sizeof(uint16_t) dataType:dt];
        MPSMatrix *mcl = [[MPSMatrix alloc] initWithBuffer:buf_cl descriptor:dcl];
        id<MTLCommandBuffer> cb2 = [g_queue commandBuffer];
        [mm encodeToCommandBuffer:cb2 leftMatrix:ma rightMatrix:mb resultMatrix:mcl];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        if ([cb2 status] != MTLCommandBufferStatusCompleted) {
            return -8;
        }
        const uint16_t *pc = (const uint16_t *)[buf_cl contents];
        if (dtype_code == 1) {
            for (NSUInteger i = 0; i < c_elems; ++i) c[i] = bf16_to_f32(pc[i]);
        } else {
            for (NSUInteger i = 0; i < c_elems; ++i) c[i] = f16_to_f32(pc[i]);
        }
        return 0;
    }
}

int32_t marrow_metal_bench_gemm(int32_t dtype_code, int64_t m, int64_t n, int64_t k, int32_t iters, double *out_ms) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) {
            return rc;
        }
        if (m <= 0 || n <= 0 || k <= 0 || iters <= 0) {
            return -1;
        }
        NSUInteger a_elems = (NSUInteger)m * (NSUInteger)k;
        NSUInteger b_elems = (NSUInteger)k * (NSUInteger)n;
        NSUInteger c_elems = (NSUInteger)m * (NSUInteger)n;
        MPSDataType dt_in = MPSDataTypeFloat32;
        MPSDataType dt_out = MPSDataTypeFloat32;
        size_t elem_in = sizeof(float);
        size_t elem_out = sizeof(float);
        if (dtype_code == 0) {
            dt_in = MPSDataTypeFloat16;
            dt_out = MPSDataTypeFloat16;
            elem_in = sizeof(uint16_t);
            elem_out = sizeof(uint16_t);
        } else if (dtype_code == 1) {
            dt_in = MPSDataTypeBFloat16;
            dt_out = MPSDataTypeBFloat16;
            elem_in = sizeof(uint16_t);
            elem_out = sizeof(uint16_t);
        }

        id<MTLBuffer> buf_a = [g_device newBufferWithLength:a_elems * elem_in options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [g_device newBufferWithLength:b_elems * elem_in options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_c = [g_device newBufferWithLength:c_elems * elem_out options:MTLResourceStorageModeShared];
        if (!buf_a || !buf_b || !buf_c) {
            return -5;
        }
        if (dtype_code == 2) {
            float *pa = (float *)[buf_a contents];
            float *pb = (float *)[buf_b contents];
            for (NSUInteger i = 0; i < a_elems; ++i) pa[i] = ((float)(i % 13) - 6.0f) * 0.05f;
            for (NSUInteger i = 0; i < b_elems; ++i) pb[i] = ((float)(i % 11) - 5.0f) * 0.05f;
        } else if (dtype_code == 1) {
            uint16_t *pa = (uint16_t *)[buf_a contents];
            uint16_t *pb = (uint16_t *)[buf_b contents];
            for (NSUInteger i = 0; i < a_elems; ++i) pa[i] = f32_to_bf16(((float)(i % 13) - 6.0f) * 0.05f);
            for (NSUInteger i = 0; i < b_elems; ++i) pb[i] = f32_to_bf16(((float)(i % 11) - 5.0f) * 0.05f);
        } else {
            uint16_t *pa = (uint16_t *)[buf_a contents];
            uint16_t *pb = (uint16_t *)[buf_b contents];
            for (NSUInteger i = 0; i < a_elems; ++i) pa[i] = f32_to_f16(((float)(i % 13) - 6.0f) * 0.05f);
            for (NSUInteger i = 0; i < b_elems; ++i) pb[i] = f32_to_f16(((float)(i % 11) - 5.0f) * 0.05f);
        }

        if (dtype_code == 1) {
            MPSGraph *graph = [[MPSGraph alloc] init];
            MPSGraphTensor *ta = [graph placeholderWithShape:@[@((NSUInteger)m), @((NSUInteger)k)] dataType:MPSDataTypeBFloat16 name:@"a"];
            MPSGraphTensor *tb = [graph placeholderWithShape:@[@((NSUInteger)k), @((NSUInteger)n)] dataType:MPSDataTypeBFloat16 name:@"b"];
            MPSGraphTensor *tc = [graph matrixMultiplicationWithPrimaryTensor:ta secondaryTensor:tb name:@"c"];
            MPSGraphTensorData *da = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_a shape:@[@((NSUInteger)m), @((NSUInteger)k)] dataType:MPSDataTypeBFloat16];
            MPSGraphTensorData *db = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_b shape:@[@((NSUInteger)k), @((NSUInteger)n)] dataType:MPSDataTypeBFloat16];
            MPSGraphTensorData *dc = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_c shape:@[@((NSUInteger)m), @((NSUInteger)n)] dataType:MPSDataTypeBFloat16];
            for (int32_t w = 0; w < 5; ++w) {
                MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
                [graph encodeToCommandBuffer:mcb
                                       feeds:@{ ta: da, tb: db }
                            targetOperations:nil
                           resultsDictionary:@{ tc: dc }
                         executionDescriptor:nil];
                [mcb commit];
                [mcb waitUntilCompleted];
                if ([mcb status] != MTLCommandBufferStatusCompleted) {
                    return -7;
                }
            }
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
            for (int32_t it = 0; it < iters; ++it) {
                [graph encodeToCommandBuffer:mcb
                                       feeds:@{ ta: da, tb: db }
                            targetOperations:nil
                           resultsDictionary:@{ tc: dc }
                         executionDescriptor:nil];
            }
            double t0 = CFAbsoluteTimeGetCurrent();
            [mcb commit];
            [mcb waitUntilCompleted];
            double t1 = CFAbsoluteTimeGetCurrent();
            if ([mcb status] != MTLCommandBufferStatusCompleted) {
                return -8;
            }
            double gpu_s = [mcb.commandBuffer GPUEndTime] - [mcb.commandBuffer GPUStartTime];
            double elapsed_s = (gpu_s > 0.0) ? gpu_s : (t1 - t0);
            if (out_ms) {
                *out_ms = (elapsed_s * 1000.0) / (double)iters;
            }
            return 0;
        }

        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)k rowBytes:(NSUInteger)k * elem_in dataType:dt_in];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)k columns:(NSUInteger)n rowBytes:(NSUInteger)n * elem_in dataType:dt_in];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * elem_out dataType:dt_out];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c descriptor:dc];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
                transposeLeft:NO
               transposeRight:NO
                   resultRows:(NSUInteger)m
                resultColumns:(NSUInteger)n
              interiorColumns:(NSUInteger)k
                        alpha:1.0
                         beta:0.0];
        if (!mm) {
            return -6;
        }
        for (int32_t w = 0; w < 5; ++w) {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                return -7;
            }
        }
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        for (int32_t it = 0; it < iters; ++it) {
            [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        }
        double t0 = CFAbsoluteTimeGetCurrent();
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = CFAbsoluteTimeGetCurrent();
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -8;
        }
        double gpu_s = [cb GPUEndTime] - [cb GPUStartTime];
        double elapsed_s = (gpu_s > 0.0) ? gpu_s : (t1 - t0);
        if (out_ms) {
            *out_ms = (elapsed_s * 1000.0) / (double)iters;
        }
        return 0;
    }
}

static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, NSUInteger count) {
    NSUInteger tg = [pso maxTotalThreadsPerThreadgroup];
    if (tg > 256) tg = 256;
    if (tg == 0) tg = 1;
    MTLSize grid = MTLSizeMake(count, 1, 1);
    MTLSize group = MTLSizeMake(tg < count ? tg : count, 1, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
}

int32_t marrow_metal_add_f32(const float *a, const float *b, float *out, uint64_t n) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) return rc;
        if (n == 0) return 0;
        NSUInteger bytes = (NSUInteger)n * sizeof(float);
        id<MTLBuffer> ba = [g_device newBufferWithBytes:a length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_device newBufferWithBytes:b length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_add];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&nu length:sizeof(nu) atIndex:3];
        dispatch_1d(enc, g_pso_add, (NSUInteger)n);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;
        memcpy(out, [bo contents], bytes);
        return 0;
    }
}

int32_t marrow_metal_rmsnorm_f32(const float *inp, const float *w, float *out, uint64_t rows, uint64_t cols, float eps) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) return rc;
        if (rows == 0 || cols == 0) return 0;
        NSUInteger bytes = (NSUInteger)(rows * cols) * sizeof(float);
        NSUInteger wbytes = (NSUInteger)cols * sizeof(float);
        id<MTLBuffer> bi = [g_device newBufferWithBytes:inp length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [g_device newBufferWithBytes:w length:wbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        uint32_t ru = (uint32_t)rows;
        uint32_t cu = (uint32_t)cols;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_rmsnorm];
        [enc setBuffer:bi offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&ru length:sizeof(ru) atIndex:3];
        [enc setBytes:&cu length:sizeof(cu) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        dispatch_1d(enc, g_pso_rmsnorm, (NSUInteger)rows);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;
        memcpy(out, [bo contents], bytes);
        return 0;
    }
}

int32_t marrow_metal_softmax_f32(const float *inp, float *out, uint64_t rows, uint64_t cols) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) return rc;
        if (rows == 0 || cols == 0) return 0;
        NSUInteger bytes = (NSUInteger)(rows * cols) * sizeof(float);
        id<MTLBuffer> bi = [g_device newBufferWithBytes:inp length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        uint32_t ru = (uint32_t)rows;
        uint32_t cu = (uint32_t)cols;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_softmax];
        [enc setBuffer:bi offset:0 atIndex:0];
        [enc setBuffer:bo offset:0 atIndex:1];
        [enc setBytes:&ru length:sizeof(ru) atIndex:2];
        [enc setBytes:&cu length:sizeof(cu) atIndex:3];
        dispatch_1d(enc, g_pso_softmax, (NSUInteger)rows);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;
        memcpy(out, [bo contents], bytes);
        return 0;
    }
}

int32_t marrow_metal_rope_f32(const float *inp, float *out, uint64_t total_rows, uint64_t seq_len, uint64_t head_dim, float theta) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) return rc;
        if (total_rows == 0 || seq_len == 0 || head_dim < 2) return 0;
        NSUInteger bytes = (NSUInteger)(total_rows * head_dim) * sizeof(float);
        id<MTLBuffer> bi = [g_device newBufferWithBytes:inp length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        uint32_t ru = (uint32_t)total_rows;
        uint32_t su = (uint32_t)seq_len;
        uint32_t du = (uint32_t)head_dim;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_rope];
        [enc setBuffer:bi offset:0 atIndex:0];
        [enc setBuffer:bo offset:0 atIndex:1];
        [enc setBytes:&ru length:sizeof(ru) atIndex:2];
        [enc setBytes:&su length:sizeof(su) atIndex:3];
        [enc setBytes:&du length:sizeof(du) atIndex:4];
        [enc setBytes:&theta length:sizeof(theta) atIndex:5];
        dispatch_1d(enc, g_pso_rope, (NSUInteger)total_rows);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;
        memcpy(out, [bo contents], bytes);
        return 0;
    }
}

int32_t marrow_metal_flash_attn_f32(
    const float *q, const float *k, const float *v, const uint32_t *mask, float *out,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    uint32_t is_causal, uint32_t use_block_mask, uint64_t block_size, float scale
) {
    @autoreleasepool {
        int32_t rc = marrow_metal_init();
        if (rc != 0) return rc;
        if (heads == 0 || kv_heads == 0 || seq_q == 0 || seq_k == 0 || head_dim == 0) return 0;
        NSUInteger qbytes = (NSUInteger)(heads * seq_q * head_dim) * sizeof(float);
        NSUInteger kvbytes = (NSUInteger)(kv_heads * seq_k * head_dim) * sizeof(float);
        NSUInteger q_blocks = (block_size > 0) ? ((NSUInteger)(seq_q + block_size - 1) / (NSUInteger)block_size) : 1;
        NSUInteger k_blocks = (block_size > 0) ? ((NSUInteger)(seq_k + block_size - 1) / (NSUInteger)block_size) : 1;
        NSUInteger mbytes = (use_block_mask != 0 && mask != NULL) ? (q_blocks * k_blocks * sizeof(uint32_t)) : sizeof(uint32_t);
        uint32_t dummy = 1u;

        id<MTLBuffer> bq = [g_device newBufferWithBytes:q length:qbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk = [g_device newBufferWithBytes:k length:kvbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv = [g_device newBufferWithBytes:v length:kvbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bm = (use_block_mask != 0 && mask != NULL)
            ? [g_device newBufferWithBytes:mask length:mbytes options:MTLResourceStorageModeShared]
            : [g_device newBufferWithBytes:&dummy length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_device newBufferWithLength:qbytes options:MTLResourceStorageModeShared];

        FlashAttnParamsC params = {
            (uint32_t)heads,
            (uint32_t)kv_heads,
            (uint32_t)seq_q,
            (uint32_t)seq_k,
            (uint32_t)head_dim,
            is_causal,
            use_block_mask,
            (uint32_t)block_size,
            scale,
        };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_flash_attn];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bm offset:0 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        dispatch_1d(enc, g_pso_flash_attn, (NSUInteger)(heads * seq_q));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;
        memcpy(out, [bo contents], qbytes);
        return 0;
    }
}

/* ---------------------------------------------------------------------------
 * Device-resident static-arena single-command-buffer Metal executor
 * --------------------------------------------------------------------------- */

#define MMG_OP_GEMM         1
#define MMG_OP_EMBEDDING    2
#define MMG_OP_BIN          3
#define MMG_OP_BCAST_BIN    4
#define MMG_OP_SCALAR       5
#define MMG_OP_RELU         6
#define MMG_OP_SILU         7
#define MMG_OP_GELU_ERF     8
#define MMG_OP_GELU_TANH    9
#define MMG_OP_NEG          10
#define MMG_OP_SQRT         11
#define MMG_OP_RMSNORM      12
#define MMG_OP_LAYERNORM    13
#define MMG_OP_BATCHNORM    14
#define MMG_OP_SOFTMAX      15
#define MMG_OP_IM2COL       16
#define MMG_OP_MAXPOOL2D    17
#define MMG_OP_MEAN_SPATIAL 18
#define MMG_OP_SUM_LAST     19
#define MMG_OP_PERMUTE4D    20
#define MMG_OP_SLICE_LAST   21
#define MMG_OP_SELECT_DIM1  22
#define MMG_OP_CAT2_LAST    23
#define MMG_OP_EXPAND_GQA   24
#define MMG_OP_COPY               25
#define MMG_OP_SDPA               26
#define MMG_OP_SIGMOID            27
#define MMG_OP_TANH               28
#define MMG_OP_RSQRT              29
#define MMG_OP_EXP                30
#define MMG_OP_POW_SCALAR         31
#define MMG_OP_PERMUTE5D          32
#define MMG_OP_SLICE3D            33
#define MMG_OP_COPY_STRIDED3D     34
#define MMG_OP_REDUCE_AXIS        35
#define MMG_OP_AVGPOOL2D          36
#define MMG_OP_ADAPTIVE_AVGPOOL2D 37
#define MMG_OP_UPSAMPLE_NEAREST2D 38
#define MMG_OP_UPSAMPLE_BILINEAR2D 39
#define MMG_OP_GROUPNORM          40
#define MMG_OP_WHERE              41
#define MMG_OP_ADD_ROW_BIAS       42
#define MMG_OP_SILU_MUL           44
#define MMG_OP_CONV2D_MPS         45

static NSString *const kMarrowGraphMslSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"kernel void g_f32_to_f16(\n"
"    device const float* src [[buffer(0)]],\n"
"    device half* dst [[buffer(1)]],\n"
"    constant uint64_t& n [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < n) dst[gid] = half(src[gid]);\n"
"}\n"
"\n"
"kernel void g_f16_to_f32(\n"
"    device const half* src [[buffer(0)]],\n"
"    device float* dst [[buffer(1)]],\n"
"    constant uint64_t& n [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < n) dst[gid] = float(src[gid]);\n"
"}\n"
"\n"
"kernel void g_copy_f32(\n"
"    device const float* src [[buffer(0)]],\n"
"    device float* dst [[buffer(1)]],\n"
"    constant uint64_t& n [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < n) dst[gid] = src[gid];\n"
"}\n"
"\n"
"kernel void g_embedding_f32(\n"
"    device const float* weight [[buffer(0)]],\n"
"    device const long* indices [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant uint64_t& num_idx [[buffer(3)]],\n"
"    constant uint64_t& dim [[buffer(4)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = num_idx * dim;\n"
"    if (uint64_t(gid) < total) {\n"
"        uint64_t row = uint64_t(gid) / dim;\n"
"        uint64_t col = uint64_t(gid) - row * dim;\n"
"        long tok = indices[row];\n"
"        out[gid] = weight[uint64_t(tok) * dim + col];\n"
"    }\n"
"}\n"
"\n"
"kernel void g_bin_f32(\n"
"    device const float* a [[buffer(0)]],\n"
"    device const float* b [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant uint64_t& n [[buffer(3)]],\n"
"    constant uint64_t& b_len [[buffer(4)]],\n"
"    constant uint& op_kind [[buffer(5)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) >= n) return;\n"
"    float av = a[gid];\n"
"    float bv = b[(b_len == n) ? uint64_t(gid) : (uint64_t(gid) % b_len)];\n"
"    if (op_kind == 0u) out[gid] = av + bv;\n"
"    else if (op_kind == 1u) out[gid] = av - bv;\n"
"    else if (op_kind == 2u) out[gid] = av * bv;\n"
"    else out[gid] = av / bv;\n"
"}\n"
"\n"
"struct BcastParams {\n"
"    uint64_t n;\n"
"    uint d0, d1, d2, d3;\n"
"    uint a0, a1, a2, a3;\n"
"    uint b0, b1, b2, b3;\n"
"    uint op_kind;\n"
"};\n"
"\n"
"kernel void g_broadcast_bin_f32(\n"
"    device const float* a [[buffer(0)]],\n"
"    device const float* b [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant BcastParams& p [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) >= p.n) return;\n"
"    uint rem = gid;\n"
"    uint i3 = rem % p.d3; rem /= p.d3;\n"
"    uint i2 = rem % p.d2; rem /= p.d2;\n"
"    uint i1 = rem % p.d1; rem /= p.d1;\n"
"    uint i0 = rem;\n"
"    uint64_t ai = uint64_t(i0) * p.a0 + uint64_t(i1) * p.a1 + uint64_t(i2) * p.a2 + uint64_t(i3) * p.a3;\n"
"    uint64_t bi = uint64_t(i0) * p.b0 + uint64_t(i1) * p.b1 + uint64_t(i2) * p.b2 + uint64_t(i3) * p.b3;\n"
"    float av = a[ai];\n"
"    float bv = b[bi];\n"
"    if (p.op_kind == 0u) out[gid] = av + bv;\n"
"    else if (p.op_kind == 1u) out[gid] = av - bv;\n"
"    else if (p.op_kind == 2u) out[gid] = av * bv;\n"
"    else out[gid] = av / bv;\n"
"}\n"
"\n"
"kernel void g_scalar_f32(\n"
"    device const float* a [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant uint64_t& n [[buffer(2)]],\n"
"    constant float& s [[buffer(3)]],\n"
"    constant uint& op_kind [[buffer(4)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) >= n) return;\n"
"    float v = a[gid];\n"
"    if (op_kind == 0u) out[gid] = v + s;\n"
"    else if (op_kind == 1u) out[gid] = v - s;\n"
"    else if (op_kind == 2u) out[gid] = v * s;\n"
"    else out[gid] = v / s;\n"
"}\n"
"\n"
"kernel void g_add_bias_f32(\n"
"    device float* out [[buffer(0)]],\n"
"    device const float* bias [[buffer(1)]],\n"
"    constant uint64_t& rows [[buffer(2)]],\n"
"    constant uint64_t& cols [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = rows * cols;\n"
"    if (uint64_t(gid) < total) out[gid] += bias[uint64_t(gid) % cols];\n"
"}\n"
"\n"
"kernel void g_add_row_bias_f32(\n"
"    device float* out [[buffer(0)]],\n"
"    device const float* bias [[buffer(1)]],\n"
"    constant uint64_t& rows [[buffer(2)]],\n"
"    constant uint64_t& cols [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = rows * cols;\n"
"    if (uint64_t(gid) < total) out[gid] += bias[uint64_t(gid) / cols];\n"
"}\n"
"\n"
"kernel void g_relu_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float v = inp[gid]; out[gid] = v > 0.0f ? v : 0.0f; }\n"
"}\n"
"\n"
"kernel void g_silu_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float v = inp[gid]; out[gid] = v / (1.0f + exp(-v)); }\n"
"}\n"
"\n"
"static inline float m_erf(float x) {\n"
"    float sgn = x < 0.0f ? -1.0f : 1.0f;\n"
"    float ax = fabs(x);\n"
"    float t = 1.0f / (1.0f + 0.3275911f * ax);\n"
"    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);\n"
"    return sgn * y;\n"
"}\n"
"\n"
"kernel void g_gelu_erf_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float v = inp[gid]; out[gid] = 0.5f * v * (1.0f + m_erf(v * 0.7071067811865475f)); }\n"
"}\n"
"\n"
"kernel void g_gelu_tanh_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) {\n"
"        float v = inp[gid];\n"
"        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);\n"
"        out[gid] = 0.5f * v * (1.0f + tanh(inner));\n"
"    }\n"
"}\n"
"\n"
"kernel void g_neg_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = -inp[gid];\n"
"}\n"
"\n"
"kernel void g_sqrt_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = sqrt(inp[gid]);\n"
"}\n"
"\n"
"struct NormParams {\n"
"    uint rows;\n"
"    uint cols;\n"
"    float eps;\n"
"    uint has_w;\n"
"    uint has_b;\n"
"};\n"
"\n"
"kernel void g_rmsnorm_tg_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device const float* w [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant NormParams& p [[buffer(3)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return;\n"
"    device const float* x = inp + uint64_t(row) * p.cols;\n"
"    device float* y = out + uint64_t(row) * p.cols;\n"
"    float sum_sq = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float v = x[c];\n"
"        sum_sq += v * v;\n"
"    }\n"
"    sum_sq = simd_sum(sum_sq);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = sum_sq;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = rsqrt(val / float(p.cols) + p.eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        y[c] = p.has_w ? (x[c] * inv * w[c]) : (x[c] * inv);\n"
"    }\n"
"}\n"
"\n"
"kernel void g_layernorm_tg_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device const float* w [[buffer(1)]],\n"
"    device const float* b [[buffer(2)]],\n"
"    device float* out [[buffer(3)]],\n"
"    constant NormParams& p [[buffer(4)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return;\n"
"    device const float* x = inp + uint64_t(row) * p.cols;\n"
"    device float* y = out + uint64_t(row) * p.cols;\n"
"    float s = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) s += x[c];\n"
"    s = simd_sum(s);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = val / float(p.cols);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float mean = shared[0];\n"
"    float vs = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float d = x[c] - mean;\n"
"        vs += d * d;\n"
"    }\n"
"    vs = simd_sum(vs);\n"
"    if (simd_lane == 0u) shared[simd_id] = vs;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = rsqrt(val / float(p.cols) + p.eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float rstd = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float nv = (x[c] - mean) * rstd;\n"
"        if (p.has_w) nv *= w[c];\n"
"        if (p.has_b) nv += b[c];\n"
"        y[c] = nv;\n"
"    }\n"
"}\n"
"\n"
"kernel void g_batchnorm_eval_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device const float* scale [[buffer(1)]],\n"
"    device const float* shift [[buffer(2)]],\n"
"    device float* out [[buffer(3)]],\n"
"    constant uint64_t& total [[buffer(4)]],\n"
"    constant uint64_t& channels [[buffer(5)]],\n"
"    constant uint64_t& spatial [[buffer(6)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < total) {\n"
"        uint64_t c = (uint64_t(gid) / spatial) % channels;\n"
"        out[gid] = fma(inp[gid], scale[c], shift[c]);\n"
"    }\n"
"}\n"
"\n"
"struct SoftmaxParams {\n"
"    uint rows;\n"
"    uint cols;\n"
"    uint seq_q;\n"
"    uint is_causal;\n"
"};\n"
"\n"
"kernel void g_softmax_causal_tg_f32(\n"
"    device float* data [[buffer(0)]],\n"
"    constant SoftmaxParams& p [[buffer(1)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return;\n"
"    device float* r = data + uint64_t(row) * p.cols;\n"
"    uint sq = row % p.seq_q;\n"
"    uint limit = (p.is_causal && (sq + 1u) < p.cols) ? (sq + 1u) : p.cols;\n"
"    float rmax = -3.402823466e+38f;\n"
"    for (uint c = tid; c < limit; c += tgsz) {\n"
"        float v = r[c];\n"
"        if (v > rmax) rmax = v;\n"
"    }\n"
"    rmax = simd_max(rmax);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = rmax;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : -3.402823466e+38f;\n"
"        val = simd_max(val);\n"
"        if (simd_lane == 0u) shared[0] = val;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float gmax = shared[0];\n"
"    float denom = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float e = (c < limit) ? exp(r[c] - gmax) : 0.0f;\n"
"        r[c] = e;\n"
"        denom += e;\n"
"    }\n"
"    denom = simd_sum(denom);\n"
"    if (simd_lane == 0u) shared[simd_id] = denom;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = 1.0f / val;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) r[c] *= inv;\n"
"}\n"
"\n"
"struct Im2ColParams {\n"
"    uint c_in, h_in, w_in, kh, kw;\n"
"    int sh, sw, ph, pw, dh, dw;\n"
"    uint h_out, w_out;\n"
"};\n"
"\n"
"kernel void g_im2col_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* col [[buffer(1)]],\n"
"    constant Im2ColParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t hw_out = uint64_t(p.h_out) * p.w_out;\n"
"    uint64_t k_dim = uint64_t(p.c_in) * p.kh * p.kw;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= k_dim * hw_out) return;\n"
"    uint64_t kr = idx / hw_out;\n"
"    uint64_t hw = idx - kr * hw_out;\n"
"    uint oh = uint(hw / p.w_out);\n"
"    uint ow = uint(hw - uint64_t(oh) * p.w_out);\n"
"    uint kx = uint(kr % p.kw);\n"
"    uint64_t tmp = kr / p.kw;\n"
"    uint ky = uint(tmp % p.kh);\n"
"    uint ic = uint(tmp / p.kh);\n"
"    int ih = int(oh) * p.sh - p.ph + int(ky) * p.dh;\n"
"    int iw = int(ow) * p.sw - p.pw + int(kx) * p.dw;\n"
"    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {\n"
"        col[idx] = inp[(uint64_t(ic) * p.h_in + uint(ih)) * p.w_in + uint(iw)];\n"
"    } else {\n"
"        col[idx] = 0.0f;\n"
"    }\n"
"}\n"
"\n"
"struct PoolParams {\n"
"    uint batch, channels, h_in, w_in, kh, kw;\n"
"    uint sh, sw, ph, pw, h_out, w_out;\n"
"};\n"
"\n"
"kernel void g_max_pool2d_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant PoolParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t t = idx;\n"
"    uint ow = uint(t % p.w_out); t /= p.w_out;\n"
"    uint oh = uint(t % p.h_out); t /= p.h_out;\n"
"    uint c = uint(t % p.channels); t /= p.channels;\n"
"    uint n = uint(t);\n"
"    float best = -3.402823466e+38f;\n"
"    uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in;\n"
"    for (uint ky = 0u; ky < p.kh; ++ky) {\n"
"        int ih = int(oh * p.sh + ky) - int(p.ph);\n"
"        if (ih < 0 || ih >= int(p.h_in)) continue;\n"
"        for (uint kx = 0u; kx < p.kw; ++kx) {\n"
"            int iw = int(ow * p.sw + kx) - int(p.pw);\n"
"            if (iw < 0 || iw >= int(p.w_in)) continue;\n"
"            float v = inp[base + uint64_t(ih) * p.w_in + uint(iw)];\n"
"            if (v > best) best = v;\n"
"        }\n"
"    }\n"
"    out[idx] = best;\n"
"}\n"
"\n"
"kernel void g_mean_spatial_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant uint& bc_count [[buffer(2)]],\n"
"    constant uint& spatial [[buffer(3)]],\n"
"    uint bc [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (bc >= bc_count) return;\n"
"    device const float* src = inp + uint64_t(bc) * spatial;\n"
"    float s = 0.0f;\n"
"    for (uint i = tid; i < spatial; i += tgsz) s += src[i];\n"
"    s = simd_sum(s);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) out[bc] = val / float(spatial);\n"
"    }\n"
"}\n"
"\n"
"kernel void g_sum_last_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant uint& rows [[buffer(2)]],\n"
"    constant uint& cols [[buffer(3)]],\n"
"    uint r [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (r >= rows) return;\n"
"    device const float* src = inp + uint64_t(r) * cols;\n"
"    float s = 0.0f;\n"
"    for (uint c = tid; c < cols; c += tgsz) s += src[c];\n"
"    s = simd_sum(s);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) out[r] = val;\n"
"    }\n"
"}\n"
"\n"
"struct PermuteParams {\n"
"    uint64_t total;\n"
"    uint od0, od1, od2, od3;\n"
"    uint is0, is1, is2, is3;\n"
"};\n"
"\n"
"kernel void g_permute_4d_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant PermuteParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= p.total) return;\n"
"    uint t = gid;\n"
"    uint i3 = t % p.od3; t /= p.od3;\n"
"    uint i2 = t % p.od2; t /= p.od2;\n"
"    uint i1 = t % p.od1; t /= p.od1;\n"
"    uint i0 = t;\n"
"    uint64_t src_idx = uint64_t(i0) * p.is0 + uint64_t(i1) * p.is1 + uint64_t(i2) * p.is2 + uint64_t(i3) * p.is3;\n"
"    out[idx] = inp[src_idx];\n"
"}\n"
"\n"
"struct SliceParams {\n"
"    uint64_t rows, in_cols, start, out_cols;\n"
"};\n"
"\n"
"kernel void g_slice_last_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant SliceParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx < p.rows * p.out_cols) {\n"
"        uint64_t r = idx / p.out_cols;\n"
"        uint64_t c = idx - r * p.out_cols;\n"
"        out[idx] = inp[r * p.in_cols + p.start + c];\n"
"    }\n"
"}\n"
"\n"
"struct SelectParams {\n"
"    uint64_t d0, d1, d2, sel_idx;\n"
"};\n"
"\n"
"kernel void g_select_dim1_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant SelectParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx < p.d0 * p.d2) {\n"
"        uint64_t i0 = idx / p.d2;\n"
"        uint64_t i2 = idx - i0 * p.d2;\n"
"        out[idx] = inp[(i0 * p.d1 + p.sel_idx) * p.d2 + i2];\n"
"    }\n"
"}\n"
"\n"
"struct Cat2Params {\n"
"    uint64_t rows, cols_a, cols_b;\n"
"};\n"
"\n"
"kernel void g_cat2_last_f32(\n"
"    device const float* a [[buffer(0)]],\n"
"    device const float* b [[buffer(1)]],\n"
"    device float* out [[buffer(2)]],\n"
"    constant Cat2Params& p [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t out_cols = p.cols_a + p.cols_b;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx < p.rows * out_cols) {\n"
"        uint64_t r = idx / out_cols;\n"
"        uint64_t c = idx - r * out_cols;\n"
"        out[idx] = (c < p.cols_a) ? a[r * p.cols_a + c] : b[r * p.cols_b + (c - p.cols_a)];\n"
"    }\n"
"}\n"
"\n"
"struct GqaParams {\n"
"    uint batch, kv_heads, rep, seq, dim;\n"
"};\n"
"\n"
"kernel void g_expand_kv_gqa_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device float* out [[buffer(1)]],\n"
"    constant GqaParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.kv_heads * p.rep * p.seq * p.dim;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t t = idx;\n"
"    uint d = uint(t % p.dim); t /= p.dim;\n"
"    uint s = uint(t % p.seq); t /= p.seq;\n"
"    t /= p.rep;\n"
"    uint kh = uint(t % p.kv_heads); t /= p.kv_heads;\n"
"    uint b = uint(t);\n"
"    uint64_t src_idx = ((uint64_t(b) * p.kv_heads + kh) * p.seq + s) * p.dim + d;\n"
"    out[idx] = inp[src_idx];\n"
"}\n"
"\n"
"kernel void g_sigmoid_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = 1.0f / (1.0f + exp(-inp[gid]));\n"
"}\n"
"\n"
"kernel void g_tanh_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = tanh(inp[gid]);\n"
"}\n"
"\n"
"kernel void g_rsqrt_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = rsqrt(inp[gid]);\n"
"}\n"
"\n"
"kernel void g_exp_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = exp(inp[gid]);\n"
"}\n"
"\n"
"kernel void g_pow_scalar_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], constant float& exponent [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = pow(inp[gid], exponent);\n"
"}\n"
"\n"
"struct Permute5Params {\n"
"    uint64_t total;\n"
"    uint od0, od1, od2, od3, od4;\n"
"    uint is0, is1, is2, is3, is4;\n"
"};\n"
"\n"
"kernel void g_permute5d_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant Permute5Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= p.total) return;\n"
"    uint t = gid;\n"
"    uint i4 = t % p.od4; t /= p.od4;\n"
"    uint i3 = t % p.od3; t /= p.od3;\n"
"    uint i2 = t % p.od2; t /= p.od2;\n"
"    uint i1 = t % p.od1; t /= p.od1;\n"
"    uint i0 = t;\n"
"    uint64_t src_idx = uint64_t(i0) * p.is0 + uint64_t(i1) * p.is1 + uint64_t(i2) * p.is2 + uint64_t(i3) * p.is3 + uint64_t(i4) * p.is4;\n"
"    out[idx] = inp[src_idx];\n"
"}\n"
"\n"
"struct Slice3Params {\n"
"    uint64_t outer, in_dim, inner, start, step, out_dim;\n"
"};\n"
"\n"
"kernel void g_slice_3d_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant Slice3Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = p.outer * p.out_dim * p.inner;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t in_off = idx % p.inner;\n"
"    uint64_t tmp = idx / p.inner;\n"
"    uint64_t od = tmp % p.out_dim;\n"
"    uint64_t o_idx = tmp / p.out_dim;\n"
"    uint64_t src_d = p.start + od * p.step;\n"
"    out[idx] = inp[(o_idx * p.in_dim + src_d) * p.inner + in_off];\n"
"}\n"
"\n"
"struct CopyStrided3Params {\n"
"    uint64_t outer, src_dim, dst_dim, dst_offset, inner;\n"
"};\n"
"\n"
"kernel void g_copy_strided_3d_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant CopyStrided3Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = p.outer * p.src_dim * p.inner;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t in_off = idx % p.inner;\n"
"    uint64_t tmp = idx / p.inner;\n"
"    uint64_t sd = tmp % p.src_dim;\n"
"    uint64_t o_idx = tmp / p.src_dim;\n"
"    dst[(o_idx * p.dst_dim + p.dst_offset + sd) * p.inner + in_off] = src[idx];\n"
"}\n"
"\n"
"struct ReduceAxisParams {\n"
"    uint64_t outer, axis_len, inner;\n"
"    uint is_mean;\n"
"};\n"
"\n"
"kernel void g_reduce_axis_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ReduceAxisParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = p.outer * p.inner;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t o_idx = idx / p.inner;\n"
"    uint64_t in_off = idx - o_idx * p.inner;\n"
"    uint64_t base = o_idx * p.axis_len * p.inner + in_off;\n"
"    float acc = 0.0f;\n"
"    for (uint64_t a = 0u; a < p.axis_len; ++a) acc += inp[base + a * p.inner];\n"
"    out[idx] = p.is_mean ? (acc / float(p.axis_len)) : acc;\n"
"}\n"
"\n"
"struct SoftmaxMaskParams {\n"
"    uint rows, cols, is_causal, mask_is_bool;\n"
"    uint batch_idx, head_idx;\n"
"    uint ms0, ms1, ms2, ms3;\n"
"};\n"
"\n"
"kernel void g_softmax_masked_tg_f32(\n"
"    device float* data [[buffer(0)]],\n"
"    device const float* mask_f [[buffer(1)]],\n"
"    device const uchar* mask_b [[buffer(2)]],\n"
"    constant SoftmaxMaskParams& p [[buffer(3)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return;\n"
"    device float* row_ptr = data + uint64_t(row) * p.cols;\n"
"    uint limit = (p.is_causal && (row + 1u) < p.cols) ? (row + 1u) : p.cols;\n"
"    uint64_t m_base = uint64_t(p.batch_idx) * p.ms0 + uint64_t(p.head_idx) * p.ms1 + uint64_t(row) * p.ms2;\n"
"    float rmax = -3.402823466e+38f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float val = -3.402823466e+38f;\n"
"        if (c < limit) {\n"
"            val = row_ptr[c];\n"
"            uint64_t m_idx = m_base + uint64_t(c) * p.ms3;\n"
"            if (p.mask_is_bool) {\n"
"                if (mask_b[m_idx] == 0u) val = -3.402823466e+38f;\n"
"            } else {\n"
"                val += mask_f[m_idx];\n"
"            }\n"
"        }\n"
"        row_ptr[c] = val;\n"
"        if (val > rmax) rmax = val;\n"
"    }\n"
"    rmax = simd_max(rmax);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = rmax;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : -3.402823466e+38f;\n"
"        val = simd_max(val);\n"
"        if (simd_lane == 0u) shared[0] = val;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float gmax = shared[0];\n"
"    float denom = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float cur = row_ptr[c];\n"
"        float e = (cur < -1.0e30f) ? 0.0f : exp(cur - gmax);\n"
"        row_ptr[c] = e;\n"
"        denom += e;\n"
"    }\n"
"    denom = simd_sum(denom);\n"
"    if (simd_lane == 0u) shared[simd_id] = denom;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = (val > 0.0f) ? (1.0f / val) : 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) row_ptr[c] *= inv;\n"
"}\n"
"\n"
"kernel void g_avg_pool2d_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant PoolParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t t = idx;\n"
"    uint ow = uint(t % p.w_out); t /= p.w_out;\n"
"    uint oh = uint(t % p.h_out); t /= p.h_out;\n"
"    uint c = uint(t % p.channels); t /= p.channels;\n"
"    uint n = uint(t);\n"
"    uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in;\n"
"    float sum = 0.0f; uint count = 0u;\n"
"    for (uint ky = 0u; ky < p.kh; ++ky) {\n"
"        int ih = int(oh * p.sh + ky) - int(p.ph);\n"
"        for (uint kx = 0u; kx < p.kw; ++kx) {\n"
"            int iw = int(ow * p.sw + kx) - int(p.pw);\n"
"            if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) sum += inp[base + uint64_t(ih) * p.w_in + uint(iw)];\n"
"            count += 1u;\n"
"        }\n"
"    }\n"
"    out[idx] = count > 0u ? (sum / float(count)) : 0.0f;\n"
"}\n"
"\n"
"struct ResizeParams {\n"
"    uint batch, channels, h_in, w_in, h_out, w_out, align_corners;\n"
"};\n"
"\n"
"kernel void g_adaptive_avg_pool2d_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ResizeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t t = idx;\n"
"    uint ow = uint(t % p.w_out); t /= p.w_out;\n"
"    uint oh = uint(t % p.h_out); t /= p.h_out;\n"
"    uint c = uint(t % p.channels); t /= p.channels;\n"
"    uint n = uint(t);\n"
"    uint ih0 = (oh * p.h_in) / p.h_out;\n"
"    uint ih1 = ((oh + 1u) * p.h_in + p.h_out - 1u) / p.h_out;\n"
"    uint iw0 = (ow * p.w_in) / p.w_out;\n"
"    uint iw1 = ((ow + 1u) * p.w_in + p.w_out - 1u) / p.w_out;\n"
"    uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in;\n"
"    float sum = 0.0f; uint count = 0u;\n"
"    for (uint ih = ih0; ih < ih1; ++ih) {\n"
"        for (uint iw = iw0; iw < iw1; ++iw) { sum += inp[base + uint64_t(ih) * p.w_in + iw]; count += 1u; }\n"
"    }\n"
"    out[idx] = count > 0u ? (sum / float(count)) : 0.0f;\n"
"}\n"
"\n"
"kernel void g_upsample_nearest2d_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ResizeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t t = idx;\n"
"    uint ow = uint(t % p.w_out); t /= p.w_out;\n"
"    uint oh = uint(t % p.h_out); t /= p.h_out;\n"
"    uint c = uint(t % p.channels); t /= p.channels;\n"
"    uint n = uint(t);\n"
"    uint ih = min(uint(uint64_t(oh) * p.h_in / p.h_out), p.h_in - 1u);\n"
"    uint iw = min(uint(uint64_t(ow) * p.w_in / p.w_out), p.w_in - 1u);\n"
"    out[idx] = inp[(uint64_t(n) * p.channels + c) * p.h_in * p.w_in + uint64_t(ih) * p.w_in + iw];\n"
"}\n"
"\n"
"kernel void g_upsample_bilinear2d_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ResizeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out;\n"
"    uint64_t idx = uint64_t(gid);\n"
"    if (idx >= total) return;\n"
"    uint64_t t = idx;\n"
"    uint ow = uint(t % p.w_out); t /= p.w_out;\n"
"    uint oh = uint(t % p.h_out); t /= p.h_out;\n"
"    uint c = uint(t % p.channels); t /= p.channels;\n"
"    uint n = uint(t);\n"
"    float h_real, w_real;\n"
"    if (p.align_corners) {\n"
"        h_real = (p.h_out > 1u) ? (float(oh) * float(p.h_in - 1u) / float(p.h_out - 1u)) : 0.0f;\n"
"        w_real = (p.w_out > 1u) ? (float(ow) * float(p.w_in - 1u) / float(p.w_out - 1u)) : 0.0f;\n"
"    } else {\n"
"        h_real = max(0.0f, (float(p.h_in) / float(p.h_out)) * (float(oh) + 0.5f) - 0.5f);\n"
"        w_real = max(0.0f, (float(p.w_in) / float(p.w_out)) * (float(ow) + 0.5f) - 0.5f);\n"
"    }\n"
"    int h0 = max(0, int(floor(h_real)));\n"
"    int w0 = max(0, int(floor(w_real)));\n"
"    int h1 = min(h0 + 1, int(p.h_in) - 1);\n"
"    int w1 = min(w0 + 1, int(p.w_in) - 1);\n"
"    float lh = max(0.0f, h_real - float(h0));\n"
"    float lw = max(0.0f, w_real - float(w0));\n"
"    uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in;\n"
"    float v00 = inp[base + uint64_t(h0) * p.w_in + uint(w0)];\n"
"    float v01 = inp[base + uint64_t(h0) * p.w_in + uint(w1)];\n"
"    float v10 = inp[base + uint64_t(h1) * p.w_in + uint(w0)];\n"
"    float v11 = inp[base + uint64_t(h1) * p.w_in + uint(w1)];\n"
"    float top = v00 + lw * (v01 - v00);\n"
"    float bot = v10 + lw * (v11 - v10);\n"
"    out[idx] = top + lh * (bot - top);\n"
"}\n"
"\n"
"struct GroupNormParams {\n"
"    uint batch, channels, spatial, groups, has_w, has_b;\n"
"    float eps;\n"
"};\n"
"\n"
"kernel void g_group_norm_tg_f32(\n"
"    device const float* inp [[buffer(0)]],\n"
"    device const float* w [[buffer(1)]],\n"
"    device const float* b [[buffer(2)]],\n"
"    device float* out [[buffer(3)]],\n"
"    constant GroupNormParams& p [[buffer(4)]],\n"
"    uint bg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgsz [[threads_per_threadgroup]],\n"
"    uint simd_lane [[thread_index_in_simdgroup]],\n"
"    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
"    uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (bg >= p.batch * p.groups) return;\n"
"    uint n = bg / p.groups;\n"
"    uint g = bg - n * p.groups;\n"
"    uint c_per_g = p.channels / p.groups;\n"
"    uint elems = c_per_g * p.spatial;\n"
"    device const float* x = inp + (uint64_t(n) * p.channels + uint64_t(g) * c_per_g) * p.spatial;\n"
"    device float* y = out + (uint64_t(n) * p.channels + uint64_t(g) * c_per_g) * p.spatial;\n"
"    float s = 0.0f;\n"
"    for (uint i = tid; i < elems; i += tgsz) s += x[i];\n"
"    s = simd_sum(s);\n"
"    threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = val / float(elems);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float mean = shared[0];\n"
"    float vs = 0.0f;\n"
"    for (uint i = tid; i < elems; i += tgsz) { float diff = x[i] - mean; vs += diff * diff; }\n"
"    vs = simd_sum(vs);\n"
"    if (simd_lane == 0u) shared[simd_id] = vs;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) {\n"
"        float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f;\n"
"        val = simd_sum(val);\n"
"        if (simd_lane == 0u) shared[0] = rsqrt(val / float(elems) + p.eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float rstd = shared[0];\n"
"    for (uint i = tid; i < elems; i += tgsz) {\n"
"        uint c = g * c_per_g + (i / p.spatial);\n"
"        float nv = (x[i] - mean) * rstd;\n"
"        if (p.has_w) nv *= w[c];\n"
"        if (p.has_b) nv += b[c];\n"
"        y[i] = nv;\n"
"    }\n"
"}\n"
"\n"
"struct WhereParams {\n"
"    uint64_t n, c_len, a_len, b_len;\n"
"};\n"
"\n"
"kernel void g_where_f32(device const uchar* cond [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]], device float* out [[buffer(3)]], constant WhereParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t i = uint64_t(gid);\n"
"    if (i < p.n) {\n"
"        uchar flag = cond[p.c_len == p.n ? i : (i % p.c_len)];\n"
"        out[i] = flag ? a[p.a_len == p.n ? i : (i % p.a_len)] : b[p.b_len == p.n ? i : (i % p.b_len)];\n"
"    }\n"
"}\n"
"\n"
"struct SdpaFlashParams {\n"
"    uint64_t batch, heads, kv_heads, seq_q, seq_k, head_dim;\n"
"    uint is_causal;\n"
"    float scale;\n"
"};\n"
"\n"
"kernel void g_sdpa_flash_f32(\n"
"    device const float* q [[buffer(0)]],\n"
"    device const float* k [[buffer(1)]],\n"
"    device const float* v [[buffer(2)]],\n"
"    device float* out [[buffer(3)]],\n"
"    constant SdpaFlashParams& p [[buffer(4)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
"    uint64_t gid = uint64_t(tgid);\n"
"    uint64_t total = p.batch * p.heads * p.seq_q;\n"
"    if (gid >= total || p.kv_heads == 0 || p.head_dim == 0 || p.head_dim > 128) return;\n"
"    threadgroup float sg_sums[2];\n"
"    uint64_t sq = gid % p.seq_q;\n"
"    uint64_t bh = gid / p.seq_q;\n"
"    uint64_t h = bh % p.heads;\n"
"    uint64_t b = bh / p.heads;\n"
"    uint64_t group = p.heads / p.kv_heads;\n"
"    uint64_t kv_h = h / group;\n"
"    uint64_t q_base = gid * p.head_dim;\n"
"    uint64_t kv_base = (b * p.kv_heads + kv_h) * p.seq_k * p.head_dim;\n"
"    uint64_t max_sk = (p.is_causal != 0u && (sq + 1) < p.seq_k) ? (sq + 1) : p.seq_k;\n"
"    float q0 = (uint64_t(tid) < p.head_dim) ? q[q_base + tid] : 0.0f;\n"
"    float q1 = (uint64_t(tid + 64u) < p.head_dim) ? q[q_base + tid + 64u] : 0.0f;\n"
"    float o0 = 0.0f;\n"
"    float o1 = 0.0f;\n"
"    float row_max = -3.402823466e+38f;\n"
"    float denom = 0.0f;\n"
"    for (uint64_t sk = 0; sk < max_sk; ++sk) {\n"
"        uint64_t k_row = kv_base + sk * p.head_dim;\n"
"        float dot = 0.0f;\n"
"        if (uint64_t(tid) < p.head_dim) dot += q0 * k[k_row + tid];\n"
"        if (uint64_t(tid + 64u) < p.head_dim) dot += q1 * k[k_row + tid + 64u];\n"
"        dot = simd_sum(dot);\n"
"        if (lane == 0u) sg_sums[sgid] = dot;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float total_dot = sg_sums[0] + sg_sums[1];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float score = total_dot * p.scale;\n"
"        float new_max = (score > row_max) ? score : row_max;\n"
"        float corr = exp(row_max - new_max);\n"
"        float pr = exp(score - new_max);\n"
"        denom = denom * corr + pr;\n"
"        if (uint64_t(tid) < p.head_dim) o0 = o0 * corr + pr * v[k_row + tid];\n"
"        if (uint64_t(tid + 64u) < p.head_dim) o1 = o1 * corr + pr * v[k_row + tid + 64u];\n"
"        row_max = new_max;\n"
"    }\n"
"    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;\n"
"    if (uint64_t(tid) < p.head_dim) out[q_base + tid] = o0 * inv;\n"
"    if (uint64_t(tid + 64u) < p.head_dim) out[q_base + tid + 64u] = o1 * inv;\n"
"}\n"
"kernel void g_add_bias_relu_f32(device float* out [[buffer(0)]], device const float* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = rows * cols; if (uint64_t(gid) < total) { float v = out[gid] + bias[uint64_t(gid) % cols]; out[gid] = v > 0.0f ? v : 0.0f; }\n"
"}\n"
"kernel void g_add_bias_gelu_erf_f32(device float* out [[buffer(0)]], device const float* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = rows * cols; if (uint64_t(gid) < total) { float v = out[gid] + bias[uint64_t(gid) % cols]; out[gid] = 0.5f * v * (1.0f + m_erf(v * 0.7071067811865475f)); }\n"
"}\n"
"kernel void g_add_bias_gelu_tanh_f32(device float* out [[buffer(0)]], device const float* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = rows * cols; if (uint64_t(gid) < total) { float v = out[gid] + bias[uint64_t(gid) % cols]; float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v); out[gid] = 0.5f * v * (1.0f + tanh(inner)); }\n"
"}\n"
"kernel void g_silu_mul_f32(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device float* out [[buffer(2)]], constant uint64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float g = gate[gid]; out[gid] = (g / (1.0f + exp(-g))) * up[gid]; }\n"
"}\n"
"/* ---- Native FP16 (half storage, float compute) kernels ---- */\n"
"kernel void g_copy_f16(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < n) dst[gid] = src[gid];\n"
"}\n"
"kernel void g_embedding_f16(device const half* weight [[buffer(0)]], device const long* indices [[buffer(1)]], device half* out [[buffer(2)]], constant uint64_t& num_idx [[buffer(3)]], constant uint64_t& dim [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < num_idx * dim) { uint64_t row = uint64_t(gid) / dim; uint64_t col = uint64_t(gid) - row * dim; long tok = indices[row]; out[gid] = weight[uint64_t(tok) * dim + col]; }\n"
"}\n"
"kernel void g_bin_f16(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], device half* out [[buffer(2)]], constant uint64_t& n [[buffer(3)]], constant uint64_t& b_len [[buffer(4)]], constant uint& op_kind [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) >= n) return;\n"
"    float av = float(a[gid]); float bv = float(b[(b_len == n) ? uint64_t(gid) : (uint64_t(gid) % b_len)]);\n"
"    if (op_kind == 0u) out[gid] = half(av + bv); else if (op_kind == 1u) out[gid] = half(av - bv); else if (op_kind == 2u) out[gid] = half(av * bv); else out[gid] = half(av / bv);\n"
"}\n"
"kernel void g_broadcast_bin_f16(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], device half* out [[buffer(2)]], constant BcastParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) >= p.n) return;\n"
"    uint rem = gid; uint i3 = rem % p.d3; rem /= p.d3; uint i2 = rem % p.d2; rem /= p.d2; uint i1 = rem % p.d1; uint i0 = rem / p.d1;\n"
"    uint64_t ai = uint64_t(i0) * p.a0 + uint64_t(i1) * p.a1 + uint64_t(i2) * p.a2 + uint64_t(i3) * p.a3;\n"
"    uint64_t bi = uint64_t(i0) * p.b0 + uint64_t(i1) * p.b1 + uint64_t(i2) * p.b2 + uint64_t(i3) * p.b3;\n"
"    float av = float(a[ai]); float bv = float(b[bi]);\n"
"    if (p.op_kind == 0u) out[gid] = half(av + bv); else if (p.op_kind == 1u) out[gid] = half(av - bv); else if (p.op_kind == 2u) out[gid] = half(av * bv); else out[gid] = half(av / bv);\n"
"}\n"
"kernel void g_scalar_f16(device const half* a [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], constant float& s [[buffer(3)]], constant uint& op_kind [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) >= n) return; float v = float(a[gid]);\n"
"    if (op_kind == 0u) out[gid] = half(v + s); else if (op_kind == 1u) out[gid] = half(v - s); else if (op_kind == 2u) out[gid] = half(v * s); else out[gid] = half(v / s);\n"
"}\n"
"kernel void g_add_bias_f16(device half* out [[buffer(0)]], device const half* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < rows * cols) out[gid] = half(float(out[gid]) + float(bias[uint64_t(gid) % cols]));\n"
"}\n"
"kernel void g_add_bias_relu_f16(device half* out [[buffer(0)]], device const half* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < rows * cols) { float v = float(out[gid]) + float(bias[uint64_t(gid) % cols]); out[gid] = half(v > 0.0f ? v : 0.0f); }\n"
"}\n"
"kernel void g_add_bias_gelu_erf_f16(device half* out [[buffer(0)]], device const half* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < rows * cols) { float v = float(out[gid]) + float(bias[uint64_t(gid) % cols]); out[gid] = half(0.5f * v * (1.0f + m_erf(v * 0.7071067811865475f))); }\n"
"}\n"
"kernel void g_add_bias_gelu_tanh_f16(device half* out [[buffer(0)]], device const half* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < rows * cols) { float v = float(out[gid]) + float(bias[uint64_t(gid) % cols]); float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v); out[gid] = half(0.5f * v * (1.0f + tanh(inner))); }\n"
"}\n"
"kernel void g_silu_mul_f16(device const half* gate [[buffer(0)]], device const half* up [[buffer(1)]], device half* out [[buffer(2)]], constant uint64_t& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float g = float(gate[gid]); out[gid] = half((g / (1.0f + exp(-g))) * float(up[gid])); }\n"
"}\n"
"kernel void g_add_row_bias_f16(device half* out [[buffer(0)]], device const half* bias [[buffer(1)]], constant uint64_t& rows [[buffer(2)]], constant uint64_t& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < rows * cols) out[gid] = half(float(out[gid]) + float(bias[uint64_t(gid) / cols]));\n"
"}\n"
"kernel void g_relu_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { half v = inp[gid]; out[gid] = v > half(0) ? v : half(0); }\n"
"}\n"
"kernel void g_silu_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float v = float(inp[gid]); out[gid] = half(v / (1.0f + exp(-v))); }\n"
"}\n"
"kernel void g_gelu_erf_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float v = float(inp[gid]); out[gid] = half(0.5f * v * (1.0f + m_erf(v * 0.7071067811865475f))); }\n"
"}\n"
"kernel void g_gelu_tanh_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) { float v = float(inp[gid]); float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v); out[gid] = half(0.5f * v * (1.0f + tanh(inner))); }\n"
"}\n"
"kernel void g_neg_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = -inp[gid];\n"
"}\n"
"kernel void g_sqrt_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = half(sqrt(float(inp[gid])));\n"
"}\n"
"kernel void g_sigmoid_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = half(1.0f / (1.0f + exp(-float(inp[gid]))));\n"
"}\n"
"kernel void g_tanh_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = half(tanh(float(inp[gid])));\n"
"}\n"
"kernel void g_rsqrt_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = half(rsqrt(float(inp[gid])));\n"
"}\n"
"kernel void g_exp_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = half(exp(float(inp[gid])));\n"
"}\n"
"kernel void g_pow_scalar_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint64_t& n [[buffer(2)]], constant float& exponent [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < n) out[gid] = half(pow(float(inp[gid]), exponent));\n"
"}\n"
"kernel void g_rmsnorm_tg_f16(device const half* inp [[buffer(0)]], device const half* w [[buffer(1)]], device half* out [[buffer(2)]], constant NormParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return;\n"
"    device const half* x = inp + uint64_t(row) * p.cols; device half* y = out + uint64_t(row) * p.cols;\n"
"    float sum_sq = 0.0f; for (uint c = tid; c < p.cols; c += tgsz) { float v = float(x[c]); sum_sq += v * v; }\n"
"    sum_sq = simd_sum(sum_sq); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = sum_sq; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = rsqrt(val / float(p.cols) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) { float nv = float(x[c]) * inv; y[c] = half(p.has_w ? (nv * float(w[c])) : nv); }\n"
"}\n"
"kernel void g_layernorm_tg_f16(device const half* inp [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]], device half* out [[buffer(3)]], constant NormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return;\n"
"    device const half* x = inp + uint64_t(row) * p.cols; device half* y = out + uint64_t(row) * p.cols;\n"
"    float s = 0.0f; for (uint c = tid; c < p.cols; c += tgsz) s += float(x[c]);\n"
"    s = simd_sum(s); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = val / float(p.cols); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float mean = shared[0]; float vs = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) { float d = float(x[c]) - mean; vs += d * d; }\n"
"    vs = simd_sum(vs); if (simd_lane == 0u) shared[simd_id] = vs; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = rsqrt(val / float(p.cols) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float rstd = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) { float nv = (float(x[c]) - mean) * rstd; if (p.has_w) nv *= float(w[c]); if (p.has_b) nv += float(b[c]); y[c] = half(nv); }\n"
"}\n"
"kernel void g_batchnorm_eval_f16(device const half* inp [[buffer(0)]], device const half* scale [[buffer(1)]], device const half* shift [[buffer(2)]], device half* out [[buffer(3)]], constant uint64_t& total [[buffer(4)]], constant uint64_t& channels [[buffer(5)]], constant uint64_t& spatial [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (uint64_t(gid) < total) { uint64_t c = (uint64_t(gid) / spatial) % channels; out[gid] = half(fma(float(inp[gid]), float(scale[c]), float(shift[c]))); }\n"
"}\n"
"kernel void g_softmax_causal_tg_f16(device half* data [[buffer(0)]], constant SoftmaxParams& p [[buffer(1)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return; device half* r = data + uint64_t(row) * p.cols;\n"
"    uint sq = row % p.seq_q; uint limit = (p.is_causal && (sq + 1u) < p.cols) ? (sq + 1u) : p.cols;\n"
"    float rmax = -3.402823466e+38f; for (uint c = tid; c < limit; c += tgsz) { float v = float(r[c]); if (v > rmax) rmax = v; }\n"
"    rmax = simd_max(rmax); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = rmax; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : -3.402823466e+38f; val = simd_max(val); if (simd_lane == 0u) shared[0] = val; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gmax = shared[0]; float denom = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) { float e = (c < limit) ? exp(float(r[c]) - gmax) : 0.0f; r[c] = half(e); denom += e; }\n"
"    denom = simd_sum(denom); if (simd_lane == 0u) shared[simd_id] = denom; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = (val > 0.0f) ? (1.0f / val) : 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) r[c] = half(float(r[c]) * inv);\n"
"}\n"
"kernel void g_softmax_masked_tg_f16(device half* data [[buffer(0)]], device const half* mask_f [[buffer(1)]], device const uchar* mask_b [[buffer(2)]], constant SoftmaxMaskParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (row >= p.rows) return; device half* row_ptr = data + uint64_t(row) * p.cols;\n"
"    uint limit = (p.is_causal && (row + 1u) < p.cols) ? (row + 1u) : p.cols;\n"
"    uint64_t m_base = uint64_t(p.batch_idx) * p.ms0 + uint64_t(p.head_idx) * p.ms1 + uint64_t(row) * p.ms2;\n"
"    float rmax = -3.402823466e+38f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) {\n"
"        float val = -3.402823466e+38f;\n"
"        if (c < limit) { val = float(row_ptr[c]); uint64_t m_idx = m_base + uint64_t(c) * p.ms3; if (p.mask_is_bool) { if (mask_b[m_idx] == 0u) val = -3.402823466e+38f; } else val += float(mask_f[m_idx]); }\n"
"        row_ptr[c] = (val < -60000.0f) ? half(-65000.0f) : half(val); if (val > rmax) rmax = val;\n"
"    }\n"
"    rmax = simd_max(rmax); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = rmax; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : -3.402823466e+38f; val = simd_max(val); if (simd_lane == 0u) shared[0] = val; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float gmax = shared[0]; float denom = 0.0f;\n"
"    for (uint c = tid; c < p.cols; c += tgsz) { float cur = float(row_ptr[c]); float e = (cur <= -60000.0f) ? 0.0f : exp(cur - gmax); row_ptr[c] = half(e); denom += e; }\n"
"    denom = simd_sum(denom); if (simd_lane == 0u) shared[simd_id] = denom; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = (val > 0.0f) ? (1.0f / val) : 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float inv = shared[0];\n"
"    for (uint c = tid; c < p.cols; c += tgsz) row_ptr[c] = half(float(row_ptr[c]) * inv);\n"
"}\n"
"kernel void g_im2col_f16(device const half* inp [[buffer(0)]], device half* col [[buffer(1)]], constant Im2ColParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t hw_out = uint64_t(p.h_out) * p.w_out; uint64_t k_dim = uint64_t(p.c_in) * p.kh * p.kw; uint64_t idx = uint64_t(gid);\n"
"    if (idx >= k_dim * hw_out) return; uint64_t kr = idx / hw_out; uint64_t hw = idx - kr * hw_out;\n"
"    uint oh = uint(hw / p.w_out); uint ow = uint(hw - uint64_t(oh) * p.w_out); uint kx = uint(kr % p.kw); uint64_t tmp = kr / p.kw; uint ky = uint(tmp % p.kh); uint ic = uint(tmp / p.kh);\n"
"    int ih = int(oh) * p.sh - p.ph + int(ky) * p.dh; int iw = int(ow) * p.sw - p.pw + int(kx) * p.dw;\n"
"    col[idx] = (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) ? inp[(uint64_t(ic) * p.h_in + uint(ih)) * p.w_in + uint(iw)] : half(0);\n"
"}\n"
"kernel void g_max_pool2d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant PoolParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t t = idx; uint ow = uint(t % p.w_out); t /= p.w_out; uint oh = uint(t % p.h_out); t /= p.h_out; uint c = uint(t % p.channels); uint n = uint(t / p.channels);\n"
"    float best = -65504.0f; uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in;\n"
"    for (uint ky = 0u; ky < p.kh; ++ky) { int ih = int(oh * p.sh + ky) - int(p.ph); if (ih < 0 || ih >= int(p.h_in)) continue;\n"
"        for (uint kx = 0u; kx < p.kw; ++kx) { int iw = int(ow * p.sw + kx) - int(p.pw); if (iw < 0 || iw >= int(p.w_in)) continue; float v = float(inp[base + uint64_t(ih) * p.w_in + uint(iw)]); if (v > best) best = v; } }\n"
"    out[idx] = half(best);\n"
"}\n"
"kernel void g_avg_pool2d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant PoolParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t t = idx; uint ow = uint(t % p.w_out); t /= p.w_out; uint oh = uint(t % p.h_out); t /= p.h_out; uint c = uint(t % p.channels); uint n = uint(t / p.channels);\n"
"    uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in; float sum = 0.0f; uint count = 0u;\n"
"    for (uint ky = 0u; ky < p.kh; ++ky) { int ih = int(oh * p.sh + ky) - int(p.ph); for (uint kx = 0u; kx < p.kw; ++kx) { int iw = int(ow * p.sw + kx) - int(p.pw); if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) sum += float(inp[base + uint64_t(ih) * p.w_in + uint(iw)]); count += 1u; } }\n"
"    out[idx] = half(count > 0u ? (sum / float(count)) : 0.0f);\n"
"}\n"
"kernel void g_adaptive_avg_pool2d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant ResizeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t t = idx; uint ow = uint(t % p.w_out); t /= p.w_out; uint oh = uint(t % p.h_out); t /= p.h_out; uint c = uint(t % p.channels); uint n = uint(t / p.channels);\n"
"    uint ih0 = (oh * p.h_in) / p.h_out; uint ih1 = ((oh + 1u) * p.h_in + p.h_out - 1u) / p.h_out; uint iw0 = (ow * p.w_in) / p.w_out; uint iw1 = ((ow + 1u) * p.w_in + p.w_out - 1u) / p.w_out;\n"
"    uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in; float sum = 0.0f; uint count = 0u;\n"
"    for (uint ih = ih0; ih < ih1; ++ih) for (uint iw = iw0; iw < iw1; ++iw) { sum += float(inp[base + uint64_t(ih) * p.w_in + iw]); count += 1u; }\n"
"    out[idx] = half(count > 0u ? (sum / float(count)) : 0.0f);\n"
"}\n"
"kernel void g_upsample_nearest2d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant ResizeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t t = idx; uint ow = uint(t % p.w_out); t /= p.w_out; uint oh = uint(t % p.h_out); t /= p.h_out; uint c = uint(t % p.channels); uint n = uint(t / p.channels);\n"
"    uint ih = min(uint(uint64_t(oh) * p.h_in / p.h_out), p.h_in - 1u); uint iw = min(uint(uint64_t(ow) * p.w_in / p.w_out), p.w_in - 1u);\n"
"    out[idx] = inp[(uint64_t(n) * p.channels + c) * p.h_in * p.w_in + uint64_t(ih) * p.w_in + iw];\n"
"}\n"
"kernel void g_upsample_bilinear2d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant ResizeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.channels * p.h_out * p.w_out; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t t = idx; uint ow = uint(t % p.w_out); t /= p.w_out; uint oh = uint(t % p.h_out); t /= p.h_out; uint c = uint(t % p.channels); uint n = uint(t / p.channels);\n"
"    float h_real = p.align_corners ? ((p.h_out > 1u) ? (float(oh) * float(p.h_in - 1u) / float(p.h_out - 1u)) : 0.0f) : max(0.0f, (float(p.h_in) / float(p.h_out)) * (float(oh) + 0.5f) - 0.5f);\n"
"    float w_real = p.align_corners ? ((p.w_out > 1u) ? (float(ow) * float(p.w_in - 1u) / float(p.w_out - 1u)) : 0.0f) : max(0.0f, (float(p.w_in) / float(p.w_out)) * (float(ow) + 0.5f) - 0.5f);\n"
"    int h0 = max(0, int(floor(h_real))); int w0 = max(0, int(floor(w_real))); int h1 = min(h0 + 1, int(p.h_in) - 1); int w1 = min(w0 + 1, int(p.w_in) - 1);\n"
"    float lh = max(0.0f, h_real - float(h0)); float lw = max(0.0f, w_real - float(w0)); uint64_t base = (uint64_t(n) * p.channels + c) * p.h_in * p.w_in;\n"
"    float v00 = float(inp[base + uint64_t(h0) * p.w_in + uint(w0)]); float v01 = float(inp[base + uint64_t(h0) * p.w_in + uint(w1)]);\n"
"    float v10 = float(inp[base + uint64_t(h1) * p.w_in + uint(w0)]); float v11 = float(inp[base + uint64_t(h1) * p.w_in + uint(w1)]);\n"
"    float top = v00 + lw * (v01 - v00); float bot = v10 + lw * (v11 - v10); out[idx] = half(top + lh * (bot - top));\n"
"}\n"
"kernel void g_group_norm_tg_f16(device const half* inp [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]], device half* out [[buffer(3)]], constant GroupNormParams& p [[buffer(4)]], uint bg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (bg >= p.batch * p.groups) return; uint n = bg / p.groups; uint g = bg - n * p.groups; uint c_per_g = p.channels / p.groups; uint elems = c_per_g * p.spatial;\n"
"    device const half* x = inp + (uint64_t(n) * p.channels + uint64_t(g) * c_per_g) * p.spatial; device half* y = out + (uint64_t(n) * p.channels + uint64_t(g) * c_per_g) * p.spatial;\n"
"    float s = 0.0f; for (uint i = tid; i < elems; i += tgsz) s += float(x[i]); s = simd_sum(s); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = val / float(elems); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float mean = shared[0]; float vs = 0.0f;\n"
"    for (uint i = tid; i < elems; i += tgsz) { float diff = float(x[i]) - mean; vs += diff * diff; } vs = simd_sum(vs);\n"
"    if (simd_lane == 0u) shared[simd_id] = vs; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) shared[0] = rsqrt(val / float(elems) + p.eps); }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup); float rstd = shared[0];\n"
"    for (uint i = tid; i < elems; i += tgsz) { uint c = g * c_per_g + (i / p.spatial); float nv = (float(x[i]) - mean) * rstd; if (p.has_w) nv *= float(w[c]); if (p.has_b) nv += float(b[c]); y[i] = half(nv); }\n"
"}\n"
"kernel void g_mean_spatial_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint& bc_count [[buffer(2)]], constant uint& spatial [[buffer(3)]], uint bc [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (bc >= bc_count) return; device const half* src = inp + uint64_t(bc) * spatial; float s = 0.0f;\n"
"    for (uint i = tid; i < spatial; i += tgsz) s += float(src[i]); s = simd_sum(s); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) out[bc] = half(val / float(spatial)); }\n"
"}\n"
"kernel void g_sum_last_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant uint& rows [[buffer(2)]], constant uint& cols [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint num_simd [[simdgroups_per_threadgroup]]) {\n"
"    if (r >= rows) return; device const half* src = inp + uint64_t(r) * cols; float s = 0.0f;\n"
"    for (uint c = tid; c < cols; c += tgsz) s += float(src[c]); s = simd_sum(s); threadgroup float shared[32];\n"
"    if (simd_lane == 0u) shared[simd_id] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id == 0u) { float val = (simd_lane < num_simd) ? shared[simd_lane] : 0.0f; val = simd_sum(val); if (simd_lane == 0u) out[r] = half(val); }\n"
"}\n"
"kernel void g_reduce_axis_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant ReduceAxisParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = p.outer * p.inner; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t o_idx = idx / p.inner; uint64_t in_off = idx - o_idx * p.inner; uint64_t base = o_idx * p.axis_len * p.inner + in_off; float acc = 0.0f;\n"
"    for (uint64_t a = 0u; a < p.axis_len; ++a) acc += float(inp[base + a * p.inner]); out[idx] = half(p.is_mean ? (acc / float(p.axis_len)) : acc);\n"
"}\n"
"kernel void g_permute_4d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant PermuteParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid); if (idx >= p.total) return; uint t = gid;\n"
"    uint i3 = t % p.od3; t /= p.od3; uint i2 = t % p.od2; t /= p.od2; uint i1 = t % p.od1; uint i0 = t / p.od1;\n"
"    out[idx] = inp[uint64_t(i0) * p.is0 + uint64_t(i1) * p.is1 + uint64_t(i2) * p.is2 + uint64_t(i3) * p.is3];\n"
"}\n"
"kernel void g_permute5d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant Permute5Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid); if (idx >= p.total) return; uint t = gid;\n"
"    uint i4 = t % p.od4; t /= p.od4; uint i3 = t % p.od3; t /= p.od3; uint i2 = t % p.od2; t /= p.od2; uint i1 = t % p.od1; uint i0 = t / p.od1;\n"
"    out[idx] = inp[uint64_t(i0) * p.is0 + uint64_t(i1) * p.is1 + uint64_t(i2) * p.is2 + uint64_t(i3) * p.is3 + uint64_t(i4) * p.is4];\n"
"}\n"
"kernel void g_slice_last_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant SliceParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid); if (idx < p.rows * p.out_cols) { uint64_t r = idx / p.out_cols; uint64_t c = idx - r * p.out_cols; out[idx] = inp[r * p.in_cols + p.start + c]; }\n"
"}\n"
"kernel void g_slice_3d_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant Slice3Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = p.outer * p.out_dim * p.inner; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t in_off = idx % p.inner; uint64_t tmp = idx / p.inner; uint64_t od = tmp % p.out_dim; uint64_t o_idx = tmp / p.out_dim;\n"
"    out[idx] = inp[(o_idx * p.in_dim + p.start + od * p.step) * p.inner + in_off];\n"
"}\n"
"kernel void g_select_dim1_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant SelectParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t idx = uint64_t(gid); if (idx < p.d0 * p.d2) { uint64_t i0 = idx / p.d2; uint64_t i2 = idx - i0 * p.d2; out[idx] = inp[(i0 * p.d1 + p.sel_idx) * p.d2 + i2]; }\n"
"}\n"
"kernel void g_cat2_last_f16(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], device half* out [[buffer(2)]], constant Cat2Params& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t out_cols = p.cols_a + p.cols_b; uint64_t idx = uint64_t(gid); if (idx < p.rows * out_cols) { uint64_t r = idx / out_cols; uint64_t c = idx - r * out_cols; out[idx] = (c < p.cols_a) ? a[r * p.cols_a + c] : b[r * p.cols_b + (c - p.cols_a)]; }\n"
"}\n"
"kernel void g_copy_strided_3d_f16(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]], constant CopyStrided3Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = p.outer * p.src_dim * p.inner; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t in_off = idx % p.inner; uint64_t tmp = idx / p.inner; uint64_t sd = tmp % p.src_dim; uint64_t o_idx = tmp / p.src_dim;\n"
"    dst[(o_idx * p.dst_dim + p.dst_offset + sd) * p.inner + in_off] = src[idx];\n"
"}\n"
"kernel void g_expand_kv_gqa_f16(device const half* inp [[buffer(0)]], device half* out [[buffer(1)]], constant GqaParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t total = uint64_t(p.batch) * p.kv_heads * p.rep * p.seq * p.dim; uint64_t idx = uint64_t(gid); if (idx >= total) return;\n"
"    uint64_t t = idx; uint d = uint(t % p.dim); t /= p.dim; uint s = uint(t % p.seq); t /= p.seq; t /= p.rep; uint kh = uint(t % p.kv_heads); uint b = uint(t / p.kv_heads);\n"
"    out[idx] = inp[((uint64_t(b) * p.kv_heads + kh) * p.seq + s) * p.dim + d];\n"
"}\n"
"kernel void g_where_f16(device const uchar* cond [[buffer(0)]], device const half* a [[buffer(1)]], device const half* b [[buffer(2)]], device half* out [[buffer(3)]], constant WhereParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint64_t i = uint64_t(gid); if (i < p.n) { uchar flag = cond[p.c_len == p.n ? i : (i % p.c_len)]; out[i] = flag ? a[p.a_len == p.n ? i : (i % p.a_len)] : b[p.b_len == p.n ? i : (i % p.b_len)]; }\n"
"}\n";

static id<MTLLibrary> g_graph_lib = nil;
static id<MTLComputePipelineState> g_gpso_f32_to_f16 = nil;
static id<MTLComputePipelineState> g_gpso_f16_to_f32 = nil;
static id<MTLComputePipelineState> g_gpso_copy = nil;
static id<MTLComputePipelineState> g_gpso_embedding = nil;
static id<MTLComputePipelineState> g_gpso_bin = nil;
static id<MTLComputePipelineState> g_gpso_bcast_bin = nil;
static id<MTLComputePipelineState> g_gpso_scalar = nil;
static id<MTLComputePipelineState> g_gpso_add_bias = nil;
static id<MTLComputePipelineState> g_gpso_relu = nil;
static id<MTLComputePipelineState> g_gpso_silu = nil;
static id<MTLComputePipelineState> g_gpso_gelu_erf = nil;
static id<MTLComputePipelineState> g_gpso_gelu_tanh = nil;
static id<MTLComputePipelineState> g_gpso_neg = nil;
static id<MTLComputePipelineState> g_gpso_sqrt = nil;
static id<MTLComputePipelineState> g_gpso_rmsnorm = nil;
static id<MTLComputePipelineState> g_gpso_layernorm = nil;
static id<MTLComputePipelineState> g_gpso_batchnorm = nil;
static id<MTLComputePipelineState> g_gpso_softmax = nil;
static id<MTLComputePipelineState> g_gpso_im2col = nil;
static id<MTLComputePipelineState> g_gpso_maxpool2d = nil;
static id<MTLComputePipelineState> g_gpso_mean_spatial = nil;
static id<MTLComputePipelineState> g_gpso_sum_last = nil;
static id<MTLComputePipelineState> g_gpso_permute4d = nil;
static id<MTLComputePipelineState> g_gpso_slice_last = nil;
static id<MTLComputePipelineState> g_gpso_select_dim1 = nil;
static id<MTLComputePipelineState> g_gpso_cat2_last = nil;
static id<MTLComputePipelineState> g_gpso_expand_gqa = nil;
static id<MTLComputePipelineState> g_gpso_add_row_bias = nil;
static id<MTLComputePipelineState> g_gpso_sigmoid = nil;
static id<MTLComputePipelineState> g_gpso_tanh = nil;
static id<MTLComputePipelineState> g_gpso_rsqrt = nil;
static id<MTLComputePipelineState> g_gpso_exp = nil;
static id<MTLComputePipelineState> g_gpso_pow_scalar = nil;
static id<MTLComputePipelineState> g_gpso_permute5d = nil;
static id<MTLComputePipelineState> g_gpso_slice3d = nil;
static id<MTLComputePipelineState> g_gpso_copy_strided3d = nil;
static id<MTLComputePipelineState> g_gpso_reduce_axis = nil;
static id<MTLComputePipelineState> g_gpso_softmax_masked = nil;
static id<MTLComputePipelineState> g_gpso_avg_pool2d = nil;
static id<MTLComputePipelineState> g_gpso_adaptive_avg_pool2d = nil;
static id<MTLComputePipelineState> g_gpso_upsample_nearest2d = nil;
static id<MTLComputePipelineState> g_gpso_upsample_bilinear2d = nil;
static id<MTLComputePipelineState> g_gpso_group_norm = nil;
static id<MTLComputePipelineState> g_gpso_where = nil;
static id<MTLComputePipelineState> g_gpso_sdpa_flash = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_relu = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_gelu_erf = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_gelu_tanh = nil;
static id<MTLComputePipelineState> g_gpso_silu_mul = nil;
static id<MTLComputePipelineState> g_gpso_copy_f16 = nil;
static id<MTLComputePipelineState> g_gpso_embedding_f16 = nil;
static id<MTLComputePipelineState> g_gpso_bin_f16 = nil;
static id<MTLComputePipelineState> g_gpso_bcast_bin_f16 = nil;
static id<MTLComputePipelineState> g_gpso_scalar_f16 = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_f16 = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_relu_f16 = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_gelu_erf_f16 = nil;
static id<MTLComputePipelineState> g_gpso_add_bias_gelu_tanh_f16 = nil;
static id<MTLComputePipelineState> g_gpso_silu_mul_f16 = nil;
static id<MTLComputePipelineState> g_gpso_relu_f16 = nil;
static id<MTLComputePipelineState> g_gpso_silu_f16 = nil;
static id<MTLComputePipelineState> g_gpso_gelu_erf_f16 = nil;
static id<MTLComputePipelineState> g_gpso_gelu_tanh_f16 = nil;
static id<MTLComputePipelineState> g_gpso_neg_f16 = nil;
static id<MTLComputePipelineState> g_gpso_sqrt_f16 = nil;
static id<MTLComputePipelineState> g_gpso_rmsnorm_f16 = nil;
static id<MTLComputePipelineState> g_gpso_layernorm_f16 = nil;
static id<MTLComputePipelineState> g_gpso_batchnorm_f16 = nil;
static id<MTLComputePipelineState> g_gpso_softmax_f16 = nil;
static id<MTLComputePipelineState> g_gpso_im2col_f16 = nil;
static id<MTLComputePipelineState> g_gpso_maxpool2d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_mean_spatial_f16 = nil;
static id<MTLComputePipelineState> g_gpso_sum_last_f16 = nil;
static id<MTLComputePipelineState> g_gpso_permute4d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_slice_last_f16 = nil;
static id<MTLComputePipelineState> g_gpso_select_dim1_f16 = nil;
static id<MTLComputePipelineState> g_gpso_cat2_last_f16 = nil;
static id<MTLComputePipelineState> g_gpso_expand_gqa_f16 = nil;
static id<MTLComputePipelineState> g_gpso_add_row_bias_f16 = nil;
static id<MTLComputePipelineState> g_gpso_sigmoid_f16 = nil;
static id<MTLComputePipelineState> g_gpso_tanh_f16 = nil;
static id<MTLComputePipelineState> g_gpso_rsqrt_f16 = nil;
static id<MTLComputePipelineState> g_gpso_exp_f16 = nil;
static id<MTLComputePipelineState> g_gpso_pow_scalar_f16 = nil;
static id<MTLComputePipelineState> g_gpso_permute5d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_slice3d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_copy_strided3d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_reduce_axis_f16 = nil;
static id<MTLComputePipelineState> g_gpso_softmax_masked_f16 = nil;
static id<MTLComputePipelineState> g_gpso_avg_pool2d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_adaptive_avg_pool2d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_upsample_nearest2d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_upsample_bilinear2d_f16 = nil;
static id<MTLComputePipelineState> g_gpso_group_norm_f16 = nil;
static id<MTLComputePipelineState> g_gpso_where_f16 = nil;

static id<MTLComputePipelineState> build_graph_pso(NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [g_graph_lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "marrow_mg: missing MSL fn %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "marrow_mg: PSO compile failed for %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

static int32_t marrow_mg_init_graph_lib(void) {
    int32_t rc = marrow_metal_init();
    if (rc != 0) return rc;
    if (g_graph_lib && g_gpso_expand_gqa) return 0;
    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    g_graph_lib = [g_device newLibraryWithSource:kMarrowGraphMslSource options:opts error:&err];
    if (!g_graph_lib) {
        fprintf(stderr, "marrow_mg: MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        return -3;
    }
    g_gpso_f32_to_f16 = build_graph_pso(@"g_f32_to_f16");
    g_gpso_f16_to_f32 = build_graph_pso(@"g_f16_to_f32");
    g_gpso_copy = build_graph_pso(@"g_copy_f32");
    g_gpso_embedding = build_graph_pso(@"g_embedding_f32");
    g_gpso_bin = build_graph_pso(@"g_bin_f32");
    g_gpso_bcast_bin = build_graph_pso(@"g_broadcast_bin_f32");
    g_gpso_scalar = build_graph_pso(@"g_scalar_f32");
    g_gpso_add_bias = build_graph_pso(@"g_add_bias_f32");
    g_gpso_relu = build_graph_pso(@"g_relu_f32");
    g_gpso_silu = build_graph_pso(@"g_silu_f32");
    g_gpso_gelu_erf = build_graph_pso(@"g_gelu_erf_f32");
    g_gpso_gelu_tanh = build_graph_pso(@"g_gelu_tanh_f32");
    g_gpso_neg = build_graph_pso(@"g_neg_f32");
    g_gpso_sqrt = build_graph_pso(@"g_sqrt_f32");
    g_gpso_rmsnorm = build_graph_pso(@"g_rmsnorm_tg_f32");
    g_gpso_layernorm = build_graph_pso(@"g_layernorm_tg_f32");
    g_gpso_batchnorm = build_graph_pso(@"g_batchnorm_eval_f32");
    g_gpso_softmax = build_graph_pso(@"g_softmax_causal_tg_f32");
    g_gpso_im2col = build_graph_pso(@"g_im2col_f32");
    g_gpso_maxpool2d = build_graph_pso(@"g_max_pool2d_f32");
    g_gpso_mean_spatial = build_graph_pso(@"g_mean_spatial_f32");
    g_gpso_sum_last = build_graph_pso(@"g_sum_last_f32");
    g_gpso_permute4d = build_graph_pso(@"g_permute_4d_f32");
    g_gpso_slice_last = build_graph_pso(@"g_slice_last_f32");
    g_gpso_select_dim1 = build_graph_pso(@"g_select_dim1_f32");
    g_gpso_cat2_last = build_graph_pso(@"g_cat2_last_f32");
    g_gpso_expand_gqa = build_graph_pso(@"g_expand_kv_gqa_f32");
    g_gpso_add_row_bias = build_graph_pso(@"g_add_row_bias_f32");
    g_gpso_sigmoid = build_graph_pso(@"g_sigmoid_f32");
    g_gpso_tanh = build_graph_pso(@"g_tanh_f32");
    g_gpso_rsqrt = build_graph_pso(@"g_rsqrt_f32");
    g_gpso_exp = build_graph_pso(@"g_exp_f32");
    g_gpso_pow_scalar = build_graph_pso(@"g_pow_scalar_f32");
    g_gpso_permute5d = build_graph_pso(@"g_permute5d_f32");
    g_gpso_slice3d = build_graph_pso(@"g_slice_3d_f32");
    g_gpso_copy_strided3d = build_graph_pso(@"g_copy_strided_3d_f32");
    g_gpso_reduce_axis = build_graph_pso(@"g_reduce_axis_f32");
    g_gpso_softmax_masked = build_graph_pso(@"g_softmax_masked_tg_f32");
    g_gpso_avg_pool2d = build_graph_pso(@"g_avg_pool2d_f32");
    g_gpso_adaptive_avg_pool2d = build_graph_pso(@"g_adaptive_avg_pool2d_f32");
    g_gpso_upsample_nearest2d = build_graph_pso(@"g_upsample_nearest2d_f32");
    g_gpso_upsample_bilinear2d = build_graph_pso(@"g_upsample_bilinear2d_f32");
    g_gpso_group_norm = build_graph_pso(@"g_group_norm_tg_f32");
    g_gpso_where = build_graph_pso(@"g_where_f32");
    g_gpso_sdpa_flash = build_graph_pso(@"g_sdpa_flash_f32");
    g_gpso_add_bias_relu = build_graph_pso(@"g_add_bias_relu_f32");
    g_gpso_add_bias_gelu_erf = build_graph_pso(@"g_add_bias_gelu_erf_f32");
    g_gpso_add_bias_gelu_tanh = build_graph_pso(@"g_add_bias_gelu_tanh_f32");
    g_gpso_silu_mul = build_graph_pso(@"g_silu_mul_f32");
    g_gpso_copy_f16 = build_graph_pso(@"g_copy_f16");
    g_gpso_embedding_f16 = build_graph_pso(@"g_embedding_f16");
    g_gpso_bin_f16 = build_graph_pso(@"g_bin_f16");
    g_gpso_bcast_bin_f16 = build_graph_pso(@"g_broadcast_bin_f16");
    g_gpso_scalar_f16 = build_graph_pso(@"g_scalar_f16");
    g_gpso_add_bias_f16 = build_graph_pso(@"g_add_bias_f16");
    g_gpso_add_bias_relu_f16 = build_graph_pso(@"g_add_bias_relu_f16");
    g_gpso_add_bias_gelu_erf_f16 = build_graph_pso(@"g_add_bias_gelu_erf_f16");
    g_gpso_add_bias_gelu_tanh_f16 = build_graph_pso(@"g_add_bias_gelu_tanh_f16");
    g_gpso_silu_mul_f16 = build_graph_pso(@"g_silu_mul_f16");
    g_gpso_relu_f16 = build_graph_pso(@"g_relu_f16");
    g_gpso_silu_f16 = build_graph_pso(@"g_silu_f16");
    g_gpso_gelu_erf_f16 = build_graph_pso(@"g_gelu_erf_f16");
    g_gpso_gelu_tanh_f16 = build_graph_pso(@"g_gelu_tanh_f16");
    g_gpso_neg_f16 = build_graph_pso(@"g_neg_f16");
    g_gpso_sqrt_f16 = build_graph_pso(@"g_sqrt_f16");
    g_gpso_rmsnorm_f16 = build_graph_pso(@"g_rmsnorm_tg_f16");
    g_gpso_layernorm_f16 = build_graph_pso(@"g_layernorm_tg_f16");
    g_gpso_batchnorm_f16 = build_graph_pso(@"g_batchnorm_eval_f16");
    g_gpso_softmax_f16 = build_graph_pso(@"g_softmax_causal_tg_f16");
    g_gpso_im2col_f16 = build_graph_pso(@"g_im2col_f16");
    g_gpso_maxpool2d_f16 = build_graph_pso(@"g_max_pool2d_f16");
    g_gpso_mean_spatial_f16 = build_graph_pso(@"g_mean_spatial_f16");
    g_gpso_sum_last_f16 = build_graph_pso(@"g_sum_last_f16");
    g_gpso_permute4d_f16 = build_graph_pso(@"g_permute_4d_f16");
    g_gpso_slice_last_f16 = build_graph_pso(@"g_slice_last_f16");
    g_gpso_select_dim1_f16 = build_graph_pso(@"g_select_dim1_f16");
    g_gpso_cat2_last_f16 = build_graph_pso(@"g_cat2_last_f16");
    g_gpso_expand_gqa_f16 = build_graph_pso(@"g_expand_kv_gqa_f16");
    g_gpso_add_row_bias_f16 = build_graph_pso(@"g_add_row_bias_f16");
    g_gpso_sigmoid_f16 = build_graph_pso(@"g_sigmoid_f16");
    g_gpso_tanh_f16 = build_graph_pso(@"g_tanh_f16");
    g_gpso_rsqrt_f16 = build_graph_pso(@"g_rsqrt_f16");
    g_gpso_exp_f16 = build_graph_pso(@"g_exp_f16");
    g_gpso_pow_scalar_f16 = build_graph_pso(@"g_pow_scalar_f16");
    g_gpso_permute5d_f16 = build_graph_pso(@"g_permute5d_f16");
    g_gpso_slice3d_f16 = build_graph_pso(@"g_slice_3d_f16");
    g_gpso_copy_strided3d_f16 = build_graph_pso(@"g_copy_strided_3d_f16");
    g_gpso_reduce_axis_f16 = build_graph_pso(@"g_reduce_axis_f16");
    g_gpso_softmax_masked_f16 = build_graph_pso(@"g_softmax_masked_tg_f16");
    g_gpso_avg_pool2d_f16 = build_graph_pso(@"g_avg_pool2d_f16");
    g_gpso_adaptive_avg_pool2d_f16 = build_graph_pso(@"g_adaptive_avg_pool2d_f16");
    g_gpso_upsample_nearest2d_f16 = build_graph_pso(@"g_upsample_nearest2d_f16");
    g_gpso_upsample_bilinear2d_f16 = build_graph_pso(@"g_upsample_bilinear2d_f16");
    g_gpso_group_norm_f16 = build_graph_pso(@"g_group_norm_tg_f16");
    g_gpso_where_f16 = build_graph_pso(@"g_where_f16");
    if (!g_gpso_copy_f16 || !g_gpso_rmsnorm_f16 || !g_gpso_layernorm_f16 || !g_gpso_softmax_f16 ||
        !g_gpso_silu_mul_f16 || !g_gpso_add_bias_gelu_erf_f16 || !g_gpso_where_f16) {
        return -5;
    }
    if (!g_gpso_f32_to_f16 || !g_gpso_f16_to_f32 || !g_gpso_copy || !g_gpso_embedding ||
        !g_gpso_bin || !g_gpso_bcast_bin || !g_gpso_scalar || !g_gpso_add_bias ||
        !g_gpso_relu || !g_gpso_silu || !g_gpso_gelu_erf || !g_gpso_gelu_tanh ||
        !g_gpso_neg || !g_gpso_sqrt || !g_gpso_rmsnorm || !g_gpso_layernorm ||
        !g_gpso_batchnorm || !g_gpso_softmax || !g_gpso_im2col || !g_gpso_maxpool2d ||
        !g_gpso_mean_spatial || !g_gpso_sum_last || !g_gpso_permute4d || !g_gpso_slice_last ||
        !g_gpso_select_dim1 || !g_gpso_cat2_last || !g_gpso_expand_gqa || !g_gpso_add_row_bias ||
        !g_gpso_sigmoid || !g_gpso_tanh || !g_gpso_rsqrt || !g_gpso_exp || !g_gpso_pow_scalar ||
        !g_gpso_permute5d || !g_gpso_slice3d || !g_gpso_copy_strided3d || !g_gpso_reduce_axis ||
        !g_gpso_softmax_masked || !g_gpso_avg_pool2d || !g_gpso_adaptive_avg_pool2d ||
        !g_gpso_upsample_nearest2d || !g_gpso_upsample_bilinear2d || !g_gpso_group_norm || !g_gpso_where || !g_gpso_sdpa_flash) {
        return -4;
    }
    return 0;
}

static inline uint64_t mmg_pack(uint32_t buf_idx, uint64_t offset) {
    return ((uint64_t)buf_idx << 36) | (offset & 0xFFFFFFFFFULL);
}

static inline uint32_t mmg_buf_idx(uint64_t handle) {
    return (uint32_t)(handle >> 36);
}

static inline NSUInteger mmg_buf_off(uint64_t handle) {
    return (NSUInteger)(handle & 0xFFFFFFFFFULL);
}

typedef struct {
    int32_t kind;
    int32_t trans_a;
    int32_t trans_b;
    int32_t use_f16;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
    uint64_t p4;
    uint64_t p5;
    uint64_t u[12];
    int32_t i[8];
    float f[2];
    void *mps_mm;     /* retained MPSMatrixMultiplication */
    void *mps_mm2;    /* retained MPSMatrixMultiplication for SDPA P@V */
    void *mps_ma;     /* retained MPSMatrix */
    void *mps_mb;     /* retained MPSMatrix */
    void *mps_mc;     /* retained MPSMatrix */
    void *mps_da;     /* retained MPSMatrixDescriptor (for SDPA per-head offset) */
    void *mps_db;
    void *mps_dc;
    void *mps_da2;
    void *mps_db2;
    void *mps_dc2;
    void *mps_exec;   /* retained MPSGraphExecutable (Stage M3 Conv2D/SDPA) */
} MmgOp;

typedef struct {
    int32_t dtype_mode; /* 0=F32, 1=FP16 */
    void *bufs;         /* retained NSMutableArray<id<MTLBuffer>>* */
    uint8_t *buf_is_f32;
    size_t buf_is_f32_cap;
    uint64_t arena_handle;
    uint64_t scratch_handle;
    size_t max_a16_bytes;
    size_t max_c16_bytes;
    void *buf_tmp_a16;  /* retained id<MTLBuffer> */
    void *buf_tmp_c16;  /* retained id<MTLBuffer> */
    MmgOp *ops;
    size_t op_count;
    size_t op_cap;
    int32_t has_mps_graph;
    void *mps_objs;     /* retained NSMutableArray* keeping MPS objects alive */
} MarrowMetalGraph;

static id<MTLBuffer> mmg_get_buf(MarrowMetalGraph *g, uint64_t ptr) {
    uint32_t idx = mmg_buf_idx(ptr);
    if (idx == 0) return nil;
    NSMutableArray<id<MTLBuffer>> *arr = (__bridge NSMutableArray<id<MTLBuffer>> *)g->bufs;
    if ((NSUInteger)idx >= [arr count]) return nil;
    return arr[idx];
}

static MmgOp *mmg_push_op(MarrowMetalGraph *g, int32_t kind) {
    if (g->op_count == g->op_cap) {
        size_t ncap = g->op_cap ? g->op_cap * 2 : 128;
        MmgOp *np = (MmgOp *)realloc(g->ops, ncap * sizeof(MmgOp));
        if (!np) return NULL;
        g->ops = np;
        g->op_cap = ncap;
    }
    MmgOp *op = &g->ops[g->op_count++];
    memset(op, 0, sizeof(MmgOp));
    op->kind = kind;
    return op;
}

static uint64_t mmg_register_buf_typed(MarrowMetalGraph *g, id<MTLBuffer> buf, uint8_t is_f32) {
    NSMutableArray<id<MTLBuffer>> *arr = (__bridge NSMutableArray<id<MTLBuffer>> *)g->bufs;
    uint32_t idx = (uint32_t)[arr count];
    [arr addObject:buf];
    if ((size_t)idx >= g->buf_is_f32_cap) {
        size_t ncap = g->buf_is_f32_cap ? g->buf_is_f32_cap * 2u : 64u;
        while (ncap <= (size_t)idx) ncap *= 2u;
        uint8_t *nf = (uint8_t *)realloc(g->buf_is_f32, ncap);
        if (nf) {
            if (ncap > g->buf_is_f32_cap) {
                memset(nf + g->buf_is_f32_cap, 0, ncap - g->buf_is_f32_cap);
            }
            g->buf_is_f32 = nf;
            g->buf_is_f32_cap = ncap;
        }
    }
    if (g->buf_is_f32 && (size_t)idx < g->buf_is_f32_cap) {
        g->buf_is_f32[idx] = is_f32;
    }
    return mmg_pack(idx, 0);
}

static int32_t mmg_is_buf_f32(MarrowMetalGraph *g, uint64_t ptr) {
    uint32_t idx = mmg_buf_idx(ptr);
    if (!g || !g->buf_is_f32 || (size_t)idx >= g->buf_is_f32_cap) return 0;
    return g->buf_is_f32[idx] ? 1 : 0;
}

static void mmg_keep_obj(MarrowMetalGraph *g, id obj) {
    if (!obj) return;
    NSMutableArray *keep = (__bridge NSMutableArray *)g->mps_objs;
    [keep addObject:obj];
}

int32_t marrow_mg_create(int32_t dtype_mode, uint64_t arena_bytes, uint64_t scratch_bytes, uint64_t *out_handle) {
    @autoreleasepool {
        int32_t rc = marrow_mg_init_graph_lib();
        if (rc != 0) return rc;
        MarrowMetalGraph *g = (MarrowMetalGraph *)calloc(1, sizeof(MarrowMetalGraph));
        if (!g) return -10;
        g->dtype_mode = dtype_mode;
        NSMutableArray *bufs = [[NSMutableArray alloc] init];
        /* Index 0 is sentinel NULL buffer */
        id<MTLBuffer> sentinel = [g_device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        NSUInteger ab = arena_bytes > 256u ? (NSUInteger)arena_bytes : 256u;
        NSUInteger sb = scratch_bytes > 256u ? (NSUInteger)scratch_bytes : 256u;
        id<MTLBuffer> b_arena = [g_device newBufferWithLength:ab options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_scratch = [g_device newBufferWithLength:sb options:MTLResourceStorageModeShared];
        if (!bufs || !sentinel || !b_arena || !b_scratch) { free(g); return -11; }
        [bufs addObject:sentinel];
        [bufs addObject:b_arena];
        [bufs addObject:b_scratch];
        g->arena_handle = mmg_pack(1, 0);
        g->scratch_handle = mmg_pack(2, 0);
        g->bufs = (__bridge_retained void *)bufs;
        NSMutableArray *keep = [[NSMutableArray alloc] init];
        if (!keep) {
            id _b = (__bridge_transfer id)g->bufs; (void)_b;
            free(g);
            return -12;
        }
        g->mps_objs = (__bridge_retained void *)keep;
        *out_handle = (uint64_t)(uintptr_t)g;
        return 0;
    }
}

void marrow_mg_destroy(uint64_t handle) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return;
        free(g->ops);
        free(g->buf_is_f32);
        if (g->buf_tmp_a16) { id _a = (__bridge_transfer id)g->buf_tmp_a16; (void)_a; }
        if (g->buf_tmp_c16) { id _c = (__bridge_transfer id)g->buf_tmp_c16; (void)_c; }
        if (g->mps_objs) { id _k = (__bridge_transfer id)g->mps_objs; (void)_k; }
        if (g->bufs) { id _b = (__bridge_transfer id)g->bufs; (void)_b; }
        free(g);
    }
}

uint64_t marrow_mg_arena_ptr(uint64_t handle, uint64_t offset) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    return mmg_pack(mmg_buf_idx(g->arena_handle), offset);
}

uint64_t marrow_mg_scratch_ptr(uint64_t handle, uint64_t offset) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    return mmg_pack(mmg_buf_idx(g->scratch_handle), offset);
}

int32_t marrow_mg_upload_f32(uint64_t handle, const float *src, uint64_t numel, uint64_t *out_ptr) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        NSUInteger bytes = (NSUInteger)(numel > 0 ? numel : 1) * sizeof(float);
        id<MTLBuffer> buf = (numel > 0 && src)
            ? [g_device newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared]
            : [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return -1;
        *out_ptr = mmg_register_buf_typed(g, buf, 1);
        return 0;
    }
}

int32_t marrow_mg_upload_f16_from_f32(uint64_t handle, const float *src, uint64_t numel, uint64_t *out_ptr) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        NSUInteger n = (NSUInteger)(numel > 0 ? numel : 1);
        id<MTLBuffer> buf = [g_device newBufferWithLength:n * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        if (!buf) return -1;
        uint16_t *dst = (uint16_t *)[buf contents];
        for (NSUInteger i = 0; i < (NSUInteger)numel; ++i) dst[i] = f32_to_f16(src[i]);
        *out_ptr = mmg_register_buf_typed(g, buf, 0);
        return 0;
    }
}

int32_t marrow_mg_alloc_buf(uint64_t handle, uint64_t bytes, uint64_t *out_ptr) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
        NSUInteger alloc_sz = bytes > 256u ? (NSUInteger)bytes : 256u;
        id<MTLBuffer> buf = [g_device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (!buf) return -2;
        *out_ptr = mmg_register_buf_typed(g, buf, 0);
        return 0;
    }
}

int32_t marrow_mg_upload_bytes(uint64_t handle, const uint8_t *src, uint64_t bytes, uint64_t *out_ptr) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        NSUInteger alloc_sz = bytes > 0 ? (NSUInteger)bytes : 16u;
        id<MTLBuffer> buf = (bytes > 0 && src)
            ? [g_device newBufferWithBytes:src length:alloc_sz options:MTLResourceStorageModeShared]
            : [g_device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (!buf) return -1;
        *out_ptr = mmg_register_buf_typed(g, buf, 0);
        return 0;
    }
}

int32_t marrow_mg_add_gemm(
    uint64_t handle, int32_t trans_a, int32_t trans_b,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t d_a, uint64_t d_b, uint64_t d_c, uint64_t d_bias,
    uint64_t d_b16
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        MmgOp *op = mmg_push_op(g, MMG_OP_GEMM);
        if (!op) return -1;
        op->trans_a = trans_a;
        op->trans_b = trans_b;
        int32_t native_f16 = (g->dtype_mode == 1) ? 1 : 0;
        uint64_t b_ptr = (native_f16 && d_b16 != 0) ? d_b16 : d_b;
        /* Guard native_f16 when d_b16 == 0 and d_b was uploaded as F32 (e.g. rank > 4 weight). */
        if (native_f16 && d_b16 == 0 && mmg_is_buf_f32(g, d_b)) {
            id<MTLBuffer> src_b = mmg_get_buf(g, d_b);
            if (!src_b) return -3;
            NSUInteger off_b = mmg_buf_off(d_b);
            NSUInteger n_elems = (NSUInteger)(k * n);
            if ([src_b length] < off_b + n_elems * sizeof(float)) return -3;
            id<MTLBuffer> b16_buf = [g_device newBufferWithLength:n_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            if (!b16_buf) return -3;
            const float *src_f = (const float *)((const uint8_t *)[src_b contents] + off_b);
            uint16_t *dst_h = (uint16_t *)[b16_buf contents];
            for (NSUInteger idx = 0; idx < n_elems; ++idx) dst_h[idx] = f32_to_f16(src_f[idx]);
            b_ptr = mmg_register_buf_typed(g, b16_buf, 0);
        }
        id<MTLBuffer> buf_a = mmg_get_buf(g, d_a);
        id<MTLBuffer> buf_b = mmg_get_buf(g, b_ptr);
        id<MTLBuffer> buf_c = mmg_get_buf(g, d_c);
        if (!buf_a || !buf_b || !buf_c) return -3;
        op->p0 = d_a;
        op->p1 = b_ptr;
        op->p2 = d_c;
        op->p4 = d_bias;
        op->u[0] = m; op->u[1] = n; op->u[2] = k;
        /* use_f16 = 3 means native FP16 arena (ZERO casts, ZERO encoder splits!). */
        op->use_f16 = native_f16 ? 3 : 0;

        NSUInteger a_rows = trans_a ? (NSUInteger)k : (NSUInteger)m;
        NSUInteger a_cols = trans_a ? (NSUInteger)m : (NSUInteger)k;
        NSUInteger b_rows = trans_b ? (NSUInteger)n : (NSUInteger)k;
        NSUInteger b_cols = trans_b ? (NSUInteger)k : (NSUInteger)n;
        size_t esz = native_f16 ? sizeof(uint16_t) : sizeof(float);
        MPSDataType dt = native_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
                transposeLeft:(trans_a != 0)
               transposeRight:(trans_b != 0)
                   resultRows:(NSUInteger)m
                resultColumns:(NSUInteger)n
              interiorColumns:(NSUInteger)k
                        alpha:1.0
                         beta:0.0];
        if (!mm) return -2;
        mmg_keep_obj(g, mm);
        op->mps_mm = (__bridge void *)mm;

        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:a_cols * esz dataType:dt];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:b_cols * esz dataType:dt];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * esz dataType:dt];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a offset:mmg_buf_off(d_a) descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b offset:mmg_buf_off(b_ptr) descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c offset:mmg_buf_off(d_c) descriptor:dc];
        mmg_keep_obj(g, ma); mmg_keep_obj(g, mb); mmg_keep_obj(g, mc);
        op->mps_ma = (__bridge void *)ma;
        op->mps_mb = (__bridge void *)mb;
        op->mps_mc = (__bridge void *)mc;
        return 0;
    }
}

int32_t marrow_mg_set_last_gemm_act(uint64_t handle, int32_t act_kind) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    if (!g || g->op_count == 0) return -1;
    MmgOp *op = &g->ops[g->op_count - 1];
    if (op->kind != MMG_OP_GEMM) return -2;
    op->i[0] = act_kind;
    return 0;
}

int32_t marrow_mg_add_gemm_f16a(
    uint64_t handle,
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t d_a, uint64_t d_a16, uint64_t d_b, uint64_t d_c
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (g->dtype_mode == 1) {
            uint64_t a_ptr = d_a16 != 0 ? d_a16 : d_a;
            return marrow_mg_add_gemm(handle, 0, 0, m, n, k, a_ptr, d_b, d_c, 0, 0);
        }
        return marrow_mg_add_gemm(handle, 0, 0, m, n, k, d_a, d_b, d_c, 0, 0);
    }
}

static int32_t mmg_ensure_tmp_and_cache(MarrowMetalGraph *g) {
    if (g->max_a16_bytes > 0 && !g->buf_tmp_a16) {
        id<MTLBuffer> ta = [g_device newBufferWithLength:(NSUInteger)g->max_a16_bytes options:MTLResourceStorageModeShared];
        if (!ta) return -2;
        g->buf_tmp_a16 = (__bridge_retained void *)ta;
    }
    if (g->max_c16_bytes > 0 && !g->buf_tmp_c16) {
        id<MTLBuffer> tc = [g_device newBufferWithLength:(NSUInteger)g->max_c16_bytes options:MTLResourceStorageModeShared];
        if (!tc) return -3;
        g->buf_tmp_c16 = (__bridge_retained void *)tc;
    }
    id<MTLBuffer> tmp_a16 = g->buf_tmp_a16 ? (__bridge id<MTLBuffer>)g->buf_tmp_a16 : nil;
    id<MTLBuffer> tmp_c16 = g->buf_tmp_c16 ? (__bridge id<MTLBuffer>)g->buf_tmp_c16 : nil;
    for (size_t idx = 0; idx < g->op_count; ++idx) {
        MmgOp *op = &g->ops[idx];
        if (op->kind != MMG_OP_GEMM) continue;
        if (op->use_f16 == 1 && !op->mps_ma && tmp_a16 && tmp_c16) {
            MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:tmp_a16 offset:0 descriptor:(__bridge MPSMatrixDescriptor *)op->mps_da];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:tmp_c16 offset:0 descriptor:(__bridge MPSMatrixDescriptor *)op->mps_dc];
            mmg_keep_obj(g, ma); mmg_keep_obj(g, mc);
            op->mps_ma = (__bridge void *)ma;
            op->mps_mc = (__bridge void *)mc;
        } else if (op->use_f16 == 2 && !op->mps_mb && tmp_a16 && tmp_c16) {
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:tmp_a16 offset:0 descriptor:(__bridge MPSMatrixDescriptor *)op->mps_db];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:tmp_c16 offset:0 descriptor:(__bridge MPSMatrixDescriptor *)op->mps_dc];
            mmg_keep_obj(g, mb); mmg_keep_obj(g, mc);
            op->mps_mb = (__bridge void *)mb;
            op->mps_mc = (__bridge void *)mc;
        }
    }
    return 0;
}

int32_t marrow_mg_add_simple(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    float f0
) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    MmgOp *op = mmg_push_op(g, kind);
    if (!op) return -1;
    op->p0 = p0; op->p1 = p1; op->p2 = p2; op->p3 = p3;
    op->u[0] = u0; op->u[1] = u1; op->u[2] = u2; op->u[3] = u3; op->u[4] = u4;
    op->f[0] = f0;
    return 0;
}

int32_t marrow_mg_add_ext(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    uint64_t u5, uint64_t u6, uint64_t u7, uint64_t u8,
    int32_t i0, int32_t i1, int32_t i2, int32_t i3, int32_t i4, int32_t i5
) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    MmgOp *op = mmg_push_op(g, kind);
    if (!op) return -1;
    op->p0 = p0; op->p1 = p1; op->p2 = p2;
    op->u[0] = u0; op->u[1] = u1; op->u[2] = u2; op->u[3] = u3; op->u[4] = u4;
    op->u[5] = u5; op->u[6] = u6; op->u[7] = u7; op->u[8] = u8;
    op->i[0] = i0; op->i[1] = i1; op->i[2] = i2; op->i[3] = i3; op->i[4] = i4; op->i[5] = i5;
    return 0;
}

int32_t marrow_mg_update_f32(uint64_t handle, uint64_t ptr, const float *src, uint64_t numel) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    if (!g || numel == 0 || !src) return 0;
    id<MTLBuffer> buf = mmg_get_buf(g, ptr);
    if (!buf) return -1;
    memcpy((uint8_t *)[buf contents] + mmg_buf_off(ptr), src, (size_t)(numel * sizeof(float)));
    return 0;
}

int32_t marrow_mg_update_f16_from_f32(uint64_t handle, uint64_t ptr, const float *src, uint64_t numel) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    if (!g || numel == 0 || !src) return 0;
    id<MTLBuffer> buf = mmg_get_buf(g, ptr);
    if (!buf) return -1;
    uint16_t *dst = (uint16_t *)((uint8_t *)[buf contents] + mmg_buf_off(ptr));
    for (uint64_t i = 0; i < numel; ++i) dst[i] = f32_to_f16(src[i]);
    return 0;
}

int32_t marrow_mg_update_bytes(uint64_t handle, uint64_t ptr, const uint8_t *src, uint64_t bytes) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    if (!g || bytes == 0 || !src) return 0;
    id<MTLBuffer> buf = mmg_get_buf(g, ptr);
    if (!buf) return -1;
    memcpy((uint8_t *)[buf contents] + mmg_buf_off(ptr), src, (size_t)bytes);
    return 0;
}

int32_t marrow_mg_add_ext2(
    uint64_t handle, int32_t kind,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4,
    uint64_t u5, uint64_t u6, uint64_t u7, uint64_t u8, uint64_t u9,
    int32_t i0, int32_t i1, int32_t i2, int32_t i3, int32_t i4, int32_t i5,
    float f0
) {
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
    MmgOp *op = mmg_push_op(g, kind);
    if (!op) return -1;
    op->p0 = p0; op->p1 = p1; op->p2 = p2; op->p3 = p3;
    op->u[0] = u0; op->u[1] = u1; op->u[2] = u2; op->u[3] = u3; op->u[4] = u4;
    op->u[5] = u5; op->u[6] = u6; op->u[7] = u7; op->u[8] = u8; op->u[9] = u9;
    op->i[0] = i0; op->i[1] = i1; op->i[2] = i2; op->i[3] = i3; op->i[4] = i4; op->i[5] = i5;
    op->f[0] = f0;
    return 0;
}

int32_t marrow_mg_add_sdpa_masked(
    uint64_t handle,
    uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_mask, uint64_t d_out, uint64_t d_scores,
    uint64_t batch, uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, int32_t has_mask, int32_t mask_is_bool,
    int32_t ms0, int32_t ms1, int32_t ms2, int32_t ms3,
    float scale
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        MmgOp *op = mmg_push_op(g, MMG_OP_SDPA);
        if (!op) return -1;
        op->p0 = d_q; op->p1 = d_k; op->p2 = d_v; op->p3 = d_out; op->p4 = d_scores; op->p5 = d_mask;
        op->u[0] = heads; op->u[1] = kv_heads; op->u[2] = seq_q; op->u[3] = seq_k; op->u[4] = head_dim;
        op->u[5] = batch > 0 ? batch : 1u;
        op->i[0] = is_causal;
        op->i[1] = has_mask;
        op->i[2] = mask_is_bool;
        op->i[3] = ms0; op->i[4] = ms1; op->i[5] = ms2; op->i[6] = ms3;
        op->f[0] = scale;

        uint64_t b_cnt = batch > 0 ? batch : 1u;
        int32_t is_f16 = (g->dtype_mode == 1) ? 1 : 0;
        size_t esz = is_f16 ? sizeof(uint16_t) : sizeof(float);
        MPSDataType dt = is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        int32_t use_batched = (has_mask == 0 && kv_heads > 0 && (heads % kv_heads == 0) &&
                               ((seq_k * esz) % 16u == 0u) &&
                               ((head_dim * esz) % 16u == 0u)) ? 1 : 0;
        op->i[7] = use_batched;
        if (use_batched) {
            NSUInteger bk = (NSUInteger)(b_cnt * kv_heads);
            NSUInteger group = (NSUInteger)(heads / kv_heads);
            NSUInteger m_eff = group * (NSUInteger)seq_q;
            NSUInteger sk_u = (NSUInteger)seq_k;
            NSUInteger hd_u = (NSUInteger)head_dim;
            MPSMatrixMultiplication *mm1 = [[MPSMatrixMultiplication alloc]
                initWithDevice:g_device
                    transposeLeft:NO
                   transposeRight:YES
                       resultRows:m_eff
                    resultColumns:sk_u
                  interiorColumns:hd_u
                            alpha:(double)scale
                             beta:0.0];
            mm1.batchSize = bk;
            MPSMatrixMultiplication *mm2 = [[MPSMatrixMultiplication alloc]
                initWithDevice:g_device
                    transposeLeft:NO
                   transposeRight:NO
                       resultRows:m_eff
                    resultColumns:hd_u
                  interiorColumns:sk_u
                            alpha:1.0
                             beta:0.0];
            mm2.batchSize = bk;
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor
                matrixDescriptorWithRows:m_eff columns:hd_u matrices:bk
                                rowBytes:hd_u * esz
                             matrixBytes:m_eff * hd_u * esz
                                dataType:dt];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor
                matrixDescriptorWithRows:sk_u columns:hd_u matrices:bk
                                rowBytes:hd_u * esz
                             matrixBytes:sk_u * hd_u * esz
                                dataType:dt];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor
                matrixDescriptorWithRows:m_eff columns:sk_u matrices:bk
                                rowBytes:sk_u * esz
                             matrixBytes:m_eff * sk_u * esz
                                dataType:dt];
            MPSMatrix *mq = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_q) offset:mmg_buf_off(d_q) descriptor:da];
            MPSMatrix *mk = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_k) offset:mmg_buf_off(d_k) descriptor:db];
            MPSMatrix *msc = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_scores) offset:mmg_buf_off(d_scores) descriptor:dc];
            MPSMatrix *mv = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_v) offset:mmg_buf_off(d_v) descriptor:db];
            MPSMatrix *mo = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_out) offset:mmg_buf_off(d_out) descriptor:da];
            mmg_keep_obj(g, mm1); mmg_keep_obj(g, mm2);
            mmg_keep_obj(g, da); mmg_keep_obj(g, db); mmg_keep_obj(g, dc);
            mmg_keep_obj(g, mq); mmg_keep_obj(g, mk); mmg_keep_obj(g, msc);
            mmg_keep_obj(g, mv); mmg_keep_obj(g, mo);
            op->mps_mm = (__bridge void *)mm1;
            op->mps_mm2 = (__bridge void *)mm2;
            op->mps_ma = (__bridge void *)mq;
            op->mps_mb = (__bridge void *)mk;
            op->mps_mc = (__bridge void *)msc;
            op->mps_da2 = (__bridge void *)mv;
            op->mps_db2 = (__bridge void *)mo;
            return 0;
        }

        MPSMatrixMultiplication *mm1 = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
                transposeLeft:NO
               transposeRight:YES
                   resultRows:(NSUInteger)seq_q
                resultColumns:(NSUInteger)seq_k
              interiorColumns:(NSUInteger)head_dim
                        alpha:(double)scale
                         beta:0.0];
        MPSMatrixMultiplication *mm2 = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_device
                transposeLeft:NO
               transposeRight:NO
                   resultRows:(NSUInteger)seq_q
                resultColumns:(NSUInteger)head_dim
              interiorColumns:(NSUInteger)seq_k
                        alpha:1.0
                         beta:0.0];
        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)seq_q columns:(NSUInteger)head_dim rowBytes:(NSUInteger)head_dim * esz dataType:dt];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)seq_k columns:(NSUInteger)head_dim rowBytes:(NSUInteger)head_dim * esz dataType:dt];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)seq_q columns:(NSUInteger)seq_k rowBytes:(NSUInteger)seq_k * esz dataType:dt];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_scores) offset:mmg_buf_off(d_scores) descriptor:dc];
        mmg_keep_obj(g, mm1); mmg_keep_obj(g, mm2);
        mmg_keep_obj(g, da); mmg_keep_obj(g, db); mmg_keep_obj(g, dc); mmg_keep_obj(g, mc);
        op->mps_mm = (__bridge void *)mm1;
        op->mps_mm2 = (__bridge void *)mm2;
        op->mps_da = (__bridge void *)da;
        op->mps_db = (__bridge void *)db;
        op->mps_dc = (__bridge void *)dc;
        op->mps_mc = (__bridge void *)mc;
        return 0;
    }
}

int32_t marrow_mg_add_sdpa(
    uint64_t handle,
    uint64_t d_q, uint64_t d_k, uint64_t d_v, uint64_t d_out, uint64_t d_scores,
    uint64_t heads, uint64_t kv_heads, uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    int32_t is_causal, float scale
) {
    return marrow_mg_add_sdpa_masked(handle, d_q, d_k, d_v, 0u, d_out, d_scores, 1u, heads, kv_heads, seq_q, seq_k, head_dim, is_causal, 0, 0, 0, 0, 0, 0, scale);
}

static inline void mmg_dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, NSUInteger count) {
    if (count == 0) return;
    NSUInteger tg = [pso maxTotalThreadsPerThreadgroup];
    if (tg > 256) tg = 256;
    if (tg == 0) tg = 1;
    [enc setComputePipelineState:pso];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg < count ? tg : count, 1, 1)];
}

static inline void mmg_dispatch_rows(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, NSUInteger rows) {
    if (rows == 0) return;
    NSUInteger tg = [pso maxTotalThreadsPerThreadgroup];
    if (tg > 256) tg = 256;
    tg = (tg / 32) * 32;
    if (tg < 32) tg = 32;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static int32_t mmg_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int32_t marrow_mg_add_conv2d_mps(
    uint64_t handle,
    uint64_t d_in, uint64_t d_w, uint64_t d_bias, uint64_t d_out,
    uint64_t batch, uint64_t ci, uint64_t hi, uint64_t wi,
    uint64_t co, uint64_t kh, uint64_t kw,
    uint64_t ho, uint64_t wo,
    int32_t sh, int32_t sw, int32_t ph, int32_t pw, int32_t dh, int32_t dw,
    int32_t groups, int32_t has_bias, int32_t fuse_relu
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
        MmgOp *op = mmg_push_op(g, MMG_OP_CONV2D_MPS);
        if (!op) return -1;
        op->p0 = d_in; op->p1 = d_w; op->p2 = d_bias; op->p3 = d_out;
        op->u[0] = batch; op->u[1] = ci; op->u[2] = hi; op->u[3] = wi;
        op->u[4] = co; op->u[5] = kh; op->u[6] = kw;
        op->u[7] = ho; op->u[8] = wo;
        op->i[0] = sh; op->i[1] = sw; op->i[2] = ph; op->i[3] = pw;
        op->i[4] = dh; op->i[5] = dw;
        op->i[6] = groups > 0 ? groups : 1;
        op->i[7] = (has_bias ? 1 : 0) | (fuse_relu ? 2 : 0);

        MPSDataType dt = (g->dtype_mode == 1) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        NSArray<NSNumber *> *in_sh = @[@((NSUInteger)batch), @((NSUInteger)ci), @((NSUInteger)hi), @((NSUInteger)wi)];
        NSArray<NSNumber *> *w_sh = @[@((NSUInteger)co), @((NSUInteger)(ci / (uint64_t)op->i[6])), @((NSUInteger)kh), @((NSUInteger)kw)];
        NSArray<NSNumber *> *b_sh = @[@(1), @((NSUInteger)co), @(1), @(1)];
        NSArray<NSNumber *> *out_sh = @[@((NSUInteger)batch), @((NSUInteger)co), @((NSUInteger)ho), @((NSUInteger)wo)];

        MPSGraph *graph = [[MPSGraph alloc] init];
        MPSGraphTensor *tx = [graph placeholderWithShape:in_sh dataType:dt name:@"x"];
        MPSGraphTensor *tw = [graph placeholderWithShape:w_sh dataType:dt name:@"w"];
        MPSGraphConvolution2DOpDescriptor *cd = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:(NSUInteger)sw
                          strideInY:(NSUInteger)sh
                    dilationRateInX:(NSUInteger)dw
                    dilationRateInY:(NSUInteger)dh
                             groups:(NSUInteger)op->i[6]
                        paddingLeft:(NSUInteger)pw
                       paddingRight:(NSUInteger)pw
                         paddingTop:(NSUInteger)ph
                      paddingBottom:(NSUInteger)ph
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        MPSGraphTensor *ty = [graph convolution2DWithSourceTensor:tx weightsTensor:tw descriptor:cd name:@"conv"];
        NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
        MPSGraphShapedType *st_x = [[MPSGraphShapedType alloc] initWithShape:in_sh dataType:dt];
        MPSGraphShapedType *st_w = [[MPSGraphShapedType alloc] initWithShape:w_sh dataType:dt];
        feeds[tx] = st_x;
        feeds[tw] = st_w;
        if (has_bias && d_bias != 0) {
            MPSGraphTensor *tb = [graph placeholderWithShape:b_sh dataType:dt name:@"b"];
            feeds[tb] = [[MPSGraphShapedType alloc] initWithShape:b_sh dataType:dt];
            ty = [graph additionWithPrimaryTensor:ty secondaryTensor:tb name:@"bias"];
        }
        if (fuse_relu) {
            ty = [graph reLUWithTensor:ty name:@"relu"];
        }
        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_device];
        MPSGraphExecutable *exec = [graph compileWithDevice:mdev feeds:feeds targetTensors:@[ty] targetOperations:nil compilationDescriptor:nil];
        if (!exec) return -2;

        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:mmg_get_buf(g, d_in) shape:in_sh dataType:dt];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:mmg_get_buf(g, d_w) shape:w_sh dataType:dt];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:mmg_get_buf(g, d_out) shape:out_sh dataType:dt];
        NSArray<MPSGraphTensorData *> *in_arr = nil;
        if (has_bias && d_bias != 0) {
            MPSGraphTensorData *td_b = [[MPSGraphTensorData alloc] initWithMTLBuffer:mmg_get_buf(g, d_bias) shape:b_sh dataType:dt];
            in_arr = @[td_x, td_w, td_b];
            mmg_keep_obj(g, td_b);
        } else {
            in_arr = @[td_x, td_w];
        }
        NSArray<MPSGraphTensorData *> *out_arr = @[td_out];
        /* Note: if d_in or d_out has non-zero offset inside the arena buffer, fall back to im2col path in caller! */
        if (mmg_buf_off(d_in) != 0 || mmg_buf_off(d_w) != 0 || (has_bias && mmg_buf_off(d_bias) != 0) || mmg_buf_off(d_out) != 0) {
            /* MPSGraphTensorData doesn't accept arbitrary byte offset without sub-view; handle via copy/fallback. */
            g->op_count -= 1;
            return -3;
        }
        mmg_keep_obj(g, exec);
        mmg_keep_obj(g, in_arr);
        mmg_keep_obj(g, out_arr);
        op->mps_exec = (__bridge void *)exec;
        op->mps_ma = (__bridge void *)in_arr;
        op->mps_mc = (__bridge void *)out_arr;
        g->has_mps_graph = 1;
        return 0;
    }
}

static inline void mmg_read_output_f32(MarrowMetalGraph *g, uint64_t d_out, float *host_out, uint64_t out_numel) {
    if (!host_out || out_numel == 0) return;
    id<MTLBuffer> bo = mmg_get_buf(g, d_out);
    if (!bo) return;
    const uint8_t *src = (const uint8_t *)[bo contents] + mmg_buf_off(d_out);
    if (g->dtype_mode == 1) {
        const uint16_t *hsrc = (const uint16_t *)src;
        for (uint64_t i = 0; i < out_numel; ++i) host_out[i] = f16_to_f32(hsrc[i]);
    } else {
        memcpy(host_out, src, (size_t)(out_numel * sizeof(float)));
    }
}

static int32_t mmg_encode_all(MarrowMetalGraph *g, id<MTLCommandBuffer> cb, MPSCommandBuffer *mcb) {
    int32_t f16 = (g->dtype_mode == 1) ? 1 : 0;
    id<MTLComputeCommandEncoder> enc = nil;

    for (size_t idx = 0; idx < g->op_count; ++idx) {
        MmgOp *op = &g->ops[idx];
        switch (op->kind) {
            case MMG_OP_GEMM: {
                uint64_t m = op->u[0], n = op->u[1], k = op->u[2];
                if (enc) { [enc endEncoding]; enc = nil; }
                MPSMatrixMultiplication *mm = (__bridge MPSMatrixMultiplication *)op->mps_mm;
                [mm encodeToCommandBuffer:cb
                               leftMatrix:(__bridge MPSMatrix *)op->mps_ma
                              rightMatrix:(__bridge MPSMatrix *)op->mps_mb
                             resultMatrix:(__bridge MPSMatrix *)op->mps_mc];
                if (op->p4 != 0) {
                    if (!enc) enc = [cb computeCommandEncoder];
                    [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:0];
                    [enc setBuffer:mmg_get_buf(g, op->p4) offset:mmg_buf_off(op->p4) atIndex:1];
                    [enc setBytes:&m length:sizeof(m) atIndex:2];
                    [enc setBytes:&n length:sizeof(n) atIndex:3];
                    id<MTLComputePipelineState> pso = f16 ? g_gpso_add_bias_f16 : g_gpso_add_bias;
                    if (op->i[0] == 1) pso = f16 ? g_gpso_add_bias_relu_f16 : g_gpso_add_bias_relu;
                    else if (op->i[0] == 2) pso = f16 ? g_gpso_add_bias_gelu_erf_f16 : g_gpso_add_bias_gelu_erf;
                    else if (op->i[0] == 3) pso = f16 ? g_gpso_add_bias_gelu_tanh_f16 : g_gpso_add_bias_gelu_tanh;
                    mmg_dispatch_1d(enc, pso, (NSUInteger)(m * n));
                }
                break;
            }
            case MMG_OP_CONV2D_MPS: {
                if (enc) { [enc endEncoding]; enc = nil; }
                if (!mcb) return -12;
                MPSGraphExecutable *exec = (__bridge MPSGraphExecutable *)op->mps_exec;
                NSArray<MPSGraphTensorData *> *in_arr = (__bridge NSArray<MPSGraphTensorData *> *)op->mps_ma;
                NSArray<MPSGraphTensorData *> *out_arr = (__bridge NSArray<MPSGraphTensorData *> *)op->mps_mc;
                [exec encodeToCommandBuffer:mcb inputsArray:in_arr resultsArray:out_arr executionDescriptor:nil];
                break;
            }
            case MMG_OP_SILU_MUL: {
                if (!enc) enc = [cb computeCommandEncoder];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:3];
                mmg_dispatch_1d(enc, f16 ? g_gpso_silu_mul_f16 : g_gpso_silu_mul, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_SDPA: {
                uint64_t batch = op->u[5] > 0 ? op->u[5] : 1u;
                uint64_t heads = op->u[0], kv_heads = op->u[1], seq_q = op->u[2], seq_k = op->u[3], hd = op->u[4];
                if (op->i[7] == 1) {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    MPSMatrixMultiplication *mm1 = (__bridge MPSMatrixMultiplication *)op->mps_mm;
                    MPSMatrixMultiplication *mm2 = (__bridge MPSMatrixMultiplication *)op->mps_mm2;
                    MPSMatrix *mq = (__bridge MPSMatrix *)op->mps_ma;
                    MPSMatrix *mk = (__bridge MPSMatrix *)op->mps_mb;
                    MPSMatrix *msc = (__bridge MPSMatrix *)op->mps_mc;
                    MPSMatrix *mv = (__bridge MPSMatrix *)op->mps_da2;
                    MPSMatrix *mo = (__bridge MPSMatrix *)op->mps_db2;
                    [mm1 encodeToCommandBuffer:cb leftMatrix:mq rightMatrix:mk resultMatrix:msc];

                    enc = [cb computeCommandEncoder];
                    struct { uint32_t rows, cols, seq_q, is_causal; } sp = {
                        (uint32_t)(batch * heads * seq_q), (uint32_t)seq_k, (uint32_t)seq_q, (uint32_t)op->i[0]
                    };
                    [enc setBuffer:mmg_get_buf(g, op->p4) offset:mmg_buf_off(op->p4) atIndex:0];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:1];
                    mmg_dispatch_rows(enc, f16 ? g_gpso_softmax_f16 : g_gpso_softmax, (NSUInteger)(batch * heads * seq_q));
                    [enc endEncoding];
                    enc = nil;

                    [mm2 encodeToCommandBuffer:cb leftMatrix:msc rightMatrix:mv resultMatrix:mo];
                    break;
                }
                uint64_t group = heads / kv_heads;
                size_t esz = f16 ? sizeof(uint16_t) : sizeof(float);
                uint64_t q_stride = seq_q * hd * esz;
                uint64_t kv_stride = seq_k * hd * esz;
                id<MTLBuffer> bq = mmg_get_buf(g, op->p0);
                id<MTLBuffer> bk = mmg_get_buf(g, op->p1);
                id<MTLBuffer> bv = mmg_get_buf(g, op->p2);
                id<MTLBuffer> bo = mmg_get_buf(g, op->p3);
                id<MTLBuffer> bs = mmg_get_buf(g, op->p4);
                id<MTLBuffer> bmask = (op->i[1] != 0 && op->p5 != 0) ? mmg_get_buf(g, op->p5) : bs;
                NSUInteger qo0 = mmg_buf_off(op->p0);
                NSUInteger ko0 = mmg_buf_off(op->p1);
                NSUInteger vo0 = mmg_buf_off(op->p2);
                NSUInteger oo0 = mmg_buf_off(op->p3);
                NSUInteger so0 = mmg_buf_off(op->p4);
                NSUInteger mo0 = (op->i[1] != 0 && op->p5 != 0) ? mmg_buf_off(op->p5) : 0;
                MPSMatrixMultiplication *mm1 = (__bridge MPSMatrixMultiplication *)op->mps_mm;
                MPSMatrixMultiplication *mm2 = (__bridge MPSMatrixMultiplication *)op->mps_mm2;
                MPSMatrixDescriptor *da = (__bridge MPSMatrixDescriptor *)op->mps_da;
                MPSMatrixDescriptor *db = (__bridge MPSMatrixDescriptor *)op->mps_db;
                MPSMatrix *msc = (__bridge MPSMatrix *)op->mps_mc;

                for (uint64_t b = 0; b < batch; ++b) {
                    for (uint64_t h = 0; h < heads; ++h) {
                        uint64_t kvh = h / group;
                        if (enc) { [enc endEncoding]; enc = nil; }
                        MPSMatrix *mq = [[MPSMatrix alloc] initWithBuffer:bq offset:qo0 + (NSUInteger)((b * heads + h) * q_stride) descriptor:da];
                        MPSMatrix *mk = [[MPSMatrix alloc] initWithBuffer:bk offset:ko0 + (NSUInteger)((b * kv_heads + kvh) * kv_stride) descriptor:db];
                        [mm1 encodeToCommandBuffer:cb leftMatrix:mq rightMatrix:mk resultMatrix:msc];

                        enc = [cb computeCommandEncoder];
                        if (op->i[1] != 0) {
                            struct { uint32_t rows, cols, is_causal, mask_is_bool, batch_idx, head_idx, ms0, ms1, ms2, ms3; } mp = {
                                (uint32_t)seq_q, (uint32_t)seq_k, (uint32_t)op->i[0], (uint32_t)op->i[2],
                                (uint32_t)b, (uint32_t)h,
                                (uint32_t)op->i[3], (uint32_t)op->i[4], (uint32_t)op->i[5], (uint32_t)op->i[6]
                            };
                            [enc setBuffer:bs offset:so0 atIndex:0];
                            [enc setBuffer:bmask offset:mo0 atIndex:1];
                            [enc setBuffer:bmask offset:mo0 atIndex:2];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                            mmg_dispatch_rows(enc, f16 ? g_gpso_softmax_masked_f16 : g_gpso_softmax_masked, (NSUInteger)seq_q);
                        } else {
                            struct { uint32_t rows, cols, seq_q, is_causal; } sp = {
                                (uint32_t)seq_q, (uint32_t)seq_k, (uint32_t)seq_q, (uint32_t)op->i[0]
                            };
                            [enc setBuffer:bs offset:so0 atIndex:0];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:1];
                            mmg_dispatch_rows(enc, f16 ? g_gpso_softmax_f16 : g_gpso_softmax, (NSUInteger)seq_q);
                        }
                        [enc endEncoding];
                        enc = nil;

                        MPSMatrix *mv = [[MPSMatrix alloc] initWithBuffer:bv offset:vo0 + (NSUInteger)((b * kv_heads + kvh) * kv_stride) descriptor:db];
                        MPSMatrix *mo = [[MPSMatrix alloc] initWithBuffer:bo offset:oo0 + (NSUInteger)((b * heads + h) * q_stride) descriptor:da];
                        [mm2 encodeToCommandBuffer:cb leftMatrix:msc rightMatrix:mv resultMatrix:mo];
                    }
                }
                break;
            }
            case MMG_OP_EMBEDDING: {
                if (!enc) enc = [cb computeCommandEncoder];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:3];
                [enc setBytes:&op->u[1] length:sizeof(uint64_t) atIndex:4];
                mmg_dispatch_1d(enc, f16 ? g_gpso_embedding_f16 : g_gpso_embedding, (NSUInteger)(op->u[0] * op->u[1]));
                break;
            }
            case MMG_OP_BIN: {
                if (!enc) enc = [cb computeCommandEncoder];
                uint32_t ok = (uint32_t)op->u[2];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:3];
                [enc setBytes:&op->u[1] length:sizeof(uint64_t) atIndex:4];
                [enc setBytes:&ok length:sizeof(ok) atIndex:5];
                mmg_dispatch_1d(enc, f16 ? g_gpso_bin_f16 : g_gpso_bin, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_BCAST_BIN: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t n; uint32_t d0,d1,d2,d3, a0,a1,a2,a3, b0,b1,b2,b3, op_kind; } bp = {
                    op->u[0],
                    (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3], (uint32_t)op->u[4],
                    (uint32_t)op->u[5], (uint32_t)op->u[6], (uint32_t)op->u[7], (uint32_t)op->u[8],
                    (uint32_t)op->i[0], (uint32_t)op->i[1], (uint32_t)op->i[2], (uint32_t)op->i[3],
                    (uint32_t)op->i[4]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                mmg_dispatch_1d(enc, f16 ? g_gpso_bcast_bin_f16 : g_gpso_bcast_bin, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_SCALAR: {
                if (!enc) enc = [cb computeCommandEncoder];
                uint32_t ok = (uint32_t)op->u[1];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:2];
                [enc setBytes:&op->f[0] length:sizeof(float) atIndex:3];
                [enc setBytes:&ok length:sizeof(ok) atIndex:4];
                mmg_dispatch_1d(enc, f16 ? g_gpso_scalar_f16 : g_gpso_scalar, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_RELU:
            case MMG_OP_SILU:
            case MMG_OP_GELU_ERF:
            case MMG_OP_GELU_TANH:
            case MMG_OP_NEG:
            case MMG_OP_SQRT:
            case MMG_OP_COPY: {
                if (!enc) enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> pso = f16 ? (
                    (op->kind == MMG_OP_RELU) ? g_gpso_relu_f16 :
                    (op->kind == MMG_OP_SILU) ? g_gpso_silu_f16 :
                    (op->kind == MMG_OP_GELU_ERF) ? g_gpso_gelu_erf_f16 :
                    (op->kind == MMG_OP_GELU_TANH) ? g_gpso_gelu_tanh_f16 :
                    (op->kind == MMG_OP_NEG) ? g_gpso_neg_f16 :
                    (op->kind == MMG_OP_SQRT) ? g_gpso_sqrt_f16 : g_gpso_copy_f16
                ) : (
                    (op->kind == MMG_OP_RELU) ? g_gpso_relu :
                    (op->kind == MMG_OP_SILU) ? g_gpso_silu :
                    (op->kind == MMG_OP_GELU_ERF) ? g_gpso_gelu_erf :
                    (op->kind == MMG_OP_GELU_TANH) ? g_gpso_gelu_tanh :
                    (op->kind == MMG_OP_NEG) ? g_gpso_neg :
                    (op->kind == MMG_OP_SQRT) ? g_gpso_sqrt : g_gpso_copy
                );
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:2];
                mmg_dispatch_1d(enc, pso, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_RMSNORM: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t rows, cols; float eps; uint32_t has_w, has_b; } np = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], op->f[0], (uint32_t)op->u[2], 0u
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                mmg_dispatch_rows(enc, f16 ? g_gpso_rmsnorm_f16 : g_gpso_rmsnorm, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_LAYERNORM: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t rows, cols; float eps; uint32_t has_w, has_b; } np = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], op->f[0], (uint32_t)op->u[2], (uint32_t)op->u[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBuffer:mmg_get_buf(g, op->p3) offset:mmg_buf_off(op->p3) atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                mmg_dispatch_rows(enc, f16 ? g_gpso_layernorm_f16 : g_gpso_layernorm, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_BATCHNORM: {
                if (!enc) enc = [cb computeCommandEncoder];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBuffer:mmg_get_buf(g, op->p3) offset:mmg_buf_off(op->p3) atIndex:3];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:4];
                [enc setBytes:&op->u[1] length:sizeof(uint64_t) atIndex:5];
                [enc setBytes:&op->u[2] length:sizeof(uint64_t) atIndex:6];
                mmg_dispatch_1d(enc, f16 ? g_gpso_batchnorm_f16 : g_gpso_batchnorm, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_IM2COL: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t c_in,h_in,w_in,kh,kw; int32_t sh,sw,ph,pw,dh,dw; uint32_t h_out,w_out; } ip = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3], (uint32_t)op->u[4],
                    op->i[0], op->i[1], op->i[2], op->i[3], op->i[4], op->i[5],
                    (uint32_t)op->u[5], (uint32_t)op->u[6]
                };
                uint64_t total = op->u[0] * op->u[3] * op->u[4] * op->u[5] * op->u[6];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&ip length:sizeof(ip) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_im2col_f16 : g_gpso_im2col, (NSUInteger)total);
                break;
            }
            case MMG_OP_MAXPOOL2D: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t batch,channels,h_in,w_in,kh,kw,sh,sw,ph,pw,h_out,w_out; } pp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3],
                    (uint32_t)op->u[4], (uint32_t)op->u[5],
                    (uint32_t)op->i[0], (uint32_t)op->i[1], (uint32_t)op->i[2], (uint32_t)op->i[3],
                    (uint32_t)op->u[6], (uint32_t)op->u[7]
                };
                uint64_t total = op->u[0] * op->u[1] * op->u[6] * op->u[7];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_maxpool2d_f16 : g_gpso_maxpool2d, (NSUInteger)total);
                break;
            }
            case MMG_OP_MEAN_SPATIAL: {
                if (!enc) enc = [cb computeCommandEncoder];
                uint32_t bc = (uint32_t)op->u[0];
                uint32_t sp = (uint32_t)op->u[1];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&bc length:sizeof(bc) atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                mmg_dispatch_rows(enc, f16 ? g_gpso_mean_spatial_f16 : g_gpso_mean_spatial, (NSUInteger)bc);
                break;
            }
            case MMG_OP_SUM_LAST: {
                if (!enc) enc = [cb computeCommandEncoder];
                uint32_t rows = (uint32_t)op->u[0];
                uint32_t cols = (uint32_t)op->u[1];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&rows length:sizeof(rows) atIndex:2];
                [enc setBytes:&cols length:sizeof(cols) atIndex:3];
                mmg_dispatch_rows(enc, f16 ? g_gpso_sum_last_f16 : g_gpso_sum_last, (NSUInteger)rows);
                break;
            }
            case MMG_OP_PERMUTE4D: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t total; uint32_t od0,od1,od2,od3, is0,is1,is2,is3; } pp = {
                    op->u[0],
                    (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3], (uint32_t)op->u[4],
                    (uint32_t)op->i[0], (uint32_t)op->i[1], (uint32_t)op->i[2], (uint32_t)op->i[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_permute4d_f16 : g_gpso_permute4d, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_SLICE_LAST: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t rows, in_cols, start, out_cols; } sp = {
                    op->u[0], op->u[1], op->u[2], op->u[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_slice_last_f16 : g_gpso_slice_last, (NSUInteger)(op->u[0] * op->u[3]));
                break;
            }
            case MMG_OP_SELECT_DIM1: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t d0, d1, d2, sel_idx; } sp = {
                    op->u[0], op->u[1], op->u[2], op->u[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_select_dim1_f16 : g_gpso_select_dim1, (NSUInteger)(op->u[0] * op->u[2]));
                break;
            }
            case MMG_OP_CAT2_LAST: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t rows, cols_a, cols_b; } cp = {
                    op->u[0], op->u[1], op->u[2]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                mmg_dispatch_1d(enc, f16 ? g_gpso_cat2_last_f16 : g_gpso_cat2_last, (NSUInteger)(op->u[0] * (op->u[1] + op->u[2])));
                break;
            }
            case MMG_OP_EXPAND_GQA: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t batch, kv_heads, rep, seq, dim; } gp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3], (uint32_t)op->u[4]
                };
                uint64_t total = op->u[0] * op->u[1] * op->u[2] * op->u[3] * op->u[4];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_expand_gqa_f16 : g_gpso_expand_gqa, (NSUInteger)total);
                break;
            }
            case MMG_OP_SOFTMAX: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t rows, cols, seq_q, is_causal; } sp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBytes:&sp length:sizeof(sp) atIndex:1];
                mmg_dispatch_rows(enc, f16 ? g_gpso_softmax_f16 : g_gpso_softmax, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_ADD_ROW_BIAS: {
                if (!enc) enc = [cb computeCommandEncoder];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:2];
                [enc setBytes:&op->u[1] length:sizeof(uint64_t) atIndex:3];
                mmg_dispatch_1d(enc, f16 ? g_gpso_add_row_bias_f16 : g_gpso_add_row_bias, (NSUInteger)(op->u[0] * op->u[1]));
                break;
            }
            case MMG_OP_SIGMOID:
            case MMG_OP_TANH:
            case MMG_OP_RSQRT:
            case MMG_OP_EXP: {
                if (!enc) enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> pso = f16 ? (
                    (op->kind == MMG_OP_SIGMOID) ? g_gpso_sigmoid_f16 :
                    (op->kind == MMG_OP_TANH) ? g_gpso_tanh_f16 :
                    (op->kind == MMG_OP_RSQRT) ? g_gpso_rsqrt_f16 : g_gpso_exp_f16
                ) : (
                    (op->kind == MMG_OP_SIGMOID) ? g_gpso_sigmoid :
                    (op->kind == MMG_OP_TANH) ? g_gpso_tanh :
                    (op->kind == MMG_OP_RSQRT) ? g_gpso_rsqrt : g_gpso_exp
                );
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:2];
                mmg_dispatch_1d(enc, pso, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_POW_SCALAR: {
                if (!enc) enc = [cb computeCommandEncoder];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:2];
                [enc setBytes:&op->f[0] length:sizeof(float) atIndex:3];
                mmg_dispatch_1d(enc, f16 ? g_gpso_pow_scalar_f16 : g_gpso_pow_scalar, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_PERMUTE5D: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t total; uint32_t od0,od1,od2,od3,od4, is0,is1,is2,is3,is4; } pp = {
                    op->u[0],
                    (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3], (uint32_t)op->u[4], (uint32_t)op->u[5],
                    (uint32_t)op->i[0], (uint32_t)op->i[1], (uint32_t)op->i[2], (uint32_t)op->i[3], (uint32_t)op->i[4]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_permute5d_f16 : g_gpso_permute5d, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_SLICE3D: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t outer, in_dim, inner, start, step, out_dim; } sp = {
                    op->u[0], op->u[1], op->u[2], op->u[3], op->u[4], op->u[5]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_slice3d_f16 : g_gpso_slice3d, (NSUInteger)(op->u[0] * op->u[5] * op->u[2]));
                break;
            }
            case MMG_OP_COPY_STRIDED3D: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t outer, src_dim, dst_dim, dst_offset, inner; } cp = {
                    op->u[0], op->u[1], op->u[2], op->u[3], op->u[4]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_copy_strided3d_f16 : g_gpso_copy_strided3d, (NSUInteger)(op->u[0] * op->u[1] * op->u[4]));
                break;
            }
            case MMG_OP_REDUCE_AXIS: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t outer, axis_len, inner; uint32_t is_mean; } rp = {
                    op->u[0], op->u[1], op->u[2], (uint32_t)op->u[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_reduce_axis_f16 : g_gpso_reduce_axis, (NSUInteger)(op->u[0] * op->u[2]));
                break;
            }
            case MMG_OP_AVGPOOL2D: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t batch,channels,h_in,w_in,kh,kw,sh,sw,ph,pw,h_out,w_out; } pp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3],
                    (uint32_t)op->u[4], (uint32_t)op->u[5],
                    (uint32_t)op->i[0], (uint32_t)op->i[1], (uint32_t)op->i[2], (uint32_t)op->i[3],
                    (uint32_t)op->u[6], (uint32_t)op->u[7]
                };
                uint64_t total = op->u[0] * op->u[1] * op->u[6] * op->u[7];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                mmg_dispatch_1d(enc, f16 ? g_gpso_avg_pool2d_f16 : g_gpso_avg_pool2d, (NSUInteger)total);
                break;
            }
            case MMG_OP_ADAPTIVE_AVGPOOL2D:
            case MMG_OP_UPSAMPLE_NEAREST2D:
            case MMG_OP_UPSAMPLE_BILINEAR2D: {
                if (!enc) enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> pso = f16 ? (
                    (op->kind == MMG_OP_ADAPTIVE_AVGPOOL2D) ? g_gpso_adaptive_avg_pool2d_f16 :
                    (op->kind == MMG_OP_UPSAMPLE_NEAREST2D) ? g_gpso_upsample_nearest2d_f16 : g_gpso_upsample_bilinear2d_f16
                ) : (
                    (op->kind == MMG_OP_ADAPTIVE_AVGPOOL2D) ? g_gpso_adaptive_avg_pool2d :
                    (op->kind == MMG_OP_UPSAMPLE_NEAREST2D) ? g_gpso_upsample_nearest2d : g_gpso_upsample_bilinear2d
                );
                struct { uint32_t batch, channels, h_in, w_in, h_out, w_out, align_corners; } rp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3],
                    (uint32_t)op->u[4], (uint32_t)op->u[5], (uint32_t)op->i[0]
                };
                uint64_t total = op->u[0] * op->u[1] * op->u[4] * op->u[5];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                mmg_dispatch_1d(enc, pso, (NSUInteger)total);
                break;
            }
            case MMG_OP_GROUPNORM: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t batch, channels, spatial, groups, has_w, has_b; float eps; } gp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3],
                    (uint32_t)op->i[0], (uint32_t)op->i[1], op->f[0]
                };
                id<MTLBuffer> bw = (op->i[0] != 0 && op->p1 != 0) ? mmg_get_buf(g, op->p1) : mmg_get_buf(g, op->p0);
                id<MTLBuffer> bb = (op->i[1] != 0 && op->p2 != 0) ? mmg_get_buf(g, op->p2) : mmg_get_buf(g, op->p0);
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:bw offset:(op->i[0] != 0 ? mmg_buf_off(op->p1) : 0) atIndex:1];
                [enc setBuffer:bb offset:(op->i[1] != 0 ? mmg_buf_off(op->p2) : 0) atIndex:2];
                [enc setBuffer:mmg_get_buf(g, op->p3) offset:mmg_buf_off(op->p3) atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                mmg_dispatch_rows(enc, f16 ? g_gpso_group_norm_f16 : g_gpso_group_norm, (NSUInteger)(op->u[0] * op->u[3]));
                break;
            }
            case MMG_OP_WHERE: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint64_t n, c_len, a_len, b_len; } wp = { op->u[0], op->u[1], op->u[2], op->u[3] };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:2];
                [enc setBuffer:mmg_get_buf(g, op->p3) offset:mmg_buf_off(op->p3) atIndex:3];
                [enc setBytes:&wp length:sizeof(wp) atIndex:4];
                mmg_dispatch_1d(enc, f16 ? g_gpso_where_f16 : g_gpso_where, (NSUInteger)op->u[0]);
                break;
            }
            default:
                if (enc) [enc endEncoding];
                return -10;
        }
    }
    if (enc) [enc endEncoding];
    return 0;
}

static int32_t mmg_run_one_cb(MarrowMetalGraph *g, double *out_dev_ms, double *out_host_ms) {
    @autoreleasepool {
        double t0 = CFAbsoluteTimeGetCurrent();
        MPSCommandBuffer *mcb = g->has_mps_graph ? [MPSCommandBuffer commandBufferFromCommandQueue:g_queue] : nil;
        id<MTLCommandBuffer> cb = mcb ? (id<MTLCommandBuffer>)mcb : [g_queue commandBuffer];
        if (mmg_encode_all(g, cb, mcb) != 0) return -10;
        if (mcb) {
            [mcb commit];
            [mcb waitUntilCompleted];
        } else {
            [cb commit];
            [cb waitUntilCompleted];
        }
        double t1 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> final_cb = mcb ? mcb.commandBuffer : cb;
        if ([final_cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "marrow_mg: CB failed: %s\n", [[[final_cb error] localizedDescription] UTF8String]);
            return -5;
        }
        double host_s = t1 - t0;
        double gpu_s = (g->has_mps_graph != 0 || (mcb && mcb.rootCommandBuffer != mcb.commandBuffer))
            ? host_s
            : ([final_cb GPUEndTime] - [final_cb GPUStartTime]);
        if (out_dev_ms) *out_dev_ms = ((gpu_s > 0.0) ? gpu_s : host_s) * 1000.0;
        if (out_host_ms) *out_host_ms = host_s * 1000.0;
        return 0;
    }
}

int32_t marrow_mg_compile_and_run(
    uint64_t handle,
    uint64_t d_out,
    float *host_out,
    uint64_t out_numel,
    int32_t warmup,
    int32_t iters,
    double *out_median_ms,
    double *out_min_ms
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
        int32_t w = warmup > 0 ? warmup : 1;
        for (int32_t i = 0; i < w; ++i) {
            int32_t rc = mmg_run_one_cb(g, NULL, NULL);
            if (rc != 0) return rc;
        }
        int32_t n = iters > 0 ? iters : 1;
        double *times = (double *)malloc((size_t)n * sizeof(double));
        for (int32_t i = 0; i < n; ++i) {
            int32_t rc = mmg_run_one_cb(g, &times[i], NULL);
            if (rc != 0) { free(times); return rc; }
        }
        qsort(times, (size_t)n, sizeof(double), mmg_cmp_double);
        if (out_median_ms) *out_median_ms = times[n / 2];
        if (out_min_ms) *out_min_ms = times[0];
        free(times);
        mmg_read_output_f32(g, d_out, host_out, out_numel);
        return 0;
    }
}

/* Primes MPSGraphExecutable and compute PSO caches via one warmup command buffer
 * (`Metal` has no CUDA Graph capture API; subsequent runs execute directly from cached pipelines). */
int32_t marrow_mg_compile(uint64_t handle) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
        return mmg_run_one_cb(g, NULL, NULL);
    }
}

int32_t marrow_mg_run_once(
    uint64_t handle,
    uint64_t d_out,
    float *host_out,
    uint64_t out_numel,
    double *out_elapsed_ms
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
        int32_t rc = mmg_run_one_cb(g, out_elapsed_ms, NULL);
        if (rc != 0) return rc;
        mmg_read_output_f32(g, d_out, host_out, out_numel);
        return 0;
    }
}

int32_t marrow_mg_compile_and_run_dual(
    uint64_t handle,
    uint64_t d_out,
    float *host_out,
    uint64_t out_numel,
    int32_t warmup,
    int32_t iters,
    double *out_dev_med_ms,
    double *out_dev_min_ms,
    double *out_host_med_ms,
    double *out_host_p95_ms,
    double *out_host_cv_pct
) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
        int32_t w = warmup > 0 ? warmup : 1;
        for (int32_t i = 0; i < w; ++i) {
            int32_t rc = mmg_run_one_cb(g, NULL, NULL);
            if (rc != 0) return rc;
        }
        int32_t n = iters > 0 ? iters : 1;
        double *dev_ms = (double *)malloc((size_t)n * sizeof(double));
        double *host_ms = (double *)malloc((size_t)n * sizeof(double));
        double h_sum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            int32_t rc = mmg_run_one_cb(g, &dev_ms[i], &host_ms[i]);
            if (rc != 0) { free(dev_ms); free(host_ms); return rc; }
            h_sum += host_ms[i];
        }
        double h_mean = h_sum / (double)n;
        double h_var = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            double d = host_ms[i] - h_mean;
            h_var += d * d;
        }
        double h_cv = (h_mean > 0.0 && n > 1) ? (sqrt(h_var / (double)(n - 1)) / h_mean * 100.0) : 0.0;
        qsort(dev_ms, (size_t)n, sizeof(double), mmg_cmp_double);
        qsort(host_ms, (size_t)n, sizeof(double), mmg_cmp_double);
        int32_t p95_idx = (int32_t)ceil(0.95 * (double)n) - 1;
        if (p95_idx < 0) p95_idx = 0;
        if (p95_idx >= n) p95_idx = n - 1;
        double d_med = (n % 2 == 1) ? dev_ms[n / 2] : 0.5 * (dev_ms[n / 2 - 1] + dev_ms[n / 2]);
        double h_med = (n % 2 == 1) ? host_ms[n / 2] : 0.5 * (host_ms[n / 2 - 1] + host_ms[n / 2]);
        if (out_dev_med_ms) *out_dev_med_ms = d_med;
        if (out_dev_min_ms) *out_dev_min_ms = dev_ms[0];
        if (out_host_med_ms) *out_host_med_ms = h_med;
        if (out_host_p95_ms) *out_host_p95_ms = host_ms[p95_idx];
        if (out_host_cv_pct) *out_host_cv_pct = h_cv;
        free(dev_ms);
        free(host_ms);
        mmg_read_output_f32(g, d_out, host_out, out_numel);
        return 0;
    }
}

// =========================================================================
// Phase 10: Device-resident Metal Training Engine (marrow_metal_train_*)
// =========================================================================

static NSString *const kMarrowTrainMslSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"inline void mt_atomic_add_f32(device atomic_uint* addr, float val) {\n"
"    uint expected = atomic_load_explicit(addr, memory_order_relaxed);\n"
"    while (!atomic_compare_exchange_weak_explicit(\n"
"        addr, &expected, as_type<uint>(as_type<float>(expected) + val),\n"
"        memory_order_relaxed, memory_order_relaxed)) {}\n"
"}\n"
"\n"
"kernel void mt_zero_f32(device float* out [[buffer(0)]], constant ulong& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) out[gid] = 0.0f;\n"
"}\n"
"kernel void mt_add_f32(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant ulong& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) out[gid] = a[gid] + b[gid];\n"
"}\n"
"kernel void mt_add_inplace_f32(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) dst[gid] += src[gid];\n"
"}\n"
"kernel void mt_scale_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant float& s [[buffer(2)]], constant ulong& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) out[gid] = inp[gid] * s;\n"
"}\n"
"kernel void mt_add_row_bias_f32(device float* out [[buffer(0)]], device const float* bias [[buffer(1)]], constant ulong& rows [[buffer(2)]], constant ulong& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong n = rows * cols;\n"
"    if (ulong(gid) < n) out[gid] += bias[ulong(gid) % cols];\n"
"}\n"
"kernel void mt_sum_rows_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ulong& rows [[buffer(2)]], constant ulong& cols [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) >= cols) return;\n"
"    float acc = 0.0f;\n"
"    for (ulong r = 0; r < rows; ++r) acc += inp[r * cols + ulong(gid)];\n"
"    out[gid] = acc;\n"
"}\n"
"kernel void mt_f32_to_f16(device const float* inp [[buffer(0)]], device half* out [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) out[gid] = half(inp[gid]);\n"
"}\n"
"kernel void mt_f16_to_f32(device const half* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) out[gid] = float(inp[gid]);\n"
"}\n"
"kernel void mt_f16_accum_f32(device const half* inp [[buffer(0)]], device float* out [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) out[gid] += float(inp[gid]);\n"
"}\n"
"kernel void mt_relu_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) { float v = x[gid]; y[gid] = v > 0.0f ? v : 0.0f; }\n"
"}\n"
"kernel void mt_relu_bwd(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device float* dx [[buffer(2)]], constant ulong& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) dx[gid] = x[gid] > 0.0f ? dy[gid] : 0.0f;\n"
"}\n"
"kernel void mt_silu_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) { float v = x[gid]; y[gid] = v / (1.0f + exp(-v)); }\n"
"}\n"
"kernel void mt_silu_bwd(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device float* dx [[buffer(2)]], constant ulong& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) { float v = x[gid]; float s = 1.0f / (1.0f + exp(-v)); dx[gid] = dy[gid] * s * (1.0f + v * (1.0f - s)); }\n"
"}\n"
"kernel void mt_swiglu_fwd(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device float* out [[buffer(2)]], constant ulong& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) { float g = gate[gid]; out[gid] = (g / (1.0f + exp(-g))) * up[gid]; }\n"
"}\n"
"kernel void mt_swiglu_bwd(device const float* dout [[buffer(0)]], device const float* gate [[buffer(1)]], device const float* up [[buffer(2)]], device float* dg [[buffer(3)]], device float* du [[buffer(4)]], constant ulong& n [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) {\n"
"        float g = gate[gid]; float u = up[gid]; float dy = dout[gid];\n"
"        float s = 1.0f / (1.0f + exp(-g));\n"
"        du[gid] = dy * (g * s);\n"
"        dg[gid] = dy * u * s * (1.0f + g * (1.0f - s));\n"
"    }\n"
"}\n"
"struct MtNormP { ulong rows; ulong cols; float eps; };\n"
"kernel void mt_rmsnorm_fwd(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]], device float* rstd [[buffer(3)]], constant MtNormP& p [[buffer(4)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float smem[256];\n"
"    ulong r = ulong(bid); if (r >= p.rows || p.cols == 0) return;\n"
"    ulong base = r * p.cols;\n"
"    float acc = 0.0f;\n"
"    for (ulong c = ulong(tid); c < p.cols; c += 256) { float v = x[base + c]; acc += v * v; }\n"
"    smem[tid] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    float inv = rsqrt(smem[0] / float(p.cols) + p.eps);\n"
"    if (tid == 0) rstd[r] = inv;\n"
"    for (ulong c = ulong(tid); c < p.cols; c += 256) y[base + c] = x[base + c] * inv * w[c];\n"
"}\n"
"kernel void mt_rmsnorm_bwd_dx(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device const float* rstd [[buffer(3)]], device float* dx [[buffer(4)]], constant MtNormP& p [[buffer(5)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float smem[256];\n"
"    ulong r = ulong(bid); if (r >= p.rows || p.cols == 0) return;\n"
"    ulong base = r * p.cols; float inv = rstd[r];\n"
"    float dot = 0.0f;\n"
"    for (ulong c = ulong(tid); c < p.cols; c += 256) dot += dy[base + c] * w[c] * x[base + c];\n"
"    smem[tid] = dot; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    float coeff = smem[0] * (inv * inv) / float(p.cols);\n"
"    for (ulong c = ulong(tid); c < p.cols; c += 256) dx[base + c] = inv * (dy[base + c] * w[c] - x[base + c] * coeff);\n"
"}\n"
"kernel void mt_rmsnorm_bwd_dw(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device const float* rstd [[buffer(2)]], device float* dw [[buffer(3)]], constant MtNormP& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong c = ulong(gid); if (c >= p.cols) return;\n"
"    float acc = 0.0f;\n"
"    for (ulong r = 0; r < p.rows; ++r) { ulong idx = r * p.cols + c; acc += dy[idx] * x[idx] * rstd[r]; }\n"
"    dw[c] += acc;\n"
"}\n"
"struct MtBnP { ulong batch; ulong ch; ulong hw; float eps; float momentum; int training; };\n"
"kernel void mt_bn2d_fwd(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]], device float* rmean [[buffer(3)]], device float* rvar [[buffer(4)]], device float* y [[buffer(5)]], device float* smean [[buffer(6)]], device float* srstd [[buffer(7)]], constant MtBnP& p [[buffer(8)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float smem[256];\n"
"    uint c = bid; uint ch = uint(p.ch); uint batch = uint(p.batch); uint hw = uint(p.hw);\n"
"    if (c >= ch || hw == 0u) return;\n"
"    uint m_total = batch * hw; float mean = rmean[c]; float inv = 1.0f;\n"
"    if (p.training != 0) {\n"
"        float sv = 0.0f;\n"
"        for (uint n = 0u; n < batch; ++n) {\n"
"            uint base = (n * ch + c) * hw;\n"
"            for (uint j = tid; j < hw; j += 256u) sv += x[base + j];\n"
"        }\n"
"        smem[tid] = sv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 128u; s > 0u; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"        mean = smem[0] / float(m_total);\n"
"        float vv = 0.0f;\n"
"        for (uint n = 0u; n < batch; ++n) {\n"
"            uint base = (n * ch + c) * hw;\n"
"            for (uint j = tid; j < hw; j += 256u) { float d = x[base + j] - mean; vv += d * d; }\n"
"        }\n"
"        smem[tid] = vv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 128u; s > 0u; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"        float var = smem[0] / float(m_total); inv = rsqrt(var + p.eps);\n"
"        if (tid == 0u) {\n"
"            smean[c] = mean; srstd[c] = inv;\n"
"            float var_u = (m_total > 1u) ? (var * (float(m_total) / float(m_total - 1u))) : var;\n"
"            rmean[c] = (1.0f - p.momentum) * rmean[c] + p.momentum * mean;\n"
"            rvar[c] = (1.0f - p.momentum) * rvar[c] + p.momentum * var_u;\n"
"        }\n"
"    } else {\n"
"        inv = rsqrt(rvar[c] + p.eps);\n"
"        if (tid == 0u) { smean[c] = mean; srstd[c] = inv; }\n"
"    }\n"
"    float wc = w[c]; float bc = b[c];\n"
"    for (uint n = 0u; n < batch; ++n) {\n"
"        uint base = (n * ch + c) * hw;\n"
"        for (uint j = tid; j < hw; j += 256u) y[base + j] = (x[base + j] - mean) * inv * wc + bc;\n"
"    }\n"
"}\n"
"kernel void mt_bn2d_bwd(device const float* dy [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device const float* smean [[buffer(3)]], device const float* srstd [[buffer(4)]], device float* dx [[buffer(5)]], device float* dw [[buffer(6)]], device float* db [[buffer(7)]], constant MtBnP& p [[buffer(8)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float sm1[256]; threadgroup float sm2[256];\n"
"    uint c = bid; uint ch = uint(p.ch); uint batch = uint(p.batch); uint hw = uint(p.hw);\n"
"    if (c >= ch || hw == 0u) return;\n"
"    uint m_total = batch * hw; float mean = smean[c]; float inv = srstd[c];\n"
"    float s1 = 0.0f; float s2 = 0.0f;\n"
"    for (uint n = 0u; n < batch; ++n) {\n"
"        uint base = (n * ch + c) * hw;\n"
"        for (uint j = tid; j < hw; j += 256u) {\n"
"            float g = dy[base + j]; float xh = (x[base + j] - mean) * inv;\n"
"            s1 += g; s2 += g * xh;\n"
"        }\n"
"    }\n"
"    sm1[tid] = s1; sm2[tid] = s2; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1) { if (tid < s) { sm1[tid] += sm1[tid + s]; sm2[tid] += sm2[tid + s]; } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    float td = sm1[0]; float tdx = sm2[0];\n"
"    if (tid == 0u) { dw[c] += tdx; db[c] += td; }\n"
"    float inv_m = 1.0f / float(m_total); float sw = w[c] * inv;\n"
"    for (uint n = 0u; n < batch; ++n) {\n"
"        uint base = (n * ch + c) * hw;\n"
"        for (uint j = tid; j < hw; j += 256u) {\n"
"            float xh = (x[base + j] - mean) * inv;\n"
"            dx[base + j] = sw * (dy[base + j] - (td + xh * tdx) * inv_m);\n"
"        }\n"
"    }\n"
"}\n"
"struct MtRopeP { ulong total_rows; ulong seq_len; ulong head_dim; float theta; };\n"
"kernel void mt_rope_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant MtRopeP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong row = ulong(gid); if (row >= p.total_rows || p.seq_len == 0 || p.head_dim < 2) return;\n"
"    ulong pos = row % p.seq_len; ulong half_d = p.head_dim / 2; ulong base = row * p.head_dim;\n"
"    for (ulong d = 0; d < half_d; ++d) {\n"
"        float angle = float(pos) * pow(p.theta, -2.0f * float(d) / float(p.head_dim));\n"
"        float c = cos(angle); float s = sin(angle);\n"
"        float x0 = x[base + d]; float x1 = x[base + d + half_d];\n"
"        y[base + d] = x0 * c - x1 * s; y[base + d + half_d] = x0 * s + x1 * c;\n"
"    }\n"
"}\n"
"kernel void mt_rope_bwd(device const float* dy [[buffer(0)]], device float* dx [[buffer(1)]], constant MtRopeP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong row = ulong(gid); if (row >= p.total_rows || p.seq_len == 0 || p.head_dim < 2) return;\n"
"    ulong pos = row % p.seq_len; ulong half_d = p.head_dim / 2; ulong base = row * p.head_dim;\n"
"    for (ulong d = 0; d < half_d; ++d) {\n"
"        float angle = float(pos) * pow(p.theta, -2.0f * float(d) / float(p.head_dim));\n"
"        float c = cos(angle); float s = sin(angle);\n"
"        float g0 = dy[base + d]; float g1 = dy[base + d + half_d];\n"
"        dx[base + d] = g0 * c + g1 * s; dx[base + d + half_d] = -g0 * s + g1 * c;\n"
"    }\n"
"}\n"
"struct MtSdpaP { ulong batch; ulong heads; ulong kv_heads; ulong seq_q; ulong seq_k; ulong head_dim; int is_causal; float scale; };\n"
"kernel void mt_sdpa_fwd(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], device float* out [[buffer(3)]], device float* lse [[buffer(4)]], constant MtSdpaP& p [[buffer(5)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float smem[64];\n"
"    ulong idx = ulong(bid); ulong total = p.batch * p.heads * p.seq_q;\n"
"    if (idx >= total || p.kv_heads == 0 || p.head_dim == 0) return;\n"
"    ulong sq = idx % p.seq_q; ulong bh = idx / p.seq_q; ulong h = bh % p.heads; ulong b = bh / p.heads;\n"
"    ulong group = p.heads / p.kv_heads; ulong kv_h = h / group;\n"
"    ulong q_base = idx * p.head_dim; ulong kv_base = (b * p.kv_heads + kv_h) * p.seq_k * p.head_dim;\n"
"    ulong max_sk = (p.is_causal != 0 && (sq + 1) < p.seq_k) ? (sq + 1) : p.seq_k;\n"
"    bool fast_d128 = (p.head_dim <= 128);\n"
"    float q0 = (ulong(tid) < p.head_dim) ? q[q_base + tid] : 0.0f;\n"
"    float q1 = (ulong(tid + 64) < p.head_dim) ? q[q_base + tid + 64] : 0.0f;\n"
"    float o0 = 0.0f; float o1 = 0.0f;\n"
"    if (!fast_d128) { for (ulong d = ulong(tid); d < p.head_dim; d += 64) out[q_base + d] = 0.0f; }\n"
"    float row_max = -3.4028235e38f; float denom = 0.0f;\n"
"    for (ulong sk = 0; sk < max_sk; ++sk) {\n"
"        ulong kr = kv_base + sk * p.head_dim; float dot = 0.0f;\n"
"        if (fast_d128) {\n"
"            if (ulong(tid) < p.head_dim) dot += q0 * k[kr + tid];\n"
"            if (ulong(tid + 64) < p.head_dim) dot += q1 * k[kr + tid + 64];\n"
"        } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) dot += q[q_base + d] * k[kr + d]; }\n"
"        smem[tid] = dot; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 32; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"        float sc = smem[0] * p.scale; float nmax = sc > row_max ? sc : row_max;\n"
"        float corr = exp(row_max - nmax); float pr = exp(sc - nmax);\n"
"        denom = denom * corr + pr;\n"
"        if (fast_d128) {\n"
"            if (ulong(tid) < p.head_dim) o0 = o0 * corr + pr * v[kr + tid];\n"
"            if (ulong(tid + 64) < p.head_dim) o1 = o1 * corr + pr * v[kr + tid + 64];\n"
"        } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) out[q_base + d] = out[q_base + d] * corr + pr * v[kr + d]; }\n"
"        row_max = nmax;\n"
"    }\n"
"    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;\n"
"    if (fast_d128) {\n"
"        if (ulong(tid) < p.head_dim) out[q_base + tid] = o0 * inv;\n"
"        if (ulong(tid + 64) < p.head_dim) out[q_base + tid + 64] = o1 * inv;\n"
"    } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) out[q_base + d] *= inv; }\n"
"    if (tid == 0) lse[idx] = row_max + log(denom > 0.0f ? denom : 1.0f);\n"
"}\n"
"kernel void mt_sdpa_bwd_delta(device const float* dout [[buffer(0)]], device const float* out [[buffer(1)]], device float* delta [[buffer(2)]], constant MtSdpaP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong idx = ulong(gid); if (idx >= p.batch * p.heads * p.seq_q) return;\n"
"    ulong base = idx * p.head_dim; float acc = 0.0f;\n"
"    for (ulong d = 0; d < p.head_dim; ++d) acc += dout[base + d] * out[base + d];\n"
"    delta[idx] = acc;\n"
"}\n"
"kernel void mt_sdpa_bwd_dq(device const float* dout [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]], device float* dq [[buffer(6)]], constant MtSdpaP& p [[buffer(7)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float sm_qk[64]; threadgroup float sm_dv[64];\n"
"    ulong idx = ulong(bid); if (idx >= p.batch * p.heads * p.seq_q || p.kv_heads == 0 || p.head_dim == 0) return;\n"
"    ulong sq = idx % p.seq_q; ulong bh = idx / p.seq_q; ulong h = bh % p.heads; ulong b = bh / p.heads;\n"
"    ulong group = p.heads / p.kv_heads; ulong kv_h = h / group;\n"
"    ulong q_base = idx * p.head_dim; ulong kv_base = (b * p.kv_heads + kv_h) * p.seq_k * p.head_dim;\n"
"    ulong max_sk = (p.is_causal != 0 && (sq + 1) < p.seq_k) ? (sq + 1) : p.seq_k;\n"
"    float rl = lse[idx]; float rd = delta[idx];\n"
"    bool fast_d128 = (p.head_dim <= 128);\n"
"    float q0 = (ulong(tid) < p.head_dim) ? q[q_base + tid] : 0.0f;\n"
"    float do0 = (ulong(tid) < p.head_dim) ? dout[q_base + tid] : 0.0f;\n"
"    float dq0 = 0.0f;\n"
"    float q1 = (ulong(tid + 64) < p.head_dim) ? q[q_base + tid + 64] : 0.0f;\n"
"    float do1 = (ulong(tid + 64) < p.head_dim) ? dout[q_base + tid + 64] : 0.0f;\n"
"    float dq1 = 0.0f;\n"
"    if (!fast_d128) { for (ulong d = ulong(tid); d < p.head_dim; d += 64) dq[q_base + d] = 0.0f; }\n"
"    for (ulong sk = 0; sk < max_sk; ++sk) {\n"
"        ulong kr = kv_base + sk * p.head_dim; float dqk = 0.0f; float ddv = 0.0f;\n"
"        if (fast_d128) {\n"
"            if (ulong(tid) < p.head_dim) { dqk += q0 * k[kr + tid]; ddv += do0 * v[kr + tid]; }\n"
"            if (ulong(tid + 64) < p.head_dim) { dqk += q1 * k[kr + tid + 64]; ddv += do1 * v[kr + tid + 64]; }\n"
"        } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) { dqk += q[q_base + d] * k[kr + d]; ddv += dout[q_base + d] * v[kr + d]; } }\n"
"        sm_qk[tid] = dqk; sm_dv[tid] = ddv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 32; s > 0; s >>= 1) { if (tid < s) { sm_qk[tid] += sm_qk[tid + s]; sm_dv[tid] += sm_dv[tid + s]; } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"        float pr = exp(sm_qk[0] * p.scale - rl); float ds = pr * (sm_dv[0] - rd) * p.scale;\n"
"        if (fast_d128) {\n"
"            if (ulong(tid) < p.head_dim) dq0 += ds * k[kr + tid];\n"
"            if (ulong(tid + 64) < p.head_dim) dq1 += ds * k[kr + tid + 64];\n"
"        } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) dq[q_base + d] += ds * k[kr + d]; }\n"
"    }\n"
"    if (fast_d128) {\n"
"        if (ulong(tid) < p.head_dim) dq[q_base + tid] = dq0;\n"
"        if (ulong(tid + 64) < p.head_dim) dq[q_base + tid + 64] = dq1;\n"
"    }\n"
"}\n"
"kernel void mt_sdpa_bwd_dkv(device const float* dout [[buffer(0)]], device const float* q [[buffer(1)]], device const float* k [[buffer(2)]], device const float* v [[buffer(3)]], device const float* lse [[buffer(4)]], device const float* delta [[buffer(5)]], device float* dk [[buffer(6)]], device float* dv [[buffer(7)]], constant MtSdpaP& p [[buffer(8)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float sm_qk[64]; threadgroup float sm_dv[64];\n"
"    ulong idx = ulong(bid); if (idx >= p.batch * p.kv_heads * p.seq_k || p.kv_heads == 0 || p.head_dim == 0) return;\n"
"    ulong sk = idx % p.seq_k; ulong bkv = idx / p.seq_k; ulong kv_h = bkv % p.kv_heads; ulong b = bkv / p.kv_heads;\n"
"    ulong group = p.heads / p.kv_heads; ulong kv_row = idx * p.head_dim;\n"
"    ulong min_sq = (p.is_causal != 0) ? sk : 0;\n"
"    bool fast_d128 = (p.head_dim <= 128);\n"
"    float k0 = (ulong(tid) < p.head_dim) ? k[kv_row + tid] : 0.0f;\n"
"    float v0 = (ulong(tid) < p.head_dim) ? v[kv_row + tid] : 0.0f;\n"
"    float dk0 = 0.0f; float dv0 = 0.0f;\n"
"    float k1 = (ulong(tid + 64) < p.head_dim) ? k[kv_row + tid + 64] : 0.0f;\n"
"    float v1 = (ulong(tid + 64) < p.head_dim) ? v[kv_row + tid + 64] : 0.0f;\n"
"    float dk1 = 0.0f; float dv1 = 0.0f;\n"
"    if (!fast_d128) { for (ulong d = ulong(tid); d < p.head_dim; d += 64) { dk[kv_row + d] = 0.0f; dv[kv_row + d] = 0.0f; } }\n"
"    for (ulong g = 0; g < group; ++g) {\n"
"        ulong h = kv_h * group + g; ulong q_head = (b * p.heads + h) * p.seq_q;\n"
"        for (ulong sq = min_sq; sq < p.seq_q; ++sq) {\n"
"            ulong q_gid = q_head + sq; ulong qr = q_gid * p.head_dim; float dqk = 0.0f; float ddv = 0.0f;\n"
"            if (fast_d128) {\n"
"                if (ulong(tid) < p.head_dim) { dqk += q[qr + tid] * k0; ddv += dout[qr + tid] * v0; }\n"
"                if (ulong(tid + 64) < p.head_dim) { dqk += q[qr + tid + 64] * k1; ddv += dout[qr + tid + 64] * v1; }\n"
"            } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) { dqk += q[qr + d] * k[kv_row + d]; ddv += dout[qr + d] * v[kv_row + d]; } }\n"
"            sm_qk[tid] = dqk; sm_dv[tid] = ddv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            for (uint s = 32; s > 0; s >>= 1) { if (tid < s) { sm_qk[tid] += sm_qk[tid + s]; sm_dv[tid] += sm_dv[tid + s]; } threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"            float pr = exp(sm_qk[0] * p.scale - lse[q_gid]); float ds = pr * (sm_dv[0] - delta[q_gid]) * p.scale;\n"
"            if (fast_d128) {\n"
"                if (ulong(tid) < p.head_dim) { dv0 += pr * dout[qr + tid]; dk0 += ds * q[qr + tid]; }\n"
"                if (ulong(tid + 64) < p.head_dim) { dv1 += pr * dout[qr + tid + 64]; dk1 += ds * q[qr + tid + 64]; }\n"
"            } else { for (ulong d = ulong(tid); d < p.head_dim; d += 64) { dv[kv_row + d] += pr * dout[qr + d]; dk[kv_row + d] += ds * q[qr + d]; } }\n"
"        }\n"
"    }\n"
"    if (fast_d128) {\n"
"        if (ulong(tid) < p.head_dim) { dk[kv_row + tid] = dk0; dv[kv_row + tid] = dv0; }\n"
"        if (ulong(tid + 64) < p.head_dim) { dk[kv_row + tid + 64] = dk1; dv[kv_row + tid + 64] = dv1; }\n"
"    }\n"
"}\n"
"struct MtQkvP { ulong batch; ulong seq_len; ulong heads; ulong head_dim; };\n"
"kernel void mt_qkv_split_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant MtQkvP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= p.batch * p.seq_len * p.heads * p.head_dim) return;\n"
"    ulong d = i % p.head_dim; ulong t = i / p.head_dim; ulong s = t % p.seq_len; t /= p.seq_len; ulong h = t % p.heads; ulong b = t / p.heads;\n"
"    out[i] = inp[((b * p.seq_len + s) * p.heads + h) * p.head_dim + d];\n"
"}\n"
"kernel void mt_qkv_merge_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant MtQkvP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= p.batch * p.seq_len * p.heads * p.head_dim) return;\n"
"    ulong d = i % p.head_dim; ulong t = i / p.head_dim; ulong h = t % p.heads; t /= p.heads; ulong s = t % p.seq_len; ulong b = t / p.seq_len;\n"
"    out[i] = inp[((b * p.heads + h) * p.seq_len + s) * p.head_dim + d];\n"
"}\n"
"struct MtIm2ColP { ulong batch; ulong c_in; ulong h_in; ulong w_in; ulong kh; ulong kw; ulong h_out; ulong w_out; int sh; int sw; int ph; int pw; };\n"
"kernel void mt_im2col_nhwc_f32(device const float* inp [[buffer(0)]], device float* col [[buffer(1)]], constant MtIm2ColP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint ci_n = uint(p.c_in); uint hi_n = uint(p.h_in); uint wi_n = uint(p.w_in);\n"
"    uint kh_n = uint(p.kh); uint kw_n = uint(p.kw); uint ho_n = uint(p.h_out); uint wo_n = uint(p.w_out);\n"
"    uint k_dim = ci_n * kh_n * kw_n; uint m_dim = uint(p.batch) * ho_n * wo_n;\n"
"    if (gid >= m_dim * k_dim) return;\n"
"    uint ck = gid % k_dim; uint cm = gid / k_dim;\n"
"    uint kwi = ck % kw_n; uint tk = ck / kw_n; uint khi = tk % kh_n; uint ci = tk / kh_n;\n"
"    uint wo = cm % wo_n; uint tm = cm / wo_n; uint ho = tm % ho_n; uint n = tm / ho_n;\n"
"    int hi = int(ho) * p.sh - p.ph + int(khi);\n"
"    int wi = int(wo) * p.sw - p.pw + int(kwi);\n"
"    float v = 0.0f;\n"
"    if (hi >= 0 && hi < int(hi_n) && wi >= 0 && wi < int(wi_n)) v = inp[((n * ci_n + ci) * hi_n + uint(hi)) * wi_n + uint(wi)];\n"
"    col[gid] = v;\n"
"}\n"
"kernel void mt_col2im_nhwc_f32(device const float* col [[buffer(0)]], device float* dx [[buffer(1)]], constant MtIm2ColP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint ci_n = uint(p.c_in); uint hi_n = uint(p.h_in); uint wi_n = uint(p.w_in);\n"
"    uint kh_n = uint(p.kh); uint kw_n = uint(p.kw); uint ho_n = uint(p.h_out); uint wo_n = uint(p.w_out);\n"
"    uint total = uint(p.batch) * ci_n * hi_n * wi_n;\n"
"    if (gid >= total) return;\n"
"    uint wi = gid % wi_n; uint t = gid / wi_n;\n"
"    uint hi = t % hi_n; t /= hi_n;\n"
"    uint ci = t % ci_n; uint n = t / ci_n;\n"
"    uint k_dim = ci_n * kh_n * kw_n;\n"
"    float acc = 0.0f;\n"
"    for (uint khi = 0u; khi < kh_n; ++khi) {\n"
"        int h_num = int(hi) + p.ph - int(khi);\n"
"        if (h_num < 0 || (h_num % p.sh) != 0) continue;\n"
"        uint ho = uint(h_num / p.sh);\n"
"        if (ho >= ho_n) continue;\n"
"        for (uint kwi = 0u; kwi < kw_n; ++kwi) {\n"
"            int w_num = int(wi) + p.pw - int(kwi);\n"
"            if (w_num < 0 || (w_num % p.sw) != 0) continue;\n"
"            uint wo = uint(w_num / p.sw);\n"
"            if (wo >= wo_n) continue;\n"
"            uint cm = (n * ho_n + ho) * wo_n + wo;\n"
"            uint ck = (ci * kh_n + khi) * kw_n + kwi;\n"
"            acc += col[cm * k_dim + ck];\n"
"        }\n"
"    }\n"
"    dx[gid] = acc;\n"
"}\n"
"struct MtLayP { ulong batch; ulong ch; ulong hw; int has_bias; };\n"
"kernel void mt_nhwc_to_nchw_bias_f32(device const float* inp [[buffer(0)]], device const float* bias [[buffer(1)]], device float* out [[buffer(2)]], constant MtLayP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint ch = uint(p.ch); uint hw = uint(p.hw);\n"
"    if (gid >= uint(p.batch) * ch * hw) return;\n"
"    uint j = gid % hw; uint t = gid / hw; uint c = t % ch; uint n = t / ch;\n"
"    float v = inp[(n * hw + j) * ch + c]; if (p.has_bias != 0) v += bias[c]; out[gid] = v;\n"
"}\n"
"kernel void mt_nchw_to_nhwc_f32(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], constant MtLayP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    uint ch = uint(p.ch); uint hw = uint(p.hw);\n"
"    if (gid >= uint(p.batch) * ch * hw) return;\n"
"    uint c = gid % ch; uint t = gid / ch; uint j = t % hw; uint n = t / hw;\n"
"    out[gid] = inp[(n * ch + c) * hw + j];\n"
"}\n"
"kernel void mt_gap_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant MtLayP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= p.batch * p.ch || p.hw == 0) return;\n"
"    ulong base = i * p.hw; float acc = 0.0f;\n"
"    for (ulong j = 0; j < p.hw; ++j) acc += x[base + j];\n"
"    y[i] = acc / float(p.hw);\n"
"}\n"
"kernel void mt_gap_bwd(device const float* dy [[buffer(0)]], device float* dx [[buffer(1)]], constant MtLayP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= p.batch * p.ch * p.hw || p.hw == 0) return;\n"
"    dx[i] = dy[i / p.hw] / float(p.hw);\n"
"}\n"
"struct MtEmbP { ulong n_ids; ulong dim; };\n"
"kernel void mt_emb_fwd(device const float* w [[buffer(0)]], device const uint* ids [[buffer(1)]], device float* out [[buffer(2)]], constant MtEmbP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= p.n_ids * p.dim) return;\n"
"    out[i] = w[ulong(ids[i / p.dim]) * p.dim + (i % p.dim)];\n"
"}\n"
"kernel void mt_emb_bwd(device const float* dout [[buffer(0)]], device const uint* ids [[buffer(1)]], device atomic_uint* dw [[buffer(2)]], constant MtEmbP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= p.n_ids * p.dim) return;\n"
"    mt_atomic_add_f32(&dw[ulong(ids[i / p.dim]) * p.dim + (i % p.dim)], dout[i]);\n"
"}\n"
"struct MtCeP { ulong rows; ulong vocab; float loss_scale; };\n"
"kernel void mt_ce_fwd_bwd(device const float* logits [[buffer(0)]], device const uint* targets [[buffer(1)]], device float* dlogits [[buffer(2)]], device atomic_uint* loss_out [[buffer(3)]], constant MtCeP& p [[buffer(4)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
"    threadgroup float smem[256];\n"
"    ulong r = ulong(bid); if (r >= p.rows || p.vocab == 0) return;\n"
"    ulong base = r * p.vocab; float lmax = -3.4028235e38f;\n"
"    for (ulong v = ulong(tid); v < p.vocab; v += 256) { float val = logits[base + v]; if (val > lmax) lmax = val; }\n"
"    smem[tid] = lmax; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) { if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    float rmax = smem[0]; float lsum = 0.0f;\n"
"    for (ulong v = ulong(tid); v < p.vocab; v += 256) lsum += exp(logits[base + v] - rmax);\n"
"    smem[tid] = lsum; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    float denom = smem[0]; uint tgt = targets[r];\n"
"    if (tid == 0) mt_atomic_add_f32(&loss_out[0], (-(logits[base + ulong(tgt)] - rmax - log(denom))) / float(p.rows));\n"
"    float inv_d = 1.0f / denom; float coeff = p.loss_scale / float(p.rows);\n"
"    for (ulong v = ulong(tid); v < p.vocab; v += 256) { float pr = exp(logits[base + v] - rmax) * inv_d; if (v == ulong(tgt)) pr -= 1.0f; dlogits[base + v] = pr * coeff; }\n"
"}\n"
"kernel void mt_grad_norm_sq_check_f32(device const float* g [[buffer(0)]], device atomic_uint* norm_sq [[buffer(1)]], device atomic_uint* found_inf [[buffer(2)]], constant ulong& n [[buffer(3)]], uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint num_groups [[threadgroups_per_grid]]) {\n"
"    threadgroup float smem[256];\n"
"    float acc = 0.0f; uint bad = 0u;\n"
"    ulong idx = ulong(bid) * 256ul + ulong(tid);\n"
"    ulong stride = ulong(num_groups) * 256ul;\n"
"    for (ulong i = idx; i < n; i += stride) {\n"
"        float v = g[i];\n"
"        if (!isfinite(v)) bad = 1u;\n"
"        else acc += v * v;\n"
"    }\n"
"    if (bad != 0u) atomic_exchange_explicit(&found_inf[0], 1u, memory_order_relaxed);\n"
"    smem[tid] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"    if (tid == 0 && smem[0] > 0.0f) mt_atomic_add_f32(&norm_sq[0], smem[0]);\n"
"}\n"
"kernel void mt_grad_unscale_clip_f32(device float* g [[buffer(0)]], constant float& scale [[buffer(1)]], constant ulong& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (ulong(gid) < n) g[gid] *= scale;\n"
"}\n"
"struct MtAdamP { ulong n; float lr; float beta1; float beta2; float eps; float wd; float bc1; float bc2; };\n"
"kernel void mt_adamw_step_f32(device float* p [[buffer(0)]], device const float* g [[buffer(1)]], device float* m [[buffer(2)]], device float* v [[buffer(3)]], constant MtAdamP& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    ulong i = ulong(gid); if (i >= a.n) return;\n"
"    float pv = p[i] * (1.0f - a.lr * a.wd); float gv = g[i];\n"
"    float mv = a.beta1 * m[i] + (1.0f - a.beta1) * gv;\n"
"    float vv = a.beta2 * v[i] + (1.0f - a.beta2) * gv * gv;\n"
"    m[i] = mv; v[i] = vv;\n"
"    p[i] = pv - a.lr * (mv / a.bc1) / (sqrt(vv / a.bc2) + a.eps);\n"
"}\n"
"kernel void mt_adamw_step_cond_f32(device float* p [[buffer(0)]], device const float* g [[buffer(1)]], device float* m [[buffer(2)]], device float* v [[buffer(3)]], device const uint* found_inf [[buffer(4)]], constant MtAdamP& a [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (found_inf[0] != 0u) return;\n"
"    ulong i = ulong(gid); if (i >= a.n) return;\n"
"    float pv = p[i] * (1.0f - a.lr * a.wd); float gv = g[i];\n"
"    float mv = a.beta1 * m[i] + (1.0f - a.beta1) * gv;\n"
"    float vv = a.beta2 * v[i] + (1.0f - a.beta2) * gv * gv;\n"
"    m[i] = mv; v[i] = vv;\n"
"    p[i] = pv - a.lr * (mv / a.bc1) / (sqrt(vv / a.bc2) + a.eps);\n"
"}\n";

#define MT_POOL_INIT_CAP 4096
typedef struct MtSlot {
    void *buf; // bridged retained id<MTLBuffer>
    uint64_t bytes;
    int32_t in_use;
} MtSlot;

static int g_mt_ready = 0;
static id<MTLLibrary> g_mt_lib = nil;
static MPSCommandBuffer *g_mt_cb = nil;
static id<MTLComputeCommandEncoder> g_mt_enc = nil;
static double g_mt_accum_ms = 0.0;
static MtSlot *g_mt_slots = NULL;
static int32_t g_mt_slot_len = 0;
static int32_t g_mt_slot_cap = 0;
static uint64_t g_mt_live_allocs = 0;
static uint64_t g_mt_f16_hits = 0;
static uint64_t g_mt_f32_hits = 0;
static id<MTLBuffer> g_mt_a16 = nil;
static id<MTLBuffer> g_mt_b16 = nil;
static id<MTLBuffer> g_mt_c16 = nil;

static id<MTLComputePipelineState> g_mt_zero, g_mt_add, g_mt_add_ip, g_mt_scale, g_mt_add_rb, g_mt_sum_r;
static id<MTLComputePipelineState> g_mt_f32_to_f16, g_mt_f16_to_f32, g_mt_f16_accum_f32;
static id<MTLComputePipelineState> g_mt_relu_f, g_mt_relu_b, g_mt_silu_f, g_mt_silu_b, g_mt_swi_f, g_mt_swi_b;
static id<MTLComputePipelineState> g_mt_rms_f, g_mt_rms_bdx, g_mt_rms_bdw;
static id<MTLComputePipelineState> g_mt_bn_f, g_mt_bn_b;
static id<MTLComputePipelineState> g_mt_rope_f, g_mt_rope_b;
static id<MTLComputePipelineState> g_mt_sdpa_f, g_mt_sdpa_d, g_mt_sdpa_dq, g_mt_sdpa_dkv;
static id<MTLComputePipelineState> g_mt_qkv_sp, g_mt_qkv_mg;
static id<MTLComputePipelineState> g_mt_im2col, g_mt_col2im, g_mt_nhwc2nchw, g_mt_nchw2nhwc;
static id<MTLComputePipelineState> g_mt_gap_f, g_mt_gap_b, g_mt_emb_f, g_mt_emb_b, g_mt_ce_fb;
static id<MTLComputePipelineState> g_mt_gnorm, g_mt_gunscale, g_mt_adamw, g_mt_adamw_cond;

static id<MTLComputePipelineState> mt_build_pso(NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [g_mt_lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "marrow_mt: missing MSL fn %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "marrow_mt: pso fail %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

static id<MTLBuffer> mt_buf(uint64_t handle) {
    if (handle == 0 || handle > (uint64_t)g_mt_slot_len) return nil;
    return (__bridge id<MTLBuffer>)g_mt_slots[handle - 1u].buf;
}

static id<MTLComputeCommandEncoder> mt_enc(void) {
    if (!g_mt_cb) g_mt_cb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
    if (!g_mt_enc) g_mt_enc = [g_mt_cb computeCommandEncoder];
    return g_mt_enc;
}

static void mt_end_enc(void) {
    if (g_mt_enc) {
        [g_mt_enc endEncoding];
        g_mt_enc = nil;
    }
}

static void mt_disp_1d(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pso, uint64_t n) {
    if (n == 0) return;
    [e setComputePipelineState:pso];
    NSUInteger tg = 256;
    if (tg > pso.maxTotalThreadsPerThreadgroup) tg = pso.maxTotalThreadsPerThreadgroup;
    MTLSize grid = MTLSizeMake((NSUInteger)n, 1, 1);
    MTLSize group = MTLSizeMake(tg, 1, 1);
    [e dispatchThreads:grid threadsPerThreadgroup:group];
}

static void mt_disp_groups(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pso, uint64_t groups) {
    if (groups == 0) return;
    [e setComputePipelineState:pso];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int32_t marrow_metal_train_init(void) {
    @autoreleasepool {
        if (g_mt_ready) return 0;
        int32_t rc = marrow_metal_init();
        if (rc != 0) return rc;
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        g_mt_lib = [g_device newLibraryWithSource:kMarrowTrainMslSource options:opts error:&err];
        if (!g_mt_lib) {
            fprintf(stderr, "marrow_mt: MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return -10;
        }
        g_mt_zero = mt_build_pso(@"mt_zero_f32");
        g_mt_add = mt_build_pso(@"mt_add_f32");
        g_mt_add_ip = mt_build_pso(@"mt_add_inplace_f32");
        g_mt_scale = mt_build_pso(@"mt_scale_f32");
        g_mt_add_rb = mt_build_pso(@"mt_add_row_bias_f32");
        g_mt_sum_r = mt_build_pso(@"mt_sum_rows_f32");
        g_mt_f32_to_f16 = mt_build_pso(@"mt_f32_to_f16");
        g_mt_f16_to_f32 = mt_build_pso(@"mt_f16_to_f32");
        g_mt_f16_accum_f32 = mt_build_pso(@"mt_f16_accum_f32");
        g_mt_relu_f = mt_build_pso(@"mt_relu_fwd");
        g_mt_relu_b = mt_build_pso(@"mt_relu_bwd");
        g_mt_silu_f = mt_build_pso(@"mt_silu_fwd");
        g_mt_silu_b = mt_build_pso(@"mt_silu_bwd");
        g_mt_swi_f = mt_build_pso(@"mt_swiglu_fwd");
        g_mt_swi_b = mt_build_pso(@"mt_swiglu_bwd");
        g_mt_rms_f = mt_build_pso(@"mt_rmsnorm_fwd");
        g_mt_rms_bdx = mt_build_pso(@"mt_rmsnorm_bwd_dx");
        g_mt_rms_bdw = mt_build_pso(@"mt_rmsnorm_bwd_dw");
        g_mt_bn_f = mt_build_pso(@"mt_bn2d_fwd");
        g_mt_bn_b = mt_build_pso(@"mt_bn2d_bwd");
        g_mt_rope_f = mt_build_pso(@"mt_rope_fwd");
        g_mt_rope_b = mt_build_pso(@"mt_rope_bwd");
        g_mt_sdpa_f = mt_build_pso(@"mt_sdpa_fwd");
        g_mt_sdpa_d = mt_build_pso(@"mt_sdpa_bwd_delta");
        g_mt_sdpa_dq = mt_build_pso(@"mt_sdpa_bwd_dq");
        g_mt_sdpa_dkv = mt_build_pso(@"mt_sdpa_bwd_dkv");
        g_mt_qkv_sp = mt_build_pso(@"mt_qkv_split_f32");
        g_mt_qkv_mg = mt_build_pso(@"mt_qkv_merge_f32");
        g_mt_im2col = mt_build_pso(@"mt_im2col_nhwc_f32");
        g_mt_col2im = mt_build_pso(@"mt_col2im_nhwc_f32");
        g_mt_nhwc2nchw = mt_build_pso(@"mt_nhwc_to_nchw_bias_f32");
        g_mt_nchw2nhwc = mt_build_pso(@"mt_nchw_to_nhwc_f32");
        g_mt_gap_f = mt_build_pso(@"mt_gap_fwd");
        g_mt_gap_b = mt_build_pso(@"mt_gap_bwd");
        g_mt_emb_f = mt_build_pso(@"mt_emb_fwd");
        g_mt_emb_b = mt_build_pso(@"mt_emb_bwd");
        g_mt_ce_fb = mt_build_pso(@"mt_ce_fwd_bwd");
        g_mt_gnorm = mt_build_pso(@"mt_grad_norm_sq_check_f32");
        g_mt_gunscale = mt_build_pso(@"mt_grad_unscale_clip_f32");
        g_mt_adamw = mt_build_pso(@"mt_adamw_step_f32");
        g_mt_adamw_cond = mt_build_pso(@"mt_adamw_step_cond_f32");
        if (!g_mt_zero || !g_mt_sdpa_dkv || !g_mt_adamw || !g_mt_adamw_cond || !g_mt_bn_b || !g_mt_ce_fb) return -11;
        g_mt_ready = 1;
        return 0;
    }
}

int32_t marrow_metal_train_alloc(uint64_t bytes, uint64_t *out_ptr) {
    if (!g_mt_ready) { int32_t rc = marrow_metal_train_init(); if (rc != 0) return rc; }
    uint64_t need = (bytes == 0u) ? 256u : ((bytes + 255u) & ~((uint64_t)255u));
    int32_t best = -1;
    uint64_t best_sz = UINT64_MAX;
    for (int32_t i = 0; i < g_mt_slot_len; ++i) {
        if (!g_mt_slots[i].in_use && g_mt_slots[i].bytes >= need && g_mt_slots[i].bytes < best_sz) {
            best = i; best_sz = g_mt_slots[i].bytes; if (best_sz == need) break;
        }
    }
    if (best >= 0) {
        g_mt_slots[best].in_use = 1;
        g_mt_live_allocs += 1u;
        *out_ptr = (uint64_t)(best + 1);
        return 0;
    }
    if (g_mt_slot_len >= g_mt_slot_cap) {
        int32_t new_cap = (g_mt_slot_cap == 0) ? MT_POOL_INIT_CAP : (g_mt_slot_cap * 2);
        MtSlot *np = (MtSlot *)realloc(g_mt_slots, (size_t)new_cap * sizeof(MtSlot));
        if (!np) return -1;
        g_mt_slots = np;
        g_mt_slot_cap = new_cap;
    }
    id<MTLBuffer> buf = [g_device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
    if (!buf) return -2;
    g_mt_slots[g_mt_slot_len].buf = (__bridge_retained void *)buf;
    g_mt_slots[g_mt_slot_len].bytes = need;
    g_mt_slots[g_mt_slot_len].in_use = 1;
    g_mt_slot_len += 1;
    g_mt_live_allocs += 1u;
    *out_ptr = (uint64_t)g_mt_slot_len;
    return 0;
}

void marrow_metal_train_free(uint64_t ptr) {
    if (ptr == 0 || ptr > (uint64_t)g_mt_slot_len) return;
    if (g_mt_slots[ptr - 1u].in_use) {
        g_mt_slots[ptr - 1u].in_use = 0;
        if (g_mt_live_allocs > 0) g_mt_live_allocs -= 1u;
    }
}

uint64_t marrow_metal_train_live_allocs(void) { return g_mt_live_allocs; }

static double g_mt_cb_t0 = 0.0;
static int32_t g_mt_cb_used_mpsgraph = 0;

static void mt_flush_cb(void) {
    if (!g_mt_cb) return;
    mt_end_enc();
    double t0 = CFAbsoluteTimeGetCurrent();
    [g_mt_cb commit];
    [g_mt_cb waitUntilCompleted];
    double t1 = CFAbsoluteTimeGetCurrent();
    double gs = (g_mt_cb_used_mpsgraph == 0 && g_mt_cb.rootCommandBuffer == g_mt_cb.commandBuffer)
        ? ([g_mt_cb.commandBuffer GPUEndTime] - [g_mt_cb.commandBuffer GPUStartTime])
        : 0.0;
    double fallback_s = (g_mt_cb_t0 > 0.0) ? (t1 - g_mt_cb_t0) : (t1 - t0);
    g_mt_accum_ms += ((gs > 0.0) ? gs : fallback_s) * 1000.0;
    g_mt_cb = nil;
    g_mt_cb_t0 = 0.0;
    g_mt_cb_used_mpsgraph = 0;
}

int32_t marrow_metal_train_begin_step(void) {
    if (g_mt_cb) mt_flush_cb();
    g_mt_accum_ms = 0.0;
    g_mt_cb_used_mpsgraph = 0;
    g_mt_cb_t0 = CFAbsoluteTimeGetCurrent();
    g_mt_cb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
    g_mt_enc = nil;
    return 0;
}

int32_t marrow_metal_train_end_step(double *out_ms) {
    mt_flush_cb();
    if (out_ms) *out_ms = g_mt_accum_ms;
    return 0;
}

int32_t marrow_metal_train_sync(void) {
    mt_flush_cb();
    return 0;
}

int32_t marrow_metal_train_h2d_f32(uint64_t dst, const float *src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    mt_flush_cb();
    id<MTLBuffer> b = mt_buf(dst); if (!b) return -1;
    memcpy([b contents], src, (size_t)numel * 4u);
    return 0;
}

int32_t marrow_metal_train_h2d_u32(uint64_t dst, const uint32_t *src, uint64_t numel) {
    if (numel == 0 || !src) return 0;
    mt_flush_cb();
    id<MTLBuffer> b = mt_buf(dst); if (!b) return -1;
    memcpy([b contents], src, (size_t)numel * 4u);
    return 0;
}

int32_t marrow_metal_train_h2d_bytes(uint64_t dst, const uint8_t *src, uint64_t bytes) {
    if (bytes == 0 || !src) return 0;
    mt_flush_cb();
    id<MTLBuffer> b = mt_buf(dst); if (!b) return -1;
    if ((uint64_t)[b length] < bytes) return -2;
    memcpy([b contents], src, (size_t)bytes);
    return 0;
}

int32_t marrow_metal_train_d2h_f32(float *dst, uint64_t src, uint64_t numel) {
    if (numel == 0 || !dst) return 0;
    mt_flush_cb();
    id<MTLBuffer> b = mt_buf(src); if (!b) return -1;
    memcpy(dst, [b contents], (size_t)numel * 4u);
    return 0;
}

int32_t marrow_metal_train_d2h_u32(uint32_t *dst, uint64_t src, uint64_t numel) {
    if (numel == 0 || !dst) return 0;
    mt_flush_cb();
    id<MTLBuffer> b = mt_buf(src); if (!b) return -1;
    memcpy(dst, [b contents], (size_t)numel * 4u);
    return 0;
}

int32_t marrow_metal_train_d2h_bytes(uint8_t *dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0 || !dst) return 0;
    mt_flush_cb();
    id<MTLBuffer> b = mt_buf(src); if (!b) return -1;
    if ((uint64_t)[b length] < bytes) return -2;
    memcpy(dst, [b contents], (size_t)bytes);
    return 0;
}

int32_t marrow_metal_train_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0 || dst == src) return 0;
    mt_flush_cb();
    id<MTLBuffer> bd = mt_buf(dst), bs = mt_buf(src); if (!bd || !bs) return -1;
    memcpy([bd contents], [bs contents], (size_t)bytes);
    return 0;
}

typedef struct {
    int32_t valid;
    int32_t ta, tb, is_f16;
    uint64_t m, n, k;
    uint32_t alpha_bits, beta_bits;
    uint64_t last_used;
    void *mm;
    void *da;
    void *db;
    void *dc;
} MtGemmCacheEntry;

typedef struct {
    int32_t valid;
    void *buf_ptr;
    NSUInteger rows, cols;
    int32_t is_f16;
    uint64_t last_used;
    void *mat;
} MtMatCacheEntry;

#define MT_GEMM_CACHE_MAX 256
#define MT_MAT_CACHE_MAX 512
static MtGemmCacheEntry g_mt_gemm_cache[MT_GEMM_CACHE_MAX];
static MtMatCacheEntry g_mt_mat_cache[MT_MAT_CACHE_MAX];
static uint64_t g_mt_gemm_clock = 0;
static uint64_t g_mt_mat_clock = 0;

static void mt_invalidate_mat_cache(void *buf_ptr) {
    if (!buf_ptr) return;
    for (int32_t i = 0; i < MT_MAT_CACHE_MAX; ++i) {
        if (g_mt_mat_cache[i].valid && g_mt_mat_cache[i].buf_ptr == buf_ptr) {
            id _old = (__bridge_transfer id)g_mt_mat_cache[i].mat; (void)_old;
            g_mt_mat_cache[i].valid = 0;
            g_mt_mat_cache[i].buf_ptr = NULL;
            g_mt_mat_cache[i].last_used = 0;
            g_mt_mat_cache[i].mat = NULL;
        }
    }
}

static MPSMatrix *mt_get_cached_mat(id<MTLBuffer> buf, NSUInteger rows, NSUInteger cols, int32_t is_f16, MPSMatrixDescriptor *desc) {
    void *bp = (__bridge void *)buf;
    g_mt_mat_clock += 1u;
    for (int32_t i = 0; i < MT_MAT_CACHE_MAX; ++i) {
        MtMatCacheEntry *e = &g_mt_mat_cache[i];
        if (e->valid && e->buf_ptr == bp && e->rows == rows && e->cols == cols && e->is_f16 == is_f16) {
            e->last_used = g_mt_mat_clock;
            return (__bridge MPSMatrix *)e->mat;
        }
    }
    MPSMatrix *mat = [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
    int32_t slot = -1;
    uint64_t oldest_tick = UINT64_MAX;
    int32_t oldest_slot = 0;
    for (int32_t i = 0; i < MT_MAT_CACHE_MAX; ++i) {
        if (!g_mt_mat_cache[i].valid) { slot = i; break; }
        if (g_mt_mat_cache[i].last_used < oldest_tick) {
            oldest_tick = g_mt_mat_cache[i].last_used;
            oldest_slot = i;
        }
    }
    if (slot < 0) {
        slot = oldest_slot;
        if (g_mt_mat_cache[slot].mat) {
            id _old = (__bridge_transfer id)g_mt_mat_cache[slot].mat; (void)_old;
        }
    }
    g_mt_mat_cache[slot].valid = 1;
    g_mt_mat_cache[slot].buf_ptr = bp;
    g_mt_mat_cache[slot].rows = rows;
    g_mt_mat_cache[slot].cols = cols;
    g_mt_mat_cache[slot].is_f16 = is_f16;
    g_mt_mat_cache[slot].last_used = g_mt_mat_clock;
    g_mt_mat_cache[slot].mat = (__bridge_retained void *)mat;
    return mat;
}

static MtGemmCacheEntry *mt_get_gemm_entry(int32_t ta, int32_t tb, uint64_t m, uint64_t n, uint64_t k, float alpha, float beta, int32_t is_f16) {
    uint32_t ab = 0, bb = 0;
    memcpy(&ab, &alpha, 4);
    memcpy(&bb, &beta, 4);
    g_mt_gemm_clock += 1u;
    for (int32_t i = 0; i < MT_GEMM_CACHE_MAX; ++i) {
        MtGemmCacheEntry *e = &g_mt_gemm_cache[i];
        if (e->valid && e->ta == ta && e->tb == tb && e->is_f16 == is_f16 &&
            e->m == m && e->n == n && e->k == k && e->alpha_bits == ab && e->beta_bits == bb) {
            e->last_used = g_mt_gemm_clock;
            return e;
        }
    }
    int32_t slot = -1;
    uint64_t oldest_tick = UINT64_MAX;
    int32_t oldest_slot = 0;
    for (int32_t i = 0; i < MT_GEMM_CACHE_MAX; ++i) {
        if (!g_mt_gemm_cache[i].valid) { slot = i; break; }
        if (g_mt_gemm_cache[i].last_used < oldest_tick) {
            oldest_tick = g_mt_gemm_cache[i].last_used;
            oldest_slot = i;
        }
    }
    if (slot < 0) {
        slot = oldest_slot;
        MtGemmCacheEntry *ev = &g_mt_gemm_cache[slot];
        if (ev->valid) {
            if (ev->mm) { id _m = (__bridge_transfer id)ev->mm; (void)_m; }
            if (ev->da) { id _a = (__bridge_transfer id)ev->da; (void)_a; }
            if (ev->db) { id _b = (__bridge_transfer id)ev->db; (void)_b; }
            if (ev->dc) { id _c = (__bridge_transfer id)ev->dc; (void)_c; }
            memset(ev, 0, sizeof(MtGemmCacheEntry));
        }
    }
    NSUInteger ar = ta ? (NSUInteger)k : (NSUInteger)m;
    NSUInteger ac = ta ? (NSUInteger)m : (NSUInteger)k;
    NSUInteger br = tb ? (NSUInteger)n : (NSUInteger)k;
    NSUInteger bc_cols = tb ? (NSUInteger)k : (NSUInteger)n;
    size_t esz = is_f16 ? 2u : 4u;
    MPSDataType dt = is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:ar columns:ac rowBytes:ac * esz dataType:dt];
    MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:br columns:bc_cols rowBytes:bc_cols * esz dataType:dt];
    MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * esz dataType:dt];
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:g_device transposeLeft:(ta != 0) transposeRight:(tb != 0)
        resultRows:(NSUInteger)m resultColumns:(NSUInteger)n interiorColumns:(NSUInteger)k alpha:alpha beta:beta];
    MtGemmCacheEntry *e = &g_mt_gemm_cache[slot];
    e->valid = 1;
    e->ta = ta; e->tb = tb; e->is_f16 = is_f16;
    e->m = m; e->n = n; e->k = k;
    e->alpha_bits = ab; e->beta_bits = bb;
    e->last_used = g_mt_gemm_clock;
    e->mm = (__bridge_retained void *)mm;
    e->da = (__bridge_retained void *)da;
    e->db = (__bridge_retained void *)db;
    e->dc = (__bridge_retained void *)dc;
    return e;
}

static id<MTLBuffer> mt_ensure_f16(id<MTLBuffer> __strong *slot, size_t need) {
    if (*slot && [*slot length] >= need) return *slot;
    if (*slot) mt_invalidate_mat_cache((__bridge void *)*slot);
    size_t cap = (need + 4095u) & ~((size_t)4095u);
    *slot = [g_device newBufferWithLength:cap options:MTLResourceStorageModeShared];
    return *slot;
}

void marrow_metal_train_reset_prec_stats(void) { g_mt_f16_hits = 0u; g_mt_f32_hits = 0u; }
uint64_t marrow_metal_train_get_f16_hits(void) { return g_mt_f16_hits; }
uint64_t marrow_metal_train_get_f32_hits(void) { return g_mt_f32_hits; }

int32_t marrow_metal_train_gemm_f32(int32_t ta, int32_t tb, uint64_t m, uint64_t n, uint64_t k, float alpha, uint64_t a_h, uint64_t b_h, float beta, uint64_t c_h, int32_t prec) {
    id<MTLBuffer> ba = mt_buf(a_h), bb = mt_buf(b_h), bc = mt_buf(c_h);
    if (!ba || !bb || !bc) return -1;
    if (!g_mt_cb) g_mt_cb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
    NSUInteger ar = ta ? (NSUInteger)k : (NSUInteger)m;
    NSUInteger ac = ta ? (NSUInteger)m : (NSUInteger)k;
    NSUInteger br = tb ? (NSUInteger)n : (NSUInteger)k;
    NSUInteger bc_cols = tb ? (NSUInteger)k : (NSUInteger)n;
    uint64_t min_dim = m < n ? (m < k ? m : k) : (n < k ? n : k);
    if (prec == 2 && (beta == 0.0f || beta == 1.0f) && min_dim >= 64ULL && (m * n * k) >= 4000000ULL) {
        uint64_t na = m * k, nb = k * n, nc = m * n;
        id<MTLBuffer> a16 = mt_ensure_f16(&g_mt_a16, (size_t)na * 2u);
        id<MTLBuffer> b16 = mt_ensure_f16(&g_mt_b16, (size_t)nb * 2u);
        id<MTLBuffer> c16 = mt_ensure_f16(&g_mt_c16, (size_t)nc * 2u);
        id<MTLComputeCommandEncoder> e = mt_enc();
        [e setBuffer:ba offset:0 atIndex:0]; [e setBuffer:a16 offset:0 atIndex:1]; [e setBytes:&na length:8 atIndex:2];
        mt_disp_1d(e, g_mt_f32_to_f16, na);
        [e setBuffer:bb offset:0 atIndex:0]; [e setBuffer:b16 offset:0 atIndex:1]; [e setBytes:&nb length:8 atIndex:2];
        mt_disp_1d(e, g_mt_f32_to_f16, nb);
        mt_end_enc();
        MtGemmCacheEntry *ge = mt_get_gemm_entry(ta, tb, m, n, k, alpha, 0.0f, 1);
        if (ge) {
            MPSMatrix *ma = mt_get_cached_mat(a16, ar, ac, 1, (__bridge MPSMatrixDescriptor *)ge->da);
            MPSMatrix *mb = mt_get_cached_mat(b16, br, bc_cols, 1, (__bridge MPSMatrixDescriptor *)ge->db);
            MPSMatrix *mc = mt_get_cached_mat(c16, (NSUInteger)m, (NSUInteger)n, 1, (__bridge MPSMatrixDescriptor *)ge->dc);
            [(__bridge MPSMatrixMultiplication *)ge->mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
            id<MTLComputeCommandEncoder> e2 = mt_enc();
            [e2 setBuffer:c16 offset:0 atIndex:0]; [e2 setBuffer:bc offset:0 atIndex:1]; [e2 setBytes:&nc length:8 atIndex:2];
            mt_disp_1d(e2, (beta == 1.0f) ? g_mt_f16_accum_f32 : g_mt_f16_to_f32, nc);
            g_mt_f16_hits += 1u;
            return 0;
        }
    }
    mt_end_enc();
    MtGemmCacheEntry *ge = mt_get_gemm_entry(ta, tb, m, n, k, alpha, beta, 0);
    if (ge) {
        MPSMatrix *ma = mt_get_cached_mat(ba, ar, ac, 0, (__bridge MPSMatrixDescriptor *)ge->da);
        MPSMatrix *mb = mt_get_cached_mat(bb, br, bc_cols, 0, (__bridge MPSMatrixDescriptor *)ge->db);
        MPSMatrix *mc = mt_get_cached_mat(bc, (NSUInteger)m, (NSUInteger)n, 0, (__bridge MPSMatrixDescriptor *)ge->dc);
        [(__bridge MPSMatrixMultiplication *)ge->mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        g_mt_f32_hits += 1u;
        return 0;
    }
    @autoreleasepool {
        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:ar columns:ac rowBytes:ac * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:br columns:bc_cols rowBytes:bc_cols * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * 4u dataType:MPSDataTypeFloat32];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:bc descriptor:dc];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_device transposeLeft:(ta != 0) transposeRight:(tb != 0) resultRows:(NSUInteger)m resultColumns:(NSUInteger)n interiorColumns:(NSUInteger)k alpha:alpha beta:beta];
        [mm encodeToCommandBuffer:g_mt_cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        g_mt_f32_hits += 1u;
        return 0;
    }
}

void marrow_metal_train_zero(uint64_t out, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(out) offset:0 atIndex:0]; [e setBytes:&n length:8 atIndex:1];
    mt_disp_1d(e, g_mt_zero, n);
}
void marrow_metal_train_add(uint64_t a, uint64_t b, uint64_t out, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(a) offset:0 atIndex:0]; [e setBuffer:mt_buf(b) offset:0 atIndex:1];
    [e setBuffer:mt_buf(out) offset:0 atIndex:2]; [e setBytes:&n length:8 atIndex:3];
    mt_disp_1d(e, g_mt_add, n);
}
void marrow_metal_train_add_inplace(uint64_t dst, uint64_t src, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dst) offset:0 atIndex:0]; [e setBuffer:mt_buf(src) offset:0 atIndex:1]; [e setBytes:&n length:8 atIndex:2];
    mt_disp_1d(e, g_mt_add_ip, n);
}
void marrow_metal_train_scale(uint64_t inp, uint64_t out, float s, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:mt_buf(out) offset:0 atIndex:1];
    [e setBytes:&s length:4 atIndex:2]; [e setBytes:&n length:8 atIndex:3];
    mt_disp_1d(e, g_mt_scale, n);
}
void marrow_metal_train_add_row_bias(uint64_t out, uint64_t bias, uint64_t rows, uint64_t cols) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(out) offset:0 atIndex:0]; [e setBuffer:mt_buf(bias) offset:0 atIndex:1];
    [e setBytes:&rows length:8 atIndex:2]; [e setBytes:&cols length:8 atIndex:3];
    mt_disp_1d(e, g_mt_add_rb, rows * cols);
}
void marrow_metal_train_sum_rows(uint64_t inp, uint64_t out, uint64_t rows, uint64_t cols) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:mt_buf(out) offset:0 atIndex:1];
    [e setBytes:&rows length:8 atIndex:2]; [e setBytes:&cols length:8 atIndex:3];
    mt_disp_1d(e, g_mt_sum_r, cols);
}
void marrow_metal_train_relu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(x) offset:0 atIndex:0]; [e setBuffer:mt_buf(y) offset:0 atIndex:1]; [e setBytes:&n length:8 atIndex:2];
    mt_disp_1d(e, g_mt_relu_f, n);
}
void marrow_metal_train_relu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(x) offset:0 atIndex:1];
    [e setBuffer:mt_buf(dx) offset:0 atIndex:2]; [e setBytes:&n length:8 atIndex:3];
    mt_disp_1d(e, g_mt_relu_b, n);
}
void marrow_metal_train_silu_fwd(uint64_t x, uint64_t y, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(x) offset:0 atIndex:0]; [e setBuffer:mt_buf(y) offset:0 atIndex:1]; [e setBytes:&n length:8 atIndex:2];
    mt_disp_1d(e, g_mt_silu_f, n);
}
void marrow_metal_train_silu_bwd(uint64_t dy, uint64_t x, uint64_t dx, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(x) offset:0 atIndex:1];
    [e setBuffer:mt_buf(dx) offset:0 atIndex:2]; [e setBytes:&n length:8 atIndex:3];
    mt_disp_1d(e, g_mt_silu_b, n);
}
void marrow_metal_train_swiglu_fwd(uint64_t gate, uint64_t up, uint64_t out, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(gate) offset:0 atIndex:0]; [e setBuffer:mt_buf(up) offset:0 atIndex:1];
    [e setBuffer:mt_buf(out) offset:0 atIndex:2]; [e setBytes:&n length:8 atIndex:3];
    mt_disp_1d(e, g_mt_swi_f, n);
}
void marrow_metal_train_swiglu_bwd(uint64_t dout, uint64_t gate, uint64_t up, uint64_t dg, uint64_t du, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dout) offset:0 atIndex:0]; [e setBuffer:mt_buf(gate) offset:0 atIndex:1];
    [e setBuffer:mt_buf(up) offset:0 atIndex:2]; [e setBuffer:mt_buf(dg) offset:0 atIndex:3];
    [e setBuffer:mt_buf(du) offset:0 atIndex:4]; [e setBytes:&n length:8 atIndex:5];
    mt_disp_1d(e, g_mt_swi_b, n);
}
void marrow_metal_train_rmsnorm_fwd(uint64_t x, uint64_t w, uint64_t y, uint64_t rstd, uint64_t rows, uint64_t cols, float eps) {
    struct { uint64_t rows, cols; float eps; } p = { rows, cols, eps };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(x) offset:0 atIndex:0]; [e setBuffer:mt_buf(w) offset:0 atIndex:1];
    [e setBuffer:mt_buf(y) offset:0 atIndex:2]; [e setBuffer:mt_buf(rstd) offset:0 atIndex:3];
    [e setBytes:&p length:sizeof(p) atIndex:4];
    mt_disp_groups(e, g_mt_rms_f, rows);
}
void marrow_metal_train_rmsnorm_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t rstd, uint64_t dx, uint64_t dw, uint64_t rows, uint64_t cols) {
    struct { uint64_t rows, cols; float eps; } p = { rows, cols, 0.0f };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(x) offset:0 atIndex:1];
    [e setBuffer:mt_buf(w) offset:0 atIndex:2]; [e setBuffer:mt_buf(rstd) offset:0 atIndex:3];
    [e setBuffer:mt_buf(dx) offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
    mt_disp_groups(e, g_mt_rms_bdx, rows);
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(x) offset:0 atIndex:1];
    [e setBuffer:mt_buf(rstd) offset:0 atIndex:2]; [e setBuffer:mt_buf(dw) offset:0 atIndex:3];
    [e setBytes:&p length:sizeof(p) atIndex:4];
    mt_disp_1d(e, g_mt_rms_bdw, cols);
}
void marrow_metal_train_bn2d_fwd(uint64_t x, uint64_t w, uint64_t b, uint64_t rm, uint64_t rv, uint64_t y, uint64_t sm, uint64_t sr, uint64_t batch, uint64_t ch, uint64_t hw, float eps, float mom, int32_t tr) {
    struct { uint64_t batch, ch, hw; float eps, momentum; int32_t training; } p = { batch, ch, hw, eps, mom, tr };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(x) offset:0 atIndex:0]; [e setBuffer:mt_buf(w) offset:0 atIndex:1];
    [e setBuffer:mt_buf(b) offset:0 atIndex:2]; [e setBuffer:mt_buf(rm) offset:0 atIndex:3];
    [e setBuffer:mt_buf(rv) offset:0 atIndex:4]; [e setBuffer:mt_buf(y) offset:0 atIndex:5];
    [e setBuffer:mt_buf(sm) offset:0 atIndex:6]; [e setBuffer:mt_buf(sr) offset:0 atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    mt_disp_groups(e, g_mt_bn_f, ch);
}
void marrow_metal_train_bn2d_bwd(uint64_t dy, uint64_t x, uint64_t w, uint64_t sm, uint64_t sr, uint64_t dx, uint64_t dw, uint64_t db, uint64_t batch, uint64_t ch, uint64_t hw) {
    struct { uint64_t batch, ch, hw; float eps, momentum; int32_t training; } p = { batch, ch, hw, 0.0f, 0.0f, 1 };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(x) offset:0 atIndex:1];
    [e setBuffer:mt_buf(w) offset:0 atIndex:2]; [e setBuffer:mt_buf(sm) offset:0 atIndex:3];
    [e setBuffer:mt_buf(sr) offset:0 atIndex:4]; [e setBuffer:mt_buf(dx) offset:0 atIndex:5];
    [e setBuffer:mt_buf(dw) offset:0 atIndex:6]; [e setBuffer:mt_buf(db) offset:0 atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    mt_disp_groups(e, g_mt_bn_b, ch);
}
void marrow_metal_train_rope_fwd(uint64_t x, uint64_t y, uint64_t tr, uint64_t sl, uint64_t hd, float th) {
    struct { uint64_t total_rows, seq_len, head_dim; float theta; } p = { tr, sl, hd, th };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(x) offset:0 atIndex:0]; [e setBuffer:mt_buf(y) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_rope_f, tr);
}
void marrow_metal_train_rope_bwd(uint64_t dy, uint64_t dx, uint64_t tr, uint64_t sl, uint64_t hd, float th) {
    struct { uint64_t total_rows, seq_len, head_dim; float theta; } p = { tr, sl, hd, th };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(dx) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_rope_b, tr);
}
void marrow_metal_train_sdpa_fwd(uint64_t q, uint64_t k, uint64_t v, uint64_t out, uint64_t lse, uint64_t batch, uint64_t heads, uint64_t kvh, uint64_t sq, uint64_t sk, uint64_t hd, int32_t ic, float sc) {
    struct { uint64_t batch, heads, kv_heads, seq_q, seq_k, head_dim; int32_t is_causal; float scale; } p = { batch, heads, kvh, sq, sk, hd, ic, sc };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(q) offset:0 atIndex:0]; [e setBuffer:mt_buf(k) offset:0 atIndex:1];
    [e setBuffer:mt_buf(v) offset:0 atIndex:2]; [e setBuffer:mt_buf(out) offset:0 atIndex:3];
    [e setBuffer:mt_buf(lse) offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
    [e setComputePipelineState:g_mt_sdpa_f];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch * heads * sq), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
void marrow_metal_train_sdpa_bwd(uint64_t dout, uint64_t out, uint64_t q, uint64_t k, uint64_t v, uint64_t lse, uint64_t delta, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t batch, uint64_t heads, uint64_t kvh, uint64_t sq, uint64_t sk, uint64_t hd, int32_t ic, float sc) {
    struct { uint64_t batch, heads, kv_heads, seq_q, seq_k, head_dim; int32_t is_causal; float scale; } p = { batch, heads, kvh, sq, sk, hd, ic, sc };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dout) offset:0 atIndex:0]; [e setBuffer:mt_buf(out) offset:0 atIndex:1];
    [e setBuffer:mt_buf(delta) offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
    mt_disp_1d(e, g_mt_sdpa_d, batch * heads * sq);
    [e setBuffer:mt_buf(dout) offset:0 atIndex:0]; [e setBuffer:mt_buf(q) offset:0 atIndex:1];
    [e setBuffer:mt_buf(k) offset:0 atIndex:2]; [e setBuffer:mt_buf(v) offset:0 atIndex:3];
    [e setBuffer:mt_buf(lse) offset:0 atIndex:4]; [e setBuffer:mt_buf(delta) offset:0 atIndex:5];
    [e setBuffer:mt_buf(dq) offset:0 atIndex:6]; [e setBytes:&p length:sizeof(p) atIndex:7];
    [e setComputePipelineState:g_mt_sdpa_dq];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch * heads * sq), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e setBuffer:mt_buf(dout) offset:0 atIndex:0]; [e setBuffer:mt_buf(q) offset:0 atIndex:1];
    [e setBuffer:mt_buf(k) offset:0 atIndex:2]; [e setBuffer:mt_buf(v) offset:0 atIndex:3];
    [e setBuffer:mt_buf(lse) offset:0 atIndex:4]; [e setBuffer:mt_buf(delta) offset:0 atIndex:5];
    [e setBuffer:mt_buf(dk) offset:0 atIndex:6]; [e setBuffer:mt_buf(dv) offset:0 atIndex:7];
    [e setBytes:&p length:sizeof(p) atIndex:8];
    [e setComputePipelineState:g_mt_sdpa_dkv];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch * kvh * sk), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
void marrow_metal_train_qkv_split(uint64_t inp, uint64_t out, uint64_t b, uint64_t sl, uint64_t h, uint64_t hd) {
    struct { uint64_t b, s, h, d; } p = { b, sl, h, hd };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:mt_buf(out) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_qkv_sp, b * sl * h * hd);
}
void marrow_metal_train_qkv_merge(uint64_t inp, uint64_t out, uint64_t b, uint64_t sl, uint64_t h, uint64_t hd) {
    struct { uint64_t b, s, h, d; } p = { b, sl, h, hd };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:mt_buf(out) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_qkv_mg, b * sl * h * hd);
}
void marrow_metal_train_im2col_nhwc(uint64_t inp, uint64_t col, uint64_t b, uint64_t ci, uint64_t hi, uint64_t wi, uint64_t kh, uint64_t kw, uint64_t ho, uint64_t wo, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    struct { uint64_t b, ci, hi, wi, kh, kw, ho, wo; int32_t sh, sw, ph, pw; } p = { b, ci, hi, wi, kh, kw, ho, wo, sh, sw, ph, pw };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:mt_buf(col) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_im2col, b * ho * wo * ci * kh * kw);
}
void marrow_metal_train_col2im_nhwc(uint64_t col, uint64_t dx, uint64_t b, uint64_t ci, uint64_t hi, uint64_t wi, uint64_t kh, uint64_t kw, uint64_t ho, uint64_t wo, int32_t sh, int32_t sw, int32_t ph, int32_t pw) {
    struct { uint64_t b, ci, hi, wi, kh, kw, ho, wo; int32_t sh, sw, ph, pw; } p = { b, ci, hi, wi, kh, kw, ho, wo, sh, sw, ph, pw };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(col) offset:0 atIndex:0]; [e setBuffer:mt_buf(dx) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_col2im, b * ci * hi * wi);
}
void marrow_metal_train_nhwc_to_nchw_bias(uint64_t inp, uint64_t bias, int32_t hb, uint64_t out, uint64_t b, uint64_t ch, uint64_t hw) {
    struct { uint64_t b, ch, hw; int32_t hb; } p = { b, ch, hw, hb };
    id<MTLBuffer> bb = (hb != 0 && bias != 0) ? mt_buf(bias) : mt_buf(inp);
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:bb offset:0 atIndex:1]; [e setBuffer:mt_buf(out) offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
    mt_disp_1d(e, g_mt_nhwc2nchw, b * ch * hw);
}
void marrow_metal_train_nchw_to_nhwc(uint64_t inp, uint64_t out, uint64_t b, uint64_t ch, uint64_t hw) {
    struct { uint64_t b, ch, hw; int32_t hb; } p = { b, ch, hw, 0 };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(inp) offset:0 atIndex:0]; [e setBuffer:mt_buf(out) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_nchw2nhwc, b * ch * hw);
}
void marrow_metal_train_gap_fwd(uint64_t x, uint64_t y, uint64_t b, uint64_t ch, uint64_t hw) {
    struct { uint64_t b, ch, hw; int32_t hb; } p = { b, ch, hw, 0 };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(x) offset:0 atIndex:0]; [e setBuffer:mt_buf(y) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_gap_f, b * ch);
}
void marrow_metal_train_gap_bwd(uint64_t dy, uint64_t dx, uint64_t b, uint64_t ch, uint64_t hw) {
    struct { uint64_t b, ch, hw; int32_t hb; } p = { b, ch, hw, 0 };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dy) offset:0 atIndex:0]; [e setBuffer:mt_buf(dx) offset:0 atIndex:1]; [e setBytes:&p length:sizeof(p) atIndex:2];
    mt_disp_1d(e, g_mt_gap_b, b * ch * hw);
}
void marrow_metal_train_emb_fwd(uint64_t w, uint64_t ids, uint64_t out, uint64_t n_ids, uint64_t dim) {
    struct { uint64_t n_ids, dim; } p = { n_ids, dim };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(w) offset:0 atIndex:0]; [e setBuffer:mt_buf(ids) offset:0 atIndex:1]; [e setBuffer:mt_buf(out) offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
    mt_disp_1d(e, g_mt_emb_f, n_ids * dim);
}
void marrow_metal_train_emb_bwd(uint64_t dout, uint64_t ids, uint64_t dw, uint64_t n_ids, uint64_t dim) {
    struct { uint64_t n_ids, dim; } p = { n_ids, dim };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(dout) offset:0 atIndex:0]; [e setBuffer:mt_buf(ids) offset:0 atIndex:1]; [e setBuffer:mt_buf(dw) offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
    mt_disp_1d(e, g_mt_emb_b, n_ids * dim);
}
void marrow_metal_train_ce_fwd_bwd(uint64_t logits, uint64_t targets, uint64_t dlogits, uint64_t loss_out, uint64_t rows, uint64_t vocab, float ls) {
    marrow_metal_train_zero(loss_out, 1u);
    struct { uint64_t rows, vocab; float ls; } p = { rows, vocab, ls };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(logits) offset:0 atIndex:0]; [e setBuffer:mt_buf(targets) offset:0 atIndex:1];
    [e setBuffer:mt_buf(dlogits) offset:0 atIndex:2]; [e setBuffer:mt_buf(loss_out) offset:0 atIndex:3];
    [e setBytes:&p length:sizeof(p) atIndex:4];
    mt_disp_groups(e, g_mt_ce_fb, rows);
}
void marrow_metal_train_grad_norm_sq_check(uint64_t g, uint64_t norm_sq, uint64_t found_inf, uint64_t n) {
    if (n == 0) return;
    uint64_t groups = (n + 255u) / 256u;
    if (groups > 64u) groups = 64u;
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(g) offset:0 atIndex:0]; [e setBuffer:mt_buf(norm_sq) offset:0 atIndex:1];
    [e setBuffer:mt_buf(found_inf) offset:0 atIndex:2]; [e setBytes:&n length:8 atIndex:3];
    mt_disp_groups(e, g_mt_gnorm, groups);
}
void marrow_metal_train_grad_unscale_clip(uint64_t g, float s, uint64_t n) {
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(g) offset:0 atIndex:0]; [e setBytes:&s length:4 atIndex:1]; [e setBytes:&n length:8 atIndex:2];
    mt_disp_1d(e, g_mt_gunscale, n);
}
void marrow_metal_train_adamw_step(uint64_t p, uint64_t g, uint64_t m, uint64_t v, uint64_t n, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2) {
    struct { uint64_t n; float lr, b1, b2, eps, wd, bc1, bc2; } a = { n, lr, b1, b2, eps, wd, bc1, bc2 };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(p) offset:0 atIndex:0]; [e setBuffer:mt_buf(g) offset:0 atIndex:1];
    [e setBuffer:mt_buf(m) offset:0 atIndex:2]; [e setBuffer:mt_buf(v) offset:0 atIndex:3];
    [e setBytes:&a length:sizeof(a) atIndex:4];
    mt_disp_1d(e, g_mt_adamw, n);
}
void marrow_metal_train_adamw_step_cond(uint64_t p, uint64_t g, uint64_t m, uint64_t v, uint64_t found_inf, uint64_t n, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2) {
    struct { uint64_t n; float lr, b1, b2, eps, wd, bc1, bc2; } a = { n, lr, b1, b2, eps, wd, bc1, bc2 };
    id<MTLComputeCommandEncoder> e = mt_enc();
    [e setBuffer:mt_buf(p) offset:0 atIndex:0]; [e setBuffer:mt_buf(g) offset:0 atIndex:1];
    [e setBuffer:mt_buf(m) offset:0 atIndex:2]; [e setBuffer:mt_buf(v) offset:0 atIndex:3];
    [e setBuffer:mt_buf(found_inf) offset:0 atIndex:4];
    [e setBytes:&a length:sizeof(a) atIndex:5];
    mt_disp_1d(e, g_mt_adamw_cond, n);
}

typedef struct {
    int32_t valid;
    int32_t kind; /* 0=fwd, 1=bwd(dw+dx), 2=bwd(dw only) */
    int32_t is_f16;
    uint64_t batch, ci, co, hi, wi, kh, kw;
    int32_t sh, sw, ph, pw;
    void *exec;
} MtConvCacheEntry;

#define MT_CONV_CACHE_MAX 64
static MtConvCacheEntry g_mt_conv_cache[MT_CONV_CACHE_MAX];

static MPSGraphExecutable *mt_get_conv_exec(
    int32_t kind, int32_t is_f16,
    uint64_t batch, uint64_t ci, uint64_t co, uint64_t hi, uint64_t wi,
    uint64_t kh, uint64_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw
) {
    for (int32_t i = 0; i < MT_CONV_CACHE_MAX; ++i) {
        MtConvCacheEntry *e = &g_mt_conv_cache[i];
        if (e->valid && e->kind == kind && e->is_f16 == is_f16 &&
            e->batch == batch && e->ci == ci && e->co == co && e->hi == hi && e->wi == wi &&
            e->kh == kh && e->kw == kw && e->sh == sh && e->sw == sw && e->ph == ph && e->pw == pw) {
            return (__bridge MPSGraphExecutable *)e->exec;
        }
    }
    int32_t slot = -1;
    for (int32_t i = 0; i < MT_CONV_CACHE_MAX; ++i) {
        if (!g_mt_conv_cache[i].valid) { slot = i; break; }
    }
    if (slot < 0) return nil;
    uint64_t ho = (hi + 2u * (uint64_t)ph - kh) / (uint64_t)sh + 1u;
    uint64_t wo = (wi + 2u * (uint64_t)pw - kw) / (uint64_t)sw + 1u;
    NSArray<NSNumber *> *x_sh = @[@((NSUInteger)batch), @((NSUInteger)ci), @((NSUInteger)hi), @((NSUInteger)wi)];
    NSArray<NSNumber *> *w_sh = @[@((NSUInteger)co), @((NSUInteger)ci), @((NSUInteger)kh), @((NSUInteger)kw)];
    NSArray<NSNumber *> *y_sh = @[@((NSUInteger)batch), @((NSUInteger)co), @((NSUInteger)ho), @((NSUInteger)wo)];
    MPSGraphConvolution2DOpDescriptor *cd = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:(NSUInteger)sw strideInY:(NSUInteger)sh
                dilationRateInX:1 dilationRateInY:1 groups:1
                    paddingLeft:(NSUInteger)pw paddingRight:(NSUInteger)pw
                     paddingTop:(NSUInteger)ph paddingBottom:(NSUInteger)ph
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                  weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraph *graph = [[MPSGraph alloc] init];
    MPSDataType compute_dt = is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    NSMutableArray<MPSGraphTensor *> *targets = [NSMutableArray array];
    if (kind == 0) {
        MPSGraphTensor *tx = [graph placeholderWithShape:x_sh dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *tw = [graph placeholderWithShape:w_sh dataType:MPSDataTypeFloat32 name:@"w"];
        feeds[tx] = [[MPSGraphShapedType alloc] initWithShape:x_sh dataType:MPSDataTypeFloat32];
        feeds[tw] = [[MPSGraphShapedType alloc] initWithShape:w_sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cx = is_f16 ? [graph castTensor:tx toType:compute_dt name:@"cx"] : tx;
        MPSGraphTensor *cw = is_f16 ? [graph castTensor:tw toType:compute_dt name:@"cw"] : tw;
        MPSGraphTensor *cy = [graph convolution2DWithSourceTensor:cx weightsTensor:cw descriptor:cd name:@"y"];
        MPSGraphTensor *ty = is_f16 ? [graph castTensor:cy toType:MPSDataTypeFloat32 name:@"yf"] : cy;
        [targets addObject:ty];
    } else {
        MPSGraphTensor *tdy = [graph placeholderWithShape:y_sh dataType:MPSDataTypeFloat32 name:@"dy"];
        MPSGraphTensor *tx = [graph placeholderWithShape:x_sh dataType:MPSDataTypeFloat32 name:@"x"];
        feeds[tdy] = [[MPSGraphShapedType alloc] initWithShape:y_sh dataType:MPSDataTypeFloat32];
        feeds[tx] = [[MPSGraphShapedType alloc] initWithShape:x_sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cdy = is_f16 ? [graph castTensor:tdy toType:compute_dt name:@"cdy"] : tdy;
        MPSGraphTensor *cx = is_f16 ? [graph castTensor:tx toType:compute_dt name:@"cx"] : tx;
        MPSGraphTensor *cdw = [graph convolution2DWeightsGradientWithIncomingGradientTensor:cdy sourceTensor:cx outputShape:w_sh forwardConvolutionDescriptor:cd name:@"dw"];
        MPSGraphTensor *tdw = is_f16 ? [graph castTensor:cdw toType:MPSDataTypeFloat32 name:@"dwf"] : cdw;
        [targets addObject:tdw];
        if (kind == 1) {
            MPSGraphTensor *tw = [graph placeholderWithShape:w_sh dataType:MPSDataTypeFloat32 name:@"w"];
            feeds[tw] = [[MPSGraphShapedType alloc] initWithShape:w_sh dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cw = is_f16 ? [graph castTensor:tw toType:compute_dt name:@"cw"] : tw;
            MPSGraphTensor *cdx = [graph convolution2DDataGradientWithIncomingGradientTensor:cdy weightsTensor:cw outputShape:x_sh forwardConvolutionDescriptor:cd name:@"dx"];
            MPSGraphTensor *tdx = is_f16 ? [graph castTensor:cdx toType:MPSDataTypeFloat32 name:@"dxf"] : cdx;
            [targets addObject:tdx];
        }
    }
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_device];
    MPSGraphExecutable *exec = [graph compileWithDevice:mdev feeds:feeds targetTensors:targets targetOperations:nil compilationDescriptor:nil];
    if (!exec) return nil;
    MtConvCacheEntry *e = &g_mt_conv_cache[slot];
    e->valid = 1; e->kind = kind; e->is_f16 = is_f16;
    e->batch = batch; e->ci = ci; e->co = co; e->hi = hi; e->wi = wi;
    e->kh = kh; e->kw = kw; e->sh = sh; e->sw = sw; e->ph = ph; e->pw = pw;
    e->exec = (__bridge_retained void *)exec;
    return exec;
}

int32_t marrow_metal_train_conv2d_fwd(
    uint64_t x, uint64_t w, uint64_t y,
    uint64_t batch, uint64_t ci, uint64_t co, uint64_t hi, uint64_t wi,
    uint64_t kh, uint64_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw,
    int32_t prec
) {
    @autoreleasepool {
        id<MTLBuffer> bx = mt_buf(x), bw = mt_buf(w), by = mt_buf(y);
        if (!bx || !bw || !by) return -1;
        if (!g_mt_cb) {
            g_mt_cb_t0 = CFAbsoluteTimeGetCurrent();
            g_mt_cb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
        }
        g_mt_cb_used_mpsgraph = 1;
        int32_t use_f16 = (prec == 2 && ci >= 64u && co >= 64u) ? 1 : 0;
        MPSGraphExecutable *exec = mt_get_conv_exec(0, use_f16, batch, ci, co, hi, wi, kh, kw, sh, sw, ph, pw);
        if (!exec) return -2;
        uint64_t ho = (hi + 2u * (uint64_t)ph - kh) / (uint64_t)sh + 1u;
        uint64_t wo = (wi + 2u * (uint64_t)pw - kw) / (uint64_t)sw + 1u;
        MPSGraphTensorData *tdx = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:@[@((NSUInteger)batch), @((NSUInteger)ci), @((NSUInteger)hi), @((NSUInteger)wi)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdw = [[MPSGraphTensorData alloc] initWithMTLBuffer:bw shape:@[@((NSUInteger)co), @((NSUInteger)ci), @((NSUInteger)kh), @((NSUInteger)kw)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdy = [[MPSGraphTensorData alloc] initWithMTLBuffer:by shape:@[@((NSUInteger)batch), @((NSUInteger)co), @((NSUInteger)ho), @((NSUInteger)wo)] dataType:MPSDataTypeFloat32];
        mt_end_enc();
        [exec encodeToCommandBuffer:g_mt_cb inputsArray:@[tdx, tdw] resultsArray:@[tdy] executionDescriptor:nil];
        if (use_f16) g_mt_f16_hits += 1u; else g_mt_f32_hits += 1u;
        return 0;
    }
}

int32_t marrow_metal_train_conv2d_bwd(
    uint64_t dy, uint64_t x, uint64_t w, uint64_t dx, uint64_t dw, int32_t need_dx,
    uint64_t batch, uint64_t ci, uint64_t co, uint64_t hi, uint64_t wi,
    uint64_t kh, uint64_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw,
    int32_t prec
) {
    @autoreleasepool {
        id<MTLBuffer> bdy = mt_buf(dy), bx = mt_buf(x), bdw = mt_buf(dw);
        id<MTLBuffer> bw = need_dx ? mt_buf(w) : nil;
        id<MTLBuffer> bdx = need_dx ? mt_buf(dx) : nil;
        if (!bdy || !bx || !bdw || (need_dx && (!bw || !bdx))) return -1;
        if (!g_mt_cb) {
            g_mt_cb_t0 = CFAbsoluteTimeGetCurrent();
            g_mt_cb = [MPSCommandBuffer commandBufferFromCommandQueue:g_queue];
        }
        g_mt_cb_used_mpsgraph = 1;
        int32_t use_f16 = (prec == 2 && ci >= 64u && co >= 64u) ? 1 : 0;
        int32_t kind = need_dx ? 1 : 2;
        MPSGraphExecutable *exec = mt_get_conv_exec(kind, use_f16, batch, ci, co, hi, wi, kh, kw, sh, sw, ph, pw);
        if (!exec) return -2;
        uint64_t ho = (hi + 2u * (uint64_t)ph - kh) / (uint64_t)sh + 1u;
        uint64_t wo = (wi + 2u * (uint64_t)pw - kw) / (uint64_t)sw + 1u;
        MPSGraphTensorData *tddy = [[MPSGraphTensorData alloc] initWithMTLBuffer:bdy shape:@[@((NSUInteger)batch), @((NSUInteger)co), @((NSUInteger)ho), @((NSUInteger)wo)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdx = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:@[@((NSUInteger)batch), @((NSUInteger)ci), @((NSUInteger)hi), @((NSUInteger)wi)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tddw = [[MPSGraphTensorData alloc] initWithMTLBuffer:bdw shape:@[@((NSUInteger)co), @((NSUInteger)ci), @((NSUInteger)kh), @((NSUInteger)kw)] dataType:MPSDataTypeFloat32];
        mt_end_enc();
        if (need_dx) {
            MPSGraphTensorData *tdw = [[MPSGraphTensorData alloc] initWithMTLBuffer:bw shape:@[@((NSUInteger)co), @((NSUInteger)ci), @((NSUInteger)kh), @((NSUInteger)kw)] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tddx = [[MPSGraphTensorData alloc] initWithMTLBuffer:bdx shape:@[@((NSUInteger)batch), @((NSUInteger)ci), @((NSUInteger)hi), @((NSUInteger)wi)] dataType:MPSDataTypeFloat32];
            [exec encodeToCommandBuffer:g_mt_cb inputsArray:@[tddy, tdx, tdw] resultsArray:@[tddw, tddx] executionDescriptor:nil];
        } else {
            [exec encodeToCommandBuffer:g_mt_cb inputsArray:@[tddy, tdx] resultsArray:@[tddw] executionDescriptor:nil];
        }
        if (use_f16) g_mt_f16_hits += 1u; else g_mt_f32_hits += 1u;
        return 0;
    }
}
