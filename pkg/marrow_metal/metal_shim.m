// Objective-C ARC shim for Apple Silicon Metal + MPSMatrixMultiplication + MSL compute kernels.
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
        !g_gpso_upsample_nearest2d || !g_gpso_upsample_bilinear2d || !g_gpso_group_norm || !g_gpso_where) {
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
} MmgOp;

typedef struct {
    int32_t dtype_mode; /* 0=F32, 1=FP16 */
    void *bufs;         /* retained NSMutableArray<id<MTLBuffer>>* */
    uint64_t arena_handle;
    uint64_t scratch_handle;
    size_t max_a16_bytes;
    size_t max_c16_bytes;
    void *buf_tmp_a16;  /* retained id<MTLBuffer> */
    void *buf_tmp_c16;  /* retained id<MTLBuffer> */
    MmgOp *ops;
    size_t op_count;
    size_t op_cap;
    void *mps_objs;     /* retained NSMutableArray* keeping MPS objects alive */
} MarrowMetalGraph;

static id<MTLBuffer> mmg_get_buf(MarrowMetalGraph *g, uint64_t ptr) {
    uint32_t idx = mmg_buf_idx(ptr);
    if (idx == 0) return nil;
    NSMutableArray<id<MTLBuffer>> *arr = (__bridge NSMutableArray<id<MTLBuffer>> *)g->bufs;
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

static uint64_t mmg_register_buf(MarrowMetalGraph *g, id<MTLBuffer> buf) {
    NSMutableArray<id<MTLBuffer>> *arr = (__bridge NSMutableArray<id<MTLBuffer>> *)g->bufs;
    uint32_t idx = (uint32_t)[arr count];
    [arr addObject:buf];
    return mmg_pack(idx, 0);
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
        [bufs addObject:sentinel];
        NSUInteger ab = arena_bytes > 256u ? (NSUInteger)arena_bytes : 256u;
        NSUInteger sb = scratch_bytes > 256u ? (NSUInteger)scratch_bytes : 256u;
        id<MTLBuffer> b_arena = [g_device newBufferWithLength:ab options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_scratch = [g_device newBufferWithLength:sb options:MTLResourceStorageModeShared];
        if (!b_arena || !b_scratch) { free(g); return -11; }
        [bufs addObject:b_arena];
        [bufs addObject:b_scratch];
        g->arena_handle = mmg_pack(1, 0);
        g->scratch_handle = mmg_pack(2, 0);
        g->bufs = (__bridge_retained void *)bufs;
        NSMutableArray *keep = [[NSMutableArray alloc] init];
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
        *out_ptr = mmg_register_buf(g, buf);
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
        *out_ptr = mmg_register_buf(g, buf);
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
        *out_ptr = mmg_register_buf(g, buf);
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
        op->p0 = d_a;
        op->p1 = (g->dtype_mode == 1 && d_b16 != 0) ? d_b16 : d_b;
        op->p2 = d_c;
        op->p4 = d_bias;
        op->u[0] = m; op->u[1] = n; op->u[2] = k;
        int32_t use_f16 = (g->dtype_mode == 1 && d_b16 != 0) ? 1 : 0;
        op->use_f16 = use_f16;

        NSUInteger a_rows = trans_a ? (NSUInteger)k : (NSUInteger)m;
        NSUInteger a_cols = trans_a ? (NSUInteger)m : (NSUInteger)k;
        NSUInteger b_rows = trans_b ? (NSUInteger)n : (NSUInteger)k;
        NSUInteger b_cols = trans_b ? (NSUInteger)k : (NSUInteger)n;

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

        if (use_f16) {
            size_t a_bytes = (size_t)(m * k) * sizeof(uint16_t);
            size_t c_bytes = (size_t)(m * n) * sizeof(uint16_t);
            if (a_bytes > g->max_a16_bytes) g->max_a16_bytes = a_bytes;
            if (c_bytes > g->max_c16_bytes) g->max_c16_bytes = c_bytes;
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:a_cols * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:b_cols * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_b16) offset:mmg_buf_off(d_b16) descriptor:db];
            mmg_keep_obj(g, da); mmg_keep_obj(g, db); mmg_keep_obj(g, dc); mmg_keep_obj(g, mb);
            op->mps_da = (__bridge void *)da;
            op->mps_dc = (__bridge void *)dc;
            op->mps_mb = (__bridge void *)mb;
        } else {
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:a_cols * sizeof(float) dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:b_cols * sizeof(float) dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m columns:(NSUInteger)n rowBytes:(NSUInteger)n * sizeof(float) dataType:MPSDataTypeFloat32];
            MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_a) offset:mmg_buf_off(d_a) descriptor:da];
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_b) offset:mmg_buf_off(d_b) descriptor:db];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:mmg_get_buf(g, d_c) offset:mmg_buf_off(d_c) descriptor:dc];
            mmg_keep_obj(g, ma); mmg_keep_obj(g, mb); mmg_keep_obj(g, mc);
            op->mps_ma = (__bridge void *)ma;
            op->mps_mb = (__bridge void *)mb;
            op->mps_mc = (__bridge void *)mc;
        }
        return 0;
    }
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
        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)seq_q columns:(NSUInteger)head_dim rowBytes:(NSUInteger)head_dim * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)seq_k columns:(NSUInteger)head_dim rowBytes:(NSUInteger)head_dim * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)seq_q columns:(NSUInteger)seq_k rowBytes:(NSUInteger)seq_k * sizeof(float) dataType:MPSDataTypeFloat32];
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

static int32_t mmg_encode_all(MarrowMetalGraph *g, id<MTLCommandBuffer> cb) {
    id<MTLBuffer> tmp_a16 = g->buf_tmp_a16 ? (__bridge id<MTLBuffer>)g->buf_tmp_a16 : nil;
    id<MTLBuffer> tmp_c16 = g->buf_tmp_c16 ? (__bridge id<MTLBuffer>)g->buf_tmp_c16 : nil;
    id<MTLComputeCommandEncoder> enc = nil;

    for (size_t idx = 0; idx < g->op_count; ++idx) {
        MmgOp *op = &g->ops[idx];
        switch (op->kind) {
            case MMG_OP_GEMM: {
                uint64_t m = op->u[0], n = op->u[1], k = op->u[2];
                if (op->use_f16) {
                    if (!enc) enc = [cb computeCommandEncoder];
                    uint64_t ak = m * k;
                    [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                    [enc setBuffer:tmp_a16 offset:0 atIndex:1];
                    [enc setBytes:&ak length:sizeof(ak) atIndex:2];
                    mmg_dispatch_1d(enc, g_gpso_f32_to_f16, (NSUInteger)ak);
                    [enc endEncoding];
                    enc = nil;

                    MPSMatrixDescriptor *da = (__bridge MPSMatrixDescriptor *)op->mps_da;
                    MPSMatrixDescriptor *dc = (__bridge MPSMatrixDescriptor *)op->mps_dc;
                    MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:tmp_a16 offset:0 descriptor:da];
                    MPSMatrix *mb = (__bridge MPSMatrix *)op->mps_mb;
                    MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:tmp_c16 offset:0 descriptor:dc];
                    MPSMatrixMultiplication *mm = (__bridge MPSMatrixMultiplication *)op->mps_mm;
                    [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];

                    enc = [cb computeCommandEncoder];
                    uint64_t mn = m * n;
                    [enc setBuffer:tmp_c16 offset:0 atIndex:0];
                    [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:1];
                    [enc setBytes:&mn length:sizeof(mn) atIndex:2];
                    mmg_dispatch_1d(enc, g_gpso_f16_to_f32, (NSUInteger)mn);
                } else {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    MPSMatrixMultiplication *mm = (__bridge MPSMatrixMultiplication *)op->mps_mm;
                    [mm encodeToCommandBuffer:cb
                                   leftMatrix:(__bridge MPSMatrix *)op->mps_ma
                                  rightMatrix:(__bridge MPSMatrix *)op->mps_mb
                                 resultMatrix:(__bridge MPSMatrix *)op->mps_mc];
                }
                if (op->p4 != 0) {
                    if (!enc) enc = [cb computeCommandEncoder];
                    [enc setBuffer:mmg_get_buf(g, op->p2) offset:mmg_buf_off(op->p2) atIndex:0];
                    [enc setBuffer:mmg_get_buf(g, op->p4) offset:mmg_buf_off(op->p4) atIndex:1];
                    [enc setBytes:&m length:sizeof(m) atIndex:2];
                    [enc setBytes:&n length:sizeof(n) atIndex:3];
                    mmg_dispatch_1d(enc, g_gpso_add_bias, (NSUInteger)(m * n));
                }
                break;
            }
            case MMG_OP_SDPA: {
                uint64_t batch = op->u[5] > 0 ? op->u[5] : 1u;
                uint64_t heads = op->u[0], kv_heads = op->u[1], seq_q = op->u[2], seq_k = op->u[3], hd = op->u[4];
                uint64_t group = heads / kv_heads;
                uint64_t q_stride = seq_q * hd * sizeof(float);
                uint64_t kv_stride = seq_k * hd * sizeof(float);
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
                            mmg_dispatch_rows(enc, g_gpso_softmax_masked, (NSUInteger)seq_q);
                        } else {
                            struct { uint32_t rows, cols, seq_q, is_causal; } sp = {
                                (uint32_t)seq_q, (uint32_t)seq_k, (uint32_t)seq_q, (uint32_t)op->i[0]
                            };
                            [enc setBuffer:bs offset:so0 atIndex:0];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:1];
                            mmg_dispatch_rows(enc, g_gpso_softmax, (NSUInteger)seq_q);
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
                mmg_dispatch_1d(enc, g_gpso_embedding, (NSUInteger)(op->u[0] * op->u[1]));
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
                mmg_dispatch_1d(enc, g_gpso_bin, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_bcast_bin, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_scalar, (NSUInteger)op->u[0]);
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
                id<MTLComputePipelineState> pso = (op->kind == MMG_OP_RELU) ? g_gpso_relu :
                    (op->kind == MMG_OP_SILU) ? g_gpso_silu :
                    (op->kind == MMG_OP_GELU_ERF) ? g_gpso_gelu_erf :
                    (op->kind == MMG_OP_GELU_TANH) ? g_gpso_gelu_tanh :
                    (op->kind == MMG_OP_NEG) ? g_gpso_neg :
                    (op->kind == MMG_OP_SQRT) ? g_gpso_sqrt : g_gpso_copy;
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
                mmg_dispatch_rows(enc, g_gpso_rmsnorm, (NSUInteger)op->u[0]);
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
                mmg_dispatch_rows(enc, g_gpso_layernorm, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_batchnorm, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_im2col, (NSUInteger)total);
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
                mmg_dispatch_1d(enc, g_gpso_maxpool2d, (NSUInteger)total);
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
                mmg_dispatch_rows(enc, g_gpso_mean_spatial, (NSUInteger)bc);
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
                mmg_dispatch_rows(enc, g_gpso_sum_last, (NSUInteger)rows);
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
                mmg_dispatch_1d(enc, g_gpso_permute4d, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_slice_last, (NSUInteger)(op->u[0] * op->u[3]));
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
                mmg_dispatch_1d(enc, g_gpso_select_dim1, (NSUInteger)(op->u[0] * op->u[2]));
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
                mmg_dispatch_1d(enc, g_gpso_cat2_last, (NSUInteger)(op->u[0] * (op->u[1] + op->u[2])));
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
                mmg_dispatch_1d(enc, g_gpso_expand_gqa, (NSUInteger)total);
                break;
            }
            case MMG_OP_SOFTMAX: {
                if (!enc) enc = [cb computeCommandEncoder];
                struct { uint32_t rows, cols, seq_q, is_causal; } sp = {
                    (uint32_t)op->u[0], (uint32_t)op->u[1], (uint32_t)op->u[2], (uint32_t)op->u[3]
                };
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBytes:&sp length:sizeof(sp) atIndex:1];
                mmg_dispatch_rows(enc, g_gpso_softmax, (NSUInteger)op->u[0]);
                break;
            }
            case MMG_OP_ADD_ROW_BIAS: {
                if (!enc) enc = [cb computeCommandEncoder];
                [enc setBuffer:mmg_get_buf(g, op->p0) offset:mmg_buf_off(op->p0) atIndex:0];
                [enc setBuffer:mmg_get_buf(g, op->p1) offset:mmg_buf_off(op->p1) atIndex:1];
                [enc setBytes:&op->u[0] length:sizeof(uint64_t) atIndex:2];
                [enc setBytes:&op->u[1] length:sizeof(uint64_t) atIndex:3];
                mmg_dispatch_1d(enc, g_gpso_add_row_bias, (NSUInteger)(op->u[0] * op->u[1]));
                break;
            }
            case MMG_OP_SIGMOID:
            case MMG_OP_TANH:
            case MMG_OP_RSQRT:
            case MMG_OP_EXP: {
                if (!enc) enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> pso = (op->kind == MMG_OP_SIGMOID) ? g_gpso_sigmoid :
                    (op->kind == MMG_OP_TANH) ? g_gpso_tanh :
                    (op->kind == MMG_OP_RSQRT) ? g_gpso_rsqrt : g_gpso_exp;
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
                mmg_dispatch_1d(enc, g_gpso_pow_scalar, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_permute5d, (NSUInteger)op->u[0]);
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
                mmg_dispatch_1d(enc, g_gpso_slice3d, (NSUInteger)(op->u[0] * op->u[5] * op->u[2]));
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
                mmg_dispatch_1d(enc, g_gpso_copy_strided3d, (NSUInteger)(op->u[0] * op->u[1] * op->u[4]));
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
                mmg_dispatch_1d(enc, g_gpso_reduce_axis, (NSUInteger)(op->u[0] * op->u[2]));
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
                mmg_dispatch_1d(enc, g_gpso_avg_pool2d, (NSUInteger)total);
                break;
            }
            case MMG_OP_ADAPTIVE_AVGPOOL2D:
            case MMG_OP_UPSAMPLE_NEAREST2D:
            case MMG_OP_UPSAMPLE_BILINEAR2D: {
                if (!enc) enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> pso = (op->kind == MMG_OP_ADAPTIVE_AVGPOOL2D) ? g_gpso_adaptive_avg_pool2d :
                    (op->kind == MMG_OP_UPSAMPLE_NEAREST2D) ? g_gpso_upsample_nearest2d : g_gpso_upsample_bilinear2d;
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
                mmg_dispatch_rows(enc, g_gpso_group_norm, (NSUInteger)(op->u[0] * op->u[3]));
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
                mmg_dispatch_1d(enc, g_gpso_where, (NSUInteger)op->u[0]);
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
        int32_t w = warmup > 0 ? warmup : 1;
        for (int32_t i = 0; i < w; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [g_queue commandBuffer];
                if (mmg_encode_all(g, cb) != 0) return -10;
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "marrow_mg: warmup CB failed: %s\n", [[[cb error] localizedDescription] UTF8String]);
                    return -4;
                }
            }
        }
        int32_t n = iters > 0 ? iters : 1;
        double *times = (double *)malloc((size_t)n * sizeof(double));
        for (int32_t i = 0; i < n; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [g_queue commandBuffer];
                if (mmg_encode_all(g, cb) != 0) { free(times); return -10; }
                double t0 = CFAbsoluteTimeGetCurrent();
                [cb commit];
                [cb waitUntilCompleted];
                double t1 = CFAbsoluteTimeGetCurrent();
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    free(times);
                    return -5;
                }
                double gpu_s = [cb GPUEndTime] - [cb GPUStartTime];
                double elapsed_s = (gpu_s > 0.0) ? gpu_s : (t1 - t0);
                times[i] = elapsed_s * 1000.0;
            }
        }
        qsort(times, (size_t)n, sizeof(double), mmg_cmp_double);
        if (out_median_ms) *out_median_ms = times[n / 2];
        if (out_min_ms) *out_min_ms = times[0];
        free(times);

        id<MTLBuffer> bo = mmg_get_buf(g, d_out);
        if (host_out && out_numel > 0 && bo) {
            const uint8_t *src = (const uint8_t *)[bo contents] + mmg_buf_off(d_out);
            memcpy(host_out, src, (size_t)(out_numel * sizeof(float)));
        }
        return 0;
    }
}

int32_t marrow_mg_compile(uint64_t handle) {
    @autoreleasepool {
        MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)handle;
        if (!g) return -1;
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
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (mmg_encode_all(g, cb) != 0) return -10;
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -4;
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
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (mmg_encode_all(g, cb) != 0) return -10;
        double t0 = CFAbsoluteTimeGetCurrent();
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = CFAbsoluteTimeGetCurrent();
        if ([cb status] != MTLCommandBufferStatusCompleted) return -5;
        double gpu_s = [cb GPUEndTime] - [cb GPUStartTime];
        double elapsed_s = (gpu_s > 0.0) ? gpu_s : (t1 - t0);
        if (out_elapsed_ms) *out_elapsed_ms = elapsed_s * 1000.0;
        id<MTLBuffer> bo = mmg_get_buf(g, d_out);
        if (host_out && out_numel > 0 && bo) {
            const uint8_t *src = (const uint8_t *)[bo contents] + mmg_buf_off(d_out);
            memcpy(host_out, src, (size_t)(out_numel * sizeof(float)));
        }
        return 0;
    }
}
