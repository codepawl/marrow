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
