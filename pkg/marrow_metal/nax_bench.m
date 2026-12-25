// Audited Apple M5 Metal 4 NAX (mpp::tensor_ops::matmul2d) vs MPSMatrixMultiplication F16 benchmark.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double cpu_dot_ref(const uint16_t *pa, const uint16_t *pb, NSUInteger row, NSUInteger col, NSUInteger N, NSUInteger K) {
    double acc = 0.0;
    for (NSUInteger kk = 0; kk < K; ++kk) {
        acc += (double)f16_to_f32(pa[row * K + kk]) * (double)f16_to_f32(pb[kk * N + col]);
    }
    return acc;
}

static void bench_size(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso,
    NSUInteger M, NSUInteger N, NSUInteger K,
    int warmup, int iters,
    int is_first
) {
    @autoreleasepool {
        NSUInteger a_elems = M * K;
        NSUInteger b_elems = K * N;
        NSUInteger c_elems = M * N;
        id<MTLBuffer> buf_a = [dev newBufferWithLength:a_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [dev newBufferWithLength:b_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_c_mps = [dev newBufferWithLength:c_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_c_nax = [dev newBufferWithLength:c_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        uint16_t *pa = (uint16_t *)[buf_a contents];
        uint16_t *pb = (uint16_t *)[buf_b contents];
        for (NSUInteger i = 0; i < a_elems; ++i) pa[i] = f32_to_f16(((float)(i % 13) - 6.0f) * 0.05f);
        for (NSUInteger i = 0; i < b_elems; ++i) pb[i] = f32_to_f16(((float)(i % 11) - 5.0f) * 0.05f);
        memset([buf_c_mps contents], 0, c_elems * sizeof(uint16_t));
        memset([buf_c_nax contents], 0, c_elems * sizeof(uint16_t));

        // 1. MPSMatrixMultiplication F16 (batched in one CB to eliminate host sync jitter)
        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:N * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(uint16_t) dataType:MPSDataTypeFloat16];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:buf_a descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:buf_b descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:buf_c_mps descriptor:dc];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev transposeLeft:NO transposeRight:NO
            resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        for (int i = 0; i < warmup; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
            [cb commit];
            [cb waitUntilCompleted];
        }
        id<MTLCommandBuffer> cb_mps = [queue commandBuffer];
        for (int i = 0; i < iters; ++i) {
            [mm encodeToCommandBuffer:cb_mps leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        }
        double m0 = CFAbsoluteTimeGetCurrent();
        [cb_mps commit];
        [cb_mps waitUntilCompleted];
        double m1 = CFAbsoluteTimeGetCurrent();
        double mps_gpu_s = [cb_mps GPUEndTime] - [cb_mps GPUStartTime];
        double mps_ms = (((mps_gpu_s > 0.0) ? mps_gpu_s : (m1 - m0)) * 1000.0) / (double)iters;
        double flops = 2.0 * (double)M * (double)N * (double)K;
        double mps_tflops = flops / (mps_ms / 1000.0) / 1e12;

        // 2. Metal 4 NAX mpp::tensor_ops::matmul2d F16 (batched in one CB)
        double nax_ms = -1.0, nax_tflops = 0.0, max_diff_vs_mps = -1.0, max_diff_vs_cpu = -1.0;
        int nax_ok = 0;
        if (pso) {
            uint32_t mu = (uint32_t)M, nu = (uint32_t)N, ku = (uint32_t)K;
            NSUInteger sw = [pso threadExecutionWidth];
            MTLSize tg = MTLSizeMake(sw * 4, 1, 1);
            MTLSize grid = MTLSizeMake((N + 31) / 32, (M + 63) / 64, 1);
            for (int i = 0; i < warmup; ++i) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_a offset:0 atIndex:0];
                [enc setBuffer:buf_b offset:0 atIndex:1];
                [enc setBuffer:buf_c_nax offset:0 atIndex:2];
                [enc setBytes:&mu length:sizeof(mu) atIndex:3];
                [enc setBytes:&nu length:sizeof(nu) atIndex:4];
                [enc setBytes:&ku length:sizeof(ku) atIndex:5];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "nax_bench: CB error %s\n", [[[cb error] localizedDescription] UTF8String]);
                    goto done_nax;
                }
            }
            id<MTLCommandBuffer> cb_nax = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb_nax computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_a offset:0 atIndex:0];
            [enc setBuffer:buf_b offset:0 atIndex:1];
            [enc setBuffer:buf_c_nax offset:0 atIndex:2];
            [enc setBytes:&mu length:sizeof(mu) atIndex:3];
            [enc setBytes:&nu length:sizeof(nu) atIndex:4];
            [enc setBytes:&ku length:sizeof(ku) atIndex:5];
            for (int i = 0; i < iters; ++i) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            double n0 = CFAbsoluteTimeGetCurrent();
            [cb_nax commit];
            [cb_nax waitUntilCompleted];
            double n1 = CFAbsoluteTimeGetCurrent();
            if ([cb_nax status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "nax_bench: timed CB error %s\n", [[[cb_nax error] localizedDescription] UTF8String]);
                goto done_nax;
            }
            double nax_gpu_s = [cb_nax GPUEndTime] - [cb_nax GPUStartTime];
            nax_ms = (((nax_gpu_s > 0.0) ? nax_gpu_s : (n1 - n0)) * 1000.0) / (double)iters;
            nax_tflops = flops / (nax_ms / 1000.0) / 1e12;

            const uint16_t *p1 = (const uint16_t *)[buf_c_mps contents];
            const uint16_t *p2 = (const uint16_t *)[buf_c_nax contents];
            double md = 0.0;
            for (NSUInteger i = 0; i < c_elems; ++i) {
                double d = fabs((double)f16_to_f32(p1[i]) - (double)f16_to_f32(p2[i]));
                if (d > md) md = d;
            }
            max_diff_vs_mps = md;

            double cpu_md = 0.0;
            NSUInteger samples[4][2] = {{0, 0}, {0, 1}, {17, 29}, {M - 1, N - 1}};
            for (int s = 0; s < 4; ++s) {
                NSUInteger r = samples[s][0], c = samples[s][1];
                double cref = cpu_dot_ref(pa, pb, r, c, N, K);
                double nval = (double)f16_to_f32(p2[r * N + c]);
                double d = fabs(cref - nval);
                if (d > cpu_md) cpu_md = d;
                if (s < 2) {
                    fprintf(stderr, "[audit %lux%lu (%lu,%lu)] cpu=%.5f mps=%.5f nax=%.5f\n",
                            (unsigned long)M, (unsigned long)N, (unsigned long)r, (unsigned long)c,
                            cref, (double)f16_to_f32(p1[r * N + c]), nval);
                }
            }
            max_diff_vs_cpu = cpu_md;
            nax_ok = 1;
        }
done_nax:
        if (!is_first) printf(",\n");
        printf(
            "    {\"m\": %lu, \"n\": %lu, \"k\": %lu, \"mps_f16_ms\": %.4f, \"mps_f16_tflops\": %.2f, \"nax_ok\": %s, \"nax_f16_ms\": %.4f, \"nax_f16_tflops\": %.2f, \"speedup_vs_mps\": %.2f, \"max_diff_vs_mps\": %.5f, \"max_diff_vs_cpu\": %.5f}",
            (unsigned long)M, (unsigned long)N, (unsigned long)K,
            mps_ms, mps_tflops,
            nax_ok ? "true" : "false",
            nax_ms, nax_tflops,
            (nax_ok && nax_ms > 0.0) ? (mps_ms / nax_ms) : 0.0,
            max_diff_vs_mps, max_diff_vs_cpu
        );
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: nax_bench <path/to/marrow_metal4_nax.metallib>\n");
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSString *libPath = [NSString stringWithUTF8String:argv[1]];
        NSURL *url = [NSURL fileURLWithPath:libPath];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        id<MTLComputePipelineState> pso = nil;
        if (lib) {
            id<MTLFunction> fn = [lib newFunctionWithName:@"nax_matmul_f16_64x32"];
            if (fn) {
                pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!pso) {
                    fprintf(stderr, "nax_bench: PSO err: %s\n", [[err localizedDescription] UTF8String]);
                }
            } else {
                fprintf(stderr, "nax_bench: missing fn nax_matmul_f16_64x32\n");
            }
        } else {
            fprintf(stderr, "nax_bench: metallib err: %s\n", [[err localizedDescription] UTF8String]);
        }
        printf("{\n  \"device\": \"%s\",\n  \"results\": [\n", [[dev name] UTF8String]);
        bench_size(dev, queue, pso, 1024, 1024, 1024, 5, 25, 1);
        bench_size(dev, queue, pso, 2048, 2048, 2048, 5, 25, 0);
        bench_size(dev, queue, pso, 4096, 4096, 4096, 3, 15, 0);
        printf("\n  ]\n}\n");
        return 0;
    }
}
