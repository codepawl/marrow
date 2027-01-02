// Compare the fused warp against the original three launches.
// nvcc -O3 -arch=native tests/cuda_paged_norm_rope.cu -o build/cuda_paged_norm_rope
// Run build/cuda_paged_norm_rope on the target GPU.
#include "../pkg/marrow_cuda/kernels/train_ops.cu"
#include "../pkg/marrow_cuda/kernels/e4_ops.cu"
#include <cstdlib>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <random>
#include <vector>
#include <cmath>

#define CHECK(f)                                                                                             \
    do {                                                                                                     \
        cudaError_t rc = (f);                                                                                \
        if (rc != cudaSuccess) {                                                                             \
            fprintf(stderr, "%s\n", cudaGetErrorString(rc));                                                 \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
std::vector<void *> buffers;
template <typename T> T *buf(size_t n) {
    T *p;
    CHECK(cudaMallocManaged(&p, n * sizeof(T)));
    std::fill_n(p, n, T{});
    buffers.push_back(p);
    return p;
}
int main() {
    std::mt19937 rng(5090);
    std::uniform_real_distribution<float> val(-2.0f, 2.0f);
    double maxerr = 0;
    size_t diffq = 0, diffk = 0, diffv = 0, checks = 0;
    constexpr int B = 6, H = 8, K = 2, P = 5;
    for (int D : {32, 64, 80, 96, 128, 160, 192, 256}) {
        int qn = B * H * D, kn = B * K * D, pn = B * P * K * 16 * D;
        auto q = buf<float>(qn), k = buf<float>(kn), v = buf<float>(kn);
        auto qnrm = buf<float>(qn), knrm = buf<float>(kn);
        auto qr = buf<float>(qn), fq = buf<float>(qn);
        auto qw = buf<float>(D), kw = buf<float>(D), freq = buf<float>(D / 2);
        auto kr = buf<__half>(pn), vr = buf<__half>(pn), fk = buf<__half>(pn), fv = buf<__half>(pn);
        auto rstd = buf<float>(B * H);
        auto pos = buf<uint32_t>(B);
        auto table = buf<int32_t>(B * P);
        for (int b = 0; b < B; ++b) {
            unsigned loc[] = {0, 1, 15, 16, 17, 79};
            pos[b] = loc[b];
            for (int t = 0; t < P; ++t)
                table[b * P + t] = B * P - 1 - (b * P + t);
        }
        // Keep the first query head zero to exercise epsilon handling.
        for (int i = D; i < qn; ++i)
            q[i] = val(rng);
        for (int i = 0; i < kn; ++i) {
            k[i] = val(rng);
            v[i] = val(rng);
        }
        for (int i = 0; i < D; ++i) {
            qw[i] = val(rng);
            kw[i] = val(rng);
        }
        for (int i = 0; i < D / 2; ++i)
            freq[i] = powf(10000.f, -2.f * i / D);
        float eps = 1.e-6f, scale = 1.125f;
        t_rmsnorm_fwd<<<B * H, 128>>>(q, qw, qnrm, rstd, B * H, D, eps);
        t_rmsnorm_fwd<<<B * K, 128>>>(k, kw, knrm, rstd, B * K, D, eps);
        e4_kv_paged_rope_append_f16<<<(qn / 2 + 255) / 256, 256>>>(qnrm, knrm, v, qr, kr, vr, table, pos,
                                                                   freq, B, P, H, K, D, scale);
        e4_kv_paged_norm_rope_f16<<<dim3(H + K, B), 32>>>(q, k, v, fq, fk, fv, table, pos, freq, B, P, H, K,
                                                          D, scale, qw, kw, eps);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        for (int i = 0; i < qn; ++i) {
            double err = fabs(double(qr[i]) - double(fq[i]));
            if (!std::isfinite(err))
                return 2;
            maxerr = std::max(maxerr, err);
            diffq += err != 0.;
        }
        for (int i = 0; i < pn; ++i) {
            diffk += float(kr[i]) != float(fk[i]);
            diffv += float(vr[i]) != float(fv[i]);
        }
        checks += qn + 2 * kn;
        for (auto p : buffers)
            CHECK(cudaFree(p));
        buffers.clear();
    }
    printf("active scalar outputs %zu, Q max absolute difference %.9g, unequal Q/K/V values %zu/%zu/%zu (all "
           "pool slots checked)\n",
           checks, maxerr, diffq, diffk, diffv);
    return (diffq || diffk || diffv) ? 2 : 0;
}
