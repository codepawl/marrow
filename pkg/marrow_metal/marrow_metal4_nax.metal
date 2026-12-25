// Apple M5 Metal 4 NAX tensor-ops F16 GEMM kernel using explicit raw buffer tensor views.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

kernel void nax_matmul_f16_64x32(
    device half* A_ptr [[buffer(0)]],
    device half* B_ptr [[buffer(1)]],
    device half* C_ptr [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(A_ptr, dextents<int32_t, 2>(int(K), int(M)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(B_ptr, dextents<int32_t, 2>(int(N), int(K)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> C(C_ptr, dextents<int32_t, 2>(int(N), int(M)));

    constexpr auto desc = matmul2d_descriptor(
        64,
        32,
        static_cast<int>(dynamic_extent),
        false,
        false,
        false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int(tgid.y * 64));
    auto mB = B.slice(int(tgid.x * 32), 0);
    auto mC = C.slice(int(tgid.x * 32), int(tgid.y * 64));

    auto cT = op.get_destination_cooperative_tensor<
        decltype(mA),
        decltype(mB),
        half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = half(0.0f);
        }
    }
    op.run(mA, mB, cT);
    cT.store(mC);
}
