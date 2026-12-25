# Spec 02: Complete `197`-Op Matrix (`193` Core ATen IR + `4` Preserved Fused Ops)

This matrix specifies every single operator required for `marrow` Core ATen compatibility. Spike A (`torch 2.16.0+cpu`) verified `all_outside_197_ops = []` across `TinyMLP`, `MiniTransformer`, `MiniResNet`, `NestedPyTree`, and a `CrossEntropyLoss` training step graph.

Category totals: `33` unary + `45` binary/ternary/cmp + `19` reductions/sort + `3` linalg + `37` shape/views/indexing/sym + `10` creation/RNG + `19` NN + `27` conv/pool/pad/vision/FFT + `4` preserved fused = **`197` ops**.

## 1. Elementwise Unary and Math (`33`)

All unary ops preserve input shape and support `CpuSimd` (`std.simd.f32x4`/`f32x8` plus polynomial transcendentals), `CUDA` NVPTX, and `Metal` MSL.

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule (`g = grad_out`) | Tier |
| --- | --- | --- | --- | --- | --- |
| 1 | `abs` | Elementwise `|x|` | Float/Int, same shape | `g * sign(x)` | `CpuSimd` |
| 2 | `acos` | Inverse cosine | Float, same shape | `-g / sqrt(1 - x^2)` | `CpuSimd` |
| 3 | `acosh` | Inverse hyperbolic cosine | Float, same shape | `g / sqrt(x^2 - 1)` | `CpuSimd` |
| 4 | `asin` | Inverse sine | Float, same shape | `g / sqrt(1 - x^2)` | `CpuSimd` |
| 5 | `asinh` | Inverse hyperbolic sine | Float, same shape | `g / sqrt(x^2 + 1)` | `CpuSimd` |
| 6 | `atan` | Inverse tangent | Float, same shape | `g / (1 + x^2)` | `CpuSimd` |
| 7 | `atanh` | Inverse hyperbolic tangent | Float, same shape | `g / (1 - x^2)` | `CpuSimd` |
| 8 | `bitwise_not` | Bitwise complement | Int/Bool, same shape | Non-differentiable | `CpuSimd` |
| 9 | `ceil` | Ceiling round | Float, same shape | Zero grad | `CpuSimd` |
| 10 | `cos` | Cosine | Float, same shape | `-g * sin(x)` | `CpuSimd` |
| 11 | `cosh` | Hyperbolic cosine | Float, same shape | `g * sinh(x)` | `CpuSimd` |
| 12 | `erf` | Error function | Float, same shape | `g * (2/sqrt(pi)) * exp(-x^2)` | `CpuSimd` |
| 13 | `exp` | Natural exponential | Float, same shape | `g * out` | `CpuSimd` |
| 14 | `expm1` | `exp(x) - 1` | Float, same shape | `g * (out + 1)` | `CpuSimd` |
| 15 | `floor` | Floor round | Float, same shape | Zero grad | `CpuSimd` |
| 16 | `isinf` | Infinity predicate | Float -> `Bool`, same shape | Non-differentiable | `CpuSimd` |
| 17 | `isnan` | NaN predicate | Float -> `Bool`, same shape | Non-differentiable | `CpuSimd` |
| 18 | `log` | Natural logarithm | Float, same shape | `g / x` | `CpuSimd` |
| 19 | `log10` | Base-10 logarithm | Float, same shape | `g / (x * ln(10))` | `CpuSimd` |
| 20 | `log1p` | `ln(1 + x)` | Float, same shape | `g / (1 + x)` | `CpuSimd` |
| 21 | `log2` | Base-2 logarithm | Float, same shape | `g / (x * ln(2))` | `CpuSimd` |
| 22 | `logical_not` | Boolean NOT | Bool/Int -> `Bool` | Non-differentiable | `CpuSimd` |
| 23 | `neg` | Negation `-x` | Float/Int, same shape | `-g` | `CpuSimd` |
| 24 | `reciprocal` | `1 / x` | Float, same shape | `-g * out^2` | `CpuSimd` |
| 25 | `round` | Round half to even | Float, same shape | Zero grad | `CpuSimd` |
| 26 | `rsqrt` | `1 / sqrt(x)` | Float, same shape | `-0.5 * g * out^3` | `CpuSimd` |
| 27 | `sign` | `-1, 0, 1` | Float/Int, same shape | Zero grad | `CpuSimd` |
| 28 | `sin` | Sine | Float, same shape | `g * cos(x)` | `CpuSimd` |
| 29 | `sinh` | Hyperbolic sine | Float, same shape | `g * cosh(x)` | `CpuSimd` |
| 30 | `sqrt` | Square root | Float, same shape | `0.5 * g / out` | `CpuSimd` |
| 31 | `tan` | Tangent | Float, same shape | `g * (1 + out^2)` | `CpuSimd` |
| 32 | `tanh` | Hyperbolic tangent | Float, same shape | `g * (1 - out^2)` | `CpuSimd` |
| 33 | `trunc` | Truncate toward zero | Float, same shape | Zero grad | `CpuSimd` |

## 2. Elementwise Binary, Ternary, Clamp, Bitwise, Logical, and Comparison (`45`)

Binary ops broadcast right-aligned shapes and reduce gradients along broadcasted dimensions (`sum_to_size`).

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 34 | `add.Tensor` | `a + b` | Broadcast + type promote | `(g, g)` reduced | `CpuSimd` |
| 35 | `add.Scalar` | `a + s` | Same shape | `g` | `CpuSimd` |
| 36 | `sub.Tensor` | `a - b` | Broadcast + type promote | `(g, -g)` reduced | `CpuSimd` |
| 37 | `sub.Scalar` | `a - s` | Same shape | `g` | `CpuSimd` |
| 38 | `mul.Tensor` | `a * b` | Broadcast + type promote | `(g * b, g * a)` reduced | `CpuSimd` |
| 39 | `mul.Scalar` | `a * s` | Same shape | `g * s` | `CpuSimd` |
| 40 | `div.Tensor` | `a / b` | Broadcast -> float | `(g / b, -g * a / b^2)` | `CpuSimd` |
| 41 | `div.Tensor_mode` | `a / b` (`trunc`/`floor`) | Broadcast | Same for `none`, zero for floor/trunc | `CpuSimd` |
| 42 | `div.Scalar` | `a / s` | Same shape | `g / s` | `CpuSimd` |
| 43 | `div.Scalar_mode` | `a / s` with mode | Same shape | Zero for floor/trunc | `CpuSimd` |
| 44 | `pow.Tensor_Tensor` | `a^b` | Broadcast | `(g*b*a^(b-1), g*out*ln(a))` | `CpuSimd` |
| 45 | `pow.Scalar` | `s^b` | Same shape | `g * out * ln(s)` | `CpuSimd` |
| 46 | `pow.Tensor_Scalar` | `a^s` | Same shape | `g * s * a^(s-1)` | `CpuSimd` |
| 47 | `fmod.Scalar` | Remainder (trunc) | Same shape | `g` | `CpuSimd` |
| 48 | `fmod.Tensor` | Remainder (trunc) | Broadcast | `(g, -g * trunc(a/b))` | `CpuSimd` |
| 49 | `remainder.Scalar` | Modulo (floor) | Same shape | `g` | `CpuSimd` |
| 50 | `remainder.Tensor` | Modulo (floor) | Broadcast | `(g, -g * floor(a/b))` | `CpuSimd` |
| 51 | `atan2` | 2-arg arctan | Broadcast float | `(g*b/(a^2+b^2), -g*a/(a^2+b^2))` | `CpuSimd` |
| 52 | `atan2.out` | In-place output `atan2` | Broadcast float | Same as `atan2` | `CpuSimd` |
| 53 | `maximum` | Elementwise max | Broadcast | Split `g` where `a>b`, `b>a`, `0.5` tie | `CpuSimd` |
| 54 | `minimum` | Elementwise min | Broadcast | Split `g` where `a<b`, `b<a`, `0.5` tie | `CpuSimd` |
| 55 | `clamp` | Clamp to `[min, max]` | Scalar bounds | `g` where `min <= x <= max` | `CpuSimd` |
| 56 | `clamp.Tensor` | Clamp tensor bounds | Broadcast | `g` mask in bounds | `CpuSimd` |
| 57 | `where.self` | `cond ? a : b` | Broadcast `Bool, T, T` | `(where(c,g,0), where(c,0,g))` | `CpuSimd` |
| 58 | `bitwise_and.Scalar` | `a & s` | Int/Bool | Non-differentiable | `CpuSimd` |
| 59 | `bitwise_and.Tensor` | `a & b` | Broadcast Int/Bool | Non-differentiable | `CpuSimd` |
| 60 | `bitwise_or.Scalar` | `a \| s` | Int/Bool | Non-differentiable | `CpuSimd` |
| 61 | `bitwise_or.Tensor` | `a \| b` | Broadcast Int/Bool | Non-differentiable | `CpuSimd` |
| 62 | `bitwise_xor.Scalar` | `a ^ s` | Int/Bool | Non-differentiable | `CpuSimd` |
| 63 | `bitwise_xor.Tensor` | `a ^ b` | Broadcast Int/Bool | Non-differentiable | `CpuSimd` |
| 64 | `logical_and` | `a && b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 65 | `logical_or` | `a \|\| b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 66 | `logical_xor` | `a != b` (bool) | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 67 | `eq.Scalar` | `a == s` | -> `Bool` | Non-differentiable | `CpuSimd` |
| 68 | `eq.Tensor` | `a == b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 69 | `ne.Scalar` | `a != s` | -> `Bool` | Non-differentiable | `CpuSimd` |
| 70 | `ne.Tensor` | `a != b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 71 | `ge.Scalar` | `a >= s` | -> `Bool` | Non-differentiable | `CpuSimd` |
| 72 | `ge.Tensor` | `a >= b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 73 | `le.Scalar` | `a <= s` | -> `Bool` | Non-differentiable | `CpuSimd` |
| 74 | `le.Tensor` | `a <= b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 75 | `gt.Scalar` | `a > s` | -> `Bool` | Non-differentiable | `CpuSimd` |
| 76 | `gt.Tensor` | `a > b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |
| 77 | `lt.Scalar` | `a < s` | -> `Bool` | Non-differentiable | `CpuSimd` |
| 78 | `lt.Tensor` | `a < b` | Broadcast -> `Bool` | Non-differentiable | `CpuSimd` |

## 3. Reductions, Scans, and Sort (`19`)

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 79 | `sum.dim_IntList` | Sum over `dims` | Accumulate in `F32`/`F64` | `expand(g_kept, in_shape)` | `CpuSimd` |
| 80 | `mean` | Global mean | Scalar float | `full(in_shape, g / numel)` | `CpuSimd` |
| 81 | `mean.dim` | Mean over `dims` | Float | `expand(g_kept / count, in_shape)` | `CpuSimd` |
| 82 | `prod` | Global product | Scalar | `g * out / x` | `CpuSimd` |
| 83 | `prod.dim_int` | Product over `dim` | Reduced | `g_kept * out_kept / x` | `CpuSimd` |
| 84 | `var.dim` | Variance over `dims` | Float | `2 * g_kept * (x - mean) / (N - corr)` | `CpuSimd` |
| 85 | `var.correction` | Variance with Bessel corr | Float | `2 * g_kept * (x - mean) / (N - corr)` | `CpuSimd` |
| 86 | `max.dim` | Max values + indices | `(vals, i64 idx)` | `scatter_add` `g` at `idx` | `CpuSimd` |
| 87 | `amax` | Max values over `dims` | Same dtype | Split `g` across tied maxima | `CpuSimd` |
| 88 | `min.dim` | Min values + indices | `(vals, i64 idx)` | `scatter_add` `g` at `idx` | `CpuSimd` |
| 89 | `amin` | Min values over `dims` | Same dtype | Split `g` across tied minima | `CpuSimd` |
| 90 | `argmax` | Index of maximum | `I64` | Non-differentiable | `CpuSimd` |
| 91 | `argmin` | Index of minimum | `I64` | Non-differentiable | `CpuSimd` |
| 92 | `any` | Global boolean OR | Scalar `Bool` | Non-differentiable | `CpuSimd` |
| 93 | `any.dim` | Boolean OR along `dim` | `Bool` | Non-differentiable | `CpuSimd` |
| 94 | `any.dims` | Boolean OR along `dims` | `Bool` | Non-differentiable | `CpuSimd` |
| 95 | `cumsum` | Cumulative sum | Same shape | `flip(cumsum(flip(g, dim)), dim)` | `CpuSimd` |
| 96 | `sort` | Sort values + indices | `(vals, i64 idx)` | `scatter` `g` by `idx` | `CpuSimd` |
| 97 | `topk` | Top-k values + indices | `(vals, i64 idx)` | `scatter_add` `g` by `idx` | `CpuSimd` |

## 4. Linear Algebra / GEMM (`3`)

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 98 | `mm` | 2D `[M,K] @ [K,N]` | Float, 2D | `(g @ B^T, A^T @ g)` | `BLAS/GEMM` |
| 99 | `bmm` | 3D `[B,M,K] @ [B,K,N]` | Float, 3D | `(bmm(g, B^T), bmm(A^T, g))` | `BLAS/GEMM` |
| 100 | `addmm` | `beta*self + alpha*(A@B)` | Float, 2D | `(beta*g, alpha*g@B^T, alpha*A^T@g)` | `BLAS/GEMM` |

## 5. Shape, Views, Copy, Indexing, Scatter/Gather, and Sym Metadata (`37`)

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 101 | `view` | Reshape contiguous | Same numel | `view(g, in_shape)` | `view` |
| 102 | `as_strided` | Arbitrary stride view | Bounds-checked | `as_strided_scatter` zero-init | `view` |
| 103 | `permute` | Reorder axes | View | Inverse `permute(g)` | `view` |
| 104 | `expand` | Zero-stride broadcast | View | `sum_to_size(g, in_shape)` | `view` |
| 105 | `repeat` | Tile tensor copy | Copy | Sum tiled slices | `copy` |
| 106 | `squeeze.dim` | Drop size-1 axis | View | `unsqueeze(g, dim)` | `view` |
| 107 | `squeeze.dims` | Drop size-1 axes | View | Inverse unsqueeze | `view` |
| 108 | `unsqueeze` | Insert size-1 axis | View | `squeeze(g, dim)` | `view` |
| 109 | `slice.Tensor` | Strided slice | View | `slice_scatter` into zeros | `view` |
| 110 | `select.int` | Pick 1 index on axis | View | `select_scatter` into zeros | `view` |
| 111 | `diagonal` | Matrix diagonal view | View | `diagonal_scatter` | `view` |
| 112 | `flip` | Reverse axes | Copy (negative stride view opt) | `flip(g, dims)` | `copy` |
| 113 | `cat` | Concatenate on `dim` | Copy | `split_with_sizes(g, sizes, dim)` | `copy` |
| 114 | `split_with_sizes` | Split into views | Views | `cat(grads, dim)` | `view` |
| 115 | `alias` | Same storage view | View | Identity `g` | `view` |
| 116 | `clone` | Contiguous deep copy | Copy | Identity `g` | `copy` |
| 117 | `copy` | Copy src into dst | Broadcast copy | Route grad src -> dst | `copy` |
| 118 | `_to_copy` | Cast dtype/device | Copy | Cast `g` back to input dtype/dev | `copy` |
| 119 | `resize_` | Resize storage in-place | Bumps `version` | Non-differentiable | `meta` |
| 120 | `slice_scatter` | Functional slice write | Copy | `(slice_scatter(g,0), slice(g))` | `copy` |
| 121 | `select_scatter` | Functional select write | Copy | `(select_scatter(g,0), select(g))` | `copy` |
| 122 | `masked_scatter` | Write source at mask | Copy | Mask-routed grads | `copy` |
| 123 | `index.Tensor` | Advanced indexing | Copy | `index_put` accumulate zeros | `copy` |
| 124 | `index_put` | Scatter at index tensors | Copy | Route mask/indices | `copy` |
| 125 | `index_select` | Gather 1D indices on dim | Copy | `index_add` into zeros | `copy` |
| 126 | `gather` | Gather along `dim` | Same rank as `index` | `scatter_add` into zeros | `copy` |
| 127 | `scatter.src` | Scatter tensor values | Copy | `gather(g, dim, idx)` + masked `g` | `copy` |
| 128 | `scatter.value` | Scatter scalar value | Copy | Zero where written | `copy` |
| 129 | `scatter_add` | Accumulate into dim | Copy | `(g, gather(g, dim, idx))` | `copy` |
| 130 | `scatter_reduce.two` | `sum`/`prod`/`mean`/`amin`/`amax` | Copy | Mode-specific gather/mask | `copy` |
| 131 | `nonzero` | Indices of non-zero | Dynamic `[K, rank]` `I64` | Non-differentiable | `copy` |
| 132 | `_local_scalar_dense` | Read 1-elem scalar | Host sync | Non-differentiable | `meta` |
| 133 | `sym_size.int` | Query dim size | `i64` | Non-differentiable | `meta` |
| 134 | `sym_stride.int` | Query dim stride | `i64` | Non-differentiable | `meta` |
| 135 | `sym_numel` | Query total elements | `i64` | Non-differentiable | `meta` |
| 136 | `sym_storage_offset` | Query storage offset | `i64` | Non-differentiable | `meta` |
| 137 | `sym_is_contiguous` | Query contiguity | `bool` | Non-differentiable | `meta` |

## 6. Creation and RNG (`10`)

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 138 | `empty.memory_format` | Uninitialized tensor | Specified dtype/shape | Non-differentiable | `alloc` |
| 139 | `empty_strided` | Uninitialized strided | Specified shape/strides | Non-differentiable | `alloc` |
| 140 | `full` | Constant fill | Specified value | Non-differentiable | `CpuSimd` |
| 141 | `full_like` | Constant fill matching ref | Same shape/dtype | Non-differentiable | `CpuSimd` |
| 142 | `fill.Scalar` | Fill copy with scalar | Same shape | Non-differentiable | `CpuSimd` |
| 143 | `scalar_tensor` | 0D tensor from scalar | Rank 0 | Non-differentiable | `alloc` |
| 144 | `arange.start_step` | `[start, end)` by `step` | 1D | Non-differentiable | `CpuSimd` |
| 145 | `rand` | Uniform `[0, 1)` | `Philox4x32-10` | Non-differentiable | `CpuSimd` |
| 146 | `randn` | Normal `(0, 1)` | `Philox4x32-10` + Box-Muller | Non-differentiable | `CpuSimd` |
| 147 | `randperm` | Random permutation `[0..n)` | `I64` | Non-differentiable | `CpuSimd` |

## 7. NN Activations, Normalization, Dropout, Embedding, and Softmax (`19`)

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 148 | `relu` | `max(x, 0)` | Float/Int | `g * (x > 0)` | `CpuSimd` |
| 149 | `gelu` | `none` / `tanh` approx | Float | Exact erf or tanh derivative | `CpuSimd` |
| 150 | `sigmoid` | `1 / (1 + exp(-x))` | Float | `g * out * (1 - out)` | `CpuSimd` |
| 151 | `elu` | `x > 0 ? x : a*(exp(x)-1)` | Float | `g * (x > 0 ? 1 : a*exp(x))` | `CpuSimd` |
| 152 | `hardtanh` | Clamp `[min, max]` | Float | `g` inside `(min, max)` | `CpuSimd` |
| 153 | `leaky_relu` | `x > 0 ? x : slope*x` | Float | `g * (x > 0 ? 1 : slope)` | `CpuSimd` |
| 154 | `_softmax` | Numerically stable softmax | Float (`F32` accum) | `out * (g - sum(g * out, dim))` | `CpuSimd` |
| 155 | `_log_softmax` | Log-softmax | Float (`F32` accum) | `g - exp(out) * sum(g, dim)` | `CpuSimd` |
| 156 | `native_dropout` | Mask + `1/(1-p)` scale | `(out, bool mask)` | `g * mask * scale` | `CpuSimd` |
| 157 | `embedding` | Table row lookup | `W[V,D], idx[...] -> [...,D]` | `embedding_dense_backward` | `CpuSimd` |
| 158 | `embedding_dense_backward` | Scatter-add row grads | `[V, D]` | Forward-only bwd op | `CpuSimd` |
| 159 | `_embedding_bag` | Pooled embedding lookup | `sum`/`mean`/`max` | Mode-weighted scatter-add | `CpuSimd` |
| 160 | `native_layer_norm` | Mean/var norm + affine | `(y, mean, rstd)` | `native_layer_norm_backward` | `CpuSimd` |
| 161 | `native_layer_norm_backward` | LayerNorm dx/dw/db | Tuple of 3 grads | Forward-only bwd op | `CpuSimd` |
| 162 | `native_group_norm` | Per-group norm + affine | `(y, mean, rstd)` | `native_group_norm_backward` | `CpuSimd` |
| 163 | `native_group_norm_backward` | GroupNorm dx/dw/db | Tuple of 3 grads | Forward-only bwd op | `CpuSimd` |
| 164 | `_native_batch_norm_legit` | BN with running stats | `(y, mean, invstd)` | Analytic BN backward | `CpuSimd` |
| 165 | `_native_batch_norm_legit_no_training` | Eval BN using stats | `(y, empty, empty)` | Fixed-stats scale | `CpuSimd` |
| 166 | `_native_batch_norm_legit.no_stats` | BN without running stats | `(y, mean, invstd)` | Analytic BN backward | `CpuSimd` |

## 8. Convolution, Pooling, Padding, Upsampling, Vision, Distance, and FFT (`27`)

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 167 | `convolution` | 1D/2D/3D conv + transpose | NCHW/NCL/NCDHW | `convolution_backward` | `BLAS/GEMM` |
| 168 | `convolution_backward` | Conv dx, dw, db | Tuple of 3 grads | Forward-only bwd op | `BLAS/GEMM` |
| 169 | `col2im` | Fold columns to 2D image | Float | `im2col` (unfold) | `CpuSimd` |
| 170 | `avg_pool1d` | 1D average pool | NCL | Uniform divide window | `CpuSimd` |
| 171 | `avg_pool2d` | 2D average pool | NCHW | `avg_pool2d_backward` | `CpuSimd` |
| 172 | `avg_pool2d_backward` | 2D avg pool grad | NCHW | Forward-only bwd op | `CpuSimd` |
| 173 | `avg_pool3d` | 3D average pool | NCDHW | Uniform divide 3D window | `CpuSimd` |
| 174 | `adaptive_avg_pool1d` | Adaptive 1D avg pool | NCL | Weighted window distribute | `CpuSimd` |
| 175 | `_adaptive_avg_pool2d` | Adaptive 2D avg pool | NCHW | `_adaptive_avg_pool2d_backward` | `CpuSimd` |
| 176 | `_adaptive_avg_pool2d_backward` | Adaptive 2D pool grad | NCHW | Forward-only bwd op | `CpuSimd` |
| 177 | `_adaptive_avg_pool3d` | Adaptive 3D avg pool | NCDHW | Weighted 3D distribute | `CpuSimd` |
| 178 | `max_pool2d_with_indices` | 2D max pool + idx | `(y, i64 idx)` | `max_pool2d_with_indices_backward` | `CpuSimd` |
| 179 | `max_pool2d_with_indices_backward` | Scatter grad via idx | NCHW | Forward-only bwd op | `CpuSimd` |
| 180 | `max_pool3d_with_indices` | 3D max pool + idx | `(y, i64 idx)` | Scatter grad via 3D idx | `CpuSimd` |
| 181 | `constant_pad_nd` | Constant border pad | Any rank | Slice interior of `g` | `copy` |
| 182 | `reflection_pad1d` | Mirror pad 1D | NCL | Accumulate folded border grads | `copy` |
| 183 | `reflection_pad2d` | Mirror pad 2D | NCHW | Accumulate folded border grads | `copy` |
| 184 | `reflection_pad3d` | Mirror pad 3D | NCDHW | Accumulate folded border grads | `copy` |
| 185 | `replication_pad2d` | Clamp-edge pad 2D | NCHW | Accumulate edge grads | `copy` |
| 186 | `replication_pad3d` | Clamp-edge pad 3D | NCDHW | Accumulate edge grads | `copy` |
| 187 | `upsample_bilinear2d.vec` | Bilinear resize 2D | NCHW | Bilinear transpose scatter | `CpuSimd` |
| 188 | `upsample_nearest2d.vec` | Nearest resize 2D | NCHW | Box-sum scatter | `CpuSimd` |
| 189 | `grid_sampler_2d` | Spatial grid sample | NCHW + `[N,H,W,2]` | Bilinear/nearest `dx`, `dgrid` | `CpuSimd` |
| 190 | `_cdist_forward` | Pairwise Lp distances | `[...,P,M], [...,R,M]` | Analytic Lp diff (p=2 fast path) | `CpuSimd` |
| 191 | `_pdist_forward` | Upper-tri pairwise Lp | `[N,M] -> [N(N-1)/2]` | Analytic Lp diff | `CpuSimd` |
| 192 | `_fft_r2c` | Real-to-complex FFT | Float -> `C64` | Scaled `_fft_c2r` | `CpuSimd` |
| 193 | `_fft_c2r` | Complex-to-real IFFT | `C64` -> Float | Scaled `_fft_r2c` | `CpuSimd` |

## 9. Preserved Fused High-Level Ops (`4`)

Removed from `torch.export.default_decompositions()` inside `marrow_decomp_table` so runtimes dispatch straight to fused BLAS/CUDA/MPS kernels:

| # | Operator | Semantics | Dtype / Shape Rule | Backward Rule | Tier |
| --- | --- | --- | --- | --- | --- |
| 194 | `linear` | `x @ W^T + b` | `[...,in], [out,in]` | `(g@W, g^T@x, sum(g))` | `BLAS/GEMM` |
| 195 | `scaled_dot_product_attention` | Causal/GQA/mask SDPA | `[B,H,S,D]` | Online-softmax FlashAttention bwd | `CUDA/MPS` |
| 196 | `rms_norm` | `x * rsqrt(mean(x^2)+eps) * w` | Last-N norm | Analytic fused RMSNorm dx/dw | `CpuSimd` |
| 197 | `silu` | `x * sigmoid(x)` | Float | `g * sig * (1 + x * (1 - sig))` | `CpuSimd` |
