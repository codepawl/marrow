# PyTorch Architecture Audit (`pytorch/pytorch` `2.17.0a0` / `2.16.0+cpu`)

**Audit Date**: `2026-12-25`
**Sources**: `pytorch/pytorch` `main` (`version.txt = 2.17.0a0`) and live verification against local `torch 2.16.0+cpu` via `uv`. Where local `2.16.0+cpu` differs slightly from upstream `2.17.0a0`, both exact numbers are recorded.

## 1. Core Runtime (`c10/core/` and `aten/src/ATen/`)

- **`TensorImpl`**: Refcounted `Storage` pointing to `StorageImpl` (`DataPtr`, `Allocator`, `nbytes`), `SizesAndStrides`, `storage_offset_`, `numel_`, `MemoryFormat` (`Contiguous`, `ChannelsLast`, `ChannelsLast3d`, `Preserve`), contiguity bitfields, `ScalarType`, `Device`, `DispatchKeySet`, `AutogradMetaInterface`, and `VariableVersion` counter.
- **Runtime subsystems**: `CPUAllocator`, `CachingDeviceAllocator`, `Stream`/`Event`/`DeviceGuard`, `GeneratorImpl` (Philox and MT19937), `DLPack`, `TensorIterator`, `SymInt`/`FakeTensor`, and multi-layer `DispatchKey` stack.

### All `49` `ScalarType` Values (`torch/headeronly/core/ScalarType.h`)

| Group | Count | Values |
| --- | --- | --- |
| Floats | `4` | `Half`, `BFloat16`, `Float`, `Double` |
| Ints and Bool | `9` | `Bool`, `Byte`, `Char`, `Short`, `Int`, `Long`, `UInt16`, `UInt32`, `UInt64` |
| Complex | `4` | `ComplexHalf`, `ComplexFloat`, `ComplexDouble`, `BComplex32` |
| FP8 / FP6 / FP4 | `8` | `Float8_e5m2`, `Float8_e4m3fn`, `Float8_e5m2fnuz`, `Float8_e4m3fnuz`, `Float8_e8m0fnu`, `Float8_e5m3fnu`, `Float4_e2m1fn_x2`, `Float6_e2m3fn_x4` |
| Quantized | `5` | `QInt8`, `QUInt8`, `QInt32`, `QUInt4x2`, `QUInt2x4` |
| Sub-byte / Bits | `19` | `Bits1x8`, `Bits2x4`, `Bits4x2`, `Bits8`, `Bits16`, `UInt1` to `UInt7` (`7`), `Int1` to `Int7` (`7`) |

Subtotal check: `4 + 9 + 4 + 8 + 5 + 19 = 49`.

### All `21` `DeviceType` Values (`torch/headeronly/core/DeviceType.h`)

`CPU`, `CUDA`, `MKLDNN`, `OPENGL`, `OPENCL`, `IDEEP`, `HIP`, `FPGA`, `MAIA`, `XLA`, `Vulkan`, `Metal`, `XPU`, `MPS`, `Meta`, `HPU`, `VE`, `Lazy`, `IPU`, `MTIA`, `PrivateUse1`.

## 2. ATen Operator Surface (`native_functions.yaml`, `637,831` B)

| Metric | Verified Count |
| --- | --- |
| Total operator schemas | `2,605` |
| Unique base op names | `1,566` |
| Single-`_` in-place base ops | `332` (`352` including `__` and overloads) |
| `.out` variants | `403` exact `.out` (`554` total including `*_out` and `out_*`) |
| `structured: True` | `280` |
| `structured_delegate` | `391` |
| `CompositeImplicitAutograd` | `89` |
| `CompositeExplicitAutograd` | `543` |
| `pointwise` / `reduction` | `546` / `71` |
| `view_copy` / `inplace_view` / `dynamic_output_shape` | `43` / `17` / `18` |

### All `20` Native Backend Subdirectories (`aten/src/ATen/native/`)

`ao_sparse`, `cpu`, `cuda`, `cudnn`, `hip`, `kleidiai`, `metal`, `miopen`, `mkl`, `mkldnn`, `mps`, `nested`, `quantized`, `sparse`, `transformers`, `ufunc`, `utils`, `vulkan`, `xnnpack`, `xpu`.

### Complete Verified `193` Core ATen IR Operators (`tag: core`)

Category subtotals: `33 + 45 + 19 + 3 + 37 + 10 + 19 + 27 = 193`.

| Category | Count | Operators (Target `marrow` Phase) |
| --- | --- | --- |
| Elementwise unary / math | `33` | `abs`, `acos`, `acosh`, `asin`, `asinh`, `atan`, `atanh`, `bitwise_not`, `ceil`, `cos`, `cosh`, `erf`, `exp`, `expm1`, `floor`, `isinf`, `isnan`, `log`, `log10`, `log1p`, `log2`, `logical_not`, `neg`, `reciprocal`, `round`, `rsqrt`, `sign`, `sin`, `sinh`, `sqrt`, `tan`, `tanh`, `trunc` (Tier-0 core math Phase 1, remainder Phase 3) |
| Elementwise binary, ternary, clamp, bitwise, logical, cmp | `45` | `add.Tensor`, `add.Scalar`, `sub.Tensor`, `sub.Scalar`, `mul.Tensor`, `mul.Scalar`, `div.Tensor`, `div.Tensor_mode`, `div.Scalar`, `div.Scalar_mode`, `pow.Tensor_Tensor`, `pow.Scalar`, `pow.Tensor_Scalar`, `fmod.Scalar`, `fmod.Tensor`, `remainder.Scalar`, `remainder.Tensor`, `atan2`, `atan2.out`, `maximum`, `minimum`, `clamp`, `clamp.Tensor`, `where.self`, `bitwise_and.Scalar`, `bitwise_and.Tensor`, `bitwise_or.Scalar`, `bitwise_or.Tensor`, `bitwise_xor.Scalar`, `bitwise_xor.Tensor`, `logical_and`, `logical_or`, `logical_xor`, `eq.Scalar`, `eq.Tensor`, `ne.Scalar`, `ne.Tensor`, `ge.Scalar`, `ge.Tensor`, `le.Scalar`, `le.Tensor`, `gt.Scalar`, `gt.Tensor`, `lt.Scalar`, `lt.Tensor` (Phase 1 to 3) |
| Reductions, scans, and sort | `19` | `sum.dim_IntList`, `mean`, `mean.dim`, `prod`, `prod.dim_int`, `var.dim`, `var.correction`, `max.dim`, `amax`, `min.dim`, `amin`, `argmax`, `argmin`, `any`, `any.dim`, `any.dims`, `cumsum`, `sort`, `topk` (Phase 1 to 3) |
| Linear algebra / GEMM | `3` | `mm`, `bmm`, `addmm` (Phase 1, vendor BLAS/CUDA/MPS) |
| Shape, views, copy, indexing, scatter/gather, sym | `37` | `view`, `as_strided`, `permute`, `expand`, `repeat`, `squeeze.dim`, `squeeze.dims`, `unsqueeze`, `slice.Tensor`, `select.int`, `diagonal`, `flip`, `cat`, `split_with_sizes`, `alias`, `clone`, `copy`, `_to_copy`, `resize_`, `slice_scatter`, `select_scatter`, `masked_scatter`, `index.Tensor`, `index_put`, `index_select`, `gather`, `scatter.src`, `scatter.value`, `scatter_add`, `scatter_reduce.two`, `nonzero`, `_local_scalar_dense`, `sym_size.int`, `sym_stride.int`, `sym_numel`, `sym_storage_offset`, `sym_is_contiguous` (Phase 1 to 3) |
| Creation and RNG | `10` | `empty.memory_format`, `empty_strided`, `full`, `full_like`, `fill.Scalar`, `scalar_tensor`, `arange.start_step`, `rand`, `randn`, `randperm` (Phase 1 to 2) |
| NN activations, norm, dropout, embedding, softmax | `19` | `relu`, `gelu`, `sigmoid`, `elu`, `hardtanh`, `leaky_relu`, `_softmax`, `_log_softmax`, `native_dropout`, `embedding`, `embedding_dense_backward`, `_embedding_bag`, `native_layer_norm`, `native_layer_norm_backward`, `native_group_norm`, `native_group_norm_backward`, `_native_batch_norm_legit`, `_native_batch_norm_legit_no_training`, `_native_batch_norm_legit.no_stats` (Phase 1 to 3) |
| Conv, pooling, padding, upsampling, vision, distance, FFT | `27` | `convolution`, `convolution_backward`, `col2im`, `avg_pool1d`, `avg_pool2d`, `avg_pool2d_backward`, `avg_pool3d`, `adaptive_avg_pool1d`, `_adaptive_avg_pool2d`, `_adaptive_avg_pool2d_backward`, `_adaptive_avg_pool3d`, `max_pool2d_with_indices`, `max_pool2d_with_indices_backward`, `max_pool3d_with_indices`, `constant_pad_nd`, `reflection_pad1d`, `reflection_pad2d`, `reflection_pad3d`, `replication_pad2d`, `replication_pad3d`, `upsample_bilinear2d.vec`, `upsample_nearest2d.vec`, `grid_sampler_2d`, `_cdist_forward`, `_pdist_forward`, `_fft_r2c`, `_fft_c2r` (Phase 2 to 3) |

*Note*: High-level fused ops such as `aten.linear`, `aten.scaled_dot_product_attention`, `aten.rms_norm`, and `aten.silu` sit **outside** the `193` Core ATen tag. `marrow` preserves them via a selective `.pt2` decomposition table for performance.

## 3. Autograd Engine (`torch/csrc/autograd/` and `derivatives.yaml`)

- **`derivatives.yaml` (`190,925` B)**: `695` explicit derivative rules.
- **`engine.cpp` (`1,998` lines)**:
  - `Engine::compute_dependencies` (L1423) walks reachable backward nodes from `graph_root` (pruned by `min_topo_nr` when an `inputs` subset is passed via `exec_info_`) and counts incoming edges per `Node`.
  - Per-device `device_ready_queues_` dispatch nodes when their dependency count reaches `0`.
  - `evaluate_function` (L1224) guards the canonical stream (`OptionalStreamGuard`), waits on cross-stream accelerator events via `opt_parent_stream->wait(opt_ready_event)` (L1245 to L1261), calls `call_function`, and calls `fn.release_variables()` immediately when `!graph_task->keep_graph_` (L1303 to L1305) to free saved activations mid-backward.
  - Also supports `reentrant` nested backwards (via TLS `tls_current_graph_task` and `tls_local_ready_queue`), `AccumulateGrad` leaf accumulation, `AnomalyMode` NaN checks (L1318), `create_graph=True` higher-order derivatives, `GradMode`/`InferenceMode`, and `checkpoint` recomputation.
- **`variable.cpp` (`rebase_history`, L214 to L255)**:
  - Views hold `DifferentiableViewMeta` pointing to `view_info.base_` and sharing the base `version_counter` (L57 to L59).
  - In-place mutation of a view calls `bump_version` (catching stale `SavedVariable` tensors) and wraps the op `grad_fn` inside a `CopySlices` node attached to `view_info.base_`.

## 4. Neural Network Authoring (`torch/nn/` and LibTorch)

### All `163` Exported `torch.nn.modules.__all__` Symbols Across `23` Files

Verified directly against local `torch 2.16.0+cpu` and upstream `2.17.0a0`.

| Source File | Count | Exported Symbols |
| --- | --- | --- |
| `torch.nn.modules.activation` | 29 | `CELU`, `ELU`, `GELU`, `GLU`, `Hardshrink`, `Hardsigmoid`, `Hardswish`, `Hardtanh`, `LeakyReLU`, `LogSigmoid`, `LogSoftmax`, `Mish`, `MultiheadAttention`, `PReLU`, `RReLU`, `ReLU`, `ReLU6`, `SELU`, `SiLU`, `Sigmoid`, `Softmax`, `Softmax2d`, `Softmin`, `Softplus`, `Softshrink`, `Softsign`, `Tanh`, `Tanhshrink`, `Threshold` |
| `torch.nn.modules.adaptive` | 1 | `AdaptiveLogSoftmaxWithLoss` |
| `torch.nn.modules.batchnorm` | 7 | `BatchNorm1d`, `BatchNorm2d`, `BatchNorm3d`, `LazyBatchNorm1d`, `LazyBatchNorm2d`, `LazyBatchNorm3d`, `SyncBatchNorm` |
| `torch.nn.modules.channelshuffle` | 1 | `ChannelShuffle` |
| `torch.nn.modules.container` | 6 | `Container`, `ModuleDict`, `ModuleList`, `ParameterDict`, `ParameterList`, `Sequential` |
| `torch.nn.modules.conv` | 12 | `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose1d`, `ConvTranspose2d`, `ConvTranspose3d`, `LazyConv1d`, `LazyConv2d`, `LazyConv3d`, `LazyConvTranspose1d`, `LazyConvTranspose2d`, `LazyConvTranspose3d` |
| `torch.nn.modules.distance` | 2 | `CosineSimilarity`, `PairwiseDistance` |
| `torch.nn.modules.dropout` | 6 | `AlphaDropout`, `Dropout`, `Dropout1d`, `Dropout2d`, `Dropout3d`, `FeatureAlphaDropout` |
| `torch.nn.modules.flatten` | 2 | `Flatten`, `Unflatten` |
| `torch.nn.modules.fold` | 2 | `Fold`, `Unfold` |
| `torch.nn.modules.instancenorm` | 6 | `InstanceNorm1d`, `InstanceNorm2d`, `InstanceNorm3d`, `LazyInstanceNorm1d`, `LazyInstanceNorm2d`, `LazyInstanceNorm3d` |
| `torch.nn.modules.linear` | 4 | `Bilinear`, `Identity`, `LazyLinear`, `Linear` |
| `torch.nn.modules.linear_cross_entropy_options` | 1 | `LinearCrossEntropyOptions` |
| `torch.nn.modules.loss` | 23 | `BCELoss`, `BCEWithLogitsLoss`, `CTCLoss`, `CosineEmbeddingLoss`, `CrossEntropyLoss`, `GaussianNLLLoss`, `HingeEmbeddingLoss`, `HuberLoss`, `KLDivLoss`, `L1Loss`, `LinearCrossEntropyLoss`, `MSELoss`, `MarginRankingLoss`, `MultiLabelMarginLoss`, `MultiLabelSoftMarginLoss`, `MultiMarginLoss`, `NLLLoss`, `NLLLoss2d`, `PoissonNLLLoss`, `SmoothL1Loss`, `SoftMarginLoss`, `TripletMarginLoss`, `TripletMarginWithDistanceLoss` |
| `torch.nn.modules.module` | 1 | `Module` |
| `torch.nn.modules.normalization` | 5 | `CrossMapLRN2d`, `GroupNorm`, `LayerNorm`, `LocalResponseNorm`, `RMSNorm` |
| `torch.nn.modules.padding` | 15 | `CircularPad1d`, `CircularPad2d`, `CircularPad3d`, `ConstantPad1d`, `ConstantPad2d`, `ConstantPad3d`, `ReflectionPad1d`, `ReflectionPad2d`, `ReflectionPad3d`, `ReplicationPad1d`, `ReplicationPad2d`, `ReplicationPad3d`, `ZeroPad1d`, `ZeroPad2d`, `ZeroPad3d` |
| `torch.nn.modules.pixelshuffle` | 2 | `PixelShuffle`, `PixelUnshuffle` |
| `torch.nn.modules.pooling` | 20 | `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d`, `AdaptiveAvgPool3d`, `AdaptiveMaxPool1d`, `AdaptiveMaxPool2d`, `AdaptiveMaxPool3d`, `AvgPool1d`, `AvgPool2d`, `AvgPool3d`, `FractionalMaxPool2d`, `FractionalMaxPool3d`, `LPPool1d`, `LPPool2d`, `LPPool3d`, `MaxPool1d`, `MaxPool2d`, `MaxPool3d`, `MaxUnpool1d`, `MaxUnpool2d`, `MaxUnpool3d` |
| `torch.nn.modules.rnn` | 8 | `GRU`, `GRUCell`, `LSTM`, `LSTMCell`, `RNN`, `RNNBase`, `RNNCell`, `RNNCellBase` |
| `torch.nn.modules.sparse` | 2 | `Embedding`, `EmbeddingBag` |
| `torch.nn.modules.transformer` | 5 | `Transformer`, `TransformerDecoder`, `TransformerDecoderLayer`, `TransformerEncoder`, `TransformerEncoderLayer` |
| `torch.nn.modules.upsampling` | 3 | `Upsample`, `UpsamplingBilinear2d`, `UpsamplingNearest2d` |
| **Total** | **163** | `23` files |

### `torch.nn.functional` (`142` Lowercase Callables in `2.16.0+cpu`, `144` Public Ops in Upstream `2.17.0a0`)

Upstream `2.17.0a0` counts `108` public Python `def`s plus `36` C++-bound `_add_docstr` ops (`144` total, `135` top-level `def`s including `27` private). Local `torch 2.16.0+cpu` exposes these `142` lowercase public callables (plus `3` local classes `ScalingAlgorithm`, `ScalingType`, `SwizzleType`):

`adaptive_avg_pool1d`, `adaptive_avg_pool2d`, `adaptive_avg_pool3d`, `adaptive_max_pool1d`, `adaptive_max_pool1d_with_indices`, `adaptive_max_pool2d`, `adaptive_max_pool2d_with_indices`, `adaptive_max_pool3d`, `adaptive_max_pool3d_with_indices`, `affine_grid`, `alpha_dropout`, `assert_int_or_pair`, `avg_pool1d`, `avg_pool2d`, `avg_pool3d`, `batch_norm`, `bilinear`, `binary_cross_entropy`, `binary_cross_entropy_with_logits`, `boolean_dispatch`, `celu`, `celu_`, `channel_shuffle`, `conv1d`, `conv2d`, `conv3d`, `conv_tbc`, `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d`, `cosine_embedding_loss`, `cosine_similarity`, `cross_entropy`, `ctc_loss`, `dropout`, `dropout1d`, `dropout2d`, `dropout3d`, `elu`, `elu_`, `embedding`, `embedding_bag`, `feature_alpha_dropout`, `fold`, `fractional_max_pool2d`, `fractional_max_pool2d_with_indices`, `fractional_max_pool3d`, `fractional_max_pool3d_with_indices`, `gaussian_nll_loss`, `gelu`, `glu`, `grid_sample`, `group_norm`, `grouped_mm`, `gumbel_softmax`, `handle_torch_function`, `hardshrink`, `hardsigmoid`, `hardswish`, `hardtanh`, `hardtanh_`, `has_torch_function`, `has_torch_function_unary`, `has_torch_function_variadic`, `hinge_embedding_loss`, `huber_loss`, `instance_norm`, `interpolate`, `kl_div`, `l1_loss`, `layer_norm`, `leaky_relu`, `leaky_relu_`, `linear`, `linear_cross_entropy`, `local_response_norm`, `log_softmax`, `logsigmoid`, `lp_pool1d`, `lp_pool2d`, `lp_pool3d`, `margin_ranking_loss`, `max_pool1d`, `max_pool1d_with_indices`, `max_pool2d`, `max_pool2d_with_indices`, `max_pool3d`, `max_pool3d_with_indices`, `max_unpool1d`, `max_unpool2d`, `max_unpool3d`, `mish`, `mse_loss`, `multi_head_attention_forward`, `multi_margin_loss`, `multilabel_margin_loss`, `multilabel_soft_margin_loss`, `native_channel_shuffle`, `nll_loss`, `normalize`, `one_hot`, `pad`, `pairwise_distance`, `pdist`, `pixel_shuffle`, `pixel_unshuffle`, `poisson_nll_loss`, `prelu`, `quantize_tensor`, `quantize_tensor_dual`, `relu`, `relu6`, `relu_`, `rms_norm`, `rrelu`, `rrelu_`, `scaled_addmm`, `scaled_addmm_`, `scaled_dot_product_attention`, `scaled_grouped_mm`, `scaled_mm`, `selu`, `selu_`, `sigmoid`, `silu`, `smooth_l1_loss`, `soft_margin_loss`, `softmax`, `softmin`, `softplus`, `softshrink`, `softsign`, `tanh`, `tanhshrink`, `threshold`, `threshold_`, `triplet_margin_loss`, `triplet_margin_with_distance_loss`, `unfold`, `upsample`, `upsample_bilinear`, `upsample_nearest`.

### `torch.nn.init` (`15` Primary Functions)

`calculate_gain`, `uniform_`, `normal_`, `trunc_normal_`, `constant_`, `ones_`, `zeros_`, `eye_`, `dirac_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `orthogonal_`, `sparse_`. (Local `torch 2.16.0+cpu` also exposes non-underscore deprecated aliases such as `constant`, `dirac`, `eye`, `kaiming_normal`, `kaiming_uniform`, `normal`, `orthogonal`, `sparse`, `uniform`, `xavier_normal`, `xavier_uniform`.)

### LibTorch C++ Reference (`torch/csrc/api/include/torch/`)

Uses explicit `register_module`, `register_parameter`, and `register_buffer`, `24` `nn/modules/` headers, and `6` optimizers (`adagrad`, `adam`, `adamw`, `lbfgs`, `rmsprop`, `sgd`). `marrow_nn` adopts this explicit registration style.

## 5. Optimizers, Schedulers, AMP, Data, and Distributions

- **All `15` `torch.optim` optimizers** (verified on `torch 2.16.0+cpu`): `ASGD`, `Adadelta`, `Adafactor`, `Adagrad`, `Adam`, `AdamW`, `Adamax`, `LBFGS`, `Muon`, `NAdam`, `RAdam`, `RMSprop`, `Rprop`, `SGD`, `SparseAdam` (plus `Optimizer`, `swa_utils`, `functional`).
- **All `15` public `torch.optim.lr_scheduler` schedulers** (plus base `LRScheduler` and legacy `_LRScheduler`): `ChainedScheduler`, `ConstantLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `CyclicLR`, `ExponentialLR`, `LambdaLR`, `LinearLR`, `MultiStepLR`, `MultiplicativeLR`, `OneCycleLR`, `PolynomialLR`, `ReduceLROnPlateau`, `SequentialLR`, `StepLR`.
- **Training and data**: `torch.amp` (`autocast` plus `GradScaler`), `torch.utils.data` (`Dataset`, `IterableDataset`, `Sampler`, `DataLoader`), `torch.distributions` (`40+` distributions), and `torch.distributed` (`DDP`, `FSDP2`, `DTensor`, `c10d`).

## 6. `.pt2` Serialization Wire Format (`schema.py`) and Zero-Python Runtimes

### Critical Export Finding (Verified Live on `torch 2.16.0+cpu`)

Calling `torch.export.export(TinyMLP(), (torch.randn(2, 4),))` emits **pre-decomposition Training IR** (`torch.ops.aten.linear.default`, `torch.ops.aten.relu.default`), **not** Core ATen `193` ops (`aten.linear` is absent from `tag: core`). You must call `ep = ep.run_decompositions()` (or pass a selective `decomp_table` preserving fused ops) before `torch.export.save()` to obtain Core ATen (`permute.default`, `addmm.default`, `relu.default`).

### Exact `.pt2` ZIP Archive Layout (Verified Live on `torch 2.16.0+cpu`)

All entries live under the dynamic **`<archive_stem>/`** prefix matching the saved `.pt2` filename stem (for example, `tiny_mlp/` inside `tiny_mlp.pt2`, not a hardcoded `archive/` literal):

- `<stem>/archive_format` (`"pt2"`), `<stem>/archive_version` (`"0"`), `<stem>/byteorder` (`"little"`)
- `<stem>/models/<name>.json`: `ExportedProgram` containing `graph_module` (`Graph { inputs, outputs, nodes, tensor_values, sym_int_values, sym_bool_values, is_single_tensor_return, custom_obj_values }`, `GraphSignature { input_specs, output_specs }`, `module_call_graph`), `opset_version`, `range_constraints`, `schema_version`, `torch_version`, `verifiers`, `guards_code`
- `<stem>/data/weights/<name>_weights_config.json`: `PayloadConfig { config: dict[fqn, PayloadMeta] }`, where `PayloadMeta { path_name, is_param, use_pickle, tensor_meta }` points to raw binary `<stem>/data/weights/weight_*` when `use_pickle == false`
- `<stem>/data/constants/<name>_constants_config.json` and `<stem>/data/constants/tensor_*`

### Exact `torch/_export/serde/schema.py` (`574` lines) Enums and Unions

- **`ScalarType` IntEnum (`22` exportable dtypes)**: `UNKNOWN=0`, `BYTE=1`, `CHAR=2`, `SHORT=3`, `INT=4`, `LONG=5`, `HALF=6`, `FLOAT=7`, `DOUBLE=8`, `COMPLEXHALF=9`, `COMPLEXFLOAT=10`, `COMPLEXDOUBLE=11`, `BOOL=12`, `BFLOAT16=13`, `UINT16=28`, `FLOAT8E4M3FN=29`, `FLOAT8E5M2=30`, `FLOAT8E4M3FNUZ=31`, `FLOAT8E5M2FNUZ=32`, `FLOAT8E8M0FNU=33`, `UINT32=34`, `UINT64=35`.
- **`Argument` externally-tagged union (`31` variants)**: `as_none`, `as_tensor`, `as_tensors`, `as_int`, `as_ints`, `as_float`, `as_floats`, `as_string`, `as_strings`, `as_sym_int`, `as_sym_ints`, `as_scalar_type`, `as_memory_format`, `as_layout`, `as_device`, `as_bool`, `as_bools`, `as_sym_bool`, `as_sym_bools`, `as_graph`, `as_optional_tensors`, `as_custom_obj`, `as_operator`, `as_sym_float`, `as_sym_floats`, `as_optional_tensor`, `as_complex`, `as_nested_tensors`, `as_int_lists`, `as_string_to_argument`, `as_float_lists`.
- **`InputSpec` (`7` variants)**: `user_input`, `parameter`, `buffer`, `tensor_constant`, `custom_obj`, `token`, `constant_input`.
- **`OutputSpec` (`8` variants)**: `user_output`, `loss_output`, `buffer_mutation`, `gradient_to_parameter`, `gradient_to_user_input`, `user_input_mutation`, `token`, `parameter_mutation`. (This enables joint forward+backward training graphs inside `.pt2`.)

### Other Runtimes and Formats

- **`torch/nativert/`**: PyTorch's zero-Python C++ `.pt2` runtime (JSON graph deserialization, constant folding, memory planning, static dispatch, inter-op parallelism, optional AOTInductor/delegate lowering).
- **`torch.compile`**: TorchDynamo graph capture, AOTAutograd forward+backward tracing, and TorchInductor codegen (`AOTInductor` for standalone C++/.so export, `ExecuTorch` for edge runtimes).
- **External formats**: `safetensors` (JSON header plus raw aligned tensor bytes) and `GGUF` (supported read-side by Blood `pkg/gguf`).

## 7. Remaining Top-Level `torch.*` Submodules Audited on `2.16.0+cpu`

### All `51` Public Top-Level `torch` Submodules

`accelerator`, `amp`, `ao`, `autograd`, `backends`, `compiler`, `contrib`, `cpu`, `cuda`, `distributed`, `distributions`, `export`, `fft`, `foreach`, `func`, `functional`, `futures`, `fx`, `hub`, `jit`, `library`, `linalg`, `masked`, `monitor`, `mps`, `mtia`, `multiprocessing`, `nativert`, `nested`, `nn`, `numa`, `onnx`, `optim`, `overrides`, `package`, `profiler`, `quantization`, `quasirandom`, `random`, `return_types`, `serialization`, `signal`, `sparse`, `special`, `storage`, `testing`, `torch_version`, `types`, `utils`, `version`, `xpu`.

### `torch.linalg` (`43` Callable Ops plus `LinAlgError`)

`cholesky`, `cholesky_ex`, `cond`, `cross`, `det`, `diagonal`, `eig`, `eigh`, `eigvals`, `eigvalsh`, `householder_product`, `inv`, `inv_ex`, `ldl_factor`, `ldl_factor_ex`, `ldl_solve`, `lstsq`, `lu`, `lu_factor`, `lu_factor_ex`, `lu_solve`, `matmul`, `matrix_exp`, `matrix_norm`, `matrix_power`, `matrix_rank`, `matrix_sqrth`, `multi_dot`, `norm`, `pinv`, `polar`, `qr`, `slogdet`, `solve`, `solve_ex`, `solve_triangular`, `svd`, `svdvals`, `tensorinv`, `tensorsolve`, `vander`, `vecdot`, `vector_norm`.

*Note*: `polar` (or Newton-Schulz orthogonalization) is required by the `Muon` optimizer.

### `torch.fft` (`22` Ops) and `torch.signal`

`fft`, `fft2`, `fftfreq`, `fftn`, `fftshift`, `hfft`, `hfft2`, `hfftn`, `ifft`, `ifft2`, `ifftn`, `ifftshift`, `ihfft`, `ihfft2`, `ihfftn`, `irfft`, `irfft2`, `irfftn`, `rfft`, `rfft2`, `rfftfreq`, `rfftn`. `torch.signal` builds windowing functions on top of these transforms.

### `torch.special` (`56` Callable Ops)

`airy_ai`, `bessel_j0`, `bessel_j1`, `bessel_y0`, `bessel_y1`, `chebyshev_polynomial_t`, `chebyshev_polynomial_u`, `chebyshev_polynomial_v`, `chebyshev_polynomial_w`, `digamma`, `entr`, `erf`, `erfc`, `erfcx`, `erfinv`, `exp2`, `expit`, `expm1`, `gammainc`, `gammaincc`, `gammaln`, `hermite_polynomial_h`, `hermite_polynomial_he`, `i0`, `i0e`, `i1`, `i1e`, `laguerre_polynomial_l`, `legendre_polynomial_p`, `log1p`, `log_ndtr`, `log_softmax`, `logit`, `logsumexp`, `modified_bessel_i0`, `modified_bessel_i1`, `modified_bessel_k0`, `modified_bessel_k1`, `multigammaln`, `ndtr`, `ndtri`, `polygamma`, `psi`, `round`, `scaled_modified_bessel_k0`, `scaled_modified_bessel_k1`, `shifted_chebyshev_polynomial_t`, `shifted_chebyshev_polynomial_u`, `shifted_chebyshev_polynomial_v`, `shifted_chebyshev_polynomial_w`, `sinc`, `softmax`, `spherical_bessel_j0`, `xlog1py`, `xlogy`, `zeta`.

### `torch.distributions` (`42` Concrete Classes)

`Bernoulli`, `Beta`, `Binomial`, `Categorical`, `Cauchy`, `Chi2`, `ContinuousBernoulli`, `Dirichlet`, `Exponential`, `ExponentialFamily`, `FisherSnedecor`, `Gamma`, `GeneralizedPareto`, `Geometric`, `Gumbel`, `HalfCauchy`, `HalfNormal`, `Independent`, `InverseGamma`, `Kumaraswamy`, `LKJCholesky`, `Laplace`, `LogNormal`, `LogisticNormal`, `LowRankMultivariateNormal`, `MixtureSameFamily`, `Multinomial`, `MultivariateNormal`, `NegativeBinomial`, `Normal`, `OneHotCategorical`, `OneHotCategoricalStraightThrough`, `Pareto`, `Poisson`, `RelaxedBernoulli`, `RelaxedOneHotCategorical`, `StudentT`, `TransformedDistribution`, `Uniform`, `VonMises`, `Weibull`, `Wishart`.

### `torch.nn.utils` (`27` Public Entries plus `rnn`) and `torch.nn.attention`

- **`torch.nn.utils`**: `clip_grad`, `clip_grad_norm`, `clip_grad_norm_`, `clip_grad_value_`, `clip_grads_with_norm_`, `convert_conv2d_weight_memory_format`, `convert_conv3d_weight_memory_format`, `convert_parameters`, `fuse_conv_bn_eval`, `fuse_conv_bn_weights`, `fuse_linear_bn_eval`, `fuse_linear_bn_weights`, `fusion`, `get_total_norm`, `init`, `memory_format`, `parameters_to_vector`, `parametrizations`, `parametrize`, `remove_spectral_norm`, `remove_weight_norm`, `rnn`, `skip_init`, `spectral_norm`, `stateless`, `vector_to_parameters`, `weight_norm`.
- **`torch.nn.utils.rnn`**: `PackedSequence`, `pack_padded_sequence`, `pack_sequence`, `pad_packed_sequence`, `pad_sequence`, `unpack_sequence`, `unpad_sequence`.
- **`torch.nn.attention`**: `SDPBackend`, `SDPAParams`, `sdpa_kernel`, `can_use_flash_attention`, `can_use_efficient_attention`, `activate_flash_attention_impl`, `enable_cudnn_sdp_python`, `list_flash_attention_impls`, `register_flash_attention_impl`.

### `torch.autograd` User APIs and `torch.func` (`15` Public Functions)

- **`torch.autograd`**: custom `Function`, `backward`, `grad`, `forward_ad`, `functional`, `gradcheck`, `gradgradcheck`, `no_grad`, `enable_grad`, `inference_mode`, `detect_anomaly`, `set_grad_enabled`, `SavedTensor`, tensor and module hooks (`register_hook`, `register_forward_hook`, `register_full_backward_hook`).
- **`torch.func`**: `debug_unwrap`, `functional_call`, `functionalize`, `grad`, `grad_and_value`, `hessian`, `jacfwd`, `jacrev`, `jvp`, `linearize`, `rearrange`, `replace_all_batch_norm_modules_`, `stack_module_state`, `vjp`, `vmap`.

### Other Submodules Needed for Real Workloads

- **`torch.ao`**: `nn`, `ns`, `pruning`, `quantization` (quantized layers, QAT, PTQ, pruning).
- **`torch.sparse` (`26` public symbols)**: CSR/COO/BSC tensors, `addmm`, `mm`, `sampled_addmm`, `spsolve`, `spdiags`, `SparseSemiStructuredTensor`, `SparseSemiStructuredTensorCUSPARSELT`, `SparseSemiStructuredTensorCUTLASS`, `to_sparse_semi_structured`.
- **`torch.nested`**: Jagged/ragged tensors for variable-length sequences without padding waste.
- **`torch.random`**: `Generator`, `default_generator`, `manual_seed`, `seed`, `initial_seed`, `get_rng_state`, `set_rng_state`, `fork_rng` (Philox replay required for activation checkpointing).
- **`torch.serialization`**: Legacy `.pt`/`.pth` ZIP + pickle archives, `weights_only=True` safe globals (`add_safe_globals`, `get_safe_globals`, `clear_safe_globals`), endianness and mmap options.
- **`torch.cuda` (`158` public symbols)**: `CachingAllocator`, `record_stream`, pinned host memory, async H2D/D2H transfers, Streams/Events, and `CUDAGraph` capture/replay.
- **`torch.profiler`**: `profile`, `record_function`, `schedule`, `ProfilerActivity`, `ExecutionTraceObserver`, `KinetoStepTracker`, `tensorboard_trace_handler`.
- **`torch.testing`**: `assert_close`, `assert_allclose`, `make_tensor`, `FileCheck`.
