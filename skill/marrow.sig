// Compact API signature sheet for AI coding agents (source checkout, Blood v0.0.30)

// Hardware Backend Selection
//   CPU SIMD:  provide { marrow_core.Backend.CpuSimd } { ... }
//   CUDA GPU:  provide { marrow_cuda.CudaDevice } { ... }       // Device.Cuda { index: 0u8 }
//   Metal GPU: provide { marrow_metal.MetalDevice } { ... }     // Device.Metal { index: 0u8 }

// marrow_core (caps: [], 0 unsafe)
enum DType { F32, F64, F16, Bf16, I64, I32, I16, I8, U8, U16, U32, U64, Bool, C64, F8E4M3, F8E5M2 }
enum Device { Cpu, Cuda { index: u8 }, Metal { index: u8 }, Meta }
service Backend { add_f32, rmsnorm_f32, layernorm_f32, softmax_f32, gemm_f32, sdpa_f32, conv2d_f32, dev_alloc, dev_free, dev_transfer, dev_exec, dev_sync }
fn Context.default(seed: u64) -> Context
fn Context.begin_scope(mut ctx) -> ScopeMark
fn Context.end_scope(mut ctx, mark: ScopeMark)
fn Context.end_scope_backend(mut ctx, mark: ScopeMark) needs { Backend }
fn Context.zero_grad_backend(mut ctx, t: Tensor) needs { Backend } fails { MarrowError }
fn Context.to_device_backend(mut ctx, t: Tensor, target: Device) -> Tensor needs { Backend } fails { MarrowError }
fn Context.empty_device_cache(mut ctx, device: Device) -> Result<(), MarrowError> needs { Backend }
fn Context.write_f32_inplace_backend(mut ctx, t: Tensor, values: [f32]) needs { Backend } fails { MarrowError }
fn Context.dev_copy_into_inplace(mut ctx, dst: Tensor, src: Tensor) needs { Backend } fails { MarrowError }
fn Context.dev_sum_rows(mut ctx, a: Tensor) -> Tensor needs { Backend } fails { MarrowError }
fn Context.dev_softmax_bwd(mut ctx, grad_out: Tensor, saved_out: Tensor, dim: i64) -> Tensor needs { Backend } fails { MarrowError }
fn Context.to_dtype(mut ctx, a: Tensor, target: DType) -> Tensor needs { Backend } fails { MarrowError }
fn Context.masked_fill(mut ctx, a: Tensor, mask: Tensor, value: f32) -> Tensor needs { Backend } fails { MarrowError }
fn Context.tril(mut ctx, a: Tensor, diagonal: i64) -> Tensor needs { Backend } fails { MarrowError }
fn Context.triu(mut ctx, a: Tensor, diagonal: i64) -> Tensor needs { Backend } fails { MarrowError }
fn Context.scatter_add(mut ctx, a: Tensor, dim: i64, index: Tensor, src: Tensor) -> Tensor needs { Backend } fails { MarrowError }
fn Context.dev_sdpa_window(mut ctx: Context, q: Tensor, k: Tensor, v: Tensor, mask_opt: Option<Tensor>, is_causal: bool, window_size: u64, scale: f32) -> (Tensor, Tensor) needs { Backend } fails { MarrowError }
fn Context.sdpa_window(mut ctx, q: Tensor, k: Tensor, v: Tensor, attn_mask: Option<Tensor>, is_causal: bool, window_size: u64, scale: f32) -> Tensor needs { Backend } fails { MarrowError }
// GPU-native elementwise & compare ops (all needs { Backend }):
//   neg, abs, exp, expm1, log, log1p, sqrt, rsqrt, reciprocal, sin, cos, erf, tanh, sigmoid, relu, silu, gelu, sign
//   add, sub, mul, div, pow_tensor, maximum, minimum, eq_tensor, lt_tensor, gt_tensor, where_self, clamp, dropout
//   mm, bmm, matmul, linear, softmax, log_softmax, rms_norm, layer_norm, sum_dim, mean_dim, argmax, argmin, topk, cat

// marrow_autograd (caps: [], 0 unsafe)
linear struct NoGradGuard { pub prev_enabled: bool }
fn Tape.new() -> Tape
fn Tape.clear(mut tape)
fn Tape.no_grad(mut tape) -> NoGradGuard
fn Tape.restore_grad(mut tape, move guard: NoGradGuard)
fn Tape.backward(mut tape, mut ctx, loss: Tensor, grad_output: Option<Tensor>, retain_graph: bool) needs { Backend } fails { MarrowError }
fn Tape.backward_with_runners(mut tape, mut ctx, loss: Tensor, grad_output: Option<Tensor>, retain_graph: bool) needs { Backend, CheckpointRunner, CustomOpRunner } fails { MarrowError }
service CheckpointRunner default CheckpointRunner.None { fn run(fn_id: u32, payload_id: u64, mut ctx, mut tape, inputs: [Tensor]) -> Tensor fails { MarrowError } }
service CustomOpRunner default CustomOpRunner.None { fn backward(op_id: u32, payload_id: u64, mut ctx, inputs: [Tensor], grad_out: Tensor) -> Vec<Tensor> fails { MarrowError } }
fn ag_detach(mut ctx, x: Tensor) -> Tensor fails { MarrowError }
fn ag_checkpoint(mut ctx, mut tape, fn_id: u32, inputs: [Tensor]) -> Tensor fails { MarrowError }
fn ag_custom(mut ctx, mut tape, op_id: u32, payload_id: u64, inputs: [Tensor], out: Tensor) -> Tensor fails { MarrowError }
fn ag_checkpoint_service(mut ctx, mut tape, fn_id: u32, payload_id: u64, inputs: [Tensor]) -> Tensor needs { Backend, CheckpointRunner } fails { MarrowError }
fn ag_custom_op_service(mut ctx, mut tape, op_id: u32, payload_id: u64, inputs: [Tensor], out: Tensor) -> Tensor fails { MarrowError }
fn ag_checkpoint_v2(mut ctx, mut tape, fn_id: u32, payload_id: u64, inputs: [Tensor]) -> Tensor fails { MarrowError }
fn ag_custom_v2(mut ctx, mut tape, op_id: u32, payload_id: u64, inputs: [Tensor], out: Tensor) -> Tensor fails { MarrowError }
// Core ag_* ops (all needs { Backend }):
//   ag_neg, ag_abs, ag_exp, ag_expm1, ag_log, ag_log1p, ag_sqrt, ag_rsqrt, ag_reciprocal, ag_sin, ag_cos, ag_erf
//   ag_tanh, ag_sigmoid, ag_relu, ag_relu6, ag_silu, ag_gelu, ag_leaky_relu, ag_elu, ag_hardtanh, ag_hardswish, ag_hardsigmoid, ag_mish, ag_softplus, ag_pow_scalar
//   ag_add, ag_sub, ag_mul, ag_div, ag_mul_scalar, ag_add_scalar, ag_where, ag_dropout
//   ag_mm, ag_addmm, ag_bmm, ag_matmul, ag_linear, ag_embedding, ag_rms_norm, ag_layer_norm, ag_softmax, ag_log_softmax, ag_sdpa, ag_rope, ag_rope_offset
//   ag_conv1d, ag_conv2d, ag_conv3d, ag_conv_transpose2d, ag_conv_transpose2d_padded, ag_pad_2d, ag_batch_norm, ag_group_norm, ag_instance_norm2d, ag_max_pool2d, ag_avg_pool2d
//   ag_adaptive_avg_pool2d, ag_upsample_nearest2d, ag_upsample_bilinear2d, ag_view, ag_reshape, ag_contiguous, ag_permute, ag_transpose, ag_cat
//   ag_squeeze, ag_unsqueeze, ag_expand, ag_slice_dim, ag_slice_dim_step, ag_select, ag_gather, ag_index_select, ag_scatter_add, ag_topk, ag_clamp
//   ag_to_dtype, ag_masked_fill, ag_tril, ag_triu, ag_sum_all, ag_mean_all, ag_sum_dim, ag_mean_dim, ag_var_dim, ag_max_dim, ag_min_dim
//   ag_cross_entropy, ag_mse_loss, ag_l1_loss, ag_bce_with_logits, ag_nll_loss, ag_smooth_l1_loss, ag_huber_loss, ag_bce_loss, ag_kl_div_loss, ag_cosine_embedding_loss

// Fused Sequence, Linear-Attention & Tiled Kernels (prefer over host `for` chunk loops on GPU)
fn ag_sdpa_window(mut ctx, mut tape, q: Tensor, k: Tensor, v: Tensor, attn_mask: Option<Tensor>, is_causal: bool, window_size: u64, scale: f32) -> Tensor needs { Backend } fails { MarrowError }
fn ag_causal_conv1d(mut ctx, mut tape, x: Tensor, weight: Tensor, bias: Option<Tensor>, silu: bool) -> Tensor needs { Backend } fails { MarrowError }
fn ag_affine_scan(mut ctx, mut tape, decay: Tensor, drive: Tensor) -> Tensor needs { Backend } fails { MarrowError }
fn ag_affine_scan_with_state(mut ctx, mut tape, decay: Tensor, inp: Tensor, h0: Option<Tensor>) -> (Tensor, Tensor) needs { Backend } fails { MarrowError }
fn ag_gated_delta_rule(mut ctx, mut tape, q: Tensor, k: Tensor, v: Tensor, log_g: Tensor, beta: Tensor, init_state: Option<Tensor>, qk_norm_eps: f32) -> (Tensor, Tensor) needs { Backend } fails { MarrowError }
fn ag_gated_delta_rule_ext(mut ctx, mut tape, q: Tensor, k: Tensor, v: Tensor, log_g: Tensor, beta: Tensor, init_state: Option<Tensor>, qk_norm_eps: f32, shift_key: bool) -> (Tensor, Tensor) needs { Backend } fails { MarrowError }
fn ag_momentum_delta_rule_ext(mut ctx, mut tape, q: Tensor, k: Tensor, v: Tensor, log_g: Tensor, beta: Tensor, theta: Tensor, init_s: Option<Tensor>, init_m: Option<Tensor>, shift_key: bool, return_r_norm: bool) -> (Tensor, Tensor, Tensor, Tensor) needs { Backend } fails { MarrowError }
fn ag_sparse_bank_gdn(mut ctx, mut tape, q: Tensor, k: Tensor, v: Tensor, log_g: Tensor, beta: Tensor, r_weights: Tensor, init_state: Option<Tensor>, shift_key: bool) -> (Tensor, Tensor) needs { Backend } fails { MarrowError }
fn ag_linear_cross_entropy_fwd_bwd(mut ctx, hidden: Tensor, weight: Tensor, bias_opt: Option<Tensor>, targets: Tensor, ignore_index: i64, label_smoothing: f32, softcap: f32, chunk_size: u64, filter_eps: f32, reduction: u8, compute_grads: bool) -> (Tensor, Option<Tensor>, Option<Tensor>, Option<Tensor>) needs { Backend } fails { MarrowError }
fn ag_tiled_mlp(mut ctx, mut tape, x: Tensor, w_gate: Tensor, w_up: Tensor, w_down: Tensor, chunk_rows: u64) -> Tensor needs { Backend } fails { MarrowError }

// marrow_nn Authoring DSL & Flexible Blocks (caps: [], 0 unsafe)
struct ModelCtx { pub ctx: Context, pub tape: Tape, pub reg: ModuleRegistry, pub root_id: u32, pub device: Device }
fn ModelCtx.new(seed: u64, move name: str) -> ModelCtx
fn ModelCtx.to_device(mut m, dev: Device) needs { Backend } fails { MarrowError }
fn ModelCtx.train(mut m) / ModelCtx.eval(mut m)
fn ModelCtx.params(m) -> Vec<Tensor>
fn ModelCtx.trainable_params(m) -> Vec<Tensor> fails { MarrowError }
fn ModelCtx.begin_step(mut m) -> ScopeMark / ModelCtx.end_step(mut m, mark: ScopeMark) needs { Backend }
fn ModelCtx.{linear, conv2d, conv2d_ex, conv_transpose2d, bn2d, group_norm, layer_norm, rms_norm, embedding, dropout, causal_block, sub_module}

struct GraphBuilder { pub ops: Vec<GraphOp> }
fn GraphBuilder.new() -> GraphBuilder
fn GraphBuilder.input(g) -> NodeId
fn GraphBuilder.{linear, conv2d, conv_transpose2d, bn2d, group_norm, layer_norm, rms_norm, embedding, causal_block, dropout}(mut g, mut m, move name: str, src: NodeId, ...) -> NodeId
fn GraphBuilder.{relu, gelu, silu, sigmoid, tanh, max_pool2d, avg_pool2d, adaptive_avg_pool2d, upsample_nearest2d, flatten, reshape, mean_dim}(mut g, src: NodeId, ...) -> NodeId
fn GraphBuilder.{add, mul, cat}(mut g, lhs: NodeId, rhs: NodeId, ...) -> NodeId
fn GraphBuilder.forward(g, mut m, x: Tensor) -> Tensor needs { Backend } fails { MarrowError }
fn GraphBuilder.forward_node(g, mut m, x: Tensor, out: NodeId) -> Tensor needs { Backend } fails { MarrowError }

struct TransformerBlockConfig { dim, hidden, heads, kv_heads, head_dim, eps, theta, qkv_bias, qk_norm, use_gelu }
fn TransformerBlockConfig.{llama, qwen3, gemma}(...) -> TransformerBlockConfig
fn TransformerBlock.from_config(mut ctx, mut reg, move name: str, cfg: TransformerBlockConfig) -> TransformerBlock needs { Backend } fails { MarrowError }
enum LayerSpec { Linear, Projection, Conv2d, BatchNorm2d, GroupNorm, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, Flatten, Relu, Gelu, Silu, Tanh, Sigmoid, LayerNorm, RMSNorm, Dropout, Embedding, CausalBlock, CausalStack, CausalBlockCfg, CausalStackCfg }
fn Sequential.build(mut ctx, mut reg, move name: str, input_width: u64, specs: [LayerSpec]) -> Sequential needs { Backend } fails { MarrowError }

// marrow_nn Model Zoo (caps: [], 0 unsafe)
struct ResNetConfig { in_channels, base_channels, num_classes }
fn ResNet.new(mut ctx, mut reg, move name: str, cfg: ResNetConfig) -> ResNet needs { Backend } fails { MarrowError }
fn ResNet.resnet18_small(mut m, move name: str, in_channels: u64, base_channels: u64, num_classes: u64) -> ResNet needs { Backend } fails { MarrowError }
fn ResNet.forward(net, mut ctx, mut tape, reg, x: Tensor) -> Tensor needs { Backend } fails { MarrowError }
struct ConvNeXtConfig { in_channels, dim, depth, patch_size, num_classes }
fn ConvNeXt.new(mut ctx, mut reg, move name: str, cfg: ConvNeXtConfig) -> ConvNeXt needs { Backend } fails { MarrowError }
fn ConvNeXt.forward(net, mut ctx, mut tape, x: Tensor) -> Tensor needs { Backend } fails { MarrowError }
struct ViTConfig { in_channels, image_size, patch_size, dim, depth, heads, mlp_dim, num_classes }
fn ViT.new(mut ctx, mut reg, move name: str, cfg: ViTConfig) -> ViT needs { Backend } fails { MarrowError }
fn ViT.forward(net, mut ctx, mut tape, x: Tensor) -> Tensor needs { Backend } fails { MarrowError }
struct UNetConfig { in_channels, base_channels, out_channels }
fn UNet.new(mut ctx, mut reg, move name: str, cfg: UNetConfig) -> UNet needs { Backend } fails { MarrowError }
fn UNet.forward(net, mut ctx, mut tape, x: Tensor) -> Tensor needs { Backend } fails { MarrowError }
struct CausalLMConfig { vocab, dim, hidden, depth, heads, kv_heads, head_dim, eps, theta, qkv_bias, qk_norm, use_gelu, tied_lm_head, unit_offset_norm, scale_embeddings, attn_logit_softcap, final_logit_softcap }
fn CausalLMConfig.{llama, qwen3, gemma}(...) -> CausalLMConfig
fn CausalLM.new(mut ctx, mut reg, move name: str, cfg: CausalLMConfig) -> CausalLM needs { Backend } fails { MarrowError }
fn CausalLM.forward(lm, mut ctx, mut tape, input_ids: Tensor) -> Tensor needs { Backend } fails { MarrowError }
struct MoELMConfig { vocab, dim, hidden, depth, heads, kv_heads, num_experts, top_k, eps, theta }
fn MoELM.new(mut ctx, mut reg, move name: str, cfg: MoELMConfig) -> MoELM needs { Backend } fails { MarrowError }
fn MoELM.forward(lm, mut ctx, mut tape, input_ids: Tensor) -> (Tensor, Tensor) needs { Backend } fails { MarrowError }

// marrow_nn Init, Clip, EMA, Losses & Fusion (all needs { Backend })
//   Init (15 fns, GPU-safe): constant_, zeros_, ones_, uniform_, normal_, trunc_normal_, eye_, dirac_, xavier_uniform_, xavier_normal_, kaiming_uniform_, kaiming_normal_, orthogonal_, sparse_
//   Clip: clip_grad_norm_(mut ctx, params, max_norm) -> f32, clip_grad_norm_p_(mut ctx, params, max_norm, norm_type) -> f32, clip_grad_value_(mut ctx, params, clip_value)
//   EMA (device-native): EMA.new(mut ctx, params, decay), EMA.update(mut ema, mut ctx, params), EMA.apply_shadow, EMA.restore, EMA.release
//   Losses: cross_entropy_loss, token_cross_entropy, mse_loss, l1_loss, bce_with_logits_loss, nll_loss, smooth_l1_loss, huber_loss, bce_loss, kl_div_loss, cosine_embedding_loss
//   Fusion: fuse_conv_bn_eval(mut ctx, mut reg, move name, conv, bn) -> Conv2d

// marrow_optim (caps: [], 0 unsafe, all GPU-native)
//   Optimizers: SGD, AdamW, Adam, AdamW8bit, Muon, RMSprop, Adagrad, Adafactor
//   Each supports: .new, .from_param_groups, .set_lr (preserves per-group ratios at 0.0), .set_group_lrs, .step (auto-syncs direct opt.lr edits via synced_lr), .backward_step, .zero_grad_backend, .release_device_state, .export_state_dict_backend, .load_state_dict_backend

// GPU Runtime Pools & Training Graphs (marrow_cuda / marrow_metal, opt-in FFI)
//   CudaTrainSys.{empty_cache, pool_bytes, live_allocs}
//   MetalTrainSys.{empty_cache, pool_bytes, live_allocs}
struct CudaTrainGraph { pub exec: u64, pub capturing: bool }
fn CudaTrainGraph.{new, begin_capture, end_capture, replay, destroy}  // guards alloc/sync with -20/-21 during capture

// marrow_distributions (caps: [], 0 unsafe, GPU-safe)
//   Normal, Uniform, Bernoulli, Categorical, Gumbel: .sample/.rsample, .log_prob_ag(mut ctx, mut tape, value), .entropy_ag(mut ctx, mut tape)
//   Beta, Gamma: .sample, .log_prob, .entropy

// marrow_nn Decoder Inference
enum DecodeMode { F32, Fp16, Int8, Int4 }
enum KvDType { F32, Fp16, Int8, Q4 }
service DecoderInferBackend { device, session_create, session_set_weight_{f32,bf16,i8,i4}, session_set_layer_aux, session_set_rope_scaling, session_set_tied_lm_head, session_set_kv_dtype, session_finalize, session_reset, session_truncate_kv, session_forward_logits, session_forward_greedy, session_verify_greedy, session_decode_greedy_steps, session_pos, session_weight_bytes, session_kv_bytes, session_close }
fn load_hf_generator(model_dir: str, cfg_bytes: [u8], idx_bytes: Option<[u8]>, max_seq: u64, mode: DecodeMode, group_size: u64, kv_dtype: KvDType) -> (DecoderGenerator, LoadedModelMeta)
fn load_gguf_generator_bytes(gguf_bytes: [u8], max_seq: u64, mode: DecodeMode, prefer_bf16: bool, kv_dtype: KvDType) -> (DecoderGenerator, LoadedModelMeta)
fn DecoderGenerator.generate_speculative_ngram(mut g, prompt: [i64], max_new_tokens: u64, eos_ids: [i64], spec: SpeculativeConfig) -> (Vec<i64>, SpeculativeStats)

// marrow_io (caps: [], 0 unsafe)
fn parse_hf_config_json(json_bytes: [u8]) -> HfConfig fails { MarrowError }
fn recommend_fit_plan(shape: FitShape, free_vram_bytes: u64, target_seq: u64) -> FitRecommendation
fn load_onnx_bytes(bytes: [u8]) -> OnnxProgram fails { MarrowError }
fn run_onnx_f32(prog: view OnnxProgram, inputs: [OnnxTensor]) -> Vec<OnnxTensor> needs { Backend } fails { MarrowError }
fn read_gguf_all_tensors_f32(mut ctx, bytes: [u8], pinned: bool) -> Map<str, Tensor> fails { MarrowError }
struct NpyArrayF32 { data: Vec<f32>, shape: Vec<u64> }
fn read_npy_f32(bytes: [u8]) -> NpyArrayF32 fails { MarrowError }
fn write_npy_f32(data: [f32], shape: [u64]) -> Vec<u8> fails { MarrowError }
fn read_npy_tensor(mut ctx, bytes: [u8], pinned: bool) -> Tensor fails { MarrowError }
fn write_npy_tensor(ctx, t: Tensor) -> Vec<u8> fails { MarrowError }
fn write_safetensors(ctx, tensors: Map<str, Tensor>) -> Vec<u8> fails { MarrowError }

// marrow_grammar (caps: [], 0 unsafe)
fn compile_json_schema_str(schema_json: str) -> GrammarSchema fails { MarrowError }
fn compile_openai_tools_json(tools_json: [u8]) -> GrammarSchema fails { MarrowError }
fn GrammarState.new(schema: view GrammarSchema) -> GrammarState
fn GrammarState.accept_bytes(mut st, schema: view GrammarSchema, bs: [u8]) -> bool
fn GrammarState.is_complete(st: view GrammarState, schema: view GrammarSchema) -> bool
fn mask_logits(schema: view GrammarSchema, st: view GrammarState, pieces: [str], mut logits: [f32]) -> u64

// marrow_hub (caps: [.Fs, .Env, .Process], 0 unsafe)
fn parse_hf_uri(uri: str) -> HfRef fails { MarrowError }
fn resolve_cache_path(h: view HfRef) -> str needs { std.sys.Env }
fn pull_hf_file(uri: str) -> (str, bool) needs { std.sys.Fs, std.sys.Env, std.sys.Process } fails { MarrowError }

// tools/marrow_mcp (caps: [.Stdio, .Fs, .Env, .Scheduler], 0 unsafe, streaming JSON-RPC 2.0)
// Tools: marrow_info, marrow_doctor, marrow_models, marrow_fit, marrow_inspect, marrow_generate, marrow_quantize

// Wave E2: GPU QLoRA, Chunked CE, AMP, WSD, Packed SFT, .mckpt v2
struct QuantNf4Weight { rows: u64, cols: u64, group_size: u64, packed: Vec<u8>, scales: Vec<f32> }
fn quantize_nf4_groupwise(w: [f32], rows: u64, cols: u64, group_size: u64) -> QuantNf4Weight fails { MarrowError }
fn Context.dev_dequant_4bit(mut ctx: Context, packed: Tensor, scales: Tensor, zeros: Option<Tensor>, rows: u64, cols: u64, group_size: u64, is_nf4: bool, out_dtype: DType) -> Tensor needs { Backend } fails { MarrowError }
fn ag_frozen_quant_linear(mut ctx: Context, mut tape: Tape, input: Tensor, packed: Tensor, scales: Tensor, zeros: Option<Tensor>, bias: Option<Tensor>, rows: u64, cols: u64, group_size: u64, is_nf4: bool, compute_dtype: DType) -> Tensor needs { Backend } fails { MarrowError }
fn ag_chunked_cross_entropy(mut ctx: Context, mut tape: Tape, hidden: Tensor, lm_head: Tensor, targets: Tensor, ignore_index: i64, label_smoothing: f32, chunk_size: u64) -> Tensor needs { Backend } fails { MarrowError }
fn warmup_cosine_lr(max_lr: f32, min_lr: f32, step: u64, warmup_steps: u64, total_steps: u64) -> f32
fn wsd_lr(max_lr: f32, min_lr: f32, step: u64, warmup_steps: u64, stable_steps: u64, decay_steps: u64) -> f32
fn GradScaler.unscale_and_check_backend(mut scaler: GradScaler, mut ctx: Context, params: [Tensor]) -> bool needs { Backend } fails { MarrowError }
struct AmpContext { enabled: bool, dtype: DType, scaler: GradScaler }
struct LoraConfig { rank: u64, alpha: f32, dropout: f32, target_qkv: bool, target_o: bool, target_ffn: bool, use_qlora: bool, qlora_nf4: bool, qlora_group_size: u64, use_rslora: bool, compute_dtype: DType }
struct LoraLinear
struct LoraCausalLM
fn LoraCausalLM.forward_backward_step(lm: LoraCausalLM, mut ctx: Context, mut tape: Tape, input_ids: Tensor, targets: Tensor, ignore_index: i64, label_smoothing: f32, chunk_ce_size: u64, grad_checkpoint: bool, loss_scale: f32) -> f32 needs { Backend } fails { MarrowError }
struct TrainConfig
struct UnifiedTrainer
fn parse_sft_jsonl_samples(data: [u8], tok: Tokenizer, max_seq_len: u64, add_eos: bool, eos_id: i64) -> Vec<ChatSftSample> fails { MarrowError }
fn pack_sft_samples(samples: [ChatSftSample], seq_len: u64, pad_id: i64, sep_eos_id: i64) -> PackedTokenDataset
fn write_safetensors_backend(mut ctx: Context, tensors: Map<str, Tensor>) -> Vec<u8> needs { Backend } fails { MarrowError }
fn encode_mckpt_v2_backend(mut ctx: Context, weights: Map<str, Tensor>, optim_state: Map<str, Tensor>, meta: CheckpointMeta, max_shard_bytes: u64) -> MckptV2Bundle needs { Backend } fails { MarrowError }

// --- Wave E3: CPU multithreaded quantized GEMM & GPU/VRAM profiler tracks ---
package marrow_cpu_mt
fn gemm_bf16_weights_mt(raw: [u8], x: [f32], m: u64, n: u64, k: u64, mut out: [f32]) needs { std.tasks.Tasks }
// Opt-in GGML Q4_0 with Q8 activation rounding per 32 values. k must be a multiple of 32.
fn quant_gemm_q4_q8_mt(w_bytes: [u8], x: [f32], m: u64, n: u64, k: u64, mut out: [f32]) needs { std.tasks.Tasks }
fn quant_gemm_i8_per_channel_f32_mt(w_q: [u8], scales: [f32], x: [f32], m: u64, n: u64, k: u64, mut out: [f32]) needs { std.tasks.Tasks }
fn quant_gemm_q4_groupwise_f32_mt(packed: [u8], scales: [f32], zeros: [f32], x: [f32], m: u64, n: u64, k: u64, group_size: u64, mut out: [f32]) needs { std.tasks.Tasks }

package marrow_prof
fn TraceRecorder.record_gpu_kernel(mut recorder: TraceRecorder, move name: str, stream_id: u32, ts_us: u64, dur_us: u64, move grid: str, move block: str, move detail: str)
fn TraceRecorder.record_vram_counter(mut recorder: TraceRecorder, ts_us: u64, allocated_bytes: u64, reserved_bytes: u64, peak_bytes: u64)
fn TraceRecorder.peak_vram_bytes(recorder: TraceRecorder) -> u64
fn TraceRecorder.summary_json(recorder: TraceRecorder) -> str

// --- Wave E4: Modern archs, trie grammar, upgraded tokenizer, continuous-batching serve ---
// Device ops (CUDA e4_ops.cu & Metal metal_device_ops.h):
//   DEV_OP_MOE_TOPK_ROUTER = 53u16
//   DEV_OP_FP8_GEMV = 54u16
//   DEV_OP_SSM_STEP = 55u16
// Decoder inference arch flags & embeddings:
//   kv_set_arch_flags(handle, ffn_act, rmsnorm_unit_offset, attn_logit_softcap, final_logit_softcap, sliding_window, swa_pattern) -> i32
//   kv_forward_hidden(handle, tokens, seq_q, mut hidden_out) -> i32  // L2-normalized [dim], does not mutate KV/pos

package marrow_grammar // (caps: [], 0 unsafe)
struct CompiledVocabMask
fn CompiledVocabMask.build(pieces: [str]) -> CompiledVocabMask
fn mask_logits_fast(mut vm: CompiledVocabMask, schema: view GrammarSchema, st: view GrammarState, pieces: [str], mut logits: [f32]) -> u64

package marrow_tokenizer // (caps: [], 0 unsafe)
struct ChatMessageExt { role: str, content: str, tool_call_id: str, tool_calls_json: str }
fn parse_tokenizer_config_json(data: [u8]) -> TokenizerConfig
fn render_chat_template(cfg: view TokenizerConfig, model_type: str, messages: [ChatMessageExt], add_generation_prompt: bool) -> str
fn Tokenizer.encode_batch(tok: view Tokenizer, texts: [str], add_special: bool) -> Vec<Vec<u32>>
fn Tokenizer.encode_pair(tok: view Tokenizer, a: str, b: str, add_special: bool) -> Vec<u32>
fn Tokenizer.from_gguf_vocab(tokens: [str], merges: [str], scores: [f32], bos_id: i64, eos_id: i64) -> Tokenizer
fn Tokenizer.from_tiktoken_bytes(data: [u8]) -> Tokenizer fails { MarrowError }
fn Tokenizer.from_sentencepiece_bytes(data: [u8]) -> Tokenizer fails { MarrowError }

package marrow_serve // (caps: [.Net, .Fs, .Stdio, .Env, .Scheduler], 0 unsafe)
struct RadixPrefixCache
fn generation_error(stream: bool, metal: bool, phase: str, code: i32) -> str
fn declared_tool_call(text: str, call_id: str, tools: str) -> Option<str>
// Continuous-batching HTTP/1.1 keep-alive server routes (CUDA & Metal paged KV, max_batch=32):
//   OPTIONS *, GET /health, GET /metrics, GET /v1/models
//   POST /v1/chat/completions (SSE, seed, logprobs, penalties, stop, tools, structured grammar, bearer auth)
//   POST /v1/completions, /v1/messages, /v1/responses
//   POST /v1/tokenize, /v1/detokenize
//   POST /v1/embeddings (L2-normalized [dim], preserves prefix cache)
//   POST /v1/batch_decode, POST /v1/batch_fork, POST /v1/batch_reset

// --- Wave E5: Offload, Multi-GPU/DDP/TP, VLM, ONNX/DLPack/AOT v3 ---
package marrow_core // (caps: [], 0 unsafe)
enum ReduceOp { Sum, Mean, Max }
struct ProcessGroupConfig { world_size: u32, rank: u32, local_rank: u32 }
service Collective { world_size, rank, all_reduce_f32, all_gather_f32, barrier }
fn simulate_ring_all_reduce_f32(ranks_data: [Vec<f32>], op: ReduceOp) -> Vec<Vec<f32>>
fn simulate_all_gather_f32(ranks_data: [Vec<f32>]) -> Vec<f32>

package marrow_nn // (caps: [], 0 unsafe)
struct OffloadPlan { depth: u64, gpu_layers: u64, cpu_layers: u64, est_gpu_bytes: u64, est_cpu_bytes: u64, kv_on_gpu: bool }
fn plan_layer_offload(depth: u64, dim: u64, hidden: u64, heads: u64, kv_heads: u64, head_dim: u64, vocab: u64, max_seq: u64, mode: DecodeMode, kv_dtype: KvDType, vram_budget_bytes: u64, requested_gpu_layers: i64) -> OffloadPlan
struct ColumnParallelLinear
struct RowParallelLinear
fn ddp_sync_grads(mut ctx: Context, params: [Tensor], world_size: u32) fails { MarrowError }
struct VisionEncoderConfig
struct VlmConfig
struct MultimodalProjector
struct VisionLanguageModel

package marrow_io // (caps: [], 0 unsafe)
// Extended ONNX ops: Conv, BatchNormalization, MaxPool, AveragePool, GlobalAveragePool, Concat, Slice, Gather, Div, Sqrt, Pow, Tanh, Erf, ReduceMean, Squeeze, Unsqueeze
fn run_onnx_device(prog: view OnnxProgram, inputs: [OnnxTensor], target: marrow_core.Device) -> Vec<OnnxTensor> needs { marrow_core.Backend } fails { marrow_core.MarrowError }
struct OnnxDeviceSession
fn OnnxDeviceSession.prepare(prog: view OnnxProgram, sample_inputs: [OnnxTensor], target: marrow_core.Device) -> OnnxDeviceSession needs { marrow_core.Backend } fails { marrow_core.MarrowError }
fn OnnxDeviceSession.update_inputs(mut sess: OnnxDeviceSession, inputs: [OnnxTensor]) -> bool needs { marrow_core.Backend } fails { marrow_core.MarrowError }
fn OnnxDeviceSession.run_dev_only(mut sess: OnnxDeviceSession, prog: view OnnxProgram, inputs: [OnnxTensor]) -> (Vec<marrow_core.Tensor>, bool) needs { marrow_core.Backend } fails { marrow_core.MarrowError }
fn OnnxDeviceSession.read_outputs(mut sess: OnnxDeviceSession, prog: view OnnxProgram, dev_outs: [marrow_core.Tensor]) -> Vec<OnnxTensor> needs { marrow_core.Backend } fails { marrow_core.MarrowError }
fn OnnxDeviceSession.close(mut sess: OnnxDeviceSession) needs { marrow_core.Backend }

package marrow_py // (caps: [] FFI, 0 unsafe, dlpack_bridge.c)
service DlpackSys { live_handles, create_f32, free_handle, ndim, add, matmul, copy_f32, to_dlpack, from_dlpack }

// CLI & AOT v3:
//   marrow_run generate <dir> --gpu-layers <N|auto>
//   marrow_run finetune <hf_dir> --data <file.jsonl> --out <adapter_dir> --qlora --grad-checkpoint --bf16 --pack --rank 8 --lr 5e-4 --steps 12 --seq-len 64 --format json
//   marrow_run merge-lora <base_hf_dir> --adapter <adapter_dir> --out <merged_dir> --format json
//   tools/marrow_aot.py <model.pt2> <out.blood> --target cpu|cuda|metal  // emits ARENA_PEAK_BYTES, ARENA_NAIVE_BYTES, arena_offsets(), arena_plan_summary(), forward_device()

// --- Native Hybrid Gated DeltaNet & Swage Audit Fixes ---
package marrow_io // (caps: [], 0 unsafe)
struct Qwen35HeadLayout { num_k_heads: u64, num_v_heads: u64, key_head_dim: u64, val_head_dim: u64, conv_kernel: u64 }
fn gguf_to_hf_name_for_arch(arch: str, gguf_name: str) -> str
fn transform_qwen35_gguf_f32(arch: str, hf_name: str, mut values: [f32]) fails { MarrowError }
fn unpermute_qwen35_v_heads_ggml(hf_name: str, mut raw_bytes: [u8], rows: u64, row_bytes: u64, layout: Qwen35HeadLayout) -> bool fails { MarrowError }
fn unpermute_qwen35_v_heads_f32(hf_name: str, mut values: [f32], rows: u64, cols: u64, layout: Qwen35HeadLayout) fails { MarrowError }
fn ggml_type_geometry(ggml_type: u32) -> (u64, u64) fails { MarrowError }
fn read_qwen35_head_layout(header_bytes: [u8], arch: str) -> Qwen35HeadLayout fails { MarrowError }

package marrow_nn // (caps: [], 0 unsafe)
struct MtpSpecConfig { enabled: bool, draft_k: u64, window_steps: u64, min_accept_rate: f64 }
struct MtpSpecStats { proposed: u64, accepted: u64, windows_checked: u64, auto_disabled: bool }
struct MtpAdaptiveGate
fn MtpAdaptiveGate.reset(mut g: MtpAdaptiveGate)

package marrow_tokenizer // (caps: [], 0 unsafe)
fn parse_chat_format(name: str) -> Option<ChatFormat>
fn detect_chat_format(model_type: str, template_hint: str) -> ChatFormat

// Daily CLI & native hybrid engine (CUDA Qwen3.5 / Qwen3.5-MoE Gated DeltaNet + batched m=2..8 dp4a + Q4_K/Q8_0 embed + AVX2 MT CPU+GPU MoE + MTP draft/rollback):
//   marrow_run --info
//   marrow_run doctor [--json]
//   marrow_run generate <model> --prompt TEXT [--kv-dtype f32|fp16|int8|q4_0] [--kv-quant-start N]
//   marrow_run quantize <model> --out <file.gguf> --mode q8_0|q4_0|q4_k|iq4_xs [--imatrix PATH]
//   marrow_run models [--json]                  // alias: ls
//   marrow_run chat <name|path> [--system <text>] [--no-think] [--temp F] [--top-k K] [--top-p P] [--seed N]
//   marrow_run generate <name|path> [--prompt <text>] [--no-think] [--max-tokens N] [--temp F] [--json]
//   marrow_run pack <name|model.gguf> -o model.marrow [--planar] [--json]
//   marrow_run inspect model.marrow [--json]
//   marrow_run hybrid <name|model.gguf|model.marrow> [--chat] [--prompt <text> | --tokens 760,6511,...] [--tokenizer <tokenizer.json>] [--max-tokens N] [--max-seq T] [--ignore-eos] [--mtp-draft-k K] [--bench] [--json] [--format text|json]
