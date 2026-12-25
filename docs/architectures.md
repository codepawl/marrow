# Supported Architectures

`marrow` supports classical and modern neural architectures for both native Blood training and zero-CPython `.pt2` inference.

## Training in Blood

| Architecture | Building blocks | Example |
| --- | --- | --- |
| MLP | `Linear`, `Sequential`, `LayerNorm`, `ReLU`/`GELU`/`SiLU` | `examples/quickstart` |
| CNN / ResNet | `Conv2d`, `BatchNorm2d`, residual `ag_add`, `fuse_conv_bn_eval` | `examples/cnn_resnet` |
| RNN / LSTM / GRU | `RNN`, `LSTM`, `GRU` (multi-layer, bidirectional), `clip_grad_norm_` | `examples/rnn_sequence` |
| Transformer / Llama | `Embedding`, `TransformerBlock` (RoPE + GQA + SwiGLU), `RMSNorm`, `KVCache`, `generate()` | `examples/transformer_lm` |
| Mixture of Experts | `MoELayer` with top-k routing and auxiliary load-balancing loss | `pkg/marrow_nn/nn_transformer.blood` |
| LoRA fine-tuning | `LoRALinear` with `merge_weights` and `unmerge_weights` | `pkg/marrow_nn/layers.blood` |

## Built-in `.pt2` export architectures

Use `tools/marrow_export.py --builtin <name>` to test and export these reference models:

- `resnet18`: residual CNN with `BatchNorm2d` folding support in `marrow-aot`.
- `convnext`: depthwise separable convolutions with `LayerNorm` and `GELU`.
- `unet`: encoder-decoder network with bilinear upsampling and skip concatenations.
- `vit`: Vision Transformer with patch embeddings and multi-head attention.
- `transformer`: encoder-style Transformer block stack.
- `audio_conv1d`: 1D convolutional audio network.
- `moe_topk`: sparse top-k Mixture-of-Experts routing graph.
- `padded_bert`: masked self-attention with boolean/float attention masks.
- `bf16_mlp`: mixed-precision `BF16` MLP graph.

## Evaluation and inference tips

Call `reg.eval(root)` before running evaluation or exporting `BatchNorm2d` models.

Call `marrow_nn.fuse_conv_bn_eval` to fold `BatchNorm2d` into `Conv2d` weights in native Blood models.

Use `KVCache` with `TransformerBlock.forward_cached` during autoregressive decoding to avoid recomputing past keys and values.
