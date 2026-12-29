# Causal Transformer LM Example

This example trains a small causal Transformer with RoPE and GQA attention, then runs greedy decoding with `KVCache`.

## Run from the repository root

```bash
blood run --release marrow_transformer_lm.main
```

The binary prints decreasing cross-entropy loss and the generated token count.

```text
marrow transformer_lm ok | loss 3.16108 -> 0.00073 | generated=6 toks
```

## Change the decoder

The [example](main.blood) sets the embedding width to 16. The vocabulary also has 16 entries. To change the vocabulary, edit `Embedding.vocab` and `Projection.width` together.

```blood
let model = marrow_nn.Model.sequential(17u64, 16u64, [
    .Embedding { vocab: 16u64 },
    .CausalBlock { hidden: 32u64, heads: 4u64, kv_heads: 2u64 },
    .RMSNorm,
    .Projection { width: 16u64 },
])?
```

Use `.CausalStack { depth: 4u64, hidden: 32u64, heads: 4u64, kv_heads: 2u64 }` for four independently initialized blocks. Choose an even width per head for rotary embeddings. Set `kv_heads` equal to `heads` for standard multi-head attention or use a smaller divisor for grouped attention. The final projection has no bias.

The [model API](../../docs/model-api.md) shifts the labels internally. Seven IDs supply six next-token targets per epoch.

```blood
let ids = [1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64]
let run = model.fit_tokens(ids, 6u64, marrow_nn.FitOptions.adamw(15u64, 1u64, 0.05f32))?
let generated = model.generate([1i64, 2i64], 4u64)?
```

The result contains the two prompt tokens and four new tokens. Each call handles one prompt and releases its cache. For manual decoding, call `cache.reset_with(mut ctx)?` when you finish a sequence. The CPU F32 cache grows each head's buffer by doubling capacity. Read each returned prefix before the next update to that layer.

## Compare CPU decode builds

Build the [same workload](decode.blood) on each revision with the same compiler and release flags. Give each binary a distinct name. The commands below use `decode-before` and `decode-after`.

```bash
blood build --release marrow_transformer_lm.decode.main -o decode-before
# Rebuild after the change.
blood build --release marrow_transformer_lm.decode.main -o decode-after
uv run --no-project python examples/transformer_lm/bench_decode.py ./decode-before ./decode-after
```

On Windows, append `.exe` to the binary names. To check timing noise, pass the same binary twice. The driver runs the builds in order `ABBA BAAB` and skips one warmup per process. It compares every generated token before reporting the median of 28 samples per build. Each sample includes a 64-token prompt, 128 greedy tokens and the time to print them. This workload uses random weights and measures CPU latency only.
