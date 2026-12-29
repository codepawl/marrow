# Fit a model in Blood

`marrow_nn.Model` trains CPU networks on arrays of features, class labels or token IDs. It owns the parameters and releases temporary tensors after each batch. Use [the quickstart](../examples/quickstart/main.blood) for a complete program with the CPU backend and error handling.

## Predict two values per row

The seed controls initialization. The next argument sets the input width. Each linear layer takes its input width from the previous layer.

```blood
let model = marrow_nn.Model.sequential(42u64, 4u64, [
    .Linear { width: 8u64 },
    .Relu,
    .Linear { width: 2u64 },
])?
let x = [
    1.0f32, 0.5f32, -0.5f32, 0.25f32,
    -0.5f32, 1.0f32, 0.25f32, -1.0f32,
]
let y = [0.5f32, -0.5f32, -0.25f32, 0.75f32]
let run = model.fit(x, y, marrow_nn.FitOptions.adamw(20u64, 2u64, 0.05f32))?
let pred = model.predict(x[0u64..4u64])?
```

Each of the two rows in `x` has four features. The corresponding row in `y` has two values. The prediction for the first row contains two floats.

| Method | Input | Result |
| --- | --- | --- |
| `fit(x, y, options)` | Row-major F32 features and targets | Mean squared error |
| `fit_classes(x, classes, options)` | F32 features and one zero-based I64 label per row | Cross entropy on logits |
| `fit_tokens(ids, seq_len, options)` | One continuous I64 stream | Next-token cross entropy |
| `num_parameters()` | None | Trainable scalar count |
| `predict(x)` | One or more complete rows | Row-major F32 outputs with dropout disabled |
| `generate(prompt, max_new_tokens)` | Token IDs and a generation limit | Prompt IDs followed by greedy predictions |

The three fit methods return `FitReport`. The `first_loss` and `last_loss` fields measure loss before the first and last updates. The `updates` field counts completed optimizer steps.

## Choose the optimizer settings

`FitOptions.adamw(epochs, batch, lr)` takes a positive epoch count, rows per batch and a finite positive learning rate. Each pass reads rows in order and includes the final short batch. Three rows with a batch size of two yield two updates per epoch.

Each fit call starts fresh AdamW moments and retains the current weights. A failed batch releases its tensors and gradients. Earlier successful updates remain in the model. Use [AdamWTrainer](../pkg/marrow_nn/train_session.blood) to retain moments across calls or supply a custom loss.

## Train a classifier

The final layer produces one logit per class. Each label must be smaller than the output width.

```blood
let classifier = marrow_nn.Model.sequential(71u64, 2u64, [.Linear { width: 2u64 }])?
let rows = [-1.0f32, 1.0, 1.0, -1.0]
let options = marrow_nn.FitOptions.adamw(10u64, 1u64, 0.05f32)
let report = classifier.fit_classes(rows, [0i64, 1i64], options)?
let logits = classifier.predict(rows)?
```

## Train a causal decoder

The input width is the embedding dimension. The projection width must equal the vocabulary size. The [decoder example](../examples/transformer_lm/main.blood) trains on six adjacent token pairs.

```blood
let lm = marrow_nn.Model.sequential(17u64, 16u64, [
    .Embedding { vocab: 16u64 },
    .CausalBlock { hidden: 32u64, heads: 4u64, kv_heads: 2u64 },
    .RMSNorm,
    .Projection { width: 16u64 },
])?
let ids = [1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64]
let opts = marrow_nn.FitOptions.adamw(15u64, 1u64, 0.05f32)
let history = lm.fit_tokens(ids, 6u64, opts)?
let generated = lm.generate([1i64, 2i64], 4u64)?
```

The model uses IDs 1 through 6 as inputs and IDs 2 through 7 as targets. Each row holds a full window. The `unused_pairs` field counts pairs left over per epoch when the final window is incomplete. Use [the resident decoder trainer](../examples/decoder_gpu/README.md) for CUDA or Metal training.

## Save and restore weights

These methods use in-memory safetensors. The caller owns file access. A weights file contains neither the model definition nor the optimizer state.

```blood
let bytes = model.save_weights()?
let restored = marrow_nn.Model.sequential(5u64, 4u64, [
    .Linear { width: 8u64 },
    .Relu,
    .Linear { width: 2u64 },
])?
restored.load_weights(bytes.view_of())?
let values = restored.predict(x)?
```

Use the same layer list when restoring a model. Strict loading checks tensor names, dtypes and shapes. Layers without weights can change the computation even if those checks pass.

## Diagnose a shape error

For two target rows, ten input floats imply five features per row. A network configured for four reports `expected input [2, 4], got [2, 5] for 2 target rows`. Check the row layout before changing the model.

For spatial inputs and custom graphs, use [Sequential.build](../pkg/marrow_nn/sequential.blood) with an explicit context and registry.
