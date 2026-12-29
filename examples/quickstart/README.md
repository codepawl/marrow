# Quickstart Example

This example fits a two-layer MLP, saves and reloads its weights in memory, then predicts two values for one row.

## Run from the repository root

```bash
blood run --release marrow_quickstart.main
```

The binary prints the initial loss, final loss, and exported byte size.

```text
marrow quickstart ok | loss 0.33192 -> 0.00223 | safetensors=495 bytes
```

## Change the network

Each row has four features. The first argument seeds initialization. Change `8u64` to widen the hidden layer.

```blood
let model = marrow_nn.Model.sequential(42u64, 4u64, [
    .Linear { width: 8u64 },
    .Relu,
    .Linear { width: 2u64 },
])?
let run = model.fit(x, y, marrow_nn.FitOptions.adamw(20u64, 2u64, 0.05f32))?
let pred = model.predict(x[0u64..4u64])?
```

The [example](main.blood) supplies two rows in flat arrays. Each epoch makes one AdamW update using both rows and a learning rate of 0.05.
The [model API](../../docs/model-api.md) also covers class labels, next-token training and loading weights into a fresh network.

The checkpoint stores `0.weight`, `0.bias`, `2.weight` and `2.bias`. ReLU occupies position 1 and owns no parameters.
