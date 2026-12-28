# Custom training and graph execution

Use a tape when the model's forward pass depends on regular Blood control flow. Use a compiled GraphBuilder plan when the same graph runs repeatedly.

## Train a custom model

Register the parameters and any shared weights in a `ModuleRegistry`. Create the trainer once, then put inputs and batch temporaries inside each step.

```blood
let trainer = marrow_nn.AdamWTrainer.new(mut ctx, mut reg, root, device, 0.0001f32)?
for i in 0u64..steps {
    trainer.begin(ctx)?
    let (x, y) = batch(mut ctx, i, device)?
    let logits = forward(model, mut ctx, mut trainer.tape, x)?
    let loss = marrow_nn.token_cross_entropy(mut ctx, mut trainer.tape, logits, y)?
    let value = trainer.step(mut ctx, loss)?
}
trainer.close(mut ctx)?
```

Here `batch` and `forward` belong to the app. See the [runnable hybrid model](../examples/hybrid25/README.md). The trainer moves registered parameters to the target backend, owns AdamW state and frees batch temporaries. It checks the scalar loss and gradients before updating weights. Call `trainer.abort(mut ctx)` to discard a batch if you catch a forward error and plan to continue.

For lower-level training, keep gradients until the end of an accumulation window. Clear the tape between batches to reclaim recorded nodes and reset tensor hooks. For two losses that share an intermediate, use `retain_graph=true` for the first backward pass. A loss belongs to the tape that recorded it.

`ag_affine_scan` accepts a drive of shape `[N,T,D]` and decay of shape `[N,T,1]` or `[N,T,D]`. Both inputs use the same dtype. CPU and CUDA accumulate in F32 and return the input dtype. The scan starts at zero. It has no Metal kernel.

## Reuse a compiled graph

```blood
let g = marrow_nn.GraphBuilder.new()
let input = g.input()
let s = g.sigmoid(input)
let out = g.mul(input, s)
let plan = marrow_nn.CompiledGraph.new(move g, out)?
m.eval()
m.tape.set_grad_enabled(false)
let mark = m.begin_step()
let y = plan.forward(mut m, x)?
// Consume y before releasing the scope.
m.end_step(mark)
```

Compilation removes unused pure branches and combines `x * sigmoid(x)` into SiLU when the sigmoid has only one consumer. It preserves updates to batch statistics and dropout randomness. Use `op_count()`, `fusion_count()`, `pruned_count()` and `slot_count()` on the plan to see the result.

With gradients off, the executor can free intermediate tensors after their final use. With gradients on, it keeps saved values for backward. This optimizer works on the GraphBuilder operations. Arbitrary Blood control flow still uses the eager tape.

If a forward pass fails, both graph executors release its temporary tensors and discard only the tape entries added by that call. Earlier branches remain available for backward. Random numbers already drawn and BatchNorm statistics already updated stay changed.

See [gradient diagnostics](debug-training.md) for named parameters, missing gradients and non-finite values.
