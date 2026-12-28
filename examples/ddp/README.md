# Train with two Marrow processes

This example splits four samples between two workers. The replicated model averages gradients before each SGD update. The sharded model uses a local AdamW optimizer on each rank.

## Try it

1. Run `uv run --no-project python tests/ddp_processes.py` from the repository root with Blood on your path.
2. Check both ranks for `steps=8` and `max_abs_diff` at or below `1e-6`.

The launcher compares each weight and bias against a single process that trains on the full batch.
It also checks rank failures and runs a separate three-process reduction.

## Try CUDA

Build the CUDA kernels and run the check from the repository root on a host with two compatible GPUs.

```bash
uv run --no-project python tools/build_cuda_train.py
uv run --no-project python tests/gpu_ddp.py --devices 0,1
```

The launcher sets `CUDA_VISIBLE_DEVICES` separately for each child. Use `--devices 0,0` to test two processes sharing one card. This exercises synchronization and device transfers on one GPU.

## Compare one GPU with two ranks

1. Build the training kernels with `uv run --no-project python tools/build_cuda_train.py`.
2. Run `uv run --no-project python tests/gpu_ddp.py --scale --devices 0,1`.
3. Read `single_examples_s`, `pair_examples_s` and `throughput_ratio` in the final JSON line.

The first device runs the full batch. The two workers then split the same 256 examples equally.
With `--devices 0,0` both workers share one GPU. Use that setup to check synchronization on a single card.

[The model](scaling.blood) uses 32 F32 weights to predict four differences from eight inputs.
It starts from zero and repeats one synthetic batch with SGD at a learning rate of 0.75.
Validation uses 64 separate examples. [The checker](../../tests/ddp_scaling.py) computes a second solution in double precision.
It checks every synchronized gradient component at step three, every final weight and both validation losses within `1e-6`.
The CPU version runs in `tests/ddp_processes.py`.

Workers drain device work after three warmup updates and coordinate the start with a reduction.
Each timer covers 12 more updates through the final device synchronization. The pair rate divides 3,072 examples by the longer elapsed time.
The `communication_ns` field includes gradient transfer, file exchange, peer waits and the device synchronization after each exchange.
The timer excludes model setup, validation and the final barrier.

For a memory estimate, sample `nvidia-smi --query-gpu=index,memory.used --format=csv -lms 10` in a separate terminal.
Record baseline and highest observed MiB per device during each run. Other processes count toward these readings, and short peaks may fall between samples.
Repeat on idle devices before comparing rates. This small workload primarily measures synchronization costs.

## Shard a parameter

[sharded.blood](sharded.blood) uses a three-element weight split between two workers. Each rank stores a local slice with padding and allocates its AdamW moments on that slice.

1. Call `ShardedParameter.new(mut ctx, source)?` in the same order on every rank, with identical F32 weights.
2. Give the local optimizer `part.local`. You can release the original tensor after the constructor returns.
3. Inside a batch scope, call `part.materialize(mut ctx)?` to gather the full weight.
4. After backward, pass that exact tensor to `part.reduce_grad(mut ctx, weight)?`.
5. End the batch scope to free the gathered tensor.
6. After the last microbatch, call `opt.step(mut ctx)?` and `opt.zero_grad_backend(mut ctx)?`.
7. Release device moments and the local slice after training.

The constructor checks tensor shapes and dtypes across ranks before flattening. It assumes weight values already match.
Each `reduce_grad` adds the current batch's rank average to the local gradient.
A skipped batch leaves accumulated gradients intact. Scale the loss before backward if you need the mean across microbatches.

The file transport reads every peer's packet to reduce the local slice. It saves persistent parameter and optimizer memory but still transfers full packets.

## Use the same layer in your model

1. Add `Dep { name: "marrow_dist", caps: [.Fs, .Clock] }` and grant your package `.Fs` and `.Clock`.
2. Create a private, empty directory that all workers can access.
3. Start one process per rank with identical initial weights and equal batch sizes.
4. Provide `marrow_dist.Collective.Files` inside your backend provider, as in [train.blood](train.blood).

```blood
provide { marrow_dist.Collective.Files(directory, rank, world_size, 30000u32) } {
    train()?
}
```

The last argument sets the wait timeout in milliseconds. Ranks start at zero.
All workers must call collectives in the same order with matching tensor shapes.
After each backward pass, synchronize gradients before the optimizer update.

```blood
tape.backward(mut ctx, loss, .None, false)?
tape.clear()
marrow_nn.ddp_sync_grads(mut ctx, params)?
opt.step(mut ctx)?
opt.zero_grad_backend(mut ctx)?
```

Use the same parameter order across ranks. The gradient average includes zero for every worker that skipped a parameter.
If all workers skipped it, its gradient stays absent.

## Storage and failures

The filesystem must support atomic directory creation and rename with consistent reads.
Each worker writes one packet per round and reads one packet from every rank.
Packets contain unencrypted tensor values. Device tensors pass through host memory.

Use a final barrier to retire the previous round's data.
After every process exits, remove the run directory.
If a rank fails, restart all workers with a fresh directory.
The timeout covers waiting for peers and retries on Windows file locks. It cannot interrupt a blocked filesystem call.
