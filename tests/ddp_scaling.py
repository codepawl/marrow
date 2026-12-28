"""Check Marrow's fixed-batch regression measurement against a double-precision reference."""
import math

GLOBAL_BATCH = 256
WARMUP = 3
STEPS = 12
TOLERANCE = 1e-6


def parse(stdout, rank, world):
    grad_line, weight_line, summary = stdout.splitlines()
    method, who, size, count, warmup, steps, elapsed, sync, initial, final = summary.split()
    if method != "scale" or tuple(map(int, (who, size, count, warmup, steps))) != (
        rank, world, GLOBAL_BATCH // world, WARMUP, STEPS
    ):
        raise ValueError(f"unexpected rank or workload: {summary}")
    elapsed_ns, sync_ns = int(elapsed), int(sync)
    if not 0 <= sync_ns < elapsed_ns or (sync_ns == 0) != (world == 1):
        raise ValueError(f"invalid communication or elapsed time: {summary}")
    start, end = float(initial), float(final)
    if not 0 <= end < start or not math.isfinite(start):
        raise ValueError(f"validation MSE did not decrease: {summary}")
    record = dict(rank=rank, world=world, local_batch=int(count), warmup=WARMUP, steps=STEPS,
                  elapsed_ns=elapsed_ns, communication_ns=sync_ns,
                  initial_loss=start, validation_loss=end)
    for label, line in (("gradient", grad_line), ("weight", weight_line)):
        name, *fields = line.split()
        values = list(map(float, fields))
        if name != label or len(values) != 32 or not all(map(math.isfinite, values)):
            raise ValueError(f"invalid {label} on rank {rank}")
        record[label] = values
    return record


def reference():
    # Solve each output independently. The target is x[j] - x[j + 4].
    rows = []
    for seed in range(1, GLOBAL_BATCH + 65):
        x = []
        state = seed
        for _ in range(8):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            x.append(((state >> 32) & 255) / 128 - 1)
        rows.append(x)
    train, valid = rows[:GLOBAL_BATCH], rows[GLOBAL_BATCH:]
    gram = [[sum(x[i] * x[j] for x in train) / GLOBAL_BATCH for j in range(8)] for i in range(8)]
    gradient, weight = [], []
    initial, final = 0.0, 0.0
    for output in range(4):
        target = [int(i == output) - int(i == output + 4) for i in range(8)]
        w = [0.0] * 8
        for step in range(WARMUP + STEPS):
            # Mean across four outputs contributes 2 / 4 to the MSE derivative.
            g = [sum(row[i] * (w[i] - target[i]) for i in range(8)) / 2 for row in gram]
            if step == WARMUP - 1:
                gradient.extend(g)
            w = [wi - 0.75 * gi for wi, gi in zip(w, g)]
        weight.extend(w)
        for x in valid:
            y = x[output] - x[output + 4]
            initial += y ** 2
            final += (sum(wi * xi for wi, xi in zip(w, x)) - y) ** 2
    return dict(gradient=gradient, weight=weight,
                initial_loss=initial / (4 * len(valid)), validation_loss=final / (4 * len(valid)))


def differences(baseline, runs):
    errors = {}
    for key in ("gradient", "weight"):
        errors["max_abs_" + key] = max(abs(a - b) for run in runs
                                     for a, b in zip(run[key], baseline[key]))
    errors["max_abs_loss"] = max(abs(run[key] - baseline[key]) for run in runs
                                 for key in ("initial_loss", "validation_loss"))
    if max(errors.values()) > TOLERANCE:
        raise ValueError(f"training diverged: {errors}")
    return errors


def compare(single_stdout, rank_outputs):
    """Accept the native stdout from one full-batch run and two distributed workers."""
    if len(rank_outputs) != 2:
        raise ValueError("expected both ranks")
    single = parse(single_stdout, 0, 1)
    pair = [parse(out, rank, 2) for rank, out in enumerate(rank_outputs)]
    reference_errors = differences(reference(), [single, *pair])
    errors = differences(single, pair)
    total = STEPS * GLOBAL_BATCH
    one = total * 1e9 / single["elapsed_ns"]
    two = total * 1e9 / max(r["elapsed_ns"] for r in pair)
    return dict(single=single, pair=pair, single_examples_s=one, pair_examples_s=two,
                throughput_ratio=two / one, vs_reference=reference_errors, **errors)
