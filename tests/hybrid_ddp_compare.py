"""Validate Hybrid 25M schedules, gradients and loss before reporting throughput."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PARAMS = 25_174_528
TENSORS = 74


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(line):
    return dict(item.split("=", 1) for item in line.split())


def read_rank(record, mode, rank, schedule):
    batch, seq, warm, steps = schedule
    solo = mode == "solo"
    world = 1 if solo else 2
    tokens = batch * seq
    lines = record["log"].strip().splitlines()
    require(len(lines) == warm + steps + 3, "incomplete native run")
    header = fields(lines[0])
    expected = dict(params=PARAMS, tensors=TENSORS, rank=0 if solo else rank, world=world,
                    batch=batch, local=batch // world, seq=seq)
    require(all(int(header[k]) == v for k, v in expected.items()), "wrong model, rank or batch")
    require(header["strict"] == "true" and header["bucket"] == str(mode == "bucket").lower(),
            "wrong execution mode")
    require(lines[-1] == "live_allocations=0->0", "CUDA allocation imbalance")
    validation = fields(lines[-2])
    val = float(validation["val_loss"])
    require(int(validation["val_tokens"]) == tokens and math.isfinite(val) and val >= 0,
            "invalid validation")
    losses, elapsed, sync = [], [], []
    for i, line in enumerate(lines[1:-2]):
        row = fields(line)
        require(int(row["step"]) == i + 1 and row["warmup"] == str(i < warm).lower(),
                "missing or repeated step")
        require(int(row["gradients"]) == PARAMS and int(row["tokens"]) == tokens,
                "gradient or token mismatch")
        loss = float(row["loss"])
        require(math.isfinite(loss) and loss >= 0, "invalid training loss")
        losses.append(loss)
        total, comm = int(row["total_ns"]), int(row["sync_ns"])
        require(0 <= comm < total and (comm == 0) == solo, "invalid timers")
        if i >= warm:
            elapsed.append(total)
            sync.append(comm)
    rounds = record["rounds"]
    mean_count = 0 if solo else (1 if mode == "bucket" else TENSORS)
    per_step = ["gather/0"] + ["mean"] * mean_count
    ops = [] if solo else ["join", "sum"] + per_step * warm + ["sum"] + per_step * steps + ["barrier"]
    require([r["op"] for r in rounds] == ops, "unexpected collective sequence")
    wire = sum(r["bytes"] for r in rounds if r["op"] in ("mean", "gather/0"))
    require(solo or wire >= PARAMS * 4 * (warm + steps), "incomplete FP32 payload")
    return dict(gpu=record["gpu"], val=val, train=losses, total_ns=elapsed, sync_ns=sync,
                sync_pct=100 * sum(sync) / sum(elapsed), collectives_per_step=0 if solo else len(per_step),
                bytes_per_step=wire / (warm + steps), weights_sha256=record.get("weights_sha256"))


def compare(solo, legacy, bucket):
    records = {}
    setup = solo[0]["config"]
    schedule = setup["schedule"]
    batch, seq, warm, steps = schedule
    require(warm >= 1 and steps >= 2, "use warmup and at least two measured steps")
    tokens = batch * seq * steps
    devices = [r["gpu"] for r in solo[0]["ranks"]]
    require(len(devices) == 2 and len(set(setup["data"])) == 2, "need two workers and separate validation")
    validation, traces = [], []
    for mode, runs in (("solo", solo), ("legacy", legacy), ("bucket", bucket)):
        records[mode] = []
        for run in runs:
            require(run["config"] == dict(setup, mode=mode, linear=False), "mode, schedule or data changed")
            require([r["gpu"] for r in run["ranks"]] == devices, "devices changed")
            ranks = [read_rank(row, mode, i, schedule) for i, row in enumerate(run["ranks"])]
            totals = [sum(r["total_ns"]) for r in ranks]
            if mode == "solo":
                traces.extend(r["train"] for r in ranks)
            else:
                traces.append([(a + b) / 2 for a, b in zip(ranks[0]["train"], ranks[1]["train"])])
            validation.extend(r["val"] for r in ranks)
            rates = [tokens * 1e9 / ns for ns in (totals if mode == "solo" else [max(totals)])]
            records[mode].append(dict(tokens_s=rates, ranks=ranks))
    max_loss_error = max(abs(v - base) for trace in traces for v, base in zip(trace, traces[0]))
    spread = max(validation) - min(validation)
    require(max(max_loss_error, spread) < 1e-3, "loss exceeds matched-batch tolerance")
    single = [median(s["tokens_s"][i] for s in records["solo"]) for i in range(2)]
    old, new = [median(r["tokens_s"][0] for r in records[k]) for k in ("legacy", "bucket")]
    return dict(devices=devices, schedule=schedule, train_val_sha256=setup["data"],
                solo_tokens_s=single, legacy_tokens_s=old, bucket_tokens_s=new,
                bucket_vs_legacy=new / old, bucket_vs_best_solo=new / max(single),
                max_training_loss_error=max_loss_error, validation_range=spread, runs=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("solo", "legacy", "bucket"):
        parser.add_argument("--" + key, nargs="+", required=True, type=Path)
    args = parser.parse_args()
    inputs = {k: [json.loads(f.read_text(encoding="utf-8-sig")) for f in files]
              for k, files in vars(args).items()}
    print(json.dumps(compare(**inputs), indent=2, allow_nan=False))
