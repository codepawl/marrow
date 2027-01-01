"""Local training recipes. Native Marrow owns model math and checkpoints."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import marrow_ui as ui
import marrow_run_log as logs

RECIPES = {
    "tiny": "Byte language model, starts with a sample JSONL file",
    "small": "Larger byte language model, same JSONL workflow",
    "hybrid25": "25,174,528 parameters, four SSD and four attention layers",
}
CONFIG = Path("marrow.json")
RUNS = Path("runs")
CURRENT = RUNS / "current.json"
SAMPLE = [
    "A red bird built a little nest.",
    "A blue bird flew over the lake.",
    "A tiny bird slept in the grass.",
]


class Parser(argparse.ArgumentParser):
    def error(self, message):
        if "--json" in sys.argv:
            raise ValueError(f"{self.prog}: {message}")
        super().error(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_tokenizer(path):
    doc = json.loads(path.read_bytes())
    vocab = doc["model"]["vocab"]
    if not isinstance(vocab, dict):
        raise ValueError("Hybrid 25M expects the BPE tokenizer used to create the token stream.")
    ids = set(vocab.values())
    ids.update(token["id"] for token in doc.get("added_tokens", []))
    if doc["model"]["type"] != "BPE" or ids != set(range(8192)):
        raise ValueError("Hybrid 25M needs a matching 8192-token BPE tokenizer.")
    added = {token["content"]: token["id"] for token in doc.get("added_tokens", [])}
    for idx, key in enumerate(("<|pad|>", "<|beginoftext|>", "<|endoftext|>")):
        if added.get(key, vocab.get(key)) != idx or vocab.get(key, idx) != idx:
            raise ValueError(f"Hybrid 25M expects {key} at token ID {idx}.")


def create(args, root):
    parser = Parser(prog="marrow new", description="Create a local training project.")
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--arch", choices=[*RECIPES, "hybrid"])
    group.add_argument("--example", choices=["tiny", "quickstart", "digits"], help="Standalone Blood source project")
    parser.add_argument("--params", choices=["25M"], help="For --arch hybrid")
    parser.add_argument("--tokens", type=Path, help="Little-endian uint16 stream for Hybrid 25M")
    parser.add_argument("--tokenizer", type=Path, help="Matching 8192-token tokenizer.json")
    opt = parser.parse_args(args)
    target = opt.directory.expanduser().resolve()
    arch = "hybrid25" if opt.arch == "hybrid" else opt.arch or "tiny"
    if arch != "hybrid25" and (opt.params or opt.tokens or opt.tokenizer):
        parser.error("--params, --tokens and --tokenizer apply to --arch hybrid25.")
    if opt.example:
        return subprocess.call([sys.executable, "-I", root / "scripts/new_project.py",
                                target, "--example", opt.example])
    if target.exists():
        parser.error(f"{target} already exists. Choose a new directory.")
    # Each example and its end marker fit one 32-byte training window.
    config = dict(arch=arch, steps=120, seq_len=32, data="train.jsonl")
    if arch == "hybrid25":
        if bool(opt.tokens) != bool(opt.tokenizer):
            parser.error("Pass --tokens and --tokenizer together, or add both files later.")
        if opt.tokens:
            if not opt.tokens.is_file() or not opt.tokenizer.is_file():
                parser.error("Check both input paths.")
            validate_tokenizer(opt.tokenizer)
        config.update(steps=1, seq_len=128, batch=1, data="train.bin", tokenizer="tokenizer.json")
    target.mkdir(parents=True)
    if arch == "hybrid25":
        if opt.tokens:
            shutil.copyfile(opt.tokens, target / config["data"])
            shutil.copyfile(opt.tokenizer, target / config["tokenizer"])
        else:
            print("Add train.bin (uint16 LE) and its matching tokenizer.json to the project.")
    else:
        rows = (json.dumps({"text": s}) + "\n" for s in SAMPLE)
        (target / "train.jsonl").write_text("".join(rows), encoding="utf8")
    (target / ".gitignore").write_text("runs/\n*.bin\n*.safetensors\n*.gguf\n*.marrow\n*.marrow.tmp\n*.mckpt\n*.log\n", encoding="utf8")
    write_json(target / CONFIG, config)
    if ui.TTY:
        ui.created(target, arch)
        return 0
    print(f"Created {arch} in {target}\nEdit marrow.json, then run these inside the directory:")
    print("  marrow train\n  marrow inspect\n  marrow generate \"A red bird\"")
    return 0


def settings():
    config = json.loads(CONFIG.read_bytes())
    if not isinstance(config, dict) or config.get("arch") not in RECIPES:
        raise ValueError("Unknown architecture. Run marrow templates to list choices.")
    allowed = {"arch", "steps", "seq_len", "data"}
    if config["arch"] == "hybrid25":
        allowed.update(["batch", "tokenizer"])
    if extra := config.keys() - allowed:
        raise ValueError(f"Unknown setting in marrow.json: {sorted(extra)}")
    if missing := allowed - config.keys():
        raise ValueError(f"Missing setting in marrow.json: {sorted(missing)}")
    for key in ("steps", "seq_len", "batch"):
        value = config.get(key, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
    return config


def current():
    if not CURRENT.exists():
        raise ValueError("No project checkpoint yet. Run marrow train first.")
    info = json.loads(CURRENT.read_bytes())
    folder = RUNS / info["run"]
    if folder.resolve().parent != RUNS.resolve() or not folder.is_dir():
        raise ValueError("Missing or invalid checkpoint path in runs/current.json.")
    return folder, info


def bundle(state, directory, tokenizer):
    # Only copy the known weight member. Never extract arbitrary archive paths.
    with zipfile.ZipFile(state) as archive:
        entry = archive.getinfo("weights.safetensors")
        if entry.file_size > 128 * 1024 * 1024:
            raise ValueError("Unexpected Hybrid 25M weights size.")
        with archive.open(entry) as src, (directory / "model.safetensors").open("xb") as out:
            shutil.copyfileobj(src, out)
        step = json.loads(archive.read("meta.json"))["step"]
    shutil.copyfile(tokenizer, directory / "tokenizer.json")
    config = dict(model_type="marrow_ssd", architectures=["MarrowSSDForCausalLM"],
                  hidden_size=512, intermediate_size=1280, num_hidden_layers=8,
                  num_attention_heads=8, num_key_value_heads=2, head_dim=64,
                  vocab_size=8192, max_position_embeddings=128, hidden_act="silu",
                  rms_norm_eps=1e-5, rope_theta=10000, tie_word_embeddings=True,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0, torch_dtype="float32",
                  attention_bias=False, mlp_bias=False, ssd_layers=[1, 3, 5, 7], state_size=15)
    write_json(directory / "config.json", config)
    return step


def train(args, resume, root, runner):
    cfg = settings()
    arch = cfg["arch"]
    hybrid = arch == "hybrid25"
    parser = Parser(prog="marrow " + ("resume" if resume else "train"),
                                     description=f"Train {arch} using marrow.json. Each run saves a new checkpoint.")
    parser.add_argument("--steps", type=int, default=cfg["steps"], help="Additional optimizer updates")
    parser.add_argument("--device", choices=["cpu", "cuda"] if hybrid else ["auto", "cpu", "cuda", "metal"])
    parser.add_argument("--data")
    parser.add_argument("--name", help="Run label in marrow dashboard")
    parser.add_argument("--track", action="append", help="Local tracking with tensorboard,wandb,mlflow, all or none")
    parser.add_argument("--json", action="store_true")
    if not hybrid:
        parser.add_argument("--lr")
        parser.add_argument("--grad-accum", type=int)
        for pair in [("progress", "no-progress"), ("bf16", "fp16")]:
            group = parser.add_mutually_exclusive_group()
            for name in pair:
                group.add_argument("--" + name, action="store_true")
        parser.add_argument("--interactive", action="store_true")
    opt = parser.parse_args(args)
    old, prior = current() if resume else (None, {})
    if opt.data is None:
        opt.data = prior.get("data", cfg["data"])
    opt.device = opt.device or prior.get("device", "cpu")
    if opt.steps <= 0 or not Path(opt.data).is_file():
        parser.error(f"Use positive --steps and an existing data file. Check {opt.data}.")
    info = dict(arch=arch, seq_len=cfg["seq_len"])
    if hybrid:
        tok = Path(cfg["tokenizer"])
        validate_tokenizer(tok)
        info.update(batch=cfg["batch"], tokenizer_sha256=sha256(tok))
    else:
        for key in ("lr", "grad_accum"):
            value = getattr(opt, key)
            if value is not None or key in prior:
                info[key] = value if value is not None else prior[key]
        precision = "fp16" if opt.fp16 else "bf16" if opt.bf16 else prior.get("precision")
        if precision:
            info["precision"] = precision
    if resume and any(info[k] != prior.get(k) for k in info):
        parser.error("Resume needs the original architecture, tokenizer, shape and training settings.")
    info["trackers"] = logs.options(parser, opt, prior)
    info["data"] = opt.data
    info["device"] = opt.device
    RUNS.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="run-", dir=RUNS)).resolve()
    log = logs.RunLog(dest, info, prior, opt)
    if hybrid:
        ckpt = dest / "state.mckpt"
        cmd = [sys.executable, "-I", root / "examples/hybrid25/run.py", "--tokens", opt.data,
               "--batch", str(cfg["batch"]), "--seq", str(cfg["seq_len"]), "--output", ckpt]
        trainer = Path(runner).with_name("marrow_hybrid25" + Path(runner).suffix)
        if trainer.is_file():
            cmd += ["--bin-dir", trainer.parent]
        if old:
            cmd += ["--resume", old / "state.mckpt"]
    else:
        cmd = [runner, "train", "--arch", arch, "--data", opt.data, "--seq-len", str(cfg["seq_len"]),
               "--save-ckpt", dest, "--live-telemetry", log.path]
        if old:
            cmd += ["--resume", old]
        for key in ("lr", "grad_accum"):
            if key in info:
                cmd += ["--" + key.replace("_", "-"), str(info[key])]
        for flag in ["progress", "no_progress", "interactive"]:
            if getattr(opt, flag):
                cmd.append("--" + flag.replace("_", "-"))
        if precision:
            cmd.append("--" + precision)
    cmd += ["--steps", str(opt.steps), "--device", opt.device]
    if opt.json and not hybrid:
        cmd.append("--json")
    with log:
        if hybrid:
            run, loss = ui.hybrid_training(cmd, opt.device, opt.steps, prior.get("step", 0),
                                           cfg["batch"] * cfg["seq_len"], log, opt.json)
        else:
            run = subprocess.run(cmd, stdout=subprocess.PIPE)
        if run.returncode:
            if opt.json and hybrid:
                detail = (run.stderr or run.stdout).decode("utf8", "replace")[-2048:].strip()
                raise ValueError(detail or "Hybrid training failed.")
            if not hybrid and run.stdout:
                sys.stderr.buffer.write(run.stdout)
            return run.returncode
        if hybrid:
            info["step"] = bundle(ckpt, dest, tok)
        else:
            info["step"] = json.loads((dest / "meta.json").read_bytes())["step"]
        info["run"] = dest.name
        tmp = RUNS / (dest.name + ".json")
        write_json(tmp, info)
        os.replace(tmp, CURRENT)
        log.completed = True
    status = log.tracking.status
    if opt.json:
        result = {} if hybrid else json.loads(run.stdout)
        if hybrid and loss is not None:
            result["loss"] = loss
        if status:
            result["tracking"] = status
        print(json.dumps({**info, **result, "status": "ok", "checkpoint": str(dest)}))
    elif ui.TTY:
        if not hybrid and (opt.no_progress or not sys.stderr.isatty()):
            print(run.stdout.decode("utf8", "replace").splitlines()[0])
        ui.saved(info)
    else:
        if not hybrid:
            print(run.stdout.decode("utf8", "replace").splitlines()[0])
        print(f"Saved {arch} at step {info['step']} in runs/{dest.name}")
        print('Next: marrow generate "A red bird"   |   marrow resume --steps 5')
    if not opt.json and status.get("status") == "error":
        print(f"Tracking failed. {status.get('message', '')} Metrics saved to runs/{dest.name}.jsonl.",
              file=sys.stderr)
    return 0
