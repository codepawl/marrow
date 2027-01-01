"""Development entry point for source installations. Inference and training run in Blood."""
import difflib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import marrow_projects as projects
import marrow_ui as ui
from marrow_benchmark import benchmark

ROOT = HERE.parent
BIN = Path(os.environ.get("MARROW_BIN_DIR", ROOT / "build")).resolve()
REGISTRY = Path(os.environ.get("MARROW_HOME", Path.home() / ".marrow")) / "models"
TOOLS = {"hub": "hub", "serve": "serve", "mcp": "mcp", "bench": "bench"}
NATIVE = {"doctor", "chat", "generate", "train", "inspect", "export", "eval", "fit", "perplexity",
          "quantize", "pack", "hybrid", "finetune", "merge-lora", "ls", "models"}
COMMANDS = NATIVE | set(TOOLS) | {"update", "dashboard", "new", "templates", "register", "registry", "resume", "benchmark", "pull"}
HELP = """marrow   |   Build, train and run models
usage: marrow COMMAND [options]

  Start a project
    new DIR [--arch tiny|small|hybrid25]   Create a training recipe
    new DIR --example quickstart           Write a standalone Blood project
    templates                             List available recipes

  Inside a project
    train [--steps N]                      Train from marrow.json
    resume [--steps N]                     Continue from the last checkpoint
    dashboard [DIR]                        Watch training and compare runs in a browser
    inspect                                Check model and training state
    generate "A red bird"                  Complete a prompt
    export --format safetensors            Save weights for interchange
    benchmark [--against MODEL]            Compare local inference speed

  Local models
    register NAME PATH   registry   models   fit   chat   perplexity
    pull   hub   pack   quantize   finetune   merge-lora   eval   hybrid

  Tools
    update [--check] [--json]              Check for or install a stable release
    doctor   serve   bench   mcp   --version

Try:  marrow new demo     then inside demo:  marrow train
Use marrow COMMAND --help for options. Native tools remain available.
"""


def tool(name):
    path = BIN / ("marrow_" + name + (".exe" if os.name == "nt" else ""))
    if not path.is_file():
        raise ValueError(f"Missing {path.name}. Build the source tools or set MARROW_BIN_DIR.")
    return str(path)


def launch(name, args):
    exe = tool(name)
    if os.name != "nt":
        os.execv(exe, [exe, *args])
    return subprocess.call([exe, *args])


def register(argv):
    parser = projects.Parser(prog="marrow register", description="Save a local alias, without copying weights.")
    parser.add_argument("name")
    parser.add_argument("path", type=Path)
    opt = parser.parse_args(argv)
    path = opt.path.expanduser().resolve()
    if not opt.name.isascii() or not opt.name.replace("-", "").replace("_", "").isalnum():
        parser.error("Use letters, digits, - or _ for aliases.")
    if not ((path.is_file() and path.suffix.lower() in (".gguf", ".marrow")) or
            (path / "meta.json").is_file() or (path / "config.json").is_file()):
        parser.error("Choose a checkpoint directory, a model folder, a GGUF file or a .marrow file.")
    REGISTRY.mkdir(parents=True, exist_ok=True)
    with (REGISTRY / (opt.name + ".json")).open("x", encoding="utf8") as f:
        json.dump(str(path), f)
    print(f"Registered {opt.name}. Use @{opt.name} as the model.")
    return 0


def resolve(name):
    if not name.startswith("@"):
        return name
    key = name[1:]
    if not key.isascii() or not key.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid model alias.")
    file = REGISTRY / (key + ".json")
    if not file.is_file():
        raise ValueError(f"Unknown alias {name}. Run marrow registry.")
    path = Path(json.loads(file.read_bytes()))
    if not path.is_absolute() or not path.exists():
        raise ValueError(f"Model path for {name} no longer exists.")
    return str(path)


def latest():
    return str(projects.current()[0].resolve())


def inspect_model(args):
    path = Path(resolve(args[0]))
    if ui.TTY and not args[1:] and (path / "meta.json").is_file():
        result = subprocess.run([tool("run"), "inspect", path, "--json"], capture_output=True)
        if result.returncode:
            raise ValueError(json.loads(result.stderr)["message"])
        ui.inspect_checkpoint(json.loads(result.stdout))
        return 0
    if path.suffix == ".safetensors" and path.is_file():
        if args[1:] not in ([], ["--json"]):
            raise ValueError("Use marrow inspect FILE.safetensors [--json].")
        return launch("hub", ["inspect", str(path)])
    if path.suffix in (".onnx", ".pt2") and path.is_file():
        return launch("run", [str(path), "--inspect", *args[1:]])
    if (path / "config.json").is_file() and not (path / "meta.json").is_file():
        if args[1:] not in ([], ["--json"]):
            raise ValueError("Use marrow inspect DIR [--json].")
        config = json.loads((path / "config.json").read_bytes())
        step = None
        if (path / "state.mckpt").exists():
            with zipfile.ZipFile(path / "state.mckpt") as archive:
                if archive.getinfo("meta.json").file_size > 65536:
                    raise ValueError("Checkpoint metadata is too large.")
                step = json.loads(archive.read("meta.json"))["step"]
        result = dict(arch=config.get("model_type"), layers=config.get("num_hidden_layers"),
                      width=config.get("hidden_size"), vocab=config.get("vocab_size"), step=step)
        if ui.TTY and "--json" not in args:
            ui.inspect_checkpoint(result)
            return 0
        print(json.dumps(result) if "--json" in args else "   ".join(
            f"{k} {v}" for k, v in result.items() if v is not None))
        return 0
    return launch("run", ["inspect", str(path), *args[1:]])


def export(args, project):
    parser = projects.Parser(prog="marrow export")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--out", type=Path, default=Path("model.safetensors"))
    parser.add_argument("--format", choices=["safetensors"], default="safetensors")
    parser.add_argument("--json", action="store_true")
    opt = parser.parse_args(args)
    if not opt.model and not project:
        parser.error("Supply a checkpoint directory or run inside a project.")
    src = Path(resolve(opt.model or latest()))
    if opt.out.suffix != ".safetensors":
        parser.error("Choose a .safetensors file.")
    if (src / "meta.json").is_file():
        return launch("run", ["export", str(src), "--out", str(opt.out)] + (["--json"] if opt.json else []))
    with (src / "model.safetensors").open("rb") as inp, opt.out.open("xb") as dst:
        shutil.copyfileobj(inp, dst)
    print(json.dumps(dict(status="ok", weights=str(opt.out))) if opt.json else
          f"Saved {opt.out}. Keep config.json and tokenizer.json alongside these weights for inference.")
    return 0


def main(argv):
    if argv[:1] == ["update"]:
        from marrow_update import command
        return command(ROOT, BIN, argv[1:])
    if ui.TTY:
        from marrow_update import notify
        notify(ROOT, BIN, argv)
    if not argv or argv[0] in ("--help", "-h", "help"):
        if ui.TTY:
            project = projects.CONFIG.is_file()
            ui.help_screen(project, project and projects.CURRENT.is_file())
        else:
            print(HELP)
        return 0
    cmd, *args = argv
    project = projects.CONFIG.is_file()
    if cmd in TOOLS:
        return launch(TOOLS[cmd], args)
    if cmd == "pull":
        return launch("hub", [cmd, *args])
    if cmd == "dashboard":
        from marrow_dashboard import main as dashboard
        return dashboard(args)
    if cmd == "new":
        return projects.create(args, ROOT)
    if cmd == "templates":
        rows = {**projects.RECIPES, "quickstart": "Blood MLP source", "digits": "Blood CNN source"}
        if ui.TTY and "--json" not in args:
            ui.title("New model")
            ui.section("Training projects", list(projects.RECIPES.items()))
            ui.section("Blood examples", list(rows.items())[len(projects.RECIPES):])
            ui.section("Try it", [("marrow new birds --arch tiny", ""),
                                  ("marrow new net --example quickstart", "")])
            print()
            return 0
        print(json.dumps(rows) if "--json" in args else "\n".join(f"{k:13}{v}" for k, v in rows.items()))
        return 0
    if cmd == "register":
        return register(args)
    if cmd == "registry":
        mapping = {"@" + f.stem: json.loads(f.read_bytes()) for f in sorted(REGISTRY.glob("*.json"))}
        print(json.dumps(mapping) if "--json" in args else
              "\n".join(f"{k}  {v}" for k, v in mapping.items()) or "No aliases. Use marrow register NAME PATH.")
        return 0
    if cmd == "benchmark":
        return benchmark(args, tool("run"), resolve, latest)
    if cmd == "export":
        return export(args, project)
    if project and cmd in ("train", "resume"):
        return projects.train(args, cmd == "resume", ROOT, tool("run"))
    if cmd == "resume":
        if not args or args[0].startswith("-"):
            print("usage: marrow resume DIR --data FILE [--steps N] [--save-ckpt DIR]")
            return 0 if "--help" in args else 2
        folder = resolve(args[0])
        dest = [] if "--save-ckpt" in args[1:] else ["--save-ckpt", folder]
        return launch("run", ["train", "--resume", folder, *dest, *args[1:]])
    if cmd == "inspect" and not any(a in ("--help", "-h") for a in args):
        if not args or args[0].startswith("-"):
            args.insert(0, latest())
        return inspect_model(args)
    if cmd == "generate" and project and args[:1] not in (["--help"], ["-h"]):
        if "--prompt" not in args and "-p" not in args and args and not args[0].startswith("-"):
            args.insert(0, "--prompt")
        if not args or args[0].startswith("-"):
            args.insert(0, latest())
        if ui.TTY and "--json" not in args and (Path(args[0]) / "meta.json").is_file():
            if "--format" not in args and ("--prompt" in args or "-p" in args):
                run = subprocess.run([tool("run"), "generate", *args, "--json"], capture_output=True)
                if run.returncode:
                    raise ValueError(json.loads(run.stderr)["message"])
                data = json.loads(run.stdout)
                prompt = args[args.index("--prompt" if "--prompt" in args else "-p") + 1]
                prompt = "".join(ch for ch in prompt if ch.isprintable() or ch in "\n\t")
                ui.title(f"Generation  /  step {data['step']}")
                print(f"\n  {prompt}{ui.style(data['text'], '1;' + ui.ACCENT)}\n")
                return 0
    if cmd in NATIVE and args and args[0].startswith("@"):
        args[0] = resolve(args[0])
    if cmd not in COMMANDS and not cmd.startswith("-") and not any(c in cmd for c in "/\\.") and not Path(cmd).exists():
        close = difflib.get_close_matches(cmd, sorted(COMMANDS), n=1)
        hint = f"Did you mean '{close[0]}'?" if close else "Run marrow --help."
        raise ValueError(f"Unknown command '{cmd}'. {hint}")
    return launch("run", [cmd, *args])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, subprocess.TimeoutExpired) as exc:
        if "--json" in sys.argv:
            print(json.dumps({"status": "error", "message": str(exc)}), file=sys.stderr)
        else:
            print(f"marrow: {exc}", file=sys.stderr)
        sys.exit(2)
