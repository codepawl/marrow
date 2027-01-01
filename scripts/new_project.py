"""Create and check a standalone Blood workspace using this Marrow checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "marrow_core",
    "marrow_autograd",
    "marrow_nn",
    "marrow_optim",
    "marrow_io",
    "marrow_tokenizer",
)
EXAMPLES = {"tiny": "transformer_lm", "digits": "digits", "quickstart": "quickstart"}


def scaffold(target: Path, example: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty. Choose a new or empty directory.")

    app = target / "app"
    app.mkdir()
    source = ROOT / "examples" / example
    for name in ("main.blood", "package.blood"):
        shutil.copyfile(source / name, app / name)
    if example == "digits":
        for name in ("prepare.py", "verify.py"):
            shutil.copyfile(source / name, target / name)

    # Blood requires all workspace members to live under the workspace root.
    for name in PACKAGES:
        package = target / "pkg" / name
        package.mkdir(parents=True)
        for path in (ROOT / "pkg" / name).glob("*.blood"):
            shutil.copyfile(path, package / path.name)
    shutil.copyfile(ROOT / "LICENSE", target / "pkg" / "LICENSE")
    (target / "workspace.blood").write_text(
        'Workspace { members: ["app", "pkg/*"] }\n', encoding="utf-8"
    )
    (target / ".gitignore").write_text(
        ".blood/\nbuild/\nruns/\n*.safetensors\n*.gguf\n*.marrow\n*.marrow.tmp\n*.mckpt\n*.log\n" + ("data/\n" if example == "digits" else ""),
        encoding="utf-8",
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new or empty directory outside Marrow")
    parser.add_argument("--example", choices=EXAMPLES, default="tiny", help="default: tiny")
    parser.add_argument("--blood", default="blood", help="path to the Blood compiler")
    args = parser.parse_args()
    target = args.destination.expanduser().resolve()
    if target == ROOT or ROOT in target.parents:
        parser.error("Choose a directory outside the Marrow checkout, e.g. ../my-model")
    blood = shutil.which(args.blood)
    if not blood:
        parser.error("Blood compiler not found. Put blood on PATH or pass --blood PATH.")
    compiler = Path(blood).resolve()
    example = EXAMPLES[args.example]
    try:
        scaffold(target, example)
        for command in (["pkg", "lock"], ["pkg", "fetch"], ["check"]):
            subprocess.run([compiler, *command], cwd=target, check=True)
    except OSError as error:
        parser.exit(1, f"{error}\n")
    except subprocess.CalledProcessError as error:
        parser.exit(
            1,
            f"blood {' '.join(error.cmd[1:])} failed in {target}. "
            "Fix the error above and run blood pkg lock, blood pkg fetch and blood check there.\n",
        )

    print(f"Created {target}. Edit app/main.blood to change the model.")
    print("Run these commands from the new workspace with blood on PATH:")
    if example == "digits":
        print("  uv run --no-project --script prepare.py")
    print(f"  blood run --release marrow_{example}.main")
    if example == "digits":
        print("  blood run --release marrow_digits.main -- reload")
        print("  uv run --no-project --script verify.py")


if __name__ == "__main__":
    main()
