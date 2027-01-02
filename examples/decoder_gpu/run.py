"""Build the portable decoder demo in an isolated workspace for the local GPU."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
BACKEND = "metal" if sys.platform == "darwin" else "cuda"
GPU = f"marrow_{BACKEND}"
SYS = f"{GPU}.{BACKEND.capitalize()}TrainSys"
BUILD = ROOT / "build"
CUBIN = BUILD / "marrow_cuda_train_ops.cubin"


def driver(verify):
    check = f"""
        verify() catch {{
            err => {{
                std.sys.Stdio.eprintln(std.text.show(err))
                return 7u8
            }}
        }}
        if {SYS}.live_allocs() != before {{ return 8u8 }}
        std.sys.Stdio.eprintln("decoder parity and lifecycle passed")
""" if verify else ""
    init = (
        f'if {SYS}.init() != 0i32 {{ return 2u8 }}'
        if BACKEND == "metal" else
        'marrow_cuda.cuda_train_init_path(std.os.args()[0u64]) catch { _ => { return 2u8 } }'
    )
    return f"""namespace decoder_gpu

pub fn main() -> u8 needs {{ std.sys.Stdio, std.sys.Env }} {{
    provide {{ marrow_core.Backend.CpuSimd, {SYS}, {GPU}_nn.Decoder, {GPU}_nn.DecoderInfer }} {{
        {init}
        let before = {SYS}.live_allocs()
{check}        for i in 0u64..2u64 {{
            {SYS}.reset_prec_stats()
            let (first, last, n) = run(i == 1u64) catch {{
                err => {{
                    std.sys.Stdio.eprintln(std.text.show(err))
                    return 3u8
                }}
            }}
            if i == 1u64 && {SYS}.get_f16_hits() == 0u64 {{ return 6u8 }}
            let start = ""
            let end = ""
            std.text.push_f64(mut start, first.to_f64(), 6u8)
            std.text.push_f64(mut end, last.to_f64(), 6u8)
            let prec = if i == 0u64 {{ "f32" }} else {{ "fp16" }}
            std.sys.Stdio.eprintln("{BACKEND} ${{prec}} loss ${{start}} -> ${{end}} total tokens=${{n}}")
            if !(last < first) || n != 6u64 {{ return 4u8 }}
            if {SYS}.live_allocs() != before {{ return 5u8 }}
        }}
    }}
    0u8
}}
"""


def prepare(ws, verify):
    packages = ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_io", GPU, GPU + "_nn"]
    extra = ""
    if verify:
        packages.append("marrow_optim")
        extra = '        Dep { name: "marrow_autograd" }\n        Dep { name: "marrow_optim" }\n'
    for package in packages:
        shutil.copytree(ROOT / "pkg" / package, ws / "pkg" / package,
                        ignore=shutil.ignore_patterns("workspace.blood", "kernels", "*.metal", "nax_bench.m"))
    shutil.copy2(ROOT / "package.lock", ws / "package.lock")
    members = ",\n".join(f'        "pkg/{package}"' for package in packages)
    (ws / "workspace.blood").write_text(
        'Workspace {\n    members: [\n' + members + ',\n        "app",\n    ]\n}\n', encoding="utf-8")
    app = ws / "app"
    app.mkdir()
    (app / "package.blood").write_text(f"""Package {{
    name: "decoder_gpu"
    version: "0.3.11"
    entry: "decoder_gpu.main"
    caps: [.Stdio, .Env]
    deps: [
        Dep {{ name: "marrow_core" }}
        Dep {{ name: "marrow_nn" }}
{extra}        Dep {{ name: "{GPU}", allow_ffi: true }}
        Dep {{ name: "{GPU}_nn", allow_ffi: true }}
    ]
}}
""", encoding="utf-8")
    shutil.copy2(Path(__file__).with_name("train.blood"), app)
    if verify:
        shutil.copy2(ROOT / "tests" / "decoder_gpu.blood", app)
    (app / "main.blood").write_text(driver(verify), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    source = ROOT / "pkg" / "marrow_cuda" / "kernels" / "train_ops.cu"
    if BACKEND == "cuda" and (not CUBIN.exists() or source.stat().st_mtime_ns > CUBIN.stat().st_mtime_ns):
        subprocess.run([sys.executable, str(ROOT / "tools" / "build_cuda_train.py")], check=True)
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD, prefix="decoder-") as work:
        ws = Path(work)
        prepare(ws, args.verify)
        exe = ws / ("decoder.exe" if os.name == "nt" else "decoder")
        subprocess.run([os.environ.get("BLOOD_BIN", "blood"), "build", "decoder_gpu.main",
                        "--release", "-o", str(exe)], cwd=ws, check=True)
        subprocess.run([str(exe), str(CUBIN)], cwd=ws, check=True)


if __name__ == "__main__":
    main()
