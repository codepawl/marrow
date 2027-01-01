"""Lower pure-Blood GPU kernels (`pkg/marrow_cuda/kernels`) to NVPTX64 PTX and SM 8.6 cubin."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
NVPTX_DATALAYOUT = (
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
    "i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-"
    "v128:128:128-n16:32:64"
)

GPU_INTRINSICS_IR = r"""
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone
declare void @llvm.trap() nounwind noreturn

define internal i32 @__blood_gpu_tid_x() alwaysinline nounwind {
  %val = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  ret i32 %val
}
define internal i32 @__blood_gpu_bid_x() alwaysinline nounwind {
  %val = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  ret i32 %val
}
define internal i32 @__blood_gpu_bdim_x() alwaysinline nounwind {
  %val = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  ret i32 %val
}
define internal float @__blood_gpu_ld_f32(i64 %addr) alwaysinline nounwind {
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %val = load float, ptr addrspace(1) %ptr, align 4
  ret float %val
}
define internal void @__blood_gpu_st_f32(i64 %addr, float %val) alwaysinline nounwind {
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  store float %val, ptr addrspace(1) %ptr, align 4
  ret void
}
define internal i32 @__blood_gpu_ld_u32(i64 %addr) alwaysinline nounwind {
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %val = load i32, ptr addrspace(1) %ptr, align 4
  ret i32 %val
}
define internal float @__blood_gpu_exp_f32(float %value) alwaysinline nounwind {
  %scaled = fmul float %value, 0x3FF7154760000000
  %out = call float asm "ex2.approx.f32 $0, $1;", "=f,f"(float %scaled)
  ret float %out
}
define internal float @__blood_gpu_sqrt_f32(float %value) alwaysinline nounwind {
  %out = call float asm "sqrt.rn.f32 $0, $1;", "=f,f"(float %value)
  ret float %out
}
"""

TRAP_STUBS_IR = r"""
define internal void @__blood_trap_integer_overflow(ptr %message) alwaysinline nounwind {
  call void @llvm.trap()
  unreachable
}
define internal void @__blood_trap_arena_out_of_memory(ptr %message) alwaysinline nounwind {
  call void @llvm.trap()
  unreachable
}
define internal void @__blood_trap_division_by_zero(ptr %message) alwaysinline nounwind {
  call void @llvm.trap()
  unreachable
}
"""


def find_tool(name: str, fallback_dirs: list[str]) -> Path:
    found = shutil.which(name)
    if found:
        return Path(found)
    for folder in fallback_dirs:
        candidate = Path(folder) / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find required tool: {name}")


def run_tool(command: list[str], stdin_bytes: bytes | None = None, cwd: Path | None = None) -> bytes:
    process = subprocess.run(command, input=stdin_bytes, capture_output=True, cwd=str(cwd) if cwd else None)
    if process.returncode != 0:
        error_text = process.stderr.decode("utf-8", "replace")
        raise RuntimeError(f"Command failed ({process.returncode}): {' '.join(command)}\n{error_text[:2000]}")
    return process.stdout


def main() -> int:
    kernels_dir = REPO_ROOT / "pkg" / "marrow_cuda" / "kernels"
    ir_dir = REPO_ROOT / "build" / "nvptx_ir"
    ptx_path = REPO_ROOT / "build" / "marrow_cuda_kernels.ptx"
    cubin_path = REPO_ROOT / "build" / "marrow_cuda_kernels.cubin"
    gpu_arch = os.environ.get("MARROW_GPU_ARCH", "native")
    if gpu_arch == "native":
        try:
            cap = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "--id=0"],
                text=True,
            ).strip()
            major, minor = cap.split(".")
            gpu_arch = f"sm_{int(major)}{int(minor)}"
        except Exception:
            gpu_arch = "sm_86"
    is_fatbin = gpu_arch == "fatbin"
    llc_arch = "sm_75" if is_fatbin else gpu_arch

    if ir_dir.exists():
        shutil.rmtree(ir_dir)
    ir_dir.mkdir(parents=True, exist_ok=True)

    blood_exe = find_tool("blood.exe" if os.name == "nt" else "blood", ["D:/tools/blood-0.0.30/bin"])
    opt_exe = find_tool("opt.exe" if os.name == "nt" else "opt", ["D:/tools/llvm-21.1.8/bin"])
    llc_exe = find_tool("llc.exe" if os.name == "nt" else "llc", ["D:/tools/llvm-21.1.8/bin"])
    cuda_root = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
    ptxas_exe = find_tool("ptxas.exe" if os.name == "nt" else "ptxas", [str(Path(cuda_root) / "bin")])
    fatbin_exe = None
    if is_fatbin:
        try:
            fatbin_exe = find_tool("fatbinary.exe" if os.name == "nt" else "fatbinary", [str(Path(cuda_root) / "bin")])
        except FileNotFoundError:
            fatbin_exe = None

    run_tool([str(blood_exe), "build", "marrow_cuda_kernels.main", "--emit", "ir", "-o", str(ir_dir)], cwd=kernels_dir)

    kernel_pattern = re.compile(
        r"define (?:hidden |internal )?fastcc (?:noundef )?i8 @(blood\$marrow_cuda_kernels_marrow_cuda_kernels\.(k_[a-z0-9_]+)\$[0-9a-f]+)\(([^)]*)\)"
    )

    kernel_entries: dict[str, tuple[str, str]] = {}
    selected_shard: str | None = None
    selected_text = ""
    for shard_file in sorted(ir_dir.glob("*.ll")):
        text = shard_file.read_text(encoding="utf-8", errors="replace")
        matches = kernel_pattern.findall(text)
        if matches:
            for mangled, short_name, param_str in matches:
                kernel_entries[short_name] = (mangled, param_str)
            if selected_shard is None:
                selected_shard = shard_file.name
                selected_text = text
            else:
                selected_text += "\n" + text

    if not kernel_entries:
        raise RuntimeError(f"No k_* kernels found in {ir_dir}")

    sanitized = re.sub(r'target datalayout = "[^"]*"', f'target datalayout = "{NVPTX_DATALAYOUT}"', selected_text)
    sanitized = re.sub(r'target triple = "[^"]*"', 'target triple = "nvptx64-nvidia-cuda"', sanitized)
    sanitized = re.sub(r"attributes (#\d+) = \{[^\n]+\}", r"attributes \1 = { nounwind }", sanitized)
    sanitized = re.sub(r" align 64 (#\d+)", r" \1", sanitized)
    sanitized = re.sub(r"^declare [^\n]*@__blood_gpu_[^\n]*\n", "", sanitized, flags=re.M)
    sanitized = re.sub(r"^declare [^\n]*@__blood_trap_[^\n]*\n", "", sanitized, flags=re.M)
    sanitized = re.sub(r"^define (?:hidden |dso_local )+", "define internal ", sanitized, flags=re.M)
    sanitized = re.sub(r"^define internal internal ", "define internal ", sanitized, flags=re.M)
    # Remove duplicate target header lines if multiple shards were concatenated.
    seen_datalayout = False
    seen_triple = False
    deduped_lines = []
    for line in sanitized.splitlines():
        if line.startswith("target datalayout ="):
            if seen_datalayout:
                continue
            seen_datalayout = True
        if line.startswith("target triple ="):
            if seen_triple:
                continue
            seen_triple = True
        deduped_lines.append(line)
    sanitized = "\n".join(deduped_lines)

    # Deduplicate attribute groups if concatenated from multiple shards.
    seen_attrs: set[str] = set()
    final_lines = []
    for line in sanitized.splitlines():
        attr_match = re.match(r"^(attributes #\d+) = ", line)
        if attr_match:
            key = attr_match.group(1)
            if key in seen_attrs:
                continue
            seen_attrs.add(key)
        final_lines.append(line)
    sanitized = "\n".join(final_lines)

    wrappers = []
    for short_name, (mangled, param_str) in sorted(kernel_entries.items()):
        params = [item.strip() for item in param_str.split(",") if item.strip()]
        sig_params = []
        call_args = []
        for position, param in enumerate(params):
            param_type = param.split()[0]
            sig_params.append(f"{param_type} %param{position}")
            call_args.append(f"{param_type} %param{position}")
        wrappers.append(
            f"define ptx_kernel void @{short_name}({', '.join(sig_params)}) {{\n"
            f"entry:\n"
            f"  %rc = call fastcc i8 @{mangled}({', '.join(call_args)})\n"
            f"  ret void\n"
            f"}}\n"
        )

    combined = (sanitized + "\n" + TRAP_STUBS_IR + "\n" + GPU_INTRINSICS_IR + "\n" + "\n".join(wrappers)).encode("utf-8")
    opt_ir = run_tool(
        [str(opt_exe), "-passes=globaldce,always-inline,default<O3>,globaldce", "-S"],
        stdin_bytes=combined,
    )
    ptx_bytes = run_tool(
        [str(llc_exe), "-march=nvptx64", f"-mcpu={llc_arch}", "-O3"],
        stdin_bytes=opt_ir,
    )
    ptx_path.write_bytes(ptx_bytes)
    if is_fatbin:
        if fatbin_exe is not None:
            run_tool([
                str(fatbin_exe), "--64", "--create", str(cubin_path),
                f"--image3=kind=ptx,sm=75,file={ptx_path}",
            ])
        else:
            # cuModuleLoadData accepts NUL-terminated PTX directly when fatbinary is absent.
            cubin_path.write_bytes(ptx_bytes + b"\x00")
    else:
        run_tool([str(ptxas_exe), f"--gpu-name={llc_arch}", str(ptx_path), "-o", str(cubin_path)])

    print(
        f"NVPTX PASS: arch={gpu_arch} kernels={sorted(kernel_entries)} "
        f"ptx={len(ptx_bytes)} B cubin={cubin_path.stat().st_size} B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
