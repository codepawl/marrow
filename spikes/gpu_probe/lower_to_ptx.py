"""Spike D: Lower pure-Blood v0.0.22 LLVM IR to NVPTX64 SM 8.6 PTX and validate with ptxas."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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
"""


def run_tool(command: list[str], stdin_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(command, input=stdin_bytes, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace")
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(command)}\n{err[:2000]}")
    return proc.stdout


def main() -> int:
    probe_dir = Path(__file__).resolve().parent
    shard_ir = probe_dir / "ir_out" / "0022-shard_0.ll"
    raw = shard_ir.read_text(encoding="utf-8")

    # Wait: verify k_vec_add_f32 symbol is present (even if inlined, check all shards)
    kernel_pat = re.compile(
        r"define (?:hidden |internal )?fastcc (?:noundef )?i8 @(blood\$gpu_probe_gpu_probe\.(k_[a-z0-9_]+)\$[0-9a-f]+)\(([^)]*)\)"
    )
    found = kernel_pat.findall(raw)
    if not found:
        for candidate in sorted((probe_dir / "ir_out").glob("*.ll")):
            text = candidate.read_text(encoding="utf-8", errors="replace")
            found = kernel_pat.findall(text)
            if found:
                raw = text
                shard_ir = candidate
                break
    if not found:
        raise RuntimeError("No k_vec_add_f32 definition found in ir_out shards")

    raw = re.sub(r'target datalayout = "[^"]*"', f'target datalayout = "{NVPTX_DATALAYOUT}"', raw)
    raw = re.sub(r'target triple = "[^"]*"', 'target triple = "nvptx64-nvidia-cuda"', raw)
    raw = re.sub(r"attributes (#\d+) = \{[^\n]+\}", r"attributes \1 = { nounwind }", raw)
    raw = re.sub(r" align 64 (#\d+)", r" \1", raw)
    raw = re.sub(r"^declare [^\n]*@__blood_gpu_[^\n]*\n", "", raw, flags=re.M)
    raw = re.sub(r"^define (?:hidden |dso_local )+", "define internal ", raw, flags=re.M)
    raw = re.sub(r"^define internal internal ", "define internal ", raw, flags=re.M)
    raw = re.sub(r"^declare [^\n]*@__blood_trap_[^\n]*\n", "", raw, flags=re.M)

    trap_stubs = (
        "define internal void @__blood_trap_integer_overflow(ptr %msg) alwaysinline nounwind {\n"
        "  call void @llvm.trap()\n"
        "  unreachable\n"
        "}\n"
        "define internal void @__blood_trap_arena_out_of_memory(ptr %msg) alwaysinline nounwind {\n"
        "  call void @llvm.trap()\n"
        "  unreachable\n"
        "}\n"
    )

    mangled, short_name, param_str = found[0]
    params = [item.strip() for item in param_str.split(",") if item.strip()]
    sig_params = []
    call_args = []
    for index, param in enumerate(params):
        param_type = param.split()[0]
        sig_params.append(f"{param_type} %param{index}")
        call_args.append(f"{param_type} %param{index}")

    wrapper = (
        f"define ptx_kernel void @{short_name}({', '.join(sig_params)}) {{\n"
        f"entry:\n"
        f"  %rc = call fastcc i8 @{mangled}({', '.join(call_args)})\n"
        f"  ret void\n"
        f"}}\n"
    )

    combined = (raw + "\n" + trap_stubs + "\n" + GPU_INTRINSICS_IR + "\n" + wrapper).encode("utf-8")
    llvm_bin = Path(r"D:\tools\llvm-21.1.8\bin")
    opt_ir = run_tool(
        [str(llvm_bin / "opt.exe"), "-passes=globaldce,always-inline,default<O3>,globaldce", "-S"],
        stdin_bytes=combined,
    )
    ptx_bytes = run_tool(
        [str(llvm_bin / "llc.exe"), "-march=nvptx64", "-mcpu=sm_86", "-O3"],
        stdin_bytes=opt_ir,
    )
    ptx_path = probe_dir / "vec_add.ptx"
    ptx_path.write_bytes(ptx_bytes)

    ptxas_exe = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\ptxas.exe")
    cubin_path = probe_dir / "vec_add.cubin"
    run_tool([str(ptxas_exe), "--gpu-name=sm_86", str(ptx_path), "-o", str(cubin_path)])
    print(
        f"SPIKE D NVPTX PASS: shard={shard_ir.name} entry={short_name} "
        f"ptx={len(ptx_bytes)} B cubin={cubin_path.stat().st_size} B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
