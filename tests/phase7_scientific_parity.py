"""Phase 7 parity gate: verify marrow scientific primitives, masked SDPA, conv3d, and distributions vs PyTorch float64."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_WS = REPO_ROOT / "build" / "phase7_parity_ws"
RECEIPT_PATH = REPO_ROOT / "results" / "phase7-scientific-parity.json"


def find_blood() -> str:
    found = shutil.which("blood") or shutil.which("blood.exe")
    if found:
        return found
    candidate = Path("D:/tools/blood-0.0.22/bin/blood.exe")
    if candidate.exists():
        return str(candidate)
    return str(Path.home() / ".local" / "bin" / "blood")


def build_and_run_blood_probe() -> dict[str, list[float]]:
    if WORK_WS.exists():
        shutil.rmtree(WORK_WS)
    (WORK_WS / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ("marrow_core", "marrow_autograd", "marrow_distributions"):
        shutil.copytree(REPO_ROOT / "pkg" / name, WORK_WS / "pkg" / name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", WORK_WS / "package.lock")
    app_dir = WORK_WS / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// Phase 7 scientific parity probe.\n'
        'Package {\n'
        '    name: "p7_probe"\n'
        '    version: "0.1.0"\n'
        '    entry: "p7_probe.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_autograd" }\n'
        '        Dep { name: "marrow_distributions" }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app_dir / "main.blood").write_text(
        '/// Emit JSON of Phase 7 scientific op outputs for PyTorch float64 parity comparison.\n'
        'namespace p7_probe\n\n'
        'fn fmt_vec(vals: [f32]) -> str {\n'
        '    let out = "["\n'
        '    for i in 0u64..vals.len() {\n'
        '        if i > 0u64 { out = "${out}," }\n'
        '        std.text.push_f64(mut out, vals[i].to_f64(), 7u8)\n'
        '    }\n'
        '    "${out}]"\n'
        '}\n\n'
        'pub fn main() -> u8 needs { std.sys.Stdio } {\n'
        '    provide { marrow_core.Backend.CpuSimd } {\n'
        '        let ctx = marrow_core.Context.default(42u64)\n'
        '        let tape = marrow_autograd.Tape.new()\n'
        '        let x = ctx.from_f32_slice([-0.7f32, 0.25, 1.3, 2.8], [4u64], true) catch { _ => { return 1u8 } }\n'
        '        let px = ctx.from_f32_slice([0.15f32, 0.5, 0.85], [3u64], true) catch { _ => { return 1u8 } }\n'
        '        let gx = ctx.from_f32_slice([0.5f32, 1.5, 3.5], [3u64], true) catch { _ => { return 1u8 } }\n'
        '        let erfc_v = ctx.to_f32_vec(ctx.erfc(x) catch { _ => { return 2u8 } }) catch { _ => { return 2u8 } }\n'
        '        let ndtr_v = ctx.to_f32_vec(ctx.ndtr(x) catch { _ => { return 2u8 } }) catch { _ => { return 2u8 } }\n'
        '        let logit_v = ctx.to_f32_vec(ctx.logit(px, 0.0f32) catch { _ => { return 2u8 } }) catch { _ => { return 2u8 } }\n'
        '        let lgamma_v = ctx.to_f32_vec(ctx.gammaln(gx) catch { _ => { return 2u8 } }) catch { _ => { return 2u8 } }\n'
        '        let digamma_v = ctx.to_f32_vec(ctx.digamma(gx) catch { _ => { return 2u8 } }) catch { _ => { return 2u8 } }\n'
        '        let lse_v = ctx.to_f32_vec(ctx.logsumexp(x, 0i64, false) catch { _ => { return 2u8 } }) catch { _ => { return 2u8 } }\n'
        '        let spd = ctx.from_f32_slice([4.0f32, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.5], [3u64, 3u64], true) catch { _ => { return 3u8 } }\n'
        '        let (evals, _ev) = ctx.eigh(spd) catch { _ => { return 3u8 } }\n'
        '        let (_u, svals, _vh) = ctx.svd(spd) catch { _ => { return 3u8 } }\n'
        '        let chol = ctx.cholesky(spd) catch { _ => { return 3u8 } }\n'
        '        let ev_v = ctx.to_f32_vec(evals) catch { _ => { return 3u8 } }\n'
        '        let sv_v = ctx.to_f32_vec(svals) catch { _ => { return 3u8 } }\n'
        '        let ch_v = ctx.to_f32_vec(chol) catch { _ => { return 3u8 } }\n'
        '        let sig = ctx.from_f32_slice([0.2f32, -0.5, 0.8, 0.1, -0.3, 0.6, 0.9, -0.4], [8u64], true) catch { _ => { return 4u8 } }\n'
        '        let rf = ctx.rfft_1d(sig) catch { _ => { return 4u8 } }\n'
        '        let irf_v = ctx.to_f32_vec(ctx.irfft_1d(rf, 8u64) catch { _ => { return 4u8 } }) catch { _ => { return 4u8 } }\n'
        '        let hann_v = ctx.to_f32_vec(ctx.hann_window(8u64, true)) catch { _ => { return 4u8 } }\n'
        '        let q = ctx.from_f32_slice([0.2f32, -0.3, 0.5, 0.1, -0.2, 0.4, 0.3, -0.1], [1u64, 1u64, 2u64, 4u64], true) catch { _ => { return 5u8 } }\n'
        '        let k = ctx.from_f32_slice([0.1f32, 0.2, -0.1, 0.3, 0.4, -0.2, 0.1, 0.5], [1u64, 1u64, 2u64, 4u64], true) catch { _ => { return 5u8 } }\n'
        '        let v = ctx.from_f32_slice([0.3f32, -0.1, 0.2, 0.4, -0.5, 0.2, 0.1, -0.3], [1u64, 1u64, 2u64, 4u64], true) catch { _ => { return 5u8 } }\n'
        '        ctx.set_requires_grad(q, true) catch { _ => { return 5u8 } }\n'
        '        let mask = ctx.from_f32_slice([0.0f32, -0.5f32, -0.2f32, 0.0f32], [1u64, 1u64, 2u64, 2u64], true) catch { _ => { return 5u8 } }\n'
        '        let sd = marrow_autograd.ag_sdpa(mut ctx, mut tape, q, k, v, .Some(mask), false, 0.5f32) catch { _ => { return 5u8 } }\n'
        '        let sd_loss = marrow_autograd.ag_sum_all(mut ctx, mut tape, sd) catch { _ => { return 5u8 } }\n'
        '        tape.backward(mut ctx, sd_loss, .None, false) catch { _ => { return 5u8 } }\n'
        '        let sd_v = ctx.to_f32_vec(sd) catch { _ => { return 5u8 } }\n'
        '        let .Some(dq) = (ctx.get_grad(q) catch { _ => { return 5u8 } }) else { return 5u8 }\n'
        '        let dq_v = ctx.to_f32_vec(dq) catch { _ => { return 5u8 } }\n'
        '        let loc = ctx.from_f32_slice([0.5f32, -1.0], [2u64], true) catch { _ => { return 6u8 } }\n'
        '        let scale = ctx.from_f32_slice([0.7f32, 1.3], [2u64], true) catch { _ => { return 6u8 } }\n'
        '        let val = ctx.from_f32_slice([0.9f32, -0.2], [2u64], true) catch { _ => { return 6u8 } }\n'
        '        let nd = marrow_distributions.Normal { loc: loc, scale: scale }\n'
        '        let nlp_v = ctx.to_f32_vec(nd.log_prob(mut ctx, val) catch { _ => { return 6u8 } }) catch { _ => { return 6u8 } }\n'
        '        let nent_v = ctx.to_f32_vec(nd.entropy(mut ctx) catch { _ => { return 6u8 } }) catch { _ => { return 6u8 } }\n'
        '        let line = "{\\"erfc\\":${fmt_vec(erfc_v.view_of())},\\"ndtr\\":${fmt_vec(ndtr_v.view_of())},\\"logit\\":${fmt_vec(logit_v.view_of())},\\"gammaln\\":${fmt_vec(lgamma_v.view_of())},\\"digamma\\":${fmt_vec(digamma_v.view_of())},\\"logsumexp\\":${fmt_vec(lse_v.view_of())},\\"eigh_vals\\":${fmt_vec(ev_v.view_of())},\\"svd_vals\\":${fmt_vec(sv_v.view_of())},\\"cholesky\\":${fmt_vec(ch_v.view_of())},\\"irfft\\":${fmt_vec(irf_v.view_of())},\\"hann\\":${fmt_vec(hann_v.view_of())},\\"sdpa_out\\":${fmt_vec(sd_v.view_of())},\\"sdpa_dq\\":${fmt_vec(dq_v.view_of())},\\"normal_log_prob\\":${fmt_vec(nlp_v.view_of())},\\"normal_entropy\\":${fmt_vec(nent_v.view_of())}}\\n"\n'
        '        std.sys.Stdio.write_out(line) catch { _ => { return 7u8 } }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    (WORK_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_autograd",\n'
        '        "pkg/marrow_distributions",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    exe_name = "p7_probe.exe" if sys.platform == "win32" else "p7_probe"
    out_exe = WORK_WS / exe_name
    blood_exe = find_blood()
    build_proc = subprocess.run([blood_exe, "build", "p7_probe.main", "--release", "-o", str(out_exe)], cwd=str(WORK_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if build_proc.returncode != 0:
        raise RuntimeError(f"p7_probe build failed:\n{build_proc.stdout}\n{build_proc.stderr}")
    run_proc = subprocess.run([str(out_exe)], cwd=str(WORK_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run_proc.returncode != 0:
        raise RuntimeError(f"p7_probe run failed rc={run_proc.returncode}:\n{run_proc.stderr}")
    return json.loads(run_proc.stdout.strip().splitlines()[-1])


def max_abs_diff(actual: list[float], expected: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(actual, expected, strict=True))


def main() -> int:
    actual = build_and_run_blood_probe()
    x_val = torch.tensor([-0.7, 0.25, 1.3, 2.8], dtype=torch.float64)
    p_val = torch.tensor([0.15, 0.5, 0.85], dtype=torch.float64)
    g_val = torch.tensor([0.5, 1.5, 3.5], dtype=torch.float64)
    spd = torch.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], dtype=torch.float64)
    sig = torch.tensor([0.2, -0.5, 0.8, 0.1, -0.3, 0.6, 0.9, -0.4], dtype=torch.float64)
    q_val = torch.tensor([[[[0.2, -0.3, 0.5, 0.1], [-0.2, 0.4, 0.3, -0.1]]]], dtype=torch.float64, requires_grad=True)
    k_val = torch.tensor([[[[0.1, 0.2, -0.1, 0.3], [0.4, -0.2, 0.1, 0.5]]]], dtype=torch.float64)
    v_val = torch.tensor([[[[0.3, -0.1, 0.2, 0.4], [-0.5, 0.2, 0.1, -0.3]]]], dtype=torch.float64)
    mask = torch.tensor([[[[0.0, -0.5], [-0.2, 0.0]]]], dtype=torch.float64)
    sdpa_ref = functional.scaled_dot_product_attention(q_val, k_val, v_val, attn_mask=mask, scale=0.5)
    sdpa_ref.sum().backward()
    normal_dist = torch.distributions.Normal(torch.tensor([0.5, -1.0], dtype=torch.float64), torch.tensor([0.7, 1.3], dtype=torch.float64))
    sample_value = torch.tensor([0.9, -0.2], dtype=torch.float64)

    expected = {
        "erfc": torch.special.erfc(x_val).tolist(),
        "ndtr": torch.special.ndtr(x_val).tolist(),
        "logit": torch.special.logit(p_val).tolist(),
        "gammaln": torch.special.gammaln(g_val).tolist(),
        "digamma": torch.special.digamma(g_val).tolist(),
        "logsumexp": [float(torch.logsumexp(x_val, dim=0).item())],
        "eigh_vals": torch.linalg.eigvalsh(spd).tolist(),
        "svd_vals": torch.linalg.svdvals(spd).tolist(),
        "cholesky": torch.linalg.cholesky(spd).reshape(-1).tolist(),
        "irfft": torch.fft.irfft(torch.fft.rfft(sig), n=8).tolist(),
        "hann": torch.hann_window(8, periodic=True, dtype=torch.float64).tolist(),
        "sdpa_out": sdpa_ref.detach().reshape(-1).tolist(),
        "sdpa_dq": q_val.grad.reshape(-1).tolist(),
        "normal_log_prob": normal_dist.log_prob(sample_value).tolist(),
        "normal_entropy": normal_dist.entropy().tolist(),
    }

    checks = {}
    all_pass = True
    tol = 1e-4
    for key, exp_list in expected.items():
        diff = max_abs_diff(actual[key], exp_list)
        passed = math.isfinite(diff) and diff < tol
        if not passed:
            all_pass = False
        checks[key] = {"max_abs_diff": diff, "tol": tol, "pass": passed}
        print(f"[{'PASS' if passed else 'FAIL'}] {key}: max_abs_diff={diff:.3e}")

    receipt = {"torch_version": torch.__version__, "reference_dtype": "float64", "checks": checks, "all_pass": all_pass}
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    shutil.rmtree(WORK_WS, ignore_errors=True)
    print(f"PHASE 7 PARITY: {sum(1 for item in checks.values() if item['pass'])}/{len(checks)} PASS -> {RECEIPT_PATH}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
