"""Cross-OS static and invariant regression guard for marrow.

Runs purely on Python 3 stdlib with zero external dependencies so Linux,
macOS, and Windows CI catch recurring bug classes in under one second.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent

CORE_PACKAGES = [
    "marrow_core",
    "marrow_autograd",
    "marrow_distributions",
    "marrow_nn",
    "marrow_optim",
    "marrow_io",
    "marrow_tokenizer",
    "marrow_grammar",
    "marrow_cblas",
    "marrow_prof",
    "marrow_test",
]

OPT_IN_FFI = ["marrow_cblas_sys", "marrow_cuda", "marrow_metal", "marrow_cuda_nn", "marrow_metal_nn"]

SOURCE_EXTS = {".blood", ".c", ".m", ".cu", ".metal", ".py", ".md", ".yml", ".yaml", ".sh", ".ps1"}


def git_tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True)
    return [REPO_ROOT / line for line in out.splitlines() if line.strip()]


def check_core_sandbox() -> list[str]:
    errs: list[str] = []
    for pkg in CORE_PACKAGES:
        pkg_dir = REPO_ROOT / "pkg" / pkg
        manifest = (pkg_dir / "package.blood").read_text(encoding="utf-8")
        if "caps: []" not in manifest:
            errs.append(f"{pkg}/package.blood missing caps: []")
        for bfile in sorted(pkg_dir.glob("*.blood")):
            for line_number, line in enumerate(bfile.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("//", 1)[0]
                if re.search(r"\bunsafe\b", code):
                    errs.append(f"{bfile.relative_to(REPO_ROOT)}:{line_number} contains unsafe")
    return errs


def check_opt_in_isolation() -> list[str]:
    errs: list[str] = []
    ws = (REPO_ROOT / "workspace.blood").read_text(encoding="utf-8")
    for pkg in OPT_IN_FFI:
        if pkg in ws:
            errs.append(f"workspace.blood must not include opt-in package {pkg}")
    return errs


def check_manifest_versions() -> list[str]:
    errs: list[str] = []
    core_manifest = (REPO_ROOT / "pkg" / "marrow_core" / "package.blood").read_text(encoding="utf-8")
    version_match = re.search(r'version:\s*"([^"]+)"', core_manifest)
    if not version_match:
        return ["Could not read version from pkg/marrow_core/package.blood"]
    expected = version_match.group(1)
    for name in ("marrow_run", "marrow_hub"):
        source = (REPO_ROOT / "tools" / name / "main.blood").read_text(encoding="utf-8")
        if f'"{name} {expected}\\n"' not in source:
            errs.append(f"{name} --version must report {expected}")
    for base in ("pkg", "tools", "examples"):
        for mf in sorted((REPO_ROOT / base).rglob("package.blood")):
            rel = mf.relative_to(REPO_ROOT).as_posix()
            if "/kernels/" in rel or rel.endswith("kernels/package.blood"):
                continue
            text = mf.read_text(encoding="utf-8")
            mv = re.search(r'version:\s*"([^"]+)"', text)
            if not mv or mv.group(1) != expected:
                found = mv.group(1) if mv else "missing"
                errs.append(f"{rel} version={found}, expected={expected}")
    return errs


def check_paths_and_dashes() -> list[str]:
    errs: list[str] = []
    home_path = re.compile(r"(?i)(?:[a-z]:)?/+users/+[\w.-]+(?:/|$|[\s\x22'])")
    for path in git_tracked_files():
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.suffix in SOURCE_EXTS:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for line_number, line in enumerate(text.splitlines(), 1):
                if home_path.search(line.replace("\\", "/")):
                    errs.append(f"{rel}:{line_number} contains a personal home directory")
        if path.suffix == ".md" and not rel.startswith("literature/"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for line_number, line in enumerate(text.splitlines(), 1):
                if "\u2014" in line or "\u2013" in line:
                    errs.append(f"{rel}:{line_number} contains em/en dash")
    return errs


def check_cuda_smem_barriers() -> list[str]:
    """Ensure every CUDA kernel that reads sm[0]/smem[0]/shared[0] syncs before writing shared memory again."""
    errs: list[str] = []
    kernel_files = sorted((REPO_ROOT / "pkg/marrow_cuda/kernels").glob("*.cu"))
    read_pat = re.compile(r"\b(sm|smem|shared)\s*\[\s*0\s*\]")
    write_pat = re.compile(r"\b(sm|smem|shared)\s*\[[^\]]+\]\s*=")
    for kf in kernel_files:
        text = kf.read_text(encoding="utf-8")
        starts = [match.start() for match in re.finditer(r'(?:extern\s+"C"\s+)?__global__\s+void\s+', text)]
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < len(starts) else len(text)
            body = text[st:en]
            name_m = re.search(r"void\s+(\w+)\s*\(", body)
            kname = name_m.group(1) if name_m else f"kernel@{st}"
            lines = body.splitlines()
            saw_broadcast_read: set[str] = set()
            for lno, line in enumerate(lines, 1):
                code = line.split("//", 1)[0]
                if "__syncthreads()" in code:
                    saw_broadcast_read.clear()
                    continue
                wm = write_pat.search(code) if saw_broadcast_read else None
                if wm and wm.group(1) in saw_broadcast_read:
                    lhs = code.split("=", 1)[0]
                    if re.search(rf"\b{wm.group(1)}\s*\[", lhs):
                        errs.append(
                            f"{kf.relative_to(REPO_ROOT)}:{kname}+{lno} writes shared mem '{wm.group(1)}' after reading slot 0 without __syncthreads()"
                        )
                        saw_broadcast_read.discard(wm.group(1))
                if "=" in code:
                    rhs = code.split("=", 1)[1]
                    for rm in read_pat.finditer(rhs):
                        saw_broadcast_read.add(rm.group(1))
    # Also reject divergent __syncthreads() inside thread-dependent if/else branches across all CUDA kernels.
    for kf in sorted((REPO_ROOT / "pkg/marrow_cuda/kernels").glob("*.cu")):
        lines = kf.read_text(encoding="utf-8").splitlines()
        stack: list[tuple[int, int, str]] = []
        for lno, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            cond_m = re.search(r"\b(if\s*\([^)]*(?:active|tid|threadIdx|\br\s*[<>=!])|else)\b", code)
            if "__syncthreads()" in code and stack:
                errs.append(f"{kf.relative_to(REPO_ROOT)}:{lno} divergent __syncthreads() inside {stack[-1][2]} (line {stack[-1][1]})")
            opens = code.count("{")
            closes = code.count("}")
            for _ in range(closes):
                if stack and stack[-1][0] == len(stack):
                    stack.pop()
            if cond_m and opens > closes:
                stack.append((len(stack) + 1, lno, cond_m.group(0)))
    return errs


def check_gpu_shim_guards() -> list[str]:
    errs: list[str] = []
    cuda_shim = (REPO_ROOT / "pkg/marrow_cuda/cuda_shim.c").read_text(encoding="utf-8")
    for needle in ("g->dtype_mode >= 1", "CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT", "min_dim >= 64ULL", '#include "cuda_kv_decode.h"'):
        if needle not in cuda_shim:
            errs.append(f"pkg/marrow_cuda/cuda_shim.c missing guard: {needle}")

    metal_shim = (REPO_ROOT / "pkg/marrow_metal/metal_shim.m").read_text(encoding="utf-8")
    for needle in ("mm1.batchSize = bk", "min_dim >= 64ULL", '#include "metal_kv_decode.h"'):
        if needle not in metal_shim:
            errs.append(f"pkg/marrow_metal/metal_shim.m missing guard: {needle}")

    train_cu = (REPO_ROOT / "pkg/marrow_cuda/kernels/train_ops.cu").read_text(encoding="utf-8")
    for kernel_name in (
        "t_kv_rope_append_f32",
        "t_kv_rope_append_devpos_f32",
        "t_kv_gqa_sdpa_f32",
        "t_kv_gqa_sdpa_devpos_f32",
        "t_gemm_q8_f32",
        "t_gemm_q4_f32",
        "t_gemv_qkv_q4_f32",
        "t_gemv_swiglu_q4_f32",
    ):
        if kernel_name not in train_cu:
            errs.append(f"pkg/marrow_cuda/kernels/train_ops.cu missing kernel: {kernel_name}")

    cuda_kv = (REPO_ROOT / "pkg/marrow_cuda/cuda_kv_decode.h").read_text(encoding="utf-8")
    for needle in ("CUgraphExec", "cuGraphLaunch"):
        if needle not in cuda_kv:
            errs.append(f"pkg/marrow_cuda/cuda_kv_decode.h missing CUDAGraph decode guard: {needle}")

    metal_kv = (REPO_ROOT / "pkg/marrow_metal/metal_kv_decode.h").read_text(encoding="utf-8")
    for needle in ("simdgroup_float8x8", "mt_kv_prefill_q4", "mt_q4_dot16"):
        if needle not in metal_kv:
            errs.append(f"pkg/marrow_metal/metal_kv_decode.h missing Metal decode/prefill guard: {needle}")

    pt2_blood = (REPO_ROOT / "pkg/marrow_io/pt2.blood").read_text(encoding="utf-8")
    for needle in ("Pt2Program.inspect_only", "parse_zip_span_index"):
        if needle not in pt2_blood:
            errs.append(f"pkg/marrow_io/pt2.blood missing zero-copy pt2 guard: {needle}")

    dec_gen = (REPO_ROOT / "pkg/marrow_nn/decoder_generator.blood").read_text(encoding="utf-8")
    for needle in ("Sequential.pack_quantized_state", "DecoderGenerator.from_quantized_state"):
        if needle not in dec_gen:
            errs.append(f"pkg/marrow_nn/decoder_generator.blood missing quantized safetensors guard: {needle}")

    for adapter_rel in ("pkg/marrow_cuda_nn/decoder.blood", "pkg/marrow_metal_nn/decoder.blood"):
        adapter_txt = (REPO_ROOT / adapter_rel).read_text(encoding="utf-8")
        if "pub layer DecoderInfer" not in adapter_txt:
            errs.append(f"{adapter_rel} missing pub layer DecoderInfer")

    metal_runner = (REPO_ROOT / "pkg/marrow_metal/metal_graph_runner.blood").read_text(encoding="utf-8")
    if "sh.rank <= 4u8" not in metal_runner or "sh.rank == 2u8" in metal_runner:
        errs.append("metal_graph_runner.blood must use sh.rank <= 4u8 for FP16 weight upload")

    for runner_rel in (
        "pkg/marrow_cuda/cuda_graph_runner.blood",
        "pkg/marrow_metal/metal_graph_runner.blood",
    ):
        txt = (REPO_ROOT / runner_rel).read_text(encoding="utf-8")
        if "in_off == marrow_io.PT2_NO_SLOT" not in txt:
            errs.append(f"{runner_rel} missing PT2_NO_SLOT guard before offset math")
        if "safe_alias" not in txt:
            errs.append(f"{runner_rel} missing safe_alias Conv+BN folding guard")
    return errs


def check_ci_workflows() -> list[str]:
    errs: list[str] = []
    lock = (REPO_ROOT / "package.lock").read_text(encoding="utf-8")
    refs = set(re.findall(r'url: "https://github\.com/anomalyco/blood\.git"[^}]*?ref: "refs/tags/v(\d+\.\d+\.\d+)"', lock))
    if len(refs) != 1:
        return [f"expected one official Blood version in package.lock, found {sorted(refs)}"]
    version = refs.pop()
    for wf in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
        txt = (REPO_ROOT / wf).read_text(encoding="utf-8")
        pin = re.search(r'BLOOD_VERSION:\s*["\']?([\d.]+)', txt)
        if not pin or pin[1] != version:
            errs.append(f"{wf} must use Blood {version} from package.lock")
        if "blood-v${BLOOD_VERSION}-" in txt or "blood-v$env:BLOOD_VERSION-" in txt:
            errs.append(f"{wf} uses obsolete blood-v<ver>- asset prefix")
        if "blood-${BLOOD_VERSION}-" not in txt or "blood-$env:BLOOD_VERSION-" not in txt:
            errs.append(f"{wf} missing valid blood-<ver>- release asset prefix")
        if not re.search(r"\bubuntu-24\.04\b", txt) or "tests/linux_binary_compat.sh" not in txt:
            errs.append(f"{wf} must build for Ubuntu 24.04 and test the Linux binary")
        if "tests/windows_cuda_build.py --download-nvcc" not in txt:
            errs.append(f"{wf} must compile CUDA kernels with spaces in the Windows temp path")
        if "regression_guard.py" not in txt:
            errs.append(f"{wf} must run tests/regression_guard.py")
        for entry in ("marrow_hub_bin.main", "tests/hub_cli.py", "tests/ddp_processes.py",
                      "tests/hybrid25_consumer.py", "tests/train_cli_regression.py"):
            if entry not in txt:
                errs.append(f"{wf} must include {entry}")
        if "blood pkg fetch" not in txt:
            errs.append(f"{wf} must run blood pkg fetch before blood check on fresh machines")
    for path in git_tracked_files():
        if path.suffix != ".py" or path.relative_to(REPO_ROOT).parts[0] not in ("tools", "tests"):
            continue
        for found in set(re.findall(r"blood-(\d+\.\d+\.\d+)\b", path.read_text(encoding="utf-8"))):
            if found != version:
                errs.append(f"{path.name} selects Blood {found}, expected {version}")
    return errs


def check_docs_and_benchmark_consistency() -> list[str]:
    errs: list[str] = []
    # 1. README.md ## Benchmarks tables must have a Precision column and never mix precision tags on one row.
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    bench_match = re.search(r"## Benchmarks\b(.*?)(?=\n## |\Z)", readme_text, re.S)
    if not bench_match:
        errs.append("README.md missing ## Benchmarks section")
    else:
        bench_section = bench_match.group(1)
        prec_tag_pat = re.compile(r"\((?:TF32|F32|FP16|AMP(?:\s+FP16)?)\)")
        lines = bench_section.splitlines()
        in_table = False
        header_cols: list[str] = []
        for lno, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                if not in_table:
                    in_table = True
                    header_cols = [cell.lower() for cell in cells]
                    if "precision" not in header_cols:
                        errs.append(f"README.md ## Benchmarks table near +{lno} missing explicit Precision column")
                elif all(set(cell) <= set("-: ") for cell in cells):
                    continue
                else:
                    tags = set(prec_tag_pat.findall(stripped))
                    if len(tags) > 1:
                        errs.append(f"README.md ## Benchmarks row mixes precision annotations {sorted(tags)}: {stripped}")
            else:
                in_table = False
                header_cols = []

    # 2. README.md core test count must match actual #[test] count across root workspace.blood packages.
    ws_text = (REPO_ROOT / "workspace.blood").read_text(encoding="utf-8")
    ws_pkgs = re.findall(r'"((?:pkg|tools|examples)/[^"]+)"', ws_text)
    actual_tests = 0
    for rel_pkg in ws_pkgs:
        pkg_dir = REPO_ROOT / rel_pkg
        for bfile in sorted(pkg_dir.glob("*.blood")):
            actual_tests += len(re.findall(r"^\s*(?:#\[test\]|test\s+)", bfile.read_text(encoding="utf-8"), re.M))
    rm_test_match = re.search(r"prints `(\d+)` passing tests", readme_text)
    if not rm_test_match:
        errs.append("README.md Quickstart missing passing test count (`prints `<N>` passing tests`)")
    elif int(rm_test_match.group(1)) != actual_tests:
        errs.append(f"README.md states {rm_test_match.group(1)} passing tests, actual workspace count is {actual_tests}")

    # 3. docs/benchmarks.md must not carry stale CPU-only training caveat when PC JSON has pytorch_cuda_train_f32.
    docs_bench = (REPO_ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    pc_json_path = REPO_ROOT / "results" / "competitor-benchmarks-pc.json"
    if pc_json_path.is_file():
        pc_txt = pc_json_path.read_text(encoding="utf-8")
        if "pytorch_cuda_train_f32" in pc_txt and "compares RTX 3060 against CPU" in docs_bench:
            errs.append("docs/benchmarks.md still contains stale 'compares RTX 3060 against CPU' caveat")

    # 4. results/competitor-benchmarks-macos.json must not contain used_cuda_graph.
    mac_json_path = REPO_ROOT / "results" / "competitor-benchmarks-macos.json"
    if mac_json_path.is_file():
        mac_data = json.loads(mac_json_path.read_text(encoding="utf-8"))
        mac_txt = json.dumps(mac_data)
        if '"used_cuda_graph"' in mac_txt:
            errs.append("results/competitor-benchmarks-macos.json must use used_static_graph, not used_cuda_graph")

    # 5. GPU KV-cache decode and quantized decode receipts must exist and pass parity/leak gates.
    for kv_receipt in ("gpu-kv-decode-pc.json", "gpu-kv-decode-macos.json"):
        kv_path = REPO_ROOT / "results" / kv_receipt
        if not kv_path.is_file():
            errs.append(f"missing receipt results/{kv_receipt}")
        else:
            kv_data = json.loads(kv_path.read_text(encoding="utf-8"))
            if "live_allocs=0" not in str(kv_data.get("verify_cpu_and_leak", "")):
                errs.append(f"results/{kv_receipt} missing live_allocs=0 verification")
            if not kv_data.get("pytorch_parity", {}).get("tokens_exact", False):
                errs.append(f"results/{kv_receipt} failed pytorch_parity.tokens_exact")
    for quant_receipt in ("quant-decode-pc.json", "quant-decode-macos.json"):
        q_path = REPO_ROOT / "results" / quant_receipt
        if not q_path.is_file():
            errs.append(f"missing receipt results/{quant_receipt}")
        else:
            q_data = json.loads(q_path.read_text(encoding="utf-8"))
            decode_par = q_data.get("decode_parity", {})
            if float(decode_par.get("i8_cos_vs_f32", 0.0)) < 0.999 or float(decode_par.get("i4_cos_vs_f32", 0.0)) < 0.98:
                errs.append(f"results/{quant_receipt} quantized cosine similarity below gate")
    for name in ("marrow_startup_qwen35_pc.json", "marrow_startup_qwen35_hdd.json",
                 "marrow_startup_qwen35_hdd_v2.json"):
        startup = REPO_ROOT / "results" / name
        if startup.is_file():
            report = json.loads(startup.read_text(encoding="utf-8"))
            errors = check_startup_results(report, readme_text, hdd_file=name if "_hdd" in name else "")
            errs.extend(f"{name}: {error}" for error in errors)
        else:
            errs.append(f"missing {name}")
    errs.extend(check_stream_results(readme_text))
    return errs


def check_stream_results(readme: str) -> list[str]:
    """Recompute the CLI numbers from captured stdout, including coalesced writes."""
    errors = []
    for suffix, count, pairs, repeats in (("", 12, 1, 3), ("128", 128, 3, 1), ("128_ice", 128, 1, 1)):
        name = f"results/marrow_stream_qwen35_hdd{suffix}.json"
        if not (REPO_ROOT / name).is_file():
            errors.append(f"missing {name}")
            continue
        report = json.loads((REPO_ROOT / name).read_text(encoding="utf-8"))
        errors.extend(f"{name}: {e}" for e in verify_stream(report, readme, name, count, pairs, repeats))
    return errors


def verify_stream(report, readme, name, count, pairs, repeats):
    rows = report["runs"]
    pieces = report["pieces"]
    engines = ("llama.cpp", "Marrow")
    order = [(e, p, i) for p in range(1, pairs + 1)
             for e in (engines if p % 2 else reversed(engines)) for i in range(repeats + 1)]
    if not report["pieces_matched"] or len(rows) != len(order) or len(pieces) != count:
        return ["Incomplete CLI comparison"]
    if count == 128:
        if (report["count"], report["pairs"], report["repeats"]) != (count, pairs, repeats):
            return ["Wrong CLI sample counts"]
        for exe in ("marrow_run.exe", "llama-completion.exe", "llama.dll", "ggml-cuda.dll"):
            if not re.fullmatch("[0-9a-f]{64}", report["binaries"].get(exe, "")):
                return ["Missing benchmark binary hash"]
    for row, (engine, pair, repeat) in zip(rows, order):
        if row["engine"] != engine or row["phase"] != ("repeat" if repeat else "first"):
            return ["Unexpected CLI engine or repeat order"]
        output = ""
        times = []
        prev = 0
        for ms, chunk in row["stdout"]:
            if not prev <= ms <= row["exit_ms"]:
                return ["Out-of-order CLI output"]
            prev = ms
            output += chunk.replace("\r", "")
            while len(times) < count and output.startswith("".join(pieces[:len(times) + 1])):
                times.append(ms)
        if output.rstrip("\n") != "".join(pieces) or len(times) != count or times != row["piece_ms"]:
            return ["CLI output pieces disagree with the recorded stream"]
        if not (0 < times[0] == row["first_ms"] <= row["final_ms"] == times[-1] <= row["exit_ms"]):
            return ["CLI timing does not match stdout"]
        if count == 128:
            if (row["pair"], row["repeat"]) != (pair, repeat) or report["prompt"] not in row["command"]:
                return ["Unexpected CLI prompt or pair"]
            if row["milestones_ms"] != {str(k): times[k - 1] for k in (1, 12, 32, 64, 128)}:
                return ["Invalid CLI milestones"]
            samples = row["disk_read_samples"]
            if not samples or (not repeat and row["volume_io"]["read_bytes"] <= 0):
                return ["Missing CLI drive counters"]
            if any(a[0] > b[0] or a[1] > b[1] for a, b in zip(samples, samples[1:])):
                return ["Out-of-order drive samples"]
    first = [r for r in rows if r["phase"] == "first"]
    if count == 12:
        values = [r["final_ms"] for r in first] + [r["final_ms"] - r["first_ms"] for r in first]
    else:
        values = [statistics.median(r["piece_ms"][k - 1] for r in first if r["engine"] == engine)
                  for k in (1, 128) for engine in engines]
    line = next((s for s in readme.splitlines() if name in s), "")
    if re.findall(r"\d+\.\d+ s", line) != [f"{v / 1000:.2f} s" for v in values]:
        return ["README.md timing mismatch for the streamed CLI comparison"]
    return []


def check_startup_results(report: dict, readme: str, hdd_file: str = "") -> list[str]:
    """Verify paired samples and use the matching timer for each README comparison."""
    errors = []
    rows = report["runs"]
    n = report["repeats"]
    if not report["same_runner"] or n != 3 or len(rows) != 4 * n:
        return ["MRW1 comparison needs three complete paired trials with one runner"]
    expected = rows[0]["token_ids"]
    if len(expected) != report["max_tokens"] or any(
        r["token_ids"] != expected or not r["exact_match"] for r in rows
    ):
        errors.append("MRW1 benchmark token IDs disagree")
    fields = ("load_ms", "wall_ms", "prefill_ms", "decode_ms", "first_token_ms", "generation_ms")
    quoted = ("load_ms", "wall_ms")
    if hdd_file:
        fields += ("phase_sum_ms",)
        quoted = ("generation_ms",)
        for row in rows:
            total = round(sum(row[k] for k in ("load_ms", "prefill_ms", "decode_ms")), 3)
            if total != row["phase_sum_ms"] or not 0 < total <= row["generation_ms"] <= row["wall_ms"]:
                return ["Invalid HDD phase sum or final token time"]
            if row["phase"] == "first" and row["volume_io"]["read_bytes"] <= 0:
                return ["Missing disk reads for a fresh HDD copy"]
    for phase, label in (("first", "Fresh copy"), ("repeat", "Immediate rerun")):
        values = []
        for field in fields:
            for case, fmt in (("baseline", "gguf"), ("candidate", "mrw1")):
                samples = [r for r in rows if r["phase"] == phase and r["case"] == case and r["format"] == fmt]
                if sorted(r["pair"] for r in samples) != list(range(n)):
                    return [f"Incomplete MRW1 benchmark group {phase} {case}"]
                measured = round(statistics.median(r[field] for r in samples), 3)
                if measured != report["median_ms"][f"{case}_{phase}"][field]:
                    errors.append(f"Stale MRW1 median for {phase} {case} {field}")
                if field in quoted:
                    values.append(f"{measured / 1000:.2f} s")
        if hdd_file and phase == "repeat":
            continue
        marker = f"results/{hdd_file}" if hdd_file else f"| {label} |"
        line = next((r for r in readme.splitlines() if marker in r), "")
        if re.findall(r"\d+\.\d+ s", line) != values:
            errors.append(f"README.md {label} timings disagree with the paired MRW1 samples")
    return errors


def check_recipe_signatures() -> list[str]:
    """The shortened API reference must preserve the fallible calls used by examples."""
    reference = (REPO_ROOT / "skill/marrow.sig").read_text(encoding="utf-8")
    errors = []
    for name, path in [
        ("ModelCtx.trainable_params", "pkg/marrow_nn/graph_builder.blood"),
        ("write_safetensors", "pkg/marrow_io/safetensors.blood"),
        ("read_gguf_all_tensors_f32", "pkg/marrow_io/gguf_adapter.blood"),
        ("read_npy_f32", "pkg/marrow_io/npy.blood"),
        ("write_npy_f32", "pkg/marrow_io/npy.blood"),
        ("read_npy_tensor", "pkg/marrow_io/npy.blood"),
        ("write_npy_tensor", "pkg/marrow_io/npy.blood"),
    ]:
        source = (REPO_ROOT / path).read_text(encoding="utf-8")
        signature = next((line for line in source.splitlines() if line.startswith(f"pub fn {name}(")), "")
        entry = next((line for line in reference.splitlines() if line.startswith(f"fn {name}(")), "")
        if not signature or not entry or ("fails {" in signature) != ("fails { MarrowError }" in entry):
            errors.append(f"skill/marrow.sig must match the failure contract for {name} in {path}")
    return errors


def check_marrow_sig_coverage() -> list[str]:
    """Ensure skill/marrow.sig documents every public ag_* op and key runtime entrypoints."""
    sig_text = (REPO_ROOT / "skill/marrow.sig").read_text(encoding="utf-8")
    errors: list[str] = []
    ag_ops: set[str] = set()
    for bfile in sorted((REPO_ROOT / "pkg/marrow_autograd").glob("*.blood")):
        ag_ops.update(re.findall(r"^pub fn (ag_[a-z0-9_]+)\(", bfile.read_text(encoding="utf-8"), re.M))
    missing_ops = sorted(op for op in ag_ops if not re.search(rf"\b{re.escape(op)}\b", sig_text))
    if missing_ops:
        errors.append(f"skill/marrow.sig missing {len(missing_ops)} ag_* ops: {', '.join(missing_ops)}")
    required_symbols = (
        "empty_device_cache",
        "AdamW8bit",
        "CudaTrainGraph",
        "ag_sdpa_window",
        "ag_causal_conv1d",
        "ag_gated_delta_rule_ext",
        "ag_momentum_delta_rule_ext",
        "ag_sparse_bank_gdn",
        "Context.dev_sdpa_window",
        "gemm_bf16_weights_mt",
        "quant_gemm_q4_q8_mt",
        "declared_tool_call",
        "generation_error",
        "OnnxDeviceSession.update_inputs",
    )
    for sym in required_symbols:
        if sym not in sig_text:
            errors.append(f"skill/marrow.sig missing required symbol: {sym}")
    return errors


def main() -> int:
    checks = [
        ("recipe_signatures", check_recipe_signatures),
        ("marrow_sig_coverage", check_marrow_sig_coverage),
        ("core_sandbox", check_core_sandbox),
        ("opt_in_ffi_isolation", check_opt_in_isolation),
        ("manifest_versions", check_manifest_versions),
        ("paths_and_dashes", check_paths_and_dashes),
        ("cuda_smem_barriers", check_cuda_smem_barriers),
        ("gpu_shim_guards", check_gpu_shim_guards),
        ("ci_workflows", check_ci_workflows),
        ("docs_and_benchmark_consistency", check_docs_and_benchmark_consistency),
    ]
    failed = 0
    for name, check_function in checks:
        errs = check_function()
        if errs:
            print(f"[FAIL] {name}")
            for error_message in errs:
                print(f"  - {error_message}")
            failed += 1
        else:
            print(f"[PASS] {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
