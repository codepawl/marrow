# Contributing to Marrow

Thanks for helping improve Marrow. We follow an **issues-first** workflow so contributors do not spend time on changes that conflict with active work or architecture constraints.

## Before opening a pull request

- **Open an issue first** for new operators, backends, CLI commands, serving endpoints, file format changes, or refactors. Wait for alignment on design and scope before writing code.
- **Small, focused bug fixes** with a clear reproduction and regression test can open a pull request directly without a prior issue.
- One pull request should solve one clear problem. Avoid unrelated reformatting or drive-by edits.

## Architecture invariants

All pull requests must preserve these repository boundaries (checked automatically by `tests/regression_guard.py`):

1. **Pure core sandbox:** `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, and `marrow_prof` must stay at `caps: []` with `0 unsafe`.
2. **Isolated FFI:** All C, CUDA, Metal, BLAS, Python, and host-system shims live strictly in opt-in packages (`marrow_cblas`, `marrow_cuda`, `marrow_metal`, `marrow_data`, `marrow_py`).
3. **No local paths or binaries:** Never commit machine paths, personal details, model weights, `.cubin` files, or compiled binaries.

## Local verification

Install the pinned Blood toolchain (`0.0.28`, matching `.github/workflows/ci.yml`), then run:

```sh
blood check --frozen --all-errors
blood test --frozen
python3 tests/regression_guard.py
```

If your pull request adds or removes a top-level `test` block, update the passing test count in `README.md` so `tests/regression_guard.py` stays green.

For CUDA or Metal changes, state clearly in the pull request description which hardware you tested on and which paths were only verified statically or on CPU.

## CI on fork pull requests

For security, GitHub Actions workflows on external fork pull requests require maintainer approval before running. A maintainer will review your diff and approve CI.

## Community expectations

Keep discussions direct, technical, and respectful. Report security bugs privately as described in [SECURITY.md](SECURITY.md).
