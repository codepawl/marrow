# Contributing to marrow

Issues come first here so nobody wastes time building something that conflicts with active work.

## Issue triage

- Bug reports missing a minimal reproduction or `marrow_run doctor --json` get labeled `needs-repro` until the details are added.
- Open a PR for a new feature, backend path, format change, or refactor only after the linked issue carries the `accepted` label.
- Performance regressions and benchmark disputes require raw JSON timing output, hardware details, and a parity check against the same model and precision.

## Pull requests

- Open an issue first for new operators, backends, CLI commands, serving endpoints, file format changes, or refactors.
- Small bug fixes with a reproduction and regression test can go straight to a PR.
- Keep each PR focused on one change without unrelated formatting edits.

## Architecture rules

`tests/regression_guard.py` enforces these boundaries:

1. Pure core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, `marrow_prof`, `marrow_distributions`, `marrow_test`, `marrow_cblas`) stay at `caps: []` with zero `unsafe`.
2. C, CUDA, Metal, BLAS, Python, and host-system shims stay inside opt-in packages outside root `workspace.blood`.
3. Never commit local paths, personal details, model weights, `.cubin` files, or compiled binaries.

## Local checks

With Blood `0.0.30` (matching `.github/workflows/ci.yml`):

```sh
blood check --frozen --all-errors
blood test --frozen
python3 tests/regression_guard.py
```

If a PR adds or removes a top-level `test` block, update the test count in `README.md`. For CUDA or Metal edits, note in the PR which GPU you actually ran and which paths were only checked on CPU.

## Fork CI and security

GitHub Actions on external fork PRs wait for maintainer approval before running. Report security bugs privately per [SECURITY.md](SECURITY.md).
