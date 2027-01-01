# Project Guidance: marrow

## Using a release or checkout

- Read [skill/SKILL.md](skill/SKILL.md) for task recipes, [the agent guide](docs/agent-quickstart.md) for JSON and MCP, and [skill/marrow.sig](skill/marrow.sig) for Blood APIs.
- In a release bundle, use the adjacent `build` directory first on PATH. Verify `marrow_run --version`, `marrow_run --info` and `marrow_run doctor --json` before choosing a device. Use `marrow_run` for native commands or `marrow` for projects with `marrow.json`.
- Run the [CPU smoke test](skill/SKILL.md#verify-the-setup-without-weights) in a fresh writable directory. Keep project data and checkpoints outside the installation.

## Editing the repository

- Keep the 8 highlighted pure core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, `marrow_prof`) along with `marrow_distributions`, `marrow_test`, and `marrow_cblas` in `workspace.blood` at `caps: []` with `0 unsafe`.
- Isolate all FFI packages (`marrow_cblas_sys`, `marrow_cuda`, `marrow_metal`, `marrow_cuda_nn`, `marrow_metal_nn`) outside root `workspace.blood`, and keep host capabilities and C ABI bridges in opt-in packages (`marrow_cpu_mt`, `marrow_data`, `marrow_dist`, `marrow_hub`, `marrow_serve`, `marrow_py`).
- On Windows, use Blood `0.0.30` with LLVM `21.1.8` on `PATH` and set `BLOOD_CC` to the matching `clang.exe`.
- Run Python scripts through `uv run --no-project` with UTF-8 stdout reconfiguration on Windows.
- Follow the locked contracts in `specs/README.md` (`specs/01..04`) and the phase gates in `ROADMAP.md`.
- Log experimental pivots, benchmark outcomes, and architectural decisions in `decisions.tsv` using `~/.agents/skills/decision-log/scripts/log.py`.
- Run your repo prose/lint checker on touched files before committing.
- Never use em dashes, en dashes, or semicolons in prose or docs.
- Keep cross-session handoff notes outside this repository.
- Ask An before creating a GitHub remote, pushing publicly, or spending cloud compute.
