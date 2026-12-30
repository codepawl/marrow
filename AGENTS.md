# Project Guidance: marrow

## Using a release or checkout

- Read [skill/SKILL.md](skill/SKILL.md) for task recipes, [the agent guide](docs/agent-quickstart.md) for JSON and MCP, and [skill/marrow.sig](skill/marrow.sig) for Blood APIs.
- In a release bundle, use the adjacent `build` directory first on PATH. Verify `marrow_run --version`, `marrow_run --info` and `marrow_run doctor --json` before choosing a device. Use `marrow_run` for native commands or `marrow` for projects with `marrow.json`.
- Run the [CPU smoke test](skill/SKILL.md#verify-the-setup-without-weights) in a fresh writable directory. Keep project data and checkpoints outside the installation.

## Editing the repository

- Keep `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, and `marrow_tokenizer` at `caps: []` with `0 unsafe`.
- Isolate all FFI and host capabilities in opt-in packages (`marrow_cblas`, `marrow_cuda`, `marrow_metal`, `marrow_data`, `marrow_py`).
- On Windows, use Blood `0.0.28` with LLVM `21.1.8` on `PATH` and set `BLOOD_CC` to the matching `clang.exe`.
- Run Python scripts through `uv run --no-project` with UTF-8 stdout reconfiguration on Windows.
- Follow the locked contracts in `specs/README.md` (`specs/01..04`) and the phase gates in `ROADMAP.md`.
- Log experimental pivots, benchmark outcomes, and architectural decisions in `decisions.tsv` using `~/.agents/skills/decision-log/scripts/log.py`.
- Run your repo prose/lint checker on touched files before committing.
- Never use em dashes or en dashes in prose or docs.
- Keep cross-session handoff notes outside this repository.
- Ask An before creating a GitHub remote, pushing publicly, or spending cloud compute.
