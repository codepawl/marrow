# Security Policy

## Supported versions

Security fixes are applied to the `main` branch and shipped in the next `0.3.x` release.

| Version | Supported |
| --- | --- |
| `main` / latest `0.3.x` | Yes |
| `< 0.3.0` | No |

## Reporting a vulnerability

Do **not** open a public GitHub issue for an unpatched security vulnerability.

Instead, report it privately using one of these channels:

1. **GitHub Private Vulnerability Reporting (preferred):** open a draft advisory at `https://github.com/codepawl/marrow/security/advisories/new`.
2. **Email:** send details and reproduction steps to `an@codepawl.com` with the subject `[marrow security]`.

Please include a minimal reproduction, affected file or command, impact assessment, and your environment (`marrow_run --version`, OS, architecture).

## In-scope areas

- Memory safety issues in native C, CUDA, Metal, or DLPack shims (`pkg/marrow_cuda`, `pkg/marrow_metal`, `pkg/marrow_py`, `pkg/marrow_swage`, `tools/marrow_run`)
- HTTP request smuggling, parser bugs, or denial of service in `marrow_serve`
- Untrusted input handling in `.gguf`, `.pt2`, `.onnx`, `.safetensors`, or `.mckpt` readers
- Path traversal or URL validation bugs in `marrow_hub` and `marrow_mcp`
- Capability or `unsafe` isolation violations in pure core packages
