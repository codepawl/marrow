## Summary

Explain what changed and why.

- Related issue: `#` (required with an `accepted` label for new features or refactors, optional for small bug fixes)

## Verification

- [ ] `blood check --frozen --all-errors` passes
- [ ] `blood test --frozen` passes (`failed=0`, `refused=0`)
- [ ] `python3 tests/regression_guard.py` passes (`10/10`)
- [ ] Pure core packages remain `caps: []` with `0 unsafe`
- [ ] Added or updated a regression test covering this change

### Platforms tested

- [ ] Linux CPU
- [ ] macOS CPU / Metal
- [ ] Windows CPU / CUDA
- [ ] Not tested on physical GPU (explain below)
