## Summary

<!-- What does this PR change and why? -->

## Type of change

- [ ] Bug fix
- [ ] New feature / codec
- [ ] 3GPP conformance change
- [ ] Documentation
- [ ] Tooling / CI

## Checklist

- [ ] `ruff format --check src tests` passes
- [ ] `ruff check src tests` passes
- [ ] `mypy src/csicodec` passes
- [ ] `pytest -q` passes
- [ ] Pinned seeds and offline reproducibility preserved
- [ ] `ray_traced` / `simulated_cost2100` / `measured_like` splits remain explicitly tagged
- [ ] `BENCHMARK.md` regenerated with `csicodec benchmark --write-markdown` (if numbers changed)
- [ ] `PROGRESS.md` updated with decisions and GPU-hours (if training changed)

## Evidence

<!-- Paste the relevant test output, benchmark row or figure. -->
