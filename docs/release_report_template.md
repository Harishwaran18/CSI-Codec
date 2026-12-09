# Release validation report — vX.Y.Z

> Copy this file to `reports/vX.Y.Z.md`, fill in every section, and link it from the GitHub
> release. An empty section is a blocker: the report is the evidence that the release is
> reproducible.

## 1. Release identity

| Field | Value |
| :--- | :--- |
| Version / tag | `vX.Y.Z` |
| Commit SHA | `…` |
| Release date | `YYYY-MM-DD` |
| Release manager | `@…` |
| PyPI artifact | `csicodec-X.Y.Z-py3-none-any.whl` (sha256 `…`) |

## 2. Environment

| Item | Value |
| :--- | :--- |
| Python | `3.11.x` |
| NumPy / SciPy / PyTorch | `…` / `…` / `…` |
| OS / CPU | `…` |
| GPU | none (CPU reference run) |

## 3. Quality gates

| Gate | Command | Result |
| :--- | :--- | :--- |
| Lint | `ruff check src tests examples contrib` | ☐ pass |
| Format | `ruff format --check src tests examples contrib` | ☐ pass |
| Types | `mypy src/csicodec` | ☐ pass |
| Tests | `pytest -q` | ☐ `__ passed` |
| Coverage | `pytest --cov=csicodec` | ☐ `__ %` |
| Dependency audit | `pip-audit` | ☐ no findings |
| Wheel install | `pip install --no-index --find-links dist csicodec` | ☐ import ok |
| Benchmark smoke | `csicodec benchmark --n-train 32 --train-epochs 1` | ☐ artifacts written |

## 4. Benchmark snapshot

Command:

```bash
csicodec benchmark --n-train 1024 --n-val 64 --n-test 32 --train-epochs 150 \
  --seed 42 --write-markdown
```

| Codec | Bits / report | NMSE (dB) | Cosine | Throughput retained |
| :--- | :---: | :---: | :---: | :---: |
| Perfect CSI | — | 0.00 | 1.000 | 100.0% |
| type2-nr | | | | |
| csinet-8bit | | | | |
| crnet-8bit | | | | |
| vae-4bit | | | | |
| vae-8bit | | | | |
| vae-16bit | | | | |

Attach `artifacts/benchmark.json` and `artifacts/pareto_frontier.png`.

## 5. Mobility / shift snapshot

| Codec | static | 30 km/h | 60 km/h | 120 km/h | measured_like |
| :--- | :---: | :---: | :---: | :---: | :---: |
| csinet-8bit | | | | | |
| vae-8bit | | | | | |

## 6. Changes in this release

- Features:
- Fixes:
- Breaking changes:
- Deprecations:

## 7. Known issues

| Issue | Impact | Workaround | Tracking |
| :--- | :--- | :--- | :--- |
| | | | |

## 8. Sign-off

- [ ] All gates above pass on the tagged commit.
- [ ] `BENCHMARK.md` regenerated on the tagged commit and committed.
- [ ] `CHANGELOG.md` updated.
- [ ] `CITATION.cff` version bumped.
- [ ] Release notes published with this report attached.

Signed-off-by: `@…` on `YYYY-MM-DD`.
