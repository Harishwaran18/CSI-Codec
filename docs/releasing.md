# Releasing `csicodec`

The release pipeline lives in [`.github/workflows/release.yml`](../.github/workflows/release.yml)
and has three jobs:

| Job | Trigger | What it does |
| :--- | :--- | :--- |
| `build` | tag `v*`, published release, manual | Builds sdist + wheel, verifies the wheel imports |
| `github-release` | tag `v*` | Attaches `dist/*` to the GitHub release |
| `publish-pypi` | `vars.PYPI_PUBLISH == 'true'` | Uploads to PyPI with OIDC Trusted Publishing |

No API token, password or secret is stored in the repository: PyPI authenticates the
workflow through a short-lived OIDC identity token (`id-token: write`).

## One-time PyPI setup (maintainers)

1. Create the project on PyPI (or let the first upload create it) at
   <https://pypi.org/manage/account/publishing/>.
2. Add a **pending trusted publisher** with exactly these values:

   | Field | Value |
   | :--- | :--- |
   | PyPI project name | `csicodec` |
   | Owner | `Harishwaran18` |
   | Repository | `CSI-Codec` |
   | Workflow filename | `release.yml` |
   | Environment | `pypi` |

3. In GitHub, create the `pypi` environment (**Settings → Environments → New environment**).
   Optionally add required reviewers so a human approves every upload.
4. Arm the publisher: **Settings → Secrets and variables → Actions → Variables → New
   variable** → name `PYPI_PUBLISH`, value `true`.

Step 4 is what keeps forks and experiments safe: without the variable the job is skipped
and nothing is uploaded.

## Cutting a release

```bash
# 1. Bump the version in pyproject.toml and src/csicodec/__init__.py
# 2. Regenerate the benchmark table on a clean checkout
csicodec benchmark --n-train 1024 --n-val 64 --n-test 32 --train-epochs 150 --write-markdown
# 3. Update CHANGELOG.md / PROGRESS.md
git commit -am "chore(release): v0.2.0"
git tag -a v0.2.0 -m "csicodec v0.2.0"
git push origin main --tags
```

Pushing the tag runs `build` → `github-release` → `publish-pypi`. Watch it with:

```bash
gh run list --workflow=release.yml --limit 3
gh run watch <run-id>
```

Publishing from the GitHub UI (draft release → **Publish release**) triggers the same
pipeline through the `release: published` event, which is useful when a release note needs
editing before the upload.

## Verifying the upload

```bash
python -m venv /tmp/verify && /tmp/verify/bin/pip install --no-cache-dir csicodec
/tmp/verify/bin/python -c "import csicodec; print(csicodec.__version__)"
```

Wheels published with `attestations: true` also carry a PEP 740 provenance attestation:

```bash
python -m pip install pypi-attestations
pypi-attestations verify pypi --repository https://pypi.org/pypi csicodec <version>
```

## TestPyPI (optional)

To rehearse an upload, add a second trusted publisher for `csicodec` on
<https://test.pypi.org> with the same owner/repository/workflow/environment values and run
the publish job manually with `repository-url: https://test.pypi.org/legacy/`.

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `publish-pypi` is skipped | `PYPI_PUBLISH` variable unset or not `true` | Add the repository variable |
| `invalid-publisher` / 403 | Trusted publisher fields do not match the run | Compare owner, repo, workflow filename and environment exactly |
| `File already exists` | The version is already on PyPI | Bump the version; PyPI uploads are immutable |
| Job waits forever | `pypi` environment has required reviewers | Approve the deployment in the Actions UI |
