# neuralese-sdk v4.2.0 — release installation verification

**Verified:** 2027-01-01 · **Repo:** [`song-nguyet/neuralese-sdk`](https://github.com/song-nguyet/neuralese-sdk) · **Release:** [`v4.2.0`](https://github.com/song-nguyet/neuralese-sdk/releases/tag/v4.2.0)

This note records a clean-environment installation check of the published GitHub Release artifacts. It is an internal verification, not an external independent reproduction.

## Release artifacts checked

| Artifact | Size | SHA-256 (release digest) |
| :--- | ---: | :--- |
| `neuralese_sdk-4.2.0-py3-none-any.whl` | 29,489 B | `33ac13f88ef240fd4daa2fb770f7f1753179f75ecad5b8f8e06da0b12e0a90cf` |
| `neuralese_sdk-4.2.0.tar.gz` | 30,360 B | `6d592e0853a47f760d5c76e38869b6df2fa85129f78aec9a08aa0103754e2c6a` |

Published 2026-12-23. PyPI JSON endpoint `https://pypi.org/pypi/neuralese-sdk/json` returned HTTP **404** on 2027-01-01, so PyPI publishing remains pending owner-side trusted-publishing setup (see the SDK repo's `PYPI.md`).

## Clean-venv wheel check

```bash
tmp=$(mktemp -d)
python3 -m venv "$tmp/venv"
"$tmp/venv/bin/python" -m pip install \
  "https://github.com/song-nguyet/neuralese-sdk/releases/download/v4.2.0/neuralese_sdk-4.2.0-py3-none-any.whl"
"$tmp/venv/bin/python" -c 'import neuralese_sdk; print(neuralese_sdk.__version__)'
```

Observed: `4.2.0`; `neuralese_sdk.ntp2` imports successfully.

## Clean-venv sdist check

```bash
tmp=$(mktemp -d)
python3 -m venv "$tmp/venv"
"$tmp/venv/bin/python" -m pip install \
  "https://github.com/song-nguyet/neuralese-sdk/releases/download/v4.2.0/neuralese_sdk-4.2.0.tar.gz"
"$tmp/venv/bin/python" -c 'import neuralese_sdk; print(neuralese_sdk.__version__)'
```

Observed: `4.2.0`.

## Local build from `neuralese-sdk` main (post-v4.2.0 checkout)

**Checked:** 2027-01-01. Building a wheel from the local sibling `main` checkout succeeded and the wheel installs in a clean venv; `neuralese_sdk`, `neuralese_sdk.ntp05`, `neuralese_sdk.ntp_interop`, and `neuralese_sdk.translator` all import.

Two release-hygiene issues were observed before the next release:

- ~~`main` version still `4.2.0` despite post-tag features~~ — **fixed** in `neuralese-sdk` commit `a8b428a`: package/Cargo version bumped to `4.3.0`; wheel built and clean-installed as `4.3.0`, Cargo workspace check passed.
- ~~setuptools deprecation warnings for license metadata~~ — **fixed** in `neuralese-sdk` commit `3bfdd6d` (SPDX `license = "MIT"` + `project.license-files = ["LICENSE"]`, deprecated classifier removed); wheel rebuilt with zero warnings and clean-installed successfully.

## PyPI publish attempt (2027-01-01)

The `publish_pypi.yml` workflow was dispatched on `neuralese-sdk` `main` after the `4.3.0` bump. The build and `twine check` steps passed, but the trusted-publishing exchange failed with:

```text
invalid-publisher: valid token, but no corresponding publisher (Publisher with matching claims was not found)
```

Observed claims: repository `song-nguyet/neuralese-sdk`, owner `song-nguyet`, workflow `publish_pypi.yml`, environment `pypi`. The owner still needs to add the PyPI pending publisher (PyPI account → Publishing → Add a new pending publisher):

- **PyPI project name:** `neuralese-sdk`
- **Owner:** `song-nguyet`
- **Repository:** `neuralese-sdk`
- **Workflow name:** `publish_pypi.yml`
- **Environment:** `pypi`

After saving it, re-run the workflow on the intended release ref and verify `https://pypi.org/pypi/neuralese-sdk/json`.

## Remaining work before issue #54 closes

- [ ] Owner creates the PyPI pending trusted publisher for `neuralese-sdk` and runs the SDK `publish_pypi.yml` workflow at ref `v4.2.0`.
- [ ] Verify `pip install neuralese-sdk==4.2.0` from PyPI in a clean venv.
- [ ] Final arXiv #1 submission bundle review and upload.
