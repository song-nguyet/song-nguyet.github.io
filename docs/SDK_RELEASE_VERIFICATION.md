# neuralese-sdk v4.2.0 — release installation verification

**Verified:** 2027-01-01 · **Repo:** [`song-nguyet/neuralese-sdk`](https://github.com/song-nguyet/neuralese-sdk) · **Release:** [`v4.2.0`](https://github.com/song-nguyet/neuralese-sdk/releases/tag/v4.2.0)

This note records a clean-environment installation check of the published GitHub Release artifacts. It is an internal verification, not an external independent reproduction.

## v4.3.0 GitHub Release (published 2027-01-01)

Release: [`v4.3.0`](https://github.com/song-nguyet/neuralese-sdk/releases/tag/v4.3.0) · target `bfcc7f31dfe2870ca2a3086d3e5979a7319cae0e`

| Artifact | Size | SHA-256 |
| :--- | ---: | :--- |
| `neuralese_sdk-4.3.0-py3-none-any.whl` | 61,220 B | `e078498bb6fcd8210fb3b6afa437759c2715b5845c53b7125de0d8e91f2c8345` |
| `neuralese_sdk-4.3.0.tar.gz` | 72,237 B | `e251789064e73ad857b52deff3d71708436e222ee14ec79638f74ec8475a284c` |
| `neuralese-cli-linux-x86_64` | 2,433,088 B | `65beaf4d2f7910f786312e9a5f9ecfc86a5d8b70a8acdbd19708c5aaea269f24` |
| `neuralese-cli-macos-arm64` | 2,044,464 B | `b697daf5e21932334bcd09ead4a57d4d6b18cb735bda87055741e15a0b5729d4` |
| `neuralese-cli-windows-x86_64.exe` | 2,195,968 B | `4af20e7eedce6d2d1cdc16a0411253c928770b126de09455c4b0387070ef3ce8` |
| `Neuralese_SDK_Architecture_v4.0.pdf` | 119,540 B | `ba9b6441d591764be73f1a0d7e3571b5340c547b033eeacea2f7f75f442602a6` |

Clean-venv check from this release wheel: installs `neuralese_sdk` `4.3.0`; imports `neuralese_sdk`, `neuralese_sdk.ntp05`, and `neuralese_sdk.translator`. Release asset workflow `release_matrix_and_pdf.yml` run `53086990413` succeeded.

## Release artifacts checked (v4.2.0)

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

Retried after publishing tag `v4.3.0` (run `53088701905`): same `invalid-publisher` failure, with `workflow_ref` now `...publish_pypi.yml@refs/tags/v4.3.0`.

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
