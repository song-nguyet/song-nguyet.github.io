# Phase 0 close-out runbook — Neuralese Baseline 2026

> Deadline: **2026-12-31**. Baseline frozen **2026-12-15** (`v5.0.0`).
> Status as of **2026-12-21**: **all 14 public Neuralese repositories are archived on Zenodo with verified DOIs** (14/14 = hub + 13 ecosystem repositories, including `universal-cognitive-bus`; every DOI resolves and the record carries the GitHub source zip). The 12 late repos were archived through archive-only patch releases that keep their baseline releases marked latest. Remaining Phase 0 items need owner credentials/UI, an explicit approval, or external people. Nothing below is silently assumed complete.

## Exit criteria status

| Criterion (ROADMAP §3 Phase 0) | State | Evidence |
| :--- | :--- | :--- |
| Freeze `v5.0.0` as Baseline 2026 for 90 days | **Met** | Frozen 2026-12-15; hub release `v5.0.0` + docs patch `v5.0.1` (baseline remains `v5.0.0`). |
| `CLAIMS.md` public, every headline tied to script/seed/artifact/limit | **Met** | `CLAIMS.md` C01–C23; external ledger empty (**0**). |
| Three headline results reproduce from one command on a clean machine | **Met internally** | `make repro` green in GitHub Actions; the published CPU container (`ghcr.io/song-nguyet/neuralese-repro`, `linux/amd64`) passed all three runs in Repro Container run 50710755624 on 2026-12-21; **0 external independent reproductions**. |
| Plain-language release note (EN + VI) | **Met** | `MEASURED.md`, `MEASURED.vi.md`, SVG chart. |
| Hygiene files merged; metadata on hub + ecosystem repos | **Met** | Licenses, community files, `.zenodo.json`, `codemeta.json`, `CITATION.cff`; all 14 public Neuralese repositories (hub + 13 ecosystem repos) have a published release and matching metadata; the follow-up audit on 2026-12-21 added `universal-cognitive-bus`. |
| All ecosystem repos archived with DOIs | **Met — 14 of 14 repositories have verified DOIs** | Hub `v5.0.0` → [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840); SDK `v4.1.0` → [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157); the 12 remaining repos via archive-only patch releases, including `universal-cognitive-bus` → [`10.5281/zenodo.25468318`](https://doi.org/10.5281/zenodo.25468318). Every DOI resolves and carries the source zip; machine-readable ledger [`zenodo-dois.json`](zenodo-dois.json) (verified 2026-12-21). See §1. |
| Profile bio and repository pins | **Not met** | Token needs `user` scope; pins are UI-only; see §3. |
| Zero-ahead forks removed | **Not met** | 38 of 40 forks are zero-ahead; needs `delete_repo` scope and explicit approval; see §4. |

Tracked but outside the Phase 0 exit list: **PyPI publication** of `neuralese-sdk` (404; token-free workflow ready — see §2), **second physical phone** run (§5), **APK v4.0.0 reinstall** (§5), external independent reproductions (§6).

## 1. Zenodo archive + DOIs — done (2026-12-21)

All 14 repositories are archived. Each DOI was checked on 2026-12-21: `https://doi.org/<doi>` resolves (HTTP 200 to the Zenodo record) and the record contains the GitHub source zip. The machine-readable copy is [`zenodo-dois.json`](zenodo-dois.json).

| Repository | Release archived | DOI | Concept DOI | Record version | Archived file | Baseline release |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| `song-nguyet.github.io` | `v5.0.1` (docs-only patch) | [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840) | `10.5281/zenodo.25434616` | `5.0.0` | `song-nguyet.github.io-v5.0.1.zip` | `v5.0.0` |
| `jko-neuralese` | `v5.0.2` | [`10.5281/zenodo.25467830`](https://doi.org/10.5281/zenodo.25467830) | `10.5281/zenodo.25467829` | `5.0.0` | `jko-neuralese-v5.0.2.zip` | `v5.0.0` |
| `holoneuralese` | `v2.0.1` | [`10.5281/zenodo.25467742`](https://doi.org/10.5281/zenodo.25467742) | `10.5281/zenodo.25467741` | `2.0.0` | `holoneuralese-v2.0.1.zip` | `v2.0.0` |
| `sheaf-neuralese` | `v2.0.1` | [`10.5281/zenodo.25467753`](https://doi.org/10.5281/zenodo.25467753) | `10.5281/zenodo.25467752` | `2.0.0` | `sheaf-neuralese-v2.0.1.zip` | `v2.0.0` |
| `neuralese-stego-sspj` | `v2.0.1` | [`10.5281/zenodo.25467762`](https://doi.org/10.5281/zenodo.25467762) | `10.5281/zenodo.25467761` | `2.0.0` | `neuralese-stego-sspj-v2.0.1.zip` | `v2.0.0` |
| `axiom-latentshark` | `v2.0.1` | [`10.5281/zenodo.25467764`](https://doi.org/10.5281/zenodo.25467764) | `10.5281/zenodo.25467763` | `2.0.0` | `axiom-latentshark-v2.0.1.zip` | `v2.0.0` |
| `neuralese-sdk` | `v4.1.0` | [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157) | `10.5281/zenodo.25434155` | `4.1.0` | `neuralese-sdk-v4.1.0.zip` | `v4.1.0` |
| `neuralese-pocket-lab` | `v4.0.1` | [`10.5281/zenodo.25467768`](https://doi.org/10.5281/zenodo.25467768) | `10.5281/zenodo.25467767` | `4.0.0` | `neuralese-pocket-lab-v4.0.1.zip` | `v4.0.0` |
| `koopman-neuralese` | `v1.0.1` | [`10.5281/zenodo.25467773`](https://doi.org/10.5281/zenodo.25467773) | `10.5281/zenodo.25467772` | `1.0.0` | `koopman-neuralese-v1.0.1.zip` | `v1.0.0` |
| `quantum-fisher-neuralese` | `v1.0.1` | [`10.5281/zenodo.25467777`](https://doi.org/10.5281/zenodo.25467777) | `10.5281/zenodo.25467776` | `1.0.0` | `quantum-fisher-neuralese-v1.0.1.zip` | `v1.0.0` |
| `yang-mills-rg-neuralese` | `v1.0.1` | [`10.5281/zenodo.25467779`](https://doi.org/10.5281/zenodo.25467779) | `10.5281/zenodo.25467778` | `1.0.0` | `yang-mills-rg-neuralese-v1.0.1.zip` | `v1.0.0` |
| `ads-cft-neuralese` | `v1.0.1` | [`10.5281/zenodo.25467782`](https://doi.org/10.5281/zenodo.25467782) | `10.5281/zenodo.25467781` | `1.0.0` | `ads-cft-neuralese-v1.0.1.zip` | `v1.0.0` |
| `category-topos-neuralese` | `v1.0.1` | [`10.5281/zenodo.25467711`](https://doi.org/10.5281/zenodo.25467711) | `10.5281/zenodo.25467710` | `1.0.0` | `category-topos-neuralese-v1.0.1.zip` | `v1.0.0` |
| `universal-cognitive-bus` | `v1.0.1` | [`10.5281/zenodo.25468318`](https://doi.org/10.5281/zenodo.25468318) | `10.5281/zenodo.25468317` | `1.0.0` | `universal-cognitive-bus-v1.0.1.zip` | `v1.0.0` |

In the 13 ecosystem repositories the baseline release is the latest release; in the hub, docs-only `v5.0.1` is the latest release while `v5.0.0` remains Baseline 2026.

How the 12 late repos were archived:

- Each patch release was created with `gh release create <tag> --target main --latest=false` on the existing commit. No code, metadata version, measured value or published tag changed, and every baseline release remains the repository's latest release.
- Release workflows that rebuild or re-upload assets were temporarily disabled while each patch release was created, so only Zenodo received the event, then re-enabled immediately. The `neuralese-sdk` release workflow was already release-only.
- `universal-cognitive-bus` was found by a follow-up audit on 2026-12-21: it is a public ecosystem repository listed by the hub and already had a Zenodo webhook (enabled 2026-12-19), but its `v1.0.0` release (2026-12-16) predated enablement. It was archived through archive-only patch `v1.0.1` (Zenodo description added and push-upload guard only); `v1.0.0` remains latest and its assets were not touched.
- `jko-neuralese` needed a second patch (`v5.0.2`). The first deposit (`v5.0.1`) was rejected because `.zenodo.json` declared `upload_type: publication` + `publication_type: monograph`; Zenodo returned HTTP 500 on the webhook. The metadata was corrected to `software` with a description (commit `b411a9b`) and `v5.0.2` was archived. While that metadata commit was pushed, the push-triggered release workflow rebuilt and re-uploaded the native binaries, `jko_kernels.wasm` and the two PDFs to the `v5.0.0` release; the source commit is unchanged. Upload steps in every repo's release workflows now carry `if: github.event_name != 'push'`, so a push can no longer overwrite release assets.

Steps (all verified done):

1. ~~Sign in at <https://zenodo.org> and enable archiving for the repositories.~~ **Done** (webhooks present on all 14, 2026-12-20; `universal-cognitive-bus` verified 2026-12-21).
2. ~~Open <https://zenodo.org/account/settings/github/> and enable archiving.~~ **Done** — all 14 records are published.
3. ~~Cut archive-only patch releases for the 12 late repos; keep the baseline release latest.~~ **Done 2026-12-21** — tags and DOIs in the table above.
4. ~~Record every DOI in the hub `README.md`, `CLAIMS.md` and each repo's `README.md`/`CITATION.cff`.~~ **Done** — plus the machine-readable ledger [`zenodo-dois.json`](zenodo-dois.json).
5. ~~Verify each DOI resolves, then update the Phase 0 status in `ROADMAP.md`.~~ **Done 2026-12-21** — all 14 returned HTTP 200.

Optional, outside the frozen 13: `jepa-neuralese` (satellite; no Zenodo webhook as of 2026-12-21; a formal model, not empirical neuralese evidence) and `voynich-lab` `v0.2.0` (separate workbench; MIT code + CC BY 4.0 content; no `.zenodo.json` or Zenodo webhook yet). Two other public non-Neuralese repos also have Zenodo webhooks enabled (`ai-lab-cockpit`, `nemro`); they are outside this runbook.

## 2. PyPI publication for `neuralese-sdk`

Status: **404**. The repo now has `.github/workflows/publish_pypi.yml` (token-free GitHub OIDC trusted publishing), a CI job that builds/`twine check`s/installs the wheel on every push, and the runbook [`neuralese-sdk/PYPI.md`](https://github.com/song-nguyet/neuralese-sdk/blob/main/PYPI.md). Owner step: add the pending trusted publisher on <https://pypi.org/manage/account/publishing/> once (project `neuralese-sdk`, owner `song-nguyet`, repo `neuralese-sdk`, workflow `publish_pypi.yml`, environment `pypi`), then run the workflow with ref `v4.1.0`. Token fallback is documented there.

## 3. GitHub profile bio and pins

Current token scopes: `gist`, `read:org`, `repo`, `workflow` (no `user`, no `delete_repo`).

```bash
gh auth refresh -h github.com -s user,delete_repo
# bio (max 160 chars); adjust the wording as you like:
gh api user -X PATCH -f bio="Independent post-language AI research · Neuralese Baseline 2026 (v5.0.0) · pocket JEPA lab · Voynich workbench · AI agents on a phone"
```

Pins are UI-only: profile page → **Customize your pins**. Current pins: `nemro`, `holoneuralese`, `neuralese-stego-sspj`, `axiom-latentshark`, `ai-lab-cockpit`, `emrg`. Suggested set: `song-nguyet.github.io`, `jko-neuralese`, `neuralese-sdk`, `neuralese-pocket-lab`, `holoneuralese`, `neuralese-stego-sspj`.

## 4. Zero-ahead forks (destructive — explicit approval required)

Audit 2026-12-20: **40 forks, 38 zero-ahead**, 2 with commits (`emrg` ahead 1, `google-ultra` ahead 19 — keep or review them). Dry-run list (read-only):

```python
import concurrent.futures, json, subprocess

repos = json.loads(subprocess.check_output(
    ["gh", "api", "--paginate", "user/repos?per_page=100&affiliation=owner"]))
forks = [r for r in repos if r.get("fork")]

def inspect(r):
    name = r["name"]
    d = json.loads(subprocess.check_output(["gh", "api", f"repos/song-nguyet/{name}"]))
    parent = (d.get("parent") or {}).get("full_name")
    pb = (d.get("parent") or {}).get("default_branch")
    if not parent:
        return name, None, None
    out = json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{parent}/compare/{pb}...song-nguyet:{d['default_branch']}"]))
    return name, parent, out.get("ahead_by")

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(inspect, forks))
zero = [name for name, _, ahead in rows if ahead == 0]
print(f"{len(zero)} zero-ahead of {len(rows)} forks")
print("\n".join(sorted(zero)))
```

After reviewing the list and approving deletion, refresh with `delete_repo` scope (§3) and delete only the reviewed names with `gh api -X DELETE repos/song-nguyet/<name>`. Do not delete `emrg` or `google-ultra`.

## 5. APK v4.0.0 reinstall and second physical phone

- Release asset: `Neuralese_Pocket_Lab_v4.0.0.apk` (`637,776` bytes, SHA-256 `e095aad4734accacbed80c1ecede66a6efed76ac4520aa3112d194f9c68eec01`) at <https://github.com/song-nguyet/neuralese-pocket-lab/releases/tag/v4.0.0>.
- The 2026-12-20 CI rebuild is archive-inspected but **not reinstalled on a physical device** (the 2026-12-16 build was the device-run one). Reinstall it and run the offline NTP v0.1–v0.3 inspector smoke test.
- The two-phone demo has only been run on loopback with one device. Run the harness in [`demo/README.md`](demo/README.md) with a second physical device, record raw output under `demo/results/`, and state clearly which build/hash produced it.

## 6. External independent reproductions

Still **0**. The public call is [Issue #2](https://github.com/song-nguyet/song-nguyet.github.io/issues/2); the one-command harness is [`REPRO.md`](REPRO.md). Do not mark a claim as externally reproduced until a third party runs it and the result is recorded in the external ledger in `CLAIMS.md`.

## Close-out rule

Update this file and `ROADMAP.md` only with verified evidence (DOI URL, workflow run, device output, external ledger row). Do not amend pre-registration commits, move published tags, or claim a step before it is actually verified.
