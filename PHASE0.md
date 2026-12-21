# Phase 0 close-out runbook — Neuralese Baseline 2026

> Deadline: **2026-12-31**. Baseline frozen **2026-12-15** (`v5.0.0`).
> Status as of **2026-12-20**: Zenodo archiving is enabled on all 13 repos and **2 DOIs are issued** (hub `v5.0.0`, SDK `v4.1.0`); the other 11 releases predate enablement and need archive-only patch releases. Every remaining exit item needs owner credentials/UI, an explicit approval, or external people. Nothing below is silently assumed complete.

## Exit criteria status

| Criterion (ROADMAP §3 Phase 0) | State | Evidence |
| :--- | :--- | :--- |
| Freeze `v5.0.0` as Baseline 2026 for 90 days | **Met** | Frozen 2026-12-15; hub release `v5.0.0` + docs patch `v5.0.1` (baseline remains `v5.0.0`). |
| `CLAIMS.md` public, every headline tied to script/seed/artifact/limit | **Met** | `CLAIMS.md` C01–C23; external ledger empty (**0**). |
| Three headline results reproduce from one command on a clean machine | **Met internally** | `make repro` green in GitHub Actions; **0 external independent reproductions**. |
| Plain-language release note (EN + VI) | **Met** | `MEASURED.md`, `MEASURED.vi.md`, SVG chart. |
| Hygiene files merged; metadata on all 13 hub + ecosystem repos | **Met** | Licenses, community files, `.zenodo.json`, `codemeta.json`, `CITATION.cff`; audit 2026-12-20: all 13 ecosystem repos have a published release and matching metadata. |
| All 12 ecosystem repos archived with DOIs | **In progress — 2 of 13 repos have DOIs** | Hub `v5.0.0` → [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840); SDK `v4.1.0` → [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157). Zenodo webhooks verified on all 13; 11 releases predate enablement and need archive-only patch releases; see §1. |
| Profile bio and repository pins | **Not met** | Token needs `user` scope; pins are UI-only; see §3. |
| Zero-ahead forks removed | **Not met** | 38 of 40 forks are zero-ahead; needs `delete_repo` scope and explicit approval; see §4. |

Tracked but outside the Phase 0 exit list: **PyPI publication** of `neuralese-sdk` (404; token-free workflow ready — see §2), **second physical phone** run (§5), **APK v4.0.0 reinstall** (§5), external independent reproductions (§6).

## 1. Zenodo archive + DOIs (owner, web login)

All 13 repositories already carry `.zenodo.json` and a published GitHub release:

| Repository | Latest release | `.zenodo.json` / `codemeta.json` / `CITATION.cff` |
| :--- | :--- | :--- |
| `song-nguyet.github.io` | `v5.0.1` | `5.0.0` (baseline version; `v5.0.1` is docs-only) |
| `jko-neuralese` | `v5.0.0` | `5.0.0` |
| `holoneuralese` | `v2.0.0` | `2.0.0` |
| `sheaf-neuralese` | `v2.0.0` | `2.0.0` |
| `neuralese-stego-sspj` | `v2.0.0` | `2.0.0` |
| `axiom-latentshark` | `v2.0.0` | `2.0.0` |
| `neuralese-sdk` | `v4.1.0` | `4.1.0` |
| `neuralese-pocket-lab` | `v4.0.0` | `4.0.0` |
| `koopman-neuralese` | `v1.0.0` | `1.0.0` |
| `quantum-fisher-neuralese` | `v1.0.0` | `1.0.0` |
| `yang-mills-rg-neuralese` | `v1.0.0` | `1.0.0` |
| `ads-cft-neuralese` | `v1.0.0` | `1.0.0` |
| `category-topos-neuralese` | `v1.0.0` | `1.0.0` |

### Verified DOIs (2026-12-20)

Zenodo GitHub webhooks were verified present on all 13 repos (`gh api repos/song-nguyet/<repo>/hooks`). Zenodo archives only releases published **after** the repository is enabled; two releases published after enablement are archived, both resolving via `https://doi.org/...` and carrying a Zenodo source zip:

| Repository | Release archived | DOI | Record version | Archived file |
| :--- | :--- | :--- | :---: | :--- |
| `song-nguyet.github.io` | `v5.0.1` (baseline `v5.0.0`; docs-only patch) | [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840) | `5.0.0` | `song-nguyet.github.io-v5.0.1.zip` |
| `neuralese-sdk` | `v4.1.0` | [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157) | `4.1.0` | `neuralese-sdk-v4.1.0.zip` |

The other 11 repos have the webhook enabled, but their latest releases (2026-12-14 to 2026-12-16) predate enablement. Cut an **archive-only patch release** on the existing commit (no code or metadata-version change; keep the baseline release marked latest) to trigger archiving: `jko-neuralese` `v5.0.1`; `holoneuralese`, `sheaf-neuralese`, `neuralese-stego-sspj`, `axiom-latentshark` `v2.0.1`; `neuralese-pocket-lab` `v4.0.1`; `koopman-neuralese`, `quantum-fisher-neuralese`, `yang-mills-rg-neuralese`, `ads-cft-neuralese`, `category-topos-neuralese` `v1.0.1`.

Optional, outside the frozen 13: `jepa-neuralese` (satellite; latest release `v1.4.1` of 2026-12-20, but its package/metadata files still say `1.4.0` — reconcile before archiving; no Zenodo webhook as of 2026-12-20; a formal model, not empirical neuralese evidence) and `voynich-lab` `v0.2.0` (separate workbench; MIT code + CC BY 4.0 content; no `.zenodo.json` or Zenodo webhook yet).

Steps:
1. ~~Sign in at <https://zenodo.org> and enable archiving for the 13 repositories.~~ **Verified done for all 13** (webhooks present on 2026-12-20).
2. ~~Open <https://zenodo.org/account/settings/github/> and enable archiving.~~ **Verified done** — both DOIs above are published.
3. Zenodo archives **new** releases created after the repository is enabled. For the remaining 11, cut an archive-only patch release on the existing commit (tags listed above; no code change, no metadata-version change, no tag moved); optionally attach/re-upload the baseline assets if the release workflow does not. Patch releases are allowed by the freeze; do not add a layer or move existing tags. After the DOI is issued, restore the baseline release as latest (`make_latest`).
4. Record every DOI and add it to the hub `README.md`, `CLAIMS.md` (evidence section), and each repo `README.md`/`CITATION.cff` as appropriate.
5. Verify each DOI resolves (`https://doi.org/10.5281/zenodo.<record>`), then update the Phase 0 status in `ROADMAP.md` and the hub release notes.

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
