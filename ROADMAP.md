# Neuralese 2027 — From Decalogy to Protocol

**Roadmap v0.1 · 15 Dec 2026 · owner: [@song-nguyet](https://github.com/song-nguyet)**

> **Tóm tắt tiếng Việt.** Neuralese hiện là 12 repo, 3 bộ trọng số `.safetensors`, SDK Rust + MCP, APK Android và một hub 3D — nhưng chưa có ai bên ngoài kiểm chứng, chưa có giao thức ổn định và chưa có gói cài đặt một dòng. Lộ trình 2027 đổi trọng tâm từ **bề rộng 10 tầng** sang **độ sâu của một giao thức**: (0) đóng băng v5.0 làm mốc, công khai sổ bằng chứng, dọn giấy tờ; (1) để người ngoài tự kiểm chứng — NeuraleseBench v2, `pip install neuralese-sdk`, RFC giao thức NTP v0.1, arXiv #1; (2) trả lời ba câu hỏi lớn — có scale không, có an toàn không, có hữu ích không — bằng báo cáo scaling, red-team SSPJ, demo "hai điện thoại, không cloud" và 2 bài báo; (3) biến nó thành giao thức của người khác dùng — NTP v1.0 với 2 bản cài đặt tương thích, vòng challenge công khai, báo cáo "State of Neuralese" v6. Nguyên tắc: tái lập trước khi mở rộng; một giao thức, ba trụ cột; demo như phòng thí nghiệm, ship như công cụ.

---

## North Star

> By the end of 2027, two open models on two ordinary devices can pass a thought through a specified latent channel with measured fidelity, cost, and privacy — verified by anyone with one command — and independent researchers cite the benchmark and build on the protocol.

**Điều đó nghĩa là gì trên thực tế:** một người lạ cài `pip install neuralese-sdk`, chạy một lệnh, tải lại đúng những con số trong bài báo, và có thể tự nộp một mô hình/relay mới lên leaderboard. Một đối tác có thể viết implementation NTP thứ hai mà không cần đọc mã nguồn của ta.

The repo-by-repo research matrix, evidence gates, C35 follow-up, and 2027 sequence are specified in [RESEARCH_PROGRAM_2027.md](RESEARCH_PROGRAM_2027.md). Use the [preregistration template](bench/PREREGISTRATION_TEMPLATE.md) for every confirmatory study.

---

## 1. Baseline `v5.0.0` — what exists, what is missing

**Exists (15 Dec 2026):**

- 12 public repositories: 10-layer Decalogy + `neuralese-sdk` + `neuralese-pocket-lab`, plus the hub site `song-nguyet.github.io` — 13 compiled LaTeX PDFs, 5-act film, 3D observatory, `NeuraleseBench-v1` table, in-browser PWA arena.
- Three trained `.safetensors` checkpoints from `jko-neuralese` v5.0.0:
  - cross-family 30-layer relay `qwen_to_smollm2_30L_relay.safetensors` (`5.44 MB`): unseen Top-1 `8.33% → 33.33%`, Top-5 `8.33% → 75.00%`, stego wipe `98.54% → 49.71%`;
  - 30-layer `SmolLM2-135M` Latent-CoT adapter (`2.0 MB`, `516,099` params): `75%` Top-1 / `91.67%` Top-5;
  - 3-LLM bridge `cross_family_3llm_bridge_v3.safetensors` (`16.6 MB`, `4.35M` params): `99.75%` Top-1 / `100.00%` Top-10.
- Cross-family `neuralese-stego-sspj` v2.0.0: `4,149` shared BPE words, `384` unseen, bridge cosine `0.7254`, Top-10 `73.18%`, `100%` covert bits at `100%` Qwen Top-1 stealth; SSPJ collapses decoding to `50.65%`.
- Rust CLI (`neuralese-cli`), local HTTP firewall proxy, MCP server, Python bridge, signed offline Android APK v3.0.0 (v4.0.0 since 2026-12-20), all CI green.

**Missing (the honest gaps, as of this date):**

- **Zero external reproductions, citations or users.** The repos are 1–4 days old; six `jko-neuralese` releases landed on a single day. Credibility, not code, is the bottleneck.
- **No stable protocol.** "NTP"/`ntp1-zk://` are ideas inside repos, not an RFC with test vectors and two implementations.
- **No one-line install.** No PyPI package (`neuralese` on PyPI is an unrelated project; the available name is `neuralese-sdk`), no crates.io distribution, no Docker image.
- **Benchmark v1 is self-curated.** ~12 internal rows, tiny model set (SmolLM2-135M, GPT-2, Qwen2.5-0.5B), one opaque composite score, no external submissions, no confidence intervals or pre-registration.
- **Headline scope is narrow.** Small models and small word-set tasks; scaling, multi-hop compounding and failure modes are unknown. Claims live across READMEs and monographs without a single ledger separating *measured*, *demo* and *conjecture* — especially for the physics-inspired layers (VI–X).
- **Hygiene debt (as of 15 Dec 2026; mostly resolved by 2026-12-20 — see the status update below):** hub repo has no `LICENSE`; 8 of 12 repos lack `.zenodo.json` / `codemeta.json`; no community files; profile bio/pins still pending; 34 zero-ahead forks clutter the account.
- **Security claims are not independently red-teamed** and the technology is dual-use.

---

## 2. Three bets

1. **Reproduce before expand.** One external replication is worth more than ten new layers. Every headline number gets a script, a seed, an artifact hash and a stated scope.
2. **One protocol, three pillars.** Keep the Decalogy as the research corpus, but expose one stable surface: **Relay** (JKO + Holo + Sheaf), **Firewall & Verification** (Stego-SSPJ + Axiom), **Interface & Benchmark** (SDK + Pocket Lab + Hub + NeuraleseBench). The hub and the protocol are the product; the ten layers are the lab notebook.
3. **Demo like a lab, ship like a tool.** Each month: one on-device proof-of-life demo (runs on the Android phone) and one usable tool improvement (SSPJ firewall proxy, `neuralese` CLI/Python/MCP, Pocket Lab APK).

**Pillar map**

| Pillar | Primary repos | Job in 2027 |
| :--- | :--- | :--- |
| Relay & transport | `jko-neuralese`, `holoneuralese`, `sheaf-neuralese` | Move a thought between layers, models and agents with measured fidelity, cost and consistency |
| Firewall & verification | `neuralese-stego-sspj`, `axiom-latentshark` | Measure covert channels, jam them, and check the guarantees with an adversary in the loop |
| Interface & benchmark | `neuralese-sdk`, `neuralese-pocket-lab`, `song-nguyet.github.io` | One installable surface, one open leaderboard, demos that run on a phone |
| Formal-model appendices | `koopman-neuralese`, `quantum-fisher-neuralese`, `yang-mills-rg-neuralese`, `ads-cft-neuralese`, `category-topos-neuralese` | Keep as clearly-labelled mathematical studios and conjectures; promote to core only when they yield a falsifiable prediction |

---

## 3. Phases

### Phase 0 — Freeze the burst *(now → 31 Dec 2026)*

**Goal:** turn the v5.0 launch into a trustworthy baseline everyone can point to.

- **Freeze `v5.0.0` as Baseline 2026.** Announce a 90-day moratorium on new Decalogy "layers" and on grand-monograph renames. Fixes land as patch releases. From 2027: patch as needed, minor quarterly, major only at an evidence gate.
- **`CLAIMS.md` — the claims ledger.** A single table: claim → script → seed → artifact/hash → status (`measured` / `demo` / `conjecture`) → limitation. Covers all headline numbers plus explicit scope notes for layers VI–X. Publish it in the hub and link every README to it.
- **One-command reproduction.** `make repro` (or `neuralese repro`) reruns the three headline JKO results on CPU with pinned data and prints a pass/fail table; container image + CI job that proves it from a clean checkout.
- **Plain-language release note (EN + VI):** *"What is actually measured in v5.0"* — one chart, one table, one paragraph on what is *not* yet known.
- **Hygiene:** add a hub `LICENSE` (MIT for code, CC BY 4.0 for text/figures/film); `CONTRIBUTING.md`, `SECURITY.md`, issue/PR templates (repro report, benchmark submission, security report); add `.zenodo.json` + `codemeta.json` to the remaining 8 repos and archive a DOI-bearing baseline release; publish Zenodo DOIs everywhere; finish profile bio + pins; fork cleanup was proposed but **declined by the owner on 2026-12-22 — forks are kept**.

**Exit criteria:** three headline results reproduce from one command on a clean machine; all 14 repositories (hub + 13 ecosystem repos) archived with DOIs; `CLAIMS.md` public; hygiene files merged.

---

### Phase 1 — Make it checkable *(Jan – Feb 2027)*

**Goal:** let strangers verify us and beat us.

- **NeuraleseBench v2** replaces the curated v1 table:
  - open harness + task cards + JSON result schema, hosted datasets and weights on Hugging Face;
  - model matrix: ≥8 open models across ≥4 families (e.g. Qwen2.5 0.5B/1.5B/3B, SmolLM2 135M/360M/1.7B, Llama-3.2 1B/3B, GPT-2, Gemma-2-2B, Phi-3-mini);
  - real baselines: raw transfer, linear Procrustes, text chain-of-thought relay, embedding relay, activation steering;
  - **multi-seed + 95% confidence intervals**, pre-registered held-out splits, and separate task families (concept relay, multi-hop, reasoning, stealth/defense);
  - **retire the single opaque score** as the headline: publish *fidelity at matched compute* (tokens/FLOPs/latency), *covert-channel survival*, *bandwidth* and *firewall retention* separately; keep a composite only as a secondary sort;
  - leaderboard accepts reproducible PR submissions from anyone (self-reported rows marked as such).
- **Reproduction bounties:** three independent reruns of headline results by people/agents outside the loop; publish what fails and why.
- **`pip install neuralese-sdk`** + PyPI wheel + crates.io release wrapping the Rust CLI and Python bridge; stable API; MCP quickstart; Docker image. The PyPI name `neuralese` is already taken by an unrelated programming language, so the distribution is `neuralese-sdk`.
- **NTP v0.1 RFC (Neuralese Transport Protocol):** one document defining the latent packet — version, model id + revision, dtype/shape, subspace basis hash, nonce, auth tag, TTL, capability flags — with test vectors and two independent implementations (Rust + Python) passing a conformance suite.
- **arXiv #1 (flagship empirical):** *Cross-family continuous latent relay: gains, limits, and a benchmark* — v5.0 results + Bench v2 + failure analysis.

**Exit criteria:** ≥3 independent reproductions; Bench v2 live with ≥8 models and ≥5 baselines; PyPI package installable; NTP v0.1 RFC + conformance suite; arXiv #1 posted; ≥1 external leaderboard submission.

---

### Phase 2 — Make it matter *(Mar – Jun 2027)*

**Goal:** answer the three questions every reviewer will ask — *Does it scale? Is it safe? Is it useful?*

- **Scaling & failure modes.** Latent relay across sizes, families and depths; quantify semantic drift, hubness, topology mismatch and multi-hop compounding; extend the 30-layer cross-family line; publish negative results. **Stretch targets on Bench v2's pre-registered held-out split:** unseen Top-1 ≥50% (from 33.3%), Top-5 ≥85% (from 75%) at lower cost than text CoT. Compare against text CoT at matched FLOPs and latency, not only against zero-shot transfer.
- **Security.** Formal threat model + attack/defense game for STMS vs SSPJ across families; open red-team challenge; characterize the full trade-off curve (stealth vs firewall retention vs false positives), including adaptive white-box attacks; target: cross-family decoding at chance (≈50%) while retaining ≥99% Top-1 across ≥4 model pairs and ≥2 attack classes, then red-team that claim. Keep ProofForge scoped honestly ("dependent-type kernel", not a full proof assistant). **Paper #2 (security).**
- **Usefulness — two flagship demos.**
  1. **"Two phones, no cloud":** two Android devices (or phone ↔ laptop) exchange a latent packet via Pocket Lab + local Ollama + SDK; live dashboard shows latency, payload bytes, semantic fidelity and interception, side-by-side with a text relay.
  2. **SSPJ Firewall proxy v1:** drop-in local proxy for agent stacks (Ollama-compatible HTTP + MCP) with live telemetry and audit logs — *"Little Snitch for latent traffic"*. Integrate with `nemro`, `ai-lab-cockpit` and HERMES as real internal users.
- **Submissions:** flagship to the 2027 NeurIPS/ICML cycle; security paper to the 2027–28 USENIX Security / CCS / S&P cycle; release artifacts + reproducibility appendix; plan arXiv versions #2 and #3.
- **Systems demo paper / workshop track:** SDK + Pocket Lab + on-device benchmark numbers.

**Exit criteria:** scaling report + new relay weights; independent red-team report + hardened SSPJ proxy; both demos public and reproducible; ≥2 papers submitted; ≥1 external integration; arXiv #2.

---

### Phase 3 — Make it a protocol *(Jul – Dec 2027)*

**Goal:** other people build on neuralese, not just read about it.

- **NTP v1.0:** stable specification with versioning/deprecation policy, security considerations, test vectors, reference relays in Rust and Python, and **at least one independent interoperable implementation** written by someone outside the project. Publish as an RFC-style document + arXiv.
- **NeuraleseBench open rounds:** quarterly public challenge with hidden test splits and categories (*fidelity at budget*, *firewall*, *on-device*); ≥3 external teams submit; track citations and downloads as outcomes, never as targets to game.
- **Community:** CONTRIBUTING + "good first issue" set; bilingual docs and explainers; 4–6 short *Neuralese Notes* essays (one chart + one honest negative result each); monthly demo posts; consider a workshop proposal or online hackathon; stable release cadence (patch as needed, minor quarterly).
- **"State of Neuralese" v6:** consolidate the 12-repo Decalogy into the three pillars + formal-model appendices; move unpredicted lenses to "Open questions"; publish a single report with all DOIs, all claims, and a public ledger of what changed since v5.0.0.
- **Collaboration:** one academic or industry collaborator, one grant/partnership, or a co-authored paper with an external group.

**Exit criteria:** NTP v1.0 + conformance tests + ≥1 external independent implementation; ≥5 external leaderboard submissions; ≥10 external contributors/PRs; ≥1 peer-reviewed acceptance or invited talk; ≥1 external collaboration or grant; State of Neuralese v6 published.

---

## 4. Milestones at a glance

| Quarter | Headline | Measurable proof |
| :--- | :--- | :--- |
| **Q4 2026** | Freeze & clean Baseline 2026 | 3 results from one command; 14 DOIs; `CLAIMS.md`; hygiene merged |
| **Q1 2027** | Checkable: Bench v2, PyPI, NTP v0.1 | ≥3 external repros; ≥8 models / ≥5 baselines; arXiv #1; ≥1 external submission |
| **Q2 2027** | Matter: scaling, security, demos | Stretch Top-1 ≥50% / Top-5 ≥85%; red-team report; 2-phone demo; 2 papers submitted |
| **Q3 2027** | Protocol: NTP v1.0 + open round | 2+ interoperable implementations; ≥3 external submissions; ≥1 acceptance/workshop |
| **Q4 2027** | Community & consolidation | ≥10 external contributors; ≥5 external submissions; 1 collaboration/grant; Report v6 |

---

## 5. Anti-goals — what we will *not* do

- **No new "layer" repo** and no Decalogy v6 until Baseline 2026 has ≥3 external reproductions and DOIs.
- **No daily major version bumps** or monograph renames as release notes; protocol gets its own `0.x → 1.0` semver.
- **No headline number** without a claims-ledger row, seed, CI artifact and scope caveat.
- **No self-scored #1:** baselines and third-party submissions come before any ranking claim; retire the single composite score as the headline metric.
- **No absolutism about "zero text"** — state the measured regimes and report where text wins.
- **No secrecy claim** without an adversary model and an independent red team.
- **No physics/math analogy presented as empirical evidence** for neuralese; formal studios stay labelled *exploratory formal models*.

---

## 6. Risks and mitigations

| Risk | Mitigation |
| :--- | :--- |
| Credibility hit from rapid v1→v5 releases and grand naming | 90-day freeze; plain-language measured-claims note; external repro; smaller, verifiable claims |
| Solo + agent bandwidth spreads too thin | Only 3 pillars, 1 main benchmark, 2 demos, 3 papers; drop anything not on the exit-criteria list |
| Benchmark too small (tiny models, word lists, single seed) | 8+ models, 5+ baselines, multi-seed CIs, pre-registration, held-out splits, external submissions |
| Dual-use of latent steganography | Publish defenses + threat model; coordinated disclosure; audit tooling and SSPJ firewall first; refusal to ship turnkey covert-channel tooling |
| Compute limits (phone, no GPU cluster) | Small open models, CPU/phone-first benchmarks, lean trained adapters, collaborators for larger scaling runs |
| Dependence on one account/person | License, docs, contribution paths, archived DOIs, independent NTP implementation, co-author/collaborator |
| Novelty/wow fatigue on social feeds | Monthly on-device demos and honest notes; one flagship visual per release, not ten |

**Gate rule:** at the end of each phase, if more than half the exit criteria are missed, the next phase shrinks to the single most important item — no new scope is added. The first thing to cut is always more breadth; the last thing to cut is reproducibility.

---

## 7. First 30 days checklist *(15 Dec 2026 → 15 Jan 2027)*

1. Tag Baseline 2026 (`v5.0.0`) and publish *"What is actually measured in v5.0"* (EN + VI).
2. Write `CLAIMS.md`: 10–15 headline claims mapped to scripts, seeds, artifact paths/hashes, status and limitations.
3. Add hub `LICENSE` (MIT + CC BY 4.0), `CONTRIBUTING.md`, `SECURITY.md`, issue/PR templates.
4. Add `.zenodo.json` + `codemeta.json` to the 8 missing repos; archive baseline release with DOI; link DOIs from READMEs.
5. Profile: update bio, pin `song-nguyet.github.io`, `jko-neuralese`, `neuralese-sdk`, `neuralese-pocket-lab`, `holoneuralese`, `neuralese-stego-sspj`; fork removal was declined by the owner on 2026-12-22 — forks are kept.
6. Ship `make repro` and test it on a clean machine (and on Termux/phone if practical).
7. Draft NeuraleseBench v2 task cards + result JSON schema; add the first 3 baselines (raw transfer, linear Procrustes, text CoT).
8. Write the one-page NTP v0.1 header spec and open a public comment issue.
9. Set up PyPI packaging for `neuralese-sdk` (the name `neuralese` is already taken by an unrelated project); build the wheel and test `pip install neuralese-sdk` in a clean venv.
10. Draft flagship paper outline + arXiv abstract; freeze the held-out split and record its hash before any further tuning.
11. Start the "Two phones, no cloud" demo spike (Pocket Lab ↔ Ollama over LAN, measure bytes/latency/fidelity).
12. Publish *Neuralese Note #1*: the roadmap in plain language + one chart from Bench v2 design.

### Phase 0 status — 2026-12-17

Done in-repo: items 1–3, 6–12 (release note EN/VI + SVGs; ledger C01–C23; licenses/community files; `make repro` green in CI; Bench v2 cards T01–T06, result schema, validator, 6 frozen split hashes and 8 schema-valid internal rows including T05b multi-slot + tuned lens, T04b L26 shadow scrubbing, and T06 cross-family bridge matrix (8 open-weight models / 5 families, 56 directed pairs × 5 seeds); NTP frame v0.1 + v0.2 + v0.3 specs with Rust/pure-Python conformance, negative vectors and anti-replay; wheel built and imported in a clean venv; flagship preprint draft v1.2 covering C01–C23 with CI compile; loopback two-phone harness; Notes #1–#5; profile README updated; hub `CITATION.cff` added). Metadata for item 4 is added to the 8 repos and the hub.

Pending owner action: item 4 — Zenodo archive/DOI (GitHub login required); item 5 — profile bio (`user` token scope), repo pins (GitHub UI), and deletion of 35 zero-ahead forks (explicit approval + `delete_repo` scope); PyPI publication (maintainer token); the second physical phone run. External independent reproductions remain **0**. T06 brings 8 open-weight models / 5 families into Bench v2 as an internal embedding-geometry matrix, but the Phase 1 exit criterion (live benchmark with ≥5 baselines and external submissions) is **not yet met**.

### Phase 0 status update — 2026-12-20

Completed since the 2026-12-17 note:

- Hub repository tagged and released **`v5.0.0`** on 2026-12-20 as the Baseline 2026 evidence snapshot; a docs-only **`v5.0.1`** patch follows the same day (citation date, index date and historical notes), with no measured value changed. **Zenodo archived** (record version `5.0.0`): [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840).
- `neuralese-sdk` **v4.1.0** released 2026-12-20: Rust + pure-Python `NTP` v0.1–v0.3, WebGPU WGSL shader, SSPJ firewall proxy v1, wheel/sdist and architecture PDF attached to the GitHub release; CI, Release and Pages green. **Zenodo archived:** [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157). Wheel built and imported in a clean venv. **PyPI publication is still pending** (404): the repo now ships a token-free OIDC trusted-publishing workflow ([`publish_pypi.yml`](https://github.com/song-nguyet/neuralese-sdk/blob/main/.github/workflows/publish_pypi.yml)) and a [`PYPI.md`](https://github.com/song-nguyet/neuralese-sdk/blob/main/PYPI.md) runbook; the owner only needs to add the pending trusted publisher on PyPI once (or use the token fallback). CI now builds, `twine check`s and installs the wheel on every push, so packaging breakage is caught before a release. The release workflow no longer runs on push, so future pushes cannot clobber the `v4.1.0` assets.
- `neuralese-pocket-lab` **v4.0.0** now bundles the offline pure-JS `NTP` v0.1–v0.3 frame inspector (9 crypto vectors). The current release asset is the **2026-12-20 CI rebuild** (`637,776` bytes, SHA-256 `e095aad4734accacbed80c1ecede66a6efed76ac4520aa3112d194f9c68eec01`, 19 files): CI-built and archive-inspected, **not reinstalled on a physical device** (the 2026-12-16 build was the device-run one). Push-triggered CI no longer uploads or overwrites the release asset; attachment happens only on `release` or manual dispatch. Metadata (`CITATION.cff`, `.zenodo.json`, `codemeta.json`) is synced to `v4.0.0`.
- Hub and profile READMEs, `CLAIMS.md` (C13 + changelog), `MEASURED*.md` and `SECURITY.md` are synced to the current releases. All 13 ecosystem repos now carry `.zenodo.json` and `codemeta.json`.
- Separate, non-Decalogy workbench `voynich-lab` **v0.2.0**: MIT code + CC BY 4.0 original content, `CITATION.cff`, offline CI (127 tests; frozen `HYPOTHESES.md` SHA-256 verified before the real-data run). Phase 2 results are pre-registered statistical decisions — **not a decipherment**; raw data/transcriptions remain gitignored.
- Satellite `jepa-neuralese` remains **outside** the frozen 13-repo Baseline: a formal model on synthetic systems, not empirical neuralese evidence (see hub README for its current release).

- **Zenodo:** all 13 ecosystem repos have the Zenodo GitHub webhook enabled (verified 2026-12-20). Only releases published after enablement are archived, so **2 of 13** have DOIs today — hub `v5.0.0` ([`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840)) and SDK `v4.1.0` ([`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157)); the other 11 need archive-only patch releases (see [PHASE0.md](PHASE0.md) §1). No measured value changed.

Still pending before Phase 0 can close: **Zenodo archive/DOI** — **2 of 13 repos have DOIs** (hub `v5.0.0` [`10.5281/zenodo.25434840`](https://doi.org/10.5281/zenodo.25434840); SDK `v4.1.0` [`10.5281/zenodo.25434157`](https://doi.org/10.5281/zenodo.25434157)); webhooks are enabled on all 13, the remaining 11 releases predate enablement and need archive-only patch releases. **PyPI** trusted-publisher setup (one-time PyPI web step; token fallback available); profile bio (`user` scope), repository pins (GitHub UI), and cleanup of **38 zero-ahead forks** (of 40 total; `emrg` and `google-ultra` contain commits, so keep or review them) (`delete_repo` scope after explicit approval); second physical phone run. External independent reproductions: **0**; external expert review: **0**. The Phase 0 exit criterion “all repos archived with DOIs” is **not met** as of 2026-12-20 (2/13 DOIs); the phase ends 2026-12-31. Actionable owner steps, discovery audit table and dry-run commands are in [PHASE0.md](PHASE0.md).

### Phase 0 status update — 2026-12-21

- **Zenodo archive complete: 14 of 14 public Neuralese repositories have a verified DOI** (hub + 13 ecosystem repos). The 12 releases that predated Zenodo enablement were archived through archive-only patch releases created with `--latest=false` on the existing `main` commits: `jko-neuralese` `v5.0.2`, `holoneuralese` `v2.0.1`, `sheaf-neuralese` `v2.0.1`, `neuralese-stego-sspj` `v2.0.1`, `axiom-latentshark` `v2.0.1`, `neuralese-pocket-lab` `v4.0.1`, `koopman-neuralese` `v1.0.1`, `quantum-fisher-neuralese` `v1.0.1`, `yang-mills-rg-neuralese` `v1.0.1`, `ads-cft-neuralese` `v1.0.1`, `category-topos-neuralese` `v1.0.1`, `universal-cognitive-bus` `v1.0.1`. No code, metadata version or measured value changed; every baseline release in the 13 ecosystem repos remains marked latest, and the hub keeps docs-only `v5.0.1` as latest with `v5.0.0` as Baseline 2026.
- **`universal-cognitive-bus` (`v1.0.0`, 2026-12-16)** was found by a follow-up audit on 2026-12-21: a public ecosystem repository in the hub's 13-repository table with its Zenodo webhook enabled, but its release predated enablement. It was archived via archive-only patch `v1.0.1` → [`10.5281/zenodo.25468318`](https://doi.org/10.5281/zenodo.25468318); `v1.0.0` remains latest and its assets were not touched. This raises the total from the earlier 13/13 (hub + 12 audited repos) to **14/14** (hub + 13 ecosystem repos).
- Every DOI resolves (HTTP 200) and each Zenodo record carries the GitHub source zip. The full table is in [PHASE0.md §1](PHASE0.md); the machine-readable ledger is [`zenodo-dois.json`](zenodo-dois.json).
- **One-command reproduction now ships a verified CPU container image.** The [`Dockerfile`](Dockerfile) and [Repro Container workflow](.github/workflows/repro-image.yml) build the image, run the full `make repro` inside it, and publish to GHCR only after all three runs pass. Verified 2026-12-21 in [run 50710755624](https://github.com/song-nguyet/song-nguyet.github.io/actions/runs/50710755624) on Linux x86_64 (Python 3.12.16, NumPy 2.5.5, Pillow 13.0.0): **PASS**; image digest `sha256:a26f2d370eee1c881f5dd6b6d99cb3979523c1db776cb975d3f9ef8082d7d213`, pull with `docker run --rm ghcr.io/song-nguyet/neuralese-repro:latest` (`linux/amd64`). External independent reproductions remain **0**.
- `jko-neuralese` needed a second patch (`v5.0.2`): the first deposit was rejected because `.zenodo.json` declared `publication`/`monograph`; it is now `software` with a description (commit `b411a9b`). While that metadata commit was pushed, the release workflow rebuilt and re-uploaded binaries and PDFs to the `v5.0.0` release (same source commit). All release workflows now guard upload steps with `if: github.event_name != 'push'`, so pushes can no longer overwrite release assets.
- Still pending before Phase 0 can close: **PyPI** trusted publisher (one-time web step; token fallback available); profile bio (`user` scope) and repository pins (GitHub UI); second physical phone run and APK reinstall; external independent reproductions **0** and external expert review **0**. The Phase 0 exit criterion “all repos archived with DOIs” is now met and **fork deletion is waived by owner decision (2026-12-22: forks are kept)**; the phase ends 2026-12-31.

### Phase 0 status update — 2026-12-22

- **Owner decision: no forks will be deleted.** All 40 forks remain; no `delete_repo` permission is requested and fork cleanup is no longer a pending Phase 0 item. The destructive fork-deletion instructions were removed from [PHASE0.md](PHASE0.md) §4.
- Remaining pending items are unchanged: PyPI trusted publisher, profile bio/pins, second physical phone run and APK reinstall, external independent reproductions **0** and external expert review **0**. The Phase 0 exit criterion “all repos archived with DOIs” remains met (14/14).

### Phase 0 status update — 2026-12-24

- **Post-freeze research completed (2026-12-23): C24–C31 (`CAUSAL-RELAY-01..08`)** are committed in [`CLAIMS.md`](CLAIMS.md) with scripts, frozen splits, strict-JSON reports, figures, seeds, 95% CIs and limits, including honest negative or partial results (C25 H1–H3 not supported; C27 H1–H4 all fail on pre-registered `S_L28` with `d_k_rep` erratum disclosed and fixed in C28; C29 `R²` proxy trap; C30/C31 partial passes). Baseline 2026 remains frozen at `v5.0.0`; no Decalogy v6 layer or repo is created. All C24–C31 rows are **author-run, self-reported**; external independent empirical reproductions remain **0**.
- **Remaining Phase 0 blockers are unchanged as of 2026-12-24:** **PyPI** trusted publisher for `neuralese-sdk` (JSON API checked: HTTP **404**); profile bio (`user` scope) and repository pins (GitHub UI); second physical phone run and APK v4.0.0 reinstall (`adb devices` shows no device); external independent empirical reproductions **0**, external expert review **0**, security audit **0**. All 40 forks remain; fork deletion stays waived by owner decision.
- **Phase 0 is not complete** and no exit criterion above is upgraded by this note.

### Phase 0 status update — 2026-12-25

- **Post-freeze causal-relay series extended to C41 (`CAUSAL-RELAY-09..18`, C32–C41):** committed in [`CLAIMS.md`](CLAIMS.md) with honest nulls, reversals, and self-corrections (blind `"."` topic-routing illusion in C32; lexical-echo inversion in C33; multi-slot blind prefix/double dissociation in C34–C37; mid-layer breakthroughs in C38–C39; blind OOT `4/4` sweep in C40 with disclosed pre-registration timing deviation; and C41 same-family `Q12→Q20` ceiling `+3.2577` + 2-hop zero-text round-trip `+1.7392` + skip-layer `L20` recency/copy-head bias correcting C40's single-cause attribution, with pair-level `n=32` audit & `62.5% TGT_last` confound disclosed). `neuralese-sdk` is at `v4.2.0` (`NTP v0.1–v0.4`) and `neuralese-pocket-lab` at `v4.0.2` (declares `INTERNET` for local probes only; uninstall-first upgrade).
- **Pre-registered C42/C43 & de-numbered `DRAFT-K4-BUDGET` / `DRAFT-DIR-MAP` plans:** **`C42` (`CAUSAL-RELAY-19`)** is pre-registered at `059a5f4` (`sig=63fd306b036de603`; post-`db35c7d` audit HEAD `d8d6253` yields `2ccbea9e308abb7c` due to `_sibling_repo()`, runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`) for causal depth restoration `Q12→Q{12,16,20}`, and **`C43` (`CAUSAL-RELAY-20`)** is pre-registered at `540d07a` (`sig=f6ae738958d3accd`) for regularized L12 depth restoration (`CR-21` is staged in `bench/extract_causal_relay21_sq_l12_maps.py`). Unrun planning drafts formerly labelled `C41`/`C42` and then `C43`/`C44` are de-numbered to permanent slugs **`DRAFT-K4-BUDGET`** (matched-budget `K=4` vs repeated-`K1` on disjoint families, [`bench/PREREG_DRAFT_K4_BUDGET.md`](bench/PREREG_DRAFT_K4_BUDGET.md)) and **`DRAFT-DIR-MAP`** (direction×map interaction; see [`RESEARCH_PROGRAM_2027.md`](RESEARCH_PROGRAM_2027.md)); next free `Cxx / CAUSAL-RELAY-xx` IDs are assigned only at preregistration freeze.
- **Pre-launch author rerun audit (`2026-12-24`):** isolated author reruns matched C28 and C34 and reproduced C15 utility/checkpoint hash with `81.25%` raw inversion vs `100%` original ([`REPRODUCTION_AUDIT_2026-12-24.md`](REPRODUCTION_AUDIT_2026-12-24.md)). External independent reproductions remain **0**; **Phase 0 is not complete.**

---

*Review cadence: progress note at the start of each month; this document is revised only at phase boundaries or when a gate is passed. Feedback: open an issue or discussion on [song-nguyet.github.io](https://github.com/song-nguyet/song-nguyet.github.io).*
