# DRAFT-ALIEN-TELEPATHY — synthetic first-contact prototype

**Status (2027-01-01):** synthetic development prototype only; **not frozen**; no claim.
**Evidence class:** `internal_self_reported` · development_only=true · confirmatory_claim=false.

- Module: `bench/alien_telepathy_prototype.py` (pure NumPy, reuses `bench/transport_maps.py`).
- Report: `bench/results/alien_telepathy_synthetic_pilot_v1.json` (schema-valid Big-Bet envelope, SHA-256 `a596cacc0647f7fa4618f4d39a1aa2cb061557e0f25cb61b792a6d2081055168`).
- Gate: `bench/alien_telepathy_freeze_gate.json` — `freeze_ready: false` (synthetic prototype, no real
  model pair, no protocol freeze, approval/prereg/hidden-split/custodian/reveal/reviewer missing).
- Setup: two synthetic latent "species" with hidden orthogonal mixing (`DIM=6`), 128 unpaired fit
  observations per species, 64 paired held-out evaluation samples, 5 seeds (`20261230..20260103`);
  regimes: anisotropic scales vs isotropic.
- Result (descriptive, dev-only): passive label-free Gaussian OT map held-out centered cosine mean
  **0.1766** (anisotropic) and **0.0837** (isotropic), with negative R² (`-0.631`, `-0.980`).
  **Negative:** Bures–Wasserstein/Gaussian OT matches marginals but does not recover an unknown
  orthogonal latent correspondence; isotropic case is unidentifiable by design.
- **Active beacon handshake:** when both species observe 16 paired synthetic beacon patterns,
  orthogonal Procrustes recovers the mapping on held-out pairs perfectly: mean centered cosine
  **1.000000**, mean R² **1.000000** in both regimes. This is an active protocol (shared beacon
  round) — **not** passive zero-shot telepathy; no claim beyond the synthetic prototype.

- **Beacon robustness sweep** (`DIM=6`, anisotropic regime, mean centered cosine over 5 seeds):
  size 0 → 0.000; size 2 → ~0.45–0.49; size 4 → ~0.46–0.80; size 8 → **1.000 / 0.9999 / 0.9978**
  (noise 0 / 0.05 / 0.2); size 16 → **1.000 / 0.9999 / 0.9982**; size 32 → **1.000 / 1.000 / 0.9993**.
  Eight paired beacons suffice for exact recovery at DIM=6; noise 0.2 still >0.99. Synthetic only.

- **Passive spectral / third-moment method (non-Gaussian synthetic species):** spectral covariance
  alignment with third-moment sign disambiguation reaches mean centered cosine **0.818678** and mean
  R² **0.683627** (identity control cosine `-0.0066`) across 5 seeds on skewed exponential synthetic
  latents. This is a passive label-free improvement over Gaussian OT on this synthetic setup, but it
  assumes non-Gaussian skew for sign recovery and remains synthetic-only; no real-model claim.
- No telepathy/universal-translation/security claim.

## Reproduce

```bash
python3 -m unittest bench.test_alien_telepathy_prototype -v
python3 bench/alien_telepathy_prototype.py --source-commit <commit>
python3 bench/big_bets/validate_result.py bench/results/alien_telepathy_synthetic_pilot_v1.json
```

Next required steps: try anchor/shared-protocol or higher-order methods on synthetic data, then real
cached model pairs only if a real pilot is feasible; freeze gate stays blocked regardless.
