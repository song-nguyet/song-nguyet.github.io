# DRAFT-ALIEN-TELEPATHY — synthetic first-contact prototype

**Status (2027-01-01):** synthetic development prototype only; **not frozen**; no claim.
**Evidence class:** `internal_self_reported` · development_only=true · confirmatory_claim=false.

- Module: `bench/alien_telepathy_prototype.py` (pure NumPy, reuses `bench/transport_maps.py`).
- Report: `bench/results/alien_telepathy_synthetic_pilot_v1.json` (schema-valid Big-Bet envelope).
- Gate: `bench/alien_telepathy_freeze_gate.json` — `freeze_ready: false` (synthetic prototype, no real
  model pair, no protocol freeze, approval/prereg/hidden-split/custodian/reveal/reviewer missing).
- Setup: two synthetic latent "species" with hidden orthogonal mixing (`DIM=6`), 128 unpaired fit
  observations per species, 64 paired held-out evaluation samples, 5 seeds (`20261230..20260103`);
  regimes: anisotropic scales vs isotropic.
- Result (descriptive, dev-only): label-free Gaussian OT map held-out centered cosine mean **0.1766**
  (anisotropic) and **0.0837** (isotropic), below identity/random controls' meaningful levels and with
  negative R² (`-0.631`, `-0.980`). **Negative:** Bures–Wasserstein/Gaussian OT matches marginals but
  does not recover an unknown orthogonal latent correspondence; isotropic case is unidentifiable by
  design. No telepathy/universal-translation/security claim.

## Reproduce

```bash
python3 -m unittest bench.test_alien_telepathy_prototype -v
python3 bench/alien_telepathy_prototype.py --source-commit <commit>
python3 bench/big_bets/validate_result.py bench/results/alien_telepathy_synthetic_pilot_v1.json
```

Next required steps: try anchor/shared-protocol or higher-order methods on synthetic data, then real
cached model pairs only if a real pilot is feasible; freeze gate stays blocked regardless.
