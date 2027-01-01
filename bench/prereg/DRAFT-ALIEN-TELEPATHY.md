# DRAFT-ALIEN-TELEPATHY — Zero-Shared-Tokenizer First-Contact Latent Mapping

**Status:** design draft / synthetic prototype only · 2027-01-01 · not frozen · no claim assigned

## A. Identity and scope
- **Study ID:** `DRAFT-ALIEN-TELEPATHY` (no `Cxx` until freeze).
- **Scope:** exploratory "first-contact" protocol question: can two unpaired latent spaces with no
  shared tokenizer be aligned for zero-shot message exchange?
- **Non-claims:** no alien/extraterrestrial implication, no privacy/security claim, no universal
  translation claim; synthetic prototype only.

## B. Question and hypotheses
- **Question:** from unpaired latent observations alone (no paired samples, no task labels), how much
  of a hidden inter-species mapping can a label-free Gaussian optimal-transport map recover?
- **H1 (candidate):** on anisotropic synthetic species, a label-free Gaussian OT map recovers
  held-out paired alignment (mean centered cosine above pilot-calibrated threshold) where raw/random
  controls do not.
- **H2 (active beacon handshake):** if both species observe a small shared paired beacon set
  (e.g., 16 synthetic beacon patterns), orthogonal Procrustes recovers the orthogonal correspondence
  on held-out pairs (cosine >0.99) even in the isotropic regime.
- **Null:** passive Gaussian OT only matches marginal covariances; unknown rotation is unidentifiable
  without anchors (negative kept as a finding).
- **Stop rule:** report passive and active protocols separately; never present beacon-assisted
  alignment as passive zero-shot telepathy.

## C. Data and split
- Synthetic species: source/target latent Gaussians with hidden orthogonal mixing + scale; unpaired
  fit draws, paired held-out evaluation only for scoring; isotropic vs anisotropic regimes.
- Seeds, dimensions, sample sizes, canonical split hash frozen in the report.

## D. Models and systems
- Phase 1: synthetic NumPy prototype (`bench/alien_telepathy_prototype.py`), no real models.
- Future freeze candidate: real cached model pairs with unseen layers/pairs and a frozen protocol.

## E. Controls and matched resources
- Identity map, random orthogonal map, isotropic regime; equal fit/eval sample counts and seed list.

## F. Outcomes
- Centered cosine and centered R² of held-out paired evaluation; seed-level rows; no composite score.

## G. Reproducibility and artifacts
- Source commit, split hash, raw per-seed rows, aggregate report, gate blockers, limits.

## H. Freeze gate
- Freeze only after real-model pilots, frozen protocol/split, owner approval, custodian, reveal rule,
  and external reviewer contact. Synthetic evidence can never authorize a claim.
