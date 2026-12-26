# Neuralese Big Bets 2027 — Wave-0 Infrastructure

Shared, offline, stdlib-only helpers for the eight `DRAFT-*` studies in
[`bench/prereg/`](../prereg/README.md). They do not run experiments and do not
write claims.

## Tools

### `manifest.py` — canonical split manifest

```bash
python3 bench/big_bets/manifest.py path/to/split.json --out manifest.json
```

Prints/writes `neuralese-split-manifest-v1` with:
- `split_sha256` (canonical JSON: sorted keys, compact separators, UTF-8),
- `file_sha256` (raw file bytes),
- `item_count` when items are recognizable (`items`/`tasks` list or dict values),
- optional `split_id` / `family` metadata from the split JSON.

### `contamination.py` — cross-split duplicate/near-duplicate scan

```bash
python3 bench/big_bets/contamination.py path/to/split.json --out report.json
```

Extracts text from common split shapes (`train`/`dev`/`test` lists, `items`,
`tasks`, or a flat list) using keys such as `prompt`, `sender_prompt`, `text`,
`question`, `input`, `item`, `content`. Normalizes lowercase/whitespace and
flags:
- exact cross-split duplicates;
- near-duplicates above a token Jaccard threshold (`--threshold`, default `0.9`,
  for prompts with at least `--min-tokens`, default `3`).

Exit code is `1` when cross-split matches are found unless `--allow-overlap` is
passed; the JSON report is still written. Same-split duplicates are reported
separately. This is a screening tool, not a substitute for human review.

### `validate_result.py` — Big-Bet result envelope validation

```bash
python3 bench/big_bets/validate_result.py result.json [--split-dir path]
```

Pure-stdlib validation of the `neuralese-big-bet-result-v1` envelope:
required identity/provenance fields, split SHA-256, model manifest, seeds,
metrics, uncertainties, deviations, artifacts, evidence class, status, limits,
and optional frozen-split hash check when `--split-dir` is supplied. It does not
rerun the study or verify external artifact paths.

### Tests

```bash
python3 -m unittest bench.big_bets.test_big_bets -v
```

## Rules

- Never put real secrets, private user data, or hidden confirmatory labels in
  these fixtures.
- Record every deviation and failed run in result `deviations`; do not edit a
  frozen split silently.
- A result envelope passing this validator is only **structurally valid**; it
  is not evidence unless its study preregistration and independent-reproduction
  status are recorded in `CLAIMS.md`.
