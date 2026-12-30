# Wave-5 deterministic pilot reproduction self-check

`bench/wave5_reproduce_check.py` regenerates the 7 deterministic synthetic Wave-5 envelopes
(U1/U4/U5/U6/U7/U8/U9) from their committed source commit `f016863` and seed `[7]`, then compares
parsed JSON to the committed artifacts under `bench/results/`.

Current check: **7/7 matched, 0 mismatched, 0 missing** (`bench/results/wave5_reproduction_check_v1.json`).

Scope and limits:
- Internal reproducibility check only; it is **not** an external independent reproduction, which
  remains 0.
- Excludes the CPU-timed pilot (`wave5_u5_lifelong_cpu_pilot_v1.json`, wall-clock timing) and the
  real-activation pilots (U2/U3, require external per-cell `.npz` inputs).
- A tampered JSON file is detected by the test suite (`test_tampered_envelope_is_reported`).

Run:

```bash
python3 bench/wave5_reproduce_check.py \
  --results-dir bench/results \
  --out-report bench/results/wave5_reproduction_check_v1.json
python3 -m unittest bench.test_wave5_reproduce_check -v
```
