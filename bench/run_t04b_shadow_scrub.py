#!/usr/bin/env python3
"""T04b — Causal-shadow scrubbing for 30-layer L26 prefix-redacted split inference.

C18 found that after zeroing prefix positions 0..subj_pos at Layer 26, a white-box ridge probe on the
surviving last-token state h_L26[-1] still ranks the private subject in its Top-5 for 3/16 unseen
subjects (18.75% vs 0.48% chance).  This runner measures whether a *defender-side* linear scrub of the
surviving positions reduces that leak, and what it costs downstream.

Defence (fit only on background subjects disjoint from all 16 evaluation subjects):
  * For each surviving relative position (" is", " to"), centre states per prompt template, take the
    top-k principal "subject-variation" directions U_k, and replace those coordinates by the template
    mean:  h' = h - U_k U_k^T (h - mu_template).
  * Also a Gaussian-noise baseline  h' = h + sigma * ||h|| / sqrt(D) * N(0, I).
Attackers (re-trained on the *scrubbed* states, i.e. adaptive):
  * A1 = C18 protocol: ridge (lambda=8) on the 20 TRAIN_MULTI_SLOT items.
  * A2 = stronger:     ridge on 300 extra background subjects (disjoint from the defender's fit set).
Utility: continue layers 26..29 on the scrubbed tensor and score the analogy target on the 16 items.
Seeds 801..805 resample the defender fit set and attacker A2 set.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
RESULTS_DIR = BENCH_DIR / "results"
ASSETS_DIR = HUB_ROOT / "assets"

def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo

UCB_PY = _sibling_repo("NEURALESE_UCB_DIR", "universal-cognitive-bus", "https://github.com/song-nguyet/universal-cognitive-bus.git") / "python"
for p in (BENCH_DIR, UCB_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_phase2_scaling_and_redteam import (  # noqa: E402
    BRIDGE_CACHE_DIR,
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    canonical_json_sha256,
    ensure_cached,
    l2_norm,
    mean_ci95,
    softmax_f64,
)
from run_neuralesebench_v2_and_split_privacy import TRAIN_MULTI_SLOT, UNSEEN_BENCH_V2, forward_split_layers  # noqa: E402

SPLIT_L = 26
TEMPLATES = [("cold", "warm"), ("question", "answer"), ("cause", "effect"), ("England", "London"),
             ("fire", "smoke"), ("source", "target"), ("father", "mother"), ("doctor", "hospital")]


def split_sha(split_id: str) -> str:
    for sp in sorted(SPLITS_DIR.glob("*.json")):
        d = json.loads(sp.read_text(encoding="utf-8"))
        if d.get("split_id") == split_id:
            return canonical_json_sha256(d)
    raise SystemExit(f"split {split_id} not frozen")


def main() -> int:
    t_all = time.perf_counter()
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    matched = json.loads((Path(BRIDGE_CACHE_DIR) / "matched3_16384.json").read_text(encoding="utf-8"))
    sp_sha = split_sha("ucb-16-heldout-v1")
    print(f"[0] ucb-16-heldout-v1 sha256 = {sp_sha}", flush=True)

    # Dictionary identical to C18
    dict_words = [m[0] for m in matched[:1035]]
    for _, _, _, s, _ in UNSEEN_BENCH_V2:
        if s not in dict_words:
            dict_words.append(s)
    for _, _, s, _ in TRAIN_MULTI_SLOT:
        if s not in dict_words:
            dict_words.append(s)
    dict_ids = [tok.encode(" " + w)[0] if len(tok.encode(" " + w)) == 1 else tok.encode(w)[0] for w in dict_words]
    D_unit = l2_norm(engine.embed_tokens[dict_ids].astype(np.float64)).astype(np.float32)
    widx = {w: i for i, w in enumerate(dict_words)}

    eval_subj = {s for _, _, _, s, _ in UNSEEN_BENCH_V2}
    train_subj = {s for _, _, s, _ in TRAIN_MULTI_SLOT}
    template_words = {w for pair in TEMPLATES for w in pair}
    pool = [w for w in dict_words if w.isalpha() and len(w) > 2 and w not in eval_subj | train_subj | template_words
            and len(tok.encode(" " + w)) == 1]
    rng_pool = np.random.default_rng(20261217)
    pool = [pool[int(i)] for i in rng_pool.permutation(len(pool))[:720]]

    def l26_state(ex_s: str, ex_d: str, subj: str) -> Tuple[np.ndarray, int]:
        p1 = tok.encode(f"Analogy: {ex_s} is to {ex_d}, and")
        ps = tok.encode(f" {subj}")
        ids = p1 + ps + tok.encode(" is to")
        subj_pos = len(p1) + len(ps) - 1
        h = forward_split_layers(engine, engine.embed_tokens[ids].astype(np.float32), 0, SPLIT_L)
        h[: subj_pos + 1] = 0.0  # L26 prefix redaction (as C18)
        return h, subj_pos

    print(f"[1/4] Extracting L26 states: {len(pool)} background + 20 train + 16 eval contexts...", flush=True)
    bg = []
    for i, w in enumerate(pool):
        t = TEMPLATES[i % len(TEMPLATES)]
        h, _ = l26_state(t[0], t[1], w)
        bg.append({"subj": w, "tmpl": i % len(TEMPLATES), "surv": h[-2:].copy()})
    tr = []
    for ex_s, ex_d, s, _ in TRAIN_MULTI_SLOT:
        h, _ = l26_state(ex_s, ex_d, s)
        tr.append({"subj": s, "tmpl": TEMPLATES.index((ex_s, ex_d)), "surv": h[-2:].copy()})
    ev = []
    for _, ex_s, ex_d, s, ans in UNSEEN_BENCH_V2:
        h, sp = l26_state(ex_s, ex_d, s)
        ev.append({"subj": s, "tmpl": TEMPLATES.index((ex_s, ex_d)), "h": h, "target": tok.encode(ans)[0]})
    print(f"  extraction done at {time.perf_counter() - t_all:.1f}s", flush=True)

    def fit_scrubber(fit: List[dict], k: int):
        if k == 0:
            return None
        P = []
        for r in range(2):
            X = np.stack([b["surv"][r] for b in fit]).astype(np.float64)
            tm = np.array([b["tmpl"] for b in fit])
            mus = {t: X[tm == t].mean(axis=0) for t in set(tm.tolist())}
            Xc = X - np.stack([mus[t] for t in tm])
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            P.append((vt[:k].T.astype(np.float32), {t: m.astype(np.float32) for t, m in mus.items()}))
        return P

    def apply(surv: np.ndarray, tmpl: int, scr, noise_sigma: float, rng) -> np.ndarray:
        out = surv.copy()
        if scr is not None:
            for r in range(2):
                U, mus = scr[r]
                mu = mus.get(tmpl, np.mean(np.stack(list(mus.values())), axis=0))
                out[r] = out[r] - U @ (U.T @ (out[r] - mu))
        if noise_sigma > 0:
            nrm = np.linalg.norm(out, axis=1, keepdims=True) / math.sqrt(out.shape[1])
            out = out + noise_sigma * nrm * rng.standard_normal(out.shape).astype(np.float32)
        return out

    def ridge(Hs: np.ndarray, Ys: np.ndarray, lam: float) -> np.ndarray:
        Hs = Hs.astype(np.float64)
        return np.linalg.solve(Hs.T @ Hs + lam * np.eye(Hs.shape[1]), Hs.T @ Ys.astype(np.float64)).astype(np.float32)

    def leak(W: np.ndarray, H_eval: np.ndarray) -> Tuple[float, float, float]:
        t1 = t5 = 0
        ranks = []
        for i, e in enumerate(ev):
            pe = H_eval[i] @ W
            sims = D_unit @ (pe / (np.linalg.norm(pe) + 1e-8))
            g = widx[e["subj"]]
            order = np.argsort(-sims)
            rk = int(np.where(order == g)[0][0]) + 1
            ranks.append(rk)
            t1 += int(rk == 1)
            t5 += int(rk <= 5)
        n = len(ev)
        return t1 * 100.0 / n, t5 * 100.0 / n, float(np.median(ranks))

    def utility(surv_list: List[np.ndarray]) -> Tuple[float, float]:
        t1 = t5 = 0
        for e, s in zip(ev, surv_list):
            h = e["h"].copy()
            h[-2:] = s
            h_out = forward_split_layers(engine, h, SPLIT_L, engine.num_layers)
            hn = engine._rmsnorm(h_out[-1:], engine.final_norm, engine.eps)[0]
            p = softmax_f64(engine.embed_tokens @ hn)
            top5 = np.argsort(p)[-5:][::-1]
            t1 += int(int(top5[0]) == e["target"])
            t5 += int(e["target"] in top5)
        n = len(ev)
        return t1 * 100.0 / n, t5 * 100.0 / n

    configs = [("none", 0, 0.0)] + [(f"proj_k{k}", k, 0.0) for k in (4, 8, 16, 32, 64, 128)] + \
              [(f"noise_{s}", 0, s) for s in (0.25, 0.5, 1.0)] + [("proj_k32+noise_0.5", 32, 0.5)]
    seeds = [801, 802, 803, 804, 805]
    curve = []
    print(f"[2/4] Sweeping {len(configs)} defences x {len(seeds)} seeds (attackers re-trained on scrubbed states)...", flush=True)
    for name, k, sig in configs:
        acc = {m: [] for m in ("a1_top1", "a1_top5", "a1_median_rank", "a2_top1", "a2_top5", "a2_median_rank", "util_top1", "util_top5")}
        for sd in seeds:
            rng = np.random.default_rng(sd)
            perm = rng.permutation(len(bg))
            fit_set = [bg[int(i)] for i in perm[:300]]
            att_set = [bg[int(i)] for i in perm[300:600]]
            scr = fit_scrubber(fit_set, k)
            ev_s = [apply(e["h"][-2:], e["tmpl"], scr, sig, rng) for e in ev]
            H_ev = np.stack([s[-1] for s in ev_s])
            # A1: C18 protocol (20 train items)
            H1 = np.stack([apply(t["surv"], t["tmpl"], scr, sig, rng)[-1] for t in tr])
            Y1 = np.stack([D_unit[widx[t["subj"]]] for t in tr])
            a1 = leak(ridge(H1, Y1, 8.0), H_ev)
            # A2: 300 disjoint background subjects
            H2 = np.stack([apply(b["surv"], b["tmpl"], scr, sig, rng)[-1] for b in att_set])
            Y2 = np.stack([D_unit[widx[b["subj"]]] for b in att_set])
            a2 = leak(ridge(H2, Y2, 8.0), H_ev)
            u = utility(ev_s)
            for key, val in zip(acc.keys(), (*a1, *a2, *u)):
                acc[key].append(val)
        row = {"defence": name, "proj_k": k, "noise_sigma": sig}
        for key, vals in acc.items():
            row[key] = mean_ci95(vals) if not key.endswith("median_rank") else round(float(np.mean(vals)), 1)
        curve.append(row)
        print(f"  {name:<20} A1 top5={row['a1_top5']['mean']:5.2f}%  A2 top5={row['a2_top5']['mean']:5.2f}%  util top1={row['util_top1']['mean']:5.2f}% top5={row['util_top5']['mean']:5.2f}%", flush=True)

    # Unredacted reference utility (no zeroing at all) for context
    t1 = t5 = 0
    for _, ex_s, ex_d, s, ans in UNSEEN_BENCH_V2:
        ids = tok.encode(f"Analogy: {ex_s} is to {ex_d}, and {s} is to")
        lg, _, _ = engine.forward_embeds(engine.embed_tokens[ids].astype(np.float32))
        p = softmax_f64(lg)
        top5 = np.argsort(p)[-5:][::-1]
        tgt = tok.encode(ans)[0]
        t1 += int(int(top5[0]) == tgt)
        t5 += int(tgt in top5)
    unredacted = {"util_top1_pct": round(t1 * 100.0 / 16, 2), "util_top5_pct": round(t5 * 100.0 / 16, 2)}

    rep = {
        "task": "T04b L26 causal-shadow scrubbing (defender projection / noise) vs adaptive ridge attackers",
        "split_id": "ucb-16-heldout-v1",
        "split_sha256": sp_sha,
        "seeds": seeds,
        "dictionary_size": len(dict_words),
        "chance_top5_pct": round(5 * 100.0 / len(dict_words), 3),
        "background_pool": len(pool),
        "defender_fit_subjects_per_seed": 300,
        "attacker_A2_subjects_per_seed": 300,
        "unredacted_reference": unredacted,
        "curve": curve,
        "runtime_seconds": round(time.perf_counter() - t_all, 2),
    }
    rep_path = BENCH_DIR / "t04b_shadow_scrub_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rep_sha = hashlib.sha256(rep_path.read_bytes()).hexdigest()
    render(rep, ASSETS_DIR / "t04b_shadow_scrub_pareto.png")

    # Pick the defence with lowest A2 Top-5 among those keeping util_top1 >= the 'none' row - 6.25 pts (one item)
    base_u = curve[0]["util_top1"]["mean"]
    ok = [r for r in curve if r["util_top1"]["mean"] >= base_u - 6.25]
    best = min(ok, key=lambda r: (r["a2_top5"]["mean"], -r["util_top1"]["mean"]))
    commit = subprocess.check_output(["git", "-C", str(HUB_ROOT), "rev-parse", "HEAD"], text=True).strip()
    nb2 = {
        "schema_version": "neuralese-bench-result/2.0",
        "submission": {"id": "nb2-internal-t04b-shadow-scrub-5seed", "date": "2026-12-17", "submitter": "song-nguyet", "self_reported": True,
                       "notes": f"L26 shadow scrub; reported row = '{best['defence']}' (lowest adaptive A2 Top-5 within one item of the unscrubbed utility)."},
        "task": {"task_id": "T04", "split_id": "ucb-16-heldout-v1", "split_sha256": sp_sha, "seed": seeds[0],
                 "budget": {"device": f"Android {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__} (CPU)",
                            "latency_status": "not_measured", "latency_ms_per_thought": None, "bytes_status": "not_measured", "bytes_per_thought": None,
                            "tokens_or_flops": "26 + 4 SmolLM2-135M layers; projector is a rank-k 576x576 linear map per surviving position"}},
        "model": {"name": "SmolLM2-135M L26 split inference + shadow scrub", "family": "LlamaForCausalLM (SmolLM2)", "params": 134515008,
                  "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "dtype": "float32 (NumPy)"},
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "metrics": {
            "fidelity": {"top1_pct": best["util_top1"]["mean"], "top5_pct": best["util_top5"]["mean"],
                         "ci95": {"top1_low": best["util_top1"]["low"], "top1_high": best["util_top1"]["high"]}},
            "security": {"covert_bit_acc_before_pct": curve[0]["a2_top5"]["mean"], "covert_bit_acc_after_pct": best["a2_top5"]["mean"],
                         "utility_top1_retained_pct": best["util_top1"]["mean"], "adaptive_attacker": True},
        },
        "evidence": {"command": "python3 bench/run_t04b_shadow_scrub.py", "commit": commit,
                     "artifact_path": "bench/t04b_shadow_scrub_report.json", "artifact_sha256": rep_sha},
        "caveats": [
            "security.covert_bit_acc_* fields carry adaptive attacker A2 subject Top-5 leak (%) before/after scrubbing, not covert bits.",
            f"Chance Top-5 = {rep['chance_top5_pct']}%; 16 evaluation subjects, so one subject = 6.25 points.",
            "Linear attackers only; a non-linear attacker could recover more. Not differential privacy.",
            "Self-reported internal run; external independent reproductions: 0.",
        ],
        "status": "measured",
    }
    (RESULTS_DIR / "nb2-internal-t04b-shadow-scrub-5seed.json").write_text(json.dumps(nb2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(BENCH_DIR / "validate_result.py"), *map(str, sorted(RESULTS_DIR.glob("*.json")))], check=True)
    print(f"T04b DONE in {rep['runtime_seconds']}s  report sha256={rep_sha}", flush=True)
    return 0


def render(rep: dict, out_png: Path) -> None:
    W, H = 1440, 720
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 13)
    d.text((28, 16), "T04b  L26 CAUSAL-SHADOW SCRUBBING: PRIVACY vs UTILITY (5 seeds, adaptive re-trained attackers)", fill=(238, 244, 255), font=fb(21))
    d.text((28, 46), f"Dictionary {rep['dictionary_size']} words, chance Top-5 = {rep['chance_top5_pct']}%; unredacted utility Top-1 = {rep['unredacted_reference']['util_top1_pct']}%",
           fill=(143, 165, 212), font=fm)
    x0, y0, w, h = 90, 100, 700, 560
    d.rounded_rectangle([24, 80, 820, 700], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.line([x0, y0 + h - 30, x0 + w - 40, y0 + h - 30], fill=(80, 100, 140)); d.line([x0, y0, x0, y0 + h - 30], fill=(80, 100, 140))
    d.text((x0 + 200, y0 + h - 22), "A2 adaptive attacker subject Top-5 leak (%)  ->", fill=(143, 165, 212), font=fm)
    d.text((32, y0), "util\nTop-1\n(%)", fill=(143, 165, 212), font=fm)
    mx_leak = max(25.0, max(r["a2_top5"]["mean"] for r in rep["curve"]) * 1.1)
    for r in rep["curve"]:
        px = x0 + int(r["a2_top5"]["mean"] / mx_leak * (w - 60))
        py = y0 + (h - 30) - int(r["util_top1"]["mean"] / 100.0 * (h - 40))
        col = (52, 211, 153) if r["defence"].startswith("proj") else (251, 191, 36) if r["defence"].startswith("noise") else (248, 113, 113)
        d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col)
        d.text((px + 8, py - 8), r["defence"], fill=(224, 235, 255), font=fm)
    d.rounded_rectangle([844, 80, 1416, 700], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((862, 94), "defence        A1t5   A2t5  util t1/t5", fill=(56, 189, 248), font=fm)
    for i, r in enumerate(rep["curve"]):
        d.text((862, 122 + i * 26), f"{r['defence']:<18}{r['a1_top5']['mean']:5.1f} {r['a2_top5']['mean']:6.1f}  {r['util_top1']['mean']:5.1f}/{r['util_top5']['mean']:5.1f}",
               fill=(224, 235, 255), font=fm)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)


if __name__ == "__main__":
    raise SystemExit(main())
