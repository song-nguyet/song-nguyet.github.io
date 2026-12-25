#!/usr/bin/env python3
"""T05b + Tuned Lens runner (`song-nguyet.github.io/bench/`).

Part A — `T05b` Multi-Slot (K=2) Superposition Relay on the frozen `superposition-16-heldout-v1` split.
  Tests the hypothesis raised in C19: does giving the continuous channel TWO Layer-0 positions
  (matching the 3-position layout of the `B3-Top2` text prompt "<w1> or <w2>") close the gap?
  * `K2-free`       : two independently initialised relays both read the full mixture q_mix;
                      receiver sees  [prefix, c_a, " or", c_b, bridge].
  * `K2-factorized` : sender factorises q_mix into its top-2 non-negative OMP atoms (same sender
                      decoder as B3-Top2) and sends each atom's *continuous* vector through ONE
                      shared relay;  receiver sees [prefix, c(atom1), " or", c(atom2), bridge].
  * Reference rows recomputed in this run: `B3-Top2-1Pass` text and `B0` 2-pass ceiling.
  5 seeds (4001..4005), Student-t 95% CI, matched 1 receiver pass.

Part B — Least-squares affine Tuned Lens for 30-layer SmolLM2-135M.
  For every layer l in 0..28, fit an affine translator  h_29 ~ A_l h_l + b_l  (ridge, closed form) on
  hidden states from 400 training prompts whose subject words are disjoint from every held-out word,
  then decode through the model's own final RMSNorm + unembedding. Compared with the raw Logit Lens on
  held-out prompts by KL(p_final || p_lens) in bits, Top-1 agreement with the final layer, and the
  fraction of punctuation/function-word Top-1 predictions.
  This is the least-squares variant of the Tuned Lens (Belrose et al., 2023), not the KL-trained one.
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

from run_t05_superposition_and_lens import (  # noqa: E402
    TRAIN_SUPERPOSITIONS,
    UNSEEN_SUPERPOSITIONS,
    BRIDGE_CACHE_DIR,
    CrossFamily30LayerRelay,
    ExactBPETokenizer,
    ResidualSiLUBridge,
    SmolLM2Full30LayerEngine,
    canonical_json_sha256,
    decompose_concept_mixture,
    ensure_cached,
    forward_30layers_with_states_and_soft_kl_backward,
    kl_div_bits,
    l2_norm,
    mean_ci95_any,
    ridge_warmstart,
    softmax_f64,
)
from run_neuralesebench_v2_and_split_privacy import forward_split_layers  # noqa: E402

STOP_TOKENS = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "that", "as", "on", "for", "with", "be"}


def split_sha(split_id: str) -> str:
    for sp in sorted(SPLITS_DIR.glob("*.json")):
        d = json.loads(sp.read_text(encoding="utf-8"))
        if d.get("split_id") == split_id:
            return canonical_json_sha256(d)
    raise SystemExit(f"split {split_id} not frozen")


def is_function_or_punct(tok_str: str) -> bool:
    s = tok_str.replace("Ġ", " ").replace("Ċ", "\n").strip()
    return (not any(ch.isalpha() for ch in s)) or (s.lower() in STOP_TOKENS)


def train_bridge(Q: np.ndarray, S: np.ndarray, W0: np.ndarray, seed: int) -> ResidualSiLUBridge:
    bridge = ResidualSiLUBridge(W0, hidden_dim=384, seed=seed)
    rng = np.random.default_rng(seed + 77)
    tau = np.float32(0.055)
    for ep in range(12):
        perm = rng.permutation(Q.shape[0])
        lr = 0.0045 * (0.90 ** ep)
        for s_i in range(0, Q.shape[0], 256):
            idx = perm[s_i : s_i + 256]
            xb, yb = Q[idx], S[idx]
            pred, cache = bridge.forward(xb)
            lg = (pred @ yb.T) / tau
            lg -= np.max(lg, axis=1, keepdims=True)
            pr = np.exp(lg)
            pr /= np.sum(pr, axis=1, keepdims=True)
            bs = len(idx)
            pr[np.arange(bs), np.arange(bs)] -= np.float32(1.0)
            dy = (pr @ yb) / (tau * np.float32(bs)) - (np.float32(0.5 / bs) * yb)
            bridge.backward_and_step(dy, cache, lr=lr)
    return bridge


def main() -> int:
    t_all = time.perf_counter()
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    matched = json.loads((Path(BRIDGE_CACHE_DIR) / "matched3_16384.json").read_text(encoding="utf-8"))
    qwen_all = np.load(Path(BRIDGE_CACHE_DIR) / "qwen25_05b_emb_16384.npy")
    smol_all = np.load(Path(BRIDGE_CACHE_DIR) / "smollm2_135m_emb_16384.npy")
    sp_sha = split_sha("superposition-16-heldout-v1")
    print(f"[0] superposition-16-heldout-v1 sha256 = {sp_sha}", flush=True)

    word_to_q = {m[0]: m[1] for m in matched}
    holdout = set()
    for _, c1, c2, _, _, y1, y2 in UNSEEN_SUPERPOSITIONS:
        holdout.update([c1, c2, y1.strip(), y2.strip()])
    bg_rows = [m for m in matched if m[0] not in holdout]
    Q_bg = l2_norm(qwen_all[[m[1] for m in bg_rows]].astype(np.float64))
    S_bg_raw = smol_all[[m[3] for m in bg_rows]].astype(np.float64)
    S_bg = l2_norm(S_bg_raw)
    native_norm = float(np.median(np.linalg.norm(S_bg_raw, axis=1)))
    _, _, vt_q = np.linalg.svd(Q_bg - Q_bg.mean(axis=0, keepdims=True), full_matrices=False)
    V384 = vt_q[:384].T.astype(np.float32)

    def sspj(v: np.ndarray) -> np.ndarray:
        p = V384 @ (V384.T @ v.astype(np.float32))
        return (p / (np.linalg.norm(p) + 1e-8)).astype(np.float32)

    all_words = [m[0] for m in matched]
    Q_all_san = l2_norm((l2_norm(qwen_all[[m[1] for m in matched]].astype(np.float64)) @ V384) @ V384.T)
    Q_bg_san = l2_norm((Q_bg @ V384) @ V384.T)
    or_emb = engine.embed_tokens[tok.encode(" or")].astype(np.float32)

    oracle: Dict[Tuple[str, str, str], np.ndarray] = {}

    def oracle_dist(pfx: str, w: str, sfx: str) -> np.ndarray:
        k = (pfx, w, sfx)
        if k not in oracle:
            lg, _, _ = engine.forward_embeds(engine.embed_tokens[tok.encode(f"{pfx} {w}{sfx}")].astype(np.float32))
            oracle[k] = softmax_f64(lg)
        return oracle[k]

    def compile_items(raw):
        items = []
        for pfx, c1, c2, a, sfx, t1, t2 in raw:
            q_mix = float(a) * sspj(qwen_all[word_to_q[c1]]) + float(1 - a) * sspj(qwen_all[word_to_q[c2]])
            q_mix = (q_mix / (np.linalg.norm(q_mix) + 1e-8)).astype(np.float32)
            dec = decompose_concept_mixture(q_mix, Q_all_san, all_words, max_atoms=2)
            comps = dec["components"]
            w1 = comps[0]["word"] if comps else all_words[int(np.argmax(Q_all_san @ q_mix))]
            w2 = comps[1]["word"] if len(comps) > 1 else w1
            items.append({
                "pfx": pfx, "sfx": sfx, "c1": c1, "c2": c2, "alpha": a,
                "t1_id": tok.encode(t1)[0], "t2_id": tok.encode(t2)[0],
                "pfx_emb": engine.embed_tokens[tok.encode(pfx)].astype(np.float32),
                "sfx_emb": engine.embed_tokens[tok.encode(sfx)].astype(np.float32),
                "q_mix": q_mix,
                "atom1": Q_all_san[all_words.index(w1)].astype(np.float32),
                "atom2": Q_all_san[all_words.index(w2)].astype(np.float32),
                "w1": w1, "w2": w2,
                "p_star": float(a) * oracle_dist(pfx, c1, sfx) + float(1 - a) * oracle_dist(pfx, c2, sfx),
            })
        return items

    train_items = compile_items(TRAIN_SUPERPOSITIONS)
    test_items = compile_items(UNSEEN_SUPERPOSITIONS)

    def score(dists: List[np.ndarray]) -> dict:
        p1, d5, kls, mass = 0, 0, [], []
        for it, p in zip(test_items, dists):
            top5 = np.argsort(p)[-5:][::-1]
            p1 += int(int(top5[0]) in (it["t1_id"], it["t2_id"]))
            d5 += int(it["t1_id"] in top5 and it["t2_id"] in top5)
            kls.append(kl_div_bits(it["p_star"], p))
            mass.append(float(p[it["t1_id"]] + p[it["t2_id"]]) * 100.0)
        n = len(test_items)
        return {
            "primary_top1_pct": round(p1 * 100.0 / n, 2),
            "dual_top5_recall_pct": round(d5 * 100.0 / n, 2),
            "kl_bits": round(float(np.mean(kls)), 4),
            "pair_prob_mass_pct": round(float(np.mean(mass)), 2),
        }

    print("[1/4] Reference rows (B3-Top2 1-pass text, B0 2-pass ceiling)...", flush=True)
    b3_dists, b0_dists = [], []
    t_s = time.perf_counter()
    for it in test_items:
        lg, _, _ = engine.forward_embeds(engine.embed_tokens[tok.encode(f"{it['pfx']} {it['w1']} or {it['w2']}{it['sfx']}")].astype(np.float32))
        b3_dists.append(softmax_f64(lg))
    b3_ms = (time.perf_counter() - t_s) * 1000.0 / len(test_items)
    for it in test_items:
        dec = decompose_concept_mixture(it["q_mix"], Q_all_san, all_words, max_atoms=2)["components"]
        a1 = dec[0]["mixture_share_pct"] / 100.0 if len(dec) > 1 else 1.0
        b0_dists.append(a1 * oracle_dist(it["pfx"], it["w1"], it["sfx"]) + (1 - a1) * oracle_dist(it["pfx"], it["w2"], it["sfx"]))
    b3_res = {**score(b3_dists), "latency_ms_per_thought": round(b3_ms, 2), "receiver_forward_passes": 1}
    b0_res = {**score(b0_dists), "receiver_forward_passes": 2}
    print(f"  B3-Top2: {b3_res}", flush=True)

    W_proc = ridge_warmstart(Q_bg_san.astype(np.float64), S_bg, reg=12.0)
    Qb32, Sb32 = Q_bg_san.astype(np.float32), S_bg.astype(np.float32)

    def build_seq(it, ca, cb):
        return np.concatenate([it["pfx_emb"], ca[None, :], or_emb, cb[None, :], it["sfx_emb"]], axis=0)

    seeds = [4001, 4002, 4003, 4004, 4005]
    rows = {"K2_free": [], "K2_factorized": []}
    for variant in ("K2_factorized", "K2_free"):
        print(f"[2/4] Training {variant} x5 seeds...", flush=True)
        for sd in seeds:
            rel_a = CrossFamily30LayerRelay(train_bridge(Qb32, Sb32, W_proc, sd), base_norm=native_norm)
            rel_b = rel_a if variant == "K2_factorized" else CrossFamily30LayerRelay(
                train_bridge(Qb32, Sb32, W_proc, sd + 50), base_norm=native_norm
            )
            relays = [rel_a] if rel_b is rel_a else [rel_a, rel_b]
            rng = np.random.default_rng(sd + 900)
            for ep in range(6):
                order = rng.permutation(len(train_items))
                lr = 0.024 * (0.85 ** ep)
                for b0 in range(0, len(train_items), 6):
                    acc = [{k: np.zeros_like(getattr(r, k)) for k in r.names} for r in relays]
                    batch = order[b0 : b0 + 6]
                    for idx in batch:
                        it = train_items[int(idx)]
                        xa, xb = (it["atom1"], it["atom2"]) if variant == "K2_factorized" else (it["q_mix"], it["q_mix"])
                        ca, cache_a = rel_a.forward(xa)
                        cb, cache_b = rel_b.forward(xb)
                        pos_a = it["pfx_emb"].shape[0]
                        pos_b = pos_a + 1 + or_emb.shape[0]
                        _, _, dseq, _ = forward_30layers_with_states_and_soft_kl_backward(engine, build_seq(it, ca, cb), target_dist=it["p_star"])
                        ga = rel_a.grad_single(dseq[pos_a], cache_a)
                        gb = rel_b.grad_single(dseq[pos_b], cache_b)
                        if rel_b is rel_a:
                            for k in rel_a.names:
                                acc[0][k] += (ga[k] + gb[k]) / float(len(batch))
                        else:
                            for k in rel_a.names:
                                acc[0][k] += ga[k] / float(len(batch))
                                acc[1][k] += gb[k] / float(len(batch))
                    for r, g in zip(relays, acc):
                        r.step_adamw(g, lr=lr)
            t_ev = time.perf_counter()
            dists = []
            for it in test_items:
                xa, xb = (it["atom1"], it["atom2"]) if variant == "K2_factorized" else (it["q_mix"], it["q_mix"])
                lg, _, _ = engine.forward_embeds(build_seq(it, rel_a.forward(xa)[0], rel_b.forward(xb)[0]))
                dists.append(softmax_f64(lg))
            sc = {**score(dists), "latency_ms_per_thought": round((time.perf_counter() - t_ev) * 1000.0 / len(test_items), 2)}
            rows[variant].append({"seed": sd, **sc})
            print(f"  [{variant} seed {sd}] {sc}", flush=True)

    def agg(rs):
        return {k: mean_ci95_any([r[k] for r in rs], pct_clamp=(k.endswith("_pct"))) for k in
                ("primary_top1_pct", "dual_top5_recall_pct", "kl_bits", "pair_prob_mass_pct", "latency_ms_per_thought")}

    c19 = json.loads((BENCH_DIR / "t05_superposition_report.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ Part B: Tuned Lens
    print("[3/4] Fitting least-squares affine Tuned Lens L0..L28 on 400 disjoint prompts...", flush=True)
    L = engine.num_layers  # 30
    D = engine.hidden_size
    rng_p = np.random.default_rng(20261217)
    lens_bg = [m[0] for m in bg_rows if m[0].isalpha() and len(m[0]) > 2]
    train_templates = [
        "Hot is to cold, and day is to night, so {w} is to",
        "Spain is to Madrid, and Italy is to Rome, so {w} is to",
        "The word {w} reminds me of",
        "In the old story, the {w} was",
        "A short sentence about {w}:",
    ]
    train_prompts = [train_templates[int(rng_p.integers(len(train_templates)))].format(w=lens_bg[int(i)])
                     for i in rng_p.choice(len(lens_bg), size=400, replace=False)]

    def all_layer_states(ids: List[int]) -> List[np.ndarray]:
        h = engine.embed_tokens[ids].astype(np.float32)
        states = []
        for l in range(L):
            h = forward_split_layers(engine, h, l, l + 1)
            states.append(h)
        return states

    XtX = np.zeros((L - 1, D + 1, D + 1), dtype=np.float64)
    XtY = np.zeros((L - 1, D + 1, D), dtype=np.float64)
    n_rows = 0
    for pr in train_prompts:
        st = all_layer_states(tok.encode(pr))
        Y = st[L - 1][1:].astype(np.float64)  # exclude position 0 (attention sink)
        n_rows += Y.shape[0]
        for l in range(L - 1):
            X = np.concatenate([st[l][1:].astype(np.float64), np.ones((Y.shape[0], 1))], axis=1)
            XtX[l] += X.T @ X
            XtY[l] += X.T @ Y
    A = np.zeros((L - 1, D + 1, D), dtype=np.float32)
    for l in range(L - 1):
        lam = 1e-3 * float(np.mean(np.diag(XtX[l])[:D]))
        reg = lam * np.eye(D + 1)
        reg[D, D] = 0.0
        A[l] = np.linalg.solve(XtX[l] + reg, XtY[l]).astype(np.float32)
    del XtX, XtY
    print(f"  fitted on {n_rows} token positions", flush=True)

    W_U = engine.embed_tokens.astype(np.float32)

    def decode_rows(H: np.ndarray) -> np.ndarray:
        hn = engine._rmsnorm(H.astype(np.float32), engine.final_norm, engine.eps)
        lg = (hn @ W_U.T).astype(np.float64)
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        return p / p.sum(axis=1, keepdims=True)

    eval_prompts = []
    for pfx, c1, c2, _, sfx, _, _ in UNSEEN_SUPERPOSITIONS:
        eval_prompts += [f"{pfx} {c1}{sfx}", f"{pfx} {c2}{sfx}"]
    ood = sorted({c for _, c1, c2, *_ in UNSEEN_SUPERPOSITIONS for c in (c1, c2)})
    eval_prompts += [f"My favourite thing about {w} is" for w in ood]
    eval_prompts = list(dict.fromkeys(eval_prompts))

    kl_raw = np.zeros(L - 1); kl_tl = np.zeros(L - 1)
    agree_raw = np.zeros(L - 1); agree_tl = np.zeros(L - 1)
    func_raw = np.zeros(L - 1); func_tl = np.zeros(L - 1)
    n_eval = 0
    for pr in eval_prompts:
        st = all_layer_states(tok.encode(pr))
        last = slice(max(1, st[0].shape[0] - 4), st[0].shape[0])
        pf = decode_rows(st[L - 1][last])
        top_f = pf.argmax(axis=1)
        n_eval += pf.shape[0]
        for l in range(L - 1):
            H = st[l][last]
            praw = decode_rows(H)
            ptl = decode_rows(np.concatenate([H, np.ones((H.shape[0], 1), np.float32)], axis=1) @ A[l])
            for pv, klv, agv, fv in ((praw, kl_raw, agree_raw, func_raw), (ptl, kl_tl, agree_tl, func_tl)):
                klv[l] += float(np.sum(pf * (np.log2(np.maximum(pf, 1e-15)) - np.log2(np.maximum(pv, 1e-15)))))
                tp = pv.argmax(axis=1)
                agv[l] += float(np.sum(tp == top_f))
                fv[l] += float(sum(is_function_or_punct(tok.id_to_tok[int(t)]) for t in tp))
    lens_rows = []
    for l in range(L - 1):
        lens_rows.append({
            "layer": l,
            "raw_logit_lens_kl_bits": round(kl_raw[l] / n_eval, 4),
            "tuned_lens_kl_bits": round(kl_tl[l] / n_eval, 4),
            "raw_top1_agreement_pct": round(agree_raw[l] * 100.0 / n_eval, 2),
            "tuned_top1_agreement_pct": round(agree_tl[l] * 100.0 / n_eval, 2),
            "raw_function_or_punct_top1_pct": round(func_raw[l] * 100.0 / n_eval, 2),
            "tuned_function_or_punct_top1_pct": round(func_tl[l] * 100.0 / n_eval, 2),
        })

    # France/Germany waterfall comparison on the text prompt (held-out subjects)
    fg = f"{UNSEEN_SUPERPOSITIONS[12][0]} France{UNSEEN_SUPERPOSITIONS[12][4]}"
    st = all_layer_states(tok.encode(fg))
    waterfall = []
    for l in (0, 4, 8, 12, 16, 20, 24, 27, 28):
        h = st[l][-1:]
        praw = decode_rows(h)[0]
        ptl = decode_rows(np.concatenate([h, np.ones((1, 1), np.float32)], axis=1) @ A[l])[0]
        top = lambda p: [{"token": tok.id_to_tok[int(i)].replace("Ġ", " "), "prob_pct": round(float(p[i]) * 100, 2)} for i in np.argsort(p)[-3:][::-1]]  # noqa: E731
        waterfall.append({"layer": l, "raw_top3": top(praw), "tuned_top3": top(ptl)})
    pfin = decode_rows(st[L - 1][-1:])[0]
    waterfall.append({"layer": 29, "final_top3": [{"token": tok.id_to_tok[int(i)].replace("Ġ", " "), "prob_pct": round(float(pfin[i]) * 100, 2)} for i in np.argsort(pfin)[-3:][::-1]]})

    lens_path = Path(__import__("os").environ.get("TMPDIR", "/tmp")) / "smollm2_tuned_lens_lstsq_v1.npy"
    np.save(lens_path, A)
    lens_sha = hashlib.sha256(lens_path.read_bytes()).hexdigest()

    rep = {
        "task": "T05b Multi-Slot (K=2) Superposition Relay + Least-Squares Tuned Lens",
        "split_id": "superposition-16-heldout-v1",
        "split_sha256": sp_sha,
        "seeds": seeds,
        "receiver_layout": "[prefix] [slot_a] ' or' [slot_b] [bridge]  (same 3-position layout as B3-Top2 '<w1> or <w2>')",
        "per_seed": rows,
        "K2_free_5seed": agg(rows["K2_free"]),
        "K2_factorized_5seed": agg(rows["K2_factorized"]),
        "reference_this_run": {"B3_top2_or_prompt_1pass": b3_res, "B0_2pass_text_ensemble": b0_res},
        "reference_C19_K1_slot_5seed": c19["trained_superposition_relay_5seed"],
        "tuned_lens": {
            "method": "per-layer ridge affine translator h_29 ~ A_l [h_l;1], decoded by the model's final RMSNorm + tied unembedding",
            "train_prompts": len(train_prompts),
            "train_token_positions": n_rows,
            "eval_prompts": len(eval_prompts),
            "eval_positions": n_eval,
            "position_0_excluded": True,
            "translator_file_sha256": lens_sha,
            "translator_bytes": lens_path.stat().st_size,
            "per_layer": lens_rows,
            "france_waterfall": waterfall,
        },
        "runtime_seconds": round(time.perf_counter() - t_all, 2),
    }
    rep_path = BENCH_DIR / "t05b_multislot_tuned_lens_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rep_sha = hashlib.sha256(rep_path.read_bytes()).hexdigest()
    print(f"[4/4] report sha256={rep_sha}", flush=True)

    render_chart(rep, ASSETS_DIR / "t05b_multislot_and_tuned_lens.png")

    best_name = min(("K2_free", "K2_factorized"), key=lambda k: rep[f"{k}_5seed"]["kl_bits"]["mean"])
    best = rep[f"{best_name}_5seed"]
    commit = subprocess.check_output(["git", "-C", str(HUB_ROOT), "rev-parse", "HEAD"], text=True).strip()
    nb2 = {
        "schema_version": "neuralese-bench-result/2.0",
        "submission": {"id": "nb2-internal-t05b-multislot-k2-5seed", "date": "2026-12-17", "submitter": "song-nguyet", "self_reported": True,
                       "notes": f"T05b K=2 continuous slots (best variant by KL: {best_name}) vs B3-Top2 text at the same 3-position receiver layout."},
        "task": {"task_id": "T05", "split_id": "superposition-16-heldout-v1", "split_sha256": sp_sha, "seed": seeds[0],
                 "budget": {"device": f"Android {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__} (CPU)",
                            "latency_status": "measured", "latency_ms_per_thought": best["latency_ms_per_thought"]["mean"],
                            "bytes_status": "measured", "bytes_per_thought": 4608,
                            "tokens_or_flops": "1 x 30-layer SmolLM2-135M pass with 2 continuous slots + 1 ' or' token"}},
        "model": {"name": f"Qwen2.5-0.5B -> SSPJ -> 30L SmolLM2-135M, {best_name} (5-seed mean)", "family": "Qwen2 -> LlamaForCausalLM (SmolLM2)",
                  "params": 136425986, "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "dtype": "float32 (NumPy)"},
        "environment": {"os": f"{platform.system()} ({platform.release()})", "cpu": platform.machine(), "python": platform.python_version(), "numpy": np.__version__},
        "metrics": {"fidelity": {"top1_pct": best["primary_top1_pct"]["mean"], "top5_pct": best["dual_top5_recall_pct"]["mean"],
                                 "mean_target_prob_pct": best["pair_prob_mass_pct"]["mean"],
                                 "ci95": {"top1_low": best["primary_top1_pct"]["low"], "top1_high": best["primary_top1_pct"]["high"]}},
                    "cost": {"latency_ms_per_thought": best["latency_ms_per_thought"]["mean"]}},
        "baselines": [
            {"id": "B0", "status": "measured", "top1_pct": b0_res["primary_top1_pct"], "top5_pct": b0_res["dual_top5_recall_pct"], "note": f"2-pass text ensemble, KL={b0_res['kl_bits']} bits"},
            {"id": "B3", "status": "measured", "top1_pct": b3_res["primary_top1_pct"], "top5_pct": b3_res["dual_top5_recall_pct"], "mean_target_prob_pct": b3_res["pair_prob_mass_pct"], "note": f"'<w1> or <w2>' 1-pass text, KL={b3_res['kl_bits']} bits"},
        ],
        "evidence": {"command": "python3 bench/run_t05b_multislot_and_tuned_lens.py", "commit": commit,
                     "artifact_path": "bench/t05b_multislot_tuned_lens_report.json", "artifact_sha256": rep_sha},
        "caveats": [
            f"top5_pct is Dual-Target Simultaneous Top-5 recall; best-variant KL = {best['kl_bits']['mean']} bits vs B3-Top2 {b3_res['kl_bits']} bits.",
            "16 held-out two-concept mixtures, small models, one receiver; 'or' connector is a text token shared by all K=2 rows.",
            "Self-reported internal run; external independent reproductions: 0.",
        ],
        "status": "measured",
    }
    (RESULTS_DIR / "nb2-internal-t05b-multislot-k2-5seed.json").write_text(json.dumps(nb2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(BENCH_DIR / "validate_result.py"), *map(str, sorted(RESULTS_DIR.glob("*.json")))], check=True)
    print(f"T05b + Tuned Lens DONE in {rep['runtime_seconds']}s", flush=True)
    return 0


def render_chart(rep: dict, out_png: Path) -> None:
    W, H = 1440, 760
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    fb = lambda s: ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", s)  # noqa: E731
    fm = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 13)
    d.text((28, 16), "T05b MULTI-SLOT (K=2) SUPERPOSITION  &  LEAST-SQUARES TUNED LENS (SmolLM2-135M, 30 layers)", fill=(238, 244, 255), font=fb(22))
    d.rounded_rectangle([24, 60, 708, 740], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((42, 74), "1. KL(p* || p_hat) bits on 16 held-out mixtures (lower = better)", fill=(52, 211, 153), font=fb(16))
    ref = rep["reference_this_run"]
    c19 = rep["reference_C19_K1_slot_5seed"]
    bars = [
        ("K=1 slot (C19, 5 seeds)", c19["kl_bits"]["mean"], c19["dual_top5_recall_pct"]["mean"], (167, 139, 250)),
        ("K=2 free (5 seeds)", rep["K2_free_5seed"]["kl_bits"]["mean"], rep["K2_free_5seed"]["dual_top5_recall_pct"]["mean"], (52, 211, 153)),
        ("K=2 factorized (5 seeds)", rep["K2_factorized_5seed"]["kl_bits"]["mean"], rep["K2_factorized_5seed"]["dual_top5_recall_pct"]["mean"], (45, 212, 191)),
        ("B3-Top2 '<w1> or <w2>' text", ref["B3_top2_or_prompt_1pass"]["kl_bits"], ref["B3_top2_or_prompt_1pass"]["dual_top5_recall_pct"], (56, 189, 248)),
        ("B0 2-pass text (2x compute)", ref["B0_2pass_text_ensemble"]["kl_bits"], ref["B0_2pass_text_ensemble"]["dual_top5_recall_pct"], (148, 163, 184)),
    ]
    mx = max(1.5, max(b[1] for b in bars) * 1.1)
    for i, (lbl, kl, d5, col) in enumerate(bars):
        y = 112 + i * 112
        d.text((42, y), f"{lbl:<30} KL={kl:5.3f}b  Dual-Top5={d5:5.1f}%", fill=(224, 235, 255), font=fm)
        d.rounded_rectangle([42, y + 22, 42 + max(6, int(min(1.0, kl / mx) * 620)), y + 44], radius=5, fill=col)
        d.rounded_rectangle([42, y + 52, 42 + max(6, int(d5 / 100.0 * 620)), y + 66], radius=4, fill=(251, 191, 36))
    d.rounded_rectangle([732, 60, 1416, 740], radius=12, fill=(12, 19, 36), outline=(37, 54, 94), width=2)
    d.text((750, 74), "2. Raw Logit Lens vs Tuned Lens: KL to final layer (bits)", fill=(56, 189, 248), font=fb(16))
    rows = rep["tuned_lens"]["per_layer"]
    mxk = max(r["raw_logit_lens_kl_bits"] for r in rows) * 1.05
    x0, y0, w, h = 790, 120, 600, 380
    d.line([x0, y0 + h, x0 + w, y0 + h], fill=(80, 100, 140)); d.line([x0, y0, x0, y0 + h], fill=(80, 100, 140))
    for key, col in (("raw_logit_lens_kl_bits", (248, 113, 113)), ("tuned_lens_kl_bits", (52, 211, 153))):
        pts = [(x0 + int(r["layer"] / 28 * w), y0 + h - int(r[key] / mxk * h)) for r in rows]
        d.line(pts, fill=col, width=3)
    d.text((x0, y0 + h + 8), "L0", fill=(143, 165, 212), font=fm); d.text((x0 + w - 24, y0 + h + 8), "L28", fill=(143, 165, 212), font=fm)
    d.text((x0 + 10, y0 + 4), f"max {mxk:.1f} bits", fill=(143, 165, 212), font=fm)
    d.text((750, 530), "red = raw Logit Lens    green = least-squares Tuned Lens", fill=(224, 235, 255), font=fm)
    for j, l in enumerate((0, 8, 16, 24, 28)):
        r = rows[l]
        d.text((750, 560 + j * 30), f"L{l:02d} KL {r['raw_logit_lens_kl_bits']:6.2f} -> {r['tuned_lens_kl_bits']:6.2f}b | agree {r['raw_top1_agreement_pct']:5.1f}% -> {r['tuned_top1_agreement_pct']:5.1f}% | punct {r['raw_function_or_punct_top1_pct']:5.1f}% -> {r['tuned_function_or_punct_top1_pct']:5.1f}%", fill=(224, 235, 255), font=fm)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)


if __name__ == "__main__":
    raise SystemExit(main())
