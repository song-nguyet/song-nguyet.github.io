#!/usr/bin/env python3
"""Extract & cache assets for `CAUSAL-RELAY-33` (C56):
  1. Reverse cross-family zero-dict byte-span neutral alignment maps INTO `Pythia-70M` (`GPT-NeoX`):
       - `SmolLM2-135M L18 -> Pythia-70M L{2, 4}` (`1,294` fit / `180` val pairs)
       - `Qwen2.5-0.5B L12 -> Pythia-70M L{2, 4}` (`1,355` fit / `197` val pairs)
     completing ALL `6/6` directed cross-family pairs among `{Pythia-70M, SmolLM2-135M, Qwen2.5-0.5B}`.
  2. `Pythia-70M` receiver boundary states (`L2` = 4L remaining, `L4` = 2L remaining) on the
     single-token-intact `v2` train (`62` items / `31` pairs), `v2` held-out (`62` items / `31` pairs),
     and `OOT` (`24` items / `12` pairs) splits (`len(encode(' '+target))==1 and len(encode(' '+alt))==1`,
     matching CR27's exact single-token filter), plus `SmolLM2 L18` and `Qwen2.5 L12` `K=4 tail4`
     sender features.
  3. Strict `v2` TRAIN-SPLIT ONLY (`train_tasks`, zero held-out touch!) plain-text `B0_train`
     target-vs-alt log-prob margins for `Pythia-70M`, `SmolLM2-135M`, and `Qwen2.5-0.5B`, used as
     zero-leakage model capability priors in the 6-fold Leave-One-Directed-Pair-Out (LOPO)
     3-Family Mechanistic Relay Atlas.

PARITY DISCLOSURE: `pytorch_reference_parity_verified: false` (PyTorch/Transformers/Safetensors
absent on Android Termux; pinned manifest at `bench/dev/pythia70m_checkpoint_manifest.json`).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HUB_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = HUB_ROOT / "bench"
SPLITS_DIR = BENCH_DIR / "splits"
MANIFEST_PATH = BENCH_DIR / "dev" / "pythia70m_checkpoint_manifest.json"


def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo


JKO_PY = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git") / "python"
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import canonical_json_sha256, file_sha256  # noqa: E402
from extract_causal_relay11_prefix import pack_ragged  # noqa: E402
from extract_causal_relay15_neutral_maps import fit_maps_for_layer  # noqa: E402
from extract_causal_relay17_oot_prefix import strip_oot_cue  # noqa: E402
from extract_causal_relay27_pythia import PYTHIA_DIR, PYTHIA_REV, PYTHIA_SHAS, _byte_spans, _pythia_b0  # noqa: E402
from full_30layer_latent_cot_benchmark import (  # noqa: E402
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
)
from gpt_neox_streaming import Pythia70MEngine  # noqa: E402
from qwen25_streaming import (  # noqa: E402
    _layer_forward_single,
    _load_header,
    _load_qwen_layer,
    _rope_tables,
    bf16_bytes_to_f32,
    bf16_rows_to_f32,
    rmsnorm,
)
from run_causal_relay02 import EXPECTED_SPLIT_SHA, FAMILIES, QWEN_DIR, TMP_ROOT  # noqa: E402
from run_causal_relay04_stitching import EXPECTED_OOT_SHA, OOT_FAMILIES  # noqa: E402
from run_causal_relay06_residual_stitch import EXPECTED_NEUTRAL_SHA  # noqa: E402
from run_causal_relay12_k4_dualbasis import select_k4_slots  # noqa: E402
from run_causal_relay_audit import forward_hooked, log_softmax_f64  # noqa: E402

CACHE_DIR = TMP_ROOT / "causal_relay_33_cache"
DST_LAYERS = (2, 4)


def _ensure_pinned_pythia() -> None:
    PYTHIA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["revision"] == PYTHIA_REV
    for fn, exp_sha in PYTHIA_SHAS.items():
        assert manifest["files"][fn]["sha256"] == exp_sha
        fp = PYTHIA_DIR / fn
        if not fp.is_file() or file_sha256(fp) != exp_sha:
            url = f"https://huggingface.co/EleutherAI/pythia-70m/resolve/{PYTHIA_REV}/{fn}"
            print(f"[CR33 extract] Fetching pinned {fn} @ {PYTHIA_REV[:10]}...", flush=True)
            tmp_fp = fp.with_suffix(fp.suffix + ".part")
            urllib.request.urlretrieve(url, tmp_fp)
            got_sha = file_sha256(tmp_fp)
            assert got_sha == exp_sha, f"SHA-256 mismatch for {fn}: expected {exp_sha}, got {got_sha}"
            tmp_fp.replace(fp)


def _single_token_filter(tok: ExactBPETokenizer, tasks: List[Dict[str, Any]]) -> Tuple[List[int], int]:
    kept_idxs: List[int] = []
    skipped = 0
    for idx, t in enumerate(tasks):
        ti = tok.encode(" " + t["target"])
        ai = tok.encode(" " + t["alt_target"])
        if len(ti) == 1 and len(ai) == 1:
            kept_idxs.append(idx)
        else:
            skipped += 1
    return kept_idxs, skipped


def main() -> int:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_pinned_pythia()

    neu = json.loads((SPLITS_DIR / "relay_neutral_align_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    assert canonical_json_sha256(neu) == EXPECTED_NEUTRAL_SHA
    assert canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA
    assert canonical_json_sha256(oot) == EXPECTED_OOT_SHA

    p_tok = ExactBPETokenizer(str(PYTHIA_DIR / "tokenizer.json"))
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))

    tr_keep, tr_skip = _single_token_filter(p_tok, v2["train_tasks"])
    ho_keep, ho_skip = _single_token_filter(p_tok, v2["heldout_tasks"])
    oo_keep, oo_skip = _single_token_filter(p_tok, oot["tasks"])
    assert len(tr_keep) == 62 and len(ho_keep) == 62 and len(oo_keep) == 24
    print(f"[CR33 extract] Pythia single-token intact items: tr={len(tr_keep)}/64, ho={len(ho_keep)}/64, oot={len(oo_keep)}/24", flush=True)

    # Byte-exact neutral alignments for SmolLM2<->Pythia and Qwen2.5<->Pythia
    sp_align: List[Tuple[dict, List[int], List[int], List[Tuple[int, int]]]] = []
    qp_align: List[Tuple[dict, List[int], List[int], List[Tuple[int, int]]]] = []
    n_sp_fit = n_sp_val = n_qp_fit = n_qp_val = 0
    for r in neu["sentences"]:
        pi, ps = _byte_spans(p_tok, r["text"])
        si, ss = _byte_spans(s_tok, r["text"])
        qi, qs = _byte_spans(q_tok, r["text"])
        assert len(si) == r["s_len"] and len(qi) == r["q_len"], r["id"]
        p_map = {sp: j for j, sp in enumerate(ps) if j > 0}
        sp_pairs = [(i, p_map[sp]) for i, sp in enumerate(ss) if i > 0 and sp in p_map]
        qp_pairs = [(i, p_map[sp]) for i, sp in enumerate(qs) if i > 0 and sp in p_map]
        sp_align.append((r, si, pi, sp_pairs))
        qp_align.append((r, qi, pi, qp_pairs))
        if r["split"] == "fit":
            n_sp_fit += len(sp_pairs)
            n_qp_fit += len(qp_pairs)
        else:
            n_sp_val += len(sp_pairs)
            n_qp_val += len(qp_pairs)
    print(f"  Neutral pairs S<->P fit={n_sp_fit}/val={n_sp_val} | Q<->P fit={n_qp_fit}/val={n_qp_val}", flush=True)

    # 1. Pythia-70M: neutral L{2,4} targets, receiver bounds L{2,4}, B0_train, and B0_heldout/OOT
    print("[CR33 extract 1/3] Pythia-70M neutral L{2,4}, rx bounds L{2,4}, and B0_train...", flush=True)
    p_eng = Pythia70MEngine(PYTHIA_DIR, max_sequence_length=512, release_mmap=True)
    p_neu_caps: List[Dict[int, np.ndarray]] = []
    for r, _si, pi, _pairs in sp_align:
        caps, _ = p_eng.forward(pi, capture_layers=DST_LAYERS, capture_all_positions=True)
        p_neu_caps.append(caps)

    out_npz: Dict[str, np.ndarray] = {
        "tr_keep_idxs": np.asarray(tr_keep, dtype=np.int32),
        "ho_keep_idxs": np.asarray(ho_keep, dtype=np.int32),
        "oot_keep_idxs": np.asarray(oo_keep, dtype=np.int32),
    }
    p_rx_norms: Dict[str, Dict[str, float]] = {}
    for sp_name, tasks, keep in (
        ("tr", v2["train_tasks"], tr_keep),
        ("ho", v2["heldout_tasks"], ho_keep),
        ("oot", oot["tasks"], oo_keep),
    ):
        caps_by_L: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
        for idx in keep:
            t = tasks[idx]
            rx_ids = p_tok.encode(t["receiver_prefix"] + t["receiver_bridge"])
            caps, _ = p_eng.forward(rx_ids, capture_layers=DST_LAYERS, capture_all_positions=True)
            for L in DST_LAYERS:
                caps_by_L[L].append(caps[L].astype(np.float32).copy())
        for L in DST_LAYERS:
            arr, lens = pack_ragged(caps_by_L[L])
            out_npz[f"{sp_name}_rx_P{L}"] = arr
            if L == DST_LAYERS[0]:
                out_npz[f"{sp_name}_rx_lens"] = lens
            if sp_name == "tr":
                p0 = [float(np.linalg.norm(h[0])) for h in caps_by_L[L]]
                pr = [float(np.linalg.norm(x)) for h in caps_by_L[L] for x in h[1:]]
                p_rx_norms[f"L{L}"] = {"pos0_median": round(float(np.median(p0)), 3), "rest_median": round(float(np.median(pr)), 3)}

    p_b0_tr_margins: List[float] = []
    for idx in tr_keep:
        t = v2["train_tasks"][idx]
        ti = int(p_tok.encode(" " + t["target"])[0])
        ai = int(p_tok.encode(" " + t["alt_target"])[0])
        _, lg = p_eng.forward(p_tok.encode(t["oracle_text"].rstrip()), capture_layers=(), capture_all_positions=False)
        lp = log_softmax_f64(lg)
        p_b0_tr_margins.append(float(lp[ti] - lp[ai]))
    p_b0_v2_ho = _pythia_b0(p_eng, p_tok, v2["heldout_tasks"], FAMILIES, track_copy=False)
    p_b0_oot = _pythia_b0(p_eng, p_tok, oot["tasks"], OOT_FAMILIES, track_copy=False)
    del p_eng
    gc.collect()

    # 2. SmolLM2-135M: neutral L18, sender tail4 L18, and B0_train margin
    print("[CR33 extract 2/3] SmolLM2-135M neutral L18, tail4 L18, and B0_train...", flush=True)
    s_eng = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))
    sf18_sp, sv18_sp = [], []
    pf_sp: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
    pv_sp: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
    for idx_r, (r, si, _pi, pairs) in enumerate(sp_align):
        _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[si].astype(np.float32), capture_boundaries=True)
        s_dst = sf18_sp if r["split"] == "fit" else sv18_sp
        p_dst = pf_sp if r["split"] == "fit" else pv_sp
        for sp_i, pp_i in pairs:
            s_dst.append(bnds[18][int(sp_i)])
            for dL in DST_LAYERS:
                p_dst[dL].append(p_neu_caps[idx_r][dL][int(pp_i)])

    for sp_name, tasks, keep, is_oot in (
        ("tr", v2["train_tasks"], tr_keep, False),
        ("ho", v2["heldout_tasks"], ho_keep, False),
        ("oot", oot["tasks"], oo_keep, True),
    ):
        rows_s18 = []
        for idx in keep:
            it = tasks[idx]
            sp_txt = strip_oot_cue(it) if is_oot else it["sender_prompt"]
            ids = s_tok.encode(sp_txt)
            _, _, bnds = forward_hooked(s_eng, s_eng.embed_tokens[ids].astype(np.float32), capture_boundaries=True)
            rows_s18.append(select_k4_slots(bnds[18].astype(np.float32), "tail4"))
        out_npz[f"{sp_name}_S18_tail4"] = np.stack(rows_s18, axis=0)

    s_b0_tr_margins: List[float] = []
    for t in v2["train_tasks"]:
        ti = int(s_tok.encode(" " + t["target"])[0])
        ai = int(s_tok.encode(" " + t["alt_target"])[0])
        lg, _, _ = forward_hooked(s_eng, s_eng.embed_tokens[s_tok.encode(t["oracle_text"].rstrip())].astype(np.float32), capture_boundaries=False)
        lp = log_softmax_f64(lg)
        s_b0_tr_margins.append(float(lp[ti] - lp[ai]))
    del s_eng
    gc.collect()

    # 3. Qwen2.5-0.5B: neutral L12, sender tail4 L12 (reusing CR11/CR17 caches if present), and B0_train margin
    print("[CR33 extract 3/3] Streaming Qwen2.5-0.5B neutral L12, tail4 L12, and B0_train...", flush=True)
    cr11_npz = TMP_ROOT / "causal_relay_11_cache" / "qwen_blind_prefix.npz"
    cr17_npz = TMP_ROOT / "causal_relay_17_cache" / "oot_blind_qwen_smol.npz"
    have_q12_tail = cr11_npz.is_file() and cr17_npz.is_file()

    neu_q_seqs = [qi for _r, qi, _pi, _pairs in qp_align]
    tr_q_seqs = [] if have_q12_tail else [q_tok.encode(v2["train_tasks"][i]["sender_prompt"]) for i in tr_keep]
    ho_q_seqs = [] if have_q12_tail else [q_tok.encode(v2["heldout_tasks"][i]["sender_prompt"]) for i in ho_keep]
    oo_q_seqs = [] if have_q12_tail else [q_tok.encode(strip_oot_cue(oot["tasks"][i])) for i in oo_keep]
    b0_q_seqs = [q_tok.encode(t["oracle_text"].rstrip()) for t in v2["train_tasks"]]

    cfg = json.loads((QWEN_DIR / "config.json").read_text(encoding="utf-8"))
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    num_layers = int(cfg["num_hidden_layers"])
    hdr, bo, mm = _load_header(QWEN_DIR / "model.safetensors")
    emb_meta = hdr["model.embed_tokens.weight"]
    final_norm = bf16_bytes_to_f32(mm, bo, hdr["model.norm.weight"])
    all_q_seqs = neu_q_seqs + tr_q_seqs + ho_q_seqs + oo_q_seqs + b0_q_seqs
    cos, sin = _rope_tables(max(len(s) for s in all_q_seqs), head_dim, rope_theta)

    l12_seqs = neu_q_seqs + tr_q_seqs + ho_q_seqs + oo_q_seqs
    step_ckpt = CACHE_DIR / "_qwen_cr33_ckpt.npz"
    start_l = 0
    l12_caps: List[np.ndarray] = []
    if step_ckpt.is_file():
        zck = np.load(step_ckpt)
        start_l = int(zck["done_layers"][0])
        l_lens = [int(x) for x in zck["l12_lens"]]
        l_arr = zck["l12_arr"]
        if start_l < 12:
            l12_states = [l_arr[i, :l_lens[i]].astype(np.float32).copy() for i in range(len(l_lens))]
        else:
            l12_states = []
            l12_caps = [l_arr[i, :l_lens[i]].astype(np.float32).copy() for i in range(len(l_lens))]
        b_lens = [int(x) for x in zck["b0_lens"]]
        b_arr = zck["b0_arr"]
        b0_states = [b_arr[i, :b_lens[i]].astype(np.float32).copy() for i in range(len(b_lens))]
        print(f"  [RESUMED CR33 Qwen streaming from layer {start_l}/{num_layers}]", flush=True)
    else:
        l12_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in l12_seqs]
        b0_states = [bf16_rows_to_f32(mm, bo, emb_meta, s) for s in b0_q_seqs]

    for l_idx in range(start_l, num_layers):
        lw = _load_qwen_layer(hdr, bo, mm, l_idx)
        if l_idx < 12:
            l12_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in l12_states]
            if l_idx + 1 == 12:
                l12_caps = [h.copy() for h in l12_states]
        b0_states = [_layer_forward_single(h, lw, cos, sin, num_heads, num_kv_heads, head_dim, eps) for h in b0_states]
        del lw
        if (l_idx + 1) % 3 == 0 or l_idx + 1 == 12 or l_idx + 1 == num_layers:
            cur_l = l12_caps if (l_idx + 1) >= 12 else l12_states
            la, ll = pack_ragged(cur_l)
            ba, bl = pack_ragged(b0_states)
            tmp_z = CACHE_DIR / "_qwen_cr33_ckpt_tmp.npz"
            np.savez(tmp_z, done_layers=np.array([l_idx + 1], dtype=np.int32), l12_arr=la, l12_lens=ll, b0_arr=ba, b0_lens=bl)
            tmp_z.replace(step_ckpt)
            print(f"  Qwen layer {l_idx + 1}/{num_layers} checkpointed ({time.perf_counter() - t0:.1f}s)", flush=True)
        if l_idx + 1 == 12 and l12_states:
            del l12_states
            l12_states = []

    es, ee = emb_meta["data_offsets"]
    V, D = (int(x) for x in emb_meta["shape"])
    emb_u16 = mm[bo + int(es) : bo + int(ee)].view(np.uint16).reshape(V, D)
    hn_b0 = np.stack([rmsnorm(h[-1:], final_norm, eps)[0] for h in b0_states], axis=0).astype(np.float32)
    logits_b0 = np.empty((hn_b0.shape[0], V), dtype=np.float32)
    for r0 in range(0, V, 16384):
        r1 = min(V, r0 + 16384)
        wf = (emb_u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
        logits_b0[:, r0:r1] = hn_b0 @ wf.T
    q_b0_tr_margins: List[float] = []
    for i, t in enumerate(v2["train_tasks"]):
        ti = int(q_tok.encode(" " + t["target"])[0])
        ai = int(q_tok.encode(" " + t["alt_target"])[0])
        lp = log_softmax_f64(logits_b0[i])
        q_b0_tr_margins.append(float(lp[ti] - lp[ai]))
    del mm, b0_states, logits_b0
    gc.collect()
    step_ckpt.unlink(missing_ok=True)

    n_neu = len(neu_q_seqs)
    q_neu_caps = l12_caps[:n_neu]
    if have_q12_tail:
        z11 = np.load(cr11_npz)
        z17 = np.load(cr17_npz)
        out_npz["tr_Q12_tail4"] = np.stack([select_k4_slots(z11["tr_L12"][i, : int(z11["tr_lens"][i])].astype(np.float32), "tail4") for i in tr_keep], axis=0)
        out_npz["ho_Q12_tail4"] = np.stack([select_k4_slots(z11["ho_L12"][i, : int(z11["ho_lens"][i])].astype(np.float32), "tail4") for i in ho_keep], axis=0)
        out_npz["oot_Q12_tail4"] = np.stack([select_k4_slots(z17["oot_L12"][i, : int(z17["oot_lens"][i])].astype(np.float32), "tail4") for i in oo_keep], axis=0)
    else:
        n_tr_k, n_ho_k = len(tr_q_seqs), len(ho_q_seqs)
        q_tr_caps = l12_caps[n_neu : n_neu + n_tr_k]
        q_ho_caps = l12_caps[n_neu + n_tr_k : n_neu + n_tr_k + n_ho_k]
        q_oo_caps = l12_caps[n_neu + n_tr_k + n_ho_k :]
        out_npz["tr_Q12_tail4"] = np.stack([select_k4_slots(h, "tail4") for h in q_tr_caps], axis=0)
        out_npz["ho_Q12_tail4"] = np.stack([select_k4_slots(h, "tail4") for h in q_ho_caps], axis=0)
        out_npz["oot_Q12_tail4"] = np.stack([select_k4_slots(h, "tail4") for h in q_oo_caps], axis=0)

    qf12_qp, qv12_qp = [], []
    pf_qp: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
    pv_qp: Dict[int, List[np.ndarray]] = {L: [] for L in DST_LAYERS}
    for idx_r, (r, _qi, _pi, pairs) in enumerate(qp_align):
        q_dst = qf12_qp if r["split"] == "fit" else qv12_qp
        p_dst = pf_qp if r["split"] == "fit" else pv_qp
        for qp_i, pp_i in pairs:
            q_dst.append(q_neu_caps[idx_r][int(qp_i)])
            for dL in DST_LAYERS:
                p_dst[dL].append(p_neu_caps[idx_r][dL][int(pp_i)])

    maps_meta: Dict[str, Any] = {}
    Sf18 = np.stack(sf18_sp, axis=0).astype(np.float64)
    Sv18 = np.stack(sv18_sp, axis=0).astype(np.float64)
    Qf12 = np.stack(qf12_qp, axis=0).astype(np.float64)
    Qv12 = np.stack(qv12_qp, axis=0).astype(np.float64)
    for dL in DST_LAYERS:
        Pf_s = np.stack(pf_sp[dL], axis=0).astype(np.float64)
        Pv_s = np.stack(pv_sp[dL], axis=0).astype(np.float64)
        arr_s, m_s = fit_maps_for_layer(Sf18, Sv18, Pf_s, Pv_s, 18)
        out_npz["mu_S_L18"] = arr_s["mu_S_L18"]
        out_npz["c_S_L18"] = arr_s["c_S_L18"]
        out_npz[f"W_orth_S18_to_P{dL}"] = arr_s["W_orth_S18"]
        out_npz[f"W_ridge_S18_to_P{dL}"] = arr_s["W_ridge_S18"]
        maps_meta[f"S18_to_P{dL}"] = m_s
        print(f"  S18_to_P{dL}: orth R2={m_s['orth_val_r2_centered']:.4f} | ridge R2={m_s['ridge_val_r2_centered']:.4f}", flush=True)

        Pf_q = np.stack(pf_qp[dL], axis=0).astype(np.float64)
        Pv_q = np.stack(pv_qp[dL], axis=0).astype(np.float64)
        arr_q, m_q = fit_maps_for_layer(Qf12, Qv12, Pf_q, Pv_q, 12)
        out_npz["mu_Q_L12"] = arr_q["mu_S_L12"]
        out_npz["c_Q_L12"] = arr_q["c_S_L12"]
        out_npz[f"W_orth_Q12_to_P{dL}"] = arr_q["W_orth_S12"]
        out_npz[f"W_ridge_Q12_to_P{dL}"] = arr_q["W_ridge_S12"]
        maps_meta[f"Q12_to_P{dL}"] = m_q
        print(f"  Q12_to_P{dL}: orth R2={m_q['orth_val_r2_centered']:.4f} | ridge R2={m_q['ridge_val_r2_centered']:.4f}", flush=True)

    out_path = CACHE_DIR / "into_pythia70m_maps_and_bounds.npz"
    np.savez_compressed(out_path, **out_npz)
    b0_train_priors = {
        "pythia70m": round(float(np.mean(p_b0_tr_margins)), 6),
        "smollm2_135m": round(float(np.mean(s_b0_tr_margins)), 6),
        "qwen25_05b": round(float(np.mean(q_b0_tr_margins)), 6),
    }
    print(f"  Train-only B0 logP margins (zero heldout touch!): {b0_train_priors}", flush=True)

    meta = {
        "pythia_repo": "EleutherAI/pythia-70m",
        "pythia_revision": PYTHIA_REV,
        "pythia_sha256": PYTHIA_SHAS,
        "pytorch_reference_parity_verified": False,
        "neutral_corpus_sha256": EXPECTED_NEUTRAL_SHA,
        "v2_split_sha256": EXPECTED_SPLIT_SHA,
        "oot_split_sha256": EXPECTED_OOT_SHA,
        "n_sp_fit_pairs": n_sp_fit,
        "n_sp_val_pairs": n_sp_val,
        "n_qp_fit_pairs": n_qp_fit,
        "n_qp_val_pairs": n_qp_val,
        "single_token_counts": {
            "v2_train_kept": len(tr_keep),
            "v2_train_skipped": tr_skip,
            "v2_heldout_kept": len(ho_keep),
            "v2_heldout_skipped": ho_skip,
            "oot_kept": len(oo_keep),
            "oot_skipped": oo_skip,
        },
        "pythia_rx_norms": p_rx_norms,
        "pythia_b0_heldout_ref": {"v2": p_b0_v2_ho, "oot": p_b0_oot},
        "b0_train_only_margins": b0_train_priors,
        "maps": maps_meta,
        "extract_seconds": round(time.perf_counter() - t0, 2),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CR33 extract] Done in {meta['extract_seconds']:.1f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
