"""Pure-NumPy statistics, RNG derivation, split validation, and strict JSON helpers for CAUSAL-RELAY-01."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

T_CRIT_DF4 = 2.7764451051977987  # two-sided 95% Student-t critical value, df=4 (n=5 seeds)
FAMILY_ORDER: Tuple[str, ...] = ("opposite", "past", "capital", "category")
EXPECTED_TRAIN_COUNTS: Dict[str, int] = {"opposite": 24, "past": 24, "capital": 10, "category": 6}
EXPECTED_HELDOUT_COUNTS: Dict[str, int] = {"opposite": 24, "past": 12, "capital": 6, "category": 6}
EXPECTED_CIRCUIT_COUNTS: Dict[str, int] = {"opposite": 8, "past": 4, "capital": 2, "category": 2}
QUARANTINE_WORDS = frozenset({
    "hot", "cold", "day", "night",
    "go", "went", "see", "saw",
    "spain", "madrid", "italy", "rome",
    "apple", "fruit", "carrot", "vegetable",
})


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numpy float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{i}]")


def write_strict_json(path: Path, obj: Any) -> str:
    assert_all_finite(obj)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_stream_seed(seed: int, stream_id: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(stream_id)]).generate_state(1, dtype=np.uint32)[0])


def derive_stream_rng(seed: int, stream_id: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(stream_id)])


def symmetric_swap_contrast(
    l_i_yi_ci: float,
    l_i_yi_cp: float,
    l_p_yp_cp: float,
    l_p_yp_ci: float,
) -> float:
    """Delta_i = 0.5 * ((L_i(y_i; c_i) - L_i(y_i; c_p)) + (L_p(y_p; c_p) - L_p(y_p; c_i)))."""
    return 0.5 * ((float(l_i_yi_ci) - float(l_i_yi_cp)) + (float(l_p_yp_cp) - float(l_p_yp_ci)))


def cross_family_single_prompt_contrast(
    l_i_yi_ci: float,
    l_i_yi_cd: float,
    l_i_yd_cd: float,
    l_i_yd_ci: float,
) -> float:
    """Design §5.5 cross-family exploratory contrast (both terms on prompt i):
    Delta_i^cross = 0.5 * ((L_i(y_i; c_i) - L_i(y_i; c_d)) + (L_i(y_d; c_d) - L_i(y_d; c_i))).
    Only equals the two-prompt symmetric swap when prompts i and d share the same prefix/suffix.
    """
    return 0.5 * ((float(l_i_yi_ci) - float(l_i_yi_cd)) + (float(l_i_yd_cd) - float(l_i_yd_ci)))


def null_slot_contrast(l_gold: float, l_zero: float, l_g1: float, l_g2: float) -> float:
    """Delta_null_i = L_i(y_i; c_i) - (L_i(y_i; 0) + L_i(y_i; g1) + L_i(y_i; g2)) / 3."""
    return float(l_gold) - (float(l_zero) + float(l_g1) + float(l_g2)) / 3.0


def residual_patch_recovery(
    l_i_yi_patched: float,
    l_i_yi_donor: float,
    l_i_yp_donor: float,
    l_i_yp_patched: float,
) -> float:
    """R_i(l) = 0.5 * ((L_i(y_i; M^l) - L_i(y_i; B_i)) + (L_i(y_p; B_i) - L_i(y_p; M^l)))."""
    return 0.5 * ((float(l_i_yi_patched) - float(l_i_yi_donor)) + (float(l_i_yp_donor) - float(l_i_yp_patched)))


def student_t_ci95(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size != 5:
        raise ValueError(f"Expected 5 seed values for df=4 Student-t CI, got {arr.size}")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    half = T_CRIT_DF4 * sd / math.sqrt(5.0)
    return {
        "mean": mean,
        "std": sd,
        "low": mean - half,
        "high": mean + half,
    }


def stratified_bootstrap_ci95(
    item_effects: Sequence[float],
    item_families: Sequence[str],
    effect_index: int,
    n_resamples: int = 10_000,
    seed_root: int = 20261224,
) -> Dict[str, float]:
    """Stratified percentile bootstrap keeping fixed per-family sample counts."""
    eff = np.asarray(item_effects, dtype=np.float64)
    if len(eff) != len(item_families) or len(eff) == 0:
        raise ValueError("item_effects and item_families must be non-empty and equal length")
    groups: Dict[str, np.ndarray] = {}
    for fam in FAMILY_ORDER:
        idx = [i for i, f in enumerate(item_families) if f == fam]
        if idx:
            groups[fam] = eff[idx]
    rng = np.random.default_rng([int(seed_root), int(effect_index)])
    n_total = float(sum(len(v) for v in groups.values()))
    totals = np.zeros(n_resamples, dtype=np.float64)
    # Chunk to stay memory-light on Android CPU (~2 GiB available)
    chunk_size = 2000
    for start in range(0, n_resamples, chunk_size):
        end = min(n_resamples, start + chunk_size)
        b = end - start
        acc = np.zeros(b, dtype=np.float64)
        for vals in groups.values():
            k = vals.shape[0]
            picks = rng.integers(0, k, size=(b, k))
            acc += vals[picks].sum(axis=1)
        totals[start:end] = acc / n_total
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return {
        "mean": float(np.mean(eff)),
        "low": float(lo),
        "high": float(hi),
        "resamples": int(n_resamples),
        "seed": [int(seed_root), int(effect_index)],
    }


def sign_flip_pvalue(
    item_effects: Sequence[float],
    hypothesis_index: int,
    n_draws: int = 20_000,
    seed_root: int = 20261225,
) -> Dict[str, Any]:
    """Two-sided randomization sign-flip p-value: p = (1 + #{|S_b| >= |S_obs|}) / (n_draws + 1)."""
    d = np.asarray(item_effects, dtype=np.float64)
    s_obs = float(np.sum(d))
    abs_obs = abs(s_obs)
    rng = np.random.default_rng([int(seed_root), int(hypothesis_index)])
    hits = 0
    chunk = 2000
    for start in range(0, n_draws, chunk):
        b = min(n_draws, start + chunk) - start
        signs = np.where(rng.integers(0, 2, size=(b, d.shape[0])) == 1, 1.0, -1.0)
        stats = np.abs(signs @ d)
        # Tiny tolerance avoids floating-point tie misses when |S_b| == |S_obs|
        hits += int(np.sum(stats >= abs_obs - 1e-12))
    p = (1.0 + hits) / float(n_draws + 1)
    return {
        "s_obs": s_obs,
        "extreme_draws": int(hits),
        "n_draws": int(n_draws),
        "p_value": float(p),
        "seed": [int(seed_root), int(hypothesis_index)],
    }


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Standard Holm step-down adjusted p-values preserving original index order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, orig_i in enumerate(order):
        val = float(p_values[orig_i]) * float(m - rank)
        running_max = max(running_max, val)
        adj[orig_i] = min(1.0, running_max)
    return adj


def evaluate_decision_rule(
    seed_means: Sequence[float],
    seed_ci: Mapping[str, float],
    boot_ci: Mapping[str, float],
    threshold: float,
    holm_p: float,
) -> Dict[str, Any]:
    mean_val = float(seed_ci["mean"])
    pos_seeds = int(sum(1 for x in seed_means if float(x) > 0.0))
    checks = {
        "threshold_met": mean_val >= float(threshold),
        "seed_t_ci_low_gt_zero": float(seed_ci["low"]) > 0.0,
        "item_boot_ci_low_gt_zero": float(boot_ci["low"]) > 0.0,
        "at_least_4_of_5_seeds_positive": pos_seeds >= 4,
        "holm_p_lt_0_05": float(holm_p) < 0.05,
    }
    return {
        "supported": all(checks.values()),
        "positive_seeds": pos_seeds,
        "checks": checks,
        "failed_criteria": [k for k, ok in checks.items() if not ok],
    }


def build_within_family_pairs(heldout_tasks: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """Sort held-out items by ID within each family and pair adjacent items (0,1), (2,3), ..."""
    partner: Dict[str, str] = {}
    for fam in FAMILY_ORDER:
        items = sorted([t for t in heldout_tasks if t["family"] == fam], key=lambda x: x["id"])
        if len(items) % 2 != 0:
            raise ValueError(f"Family {fam} has odd held-out count {len(items)}")
        for i in range(0, len(items), 2):
            a, b = items[i], items[i + 1]
            words_a = {a["subject"].strip().lower(), a["target"].strip().lower()}
            words_b = {b["subject"].strip().lower(), b["target"].strip().lower()}
            if words_a & words_b:
                raise ValueError(f"Pairmates {a['id']} and {b['id']} share words: {words_a & words_b}")
            partner[a["id"]] = b["id"]
            partner[b["id"]] = a["id"]
    return partner


def build_cross_family_donors(heldout_tasks: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """Cyclic mapping opposite -> past -> capital -> category -> opposite, rank r -> r mod n_next."""
    by_fam = {
        fam: sorted([t["id"] for t in heldout_tasks if t["family"] == fam])
        for fam in FAMILY_ORDER
    }
    out: Dict[str, str] = {}
    for idx, fam in enumerate(FAMILY_ORDER):
        nxt_fam = FAMILY_ORDER[(idx + 1) % len(FAMILY_ORDER)]
        nxt_ids = by_fam[nxt_fam]
        for r, item_id in enumerate(by_fam[fam]):
            out[item_id] = nxt_ids[r % len(nxt_ids)]
    return out


def select_circuit_subset_ids(heldout_tasks: Sequence[Mapping[str, Any]], seed: int = 20261222) -> List[str]:
    """Exact pre-registered stratified subset selection (8/4/2/2) using default_rng(20261222)."""
    rng = np.random.default_rng(int(seed))
    selected: List[str] = []
    for fam in FAMILY_ORDER:
        ids = sorted([t["id"] for t in heldout_tasks if t["family"] == fam])
        k = EXPECTED_CIRCUIT_COUNTS[fam]
        chosen_idx = rng.choice(len(ids), size=k, replace=False)
        group = sorted([ids[int(i)] for i in chosen_idx])
        selected.extend(group)
    return selected


def validate_split_object(
    split: Mapping[str, Any],
    bank_words: set[str] | None = None,
    encode_fn: Callable[[str], List[int]] | None = None,
) -> Dict[str, Any]:
    """Full split-integrity & lexical-quarantine validation per CAUSAL-RELAY-01 §5.1 & §5.6."""
    assert split["split_id"] == "relay-causal-audit-v1"
    assert split["study_id"] == "CAUSAL-RELAY-01"
    train = split["train_tasks"]
    heldout = split["heldout_tasks"]
    assert len(train) == 64, f"Expected 64 train, got {len(train)}"
    assert len(heldout) == 48, f"Expected 48 heldout, got {len(heldout)}"

    train_fam_counts = {f: 0 for f in FAMILY_ORDER}
    held_fam_counts = {f: 0 for f in FAMILY_ORDER}
    word_owner: Dict[str, Tuple[str, str]] = {}  # word -> (split, family)
    seen_triples = set()
    opp_train_edges: set[Tuple[str, str]] = set()
    opp_held_edges: set[Tuple[str, str]] = set()
    all_queried: set[str] = set()

    for split_name, tasks, fam_counts, opp_edges in (
        ("train", train, train_fam_counts, opp_train_edges),
        ("heldout", heldout, held_fam_counts, opp_held_edges),
    ):
        for t in tasks:
            fam = t["family"]
            fam_counts[fam] += 1
            subj = t["subject"]
            tgt = t["target"]
            assert tgt.startswith(" "), f"{t['id']} target must start with leading space: {tgt!r}"
            s_cf, t_cf = subj.strip().lower(), tgt.strip().lower()
            assert s_cf != t_cf, f"{t['id']} identity item {subj}"
            triple = (fam, subj, tgt)
            assert triple not in seen_triples, f"Duplicate triple {triple}"
            seen_triples.add(triple)
            assert s_cf not in QUARANTINE_WORDS, f"{t['id']} subject in quarantine: {subj}"
            assert t_cf not in QUARANTINE_WORDS, f"{t['id']} target in quarantine: {tgt}"
            for w in (s_cf, t_cf):
                all_queried.add(w)
                if w in word_owner:
                    prev_s, prev_f = word_owner[w]
                    assert (prev_s, prev_f) == (split_name, fam), (
                        f"Word {w!r} leaked across {(prev_s, prev_f)} vs {(split_name, fam)}"
                    )
                else:
                    word_owner[w] = (split_name, fam)
            if fam == "opposite":
                opp_edges.add((s_cf, t_cf))
            if bank_words is not None:
                assert subj in bank_words, f"{t['id']} subject {subj!r} missing from exact bank keys"
            if encode_fn is not None:
                ps = encode_fn(" " + subj)
                pt = encode_fn(tgt)
                pp = encode_fn(t["premise"])
                pb = encode_fn(t["bridge"])
                pf = encode_fn(f"{t['premise']} {subj}{t['bridge']}")
                assert len(ps) == 1, f"{t['id']} ' {subj}' tokenized to {ps}"
                assert len(pt) == 1, f"{t['id']} {tgt!r} tokenized to {pt}"
                assert pf == pp + ps + pb, f"{t['id']} full tokenization mismatch"

    assert train_fam_counts == EXPECTED_TRAIN_COUNTS, train_fam_counts
    assert held_fam_counts == EXPECTED_HELDOUT_COUNTS, held_fam_counts

    # Opposite must be 12 undirected pairs x 2 directions in each split
    for lbl, edges in (("train", opp_train_edges), ("heldout", opp_held_edges)):
        undir = {tuple(sorted(e)) for e in edges}
        assert len(undir) == 12, f"Expected 12 undirected opposite pairs in {lbl}, got {len(undir)}"
        for a, b in undir:
            assert (a, b) in edges and (b, a) in edges, f"Missing reverse edge for {(a, b)} in {lbl}"

    # Verify stored heldout_pairs match exact canonical pairing and have disjoint words
    expected_pairs = build_within_family_pairs(heldout)
    stored_pairs = split["heldout_pairs"]
    assert len(stored_pairs) == 24
    pair_map: Dict[str, str] = {}
    for a, b in stored_pairs:
        pair_map[a] = b
        pair_map[b] = a
    assert pair_map == expected_pairs

    # Verify stored circuit subset matches deterministic selection
    expected_sub = select_circuit_subset_ids(heldout, seed=20261222)
    assert split["heldout_circuit_subset_ids"] == expected_sub
    id_to_fam = {t["id"]: t["family"] for t in heldout}
    sub_counts = {f: 0 for f in FAMILY_ORDER}
    for sid in expected_sub:
        sub_counts[id_to_fam[sid]] += 1
    assert sub_counts == EXPECTED_CIRCUIT_COUNTS, sub_counts

    return {
        "train_count": len(train),
        "heldout_count": len(heldout),
        "circuit_subset_count": len(expected_sub),
        "train_family_counts": train_fam_counts,
        "heldout_family_counts": held_fam_counts,
        "circuit_family_counts": sub_counts,
        "unique_queried_words_cf": len(all_queried),
        "quarantine_words_count": len(QUARANTINE_WORDS),
        "opposite_train_undirected_pairs": 12,
        "opposite_heldout_undirected_pairs": 12,
        "lexical_leak_check": "PASS",
    }


REQUIRED_REPORT_KEYS: Tuple[str, ...] = (
    "schema",
    "study_id",
    "generated_at",
    "runtime_seconds",
    "evidence_class",
    "protocol",
    "source_pins",
    "environment",
    "split",
    "baselines",
    "per_seed",
    "aggregates",
    "hypotheses",
    "manipulation_checks",
    "exploratory_profiles",
    "limitations",
    "artifacts",
    "protocol_deviations",
)


def verify_report_object(rep: Mapping[str, Any], hub_root: Path | None = None) -> Dict[str, Any]:
    """Strict, fail-loud validation of a CAUSAL-RELAY-01 report object (finite JSON, schema, counts)."""
    if not isinstance(rep, Mapping):
        raise ValueError("Report must be a JSON object")
    assert_all_finite(rep)
    missing = [k for k in REQUIRED_REPORT_KEYS if k not in rep]
    if missing:
        raise ValueError(f"Report missing required top-level keys: {missing}")
    if rep["schema"] != "causal-relay-audit/1.0":
        raise ValueError(f"Unexpected schema: {rep['schema']!r}")
    if rep["study_id"] != "CAUSAL-RELAY-01":
        raise ValueError(f"Unexpected study_id: {rep['study_id']!r}")
    if rep["evidence_class"] != "internal_self_reported":
        raise ValueError(f"Unexpected evidence_class: {rep['evidence_class']!r}")
    if not isinstance(rep["runtime_seconds"], (int, float)) or float(rep["runtime_seconds"]) <= 0.0:
        raise ValueError("runtime_seconds must be positive")

    split = rep["split"]
    if split.get("split_id") != "relay-causal-audit-v1":
        raise ValueError("Unexpected split_id in report")
    sha = split.get("canonical_sha256", "")
    if not (isinstance(sha, str) and len(sha) == 64):
        raise ValueError("split.canonical_sha256 must be a 64-hex string")
    if (split.get("train_count"), split.get("heldout_count"), split.get("circuit_subset_count")) != (64, 48, 16):
        raise ValueError("Split counts in report must be 64/48/16")

    baseline_keys = (
        "B0_direct_0hop_oracle",
        "B1_raw_unaligned",
        "B2_orth_procrustes_64train",
        "B2_orth_procrustes_background",
        "B3_text_cot_relay_r384",
    )
    for bk in baseline_keys:
        if bk not in rep["baselines"]:
            raise ValueError(f"Missing baseline {bk}")
        for metric in ("top1_pct", "top5_pct"):
            val = rep["baselines"][bk].get(metric)
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 100.0):
                raise ValueError(f"Invalid baseline {bk}.{metric}: {val!r}")

    if [int(x["seed"]) for x in rep["per_seed"]] != [4101, 4102, 4103, 4104, 4105]:
        raise ValueError("per_seed must contain seeds 4101..4105 in order")

    agg_keys = (
        "H1_delta_sym",
        "H2_delta_null",
        "H3_drop_slot",
        "H3_spec_diff",
        "H4_r_slot_29",
        "EXP_cross_family_sym",
    )
    for ak in agg_keys:
        ag = rep["aggregates"].get(ak)
        if not isinstance(ag, Mapping):
            raise ValueError(f"Missing aggregate {ak}")
        if len(ag.get("seed_means", [])) != 5:
            raise ValueError(f"Aggregate {ak} must have 5 seed means")
        for ci_key in ("seed_t_ci95", "item_bootstrap_ci95"):
            ci = ag.get(ci_key, {})
            if not all(k in ci for k in ("low", "high")):
                raise ValueError(f"Aggregate {ak}.{ci_key} missing low/high")
        if "threshold_nats" not in ag or "criteria" not in ag:
            raise ValueError(f"Aggregate {ak} missing threshold_nats/criteria")

    for hyp in ("H1", "H2", "H3", "H4"):
        h = rep["hypotheses"].get(hyp)
        if not isinstance(h, Mapping):
            raise ValueError(f"Missing hypothesis {hyp}")
        if not isinstance(h.get("supported"), bool):
            raise ValueError(f"Hypothesis {hyp}.supported must be bool")
        if not isinstance(h.get("failed_criteria"), list):
            raise ValueError(f"Hypothesis {hyp}.failed_criteria must be list")
        if bool(h["supported"]) != (len(h["failed_criteria"]) == 0):
            raise ValueError(f"Hypothesis {hyp} supported/failed_criteria inconsistent")

    manip = rep["manipulation_checks"]
    if manip.get("all_passed") is not True:
        raise ValueError("manipulation_checks.all_passed must be true")
    tol = float(manip.get("tolerance", 0.0))
    if tol <= 0.0 or tol > 1e-4:
        raise ValueError("manipulation_checks.tolerance must be (0, 1e-4]")
    for mk in (
        "max_abs_logit_diff_no_hook_vs_stock",
        "r_slot_0_err",
        "r_slot_30_err",
        "r_final_0_err",
        "r_final_30_err",
        "max_abs_logit_diff_full_downstream_ko",
    ):
        if float(manip.get(mk, float("inf"))) >= tol:
            raise ValueError(f"Manipulation check {mk} failed tolerance")

    prof = rep["exploratory_profiles"]
    for key, n_layers in (("R_slot_layers_0_to_30", 31), ("R_final_layers_0_to_30", 31), ("single_layer_ko_drop_0_to_29", 30)):
        rows = prof.get(key)
        if not isinstance(rows, list) or len(rows) != n_layers:
            raise ValueError(f"exploratory_profiles.{key} must have {n_layers} rows")
        for i, row in enumerate(rows):
            if int(row.get("layer", -1)) != i:
                raise ValueError(f"exploratory_profiles.{key}[{i}] has wrong layer index")
            for ci_key in ("seed_t_ci95", "item_bootstrap_ci95"):
                ci = row.get(ci_key, {})
                if not all(k in ci for k in ("low", "high")):
                    raise ValueError(f"exploratory_profiles.{key}[{i}].{ci_key} missing low/high")

    if not isinstance(rep["protocol_deviations"], list):
        raise ValueError("protocol_deviations must be a list")

    art_summary: Dict[str, Any] = {}
    if hub_root is not None:
        root = Path(hub_root)
        sums_path = root / "bench" / "splits" / "SHA256SUMS"
        sums_text = sums_path.read_text(encoding="utf-8")
        if f"{sha}  relay_causal_audit_v1.json" not in sums_text:
            raise ValueError("Report split SHA-256 does not match frozen SHA256SUMS entry")
        artifacts = rep["artifacts"]
        for path_key, sha_key in (("per_item_path", "per_item_sha256"), ("figure_path", "figure_sha256")):
            rel = artifacts.get(path_key)
            expected = artifacts.get(sha_key)
            if not rel or not expected:
                raise ValueError(f"Missing {path_key}/{sha_key} in artifacts")
            p = root / rel
            if not p.exists():
                raise ValueError(f"Artifact missing: {rel}")
            actual = file_sha256(p)
            if actual != expected:
                raise ValueError(f"Artifact SHA-256 mismatch for {rel}: {actual} != {expected}")
            art_summary[sha_key] = expected
        if not (root / rep["artifacts"].get("command", "").split()[-1]).exists():
            raise ValueError("artifacts.command script path does not exist")

    return {
        "verified": True,
        "study_id": rep["study_id"],
        "split_sha256": sha,
        "hypotheses": {h: {"supported": rep["hypotheses"][h]["supported"], "failed_criteria": rep["hypotheses"][h]["failed_criteria"]} for h in ("H1", "H2", "H3", "H4")},
        "runtime_seconds": rep["runtime_seconds"],
        "artifact_hashes": art_summary,
    }


def verify_report_file(path: Path, hub_root: Path | None = None) -> Dict[str, Any]:
    def _reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant not allowed: {value}")

    text = Path(path).read_text(encoding="utf-8")
    obj = json.loads(text, parse_constant=_reject_constant)
    return verify_report_object(obj, hub_root=hub_root)


def collapse_symmetric_pairs(
    vals: Sequence[float],
    pair_ids: Sequence[Any],
    tol: float = 1e-9,
) -> List[float]:
    """Collapse symmetric-pair item metrics to one value per pair after verifying pairmates match."""
    if len(vals) != len(pair_ids) or len(vals) == 0:
        raise ValueError("vals and pair_ids must be non-empty and equal length")
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}")

    grouped: Dict[Any, List[float]] = {}
    for raw_v, pid in zip(vals, pair_ids):
        v = float(raw_v)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value for pair_id {pid!r}: {raw_v!r}")
        grouped.setdefault(pid, []).append(v)

    collapsed: List[float] = []
    for pid, members in grouped.items():
        if len(members) != 2:
            raise ValueError(f"Expected 2 members for symmetric pair {pid!r}, got {len(members)}")
        v0, v1 = members[0], members[1]
        diff = abs(v0 - v1)
        if diff > tol:
            raise ValueError(
                f"Symmetric pair {pid!r} members mismatch: {v0!r} vs {v1!r} "
                f"(|diff|={diff:.3e} > tol={tol:.3e})"
            )
        collapsed.append(0.5 * (v0 + v1))
    return collapsed


def exact_sign_flip_pvalue(
    vals: Sequence[float],
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Exact 2^n enumeration paired sign-flip p-value for n <= 16 (no +1 pseudocount)."""
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative {alternative!r}; expected 'two-sided', 'greater', or 'less'")
    d = np.asarray(vals, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("vals must be a non-empty 1D sequence")
    if not np.all(np.isfinite(d)):
        raise ValueError("vals must contain only finite numbers")
    n = int(d.shape[0])
    if n > 16:
        raise ValueError(
            f"exact_sign_flip_pvalue supports n <= 16 (got n={n}); use sign_flip_pvalue for larger n"
        )

    s_obs = float(np.sum(d))
    abs_obs = abs(s_obs)
    tol = 1e-12 * float(np.sum(np.abs(d)))
    n_total = 1 << n
    bit_idx = np.arange(n, dtype=np.uint32)
    hits = 0
    chunk = 4096
    for start in range(0, n_total, chunk):
        end = min(n_total, start + chunk)
        masks = np.arange(start, end, dtype=np.uint32)[:, None]
        signs = np.where(((masks >> bit_idx) & 1) == 1, 1.0, -1.0)
        stats = signs @ d
        if alternative == "two-sided":
            hits += int(np.sum(np.abs(stats) >= abs_obs - tol))
        elif alternative == "greater":
            hits += int(np.sum(stats >= s_obs - tol))
        else:
            hits += int(np.sum(stats <= s_obs + tol))

    return {
        "method": "exact_sign_flip",
        "alternative": alternative,
        "n": n,
        "s_obs": s_obs,
        "extreme_draws": int(hits),
        "n_draws": int(n_total),
        "p_value": float(hits / float(n_total)),
    }


def _mc_sign_flip_pvalue(
    vals: Sequence[float],
    alternative: str,
    hypothesis_index: int,
    n_draws: int,
    seed_root: int,
) -> Dict[str, Any]:
    """Monte Carlo sign-flip p-value with +1 pseudocount supporting directional alternatives."""
    if alternative == "two-sided":
        res = sign_flip_pvalue(vals, hypothesis_index=hypothesis_index, n_draws=n_draws, seed_root=seed_root)
        return {
            "method": "mc_sign_flip",
            "alternative": "two-sided",
            "n": int(len(vals)),
            **res,
        }
    d = np.asarray(vals, dtype=np.float64)
    s_obs = float(np.sum(d))
    tol = 1e-12 * float(np.sum(np.abs(d)))
    rng = np.random.default_rng([int(seed_root), int(hypothesis_index)])
    hits = 0
    chunk = 2000
    for start in range(0, n_draws, chunk):
        b = min(n_draws, start + chunk) - start
        signs = np.where(rng.integers(0, 2, size=(b, d.shape[0])) == 1, 1.0, -1.0)
        stats = signs @ d
        if alternative == "greater":
            hits += int(np.sum(stats >= s_obs - tol))
        else:
            hits += int(np.sum(stats <= s_obs + tol))
    p = (1.0 + hits) / float(n_draws + 1)
    return {
        "method": "mc_sign_flip",
        "alternative": alternative,
        "n": int(d.shape[0]),
        "s_obs": s_obs,
        "extreme_draws": int(hits),
        "n_draws": int(n_draws),
        "p_value": float(p),
        "seed": [int(seed_root), int(hypothesis_index)],
    }


def _stratified_bootstrap_ci95_any_families(
    values: Sequence[float],
    families: Sequence[Any],
    effect_index: int,
    n_resamples: int,
    seed_root: int,
) -> Dict[str, Any]:
    """Stratified percentile bootstrap CI95 supporting arbitrary family labels."""
    eff = np.asarray(values, dtype=np.float64)
    if len(eff) != len(families) or len(eff) == 0:
        raise ValueError("values and families must be non-empty and equal length")
    if set(families).issubset(FAMILY_ORDER):
        return stratified_bootstrap_ci95(
            eff,
            families,
            effect_index=effect_index,
            n_resamples=n_resamples,
            seed_root=seed_root,
        )
    fam_order = sorted(set(families), key=lambda x: str(x))
    groups = {
        fam: eff[[i for i, f in enumerate(families) if f == fam]]
        for fam in fam_order
    }
    rng = np.random.default_rng([int(seed_root), int(effect_index)])
    n_total = float(sum(len(v) for v in groups.values()))
    totals = np.zeros(n_resamples, dtype=np.float64)
    chunk_size = 2000
    for start in range(0, n_resamples, chunk_size):
        end = min(n_resamples, start + chunk_size)
        b = end - start
        acc = np.zeros(b, dtype=np.float64)
        for vals_g in groups.values():
            k = vals_g.shape[0]
            picks = rng.integers(0, k, size=(b, k))
            acc += vals_g[picks].sum(axis=1)
        totals[start:end] = acc / n_total
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return {
        "mean": float(np.mean(eff)),
        "low": float(lo),
        "high": float(hi),
        "resamples": int(n_resamples),
        "seed": [int(seed_root), int(effect_index)],
    }


def pair_level_summary(
    vals: Sequence[float],
    pair_ids: Sequence[Any],
    fams: Sequence[Any] | None = None,
    alternative: str = "greater",
    effect_index: int = 0,
    n_draws: int = 20_000,
    n_resamples: int = 10_000,
    seed_root_boot: int = 20261224,
    seed_root_perm: int = 20261225,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """Collapse symmetric pairs, run exact (n<=16) or MC sign-flip test, optional stratified pair bootstrap, and directional check."""
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative {alternative!r}; expected 'two-sided', 'greater', or 'less'")
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws!r}")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples!r}")
    pair_vals = collapse_symmetric_pairs(vals, pair_ids, tol=tol)
    pair_fams: List[Any] | None = None
    if fams is not None:
        if len(fams) != len(vals):
            raise ValueError("fams must have the same length as vals")
        fam_by_pair: Dict[Any, Any] = {}
        pair_fams = []
        for pid, fam in zip(pair_ids, fams):
            if pid in fam_by_pair:
                if fam_by_pair[pid] != fam:
                    raise ValueError(
                        f"Symmetric pair {pid!r} spans multiple families: {fam_by_pair[pid]!r} vs {fam!r}"
                    )
            else:
                fam_by_pair[pid] = fam
                pair_fams.append(fam)

    arr = np.asarray(pair_vals, dtype=np.float64)
    n_pairs = int(arr.shape[0])
    mean_val = float(np.mean(arr))
    s_obs = float(np.sum(arr))

    if n_pairs <= 16:
        sf = exact_sign_flip_pvalue(pair_vals, alternative=alternative)
    else:
        sf = _mc_sign_flip_pvalue(
            pair_vals,
            alternative=alternative,
            hypothesis_index=effect_index,
            n_draws=n_draws,
            seed_root=seed_root_perm,
        )

    boot_ci = (
        _stratified_bootstrap_ci95_any_families(
            pair_vals,
            pair_fams,
            effect_index=effect_index,
            n_resamples=n_resamples,
            seed_root=seed_root_boot,
        )
        if pair_fams is not None
        else None
    )
    direction_ok = (
        mean_val > 0.0
        if alternative == "greater"
        else mean_val < 0.0
        if alternative == "less"
        else mean_val != 0.0
    )
    return {
        "n_items": len(vals),
        "n_pairs": n_pairs,
        "pair_values": pair_vals,
        "mean": mean_val,
        "s_obs": s_obs,
        "alternative": alternative,
        "direction_positive": mean_val > 0.0,
        "direction_negative": mean_val < 0.0,
        "direction_matches_alternative": bool(direction_ok),
        "sign_flip": sf,
        "p_value": float(sf["p_value"]),
        "pair_bootstrap_ci95": boot_ci,
    }
