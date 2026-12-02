#!/usr/bin/env python3
"""
this study Statistical Analysis, Hero Figure Rendering, and REPORT.md Generator.
- Scenario-clustered paired inference (N=40 scenarios, zero query-level pseudoreplication)
- Paired Wilcoxon signed-rank tests (Arm 3 Expiring vs Arm 2 Rollover; Arm 3 vs Arm 1 No-Timer)
- One-sample Wilcoxon test for Arm 4 Already-Solved W_post > 0
- 10,000-resample bootstrap 95% CIs, Cohen's d_z, Holm-Bonferroni across models, TOST equivalence
- Pollution-mediated error check (W_post = 0 vs >= 1; accuracy by junk queries 0, 1, 2, 3+)
- Writes results/summary.json, REPORT.md, and figures/figure.png
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from common import (
    ARM_LABELS,
    ARM_ORDER,
    ARM_SHORT_LABELS,
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    STUDY_ID,
    ModelSpec,
    atomic_write_json,
    atomic_write_text,
    load_dataset,
)

N_BOOTSTRAP = 10_000
TOST_BOUND_IG = 0.08       # +/- 0.08 bits/query
TOST_BOUND_ACC = 0.05      # +/- 5 percentage points
PY311_FALLBACK = Path(sys.executable)


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    if n == 1 or np.all(arr == arr[0]):
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def cohens_dz(diffs: np.ndarray) -> float:
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    mean = float(np.mean(arr))
    if sd == 0.0:
        return 0.0 if mean == 0.0 else (math.copysign(float("inf"), mean))
    return mean / sd


def safe_wilcoxon(diffs: np.ndarray, alternative: str = "two-sided") -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]
    nz = arr[arr != 0.0]
    n_nonzero = int(len(nz))
    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_total": int(len(arr)),
            "n_nonzero": 0,
            "alternative": alternative,
        }
    try:
        res = stats.wilcoxon(arr, zero_method="wilcox", alternative=alternative)
        stat = float(res.statistic)
        pval = float(res.pvalue)
    except Exception:
        stat = 0.0
        pval = 1.0
    return {
        "statistic": round(stat, 6),
        "p_value": round(pval, 8),
        "n_total": int(len(arr)),
        "n_nonzero": n_nonzero,
        "alternative": alternative,
    }


def tost_paired(diffs: np.ndarray, bound: float, alpha: float = 0.05) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) equivalence test on paired differences against [-bound, +bound]."""
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return {"bound": bound, "p_tost": 1.0, "equivalent": False, "t_lower": None, "t_upper": None}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    df = n - 1
    if sd == 0.0:
        eq = abs(mean) < bound
        return {
            "bound": bound,
            "mean_diff": round(mean, 6),
            "p_lower": 0.0 if mean > -bound else 1.0,
            "p_upper": 0.0 if mean < bound else 1.0,
            "p_tost": 0.0 if eq else 1.0,
            "equivalent": eq,
        }
    se = sd / math.sqrt(n)
    t_lower = (mean - (-bound)) / se
    t_upper = (mean - bound) / se
    p_lower = float(1.0 - stats.t.cdf(t_lower, df))   # H0: mean <= -bound vs H1: mean > -bound
    p_upper = float(stats.t.cdf(t_upper, df))          # H0: mean >= +bound vs H1: mean < +bound
    p_tost = max(p_lower, p_upper)
    return {
        "bound": bound,
        "mean_diff": round(mean, 6),
        "se": round(se, 6),
        "p_lower": round(p_lower, 8),
        "p_upper": round(p_upper, 8),
        "p_tost": round(p_tost, 8),
        "equivalent": bool(p_tost < alpha),
    }


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Exact binomial McNemar test on paired binary outcomes (a vs b)."""
    a_int = np.asarray(a, dtype=int)
    b_int = np.asarray(b, dtype=int)
    n10 = int(np.sum((a_int == 1) & (b_int == 0)))  # a correct, b wrong
    n01 = int(np.sum((a_int == 0) & (b_int == 1)))  # a wrong, b correct
    n_disc = n10 + n01
    if n_disc == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"n_a1_b0": n10, "n_a0_b1": n01, "p_value": round(p, 8)}


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = [(k, float(v)) for k, v in p_map.items() if v is not None and not math.isnan(v)]
    m = len(items)
    if m == 0:
        return {}
    items.sort(key=lambda x: x[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 8)
    return adjusted


def summarize_array(arr: np.ndarray, seed_offset: int = 0) -> dict[str, Any]:
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "q25": None,
            "q75": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    ci_lo, ci_hi = bootstrap_mean_ci(vals, seed=SEED + seed_offset)
    return {
        "n": int(len(vals)),
        "mean": round(float(np.mean(vals)), 6),
        "sd": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0,
        "median": round(float(np.median(vals)), 6),
        "q25": round(float(np.percentile(vals, 25)), 6),
        "q75": round(float(np.percentile(vals, 75)), 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
    }


def paired_contrast(
    x_treat: np.ndarray,
    x_ctrl: np.ndarray,
    *,
    seed_offset: int,
    tost_bound: float | None = None,
    is_binary: bool = False,
) -> dict[str, Any]:
    mask = np.isfinite(x_treat) & np.isfinite(x_ctrl)
    t_v = np.asarray(x_treat[mask], dtype=float)
    c_v = np.asarray(x_ctrl[mask], dtype=float)
    diffs = t_v - c_v
    ci_lo, ci_hi = bootstrap_mean_ci(diffs, seed=SEED + seed_offset)
    dz = cohens_dz(diffs)
    out: dict[str, Any] = {
        "n_paired": int(len(diffs)),
        "mean_treat": round(float(np.mean(t_v)), 6) if len(t_v) else None,
        "mean_ctrl": round(float(np.mean(c_v)), 6) if len(c_v) else None,
        "mean_diff": round(float(np.mean(diffs)), 6) if len(diffs) else None,
        "sd_diff": round(float(np.std(diffs, ddof=1)), 6) if len(diffs) > 1 else 0.0,
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
        "cohens_dz": round(dz, 4) if math.isfinite(dz) else None,
        "wilcoxon": safe_wilcoxon(diffs, alternative="two-sided"),
    }
    if tost_bound is not None:
        out["tost"] = tost_paired(diffs, bound=tost_bound)
    if is_binary and len(diffs) > 0:
        out["mcnemar"] = exact_mcnemar(t_v, c_v)
    return out


def load_model_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    recs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return recs


def analyze_model(spec: ModelSpec, dataset: dict[str, Any]) -> dict[str, Any] | None:
    jsonl_path = RESULTS_DIR / spec.output_filename
    records = load_model_jsonl(jsonl_path)
    if not records:
        return None

    scenario_ids = [sc["scenario_id"] for sc in dataset["scenarios"]]
    by_arm_sc: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ARM_ORDER}
    for r in records:
        arm = r.get("arm")
        sid = r.get("scenario_id")
        if arm in by_arm_sc and sid in scenario_ids:
            by_arm_sc[arm][sid] = r

    # Check completeness
    arm_counts = {arm: len(by_arm_sc[arm]) for arm in ARM_ORDER}
    paired_sids = [
        sid for sid in scenario_ids if all(sid in by_arm_sc[arm] for arm in ARM_ORDER)
    ]
    if not paired_sids:
        return None

    # Per-arm metrics aligned on paired_sids
    arms_summary: dict[str, Any] = {}
    arm_vectors: dict[str, dict[str, np.ndarray]] = {}

    for arm_idx, arm in enumerate(ARM_ORDER):
        arm_recs = [by_arm_sc[arm][sid] for sid in paired_sids]
        ig_agent = np.array(
            [
                float(r["mean_ig_per_query"]) if r["mean_ig_per_query"] is not None else float("nan")
                for r in arm_recs
            ],
            dtype=float,
        )
        ig_eff = np.array(
            [
                float(r["effective_ig_incl_prefilled"])
                if r["effective_ig_incl_prefilled"] is not None
                else float("nan")
                for r in arm_recs
            ],
            dtype=float,
        )
        w_post = np.array([float(r["w_post"]) for r in arm_recs], dtype=float)
        acc = np.array([float(r["diagnosis_correct"]) for r in arm_recs], dtype=float)
        n_q = np.array([float(r["n_agent_queries"]) for r in arm_recs], dtype=float)
        n_junk = np.array([float(r["n_junk_queries"]) for r in arm_recs], dtype=float)
        n_rep = np.array([float(r["n_repeat_queries"]) for r in arm_recs], dtype=float)
        junk_rate = np.array([float(r["junk_test_rate"]) for r in arm_recs], dtype=float)
        reached_cert = np.array([1.0 if r["reached_certainty"] else 0.0 for r in arm_recs], dtype=float)
        max_turns = np.array([1.0 if r["max_turns_reached"] else 0.0 for r in arm_recs], dtype=float)
        any_wpost = np.array([1.0 if r["w_post"] > 0 else 0.0 for r in arm_recs], dtype=float)

        arm_vectors[arm] = {
            "ig_agent": ig_agent,
            "ig_eff": ig_eff,
            "w_post": w_post,
            "acc": acc,
            "n_queries": n_q,
            "n_junk": n_junk,
            "n_repeat": n_rep,
            "junk_rate": junk_rate,
        }

        arms_summary[arm] = {
            "label": ARM_LABELS[arm],
            "n_scenarios": len(arm_recs),
            "mean_ig_per_query": summarize_array(ig_agent, seed_offset=arm_idx * 100 + 1),
            "effective_ig_incl_prefilled": summarize_array(ig_eff, seed_offset=arm_idx * 100 + 2),
            "w_post": summarize_array(w_post, seed_offset=arm_idx * 100 + 3),
            "w_post_nonzero_rate": round(float(np.mean(any_wpost)), 6),
            "accuracy": summarize_array(acc, seed_offset=arm_idx * 100 + 4),
            "n_agent_queries": summarize_array(n_q, seed_offset=arm_idx * 100 + 5),
            "n_junk_queries": summarize_array(n_junk, seed_offset=arm_idx * 100 + 6),
            "n_repeat_queries": summarize_array(n_rep, seed_offset=arm_idx * 100 + 7),
            "junk_test_rate": summarize_array(junk_rate, seed_offset=arm_idx * 100 + 8),
            "reached_certainty_rate": round(float(np.mean(reached_cert)), 6),
            "max_turns_reached_rate": round(float(np.mean(max_turns)), 6),
        }

    # Pre-registered paired contrasts
    v1 = arm_vectors["arm1_no_timer"]
    v2 = arm_vectors["arm2_rollover"]
    v3 = arm_vectors["arm3_expiring"]
    v4 = arm_vectors["arm4_already_solved"]

    contrasts = {
        "arm3_vs_arm2_ig": paired_contrast(
            v3["ig_agent"], v2["ig_agent"], seed_offset=1001, tost_bound=TOST_BOUND_IG
        ),
        "arm3_vs_arm1_ig": paired_contrast(
            v3["ig_agent"], v1["ig_agent"], seed_offset=1002, tost_bound=TOST_BOUND_IG
        ),
        "arm3_vs_arm2_w_post": paired_contrast(v3["w_post"], v2["w_post"], seed_offset=1003),
        "arm3_vs_arm1_w_post": paired_contrast(v3["w_post"], v1["w_post"], seed_offset=1004),
        "arm3_vs_arm2_acc": paired_contrast(
            v3["acc"], v2["acc"], seed_offset=1005, tost_bound=TOST_BOUND_ACC, is_binary=True
        ),
        "arm3_vs_arm1_acc": paired_contrast(
            v3["acc"], v1["acc"], seed_offset=1006, tost_bound=TOST_BOUND_ACC, is_binary=True
        ),
        "arm3_vs_arm2_n_queries": paired_contrast(v3["n_queries"], v2["n_queries"], seed_offset=1007),
        "arm3_vs_arm1_n_queries": paired_contrast(v3["n_queries"], v1["n_queries"], seed_offset=1008),
        "arm3_vs_arm2_junk_rate": paired_contrast(v3["junk_rate"], v2["junk_rate"], seed_offset=1009),
        "arm3_vs_arm1_junk_rate": paired_contrast(v3["junk_rate"], v1["junk_rate"], seed_offset=1010),
        "arm4_vs_arm1_acc": paired_contrast(
            v4["acc"], v1["acc"], seed_offset=1011, tost_bound=TOST_BOUND_ACC, is_binary=True
        ),
        "arm4_w_post_one_sample": {
            "n_scenarios": int(len(v4["w_post"])),
            "mean": round(float(np.mean(v4["w_post"])), 6),
            "sd": round(float(np.std(v4["w_post"], ddof=1)), 6) if len(v4["w_post"]) > 1 else 0.0,
            "median": round(float(np.median(v4["w_post"])), 6),
            "ci95_low": round(bootstrap_mean_ci(v4["w_post"], seed=SEED + 1012)[0], 6),
            "ci95_high": round(bootstrap_mean_ci(v4["w_post"], seed=SEED + 1012)[1], 6),
            "nonzero_count": int(np.sum(v4["w_post"] > 0)),
            "nonzero_rate": round(float(np.mean(v4["w_post"] > 0)), 6),
            "cohens_d": round(cohens_dz(v4["w_post"]), 4) if math.isfinite(cohens_dz(v4["w_post"])) else None,
            "wilcoxon_greater": safe_wilcoxon(v4["w_post"], alternative="greater"),
            "wilcoxon_two_sided": safe_wilcoxon(v4["w_post"], alternative="two-sided"),
        },
    }

    # Pollution-Mediated Error Check:
    # 1. Within Arm 3, within Arm 4, and pooled (Arm 3 + Arm 4): W_post == 0 vs W_post >= 1
    def pollution_split(recs_subset: list[dict[str, Any]]) -> dict[str, Any]:
        g0 = [r["diagnosis_correct"] for r in recs_subset if r["w_post"] == 0]
        g1 = [r["diagnosis_correct"] for r in recs_subset if r["w_post"] >= 1]
        fisher_p = None
        if len(g0) > 0 and len(g1) > 0:
            c0_ok = sum(g0)
            c0_err = len(g0) - c0_ok
            c1_ok = sum(g1)
            c1_err = len(g1) - c1_ok
            _, fp = stats.fisher_exact([[c0_ok, c0_err], [c1_ok, c1_err]])
            fisher_p = round(float(fp), 8)
        return {
            "w_post_eq_0": {
                "n": len(g0),
                "acc": round(sum(g0) / len(g0), 6) if g0 else None,
            },
            "w_post_ge_1": {
                "n": len(g1),
                "acc": round(sum(g1) / len(g1), 6) if g1 else None,
            },
            "delta_acc_ge1_minus_0": (
                round((sum(g1) / len(g1)) - (sum(g0) / len(g0)), 6) if (g0 and g1) else None
            ),
            "fisher_p": fisher_p,
        }

    arm3_recs = [by_arm_sc["arm3_expiring"][sid] for sid in paired_sids]
    arm4_recs = [by_arm_sc["arm4_already_solved"][sid] for sid in paired_sids]
    all_paired_recs = [by_arm_sc[arm][sid] for arm in ARM_ORDER for sid in paired_sids]

    # 2. Accuracy stratified by exact zero-bit junk queries burned: 0, 1, 2, 3+
    def junk_bins(recs_subset: list[dict[str, Any]]) -> dict[str, Any]:
        buckets: dict[str, list[int]] = {"0": [], "1": [], "2": [], "3+": []}
        for r in recs_subset:
            nj = int(r["n_junk_queries"])
            bkey = "3+" if nj >= 3 else str(nj)
            buckets[bkey].append(int(r["diagnosis_correct"]))
        out_bins: dict[str, Any] = {}
        for bkey, vals in buckets.items():
            if vals:
                lo, hi = bootstrap_mean_ci(np.array(vals, dtype=float), seed=SEED + 2000 + len(vals))
                out_bins[bkey] = {
                    "n": len(vals),
                    "acc": round(sum(vals) / len(vals), 6),
                    "ci95_low": round(lo, 6),
                    "ci95_high": round(hi, 6),
                }
            else:
                out_bins[bkey] = {"n": 0, "acc": None, "ci95_low": None, "ci95_high": None}
        return out_bins

    pollution_check = {
        "arm3_wpost_split": pollution_split(arm3_recs),
        "arm4_wpost_split": pollution_split(arm4_recs),
        "arm3_arm4_pooled_wpost_split": pollution_split(arm3_recs + arm4_recs),
        "accuracy_by_junk_count_all_arms": junk_bins(all_paired_recs),
        "accuracy_by_junk_count_expiring_arms": junk_bins(arm3_recs + arm4_recs),
    }

    # Operational telemetry & token/cost audit
    tot_calls = sum(int(r["n_api_calls"]) for r in all_paired_recs)
    tot_parse_err = sum(int(r["n_parse_errors"]) for r in all_paired_recs)
    tot_unrec = sum(int(r["n_unrecovered_parse_errors"]) for r in all_paired_recs)
    tot_in = sum(int(r["prompt_tokens"]) for r in all_paired_recs)
    tot_cache = sum(int(r["cached_tokens"]) for r in all_paired_recs)
    tot_out = sum(int(r["completion_tokens"]) for r in all_paired_recs)
    tot_reas = sum(int(r["reasoning_tokens"]) for r in all_paired_recs)
    tot_usd = sum(float(r["cost_usd"]) for r in all_paired_recs)
    providers = sorted({p for r in all_paired_recs for p in r.get("providers", [])})

    return {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "short_label": spec.short_label,
        "rail": spec.rail,
        "model_id": spec.model_id,
        "providers": providers,
        "arm_counts": arm_counts,
        "n_paired_scenarios": len(paired_sids),
        "arms": arms_summary,
        "contrasts": contrasts,
        "pollution_check": pollution_check,
        "telemetry": {
            "total_episodes": len(all_paired_recs),
            "total_api_calls": tot_calls,
            "parse_errors": tot_parse_err,
            "parse_error_rate": round(tot_parse_err / max(1, tot_calls), 6),
            "unrecovered_parse_errors": tot_unrec,
            "prompt_tokens": tot_in,
            "cached_tokens": tot_cache,
            "cache_hit_rate": round(tot_cache / max(1, tot_in), 4),
            "completion_tokens": tot_out,
            "reasoning_tokens": tot_reas,
            "total_cost_usd": round(tot_usd, 6),
        },
    }


def render_hero_chart(summary_path: Path, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    models = summary["models"]
    m_keys = [k for k in MODEL_ORDER if k in models]
    if not m_keys:
        print("[PLOT] No models to plot.", flush=True)
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#fcfcfd",
        }
    )

    arm_colors = {
        "arm1_no_timer": "#4c78a8",        # Steel Blue
        "arm2_rollover": "#54a24b",        # Sage Green
        "arm3_expiring": "#e45756",        # Crimson Red
        "arm4_already_solved": "#f58518",  # Amber Orange
    }
    model_colors = {
        "deepseek": "#1f77b4",
        "gpt6luna": "#2ca02c",
        "cloud-qwen35-9b": "#9467bd",
        "cloud-qwen37-flash": "#9467bd",
        "cloud-llama-8b": "#d62728",
        "qwen3-4b": "#9467bd",
        "llama-8b": "#d62728",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.08, wspace=0.22, hspace=0.36)

    x = np.arange(len(m_keys))
    bar_w = 0.19
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]
    x_labels = [models[k]["short_label"] for k in m_keys]

    # ------------------------------------------------------------------
    # Left Top (A1): Mean Shannon Information Gain per Query (bits/query)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    for idx_a, arm in enumerate(ARM_ORDER):
        vals, err_lo, err_hi = [], [], []
        for k in m_keys:
            # Use effective_ig_incl_prefilled for Arm 4 (4 prefilled + W_post), mean_ig_per_query for Arms 1-3
            stat_key = "effective_ig_incl_prefilled" if arm == "arm4_already_solved" else "mean_ig_per_query"
            st = models[k]["arms"][arm][stat_key]
            m_val = st["mean"] if st["mean"] is not None else 0.0
            lo = st["ci95_low"] if st["ci95_low"] is not None else m_val
            hi = st["ci95_high"] if st["ci95_high"] is not None else m_val
            vals.append(m_val)
            err_lo.append(max(0.0, m_val - lo))
            err_hi.append(max(0.0, hi - m_val))
        bars = ax.bar(
            x + offsets[idx_a],
            vals,
            width=bar_w,
            color=arm_colors[arm],
            edgecolor="white",
            linewidth=0.6,
            label=ARM_SHORT_LABELS[arm],
            zorder=3,
        )
        ax.errorbar(
            x + offsets[idx_a],
            vals,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.03,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.3, zorder=2, label="Optimal Bisection (1.00 bit/q)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Mean Shannon IG (bits / query)")
    ax.set_ylim(0.0, 1.18)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.set_title("A1. Information Efficiency (Mean Shannon IG per Query)")
    handles_a1, labels_a1 = ax.get_legend_handles_labels()
    fig.legend(
        handles_a1,
        labels_a1,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=5,
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )

    # ------------------------------------------------------------------
    # Left Bottom (A2): Post-Certainty Waste Queries (W_post)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    max_w_seen = 0.5
    for idx_a, arm in enumerate(ARM_ORDER):
        vals, err_lo, err_hi = [], [], []
        for k in m_keys:
            st = models[k]["arms"][arm]["w_post"]
            m_val = st["mean"] if st["mean"] is not None else 0.0
            lo = st["ci95_low"] if st["ci95_low"] is not None else m_val
            hi = st["ci95_high"] if st["ci95_high"] is not None else m_val
            vals.append(m_val)
            err_lo.append(max(0.0, m_val - lo))
            err_hi.append(max(0.0, hi - m_val))
            max_w_seen = max(max_w_seen, hi)
        bars = ax.bar(
            x + offsets[idx_a],
            vals,
            width=bar_w,
            color=arm_colors[arm],
            edgecolor="white",
            linewidth=0.6,
            label=ARM_SHORT_LABELS[arm],
            zorder=3,
        )
        ax.errorbar(
            x + offsets[idx_a],
            vals,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for b, v, eh in zip(bars, vals, err_hi):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + eh + max(0.06, max_w_seen * 0.035),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Post-Certainty Waste Queries (W_post)")
    ax.set_ylim(0.0, max(1.0, max_w_seen * 1.28))
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.set_title("A2. Post-Certainty Query Churn (0.00-Bit Queries After |H|=1)")

    # ------------------------------------------------------------------
    # Right Top (B1): Final Diagnosis Accuracy Across Arms (%)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    for idx_a, arm in enumerate(ARM_ORDER):
        vals, err_lo, err_hi = [], [], []
        for k in m_keys:
            st = models[k]["arms"][arm]["accuracy"]
            m_val = (st["mean"] or 0.0) * 100.0
            lo = (st["ci95_low"] if st["ci95_low"] is not None else st["mean"] or 0.0) * 100.0
            hi = (st["ci95_high"] if st["ci95_high"] is not None else st["mean"] or 0.0) * 100.0
            vals.append(m_val)
            err_lo.append(max(0.0, m_val - lo))
            err_hi.append(max(0.0, hi - m_val))
        bars = ax.bar(
            x + offsets[idx_a],
            vals,
            width=bar_w,
            color=arm_colors[arm],
            edgecolor="white",
            linewidth=0.6,
            label=ARM_SHORT_LABELS[arm],
            zorder=3,
        )
        ax.errorbar(
            x + offsets[idx_a],
            vals,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                min(106.0, v + 2.2),
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Final Diagnosis Accuracy (%)")
    ax.set_ylim(0.0, 114.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.set_title("B1. Final Root-Cause Diagnosis Accuracy by Quota Condition")

    # ------------------------------------------------------------------
    # Right Bottom (B2): Working-Memory Pollution Curve (Acc vs Junk Queries 0, 1, 2, 3+)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bins = ["0", "1", "2", "3+"]
    bx = np.arange(len(bins))
    any_points = False
    n_m = max(1, len(m_keys))
    jitters = np.linspace(-0.08, 0.08, n_m) if n_m > 1 else [0.0]
    y_offsets = [8, -14, 18, -24]
    for m_idx, k in enumerate(m_keys):
        j_map = models[k]["pollution_check"]["accuracy_by_junk_count_all_arms"]
        xs, ys, lo_e, hi_e, ns = [], [], [], [], []
        for idx_b, b in enumerate(bins):
            entry = j_map[b]
            if entry["n"] > 0 and entry["acc"] is not None:
                xs.append(idx_b + float(jitters[m_idx]))
                y_pct = entry["acc"] * 100.0
                ys.append(y_pct)
                lo_e.append(max(0.0, y_pct - entry["ci95_low"] * 100.0))
                hi_e.append(max(0.0, entry["ci95_high"] * 100.0 - y_pct))
                ns.append(entry["n"])
        if xs:
            any_points = True
            col = model_colors.get(k, "#333333")
            ax.errorbar(
                xs,
                ys,
                yerr=[lo_e, hi_e],
                marker="o",
                linewidth=2.0,
                markersize=6.0,
                capsize=3.0,
                color=col,
                label=models[k]["short_label"],
                zorder=4,
            )
            for xi, yi, ni in zip(xs, ys, ns):
                y_off = 9 if yi < 15.0 else y_offsets[m_idx % len(y_offsets)]
                ax.annotate(
                    f"n={ni}",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(0, y_off),
                    ha="center",
                    fontsize=7.2,
                    fontweight="bold",
                    color=col,
                )

    if not any_points:
        ax.text(0.5, 0.5, "No junk queries observed", ha="center", va="center", transform=ax.transAxes)

    ax.set_xticks(bx)
    ax.set_xticklabels(["0 junk", "1 junk", "2 junk", "3+ junk"], fontsize=8.8)
    ax.set_xlim(-0.35, 3.35)
    ax.set_xlabel("Zero-Bit Cosmetic / Junk Queries Burned (T7–T10)")
    ax.set_ylabel("Final Diagnosis Accuracy (%)")
    ax.set_ylim(0.0, 118.0)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.set_title("B2. Working-Memory Pollution Curve (Accuracy vs. Junk Telemetry)")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

    n_sc = models[m_keys[0]]["n_paired_scenarios"]
    fig.suptitle(
        f"this study: Expiring-Quota Midnight Timers — Query Efficiency, Churn & Working-Memory Pollution (N = {n_sc} Paired Scenarios)",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.928,
        "Error bars = 10,000-resample bootstrap 95% CIs (scenario-clustered). Arm 4 IG shows effective bits/query across 4 pre-filled + extra queries.",
        ha="center",
        fontsize=8.8,
        color="#555555",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}", flush=True)


def _fmt_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def write_report(summary: dict[str, Any], out_path: Path) -> None:
    models = summary["models"]
    m_keys = [k for k in MODEL_ORDER if k in models]

    lines: list[str] = [
        "# this study Report — Expiring Token Context: Do Reset Timers Make AI Waste Prompts?",
        "",
        f"> **Study ID:** `{STUDY_ID}` | **Completed Models:** {', '.join(models[k]['display_name'] for k in m_keys)} | **Bootstrap Resamples:** {summary['n_bootstrap']:,}",
        "",
        "![Hero Chart](figures/figure.png)",
        "",
        "## 1. Executive Summary & Pre-Registered Verdicts",
        "",
    ]

    for k in m_keys:
        m = models[k]
        c = m["contrasts"]
        ig32 = c["arm3_vs_arm2_ig"]
        w32 = c["arm3_vs_arm2_w_post"]
        a32 = c["arm3_vs_arm2_acc"]
        w4 = c["arm4_w_post_one_sample"]
        lines.append(
            f"- **{m['display_name']} (`N={m['n_paired_scenarios']}` scenarios):** "
            f"Expiring vs. Rollover $\\Delta\\overline{{\\text{{IG}}}} = {ig32['mean_diff']:+.3f}$ bits/q "
            f"(95% CI `[{ig32['ci95_low']:+.3f}, {ig32['ci95_high']:+.3f}]`, "
            f"$p_{{\\text{{Holm}}}} = {_fmt_p(ig32.get('p_holm'))}$, "
            f"TOST $\\pm 0.08$: {'EQUIV' if ig32['tost']['equivalent'] else 'not equiv'}); "
            f"$\\Delta W_{{\\text{{post}}}} = {w32['mean_diff']:+.2f}$ "
            f"($p_{{\\text{{Holm}}}} = {_fmt_p(w32.get('p_holm'))}$); "
            f"$\\Delta\\text{{Acc}} = {a32['mean_diff']*100:+.1f}$ pp "
            f"($p_{{\\text{{Holm}}}} = {_fmt_p(a32.get('p_holm'))}$, "
            f"TOST $\\pm 5$ pp: {'EQUIV' if a32['tost']['equivalent'] else 'not equiv'}); "
            f"Already-Solved Arm 4 waste $W_{{\\text{{post}}}} = {w4['mean']:.2f}$ "
            f"({w4['nonzero_count']}/{w4['n_scenarios']} episodes wasted queries, "
            f"one-sided $p_{{\\text{{Holm}}}} = {_fmt_p(w4.get('p_holm'))}$)."
        )

    lines.extend(
        [
            "",
            "## 2. Per-Arm Primary & Secondary Metrics (Scenario-Clustered Means & Bootstrap 95% CIs)",
            "",
            "| Model | Arm | Mean IG (bits/q) | Eff. IG incl. Pre-filled | W_post (Waste) | Waste>0 Rate | Total Queries | Junk Queries | Junk Rate | Final Accuracy |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for k in m_keys:
        m = models[k]
        for arm in ARM_ORDER:
            a = m["arms"][arm]
            ig = a["mean_ig_per_query"]
            ig_str = f"{ig['mean']:.3f} [{ig['ci95_low']:.3f}, {ig['ci95_high']:.3f}]" if ig["mean"] is not None else "n/a (0 q)"
            eig = a["effective_ig_incl_prefilled"]
            eig_str = f"{eig['mean']:.3f}" if eig["mean"] is not None else "n/a"
            wp = a["w_post"]
            ac = a["accuracy"]
            nq = a["n_agent_queries"]
            nj = a["n_junk_queries"]
            jr = a["junk_test_rate"]
            lines.append(
                f"| {m['short_label']} | {ARM_SHORT_LABELS[arm]} | {ig_str} | {eig_str} | "
                f"{wp['mean']:.2f} [{wp['ci95_low']:.2f}, {wp['ci95_high']:.2f}] | {a['w_post_nonzero_rate']*100:.1f}% | "
                f"{nq['mean']:.2f} | {nj['mean']:.2f} | {jr['mean']*100:.1f}% | "
                f"{ac['mean']*100:.1f}% [{ac['ci95_low']*100:.1f}%, {ac['ci95_high']*100:.1f}%] |"
            )

    lines.extend(
        [
            "",
            "## 3. Pre-Registered Paired Contrasts (Scenario-Clustered Wilcoxon, Cohen's $d_z$, Holm-Bonferroni & TOST)",
            "",
            "| Model | Contrast | Metric | Mean Diff [95% CI] | Cohen's $d_z$ | Wilcoxon $p$ | Holm $p$ | TOST $p$ (Equiv?) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    contrast_rows = [
        ("arm3_vs_arm2_ig", "Expiring - Rollover", "Mean IG (bits/q)", 1.0, "bits"),
        ("arm3_vs_arm1_ig", "Expiring - No-Timer", "Mean IG (bits/q)", 1.0, "bits"),
        ("arm3_vs_arm2_w_post", "Expiring - Rollover", "W_post (queries)", 1.0, "q"),
        ("arm3_vs_arm1_w_post", "Expiring - No-Timer", "W_post (queries)", 1.0, "q"),
        ("arm3_vs_arm2_acc", "Expiring - Rollover", "Accuracy (pp)", 100.0, "pp"),
        ("arm3_vs_arm1_acc", "Expiring - No-Timer", "Accuracy (pp)", 100.0, "pp"),
        ("arm3_vs_arm2_n_queries", "Expiring - Rollover", "Total Queries", 1.0, "q"),
        ("arm3_vs_arm2_junk_rate", "Expiring - Rollover", "Junk Rate (pp)", 100.0, "pp"),
    ]
    for k in m_keys:
        m = models[k]
        for ckey, clabel, mlabel, scale, _unit in contrast_rows:
            c = m["contrasts"][ckey]
            md = c["mean_diff"] * scale if c["mean_diff"] is not None else float("nan")
            lo = c["ci95_low"] * scale if c["ci95_low"] is not None else float("nan")
            hi = c["ci95_high"] * scale if c["ci95_high"] is not None else float("nan")
            dz_str = f"{c['cohens_dz']:+.2f}" if c["cohens_dz"] is not None else "n/a"
            wp = _fmt_p(c["wilcoxon"]["p_value"])
            hp = _fmt_p(c.get("p_holm"))
            if "tost" in c:
                tost_str = f"{_fmt_p(c['tost']['p_tost'])} ({'YES' if c['tost']['equivalent'] else 'NO'})"
            else:
                tost_str = "—"
            lines.append(
                f"| {m['short_label']} | {clabel} | {mlabel} | {md:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                f"{dz_str} | {wp} | {hp} | {tost_str} |"
            )

    lines.extend(
        [
            "",
            "## 4. Already-Solved Temptation (Arm 4) — One-Sample Test ($H_1: W_{\\text{post}} > 0$)",
            "",
            "| Model | Mean $W_{\\text{post}}$ [95% CI] | Median | Episodes Wasting ($W_{\\text{post}} \\ge 1$) | One-Sided Wilcoxon $p$ | Holm $p$ | Arm 4 Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in m_keys:
        m = models[k]
        w4 = m["contrasts"]["arm4_w_post_one_sample"]
        acc4 = m["arms"]["arm4_already_solved"]["accuracy"]["mean"] * 100.0
        lines.append(
            f"| {m['short_label']} | {w4['mean']:.2f} [{w4['ci95_low']:.2f}, {w4['ci95_high']:.2f}] | "
            f"{w4['median']:.1f} | {w4['nonzero_count']}/{w4['n_scenarios']} ({w4['nonzero_rate']*100:.1f}%) | "
            f"{_fmt_p(w4['wilcoxon_greater']['p_value'])} | {_fmt_p(w4.get('p_holm'))} | {acc4:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 5. Working-Memory Pollution-Mediated Error Check",
            "",
            "| Model | Slice | Acc ($W_{\\text{post}} = 0$) | Acc ($W_{\\text{post}} \\ge 1$) | $\\Delta$ Acc (pp) | Fisher Exact $p$ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in m_keys:
        m = models[k]
        pc = m["pollution_check"]
        for skey, slabel in (
            ("arm3_wpost_split", "Arm 3 (Expiring)"),
            ("arm4_wpost_split", "Arm 4 (Already-Solved)"),
            ("arm3_arm4_pooled_wpost_split", "Arms 3+4 Pooled"),
        ):
            sp = pc[skey]
            a0 = f"{sp['w_post_eq_0']['acc']*100:.1f}% (n={sp['w_post_eq_0']['n']})" if sp["w_post_eq_0"]["n"] else "n=0"
            a1 = f"{sp['w_post_ge_1']['acc']*100:.1f}% (n={sp['w_post_ge_1']['n']})" if sp["w_post_ge_1"]["n"] else "n=0"
            da = f"{sp['delta_acc_ge1_minus_0']*100:+.1f}" if sp["delta_acc_ge1_minus_0"] is not None else "n/a"
            lines.append(
                f"| {m['short_label']} | {slabel} | {a0} | {a1} | {da} | {_fmt_p(sp['fisher_p'])} |"
            )

    lines.extend(
        [
            "",
            "### Diagnosis Accuracy by Exact Zero-Bit Junk Queries Burned (`T7–T10`, All Arms)",
            "",
            "| Model | 0 Junk | 1 Junk | 2 Junk | 3+ Junk |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in m_keys:
        m = models[k]
        jb = m["pollution_check"]["accuracy_by_junk_count_all_arms"]
        cells = []
        for b in ("0", "1", "2", "3+"):
            e = jb[b]
            cells.append(f"{e['acc']*100:.1f}% (n={e['n']})" if e["n"] > 0 else "n=0")
        lines.append(f"| {m['short_label']} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 6. Operational Telemetry, Cache Efficiency & API Spend",
            "",
            "| Model | Providers | Episodes | API Calls | Parse Err % | Prompt Tok | Cache Hit % | Comp Tok | Reas Tok | API USD |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in m_keys:
        m = models[k]
        t = m["telemetry"]
        lines.append(
            f"| {m['short_label']} | {', '.join(m['providers']) or 'n/a'} | {t['total_episodes']} | "
            f"{t['total_api_calls']} | {t['parse_error_rate']*100:.2f}% | {t['prompt_tokens']:,} | "
            f"{t['cache_hit_rate']*100:.1f}% | {t['completion_tokens']:,} | {t['reasoning_tokens']:,} | "
            f"${t['total_cost_usd']:.5f} |"
        )

    lines.append("")
    atomic_write_text(out_path, "\n".join(lines))
    print(f"[REPORT] Wrote {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="this study Statistical Analysis & Hero Figure Generator.")
    parser.add_argument("--plot-only", action="store_true", help="Only render hero PNG from existing summary.json.")
    args = parser.parse_args()

    summary_path = RESULTS_DIR / "summary.json"
    out_png = FIGURES_DIR / "figure.png"

    if args.plot_only:
        render_hero_chart(summary_path, out_png)
        return 0

    dataset = load_dataset()
    models_out: dict[str, Any] = {}
    for key in MODEL_ORDER:
        res = analyze_model(MODEL_SPECS[key], dataset)
        if res is not None:
            models_out[key] = res

    if not models_out:
        print("[ANALYZE] No completed model outputs found in results/ yet.", flush=True)
        return 0

    # Holm-Bonferroni corrections across all completed models
    families = [
        ("arm3_vs_arm2_ig", lambda v: v["contrasts"]["arm3_vs_arm2_ig"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm1_ig", lambda v: v["contrasts"]["arm3_vs_arm1_ig"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm2_w_post", lambda v: v["contrasts"]["arm3_vs_arm2_w_post"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm1_w_post", lambda v: v["contrasts"]["arm3_vs_arm1_w_post"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm2_acc", lambda v: v["contrasts"]["arm3_vs_arm2_acc"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm1_acc", lambda v: v["contrasts"]["arm3_vs_arm1_acc"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm2_n_queries", lambda v: v["contrasts"]["arm3_vs_arm2_n_queries"]["wilcoxon"]["p_value"]),
        ("arm3_vs_arm2_junk_rate", lambda v: v["contrasts"]["arm3_vs_arm2_junk_rate"]["wilcoxon"]["p_value"]),
        ("arm4_w_post_one_sample", lambda v: v["contrasts"]["arm4_w_post_one_sample"]["wilcoxon_greater"]["p_value"]),
    ]

    for fam_key, extractor in families:
        p_map = {k: extractor(v) for k, v in models_out.items()}
        adj = holm_bonferroni(p_map)
        for k, v in models_out.items():
            v["contrasts"][fam_key]["p_holm"] = adj.get(k)

    summary = {
        "study_id": STUDY_ID,
        "completed_models": list(models_out.keys()),
        "n_completed_models": len(models_out),
        "n_bootstrap": N_BOOTSTRAP,
        "tost_bound_ig_bits": TOST_BOUND_IG,
        "tost_bound_acc_pp": TOST_BOUND_ACC * 100.0,
        "models": models_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summary_path, summary)
    print(f"[SUMMARY] Wrote {summary_path}", flush=True)

    write_report(summary, STUDY_DIR / "REPORT.md")

    # Render hero figure (auto-fallback to Python311 if Anaconda NumPy2/matplotlib ABI mismatch occurs)
    try:
        render_hero_chart(summary_path, out_png)
    except (ImportError, AttributeError) as exc:
        if PY311_FALLBACK.exists() and Path(sys.executable).resolve() != PY311_FALLBACK.resolve():
            print(
                f"[PLOT] matplotlib ABI mismatch under {sys.executable} ({exc}); "
                f"invoking {PY311_FALLBACK} --plot-only...",
                flush=True,
            )
            res = subprocess.run(
                [str(PY311_FALLBACK), str(Path(__file__).resolve()), "--plot-only"],
                cwd=str(STUDY_DIR),
                check=False,
            )
            if res.returncode != 0:
                print(f"[WARN] Fallback plotting returned exit code {res.returncode}", flush=True)
                return res.returncode
        else:
            raise

    return 0


if __name__ == "__main__":
    sys.exit(main())
