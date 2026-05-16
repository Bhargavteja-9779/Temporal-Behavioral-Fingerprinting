"""generate_report.py
=========================================================================
Aggregates all per-experiment JSONs, computes seed-level statistics,
runs significance tests, generates summary tables and the final
publication-ready outputs:

  - results/aggregate_summary.csv
  - results/aggregate_summary.json
  - results/significance_tests.json
  - results/latex_tables.tex
  - paper.md  (populated from paper.md template — {{PLACEHOLDERS}} filled)
=========================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from utils import (
    aggregate_seed_metrics, paired_t_test, wilcoxon_signed_rank,
    bootstrap_ci, cohens_d, write_json, read_json, ensure_dir,
)
import visualization as viz


METRICS_TABLE = [
    "accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1",
    "balanced_accuracy", "mcc", "roc_auc", "pr_auc", "fpr", "fnr",
    "inference_time_sec", "throughput_samples_per_sec",
]


# =========================================================================
# Loading per-experiment results
# =========================================================================
def load_all_results(results_dir: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    state_file = results_dir / "experiment_state.json"
    if not state_file.exists():
        # Fall back to scanning files.
        for fp in sorted(results_dir.glob("*.json")):
            if fp.name in {"experiment_state.json", "aggregate_summary.json",
                           "significance_tests.json", "dataset_summary.json"}:
                continue
            try:
                out.append(read_json(fp))
            except Exception:
                continue
        return out
    state = read_json(state_file)
    for k, v in state.get("experiments", {}).items():
        if v.get("status") == "complete" and v.get("result"):
            r = dict(v["result"]); r["key"] = k
            out.append(r)
    return out


# =========================================================================
# Aggregation
# =========================================================================
def aggregate_by_experiment_model(
    rows: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Group by (experiment, model); compute mean/std across seeds for test metrics."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        exp = r.get("experiment") or r.get("view") or r.get("key", "").split("__")[0]
        model = r.get("model")
        if not exp or not model:
            continue
        grouped[(exp, model)].append(r)

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (exp, model), group in grouped.items():
        test_metrics_list = [g.get("test_metrics", {}) for g in group if g.get("test_metrics")]
        delayed_list = [g.get("delayed_metrics", {}) for g in group if g.get("delayed_metrics")]
        agg = aggregate_seed_metrics(test_metrics_list) if test_metrics_list else {}
        agg_delayed = aggregate_seed_metrics(delayed_list) if delayed_list else {}
        out[(exp, model)] = {
            "n_seeds": len(group),
            "seeds": [g.get("seed") for g in group],
            "metrics_mean_std": agg,
            "delayed_metrics_mean_std": agg_delayed,
            "param_count": next((g.get("param_count") for g in group if g.get("param_count") is not None), None),
            "train_time_sec_mean": float(np.mean([g.get("train_time_sec", 0.0) for g in group])),
        }
    return out


# =========================================================================
# CSV / LaTeX output
# =========================================================================
def write_aggregate_csv(agg: Dict[Tuple[str, str], Dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    header = ["experiment", "model", "n_seeds"]
    for m in METRICS_TABLE:
        header += [f"{m}_mean", f"{m}_std"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header)
        for (exp, model), entry in sorted(agg.items()):
            row = [exp, model, entry["n_seeds"]]
            for m in METRICS_TABLE:
                stats = entry["metrics_mean_std"].get(m, {})
                row += [f"{stats.get('mean', float('nan')):.4f}", f"{stats.get('std', float('nan')):.4f}"]
            w.writerow(row)


def render_latex_table(agg: Dict[Tuple[str, str], Dict[str, Any]], path: Path) -> None:
    metrics = ["accuracy", "f1", "macro_f1", "roc_auc", "pr_auc", "mcc"]
    rows = []
    for (exp, model), entry in sorted(agg.items()):
        if exp != "full":
            continue
        row = [model.replace("_", r"\_")]
        for m in metrics:
            stats = entry["metrics_mean_std"].get(m, {})
            mean = stats.get("mean", float("nan"))
            std = stats.get("std", 0.0)
            row.append(f"{mean:.3f} $\\pm$ {std:.3f}" if not math.isnan(mean) else "—")
        rows.append(row)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-model test-set performance on the full temporal view (mean $\pm$ std across 3 seeds).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{l" + "c" * len(metrics) + "}",
        r"\toprule",
        " & ".join(["Model"] + [m.replace("_", r"\_") for m in metrics]) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    ensure_dir(path.parent)
    path.write_text("\n".join(lines), encoding="utf-8")


# =========================================================================
# Significance tests
# =========================================================================
def compute_significance(
    rows: List[Dict[str, Any]], metric: str = "f1",
) -> Dict[str, Dict[str, Any]]:
    """Run paired tests comparing key dichotomies:
       full vs install_only, full vs post_install_only,
       transformer vs mlp, gat vs mlp, ssl_encoder vs transformer.
    """
    def collect(predicate) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for r in rows:
            if predicate(r):
                seed = r.get("seed"); v = (r.get("test_metrics") or {}).get(metric)
                if seed is not None and v is not None:
                    out[seed] = float(v)
        return out

    comparisons = {
        "full_vs_install_only_transformer": (
            lambda r: r.get("experiment") == "full" and r.get("model") == "transformer",
            lambda r: r.get("experiment") == "install_only" and r.get("model") == "transformer",
        ),
        "full_vs_post_install_only_transformer": (
            lambda r: r.get("experiment") == "full" and r.get("model") == "transformer",
            lambda r: r.get("experiment") == "post_install_only" and r.get("model") == "transformer",
        ),
        "transformer_vs_mlp_full": (
            lambda r: r.get("experiment") == "full" and r.get("model") == "transformer",
            lambda r: r.get("experiment") == "full" and r.get("model") == "mlp",
        ),
        "gat_vs_mlp_full": (
            lambda r: r.get("experiment") == "full" and r.get("model") == "gat",
            lambda r: r.get("experiment") == "full" and r.get("model") == "mlp",
        ),
        "ssl_vs_transformer_full": (
            lambda r: r.get("experiment") == "full" and r.get("model") == "ssl_encoder",
            lambda r: r.get("experiment") == "full" and r.get("model") == "transformer",
        ),
        "attn_gru_vs_gru_full": (
            lambda r: r.get("experiment") == "full" and r.get("model") == "attn_gru",
            lambda r: r.get("experiment") == "full" and r.get("model") == "gru",
        ),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for label, (pa, pb) in comparisons.items():
        a = collect(pa); b = collect(pb)
        common = sorted(set(a) & set(b))
        if len(common) < 2:
            out[label] = {"n": len(common), "p_t": float("nan"),
                          "p_wilcoxon": float("nan"), "effect_d": float("nan")}
            continue
        av = [a[s] for s in common]; bv = [b[s] for s in common]
        out[label] = {
            "n": len(common),
            "mean_a": float(np.mean(av)), "mean_b": float(np.mean(bv)),
            "delta": float(np.mean(av) - np.mean(bv)),
            "t_test": paired_t_test(av, bv),
            "wilcoxon": wilcoxon_signed_rank(av, bv),
            "effect_d": cohens_d(av, bv),
        }
    # Bonferroni correction across comparisons (k = number of comparisons).
    k = sum(1 for v in out.values() if isinstance(v.get("t_test"), dict))
    for label, v in out.items():
        if isinstance(v.get("t_test"), dict):
            p_raw = v["t_test"].get("p", float("nan"))
            v["t_test"]["p_bonferroni"] = min(1.0, p_raw * k) if not math.isnan(p_raw) else float("nan")
    return out


# =========================================================================
# Best-model selection
# =========================================================================
def pick_best(
    agg: Dict[Tuple[str, str], Dict[str, Any]], metric: str = "f1",
) -> Tuple[Optional[Tuple[str, str]], Optional[float]]:
    best_key = None; best_score = -math.inf
    for k, v in agg.items():
        if k[0] != "full":
            continue
        m = v["metrics_mean_std"].get(metric, {}).get("mean", float("nan"))
        if not math.isnan(m) and m > best_score:
            best_score = m; best_key = k
    return best_key, (best_score if best_key else None)


# =========================================================================
# paper.md filler
# =========================================================================
def fill_paper_md(
    template_path: Path, out_path: Path, ctx: Dict[str, Any],
) -> None:
    if not template_path.exists():
        print(f"[generate_report] paper.md template not found at {template_path}")
        return
    text = template_path.read_text(encoding="utf-8")
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            if math.isnan(v): return "N/A"
            return f"{v:.4f}"
        if isinstance(v, (int, str)):
            return str(v)
        try:
            return json.dumps(v, indent=2, default=str)
        except Exception:
            return str(v)
    def repl(match: "re.Match[str]") -> str:
        key = match.group(1).strip()
        if key in ctx:
            return fmt(ctx[key])
        return match.group(0)  # leave unmatched placeholders visible
    new_text = re.sub(r"\{\{\s*([A-Z0-9_]+)\s*\}\}", repl, text)
    ensure_dir(out_path.parent)
    out_path.write_text(new_text, encoding="utf-8")


# =========================================================================
# Main
# =========================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["project"]["results_dir"])
    figures_dir = Path(cfg["project"]["figures_dir"])
    ensure_dir(results_dir); ensure_dir(figures_dir)

    rows = load_all_results(results_dir)
    if not rows:
        print("[generate_report] No completed experiments found.")
        return 1
    print(f"[generate_report] Loaded {len(rows)} completed experiments.")

    # Aggregate.
    agg = aggregate_by_experiment_model(rows)
    write_aggregate_csv(agg, results_dir / "aggregate_summary.csv")
    write_json(results_dir / "aggregate_summary.json",
               {f"{k[0]}::{k[1]}": v for k, v in agg.items()})

    # Significance.
    sig = compute_significance(rows, metric="f1")
    write_json(results_dir / "significance_tests.json", sig)

    # LaTeX table.
    render_latex_table(agg, results_dir / "latex_main_table.tex")

    # Model comparison heatmap.
    full_only = {model: v["metrics_mean_std"]
                 for (exp, model), v in agg.items() if exp == "full"}
    flat = {m: {mm: stats.get("mean", float("nan")) for mm, stats in d.items()}
            for m, d in full_only.items()}
    if flat:
        viz.plot_model_comparison_heatmap(
            flat,
            metrics=["accuracy", "f1", "macro_f1", "roc_auc", "pr_auc", "mcc"],
            out_path=figures_dir / "model_comparison_heatmap.png",
        )
        viz.plot_ablation_bar(
            {m: d.get("f1", float("nan")) for m, d in flat.items()},
            out_path=figures_dir / "model_f1_bars.png",
            title="Test F1 (full view)", ylabel="F1",
        )

    # Significance plot.
    sig_panel = []
    for label, v in sig.items():
        if isinstance(v.get("t_test"), dict):
            sig_panel.append({"label": label, "p": v["t_test"].get("p", 1.0)})
    if sig_panel:
        viz.plot_significance_panel(sig_panel, figures_dir / "significance_panel.png")

    # ------------------ paper.md context ------------------
    best_key, best_score = pick_best(agg, "f1")
    best_entry = agg.get(best_key, {}) if best_key else {}
    best_metrics = best_entry.get("metrics_mean_std", {})
    ds_summary = (results_dir / "dataset_summary.json")
    ds_info = read_json(ds_summary) if ds_summary.exists() else {}

    full_t = agg.get(("full", "transformer"), {}).get("metrics_mean_std", {})
    install_t = agg.get(("install_only", "transformer"), {}).get("metrics_mean_std", {})
    post_t = agg.get(("post_install_only", "transformer"), {}).get("metrics_mean_std", {})

    ctx: Dict[str, Any] = {
        # Project meta
        "PROJECT_TITLE": cfg["project"]["title"],
        "GENERATION_DATE": time.strftime("%Y-%m-%d %H:%M:%S"),
        # Dataset
        "DATASET_SOURCE": ds_info.get("source", "—"),
        "N_TOTAL": ds_info.get("n_total", "—"),
        "N_BENIGN": ds_info.get("n_benign", "—"),
        "N_MALICIOUS": ds_info.get("n_malicious", "—"),
        "N_DELAYED_POSITIVE": ds_info.get("n_delayed_positive", "—"),
        "N_STATIC_FEATURES": ds_info.get("n_static", "—"),
        "N_EVENT_FEATURES": ds_info.get("n_event_features", "—"),
        "N_NODE_FEATURES": ds_info.get("n_node_features", "—"),
        "N_SYSCALL_CLASSES": ds_info.get("n_syscall_classes", "—"),
        "SEQUENCE_LENGTH": ds_info.get("sequence_length", "—"),
        "INSTALL_PHASE_LENGTH": ds_info.get("install_phase_length", "—"),
        # Best model
        "BEST_MODEL": (best_key[1] if best_key else "—"),
        "BEST_VIEW":  (best_key[0] if best_key else "—"),
        "BEST_F1": best_metrics.get("f1", {}).get("mean", float("nan")),
        "BEST_F1_STD": best_metrics.get("f1", {}).get("std", float("nan")),
        "BEST_ROC_AUC": best_metrics.get("roc_auc", {}).get("mean", float("nan")),
        "BEST_PR_AUC": best_metrics.get("pr_auc", {}).get("mean", float("nan")),
        "BEST_ACCURACY": best_metrics.get("accuracy", {}).get("mean", float("nan")),
        "BEST_MCC": best_metrics.get("mcc", {}).get("mean", float("nan")),
        "BEST_FPR": best_metrics.get("fpr", {}).get("mean", float("nan")),
        "BEST_FNR": best_metrics.get("fnr", {}).get("mean", float("nan")),
        "BEST_LATENCY_MS": best_metrics.get("inference_time_sec", {}).get("mean", float("nan")),
        # Delayed-vs-install comparison
        "FULL_F1": full_t.get("f1", {}).get("mean", float("nan")),
        "INSTALL_ONLY_F1": install_t.get("f1", {}).get("mean", float("nan")),
        "POST_INSTALL_ONLY_F1": post_t.get("f1", {}).get("mean", float("nan")),
        "DELTA_FULL_VS_INSTALL_F1": (
            (full_t.get("f1", {}).get("mean", float("nan")) -
             install_t.get("f1", {}).get("mean", float("nan")))
        ),
        # Significance
        "SIG_FULL_VS_INSTALL_P": sig.get("full_vs_install_only_transformer", {}).get("t_test", {}).get("p", float("nan")),
        "SIG_FULL_VS_INSTALL_P_BONF": sig.get("full_vs_install_only_transformer", {}).get("t_test", {}).get("p_bonferroni", float("nan")),
        "SIG_FULL_VS_INSTALL_D": sig.get("full_vs_install_only_transformer", {}).get("effect_d", float("nan")),
        "SIG_TRANSFORMER_VS_MLP_P": sig.get("transformer_vs_mlp_full", {}).get("t_test", {}).get("p", float("nan")),
        "SIG_GAT_VS_MLP_P": sig.get("gat_vs_mlp_full", {}).get("t_test", {}).get("p", float("nan")),
        "SIG_SSL_VS_TRANSFORMER_P": sig.get("ssl_vs_transformer_full", {}).get("t_test", {}).get("p", float("nan")),
        # Aggregated tables (as JSON-ish text)
        "AGGREGATE_TABLE_JSON": {f"{k[0]}::{k[1]}": v for k, v in agg.items()},
        "SIGNIFICANCE_JSON": sig,
        # Config snapshot
        "SEEDS": cfg["seeds"],
        "N_EXPERIMENTS": len(rows),
    }
    fill_paper_md(Path(cfg["report"].get("paper_md_template", "paper.md")),
                  Path("paper.md"), ctx)
    print("[generate_report] paper.md written.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())