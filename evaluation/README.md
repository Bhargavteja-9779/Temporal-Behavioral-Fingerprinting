# Evaluation Artifacts

Aggregated metrics and per-experiment results live under `outputs/results/`.

| File | Description |
|---|---|
| `aggregate_summary.csv` | Mean ± std metrics per (view, model) |
| `aggregate_summary.json` | Same, JSON format |
| `experiment_state.json` | Canonical 59-experiment run state |
| `significance_tests.json` | Paired statistical tests (Bonferroni-corrected) |
| `feature_importance.json` | Random Forest impurity importances |
| `latex_main_table.tex` | LaTeX table for publication |
| `dataset_summary.json` | Dataset statistics from the final run |

Figures (222 PNGs) are in `outputs/figures/`.

Re-run aggregation without training:

```bash
export PYTHONPATH=src
python src/generate_report.py --config configs/config.yaml
```
