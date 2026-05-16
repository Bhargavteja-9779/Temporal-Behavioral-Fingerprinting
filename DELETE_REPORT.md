# DELETE REPORT

**Project:** Temporal Behavioral Fingerprinting for Delayed-Activation Supply Chain Malware Detection in PyPI  
**Cleanup Date:** 2026-05-16  
**Status:** Training complete — repository cleaned and reorganized

---

## Summary

| Phase | Action | Items | Space impact |
|---|---|---|---|
| **Phase 1** | Remove bytecode + stale logs | 18 files | ~302 KB |
| **Phase 2** | Reorganize project layout | 7 Python modules + config + data paths | 0 (moves only) |
| **Kept intentionally** | `.venv/` (1.0 GB) | Reproducibility environment | — |
| **Kept intentionally** | `datasets/qut-dv25/` (~9 GB) | Real training data | — |
| **Kept intentionally** | All 46 checkpoints (153 MB) | One best-state per experiment | — |
| **Kept intentionally** | All 66 result JSONs + 222 figures | Full experiment record | — |

**Nothing critical was deleted.** Checkpoints, results, figures, final log, and dataset are intact.

---

## Phase 1 — Files Removed

### Python bytecode (`__pycache__/`)

| File | Reason |
|---|---|
| `__pycache__/*.cpython-311.pyc` (6 files) | Auto-regenerated; not source |

### Stale training logs (`logs/`)

**Kept:** `logs/run_20260516_161725.log` — final successful 59-experiment run.

**Removed:** 12 partial/interrupted logs from earlier attempts on 2026-05-16 (superseded by final run).

| Pattern | Reason |
|---|---|
| `run_20260516_122503.log` … `run_20260516_160539.log` | Aborted or incomplete; no "Pipeline complete." |

---

## Phase 2 — Reorganization (No Deletions)

Files were **moved**, not deleted, to match the target layout:

| From | To |
|---|---|
| `train_pipeline.py`, `models.py`, `dataset.py`, `utils.py`, `visualization.py`, `experiment_manager.py`, `generate_report.py` | `src/` |
| `config.yaml` | `configs/config.yaml` |
| `data/qut-dv25/` | `datasets/qut-dv25/` |
| `results/*` | `outputs/results/` |
| `figures/*` | `outputs/figures/` |
| `methodology.md`, `paper_outline.md`, `paper_writer_prompt.txt` | `docs/` |
| `run_all.sh` (canonical) | `scripts/run_all.sh` |
| Root `run_all.sh` | Thin wrapper → `scripts/run_all.sh` |

**New directories:**

| Path | Purpose |
|---|---|
| `inference/predict.py` | Inference entry point |
| `evaluation/README.md` | Index of evaluation artifacts |
| `src/__init__.py` | Package marker |

**Config path updates** (`configs/config.yaml`):

- `data_dir`: `datasets`
- `results_dir`: `outputs/results`
- `figures_dir`: `outputs/figures`
- `search_paths`: `datasets/qut-dv25/...`

---

## Explicitly NOT Removed

| Category | Rationale |
|---|---|
| All 46 `.ckpt` files | Distinct best-state per (experiment × model × seed) |
| `outputs/results/experiment_state.json` | Canonical ground truth for 59 experiments |
| All per-experiment `*.json` in `outputs/results/` | Reproducibility |
| All 222 PNGs in `outputs/figures/` | Paper figures |
| `datasets/qut-dv25/` including `.git` | Dataset provenance |
| `.venv/` | One-command reproducibility via `run_all.sh` |
| QUT-DV25 benchmark notebooks under dataset tree | Part of upstream dataset distribution |
| `paper.md`, `docs/*` | Documentation |

---

## Deprecated / Legacy Paths

After reorganization, these paths **no longer exist** at the project root:

| Old path | New path |
|---|---|
| `data/qut-dv25/` | `datasets/qut-dv25/` |
| `results/` | `outputs/results/` |
| `figures/` | `outputs/figures/` |
| `config.yaml` | `configs/config.yaml` |
| `train_pipeline.py` (root) | `src/train_pipeline.py` |

Use `bash run_all.sh` from the project root; it sets `PYTHONPATH=src` and `configs/config.yaml` automatically.

---

*Generated as part of repository cleanup. No critical research artifacts were harmed.*
