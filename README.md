# Temporal Behavioural Fingerprinting for Delayed-Activation Supply Chain Malware Detection in PyPI

A reproducible, defensive-only research framework for detecting **delayed-activation supply-chain malware** in PyPI packages using temporal behavioural fingerprints from runtime telemetry. Built end-to-end for **Apple Silicon (M1 Pro / MPS)** with overnight unattended execution in mind.

> **Defensive use only.** No exploit code, malware samples, or weaponised payloads. Adversarial transforms operate on observed telemetry only.

---

## Key Results

| Model | F1 | ROC-AUC | MCC | Throughput |
|---|---|---|---|---|
| **Random Forest** | **0.9822** | **0.9980** | **0.9646** | 26,838 samp/s |
| Logistic Regression | 0.8193 | 0.8684 | 0.6371 | 8.2M samp/s |
| MLP | 0.6799 | 0.5545 | 0.1218 | 4,091 samp/s |
| Transformer | 0.6660 | 0.5000 | 0.0000 | 2,033 samp/s |

**59 experiments** completed across 8 models, 3 temporal views, 6 feature ablations, adversarial robustness, and drift analysis — all on real **QUT-DV25** data (14,271 packages).

---

## One-Command Run

```bash
bash run_all.sh
```

Or double-click `run_all.command` in Finder. The launcher creates `.venv`, installs dependencies, verifies MPS, runs training with resume, and regenerates `paper.md`.

**Runtime:** ~2 hours on M1 Pro / 16 GB RAM (final run: 2026-05-16 16:17–18:24).

---

## Repository Structure

```
T1/
├── src/                     # Core library
├── configs/config.yaml      # All hyperparameters
├── datasets/qut-dv25/       # QUT-DV25 dataset (~9 GB)
├── checkpoints/             # 46 trained checkpoints (153 MB)
├── outputs/
│   ├── results/             # Metrics JSON, aggregates, experiment state
│   └── figures/             # 222 plots
├── evaluation/              # Evaluation artifact guide
├── inference/predict.py     # Inference entry point
├── scripts/run_all.sh       # Pipeline launcher
├── docs/                    # methodology.md, paper outline, prompts
├── paper.md                 # Full research paper
├── logs/                    # Run logs
├── requirements.txt
└── run_all.sh               # Root wrapper
```

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place QUT-DV25 under:

```
datasets/qut-dv25/QUT-DV25_Datasets/QUT-DV25_Processed_Datasets/
```

---

## Manual Commands

```bash
export PYTHONPATH=src

# Train (resume-safe)
python src/train_pipeline.py --config configs/config.yaml --resume

# Regenerate aggregates + paper.md
python src/generate_report.py --config configs/config.yaml

# Inference sanity check
python inference/predict.py --config configs/config.yaml
```

---

## Models

| # | Model | Type | Params (full view) |
|---|---|---|---|
| 1 | Logistic Regression | sklearn | — |
| 2 | Random Forest | sklearn | — |
| 3 | MLP | PyTorch | 11K–47K |
| 4 | GRU | PyTorch | 168K |
| 5 | Attention GRU | PyTorch | 432K |
| 6 | Transformer | PyTorch | ~240K |
| 7 | GAT | PyTorch | disabled |
| 8 | SSL Encoder | PyTorch | ~620K |

---

## Documentation

| File | Description |
|---|---|
| [paper.md](paper.md) | Full research paper (metrics from actual runs) |
| [docs/methodology.md](docs/methodology.md) | Threat model, RQs, experiment design |
| [DELETE_REPORT.md](DELETE_REPORT.md) | Cleanup audit trail |
| [evaluation/README.md](evaluation/README.md) | Results artifact index |
| [configs/config.yaml](configs/config.yaml) | Master configuration |

---

## Citation

```bibtex
@misc{tbf2026,
  title={Temporal Behavioral Fingerprinting for Delayed-Activation Supply Chain Malware Detection in PyPI},
  author={Bhargav Teja P.N.},
  year={2026}
}
```
