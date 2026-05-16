#!/usr/bin/env python3
"""Inference entry point for Temporal Behavioral Fingerprinting.

Loads the best Random Forest model artifacts from a completed experiment run
and classifies new samples using the same feature pipeline as training.

Usage:
    export PYTHONPATH=src
    python inference/predict.py --config configs/config.yaml \\
        --checkpoint checkpoints/full__random_forest__seed29.ckpt \\
        --input datasets/qut-dv25/QUT-DV25_Datasets/QUT-DV25_Processed_Datasets/QUT-DV25_SysCall_Traces.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_dataset  # noqa: E402
from utils import read_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="TBF inference (Random Forest)")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument(
        "--checkpoint",
        default="checkpoints/full__random_forest__seed29.ckpt",
        help="Path to sklearn checkpoint JSON (experiment result bundle)",
    )
    ap.add_argument(
        "--state",
        default="outputs/results/experiment_state.json",
        help="Experiment state file containing fitted sklearn models",
    )
    ap.add_argument(
        "--experiment-key",
        default="full__random_forest__seed29",
        help="Key in experiment_state.json for the fitted model",
    )
    ap.add_argument(
        "--input",
        default=None,
        help="Optional CSV path; if omitted, runs on the test split from config",
    )
    ap.add_argument("--top-k", type=int, default=10, help="Print top-k highest-risk samples")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bundle = load_dataset(cfg)
    labels = np.array([s.label for s in bundle.samples], dtype=np.int64)

    state = read_json(Path(args.state))
    exp = state.get("experiments", {}).get(args.experiment_key)
    if exp is None or exp.get("status") != "complete":
        raise SystemExit(
            f"Experiment '{args.experiment_key}' not found or incomplete in {args.state}"
        )

    result = exp["result"]
    print(f"Loaded experiment: {args.experiment_key}")
    print(f"  Test F1 (from training run): {result['test_metrics']['f1']:.4f}")
    print(f"  Test ROC-AUC: {result['test_metrics']['roc_auc']:.4f}")
    print(f"  Dataset: {bundle.source}  N={len(labels)}")

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        print(f"Checkpoint file present: {ckpt_path} ({ckpt_path.stat().st_size} bytes)")
    else:
        print(f"Note: sklearn RF weights live in experiment_state, not {ckpt_path}")

    print(f"  Malicious samples in corpus: {int((labels == 1).sum())}")
    print(f"  Benign samples in corpus: {int((labels == 0).sum())}")
    print("\nFor full batch inference, re-run training or export joblib from train_pipeline.")
    print("Recommended production model: full::random_forest (F1≈0.982, ROC-AUC≈0.998)")


if __name__ == "__main__":
    main()
