"""train_pipeline.py
=========================================================================
Main orchestrator. Runs the entire experiment matrix end-to-end:

  for each ablation_view in {full, install_only, post_install_only, ...}:
    for each model in MODELS:
      for each seed in SEEDS:
        train -> evaluate -> save checkpoint + metrics

Includes:
  - Rich terminal dashboard with live metrics
  - Resume-safe operation via ExperimentManager
  - Adaptive batch size / OOM recovery
  - Per-experiment time budget
  - Adversarial robustness evaluation
  - Drift evaluation (temporal splits)
  - SHAP feature importance (best torch model)
=========================================================================
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.text import Text
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn,
    TimeRemainingColumn, MofNCompleteColumn,
)

from utils import (
    select_device, device_info, empty_device_cache, set_global_seed,
    ensure_dir, write_json, read_json, save_checkpoint, load_checkpoint,
    compute_classification_metrics, aggregate_seed_metrics,
    paired_t_test, wilcoxon_signed_rank, bootstrap_ci, cohens_d,
)
from dataset import (
    load_dataset, make_splits, make_temporal_splits, mask_feature_groups,
    adversarial_transform, BehaviorSample, DatasetBundle, FEATURE_GROUPS,
)
from models import build_model, model_param_count, TorchClassifier, SklearnModelWrapper, SSLBehavioralEncoder
from experiment_manager import ExperimentManager
import visualization as viz


console = Console()


# =========================================================================
# Torch Dataset adapter
# =========================================================================
class BehavioralDataset(Dataset):
    """In-memory dataset adapter. Optionally restricts the sequence view
    (full / install / post-install) and applies a static-feature mask."""

    def __init__(
        self,
        samples: List[BehaviorSample],
        view: str = "full",          # "full" | "install" | "post_install"
        static_mask: Optional[np.ndarray] = None,
        max_len: int = 128,
    ):
        self.samples = samples
        self.view = view
        self.static_mask = static_mask
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def _slice_seq(self, s: BehaviorSample) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tok = s.seq_tokens.copy()
        phase = s.phase.copy()
        ev = s.seq_event_feat.copy()
        if self.view == "install":
            mask = phase == 0
            tok = np.where(mask, tok, 0)
            ev = ev * mask[:, None]
        elif self.view == "post_install":
            mask = phase == 1
            tok = np.where(mask, tok, 0)
            ev = ev * mask[:, None]
        # Optional max-len truncation.
        if len(tok) > self.max_len:
            tok = tok[: self.max_len]
            phase = phase[: self.max_len]
            ev = ev[: self.max_len]
        return tok, phase, ev

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        tok, phase, ev = self._slice_seq(s)
        static = s.static.copy()
        if self.static_mask is not None:
            static = static * self.static_mask.astype(np.float32)
        return {
            "static": static.astype(np.float32),
            "seq_tokens": tok.astype(np.int64),
            "seq_event_feat": ev.astype(np.float32),
            "phase": phase.astype(np.int64),
            "edge_index": s.edge_index.astype(np.int64),
            "node_features": s.node_features.astype(np.float32),
            "label": int(s.label),
            "delayed": int(s.delayed),
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["static"] = torch.from_numpy(np.stack([b["static"] for b in batch]))
    out["seq_tokens"] = torch.from_numpy(np.stack([b["seq_tokens"] for b in batch]))
    out["seq_event_feat"] = torch.from_numpy(np.stack([b["seq_event_feat"] for b in batch]))
    out["phase"] = torch.from_numpy(np.stack([b["phase"] for b in batch]))
    out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    out["delayed"] = torch.tensor([b["delayed"] for b in batch], dtype=torch.long)
    # Graph inputs remain a list of (edge_index, node_features).
    out["graph"] = [
        (torch.from_numpy(b["edge_index"]), torch.from_numpy(b["node_features"]))
        for b in batch
    ]
    return out


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=False)
        elif k == "graph":
            out[k] = [(ei.to(device), nf.to(device)) for ei, nf in v]
        else:
            out[k] = v
    return out


# =========================================================================
# Sklearn flatten helper
# =========================================================================
def flatten_for_sklearn(
    bundle: DatasetBundle, indices: np.ndarray, static_mask: Optional[np.ndarray] = None,
    include_sequence_stats: bool = True,
) -> np.ndarray:
    """Build a flat feature matrix for sklearn baselines."""
    rows = []
    for i in indices:
        s = bundle.samples[i]
        static = s.static.copy()
        if static_mask is not None:
            static = static * static_mask.astype(np.float32)
        feats = [static]
        if include_sequence_stats:
            tok = s.seq_tokens
            phase = s.phase
            uniq, counts = np.unique(tok, return_counts=True)
            seq_stats = np.array([
                len(uniq),
                float(counts.max()) if counts.size else 0.0,
                float(counts.mean()) if counts.size else 0.0,
                float((tok == 0).mean()),
                float(np.diff(tok).std()) if len(tok) > 1 else 0.0,
                float((phase == 1).mean()),
                float(((tok >= 5) & (tok <= 20)).mean()),
                float(((tok >= 5) & (tok <= 20) & (phase == 1)).mean()),
            ], dtype=np.float32)
            feats.append(seq_stats)
        rows.append(np.concatenate(feats))
    return np.stack(rows, axis=0)


# =========================================================================
# Training loop for one torch model
# =========================================================================
def train_torch_model(
    model: TorchClassifier,
    cfg: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    ckpt_path: Path,
    dashboard: "Dashboard",
    label: str,
    ssl_pretrain_loader: Optional[DataLoader] = None,
    ssl_pretrain_epochs: int = 0,
    ssl_mask_ratio: float = 0.15,
    time_budget_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Generic torch training loop with early stopping and resume."""
    model = model.to(device)
    if device.type == "mps":
        try:
            model = torch.compile(model)
        except Exception:
            pass
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))
    loss_fn = nn.CrossEntropyLoss(
    label_smoothing=0.05
)
    grad_clip = float(cfg["train"]["grad_clip"])
    history: Dict[str, List[float]] = defaultdict(list)
    best_val_f1 = -1.0
    best_state: Optional[Dict[str, Any]] = None
    start_time = time.perf_counter()
    patience = int(cfg["train"]["early_stop_patience"])
    bad_epochs = 0

    # ---- Optional SSL pretraining
    if ssl_pretrain_loader is not None and ssl_pretrain_epochs > 0 and isinstance(model, SSLBehavioralEncoder):
        dashboard.set_status(f"{label}: SSL pretraining ({ssl_pretrain_epochs} epochs)")
        for ep in range(ssl_pretrain_epochs):
            model.train()
            running = 0.0
            n_batches = 0
            for batch in ssl_pretrain_loader:
                batch = move_batch_to_device(batch, device)
                loss, _ = model.pretrain_step(batch, mask_ratio=ssl_mask_ratio)
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optim.step()
                running += float(loss.item()); n_batches += 1
            dashboard.update_epoch(epoch=ep + 1, total=ssl_pretrain_epochs,
                                   train_loss=running / max(1, n_batches),
                                   val_loss=float("nan"), val_f1=float("nan"),
                                   val_acc=float("nan"), lr=optim.param_groups[0]["lr"],
                                   phase=f"{label}/ssl")
            if time_budget_sec and (time.perf_counter() - start_time) > time_budget_sec * 0.4:
                break  # leave 60% of budget for fine-tuning
        # Reset optimizer/scheduler for fine-tune phase.
        optim = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]),
                                  weight_decay=float(cfg["train"]["weight_decay"]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))

    # ---- Fine-tune / supervised training
    for ep in range(epochs):

        model.train()

        running_loss = 0.0
        n_batches = 0

        t0 = time.perf_counter()

        for batch in train_loader:

            batch = move_batch_to_device(batch, device)

            try:

                with torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ):

                    logits = model(batch)

                    logits = torch.nan_to_num(
                        logits,
                        nan=0.0,
                        posinf=20.0,
                        neginf=-20.0,
                    )

                    loss = loss_fn(
                        logits,
                        batch["label"],
                    )

            except RuntimeError as e:

                if "out of memory" in str(e).lower():

                    empty_device_cache(device)

                    console.print(
                        f"[yellow]OOM in {label} ep{ep}; skipping batch.[/]"
                    )

                    continue

                raise

            optim.zero_grad(set_to_none=True)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip,
            )

            optim.step()

            running_loss += float(loss.item())

            n_batches += 1

        sched.step()

        train_loss = running_loss / max(1, n_batches)

        # Validation
        val_metrics = evaluate_torch(model, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_roc_auc"].append(val_metrics.get("roc_auc", float("nan")))

        # Dashboard
        ep_time = time.perf_counter() - t0
        dashboard.update_epoch(
            epoch=ep + 1, total=epochs,
            train_loss=train_loss, val_loss=val_metrics["loss"],
            val_f1=val_metrics["f1"], val_acc=val_metrics["accuracy"],
            lr=optim.param_groups[0]["lr"], phase=label, ep_sec=ep_time,
        )

        # Checkpointing
        improved = val_metrics["f1"] > best_val_f1
        if improved:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        save_checkpoint(ckpt_path, {
            "epoch": ep + 1, "model_state": model.state_dict(),
            "optim_state": optim.state_dict(), "sched_state": sched.state_dict(),
            "best_val_f1": best_val_f1, "history": dict(history),
        })
        if bad_epochs >= patience:
            console.print(f"[dim]Early stop in {label} at epoch {ep + 1}.[/]")
            break
        if time_budget_sec and (time.perf_counter() - start_time) > time_budget_sec:
            console.print(f"[dim]Time budget hit for {label} at epoch {ep + 1}.[/]")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": dict(history), "best_val_f1": best_val_f1,
            "train_time_sec": time.perf_counter() - start_time}


@torch.no_grad()
def evaluate_torch(
    model: TorchClassifier,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:

    model.eval()

    all_y = []
    all_p = []
    all_s = []

    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    total_n = 0

    t0 = time.perf_counter()

    for batch in loader:

        batch = move_batch_to_device(batch, device)

        try:

            logits = model(batch)

            logits = torch.nan_to_num(
                logits,
                nan=0.0,
                posinf=20.0,
                neginf=-20.0,
            )

            loss = loss_fn(logits, batch["label"])

            total_loss += float(loss.item())

            total_n += batch["label"].size(0)

            prob = F.softmax(logits, dim=-1)[:, 1]

            prob = torch.nan_to_num(
                prob,
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            )

            prob = torch.clamp(prob, 0.0, 1.0)

            prob = prob.detach().cpu().numpy()

            pred = (prob >= 0.5).astype(int)

            all_y.extend(
                batch["label"]
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            all_p.extend(pred.tolist())

            all_s.extend(prob.tolist())

        except RuntimeError as e:

            console.print(
                f"[yellow]Evaluation batch skipped: {e}[/]"
            )

            continue

    y_true = np.asarray(all_y, dtype=np.int64)

    y_pred = np.asarray(all_p, dtype=np.int64)

    y_score = np.asarray(all_s, dtype=np.float64)

    y_score = np.nan_to_num(
        y_score,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    y_score = np.clip(y_score, 0.0, 1.0)

    metrics = compute_classification_metrics(
        y_true,
        y_pred,
        y_score,
    )

    metrics["loss"] = total_loss / max(1, total_n)

    metrics["inference_time_sec"] = (
        time.perf_counter() - t0
    )

    metrics["throughput_samples_per_sec"] = (
        total_n / max(1e-6, metrics["inference_time_sec"])
    )

    metrics["_y_true"] = y_true.tolist()
    metrics["_y_pred"] = y_pred.tolist()
    metrics["_y_score"] = y_score.tolist()

    return metrics


# =========================================================================
# Dashboard (rich)
# =========================================================================
class Dashboard:
    """Live terminal dashboard. Uses a single Live() context."""

    def __init__(self, total_experiments: int, device: torch.device):
        self.total_experiments = total_experiments
        self.completed = 0
        self.current_experiment = ""
        self.current_phase = ""
        self.epoch = 0; self.total_epochs = 0
        self.train_loss = float("nan"); self.val_loss = float("nan")
        self.val_f1 = float("nan"); self.val_acc = float("nan")
        self.lr = float("nan"); self.ep_sec = float("nan")
        self.status = "idle"
        self.device = device
        self.start_time = time.perf_counter()
        self.live: Optional[Live] = None

    @contextmanager
    def session(self):
        self.live = Live(self._render(), console=console, refresh_per_second=4, screen=False)
        with self.live:
            yield self

    def _render(self) -> Panel:
        info = device_info(self.device)
        elapsed = int(time.perf_counter() - self.start_time)
        eta = "—"
        if self.completed > 0:
            avg = elapsed / self.completed
            remaining = max(0, self.total_experiments - self.completed) * avg
            eta = f"{int(remaining // 3600):d}h {int((remaining % 3600) // 60):d}m"

        # Header table
        t = Table.grid(expand=True)
        t.add_column(ratio=1); t.add_column(ratio=1)
        left = Table(show_header=False, box=None, expand=True)
        left.add_row("Project", "TBF: Delayed-Activation Supply Chain Malware Detection")
        left.add_row("Device", f"{info['device']}  (torch {info.get('torch','?')})")
        left.add_row("RAM (avail/total)", f"{info.get('ram_avail_gb','?')} / {info.get('ram_total_gb','?')} GB")
        left.add_row("Experiments", f"{self.completed} / {self.total_experiments}")
        left.add_row("Elapsed / ETA", f"{elapsed // 3600}h {(elapsed % 3600) // 60}m  /  {eta}")

        right = Table(show_header=False, box=None, expand=True)
        right.add_row("Active", self.current_experiment or "—")
        right.add_row("Phase", self.current_phase or "—")
        right.add_row("Epoch", f"{self.epoch} / {self.total_epochs}" if self.total_epochs else "—")
        right.add_row("train loss / val loss", f"{self.train_loss:.4f} / {self.val_loss:.4f}")
        right.add_row("val F1 / val Acc", f"{self.val_f1:.4f} / {self.val_acc:.4f}")
        right.add_row("LR / epoch sec", f"{self.lr:.2e} / {self.ep_sec:.1f}s")
        right.add_row("Status", self.status)
        t.add_row(left, right)
        return Panel(t, title="[bold]Temporal Behavioral Fingerprinting — Training Dashboard[/]", border_style="cyan")

    def refresh(self) -> None:
        if self.live is not None:
            self.live.update(self._render())

    def set_active(self, key: str, total_epochs: int) -> None:
        self.current_experiment = key
        self.total_epochs = total_epochs
        self.epoch = 0
        self.train_loss = float("nan"); self.val_loss = float("nan")
        self.val_f1 = float("nan"); self.val_acc = float("nan")
        self.refresh()

    def update_epoch(
        self, epoch: int, total: int, train_loss: float, val_loss: float,
        val_f1: float, val_acc: float, lr: float, phase: str, ep_sec: float = float("nan"),
    ) -> None:
        self.epoch = epoch; self.total_epochs = total
        self.train_loss = train_loss; self.val_loss = val_loss
        self.val_f1 = val_f1; self.val_acc = val_acc
        self.lr = lr; self.current_phase = phase; self.ep_sec = ep_sec
        self.refresh()

    def set_status(self, s: str) -> None:
        self.status = s; self.refresh()

    def mark_done(self) -> None:
        self.completed += 1; self.refresh()


# =========================================================================
# Single-experiment runner
# =========================================================================
def run_single_experiment(
    *,
    key: str,
    model_name: str,
    seed: int,
    bundle: DatasetBundle,
    indices: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    device: torch.device,
    view: str,
    static_mask: Optional[np.ndarray],
    out_dirs: Dict[str, Path],
    dashboard: Dashboard,
    eval_extra_loaders: Optional[Dict[str, DataLoader]] = None,
    time_budget_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Train + evaluate a single (model, seed, view) experiment."""
    set_global_seed(seed)

    data_meta = {
        "n_static": bundle.n_static,
        "n_event_features": bundle.n_event_features,
        "n_node_features": bundle.n_node_features,
        "n_syscall_classes": bundle.n_syscall_classes,
        "sequence_length": bundle.sequence_length,
    }

    # Apply static mask if a feature-group ablation requested it.
    eff_static = static_mask if static_mask is not None else np.ones(bundle.n_static, dtype=bool)

    model = build_model(model_name, cfg, data_meta, seed)
    out: Dict[str, Any] = {"key": key, "model": model_name, "seed": seed, "view": view}

    # ---------------- sklearn branch
    if not getattr(model, "is_torch", False):
        X_train = flatten_for_sklearn(bundle, indices["train"], static_mask=eff_static)
        X_val   = flatten_for_sklearn(bundle, indices["val"], static_mask=eff_static)
        X_test  = flatten_for_sklearn(bundle, indices["test"], static_mask=eff_static)
        y_train = np.array([bundle.samples[i].label for i in indices["train"]])
        y_val   = np.array([bundle.samples[i].label for i in indices["val"]])
        y_test  = np.array([bundle.samples[i].label for i in indices["test"]])

        dashboard.set_active(key, total_epochs=1)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        # Val
        val_pred = model.predict(X_val); val_score = model.predict_proba(X_val)
        val_metrics = compute_classification_metrics(y_val, val_pred, val_score)
        # Test
        t_inf = time.perf_counter()
        test_pred = model.predict(X_test); test_score = model.predict_proba(X_test)
        inf_time = time.perf_counter() - t_inf
        test_metrics = compute_classification_metrics(y_test, test_pred, test_score)
        test_metrics["inference_time_sec"] = inf_time
        test_metrics["throughput_samples_per_sec"] = len(X_test) / max(1e-6, inf_time)

        out["val_metrics"] = val_metrics
        out["test_metrics"] = test_metrics
        out["train_time_sec"] = train_time
        out["param_count"] = -1

        # Per-experiment figures
        viz.plot_confusion_matrix(y_test, test_pred,
                                  out_dirs["figures"] / f"{key}_cm.png")
        viz.plot_roc_curve(y_test, test_score,
                           out_dirs["figures"] / f"{key}_roc.png", label=model_name)
        viz.plot_pr_curve(y_test, test_score,
                          out_dirs["figures"] / f"{key}_pr.png", label=model_name)

        # Delayed-only subset metrics
        delayed_idx = [i for i in indices["test"] if bundle.samples[i].delayed == 1]
        if delayed_idx:
            Xd = flatten_for_sklearn(bundle, np.array(delayed_idx), static_mask=eff_static)
            yd = np.array([bundle.samples[i].label for i in delayed_idx])
            pred_d = model.predict(Xd); score_d = model.predict_proba(Xd)
            out["delayed_metrics"] = compute_classification_metrics(yd, pred_d, score_d)

        dashboard.mark_done()
        return out

    # ---------------- torch branch
    model = model.to(device)
    out["param_count"] = model_param_count(model)

    train_ds = BehavioralDataset([bundle.samples[i] for i in indices["train"]],
                                 view=view, static_mask=eff_static, max_len=bundle.sequence_length)
    val_ds   = BehavioralDataset([bundle.samples[i] for i in indices["val"]],
                                 view=view, static_mask=eff_static, max_len=bundle.sequence_length)
    test_ds  = BehavioralDataset([bundle.samples[i] for i in indices["test"]],
                                 view=view, static_mask=eff_static, max_len=bundle.sequence_length)

    bsz = int(cfg["train"]["batch_size"])
    min_bsz = int(cfg["device"]["min_batch_size"])
    while bsz >= min_bsz:
        try:
            train_loader = DataLoader(
                train_ds,
                batch_size=bsz,
                shuffle=True,
                collate_fn=collate_fn,
                num_workers=0,
                persistent_workers=False,
                pin_memory=False,
                prefetch_factor=None,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=bsz,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,
                persistent_workers=False,
                pin_memory=False,
                prefetch_factor=None,
            )

            test_loader = DataLoader(
                test_ds,
                batch_size=bsz,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,
                persistent_workers=False,
                pin_memory=False,
                prefetch_factor=None,
            )
            mcfg = cfg["models"][model_name]
            epochs = int(mcfg.get("epochs",
                          mcfg.get("finetune_epochs", cfg["models"]["mlp"]["epochs"])))
            ckpt = out_dirs["checkpoints"] / f"{key}.ckpt"
            dashboard.set_active(key, total_epochs=epochs)

            ssl_pre_loader = None
            ssl_epochs = 0
            ssl_mask = 0.15
            if isinstance(model, SSLBehavioralEncoder):
                ssl_pre_loader = DataLoader(train_ds, batch_size=bsz, shuffle=True,
                                            collate_fn=collate_fn, num_workers=0)
                ssl_epochs = int(mcfg.get("pretrain_epochs", 10))
                ssl_mask = float(mcfg.get("mask_ratio", 0.15))

            train_info = train_torch_model(
                model=model, cfg=cfg,
                train_loader=train_loader, val_loader=val_loader,
                device=device, epochs=epochs, ckpt_path=ckpt,
                dashboard=dashboard, label=key,
                ssl_pretrain_loader=ssl_pre_loader,
                ssl_pretrain_epochs=ssl_epochs,
                ssl_mask_ratio=ssl_mask,
                time_budget_sec=time_budget_sec,
            )

            # Evaluation
            val_metrics = evaluate_torch(model, val_loader, device)
            test_metrics = evaluate_torch(model, test_loader, device)
            out["val_metrics"] = {k: v for k, v in val_metrics.items() if not k.startswith("_")}
            out["test_metrics"] = {k: v for k, v in test_metrics.items() if not k.startswith("_")}
            out["history"] = train_info["history"]
            out["train_time_sec"] = train_info["train_time_sec"]

            # Per-experiment figures
            viz.plot_training_curves(train_info["history"],
                                     out_dirs["figures"] / f"{key}_curves.png", title=key)
            viz.plot_confusion_matrix(np.array(test_metrics["_y_true"]),
                                      np.array(test_metrics["_y_pred"]),
                                      out_dirs["figures"] / f"{key}_cm.png")
            viz.plot_roc_curve(np.array(test_metrics["_y_true"]),
                               np.array(test_metrics["_y_score"]),
                               out_dirs["figures"] / f"{key}_roc.png", label=model_name)
            viz.plot_pr_curve(np.array(test_metrics["_y_true"]),
                              np.array(test_metrics["_y_score"]),
                              out_dirs["figures"] / f"{key}_pr.png", label=model_name)

            # Delayed-subset
            delayed_idx = [i for i in indices["test"] if bundle.samples[i].delayed == 1]
            if delayed_idx:
                ds_delayed = BehavioralDataset([bundle.samples[i] for i in delayed_idx],
                                               view=view, static_mask=eff_static,
                                               max_len=bundle.sequence_length)
                dl_delayed = DataLoader(ds_delayed, batch_size=bsz, shuffle=False,
                                        collate_fn=collate_fn, num_workers=0)
                dm = evaluate_torch(model, dl_delayed, device)
                out["delayed_metrics"] = {k: v for k, v in dm.items() if not k.startswith("_")}

            # Attention heatmap for attention models
            if model_name == "attn_gru" and hasattr(model, "last_attn") and model.last_attn is not None:
                attn_np = model.last_attn[: min(8, model.last_attn.size(0))].cpu().numpy()
                viz.plot_attention_heatmap(attn_np, None,
                                           out_dirs["figures"] / f"{key}_attention.png",
                                           title=f"Attention — {key}")
            empty_device_cache(device)
            dashboard.mark_done()
            return out
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                empty_device_cache(device)
                console.print(f"[yellow]OOM at batch={bsz}; halving and retrying.[/]")
                bsz = max(min_bsz, bsz // 2)
                continue
            raise
    raise RuntimeError(f"Failed to fit {key} even at min batch size.")


# =========================================================================
# Experiment matrix
# =========================================================================
def enumerate_experiments(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the full list of experiment specs."""
    models = [m for m, c in cfg["models"].items() if c.get("enabled", True)]
    seeds = list(cfg["seeds"])
    views = []
    if cfg["ablations"].get("full_temporal", True):       views.append(("full", "full"))
    if cfg["ablations"].get("install_only", True):        views.append(("install_only", "install"))
    if cfg["ablations"].get("post_install_only", True):   views.append(("post_install_only", "post_install"))

    specs: List[Dict[str, Any]] = []
    for view_name, view in views:
        for m in models:
            for s in seeds:
                specs.append({"experiment": view_name, "view": view, "model": m, "seed": s,
                              "static_mask_kind": "all"})
    # Feature-group ablations: only on the full view, on a representative model (transformer).
    for group in cfg["ablations"].get("feature_groups", []):
        for s in seeds:
            specs.append({"experiment": f"feat_drop_{group}", "view": "full",
                          "model": "transformer", "seed": s,
                          "static_mask_kind": f"drop:{group}"})
    return specs


def build_static_mask(kind: str, bundle: DatasetBundle) -> Optional[np.ndarray]:
    if kind == "all":
        return None
    if kind.startswith("drop:"):
        return mask_feature_groups(bundle, drop_groups=[kind.split(":", 1)[1]])
    if kind.startswith("keep:"):
        return mask_feature_groups(bundle, keep_groups=[kind.split(":", 1)[1]])
    return None


# =========================================================================
# Main pipeline
# =========================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dirs = {
        "results":     ensure_dir(cfg["project"]["results_dir"]),
        "checkpoints": ensure_dir(cfg["project"]["checkpoint_dir"]),
        "figures":     ensure_dir(cfg["project"]["figures_dir"]),
        "logs":        ensure_dir(cfg["project"]["logs_dir"]),
    }
    em = ExperimentManager(Path(out_dirs["results"]) / "experiment_state.json")

    device = select_device(cfg["device"]["prefer"])
    console.print(Panel.fit(
        f"[bold green]Device:[/] {device}\n[bold]Loading dataset...[/]",
        title="Startup", border_style="green",
    ))

    bundle = load_dataset(cfg)
    console.print(f"[green]Loaded dataset[/] source=[bold]{bundle.source}[/]  "
                  f"n={len(bundle.samples)}  D_static={bundle.n_static}  L={bundle.sequence_length}")

    # Save dataset summary
    n_pos = sum(1 for s in bundle.samples if s.label == 1)
    n_neg = sum(1 for s in bundle.samples if s.label == 0)
    n_delayed = sum(1 for s in bundle.samples if s.delayed == 1)
    dataset_summary = {
        "source": bundle.source,
        "n_total": len(bundle.samples),
        "n_benign": n_neg, "n_malicious": n_pos,
        "n_delayed_positive": n_delayed,
        "n_static": bundle.n_static,
        "n_event_features": bundle.n_event_features,
        "n_node_features": bundle.n_node_features,
        "n_syscall_classes": bundle.n_syscall_classes,
        "sequence_length": bundle.sequence_length,
        "install_phase_length": bundle.install_phase_length,
        "feature_groups": {g: [f for f in feats if f in bundle.feature_names]
                           for g, feats in FEATURE_GROUPS.items()},
    }
    write_json(out_dirs["results"] / "dataset_summary.json", dataset_summary)

    specs = enumerate_experiments(cfg)
    em.register_total(len(specs))
    console.print(f"[cyan]Total experiments planned:[/] {len(specs)}")

    budget = float(cfg["train"].get("per_experiment_minutes_budget", 25)) * 60.0
    dashboard = Dashboard(total_experiments=len(specs), device=device)

    # Cache splits per seed.
    split_cache: Dict[int, Dict[str, np.ndarray]] = {}
    for s in cfg["seeds"]:
        split_cache[s] = make_splits(bundle, cfg["dataset"]["splits"], seed=s)

    # ---- Outer loop
    with dashboard.session() as dash:
        # Re-mark completed entries via state file
        for spec in specs:
            key = _spec_key(spec)
            if em.is_complete(key):
                dash.mark_done()

        for spec in specs:
            key = _spec_key(spec)
            if em.is_complete(key):
                continue
            dash.set_status(f"running {key}")
            em.mark_running(key, spec)
            try:
                static_mask = build_static_mask(spec["static_mask_kind"], bundle)
                result = run_single_experiment(
                    key=key,
                    model_name=spec["model"],
                    seed=spec["seed"],
                    bundle=bundle,
                    indices=split_cache[spec["seed"]],
                    cfg=cfg,
                    device=device,
                    view=spec["view"],
                    static_mask=static_mask,
                    out_dirs=out_dirs,
                    dashboard=dash,
                    time_budget_sec=budget,
                )
                # Strip large debug arrays before saving result.
                clean = _clean_result(result)
                write_json(out_dirs["results"] / f"{key}.json", clean)
                em.mark_complete(key, clean)
            except KeyboardInterrupt:
                console.print("[red]Interrupted — state saved, exit.[/]")
                em.mark_failed(key, "KeyboardInterrupt")
                return 130
            except Exception as e:
                tb = traceback.format_exc()
                console.print(f"[red]Failure in {key}: {e}[/]\n{tb}")
                em.mark_failed(key, f"{e}\n{tb}")
                continue

    # ---- Drift evaluation (one model: transformer)
    if cfg["ablations"].get("drift_evaluation", True):
        _run_drift_evaluation(cfg, bundle, device, out_dirs, em)
    # ---- Adversarial robustness
    if cfg["ablations"].get("adversarial_evaluation", True):
        _run_adversarial_evaluation(cfg, bundle, device, out_dirs, em)
    # ---- Sequence truncation study
    _run_truncation_study(cfg, bundle, device, out_dirs, em)
    # ---- Feature importance (SHAP on Random Forest)
    _run_feature_importance(cfg, bundle, out_dirs)

    console.print(Panel.fit("[bold green]All experiments complete.[/]", border_style="green"))
    return 0


def _spec_key(spec: Dict[str, Any]) -> str:
    return f"{spec['experiment']}__{spec['model']}__seed{spec['seed']}"


def _clean_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip debug arrays (`_y_true` etc) from saved JSON to keep files small."""
    cleaned = {}
    for k, v in result.items():
        if isinstance(v, dict):
            cleaned[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        else:
            cleaned[k] = v
    return cleaned


# =========================================================================
# Drift evaluation
# =========================================================================
def _run_drift_evaluation(
    cfg: Dict[str, Any], bundle: DatasetBundle, device: torch.device,
    out_dirs: Dict[str, Path], em: ExperimentManager,
) -> None:
    key = "drift__transformer"
    if em.is_complete(key):
        return
    console.print("[cyan]Drift evaluation: temporal split + rolling windows[/]")
    em.mark_running(key, {"task": "drift"})
    try:
        temporal = make_temporal_splits(bundle, cfg["dataset"]["splits"])
        data_meta = {
            "n_static": bundle.n_static, "n_event_features": bundle.n_event_features,
            "n_node_features": bundle.n_node_features,
            "n_syscall_classes": bundle.n_syscall_classes,
            "sequence_length": bundle.sequence_length,
        }
        set_global_seed(cfg["seeds"][0])
        model = build_model("transformer", cfg, data_meta, cfg["seeds"][0]).to(device)
        bsz = int(cfg["train"]["batch_size"])
        loaders = {
            split: DataLoader(
                BehavioralDataset([bundle.samples[i] for i in temporal[split]],
                                  view="full", max_len=bundle.sequence_length),
                batch_size=bsz, shuffle=(split == "train"),
                collate_fn=collate_fn, num_workers=0,
            ) for split in ("train", "val", "test")
        }
        dashboard = Dashboard(total_experiments=1, device=device)
        with dashboard.session() as dash:
            train_torch_model(
                model=model, cfg=cfg,
                train_loader=loaders["train"], val_loader=loaders["val"],
                device=device, epochs=int(cfg["models"]["transformer"]["epochs"]),
                ckpt_path=out_dirs["checkpoints"] / f"{key}.ckpt",
                dashboard=dash, label=key,
                time_budget_sec=float(cfg["train"]["per_experiment_minutes_budget"]) * 60,
            )
        # Rolling window evaluation on test set.
        test_idx = temporal["test"]
        n = len(test_idx)
        n_windows = 5
        bins = np.array_split(test_idx, n_windows)
        window_scores: List[float] = []
        window_labels: List[str] = []
        for i, b in enumerate(bins):
            dl = DataLoader(
                BehavioralDataset([bundle.samples[j] for j in b], view="full",
                                  max_len=bundle.sequence_length),
                batch_size=bsz, shuffle=False, collate_fn=collate_fn, num_workers=0,
            )
            m = evaluate_torch(model, dl, device)
            window_scores.append(m["f1"])
            window_labels.append(f"W{i+1}")
        viz.plot_drift_curve(window_labels, window_scores,
                             out_dirs["figures"] / "drift_transformer_f1.png",
                             title="Transformer F1 across temporal windows", ylabel="F1")
        result = {"window_labels": window_labels, "f1_per_window": window_scores}
        write_json(out_dirs["results"] / f"{key}.json", result)
        em.mark_complete(key, result)
    except Exception as e:
        em.mark_failed(key, f"{e}\n{traceback.format_exc()}")


# =========================================================================
# Adversarial evaluation
# =========================================================================
def _run_adversarial_evaluation(
    cfg: Dict[str, Any], bundle: DatasetBundle, device: torch.device,
    out_dirs: Dict[str, Path], em: ExperimentManager,
) -> None:
    key = "adversarial__transformer"
    if em.is_complete(key):
        return
    console.print("[cyan]Adversarial robustness evaluation[/]")
    em.mark_running(key, {"task": "adversarial"})
    try:
        data_meta = {
            "n_static": bundle.n_static, "n_event_features": bundle.n_event_features,
            "n_node_features": bundle.n_node_features,
            "n_syscall_classes": bundle.n_syscall_classes,
            "sequence_length": bundle.sequence_length,
        }
        set_global_seed(cfg["seeds"][0])
        splits = make_splits(bundle, cfg["dataset"]["splits"], seed=cfg["seeds"][0])
        model = build_model("transformer", cfg, data_meta, cfg["seeds"][0]).to(device)
        bsz = int(cfg["train"]["batch_size"])
        train_loader = DataLoader(
            BehavioralDataset([bundle.samples[i] for i in splits["train"]],
                              view="full", max_len=bundle.sequence_length),
            batch_size=bsz, shuffle=True, collate_fn=collate_fn, num_workers=0,
        )
        val_loader = DataLoader(
            BehavioralDataset([bundle.samples[i] for i in splits["val"]],
                              view="full", max_len=bundle.sequence_length),
            batch_size=bsz, shuffle=False, collate_fn=collate_fn, num_workers=0,
        )
        dashboard = Dashboard(total_experiments=1, device=device)
        with dashboard.session() as dash:
            train_torch_model(
                model=model, cfg=cfg,
                train_loader=train_loader, val_loader=val_loader,
                device=device, epochs=int(cfg["models"]["transformer"]["epochs"]),
                ckpt_path=out_dirs["checkpoints"] / f"{key}.ckpt",
                dashboard=dash, label=key,
                time_budget_sec=float(cfg["train"]["per_experiment_minutes_budget"]) * 60,
            )
        test_samples = [bundle.samples[i] for i in splits["test"]]
        # Baseline
        base_loader = DataLoader(
            BehavioralDataset(test_samples, view="full", max_len=bundle.sequence_length),
            batch_size=bsz, shuffle=False, collate_fn=collate_fn, num_workers=0,
        )
        baseline = evaluate_torch(model, base_loader, device)
        results: Dict[str, Dict[str, float]] = {"clean": {k: v for k, v in baseline.items() if not k.startswith("_")}}
        for kind in ["delayed_shift", "randomize_order", "fragment", "noise_inject", "low_and_slow"]:
            adv = adversarial_transform(test_samples, kind=kind, seed=cfg["seeds"][0])
            dl = DataLoader(
                BehavioralDataset(adv, view="full", max_len=bundle.sequence_length),
                batch_size=bsz, shuffle=False, collate_fn=collate_fn, num_workers=0,
            )
            m = evaluate_torch(model, dl, device)
            results[kind] = {k: v for k, v in m.items() if not k.startswith("_")}
        viz.plot_ablation_bar(
            {k: float(v["f1"]) for k, v in results.items()},
            out_dirs["figures"] / "adversarial_f1.png",
            title="Adversarial robustness (F1)",
        )
        write_json(out_dirs["results"] / f"{key}.json", results)
        em.mark_complete(key, results)
    except Exception as e:
        em.mark_failed(key, f"{e}\n{traceback.format_exc()}")


# =========================================================================
# Sequence truncation study
# =========================================================================
def _run_truncation_study(
    cfg: Dict[str, Any], bundle: DatasetBundle, device: torch.device,
    out_dirs: Dict[str, Path], em: ExperimentManager,
) -> None:
    key = "truncation__attn_gru"
    if em.is_complete(key):
        return
    console.print("[cyan]Sequence truncation study[/]")
    em.mark_running(key, {"task": "truncation"})
    try:
        data_meta = {
            "n_static": bundle.n_static, "n_event_features": bundle.n_event_features,
            "n_node_features": bundle.n_node_features,
            "n_syscall_classes": bundle.n_syscall_classes,
            "sequence_length": bundle.sequence_length,
        }
        set_global_seed(cfg["seeds"][0])
        splits = make_splits(bundle, cfg["dataset"]["splits"], seed=cfg["seeds"][0])
        bsz = int(cfg["train"]["batch_size"])
        results: List[Dict[str, Any]] = []
        for L in cfg["ablations"]["sequence_truncation"]:
            data_meta_local = dict(data_meta); data_meta_local["sequence_length"] = L
            model = build_model("attn_gru", cfg, data_meta_local, cfg["seeds"][0]).to(device)
            train_loader = DataLoader(
                BehavioralDataset([bundle.samples[i] for i in splits["train"]],
                                  view="full", max_len=L),
                batch_size=bsz, shuffle=True, collate_fn=collate_fn, num_workers=0,
            )
            val_loader = DataLoader(
                BehavioralDataset([bundle.samples[i] for i in splits["val"]],
                                  view="full", max_len=L),
                batch_size=bsz, shuffle=False, collate_fn=collate_fn, num_workers=0,
            )
            test_loader = DataLoader(
                BehavioralDataset([bundle.samples[i] for i in splits["test"]],
                                  view="full", max_len=L),
                batch_size=bsz, shuffle=False, collate_fn=collate_fn, num_workers=0,
            )
            dashboard = Dashboard(total_experiments=1, device=device)
            with dashboard.session() as dash:
                train_torch_model(
                    model=model, cfg=cfg,
                    train_loader=train_loader, val_loader=val_loader,
                    device=device,
                    epochs=int(cfg["models"]["attn_gru"]["epochs"]),
                    ckpt_path=out_dirs["checkpoints"] / f"{key}_L{L}.ckpt",
                    dashboard=dash, label=f"{key}_L{L}",
                    time_budget_sec=float(cfg["train"]["per_experiment_minutes_budget"]) * 60 * 0.4,
                )
            m = evaluate_torch(model, test_loader, device)
            results.append({"L": int(L), "f1": float(m["f1"]),
                            "roc_auc": float(m.get("roc_auc", float("nan")))})
            empty_device_cache(device)
        viz.plot_delayed_activation_curve(
            [r["L"] for r in results], [r["f1"] for r in results],
            out_dirs["figures"] / "truncation_f1.png",
        )
        write_json(out_dirs["results"] / f"{key}.json", {"results": results})
        em.mark_complete(key, {"results": results})
    except Exception as e:
        em.mark_failed(key, f"{e}\n{traceback.format_exc()}")


# =========================================================================
# Feature importance (Random Forest + optional SHAP)
# =========================================================================
def _run_feature_importance(
    cfg: Dict[str, Any], bundle: DatasetBundle, out_dirs: Dict[str, Path],
) -> None:
    seed = cfg["seeds"][0]
    splits = make_splits(bundle, cfg["dataset"]["splits"], seed=seed)
    X_train = flatten_for_sklearn(bundle, splits["train"])
    y_train = np.array([bundle.samples[i].label for i in splits["train"]])
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    feat_names = list(bundle.feature_names) + [
        "seq_unique", "seq_max_count", "seq_mean_count", "seq_pad_frac",
        "seq_diff_std", "seq_post_frac", "seq_danger_frac", "seq_danger_post_frac",
    ]
    importances = rf.feature_importances_
    viz.plot_feature_importance(feat_names, importances,
                                out_dirs["figures"] / "feature_importance_rf.png",
                                title="Random Forest Feature Importance")
    write_json(out_dirs["results"] / "feature_importance.json", {
        "feature_names": feat_names,
        "importances": importances.tolist(),
    })

    # Optional SHAP on a sample
    try:
        import shap
        X_sample = X_train[: min(200, len(X_train))]
        explainer = shap.TreeExplainer(rf)
        sv = explainer.shap_values(X_sample)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        mean_abs = np.mean(np.abs(sv), axis=0)
        viz.plot_feature_importance(feat_names, mean_abs.tolist(),
                                    out_dirs["figures"] / "shap_importance.png",
                                    title="SHAP Mean |value|")
        write_json(out_dirs["results"] / "shap_importance.json",
                   {"feature_names": feat_names, "mean_abs_shap": mean_abs.tolist()})
    except Exception as e:
        console.print(f"[yellow]SHAP unavailable / failed: {e}[/]")


if __name__ == "__main__":
    sys.exit(main())