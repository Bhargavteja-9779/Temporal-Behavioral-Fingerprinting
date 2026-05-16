"""utils.py
=========================================================================
Cross-cutting utilities: device selection, seeding, logging, checkpoint
helpers, metric computation, statistical tests, and small helpers used
across the project.

Apple-Silicon / MPS first. CPU fallback is always safe.
=========================================================================
"""
from __future__ import annotations

import gc
import json
import math
import os
import pickle
import platform
import random
import socket
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except Exception:
    _PSUTIL_AVAILABLE = False


# =========================================================================
# Device selection
# =========================================================================
def select_device(prefer: str = "mps") -> "torch.device":
    """Select the best available torch device.

    Order: requested -> mps (if available) -> cpu. Never CUDA (per spec).
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("torch is required but not installed.")
    prefer = (prefer or "").lower()
    if prefer == "mps" and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def device_info(device: "torch.device") -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "device": str(device),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    if _TORCH_AVAILABLE:
        info["torch"] = torch.__version__
        info["mps_available"] = torch.backends.mps.is_available()
    if _PSUTIL_AVAILABLE:
        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1e9, 2)
        info["ram_avail_gb"] = round(vm.available / 1e9, 2)
        info["cpu_count"] = psutil.cpu_count(logical=True)
    return info


def empty_device_cache(device: "torch.device") -> None:
    """Best-effort cleanup for MPS / CPU."""
    gc.collect()
    if _TORCH_AVAILABLE and device.type == "mps":
        try:
            torch.mps.empty_cache()  # type: ignore[attr-defined]
        except Exception:
            pass


# =========================================================================
# Reproducibility
# =========================================================================
def set_global_seed(seed: int) -> None:
    """Seed every RNG we know about."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            try:
                torch.mps.manual_seed(seed)  # type: ignore[attr-defined]
            except Exception:
                pass


def rng_state_snapshot() -> Dict[str, Any]:
    """Capture RNG states for resumable runs."""
    state = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
    }
    if _TORCH_AVAILABLE:
        state["torch_cpu"] = torch.get_rng_state()
    return state


def rng_state_restore(state: Dict[str, Any]) -> None:
    try:
        random.setstate(state["python_random"])
        np.random.set_state(state["numpy_random"])
        if _TORCH_AVAILABLE and "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
    except Exception:
        # RNG restoration is best-effort.
        pass


# =========================================================================
# Filesystem helpers
# =========================================================================
def ensure_dir(p: str | os.PathLike) -> Path:
    path = Path(p).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | os.PathLike, data: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    tmp.replace(p)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# =========================================================================
# Checkpointing
# =========================================================================
def save_checkpoint(path: str | os.PathLike, payload: Dict[str, Any]) -> None:
    """Atomic-ish checkpoint save. Includes RNG state when not already in payload."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError("torch is required for checkpointing.")
    p = Path(path)
    ensure_dir(p.parent)
    if "rng_state" not in payload:
        payload["rng_state"] = rng_state_snapshot()
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_checkpoint(path: str | os.PathLike) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return None


# =========================================================================
# Metric computation
# =========================================================================
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute the full classification metric panel used in the paper."""
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, matthews_corrcoef,
        balanced_accuracy_score, confusion_matrix,
    )

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    out: Dict[str, float] = {}
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    out["weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out["mcc"] = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0

    # Confusion-matrix-derived rates.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    denom_fpr = (fp + tn) if (fp + tn) > 0 else 1
    denom_fnr = (fn + tp) if (fn + tp) > 0 else 1
    out["fpr"] = float(fp / denom_fpr)
    out["fnr"] = float(fn / denom_fnr)
    out["tp"] = int(tp); out["fp"] = int(fp); out["fn"] = int(fn); out["tn"] = int(tn)

    if y_score is not None and len(np.unique(y_true)) > 1:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            out["roc_auc"] = float("nan")
        try:
            out["pr_auc"] = float(average_precision_score(y_true, y_score))
        except Exception:
            out["pr_auc"] = float("nan")
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def aggregate_seed_metrics(per_seed: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean/std/CI across seeds for each numeric metric."""
    keys = set()
    for d in per_seed:
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                keys.add(k)
    out: Dict[str, Dict[str, float]] = {}
    for k in sorted(keys):
        vals = np.array([d.get(k, np.nan) for d in per_seed], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        # 95% normal-approx CI (small-n; ok for reporting).
        half = 1.96 * std / max(1, math.sqrt(len(vals)))
        out[k] = {"mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "n": int(len(vals))}
    return out


# =========================================================================
# Statistical tests
# =========================================================================
def paired_t_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    from scipy.stats import ttest_rel  # local import — avoids scipy at import time
    a_arr = np.asarray(a, dtype=float); b_arr = np.asarray(b, dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2 or len(a_arr) != len(b_arr):
        return {"t": float("nan"), "p": float("nan"), "n": int(min(len(a_arr), len(b_arr)))}
    res = ttest_rel(a_arr, b_arr)
    return {"t": float(res.statistic), "p": float(res.pvalue), "n": int(len(a_arr))}


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    from scipy.stats import wilcoxon
    a_arr = np.asarray(a, dtype=float); b_arr = np.asarray(b, dtype=float)
    diffs = a_arr - b_arr
    if len(diffs) < 2 or np.allclose(diffs, 0):
        return {"w": float("nan"), "p": float("nan"), "n": int(len(a_arr))}
    try:
        res = wilcoxon(a_arr, b_arr, zero_method="wilcox", alternative="two-sided")
        return {"w": float(res.statistic), "p": float(res.pvalue), "n": int(len(a_arr))}
    except Exception:
        return {"w": float("nan"), "p": float("nan"), "n": int(len(a_arr))}


def bootstrap_ci(
    values: Sequence[float],
    iters: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    means = []
    for _ in range(iters):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(np.mean(sample))
    means = np.array(means)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1.0 - alpha)),
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    a_arr = np.asarray(a, dtype=float); b_arr = np.asarray(b, dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2:
        return float("nan")
    s1, s2 = np.var(a_arr, ddof=1), np.var(b_arr, ddof=1)
    n1, n2 = len(a_arr), len(b_arr)
    pooled = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / max(1, (n1 + n2 - 2)))
    if pooled == 0:
        return 0.0
    return float((np.mean(a_arr) - np.mean(b_arr)) / pooled)


# =========================================================================
# Timing / context
# =========================================================================
@contextmanager
def timer():
    start = time.perf_counter()
    info = {"elapsed": 0.0}
    try:
        yield info
    finally:
        info["elapsed"] = time.perf_counter() - start


def is_online(host: str = "pypi.org", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except Exception:
        return False


# =========================================================================
# Lightweight container for per-run results
# =========================================================================
@dataclass
class RunResult:
    experiment: str
    model: str
    seed: int
    metrics: Dict[str, float]
    extras: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment": self.experiment,
            "model": self.model,
            "seed": self.seed,
            "metrics": self.metrics,
            "extras": self.extras,
        }