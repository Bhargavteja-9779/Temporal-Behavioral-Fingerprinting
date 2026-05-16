"""dataset.py
=========================================================================
Dataset loading & feature engineering for delayed-activation behavioral
fingerprinting.

REAL-DATA-FIRST:
  - Scans config.dataset.search_paths for QUT-DV25 files (Parquet/CSV/NPZ).
  - If found, loads and standardises into the canonical schema.
  - If missing AND allow_synthetic_fallback=false, raises FileNotFoundError
    with explicit guidance (per project spec).
  - Synthetic fallback exists but is OFF by default.

Canonical sample schema (all models consume this):
  - X_static : (N, D_static)  float32  — install-time / static features
  - X_seq    : (N, L)          int64    — categorical syscall/event tokens
  - X_seq_feat: (N, L, F_event) float32 — per-event feature vectors
  - phase    : (N, L)          int8     — 0=install, 1=post-install
  - graph    : list of (edge_index, node_features, mask) tuples
  - y        : (N,)            int64    — 0 benign / 1 malicious
  - timestamp: (N,)            float64  — relative install timestamp
  - delayed  : (N,)            int8     — delayed-activation flag (for analysis)
=========================================================================
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pandas as pd
    _PANDAS = True
except Exception:
    _PANDAS = False


# =========================================================================
# Constants — canonical feature group names referenced by ablations
# =========================================================================
FEATURE_GROUPS: Dict[str, List[str]] = {
    "syscall": [
        "syscall_open_count", "syscall_read_count", "syscall_write_count",
        "syscall_exec_count", "syscall_fork_count", "syscall_socket_count",
        "syscall_connect_count", "syscall_unlink_count", "syscall_mmap_count",
        "syscall_unique_count",
    ],
    "filesystem": [
        "fs_writes", "fs_reads", "fs_creates", "fs_deletes",
        "fs_hidden_writes", "fs_dotfile_writes", "fs_temp_writes",
        "fs_home_writes", "fs_etc_reads",
    ],
    "network": [
        "net_outbound_connections", "net_unique_hosts",
        "net_dns_lookups", "net_bytes_out", "net_bytes_in",
        "net_non_pypi_hosts",
    ],
    "dependency_graph": [
        "dep_depth", "dep_breadth", "dep_unique_packages",
        "dep_obfuscated_imports", "dep_dynamic_imports",
    ],
    "delayed_indicators": [
        "delay_sleep_calls", "delay_first_outbound_sec",
        "delay_first_exec_sec", "delay_first_write_sec",
        "delay_install_to_active_sec", "delay_dormant_seconds",
        "delay_post_install_burst",
    ],
    "static": [
        "pkg_size_bytes", "pkg_n_files", "pkg_n_py_files",
        "pkg_setup_eval_count", "pkg_setup_exec_count",
        "pkg_n_authors", "pkg_age_days", "pkg_has_postinstall_hook",
    ],
}


def all_feature_names() -> List[str]:
    return [f for grp in FEATURE_GROUPS.values() for f in grp]


# =========================================================================
# Sample container
# =========================================================================
@dataclass
class BehaviorSample:
    static: np.ndarray         # (D_static,)
    seq_tokens: np.ndarray     # (L,)
    seq_event_feat: np.ndarray # (L, F_event)
    phase: np.ndarray          # (L,) 0=install, 1=post-install
    edge_index: np.ndarray     # (2, E) for the process/syscall graph
    node_features: np.ndarray  # (N_nodes, F_node)
    label: int
    timestamp: float
    delayed: int               # 1 if delayed-activation positive sample


@dataclass
class DatasetBundle:
    samples: List[BehaviorSample]
    feature_names: List[str]
    n_static: int
    n_event_features: int
    n_node_features: int
    n_syscall_classes: int
    sequence_length: int
    n_classes: int
    install_phase_length: int
    source: str               # "real" | "synthetic"
    extras: Dict[str, Any]


# =========================================================================
# Entry point
# =========================================================================
def load_dataset(cfg: Dict[str, Any]) -> DatasetBundle:
    """Load QUT-DV25 from search_paths, else fail (or fall back if allowed)."""
    ds_cfg = cfg["dataset"]
    found = _find_real_data(ds_cfg)
    if found is not None:
        try:
            return _load_real(found, ds_cfg)
        except Exception as e:
            if not ds_cfg.get("allow_synthetic_fallback", False):
                raise RuntimeError(
                    f"Found candidate dataset at {found} but failed to parse it: {e}. "
                    "Synthetic fallback is disabled in config (allow_synthetic_fallback=false)."
                ) from e
            # Fall through to synthetic.
    if not ds_cfg.get("allow_synthetic_fallback", False):
        searched = "\n  - ".join(ds_cfg["search_paths"])
        raise FileNotFoundError(
            "Real QUT-DV25 dataset not found. Project is configured for REAL-DATA-FIRST "
            "operation (dataset.allow_synthetic_fallback=false).\n\n"
            "Place the QUT-DV25 dataset (Parquet/CSV/NPZ) in any of:\n  - "
            + searched
            + "\n\nThen re-run. To run a smoke test on synthetic data, set "
              "dataset.allow_synthetic_fallback: true in config.yaml."
        )
    return _generate_synthetic(ds_cfg)


# =========================================================================
# Real-data discovery & loading
# =========================================================================
def _find_real_data(ds_cfg: Dict[str, Any]) -> Optional[Path]:
    patterns: List[str] = ds_cfg["filename_patterns"]
    for raw in ds_cfg["search_paths"]:
        base = Path(raw).expanduser()
        if not base.exists():
            continue
        for pat in patterns:
            matches = sorted(glob.glob(str(base / "**" / pat), recursive=True))
            if matches:
                return Path(matches[0])
    return None


def _load_real(path: Path, ds_cfg: Dict[str, Any]) -> DatasetBundle:
    """Load real QUT-DV25 data and standardise into the canonical schema.

    QUT-DV25's published schema is flat (per-package row with telemetry
    aggregates and a JSON column for the event sequence). We accept any of:
      - Parquet / CSV with engineered features + optional sequence column
      - NPZ with arrays {X, y, seq, phase, timestamps}
    """
    if not _PANDAS:
        raise RuntimeError("pandas is required to load real datasets.")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _load_real_npz(path, ds_cfg)
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        df = pd.read_json(path, lines=path.with_suffix(".jsonl").exists())
    else:
        raise RuntimeError(f"Unsupported dataset extension: {suffix}")

    return _dataframe_to_bundle(df, ds_cfg, source=f"real:{path.name}")


def _load_real_npz(path: Path, ds_cfg: Dict[str, Any]) -> DatasetBundle:
    z = np.load(path, allow_pickle=True)
    L = int(ds_cfg.get("max_sequence_length", 128))
    static_names = all_feature_names()

    n = int(z["y"].shape[0])
    X_static = z["X"].astype(np.float32) if "X" in z.files else np.zeros((n, len(static_names)), dtype=np.float32)
    seq_tokens = z["seq"].astype(np.int64) if "seq" in z.files else np.zeros((n, L), dtype=np.int64)
    phase = z["phase"].astype(np.int8) if "phase" in z.files else _default_phase(n, L, ds_cfg)
    y = z["y"].astype(np.int64)
    timestamps = z["timestamps"].astype(np.float64) if "timestamps" in z.files else np.arange(n, dtype=np.float64)

    samples = _build_samples_from_arrays(
        X_static=X_static, seq_tokens=seq_tokens, phase=phase, y=y, timestamps=timestamps, ds_cfg=ds_cfg,
    )
    return DatasetBundle(
        samples=samples,
        feature_names=static_names[: X_static.shape[1]],
        n_static=X_static.shape[1],
        n_event_features=samples[0].seq_event_feat.shape[1],
        n_node_features=samples[0].node_features.shape[1],
        n_syscall_classes=int(max(64, int(seq_tokens.max()) + 1)),
        sequence_length=L,
        n_classes=2,
        install_phase_length=int(ds_cfg["synthetic"]["install_phase_length"]),
        source=f"real:{path.name}",
        extras={"loaded_from": str(path)},
    )


# =========================================================================
# Replace THIS ENTIRE FUNCTION in dataset.py
# =========================================================================

def _dataframe_to_bundle(df: "pd.DataFrame", ds_cfg: Dict[str, Any], source: str) -> DatasetBundle:
    """
    Convert a real QUT-DV25 dataframe into the canonical DatasetBundle format.
    """

    L = int(ds_cfg.get("max_sequence_length", 128))

    # ---------------------------------------------------------------------
    # Candidate feature columns
    # ---------------------------------------------------------------------
    static_names = [c for c in all_feature_names() if c in df.columns]

    if not static_names:
        ignore = {
            "label",
            "Label",
            "LABEL",
            "y",
            "target",
            "Target",
            "malicious",
            "is_malicious",
            "Level",
            "Class",
            "Category",
            "Type",
            "package",
            "Package_Name",
            "name",
            "timestamp",
            "ts",
            "sequence",
            "events",
            "delayed",
        }

        static_names = [
            c
            for c in df.columns
            if c not in ignore and pd.api.types.is_numeric_dtype(df[c])
        ]

    if not static_names:
        raise RuntimeError(
            "Could not identify any numeric feature columns in dataset."
        )

    # ---------------------------------------------------------------------
    # Label column detection
    # ---------------------------------------------------------------------
    label_col = next(
        (
            c
            for c in [
                "label",
                "Label",
                "LABEL",
                "y",
                "target",
                "Target",
                "malicious",
                "is_malicious",
                "Level",
                "Class",
                "Category",
                "Type",
            ]
            if c in df.columns
        ),
        None,
    )

    if label_col is None:
        raise RuntimeError(
            f"No label column found.\nAvailable columns:\n{df.columns.tolist()}"
        )

    print(f"[INFO] Using label column: {label_col}")

    # ---------------------------------------------------------------------
    # Timestamp column
    # ---------------------------------------------------------------------
    ts_col = next(
        (
            c
            for c in [
                "timestamp",
                "ts",
                "install_time",
                "first_seen",
            ]
            if c in df.columns
        ),
        None,
    )

    # ---------------------------------------------------------------------
    # Sequence column
    # ---------------------------------------------------------------------
    seq_col = next(
        (
            c
            for c in [
                "sequence",
                "events",
                "syscall_sequence",
                "event_sequence",
            ]
            if c in df.columns
        ),
        None,
    )

    # ---------------------------------------------------------------------
    # Numeric feature extraction
    # ---------------------------------------------------------------------
    numeric_df = df[static_names].select_dtypes(include=[np.number])

    if numeric_df.empty:
        raise RuntimeError(
            "No usable numeric features found after filtering."
        )

    X_static = numeric_df.fillna(0.0).to_numpy(dtype=np.float32)

    static_names = numeric_df.columns.tolist()

    # ---------------------------------------------------------------------
    # Label normalization
    # ---------------------------------------------------------------------
    y_series = df[label_col]

    if y_series.dtype == object:

        y_series = (
            y_series.astype(str)
            .str.lower()
            .str.strip()
        )

        mapping = {
            "benign": 0,
            "clean": 0,
            "safe": 0,

            "malicious": 1,
            "malware": 1,
            "attack": 1,

            "low": 1,
            "medium": 1,
            "high": 1,
            "critical": 1,
        }

        y_series = y_series.map(mapping)

        # fallback:
        # unmapped labels become malicious
        y_series = y_series.fillna(1)

    else:
        y_series = y_series.astype(float)

        # Any nonzero => malicious
        y_series = (y_series > 0).astype(int)

    y = y_series.astype(np.int64).to_numpy()

    # ---------------------------------------------------------------------
    # Timestamp handling
    # ---------------------------------------------------------------------
    n = len(df)

    if ts_col:
        timestamps = (
            df[ts_col]
            .fillna(0)
            .astype(float)
            .to_numpy(dtype=np.float64)
        )
    else:
        timestamps = np.arange(n, dtype=np.float64)

    # ---------------------------------------------------------------------
    # Sequence extraction
    # ---------------------------------------------------------------------
    if seq_col is not None:
        seq_tokens = _parse_sequence_column(
            df[seq_col].tolist(),
            L,
        )
    else:
        print(
            "[WARN] No explicit sequence column found. "
            "Deriving pseudo-sequences from syscall statistics..."
        )

        seq_tokens = _derive_sequence_from_counts(
            df,
            static_names,
            L,
        )

    # ---------------------------------------------------------------------
    # Install/post-install phase generation
    # ---------------------------------------------------------------------
    install_len = int(ds_cfg.get("install_phase_length", 24))

    install_len = min(
        install_len,
        max(1, L // 4),
    )

    phase = np.ones((n, L), dtype=np.int8)

    phase[:, :install_len] = 0

    # ---------------------------------------------------------------------
    # Build samples
    # ---------------------------------------------------------------------
    samples = _build_samples_from_arrays(
        X_static=X_static,
        seq_tokens=seq_tokens,
        phase=phase,
        y=y,
        timestamps=timestamps,
        ds_cfg=ds_cfg,
    )

    # ---------------------------------------------------------------------
    # Dataset bundle
    # ---------------------------------------------------------------------
    return DatasetBundle(
        samples=samples,
        feature_names=static_names,
        n_static=X_static.shape[1],
        n_event_features=samples[0].seq_event_feat.shape[1],
        n_node_features=samples[0].node_features.shape[1],
        n_syscall_classes=int(
            max(
                64,
                int(seq_tokens.max()) + 1,
            )
        ),
        sequence_length=L,
        n_classes=2,
        install_phase_length=install_len,
        source=source,
        extras={
            "loaded_columns": static_names,
            "label_column": label_col,
            "num_samples": len(samples),
        },
    )

def _parse_sequence_column(values: List[Any], L: int) -> np.ndarray:
    import json
    out = np.zeros((len(values), L), dtype=np.int64)
    for i, v in enumerate(values):
        if isinstance(v, (list, tuple, np.ndarray)):
            arr = np.asarray(v, dtype=np.int64).flatten()
        elif isinstance(v, str):
            try:
                arr = np.asarray(json.loads(v), dtype=np.int64).flatten()
            except Exception:
                # Last-resort: split numeric tokens.
                arr = np.asarray([int(x) for x in re.findall(r"\d+", v)], dtype=np.int64)
        else:
            arr = np.zeros(0, dtype=np.int64)
        if len(arr) >= L:
            out[i] = arr[:L]
        else:
            out[i, : len(arr)] = arr
    return np.clip(out, 0, 4095)


def _derive_sequence_from_counts(
    df: "pd.DataFrame", static_names: List[str], L: int
) -> np.ndarray:
    """Deterministically synthesize a sequence from syscall count features.
    This is only used when the dataset has no explicit sequence column.
    """
    rng = np.random.default_rng(0)
    syscall_features = [f for f in FEATURE_GROUPS["syscall"] if f in static_names]
    if not syscall_features:
        return np.zeros((len(df), L), dtype=np.int64)
    counts = df[syscall_features].fillna(0).to_numpy(dtype=np.float64)
    counts = counts / (counts.sum(axis=1, keepdims=True) + 1e-9)
    n = counts.shape[0]
    out = np.zeros((n, L), dtype=np.int64)
    for i in range(n):
        probs = counts[i]
        if probs.sum() <= 0:
            continue
        toks = rng.choice(len(syscall_features), size=L, p=probs)
        out[i] = toks
    return out


def _default_phase(n: int, L: int, ds_cfg: Dict[str, Any]) -> np.ndarray:
    install_len = int(ds_cfg["synthetic"]["install_phase_length"])
    install_len = min(install_len, max(1, L // 4))
    phase = np.ones((n, L), dtype=np.int8)
    phase[:, :install_len] = 0
    return phase


# =========================================================================
# Build sample objects (with graph + event-feat derivation)
# =========================================================================
def _build_samples_from_arrays(
    *,
    X_static: np.ndarray,
    seq_tokens: np.ndarray,
    phase: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    ds_cfg: Dict[str, Any],
) -> List[BehaviorSample]:
    n, L = seq_tokens.shape
    n_event_feat = 6
    n_node_feat = 4
    samples: List[BehaviorSample] = []
    for i in range(n):
        ev_feat = _event_features(seq_tokens[i], phase[i], n_event_feat)
        edge_index, node_feat = _build_provenance_graph(seq_tokens[i], phase[i], n_node_feat)
        delayed = int(_is_delayed_activation(seq_tokens[i], phase[i], y[i]))
        samples.append(
            BehaviorSample(
                static=X_static[i],
                seq_tokens=seq_tokens[i],
                seq_event_feat=ev_feat,
                phase=phase[i],
                edge_index=edge_index,
                node_features=node_feat,
                label=int(y[i]),
                timestamp=float(timestamps[i]),
                delayed=delayed,
            )
        )
    return samples


def _event_features(tokens: np.ndarray, phase: np.ndarray, n_feat: int) -> np.ndarray:
    """Per-event feature vector. Deterministic derivation from token+phase."""
    L = len(tokens)
    out = np.zeros((L, n_feat), dtype=np.float32)
    out[:, 0] = tokens.astype(np.float32) / max(1.0, float(tokens.max() if tokens.size else 1))
    out[:, 1] = phase.astype(np.float32)
    pos = np.arange(L, dtype=np.float32) / max(1, L - 1)
    out[:, 2] = pos
    out[:, 3] = np.abs(np.diff(np.concatenate([[0], tokens]))).astype(np.float32) / 64.0
    # Rolling unique-token rate (approx via window-3 distinct counts).
    for i in range(L):
        lo = max(0, i - 2)
        out[i, 4] = len(np.unique(tokens[lo : i + 1])) / 3.0
    # Delayed-activity indicator.
    out[:, 5] = (phase == 1).astype(np.float32) * (tokens > 0).astype(np.float32)
    return out


def _build_provenance_graph(
    tokens: np.ndarray, phase: np.ndarray, n_node_feat: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct a small process/syscall provenance graph from a sequence.

    Nodes: distinct syscall tokens present in the sequence.
    Edges: temporal transitions tok_t -> tok_{t+1} (deduplicated).
    Node features: [count, mean_phase, first_seen_norm, last_seen_norm].
    """
    L = len(tokens)
    uniq, inv = np.unique(tokens, return_inverse=True)
    N = len(uniq)
    edges_set = set()
    for t in range(1, L):
        a, b = int(inv[t - 1]), int(inv[t])
        if a != b:
            edges_set.add((a, b))
    if edges_set:
        edge_index = np.array(list(edges_set), dtype=np.int64).T  # (2, E)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)

    counts = np.bincount(inv, minlength=N).astype(np.float32)
    mean_phase = np.zeros(N, dtype=np.float32)
    first_seen = np.zeros(N, dtype=np.float32)
    last_seen = np.zeros(N, dtype=np.float32)
    for n_idx in range(N):
        mask = inv == n_idx
        if not mask.any():
            continue
        mean_phase[n_idx] = float(phase[mask].mean())
        idxs = np.where(mask)[0]
        first_seen[n_idx] = float(idxs[0]) / max(1, L - 1)
        last_seen[n_idx] = float(idxs[-1]) / max(1, L - 1)
    node_feat = np.stack([counts / max(1.0, counts.max()), mean_phase, first_seen, last_seen], axis=1)
    return edge_index, node_feat


def _is_delayed_activation(tokens: np.ndarray, phase: np.ndarray, label: int) -> bool:
    """Heuristic: malicious sample whose 'dangerous' tokens (exec/network)
    appear predominantly in the post-install phase."""
    if label != 1:
        return False
    dangerous = (tokens >= 5) & (tokens <= 20)  # heuristic token range
    if not dangerous.any():
        return False
    post_share = dangerous[phase == 1].sum() / max(1, dangerous.sum())
    return bool(post_share >= 0.6)


# =========================================================================
# Synthetic fallback
# =========================================================================
def _generate_synthetic(ds_cfg: Dict[str, Any]) -> DatasetBundle:
    s = ds_cfg["synthetic"]
    rng = np.random.default_rng(int(s["seed"]))
    n_benign, n_mal = int(s["n_benign"]), int(s["n_malicious"])
    n_total = n_benign + n_mal
    L = int(s["sequence_length"])
    n_syscall = int(s["n_syscall_classes"])
    n_static = int(s["n_static_features"])
    install_len = int(s["install_phase_length"])
    delayed_frac = float(s["delayed_activation_fraction"])

    X_static = np.zeros((n_total, n_static), dtype=np.float32)
    seq_tokens = np.zeros((n_total, L), dtype=np.int64)
    phase = np.ones((n_total, L), dtype=np.int8); phase[:, :install_len] = 0
    y = np.zeros(n_total, dtype=np.int64); y[n_benign:] = 1
    timestamps = np.linspace(0, 365, n_total) + rng.normal(0, 1, n_total)

    # Benign distribution: low-volume reads/imports, no exec spikes.
    benign_probs = np.ones(n_syscall) / n_syscall
    benign_probs[0:5] *= 4.0
    benign_probs /= benign_probs.sum()

    # Malicious immediate: exec/network spike in install phase.
    mal_imm_probs = np.ones(n_syscall) / n_syscall
    mal_imm_probs[5:15] *= 6.0
    mal_imm_probs /= mal_imm_probs.sum()

    # Malicious delayed: benign-like install, exec spike post-install.
    mal_del_install = benign_probs
    mal_del_post = mal_imm_probs

    for i in range(n_total):
        if i < n_benign:
            seq_tokens[i] = rng.choice(n_syscall, size=L, p=benign_probs)
            X_static[i] = rng.normal(0, 1, n_static).astype(np.float32)
        else:
            is_delayed = rng.random() < delayed_frac
            if is_delayed:
                seq_tokens[i, :install_len] = rng.choice(n_syscall, size=install_len, p=mal_del_install)
                seq_tokens[i, install_len:] = rng.choice(n_syscall, size=L - install_len, p=mal_del_post)
            else:
                seq_tokens[i] = rng.choice(n_syscall, size=L, p=mal_imm_probs)
            X_static[i] = rng.normal(0.6, 1.0, n_static).astype(np.float32)
            X_static[i, 0] += 1.0  # mild static separability

    # Shuffle.
    perm = rng.permutation(n_total)
    X_static, seq_tokens, phase, y, timestamps = (
        X_static[perm], seq_tokens[perm], phase[perm], y[perm], timestamps[perm]
    )
    samples = _build_samples_from_arrays(
        X_static=X_static, seq_tokens=seq_tokens, phase=phase, y=y, timestamps=timestamps, ds_cfg=ds_cfg,
    )
    return DatasetBundle(
        samples=samples,
        feature_names=[f"static_{i}" for i in range(n_static)],
        n_static=n_static,
        n_event_features=samples[0].seq_event_feat.shape[1],
        n_node_features=samples[0].node_features.shape[1],
        n_syscall_classes=n_syscall,
        sequence_length=L,
        n_classes=2,
        install_phase_length=install_len,
        source="synthetic",
        extras={"n_benign": n_benign, "n_malicious": n_mal, "seed": int(s["seed"])},
    )


# =========================================================================
# Splits
# =========================================================================
def make_splits(
    bundle: DatasetBundle,
    splits_cfg: Dict[str, Any],
    seed: int,
) -> Dict[str, np.ndarray]:
    """Stratified random splits. Returns dict of {"train","val","test"} indices."""
    rng = np.random.default_rng(seed)
    y = np.array([s.label for s in bundle.samples])
    n = len(y)
    idx = np.arange(n)
    classes = np.unique(y)
    splits = {"train": [], "val": [], "test": []}
    for c in classes:
        c_idx = idx[y == c]
        rng.shuffle(c_idx)
        n_c = len(c_idx)
        n_tr = int(n_c * splits_cfg["train"])
        n_va = int(n_c * splits_cfg["val"])
        splits["train"].append(c_idx[:n_tr])
        splits["val"].append(c_idx[n_tr : n_tr + n_va])
        splits["test"].append(c_idx[n_tr + n_va :])
    return {k: np.concatenate(v) for k, v in splits.items()}


def make_temporal_splits(
    bundle: DatasetBundle,
    splits_cfg: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Chronological splits using sample timestamp — used for drift analysis."""
    ts = np.array([s.timestamp for s in bundle.samples])
    order = np.argsort(ts)
    n = len(ts)
    t_q = splits_cfg["temporal"]["train_quantile"]
    v_q = splits_cfg["temporal"]["val_quantile"]
    return {
        "train": order[: int(n * t_q)],
        "val":   order[int(n * t_q) : int(n * v_q)],
        "test":  order[int(n * v_q) :],
    }


# =========================================================================
# Feature-group masking (for ablations)
# =========================================================================
def mask_feature_groups(
    bundle: DatasetBundle,
    keep_groups: Optional[Sequence[str]] = None,
    drop_groups: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Return a boolean mask over static features given keep/drop group lists."""
    names = bundle.feature_names
    keep = set(names)
    if keep_groups is not None:
        keep = set()
        for g in keep_groups:
            for f in FEATURE_GROUPS.get(g, []):
                if f in names:
                    keep.add(f)
    if drop_groups:
        for g in drop_groups:
            for f in FEATURE_GROUPS.get(g, []):
                keep.discard(f)
    return np.array([n in keep for n in names], dtype=bool)


# =========================================================================
# Adversarial transforms (for robustness evaluation)
# =========================================================================
def adversarial_transform(
    samples: List[BehaviorSample],
    kind: str,
    seed: int = 0,
) -> List[BehaviorSample]:
    """Apply a non-weaponized evasion transform to malicious samples only.

    These transforms simulate evasion BEHAVIORS at the telemetry level —
    they do not generate offensive payloads or exploit code. All transforms
    operate on observed event streams only.
    """
    rng = np.random.default_rng(seed)
    out: List[BehaviorSample] = []
    for s in samples:
        if s.label != 1:
            out.append(s); continue
        tokens = s.seq_tokens.copy()
        phase = s.phase.copy()
        if kind == "delayed_shift":
            # Push dangerous tokens later in the sequence.
            mask = (tokens >= 5) & (tokens <= 20)
            danger_pos = np.where(mask)[0]
            for p in danger_pos:
                np_idx = rng.integers(max(p, len(tokens) // 2), len(tokens))
                tokens[p], tokens[np_idx] = tokens[np_idx], tokens[p]
        elif kind == "randomize_order":
            perm = rng.permutation(len(tokens))
            tokens = tokens[perm]
            phase = phase[perm]
        elif kind == "fragment":
            # Insert "no-op" (token 0) gaps to fragment behavior.
            n_insert = max(1, len(tokens) // 8)
            ins_pos = rng.choice(len(tokens), size=n_insert, replace=False)
            tokens[ins_pos] = 0
        elif kind == "noise_inject":
            # Replace ~5% of events with benign tokens.
            n_noise = max(1, int(len(tokens) * 0.05))
            ns_pos = rng.choice(len(tokens), size=n_noise, replace=False)
            tokens[ns_pos] = rng.integers(0, 5, size=n_noise)
        elif kind == "low_and_slow":
            # Sparsify dangerous tokens — keep only every 3rd.
            mask = (tokens >= 5) & (tokens <= 20)
            danger_pos = np.where(mask)[0]
            drop = danger_pos[::3]
            tokens[drop] = 0
        else:
            pass
        ev_feat = _event_features(tokens, phase, s.seq_event_feat.shape[1])
        edge_index, node_feat = _build_provenance_graph(tokens, phase, s.node_features.shape[1])
        out.append(
            BehaviorSample(
                static=s.static, seq_tokens=tokens, seq_event_feat=ev_feat,
                phase=phase, edge_index=edge_index, node_features=node_feat,
                label=s.label, timestamp=s.timestamp,
                delayed=int(_is_delayed_activation(tokens, phase, s.label)),
            )
        )
    return out