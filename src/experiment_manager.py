"""experiment_manager.py
=========================================================================
Persistent experiment state, resume logic, and run scheduler.

The manager maintains a JSON state file recording which experiments have
completed. On a fresh run, it skips completed entries automatically.
=========================================================================
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils import ensure_dir, write_json, read_json


# =========================================================================
# State container
# =========================================================================
@dataclass
class ExperimentState:
    experiments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failures: List[Dict[str, Any]] = field(default_factory=list)
    started_at: Optional[str] = None
    last_update: Optional[str] = None
    completed: int = 0
    total: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =========================================================================
# Manager
# =========================================================================
class ExperimentManager:
    """Thread-safe-ish experiment manifest.

    Each experiment is uniquely identified by a key string. The state file
    is written atomically on every update.
    """
    def __init__(self, state_path: str | os.PathLike):
        self.state_path = Path(state_path)
        ensure_dir(self.state_path.parent)
        self.state = self._load_or_init()
        self._lock = threading.Lock()

    def _load_or_init(self) -> ExperimentState:
        if self.state_path.exists():
            try:
                raw = read_json(self.state_path)
                st = ExperimentState(
                    experiments=raw.get("experiments", {}),
                    failures=raw.get("failures", []),
                    started_at=raw.get("started_at"),
                    last_update=raw.get("last_update"),
                    completed=int(raw.get("completed", 0)),
                    total=int(raw.get("total", 0)),
                )
                return st
            except Exception:
                pass
        st = ExperimentState(started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        return st

    def _save(self) -> None:
        self.state.last_update = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(self.state_path, self.state.to_dict())

    # ----------- lifecycle ------------
    def register_total(self, total: int) -> None:
        with self._lock:
            self.state.total = max(self.state.total, total)
            self._save()

    def is_complete(self, key: str) -> bool:
        return self.state.experiments.get(key, {}).get("status") == "complete"

    def mark_running(self, key: str, meta: Dict[str, Any]) -> None:
        with self._lock:
            self.state.experiments[key] = {
                "status": "running",
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "meta": meta,
            }
            self._save()

    def mark_complete(self, key: str, result: Dict[str, Any]) -> None:
        with self._lock:
            entry = self.state.experiments.get(key, {})
            entry.update({
                "status": "complete",
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "result": result,
            })
            self.state.experiments[key] = entry
            self.state.completed = sum(
                1 for v in self.state.experiments.values() if v.get("status") == "complete"
            )
            self._save()

    def mark_failed(self, key: str, error: str) -> None:
        with self._lock:
            entry = self.state.experiments.get(key, {})
            entry.update({
                "status": "failed",
                "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "error": error,
            })
            self.state.experiments[key] = entry
            self.state.failures.append({"key": key, "error": error, "at": entry["failed_at"]})
            self._save()

    def all_complete_results(self) -> List[Dict[str, Any]]:
        out = []
        for k, v in self.state.experiments.items():
            if v.get("status") == "complete":
                out.append({"key": k, **(v.get("result") or {})})
        return out