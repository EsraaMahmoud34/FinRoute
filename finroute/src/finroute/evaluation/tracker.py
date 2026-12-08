"""Experiment run tracker saving config_resolved.yaml, metrics.json, per_query.jsonl, and summary.xlsx."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from finroute.core.config import PROJECT_ROOT, RUNS_DIR, config_hash


def current_git_sha() -> str:
    """Return current git HEAD SHA or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "run"


class RunTracker:
    """Creates a unique run directory under ``runs/`` and writes standard artifacts."""

    def __init__(
        self,
        experiment_name: str,
        *,
        runs_dir: str | Path | None = None,
    ) -> None:
        base_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
        base_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        slug = _safe_name(experiment_name)
        candidate = base_dir / f"{stamp}__{slug}"
        suffix = 1
        while candidate.exists():
            suffix += 1
            candidate = base_dir / f"{stamp}__{slug}_{suffix}"
        candidate.mkdir(parents=True, exist_ok=False)
        self.run_dir = candidate

    def save_config(self, cfg: dict[str, Any]) -> Path:
        """Write resolved YAML config + git SHA + deterministic config hash."""
        import yaml

        payload = {
            **cfg,
            "_meta": {
                "git_commit_sha": current_git_sha(),
                "config_hash": config_hash(cfg),
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            },
        }
        path = self.run_dir / "config_resolved.yaml"
        path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    def save_metrics(self, metrics: dict[str, Any]) -> Path:
        """Write overall experiment metrics to ``metrics.json``."""
        path = self.run_dir / "metrics.json"
        path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_per_query(self, rows: Sequence[dict[str, Any]]) -> Path:
        """Write per-query traces to ``per_query.jsonl``."""
        path = self.run_dir / "per_query.jsonl"
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return path
