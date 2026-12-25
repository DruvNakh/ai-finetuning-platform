"""Read-only access to trained adapters on disk.

Used by the Dashboard now, and by the Evaluate and Chat pages later. No Streamlit
and no torch. Everything shown comes from files written by real training and
evaluation runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from config import ADAPTERS_DIR

REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors")


class AdapterStoreError(ValueError):
    """A record on disk is unreadable. The message is written for end users."""


@dataclass(frozen=True)
class AdapterSummary:
    """One adapter folder. Fields are None when the training record is missing."""

    name: str
    path: Path
    ready: bool                      # both adapter files are present
    problem: Optional[str]           # what is wrong, if anything
    model_key: Optional[str]
    preset: Optional[str]
    dataset: Optional[str]
    trained_utc: Optional[str]
    train_examples: Optional[int]
    test_examples: Optional[int]
    val_loss_before: Optional[float]
    val_loss_after: Optional[float]
    training_seconds: Optional[float]
    evaluated: bool


def _dig(node: Any, *path: str) -> Any:
    """Follow nested dictionary keys; None if any step is missing."""
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _summarize(folder: Path) -> AdapterSummary:
    missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
    problem: Optional[str] = f"missing files: {', '.join(missing)}" if missing else None

    info: Optional[dict] = None
    info_path = folder / "training_info.json"
    if not info_path.is_file():
        problem = problem or "no training record (training_info.json)"
    else:
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problem = problem or f"training_info.json is damaged ({exc.msg})"

    return AdapterSummary(
        name=folder.name,
        path=folder,
        ready=not missing,
        problem=problem,
        model_key=_dig(info, "model_key"),
        preset=_dig(info, "preset"),
        dataset=_dig(info, "dataset"),
        trained_utc=_dig(info, "finished_utc"),
        train_examples=_dig(info, "data", "train_examples"),
        test_examples=_dig(info, "data", "test_examples"),
        val_loss_before=_dig(info, "results", "val_loss_before"),
        val_loss_after=_dig(info, "results", "val_loss_after"),
        training_seconds=_dig(info, "results", "training_seconds"),
        evaluated=(folder / "evaluation.json").is_file(),
    )


def _adapter_folders(adapters_dir: Path) -> list[Path]:
    """Adapter folders, ignoring scratch folders whose name starts with '_'."""
    if not adapters_dir.is_dir():
        return []
    return sorted(p for p in adapters_dir.iterdir() if p.is_dir() and not p.name.startswith("_"))


def list_adapters(adapters_dir: Path = ADAPTERS_DIR) -> list[AdapterSummary]:
    """All adapters, newest first."""
    summaries = [_summarize(folder) for folder in _adapter_folders(adapters_dir)]
    return sorted(summaries, key=lambda s: s.trained_utc or "", reverse=True)


def load_evaluation(name: str, adapters_dir: Path = ADAPTERS_DIR) -> Optional[dict]:
    """Return an adapter's evaluation.json, or None if it was never evaluated."""
    path = adapters_dir / name / "evaluation.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AdapterStoreError(f"The evaluation record of adapter '{name}' is damaged ({exc.msg}).") from exc


def latest_evaluation(adapters_dir: Path = ADAPTERS_DIR) -> Optional[dict]:
    """The most recent evaluation across all adapters, or None if there is none."""
    found = [e for folder in _adapter_folders(adapters_dir)
             if (e := load_evaluation(folder.name, adapters_dir)) is not None]
    return max(found, key=lambda e: e.get("evaluated_utc", ""), default=None)