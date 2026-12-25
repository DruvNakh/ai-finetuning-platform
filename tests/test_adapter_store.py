"""Tests for utils/adapter_store.py (temporary folders; no GPU, no Streamlit)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.adapter_store import AdapterStoreError, latest_evaluation, list_adapters, load_evaluation  # noqa: E402


def make_adapter(root: Path, name: str, finished: str = "2026-09-30T10:00:00+00:00",
                 evaluated_utc: str | None = None, files: bool = True, record: bool = True) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    if files:
        (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
        (folder / "adapter_model.safetensors").write_bytes(b"x")
    if record:
        info = {"model_key": "qwen2.5-0.5b", "preset": "balanced", "dataset": "d.csv", "finished_utc": finished,
                "data": {"train_examples": 96, "test_examples": 24},
                "results": {"val_loss_before": 2.4, "val_loss_after": 2.0, "training_seconds": 149.0}}
        (folder / "training_info.json").write_text(json.dumps(info), encoding="utf-8")
    if evaluated_utc:
        (folder / "evaluation.json").write_text(
            json.dumps({"adapter_name": name, "evaluated_utc": evaluated_utc}), encoding="utf-8")
    return folder


class AdapterStoreTests(unittest.TestCase):
    def test_lists_valid_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_adapter(Path(tmp), "farm", evaluated_utc="2026-09-30T11:00:00+00:00")
            (adapter,) = list_adapters(Path(tmp))
        self.assertEqual((adapter.name, adapter.preset, adapter.train_examples, adapter.test_examples),
                         ("farm", "balanced", 96, 24))
        self.assertEqual((adapter.val_loss_before, adapter.val_loss_after), (2.4, 2.0))
        self.assertTrue(adapter.ready and adapter.evaluated)
        self.assertIsNone(adapter.problem)

    def test_missing_folder_gives_empty_list(self):
        self.assertEqual(list_adapters(Path("does_not_exist_anywhere")), [])

    def test_scratch_folders_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_adapter(Path(tmp), "_smoke_test", record=False)
            make_adapter(Path(tmp), "real")
            self.assertEqual([a.name for a in list_adapters(Path(tmp))], ["real"])

    def test_missing_files_and_record_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_adapter(Path(tmp), "broken", files=False)
            make_adapter(Path(tmp), "norecord", record=False)
            found = {a.name: a for a in list_adapters(Path(tmp))}
        self.assertFalse(found["broken"].ready)
        self.assertIn("missing files", found["broken"].problem)
        self.assertTrue(found["norecord"].ready)
        self.assertIn("no training record", found["norecord"].problem)

    def test_damaged_training_record_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_adapter(Path(tmp), "damaged")
            (folder / "training_info.json").write_text("{oops", encoding="utf-8")
            (adapter,) = list_adapters(Path(tmp))
        self.assertIn("damaged", adapter.problem)
        self.assertIsNone(adapter.val_loss_after)

    def test_newest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_adapter(Path(tmp), "old", finished="2026-01-01T00:00:00+00:00")
            make_adapter(Path(tmp), "new", finished="2026-09-01T00:00:00+00:00")
            self.assertEqual([a.name for a in list_adapters(Path(tmp))], ["new", "old"])

    def test_latest_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(latest_evaluation(root))
            make_adapter(root, "a", evaluated_utc="2026-09-01T00:00:00+00:00")
            make_adapter(root, "b", evaluated_utc="2026-09-02T00:00:00+00:00")
            make_adapter(root, "c")
            self.assertEqual(latest_evaluation(root)["adapter_name"], "b")
            self.assertIsNone(load_evaluation("c", root))
            (root / "b" / "evaluation.json").write_text("{oops", encoding="utf-8")
            with self.assertRaisesRegex(AdapterStoreError, "damaged"):
                latest_evaluation(root)


if __name__ == "__main__":
    unittest.main()