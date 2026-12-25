"""Tests for the pure metric helpers and input checks in training/evaluate.py (no GPU work)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from training.evaluate import (  # noqa: E402
    LABEL_LOW,
    LABEL_PARTIAL,
    LABEL_STRONG,
    EvaluationError,
    evaluate_adapter,
    overlap_f1,
    overlap_label,
    percent_change,
    word_tokens,
)


class OverlapMetricTests(unittest.TestCase):
    def test_word_tokens(self):
        self.assertEqual(word_tokens("Drip-irrigation, 2x!"), ["drip", "irrigation", "2x"])

    def test_overlap_f1_values(self):
        self.assertEqual(overlap_f1("Compost is organic matter.", "compost is organic matter"), 1.0)
        self.assertEqual(overlap_f1("alpha beta", "gamma delta"), 0.0)
        self.assertEqual(overlap_f1("", "something"), 0.0)
        self.assertEqual(overlap_f1("something", ""), 0.0)
        self.assertAlmostEqual(overlap_f1("the cat sat", "the cat"), 0.8)

    def test_repeated_words_are_counted_once_per_occurrence(self):
        self.assertAlmostEqual(overlap_f1("water water water", "water"), 0.5)

    def test_label_thresholds(self):
        self.assertEqual(overlap_label(0.40), LABEL_STRONG)
        self.assertEqual(overlap_label(0.39), LABEL_PARTIAL)
        self.assertEqual(overlap_label(0.20), LABEL_PARTIAL)
        self.assertEqual(overlap_label(0.19), LABEL_LOW)
        self.assertEqual(overlap_label(0.0), LABEL_LOW)

    def test_percent_change(self):
        self.assertEqual(percent_change(2.0, 1.5), -25.0)
        self.assertEqual(percent_change(2.0, 3.0), 50.0)
        with self.assertRaises(ValueError):
            percent_change(0.0, 1.0)


class EvaluationInputTests(unittest.TestCase):
    def test_invalid_settings(self):
        with self.assertRaisesRegex(EvaluationError, "at least 1"):
            evaluate_adapter("x", num_generate=0)
        with self.assertRaisesRegex(EvaluationError, "at least 8"):
            evaluate_adapter("x", max_new_tokens=2)

    def test_missing_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(EvaluationError, "No adapter named"):
                evaluate_adapter("nope", adapters_dir=Path(tmp))

    def test_adapter_without_training_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x").mkdir()
            with self.assertRaisesRegex(EvaluationError, "training record"):
                evaluate_adapter("x", adapters_dir=Path(tmp))

    def test_unknown_model_key(self):
        info = {"model_key": "other-model", "data": {"max_length": 256},
                "results": {"val_loss_before": 1.0, "val_loss_after": 0.9}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "x"
            folder.mkdir()
            (folder / "training_info.json").write_text(json.dumps(info), encoding="utf-8")
            (folder / "test_split.csv").write_text("instruction,response\nQ?,A.\n", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "does not offer"):
                evaluate_adapter("x", adapters_dir=Path(tmp))


if __name__ == "__main__":
    unittest.main()