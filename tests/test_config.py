"""Tests for config.py (presets and settings validation)."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL_KEY, MODELS, PRESETS, TrainingSettings, get_preset  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_all_presets_are_valid(self):
        self.assertEqual(set(PRESETS), {"fast", "balanced", "quality"})
        for preset in PRESETS.values():
            self.assertIsInstance(preset.settings, TrainingSettings)
            self.assertGreaterEqual(preset.settings.effective_batch_size, 1)

    def test_presets_get_heavier(self):
        fast, balanced, quality = (PRESETS[k].settings for k in ("fast", "balanced", "quality"))
        self.assertLessEqual(fast.epochs, balanced.epochs)
        self.assertLessEqual(balanced.epochs, quality.epochs)
        self.assertLessEqual(balanced.lora_rank, quality.lora_rank)
        self.assertLess(len(balanced.target_modules), len(quality.target_modules))

    def test_invalid_settings_rejected(self):
        base = PRESETS["balanced"].settings
        for field, bad in (("lora_rank", 0), ("epochs", 99), ("learning_rate", 0.0),
                           ("learning_rate", 1.0), ("lora_dropout", 0.9), ("max_length", 10),
                           ("batch_size", True), ("target_modules", ())):
            with self.subTest(field=field, value=bad):
                with self.assertRaises(ValueError):
                    replace(base, **{field: bad})
        self.assertEqual(replace(base, epochs=3).epochs, 3)

    def test_unknown_preset(self):
        with self.assertRaisesRegex(KeyError, "Unknown training mode"):
            get_preset("turbo")

    def test_default_model_registered(self):
        self.assertIn(DEFAULT_MODEL_KEY, MODELS)
        self.assertTrue(MODELS[DEFAULT_MODEL_KEY].verified_locally)


if __name__ == "__main__":
    unittest.main()