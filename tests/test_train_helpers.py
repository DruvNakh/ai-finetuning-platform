"""Tests for the pure helpers in training/train.py (no GPU needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import TrainingSettings  # noqa: E402
from training.train import (  # noqa: E402
    TrainingError,
    lr_factor,
    out_of_memory_message,
    plan_steps,
    safe_adapter_name,
)


class TrainHelperTests(unittest.TestCase):
    def test_plan_steps(self):
        settings = TrainingSettings(epochs=2, grad_accum=4)
        self.assertEqual(plan_steps(96, settings), (24, 48))
        self.assertEqual(plan_steps(10, settings), (3, 6))       # groups of 4, 4, 2
        two_per_batch = TrainingSettings(epochs=1, batch_size=2, grad_accum=2)
        self.assertEqual(plan_steps(10, two_per_batch), (3, 3))  # 5 batches -> 2, 2, 1
        self.assertEqual(plan_steps(1, TrainingSettings(epochs=3)), (1, 3))

    def test_lr_schedule_shape(self):
        total, warmup = 20, 2
        factors = [lr_factor(s, warmup, total) for s in range(total)]
        self.assertAlmostEqual(factors[0], 0.5)
        self.assertAlmostEqual(factors[1], 1.0)
        self.assertAlmostEqual(max(factors), 1.0)
        self.assertTrue(all(0 < f <= 1 for f in factors))
        self.assertTrue(all(a >= b for a, b in zip(factors[1:], factors[2:])))
        self.assertEqual(lr_factor(0, 1, 1), 1.0)  # a one-step run still trains

    def test_safe_adapter_name(self):
        self.assertEqual(safe_adapter_name("My Farm Model!"), "My_Farm_Model")
        self.assertEqual(safe_adapter_name("agri-2024_v1"), "agri-2024_v1")
        for bad in ("", "   ", "!!!", "../.."):
            with self.subTest(name=bad):
                with self.assertRaises(TrainingError):
                    safe_adapter_name(bad)

    def test_out_of_memory_message(self):
        message = out_of_memory_message(TrainingSettings(max_length=512, lora_rank=16))
        self.assertIn("out of memory", message.lower())
        self.assertIn("512", message)
        self.assertIn("Memory saver", message)
        already_safe = out_of_memory_message(
            TrainingSettings(max_length=128, lora_rank=4, gradient_checkpointing=True)
        )
        self.assertNotIn("Memory saver", already_safe)
        self.assertNotIn("maximum length", already_safe)


if __name__ == "__main__":
    unittest.main()