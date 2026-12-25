"""Tests for the error handling of training/train.py run_training().

These simulate failures with mocks, so they check the handler logic, not a real
GPU out-of-memory.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL_KEY, MODELS, TrainingSettings  # noqa: E402
from training.train import TrainingError, run_training  # noqa: E402
from utils.gpu_utils import CudaUnavailableError, require_cuda  # noqa: E402

SPEC = MODELS[DEFAULT_MODEL_KEY]
PREPARED = SimpleNamespace(max_length=256)


class RunTrainingErrorTests(unittest.TestCase):
    def test_out_of_memory_becomes_friendly_error(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("training.train.require_cuda"), \
                mock.patch("training.train.release_gpu") as release, \
                mock.patch("training.train._train_and_save",
                           side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory")):
            with self.assertRaisesRegex(TrainingError, "out of memory"):
                run_training(SPEC, PREPARED, TrainingSettings(), "x", 0, adapters_dir=Path(tmp))
            release.assert_called_once()
            self.assertFalse((Path(tmp) / "x").exists())

    def test_existing_adapter_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("training.train.require_cuda"):
            (Path(tmp) / "x").mkdir()
            with self.assertRaisesRegex(TrainingError, "already exists"):
                run_training(SPEC, PREPARED, TrainingSettings(), "x", 0, adapters_dir=Path(tmp))

    def test_mismatched_max_length_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("training.train.require_cuda"):
            with self.assertRaisesRegex(TrainingError, "Prepare the data again"):
                run_training(SPEC, SimpleNamespace(max_length=128), TrainingSettings(), "x", 0,
                             adapters_dir=Path(tmp))

    def test_cuda_unavailable_is_reported(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(CudaUnavailableError, "does not fall back"):
                require_cuda()
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(CudaUnavailableError):
                    run_training(SPEC, PREPARED, TrainingSettings(), "x", 0, adapters_dir=Path(tmp))


if __name__ == "__main__":
    unittest.main()