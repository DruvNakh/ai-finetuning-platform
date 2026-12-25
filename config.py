"""Central configuration: project paths, model registry and training presets.

Everything the UI needs to translate friendly choices ("Balanced") into real
training parameters lives here, so the end user never edits ML settings by hand.

NOTE: the preset numbers are DRAFTS chosen to be conservative for a GTX 1650
(about 3.2 GiB usable). They are confirmed or adjusted from measured peak VRAM
in Milestone 6.

NOTE: the preset numbers were checked with scripts/probe_vram.py on a GTX 1650
(about 3.2 GiB usable). At 256 tokens every preset peaks at 2.07 GiB allocated
or less without the memory saver. At 512 tokens they need the memory saver.

"""



from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths (all relative to the project root)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODEL_CACHE_DIR = PROJECT_ROOT / "models"
ADAPTERS_DIR = PROJECT_ROOT / "adapters"

# ----------------------------------------------------------------------------
# Data preparation defaults
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = "You are a helpful assistant."
SPLIT_SEED = 42
DEFAULT_TEST_FRACTION = 0.2

# ----------------------------------------------------------------------------
# LoRA target layers (Qwen2 / Llama-style module names)
# ----------------------------------------------------------------------------
ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_LINEAR_MODULES = ATTENTION_MODULES + ("gate_proj", "up_proj", "down_proj")


# ----------------------------------------------------------------------------
# Model registry
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """A base model the platform offers."""

    key: str
    display_name: str
    hf_id: str
    description: str
    status: str               # "Recommended" or "Experimental"
    verified_locally: bool    # loaded and LoRA-trained on the target GPU


MODELS: dict[str, ModelSpec] = {
    "qwen2.5-0.5b": ModelSpec(
        key="qwen2.5-0.5b",
        display_name="Qwen2.5-0.5B-Instruct",
        hf_id="Qwen/Qwen2.5-0.5B-Instruct",
        description="Small and fast. Recommended for local training.",
        status="Recommended",
        verified_locally=True,
    ),
}
DEFAULT_MODEL_KEY = "qwen2.5-0.5b"


# ----------------------------------------------------------------------------
# Training settings and presets
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainingSettings:
    """Every training parameter. Invalid values raise ValueError immediately."""

    epochs: int = 2
    learning_rate: float = 2e-4
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    batch_size: int = 1
    grad_accum: int = 4
    max_length: int = 256
    target_modules: tuple[str, ...] = ATTENTION_MODULES
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        whole_number_limits = {
            "epochs": (1, 10),
            "lora_rank": (1, 64),
            "lora_alpha": (1, 128),
            "batch_size": (1, 4),
            "grad_accum": (1, 64),
            "max_length": (64, 1024),
        }
        for name, (low, high) in whole_number_limits.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be a whole number from {low} to {high} (got {value!r}).")
        if not 0 < self.learning_rate <= 1e-2:
            raise ValueError(f"learning_rate must be above 0 and at most 0.01 (got {self.learning_rate!r}).")
        if not 0 <= self.lora_dropout <= 0.5:
            raise ValueError(f"lora_dropout must be from 0 to 0.5 (got {self.lora_dropout!r}).")
        if not self.target_modules:
            raise ValueError("target_modules must not be empty.")

    @property
    def effective_batch_size(self) -> int:
        """Examples seen per optimizer update."""
        return self.batch_size * self.grad_accum


@dataclass(frozen=True)
class TrainingPreset:
    """A beginner-friendly training mode."""

    key: str
    label: str
    description: str
    settings: TrainingSettings


PRESETS: dict[str, TrainingPreset] = {
    "fast": TrainingPreset(
        key="fast",
        label="Fast",
        description="Quickest run. Good for checking that your data works.",
        settings=TrainingSettings(epochs=1, lora_rank=8, lora_alpha=16),
    ),
    "balanced": TrainingPreset(
        key="balanced",
        label="Balanced",
        description="Recommended starting point.",
        settings=TrainingSettings(epochs=2, lora_rank=8, lora_alpha=16),
    ),
    "quality": TrainingPreset(
        key="quality",
        label="Quality",
        description="Slowest. Adapts more of the model, for longer.",
        settings=TrainingSettings(
            epochs=3, lora_rank=16, lora_alpha=32, target_modules=ALL_LINEAR_MODULES
        ),
    ),
}
DEFAULT_PRESET_KEY = "balanced"


def get_preset(key: str) -> TrainingPreset:
    """Look up a preset by key with a helpful error."""
    try:
        return PRESETS[key]
    except KeyError:
        raise KeyError(f"Unknown training mode '{key}'. Choose from: {', '.join(PRESETS)}.") from None