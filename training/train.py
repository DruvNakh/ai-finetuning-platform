"""LoRA training core: model wrapping, the training loop and adapter saving.

No Streamlit code. The UI and the command-line scripts both call run_training()
and receive progress through a callback.

Flow of run_training():
    load fp16 base model -> apply LoRA -> validation loss (before) -> train
    -> validation loss after every epoch -> save adapter + training_info.json
"""

from __future__ import annotations

import json
import math
import random
import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model
from torch.optim.lr_scheduler import LambdaLR

from config import ADAPTERS_DIR, SPLIT_SEED, ModelSpec, TrainingSettings
from training.preprocess import IGNORE_INDEX, PreparedData, TokenizedExample, collate
from utils.gpu_utils import release_gpu, require_cuda, to_gib
from utils.model_utils import load_base_model

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
EVAL_BATCH_SIZE = 2          # small on purpose: the output logits are large (152k vocabulary)
WARMUP_FRACTION = 0.1
MAX_GRAD_NORM = 1.0
GRAD_SCALER_INIT = 1024.0    # lower than PyTorch's 65536 so fewer early steps are skipped
REQUIRED_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


class TrainingError(RuntimeError):
    """A training problem with a message written for end users."""


# ----------------------------------------------------------------------------
# Progress reporting (UI-ready)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainingProgress:
    """One progress update. event is 'started', 'step', 'epoch_end' or 'finished'."""

    event: str
    epoch: int
    total_epochs: int
    step: int                 # optimizer steps completed
    total_steps: int
    train_loss: Optional[float]   # mean loss of the latest optimizer step
    val_loss: Optional[float]     # set on 'epoch_end' and 'finished'
    learning_rate: float
    elapsed_seconds: float
    gpu_allocated_gib: float
    gpu_peak_gib: float

    @property
    def percent(self) -> float:
        """Progress through the planned optimizer steps."""
        return 100.0 * self.step / self.total_steps if self.total_steps else 0.0


ProgressCallback = Callable[[TrainingProgress], None]


@dataclass
class TrainingHistory:
    """Everything measured during the training loop."""

    step_losses: list[float] = field(default_factory=list)       # one per optimizer step
    step_learning_rates: list[float] = field(default_factory=list)
    epoch_val_losses: list[float] = field(default_factory=list)  # one per epoch
    total_steps: int = 0
    micro_steps: int = 0
    skipped_steps: int = 0      # optimizer steps skipped by fp16 loss scaling (overflow)
    elapsed_seconds: float = 0.0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0


@dataclass
class TrainingResult:
    """What run_training() returns."""

    adapter_name: str
    adapter_dir: Path
    history: TrainingHistory
    val_loss_before: float
    val_loss_after: float
    trainable_params: int
    total_params: int
    info: dict          # exactly what was written to training_info.json


# ----------------------------------------------------------------------------
# Small pure helpers (unit-tested)
# ----------------------------------------------------------------------------
def plan_steps(num_examples: int, settings: TrainingSettings) -> tuple[int, int]:
    """Return (optimizer_steps_per_epoch, total_optimizer_steps)."""
    micro_batches = math.ceil(num_examples / settings.batch_size)
    per_epoch = math.ceil(micro_batches / settings.grad_accum)
    return per_epoch, per_epoch * settings.epochs


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate multiplier for a 0-based optimizer step: linear warmup, then linear decay."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_span = max(total_steps - warmup_steps, 1)
    return max(0.0, (total_steps - step) / decay_span)


def safe_adapter_name(name: str) -> str:
    """Turn a user-typed name into a safe folder name (letters, digits, _ and -)."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    if not cleaned:
        raise TrainingError("Please give the adapter a name using letters or numbers.")
    return cleaned


def out_of_memory_message(settings: TrainingSettings) -> str:
    """Plain-English advice for a CUDA out-of-memory error, based on the settings used."""
    tips: list[str] = []
    if not settings.gradient_checkpointing:
        tips.append("turn on 'Memory saver' in Advanced Settings")
    if settings.max_length > 128:
        tips.append(f"lower the maximum length (currently {settings.max_length} tokens)")
    if settings.batch_size > 1:
        tips.append("use a batch size of 1")
    if settings.lora_rank > 4:
        tips.append("use a smaller LoRA rank")
    if len(settings.target_modules) > 4:
        tips.append("choose Fast or Balanced mode, which adapt fewer layers")
    tips.append("close other programs that use the GPU (browsers, games, video)")
    return (
        "The GPU ran out of memory (CUDA out of memory) while training. "
        f"Try one of these: {'; '.join(tips)}. No adapter was saved."
    )


# ----------------------------------------------------------------------------
# LoRA setup and loss
# ----------------------------------------------------------------------------
def apply_lora(model, settings: TrainingSettings):
    """Wrap the frozen base model with LoRA adapters (adapter weights are fp32)."""
    config = LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=list(settings.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def count_parameters(model) -> tuple[int, int]:
    """Return (trainable_parameters, total_parameters)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _forward_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """One forward pass under fp16 autocast; returns the mean loss of the batch."""
    with torch.autocast("cuda", dtype=torch.float16):
        return model(**batch).loss


@torch.no_grad()
def compute_loss(
    model,
    examples: Sequence[TokenizedExample],
    pad_token_id: int,
    batch_size: int = EVAL_BATCH_SIZE,
) -> float:
    """Token-weighted mean loss over answer tokens (lower is better).

    Also used by the evaluation step, so validation and test numbers are computed
    the same way.
    """
    if not examples:
        raise ValueError("Cannot compute a loss without examples.")
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(examples), batch_size):
        batch = collate(examples[start:start + batch_size], pad_token_id, "cuda")
        answer_tokens = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())
        if answer_tokens == 0:
            continue
        total_loss += _forward_loss(model, batch).item() * answer_tokens
        total_tokens += answer_tokens
    model.train(was_training)
    if total_tokens == 0:
        raise ValueError("The examples contain no answer tokens to measure.")
    return total_loss / total_tokens


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------
def train_lora(
    model,
    train_examples: Sequence[TokenizedExample],
    val_examples: Optional[Sequence[TokenizedExample]],
    settings: TrainingSettings,
    pad_token_id: int,
    on_progress: Optional[ProgressCallback] = None,
    seed: int = SPLIT_SEED,
) -> TrainingHistory:
    """Train the LoRA weights of an already-wrapped model. Returns real measurements."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainingError("The model has no trainable LoRA parameters.")
    if not train_examples:
        raise TrainingError("There are no training examples.")

    _, total_steps = plan_steps(len(train_examples), settings)
    warmup_steps = max(1, int(WARMUP_FRACTION * total_steps))
    optimizer = torch.optim.AdamW(trainable, lr=settings.learning_rate, weight_decay=0.0)
    scheduler = LambdaLR(optimizer, lambda s: lr_factor(s, warmup_steps, total_steps))
    scaler = torch.amp.GradScaler("cuda", init_scale=GRAD_SCALER_INIT)
    rng = random.Random(seed)
    history = TrainingHistory(total_steps=total_steps)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    start = time.perf_counter()

    def emit(event: str, epoch: int, step: int, train_loss=None, val_loss=None, lr=0.0) -> None:
        if on_progress is None:
            return
        on_progress(TrainingProgress(
            event=event, epoch=epoch, total_epochs=settings.epochs,
            step=step, total_steps=total_steps,
            train_loss=train_loss, val_loss=val_loss, learning_rate=lr,
            elapsed_seconds=time.perf_counter() - start,
            gpu_allocated_gib=to_gib(torch.cuda.memory_allocated()),
            gpu_peak_gib=to_gib(torch.cuda.max_memory_allocated()),
        ))

    emit("started", 0, 0)
    step, lr, epoch = 0, 0.0, 0
    with warnings.catch_warnings():
        # If fp16 loss scaling skips the very first step, PyTorch warns about the scheduler.
        # Skipped steps are counted in history.skipped_steps instead.
        warnings.filterwarnings("ignore", message="Detected call of")
        for epoch in range(1, settings.epochs + 1):
            order = list(range(len(train_examples)))
            rng.shuffle(order)
            batches = [order[i:i + settings.batch_size]
                       for i in range(0, len(order), settings.batch_size)]

            for first in range(0, len(batches), settings.grad_accum):
                group = batches[first:first + settings.grad_accum]
                micro_losses: list[float] = []
                for indices in group:
                    batch = collate([train_examples[i] for i in indices], pad_token_id, "cuda")
                    loss = _forward_loss(model, batch)
                    value = loss.item()
                    if not math.isfinite(value):
                        raise TrainingError(
                            "The training loss became invalid (NaN or infinity). "
                            "Try a lower learning rate in Advanced Settings, or use Fast mode."
                        )
                    scaler.scale(loss / len(group)).backward()
                    micro_losses.append(value)
                history.micro_steps += len(group)

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale_before:
                    history.skipped_steps += 1   # gradients overflowed in fp16; step skipped
                optimizer.zero_grad(set_to_none=True)

                lr = optimizer.param_groups[0]["lr"]   # the rate used for this update
                scheduler.step()
                step += 1
                mean_loss = sum(micro_losses) / len(micro_losses)
                history.step_losses.append(mean_loss)
                history.step_learning_rates.append(lr)
                emit("step", epoch, step, train_loss=mean_loss, lr=lr)

            val_loss = None
            if val_examples:
                val_loss = compute_loss(model, val_examples, pad_token_id)
                history.epoch_val_losses.append(val_loss)
            emit("epoch_end", epoch, step, train_loss=history.step_losses[-1],
                 val_loss=val_loss, lr=lr)

    history.elapsed_seconds = time.perf_counter() - start
    history.peak_allocated_bytes = torch.cuda.max_memory_allocated()
    history.peak_reserved_bytes = torch.cuda.max_memory_reserved()
    emit("finished", settings.epochs, step, train_loss=history.step_losses[-1],
         val_loss=history.epoch_val_losses[-1] if history.epoch_val_losses else None, lr=lr)
    return history


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def _mean_edge(values: Sequence[float], count: int = 5, last: bool = False) -> float:
    """Mean of the first or last `count` values."""
    chosen = values[-count:] if last else values[:count]
    return sum(chosen) / len(chosen)


def _save_adapter(model, adapter_dir: Path) -> None:
    """Write the LoRA adapter and verify that the required files exist."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    missing = [name for name in REQUIRED_ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise TrainingError(f"The adapter was not saved correctly (missing: {', '.join(missing)}).")


def _train_and_save(
    spec: ModelSpec,
    prepared: PreparedData,
    settings: TrainingSettings,
    adapter_name: str,
    adapter_dir: Path,
    pad_token_id: int,
    preset_key: Optional[str],
    dataset_name: str,
    on_progress: Optional[ProgressCallback],
    seed: int,
) -> TrainingResult:
    """Everything that touches the model. Its locals are freed when it returns."""
    started = datetime.now(timezone.utc)
    torch.manual_seed(seed)

    model = load_base_model(spec.hf_id, gradient_checkpointing=settings.gradient_checkpointing)
    model = apply_lora(model, settings)
    trainable_params, total_params = count_parameters(model)

    val_before = compute_loss(model, prepared.test_examples, pad_token_id)
    history = train_lora(model, prepared.train_examples, prepared.test_examples,
                         settings, pad_token_id, on_progress, seed)
    val_after = history.epoch_val_losses[-1]

    _save_adapter(model, adapter_dir)
    prepared.test_df.to_csv(adapter_dir / "test_split.csv", index=False, encoding="utf-8")

    info = {
        "adapter_name": adapter_name,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": spec.hf_id,
        "model_key": spec.key,
        "preset": preset_key or "custom",
        "dataset": dataset_name,
        "settings": asdict(settings),
        "data": {
            "train_examples": len(prepared.train_examples),
            "test_examples": len(prepared.test_examples),
            "max_length": prepared.max_length,
            "test_fraction": prepared.test_fraction,
            "split_seed": prepared.seed,
            "train_truncated": prepared.train_stats.truncated,
            "train_answer_tokens": prepared.train_stats.answer_tokens,
        },
        "parameters": {"trainable": trainable_params, "total": total_params},
        "results": {
            "val_loss_before": val_before,
            "val_loss_after": val_after,
            "epoch_val_losses": history.epoch_val_losses,
            "first_train_loss": _mean_edge(history.step_losses),
            "final_train_loss": _mean_edge(history.step_losses, last=True),
            "optimizer_steps": history.total_steps,
            "micro_steps": history.micro_steps,
            "skipped_optimizer_steps": history.skipped_steps,
            "training_seconds": history.elapsed_seconds,
            "peak_vram_allocated_gib": to_gib(history.peak_allocated_bytes),
            "peak_vram_reserved_gib": to_gib(history.peak_reserved_bytes),
        },
        "history": {
            "step_losses": history.step_losses,
            "step_learning_rates": history.step_learning_rates,
        },
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
    }
    (adapter_dir / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return TrainingResult(
        adapter_name=adapter_name, adapter_dir=adapter_dir, history=history,
        val_loss_before=val_before, val_loss_after=val_after,
        trainable_params=trainable_params, total_params=total_params, info=info,
    )


def run_training(
    spec: ModelSpec,
    prepared: PreparedData,
    settings: TrainingSettings,
    adapter_name: str,
    pad_token_id: int,
    preset_key: Optional[str] = None,
    dataset_name: str = "dataset",
    on_progress: Optional[ProgressCallback] = None,
    overwrite: bool = False,
    adapters_dir: Path = ADAPTERS_DIR,
    seed: int = SPLIT_SEED,
) -> TrainingResult:
    """Fine-tune a LoRA adapter on prepared data and save it to adapters/<name>/.

    Raises TrainingError (friendly message) for out-of-memory and bad setups, and
    CudaUnavailableError if no GPU is usable. The GPU is released afterwards.
    """
    name = safe_adapter_name(adapter_name)
    adapter_dir = adapters_dir / name
    if prepared.max_length != settings.max_length:
        raise TrainingError(
            f"The data was prepared with a maximum length of {prepared.max_length} tokens "
            f"but the settings say {settings.max_length}. Prepare the data again."
        )
    if adapter_dir.exists() and not overwrite:
        raise TrainingError(
            f"An adapter named '{name}' already exists. Choose a different name "
            "or allow it to be overwritten."
        )
    require_cuda()

    failure: Optional[TrainingError] = None
    try:
        return _train_and_save(spec, prepared, settings, name, adapter_dir, pad_token_id,
                               preset_key, dataset_name, on_progress, seed)
    except torch.cuda.OutOfMemoryError:
        # Handled below, after this block ends, so the failed frames can be freed first.
        failure = TrainingError(out_of_memory_message(settings))
    finally:
        release_gpu()
    raise failure