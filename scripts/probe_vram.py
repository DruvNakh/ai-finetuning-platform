"""Measure real peak VRAM for each training preset at worst-case sequence length.

Runs the REAL training loop (training/train.py) for 2 optimizer steps on synthetic
examples that are exactly `length` tokens long, so every sequence is as large as
the limit allows. Random token ids are fine: only memory and speed are measured.

Usage:
    python scripts/probe_vram.py
    python scripts/probe_vram.py --lengths 256 --presets balanced
    python scripts/probe_vram.py --checkpointing off
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from config import DEFAULT_MODEL_KEY, MODELS, PRESETS, TrainingSettings  # noqa: E402
from training.preprocess import IGNORE_INDEX, TokenizedExample  # noqa: E402
from training.train import TrainingHistory, apply_lora, train_lora  # noqa: E402
from utils.gpu_utils import CudaUnavailableError, release_gpu, require_cuda, to_gib  # noqa: E402
from utils.model_utils import load_base_model, load_tokenizer  # noqa: E402

PROBE_OPTIMIZER_STEPS = 2
PROMPT_TOKENS = 32
TOKEN_ID_RANGE = (1000, 50000)
SAFETY_MARGIN_GIB = 0.4   # headroom kept for Windows and other apps


@dataclass
class ProbeRow:
    preset: str
    length: int
    checkpointing: bool
    status: str                          # OK, TIGHT or OOM
    peak_allocated_gib: Optional[float] = None
    peak_reserved_gib: Optional[float] = None
    headroom_gib: Optional[float] = None
    seconds_per_micro_step: Optional[float] = None


def make_synthetic_examples(count: int, length: int, seed: int = 0) -> list[TokenizedExample]:
    """Examples with exactly `length` tokens, the worst case for memory."""
    rng = random.Random(seed)
    examples = []
    for _ in range(count):
        ids = [rng.randrange(*TOKEN_ID_RANGE) for _ in range(length)]
        labels = [IGNORE_INDEX] * PROMPT_TOKENS + ids[PROMPT_TOKENS:]
        examples.append(TokenizedExample(
            input_ids=ids, labels=labels, prompt_length=PROMPT_TOKENS,
            full_length=length, truncated=False,
        ))
    return examples


def _train_probe(hf_id: str, settings: TrainingSettings, examples, pad_token_id: int) -> TrainingHistory:
    """Load, wrap and train. Model references die when this function returns."""
    model = load_base_model(hf_id, gradient_checkpointing=settings.gradient_checkpointing)
    model = apply_lora(model, settings)
    return train_lora(model, examples, None, settings, pad_token_id)


def probe_one(hf_id: str, preset_key: str, length: int, checkpointing: bool,
              pad_token_id: int, free_gib: float) -> ProbeRow:
    """Run one configuration and classify it against the free VRAM."""
    settings = replace(PRESETS[preset_key].settings, max_length=length, epochs=1,
                       gradient_checkpointing=checkpointing)
    count = settings.batch_size * settings.grad_accum * PROBE_OPTIMIZER_STEPS
    examples = make_synthetic_examples(count, length)
    history: Optional[TrainingHistory] = None
    try:
        history = _train_probe(hf_id, settings, examples, pad_token_id)
    except torch.cuda.OutOfMemoryError:
        history = None   # recorded as status OOM below (an expected outcome of probing)
    release_gpu()

    if history is None:
        return ProbeRow(preset_key, length, checkpointing, "OOM")
    reserved = to_gib(history.peak_reserved_bytes)
    headroom = free_gib - reserved
    return ProbeRow(
        preset=preset_key, length=length, checkpointing=checkpointing,
        status="OK" if headroom >= SAFETY_MARGIN_GIB else "TIGHT",
        peak_allocated_gib=to_gib(history.peak_allocated_bytes),
        peak_reserved_gib=reserved, headroom_gib=headroom,
        seconds_per_micro_step=history.elapsed_seconds / history.micro_steps,
    )


def format_row(row: ProbeRow) -> str:
    head = f"{row.preset:<9} len {row.length:>4}  memory-saver {'on ' if row.checkpointing else 'off'}  {row.status:<5}"
    if row.status == "OOM":
        return head + "  ran out of memory"
    return (f"{head}  peak {row.peak_allocated_gib:.2f} GiB  reserved {row.peak_reserved_gib:.2f} GiB  "
            f"headroom {row.headroom_gib:+.2f} GiB  {row.seconds_per_micro_step:.2f} s/micro-step")


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe peak VRAM per preset")
    parser.add_argument("--model", default=DEFAULT_MODEL_KEY, choices=list(MODELS))
    parser.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 512])
    parser.add_argument("--checkpointing", choices=("off", "on", "both"), default="both")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        gpu_name = require_cuda()
    except CudaUnavailableError as exc:
        print(f"[FAIL] {exc}")
        return 1

    spec = MODELS[args.model]
    pad_token_id = load_tokenizer(spec.hf_id).pad_token_id
    free_gib = to_gib(torch.cuda.mem_get_info()[0])
    modes = {"off": [False], "on": [True], "both": [False, True]}[args.checkpointing]

    print(f"GPU: {gpu_name} | free VRAM before probing: {free_gib:.2f} GiB | "
          f"safety margin: {SAFETY_MARGIN_GIB:.1f} GiB")
    print(f"Real training loop, {PROBE_OPTIMIZER_STEPS} optimizer steps per row, "
          "sequences filled to the full length.")
    print("s/micro-step includes first-step GPU warm-up, so it slightly overstates the speed.\n")

    rows: list[ProbeRow] = []
    for preset_key in args.presets:
        for length in args.lengths:
            for checkpointing in modes:
                row = probe_one(spec.hf_id, preset_key, length, checkpointing, pad_token_id, free_gib)
                rows.append(row)
                print(format_row(row), flush=True)

    counts = {status: sum(1 for r in rows if r.status == status) for status in ("OK", "TIGHT", "OOM")}
    print(f"\nSummary: {counts['OK']} OK, {counts['TIGHT']} TIGHT, {counts['OOM']} out of memory")
    print("OK = at least the safety margin free. TIGHT = fits, but little room to spare.")
    return 0


if __name__ == "__main__":
    sys.exit(main())