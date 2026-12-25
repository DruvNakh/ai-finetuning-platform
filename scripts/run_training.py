"""Train a LoRA adapter from the command line (the UI-free version of the Train page).

Usage:
    python scripts/run_training.py --preset fast --limit 20 --name tiny_test --overwrite
    python scripts/run_training.py --preset balanced --name agriculture
    python scripts/run_training.py --preset quality --name agri_quality --epochs 3
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL_KEY, DEFAULT_PRESET_KEY, MODELS, PRESETS, SPLIT_SEED, get_preset  # noqa: E402
from training.preprocess import prepare_dataset  # noqa: E402
from training.train import TrainingError, TrainingProgress, run_training  # noqa: E402
from utils.dataset_validator import DatasetError, analyze_dataset, clean_dataset, load_dataset  # noqa: E402
from utils.gpu_utils import CudaUnavailableError, to_gib  # noqa: E402
from utils.model_utils import load_tokenizer  # noqa: E402

MIN_LIMIT = 10


def make_progress_printer():
    """Print about 20 progress lines per run, plus each epoch's validation loss."""
    state = {"every": 1}

    def on_progress(p: TrainingProgress) -> None:
        if p.event == "started":
            state["every"] = max(1, p.total_steps // 20)
            print(f"  {p.total_steps} optimizer steps planned | VRAM after loading: "
                  f"{p.gpu_allocated_gib:.2f} GiB")
        elif p.event == "step" and (p.step % state["every"] == 0 or p.step == p.total_steps):
            print(f"  epoch {p.epoch}/{p.total_epochs}  step {p.step}/{p.total_steps} "
                  f"({p.percent:.0f}%)  loss {p.train_loss:.4f}  lr {p.learning_rate:.2e}  "
                  f"VRAM {p.gpu_allocated_gib:.2f} GiB (peak {p.gpu_peak_gib:.2f})  "
                  f"{p.elapsed_seconds:.0f}s")
        elif p.event == "epoch_end" and p.val_loss is not None:
            print(f"  -- end of epoch {p.epoch}: validation loss {p.val_loss:.4f}")

    return on_progress


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a LoRA adapter")
    parser.add_argument("path", type=Path, nargs="?", default=PROJECT_ROOT / "data" / "sample_agriculture.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL_KEY, choices=list(MODELS))
    parser.add_argument("--preset", default=DEFAULT_PRESET_KEY, choices=list(PRESETS))
    parser.add_argument("--name", default="agriculture", help="adapter name (folder under adapters/)")
    parser.add_argument("--limit", type=int, help=f"use only N random rows (minimum {MIN_LIMIT}); for tiny test runs")
    parser.add_argument("--epochs", type=int, help="override the preset's epochs")
    parser.add_argument("--max-len", type=int, help="override the maximum sequence length")
    parser.add_argument("--grad-ckpt", action="store_true", help="memory saver: lower VRAM, slower")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing adapter with this name")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not args.path.is_file():
        print(f"[FAIL] File not found: {args.path}")
        return 1

    overrides: dict = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.max_len is not None:
        overrides["max_length"] = args.max_len
    if args.grad_ckpt:
        overrides["gradient_checkpointing"] = True

    spec = MODELS[args.model]
    try:
        settings = replace(get_preset(args.preset).settings, **overrides)
        loaded = load_dataset(args.path.read_bytes(), args.path.name)
        report = analyze_dataset(loaded)
        if not report.is_usable:
            print(report.to_text())
            return 1
        cleaned, summary = clean_dataset(loaded.df)
        if args.limit is not None:
            if args.limit < MIN_LIMIT:
                print(f"[FAIL] --limit must be at least {MIN_LIMIT}.")
                return 1
            cleaned = cleaned.sample(n=min(args.limit, len(cleaned)), random_state=SPLIT_SEED).reset_index(drop=True)

        tokenizer = load_tokenizer(spec.hf_id)
        prepared = prepare_dataset(cleaned, tokenizer, settings.max_length)

        print(f"Dataset : {args.path.name} ({summary.original_records} rows, using {len(cleaned)})")
        print(f"Split   : {len(prepared.train_examples)} train / {len(prepared.test_examples)} test")
        print(f"Model   : {spec.hf_id}")
        print(f"Mode    : {args.preset} -> {settings}")
        print(f"Adapter : adapters/{args.name}\n")

        result = run_training(
            spec=spec, prepared=prepared, settings=settings, adapter_name=args.name,
            pad_token_id=tokenizer.pad_token_id, preset_key=args.preset,
            dataset_name=args.path.name, on_progress=make_progress_printer(),
            overwrite=args.overwrite,
        )
    except (DatasetError, TrainingError, CudaUnavailableError, ValueError) as exc:
        print(f"\n[FAIL] {exc}")
        return 1

    h, res = result.history, result.info["results"]
    change = 100 * (result.val_loss_after - result.val_loss_before) / result.val_loss_before
    print("\n" + "=" * 64)
    print("Training finished")
    print("=" * 64)
    print(f"Optimizer steps        : {h.total_steps} ({h.micro_steps} micro-steps)")
    print(f"Skipped steps (fp16)   : {h.skipped_steps}")
    print(f"Training time          : {h.elapsed_seconds:.1f} s")
    print(f"Peak VRAM              : {to_gib(h.peak_allocated_bytes):.2f} GiB allocated, "
          f"{to_gib(h.peak_reserved_bytes):.2f} GiB reserved")
    print(f"Trainable parameters   : {result.trainable_params:,} of {result.total_params:,} "
          f"({100 * result.trainable_params / result.total_params:.3f}%)")
    print(f"Train loss (first 5 -> last 5 steps): {res['first_train_loss']:.4f} -> {res['final_train_loss']:.4f}")
    print(f"Validation loss before : {result.val_loss_before:.4f}")
    print(f"Validation loss after  : {result.val_loss_after:.4f}  ({change:+.1f}%)")
    print("Validation loss by epoch: " + ", ".join(f"{v:.4f}" for v in h.epoch_val_losses))
    files = ", ".join(sorted(p.name for p in result.adapter_dir.iterdir()))
    print(f"Adapter saved to       : {result.adapter_dir.relative_to(PROJECT_ROOT)}")
    print(f"Adapter files          : {files}")
    print("=" * 64)
    print("[ OK ] Training completed, the adapter was saved, and GPU memory was released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())