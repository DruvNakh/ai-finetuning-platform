"""Command-line check of the preparation pipeline (uses the tokenizer, not the GPU).

Usage:
    python scripts/check_prepare.py
    python scripts/check_prepare.py data/sample_agriculture.csv --max-len 256 --save
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL_KEY, DEFAULT_TEST_FRACTION, MODELS, SPLIT_SEED  # noqa: E402
from training.preprocess import (  # noqa: E402
    prepare_dataset,
    save_splits,
    truncation_table,
)
from utils.dataset_validator import DatasetError, analyze_dataset, clean_dataset, load_dataset  # noqa: E402
from utils.model_utils import load_tokenizer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check dataset preparation")
    parser.add_argument("path", type=Path, nargs="?", default=PROJECT_ROOT / "data" / "sample_agriculture.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL_KEY, choices=list(MODELS))
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument("--save", action="store_true", help="write the splits to data/train and data/test")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not args.path.is_file():
        print(f"[FAIL] File not found: {args.path}")
        return 1

    try:
        loaded = load_dataset(args.path.read_bytes(), args.path.name)
    except DatasetError as exc:
        print(f"[FAIL] {exc}")
        return 1
    report = analyze_dataset(loaded)
    if not report.is_usable:
        print(report.to_text())
        return 1
    cleaned, summary = clean_dataset(loaded.df)
    print(f"Loaded {args.path.name}: {summary.original_records} rows -> {summary.remaining_records} after cleaning\n")

    spec = MODELS[args.model]
    tokenizer = load_tokenizer(spec.hf_id)
    print(f"Tokenizer: {spec.hf_id} | eos token: {tokenizer.eos_token!r} | pad token: {tokenizer.pad_token!r}\n")

    try:
        prepared = prepare_dataset(cleaned, tokenizer, args.max_len, args.test_fraction, SPLIT_SEED)
    except ValueError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(prepared.to_text())

    every = prepared.train_examples + prepared.test_examples
    print("\nExamples that would be cut off at each maximum length:")
    for limit, count in truncation_table(every).items():
        print(f"  {limit:>4} tokens: {count} of {len(every)}")

    example = prepared.train_examples[0]
    split = example.prompt_length
    print("\nFirst training example, as the model sees it:")
    print("--- PROMPT (loss masked, not trained on) ---")
    print(tokenizer.decode(example.input_ids[:split], skip_special_tokens=False))
    print("--- ANSWER (trained on, ends with the stop token) ---")
    print(tokenizer.decode(example.input_ids[split:], skip_special_tokens=False))
    print(f"--- {split} prompt tokens + {example.num_answer_tokens} answer tokens ---")

    if args.save:
        train_path, test_path = save_splits(prepared.train_df, prepared.test_df, args.path.stem)
        print(f"\nSaved: {train_path.relative_to(PROJECT_ROOT)}\n       {test_path.relative_to(PROJECT_ROOT)}")
    print("\n[ OK ] Preparation pipeline ran.")
    return 0


if __name__ == "__main__":
    sys.exit(main())