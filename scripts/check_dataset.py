"""Command-line dataset check (no GPU needed).

Usage:
    python scripts/check_dataset.py data/sample_agriculture.csv
    python scripts/check_dataset.py data/sample_agriculture.csv --demo-dirty

--demo-dirty appends deliberately bad rows (empty cells, duplicates, one very long
row, one contradictory answer) so you can see how problems are reported.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.dataset_validator import (  # noqa: E402
    DEFAULT_LONG_CHARS,
    DatasetError,
    analyze_dataset,
    clean_dataset,
    load_dataset,
)


def make_dirty_demo(data: bytes) -> bytes:
    """Return the CSV with 7 bad rows appended."""
    df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    bad_rows = pd.DataFrame([
        {"instruction": "", "response": "An answer with no question."},
        {"instruction": "A question with no answer?", "response": ""},
        {"instruction": "  ", "response": "  "},
        {"instruction": df.iloc[0]["instruction"], "response": df.iloc[0]["response"]},
        {"instruction": df.iloc[1]["instruction"].upper(), "response": df.iloc[1]["response"]},
        {"instruction": "Explain everything about soil.", "response": "Soil is complex. " * 100},
        {"instruction": df.iloc[2]["instruction"], "response": "A different answer to an existing question."},
    ])
    return pd.concat([df, bad_rows], ignore_index=True).to_csv(index=False).encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a dataset file")
    parser.add_argument("path", type=Path)
    parser.add_argument("--demo-dirty", action="store_true")
    parser.add_argument("--long-chars", type=int, default=DEFAULT_LONG_CHARS)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # never crash on odd characters

    if not args.path.is_file():
        print(f"[FAIL] File not found: {args.path}")
        return 1
    data = args.path.read_bytes()
    if args.demo_dirty:
        if args.path.suffix.lower() != ".csv":
            print("[FAIL] --demo-dirty only works with a CSV file.")
            return 1
        data = make_dirty_demo(data)
        print("(demo mode: 7 bad rows were appended in memory; the file is unchanged)\n")

    try:
        loaded = load_dataset(data, args.path.name)
    except DatasetError as exc:
        print(f"[FAIL] {exc}")
        return 1

    report = analyze_dataset(loaded, args.long_chars)
    print(report.to_text())

    print("\nPreview (first 3 rows):")
    for row in loaded.df.head(3).itertuples(index=False):
        print(f"  Q: {row.instruction[:90]}")
        print(f"  A: {row.response[:90]}")

    cleaned, summary = clean_dataset(loaded.df, long_chars=args.long_chars)
    print("\nCleaning (default: long rows are kept):")
    print(f"  removed missing    : {summary.removed_missing}")
    print(f"  removed duplicates : {summary.removed_duplicates}")
    print(f"  remaining          : {summary.remaining_records} of {summary.original_records}")
    return 0 if report.is_usable else 1


if __name__ == "__main__":
    sys.exit(main())