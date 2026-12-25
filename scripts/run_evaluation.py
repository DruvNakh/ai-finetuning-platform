"""Evaluate a trained adapter against its base model from the command line.

Usage:
    python scripts/run_evaluation.py agriculture
    python scripts/run_evaluation.py agriculture --samples 24 --show 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ADAPTERS_DIR  # noqa: E402
from training.evaluate import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_NUM_GENERATE,
    METHODOLOGY,
    EvaluationError,
    ModelAnswer,
    evaluate_adapter,
)
from utils.gpu_utils import CudaUnavailableError  # noqa: E402


def make_progress_printer():
    """Print one line whenever the evaluation moves to a new stage."""
    state = {"stage": ""}

    def on_progress(stage: str, done: int, total: int) -> None:
        if stage != state["stage"]:
            state["stage"] = stage
            print(f"  {stage} ...", flush=True)

    return on_progress


def describe(answer: ModelAnswer) -> str:
    """Label, score and a cut-off note for one answer."""
    note = "" if answer.stopped_naturally else ", cut off at the length limit"
    return f"{answer.label}, F1 {answer.f1:.2f}{note}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare base and fine-tuned models")
    parser.add_argument("name", nargs="?", default="agriculture", help="adapter name (folder under adapters/)")
    parser.add_argument("--samples", type=int, default=DEFAULT_NUM_GENERATE,
                        help="test questions both models answer (loss always uses all test rows)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--show", type=int, default=3, help="how many side-by-side comparisons to print")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    print(f"Evaluating adapter '{args.name}' (the adapter is reloaded from disk)\n")
    try:
        result = evaluate_adapter(args.name, num_generate=args.samples,
                                  max_new_tokens=args.max_new_tokens, on_progress=make_progress_printer())
    except (EvaluationError, CudaUnavailableError) as exc:
        print(f"\n[FAIL] {exc}")
        return 1

    print("\n" + "=" * 64)
    print(result.to_text())
    print("=" * 64)

    for number, sample in enumerate(result.samples[:max(args.show, 0)], start=1):
        print(f"\n--- Question {number} ---\n{sample.question}")
        print(f"\nReference answer:\n{sample.reference}")
        print(f"\nBase Model Response ({describe(sample.base)}):\n{sample.base.text}")
        print(f"\nFine-Tuned Model Response ({describe(sample.tuned)}):\n{sample.tuned.text}")

    print("\n" + METHODOLOGY)
    saved = ADAPTERS_DIR / args.name / "evaluation.json"
    print(f"\nEvaluation took {result.seconds:.0f} s. Saved: {saved.relative_to(PROJECT_ROOT)}")
    print("[ OK ] Evaluation finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())