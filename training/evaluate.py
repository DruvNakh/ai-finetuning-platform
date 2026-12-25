"""Evaluation: base model vs fine-tuned model on data the adapter never trained on.

evaluate_adapter() reloads the saved adapter from disk, then measures:
  * test loss for both models (same function, same rows)
  * generated answers for the same questions, scored by word overlap with the reference

No Streamlit code. Results are stored in adapters/<name>/evaluation.json.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch

from config import ADAPTERS_DIR, MODELS, ModelSpec
from training.preprocess import build_prompt, tokenize_dataframe
from training.train import TrainingError, compute_loss, safe_adapter_name
from utils.dataset_validator import INSTRUCTION_COL, RESPONSE_COL
from utils.gpu_utils import release_gpu, require_cuda
from utils.inference import GeneratedAnswer, ModelLoadError, generate_answer, load_inference_model
from utils.model_utils import load_tokenizer

# ----------------------------------------------------------------------------
# Settings and documentation of the metrics
# ----------------------------------------------------------------------------
DEFAULT_NUM_GENERATE = 12
DEFAULT_MAX_NEW_TOKENS = 120
MIN_NEW_TOKENS_LIMIT = 8
STRONG_OVERLAP = 0.40     # thresholds fixed in advance; they are arbitrary conventions
PARTIAL_OVERLAP = 0.20
LOSS_REPRODUCTION_TOLERANCE = 0.01

LABEL_STRONG, LABEL_PARTIAL, LABEL_LOW = "Strong overlap", "Partial overlap", "Low overlap"
LABELS = (LABEL_STRONG, LABEL_PARTIAL, LABEL_LOW)

METHODOLOGY = f"""\
How each number is calculated
- Test loss: average cross-entropy over the ANSWER tokens of the held-out test rows
  (lower is better). Both models are measured on the same rows with the same code.
  Perplexity is exp(loss). This is NOT accuracy.
- Word-overlap F1: compares the words of a generated answer with the reference answer
  (lowercase, punctuation ignored, repeated words counted). 1.0 = same words.
  Labels: F1 >= {STRONG_OVERLAP:.2f} '{LABEL_STRONG}', F1 >= {PARTIAL_OVERLAP:.2f} '{LABEL_PARTIAL}',
  otherwise '{LABEL_LOW}'. These thresholds are conventions, not validated cut-offs.
- Limits of word overlap: a correct answer in different words can score low, and a wrong
  answer that reuses words can score high. It also favors answers as short as the
  references. It is not a measure of factual correctness: read the answers yourself.
- Ended on its own: the model produced its stop token before the token limit."""


class EvaluationError(RuntimeError):
    """An evaluation problem with a message written for end users."""


ProgressCallback = Callable[[str, int, int], None]   # (stage, done, total)


# ----------------------------------------------------------------------------
# Pure metric helpers (unit-tested)
# ----------------------------------------------------------------------------
def word_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", text.lower())


def overlap_f1(candidate: str, reference: str) -> float:
    """Word-overlap F1 between two texts (repeated words are counted)."""
    cand, ref = Counter(word_tokens(candidate)), Counter(word_tokens(reference))
    common = sum((cand & ref).values())
    if common == 0:
        return 0.0
    precision = common / sum(cand.values())
    recall = common / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def overlap_label(f1: float) -> str:
    """Map an overlap F1 to one of the three overlap labels."""
    if f1 >= STRONG_OVERLAP:
        return LABEL_STRONG
    if f1 >= PARTIAL_OVERLAP:
        return LABEL_PARTIAL
    return LABEL_LOW


def percent_change(before: float, after: float) -> float:
    """Relative change from `before` to `after`, in percent."""
    if before <= 0:
        raise ValueError("The starting value must be above zero.")
    return 100.0 * (after - before) / before


# ----------------------------------------------------------------------------
# Result types
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelAnswer:
    text: str
    new_tokens: int
    stopped_naturally: bool
    f1: float
    label: str


@dataclass(frozen=True)
class SampleComparison:
    question: str
    reference: str
    base: ModelAnswer
    tuned: ModelAnswer


@dataclass
class ModelMetrics:
    test_loss: float
    perplexity: float
    mean_f1: float
    label_counts: dict[str, int]
    stopped_naturally: int        # answers that ended before the token limit
    mean_answer_words: float


@dataclass
class EvaluationResult:
    adapter_name: str
    base_model: str
    evaluated_utc: str
    loss_examples: int            # test rows used for the loss
    generated_examples: int       # questions answered by both models
    generation_settings: dict
    base: ModelMetrics
    tuned: ModelMetrics
    loss_change_percent: float
    reference_mean_words: float
    consistency: dict
    samples: list[SampleComparison]
    seconds: float

    def to_dict(self) -> dict:
        """JSON-ready dictionary."""
        return asdict(self)

    def to_text(self) -> str:
        """Plain-ASCII report for consoles (the UI shows the same numbers)."""
        n, b, t, c = self.generated_examples, self.base, self.tuned, self.consistency

        def row(label: str, base_value: str, tuned_value: str) -> str:
            return f"  {label:<34}{base_value:>12}{tuned_value:>14}"

        lines = [
            "Model Evaluation", "",
            f"Adapter: {self.adapter_name} (base model: {self.base_model})",
            f"Held-out test examples: {self.loss_examples} (loss) | {n} (generated answers)", "",
            "Base Model",
            f"  Test Loss: {b.test_loss:.4f}  (perplexity {b.perplexity:.2f})", "",
            "Fine-Tuned Model",
            f"  Test Loss: {t.test_loss:.4f}  (perplexity {t.perplexity:.2f})",
            f"  Change in test loss: {self.loss_change_percent:+.1f}%", "",
            f"Sample Evaluation (word overlap with the reference answer, {n} questions)",
            row("", "Base", "Fine-tuned"),
        ]
        lines += [row(label, str(b.label_counts[label]), str(t.label_counts[label])) for label in LABELS]
        lines += [
            row("Mean word-overlap F1", f"{b.mean_f1:.3f}", f"{t.mean_f1:.3f}"),
            row("Ended on its own", f"{b.stopped_naturally}/{n}", f"{t.stopped_naturally}/{n}"),
            row("Mean answer length (words)", f"{b.mean_answer_words:.0f}", f"{t.mean_answer_words:.0f}"),
            f"  (reference answers average {self.reference_mean_words:.0f} words)", "",
            "Consistency check (reloaded adapter vs the training run): largest loss difference "
            f"{c['max_abs_difference']:.4f} -> "
            + ("consistent" if c["matches_training_within_tolerance"] else "MISMATCH, investigate"),
        ]
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Loading the adapter's records
# ----------------------------------------------------------------------------
def _load_adapter_records(name: str, adapter_dir: Path) -> tuple[dict, pd.DataFrame]:
    """Read training_info.json and test_split.csv, with friendly errors."""
    if not adapter_dir.is_dir():
        raise EvaluationError(f"No adapter named '{name}' was found. Train one first.")
    info_path, split_path = adapter_dir / "training_info.json", adapter_dir / "test_split.csv"
    if not info_path.is_file() or not split_path.is_file():
        raise EvaluationError(
            f"The adapter '{name}' has no training record or test split "
            "(training_info.json / test_split.csv). It was probably not made by this app; "
            "train it again."
        )
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"training_info.json of adapter '{name}' is damaged ({exc.msg}).") from exc

    required = (("model_key",), ("data", "max_length"),
                ("results", "val_loss_before"), ("results", "val_loss_after"))
    for path in required:
        node = info
        for key in path:
            if not isinstance(node, dict) or key not in node:
                raise EvaluationError(
                    f"training_info.json of adapter '{name}' is incomplete (missing '{'.'.join(path)}')."
                )
            node = node[key]

    test_df = pd.read_csv(split_path, dtype=str, keep_default_na=False)
    if test_df.empty or not {INSTRUCTION_COL, RESPONSE_COL} <= set(test_df.columns):
        raise EvaluationError(f"The saved test split of adapter '{name}' is empty or has the wrong columns.")
    return info, test_df


def _find_spec(info: dict) -> ModelSpec:
    key = info["model_key"]
    spec = MODELS.get(key)
    if spec is None:
        raise EvaluationError(f"This adapter was trained on '{key}', which this version of the app does not offer.")
    return spec


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def _score(answer: GeneratedAnswer, reference: str) -> ModelAnswer:
    f1 = overlap_f1(answer.text, reference)
    return ModelAnswer(answer.text, answer.new_tokens, answer.stopped_naturally, f1, overlap_label(f1))


def _summarize_model(loss: float, answers: list[ModelAnswer]) -> ModelMetrics:
    count = len(answers)
    return ModelMetrics(
        test_loss=loss,
        perplexity=math.exp(loss),
        mean_f1=sum(a.f1 for a in answers) / count,
        label_counts={label: sum(1 for a in answers if a.label == label) for label in LABELS},
        stopped_naturally=sum(1 for a in answers if a.stopped_naturally),
        mean_answer_words=sum(len(word_tokens(a.text)) for a in answers) / count,
    )


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def _evaluate(
    spec: ModelSpec,
    name: str,
    adapter_dir: Path,
    info: dict,
    test_df: pd.DataFrame,
    num_generate: int,
    max_new_tokens: int,
    on_progress: Optional[ProgressCallback],
) -> EvaluationResult:
    """Everything that touches the model. Its locals are freed when it returns."""
    started = time.perf_counter()
    tokenizer = load_tokenizer(spec.hf_id)
    examples = tokenize_dataframe(test_df, tokenizer, int(info["data"]["max_length"]))
    usable = [e.num_answer_tokens > 0 for e in examples]
    if not any(usable):
        raise EvaluationError("None of the saved test examples fit the maximum length used in training.")
    test_df = test_df.loc[usable].reset_index(drop=True)
    examples = [e for e, ok in zip(examples, usable) if ok]

    count = min(num_generate, len(test_df))
    questions = test_df[INSTRUCTION_COL].tolist()[:count]
    references = test_df[RESPONSE_COL].tolist()[:count]

    def report(stage: str, done: int) -> None:
        if on_progress is not None:
            on_progress(stage, done, 2 * count)

    try:
        model = load_inference_model(spec.hf_id, adapter_dir)
    except ModelLoadError as exc:
        raise EvaluationError(str(exc)) from exc
    pad_token_id = tokenizer.pad_token_id

    with model.disable_adapter():   # the plain base model: the adapter is bypassed
        report("Measuring test loss (base model)", 0)
        base_loss = compute_loss(model, examples, pad_token_id)
        base_raw: list[GeneratedAnswer] = []
        for index, question in enumerate(questions):
            report("Generating answers (base model)", index)
            base_raw.append(generate_answer(model, tokenizer, build_prompt(tokenizer, question), max_new_tokens))

    report("Measuring test loss (fine-tuned model)", count)
    tuned_loss = compute_loss(model, examples, pad_token_id)
    tuned_raw: list[GeneratedAnswer] = []
    for index, question in enumerate(questions):
        report("Generating answers (fine-tuned model)", count + index)
        tuned_raw.append(generate_answer(model, tokenizer, build_prompt(tokenizer, question), max_new_tokens))
    report("Done", 2 * count)

    base_answers = [_score(a, ref) for a, ref in zip(base_raw, references)]
    tuned_answers = [_score(a, ref) for a, ref in zip(tuned_raw, references)]
    generation_config = getattr(model, "generation_config", None)

    recorded = info["results"]
    max_difference = max(abs(base_loss - float(recorded["val_loss_before"])),
                         abs(tuned_loss - float(recorded["val_loss_after"])))
    result = EvaluationResult(
        adapter_name=name,
        base_model=spec.hf_id,
        evaluated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        loss_examples=len(examples),
        generated_examples=count,
        generation_settings={
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": getattr(generation_config, "repetition_penalty", None),
        },
        base=_summarize_model(base_loss, base_answers),
        tuned=_summarize_model(tuned_loss, tuned_answers),
        loss_change_percent=percent_change(base_loss, tuned_loss),
        reference_mean_words=sum(len(word_tokens(r)) for r in references) / count,
        consistency={
            "training_loss_before": float(recorded["val_loss_before"]),
            "reloaded_base_loss": base_loss,
            "training_loss_after": float(recorded["val_loss_after"]),
            "reloaded_tuned_loss": tuned_loss,
            "max_abs_difference": max_difference,
            "tolerance": LOSS_REPRODUCTION_TOLERANCE,
            "matches_training_within_tolerance": max_difference <= LOSS_REPRODUCTION_TOLERANCE,
        },
        samples=[SampleComparison(q, ref, b, t)
                 for q, ref, b, t in zip(questions, references, base_answers, tuned_answers)],
        seconds=time.perf_counter() - started,
    )
    (adapter_dir / "evaluation.json").write_text(
        json.dumps({**result.to_dict(), "methodology": METHODOLOGY}, indent=2), encoding="utf-8"
    )
    return result


def evaluate_adapter(
    adapter_name: str,
    adapters_dir: Path = ADAPTERS_DIR,
    num_generate: int = DEFAULT_NUM_GENERATE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    on_progress: Optional[ProgressCallback] = None,
) -> EvaluationResult:
    """Compare the base model with a saved adapter on the adapter's held-out test rows.

    Raises EvaluationError (friendly message), or CudaUnavailableError if no GPU is usable.
    The GPU is released afterwards.
    """
    if num_generate < 1:
        raise EvaluationError("The number of questions to evaluate must be at least 1.")
    if max_new_tokens < MIN_NEW_TOKENS_LIMIT:
        raise EvaluationError(f"The answer length limit must be at least {MIN_NEW_TOKENS_LIMIT} tokens.")
    try:
        name = safe_adapter_name(adapter_name)
    except TrainingError as exc:
        raise EvaluationError(str(exc)) from exc

    adapter_dir = adapters_dir / name
    info, test_df = _load_adapter_records(name, adapter_dir)
    spec = _find_spec(info)
    require_cuda()

    failure: Optional[EvaluationError] = None
    try:
        return _evaluate(spec, name, adapter_dir, info, test_df, num_generate, max_new_tokens, on_progress)
    except torch.cuda.OutOfMemoryError:
        failure = EvaluationError(
            "The GPU ran out of memory during evaluation. Close other programs that use the GPU "
            "(browsers, games, video) and try again."
        )
    finally:
        release_gpu()
    raise failure