"""Dataset preparation: split, chat formatting, tokenization and batching.

Pure data logic (no Streamlit, no GPU). Pipeline:
    split_dataset()     cleaned DataFrame -> (train_df, test_df), no shared questions
    tokenize_example()  one Q&A pair      -> TokenizedExample (answer-only loss mask)
    prepare_dataset()   the whole thing   -> PreparedData
    collate()           examples          -> padded tensors for the training loop
"""

from __future__ import annotations

import random
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch

from config import DEFAULT_TEST_FRACTION, SPLIT_SEED, SYSTEM_PROMPT, TEST_DIR, TRAIN_DIR
from utils.dataset_validator import INSTRUCTION_COL, RESPONSE_COL
from utils.dataset_validator import _normalize as normalize_text  # same rule as duplicate detection

IGNORE_INDEX = -100  # label value that PyTorch's loss skips
Tokenizer = Any


# ----------------------------------------------------------------------------
# Train / test split
# ----------------------------------------------------------------------------
def split_dataset(
    df: pd.DataFrame,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and test so that no question appears in both.

    Rows sharing a (normalized) question are kept together, so a question with
    two different answers can never leak from train into test.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1 (exclusive).")
    if len(df) < 2:
        raise ValueError("At least 2 rows are needed to make a train/test split.")

    keys = df[INSTRUCTION_COL].astype(str).map(normalize_text)
    group_sizes = keys.value_counts()
    group_order = sorted(group_sizes.index)
    random.Random(seed).shuffle(group_order)

    target = min(max(1, round(len(df) * test_fraction)), len(df) - 1)
    test_keys: set[str] = set()
    test_rows = 0
    for key in group_order:
        if test_rows >= target:
            break
        test_keys.add(key)
        test_rows += int(group_sizes[key])

    is_test = keys.isin(test_keys)
    if is_test.all():
        raise ValueError(
            "Cannot split: every row shares the same question, so no training data would remain."
        )
    train_df = df[~is_test].sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df = df[is_test].sample(frac=1, random_state=seed).reset_index(drop=True)
    return train_df, test_df


def count_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    """Number of questions present in both splits (must be 0)."""
    train_keys = set(train_df[INSTRUCTION_COL].astype(str).map(normalize_text))
    test_keys = set(test_df[INSTRUCTION_COL].astype(str).map(normalize_text))
    return len(train_keys & test_keys)


def save_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    name: str,
    train_dir: Path = TRAIN_DIR,
    test_dir: Path = TEST_DIR,
) -> tuple[Path, Path]:
    """Write the two splits as UTF-8 CSV files. Returns (train_path, test_path)."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "dataset"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    train_path = train_dir / f"{safe}_train.csv"
    test_path = test_dir / f"{safe}_test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")
    return train_path, test_path


# ----------------------------------------------------------------------------
# Tokenization
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenizedExample:
    """One training example. `labels` is IGNORE_INDEX for every prompt token."""

    input_ids: list[int]
    labels: list[int]
    prompt_length: int   # tokens of the chat prompt (never trained on)
    full_length: int     # prompt + answer tokens BEFORE truncation
    truncated: bool

    @property
    def num_answer_tokens(self) -> int:
        """Number of tokens the loss is computed on."""
        return sum(1 for label in self.labels if label != IGNORE_INDEX)


def build_prompt(tokenizer: Tokenizer, instruction: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Format a question with the model's chat template, ready for the answer.

    Used for training, evaluation AND chat, so all three see identical prompts.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokenize_example(
    tokenizer: Tokenizer,
    instruction: str,
    response: str,
    max_length: int,
    system_prompt: str = SYSTEM_PROMPT,
) -> TokenizedExample:
    """Tokenize one Q&A pair; prompt and answer are tokenized separately."""
    prompt_ids = tokenizer(build_prompt(tokenizer, instruction, system_prompt),
                           add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(response, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    full_length = len(prompt_ids) + len(answer_ids)
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + answer_ids)[:max_length]
    return TokenizedExample(
        input_ids=input_ids,
        labels=labels,
        prompt_length=len(prompt_ids),
        full_length=full_length,
        truncated=full_length > max_length,
    )


def tokenize_dataframe(
    df: pd.DataFrame,
    tokenizer: Tokenizer,
    max_length: int,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[TokenizedExample]:
    """Tokenize every row of a cleaned DataFrame."""
    return [
        tokenize_example(tokenizer, instruction, response, max_length, system_prompt)
        for instruction, response in zip(df[INSTRUCTION_COL], df[RESPONSE_COL])
    ]


@dataclass(frozen=True)
class TokenStats:
    """Token-length statistics. Lengths are measured before truncation."""

    examples: int
    usable: int          # examples with at least one answer token inside max_length
    skipped: int         # prompt alone fills max_length, so no answer token fits
    truncated: int       # usable examples whose answer was cut off
    min_tokens: int
    mean_tokens: float
    median_tokens: float
    p95_tokens: int
    max_tokens: int
    answer_tokens: int   # tokens the loss is computed on


def summarize_examples(examples: Sequence[TokenizedExample]) -> TokenStats:
    """Compute real token-length statistics."""
    if not examples:
        return TokenStats(0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0)
    lengths = sorted(e.full_length for e in examples)
    usable = [e for e in examples if e.num_answer_tokens > 0]
    return TokenStats(
        examples=len(examples),
        usable=len(usable),
        skipped=len(examples) - len(usable),
        truncated=sum(1 for e in usable if e.truncated),
        min_tokens=lengths[0],
        mean_tokens=statistics.fmean(lengths),
        median_tokens=statistics.median(lengths),
        p95_tokens=lengths[int(0.95 * (len(lengths) - 1))],
        max_tokens=lengths[-1],
        answer_tokens=sum(e.num_answer_tokens for e in usable),
    )


def truncation_table(
    examples: Sequence[TokenizedExample],
    limits: Sequence[int] = (128, 192, 256, 384, 512),
) -> dict[int, int]:
    """For each candidate max length, how many examples would be cut off."""
    return {limit: sum(1 for e in examples if e.full_length > limit) for limit in limits}


# ----------------------------------------------------------------------------
# Full preparation
# ----------------------------------------------------------------------------
@dataclass
class PreparedData:
    """Everything the trainer and evaluator need. DataFrames and examples align 1:1."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    train_examples: list[TokenizedExample]
    test_examples: list[TokenizedExample]
    train_stats: TokenStats
    test_stats: TokenStats
    max_length: int
    test_fraction: float
    seed: int

    def to_text(self) -> str:
        """Plain-ASCII summary for consoles (the UI shows the same numbers)."""
        rows = self.train_stats.examples + self.test_stats.examples
        share = 100 * self.test_stats.examples / rows if rows else 0.0
        lines = [
            "Dataset Preparation",
            "",
            f"Split: {self.train_stats.examples} train / {self.test_stats.examples} test "
            f"({100 - share:.0f}% / {share:.0f}%), seed {self.seed}",
            f"Questions shared between train and test: {count_overlap(self.train_df, self.test_df)}",
            f"Max length: {self.max_length} tokens",
            "",
        ]
        lines += _stats_lines("Train", self.train_stats)
        lines += _stats_lines("Test ", self.test_stats)
        return "\n".join(lines)


def _stats_lines(label: str, stats: TokenStats) -> list[str]:
    return [
        f"{label}: {stats.usable} usable of {stats.examples} rows "
        f"(skipped {stats.skipped}, truncated {stats.truncated})",
        f"  tokens per example (before truncation): min {stats.min_tokens}, "
        f"mean {stats.mean_tokens:.0f}, median {stats.median_tokens:.0f}, "
        f"p95 {stats.p95_tokens}, max {stats.max_tokens}",
    ]


def prepare_dataset(
    df: pd.DataFrame,
    tokenizer: Tokenizer,
    max_length: int,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = SPLIT_SEED,
    system_prompt: str = SYSTEM_PROMPT,
) -> PreparedData:
    """Split a cleaned DataFrame and tokenize both halves.

    Rows that cannot be used (prompt alone exceeds max_length) are removed from
    the returned frames and counted in the stats, never dropped silently.
    """
    train_df, test_df = split_dataset(df, test_fraction, seed)
    train_all = tokenize_dataframe(train_df, tokenizer, max_length, system_prompt)
    test_all = tokenize_dataframe(test_df, tokenizer, max_length, system_prompt)
    train_stats, test_stats = summarize_examples(train_all), summarize_examples(test_all)

    train_keep = [e.num_answer_tokens > 0 for e in train_all]
    test_keep = [e.num_answer_tokens > 0 for e in test_all]
    for name, keep in (("training", train_keep), ("test", test_keep)):
        if not any(keep):
            raise ValueError(
                f"No {name} example fits in {max_length} tokens. "
                "Increase the maximum length or shorten the questions."
            )
    return PreparedData(
        train_df=train_df.loc[train_keep].reset_index(drop=True),
        test_df=test_df.loc[test_keep].reset_index(drop=True),
        train_examples=[e for e, keep in zip(train_all, train_keep) if keep],
        test_examples=[e for e, keep in zip(test_all, test_keep) if keep],
        train_stats=train_stats,
        test_stats=test_stats,
        max_length=max_length,
        test_fraction=test_fraction,
        seed=seed,
    )


# ----------------------------------------------------------------------------
# Batching
# ----------------------------------------------------------------------------
def collate(
    examples: Sequence[TokenizedExample],
    pad_token_id: int,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Right-pad examples into one batch of tensors (input_ids, attention_mask, labels)."""
    if not examples:
        raise ValueError("Cannot build a batch from zero examples.")
    longest = max(len(e.input_ids) for e in examples)
    input_ids, masks, labels = [], [], []
    for example in examples:
        pad = longest - len(example.input_ids)
        input_ids.append(example.input_ids + [pad_token_id] * pad)
        masks.append([1] * len(example.input_ids) + [0] * pad)
        labels.append(example.labels + [IGNORE_INDEX] * pad)
    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
    if device is not None:
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
    return batch