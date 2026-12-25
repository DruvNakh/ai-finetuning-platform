"""Tests for training/preprocess.py.

Split tests need nothing. Tokenization tests use the Qwen tokenizer from the
local models/ cache (downloaded in Milestone 2) and are skipped if it is missing.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL_KEY, MODELS, SYSTEM_PROMPT  # noqa: E402
from training.preprocess import (  # noqa: E402
    IGNORE_INDEX,
    build_prompt,
    collate,
    count_overlap,
    prepare_dataset,
    save_splits,
    split_dataset,
    tokenize_example,
)
from utils.dataset_validator import INSTRUCTION_COL, RESPONSE_COL, clean_dataset, load_dataset  # noqa: E402
from utils.model_utils import load_tokenizer  # noqa: E402


def make_frame(count: int = 100, conflicting: int = 0) -> pd.DataFrame:
    rows = [(f"Question {i}?", f"Answer {i}.") for i in range(count)]
    rows += [(f"Question {i}?", f"Another answer {i}.") for i in range(conflicting)]
    return pd.DataFrame(rows, columns=[INSTRUCTION_COL, RESPONSE_COL])


class SplitTests(unittest.TestCase):
    def test_split_ratio(self):
        train, test = split_dataset(make_frame(100))
        self.assertEqual((len(train), len(test)), (80, 20))

    def test_split_no_overlap_and_complete(self):
        frame = make_frame(100)
        train, test = split_dataset(frame)
        self.assertEqual(count_overlap(train, test), 0)
        self.assertEqual(len(train) + len(test), 100)
        combined = set(train[INSTRUCTION_COL]) | set(test[INSTRUCTION_COL])
        self.assertEqual(combined, set(frame[INSTRUCTION_COL]))

    def test_split_is_deterministic(self):
        a_train, a_test = split_dataset(make_frame(100), seed=7)
        b_train, b_test = split_dataset(make_frame(100), seed=7)
        pd.testing.assert_frame_equal(a_train, b_train)
        pd.testing.assert_frame_equal(a_test, b_test)
        _, other_test = split_dataset(make_frame(100), seed=8)
        self.assertNotEqual(sorted(a_test[INSTRUCTION_COL]), sorted(other_test[INSTRUCTION_COL]))

    def test_split_keeps_same_question_together(self):
        train, test = split_dataset(make_frame(50, conflicting=10))
        self.assertGreater(len(train), 0)
        self.assertGreater(len(test), 0)
        self.assertEqual(count_overlap(train, test), 0)
        self.assertEqual(len(train) + len(test), 60)

    def test_split_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            split_dataset(make_frame(1))
        for fraction in (0, 1.0, -0.5):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    split_dataset(make_frame(10), test_fraction=fraction)
        same_question = pd.DataFrame(
            [("Same?", f"answer {i}") for i in range(5)], columns=[INSTRUCTION_COL, RESPONSE_COL]
        )
        with self.assertRaisesRegex(ValueError, "same question"):
            split_dataset(same_question)

    def test_save_splits_roundtrip(self):
        train, test = split_dataset(make_frame(50))
        with tempfile.TemporaryDirectory() as tmp:
            train_path, test_path = save_splits(train, test, "My Data!", Path(tmp) / "train", Path(tmp) / "test")
            self.assertEqual(train_path.name, "My_Data_train.csv")
            self.assertEqual(test_path.name, "My_Data_test.csv")
            back = pd.read_csv(train_path, dtype=str, keep_default_na=False)
            pd.testing.assert_frame_equal(back, train)


class TokenizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.tokenizer = load_tokenizer(MODELS[DEFAULT_MODEL_KEY].hf_id, local_files_only=True)
        except Exception as exc:  # noqa: BLE001 - reported through the skip message
            raise unittest.SkipTest(f"Tokenizer not available offline: {exc}") from exc

    def test_prompt_is_masked_and_answer_is_labelled(self):
        tok = self.tokenizer
        answer = "Compost is decomposed organic matter."
        example = tokenize_example(tok, "What is compost?", answer, 256, SYSTEM_PROMPT)
        split = example.prompt_length
        self.assertFalse(example.truncated)
        self.assertEqual(len(example.input_ids), len(example.labels))
        self.assertTrue(all(label == IGNORE_INDEX for label in example.labels[:split]))
        self.assertEqual(example.labels[split:], example.input_ids[split:])
        self.assertEqual(example.input_ids[-1], tok.eos_token_id)
        self.assertEqual(tok.decode(example.input_ids[split:], skip_special_tokens=True), answer)

    def test_training_prompt_matches_inference_prompt(self):
        tok = self.tokenizer
        prompt = build_prompt(tok, "What is compost?", SYSTEM_PROMPT)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        example = tokenize_example(tok, "What is compost?", "Some answer.", 256, SYSTEM_PROMPT)
        self.assertEqual(example.input_ids[: example.prompt_length], prompt_ids)

    def test_truncation_flag(self):
        tok = self.tokenizer
        example = tokenize_example(tok, "Long?", "word " * 200, 64, SYSTEM_PROMPT)
        self.assertTrue(example.truncated)
        self.assertEqual(len(example.input_ids), 64)
        self.assertGreater(example.full_length, 64)
        self.assertGreater(example.num_answer_tokens, 0)
        self.assertNotEqual(example.input_ids[-1], tok.eos_token_id)

    def test_unusable_example_is_dropped_and_reported(self):
        tok = self.tokenizer
        example = tokenize_example(tok, "What is compost?", "Some answer.", 5, SYSTEM_PROMPT)
        self.assertEqual(example.num_answer_tokens, 0)
        with self.assertRaisesRegex(ValueError, "fits in 5 tokens"):
            prepare_dataset(make_frame(20), tok, max_length=5)

    def test_prepare_sample_dataset(self):
        path = PROJECT_ROOT / "data" / "sample_agriculture.csv"
        if not path.exists():
            self.skipTest("data/sample_agriculture.csv not found")
        cleaned, _ = clean_dataset(load_dataset(path.read_bytes(), path.name).df)
        prepared = prepare_dataset(cleaned, self.tokenizer, max_length=256)
        self.assertEqual((len(prepared.train_df), len(prepared.test_df)), (96, 24))
        self.assertEqual(len(prepared.train_examples), len(prepared.train_df))
        self.assertEqual(len(prepared.test_examples), len(prepared.test_df))
        self.assertEqual(count_overlap(prepared.train_df, prepared.test_df), 0)
        self.assertEqual(prepared.train_stats.skipped + prepared.test_stats.skipped, 0)
        self.assertLessEqual(max(len(e.input_ids) for e in prepared.train_examples), 256)

    def test_collate_padding(self):
        tok = self.tokenizer
        short = tokenize_example(tok, "Q1?", "Short.", 256, SYSTEM_PROMPT)
        long = tokenize_example(tok, "Question two is longer?",
                                "A much longer answer with many more words in it.", 256, SYSTEM_PROMPT)
        self.assertLess(len(short.input_ids), len(long.input_ids))
        batch = collate([short, long], tok.pad_token_id)
        longest = len(long.input_ids)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, longest))
        self.assertEqual(batch["input_ids"].dtype, torch.long)
        self.assertEqual(int(batch["attention_mask"][0].sum()), len(short.input_ids))
        self.assertEqual(int(batch["attention_mask"][1].sum()), longest)
        self.assertTrue((batch["labels"][0, len(short.input_ids):] == IGNORE_INDEX).all())
        with self.assertRaises(ValueError):
            collate([], tok.pad_token_id)

    def test_eos_token_is_im_end(self):
        self.assertEqual(self.tokenizer.eos_token, "<|im_end|>")


if __name__ == "__main__":
    unittest.main()