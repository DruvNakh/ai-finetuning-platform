"""Unit tests for utils/dataset_validator.py (no GPU and no network needed).

Run from the project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import io
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.dataset_validator import (  # noqa: E402
    DatasetError,
    analyze_dataset,
    clean_dataset,
    load_dataset,
)

HEADER = ("instruction", "response")


def make_csv(rows, header=HEADER, encoding: str = "utf-8") -> bytes:
    """Build CSV bytes with proper quoting."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode(encoding)


def good_rows(count: int = 20) -> list[tuple[str, str]]:
    return [(f"Question {i}?", f"Answer number {i} about farming.") for i in range(count)]


def analyze(rows, header=HEADER):
    return analyze_dataset(load_dataset(make_csv(rows, header), "data.csv"))


def has_message(report, level: str, fragment: str) -> bool:
    return any(m.level == level and fragment in m.text for m in report.messages)


class DatasetValidatorTests(unittest.TestCase):
    # ---- the six required cases ------------------------------------------------
    def test_valid_dataset(self):
        report = analyze(good_rows())
        self.assertEqual(report.total_records, 20)
        self.assertEqual(report.valid_records, 20)
        self.assertEqual(report.missing_records, 0)
        self.assertEqual(report.duplicate_records, 0)
        self.assertTrue(report.is_usable)
        self.assertFalse(any(m.level in ("warning", "error") for m in report.messages))

    def test_missing_instruction(self):
        report = analyze(good_rows() + [("", "Some answer."), ("   ", "Another answer.")])
        self.assertEqual(report.total_records, 22)
        self.assertEqual(report.missing_instruction, 2)
        self.assertEqual(report.missing_response, 0)
        self.assertEqual(report.missing_records, 2)
        self.assertEqual(report.valid_records, 20)
        self.assertTrue(has_message(report, "warning", "missing"))

    def test_missing_response(self):
        report = analyze(good_rows() + [("A question?", ""), ("Another?", "   ")])
        self.assertEqual(report.missing_response, 2)
        self.assertEqual(report.missing_instruction, 0)
        self.assertEqual(report.missing_records, 2)
        self.assertEqual(report.valid_records, 20)

    def test_duplicate_rows(self):
        rows = good_rows()
        # An exact copy, and a copy differing only in case and spacing.
        rows += [rows[0], (rows[1][0].upper(), "  " + rows[1][1] + "  ")]
        report = analyze(rows)
        self.assertEqual(report.total_records, 22)
        self.assertEqual(report.duplicate_records, 2)
        self.assertEqual(report.valid_records, 20)
        self.assertTrue(has_message(report, "warning", "duplicate"))

    def test_empty_file(self):
        with self.assertRaisesRegex(DatasetError, "empty"):
            load_dataset(b"", "data.csv")

    def test_header_only_file(self):
        with self.assertRaisesRegex(DatasetError, "no data rows"):
            load_dataset(make_csv([]), "data.csv")

    def test_invalid_file_type(self):
        for name in ("data.pdf", "data.xlsx", "data"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(DatasetError, "Unsupported file type"):
                    load_dataset(make_csv(good_rows()), name)

    # ---- columns ---------------------------------------------------------------
    def test_invalid_columns(self):
        with self.assertRaisesRegex(DatasetError, "instruction"):
            load_dataset(make_csv([("a", "b")], header=("foo", "bar")), "data.csv")

    def test_column_aliases(self):
        loaded = load_dataset(make_csv(good_rows(), header=(" Question ", "ANSWER")), "data.csv")
        self.assertEqual(list(loaded.df.columns), ["instruction", "response"])
        self.assertEqual(loaded.column_mapping, {" Question ": "instruction", "ANSWER": "response"})
        self.assertTrue(has_message(analyze_dataset(loaded), "info", "matched automatically"))

    def test_extra_columns_are_ignored(self):
        rows = [(q, a, "note") for q, a in good_rows()]
        loaded = load_dataset(make_csv(rows, header=("instruction", "response", "notes")), "data.csv")
        self.assertEqual(loaded.ignored_columns, ["notes"])
        self.assertEqual(list(loaded.df.columns), ["instruction", "response"])

    def test_ambiguous_columns(self):
        rows = [("q", "p", "a")]
        with self.assertRaisesRegex(DatasetError, "several columns"):
            load_dataset(make_csv(rows, header=("question", "prompt", "answer")), "data.csv")

    # ---- reading details -------------------------------------------------------
    def test_na_text_is_not_treated_as_missing(self):
        rows = good_rows() + [("Is NA a valid answer?", "NA"), ("What is None?", "None")]
        loaded = load_dataset(make_csv(rows), "data.csv")
        report = analyze_dataset(loaded)
        self.assertEqual(report.missing_records, 0)
        self.assertEqual(loaded.df["response"].iloc[-2], "NA")
        self.assertEqual(loaded.df["response"].iloc[-1], "None")

    def test_utf8_bom_file(self):
        data = b"\xef\xbb\xbf" + make_csv(good_rows())
        loaded = load_dataset(data, "data.csv")
        self.assertEqual(list(loaded.df.columns), ["instruction", "response"])
        self.assertEqual(loaded.encoding, "utf-8")

    def test_windows_1252_file(self):
        text = "Humus is dark organic matter \u2013 rich in nutrients. Caf\u00e9 example."
        data = make_csv(good_rows() + [("What is humus?", text)], encoding="cp1252")
        loaded = load_dataset(data, "data.csv")
        self.assertEqual(loaded.encoding, "windows-1252")
        self.assertEqual(loaded.df["response"].iloc[-1], text)
        self.assertTrue(has_message(analyze_dataset(loaded), "warning", "Windows-1252"))

    def test_jsonl_file(self):
        lines = [json.dumps({"question": q, "answer": a}) for q, a in good_rows()]
        lines.append(json.dumps({"question": "Null answer?", "answer": None}))
        report = analyze_dataset(load_dataset("\n".join(lines).encode("utf-8"), "data.jsonl"))
        self.assertEqual(report.total_records, 21)
        self.assertEqual(report.missing_response, 1)
        self.assertEqual(report.valid_records, 20)

    def test_json_array_and_wrapped_list(self):
        records = [{"instruction": q, "response": a} for q, a in good_rows()]
        for payload in (records, {"data": records}):
            with self.subTest(kind=type(payload).__name__):
                loaded = load_dataset(json.dumps(payload).encode("utf-8"), "data.json")
                self.assertEqual(len(loaded.df), 20)

    def test_invalid_json(self):
        with self.assertRaisesRegex(DatasetError, "not valid JSON"):
            load_dataset(b"{not json", "data.json")
        bad_lines = b'{"instruction": "a", "response": "b"}\nnot json\n'
        with self.assertRaisesRegex(DatasetError, "Line 2"):
            load_dataset(bad_lines, "data.jsonl")

    def test_nested_value_rejected(self):
        payload = json.dumps([{"instruction": ["a", "b"], "response": "c"}]).encode("utf-8")
        with self.assertRaisesRegex(DatasetError, "plain text"):
            load_dataset(payload, "data.json")

    # ---- analysis and cleaning -------------------------------------------------
    def test_row_missing_both_counts_once(self):
        report = analyze(good_rows() + [("", "")])
        self.assertEqual(report.missing_records, 1)
        self.assertEqual(report.missing_instruction, 1)
        self.assertEqual(report.missing_response, 1)
        self.assertEqual(report.valid_records, 20)

    def test_conflicting_answers_are_reported_not_removed(self):
        rows = good_rows() + [("Question 0?", "A completely different answer.")]
        report = analyze(rows)
        self.assertEqual(report.duplicate_records, 0)
        self.assertEqual(report.conflicting_instructions, 1)
        self.assertEqual(report.valid_records, 21)
        self.assertTrue(has_message(report, "warning", "different answers"))

    def test_long_examples(self):
        loaded = load_dataset(make_csv(good_rows() + [("Long?", "x" * 2000)]), "data.csv")
        report = analyze_dataset(loaded)
        self.assertEqual(report.long_records, 1)
        self.assertEqual(report.valid_records, 21)  # warned about, not removed
        _, keep_summary = clean_dataset(loaded.df)
        self.assertEqual(keep_summary.remaining_records, 21)
        _, drop_summary = clean_dataset(loaded.df, drop_long=True)
        self.assertEqual(drop_summary.removed_long, 1)
        self.assertEqual(drop_summary.remaining_records, 20)

    def test_too_few_records(self):
        report = analyze(good_rows(5))
        self.assertEqual(report.valid_records, 5)
        self.assertFalse(report.is_usable)
        self.assertTrue(has_message(report, "error", "at least"))

    def test_cleaning_matches_report(self):
        rows = good_rows() + [
            ("", "answer without question"),
            ("question without answer?", ""),
            good_rows()[0],
            ("  Padded?  ", "  Padded answer.  "),
        ]
        loaded = load_dataset(make_csv(rows), "data.csv")
        report = analyze_dataset(loaded)
        cleaned, summary = clean_dataset(loaded.df)

        self.assertEqual(len(cleaned), report.valid_records)
        self.assertEqual(summary.remaining_records, report.valid_records)
        self.assertEqual(summary.original_records, report.total_records)
        self.assertEqual(summary.removed_missing, report.missing_records)
        self.assertEqual(summary.removed_duplicates, report.duplicate_records)
        self.assertEqual(list(cleaned.index), list(range(len(cleaned))))
        self.assertIn("Padded?", set(cleaned["instruction"]))  # whitespace trimmed
        _, second_pass = clean_dataset(cleaned)                # already clean
        self.assertEqual(second_pass.removed_missing + second_pass.removed_duplicates, 0)

    # ---- real sample data and report format ------------------------------------
    def test_sample_dataset(self):
        path = PROJECT_ROOT / "data" / "sample_agriculture.csv"
        if not path.exists():
            self.skipTest("data/sample_agriculture.csv not found")
        report = analyze_dataset(load_dataset(path.read_bytes(), path.name))
        self.assertGreaterEqual(report.total_records, 100)
        self.assertEqual(report.missing_records, 0)
        self.assertEqual(report.duplicate_records, 0)
        self.assertEqual(report.conflicting_instructions, 0)
        self.assertEqual(report.long_records, 0)
        self.assertEqual(report.valid_records, report.total_records)

    def test_report_text_is_ascii(self):
        text = analyze(good_rows()).to_text()
        self.assertIn("Dataset Analysis", text)
        self.assertIn("Records: 20", text)
        text.encode("ascii")  # raises if a Windows console could choke on it


if __name__ == "__main__":
    unittest.main()