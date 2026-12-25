"""Dataset loading, validation and cleaning for the No-Code Fine-Tuning Platform.

Pure data logic: no Streamlit and no torch imports, so it can be tested from the
command line and reused by the UI.

Pipeline:
    load_dataset()     bytes + filename -> LoadedDataset (standard columns)
    analyze_dataset()  LoadedDataset    -> DatasetReport (human-readable messages)
    clean_dataset()    DataFrame        -> cleaned DataFrame + CleaningSummary
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
INSTRUCTION_COL = "instruction"
RESPONSE_COL = "response"
STANDARD_COLUMNS = (INSTRUCTION_COL, RESPONSE_COL)

ALLOWED_EXTENSIONS = (".csv", ".json", ".jsonl")
MAX_FILE_BYTES = 50 * 1024 * 1024
MIN_RECORDS_TO_TRAIN = 10     # fewer valid rows than this: cannot train
RECOMMENDED_RECORDS = 100     # below this: works, but results will be limited
DEFAULT_LONG_CHARS = 1000     # instruction + response characters (~250-300 tokens)

# Column names that are accepted and renamed automatically (case-insensitive).
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    INSTRUCTION_COL: ("instruction", "question", "prompt", "query", "q"),
    RESPONSE_COL: ("response", "answer", "output", "completion", "reply", "a"),
}

# (label shown to the user, Python codec), tried in order.
ENCODINGS = (("utf-8", "utf-8-sig"), ("windows-1252", "cp1252"))

OK, INFO, WARNING, ERROR = "ok", "info", "warning", "error"
LEVEL_TAGS = {OK: "[ OK ]", INFO: "[INFO]", WARNING: "[WARN]", ERROR: "[FAIL]"}


# ----------------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------------
class DatasetError(ValueError):
    """A problem with the uploaded file. The message is written for end users."""


@dataclass(frozen=True)
class Message:
    """One line of the analysis report."""

    level: str  # "ok", "info", "warning" or "error"
    text: str


@dataclass
class LoadedDataset:
    """A dataset with standard column names, plus how it was read."""

    df: pd.DataFrame
    filename: str
    size_bytes: int
    encoding: str
    column_mapping: dict[str, str]  # original column name -> standard name
    ignored_columns: list[str]


@dataclass
class DatasetReport:
    """Result of analyze_dataset().

    valid_records = rows that remain after removing rows with missing values and
    duplicates (i.e. what clean_dataset() keeps by default). Long rows are only
    warned about.
    """

    filename: str
    size_bytes: int
    total_records: int
    valid_records: int
    missing_records: int          # rows with an empty instruction OR response
    missing_instruction: int
    missing_response: int
    duplicate_records: int
    long_records: int
    conflicting_instructions: int
    long_chars_limit: int
    is_usable: bool
    messages: list[Message] = field(default_factory=list)

    def to_text(self) -> str:
        """Plain-ASCII report for consoles (the UI shows the same data with icons)."""
        lines = [
            "Dataset Analysis",
            "",
            f"File: {self.filename} ({format_size(self.size_bytes)})",
            f"Records: {self.total_records}",
            f"Valid: {self.valid_records}",
            f"Missing: {self.missing_records}",
            f"Duplicates: {self.duplicate_records}",
            "",
        ]
        lines += [f"{LEVEL_TAGS[m.level]} {m.text}" for m in self.messages]
        return "\n".join(lines)


@dataclass
class CleaningSummary:
    """What clean_dataset() removed."""

    original_records: int
    removed_missing: int
    removed_duplicates: int
    removed_long: int
    remaining_records: int


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def format_size(num_bytes: int) -> str:
    """Human-readable file size."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / 1024 ** 2:.1f} MB"


def load_dataset(data: bytes, filename: str) -> LoadedDataset:
    """Parse an uploaded file into a DataFrame with `instruction`/`response` columns.

    Raises DatasetError with a user-friendly message if the file cannot be used.
    """
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise DatasetError(
            f"Unsupported file type '{extension or 'none'}'. "
            "Please upload a CSV, JSON, or JSONL file."
        )
    if len(data) == 0:
        raise DatasetError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DatasetError(
            f"The file is {format_size(len(data))}; the limit is {format_size(MAX_FILE_BYTES)}."
        )

    text, encoding = _decode(data)
    if extension == ".csv":
        raw = _parse_csv(text)
    elif extension == ".jsonl":
        raw = _parse_jsonl(text)
    else:
        raw = _parse_json(text)
    return _standardize(raw, filename, len(data), encoding)


def _decode(data: bytes) -> tuple[str, str]:
    """Decode bytes as UTF-8 (BOM allowed), falling back to Windows-1252."""
    for label, codec in ENCODINGS:
        try:
            return data.decode(codec), label
        except UnicodeDecodeError:
            continue
    raise DatasetError(
        "The file's text encoding could not be recognised. "
        "Please re-save it as UTF-8 (in Excel: Save As > CSV UTF-8) and upload again."
    )


def _parse_csv(text: str) -> pd.DataFrame:
    """Read CSV as plain text so values such as 'NA' or 'None' are preserved."""
    try:
        return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The CSV file has no content.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetError(
            f"The CSV file could not be parsed ({exc}). "
            "Check for unbalanced quotes or rows with a different number of columns."
        ) from exc


def _parse_jsonl(text: str) -> pd.DataFrame:
    """Read JSON Lines: one JSON object per line."""
    records: list[Any] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"Line {number} is not valid JSON: {exc.msg}.") from exc
    return _records_to_frame(records)


def _parse_json(text: str) -> pd.DataFrame:
    """Read a JSON array of objects, or an object wrapping exactly one such array."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"The file is not valid JSON (line {exc.lineno}: {exc.msg}).") from exc
    if isinstance(payload, dict):
        lists = [value for value in payload.values() if isinstance(value, list)]
        if len(lists) != 1:
            raise DatasetError(
                "The JSON file should be a list of records, e.g. "
                '[{"instruction": "...", "response": "..."}, ...].'
            )
        payload = lists[0]
    if not isinstance(payload, list):
        raise DatasetError("The JSON file should contain a list of records.")
    return _records_to_frame(payload)


def _records_to_frame(records: list[Any]) -> pd.DataFrame:
    if not records:
        raise DatasetError("The file contains no records.")
    if not all(isinstance(record, dict) for record in records):
        raise DatasetError(
            'Every record must be an object such as {"instruction": "...", "response": "..."}.'
        )
    return pd.DataFrame(records)


def _to_text(value: Any) -> str:
    """Convert one cell to text. None/NaN become an empty string."""
    if isinstance(value, (list, dict, tuple, set)):
        raise DatasetError(
            "Instruction and response values must be plain text, "
            "but a list or object was found."
        )
    if pd.isna(value):
        return ""
    return value if isinstance(value, str) else str(value)


def _map_columns(columns: list[Any]) -> dict[str, Any]:
    """Find which original column holds the instruction and which the response."""
    lookup = {str(column).strip().lower(): column for column in columns}
    source: dict[str, Any] = {}
    for target, aliases in COLUMN_ALIASES.items():
        if target in lookup:
            source[target] = lookup[target]
            continue
        found = [alias for alias in aliases if alias in lookup]
        if len(found) == 1:
            source[target] = lookup[found[0]]
        elif len(found) > 1:
            raise DatasetError(
                f"Found several columns that could hold the {target}: "
                f"{', '.join(repr(alias) for alias in found)}. Keep only one of them."
            )
    missing = [target for target in COLUMN_ALIASES if target not in source]
    if missing:
        shown = ", ".join(repr(str(c)) for c in columns) or "none"
        raise DatasetError(
            f"Could not find the required column(s): {', '.join(missing)}. "
            f"Columns found: {shown}. Expected 'instruction' and 'response' "
            "(also accepted: question/answer, prompt/output)."
        )
    return source


def _standardize(raw: pd.DataFrame, filename: str, size_bytes: int, encoding: str) -> LoadedDataset:
    """Build the two-column standard DataFrame from the raw parsed file."""
    source = _map_columns(list(raw.columns))
    df = pd.DataFrame(
        {
            INSTRUCTION_COL: [_to_text(v) for v in raw[source[INSTRUCTION_COL]]],
            RESPONSE_COL: [_to_text(v) for v in raw[source[RESPONSE_COL]]],
        }
    )
    if df.empty:
        raise DatasetError("The file has the right columns but contains no data rows.")
    used = set(source.values())
    return LoadedDataset(
        df=df,
        filename=filename,
        size_bytes=size_bytes,
        encoding=encoding,
        column_mapping={str(original): std for std, original in source.items()},
        ignored_columns=[str(c) for c in raw.columns if c not in used],
    )


# ----------------------------------------------------------------------------
# Row-level checks (shared by analysis and cleaning so their numbers always agree)
# ----------------------------------------------------------------------------
def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace, used to detect duplicates."""
    return " ".join(text.lower().split())


def _row_flags(df: pd.DataFrame, long_chars: int) -> pd.DataFrame:
    """Boolean flags per row: missing_*, missing, duplicate, too_long.

    A row that is missing a value is never also counted as a duplicate, so every
    row falls into at most one of the removal categories.
    """
    instruction = df[INSTRUCTION_COL].astype(str).str.strip()
    response = df[RESPONSE_COL].astype(str).str.strip()

    flags = pd.DataFrame(index=df.index)
    flags["missing_instruction"] = instruction == ""
    flags["missing_response"] = response == ""
    flags["missing"] = flags["missing_instruction"] | flags["missing_response"]

    complete = ~flags["missing"]
    keys = instruction.map(_normalize) + "\x1f" + response.map(_normalize)
    flags["duplicate"] = keys.where(complete).duplicated(keep="first") & complete
    flags["too_long"] = (instruction.str.len() + response.str.len()) > long_chars
    return flags


def _count_conflicting_instructions(kept: pd.DataFrame) -> int:
    """Number of questions that appear more than once with different answers."""
    counts = kept[INSTRUCTION_COL].astype(str).map(_normalize).value_counts()
    return int((counts > 1).sum())


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyze_dataset(loaded: LoadedDataset, long_chars: int = DEFAULT_LONG_CHARS) -> DatasetReport:
    """Analyze a loaded dataset and produce a human-readable report."""
    if long_chars < 1:
        raise ValueError("long_chars must be at least 1")
    df = loaded.df
    flags = _row_flags(df, long_chars)
    keep = ~(flags["missing"] | flags["duplicate"])

    valid = int(keep.sum())
    missing_rows = int(flags["missing"].sum())
    missing_instruction = int(flags["missing_instruction"].sum())
    missing_response = int(flags["missing_response"].sum())
    duplicates = int(flags["duplicate"].sum())
    long_records = int((flags["too_long"] & keep).sum())
    conflicting = _count_conflicting_instructions(df[keep])

    messages = _structure_messages(loaded)
    messages += _quality_messages(
        missing_rows, missing_instruction, missing_response,
        duplicates, long_records, long_chars, conflicting,
    )
    size_message, usable = _size_message(valid)
    messages.append(size_message)

    return DatasetReport(
        filename=loaded.filename,
        size_bytes=loaded.size_bytes,
        total_records=len(df),
        valid_records=valid,
        missing_records=missing_rows,
        missing_instruction=missing_instruction,
        missing_response=missing_response,
        duplicate_records=duplicates,
        long_records=long_records,
        conflicting_instructions=conflicting,
        long_chars_limit=long_chars,
        is_usable=usable,
        messages=messages,
    )


def _structure_messages(loaded: LoadedDataset) -> list[Message]:
    messages = [
        Message(OK, f"Dataset structure detected ({len(loaded.df)} rows, "
                    "columns: instruction, response)")
    ]
    renamed = [f"'{orig}' -> {std}" for orig, std in loaded.column_mapping.items() if orig != std]
    if renamed:
        messages.append(Message(INFO, "Columns matched automatically: " + ", ".join(renamed)))
    if loaded.ignored_columns:
        messages.append(Message(INFO, "Extra columns ignored: "
                                + ", ".join(f"'{c}'" for c in loaded.ignored_columns)))
    if loaded.encoding != "utf-8":
        messages.append(Message(
            WARNING,
            f"File was not UTF-8 and was read as {loaded.encoding.title()}. "
            "Check that special characters look right in the preview.",
        ))
    return messages


def _quality_messages(
    missing_rows: int, missing_instruction: int, missing_response: int,
    duplicates: int, long_records: int, long_chars: int, conflicting: int,
) -> list[Message]:
    messages: list[Message] = []
    if missing_rows:
        messages.append(Message(
            WARNING,
            f"{missing_rows} row(s) contain missing values "
            f"(empty instruction: {missing_instruction}, empty response: {missing_response})",
        ))
    else:
        messages.append(Message(OK, "No missing values"))
    if duplicates:
        messages.append(Message(
            WARNING, f"{duplicates} duplicate row(s) found (the first copy of each is kept)"))
    else:
        messages.append(Message(OK, "No duplicate rows"))
    if long_records:
        messages.append(Message(
            WARNING,
            f"{long_records} row(s) are longer than {long_chars} characters "
            "and may be cut off during training",
        ))
    else:
        messages.append(Message(OK, f"No rows longer than {long_chars} characters"))
    if conflicting:
        messages.append(Message(
            WARNING,
            f"{conflicting} question(s) appear more than once with different answers "
            "(kept, but worth reviewing)",
        ))
    return messages


def _size_message(valid: int) -> tuple[Message, bool]:
    """Judge dataset size. Returns (message, is_usable_for_training)."""
    if valid < MIN_RECORDS_TO_TRAIN:
        return Message(
            ERROR,
            f"Only {valid} valid row(s) remain after cleaning; "
            f"at least {MIN_RECORDS_TO_TRAIN} are needed to train.",
        ), False
    if valid < RECOMMENDED_RECORDS:
        return Message(
            INFO,
            f"{valid} valid rows: fine for testing the workflow, "
            f"but {RECOMMENDED_RECORDS}+ rows give stronger results.",
        ), True
    return Message(OK, f"{valid} valid rows: a good size for a first LoRA run"), True


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
def clean_dataset(
    df: pd.DataFrame,
    drop_long: bool = False,
    long_chars: int = DEFAULT_LONG_CHARS,
) -> tuple[pd.DataFrame, CleaningSummary]:
    """Remove rows with missing values and duplicates (optionally very long rows).

    Whitespace around instructions and responses is trimmed; inner line breaks
    are kept. The returned frame has only the two standard columns and a fresh index.
    """
    absent = [col for col in STANDARD_COLUMNS if col not in df.columns]
    if absent:
        raise DatasetError(f"Cannot clean: missing column(s) {', '.join(absent)}.")

    flags = _row_flags(df, long_chars)
    missing, duplicate = flags["missing"], flags["duplicate"]
    long_only = flags["too_long"] & ~missing & ~duplicate

    remove = missing | duplicate
    if drop_long:
        remove = remove | long_only

    cleaned = df.loc[~remove, list(STANDARD_COLUMNS)].copy()
    for column in STANDARD_COLUMNS:
        cleaned[column] = cleaned[column].astype(str).str.strip()
    cleaned = cleaned.reset_index(drop=True)

    summary = CleaningSummary(
        original_records=len(df),
        removed_missing=int(missing.sum()),
        removed_duplicates=int(duplicate.sum()),
        removed_long=int(long_only.sum()) if drop_long else 0,
        remaining_records=len(cleaned),
    )
    return cleaned, summary