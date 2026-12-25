"""Dataset page: upload, validate, clean and prepare (split + tokenize)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from config import DATA_DIR, DEFAULT_PRESET_KEY, DEFAULT_TEST_FRACTION, MODELS, PRESETS, PROJECT_ROOT
from training.preprocess import TokenStats, count_overlap, prepare_dataset, save_splits, truncation_table
from ui.components import show_message, status
from ui.state import reset_dataset_state
from utils.dataset_validator import (
    DEFAULT_LONG_CHARS,
    ERROR,
    MIN_RECORDS_TO_TRAIN,
    OK,
    DatasetError,
    DatasetReport,
    LoadedDataset,
    analyze_dataset,
    clean_dataset,
    format_size,
    load_dataset,
)
from utils.model_utils import load_tokenizer

SAMPLE_PATH = DATA_DIR / "sample_agriculture.csv"
PREVIEW_ROWS = 10


@st.cache_resource(show_spinner="Loading the tokenizer...")
def get_tokenizer(hf_id: str):
    """Load the tokenizer once per app session."""
    return load_tokenizer(hf_id)


# ----------------------------------------------------------------------------
# Step 1: upload
# ----------------------------------------------------------------------------
def _ingest(data: bytes, filename: str) -> None:
    """Parse a file into session state, or record a friendly error."""
    reset_dataset_state()
    try:
        st.session_state.loaded = load_dataset(data, filename)
    except DatasetError as exc:
        st.session_state.load_error = str(exc)


def _upload_section() -> None:
    uploaded = st.file_uploader("Upload a dataset (CSV, JSON or JSONL)", type=["csv", "json", "jsonl"])
    if uploaded is not None:
        data = uploaded.getvalue()
        upload_id = f"{uploaded.name}:{hashlib.sha256(data).hexdigest()}"
        if upload_id != st.session_state.upload_id:   # only react to a NEW file
            st.session_state.upload_id = upload_id
            _ingest(data, uploaded.name)
    if SAMPLE_PATH.is_file() and st.button("Use the sample agriculture dataset"):
        _ingest(SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name)
    if st.session_state.load_error:
        status(ERROR, st.session_state.load_error)


# ----------------------------------------------------------------------------
# Steps 1-2: the file and its validation
# ----------------------------------------------------------------------------
def _file_section(loaded: LoadedDataset) -> None:
    st.subheader("1. Your file")
    st.markdown(f"**{loaded.filename}** · {len(loaded.df):,} records · {format_size(loaded.size_bytes)}")
    used = ", ".join(f"'{orig}' → {std}" for orig, std in loaded.column_mapping.items())
    ignored = f" · ignored: {', '.join(loaded.ignored_columns)}" if loaded.ignored_columns else ""
    st.caption(f"Columns used: {used}{ignored}")
    st.dataframe(loaded.df.head(PREVIEW_ROWS), hide_index=True)


def _validation_section(loaded: LoadedDataset) -> DatasetReport:
    st.subheader("2. Validation")
    report = analyze_dataset(loaded, DEFAULT_LONG_CHARS)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", report.total_records)
    c2.metric("Valid", report.valid_records)
    c3.metric("Missing", report.missing_records)
    c4.metric("Duplicates", report.duplicate_records)
    for message in report.messages:
        show_message(message)
    return report


# ----------------------------------------------------------------------------
# Step 3: cleaning
# ----------------------------------------------------------------------------
def _clean_section(loaded: LoadedDataset, report: DatasetReport) -> None:
    ss = st.session_state
    st.subheader("3. Clean")
    drop_long = st.checkbox(
        f"Also remove rows longer than {DEFAULT_LONG_CHARS} characters ({report.long_records} found)",
        value=False, disabled=report.long_records == 0,
    )
    if st.button("Clean dataset"):
        ss.cleaned_df, ss.cleaning_summary = clean_dataset(loaded.df, drop_long=drop_long)
        ss.prepared, ss.split_paths = None, None   # an older preparation is now out of date

    summary, cleaned = ss.cleaning_summary, ss.cleaned_df
    if summary is None:
        return
    status(OK, f"Cleaned: kept {summary.remaining_records} of {summary.original_records} rows "
               f"(removed {summary.removed_missing} with missing values, "
               f"{summary.removed_duplicates} duplicates, {summary.removed_long} long)")
    if len(cleaned) < MIN_RECORDS_TO_TRAIN:
        status(ERROR, f"Only {len(cleaned)} usable row(s) remain; at least {MIN_RECORDS_TO_TRAIN} are needed.")
    st.dataframe(cleaned.head(PREVIEW_ROWS), hide_index=True)


# ----------------------------------------------------------------------------
# Step 4: prepare (split + tokenize)
# ----------------------------------------------------------------------------
def _stat_column(stats: TokenStats) -> dict[str, str]:
    return {
        "Rows": str(stats.examples),
        "Usable": str(stats.usable),
        "Skipped (prompt fills the limit)": str(stats.skipped),
        "Cut off at the limit": str(stats.truncated),
        "Tokens per example: min": str(stats.min_tokens),
        "mean": f"{stats.mean_tokens:.0f}",
        "median": f"{stats.median_tokens:.0f}",
        "95th percentile": str(stats.p95_tokens),
        "max": str(stats.max_tokens),
        "Answer tokens (trained on)": str(stats.answer_tokens),
    }


def _show_prepared(tokenizer) -> None:
    ss = st.session_state
    p = ss.prepared
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training rows", len(p.train_examples))
    c2.metric("Test rows", len(p.test_examples))
    c3.metric("Questions in both", count_overlap(p.train_df, p.test_df))
    c4.metric("Max length (tokens)", p.max_length)
    status(OK, "Prepared. Test rows are kept apart and are never used for training.")
    st.dataframe(pd.DataFrame({"Train": _stat_column(p.train_stats), "Test": _stat_column(p.test_stats)}))

    every = p.train_examples + p.test_examples
    cuts = truncation_table(every)
    st.caption("Rows that would be cut off at each maximum length: "
               + ", ".join(f"{limit}: {count}" for limit, count in cuts.items()))
    if ss.split_paths:
        st.caption("Saved: " + " and ".join(str(path.relative_to(PROJECT_ROOT)) for path in ss.split_paths))

    with st.expander("What the model sees (first training example)"):
        example = p.train_examples[0]
        split = example.prompt_length
        st.markdown("**Prompt** (not trained on)")
        st.code(tokenizer.decode(example.input_ids[:split], skip_special_tokens=False), language=None)
        st.markdown("**Answer** (trained on, ends with the stop token)")
        st.code(tokenizer.decode(example.input_ids[split:], skip_special_tokens=False), language=None)


def _prepare_section(loaded: LoadedDataset) -> None:
    ss = st.session_state
    st.subheader("4. Prepare for training")
    cleaned = ss.cleaned_df
    if cleaned is None:
        status("info", "Clean the dataset first.")
        return
    if len(cleaned) < MIN_RECORDS_TO_TRAIN:
        return

    spec = MODELS[ss.model_key]
    max_length = PRESETS[DEFAULT_PRESET_KEY].settings.max_length
    with st.expander("Advanced settings"):
        test_percent = st.slider("Share of rows held out for testing (%)", 10, 30,
                                 round(100 * DEFAULT_TEST_FRACTION), step=5)
    st.caption(f"Uses the {spec.display_name} tokenizer · maximum length {max_length} tokens")

    if st.button("Prepare for training", type="primary"):
        try:
            with st.spinner("Splitting and tokenizing..."):
                tokenizer = get_tokenizer(spec.hf_id)
                prepared = prepare_dataset(cleaned, tokenizer, max_length, test_percent / 100)
                paths = save_splits(prepared.train_df, prepared.test_df, Path(loaded.filename).stem)
        except (ValueError, OSError) as exc:
            status(ERROR, f"Could not prepare the dataset: {exc}")
            return
        ss.prepared, ss.split_paths = prepared, paths

    if ss.prepared is not None:
        _show_prepared(get_tokenizer(spec.hf_id))


# ----------------------------------------------------------------------------
def render() -> None:
    st.title("Dataset")
    st.caption("Upload a file with a question column (instruction) and an answer column (response).")
    _upload_section()
    loaded = st.session_state.loaded
    if loaded is None:
        return
    _file_section(loaded)
    report = _validation_section(loaded)
    _clean_section(loaded, report)
    _prepare_section(loaded)