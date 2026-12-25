"""Session state: one place that defines every value the pages share."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_MODEL_KEY, DEFAULT_PRESET_KEY

# Everything produced from an uploaded dataset. Cleared when a new dataset is loaded.
DATASET_KEYS = ("loaded", "load_error", "cleaned_df", "cleaning_summary", "prepared", "split_paths")

DEFAULTS: dict = {
    **{key: None for key in DATASET_KEYS},
    "upload_id": None,
    "model_key": DEFAULT_MODEL_KEY,
    "preset_key": DEFAULT_PRESET_KEY,
}


def init_state() -> None:
    """Create any missing session values (safe to call on every rerun)."""
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def reset_dataset_state() -> None:
    """Forget the current dataset and everything derived from it."""
    for key in DATASET_KEYS:
        st.session_state[key] = None