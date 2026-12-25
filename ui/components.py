"""Small shared UI pieces: status messages with consistent icons."""

from __future__ import annotations

import streamlit as st

from utils.dataset_validator import ERROR, INFO, OK, WARNING, Message

ICONS = {OK: "✓", INFO: "ℹ", WARNING: "⚠", ERROR: "✕"}
_RENDERERS = {OK: st.success, INFO: st.info, WARNING: st.warning, ERROR: st.error}


def status(level: str, text: str) -> None:
    """Show a coloured status line: ✓ ready, ℹ note, ⚠ warning, ✕ error."""
    _RENDERERS[level](f"{ICONS[level]} {text}")


def show_message(message: Message) -> None:
    """Show one line of a dataset report."""
    status(message.level, message.text)