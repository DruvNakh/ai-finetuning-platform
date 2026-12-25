"""No-Code AI Fine-Tuning Platform: the Streamlit entry point.

Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="No-Code AI Fine-Tuning", layout="wide")

from config import MODELS  # noqa: E402
from ui import dashboard, dataset_page, model_page  # noqa: E402
from ui.state import init_state  # noqa: E402

PAGES = {
    "Dashboard": dashboard.render,
    "Dataset": dataset_page.render,
    "Model": model_page.render,
}

init_state()
st.sidebar.title("AI Fine-Tuning")
st.sidebar.caption("Customize a small language model without writing code.")
page = st.sidebar.radio("Navigate", list(PAGES))

loaded = st.session_state.loaded
st.sidebar.divider()
st.sidebar.caption(f"Dataset: {loaded.filename if loaded else 'none'}")
st.sidebar.caption(f"Model: {MODELS[st.session_state.model_key].display_name}")

PAGES[page]()