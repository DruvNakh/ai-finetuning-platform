"""Model page: choose the base model and check the GPU."""

from __future__ import annotations

import streamlit as st

from config import MODELS
from ui.components import status
from utils.dataset_validator import ERROR, INFO, OK, WARNING
from utils.gpu_utils import CudaUnavailableError, gpu_memory, gpu_summary, require_cuda, to_gib


def _label(key: str) -> str:
    spec = MODELS[key]
    return f"{spec.display_name} ({spec.status})"


def render() -> None:
    ss = st.session_state
    st.title("Model")
    st.caption("Choose the small model that will be customized with your data.")

    keys = list(MODELS)
    choice = st.radio("Select base model", keys, index=keys.index(ss.model_key), format_func=_label)
    if choice != ss.model_key:
        ss.model_key = choice
        ss.prepared, ss.split_paths = None, None   # tokenized data belongs to one model
        st.rerun()

    spec = MODELS[choice]
    st.write(spec.description)
    st.caption(f"Hugging Face id: {spec.hf_id}")
    if spec.verified_locally:
        status(OK, "Verified on this project's target GPU (GTX 1650, 4 GB): loads and LoRA-trains.")
    else:
        status(WARNING, "Experimental: not yet verified on the target GPU.")
    status(INFO, "Only models tested on the target GPU are offered. More are added after they are verified.")

    st.subheader("GPU")
    gpu = gpu_summary()
    if not gpu.available:
        status(ERROR, gpu.message)
        return
    status(OK, f"{gpu.name} · {gpu.total_gib:.1f} GiB total")
    if st.button("Check free GPU memory"):
        try:
            require_cuda()
            memory = gpu_memory()
        except CudaUnavailableError as exc:
            status(ERROR, str(exc))
            return
        st.write(f"Free: **{to_gib(memory.free):.2f} GiB** of {to_gib(memory.total):.2f} GiB")
        st.caption("Reading this starts the GPU context (about 0.7 GiB on your machine), which "
                   "training needs anyway. Close other GPU-heavy programs for the most free memory.")