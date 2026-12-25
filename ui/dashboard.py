"""Dashboard: current dataset, model, GPU, adapters and latest evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import MODELS
from ui.components import status
from utils.adapter_store import AdapterStoreError, AdapterSummary, latest_evaluation, list_adapters
from utils.dataset_validator import ERROR, INFO, OK, WARNING
from utils.gpu_utils import gpu_summary


def _status_panel(adapters: list[AdapterSummary]) -> None:
    ss = st.session_state
    spec = MODELS[ss.model_key]
    loaded, prepared = ss.loaded, ss.prepared

    if prepared is not None:
        status(OK, f"Dataset: {loaded.filename} is prepared "
                   f"({len(prepared.train_examples)} train / {len(prepared.test_examples)} test rows)")
    elif loaded is not None:
        status(WARNING, f"Dataset: {loaded.filename} is loaded but not prepared yet (open the Dataset page)")
    else:
        status(INFO, "Dataset: none loaded yet (open the Dataset page)")

    status(OK, f"Model: {spec.display_name} ({spec.status})")

    gpu = gpu_summary()
    if gpu.available:
        status(OK, f"GPU: {gpu.name} ({gpu.total_gib:.1f} GiB)")
    else:
        status(ERROR, f"GPU: {gpu.message}")

    ready = [a for a in adapters if a.ready and a.problem is None]
    if ready:
        newest = ready[0]
        status(OK, f"Adapters: {len(ready)} trained. Newest: '{newest.name}'")
    elif adapters:
        status(WARNING, "Adapters: folders were found, but none is complete (see the table below)")
    else:
        status(INFO, "Adapters: none trained yet")


def _latest_evaluation_panel() -> None:
    try:
        evaluation = latest_evaluation()
    except AdapterStoreError as exc:
        status(WARNING, str(exc))
        return
    if evaluation is None:
        status(INFO, "Latest evaluation: none yet")
        return

    base, tuned = evaluation["base"], evaluation["tuned"]
    count = evaluation["generated_examples"]
    st.subheader(f"Latest evaluation: {evaluation['adapter_name']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Base model test loss", f"{base['test_loss']:.4f}")
    c2.metric("Fine-tuned test loss", f"{tuned['test_loss']:.4f}",
              f"{evaluation['loss_change_percent']:+.1f}%", delta_color="inverse")
    c3.metric("Answers that ended on their own (base → tuned)",
              f"{base['stopped_naturally']}/{count} → {tuned['stopped_naturally']}/{count}")
    st.caption(
        f"Test loss is measured on {evaluation['loss_examples']} held-out rows (lower is better). "
        f"Word-overlap F1 with the reference answers over {count} questions: "
        f"{base['mean_f1']:.3f} → {tuned['mean_f1']:.3f}. Overlap is not accuracy, and it is "
        "influenced by answer length. Read the answers on the Evaluate page."
    )


def _adapters_panel(adapters: list[AdapterSummary]) -> None:
    if not adapters:
        return
    st.subheader("Trained adapters")
    rows = []
    for a in adapters:
        rows.append({
            "Name": a.name,
            "Status": "✓ Ready" if a.problem is None else f"⚠ {a.problem}",
            "Mode": a.preset or "-",
            "Dataset": a.dataset or "-",
            "Trained (UTC)": a.trained_utc[:16].replace("T", " ") if a.trained_utc else "-",
            "Train / test rows": f"{a.train_examples} / {a.test_examples}" if a.train_examples else "-",
            "Loss before → after": (f"{a.val_loss_before:.4f} → {a.val_loss_after:.4f}"
                                    if a.val_loss_before is not None and a.val_loss_after is not None else "-"),
            "Evaluated": "yes" if a.evaluated else "no",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def render() -> None:
    st.title("Dashboard")
    st.caption("Everything here is read from your current session and from files written by real runs.")
    adapters = list_adapters()
    _status_panel(adapters)
    _latest_evaluation_panel()
    _adapters_panel(adapters)