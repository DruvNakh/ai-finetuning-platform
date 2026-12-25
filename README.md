# No-Code AI Fine-Tuning Platform

Local no-code tool to fine-tune a small LLM (Qwen2.5-0.5B-Instruct) with LoRA on your own
Q&A dataset. Built for a 4 GB NVIDIA GPU (GTX 1650) on Windows. MVP / academic project.

See PROJECT_NOTES.md for setup, architecture, results and status.

## Quick start
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt
    streamlit run app.py

## Status
Dashboard, Dataset and Model pages are written. Training and evaluation run from the
command line. Train, Evaluate and Chat pages are not built yet.

Sample datasets are synthetic, written with AI assistance, and not expert-reviewed.