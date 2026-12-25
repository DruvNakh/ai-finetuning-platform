"""Model and tokenizer helpers."""

from __future__ import annotations

import os

import torch

from config import MODEL_CACHE_DIR
from utils.gpu_utils import require_cuda

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def load_tokenizer(hf_id: str, local_files_only: bool = False):
    """Load a tokenizer from the local cache (downloading it if allowed).

    Sets a pad token if the tokenizer lacks one, so batching always works.
    """
    from transformers import AutoTokenizer  # late import keeps config imports cheap

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        hf_id, cache_dir=MODEL_CACHE_DIR, local_files_only=local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(
    hf_id: str,
    gradient_checkpointing: bool = False,
    local_files_only: bool = False,
):
    """Load the base model onto the GPU in fp16, configured for LoRA training.

    fp16 is used because the GTX 1650 has no native bf16. Gradient checkpointing
    trades speed for lower memory use.
    """
    from transformers import AutoModelForCausalLM

    require_cuda()
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        cache_dir=MODEL_CACHE_DIR,
        dtype=torch.float16,
        local_files_only=local_files_only,
    )
    model.to("cuda")
    model.config.use_cache = False  # required for training and checkpointing
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model