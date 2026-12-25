"""Inference helpers shared by evaluation and the chat page.

load_inference_model() loads the fp16 base model, optionally with a LoRA adapter.
generate_answer() produces one greedy answer and reports whether it ended on its own.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from config import MODEL_CACHE_DIR
from utils.gpu_utils import require_cuda

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# The files training/train.py verifies when it saves an adapter.
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
Tokenizer = Any


class ModelLoadError(RuntimeError):
    """A model or adapter could not be loaded. The message is written for end users."""


@dataclass(frozen=True)
class GeneratedAnswer:
    """One generated answer."""

    text: str
    new_tokens: int
    stopped_naturally: bool   # False means the answer was cut off at the token limit
    seconds: float


def load_inference_model(
    hf_id: str,
    adapter_dir: Optional[Path] = None,
    local_files_only: bool = False,
):
    """Load the fp16 base model onto the GPU in eval mode, with a LoRA adapter if given."""
    from transformers import AutoModelForCausalLM

    if adapter_dir is not None:
        adapter_dir = Path(adapter_dir)
        missing = [name for name in ADAPTER_FILES if not (adapter_dir / name).is_file()]
        if missing:
            raise ModelLoadError(
                f"The adapter folder '{adapter_dir.name}' is incomplete "
                f"(missing: {', '.join(missing)}). Train the adapter again."
            )
    require_cuda()
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        cache_dir=MODEL_CACHE_DIR,
        dtype=torch.float16,
        local_files_only=local_files_only,
    )
    model.to("cuda")
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    return model


def _stop_token_ids(model, tokenizer: Tokenizer) -> set[int]:
    """Token ids that end a generation (from the model's config plus the tokenizer)."""
    ids: set[int] = set()
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(configured, int):
        ids.add(configured)
    elif configured:
        ids.update(int(token) for token in configured)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


@torch.no_grad()
def generate_answer(
    model,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 120,
) -> GeneratedAnswer:
    """Greedy-decode an answer for an already-formatted chat prompt."""
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16):
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    new_ids = output_ids[0][inputs["input_ids"].shape[1]:].tolist()
    stop_ids = _stop_token_ids(model, tokenizer)
    return GeneratedAnswer(
        text=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        new_tokens=len(new_ids),
        stopped_naturally=any(token in stop_ids for token in new_ids),
        seconds=elapsed,
    )