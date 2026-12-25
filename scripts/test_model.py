"""Model-loading and inference test for the No-Code Fine-Tuning Platform.

Loads a small instruction-tuned model onto the GPU in fp16, measures real VRAM
usage, and generates answers to two sample questions. It never falls back to
CPU: if CUDA is unavailable it stops with a clear message.

Usage:
    python scripts/test_model.py
    python scripts/test_model.py --dtype fp32          # fallback if fp16 misbehaves
    python scripts/test_model.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

# Must be set before importing huggingface libraries (Windows has no symlinks
# by default and would print a long warning otherwise).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# ----------------------------------------------------------------------------
# Configuration (relative paths only)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CACHE_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GIB = 1024 ** 3

SYSTEM_PROMPT = "You are a helpful assistant."
TEST_QUESTIONS = (
    "What is crop rotation and why is it useful?",
    "What causes nitrogen deficiency in plants?",
)


def gib(num_bytes: float) -> str:
    """Format a byte count as GiB with two decimals."""
    return f"{num_bytes / GIB:.2f} GiB"


def require_cuda() -> None:
    """Stop with a clear message if CUDA is unavailable (no silent CPU fallback)."""
    if not torch.cuda.is_available():
        print("[FAIL] CUDA is not available. Run scripts/check_gpu.py to diagnose.")
        print("       This project deliberately does not fall back to CPU.")
        sys.exit(1)


def load_model_and_tokenizer(model_name: str, dtype: torch.dtype):
    """Download (first run only) and load tokenizer and model onto the GPU."""
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=MODEL_CACHE_DIR)

    print(f"Loading model in {dtype} (first run downloads ~1 GB)...")
    start = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=MODEL_CACHE_DIR, dtype=dtype
        )
    except TypeError:
        # Older transformers versions call this argument torch_dtype.
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=MODEL_CACHE_DIR, torch_dtype=dtype
        )
    model.to("cuda")
    model.eval()
    print(f"Model ready on GPU in {time.perf_counter() - start:.1f} s")
    return model, tokenizer


def generate_answer(model, tokenizer, question: str, max_new_tokens: int) -> tuple[str, int, float]:
    """Generate one answer with greedy decoding. Returns (text, new_tokens, seconds)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text, int(new_tokens.shape[0]), elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Model load + inference test")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    args = parser.parse_args()

    print("=" * 64)
    print("Model Loading + Inference Test")
    print("=" * 64)
    require_cuda()
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    print(f"PyTorch       : {torch.__version__}")
    print(f"Transformers  : {transformers.__version__}")
    print(f"GPU           : {torch.cuda.get_device_name(0)}")
    free_before, total = torch.cuda.mem_get_info()
    print(f"Free VRAM     : {gib(free_before)} of {gib(total)} (before loading)")
    print(f"Model cache   : {MODEL_CACHE_DIR}")
    print("-" * 64)

    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_model_and_tokenizer(args.model, dtype)

    param_count = sum(p.numel() for p in model.parameters())
    print("-" * 64)
    print(f"Parameters             : {param_count / 1e6:.1f} M")
    print(f"Model device / dtype   : {next(model.parameters()).device} / "
          f"{next(model.parameters()).dtype}")
    print(f"VRAM allocated (model) : {gib(torch.cuda.memory_allocated())}")
    print("-" * 64)

    try:
        for number, question in enumerate(TEST_QUESTIONS, start=1):
            print(f"\nQ{number}: {question}")
            text, new_tokens, seconds = generate_answer(
                model, tokenizer, question, args.max_new_tokens
            )
            print(f"A{number}: {text}")
            speed = new_tokens / seconds if seconds > 0 else 0.0
            print(f"    [{new_tokens} tokens in {seconds:.1f} s = {speed:.1f} tokens/s]")
            if not text:
                print("[FAIL] Empty response. Try: python scripts/test_model.py --dtype fp32")
                return 1
    except torch.cuda.OutOfMemoryError:
        print("[FAIL] CUDA out of memory during generation. Close GPU-heavy apps and retry.")
        return 1
    except RuntimeError as exc:
        print(f"[FAIL] Generation error: {exc}")
        print("       If this mentions inf/nan, fp16 is unstable for this model. "
              "Retry with: python scripts/test_model.py --dtype fp32")
        return 1

    print("\n" + "=" * 64)
    print(f"Peak VRAM during test  : {gib(torch.cuda.max_memory_allocated())}")
    print(f"Peak VRAM (reserved)   : {gib(torch.cuda.max_memory_reserved())}")
    print("=" * 64)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("[ OK ] Model loaded, generated text, and GPU memory was released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())