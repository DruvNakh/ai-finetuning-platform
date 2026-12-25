"""Tiny LoRA training smoke test for the No-Code Fine-Tuning Platform.

Trains a LoRA adapter on 12 hard-coded agriculture Q&A pairs, evaluates on
4 held-out pairs before and after training, saves the adapter, and reports
REAL measurements (loss, peak VRAM, time). Nothing here is simulated.

Usage:
    python scripts/test_lora.py
    python scripts/test_lora.py --epochs 3          # stronger learning signal
    python scripts/test_lora.py --grad-ckpt         # lower VRAM, slower
    python scripts/test_lora.py --all-linear        # LoRA on MLP layers too
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# ----------------------------------------------------------------------------
# Configuration (relative paths only)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CACHE_DIR = PROJECT_ROOT / "models"
ADAPTER_DIR = PROJECT_ROOT / "adapters" / "_smoke_test"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = "You are a helpful assistant."
GIB = 1024 ** 3
SEED = 42

# 16 short agriculture Q&A pairs: first 12 train, last 4 held out.
QA_PAIRS: list[tuple[str, str]] = [
    ("What is crop rotation?",
     "Crop rotation is the practice of growing different crops in the same field in a planned sequence over seasons or years. It maintains soil fertility and breaks pest and disease cycles."),
    ("What is drip irrigation?",
     "Drip irrigation delivers water slowly and directly to the root zone through tubes with small emitters. It reduces water loss from evaporation and runoff."),
    ("Why is soil testing important?",
     "Soil testing measures pH, nutrient levels, and organic matter. This lets farmers apply the right amount of fertilizer and lime instead of guessing, which saves money and prevents over-application."),
    ("What causes nitrogen deficiency in plants?",
     "Common causes are low soil organic matter, nitrogen leaching after heavy rain or over-irrigation, and crop residues that tie up nitrogen. The typical symptom is yellowing of the older, lower leaves and stunted growth."),
    ("What is compost?",
     "Compost is decomposed organic matter such as crop residues, manure, and kitchen waste. It improves soil structure, water retention, and nutrient supply."),
    ("What is integrated pest management?",
     "Integrated pest management combines regular field scouting, resistant varieties, crop rotation, biological control, and targeted pesticide use only when pest numbers pass a set threshold."),
    ("What is soil pH and why does it matter?",
     "Soil pH measures how acidic or alkaline the soil is. It controls nutrient availability, and most crops grow best in a range of about 6.0 to 7.0."),
    ("What is a cover crop?",
     "A cover crop is grown between main crops to protect and improve the soil. It reduces erosion, suppresses weeds, and can add organic matter or nitrogen."),
    ("What is mulching?",
     "Mulching is covering the soil surface with straw, leaves, or plastic film. It conserves moisture, moderates soil temperature, and suppresses weeds."),
    ("What is late blight?",
     "Late blight is a disease of potato and tomato caused by Phytophthora infestans. It causes dark, water-soaked lesions on leaves and rots tubers, and it spreads fastest in cool, wet weather."),
    ("How can farmers reduce soil erosion?",
     "Farmers can use contour plowing, terracing, cover crops, reduced tillage, and windbreaks. All of these keep the soil covered or slow the runoff of water and wind."),
    ("What does phosphorus do in plants?",
     "Phosphorus supports root development, flowering, and energy transfer inside the plant. Deficiency often shows as purplish leaves and slow growth."),
    # ---- held-out examples (never used for training) ----
    ("Why are legumes used in crop rotation?",
     "Legumes host rhizobia bacteria in their root nodules that fix nitrogen from the air. This adds nitrogen to the soil for the following crop."),
    ("What is waterlogging?",
     "Waterlogging happens when soil is saturated and pore spaces fill with water, depriving roots of oxygen. It causes yellowing leaves, root rot, and poor yields."),
    ("What is sprinkler irrigation?",
     "Sprinkler irrigation sprays water over the crop through pressurized nozzles, similar to rainfall. It suits many crops and uneven land but loses more water to evaporation than drip systems."),
    ("What are the signs of potassium deficiency?",
     "Potassium deficiency typically shows as yellowing and scorching along the edges of older leaves, along with weak stems and poor fruit quality."),
]
NUM_HELD_OUT = 4


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def gib(num_bytes: float) -> str:
    """Format a byte count as GiB with two decimals."""
    return f"{num_bytes / GIB:.2f} GiB"


def require_cuda() -> None:
    """Stop with a clear message if CUDA is unavailable (no silent CPU fallback)."""
    if not torch.cuda.is_available():
        print("[FAIL] CUDA is not available. Run scripts/check_gpu.py to diagnose.")
        sys.exit(1)


def build_example(tokenizer, question: str, answer: str, max_len: int) -> dict:
    """Tokenize one Q&A pair with the chat template.

    Labels are -100 (ignored) for the prompt, so the loss is computed on the
    answer tokens only.
    """
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = prompt + answer + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_len]
    labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[: len(full_ids)]
    return {
        "input_ids": torch.tensor([full_ids], device="cuda"),
        "attention_mask": torch.ones(1, len(full_ids), dtype=torch.long, device="cuda"),
        "labels": torch.tensor([labels], device="cuda"),
        "num_answer_tokens": sum(1 for label in labels[1:] if label != -100),
    }


def forward_loss(model, example: dict) -> torch.Tensor:
    """Run one forward pass under fp16 autocast and return the loss."""
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(
            input_ids=example["input_ids"],
            attention_mask=example["attention_mask"],
            labels=example["labels"],
        )
    return output.loss


@torch.no_grad()
def evaluate_loss(model, examples: list[dict]) -> float:
    """Token-weighted mean loss over answer tokens (lower is better)."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for example in examples:
        tokens = example["num_answer_tokens"]
        if tokens == 0:
            continue
        total_loss += forward_loss(model, example).item() * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def generate_answer(model, tokenizer, question: str, max_new_tokens: int = 100) -> str:
    """Greedy-decode an answer for one question."""
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_base(model_name: str, grad_ckpt: bool):
    """Load tokenizer and fp16 base model onto the GPU."""
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=MODEL_CACHE_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, cache_dir=MODEL_CACHE_DIR, dtype=torch.float16
    ).to("cuda")
    model.config.use_cache = False  # required for training / checkpointing
    if grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model, tokenizer


def apply_lora(model, rank: int, alpha: int, dropout: float, all_linear: bool):
    """Wrap the frozen base model with LoRA adapters."""
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if all_linear:
        targets += ["gate_proj", "up_proj", "down_proj"]
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def report_parameters(model) -> list[torch.nn.Parameter]:
    """Print trainable vs frozen parameters and return the trainable list."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    dtypes = sorted({str(p.dtype) for p in trainable})
    print(f"Trainable parameters : {n_train:,} ({100 * n_train / n_total:.3f}% of {n_total:,})")
    print(f"Trainable dtype      : {', '.join(dtypes)}")
    if any(p.dtype != torch.float32 for p in trainable):
        print("[WARN] Some trainable weights are not fp32; GradScaler may fail.")
    return trainable


def train(model, trainable, examples, epochs: int, accum: int, lr: float) -> list[float]:
    """Manual LoRA training loop. Returns the loss of every micro-step."""
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    losses: list[float] = []
    micro_total = epochs * len(examples)
    micro_done = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        order = list(range(len(examples)))
        random.shuffle(order)
        for index in order:
            loss = forward_loss(model, examples[index])
            if not torch.isfinite(loss):
                raise RuntimeError("Loss became NaN/Inf. fp16 may be unstable; try a lower --lr.")
            scaler.scale(loss / accum).backward()
            micro_done += 1
            losses.append(loss.item())

            if micro_done % accum == 0 or micro_done == micro_total:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if micro_done % 4 == 0 or micro_done == micro_total:
                elapsed = time.perf_counter() - start
                print(f"  epoch {epoch}/{epochs}  step {micro_done}/{micro_total}  "
                      f"loss {loss.item():.4f}  "
                      f"VRAM {gib(torch.cuda.memory_allocated())}  "
                      f"elapsed {elapsed:.1f}s")
    return losses


def main() -> int:
    parser = argparse.ArgumentParser(description="Tiny LoRA training smoke test")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--all-linear", action="store_true")
    args = parser.parse_args()

    print("=" * 64)
    print("Tiny LoRA Training Test")
    print("=" * 64)
    require_cuda()
    random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"PyTorch {torch.__version__} | Transformers {transformers.__version__} | PEFT {peft.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Settings: epochs={args.epochs} lr={args.lr} rank={args.rank} alpha={args.alpha} "
          f"dropout={args.dropout} batch=1 accum={args.accum} max_len={args.max_len} "
          f"grad_ckpt={args.grad_ckpt} all_linear={args.all_linear}")
    print("-" * 64)

    try:
        model, tokenizer = load_base(args.model, args.grad_ckpt)
        print(f"Base model loaded. VRAM: {gib(torch.cuda.memory_allocated())}")
        model = apply_lora(model, args.rank, args.alpha, args.dropout, args.all_linear)
        trainable = report_parameters(model)

        all_examples = [build_example(tokenizer, q, a, args.max_len) for q, a in QA_PAIRS]
        train_examples = all_examples[:-NUM_HELD_OUT]
        held_out = all_examples[-NUM_HELD_OUT:]
        lengths = [e["input_ids"].shape[1] for e in all_examples]
        print(f"Train: {len(train_examples)} | Held-out: {len(held_out)} | "
              f"Token length min/max: {min(lengths)}/{max(lengths)} (limit {args.max_len})")
        print("-" * 64)

        loss_before = evaluate_loss(model, held_out)
        print(f"Held-out loss BEFORE training: {loss_before:.4f}")
        print("(LoRA B-matrices start at zero, so this equals the base model's loss.)")
        print("-" * 64)

        print("Training...")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        losses = train(model, trainable, train_examples, args.epochs, args.accum, args.lr)
        seconds = time.perf_counter() - start
        peak_train = torch.cuda.max_memory_allocated()

        loss_after = evaluate_loss(model, held_out)
        print("-" * 64)
        print(f"Training time          : {seconds:.1f} s for {len(losses)} micro-steps "
              f"({seconds / len(losses):.2f} s/step)")
        print(f"Peak VRAM in training  : {gib(peak_train)} (reserved {gib(torch.cuda.max_memory_reserved())})")
        print(f"Mean loss first 4 steps: {sum(losses[:4]) / len(losses[:4]):.4f}")
        print(f"Mean loss last 4 steps : {sum(losses[-4:]) / len(losses[-4:]):.4f}")
        print(f"Held-out loss BEFORE   : {loss_before:.4f}")
        print(f"Held-out loss AFTER    : {loss_after:.4f}")

        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ADAPTER_DIR)
        saved = sorted(p.name for p in ADAPTER_DIR.iterdir())
        print(f"Adapter saved to       : {ADAPTER_DIR}")
        print(f"Adapter files          : {', '.join(saved)}")
        for required in ("adapter_config.json", "adapter_model.safetensors"):
            if required not in saved:
                print(f"[FAIL] Missing adapter file: {required}")
                return 1
        size_mb = (ADAPTER_DIR / "adapter_model.safetensors").stat().st_size / 1024 ** 2
        print(f"Adapter size           : {size_mb:.1f} MB")

        question = QA_PAIRS[-NUM_HELD_OUT][0]
        print("-" * 64)
        print(f"Sample generation (held-out question): {question}")
        print(f"Answer: {generate_answer(model, tokenizer, question)}")

    except torch.cuda.OutOfMemoryError:
        print("\n[FAIL] CUDA out of memory during LoRA training.")
        print("       Try, in this order:")
        print("         1. Close browsers / GPU-heavy apps and rerun")
        print("         2. python scripts/test_lora.py --grad-ckpt")
        print("         3. python scripts/test_lora.py --grad-ckpt --max-len 192 --rank 4")
        return 1
    except RuntimeError as exc:
        print(f"\n[FAIL] Training error: {exc}")
        return 1

    del model, trainable
    gc.collect()
    torch.cuda.empty_cache()
    print("=" * 64)
    print("[ OK ] LoRA training ran, the adapter saved, and GPU memory was released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())