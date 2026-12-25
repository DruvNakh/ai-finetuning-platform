"""Print a saved evaluation (adapters/<name>/evaluation.json) without using the GPU.

Usage:  python scripts/show_evaluation.py agriculture --show 5
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("name", nargs="?", default="agriculture")
parser.add_argument("--show", type=int, default=3)
args = parser.parse_args()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

path = PROJECT_ROOT / "adapters" / args.name / "evaluation.json"
if not path.is_file():
    sys.exit(f"No saved evaluation at {path}. Run scripts/run_evaluation.py first.")

e = json.loads(path.read_text(encoding="utf-8"))
b, t, n = e["base"], e["tuned"], e["generated_examples"]
print(f"Adapter: {e['adapter_name']} | evaluated {e['evaluated_utc']}")
print(f"Test loss   base {b['test_loss']:.4f} -> fine-tuned {t['test_loss']:.4f} "
      f"({e['loss_change_percent']:+.1f}%), on {e['loss_examples']} held-out rows")
print(f"Ended on their own: base {b['stopped_naturally']}/{n}, fine-tuned {t['stopped_naturally']}/{n}")
print(f"Mean answer words: base {b['mean_answer_words']:.0f}, fine-tuned {t['mean_answer_words']:.0f} "
      f"(reference {e['reference_mean_words']:.0f})")

for i, s in enumerate(e["samples"][:args.show], 1):
    print(f"\n--- Question {i}: {s['question']}")
    print(f"Reference : {s['reference']}")
    print(f"Base      : {s['base']['text']}")
    print(f"Fine-tuned: {s['tuned']['text']}")