# Project Tasks

## Phase 1 — Environment
- [x] Verify Python (3.11.9, venv)
- [x] Verify PyTorch (2.11.0+cu128)
- [x] Verify CUDA
- [x] Verify GTX 1650 (CC 7.5, 4 GiB)
- [x] Determine usable VRAM (~3.22 GiB free to PyTorch)
- [x] Test model loading (Qwen2.5-0.5B-Instruct fp16, 0.93 GiB VRAM)
- [x] Test inference (~16-17 tokens/s)
- [x] Test tiny LoRA training (12 examples, 0.60 s/step, peak 1.19 GiB, adapter saved)

## Phase 2 — Dataset
- [ ] CSV upload (UI written; browser test pending; loader supports CSV/JSON/JSONL)
- [ ] Dataset preview (UI written; browser test pending)
- [x] Validation (25 unit tests pass)
- [x] Cleaning
- [x] Train/test split (80/20, grouped by question, 0 overlap verified)
- [x] Tokenization (Qwen tokenizer, answer-only loss mask; tests pass)

## Phase 3 — Training
- [x] Model loader (fp16 base, verified in a real run)
- [x] LoRA configuration (r=8 on attention layers, 1,081,344 trainable parameters)
- [x] Training pipeline (Balanced run: 48 steps, 149 s, validation loss 2.4465 -> 2.0394)
- [x] Adapter saving and reloading (reloaded loss matches training: difference 0.0000)
- [x] VRAM probe (all presets fit at 256 tokens; 512 needs the memory saver)
- [ ] Error handling (handler logic mock-tested; no real CUDA out-of-memory triggered yet)
- [ ] Tiny 10-20 example run (output was not reported; the real run covers the same path)
- [ ] Fast and Quality presets trained (only memory-probed so far)

## Phase 4 — Evaluation
- [x] Evaluation pipeline (CLI; saves evaluation.json)
- [x] Base model evaluation (test loss 2.4465)
- [x] Fine-tuned evaluation (test loss 2.0394)
- [x] Comparison data (24 questions, side by side, CLI)
- [x] Sample responses
- [ ] Comparison and evaluation screens (UI)

## Phase 5 — UI
- [ ] Dashboard (written; browser test pending)
- [ ] Dataset page (written; browser test pending)
- [ ] Model page (written; browser test pending)
- [ ] Training page (not built; auto memory saver above 256 tokens, live dashboard)
- [ ] Evaluation page (not built)
- [ ] Chat page (not built)

## Phase 6 — Finalization
- [x] Dataset tests (valid, missing instruction/response, duplicates, empty, invalid file type)
- [ ] Adapter-store tests (written; result not reported)
- [ ] End-to-end testing (upload -> validate -> prepare -> train -> evaluate -> compare -> chat)
- [ ] Error handling review
- [ ] README
- [ ] Screenshots
- [ ] Final demo
- [ ] Pin exact versions with pip freeze

## Nice to have (only if time permits)
- [ ] Training graphs
- [ ] Experiment history
- [ ] Download adapter
- [ ] Advanced settings (Train page)
- [ ] Multiple small models (e.g. Qwen2.5-1.5B, unverified)
- [ ] QLoRA (optional, secondary)