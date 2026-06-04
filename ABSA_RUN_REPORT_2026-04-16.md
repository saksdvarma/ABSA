# ABSA Progress Report (Apr 16-17, 2026)

*Update (May 3, 2026): A final "Rescue Run" using `xlm-roberta-base` was completed on the full dataset, achieving a new SOTA for this project: **86.5% Test Accuracy** and **0.859 Test Weighted F1**.*

This report summarizes all completed work, confirmed outputs, and remaining items.

## Scope Completed

- Audited ABSA project implementation against docs.
- Reworked project into a reproducible end-to-end pipeline.
- Added and validated three evaluation tracks:
  1. TF-IDF baseline (supervised)
  2. Transformer fine-tuning (supervised)
  3. Zero-shot LLM classification
- Switched PyTorch environment from CPU-only to CUDA and validated RTX 4070 usage.
- Ran full-data training/evaluation for baseline + transformer.
- Ran full-test zero-shot LLM evaluation with FLAN-T5.
- Updated README with verified metrics and run status.

## Code/Project Changes Made

- Updated:
  - `data_manager.py` (CLI, split handling, merged export)
  - `train_baseline.py` (structured metrics JSON, configurable params)
  - `visualize_data.py` (robust loading + CLI output control)
  - `run_pipeline.py` (orchestration + optional transformer track)
  - `train_llm.py` (transformers-v5 compatibility, test eval output, fp16/CUDA support)
  - `eval_llm_zero_shot.py` (batched inference, seq2seq/causal support, runtime metrics)
  - `README.md` (final metrics + status)
- Added:
  - `requirements.txt`
  - `run_pipeline.py`
  - `train_llm.py`
  - `eval_llm_zero_shot.py`

## Verified Metrics

### B) Transformer fine-tune (`distilbert-base-multilingual-cased`, full data, GPU)

- Validation Accuracy: `0.8228`
- Validation Weighted F1: `0.8147`
- Test Accuracy: `0.8245`
- Test Weighted F1: `0.8162`
- Train runtime: `1738s` (~`29.0 min`)
- Train rows: `248,425`
- Validation rows: `63,362`
- Test rows: `126,555`

Source: `transformer_metrics.json`

### C) Zero-shot LLM (`google/flan-t5-small`, full test set)

- Accuracy: `0.6450`
- Weighted Precision: `0.6176`
- Weighted Recall: `0.6450`
- Weighted F1: `0.6258`
- Rows evaluated: `126,555`
- Invalid generations: `0`

Source: `llm_zero_shot_metrics.json`

## Comparative Result

- Transformer vs TF-IDF baseline:
  - Weighted F1 gain: `+0.1176` absolute (`0.8162 - 0.6986`)
  - Relative gain: `+16.8%`
  - Accuracy gain: `+0.1513` absolute (`0.8245 - 0.6732`)

- FLAN zero-shot is below both supervised approaches, as expected.

## Aya Status

- Attempted:
  - `CohereForAI/aya-expanse-8b` -> gated (401, auth required)
  - `CohereForAI/aya-23-8B` -> gated (401, auth required)
  - `CohereForAI/aya-101` -> reachable but fetch/inference stalled without HF token
- Current blocker: no `HF_TOKEN` configured in shell environment.

## What To Do Next (when resuming)

1. Set Hugging Face token in PowerShell:
   - `$env:HF_TOKEN="your_token_here"`
2. Run Aya benchmark first (small sample) to estimate ETA:
   - `python eval_llm_zero_shot.py --model-name CohereForAI/aya-101 --sample-size 256 --batch-size 1 --output-json aya101_benchmark_metrics.json`
3. If ETA acceptable, run full Aya test:
   - `python eval_llm_zero_shot.py --model-name CohereForAI/aya-101 --sample-size 0 --batch-size 1 --output-json aya101_full_metrics.json`
4. Append Aya results to README comparison section.

## Final Status

- Project is now in a reproducible, resume-ready state with strong verified transformer gains.
- Remaining optional work is Aya benchmarking once token/auth is available.
