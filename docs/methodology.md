# Methodology & Experimental Protocol

This document summarizes the evaluation protocol, adaptive routing design, hardware telemetry instrumentation, and methodological boundaries of the project.

## 1. Task & Model

- **Model**: `Qwen/Qwen2.5-VL-3B-Instruct` (pinned Hugging Face commit `66285546d2b821cf421d4f5eb2576359d3770cd3`)
- **Dataset**: `HuggingFaceM4/ChartQA` (pinned revision `b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5`)
- **Development cohort**: 5,000 train/validation images and 5,009 question–image pairs. The official ChartQA test split is never opened during development, routing, or hardware transfer experiments.

## 2. Evaluation Metric (`format_normalized_exact_v1`)

Implemented in `src/chartqa_budget/metrics.py`:

- Unicode NFKC normalization, case folding, whitespace collapse, and dash/quote standardization.
- Exact numeric comparison via `Decimal` supporting valid thousands separators (commas or spaces), decimal equivalence (`100` vs. `100.0`), and exact percentage matching (`50%` vs. `50.0%`).
- Strictly rejects approximate numeric tolerances (e.g., `100` vs. `104`), unit mismatches (`50` vs. `50%`, `0.15` vs. `15%`), arbitrary internal spacing (`12` vs. `1 2`), and non-finite or empty answers (`nan`, `inf`, `""`).
- Image-level aggregation assigns equal weight to every image rather than overweighting images with multiple questions.

## 3. Lightweight Adaptive Visual-Token Router

Implemented in `src/chartqa_budget/metrics.py` (`extract_features`) and `src/chartqa_budget/phase4.py` (`route`):

- Extracts a deterministic **16-feature vector** combining question lexical/task indicators (length, word count, numeric tokens, counting/calculation/comparison/reading cues) and lightweight 256×256 grayscale image complexity statistics (dimensions, aspect ratio, intensity standard deviation, histogram entropy, gradient edge density, Laplacian variance, and dark-pixel fraction).
- Routes each example between a low visual-token budget (`256`) and a higher budget (`512`) using a frozen standardized linear classifier trained via **5-fold out-of-fold (OOF) cross-validation**.
- Controllers are held strictly frozen during hardware transfer and native baseline comparisons; routing decisions are verified against Phase 3 reference routes before running GPU inference.

## 4. Native-Default Baseline Protocol

Implemented in `src/chartqa_budget/native.py` (`chartqa-native`):

- Compares unconstrained native Qwen2.5-VL visual preprocessing (`native_default`) against capped budgets (`cap256`, `cap512`, `cap1024`) and frozen `adaptive_oof` routing without overriding `min_pixels`, `max_pixels`, or processor resize parameters.
- Enforces strict preflight auditing: SHA-256 verification of manifests and source artifacts, pixel-hash verification of restored images, explicit parquet file selection (so the `test` split is never downloaded), an analytical FP16 attention memory lower-bound guard, and a GPU sanity check prior to full measurement.
- Uses **paired image bootstrap** (10,000 resamples conditional on frozen OOF fits, with marginal 95% and Bonferroni-adjusted confidence intervals).
- Any bounded high-resolution comparator (`--bounded`) is tracked as a separate experiment and never substituted for `native_default`.

## 5. Hardware Transfer & Quantization Benchmark

Implemented in `src/chartqa_budget/phase4.py` (`chartqa-hardware`):

- Evaluates `256`, `512`, and `adaptive` policies across consumer-GPU precision configurations (`nf4_fp16`, `nf4_fp32`, `fp16`) and a separate `cpu_fp32` fallback.
- Lazily imports `bitsandbytes` only for NF4 modes, asserts the presence of quantized `Linear4bit` layers, and records `LLM.int8` as unsupported on Pascal GPUs (e.g., GTX 1060) without loading.
- Instruments every generation step with per-token finite-logit checks (`FloatingPointError` on NaN/Inf logits), PyTorch peak allocated/reserved CUDA memory, and asynchronous NVML board-level memory and power sampling.
- Enforces resumable JSONL logging with configuration-lock validation, repeat completeness checks, and paired image bootstrap analysis.

## 6. Methodological Boundaries

- **Development scope**: Metrics reflect development cross-validation, not an independent ChartQA test evaluation.
- **Exact vs. semantic matching**: `format_normalized_exact_v1` measures strict normalized equivalence and does not claim semantic grading.
- **Telemetry scope**: NVML measures board-wide GPU memory and power (including desktop/display overhead), not isolated process energy or full-system power draw.
- **Cross-hardware comparisons**: Comparing T4 and consumer-GPU runs reflects hardware, driver, and kernel differences in addition to quantization precision.
- **External artifacts**: Datasets, trained checkpoints, raw measurements, and figures are stored outside Git and verified locally via SHA-256 checksums.
