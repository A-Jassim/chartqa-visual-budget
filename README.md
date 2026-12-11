# ChartQA Visual Token Budget

Reproducible evaluation of accuracy, visual token count, latency, VRAM, and GPU power trade-offs for **Qwen2.5-VL-3B-Instruct** on **ChartQA**.

This repository provides a modular Python package, CLI tools, clean launcher notebooks, CPU unit tests, and CI checks covering fixed visual token budgets (`256`, `512`, `1024`), lightweight out-of-fold adaptive routing, unconstrained native-resolution preprocessing, and FP16/NF4 quantization transfer on consumer GPUs.

> **Repository scope**: This repository tracks source code, tests, configuration, documentation, and output-free notebooks. Datasets, trained router weights, raw measurements, and figures are kept external and excluded from Git via `.gitignore` and automated repository checks.

## Key Capabilities

- **Format-Normalized Exact Metric (`format_normalized_exact_v1`)**: Strict text and `Decimal`-based numeric equivalence with thousands-grouping support, unit preservation, invalid-answer rejection, and equal-image-weight aggregation.
- **Lightweight Adaptive Router**: Deterministic 16-feature question and 256×256 image complexity extractor driving a frozen 5-fold out-of-fold linear budget controller (`256` vs. `512` visual tokens).
- **Hardware Transfer & Quantization Benchmark (`chartqa-hardware`)**: Resumable multi-repeat benchmarking across `nf4_fp16`, `nf4_fp32`, `fp16`, and `cpu_fp32`, with per-token finite-logit guards, PyTorch VRAM tracking, NVML board memory/power telemetry, and paired image bootstrap analysis.
- **Native-Default Baseline (`chartqa-native`)**: Strict protocol comparing unconstrained native Qwen2.5-VL preprocessing against capped and adaptive policies, with SHA-256 manifest auditing, pixel-hash verification, and analytical FP16 attention memory guards.
- **Reproducibility & CI**: Pinned model/dataset revisions, zero-output notebook enforcement, credential scanning, `ruff` linting/formatting, and automated GitHub Actions checks.

## Repository Structure

```text
src/chartqa_budget/
├── __init__.py          Package metadata
├── metrics.py           Exact-match metric and 16-feature question/image extractor
├── phase4.py            Hardware transfer benchmark, NVML telemetry, and bootstrap analysis
├── native.py            Native-default baseline audit, runner, and comparison suite
└── cli.py               CLI entry point for hardware transfer benchmarks
notebooks/
├── phase04_hardware.ipynb   Output-free launcher for Phase 4 hardware experiments
└── native_default.ipynb     Output-free launcher for the native-default baseline
tests/
├── test_metrics.py      Unit tests for normalization, scoring, features, routing, and bootstrap
└── test_analysis.py     Unit tests for run completeness, repeat aggregation, and guards
scripts/
└── check_repository.py  Pre-commit/CI guard against outputs, artifacts, and credentials
docs/
├── methodology.md       Experimental protocol, telemetry design, and methodological boundaries
└── notebooks.md         Notebook usage and external data prerequisites
requirements/
└── native-protocol.txt  Pinned inference dependencies for the strict native baseline
.github/workflows/
└── checks.yml           GitHub Actions CI (tests, compileall, ruff, repository guard)
```

## Quick Start

Requires Python 3.10+ (tested on Python 3.11):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

For GPU inference and notebooks, install a PyTorch build matching your CUDA runtime, then install the optional extras:

```bash
python -m pip install -e '.[hardware,notebooks]'
chartqa-hardware diagnose
```

## CLI Usage

### 1. Hardware Transfer Benchmark (`chartqa-hardware`)

Place the frozen Phase 3 source artifacts under `data/phase4/source/`:
`examples.json`, `cohort_identity.json`, `phase3_manifest.json`, `folds.csv`, `routes.csv`, `phase3_results.csv`, `phase3_report.json`, and `question_image-fold0.npz` through `question_image-fold4.npz`.

The `prepare` stage downloads only the pinned ChartQA train/validation parquet files from Hugging Face and verifies image pixel hashes before inference:

```bash
chartqa-hardware diagnose
chartqa-hardware prepare --n-images 20
chartqa-hardware run --mode nf4_fp16 --out results/phase4_pilot_nf4
chartqa-hardware analyze results/phase4_pilot_nf4
```

- Supported modes: `nf4_fp16`, `nf4_fp32`, `fp16`, `cpu_fp32`.
- Default target GPU check is `GTX 1060` (override with `--expected-gpu`).
- Use separate `--out` directories per mode and separate `--data` directories per cohort to keep configuration locks intact.

### 2. Native-Default Baseline (`chartqa-native`)

Place the reference bundle under `data/native_default_baseline/` (`source_manifest.json`, `original_functions.py`, and `sources/`):

```bash
chartqa-native audit
chartqa-native prepare
chartqa-native sanity
chartqa-native run
chartqa-native analyze
```

- `audit` runs on CPU and verifies checksums and historical metric consistency.
- GPU measurement stages enforce the strict reference protocol (T4 GPU, Python 3.13.15, PyTorch `2.11.0+cu130`, and package versions in `requirements/native-protocol.txt`).
- Optional `--bounded <cap>` evaluates a separate bounded high-resolution comparator without replacing `native_default`.

## Documentation

- [Methodology & Experimental Protocol](docs/methodology.md)
- [Notebooks & External Prerequisites](docs/notebooks.md)

## Testing & Quality Checks

All checks run automatically in [GitHub Actions](.github/workflows/checks.yml) and can be run locally:

```bash
python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
ruff check src scripts tests
ruff format --check src scripts tests
python scripts/check_repository.py
```
