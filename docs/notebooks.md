# Notebooks & External Prerequisites

Both tracked notebooks are clean, output-free launchers backed by the `chartqa_budget` Python package. They contain no embedded datasets, credentials, or execution outputs.

| Notebook | Purpose & Prerequisites |
| --- | --- |
| `notebooks/phase04_hardware.ipynb` | Interactive launcher for the Phase 4 hardware transfer workflow (`diagnose`, `prepare`, `run`, `analyze`). Requires `chartqa-visual-budget[hardware,notebooks]` and the frozen Phase 3 artifacts under `data/phase4/source/`. |
| `notebooks/native_default.ipynb` | Stage-by-stage launcher for the native-default baseline (`audit`, `prepare`, `sanity`, `run`, `analyze`). Requires the local reference bundle under `data/native_default_baseline/` and the pinned inference environment for GPU stages. |

## Usage Guidelines

- Always launch Jupyter from inside the repository so the working directory resolves to the repository root (`pyproject.toml`).
- Place external inputs under `data/` and write experiment outputs under `results/` — both directories are excluded by `.gitignore`.
- Use distinct `--data` and `--out` paths when evaluating a different cohort size or quantization mode to preserve configuration-lock integrity.
- Before committing any notebook updates, clear outputs and run `python scripts/check_repository.py`.
