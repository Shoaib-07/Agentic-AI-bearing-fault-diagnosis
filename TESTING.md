# Testing and evaluation policy

## Default development-safe test suite

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

The default suite uses `train_data/` only and currently reports **35 passed, 11 skipped** in the build environment. The skipped tests are integration tests that require external `test_data/` recordings; they are intentionally skipped to preserve the user's independent evaluation boundary.

Coverage includes:

- LightGBM model artifact and feature pipeline;
- train-only feature reference generation;
- Leave-One-Recording-Out grouped cross-validation asset validation;
- per-recording predictions and probability semantics;
- SHAP local/global explanation generation;
- LIME local surrogate generation and aggregated fault-pattern reference;
- healthy-reference feature trend analysis;
- Agentic AI dynamic selection of SHAP, LIME and trend tools;
- agent planning, safety eligibility and deterministic terminalization;
- RCA and operator-report semantics.

## Train-only evaluation metrics

Run:

```powershell
.\.venv\Scripts\python.exe scripts\build_train_only_evaluation.py
```

This script processes the `.mat` recordings under `train_data/` only. It uses Leave-One-Recording-Out cross-validation so all overlapping windows from one recording stay in one fold. It writes the internal grouped-CV metrics and per-recording predictions under `artifacts/train_only/`.

These values are internal train-only cross-validation estimates. They are **not test-set metrics**.

## External test data

The `test_data/` directory is reserved for the user's independent evaluation after project delivery. Tests that read it are skipped by default. Do not set `RUN_EXTERNAL_TEST_DATA=1` until the user explicitly decides to evaluate those recordings.
