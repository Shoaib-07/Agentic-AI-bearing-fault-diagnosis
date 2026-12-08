# Explainable Agentic Bearing Diagnosis — XAI and Data Policy

## Data boundary (mandatory)

Development, model validation, SHAP backgrounds, LIME backgrounds, healthy-reference trends, and regression tests in this release use **`train_data/` only**.

- `test_data/` is retained in the release archive unchanged for the user's independent evaluation.
- The development scripts in `scripts/` do not read `test_data/`.
- Tests that require `test_data/` are skipped by default. They can only be opted into deliberately with `RUN_EXTERNAL_TEST_DATA=1`; do not set this variable until the user is ready to perform their independent test.
- The app does not automatically open the project's `test_data/` directory. A recording is processed only when a user explicitly uploads it.

## Data → Machine Learning (ML) → Agentic AI

1. **Data layer:** validates the uploaded MATLAB vibration recording, extracts windows and five engineered features.
2. **Machine Learning (ML):** applies the existing frozen LightGBM model and scaler to all windows; returns per-window predictions and mean window-level probabilities for the recording.
3. **Explainability tools owned by Machine Learning (ML):**
   - SHAP TreeExplainer: local attribution for the selected window and predicted-class global importance estimated from a train-only reference sample.
   - LIME TabularExplainer: local explanation for the selected window, using train-only reference windows. If the optional `lime` package is unavailable, a documented perturbation/kernel-weighted Ridge local-surrogate fallback is used.
   - Parameter trend: plots an influential engineered feature over time and compares it with the available healthy `train_data/` reference distribution.
4. **Agentic AI:** receives tool evidence and dynamically chooses whether to request SHAP, LIME, trend analysis, or continue with physics/fusion/diagnostic reasoning/RCA. XAI does not change the ML prediction.
5. **Operator dashboard:** presents the ML result first, followed by the AAI investigation, evidence trace, root-cause hypotheses and operator checks.

## Feature and class names

The current model has five engineered inputs:

- `Envelope_RMS`
- `Dominant_Frequency_Hz`
- `Kurtosis`
- `Spectral_Centroid_Hz`
- `Peak_Magnitude`

Dashboard IDs preserve the existing internal labels:

- `F0` = `Healthy`
- `F1` = `InnerRaceFault`
- `F2` = `OuterRaceFault`

These are engineered signal features, not raw sensor tags such as X1–X15. The current dataset does not establish X13 or other unrecorded parameters.

## Train-only evaluation methodology

Run:

```bash
python scripts/build_train_only_evaluation.py
```

The script extracts windows from the 14 `.mat` recordings in `train_data/`, then performs **Leave-One-Recording-Out cross-validation**. All overlapping windows from a recording stay in the same fold. A fresh scaler and LightGBM model are fitted on the other training recordings in each fold. Metrics are aggregated at recording level, so each recording contributes one case-level prediction.

Generated files are saved in `artifacts/train_only/`:

- `train_only_features.csv`
- `train_only_oof_predictions.csv`
- `grouped_cv_metrics.json`

The generated metrics are internal train-only cross-validation estimates, not external test-set performance. They must not be described as test accuracy.

## Interpretation safeguards

- The mean of per-window probabilities is not a calibrated recording-level probability.
- A single unlabeled recording has no measurable accuracy, precision, recall or F1. The optional dashboard ground-truth selector is only for a label independently known by the user.
- SHAP and LIME explain model behaviour; they do not prove that a feature physically caused a bearing defect.
- LIME is local. The fault-to-parameter table aggregates several local LIME explanations from train-only examples; it is a reference pattern, not a global LIME explanation or causal rule.
- Trend deviations are relative to the healthy training recordings available in this dataset. The tool attempts to match operating load and rotational speed; if no matching healthy reference exists, it warns that the comparison may be confounded. These are not validated industrial alarm thresholds.
- Physical root causes such as misalignment, lubrication failure, contamination, overload or installation problems require independent measurements or inspection. They must not be inferred solely from feature attribution.

## Install and run (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/build_train_only_evaluation.py
streamlit run dashboard/app.py
```

Install and start Ollama separately, then pull the model configured in the sidebar (default `qwen3:4b`) if you want LLM-driven dynamic tool selection. Without Ollama, the deterministic safety fallback remains available, but the Agentic AI will not be making live LLM planning decisions.
