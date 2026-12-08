## V8 dashboard corrections

The dashboard uses ML and Agentic AI terminology, removes filename/known-label input, distinguishes model validation from unlabeled upload prediction, automatically computes SHAP and LIME for a representative window, computes within-recording Envelope RMS trend, and builds a session-local history across analyzed recordings. Historical trend requires multiple recordings and does not represent a continuous sensor stream. See `IMPLEMENTATION_REPORT_V8.md`.

# Agentic AI Bearing Fault Diagnosis — Clean Research Release

This release contains the production research prototype for **agentic bearing fault diagnosis** using deterministic ML/physics tools plus an Ollama LLM diagnostic reasoner and planner.

## Architecture

`MAT vibration signal → validation → ML / physics → fusion → evidence assessment → LLM-guided investigation (when multiple safe actions exist) → reanalysis → RCA → operator report`

The LLM does **not** generate numerical diagnostic facts. It selects the next action only from the safety-approved action set. Deterministic tools produce the measurements and diagnoses.

## Agentic diagnostic reasoning

The LLM is a first-class diagnostic reasoner, not only a workflow selector. After validated evidence is available it selects the final case diagnosis, fault location, likely mechanism, possible root causes, and prioritized operator checks. A grounding verifier restricts the diagnosis to evidence-supported states; deterministic tools remain the source of numerical measurements.

The project includes a local, Neo4j-compatible knowledge-graph schema under `Phase5_Agentic_AI/knowledge/`. The current research prototype keeps the graph local for reproducibility and can later be mapped to a Neo4j deployment.

## Production model

- Classifier: **LightGBM**
- Model: `Phase5_Agentic_AI/tools/lightgbm_frozen.joblib`
- Scaler: `Phase5_Agentic_AI/tools/feature_scaler.joblib`
- LLM: **Ollama `qwen3:4b`** by default (latency-first local profile)
- Input: MATLAB `.mat` bearing vibration recording

## Important confidence semantics

The release does **not** report a synthetic numerical case-level "final confidence". LightGBM probabilities are source-specific classifier probabilities; they are not probabilities that the final case-level resolution is correct. A case-level probability would require a separately validated calibration model, which is not part of this prototype.

The UI therefore reports the **resolution basis** instead, such as independent ML/physics agreement, strong-physics resolution, or `NO_CONFIRMED_FAULT`. Source-specific ML probabilities remain visible separately.

For a `NO_CONFIRMED_FAULT` case, the system explicitly does **not** label the bearing Healthy. This result means that the available evidence did not establish a confirmed fault; it does not prove that the bearing is healthy.

## Run in VS Code / Windows

1. Open this folder in VS Code.
2. Create the environment:

```powershell
py -m venv .venv
```

3. Install dependencies without activating the environment if PowerShell execution policy blocks activation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. Make sure Ollama is installed and the model is available:

```powershell
ollama list
ollama pull qwen3:4b
```

5. Start the dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Or double-click `run_dashboard.bat`.

6. Open `http://localhost:8501` and upload a `.mat` file.

## Runtime and local inference

The previous release could take several minutes because Qwen3 14B was used with local CPU/RAM-heavy inference. This release changes the practical default to Qwen3 4B and uses bounded structured generation, disabled thinking mode where supported, model keep-alive, and cached MAT loading. Qwen3 14B remains an explicit option for higher-latency benchmarking.

The dashboard records per-action timing and total case runtime so latency can be audited instead of guessed.

## Tests

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The clean release includes production regression tests for model inference, agent eligibility/planning, terminalization, report generation, and confidence semantics.

## Dataset

The included `train_data` and `test_data` folders contain the original MATLAB recordings used by this research prototype. The release removes the intermediate Phase 3/Phase 4 analysis clutter and keeps the frozen production artifacts instead.

The project is a research prototype and decision-support system. It does not directly control plant equipment. This update deliberately uses train-only grouped cross-validation; external test recordings are reserved for the user's independent evaluation.

---

## Explainable AI and data-use policy (updated release)

The application follows **Data → Machine Learning (ML) → Agentic AI**. The Machine Learning (ML) runs the existing LightGBM model first, then provides SHAP, LIME and parameter-trend tools to the Agentic AI. The manager can dynamically request those tools based on the evidence.

See [`XAI_AND_DATA_POLICY.md`](XAI_AND_DATA_POLICY.md) for the full architecture, interpretation safeguards, train-only grouped cross-validation methodology, installation and run instructions.

**Test-data boundary:** `test_data/` is included unchanged for the user's independent evaluation. Development, training, explainability references and default tests use `train_data/` only. Test-data integration tests are skipped unless explicitly enabled with `RUN_EXTERNAL_TEST_DATA=1`.


## V7 dashboard update

The dashboard now provides separate **Operator View** and **Engineer / Researcher View** workspaces. Operator View includes the uploaded waveform, machine status, recommended action, current-recording window trend, and session-local historical trend across uploaded recordings (CSV export). Engineer / Researcher View retains model validation, SHAP, LIME, detailed evidence, LLM diagnosis, knowledge graph, investigation trace, RCA, and metadata.

See [`IMPLEMENTATION_REPORT_V7.md`](IMPLEMENTATION_REPORT_V7.md) for the exact changes, multi-recording checks, automated test results, and environment limitations. Historical trend rows are session-local; continuous live sensor ingestion and persistent historian integration are not part of this file-upload release.

## V9 update

V9 adds persistent local history and case-specific knowledge-graph construction. See `IMPLEMENTATION_REPORT_V9.md` for implementation details and verification results. Historical observations are saved in `diagnostic_history.json` after successful analyses; the file is local to this project folder.



Evaluation metrics are **recording-level**: the model's aggregated prediction for each recording is compared with the independently supplied label. The mode reports accuracy, macro and weighted precision/recall/F1, confusion matrix, per-class metrics, and recording-level predictions. Unlabeled recordings remain diagnostic-only and cannot produce accuracy metrics.

## ML metric interpretation

The single-recording diagnostic workflow accepts one `.mat` recording. Accuracy, precision, recall, F1-score, and a confusion matrix for that uploaded recording cannot be computed unless independently verified ground-truth labels are available. The dashboard reports prediction probabilities, window-level class distribution, confidence/consistency and evidence instead; it must not label these as accuracy. Model-validation metrics, if shown, are clearly identified as model-level validation and not upload-specific.
