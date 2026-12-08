# Windows Setup

From the project root in VS Code PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Build the internal validation metrics using **train_data only**:

```powershell
.\.venv\Scripts\python.exe scripts\build_train_only_evaluation.py
```

If Ollama is installed:

```powershell
ollama list
ollama pull qwen3:4b
```

Run the dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Run the default development-safe test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests that require the external `test_data/` recordings are skipped by default to preserve the user's independent evaluation boundary. Do not set `RUN_EXTERNAL_TEST_DATA=1` until you decide to evaluate those recordings yourself.

If PowerShell refuses `.venv\Scripts\Activate.ps1`, activation is not required. Use the explicit `.venv\Scripts\python.exe` commands above.

LIME uses the upstream `lime` package when installed. A built-in perturbation/kernel-weighted Ridge local-surrogate fallback is available if that package cannot be installed. SHAP is provided by the `shap` dependency.
