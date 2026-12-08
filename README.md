Agentic AI-Based Bearing Fault Diagnosis

An Agentic AI-based bearing fault diagnosis system integrating LightGBM, vibration signal processing, Explainable AI (SHAP and LIME), physics-based evidence, and LLM reasoning to identify bearing faults, investigate diagnostic evidence, and recommend maintenance actions through an interactive dashboard.

Key Features

- Machine Learning: LightGBM-based bearing fault classification.
- Signal Processing: Vibration signal analysis and feature extraction.
- Explainable AI: SHAP and LIME for model prediction explanations.
- Physics-Based Evidence: Bearing fault frequency analysis and signal-based diagnostic evidence.
- LLM Reasoning: Evidence-grounded diagnostic interpretation using Ollama.
- Agentic AI: Dynamic investigation, evidence verification, root-cause hypotheses, and maintenance recommendations.
- Interactive Dashboard: Separate Operator and Engineer/Researcher views.
- Single-File Diagnosis: Upload one MATLAB ".mat" vibration recording for analysis.

System Architecture

MATLAB Vibration Signal
          |
          v
   Signal Processing
          |
          v
 Machine Learning (LightGBM)
          |
          v
 Explainable AI (SHAP / LIME)
          |
          v
 Physics-Based Evidence
          |
          v
     LLM Reasoning
          |
          v
    Agentic AI
          |
          v
 Root Cause Analysis (RCA)
          |
          v
 Maintenance Recommendations

Technology Stack

- Python
- LightGBM
- Scikit-learn
- SHAP
- LIME
- NumPy and SciPy
- Streamlit
- Ollama (Qwen3 4B)
- Plotly

Fault Categories

The system is designed to classify three bearing conditions:

1. Healthy
2. Inner Race Fault
3. Outer Race Fault

Explainability and Diagnostic Evidence

The system uses SHAP and LIME to investigate feature contributions to ML predictions. Signal-processing measurements and physics-based evidence provide additional diagnostic support.

Model explanations indicate influential features; they do not independently prove the physical root cause of a bearing fault.

Dataset Reference

The vibration recordings used during development and evaluation were obtained from:

- Dataset name: RollingElementBearingFaultDiagnosis-Data
- Source / Institution: Mathworks Inc.
- Official URL / DOI: https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data

The original dataset files are not included in this GitHub repository. Please refer to the original source for dataset access, citation, and usage conditions.

Installation and Setup (Windows)

1. Clone the repository

git clone https://github.com/Shoaib-07/Agentic-AI-bearing-fault-diagnosis.git
cd Agentic-AI-bearing-fault-diagnosis

2. Create a virtual environment

python -m venv .venv

3. Install dependencies

.venv\Scripts\python.exe -m pip install -r requirements.txt

4. Install and prepare Ollama

Install Ollama and download the required model:

ollama pull qwen3:4b

5. Run the dashboard

.venv\Scripts\python.exe -m streamlit run dashboard/app.py

Open the dashboard at:

http://localhost:8501

Upload a ".mat" vibration recording to begin diagnosis.

Project Structure

Agentic-AI-bearing-fault-diagnosis/
│
├── dashboard/
├── Phase5_Agentic_AI/
├── scripts/
├── tests/
│
├── ARCHITECTURE.md
├── SETUP_WINDOWS.md
├── TESTING.md
├── XAI_AND_DATA_POLICY.md
├── requirements.txt
└── README.md

Evaluation and Metric Interpretation

The diagnostic workflow accepts one unlabeled ".mat" recording at a time. It reports the predicted fault, model probabilities, window-level predictions, signal measurements, and diagnostic explanations.

Accuracy, precision, recall, F1-score, and confusion matrix require independently verified ground-truth labels. Model probabilities and prediction consistency must not be interpreted as accuracy.

Research Scope and Limitations

This project is a research prototype for bearing condition assessment and maintenance decision support. Its diagnostic outputs and root-cause hypotheses should be verified through appropriate engineering inspection before maintenance decisions are made.

Author

Md. Shoaib Ali

GitHub: "Shoaib-07" (https://github.com/Shoaib-07)
