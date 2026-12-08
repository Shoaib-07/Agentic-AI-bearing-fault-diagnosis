Agentic AI-Based Bearing Fault Diagnosis

An Agentic AI-based bearing fault diagnosis system integrating LightGBM, vibration signal processing, Explainable AI (SHAP and LIME), physics-based evidence, and LLM reasoning to identify bearing faults, investigate diagnostic evidence, and recommend maintenance actions through an interactive dashboard.

Key Features

- Machine Learning: LightGBM-based bearing fault classification.
- Vibration Signal Processing: Signal analysis and feature extraction.
- Explainable AI: SHAP and LIME for understanding model predictions.
- Physics-Based Evidence: Bearing fault frequency analysis and vibration-based diagnostic evidence.
- LLM Reasoning: Evidence-grounded interpretation using Ollama.
- Agentic AI: Dynamic investigation, evidence verification, root-cause hypotheses, and maintenance recommendations.
- Interactive Dashboard: Separate Operator and Engineer/Researcher views.
- Single-File Diagnosis: Upload one MATLAB ".mat" vibration recording for analysis.

System Workflow

MATLAB Vibration Signal (.mat)
              |
              v
      Signal Processing
              |
              v
     Machine Learning
          (LightGBM)
              |
              v
      Explainable AI
        (SHAP / LIME)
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
    Root Cause Analysis
              |
              v
 Maintenance Recommendations

Fault Categories

The system is designed to classify three bearing conditions:

1. Healthy
2. Inner Race Fault
3. Outer Race Fault

Diagnostic Evidence and Explainability

The system combines multiple sources of evidence:

- ML predictions and probability distributions.
- SHAP feature contributions.
- LIME local explanations.
- Vibration signal characteristics.
- Physics-based bearing fault signatures.
- Agentic investigation and evidence verification.

Feature importance indicates model influence; it does not independently prove a physical root cause. Root-cause findings are treated as evidence-supported hypotheses requiring engineering verification.

Dataset Reference

The vibration dataset used during project development was obtained from:

- Dataset: Rolling Element Bearing Fault Diagnosis Data
- Source: MathWorks
- Official repository: https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data

The original MATLAB recordings are not included in this repository. Please refer to the original source for dataset access, citation, and usage conditions.

Technology Stack

- Python
- LightGBM
- Scikit-learn
- SHAP
- LIME
- NumPy
- SciPy
- Pandas
- Streamlit
- Plotly
- Ollama

Installation and Setup (Windows)

1. Clone the repository

git clone https://github.com/Shoaib-07/Agentic-AI-bearing-fault-diagnosis.git
cd Agentic-AI-bearing-fault-diagnosis

2. Create a virtual environment

python -m venv .venv
.venv\Scripts\activate

3. Install dependencies

pip install -r requirements.txt

4. Prepare Ollama

Install Ollama and download the model required by the project configuration.

For example:

ollama pull qwen3:4b

Make sure the model name matches the configuration in your project.

5. Run the dashboard

streamlit run dashboard/app.py

Open the local dashboard at:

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
├── dataset_inventory.csv
└── README.md

The structure above describes the main project components. Refer to the actual repository for the complete file listing.

Evaluation and Metric Interpretation

The current workflow is designed for single-recording diagnosis.

For an uploaded recording, the dashboard reports the model prediction, probability distribution, window-level predictions, extracted signal features, and diagnostic explanations.

Accuracy, precision, recall, F1-score, and confusion matrix require independently verified ground-truth labels. Model probabilities and prediction consistency must not be interpreted as classification accuracy.

Research Scope and Limitations

This project is a research prototype for bearing condition assessment and maintenance decision support. Its predictions and root-cause hypotheses should be verified through appropriate engineering inspection before maintenance decisions are made.

Author

Md. Shoaib Ali

GitHub: https://github.com/Shoaib-07
