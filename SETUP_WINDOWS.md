Windows Setup Guide

This guide explains how to install and run the Agentic AI-Based Bearing Fault Diagnosis System on Windows.

1. Prerequisites

- Windows 10 or Windows 11
- Python version compatible with the project dependencies
- Visual Studio Code (recommended)
- Git
- Ollama (for local LLM reasoning)

2. Clone the Repository

Open the VS Code terminal:

git clone https://github.com/Shoaib-07/Agentic-AI-bearing-fault-diagnosis.git
cd Agentic-AI-bearing-fault-diagnosis

3. Create a Virtual Environment

python -m venv .venv

Activate it:

.venv\Scripts\activate

4. Install Dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt

5. Configure Ollama

Install Ollama from:

https://ollama.com/

Download the LLM specified in the project configuration.

Example:

ollama pull qwen3:4b

Ensure Ollama is running before testing the LLM reasoning component.

If the project uses a different model name, follow the model configuration in the source code.

6. Run the Dashboard

From the project root directory:

streamlit run dashboard/app.py

Open:

http://localhost:8501

7. Run a Diagnosis

1. Open the dashboard.
2. Upload one supported MATLAB ".mat" vibration recording.
3. Start the diagnosis.
4. Review the ML prediction and probability distribution.
5. Explore SHAP and LIME explanations.
6. Review physics-based evidence and Agentic AI investigation.
7. Examine the root-cause hypotheses and maintenance recommendations.

8. Troubleshooting

Missing Python package

pip install -r requirements.txt

Streamlit command not found

python -m streamlit run dashboard/app.py

Ollama connection problem

- Confirm Ollama is installed.
- Confirm the Ollama service is running.
- Confirm the configured model is downloaded.
- Check the model name in the project configuration.

Missing model or scaler

Verify that the required trained model and preprocessing artifacts are present in the project directory.

9. Important Notes

- Upload one ".mat" recording at a time through the diagnostic interface.
- Original dataset recordings are not distributed in this repository.
- The system does not infer ground-truth labels from filenames.
- Model probabilities must not be interpreted as accuracy.
- Follow the project requirements and configuration when installing dependencies.
