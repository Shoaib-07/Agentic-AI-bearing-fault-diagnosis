System Architecture

1. Overview

The Agentic AI-Based Bearing Fault Diagnosis System combines machine learning, vibration signal processing, explainable AI, physics-based evidence, and LLM-driven reasoning to support bearing condition assessment.

The system accepts one MATLAB ".mat" vibration recording at a time and processes the signal through a diagnostic workflow.

2. Main Components

2.1 Vibration Signal Input

- Accepts a MATLAB ".mat" recording.
- Extracts the available vibration signal.
- Reads relevant signal metadata, including sampling frequency where available.

2.2 Signal Processing and Feature Extraction

Processes the vibration signal and extracts diagnostic features, including:

- Envelope RMS
- Dominant Frequency
- Kurtosis
- Spectral Centroid
- Peak Magnitude

2.3 Machine Learning

- Uses a trained LightGBM classifier.
- Predicts Healthy, Inner Race Fault, or Outer Race Fault.
- Produces class probabilities and window-level predictions.

2.4 Explainable AI

- SHAP explains feature contributions to model predictions.
- LIME provides local explanations for individual predictions.
- Explanations are interpreted as model evidence, not proof of physical causation.

2.5 Physics-Based Evidence

Analyzes vibration characteristics and relevant bearing fault-frequency patterns to provide independent engineering evidence where the required bearing and operating parameters are available.

2.6 LLM Reasoning

Uses an LLM through Ollama to interpret the available diagnostic evidence and generate evidence-grounded explanations.

2.7 Agentic AI Investigation

The Agentic AI component coordinates diagnostic investigation, selects relevant analysis tools, evaluates available evidence, and develops root-cause hypotheses and maintenance recommendations.

2.8 Dashboard

Provides two interfaces:

- Operator View: Diagnostic summary, signal visualization, condition trends, and maintenance recommendations.
- Engineer/Researcher View: ML results, explainability, physics-based evidence, investigation details, and root-cause analysis.

3. Diagnostic Workflow

Single .mat Recording
         |
         v
Signal Processing
         |
         v
Feature Extraction
         |
         v
LightGBM Prediction
         |
         v
SHAP and LIME
         |
         v
Physics-Based Analysis
         |
         v
LLM Evidence Interpretation
         |
         v
Agentic AI Investigation
         |
         v
Root Cause Hypotheses
         |
         v
Maintenance Recommendations

4. Evidence Interpretation

The system distinguishes between:

- Model Evidence: Prediction probabilities and feature contributions.
- Signal Evidence: Measured vibration characteristics.
- Physics-Based Evidence: Fault-frequency and mechanical signatures.
- Root-Cause Hypotheses: Possible physical explanations supported by available evidence.

A feature that strongly influences a prediction is not automatically the physical cause of a fault.

5. Important Limitations

- Model confidence is not equivalent to diagnostic accuracy.
- Accuracy, precision, recall, F1-score, and confusion matrix require verified ground-truth labels.
- Physics-based interpretation depends on available bearing geometry, rotational speed, and signal quality.
- LLM-generated explanations must remain grounded in measured evidence.
- Maintenance recommendations are decision-support outputs and require engineering verification.
