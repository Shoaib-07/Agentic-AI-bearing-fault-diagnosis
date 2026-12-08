Testing and Validation

1. Purpose

This document describes the testing approach for the Agentic AI-Based Bearing Fault Diagnosis System.

Testing focuses on signal processing, machine learning inference, explainability, physics-based evidence, Agentic AI reasoning, and dashboard functionality.

2. Testing Areas

2.1 Signal Input

- Verify that supported MATLAB ".mat" recordings can be uploaded.
- Check signal extraction and metadata handling.
- Check handling of missing or invalid signal data.

2.2 Feature Extraction

Verify the extraction of the following features:

- Envelope RMS
- Dominant Frequency
- Kurtosis
- Spectral Centroid
- Peak Magnitude

2.3 Machine Learning

- Verify model and scaler loading.
- Check prediction generation.
- Check class-probability output.
- Check window-level prediction handling.
- Verify that inference does not depend on filenames.

2.4 Explainable AI

- Verify SHAP explanation generation.
- Verify LIME local explanation generation.
- Check feature names and class-index consistency.
- Handle explanation errors without silently presenting fabricated results.

2.5 Physics-Based Evidence

- Verify signal and frequency calculations.
- Check that required bearing and operating parameters are available.
- Distinguish measured evidence from unsupported physical assumptions.

2.6 LLM Reasoning

- Check Ollama connectivity.
- Verify the configured LLM is available.
- Check that reasoning uses actual diagnostic evidence.
- Verify fallback handling when the LLM is unavailable.

2.7 Agentic AI

- Check investigation execution.
- Verify tool selection and evidence collection.
- Check root-cause hypothesis generation.
- Verify that recommendations are linked to available evidence.

2.8 Dashboard

- Check single-file upload.
- Check Operator View.
- Check Engineer/Researcher View.
- Check signal plots and historical trends.
- Check diagnostic report generation.

3. Evaluation Metric Policy

The single-file diagnostic workflow does not have an independently verified ground-truth label for every uploaded recording.

Therefore, Accuracy, Precision, Recall, F1-score, and Confusion Matrix must not be presented as performance metrics for an individual unlabeled recording.

Model validation metrics, when available, must be clearly identified as separate model-level evaluation results.

4. Suggested Manual Testing

1. Upload a valid Healthy recording.
2. Upload a valid Inner Race Fault recording.
3. Upload a valid Outer Race Fault recording.
4. Rename a recording and verify that its prediction is not determined by its filename.
5. Compare the extracted signal features across recordings.
6. Check SHAP and LIME explanations.
7. Review physics-based evidence.
8. Verify the Agentic AI investigation and RCA.
9. Check that historical analysis records are handled correctly.
10. Restart the dashboard and check persistent history.

5. Reporting Test Results

Record the following for each test:

Test| Result| Notes
MATLAB file upload| Pass/Fail| 
Signal extraction| Pass/Fail| 
Feature extraction| Pass/Fail| 
ML inference| Pass/Fail| 
SHAP explanation| Pass/Fail| 
LIME explanation| Pass/Fail| 
Physics-based evidence| Pass/Fail| 
LLM reasoning| Pass/Fail| 
Agentic investigation| Pass/Fail| 
Dashboard functionality| Pass/Fail| 

Only report a test as passed after it has actually been executed.
