Explainable AI and Data Policy

1. Explainable AI

The system uses SHAP and LIME to interpret machine learning predictions for bearing fault diagnosis.

SHAP

SHAP estimates the contribution of individual input features to a model prediction.

It helps identify which features increase or decrease the predicted class output.

LIME

LIME builds a locally interpretable approximation of the model around a particular input.

It helps explain the model's behavior for an individual prediction.

2. Interpretation of Feature Importance

The project uses the following diagnostic features:

- Envelope RMS
- Dominant Frequency
- Kurtosis
- Spectral Centroid
- Peak Magnitude

These features describe different vibration signal characteristics.

A high feature contribution indicates that the feature influenced the model prediction. It does not prove that the feature physically caused the bearing fault.

3. Evidence Hierarchy

The diagnostic system distinguishes between:

1. ML Evidence: Predicted class and probability distribution.
2. XAI Evidence: SHAP and LIME feature contributions.
3. Signal Evidence: Measured vibration characteristics and extracted features.
4. Physics-Based Evidence: Bearing fault-frequency patterns and mechanical interpretation.
5. Root-Cause Hypotheses: Possible physical explanations supported by the available evidence.

Physical root causes require appropriate engineering verification.

4. Dataset Reference

The project uses vibration recordings obtained from the following external source:

Dataset: Rolling Element Bearing Fault Diagnosis Data

Provider: MathWorks

Source: https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data

Original dataset files are not included in this repository. Users should access the dataset from its original source and follow its applicable licence, citation, and usage conditions.

5. Data Handling

- The dashboard accepts one MATLAB ".mat" recording at a time.
- Original research dataset recordings are not distributed through this repository.
- Users should not upload confidential or personally identifiable data.
- Local diagnostic history and generated outputs should be managed carefully.
- API keys, credentials, and private configuration values must not be committed to GitHub.

6. Ground Truth and Performance Metrics

The diagnostic workflow does not infer ground-truth labels from filenames.

For an unlabeled recording, the system can report predictions and probability distributions, but cannot calculate genuine Accuracy, Precision, Recall, F1-score, or a Confusion Matrix for that recording without independently verified labels.

7. Responsible Interpretation

SHAP and LIME explain model behavior; they do not establish physical causation.

Likewise, LLM-generated reasoning and root-cause hypotheses must be grounded in available diagnostic evidence and independently verified before operational decisions.
