"""Build leakage-safe grouped evaluation assets from train_data only.

The grouping unit is the original recording (.mat file), so overlapping
windows from a recording cannot be split across the fit and validation sides.
No test_data path is referenced by this script.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "Phase5_Agentic_AI"
sys.path.insert(0, str(AGENT_DIR))
from tools.xai_tool import build_train_only_feature_reference, ARTIFACT_DIR, CLASS_TO_ID
from tools.raw_feature_pipeline import FEATURES, load_frozen_artifacts


def main() -> None:
    frame = build_train_only_feature_reference(force=True)
    labels = frame["Label"].astype(str).to_numpy()
    groups = frame["File"].astype(str).to_numpy()
    X = frame[FEATURES].astype(float).to_numpy()
    model_template, _ = load_frozen_artifacts()
    logo = LeaveOneGroupOut()
    oof_pred = np.empty(len(frame), dtype=object)
    oof_probs = np.zeros((len(frame), len(model_template.classes_)), dtype=float)
    class_names = [str(x) for x in model_template.classes_]

    fold_total = len(np.unique(groups))
    for fold, (train_idx, valid_idx) in enumerate(logo.split(X, labels, groups), start=1):
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X[train_idx]), columns=FEATURES)
        X_valid = pd.DataFrame(scaler.transform(X[valid_idx]), columns=FEATURES)
        model = clone(model_template)
        model.fit(X_train, labels[train_idx])
        oof_probs[valid_idx] = model.predict_proba(X_valid)
        oof_pred[valid_idx] = np.asarray(model.classes_)[np.argmax(oof_probs[valid_idx], axis=1)]
        print(f"Fold {fold}/{fold_total}: held out {groups[valid_idx[0]]}")

    frame = frame.copy()
    frame["OOF_Prediction"] = oof_pred
    for i, class_name in enumerate(class_names):
        frame[f"OOF_P_{class_name}"] = oof_probs[:, i]
    recording_rows = []
    for filename, group in frame.groupby("File", sort=True):
        true_label = str(group["Label"].iloc[0])
        mean_probs = {c: float(group[f"OOF_P_{c}"].mean()) for c in class_names}
        prediction = max(mean_probs, key=mean_probs.get)
        recording_rows.append({
            "file": filename, "fault_id": CLASS_TO_ID[true_label],
            "ground_truth": true_label, "prediction": prediction,
            "predicted_fault_id": CLASS_TO_ID.get(prediction, "UNKNOWN"),
            "correct": bool(prediction == true_label),
            "window_count": int(len(group)),
            "mean_window_probabilities": mean_probs,
        })

    y_true = [r["ground_truth"] for r in recording_rows]
    y_pred = [r["prediction"] for r in recording_rows]
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, average="macro", zero_division=0
    )
    report = classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)
    result = {
        "evaluation_type": "Leave-One-Recording-Out cross-validation",
        "data_scope": "train_data only; no test_data recordings were loaded or used",
        "split_unit": "original .mat recording; overlapping windows stay within one fold",
        "recordings": int(len(recording_rows)),
        "windows": int(len(frame)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
        "class_metrics": {
            class_name: {
                "fault_id": CLASS_TO_ID[class_name],
                "precision": float(report[class_name]["precision"]),
                "recall": float(report[class_name]["recall"]),
                "f1": float(report[class_name]["f1-score"]),
                "support_recordings": int(report[class_name]["support"]),
            } for class_name in class_names
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_names).tolist(),
        "class_order": class_names,
        "per_recording": recording_rows,
        "important_note": "These are internal train-only grouped cross-validation estimates, not external test-set performance. The user must independently evaluate the untouched test_data after delivery.",
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "grouped_cv_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    frame.to_csv(ARTIFACT_DIR / "train_only_oof_predictions.csv", index=False)
    print(json.dumps({k: result[k] for k in ["recordings", "windows", "accuracy", "precision_macro", "recall_macro", "f1_macro"]}, indent=2))
    print("Saved train-only assets to", ARTIFACT_DIR)

if __name__ == "__main__":
    main()
