"""Machine Learning (ML) interface: first-window evidence plus whole-recording summary."""
from __future__ import annotations
from pathlib import Path
from typing import Dict

from .raw_feature_pipeline import predict_window, extract_case_features
from .xai_tool import predict_recording_tool, CLASS_TO_ID


def ml_diagnosis_tool(case: Dict) -> Dict:
    try:
        if not isinstance(case, dict):
            return {"status": "failed", "message": "Case input must be a dictionary."}
        mat_file = case.get("mat_file")
        if not mat_file:
            return {"status": "failed", "message": "MAT file path is missing."}
        window = int(case.get("window", 0))
        result = predict_window(mat_file, window)
        if result.get("status") != "success":
            return result

        # For a whole recording, also return all-window probabilities. The
        # first-window prediction remains available for backward-compatible
        # physics/fusion evidence; the case summary is clearly distinguished.
        if "window" not in case:
            recording = case.get("recording_prediction")
            if not isinstance(recording, dict) or recording.get("status") != "success":
                recording = predict_recording_tool(mat_file)
            if recording.get("status") == "success":
                result["recording_summary"] = {
                    "predicted_fault": recording.get("predicted_fault"),
                    "fault_id": recording.get("fault_id"),
                    "mean_window_probabilities": recording.get("mean_window_probabilities"),
                    "window_count": recording.get("window_count"),
                    "operating_conditions": recording.get("operating_conditions"),
                    "probability_semantics": recording.get("probability_semantics"),
                }
        result["fault_id"] = CLASS_TO_ID.get(result.get("fault"), "UNKNOWN")
        return result
    except Exception as exc:
        return {"status": "failed", "message": f"{type(exc).__name__}: {exc}"}


def extract_all_ml_windows(mat_file: str | Path):
    """Return canonical raw features for every diagnostic window."""
    return extract_case_features(mat_file)
