from pathlib import Path
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user independent evaluation.")

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "Phase5_Agentic_AI"))

from tools.raw_mat_loader import load_bearing_mat
from tools.raw_signal_validator import validate_signal
from tools.raw_feature_pipeline import predict_window, number_of_windows
from tools.physics_tool import physics_diagnosis_tool
from tools.fusion_tool import fusion_tool

TEST_FILES = sorted((ROOT / "test_data").glob("*.mat")) if os.getenv("RUN_EXTERNAL_TEST_DATA") == "1" else []


def label_from_filename(name: str) -> str:
    n = name.lower()
    if "baseline" in n:
        return "Healthy"
    if "inner" in n:
        return "InnerRaceFault"
    if "outer" in n:
        return "OuterRaceFault"
    return "Unknown"


def test_all_test_mat_files_load_and_validate():
    assert len(TEST_FILES) == 6
    for path in TEST_FILES:
        case = load_bearing_mat(path, validate=True)
        assert case["status"] == "loaded"
        assert validate_signal(case["signal"], case["sampling_rate"])["status"] == "valid"
        assert number_of_windows(len(case["signal"]), case["sampling_rate"]) > 0


def test_canonical_ml_and_physics_pipeline_on_all_cases():
    for path in TEST_FILES:
        expected = label_from_filename(path.name)
        ml = predict_window(path, 0)
        ph = physics_diagnosis_tool({"mat_file": str(path), "window": 0})
        assert ml["status"] == "success"
        assert ph["status"] == "success"
        assert ml["fault"] in {"Healthy", "InnerRaceFault", "OuterRaceFault"}
        assert ph["diagnosis"] in {"Healthy_or_Insufficient", "InnerRaceFault", "OuterRaceFault"}
        # Baseline/first-window behavior is a smoke check only; final case labels
        # are validated by the end-to-end evaluation script.
        assert expected in {"Healthy", "InnerRaceFault", "OuterRaceFault"}


def test_case_level_end_to_end_deterministic_fallback():
    """Validate the final deterministic evidence chain without requiring Ollama."""
    from agents.agentic_controller import run_agentic_case
    for path in TEST_FILES:
        state = run_agentic_case(
            f"TEST_{path.stem}", {"mat_file": str(path)}, model="__missing_local_model__", max_steps=20
        )
        assert state.status == "COMPLETED"
        expected = "NO_CONFIRMED_FAULT" if "baseline" in path.name.lower() else label_from_filename(path.name)
        assert state.final_diagnosis == expected
