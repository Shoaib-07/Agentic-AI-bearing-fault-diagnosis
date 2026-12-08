from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "Phase5_Agentic_AI"
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))

from tools.xai_tool import (
    build_train_only_feature_reference, predict_recording_tool,
    shap_explanation_tool, lime_explanation_tool, parameter_trend_tool,
    build_lime_fault_reference, CLASS_TO_ID, METRICS_PATH, predict_recording_tool,
)


def test_train_reference_uses_only_train_directory():
    frame = build_train_only_feature_reference()
    assert set(frame["Label"].unique()) == {"Healthy", "InnerRaceFault", "OuterRaceFault"}
    assert len(frame["File"].unique()) == 14
    assert all((ROOT / "train_data" / name).exists() for name in frame["File"].unique())
    assert not any("test_data" in str(name).lower() for name in frame["File"].unique())


def test_recording_prediction_returns_window_probabilities():
    result = predict_recording_tool(ROOT / "train_data" / "InnerRaceFault_vload_1.mat")
    assert result["status"] == "success"
    assert result["fault_id"] == "F1"
    assert result["window_count"] > 1
    assert "not a calibrated recording-level probability" in result["probability_semantics"]
    from tools.ml_tool import ml_diagnosis_tool
    ml = ml_diagnosis_tool({"mat_file": str(ROOT / "train_data" / "InnerRaceFault_vload_1.mat"), "recording_prediction": result})
    assert ml["status"] == "success"
    assert ml["recording_summary"]["fault_id"] == "F1"
    assert ml["recording_summary"]["window_count"] == result["window_count"]


def test_shap_local_and_global_explanations_use_train_reference():
    result = shap_explanation_tool(ROOT / "train_data" / "InnerRaceFault_vload_1.mat", 0)
    assert result["status"] == "success"
    assert result["fault_id"] == "F1"
    assert len(result["local_importance"]) == 5
    assert len(result["global_importance"]) == 5
    assert result["background_source"] == "train_data only"


def test_lime_is_optional_until_dependencies_are_installed():
    result = lime_explanation_tool(ROOT / "train_data" / "InnerRaceFault_vload_1.mat", 0)
    assert result["status"] == "success"
    if result["status"] == "success":
        assert result["background_source"] == "train_data only"
        assert result["scope"] == "local explanation for this window only"


def test_parameter_trend_compares_against_healthy_training_reference():
    result = parameter_trend_tool(ROOT / "train_data" / "InnerRaceFault_vload_1.mat", "Envelope_RMS")
    assert result["status"] == "success"
    assert result["reference_source"] == "Healthy recordings in train_data only"
    assert result["window_count"] > 1
    assert "not a verified physical alarm threshold" in result["limitation"]


def test_grouped_cv_metrics_are_train_only():
    import json
    assert METRICS_PATH.exists()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["evaluation_type"] == "Leave-One-Recording-Out cross-validation"
    assert metrics["data_scope"].startswith("train_data only")
    assert metrics["recordings"] == 14
    assert set(metrics["class_metrics"]) == set(CLASS_TO_ID)


def test_agentic_manager_can_request_xai_tools_dynamically(monkeypatch):
    import json
    import re
    import agents.agentic_controller as controller

    def xai_first_planner(model, messages, format=None, options=None):
        prompt = messages[-1]["content"]
        match = re.search(r"ELIGIBLE ACTIONS \(you MUST choose exactly one of these\):\n(\{.*?\})\n\nDECISION RULES:", prompt, re.S)
        eligible = list(json.loads(match.group(1)).keys())
        for candidate in ["shap_explanation", "lime_explanation", "parameter_trend"]:
            if candidate in eligible:
                action = candidate
                break
        else:
            action = eligible[0]
        return {"message": {"content": json.dumps({"action": action, "reason": "Requesting the next useful ML explanation or required evidence tool."})}}

    monkeypatch.setattr(controller, "chat", xai_first_planner)
    state = controller.run_agentic_case(
        "TRAIN_ONLY_XAI_AGENT",
        {"mat_file": str(ROOT / "train_data" / "InnerRaceFault_vload_1.mat")},
        model="test-planner",
        max_steps=22,
    )
    actions = [x["action"] for x in state.tool_history]
    assert actions[0] == "ml_diagnosis"
    assert "shap_explanation" in actions
    assert "lime_explanation" in actions
    assert "parameter_trend" in actions
    assert state.status == "COMPLETED"


def test_lime_fault_reference_table_has_three_dashboard_classes():
    result = build_lime_fault_reference(max_examples_per_class=2)
    assert result["status"] == "success"
    assert result["source"] == "train_data only"
    assert result["causal_claim"] is False
    assert {row["fault_id"] for row in result["rows"]} == {"F0", "F1", "F2"}
    assert all(row["responsible_parameters"] for row in result["rows"])
    assert all("not proof of physical causation" in row["reasoning"] for row in result["rows"])
