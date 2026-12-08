from pathlib import Path
import os
import pytest
import sys

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "Phase5_Agentic_AI"
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))

from agents.agentic_controller import run_agentic_case
from tools.evidence_quality_tool import evidence_quality_tool
from tools.fusion_tool import fusion_tool


@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user independent evaluation.")
def test_conflict_has_no_synthetic_final_probability():
    path = ROOT / "test_data" / "OuterRaceFault_vload_7.mat"
    state = run_agentic_case(
        "TEST_CONFIDENCE_CONFLICT",
        {"mat_file": str(path)},
        model="__missing_local_model__",
        max_steps=20,
    )
    assert state.status == "COMPLETED"
    assert state.final_diagnosis == "OuterRaceFault"
    assert state.reanalysis_result["resolution"] == "RESOLVED_BY_STRONG_PHYSICS"
    assert state.final_confidence is None
    assert state.final_confidence_type == "physics_resolution"
    assert "calibrated case-level probability" in state.final_confidence_explanation.lower()


@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user independent evaluation.")
def test_no_confirmed_fault_is_not_labeled_healthy_or_given_fake_confidence():
    path = ROOT / "test_data" / "baseline_3.mat"
    state = run_agentic_case(
        "TEST_NO_CONFIRMED_FAULT",
        {"mat_file": str(path)},
        model="__missing_local_model__",
        max_steps=20,
    )
    assert state.status == "COMPLETED"
    assert state.final_resolution == "NO_CONFIRMED_FAULT"
    assert state.final_diagnosis == "NO_CONFIRMED_FAULT"
    assert state.final_confidence is None
    assert state.final_confidence_type == "not_established"
    assert "does not prove" in state.final_confidence_explanation.lower()
    assert state.operator_report["report"]
    assert "No Confirmed Fault" in state.operator_report["report"]
    assert "Healthy Bearing" not in state.operator_report["report"]


def test_healthy_and_healthy_or_insufficient_are_compatible_sources():
    ml = {"status": "success", "fault": "Healthy", "confidence": 0.999, "margin": 0.99}
    physics = {"status": "success", "diagnosis": "Healthy_or_Insufficient", "strength": "LOW"}
    eq = evidence_quality_tool(ml, physics, None)
    assert eq["cross_source_quality"] == 0.75
    assert eq["ml_physics_agreement"] is False


@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user independent evaluation.")
def test_agreement_case_has_no_synthetic_final_probability():
    path = ROOT / "test_data" / "OuterRaceFault_3.mat"
    state = run_agentic_case(
        "TEST_CONFIDENCE_AGREEMENT",
        {"mat_file": str(path)},
        model="__missing_local_model__",
        max_steps=20,
    )
    assert state.status == "COMPLETED"
    assert state.final_diagnosis == "OuterRaceFault"
    assert state.final_confidence is None
    assert state.final_confidence_type == "multi_source_agreement"
    assert state.final_resolution == "CONFIRMED_BY_INDEPENDENT_AGREEMENT"


def test_fusion_confidence_is_not_presented_as_case_probability():
    ml = {"status": "success", "fault": "InnerRaceFault", "confidence": 0.999, "margin": 0.99}
    physics = {"status": "success", "diagnosis": "OuterRaceFault", "strength": "STRONG"}
    fusion = fusion_tool(ml, physics)
    assert fusion["decision"] == "CONFLICT"
    assert fusion["confidence"] is None
    assert fusion["ml_source_confidence"] == ml["confidence"]
