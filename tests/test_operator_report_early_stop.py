import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "Phase5_Agentic_AI"
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))

from agents.state import DiagnosticState
from tools.operator_report_tool import operator_report_tool


def test_early_stopped_case_reports_multiwindow_as_not_assessed():
    state = DiagnosticState(case_id="EARLY_STOP")
    state.final_diagnosis = "OuterRaceFault"
    state.ml_result = {
        "status": "success",
        "fault": "OuterRaceFault",
        "confidence": 0.94,
    }
    state.physics_result = {
        "status": "success",
        "diagnosis": "OuterRaceFault",
        "strength": "STRONG",
        "BPFI_Dominance": 0.008,
        "BPFO_Dominance": 0.992,
    }
    state.fusion_result = {
        "status": "success",
        "diagnosis": "OuterRaceFault",
        "decision": "CONFIRMED",
    }
    state.rca_result = {
        "status": "success",
        "diagnosis": "OuterRaceFault",
        "root_cause_category": "Outer-race bearing defect",
        "likely_mechanism": "BPFO-related vibration response.",
        "supporting_evidence": ["Strong physics evidence."],
        "operator_investigation": ["Inspect the bearing outer race."],
        "confidence_note": "Physical cause requires inspection.",
    }

    result = operator_report_tool(state)

    assert result["status"] == "success"
    assert result["multi_window_assessed"] is False
    assert result["multi_window_status"] == "NOT_ASSESSED"
    assert result["windows_analyzed"] is None
    assert result["diagnostic_consistency"] is None
    assert result["strong_physics_windows"] is None
    assert "intentionally skipped" in result["multi_window_note"]
    assert "Windows analyzed: N/A" in result["report"]
    assert "Diagnosis consistency: N/A" in result["report"]
    assert "Strong physics windows: N/A" in result["report"]
