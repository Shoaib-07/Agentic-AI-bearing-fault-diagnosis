from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "Phase5_Agentic_AI"
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))
from agents.state import DiagnosticState
from tools.operator_status_tool import operator_status_tool

def test_fault_limitation_is_fault_specific():
    s = DiagnosticState("X")
    s.status = "COMPLETED"
    s.final_diagnosis = "OuterRaceFault"
    s.final_resolution = "RESOLVED_BY_STRONG_PHYSICS"
    s.physics_result = {"strength": "STRONG"}
    s.ml_result = {"fault": "InnerRaceFault", "confidence": 0.999}
    s.reanalysis_result = {"windows_analyzed": 5, "diagnosis_consistency": 1.0, "final_diagnosis_source": "physics"}
    s.evidence_stopping_result = {"stop": True}
    out = operator_status_tool(s)
    assert "no-confirmation result" not in out["limitation"].lower()
    assert "physical root cause" in out["limitation"].lower()
