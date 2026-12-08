import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "Phase5_Agentic_AI"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from agents.state import DiagnosticState
from agents.agentic_controller import _eligible_actions


def _state(**kwargs):
    s = DiagnosticState(case_id="TEST")
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def ok():
    return {"status": "success"}


def test_prerequisites_are_not_skipped():
    s = _state()
    assert _eligible_actions(s) == ["ml_diagnosis"]
    s.ml_result = ok()
    eligible = _eligible_actions(s)
    assert eligible[0] == "physics_diagnosis"
    assert "shap_explanation" in eligible and "lime_explanation" in eligible
    s.shap_result = ok(); s.lime_result = ok(); s.parameter_trend_result = ok()
    s.physics_result = ok()
    assert _eligible_actions(s) == ["fusion"]
    s.fusion_result = ok()
    assert _eligible_actions(s) == ["evidence_quality"]


def test_meta_actions_do_not_repeat_without_new_evidence():
    s = _state(ml_result=ok(), physics_result=ok(), fusion_result=ok(), evidence_quality_result=ok())
    s.evidence_stopping_result = {"status": "success", "stop": False}
    assert "evidence_stopping" not in _eligible_actions(s)
    assert "reanalyze_signal" in _eligible_actions(s)


def test_reanalysis_requires_fresh_quality_then_stopping():
    s = _state(ml_result=ok(), physics_result=ok(), fusion_result=ok(), reanalysis_result=ok())
    s.shap_result = ok(); s.lime_result = ok(); s.parameter_trend_result = ok()
    assert _eligible_actions(s) == ["evidence_quality"]
    s.evidence_quality_result = ok()
    assert "evidence_stopping" in _eligible_actions(s)
    assert "evidence_quality" not in _eligible_actions(s)
