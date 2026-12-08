import json
import os
import pytest
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "Phase5_Agentic_AI"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import agents.agentic_controller as controller


def _fake_chat(prefer_quality=False):
    def fake_chat(model, messages, format=None, options=None):
        prompt = messages[-1]["content"]
        match = re.search(r"ELIGIBLE ACTIONS \(you MUST choose exactly one of these\):\n(\{.*?\})\n\nDECISION RULES:", prompt, re.S)
        eligible = list(json.loads(match.group(1)).keys())
        action = "evidence_quality" if prefer_quality and "evidence_quality" in eligible else eligible[0]
        return {"message": {"content": json.dumps({"action": action, "reason": f"Selected {action} from the eligible actions."})}}

    return fake_chat


@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user's independent evaluation.")
def test_planner_does_not_repeat_evidence_quality_without_new_evidence(monkeypatch):
    monkeypatch.setattr(controller, "chat", _fake_chat(prefer_quality=True))
    state = controller.run_agentic_case(
        "TEST_BASELINE",
        {"mat_file": str(ROOT / "test_data" / "baseline_3.mat")},
        max_steps=20,
    )
    actions = [x["action"] for x in state.tool_history]
    assert state.status == "COMPLETED"
    assert state.final_diagnosis == "NO_CONFIRMED_FAULT"
    assert actions.count("evidence_quality") == 2  # once before and once after reanalysis
    for a, b in zip(actions, actions[1:]):
        assert a != b


def test_single_eligible_action_is_policy_required_not_fake_llm_choice(monkeypatch):
    def fail_chat(*args, **kwargs):
        raise AssertionError("Ollama must not be called when policy leaves one valid action.")
    monkeypatch.setattr(controller, "chat", fail_chat)
    from agents.state import DiagnosticState
    s = DiagnosticState(case_id="TEST")
    action, reason, source, proposed = controller._llm_choose_action(s, "llama3.2:3b")
    assert action == "ml_diagnosis"
    assert source == "policy_required"


def test_invalid_llm_action_is_retried(monkeypatch):
    calls = {"n": 0}
    def fake_chat(model, messages, format=None, options=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"message": {"content": json.dumps({"action": "nonsense", "reason": "invalid"})}}
        prompt = messages[-1]["content"]
        match = re.search(r"ELIGIBLE ACTIONS \(you MUST choose exactly one of these\):\n(\{.*?\})\n\nDECISION RULES:", prompt, re.S)
        eligible = list(json.loads(match.group(1)).keys())
        action = eligible[-1]
        return {"message": {"content": json.dumps({"action": action, "reason": "Selected an eligible action from the current evidence."})}}
    monkeypatch.setattr(controller, "chat", fake_chat)
    from agents.state import DiagnosticState
    s = DiagnosticState(case_id="TEST")
    s.ml_result = {"status":"success","fault":"Healthy","confidence":0.9,"margin":0.8}
    s.physics_result = {"status":"success","diagnosis":"Healthy_or_Insufficient","strength":"LOW"}
    s.fusion_result = {"status":"success","diagnosis":"Healthy","confidence":0.9}
    s.evidence_quality_result = {"status":"success","overall_evidence_quality":0.55,"quality_label":"MODERATE"}
    s.evidence_stopping_result = {"status":"success","stop":False,"decision":"CONTINUE"}
    action, reason, source, proposed = controller._llm_choose_action(s, "llama3.2:3b")
    assert calls["n"] == 2
    assert action in controller._eligible_actions(s)
    assert source == "ollama"


def test_adversarial_planner_cannot_create_reanalysis_loop(monkeypatch):
    """Even if Ollama always asks for reanalysis, new evidence must force reassessment and termination."""
    def adversarial_chat(model, messages, format=None, options=None):
        prompt = messages[-1]["content"]
        match = re.search(r"ELIGIBLE ACTIONS \(you MUST choose exactly one of these\):\n(\{.*?\})\n\nDECISION RULES:", prompt, re.S)
        eligible = list(json.loads(match.group(1)).keys())
        action = "reanalyze_signal" if "reanalyze_signal" in eligible else eligible[0]
        return {"message": {"content": json.dumps({"action": action, "reason": "Select an eligible action from the current evidence."})}}

    monkeypatch.setattr(controller, "chat", adversarial_chat)
    state = controller.run_agentic_case(
        "TEST_INNER",
        {"mat_file": str(ROOT / "train_data" / "InnerRaceFault_vload_2.mat")},
        max_steps=20,
    )
    actions = [x["action"] for x in state.tool_history]
    assert state.status == "COMPLETED"
    assert state.final_diagnosis == "InnerRaceFault"
    assert actions.count("reanalyze_signal") == 0
    assert actions.count("evidence_quality") == 1
    assert actions.count("evidence_stopping") == 1
    assert actions[-2:] == ["root_cause_analysis", "operator_report"]


def test_planner_truncated_json_retries(monkeypatch):
    # Exercise the production controller's bounded retry for malformed planner JSON.
    import agents.agentic_controller as controller
    from agents.state import DiagnosticState
    state=DiagnosticState(case_id='PLANNER_TRUNC')
    state.ml_result={'status':'success','fault':'Healthy','confidence':0.99}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW'}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.evidence_quality_result={'status':'success','quality_label':'MODERATE','overall_evidence_quality':0.7}
    state.evidence_stopping_result={'status':'success','stop':False,'decision':'CONTINUE'}
    state.reanalysis_result=None
    state.tool_history=[]
    calls=[]
    def fake_chat(*args, **kwargs):
        calls.append(kwargs.get('options',{}).get('num_predict'))
        if len(calls)==1:
            return {'message': {'content':'{"action":"adaptive_investigation","reason":["'}}
        return {'message': {'content':'{"action":"reanalyze_signal","reason":"Additional evidence is justified."}'}}
    monkeypatch.setattr(controller,'chat',fake_chat)
    action, reason, source, proposed = controller._llm_choose_action(state,'qwen3:4b')
    assert calls[:2] == [96,160]
    assert action in controller._eligible_actions(state)
