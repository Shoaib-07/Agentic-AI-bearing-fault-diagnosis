import json, re, sys, os
import pytest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; AGENT=ROOT/'Phase5_Agentic_AI'
if str(AGENT) not in sys.path: sys.path.insert(0,str(AGENT))
import agents.agentic_controller as controller
from agents.state import DiagnosticState
from tools.evidence_quality_tool import evidence_quality_tool
from tools.evidence_stopping_tool import evidence_stopping_tool

def planner(model,messages,format=None,options=None):
    prompt=messages[-1]['content']
    m=re.search(r'ELIGIBLE ACTIONS .*?:\n(\{.*?\})\n\nDECISION RULES',prompt,re.S)
    eligible=list(json.loads(m.group(1)))
    # Only choose among genuinely optional actions. Mandatory policy actions
    # are never misreported as LLM decisions.
    action=eligible[0]
    if 'adaptive_investigation' in eligible and 'reanalyze_signal' in eligible:
        action='adaptive_investigation'
    return {'message':{'content':json.dumps({'action':action,'reason':'Selected from the current evidence state and eligible actions.'})}}

def test_strong_agreement_is_not_forced_into_reanalysis():
    s=DiagnosticState(case_id='strong')
    s.ml_result={'status':'success','fault':'OuterRaceFault','confidence':0.84,'margin':0.67}
    s.physics_result={'status':'success','diagnosis':'OuterRaceFault','strength':'STRONG'}
    s.fusion_result={'status':'success','diagnosis':'OuterRaceFault','confidence':0.84}
    q=evidence_quality_tool(s.ml_result,s.physics_result,None)
    assert q['temporal_evidence_quality'] is None
    assert q['temporal_evidence_status']=='NOT_AVAILABLE'
    assert q['overall_evidence_quality']>=0.80
    stop=evidence_stopping_tool(s.ml_result,s.physics_result,q,None)
    assert stop['stop'] is True

@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user's independent evaluation.")
def test_terminal_completion_at_step_budget(monkeypatch):
    monkeypatch.setattr(controller,'chat',planner)
    path=ROOT/'test_data'/'OuterRaceFault_3.mat'
    state=controller.run_agentic_case('REG_OUTER',{'mat_file':str(path)},max_steps=8)
    assert state.status=='COMPLETED'
    assert state.final_resolution != 'MAX_STEPS_REACHED'
    assert state.operator_report is not None
    assert state.rca_result is not None

@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user's independent evaluation.")
def test_llm_and_policy_decisions_are_separate(monkeypatch):
    monkeypatch.setattr(controller,'chat',planner)
    path=ROOT/'test_data'/'baseline_3.mat'
    state=controller.run_agentic_case('REG_HEALTHY',{'mat_file':str(path)},max_steps=15)
    llm=sum(x.get('decision_source')=='ollama' for x in state.tool_history)
    policy=sum(x.get('decision_source')=='policy_required' for x in state.tool_history)
    assert state.status=='COMPLETED'
    assert llm >= 1
    assert policy >= 1
