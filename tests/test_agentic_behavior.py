import json, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; AGENT=ROOT/'Phase5_Agentic_AI'
if str(AGENT) not in sys.path: sys.path.insert(0,str(AGENT))
import agents.agentic_controller as controller
from agents.state import DiagnosticState


def fake_chat(model, messages, format=None, options=None):
    prompt=messages[-1]['content']
    m=re.search(r'ELIGIBLE ACTIONS .*?:\n(\{.*?\})\n\nDECISION RULES',prompt,re.S)
    eligible=list(json.loads(m.group(1)))
    action='evidence_quality' if 'evidence_quality' in eligible else eligible[0]
    return {'message':{'content':json.dumps({'action':action,'reason':'Selected from current evidence and eligible actions.'})}}


def test_policy_changes_with_state():
    s=DiagnosticState(case_id='x')
    assert controller._eligible_actions(s)==['ml_diagnosis']
    s.ml_result={'status':'success','fault':'OuterRaceFault','confidence':0.95,'margin':0.4}
    eligible = controller._eligible_actions(s)
    assert eligible[0] == 'physics_diagnosis'
    assert 'shap_explanation' in eligible and 'lime_explanation' in eligible
    s.shap_result={'status':'success'}; s.lime_result={'status':'success'}
    s.parameter_trend_result={'status':'success'}
    s.physics_result={'status':'success','diagnosis':'OuterRaceFault','strength':'STRONG'}
    assert controller._eligible_actions(s)==['fusion']
    s.fusion_result={'status':'success','diagnosis':'OuterRaceFault','confidence':0.95}
    assert controller._eligible_actions(s)==['evidence_quality']
    s.evidence_quality_result={'status':'success','overall_evidence_quality':0.95,'quality_label':'HIGH'}
    assert controller._eligible_actions(s)==['evidence_stopping']


import os
import pytest

@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user's independent evaluation.")
def test_real_cases_use_production_controller_and_finish(monkeypatch):
    monkeypatch.setattr(controller,'chat',fake_chat)
    cases=[('baseline_3.mat','NO_CONFIRMED_FAULT'),('InnerRaceFault_vload_6.mat','InnerRaceFault'),('OuterRaceFault_3.mat','OuterRaceFault')]
    for name, expected in cases:
        state=controller.run_agentic_case('TEST_'+name,{'mat_file':str(ROOT/'test_data'/name)},max_steps=20)
        assert state.status=='COMPLETED'
        assert state.final_diagnosis==expected
        assert state.run_id and state.llm_model
        assert state.final_resolution
        assert state.tool_history
