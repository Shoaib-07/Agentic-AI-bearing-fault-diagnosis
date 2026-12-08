import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Phase5_Agentic_AI'))
from agents.state import DiagnosticState
import tools.llm_diagnostic_reasoner as reasoner


def test_llm_diagnostic_judgment_is_case_specific(monkeypatch):
    state=DiagnosticState(case_id='INNER')
    state.ml_result={'status':'success','fault':'InnerRaceFault','confidence':0.97}
    state.physics_result={'status':'success','diagnosis':'InnerRaceFault','strength':'STRONG','BPFI_Dominance':0.96,'BPFO_Dominance':0.04}
    state.fusion_result={'status':'success','diagnosis':'InnerRaceFault','decision':'CONFIRMED'}
    state.evidence_quality_result={'status':'success','quality_label':'HIGH'}
    state.evidence_stopping_result={'status':'success','stop':True}
    state.knowledge_graph_context={'nodes':[],'relationships':[]}

    def fake_chat(model,messages,format=None,options=None):
        return {'message':{'content':json.dumps({
            'diagnosis':'InnerRaceFault','fault_location':'Inner Race',
            'reasoning':'ML and strong BPFI evidence agree on an inner-race fault.',
            'observed_evidence':['LightGBM supports InnerRaceFault.','BPFI dominance is strong.'],
            'inferred_mechanism':'Localized impact excitation associated with an inner-race defect.',
            'possible_root_causes':['Lubrication or contamination','Installation/load condition'],
            'root_cause_status':'requires_physical_verification',
            'operator_actions':['Inspect the inner race and lubrication condition.'],
            'diagnostic_confidence':'high','additional_investigation':'None unless maintenance history conflicts.'
        })}}
    monkeypatch.setattr(reasoner,'chat',fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:14b')
    assert out['status']=='success'
    assert out['diagnosis']=='InnerRaceFault'
    assert out['fault_location']=='Inner Race'


def test_no_confirmed_fault_is_valid_healthy_terminal_judgment(monkeypatch):
    state=DiagnosticState(case_id='BASELINE')
    state.ml_result={'status':'success','fault':'Healthy','confidence':0.99,'margin':0.98}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW'}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.evidence_quality_result={'status':'success','quality_label':'HIGH','overall_evidence_quality':0.82}
    state.evidence_stopping_result={'status':'success','stop':True,'decision':'STOP'}
    state.reanalysis_result={'status':'success','final_diagnosis':'NO_CONFIRMED_FAULT','majority_diagnosis':'NO_CONFIRMED_FAULT','resolution':'NO_CONFIRMED_FAULT','diagnosis_consistency':1.0,'windows_analyzed':5}
    state.knowledge_graph_context={'nodes':[],'relationships':[]}
    def fake_chat(model,messages,format=None,options=None,**kwargs):
        return {'message':{'content':json.dumps({
            'diagnosis':'NO_CONFIRMED_FAULT','fault_location':'No confirmed fault location',
            'reasoning':'The ML result is Healthy and multi-window reanalysis found no confirmed fault-specific evidence.',
            'observed_evidence':['ML classified the recording as Healthy.','Multi-window reanalysis resolved to NO_CONFIRMED_FAULT.'],
            'inferred_mechanism':'No fault mechanism is established.',
            'possible_root_causes':[],
            'root_cause_status':'not_applicable',
            'operator_actions':['Continue routine condition monitoring and investigate any new persistent anomaly.'],
            'diagnostic_confidence':'high','additional_investigation':'Trend future measurements if anomalies emerge.'
        })}}
    monkeypatch.setattr(reasoner,'chat',fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:8b')
    assert out['status']=='success'
    assert out['diagnosis']=='NO_CONFIRMED_FAULT'


def test_local_llm_json_syntax_repair_is_serialization_only():
    broken = '{diagnosis: "Healthy", "operator_actions": ["monitor"],}'
    out = reasoner._extract_json_object(broken)
    assert out["diagnosis"] == "Healthy"
    assert out["operator_actions"] == ["monitor"]


def test_healthy_graph_does_not_mark_low_bpfo_as_fault_support():
    from knowledge.knowledge_graph import build_case_graph
    state = DiagnosticState(case_id='BASELINE_GRAPH')
    state.ml_result = {'status':'success','fault':'Healthy'}
    state.physics_result = {
        'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW',
        'BPFO_Dominance':0.619,'BPFI_Dominance':0.381
    }
    state.fusion_result = {'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.final_diagnosis = 'NO_CONFIRMED_FAULT'
    graph = build_case_graph(state)
    assert not any(e.get('relation') == 'supports_fault_evidence' for e in graph['edges'])


def test_reasoner_accepts_common_qwen_json_formatting_defect(monkeypatch):
    state=DiagnosticState(case_id='BASELINE_REPAIR')
    state.ml_result={'status':'success','fault':'Healthy','confidence':0.99,'margin':0.98}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW'}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.evidence_quality_result={'status':'success','quality_label':'MODERATE'}
    state.evidence_stopping_result={'status':'success','stop':True,'decision':'STOP'}
    state.reanalysis_result={'status':'success','final_diagnosis':'NO_CONFIRMED_FAULT','majority_diagnosis':'NO_CONFIRMED_FAULT','resolution':'NO_CONFIRMED_FAULT','diagnosis_consistency':1.0}
    state.knowledge_graph_context={'nodes':[],'relationships':[]}
    malformed = '{diagnosis: "NO_CONFIRMED_FAULT", fault_location: "None", reasoning: "No confirmed fault is established.", observed_evidence: ["ML supports Healthy"], inferred_mechanism: "No fault mechanism is established.", possible_root_causes: [], root_cause_status: "not_applicable", operator_actions: ["Continue monitoring"], diagnostic_confidence: "high", additional_investigation: "Trend future measurements."}'
    def fake_chat(*args, **kwargs):
        return {'message': {'content': malformed}}
    monkeypatch.setattr(reasoner, 'chat', fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:4b')
    assert out['status']=='success'
    assert out['diagnosis']=='NO_CONFIRMED_FAULT'


def test_truncated_llm_json_triggers_one_retry_and_succeeds(monkeypatch):
    state=DiagnosticState(case_id='BASELINE_TRUNCATED')
    state.ml_result={'status':'success','fault':'Healthy','confidence':0.99,'margin':0.98}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW'}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.evidence_quality_result={'status':'success','quality_label':'MODERATE'}
    state.evidence_stopping_result={'status':'success','stop':True,'decision':'STOP'}
    state.reanalysis_result={'status':'success','final_diagnosis':'NO_CONFIRMED_FAULT','majority_diagnosis':'NO_CONFIRMED_FAULT','resolution':'NO_CONFIRMED_FAULT','diagnosis_consistency':1.0}
    state.knowledge_graph_context={'nodes':[],'relationships':[]}
    valid = json.dumps({
        'diagnosis':'NO_CONFIRMED_FAULT','fault_location':'None',
        'reasoning':'No confirmed fault is established by the available evidence.',
        'observed_evidence':['ML supports Healthy','Multi-window evidence shows no confirmed fault.'],
        'inferred_mechanism':'No fault mechanism is established.',
        'possible_root_causes':[], 'root_cause_status':'not_applicable',
        'operator_actions':['Continue routine condition monitoring.'],
        'diagnostic_confidence':'high','additional_investigation':'Monitor future measurements.'
    })
    calls=[]
    def fake_chat(*args, **kwargs):
        calls.append(kwargs.get('options',{}).get('num_predict'))
        if len(calls)==1:
            return {'message': {'content':'{"diagnosis":"NO_CONFIRMED_FAULT","operator_actions":["Continue monitoring"]'}}
        return {'message': {'content':valid}}
    monkeypatch.setattr(reasoner,'chat',fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:4b')
    assert out['status']=='success'
    assert out['diagnosis']=='NO_CONFIRMED_FAULT'
    assert calls == [256, 384]


def test_no_confirmed_fault_semantic_normalization_clears_fault_fields(monkeypatch):
    state=DiagnosticState(case_id='BASELINE_SEMANTIC')
    state.ml_result={'status':'success','fault':'Healthy','confidence':0.99,'margin':0.98}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW'}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.evidence_quality_result={'status':'success','quality_label':'MODERATE'}
    state.evidence_stopping_result={'status':'success','stop':True,'decision':'STOP'}
    state.reanalysis_result={'status':'success','final_diagnosis':'NO_CONFIRMED_FAULT','majority_diagnosis':'NO_CONFIRMED_FAULT','resolution':'NO_CONFIRMED_FAULT','diagnosis_consistency':1.0}
    state.knowledge_graph_context={'nodes':[],'relationships':[]}
    def fake_chat(*args, **kwargs):
        return {'message':{'content':json.dumps({
            'diagnosis':'NO_CONFIRMED_FAULT','fault_location':'Inner Race',
            'reasoning':'No confirmed fault is established by the available evidence.',
            'observed_evidence':['ML supports Healthy'],
            'inferred_mechanism':'Inner-race impact excitation may occur.',
            'possible_root_causes':['Lubrication'], 'root_cause_status':'requires_physical_verification',
            'operator_actions':['Continue monitoring'], 'diagnostic_confidence':'moderate',
            'additional_investigation':'Monitor future measurements.'
        })}}
    monkeypatch.setattr(reasoner,'chat',fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:4b')
    assert out['status']=='success'
    assert out['diagnosis']=='NO_CONFIRMED_FAULT'
    assert out['fault_location'] is None
    assert out['inferred_mechanism'] is None
    assert out['possible_root_causes']==[]
    assert out['root_cause_status']=='not_applicable'
    assert out['diagnostic_confidence']=='not_established'
    assert out['semantic_corrections']


def test_fault_location_is_normalized_to_canonical_fault_class(monkeypatch):
    state=DiagnosticState(case_id='INNER_SEMANTIC')
    state.ml_result={'status':'success','fault':'InnerRaceFault','confidence':0.99,'margin':0.98}
    state.physics_result={'status':'success','diagnosis':'InnerRaceFault','strength':'STRONG','BPFI_Dominance':0.96}
    state.fusion_result={'status':'success','diagnosis':'InnerRaceFault','decision':'CONFIRMED'}
    state.evidence_quality_result={'status':'success','quality_label':'HIGH'}
    state.evidence_stopping_result={'status':'success','stop':True,'decision':'STOP'}
    state.knowledge_graph_context={'nodes':[],'relationships':[]}
    def fake_chat(*args, **kwargs):
        return {'message':{'content':json.dumps({
            'diagnosis':'InnerRaceFault','fault_location':'Outer Race',
            'reasoning':'ML and strong BPFI evidence support an inner-race fault.',
            'observed_evidence':['ML supports InnerRaceFault','Strong BPFI evidence supports the location'],
            'inferred_mechanism':'Localized impact excitation from inner-race damage.',
            'possible_root_causes':['Lubrication'], 'root_cause_status':'requires_physical_verification',
            'operator_actions':['Inspect the inner race'], 'diagnostic_confidence':'high',
            'additional_investigation':'Inspect maintenance history if needed.'
        })}}
    monkeypatch.setattr(reasoner,'chat',fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:4b')
    assert out['status']=='success'
    assert out['fault_location']=='Inner Race'
    assert out['semantic_corrections']


def test_knowledge_graph_distinguishes_domain_and_case_evidence():
    from knowledge.knowledge_graph import build_case_graph
    state=DiagnosticState(case_id='KG_SCOPE')
    state.ml_result={'status':'success','fault':'Healthy'}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW','BPFO_Dominance':0.62,'BPFI_Dominance':0.38}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.final_diagnosis='NO_CONFIRMED_FAULT'
    graph=build_case_graph(state)
    assert any(e.get('scope')=='domain_knowledge' for e in graph['edges'])
    assert any(e.get('scope')=='case_evidence' and e.get('relation')=='current_resolution' for e in graph['edges'])
    assert not any(e.get('scope')=='case_evidence' and e.get('relation')=='supports_fault_evidence' for e in graph['edges'])


def test_terminal_no_confirmation_constrains_llm_and_recovers_wrong_initial_diagnosis(monkeypatch):
    state=DiagnosticState(case_id='BASELINE_CONSTRAINED')
    state.ml_result={'status':'success','fault':'Healthy','confidence':0.999,'margin':0.998}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW','BPFO_Dominance':0.62,'BPFI_Dominance':0.38}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.evidence_quality_result={'status':'success','quality_label':'MODERATE'}
    state.evidence_stopping_result={'status':'success','stop':True,'decision':'STOP'}
    state.reanalysis_result={'status':'success','final_diagnosis':'NO_CONFIRMED_FAULT','majority_diagnosis':'NO_CONFIRMED_FAULT','resolution':'NO_CONFIRMED_FAULT','diagnosis_consistency':1.0,'windows_analyzed':3}
    state.knowledge_graph_context={'nodes':[],'relationships':[
        {'source':'bpfi','target':'inner_race','relation':'supports_fault_location','scope':'domain_knowledge'},
        {'source':'bpfo','target':'outer_race','relation':'supports_fault_location','scope':'domain_knowledge'},
        {'source':'case:BASELINE_CONSTRAINED','target':'evidence:reanalysis','relation':'has_evidence','scope':'case_evidence'},
        {'source':'case:BASELINE_CONSTRAINED','target':'no_confirmed_fault','relation':'current_resolution','scope':'case_evidence'},
    ]}
    valid = json.dumps({
        'diagnosis':'NO_CONFIRMED_FAULT','fault_location':None,
        'reasoning':'The measured evidence does not confirm a bearing fault.',
        'observed_evidence':['ML supports Healthy.','Multi-window evidence shows no confirmed fault.'],
        'inferred_mechanism':None,'possible_root_causes':[],
        'root_cause_status':'not_applicable','operator_actions':['Continue routine monitoring.'],
        'diagnostic_confidence':'not_established','additional_investigation':'Monitor future measurements.'
    })
    wrong = json.dumps({
        'diagnosis':'InnerRaceFault','fault_location':'Inner Race',
        'reasoning':'Generic domain knowledge suggests inner-race impact.',
        'observed_evidence':['vibration'],'inferred_mechanism':'impact_excitation',
        'possible_root_causes':['lubrication'],'root_cause_status':'requires_physical_verification',
        'operator_actions':['Inspect inner race'],'diagnostic_confidence':'moderate',
        'additional_investigation':'Confirm inner race condition.'
    })
    calls=[]
    def fake_chat(*args, **kwargs):
        calls.append(kwargs)
        return {'message':{'content':wrong if len(calls)==1 else valid}}
    monkeypatch.setattr(reasoner,'chat',fake_chat)
    out=reasoner.reason_about_case(state,'qwen3:4b')
    assert out['status']=='success'
    assert out['diagnosis']=='NO_CONFIRMED_FAULT'
    assert out['fault_location'] is None
    assert out['inferred_mechanism'] is None
    assert out['possible_root_causes']==[]
    assert calls[0]['format']['properties']['diagnosis']['enum']==['NO_CONFIRMED_FAULT']
    assert calls[1]['format']['properties']['diagnosis']['enum']==['NO_CONFIRMED_FAULT']


def test_terminal_fault_schema_is_constrained_to_validated_fault():
    state=DiagnosticState(case_id='INNER_SCHEMA')
    state.ml_result={'status':'success','fault':'InnerRaceFault'}
    state.physics_result={'status':'success','diagnosis':'InnerRaceFault','strength':'STRONG'}
    state.fusion_result={'status':'success','diagnosis':'InnerRaceFault','decision':'CONFIRMED'}
    state.reanalysis_result={'status':'success','final_diagnosis':'InnerRaceFault','majority_diagnosis':'InnerRaceFault','resolution':'CONFIRMED'}
    schema=reasoner._diagnostic_schema_for_state(state)
    assert schema['properties']['diagnosis']['enum']==['InnerRaceFault']


def test_no_confirmation_llm_context_excludes_generic_fault_mappings():
    state=DiagnosticState(case_id='BASELINE_GRAPH_CONTEXT')
    state.ml_result={'status':'success','fault':'Healthy'}
    state.physics_result={'status':'success','diagnosis':'Healthy_or_Insufficient','strength':'LOW'}
    state.fusion_result={'status':'success','diagnosis':'Healthy','decision':'ML_SUPPORTED'}
    state.reanalysis_result={'status':'success','final_diagnosis':'NO_CONFIRMED_FAULT','majority_diagnosis':'NO_CONFIRMED_FAULT','resolution':'NO_CONFIRMED_FAULT'}
    state.knowledge_graph_context={'relationships':[
        {'source':'bpfi','target':'inner_race','relation':'supports_fault_location','scope':'domain_knowledge'},
        {'source':'bpfo','target':'outer_race','relation':'supports_fault_location','scope':'domain_knowledge'},
        {'source':'case:X','target':'evidence:ml','relation':'has_evidence','scope':'case_evidence'},
        {'source':'case:X','target':'no_confirmed_fault','relation':'current_resolution','scope':'case_evidence'},
    ]}
    rels=reasoner._relevant_graph_relationships(state)
    assert all(r.get('scope')=='case_evidence' for r in rels)
    assert not any(r.get('relation')=='supports_fault_location' for r in rels)
