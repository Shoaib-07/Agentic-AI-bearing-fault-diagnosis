from __future__ import annotations
from datetime import datetime
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parents[1]
HISTORY_FILE=ROOT/"diagnostic_history.json"

def load_persistent_history():
    try:
        data=json.loads(HISTORY_FILE.read_text(encoding="utf-8")) if HISTORY_FILE.exists() else []
        return data if isinstance(data,list) else []
    except Exception:
        return []

def save_persistent_history(rows):
    try:
        HISTORY_FILE.write_text(json.dumps(rows[-500:], ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        st.warning(f"Could not save persistent history: {exc}")

AGENT_DIR=ROOT/"Phase5_Agentic_AI"
if str(AGENT_DIR) not in sys.path: sys.path.insert(0,str(AGENT_DIR))
from agents.agentic_controller import run_agentic_case
from knowledge.knowledge_graph import build_case_graph, compact_reasoning_context
from tools.raw_mat_loader import load_bearing_mat
from tools.raw_signal_validator import validate_signal
from tools.raw_feature_pipeline import extract_case_features
from tools.operator_status_tool import operator_status_tool
from tools.xai_tool import (
    predict_recording_tool, shap_explanation_tool, lime_explanation_tool,
    parameter_trend_tool, build_lime_fault_reference, CLASS_TO_ID,
)

st.set_page_config(
    page_title="Bearing Diagnostic Copilot",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Overall page background */
.stApp {
    background: linear-gradient(135deg, #eef8f7 0%, #eaf4fb 100%);
}

/* Main content */
.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Header */
.hero {
    padding: 24px 28px;
    border-radius: 18px;
    background: linear-gradient(135deg, #0f766e, #2563eb);
    color: white;
    margin-bottom: 18px;
}

.hero h1 {
    margin: 0;
    font-size: 2rem;
}

.hero p {
    margin: .4rem 0 0;
    opacity: .9;
}

/* Cards */
.card {
    padding: 18px 20px;
    border: 1px solid #d7e7e8;
    border-radius: 16px;
    background: rgba(255,255,255,.78);
    min-height: 112px;
    box-shadow: 0 2px 8px rgba(15,118,110,.06);
}

.label {
    font-size: .78rem;
    letter-spacing: .08em;
    text-transform: uppercase;
    opacity: .65;
    font-weight: 700;
}

.value {
    font-size: 1.45rem;
    font-weight: 800;
    margin-top: 6px;
}

/* Status card */
.status-card {
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #d7e7e8;
    background: rgba(255,255,255,.82);
    margin: 10px 0 18px;
    box-shadow: 0 3px 10px rgba(15,118,110,.06);
}

.status-name {
    font-size: 2rem;
    font-weight: 900;
}

.diagnosis {
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 5px;
}

/* Information notice */
.notice {
    padding: 12px 15px;
    border-radius: 12px;
    background: #f0fdfa;
    border: 1px solid #b7e4df;
}

/* Small text */
.small {
    font-size: .86rem;
    opacity: .7;
}

/* Agent path */
.path {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    word-break: break-word;
}

/* Streamlit metrics */
[data-testid="stMetricValue"] {
    font-weight: 800;
}

/* Resolution / summary metrics: allow long human-readable labels to wrap. */
.summary-card {
    min-height: 96px;
    padding: 4px 0 8px;
}
.summary-card .summary-label {
    font-size: .78rem;
    color: #334155;
    margin-bottom: 5px;
}
.summary-card .summary-value {
    font-size: 1.55rem;
    line-height: 1.18;
    font-weight: 800;
    color: #172554;
    white-space: normal;
    overflow-wrap: anywhere;
    word-break: normal;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #f4fbfa;
    border-right: 1px solid #d7e7e8;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid #d7e7e8;
    border-radius: 14px;
    background: rgba(255,255,255,.7);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.65);
    border-radius: 14px;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>⚙️ Bearing Diagnostic Copilot</h1><p>Signal-driven Machine Learning, explainability and Agentic AI for industrial bearing condition assessment</p><p class="small">• Upload vibration recording &emsp; • ML → SHAP/LIME → reasoning → Agentic AI &emsp; • Decision support only</p></div>',unsafe_allow_html=True)


with st.sidebar:
    st.header("Run a diagnosis")
    uploaded=st.file_uploader("MATLAB vibration recording",type=["mat"],help="Upload one raw bearing vibration .mat recording.")
    model=st.text_input("Local LLM model",value=os.getenv("OLLAMA_MODEL","qwen3:4b"),help="Latency-first local profile for 16 GB RAM / 4 GB GPU: qwen3:4b. qwen3:8b and qwen3:14b remain supported for quality benchmarking.")
    st.caption("Recommended local profile: **Qwen3 4B + concise structured inference**. Use Qwen3 8B/14B for quality benchmarking when higher latency is acceptable.")
    max_steps=st.slider("Investigation budget (steps)",8,25,18,help="Maximum planning/tool actions. Terminal completion does not require a synthetic final step.")
    run=st.button("▶  Run diagnosis",type="primary",use_container_width=True)
    st.divider()
    st.caption("Safety policy")
    st.caption("Qwen3 provides diagnostic reasoning; deterministic tools provide measured evidence; the safety guard constrains actions. No direct machine control.")

if uploaded is None:
    st.info("Upload a MATLAB `.mat` vibration recording in the sidebar to begin.")
    st.markdown("**Workflow:** Signal validation → ML prediction → SHAP/LIME → evidence-grounded reasoning → Agentic AI investigation → RCA & operator checks")
    st.markdown('<div class="notice"><b>Agent workflow</b><br><span class="path">RAW SIGNAL → EVIDENCE → LLM INVESTIGATION → NEW EVIDENCE ↺ → LLM DIAGNOSIS → ROOT CAUSE → OPERATOR ACTION</span></div>',unsafe_allow_html=True)
    st.stop()

key=(uploaded.name,uploaded.size)
if st.session_state.get("upload_key")!=key:
    st.session_state["upload_key"]=key
    st.session_state.pop("state",None)
    st.session_state.pop("engineer_result",None)
    st.session_state.pop("lime_reference",None)
    st.session_state.pop("xai_auto",None)
    st.session_state["run_summary"]=None

mat_path=None
try:
    with tempfile.NamedTemporaryFile(delete=False,suffix=".mat") as tmp:
        tmp.write(uploaded.getbuffer()); mat_path=tmp.name
    raw=load_bearing_mat(mat_path,validate=True)
    validation=validate_signal(raw["signal"],raw["sampling_rate"])
except Exception as exc:
    st.error(f"Input could not be loaded: {type(exc).__name__}: {exc}"); st.stop()
finally:
    pass

if validation.get("status")!="valid":
    st.error("Diagnosis blocked: signal validation failed.")
    with st.expander("Validation details"): st.json(validation)
    st.stop()

sig=np.asarray(raw["signal"],dtype=float).reshape(-1); fs=float(raw["sampling_rate"])
try: available_windows=len(extract_case_features(mat_path))
except Exception: available_windows=0

c=st.columns(5)
for col,label,value in zip(c,["Samples","Sampling rate","Duration","Available windows","Input"],[f"{len(sig):,}",f"{fs:,.0f} Hz",f"{len(sig)/fs:.2f} s",str(available_windows),"VALID"]):
    with col: st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div></div>',unsafe_allow_html=True)
st.write("")
st.caption(f"Loaded recording: **{uploaded.name}** • {uploaded.size/1024/1024:.1f} MB")

# ---------------------------------------------------------------------------
# RAW SIGNAL PREVIEW
# ---------------------------------------------------------------------------
# Show the actual uploaded vibration signal immediately after loading. For
# large recordings, an extrema-preserving display envelope keeps the chart
# responsive without hiding important peaks. The values remain raw dataset
# amplitude units; no diagnosis is inferred from this visualization.
def _raw_time_series_for_display(signal: np.ndarray, sampling_rate: float, max_points: int = 20000):
    x = np.asarray(signal, dtype=float).reshape(-1)
    n = x.size
    if n <= max_points:
        idx = np.arange(n, dtype=int)
        return idx / float(sampling_rate), x, False

    # Preserve local minima/maxima so transient peaks are not silently lost.
    bins = max(1, max_points // 2)
    edges = np.linspace(0, n, bins + 1, dtype=int)
    out_idx = []
    out_val = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            continue
        segment = x[start:end]
        local_min = start + int(np.argmin(segment))
        local_max = start + int(np.argmax(segment))
        if local_min <= local_max:
            out_idx.extend((local_min, local_max))
            out_val.extend((x[local_min], x[local_max]))
        else:
            out_idx.extend((local_max, local_min))
            out_val.extend((x[local_max], x[local_min]))
    idx = np.asarray(out_idx, dtype=int)
    vals = np.asarray(out_val, dtype=float)
    return idx / float(sampling_rate), vals, True

with st.expander("📈 Raw vibration signal — amplitude vs time", expanded=True):
    plot_t, plot_x, is_reduced = _raw_time_series_for_display(sig, fs)
    fig_raw = go.Figure()
    fig_raw.add_trace(go.Scattergl(
        x=plot_t, y=plot_x, mode="lines", name="Vibration amplitude",
        line=dict(width=1)
    ))
    fig_raw.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=55, b=55),
        title=dict(text="Raw vibration waveform", x=0.02),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (raw dataset units)",
        hovermode="x unified",
        showlegend=False,
    )
    fig_raw.update_xaxes(rangeslider_visible=True)
    st.plotly_chart(fig_raw, use_container_width=True, config={"displaylogo": False, "responsive": True})
    if is_reduced:
        st.caption("Large recording: the chart uses an extrema-preserving display envelope for responsiveness; the uploaded raw signal is unchanged.")
    else:
        st.caption("Showing the uploaded raw samples directly. Amplitude units follow the MATLAB dataset; no physical unit is assumed.")

if run:
    with st.spinner("ML: extracting features and evaluating every signal window…"):
        engineer_result = predict_recording_tool(mat_path)
        st.session_state["engineer_result"] = engineer_result
    with st.spinner("Agentic AI: reviewing evidence and dynamically selecting the next diagnostic tools…"):
        state=run_agentic_case(f"CASE_{Path(uploaded.name).stem}",{"mat_file":mat_path,"recording_prediction":engineer_result},model=model,max_steps=max_steps)
        # Refresh graph after diagnosis and RCA to include case-specific hypotheses and measured features.
        state.knowledge_graph_context = compact_reasoning_context(build_case_graph(state))
        st.session_state["state"]=state
        st.session_state["run_summary"]={"file":uploaded.name,"status":state.status,"diagnosis":state.final_diagnosis,"run_id":state.run_id}
        # XAI and within-recording trend are guaranteed dashboard outputs, not optional agent calls.
        xai_auto = {}
        if engineer_result.get("status") == "success":
            # Explain a representative window: the highest-confidence window for the recording-level predicted class.
            predicted_name = engineer_result.get("predicted_fault")
            prob_column = f"P_{predicted_name}"
            features_frame = engineer_result.get("features")
            representative_window = 0
            if features_frame is not None and prob_column in features_frame.columns and len(features_frame):
                representative_window = int(features_frame[prob_column].astype(float).idxmax())
            xai_auto["representative_window"] = representative_window
            with st.spinner(f"ML: calculating SHAP and LIME explanations for representative window {representative_window + 1}…"):
                xai_auto["shap"] = shap_explanation_tool(mat_path, window_index=representative_window)
                xai_auto["lime"] = lime_explanation_tool(mat_path, window_index=representative_window)
            with st.spinner("ML: calculating within-recording feature trend…"):
                xai_auto["trend"] = parameter_trend_tool(mat_path, "Envelope_RMS")
        st.session_state["xai_auto"] = xai_auto
        # Attach dashboard-guaranteed XAI/trend results to the run state for export and engineer details.
        state.shap_result = xai_auto.get("shap")
        state.lime_result = xai_auto.get("lime")
        state.parameter_trend_result = xai_auto.get("trend")
        state.knowledge_graph_context = compact_reasoning_context(build_case_graph(state))
        # Persistent historical trend across completed recording analyses.
        history = st.session_state.setdefault("diagnostic_history", load_persistent_history())
        if not any(x.get("run_id") == state.run_id for x in history):
            feat_df = engineer_result.get("features")
            row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                   "run_id": state.run_id, "file": uploaded.name,
                   "diagnosis": state.final_diagnosis or "UNRESOLVED"}
            if feat_df is not None and len(feat_df):
                for metric in ("Envelope_RMS", "Kurtosis", "Dominant_Frequency_Hz", "Spectral_Centroid_Hz", "Peak_Magnitude"):
                    if metric in feat_df.columns:
                        row[metric] = float(feat_df[metric].astype(float).mean())
            history.append(row)
            st.session_state["diagnostic_history"] = history[-500:]
            save_persistent_history(history)

state=st.session_state.get("state")
if state is None:
    st.info("Input is valid. Click **Run diagnosis** to start the investigation.")
    st.stop()

# ---------------------------------------------------------------------------
st.divider()
st.markdown("**Select workspace**")
view = st.radio("Dashboard view", ["Operator View", "Engineer / Researcher View"], horizontal=True, label_visibility="collapsed")
status=operator_status_tool(state)
status_map={"HEALTHY":"🟢","NO CONFIRMED FAULT":"🟢","WARNING":"🟡","FAULT":"🟠","CRITICAL":"🔴"}
icon=status_map.get(status["status"],"⚪")



def _display_diagnosis(value: str) -> str:
    labels={
        "NO_CONFIRMED_FAULT":"No confirmed bearing fault",
        "InnerRaceFault":"Inner Race Fault",
        "OuterRaceFault":"Outer Race Fault",
        "Healthy":"Healthy",
        "Healthy_or_Insufficient":"No confirmed fault",
        "UNRESOLVED":"Unresolved",
    }
    return labels.get(str(value), str(value).replace("_", " "))

def _display_resolution(value: str) -> str:
    labels={
        "NO_CONFIRMED_FAULT":"No confirmation",
        "RESOLVED_BY_STRONG_PHYSICS":"Strong physics",
        "CONFIRMED_BY_STRONG_PHYSICS":"Strong physics",
        "CONFIRMED_BY_INDEPENDENT_AGREEMENT":"Independent agreement",
        "CONFIRMED_BY_MULTI_WINDOW_AGREEMENT":"Multi-source agreement",
        "STRONG_AGREEMENT":"Strong agreement",
    }
    return labels.get(str(value), "Not established")

display_diagnosis=_display_diagnosis(status.get("diagnosis","UNRESOLVED"))

if view == "Engineer / Researcher View":
    # Current-recording ML view. Without independently verified ground truth,
    # accuracy/precision/recall/F1/confusion matrix are intentionally not shown.
    st.divider()
    st.header("1. Machine Learning (ML) — current recording analysis")
    st.caption("This view reports actual inference for the uploaded vibration signal. Performance metrics such as accuracy, precision, recall, F1 and confusion matrix require independently verified ground truth and are intentionally omitted here.")

    engineer_result = st.session_state.get("engineer_result")
    if engineer_result and engineer_result.get("status") == "success":
        st.markdown("**Current uploaded recording — ML prediction**")
        predicted = engineer_result.get("predicted_fault", "UNRESOLVED")
        prediction_cols = st.columns(4)
        prediction_cols[0].metric("Predicted fault", f"{engineer_result.get('fault_id', '')} · {predicted}")
        prediction_cols[1].metric("Analyzed windows", str(engineer_result.get("window_count", 0)))
        prediction_cols[2].metric("Recording", uploaded.name)
        prediction_cols[3].metric("Ground truth", "Not available")
        prob_map = engineer_result.get("mean_window_probabilities", {})
        prob_fig = go.Figure(go.Bar(x=list(prob_map.keys()), y=[100*float(v) for v in prob_map.values()], text=[f"{100*float(v):.1f}%" for v in prob_map.values()], textposition="auto"))
        prob_fig.update_layout(height=280, margin=dict(l=15,r=15,t=25,b=55), yaxis_title="Mean window probability (%)", yaxis=dict(range=[0,100]), xaxis_title="Model class")
        st.plotly_chart(prob_fig, use_container_width=True)
        st.caption(engineer_result.get("probability_semantics", ""))
        feature_frame = engineer_result.get("features")
        if feature_frame is not None and "Predicted_Class" in feature_frame.columns:
            class_counts = feature_frame["Predicted_Class"].value_counts().reindex(list(prob_map.keys()), fill_value=0)
            count_fig = go.Figure(go.Bar(x=list(class_counts.index), y=list(class_counts.values), text=list(class_counts.values), textposition="auto"))
            count_fig.update_layout(height=250, title="Window prediction counts (all analyzed windows)", yaxis_title="Windows", xaxis_title="Class", margin=dict(l=15,r=15,t=45,b=55))
            st.plotly_chart(count_fig, use_container_width=True)
            st.caption(f"Aggregation: {len(feature_frame)} windows analyzed; mean probabilities are averaged across every window. Window vote counts are shown separately and are not probabilities.")
        conditions = engineer_result.get("operating_conditions", {})
        st.caption(f"Operating conditions: load={conditions.get('load', 'N/A')} · speed={conditions.get('rotational_speed_rpm', 'N/A')} RPM · sampling={conditions.get('sampling_rate_hz', 'N/A')} Hz")
        with st.expander("Window-level predictions and extracted ML features", expanded=False):
            view = engineer_result["features"].copy()
            wanted = ["Window", "Start_Time_sec", *[c for c in ["Envelope_RMS", "Dominant_Frequency_Hz", "Kurtosis", "Spectral_Centroid_Hz", "Peak_Magnitude"] if c in view.columns], "Predicted_Class", "Fault_ID"]
            st.dataframe(view[wanted], use_container_width=True, hide_index=True)
    else:
        st.info("Run the diagnosis to display the ML prediction results.")

    # Explainability tools are automatically calculated for each analyzed recording. They are shown here
    # as ML-owned evidence, separate from the manager's final diagnostic judgment.
    with st.expander("SHAP, LIME & parameter trend evidence", expanded=True):
        auto_xai = st.session_state.get("xai_auto", {})
        shap_result = auto_xai.get("shap") or getattr(state, "shap_result", None) or {}
        lime_result = auto_xai.get("lime") or getattr(state, "lime_result", None) or {}
        trend_result = auto_xai.get("trend") or getattr(state, "parameter_trend_result", None) or {}
        xai_left, xai_right = st.columns(2)
        with xai_left:
            st.markdown("**SHAP — global and local**")
            if shap_result.get("status") == "success":
                st.caption(f"Local explanation for {shap_result.get('fault_id')} / {shap_result.get('predicted_class')} (window {shap_result.get('window')}); global ranking uses train_data reference windows.")
                local_rows = shap_result.get("local_importance", [])
                if local_rows:
                    fig = go.Figure(go.Bar(x=[x["abs_shap"] for x in local_rows], y=[x["parameter"] for x in local_rows], orientation="h", text=[f"{x['shap_value']:+.4g}" for x in local_rows], textposition="auto"))
                    fig.update_layout(height=280, margin=dict(l=10,r=10,t=20,b=25), xaxis_title="Absolute SHAP value", yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig, use_container_width=True)
                st.dataframe(shap_result.get("global_importance", []), use_container_width=True, hide_index=True)
            else:
                st.info(shap_result.get("message", "SHAP explanation unavailable for this recording."))
        with xai_right:
            st.markdown("**LIME — local explanation**")
            if lime_result.get("status") == "success":
                st.caption(f"Local explanation for {lime_result.get('fault_id')} / {lime_result.get('predicted_class')} (window {lime_result.get('window')}); not a global or causal explanation. Method: {lime_result.get('method')}; local fidelity: {lime_result.get('local_fidelity', 'N/A')}.")
                lime_rows = lime_result.get("local_rules", [])
                if lime_rows:
                    fig = go.Figure(go.Bar(x=[x["weight"] for x in lime_rows], y=[x["parameter_rule"] for x in lime_rows], orientation="h"))
                    fig.update_layout(height=280, margin=dict(l=10,r=10,t=20,b=25), xaxis_title="LIME local weight", yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(lime_result.get("message", "LIME explanation unavailable for this recording."))
        if trend_result.get("status") == "success":
            st.markdown(f"**Parameter trend: {trend_result.get('parameter')}**")
            trend_df = trend_result["trend"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=trend_df["Start_Time_sec"], y=trend_df[trend_result["parameter"]], mode="lines", name="Current recording"))
            baseline = float(trend_result["normal_reference"]["median"])
            q1 = float(trend_result["normal_reference"]["q1"])
            q3 = float(trend_result["normal_reference"]["q3"])
            fig.add_hrect(y0=q1, y1=q3, fillcolor="LightGreen", opacity=0.18, line_width=0, annotation_text="Healthy train reference IQR")
            fig.add_hline(y=baseline, line_dash="dash", annotation_text="Healthy train reference median")
            fig.update_layout(height=320, xaxis_title="Time (s)", yaxis_title=trend_result["parameter"], margin=dict(l=15,r=15,t=25,b=35))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(trend_result.get("operating_conditions", {}).get("reference_note", ""))
            st.caption(trend_result.get("limitation", ""))
        else:
            st.caption(trend_result.get("message", "No within-recording trend result is available."))

        if st.button("Build train-only LIME fault-pattern reference table", key="build_lime_patterns"):
            with st.spinner("Aggregating local LIME explanations from train_data only…"):
                st.session_state["lime_reference"] = build_lime_fault_reference()
        lime_reference = st.session_state.get("lime_reference") or {}
        if lime_reference.get("status") == "success":
            table_rows = [{
                "Fault": f"{row['fault_id']} — {row['fault']}",
                "Responsible parameters": ", ".join(row.get("responsible_parameters", [])),
                "Reasoning": row.get("reasoning", ""),
            } for row in lime_reference.get("rows", [])]
            st.markdown("**Fault-to-parameter reference (aggregated local LIME patterns)**")
            st.dataframe(table_rows, use_container_width=True, hide_index=True)
            st.caption("This is a train-only model-pattern reference. It is not proof of a physical root cause.")
        elif lime_reference:
            st.warning(lime_reference.get("message", "LIME reference could not be generated."))

    with st.expander("Engineer / Researcher View",expanded=False):
        tabs=st.tabs(["Evidence","LLM Diagnosis","Knowledge Graph","Agent trace","RCA & report","Run metadata"])
        with tabs[0]:
            st.markdown("**Evidence status**")
            eq=state.evidence_quality_result or {}
            qcols=st.columns(5)
            qvals=[("ML quality",eq.get("ml_evidence_quality")),("Physics quality",eq.get("physics_evidence_quality")),("Cross-source",eq.get("cross_source_quality")),("Multi-window",eq.get("multi_window_evidence_quality")),("Overall",eq.get("overall_evidence_quality"))]
            for col,(label,val) in zip(qcols,qvals):
                with col: st.metric(label,f"{float(val):.3f}" if val is not None else "N/A")
            st.caption(f"Temporal trend evidence: {eq.get('temporal_evidence_status','NOT_AVAILABLE')} — multi-window consistency is not a temporal health trend.")
            st.caption("ML probabilities are source-specific. No synthetic case-level probability is reported because this prototype does not include a validated calibration model.")
            st.markdown("**Current-case numerical evidence**")
            ml=(state.ml_result or {})
            recording_summary=ml.get("recording_summary") or {}
            probs=recording_summary.get("mean_window_probabilities") or ml.get("probabilities") or {}
            if probs:
                pc=st.columns(max(1,len(probs)))
                for col,(cls,val) in zip(pc,probs.items()):
                    with col: st.metric(cls, f"{100*float(val):.2f}%")
                fig=go.Figure(go.Bar(x=list(probs.keys()),y=[100*float(v) for v in probs.values()],text=[f"{100*float(v):.1f}%" for v in probs.values()],textposition="auto"))
                fig.update_layout(height=300,margin=dict(l=20,r=20,t=20,b=60),yaxis_title="Mean probability across all windows (%)",xaxis_title="Class",yaxis=dict(range=[0,100]))
                st.plotly_chart(fig,use_container_width=True)
            feature_data=(ml.get("features") or {})
            if feature_data:
                st.markdown("**Extracted signal features**")
                st.dataframe(pd.DataFrame([feature_data]).T.rename(columns={0:"Measured value"}),use_container_width=True)
            eq_details={k:v for k,v in (state.evidence_quality_result or {}).items() if isinstance(v,(int,float)) or v is None}
            if eq_details:
                st.markdown("**Evidence-quality scores**")
                st.dataframe(pd.DataFrame([eq_details]).T.rename(columns={0:"Score"}),use_container_width=True)
            physics=state.physics_result or {}
            if physics:
                st.markdown("**Physics evidence**")
                st.dataframe(pd.DataFrame([physics]).T.rename(columns={0:"Value"}),use_container_width=True)
            with st.expander("Technical details / raw evidence JSON",expanded=False):
                st.json({"ML":state.ml_result,"SHAP":state.shap_result,"LIME":state.lime_result,"ParameterTrend":state.parameter_trend_result,"Physics":state.physics_result,"Fusion":state.fusion_result,"EvidenceQuality":state.evidence_quality_result,"AdaptiveInvestigation":state.adaptive_investigation_result,"Stopping":state.evidence_stopping_result,"Reanalysis":state.reanalysis_result})
        with tabs[1]:
            llm=state.llm_diagnostic_result or {}
            if llm.get("status")=="success":
                st.success(f"LLM diagnostic judgment: {_display_diagnosis(llm.get('diagnosis','UNRESOLVED'))}")
                a,b,c,d=st.columns(4)
                a.metric("Fault location", str(llm.get("fault_location") or "Not established"))
                b.metric("LLM confidence", str(llm.get("diagnostic_confidence") or "N/A").title())
                c.metric("LLM model", str(llm.get("model") or state.llm_model))
                d.metric("Reasoning source", "Evidence-grounded LLM")
                st.markdown("### Diagnostic reasoning")
                st.info(llm.get("reasoning") or "No reasoning returned.")
                st.markdown("### Observed evidence")
                for item in llm.get("observed_evidence",[]) or []: st.markdown(f"• {item}")
                st.markdown("### Inferred mechanism")
                st.write(llm.get("inferred_mechanism") or "Not established")
                st.markdown("### Possible root causes")
                for item in llm.get("possible_root_causes",[]) or []: st.markdown(f"• {item}")
                st.caption(f"Root-cause status: {llm.get('root_cause_status','N/A')}")
                if llm.get("semantic_corrections"):
                    st.caption("Safety/semantic verification corrections applied:")
                    for item in llm.get("semantic_corrections", []): st.markdown(f"• {item}")
                st.markdown("### Prioritized operator actions")
                for i,item in enumerate(llm.get("operator_actions",[]) or [],1): st.markdown(f"**{i}.** {item}")
                st.markdown("### Additional investigation")
                st.write(llm.get("additional_investigation") or "No additional investigation requested.")
            else:
                st.warning("The LLM diagnostic judgment was unavailable or rejected; the deterministic evidence chain remains the safety fallback.")
                if llm: st.json(llm)

        with tabs[2]:
            kg=state.knowledge_graph_context or {}
            st.markdown("### Case-aware diagnostic knowledge graph")
            st.caption("The graph links measured evidence to fault hypotheses, mechanisms and operator checks. The current prototype uses a Neo4j-compatible node/relationship schema locally.")
            nodes=kg.get("nodes",[]) or []
            edges=kg.get("relationships",[]) or []
            if nodes:
                positions={}
                import math
                radius=max(1.0, len(nodes)/(2*math.pi))
                for i,n in enumerate(nodes):
                    ang=2*math.pi*i/max(1,len(nodes)); positions[n["id"]]=(radius*math.cos(ang),radius*math.sin(ang))
                figkg=go.Figure()
                domain_added=False; case_added=False
                for e in edges:
                    if e["source"] in positions and e["target"] in positions:
                        x0,y0=positions[e["source"]]; x1,y1=positions[e["target"]]
                        scope=e.get("scope","domain_knowledge")
                        is_case=(scope=="case_evidence")
                        figkg.add_trace(go.Scatter(
                            x=[x0,x1,None], y=[y0,y1,None], mode="lines",
                            line=dict(width=2 if is_case else 1, dash="solid" if is_case else "dot"),
                            hoverinfo="text", text=[e.get("relation","")]*3,
                            name="Current case evidence" if is_case and not case_added else "Domain knowledge" if (not is_case and not domain_added) else None,
                            showlegend=(is_case and not case_added) or ((not is_case) and not domain_added),
                            legendgroup="case" if is_case else "domain"
                        ))
                        if is_case: case_added=True
                        else: domain_added=True
                figkg.add_trace(go.Scatter(x=[positions[n["id"]][0] for n in nodes],y=[positions[n["id"]][1] for n in nodes],mode="markers+text",text=[n["label"] for n in nodes],textposition="top center",marker=dict(size=18),customdata=[n["type"] for n in nodes],hovertemplate="%{text}<br>Type: %{customdata}<extra></extra>",showlegend=False))
                figkg.update_layout(height=620,margin=dict(l=10,r=10,t=20,b=10),xaxis=dict(visible=False),yaxis=dict(visible=False),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",legend=dict(orientation="h",y=1.02,x=0))
                st.plotly_chart(figkg,use_container_width=True,config={"displaylogo":False})
                st.caption(f"{len(nodes)} graph nodes • {len(edges)} relationships")
                with st.expander("Graph relationships"): st.json(edges)

        with tabs[3]:
            st.markdown(f'**Investigation path:** <span class="path">{" → ".join(x.get("action","") for x in state.tool_history)}</span>',unsafe_allow_html=True)
            for item in state.tool_history:
                src=item.get("decision_source","unknown")
                badge=("🧠 LLM" if src=="ollama" else "🛡️ POLICY" if src=="policy_required" else "📋 FINALIZATION" if src=="terminal_required" else "⚠️ SAFETY")
                step_label = "Terminal finalization" if item.get("counts_toward_budget") is False else f"Step {item.get('step')}"
                st.markdown(f"**{step_label} — `{item.get('action')}`** · {badge}")
                duration = item.get("duration_ms")
                timing = f" • {float(duration)/1000.0:.2f}s" if duration is not None else ""
                st.caption(f"{item.get('reason','')}{timing}")
            st.caption(f"LLM decisions: {sum(1 for x in state.tool_history if x.get('decision_source')=='ollama')} • policy-required: {sum(1 for x in state.tool_history if x.get('decision_source')=='policy_required')} • safety/fallback: {sum(1 for x in state.tool_history if x.get('decision_source') in {'safety_fallback','ollama_rationale_replaced'})}")
        with tabs[4]:
            st.markdown("**Root-cause analysis — evidence summary**")
            rca=state.rca_result or {}
            if rca:
                for key,label in (("mechanism","Likely mechanism"),("root_causes","Possible root causes"),("supporting_evidence","Supporting evidence"),("operator_actions","Prioritized checks"),("additional_investigation","Additional investigation")):
                    value=rca.get(key)
                    if value:
                        st.markdown(f"**{label}**")
                        if isinstance(value,(list,tuple)):
                            st.write([str(v) for v in value])
                        else: st.write(value)
                with st.expander("RCA technical details",expanded=False): st.json(rca)
            st.markdown("**Operator report**")
            st.text((state.operator_report or {}).get("report", "Report unavailable."))
        with tabs[5]:
            st.json({"run_id":state.run_id,"case_id":state.case_id,"llm_model":state.llm_model,"llm_temperature":state.llm_temperature,"max_steps":state.max_steps,"started_at":state.started_at,"completed_at":state.completed_at,"total_duration_ms":getattr(state,"total_duration_ms",0.0),"status":state.status,"final_resolution":state.final_resolution,"final_diagnosis":state.final_diagnosis,"final_confidence":state.final_confidence,"final_confidence_type":state.final_confidence_type,"final_confidence_explanation":state.final_confidence_explanation})


else:
    st.header("2. Agentic AI — Evidence-led investigation & decision")
    st.markdown(f'<div class="status-card"><div class="label">Machine status</div><div class="status-name">{icon} {status["status"]}</div><div class="diagnosis">{display_diagnosis}</div><div class="small">Severity / risk: <b>{status["severity"]}</b></div></div>',unsafe_allow_html=True)

    m1,m2,m3,m4=st.columns(4)
    resolution_basis=_display_resolution(state.final_resolution)
    with m1:
        st.markdown(f'<div class="summary-card"><div class="summary-label">Resolution basis</div><div class="summary-value">{resolution_basis}</div></div>',unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="summary-card"><div class="summary-label">Investigation steps</div><div class="summary-value">{sum(1 for x in state.tool_history if x.get("counts_toward_budget", True))}</div></div>',unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="summary-card"><div class="summary-label">LLM planning decisions</div><div class="summary-value">{sum(1 for x in state.tool_history if x.get("decision_source")=="ollama")}</div></div>',unsafe_allow_html=True)
    with m4:
        runtime_s = (float(getattr(state, "total_duration_ms", 0.0)) / 1000.0)
        runtime_label = f"{runtime_s:.1f} s" if runtime_s > 0 else "N/A"
        st.markdown(f'<div class="summary-card"><div class="summary-label">Runtime</div><div class="summary-value">{runtime_label}</div></div>',unsafe_allow_html=True)
    st.caption(state.final_confidence_explanation or "No calibrated case-level probability is reported; source-specific ML probabilities remain available in the evidence view.")

    left,right=st.columns([1.2,.8])
    with left:
        st.subheader("Why this diagnosis?")
        for x in status["why"]: st.markdown(f"• {x}")
    with right:
        st.subheader("Recommended action")
        st.markdown(f'<div class="notice">{status["recommended_action"]}</div>',unsafe_allow_html=True)

    st.subheader("Trend & limitations")
    st.info(status["trend"]["message"])
    st.caption(status["limitation"])

    current_trend = (st.session_state.get("xai_auto", {}).get("trend") or getattr(state, "parameter_trend_result", None) or {})
    st.subheader("Current recording trends — window-by-window")
    current_features=(st.session_state.get("engineer_result") or {}).get("features")
    if current_features is not None and len(current_features):
        available_trend_metrics=[m for m in ("Envelope_RMS","RMS","Peak_Magnitude","Kurtosis","Crest_Factor","Dominant_Frequency_Hz","Spectral_Centroid_Hz") if m in current_features.columns]
        selected_current_metrics=st.multiselect("Parameters to plot",available_trend_metrics,default=[m for m in ("Envelope_RMS","Kurtosis","Dominant_Frequency_Hz") if m in available_trend_metrics],key="operator_current_trends")
        if selected_current_metrics:
            for metric in selected_current_metrics:
                fig=go.Figure(go.Scatter(x=current_features["Start_Time_sec"],y=current_features[metric],mode="lines+markers",name=metric))
                fig.update_layout(height=260,title=metric,xaxis_title="Recording time (s)",yaxis_title=metric,margin=dict(l=15,r=15,t=45,b=35))
                st.plotly_chart(fig,use_container_width=True)
        st.caption("Each line uses actual window-level feature values from the current uploaded signal. This is within-recording evidence, not a live sensor feed.")
    else:
        st.info("Run ML analysis to calculate current-recording window trends.")

    st.subheader("Historical condition comparison — analyzed recordings")
    history = st.session_state.get("diagnostic_history", [])
    history_df = pd.DataFrame(history)
    trend_metrics = [m for m in ("Envelope_RMS", "Kurtosis", "Dominant_Frequency_Hz", "Spectral_Centroid_Hz", "Peak_Magnitude") if m in history_df.columns]
    if len(history_df) and trend_metrics:
        selected_metric = st.selectbox("Historical parameter", trend_metrics, key="historical_metric")
        history_df["timestamp"] = pd.to_datetime(history_df["timestamp"], errors="coerce")
        history_df = history_df.sort_values("timestamp").reset_index(drop=True)
        history_df["recording_label"] = history_df["file"].astype(str) + " · " + history_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        hist_fig = go.Figure(go.Scatter(x=history_df["recording_label"], y=history_df[selected_metric], mode="lines+markers", text=history_df["diagnosis"].astype(str), hovertemplate="%{x}<br>Diagnosis: %{text}<br>"+selected_metric+": %{y:.5g}<extra></extra>"))
        hist_fig.update_layout(height=320, xaxis_title="Analyzed recordings (file / timestamp)", yaxis_title=selected_metric, margin=dict(l=15,r=20,t=25,b=90), xaxis=dict(tickangle=-45))
        st.plotly_chart(hist_fig, use_container_width=True)
        st.caption(f"{len(history_df)} recordings analyzed and saved locally across dashboard restarts. One recording gives one point only; at least two points are needed to show a change, and repeated measurements under comparable conditions are recommended. This is not a continuous sensor feed.")
        st.download_button("Export historical trend CSV", history_df.to_csv(index=False), file_name="bearing_diagnostic_history.csv", mime="text/csv")
    else:
        st.info("Analyze additional recordings to build the persistent historical comparison. One recording is a single point—not a trend.")

export={"status":state.status,"operator_status":status,"final_diagnosis":state.final_diagnosis,"final_confidence":state.final_confidence,"final_confidence_type":state.final_confidence_type,"final_confidence_explanation":state.final_confidence_explanation,"final_resolution":state.final_resolution,"tool_history":state.tool_history,"run_id":state.run_id,"case_id":state.case_id,"llm_model":state.llm_model,"llm_temperature":state.llm_temperature,"max_steps":state.max_steps,"started_at":state.started_at,"completed_at":state.completed_at,"total_duration_ms":getattr(state,"total_duration_ms",0.0),"llm_diagnostic":state.llm_diagnostic_result,"knowledge_graph":state.knowledge_graph_context}
st.download_button("⬇ Export diagnostic JSON",json.dumps(export,default=str,indent=2),file_name=f"{state.case_id}_diagnosis.json",mime="application/json",use_container_width=False)
