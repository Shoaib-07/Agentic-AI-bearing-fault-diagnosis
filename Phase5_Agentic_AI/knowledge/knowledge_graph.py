"""Case-aware bearing diagnostic knowledge graph.

The graph uses a stable node/edge schema that can be exported to Neo4j later.
The current implementation is local-first for research reproducibility.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def load_schema() -> dict[str, Any]:
    return json.loads((ROOT / "diagnostic_knowledge.json").read_text(encoding="utf-8"))


def build_case_graph(state) -> dict[str, Any]:
    schema = load_schema()
    domain_nodes = {n["id"]: dict(n) for n in schema["nodes"]}
    domain_edges = [dict(e, scope="domain_knowledge") for e in schema["edges"]]
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def add_case_node(node_id: str, label: str, node_type: str, data: Any = None):
        nodes[node_id] = {"id": node_id, "type": node_type, "label": label, "case_data": data}

    case_id = str(state.case_id)
    ml = state.ml_result or {}
    ph = state.physics_result or {}
    diag = state.final_diagnosis or (state.fusion_result or {}).get("diagnosis") or ml.get("fault")
    rca = state.rca_result or {}
    hypotheses = rca.get("possible_root_causes", []) if isinstance(rca, dict) else []

    # Select domain concepts according to this case's evidence rather than showing
    # the entire static knowledge schema for every recording.
    relevant = {"bearing", "vibration", "ml", "physics", "inspection"}
    if diag == "InnerRaceFault":
        relevant |= {"bpfi", "inner_race", "impact_excitation"}
    elif diag == "OuterRaceFault":
        relevant |= {"bpfo", "outer_race", "surface_damage"}
    elif diag in {"Healthy", "NO_CONFIRMED_FAULT"}:
        relevant |= {"no_confirmed_fault"}
    if hypotheses:
        hyp_text = " ".join(map(str, hypotheses)).lower()
        if any(term in hyp_text for term in ("lubric", "contamin")):
            relevant.add("lubrication")
        if any(term in hyp_text for term in ("align", "install")):
            relevant.add("alignment")
        if any(term in hyp_text for term in ("load", "stress")):
            relevant.add("load")
    for nid in relevant:
        if nid in domain_nodes:
            nodes[nid] = domain_nodes[nid]
    edges.extend(e for e in domain_edges if e["source"] in relevant and e["target"] in relevant)

    add_case_node(f"case:{case_id}", f"Case {case_id}", "case")
    for key, label, payload in (("ml", "Current ML Evidence", state.ml_result),
                                ("physics", "Current Physics Evidence", state.physics_result),
                                ("fusion", "Current Fusion Evidence", state.fusion_result),
                                ("reanalysis", "Multi-window Evidence", state.reanalysis_result),
                                ("shap", "SHAP Explanation", getattr(state, "shap_result", None)),
                                ("lime", "LIME Explanation", getattr(state, "lime_result", None))):
        if payload:
            add_case_node(f"evidence:{key}", label, "case_evidence", payload)
            edges.append({"source": f"case:{case_id}", "target": f"evidence:{key}", "relation": "has_evidence", "scope": "case_evidence"})

    if "vibration" in nodes:
        edges.append({"source": f"case:{case_id}", "target": "vibration", "relation": "contains_signal", "scope": "case_evidence"})
    feature_values = ml.get("features") or {}
    if isinstance(feature_values, dict):
        for feature_name, feature_value in feature_values.items():
            try: numeric_value = float(feature_value)
            except (TypeError, ValueError): continue
            feature_id = f"case_feature:{case_id}:{feature_name}"
            add_case_node(feature_id, f"{feature_name} = {numeric_value:.4g}", "measured_feature", {"value": numeric_value})
            edges.append({"source": f"case:{case_id}", "target": feature_id, "relation": "measured_in_case", "scope": "case_evidence"})
            if "evidence:ml" in nodes:
                edges.append({"source": "evidence:ml", "target": feature_id, "relation": "derived_from_features", "scope": "case_evidence"})

    for i, hypothesis in enumerate(hypotheses if isinstance(hypotheses, list) else []):
        label = str(hypothesis).strip()
        if not label: continue
        hyp_id = f"case_hypothesis:{case_id}:{i}"
        add_case_node(hyp_id, label, "root_cause_hypothesis", {"status": rca.get("root_cause_status", "requires_physical_verification")})
        edges.append({"source": f"case:{case_id}", "target": hyp_id, "relation": "considers_root_cause", "scope": "case_evidence"})

    if diag == "InnerRaceFault" and "inner_race" in nodes:
        edges.append({"source": "evidence:ml", "target": "inner_race", "relation": "supports_fault_evidence", "scope": "case_evidence"})
        edges.append({"source": f"case:{case_id}", "target": "inner_race", "relation": "current_hypothesis", "scope": "case_evidence"})
    elif diag == "OuterRaceFault" and "outer_race" in nodes:
        edges.append({"source": "evidence:ml", "target": "outer_race", "relation": "supports_fault_evidence", "scope": "case_evidence"})
        edges.append({"source": f"case:{case_id}", "target": "outer_race", "relation": "current_hypothesis", "scope": "case_evidence"})
    elif diag in {"Healthy", "NO_CONFIRMED_FAULT"} and "no_confirmed_fault" in nodes:
        edges.append({"source": f"case:{case_id}", "target": "no_confirmed_fault", "relation": "current_resolution", "scope": "case_evidence"})

    return {"schema_version": schema["schema_version"], "nodes": list(nodes.values()), "edges": edges}


def compact_reasoning_context(graph: dict[str, Any], max_edges: int = 24) -> dict[str, Any]:
    return {
        "nodes": [{"id":n["id"], "type":n["type"], "label":n["label"]} for n in graph["nodes"]],
        "relationships": graph["edges"][:max_edges],
    }
