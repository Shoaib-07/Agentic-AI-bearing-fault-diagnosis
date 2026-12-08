# Production Agent Architecture — Evidence-Driven Diagnostic Agent

## Core principle

The LLM is a first-class diagnostic reasoning component. It is not limited to selecting a tool. Deterministic diagnostic tools produce numerical evidence; the LLM interprets that evidence, decides when additional investigation is justified, makes the case-level diagnostic judgment, identifies fault location, infers a likely mechanism, separates inferred causes from causes requiring physical verification, and produces prioritized operator recommendations.

## Runtime architecture

1. Raw `.mat` signal is loaded and validated.
2. LightGBM produces data-driven diagnostic evidence.
3. Bearing-physics analysis produces independent characteristic-frequency evidence.
4. Fusion reconciles the independent sources.
5. Evidence quality and conservative stopping are evaluated.
6. When evidence is uncertain/conflicting, the LLM planner can choose among scientifically eligible investigation actions.
7. Reanalysis generates new numerical evidence and invalidates stale quality/stopping assessments.
8. Once a safe terminal state is reached, the LLM diagnostic reasoner produces the final diagnostic judgment from the complete evidence state and knowledge graph.
9. A grounding verifier rejects diagnoses unsupported by the evidence or inconsistent with a validated multi-window/fusion resolution.
10. RCA and operator reporting consume the verified LLM judgment; deterministic fallback remains available if the local LLM is unavailable.

## Knowledge graph

`Phase5_Agentic_AI/knowledge/diagnostic_knowledge.json` defines a stable node/relationship schema. `knowledge_graph.py` adds case-specific evidence nodes and relationships. The schema is intentionally compatible with a later Neo4j deployment while keeping the current prototype local and reproducible.

## Safety boundary

The LLM cannot invent numerical measurements, select actions outside the eligible-action set, directly control equipment, or assert an unmeasured physical root cause as fact. Operator recommendations are decision support only.

## LLM

Default local model: Ollama `qwen3:4b` for the latency-first local hardware profile; Qwen3 14B remains supported for higher-latency benchmarking. The model is open-weight under Apache-2.0. The UI permits another locally installed Ollama model for benchmarking.

## Model

Production classifier candidate: LightGBM 4.6.0 with the existing standardized five-feature pipeline. Model selection remains subject to honest recording-level evaluation; no accuracy target is forced by data leakage or test contamination.
