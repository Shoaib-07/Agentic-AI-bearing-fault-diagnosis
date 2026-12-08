import sys
import os
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "Phase5_Agentic_AI"
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))

import agents.agentic_controller as controller


@pytest.mark.skipif(os.getenv("RUN_EXTERNAL_TEST_DATA") != "1", reason="External test_data is reserved for the user's independent evaluation.")
def test_safe_terminal_case_completes_after_budget_boundary(monkeypatch):
    """A safe case must not become MAX_STEPS_REACHED when budget ends on RCA."""
    path = ROOT / "test_data" / "baseline_3.mat"
    # Force the same deterministic safe first choice used by the regression
    # environment so the test is independent of a live Ollama service.
    def fake_chat(model, messages, format=None, options=None):
        import json, re
        prompt = messages[-1]["content"]
        m = re.search(r"ELIGIBLE ACTIONS .*?:\n(\{.*?\})\n\nDECISION RULES", prompt, re.S)
        eligible = list(json.loads(m.group(1)))
        action = "adaptive_investigation" if "adaptive_investigation" in eligible else eligible[0]
        return {"message": {"content": json.dumps({"action": action, "reason": "Additional evidence is justified by the current evidence quality."})}}

    monkeypatch.setattr(controller, "chat", fake_chat)
    state = controller.run_agentic_case(
        "REG_BASELINE_BUDGET_10", {"mat_file": str(path)}, max_steps=10
    )

    assert state.status == "COMPLETED"
    assert state.final_resolution == "NO_CONFIRMED_FAULT"
    assert state.final_diagnosis == "NO_CONFIRMED_FAULT"
    assert state.rca_result is not None
    assert state.operator_report is not None
    assert "Report unavailable." not in state.operator_report.get("report", "")
    assert any(x.get("decision_source") == "terminal_required" for x in state.tool_history)
    assert all(x.get("counts_toward_budget", True) for x in state.tool_history[:10])
