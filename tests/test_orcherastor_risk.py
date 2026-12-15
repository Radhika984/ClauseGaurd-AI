"""Orchestrator + API integration for RiskAgent and the optional LLM layer (no real API calls)."""
import dataclasses
import io
import json

import docx
import pytest
from fastapi.testclient import TestClient

import backend.main as main
from backend.agents.clause_agent import ClauseAgent, UnclassifiedClassifier
from backend.agents.orchestrator import PLANNED_AGENTS, Orchestrator
from backend.config import get_settings
from backend.llm.explainer import LLMExplainer
from tests.test_llm import FakeProvider, good_responder


def docx_bytes(*paras):
    d = docx.Document()
    d.add_heading("Termination", level=1)
    for p in paras:
        d.add_paragraph(p)
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


RISKY = "Licensor may terminate this Agreement immediately without notice."
BENIGN = "Payment is due within thirty days of the invoice date."


def orch(explainer=None):
    s = dataclasses.replace(get_settings(), gemini_api_key=None)
    return Orchestrator(clause_agent=ClauseAgent(UnclassifiedClassifier()), explainer=explainer or LLMExplainer.from_settings(s))


def test_orchestrator_adds_risks_trace_and_agent_lists():
    res = orch().analyze("c.docx", docx_bytes(RISKY, BENIGN), contract_id="contract_001")
    assert [t.agent for t in res.trace] == ["DocumentAgent", "ClauseAgent", "RiskAgent"]
    assert res.implemented_agents == ["DocumentAgent", "ClauseAgent", "RiskAgent"]
    assert not any(a == "RiskAgent" for a in PLANNED_AGENTS) and "RiskAgent" not in res.pending_agents
    assert len(res.clauses) == 2 and [r.clause_id for r in res.risks] == [res.clauses[0].clause_id] * len(res.risks)
    assert res.risks and res.risks[0].rule_id == "TERM-IMMEDIATE-01" and res.risks[0].assessment_type == "screening_flag"
    assert res.risks[0].provenance.source_ids == res.clauses[0].provenance.source_ids
    assert res.llm is None                                       # not requested -> nothing sent anywhere
    assert any("screening flag" in w for w in res.warnings)
    assert any("UNCLASSIFIED" in w for w in res.warnings)       # existing warning preserved


def test_explain_without_key_still_returns_rule_findings():
    res = orch().analyze("c.docx", docx_bytes(RISKY), explain=True)
    assert res.risks and res.llm.status == "unavailable"
    assert res.trace[-1].agent == "LLMExplainer" and res.trace[-1].status == "error"


def test_explain_with_mocked_provider_does_not_alter_clauses_or_flags():
    ex = LLMExplainer(FakeProvider(good_responder), dataclasses.replace(get_settings(), gemini_api_key=None))
    plain = orch().analyze("c.docx", docx_bytes(RISKY), contract_id="k")
    res = orch(ex).analyze("c.docx", docx_bytes(RISKY), contract_id="k", explain=True)
    assert res.llm.status == "ok" and res.llm.finding_explanations
    assert [c.text for c in res.clauses] == [c.text for c in plain.clauses]
    assert [c.clause_type for c in res.clauses] == [c.clause_type for c in plain.clauses]
    assert [(r.rule_id, r.evidence_text) for r in res.risks] == [(r.rule_id, r.evidence_text) for r in plain.risks]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "get_orchestrator", lambda: orch())
    return TestClient(main.app)


def _post(client, path="/api/v1/analyze", **params):
    files = {"file": ("c.docx", docx_bytes(RISKY), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
    return client.post(path, files=files, params=params)


def test_api_backward_compatible_and_includes_risks(client):
    r = _post(client)
    assert r.status_code == 200
    body = r.json()
    for key in ("contract_id", "document", "clauses", "trace", "implemented_agents", "pending_agents", "warnings"):
        assert key in body
    assert body["risks"][0]["rule_id"] and body["llm"] is None


def test_api_explain_without_key_is_200_unavailable(client):
    r = _post(client, explain="true")
    assert r.status_code == 200 and r.json()["llm"]["status"] == "unavailable" and r.json()["risks"]



def test_health_reports_risk_agent_and_never_the_key(client):
    j = client.get("/health").json()
    assert "RiskAgent" in j["implemented_agents"]
    assert isinstance(j["llm_configured"], bool)
    assert "api_key" not in json.dumps(j).lower()
