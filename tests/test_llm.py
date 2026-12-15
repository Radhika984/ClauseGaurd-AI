"""LLM layer tests. A fake provider is used everywhere: NO real API calls are made."""
import dataclasses
import json

import pytest

from backend.agents.risk_agent import RiskAgent
from backend.config import get_settings
from backend.llm.explainer import LLMExplainer
from backend.llm.gemini_provider import GeminiProvider
from backend.llm.provider import LLMError, LLMTimeout, LLMUnavailable, build_provider
from backend.schemas.artifacts import ClauseArtifact
from backend.schemas.document import Provenance

TEXT = "Licensor may terminate this Agreement immediately without notice."


def settings(**kw):
    return dataclasses.replace(get_settings(), gemini_api_key=None, **kw)


def clause(cid="c1", text=TEXT, **kw):
    return ClauseArtifact(produced_by="ClauseAgent", clause_id=cid, text=text, clause_type="Termination For Convenience",
                          type_confidence=0.95, provenance=Provenance(contract_id="k", source_ids=[cid]), **kw)


class FakeProvider:
    name, model = "fake", "fake-1"

    def __init__(self, responder):
        self.responder, self.calls = responder, []

    def generate_json(self, *, system, prompt, timeout_s, max_output_tokens):
        self.calls.append({"system": system, "prompt": prompt, "timeout_s": timeout_s})
        r = self.responder(prompt, len(self.calls))
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def good_responder(prompt, n):
    data = json.loads(prompt.split("<<<DATA\n")[1].split("\nDATA>>>")[0])
    if '"explanations"' in prompt:
        return {"explanations": [{"finding_id": data[0]["finding_id"], "plain_language": "The licensor can end the deal at once.",
                                  "text_supported": [{"statement": "Termination can be immediate", "quote": "terminate this Agreement immediately"},
                                                     {"statement": "invented", "quote": "this quote is not in the clause"}],
                                  "uncertainties": ["Notice terms elsewhere are unknown."]}]}
    return {"overview": "A short termination clause.", "notable_points": [{"statement": "immediate", "quote": "without notice"}],
            "uncertainties": []}


def run(provider, clauses=None, settings_=None):
    clauses = clauses or [clause()]
    risks = RiskAgent().run(clauses)
    ex = LLMExplainer(provider, settings_ or settings())
    return ex.explain(clauses, risks), clauses, risks


def test_missing_api_key_means_unavailable_not_crash():
    with pytest.raises(LLMUnavailable):
        build_provider(settings())
    ex = LLMExplainer.from_settings(settings())
    assert not ex.available
    out = ex.explain([clause()], RiskAgent().run([clause()]))
    assert out.status == "unavailable" and "GEMINI_API_KEY" in out.message and out.document_summary is None


def test_mocked_success_validates_and_drops_unverifiable_quotes():
    out, clauses, risks = run(FakeProvider(good_responder))
    assert out.status == "ok" and out.provider == "fake"
    e = out.finding_explanations[0]
    assert e.clause_id == "c1" and e.finding_id in {r.artifact_id for r in risks}
    assert [o.quote for o in e.text_supported] == ["terminate this Agreement immediately"]
    assert e.dropped_unverifiable_quotes == 1 and e.uncertainties
    assert out.document_summary.scope_note.startswith("Based only on 1 of 1")
    assert "not legal advice" in out.disclaimer
    assert clauses[0].text == TEXT and clauses[0].clause_type == "Termination For Convenience"  # sources untouched


@pytest.mark.parametrize("exc", [LLMError("boom"), LLMTimeout("timed out")])
def test_api_failure_is_contained(exc):
    out, clauses, risks = run(FakeProvider(lambda p, n: exc))
    assert out.status == "error" and out.finding_explanations == [] and out.document_summary is None
    assert risks  # rule findings unaffected


def test_malformed_json_is_contained():
    out, *_ = run(FakeProvider(lambda p, n: "this is not json"))
    assert out.status == "error" and "malformed" in out.message
    out2, *_ = run(FakeProvider(lambda p, n: {"explanations": "wrong shape"}))
    assert out2.status in ("error", "partial")


def test_partial_when_one_call_fails():
    out, *_ = run(FakeProvider(lambda p, n: good_responder(p, n) if '"explanations"' in p else LLMError("x")))
    assert out.status == "partial" and out.finding_explanations and out.document_summary is None


def test_unknown_finding_ids_ignored_and_fenced_json_parsed():
    def responder(p, n):
        if '"explanations"' in p:
            return "```json\n" + json.dumps({"explanations": [{"finding_id": "nope", "plain_language": "x"}]}) + "\n```"
        return good_responder(p, n)
    out, *_ = run(FakeProvider(responder))
    assert out.finding_explanations == [] and out.status == "ok"


def test_input_is_bounded_and_marked_untrusted():
    long_text = TEXT + " " + "filler words " * 2000
    clauses = [clause(f"c{i}", long_text) for i in range(20)]
    s = settings(llm_max_clause_chars=300, llm_max_input_chars=1000, llm_max_clauses=3, llm_max_findings=2)
    prov = FakeProvider(good_responder)
    run(prov, clauses, s)
    for call in prov.calls:
        data = call["prompt"].split("<<<DATA\n")[1].split("\nDATA>>>")[0]
        assert len(data) < 1000 + 1500          # excerpts + JSON overhead, far below the 20 x 26k chars available
        assert "[TRUNCATED]" in data
        assert "untrusted" in call["system"]
        assert "Do not give legal advice" in call["system"] and "legal authorities" in call["system"]
        assert call["timeout_s"] == s.llm_timeout_s
    assert json.loads(prov.calls[0]["prompt"].split("<<<DATA\n")[1].split("\nDATA>>>")[0]).__len__() <= 2


def test_gemini_provider_maps_responses_and_errors_without_network():
    class Models:
        def __init__(self, result): self.result, self.kwargs = result, None
        def generate_content(self, **kw):
            self.kwargs = kw
            if isinstance(self.result, Exception):
                raise self.result
            return self.result
    class Client:
        def __init__(self, r): self.models = Models(r)
    class Resp:
        def __init__(self, t): self.text = t

    c = Client(Resp('{"a":1}'))
    p = GeminiProvider("KEY", "gemini-x", client=c)
    assert p.generate_json(system="s", prompt="p", timeout_s=7, max_output_tokens=100) == '{"a":1}'
    cfg = c.models.kwargs["config"]
    assert c.models.kwargs["model"] == "gemini-x" and cfg["http_options"]["timeout"] == 7000
    assert cfg["response_mime_type"] == "application/json"
    class ReadTimeout(Exception): ...
    with pytest.raises(LLMTimeout):
        GeminiProvider("K", "m", client=Client(ReadTimeout("x"))).generate_json(system="", prompt="", timeout_s=1, max_output_tokens=1)
    with pytest.raises(LLMError) as leak:
        GeminiProvider("K", "m", client=Client(RuntimeError("SECRET-KEY-123"))).generate_json(system="", prompt="", timeout_s=1, max_output_tokens=1)
    assert "SECRET-KEY-123" not in str(leak.value)
    with pytest.raises(LLMError) as ei:
        GeminiProvider("K", "m", client=Client(Resp(""))).generate_json(system="", prompt="", timeout_s=1, max_output_tokens=1)
    assert "empty" in str(ei.value)
