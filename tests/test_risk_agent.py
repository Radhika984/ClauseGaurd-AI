"""RiskAgent / rule engine tests. Texts are synthetic examples written for these tests."""
import pytest

from backend.agents.risk_agent import RiskAgent
from backend.rules import RULES, evaluate_rules
from backend.schemas.artifacts import ClauseArtifact, RiskArtifact
from backend.schemas.document import Provenance

MATCH = {
    "LIAB-UNCAPPED-01": ["The Supplier's liability under this Agreement shall be unlimited.",
                         "Customer shall be liable for all damages without limitation.",
                         "Liability shall be unlimited, including without limitation for lost profits."],
    "INDEM-BROAD-01": ["Vendor shall indemnify and hold harmless Client from any and all claims, losses and damages.",
                       "Customer will indemnify Provider against all claims regardless of fault."],
    "TERM-UNILATERAL-01": ["Company may terminate this Agreement at any time for any reason.",
                           "Provider reserves the right to terminate for convenience."],
    "TERM-IMMEDIATE-01": ["Licensor may terminate this Agreement immediately without notice."],
    "ASSIGN-RESTRICT-01": ["Neither party may assign this Agreement without the prior written consent of the other."],
    "ASSIGN-FREE-01": ["Company may assign this Agreement to any third party without notice."],
    "CONF-OBLIG-01": ["The Receiving Party shall keep all Confidential Information strictly confidential."],
    "CONF-PERPETUAL-01": ["The obligations of confidentiality shall continue in perpetuity."],
}
NO_MATCH = {
    "LIAB-UNCAPPED-01": ["Liability shall not exceed the fees paid in the prior twelve months.",
                         "Nothing in this Agreement limits liability for fraud or death, which is unlimited.",
                         "Users may create an unlimited number of accounts.",
                         "Neither party shall be liable for consequential damages, including without limitation lost profits.",
                         "IN NO EVENT SHALL VENDOR BE LIABLE FOR INDIRECT DAMAGES INCLUDING WITHOUT LIMITATION LOST DATA."],
    "INDEM-BROAD-01": ["Each party shall indemnify the other to the extent caused by its negligence.",
                       "Vendor shall indemnify Client against any and all claims, subject to the limitation of liability."],
    "TERM-UNILATERAL-01": ["Either party may terminate this Agreement at any time upon 30 days notice.",
                           "This Agreement terminates on December 31."],
    "TERM-IMMEDIATE-01": ["Either party may terminate immediately upon material breach.",
                          "Licensor may terminate on 30 days written notice."],
    "ASSIGN-RESTRICT-01": ["Recipient shall not transfer personal data outside the EEA.",
                           "Neither party may assign this Agreement; consent shall not be unreasonably withheld."],
    "ASSIGN-FREE-01": ["Neither party may assign this Agreement without the consent of the other party.",
                       "Customer may assign this Agreement with the prior written consent of Provider."],
    "CONF-OBLIG-01": ['"Confidential Information" means all non-public information of a party.',
                      "Payment is due within thirty days."],
    "CONF-PERPETUAL-01": ["Confidentiality obligations for trade secrets shall continue indefinitely.",
                          "Confidentiality obligations last three years."],
}


def ids(text):
    return {m.spec.rule_id for m in evaluate_rules(text, RULES)}


@pytest.mark.parametrize("rule_id,text", [(r, t) for r, ts in MATCH.items() for t in ts])
def test_rule_matches(rule_id, text):
    assert rule_id in ids(text)


@pytest.mark.parametrize("rule_id,text", [(r, t) for r, ts in NO_MATCH.items() for t in ts])
def test_rule_non_matches(rule_id, text):
    assert rule_id not in ids(text)


def test_keyword_alone_is_not_enough():
    assert ids("The word indemnify appears in the heading.") == set()
    assert ids("Liability is discussed in Section 9.") == set()


def _clause(cid="contract_001_page_04_para_07", text=MATCH["TERM-IMMEDIATE-01"][0], page=4):
    return ClauseArtifact(produced_by="ClauseAgent", clause_id=cid, text=text, clause_type="Insurance",
                          type_confidence=0.9, section="Termination",
                          provenance=Provenance(contract_id="contract_001", source_ids=[cid],
                                                page_numbers=[page], section="Termination"))


def test_findings_preserve_clause_id_and_provenance_and_are_screening_flags():
    clause = _clause()
    findings = RiskAgent().run([clause])
    assert findings and all(isinstance(f, RiskArtifact) for f in findings)
    f = findings[0]
    assert f.clause_id == clause.clause_id
    assert f.provenance == clause.provenance and f.provenance is not clause.provenance
    assert f.provenance.source_ids == ["contract_001_page_04_para_07"] and f.provenance.page_numbers == [4]
    assert f.assessment_type == "screening_flag" and f.rule_id and f.explanation and f.matched_text
    assert f.evidence_text in clause.text                       # evidence is verbatim source text
    assert f.risk_level is None and f.class_probabilities is None and f.model_name is None  # nothing invented
    assert "not a legal conclusion" in f.disclaimer
    assert clause.clause_type == "Insurance"                    # classifier output untouched


def test_rules_ignore_classifier_label_and_no_findings_for_benign_text():
    benign = _clause("c2", "Payment is due within thirty days of the invoice date.")
    mislabeled = _clause("c3", MATCH["LIAB-UNCAPPED-01"][0])
    out = RiskAgent().run([benign, mislabeled])
    assert [f.clause_id for f in out] == ["c3"]
    assert out[0].rule_id == "LIAB-UNCAPPED-01"


def test_trace_recorded():
    agent = RiskAgent()
    agent.run([_clause()])
    assert agent.last_trace.agent == "RiskAgent" and agent.last_trace.status == "ok"
