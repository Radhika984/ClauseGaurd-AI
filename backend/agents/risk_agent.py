"""RiskAgent (MVP): transparent rule-based screening of ClauseArtifacts.

Output is a list of RiskArtifact with assessment_type="screening_flag". These are prompts for human
review, not legal conclusions. No probabilities or confidence scores are produced; risk_level stays
None because no trained risk model exists yet. Rules run on ALL clauses, independent of the clause
classifier's label, because that classifier is known to make mistakes.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from backend.agents.base_agent import BaseAgent
from backend.rules import RULES, RULESET_VERSION, RuleSpec, evaluate_rules
from backend.schemas.artifacts import ClauseArtifact, RiskArtifact


class RiskAgent(BaseAgent[List[ClauseArtifact], List[RiskArtifact]]):
    name = "RiskAgent"
    responsibility = "Flag clauses whose wording matches transparent risk-screening rules, with evidence."

    def __init__(self, rules: Optional[Sequence[RuleSpec]] = None, reviewing_party: str = "other"):
        super().__init__()
        self.rules = tuple(rules) if rules is not None else RULES
        self.reviewing_party = reviewing_party

    def _run(self, clauses: List[ClauseArtifact]) -> List[RiskArtifact]:
        findings: List[RiskArtifact] = []
        for clause in clauses:
            for m in evaluate_rules(clause.text, self.rules):
                findings.append(RiskArtifact(
                    produced_by=self.name,
                    provenance=clause.provenance.model_copy(deep=True),
                    clause_id=clause.clause_id,
                    reviewing_party=self.reviewing_party,
                    assessment_type="screening_flag",
                    rule_id=m.spec.rule_id,
                    ruleset_version=RULESET_VERSION,
                    category=m.spec.category,
                    severity_hint=m.spec.severity_hint,
                    matched_text=m.matched_text,
                    evidence_text=m.sentence,
                    explanation=m.spec.explanation,
                ))
        return findings
