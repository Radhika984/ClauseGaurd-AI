"""Orchestrator: runs agents in order and assembles an AnalysisResult.

Only implemented agents run. Pending agents are listed explicitly so results
are never mistaken for a full analysis.
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import List, Optional, Union

from backend.agents.base_agent import BaseAgent
from backend.agents.clause_agent import ClauseAgent
from backend.agents.document_agent import DocumentAgent, DocumentInput
from backend.agents.risk_agent import RiskAgent
from backend.llm.explainer import LLMExplainer
from backend.schemas.analysis import AgentTrace, AnalysisResult

logger = logging.getLogger("orchestrator")

PLANNED_AGENTS = [
    "RiskModel (trained LOW/MEDIUM/HIGH classifier; RiskAgent currently = rule-based screening only)", "RuleAgent", "ConsistencyAgent", "EvidenceAgent", "ReferenceAgent",
    "UncertaintyAgent", "RefereeAgent", "NegotiationAgent", "ExplanationAgent",
]


class Orchestrator:
    def __init__(self, document_agent: Optional[DocumentAgent] = None, clause_agent: Optional[ClauseAgent] = None,
                 risk_agent: Optional[RiskAgent] = None, explainer: Optional[LLMExplainer] = None):
        self.document_agent = document_agent or DocumentAgent()
        self.clause_agent = clause_agent or ClauseAgent()
        self.risk_agent = risk_agent or RiskAgent()
        self.explainer = explainer or LLMExplainer.from_settings()

    @staticmethod
    def new_contract_id() -> str:
        return f"contract_{uuid.uuid4().hex[:8]}"

    def analyze(self, filename: str, data: Union[bytes, Path], contract_id: Optional[str] = None,
                explain: bool = False) -> AnalysisResult:
        cid = contract_id or self.new_contract_id()
        trace: List[AgentTrace] = []
        doc = self.document_agent.run(DocumentInput(contract_id=cid, filename=filename, data=data))
        trace.append(self.document_agent.last_trace)  # type: ignore[arg-type]
        clauses = self.clause_agent.run(doc)
        trace.append(self.clause_agent.last_trace)  # type: ignore[arg-type]
        risks = self.risk_agent.run(clauses)
        trace.append(self.risk_agent.last_trace)  # type: ignore[arg-type]

        llm = None
        if explain:  # opt-in: only bounded excerpts leave the machine, and only when a provider is configured
            t0 = time.perf_counter()
            llm = self.explainer.explain(clauses, risks)
            trace.append(AgentTrace(
                agent="LLMExplainer", status="error" if llm.status in ("error", "unavailable") else "ok",
                duration_ms=(time.perf_counter() - t0) * 1000, error=llm.message,
                n_outputs=len(llm.finding_explanations)))

        warnings = list(doc.warnings)
        if not self.clause_agent.classifier.is_trained:
            warnings.append("No trained clause model found: all clause types are UNCLASSIFIED.")
        else:
            n_rev = sum(c.needs_review for c in clauses)
            warnings.append(f"{n_rev}/{len(clauses)} clauses below confidence threshold "
                            f"{self.clause_agent.threshold:.2f} ({self.clause_agent.threshold_source}) -> needs review. "
                            "Confidence is uncalibrated softmax.")
        warnings.append(f"{len(risks)} rule-based screening flag(s). These are prompts for human review, not legal "
                        "conclusions; no trained risk model has run and rules cannot detect clauses that are absent.")
        if llm is not None and llm.status != "ok":
            warnings.append(f"LLM explanations {llm.status}: {llm.message}")
        return AnalysisResult(
            contract_id=cid, document=doc, clauses=clauses, risks=risks, llm=llm, trace=trace,
            implemented_agents=[self.document_agent.name, self.clause_agent.name, self.risk_agent.name],
            pending_agents=PLANNED_AGENTS, warnings=warnings,
        )
