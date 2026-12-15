"""Pipeline-level result and execution trace."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from backend.llm.schemas import LLMAnalysis
from backend.schemas.artifacts import ClauseArtifact, RiskArtifact
from backend.schemas.document import ParsedDocument


class AgentTrace(BaseModel):
    agent: str
    status: Literal["ok", "error"]
    duration_ms: float
    error: Optional[str] = None
    n_outputs: Optional[int] = None


class AnalysisResult(BaseModel):
    contract_id: str
    document: ParsedDocument
    clauses: List[ClauseArtifact]
    risks: List[RiskArtifact] = Field(
        default_factory=list,
        description="Rule-based screening flags (assessment_type='screening_flag'), not legal conclusions.")
    llm: Optional[LLMAnalysis] = Field(
        None, description="Optional AI explanations; present only when requested with explain=true.")
    trace: List[AgentTrace]
    implemented_agents: List[str]
    pending_agents: List[str] = Field(
        description="Agents not yet built; their outputs are absent, not faked."
    )
    warnings: List[str] = Field(default_factory=list)
