"""Schemas for the optional LLM layer. LLM text never replaces source text or classifier labels."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

LLM_DISCLAIMER = (
    "AI-generated plain-language explanation of automated screening flags. It is based only on the excerpts "
    "shown, may be wrong, does not assess legal validity or enforceability, and is not legal advice."
)


class Observation(BaseModel):
    statement: str
    quote: str = Field(description="Verbatim text copied from the clause that supports the statement")


# ---- what we ask the model to return (validated before use) ----
class ExplanationRaw(BaseModel):
    finding_id: str
    plain_language: str
    text_supported: List[Observation] = Field(default_factory=list)
    uncertainties: List[str] = Field(default_factory=list)


class ExplanationsRaw(BaseModel):
    explanations: List[ExplanationRaw]


class SummaryRaw(BaseModel):
    overview: str
    notable_points: List[Observation] = Field(default_factory=list)
    uncertainties: List[str] = Field(default_factory=list)


# ---- validated output attached to AnalysisResult ----
class FindingExplanation(BaseModel):
    finding_id: str
    clause_id: str
    plain_language: str
    text_supported: List[Observation]
    uncertainties: List[str]
    dropped_unverifiable_quotes: int = 0


class DocumentSummary(BaseModel):
    overview: str
    notable_points: List[Observation]
    uncertainties: List[str]
    scope_note: str
    dropped_unverifiable_quotes: int = 0


class LLMAnalysis(BaseModel):
    status: Literal["unavailable", "ok", "partial", "error"]
    message: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    document_summary: Optional[DocumentSummary] = None
    finding_explanations: List[FindingExplanation] = Field(default_factory=list)
    disclaimer: str = LLM_DISCLAIMER
