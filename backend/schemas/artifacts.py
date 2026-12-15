"""Structured artifacts exchanged between agents. All carry provenance."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from backend.schemas.document import Provenance

NONE_LABEL = "NONE"                  # paragraph matches no CUAD category
UNCLASSIFIED_LABEL = "UNCLASSIFIED"  # no trained classifier has labelled it yet


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ValidationStatus(str, Enum):
    VALIDATED = "VALIDATED"
    REFUTED = "REFUTED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ArtifactBase(BaseModel):
    """Common fields for every artifact."""

    artifact_id: str = Field(default_factory=_new_id)
    produced_by: str
    created_at: datetime = Field(default_factory=_now)
    provenance: Provenance


class ClauseArtifact(ArtifactBase):
    clause_id: str
    text: str
    clause_type: str = UNCLASSIFIED_LABEL
    type_confidence: Optional[float] = Field(None, ge=0, le=1)
    classifier: str = "none"
    section: Optional[str] = None
    needs_review: bool = False          # True when confidence < threshold (clause_type is then UNCLASSIFIED)
    raw_label: Optional[str] = None     # the model's top-1 label, kept for audit even when flagged


SCREENING_DISCLAIMER = (
    "Automated screening flag from a text pattern. It is not a legal conclusion and may be a false positive; "
    "a qualified person must review the clause in context."
)


class RiskArtifact(ArtifactBase):
    """A risk finding about one clause.

    assessment_type="screening_flag": produced by deterministic text rules (RiskAgent). It means "this wording
    matches a pattern worth a human look", NOT that the clause is legally risky. risk_level, class_probabilities
    and model_name stay None because no trained risk model produced it; severity_hint is only a triage hint.
    assessment_type="model_prediction": reserved for the future trained LOW/MEDIUM/HIGH model.
    """

    clause_id: str
    reviewing_party: str = "other"
    assessment_type: Literal["screening_flag", "model_prediction"] = "model_prediction"
    risk_level: Optional[RiskLevel] = None
    class_probabilities: Optional[Dict[str, float]] = None
    model_name: Optional[str] = None
    model_reason: Optional[str] = None
    # --- screening-flag fields (rule-based) ---
    rule_id: Optional[str] = None
    ruleset_version: Optional[str] = None
    category: Optional[str] = None
    severity_hint: Optional[RiskLevel] = None
    matched_text: Optional[str] = None     # the words that triggered the rule
    evidence_text: Optional[str] = None    # the sentence of the clause containing them (verbatim)
    explanation: Optional[str] = None
    disclaimer: str = SCREENING_DISCLAIMER


class RuleArtifact(ArtifactBase):
    clause_id: str
    rule_id: str
    category: str
    matched_text: str
    severity_hint: RiskLevel
    description: str


class ConsistencyArtifact(ArtifactBase):
    issue_type: str
    clause_ids: List[str]
    description: str
    method: str  # "deterministic" | "nli" | "hybrid"
    score: Optional[float] = Field(None, ge=0, le=1)


class ReferenceArtifact(ArtifactBase):
    clause_id: str
    reference_text: str
    source: str
    reference_kind: str = "retrieved_comparable_clause"
    similarity: float
    metadata: Dict[str, str] = Field(default_factory=dict)


class UncertaintyArtifact(ArtifactBase):
    finding_id: str
    confidence: Optional[float] = Field(None, ge=0, le=1)
    signals: Dict[str, float] = Field(default_factory=dict)
    needs_human_review: bool = False
    note: Optional[str] = None


class ValidationArtifact(ArtifactBase):
    finding_id: str
    status: ValidationStatus
    rationale: str
    referee_model: Optional[str] = None


class NegotiationArtifact(ArtifactBase):
    finding_id: str
    request: str
    alternative_wording: Optional[str] = None
    reason: str
    disclaimer: str = "Suggestion only; not legal advice."
