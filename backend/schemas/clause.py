"""Clause-stage schemas."""
from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field

from backend.schemas.artifacts import ClauseArtifact  # noqa: F401


class ClassificationResult(BaseModel):
    label: str
    confidence: Optional[float] = Field(None, ge=0, le=1)
    scores: Dict[str, float] = Field(default_factory=dict)
