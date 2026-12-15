"""ClauseAgent: segment paragraphs into clause units and classify them.

Uses a trained classifier (41 CUAD categories + NONE) when one is available at
`CLAUSE_MODEL_DIR`; otherwise falls back to UnclassifiedClassifier, which makes no
predictions. Predictions whose confidence is below the threshold are NOT forced:
clause_type becomes UNCLASSIFIED, needs_review=True, and the raw top-1 label is kept.

Threshold precedence: constructor arg > env CLAUSE_CONFIDENCE_THRESHOLD > validation-derived
models/<kind>/confidence_threshold.json > provisional default (with a warning).
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional, Protocol

from backend.agents.base_agent import BaseAgent
from backend.config import PROVISIONAL_CONFIDENCE_THRESHOLD, Settings, get_settings
from backend.schemas.artifacts import UNCLASSIFIED_LABEL, ClauseArtifact
from backend.schemas.clause import ClassificationResult
from backend.schemas.document import ParsedDocument, Provenance

logger = logging.getLogger(__name__)
_SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")


class ClauseClassifier(Protocol):
    name: str
    is_trained: bool

    def classify(self, texts: List[str]) -> List[ClassificationResult]: ...


class UnclassifiedClassifier:
    """Used when no trained model exists. Makes no predictions."""

    name = "none (no trained model)"
    is_trained = False

    def classify(self, texts: List[str]) -> List[ClassificationResult]:
        return [ClassificationResult(label=UNCLASSIFIED_LABEL, confidence=None) for _ in texts]


def default_classifier(settings: Settings) -> ClauseClassifier:
    """Trained model if its directory exists (loaded lazily on first use), else the no-op classifier."""
    d = settings.clause_model_dir
    if (d / "label_mapping.json").exists():
        from backend.models.inference import ModelClauseClassifier
        return ModelClauseClassifier.from_dir(settings.clause_model_kind, d)
    logger.warning("No trained clause model at %s; clauses will be UNCLASSIFIED", d)
    return UnclassifiedClassifier()


def resolve_threshold(settings: Settings, explicit: Optional[float]) -> tuple[float, str]:
    if explicit is not None:
        return explicit, "constructor argument"
    if settings.clause_confidence_threshold is not None:
        return settings.clause_confidence_threshold, "env CLAUSE_CONFIDENCE_THRESHOLD"
    from backend.models.inference import load_threshold
    info = load_threshold(settings.clause_model_dir)
    if info and info.get("threshold") is not None:
        return float(info["threshold"]), f"validation-derived (target precision {info.get('target_precision')})"
    return PROVISIONAL_CONFIDENCE_THRESHOLD, "PROVISIONAL default (not tuned)"


def split_long_text(text: str, max_chars: int) -> List[str]:
    """Split text > max_chars at sentence boundaries, packing sentences greedily."""
    if len(text) <= max_chars:
        return [text]
    parts, cur = [], ""
    for sent in _SENT_SPLIT.split(text):
        if cur and len(cur) + 1 + len(sent) > max_chars:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    out: List[str] = []
    for part in parts:
        out.extend(part[i:i + max_chars] for i in range(0, len(part), max_chars))
    return out


class ClauseAgent(BaseAgent[ParsedDocument, List[ClauseArtifact]]):
    name = "ClauseAgent"
    responsibility = "Segment paragraphs into clause units and label clause types, keeping provenance."

    def __init__(self, classifier: Optional[ClauseClassifier] = None, settings: Optional[Settings] = None,
                 confidence_threshold: Optional[float] = None):
        super().__init__()
        self.settings = settings or get_settings()
        self.classifier: ClauseClassifier = classifier or default_classifier(self.settings)
        self.threshold, self.threshold_source = resolve_threshold(self.settings, confidence_threshold) \
            if self.classifier.is_trained else (PROVISIONAL_CONFIDENCE_THRESHOLD, "unused (no trained model)")
        if self.classifier.is_trained and self.threshold_source.startswith("PROVISIONAL"):
            logger.warning("Using provisional confidence threshold %.2f; run evaluate --select-threshold",
                           self.threshold)

    def _run(self, doc: ParsedDocument) -> List[ClauseArtifact]:
        units: List[tuple] = []
        for para in doc.paragraphs:
            if para.is_heading or len(para.text) < self.settings.clause_min_chars:
                continue  # headings are carried as `section`, not clauses
            chunks = split_long_text(para.text, self.settings.clause_max_chars)
            for i, chunk in enumerate(chunks, start=1):
                cid = para.paragraph_id if len(chunks) == 1 else f"{para.paragraph_id}_c{i}"
                units.append((cid, chunk, para))

        results = self.classifier.classify([u[1] for u in units]) if units else []
        clauses: List[ClauseArtifact] = []
        for (cid, text, para), res in zip(units, results):
            flagged = res.confidence is None or res.confidence < self.threshold
            clauses.append(ClauseArtifact(
                produced_by=self.name, clause_id=cid, text=text,
                clause_type=UNCLASSIFIED_LABEL if flagged else res.label,
                type_confidence=res.confidence, classifier=self.classifier.name,
                section=para.section, needs_review=flagged,
                raw_label=None if res.label == UNCLASSIFIED_LABEL else res.label,
                provenance=Provenance(
                    contract_id=doc.contract_id, source_ids=[para.paragraph_id],
                    page_numbers=[para.page_number] if para.page_number else [], section=para.section),
            ))
        return clauses
