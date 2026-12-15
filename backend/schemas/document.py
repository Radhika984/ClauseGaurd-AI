"""Document-level schemas: paragraphs with provenance."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Provenance(BaseModel):
    """Where a piece of text came from. Carried by every artifact."""

    contract_id: str
    source_ids: List[str] = Field(description="Paragraph IDs, e.g. contract_001_page_04_para_07")
    page_numbers: List[int] = Field(default_factory=list, description="1-based; empty if unknown (DOCX)")
    section: Optional[str] = None


class Paragraph(BaseModel):
    """One extracted paragraph/block with a stable ID."""

    paragraph_id: str
    contract_id: str
    page_number: Optional[int] = Field(None, description="1-based. None for DOCX (no reliable pagination).")
    paragraph_index: int = Field(description="1-based; per page for PDF, document-wide for DOCX")
    section: Optional[str] = None
    is_heading: bool = False
    text: str

    def provenance(self) -> Provenance:
        return Provenance(
            contract_id=self.contract_id,
            source_ids=[self.paragraph_id],
            page_numbers=[self.page_number] if self.page_number else [],
            section=self.section,
        )


class ParsedDocument(BaseModel):
    """Output of DocumentAgent."""

    contract_id: str
    filename: str
    file_type: Literal["pdf", "docx"]
    page_count: Optional[int] = None
    paragraphs: List[Paragraph]
    warnings: List[str] = Field(default_factory=list)
