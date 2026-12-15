"""DocumentAgent: PDF/DOCX -> ParsedDocument with stable paragraph provenance."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

from backend.agents.base_agent import BaseAgent
from backend.schemas.document import Paragraph, ParsedDocument

_HEADING_RE = re.compile(
    r"^(article|section|schedule|exhibit|appendix)\s+[\w.]+\b.*$|^\d+(\.\d+)*\.?\s+[A-Z][A-Za-z ,&/\-]{2,70}$",
    re.IGNORECASE,
)


@dataclass
class DocumentInput:
    """Either a path or raw bytes + filename."""

    contract_id: str
    filename: str
    data: Union[bytes, Path]

    def read_bytes(self) -> bytes:
        return self.data if isinstance(self.data, bytes) else Path(self.data).read_bytes()


def _looks_like_heading(text: str) -> bool:
    t = text.strip()
    if len(t) > 90 or t.endswith((".", ";", ",")) and not _HEADING_RE.match(t):
        return False
    return bool(_HEADING_RE.match(t)) or (t.isupper() and 3 <= len(t) <= 80)


def _clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # de-hyphenate line breaks
    text = re.sub(r"\s*\n\s*", " ", text)              # single newlines -> space
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


class DocumentAgent(BaseAgent[DocumentInput, ParsedDocument]):
    name = "DocumentAgent"
    responsibility = "Extract text from PDF/DOCX into paragraphs with page numbers, sections and stable IDs."

    def _run(self, payload: DocumentInput) -> ParsedDocument:
        ext = Path(payload.filename).suffix.lower()
        raw = payload.read_bytes()
        if ext == ".pdf":
            return self._parse_pdf(payload, raw)
        if ext == ".docx":
            return self._parse_docx(payload, raw)
        raise ValueError(f"Unsupported file type '{ext}'. Only .pdf and .docx are supported.")

    # ---- PDF -------------------------------------------------------------
    def _parse_pdf(self, p: DocumentInput, raw: bytes) -> ParsedDocument:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=raw, filetype="pdf")
        paragraphs: List[Paragraph] = []
        warnings: List[str] = []
        section: Optional[str] = None
        empty_pages = 0
        for page_no, page in enumerate(doc, start=1):
            blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0]
            idx = 0
            for b in blocks:
                text = _clean(b[4])
                if not text:
                    continue
                idx += 1
                heading = _looks_like_heading(text)
                if heading:
                    section = text
                paragraphs.append(Paragraph(
                    paragraph_id=f"{p.contract_id}_page_{page_no:02d}_para_{idx:02d}",
                    contract_id=p.contract_id, page_number=page_no, paragraph_index=idx,
                    section=section, is_heading=heading, text=text,
                ))
            if idx == 0:
                empty_pages += 1
        if empty_pages:
            warnings.append(f"{empty_pages} page(s) had no extractable text (scanned? OCR is not implemented).")
        if not paragraphs:
            warnings.append("No text extracted from PDF.")
        # TODO: strip repeated headers/footers and page numbers.
        return ParsedDocument(contract_id=p.contract_id, filename=p.filename, file_type="pdf",
                              page_count=len(doc), paragraphs=paragraphs, warnings=warnings)

    # ---- DOCX ------------------------------------------------------------
    def _parse_docx(self, p: DocumentInput, raw: bytes) -> ParsedDocument:
        import docx

        d = docx.Document(io.BytesIO(raw))
        paragraphs: List[Paragraph] = []
        section: Optional[str] = None
        idx = 0
        for para in d.paragraphs:
            text = _clean(para.text)
            if not text:
                continue
            idx += 1
            style = (para.style.name or "") if para.style is not None else ""
            heading = style.lower().startswith(("heading", "title")) or _looks_like_heading(text)
            if heading:
                section = text
            paragraphs.append(Paragraph(
                paragraph_id=f"{p.contract_id}_docx_para_{idx:03d}",
                contract_id=p.contract_id, page_number=None, paragraph_index=idx,
                section=section, is_heading=heading, text=text,
            ))
        warnings = ["DOCX has no reliable page numbers; page is None. Table text is not extracted yet (TODO)."]
        return ParsedDocument(contract_id=p.contract_id, filename=p.filename, file_type="docx",
                              page_count=None, paragraphs=paragraphs, warnings=warnings)
