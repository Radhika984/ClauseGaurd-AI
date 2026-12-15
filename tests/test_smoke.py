"""Milestone-1 smoke tests: orchestrator on real DOCX/PDF bytes + health endpoint."""
import io

import docx
import fitz
from fastapi.testclient import TestClient

from backend.agents.orchestrator import Orchestrator
from backend.main import app

TERM = "Either party may terminate this Agreement immediately without notice."
LIAB = "The Supplier's liability under this Agreement shall be unlimited."


def _docx_bytes() -> bytes:
    d = docx.Document()
    d.add_heading("Termination", level=1)
    d.add_paragraph(TERM)
    d.add_heading("Liability", level=1)
    d.add_paragraph(LIAB)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _pdf_bytes() -> bytes:
    pdf = fitz.open()
    p1 = pdf.new_page()
    p1.insert_textbox(fitz.Rect(72, 72, 520, 200), "1. Termination\n\n" + TERM, fontsize=11)
    p2 = pdf.new_page()
    p2.insert_textbox(fitz.Rect(72, 72, 520, 200), "2. Liability\n\n" + LIAB, fontsize=11)
    return pdf.tobytes()


def test_docx_pipeline():
    res = Orchestrator().analyze("c.docx", _docx_bytes(), contract_id="contract_001")
    texts = [c.text for c in res.clauses]
    assert TERM in texts and LIAB in texts
    c = next(c for c in res.clauses if c.text == TERM)
    assert c.section == "Termination"
    assert c.provenance.source_ids[0].startswith("contract_001_docx_para_")
    assert [t.agent for t in res.trace] == ["DocumentAgent", "ClauseAgent", "RiskAgent"]
    assert all(t.status == "ok" for t in res.trace)
    assert "RiskAgent" in res.implemented_agents and "ConsistencyAgent" in res.pending_agents


def test_pdf_pipeline_preserves_pages():
    res = Orchestrator().analyze("c.pdf", _pdf_bytes(), contract_id="contract_001")
    assert res.document.page_count == 2
    liab = next(c for c in res.clauses if "unlimited" in c.text)
    assert liab.provenance.page_numbers == [2]
    assert liab.clause_id.startswith("contract_001_page_02_para_")


def test_health():
    r = TestClient(app).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
