"""SYNTHETIC test fixtures (tiny CUAD-shaped data). Used only to test code paths, never for metrics."""
import json
from pathlib import Path

import pandas as pd
import pytest

CATS = ["Gamma Clause", "Beta Clause", "Alpha Clause"]  # deliberately NOT alphabetical
TEXT = {
    "Gamma Clause": "Either party may terminate this agreement without cause upon thirty days notice {i}.",
    "Beta Clause": "The liability of the supplier shall not exceed the total fees paid under contract {i}.",
    "Alpha Clause": "This agreement shall be governed by the laws of the state of Delaware version {i}.",
}


@pytest.fixture()
def cuad_files(tmp_path: Path):
    data, rows = [], []
    for i in range(12):
        title = f"CONTRACT_{i:02d}"
        lines = [f"Preamble paragraph describing administrative matters of document {i} and its annexes."]
        for j in range(8):
            lines.append(f"Filler paragraph {j} of contract {i} discussing unrelated operational matters here.")
        for c in CATS:
            lines.insert(3, TEXT[c].format(i=i))
        ctx = "\n".join(lines)
        qas = []
        for c in CATS:
            txt = TEXT[c].format(i=i)
            qas.append({"id": f"{title}__{c}", "question": f"Highlight {c}", "is_impossible": False,
                        "answers": [{"text": txt, "answer_start": ctx.find(txt)}]})
            rows.append({"contract_id": title, "question": f"Highlight {c}", "clause_text": txt, "clause_type": c})
        data.append({"title": title, "paragraphs": [{"context": ctx, "qas": qas}]})
    jp, cp = tmp_path / "cuad.json", tmp_path / "answered.csv"
    jp.write_text(json.dumps({"version": "synthetic", "data": data}))
    pd.DataFrame(rows).to_csv(cp, index=False)
    return cp, jp
