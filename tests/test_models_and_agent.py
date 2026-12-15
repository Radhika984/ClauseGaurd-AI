import dataclasses
import json
import zlib

import numpy as np
import pytest

from backend.agents.clause_agent import ClauseAgent, UnclassifiedClassifier, resolve_threshold
from backend.agents.document_agent import DocumentInput, DocumentAgent
from backend.config import PROVISIONAL_CONFIDENCE_THRESHOLD, get_settings
from backend.models.data_loader import NoneConfig, prepare_dataset
from backend.models.evaluate import compute_metrics, select_threshold
from backend.models.inference import ModelClauseClassifier
from backend.models.sentence_transformer_model import EmbeddingClassifier, train_embedding_classifier
from backend.models.tfidf_baseline import TfidfClassifier, train_tfidf
from backend.models.utils import compute_class_weights
from backend.schemas.artifacts import NONE_LABEL
from backend.schemas.clause import ClassificationResult


@pytest.fixture()
def data(cuad_files, tmp_path):
    csv, js = cuad_files
    return prepare_dataset(csv, js, tmp_path / "art", seed=1, ratios=(0.5, 0.25, 0.25),
                           min_pos_per_class=1, none_cfg=NoneConfig(seed=1))


@pytest.fixture()
def tfidf(data):
    tr, va = data.part("train"), data.part("validation")
    return train_tfidf(tr["clause_text"], tr["label_id"].to_numpy(), va["clause_text"],
                       va["label_id"].to_numpy(), data.mapping.num_labels, c_grid=(4.0,))


def test_tfidf_inference_save_load(tfidf, data, tmp_path):
    texts = data.part("test")["clause_text"].tolist()
    p = tfidf.predict_proba(texts)
    assert p.shape == (len(texts), 4) and np.allclose(p.sum(1), 1.0)
    tfidf.save(tmp_path / "m", data.mapping)
    assert np.allclose(TfidfClassifier.load(tmp_path / "m").predict_proba(texts), p)


def test_tfidf_keeps_negations(tfidf):
    vocab = tfidf.pipeline.named_steps["tfidf"].vocabulary_
    assert any(" not" in k or k == "not" or "not " in k for k in vocab)  # "shall not exceed" survives


def test_embedding_classifier_with_stub_encoder(data, tmp_path):
    def enc(texts):  # deterministic hashed bag-of-words stand-in for a Sentence Transformer
        X = np.zeros((len(texts), 64))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                X[i, zlib.crc32(w.encode()) % 64] += 1
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    tr, va = data.part("train"), data.part("validation")
    m = train_embedding_classifier(enc, "stub", tr["clause_text"].tolist(), tr["label_id"].to_numpy(),
                                   va["clause_text"].tolist(), va["label_id"].to_numpy(), 4, c_grid=(10.0,))
    p = m.predict_proba(va["clause_text"].tolist())
    assert p.shape[1] == 4 and np.allclose(p.sum(1), 1)
    m.save(tmp_path / "e", data.mapping)
    assert np.allclose(EmbeddingClassifier.load(tmp_path / "e", encoder=enc).predict_proba(va["clause_text"].tolist()), p)


def test_class_weights_and_metrics(data):
    w = compute_class_weights([0, 0, 0, 1], 3, 0.5)
    assert w[1] > w[0] and w[2] == 0 and abs((w[[0, 1]] * [3, 1]).sum() / 4 - 1) < 1e-9
    y = np.array([0, 1, 2, 3, 3])
    m = compute_metrics(y, y, data.mapping)
    assert m["accuracy"] == 1 and m["macro_f1"] == 1 and len(m["per_class"]) == 4
    assert m["classes_low_support"]  # tiny support is reported, not hidden


def test_select_threshold_uses_accepted_precision():
    proba = np.array([[0.9, 0.1]] * 30 + [[0.55, 0.45]] * 30)
    y = np.array([0] * 30 + [1] * 30)       # confident rows right, unsure rows wrong
    th = select_threshold(proba, y, 0.95)
    assert th["threshold"] == pytest.approx(0.9) and th["coverage"] == pytest.approx(0.5)


# ---------------- ClauseAgent ----------------
class Stub:
    name, is_trained = "stub", True

    def __init__(self, results):
        self.results = results

    def classify(self, texts):
        return self.results[: len(texts)]


def _doc(texts):
    import io, docx
    d = docx.Document()
    for t in texts:
        d.add_paragraph(t)
    b = io.BytesIO(); d.save(b)
    return DocumentAgent().run(DocumentInput("contract_t", "t.docx", b.getvalue()))


def test_agent_threshold_behaviour():
    doc = _doc(["Either party may terminate this agreement at any time.",
                "Notices shall be sent to the addresses listed above.",
                "Payment is due within thirty days of invoice date."])
    res = [ClassificationResult(label="Termination For Convenience", confidence=0.91),
           ClassificationResult(label=NONE_LABEL, confidence=0.80),
           ClassificationResult(label="Insurance", confidence=0.40)]
    agent = ClauseAgent(Stub(res), confidence_threshold=0.5)
    c = agent.run(doc)
    assert [x.clause_type for x in c] == ["Termination For Convenience", NONE_LABEL, "UNCLASSIFIED"]
    assert [x.needs_review for x in c] == [False, False, True]
    assert c[2].raw_label == "Insurance" and c[2].type_confidence == 0.40       # audit trail kept
    assert c[0].provenance.source_ids[0].startswith("contract_t_docx_para_")
    # boundary: confidence == threshold is accepted
    assert not ClauseAgent(Stub([ClassificationResult(label="Insurance", confidence=0.5)] * 3),
                           confidence_threshold=0.5).run(doc)[0].needs_review


def test_agent_with_real_trained_model(tfidf, data):
    clf = ModelClauseClassifier.from_model("tfidf-test", tfidf, data.mapping)
    doc = _doc(["Either party may terminate this agreement without cause upon thirty days notice 99."])
    c = ClauseAgent(clf, confidence_threshold=0.0).run(doc)[0]
    assert c.clause_type == "Gamma Clause" and 0 < c.type_confidence <= 1 and not c.needs_review


def test_agent_without_model_is_unclassified_not_guessing():
    c = ClauseAgent(UnclassifiedClassifier()).run(_doc(["Payment is due within thirty days of invoice."]))[0]
    assert c.clause_type == "UNCLASSIFIED" and c.type_confidence is None and c.needs_review


def test_threshold_precedence(tmp_path):
    base = dataclasses.replace(get_settings(), clause_model_dir=tmp_path, clause_confidence_threshold=None)
    assert resolve_threshold(base, None)[0] == PROVISIONAL_CONFIDENCE_THRESHOLD
    (tmp_path / "confidence_threshold.json").write_text(json.dumps({"threshold": 0.66, "target_precision": 0.9}))
    assert resolve_threshold(base, None)[0] == 0.66
    env = dataclasses.replace(base, clause_confidence_threshold=0.7)
    assert resolve_threshold(env, None)[0] == 0.7 and resolve_threshold(env, 0.3)[0] == 0.3


# ---------------- Legal-BERT code path (tiny random BERT, no downloads) ----------------
def test_legal_bert_train_and_infer_tiny(data, tmp_path):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from backend.models.legal_bert_model import LegalBertClassifier, LegalBertConfig, train_legal_bert
    tr, va = data.part("train"), data.part("validation")
    words = sorted({w for t in data.df["clause_text"] for w in t.lower().replace(".", " .").split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = tf.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"), do_lower_case=True)
    cfg = tf.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64, num_labels=4)
    tiny = tmp_path / "tiny"
    tf.BertForSequenceClassification(cfg).save_pretrained(tiny)
    tok.save_pretrained(tiny)
    out = tmp_path / "out"
    hist = train_legal_bert(tr["clause_text"].tolist(), tr["label_id"].to_numpy(), va["clause_text"].tolist(),
                            va["label_id"].to_numpy(), data.mapping,
                            LegalBertConfig(model_name=str(tiny), epochs=2, batch_size=8, max_length=32, lr=5e-3),
                            out, tmp_path / "ckpt")
    assert len(hist["history"]) == 2 and (out / "label_mapping.json").exists()
    clf = LegalBertClassifier.load(out)
    p = clf.predict_proba(va["clause_text"].tolist())
    assert p.shape == (len(va), 4) and np.allclose(p.sum(1), 1, atol=1e-5)
    agent_clf = ModelClauseClassifier.from_dir("legal_bert", out)
    r = agent_clf.classify(["Either party may terminate this agreement without cause."])[0]
    assert r.label in data.mapping.labels and 0 <= r.confidence <= 1
