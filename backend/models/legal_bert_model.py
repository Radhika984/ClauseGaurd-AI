"""Model 3: fine-tuned Legal-BERT for 41 CUAD categories + NONE (42 classes).

Default checkpoint: nlpaueb/legal-bert-base-uncased (BERT-base, 110M params, pretrained on legal text).
It is a standard BertModel, so it works with any recent transformers/torch. On CPU-only machines use
nlpaueb/legal-bert-small-uncased (much faster, lower capacity) via --legal-bert-model.

Imbalance: weighted cross-entropy with count**-0.5 class weights (see utils.compute_class_weights),
no oversampling (duplicating rare, possibly noisy examples encourages memorisation).
Model selection: best VALIDATION macro-F1 epoch. The test split is never used here.
Reported confidence is the softmax max-probability: UNCALIBRATED (calibration is a later milestone).
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from backend.models.dataset import TextClassificationDataset, make_collate
from backend.models.label_mapping import LabelMapping
from backend.models.utils import compute_class_weights, set_seed

logger = logging.getLogger(__name__)
DEFAULT_LEGAL_BERT = "nlpaueb/legal-bert-base-uncased"


@dataclass
class LegalBertConfig:
    model_name: str = DEFAULT_LEGAL_BERT
    max_length: int = 256
    batch_size: int = 16
    eval_batch_size: int = 64
    epochs: int = 4
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    class_weight_power: float = 0.5
    seed: int = 42
    fp16: str = "auto"  # "auto" = on when CUDA is available


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_proba(model, tokenizer, texts: Sequence[str], max_length: int, batch_size: int,
                  device: torch.device) -> np.ndarray:
    """Softmax probabilities, length-sorted batching for speed, original order restored."""
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    model.eval()
    for i in range(0, len(texts), batch_size):
        idx = order[i:i + batch_size]
        enc = tokenizer([texts[j] for j in idx], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        out[idx] = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
    return out


class LegalBertClassifier:
    """Inference wrapper loaded from a saved directory."""

    def __init__(self, model, tokenizer, mapping: LabelMapping, max_length: int, device: torch.device,
                 batch_size: int = 64):
        self.model, self.tokenizer, self.mapping = model.to(device).eval(), tokenizer, mapping
        self.max_length, self.device, self.batch_size = max_length, device, batch_size

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.mapping.num_labels), dtype=np.float32)
        return predict_proba(self.model, self.tokenizer, texts, self.max_length, self.batch_size, self.device)

    @classmethod
    def load(cls, model_dir: Path, device: Optional[torch.device] = None) -> "LegalBertClassifier":
        model_dir = Path(model_dir)
        mapping = LabelMapping.load(model_dir / "label_mapping.json")
        cfg = json.loads((model_dir / "training_config.json").read_text())
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        if model.config.num_labels != mapping.num_labels:
            raise ValueError("Model head size does not match label_mapping.json")
        tok = AutoTokenizer.from_pretrained(model_dir)
        return cls(model, tok, mapping, cfg.get("max_length", 256), device or get_device())


def _macro_f1(y_true, proba) -> float:
    return float(f1_score(y_true, proba.argmax(1), labels=np.unique(y_true), average="macro", zero_division=0))


def train_legal_bert(train_texts: Sequence[str], y_train: Sequence[int], val_texts: Sequence[str],
                     y_val: Sequence[int], mapping: LabelMapping, cfg: LegalBertConfig,
                     out_dir: Path, ckpt_dir: Path) -> Dict:
    """Fine-tune, keep the best-validation epoch in `out_dir`. Returns the training history."""
    set_seed(cfg.seed)
    device = get_device()
    use_amp = device.type == "cuda" and cfg.fp16 in ("auto", "true")
    logger.info("Device=%s amp=%s model=%s", device, use_amp, cfg.model_name)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=mapping.num_labels,
        id2label={i: l for i, l in enumerate(mapping.labels)},
        label2id=mapping.label_to_id).to(device)

    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(TextClassificationDataset(train_texts, y_train), batch_size=cfg.batch_size,
                        shuffle=True, generator=g, collate_fn=make_collate(tokenizer, cfg.max_length))
    weights = torch.tensor(compute_class_weights(y_train, mapping.num_labels, cfg.class_weight_power),
                           dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    no_decay = ("bias", "LayerNorm.weight")
    params = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    total = len(loader) * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict] = []
    best_f1, ckpt_dir, out_dir = -1.0, Path(ckpt_dir), Path(out_dir)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, batch in enumerate(loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += float(loss.detach())
            if step % 50 == 0:
                logger.info("epoch %d step %d/%d loss %.4f", epoch, step, len(loader), running / step)
        proba = predict_proba(model, tokenizer, val_texts, cfg.max_length, cfg.eval_batch_size, device)
        f1 = _macro_f1(np.asarray(y_val), proba)
        acc = float((proba.argmax(1) == np.asarray(y_val)).mean())
        history.append({"epoch": epoch, "train_loss": running / len(loader), "val_macro_f1": f1,
                        "val_accuracy": acc, "seconds": time.time() - t0})
        logger.info("epoch %d: val macro-F1 %.4f acc %.4f", epoch, f1, acc)
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(ckpt_dir / "best")
            tokenizer.save_pretrained(ckpt_dir / "best")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(ckpt_dir / "best", out_dir)
    mapping.save(out_dir / "label_mapping.json")
    (out_dir / "training_config.json").write_text(json.dumps(
        {"kind": "legal_bert", **asdict(cfg), "device": str(device), "torch": torch.__version__,
         "best_val_macro_f1": best_f1, "history": history}, indent=2))
    return {"best_val_macro_f1": best_f1, "history": history}
