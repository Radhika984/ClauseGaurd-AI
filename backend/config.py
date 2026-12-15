"""Central configuration, read from environment variables (and a local .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Used ONLY when no env value and no validation-derived confidence_threshold.json exist.
# Provisional: 0.5 is a neutral "top class holds at least half the probability mass" cut,
# NOT a tuned value. Run `python -m backend.models.evaluate --select-threshold` to replace it.
PROVISIONAL_CONFIDENCE_THRESHOLD = 0.5


def _path(env: str, default: str) -> Path:
    p = Path(os.getenv(env, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


def _opt_str(env: str) -> Optional[str]:
    v = os.getenv(env, "").strip()
    return v or None


def _opt_float(env: str) -> Optional[float]:
    v = os.getenv(env, "").strip()
    return float(v) if v else None


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    app_name: str = "ClauseGuard AI"
    app_version: str = "0.2.0"
    app_env: str = "development"
    log_level: str = "INFO"
    project_root: Path = PROJECT_ROOT
    upload_dir: Path = PROJECT_ROOT / "storage" / "uploads"
    max_upload_mb: int = 25
    clause_min_chars: int = 20
    clause_max_chars: int = 2000
    models_dir: Path = PROJECT_ROOT / "models"
    checkpoints_dir: Path = PROJECT_ROOT / "checkpoints"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    clause_model_kind: str = "legal_bert"           # tfidf | embedding | legal_bert
    clause_model_dir: Path = PROJECT_ROOT / "models" / "legal_bert"
    clause_confidence_threshold: Optional[float] = None  # env override; None -> use model's file
    # --- optional LLM layer (summaries / plain-language explanations). Key only from the environment. ---
    llm_provider: str = "gemini"
    gemini_api_key: Optional[str] = field(default=None, repr=False)
    llm_model: str = "gemini-2.5-flash"
    llm_timeout_s: float = 30.0
    llm_max_input_chars: int = 12000    # hard cap on characters of contract text sent per LLM call
    llm_max_clause_chars: int = 1200    # per-clause excerpt cap
    llm_max_clauses: int = 8            # clauses included in the document summary
    llm_max_findings: int = 5           # findings explained per request


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build Settings from the environment (cached)."""
    models_dir = _path("MODELS_DIR", "models")
    kind = os.getenv("CLAUSE_MODEL_KIND", "legal_bert")
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        upload_dir=_path("UPLOAD_DIR", "storage/uploads"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
        clause_min_chars=int(os.getenv("CLAUSE_MIN_CHARS", "20")),
        clause_max_chars=int(os.getenv("CLAUSE_MAX_CHARS", "2000")),
        models_dir=models_dir,
        checkpoints_dir=_path("CHECKPOINTS_DIR", "checkpoints"),
        artifacts_dir=_path("ARTIFACTS_DIR", "artifacts"),
        clause_model_kind=kind,
        clause_model_dir=_path("CLAUSE_MODEL_DIR", str(models_dir / kind)),
        clause_confidence_threshold=_opt_float("CLAUSE_CONFIDENCE_THRESHOLD"),
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=_opt_str("GEMINI_API_KEY"),
        llm_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "30")),
        llm_max_input_chars=int(os.getenv("LLM_MAX_INPUT_CHARS", "12000")),
        llm_max_clause_chars=int(os.getenv("LLM_MAX_CLAUSE_CHARS", "1200")),
        llm_max_clauses=int(os.getenv("LLM_MAX_CLAUSES", "8")),
        llm_max_findings=int(os.getenv("LLM_MAX_FINDINGS", "5")),
    )
