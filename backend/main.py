
"""FastAPI entry point for ClauseGuard AI."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from backend.agents.orchestrator import PLANNED_AGENTS, Orchestrator
from backend.config import get_settings
from backend.schemas.analysis import AnalysisResult

settings = get_settings()

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Uncertainty-aware legal contract analysis research prototype. "
        "Not legal advice."
    ),
)

# Dashboard UI (static files; same origin as the API, so no CORS needed).
_FRONTEND_DIR = settings.project_root / "frontend"
if _FRONTEND_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="ui")


@lru_cache(maxsize=1)
def get_orchestrator() -> Orchestrator:
    """Reuse the classifier between requests instead of reloading it."""
    return Orchestrator()


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["meta"])
def health() -> dict:
    model_dir = settings.clause_model_dir
    model_files_present = (
        (model_dir / "label_mapping.json").exists()
        and (
            (model_dir / "model.safetensors").exists()
            or (model_dir / "model.joblib").exists()
            or (model_dir / "model.pkl").exists()
        )
    )

    return {
        "status": "ok",
        "env": settings.app_env,
        "implemented_agents": [
            "DocumentAgent",
            "ClauseAgent",
            "RiskAgent",
            "Orchestrator",
        ],
        "llm_configured": bool(settings.gemini_api_key) and settings.llm_provider == "gemini",
        "llm_model": settings.llm_model,
        "clause_model_kind": settings.clause_model_kind,
        "clause_model_dir": str(model_dir),
        "clause_model_files_present": model_files_present,
        "pending_agents": PLANNED_AGENTS,
    }


@app.post(
    "/api/v1/analyze",
    response_model=AnalysisResult,
    tags=["analysis"],
    summary="Upload and analyze a legal contract",
)
async def analyze_contract(
    file: UploadFile = File(..., description="A PDF or DOCX contract"),
    explain: bool = Query(
        False,
        description="Opt in to AI plain-language explanations. Sends bounded clause excerpts to the configured "
        "LLM provider; ignored (status 'unavailable') when no API key is set.",
    ),
) -> AnalysisResult:
    """Parse a contract, classify clause units and run rule-based risk screening."""
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]

    try:
        extension = Path(filename).suffix.lower()

        if extension not in {".pdf", ".docx"}:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Upload a PDF or DOCX file.",
            )

        if not filename:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file must have a filename.",
            )

        max_bytes = settings.max_upload_mb * 1024 * 1024
        data = await file.read(max_bytes + 1)

        if not data:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
            )

        result = get_orchestrator().analyze(filename=filename, data=data, explain=explain)
        return result

    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Contract analysis rejected: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Contract analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Analysis failed. Check the backend terminal logs for details.",
        ) from exc
    finally:
        await file.close()
