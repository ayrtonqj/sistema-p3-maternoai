"""Punto de entrada principal de la API FastAPI de MaternoAI (INV-03)."""

from __future__ import annotations

import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Asegurar que tanto maternoai/ (para app.api.*) como maternoai/src/ (para maternoai.*) estén en sys.path
_API_DIR = Path(__file__).resolve().parent
_MATERNOAI_ROOT = _API_DIR.parent.parent
_SRC_DIR = _MATERNOAI_ROOT / "src"
for p in (str(_MATERNOAI_ROOT), str(_SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.api.routers import dashboard, models, prediction, reports, training, xai
from app.api.schemas import HealthResponse
from app.api.services import check_db_counts, get_global_shap_cached, load_cohort_df, load_trained_models


def _warm_caches_async() -> None:
    try:
        load_trained_models()
        for code in ("M3", "M2", "M1"):
            get_global_shap_cached(code)
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_caches_async, daemon=True).start()
    yield


app = FastAPI(
    title="MaternoAI API (INV-03)",
    description=(
        "Backend REST en FastAPI para predicción de vulnerabilidad materno-neonatal, "
        "comparación de modelos M1–M5, explicabilidad SHAP, equidad territorial y reportes TRIPOD+AI. "
        "Comparte núcleo con la interfaz Streamlit."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:4173",
        "http://localhost:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(dashboard.router)
app.include_router(prediction.router)
app.include_router(models.router)
app.include_router(xai.router)
app.include_router(training.router)
app.include_router(reports.router)


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Sistema"])
def health_check() -> HealthResponse:
    db_ok, _, _, _ = check_db_counts()
    df = load_cohort_df()
    models_map = load_trained_models()
    return HealthResponse(
        status="ok",
        service="maternoai-fastapi",
        version="1.0.0",
        db_connected=db_ok,
        dataset_loaded=not df.empty,
        available_models=sorted(models_map.keys()),
    )
