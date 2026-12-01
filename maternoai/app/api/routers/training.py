"""Endpoints para orquestar entrenamiento modular (Optuna, Nested CV, promoción)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.api.schemas import TrainingJobStatus, TrainingStartRequest
from app.api.services import clear_model_caches, job_manager, load_cohort_df
from maternoai.config import PROCESSED_DATA_DIR, TARGET_COLUMN
from maternoai.etl.preprocessing import compute_file_sha256, get_leakage_free_features, summarize_missingness
from maternoai.models.training_orchestrator import list_recorded_experiments, promote_experiment_to_production

router = APIRouter(prefix="/api/v1/training", tags=["Entrenamiento & Optuna"])


@router.get("/dataset-info")
def get_training_dataset_info(target_col: str = TARGET_COLUMN) -> dict:
    data_path = PROCESSED_DATA_DIR / "train.parquet"
    if not data_path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset no encontrado: {data_path}")

    df = load_cohort_df()
    sha = compute_file_sha256(data_path)
    valid_feats, excluded_feats = get_leakage_free_features(list(df.columns), target_col)
    miss_df = summarize_missingness(df, valid_feats)
    is_synth = bool(df["es_sintetico"].iloc[0]) if "es_sintetico" in df.columns else True

    return {
        "n_rows": len(df),
        "is_synthetic": is_synth,
        "primary_prevalence_pct": round(float(df[target_col].mean() * 100), 2) if target_col in df.columns else None,
        "dataset_sha256_short": sha[:12],
        "valid_features": valid_feats,
        "excluded_leakage_features": excluded_feats,
        "missingness": miss_df.to_dict(orient="records") if not miss_df.empty else [],
    }


@router.post("/start", response_model=TrainingJobStatus)
def start_training(payload: TrainingStartRequest) -> TrainingJobStatus:
    if not payload.selected_models:
        raise HTTPException(status_code=400, detail="Debe seleccionar al menos un modelo (M1-M5).")
    job_id = job_manager.start_job(payload.model_dump())
    job = job_manager.get_job(job_id)
    assert job is not None
    return TrainingJobStatus(**job)


@router.get("/jobs/{job_id}", response_model=TrainingJobStatus)
def get_training_job_status(job_id: str) -> TrainingJobStatus:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} no encontrado.")
    return TrainingJobStatus(**job)


@router.post("/jobs/{job_id}/cancel")
def cancel_training_job(job_id: str) -> dict:
    ok = job_manager.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Job {job_id} no encontrado.")
    return {"job_id": job_id, "cancel_requested": True}


@router.get("/experiments")
def get_recorded_experiments() -> dict:
    manifests = list_recorded_experiments()
    return {"experiments": manifests}


@router.post("/experiments/{exp_id}/promote")
def promote_experiment(exp_id: str) -> dict:
    try:
        promoted = promote_experiment_to_production(exp_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    clear_model_caches()
    return {"experiment_id": exp_id, "promoted_artifacts": promoted}
