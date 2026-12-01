"""Servicios compartidos, caché en memoria y gestor de trabajos asíncronos para FastAPI."""

from __future__ import annotations

import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

# Asegurar acceso al paquete core maternoai/src
_API_DIR = Path(__file__).resolve().parent
_MATERNOAI_ROOT = _API_DIR.parent.parent
_SRC_DIR = _MATERNOAI_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from maternoai.config import ARTIFACTS_DIR, FEATURE_COLUMNS, PROCESSED_DATA_DIR, RANDOM_SEED
from maternoai.db.connection import engine
from maternoai.etl.features import prepare_features
from maternoai.models.base import BaseModel
from maternoai.models.training_orchestrator import run_modular_training
from maternoai.xai.shap_explainer import MaternoShapExplainer

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}
_EXPLAINER_CACHE: dict[str, MaternoShapExplainer] = {}
_GLOBAL_SHAP_CACHE: dict[str, list[dict[str, Any]]] = {}


def clear_model_caches() -> None:
    """Invalida la caché de artefactos y explainers (usado tras promover un experimento)."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
        _EXPLAINER_CACHE.clear()
        _GLOBAL_SHAP_CACHE.clear()


def load_cohort_df() -> pd.DataFrame:
    """Carga la cohorte procesada desde train.parquet o desde PostgreSQL/SQLite."""
    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    with engine.connect() as conn:
        query = """
        SELECT m.*, g.paridad_previa, g.anemia_gestacional, c.numero_controles_total, c.control_inadecuado,
               c.semana_primer_control, c.inicio_tardio, c.distancia_minutos,
               n.peso_gramos, n.bajo_peso_nacer, n.parto_pretermino, n.riesgo_compuesto
        FROM mujeres_anonimizadas m
        JOIN gestaciones g ON m.id_madre = g.id_madre
        JOIN controles_prenatales c ON g.id_gestacion = c.id_gestacion
        JOIN nacimientos n ON g.id_gestacion = n.id_gestacion
        """
        return pd.read_sql(query, conn)


def load_trained_models() -> dict[str, Any]:
    """Carga y cachea los modelos m1..m5 desde models/artifacts."""
    with _CACHE_LOCK:
        if _MODEL_CACHE:
            return dict(_MODEL_CACHE)
        loaded: dict[str, Any] = {}
        for code in ["m1", "m2", "m3", "m4", "m5"]:
            path = ARTIFACTS_DIR / f"{code}_model.joblib"
            if path.exists():
                try:
                    loaded[code.upper()] = BaseModel.load(path)
                except Exception:
                    continue
        _MODEL_CACHE.update(loaded)
        return dict(_MODEL_CACHE)


def get_shap_explainer(model_code: str) -> MaternoShapExplainer | None:
    """Obtiene o construye el explainer SHAP para M1, M2 o M3."""
    code = model_code.upper()
    with _CACHE_LOCK:
        if code in _EXPLAINER_CACHE:
            return _EXPLAINER_CACHE[code]

    models = load_trained_models()
    model = models.get(code)
    if model is None:
        return None

    df = load_cohort_df()
    if not df.empty:
        X, _ = prepare_features(df)
        bg = X.sample(min(40, len(X)), random_state=RANDOM_SEED)
    else:
        bg = pd.DataFrame(np.zeros((30, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)

    explainer = MaternoShapExplainer(model, bg)
    with _CACHE_LOCK:
        _EXPLAINER_CACHE[code] = explainer
    return explainer


def get_global_shap_cached(model_code: str) -> list[dict[str, Any]] | None:
    """Calcula y cachea el Top 12 de importancia global |SHAP| para evitar recálculo lento."""
    code = model_code.upper()
    with _CACHE_LOCK:
        if code in _GLOBAL_SHAP_CACHE:
            return list(_GLOBAL_SHAP_CACHE[code])

    explainer = get_shap_explainer(code)
    if explainer is None:
        return None

    df = load_cohort_df()
    if df.empty:
        return []

    X, _ = prepare_features(df)
    imp_df = explainer.explain_global(X.sample(min(60, len(X)), random_state=RANDOM_SEED))
    rows = [
        {"feature": str(r["feature"]), "mean_abs_shap": round(float(r["mean_abs_shap"]), 5)}
        for _, r in imp_df.head(12).iterrows()
    ]
    with _CACHE_LOCK:
        _GLOBAL_SHAP_CACHE[code] = rows
    return list(rows)


def load_db_metrics_df() -> pd.DataFrame:
    """Lee las métricas registradas en base de datos ordenadas por ROC-AUC."""
    try:
        with engine.connect() as conn:
            query = """
            SELECT m.codigo, m.nombre, m.tipo, m.algoritmo,
                   met.roc_auc, met.pr_auc, met.sensibilidad, met.especificidad,
                   met.f1_score, met.brier_score, met.balanced_accuracy,
                   met.disparity_ratio_rural_urbano, met.delong_p_value, met.mcnemar_p_value
            FROM metricas met
            JOIN modelos m ON met.modelo_id = m.id_modelo
            ORDER BY met.roc_auc DESC
            """
            return pd.read_sql(query, conn)
    except Exception:
        return pd.DataFrame()


def check_db_counts() -> tuple[bool, int, int, int]:
    """Retorna (db_connected, total_mothers, total_models, total_experiments)."""
    try:
        with engine.connect() as conn:
            madres = conn.execute(text("SELECT COUNT(*) FROM mujeres_anonimizadas")).scalar() or 0
            modelos = conn.execute(text("SELECT COUNT(*) FROM modelos")).scalar() or 0
            exps = conn.execute(text("SELECT COUNT(*) FROM experimentos")).scalar() or 0
        return True, int(madres), int(modelos), int(exps)
    except Exception:
        return False, 0, 0, 0


class TrainingJobManager:
    """Gestor en memoria de trabajos de entrenamiento en segundo plano con cancelación cooperativa."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def start_job(self, params: dict[str, Any]) -> str:
        job_id = f"JOB-{uuid.uuid4().hex[:10].upper()}"
        cancel_event = threading.Event()
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress": 0.0,
                "message": "Inicializando pipeline de entrenamiento...",
                "live_trials": [],
                "result": None,
                "error": None,
            }
            self._cancel_events[job_id] = cancel_event

        thread = threading.Thread(
            target=self._run_worker,
            args=(job_id, params, cancel_event),
            daemon=True,
        )
        thread.start()
        return job_id

    def _run_worker(self, job_id: str, params: dict[str, Any], cancel_event: threading.Event) -> None:
        with self._lock:
            self._jobs[job_id]["status"] = "running"

        def on_status(msg: str, frac: float, payload: dict[str, Any] | None) -> None:
            with self._lock:
                job = self._jobs[job_id]
                job["progress"] = round(min(max(float(frac), 0.0), 1.0), 4)
                job["message"] = msg
                if payload:
                    job["live_trials"].append(payload)

        try:
            output = run_modular_training(
                selected_models=params["selected_models"],
                target_col=params["target_col"],
                dataset_path=PROCESSED_DATA_DIR / "train.parquet",
                group_col=None if params.get("group_col") in {None, "", "Ninguna"} else params["group_col"],
                cv_folds=params["cv_folds"],
                use_optuna=params["use_optuna"],
                n_trials=params["n_trials"],
                timeout_seconds=params["timeout_seconds"],
                use_nested_cv=params["use_nested_cv"],
                imbalance_strategy=params["imbalance_strategy"],
                calibration_method=params["calibration_method"],
                threshold_criterion=params["threshold_criterion"],
                seed=params["seed"],
                cancel_event=cancel_event,
                status_callback=on_status,
            )

            # Convertir arrays/dataframes en estructuras JSON-serializables
            metrics_records = output["metrics_df"].to_dict(orient="records") if not output["metrics_df"].empty else []
            regional_fairness = {
                k: df_reg.to_dict(orient="records")
                for k, df_reg in output.get("regional_fairness", {}).items()
            }
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "cancelled" if output.get("cancelled") else "completed"
                job["progress"] = 1.0
                job["result"] = {
                    "experiment_id": output["experiment_id"],
                    "cancelled": output["cancelled"],
                    "champion_code": output["champion_code"],
                    "metrics": metrics_records,
                    "histories": output["histories"],
                    "nested_reports": output["nested_reports"],
                    "regional_fairness": regional_fairness,
                    "manifest": output["manifest"],
                }
        except Exception as exc:
            with self._lock:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = str(exc)
                self._jobs[job_id]["message"] = f"Error: {exc}"

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                return False
            ev.set()
            self._jobs[job_id]["message"] = "Señal de cancelación enviada..."
            return True


job_manager = TrainingJobManager()
