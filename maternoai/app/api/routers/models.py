"""Endpoints de comparación de modelos M1–M5 (métricas, ROC, PR, DCA, Calibración)."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from app.api.schemas import ModelsComparisonResponse
from app.api.services import load_cohort_df, load_db_metrics_df, load_trained_models
from maternoai.config import RANDOM_SEED, TARGET_COLUMN
from maternoai.etl.features import prepare_features
from maternoai.models.metrics import compute_calibration, compute_dca_curve

router = APIRouter(prefix="/api/v1/models", tags=["Comparación de Modelos"])


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> list[dict[str, float]]:
    if len(x) <= max_points:
        idx = np.arange(len(x))
    else:
        idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


@router.get("/comparison", response_model=ModelsComparisonResponse)
def get_models_comparison() -> ModelsComparisonResponse:
    metrics_df = load_db_metrics_df()
    metrics_list = metrics_df.to_dict(orient="records") if not metrics_df.empty else []

    df = load_cohort_df()
    models = load_trained_models()

    roc_curves: dict[str, list[dict[str, float]]] = {}
    pr_curves: dict[str, list[dict[str, float]]] = {}
    dca_curves: dict[str, object] = {"thresholds": [], "treat_all": [], "models": {}}
    calibration_curves: dict[str, list[dict[str, float]]] = {}

    if not df.empty and models:
        X, _ = prepare_features(df)
        y = df[TARGET_COLUMN]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y)
        y_np = y_test.to_numpy()

        thresholds = np.linspace(0.05, 0.50, 35)
        dca_curves["thresholds"] = [round(float(t), 4) for t in thresholds]

        first_probs = None
        for code, mod in models.items():
            probs = mod.predict_proba(X_test)
            if first_probs is None:
                first_probs = probs
            fpr, tpr, _ = roc_curve(y_np, probs)
            roc_curves[code] = _downsample_xy(fpr, tpr)

            prec, rec, _ = precision_recall_curve(y_np, probs)
            pr_curves[code] = _downsample_xy(rec, prec)

            _, nb_mod, nb_all = compute_dca_curve(y_np, probs, thresholds)
            dca_curves["models"][code] = [round(float(v), 5) for v in nb_mod]
            if not dca_curves["treat_all"]:
                dca_curves["treat_all"] = [round(float(v), 5) for v in nb_all]

            pt, pp = compute_calibration(y_np, probs, n_bins=10)
            calibration_curves[code] = [
                {"pred": round(float(a), 4), "obs": round(float(b), 4)} for a, b in zip(pp, pt)
            ]

    return ModelsComparisonResponse(
        metrics=metrics_list,
        roc_curves=roc_curves,
        pr_curves=pr_curves,
        dca_curves=dca_curves,
        calibration_curves=calibration_curves,
    )
