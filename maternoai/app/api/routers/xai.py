"""Endpoints de explicabilidad SHAP global y local."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.api.schemas import XaiGlobalResponse, XaiLocalRequest, XaiLocalResponse
from app.api.services import get_global_shap_cached, get_shap_explainer
from maternoai.config import FEATURE_COLUMNS

router = APIRouter(prefix="/api/v1/xai", tags=["Explicabilidad SHAP"])


@router.get("/global", response_model=XaiGlobalResponse)
def get_xai_global(model_code: str = Query(default="M3")) -> XaiGlobalResponse:
    code = model_code.upper()
    rows = get_global_shap_cached(code)
    if rows is None:
        raise HTTPException(status_code=404, detail=f"Modelo entrenado {code} no encontrado.")
    if not rows:
        raise HTTPException(status_code=404, detail="No hay cohorte procesada disponible.")
    return XaiGlobalResponse(model_code=code, features=rows)


@router.post("/local", response_model=XaiLocalResponse)
def post_xai_local(payload: XaiLocalRequest) -> XaiLocalResponse:
    explainer = get_shap_explainer(payload.model_code)
    if explainer is None:
        raise HTTPException(status_code=404, detail=f"Modelo entrenado {payload.model_code} no encontrado.")

    rec: dict[str, float | int] = {f: 0 for f in FEATURE_COLUMNS}
    rec["edad_materna"] = payload.edad_materna
    rec["area_residencia_rural"] = 1 if payload.area_residencia == "Rural" else 0
    rec["quintil_riqueza"] = payload.quintil_riqueza
    rec["anemia_gestacional"] = payload.anemia_gestacional
    rec["numero_controles_total"] = payload.numero_controles_total
    rec["semana_primer_control"] = payload.semana_primer_control
    rec["inicio_tardio"] = 1 if payload.semana_primer_control > 14 else 0
    rec["distancia_minutos"] = payload.distancia_minutos

    df_local = pd.DataFrame([rec])[FEATURE_COLUMNS]
    local_exp = explainer.explain_local(df_local)
    return XaiLocalResponse(
        model_code=payload.model_code,
        base_value=float(local_exp["base_value"]),
        predicted_risk=float(local_exp["predicted_risk"]),
        contributions=[
            {
                "feature": str(c["feature"]),
                "value": float(c["value"]),
                "shap_value": float(c["shap_value"]),
                "direction": str(c["direction"]),
            }
            for c in local_exp["contributions"]
        ],
    )
