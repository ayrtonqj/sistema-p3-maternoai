"""Endpoints de predicción individual de vulnerabilidad materno-neonatal."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter

from app.api.schemas import VulnerabilityRequest, VulnerabilityResponse
from app.api.services import load_trained_models
from maternoai.config import FEATURE_COLUMNS

router = APIRouter(prefix="/api/v1/predict", tags=["Predicción Clínica"])


@router.get("/models")
def list_available_prediction_models() -> dict:
    models = load_trained_models()
    return {
        "available_models": sorted(models.keys()),
        "default_model": "M4" if "M4" in models else (sorted(models.keys())[0] if models else "M4"),
    }


@router.post("", response_model=VulnerabilityResponse)
def predict_vulnerability(payload: VulnerabilityRequest) -> VulnerabilityResponse:
    models = load_trained_models()
    is_rural = 1 if payload.area_residencia == "Rural" else 0
    inter_corto = 1 if (payload.paridad_previa > 0 and payload.periodo_intergenesico_meses < 24) else 0
    inicio_tardio = 1 if payload.semana_primer_control > 14 else 0

    record: dict[str, float | int] = {
        "edad_materna": payload.edad_materna,
        "area_residencia_rural": is_rural,
        "altitud_msnm": payload.altitud_msnm,
        "quintil_riqueza": payload.quintil_riqueza,
        "educacion_num": payload.educacion_num,
        "lengua_originaria": payload.lengua_originaria,
        "paridad_previa": payload.paridad_previa,
        "periodo_intergenesico_meses": payload.periodo_intergenesico_meses,
        "periodo_intergenesico_corto": inter_corto,
        "antecedente_cesarea": payload.antecedente_cesarea,
        "anemia_gestacional": payload.anemia_gestacional,
        "numero_controles_total": payload.numero_controles_total,
        "semana_primer_control": payload.semana_primer_control,
        "inicio_tardio": inicio_tardio,
        "distancia_minutos": payload.distancia_minutos,
        "vivienda_servicios_basicos": payload.vivienda_servicios_basicos,
        "region_Costa": 1 if payload.region_natural == "Costa" else 0,
        "region_Sierra": 1 if payload.region_natural == "Sierra" else 0,
        "region_Selva": 1 if payload.region_natural == "Selva" else 0,
        "region_Lima": 1 if payload.region_natural == "Lima" else 0,
        "seguro_SIS": 1 if payload.tipo_seguro == "SIS" else 0,
        "seguro_EsSalud": 1 if payload.tipo_seguro == "EsSalud" else 0,
        "seguro_Privado": 1 if payload.tipo_seguro == "Privado" else 0,
        "seguro_Ninguno": 1 if payload.tipo_seguro == "Ninguno" else 0,
    }

    df_sample = pd.DataFrame([record])[FEATURE_COLUMNS]
    model_code = payload.model_code.upper()
    if model_code in models:
        model = models[model_code]
        prob = float(model.predict_proba(df_sample)[0])
        threshold = float(getattr(model, "threshold", 0.50))
    else:
        prob = 0.28
        threshold = 0.50

    if prob < 0.15:
        risk_level = "low"
    elif prob <= 0.35:
        risk_level = "moderate"
    else:
        risk_level = "high"

    factors: list[dict[str, str]] = []
    if payload.numero_controles_total < 6:
        factors.append({"severity": "high", "label": "CPN insuficiente (< 6 controles)"})
    if payload.semana_primer_control > 14:
        factors.append({"severity": "high", "label": "Captación prenatal tardía (> 14 semanas)"})
    if payload.anemia_gestacional >= 1:
        sev = "Leve" if payload.anemia_gestacional == 1 else "Moderada-Severa"
        factors.append({"severity": "high", "label": f"Anemia gestacional ({sev})"})
    if is_rural == 1:
        factors.append({"severity": "medium", "label": "Residencia en área rural (disparidad territorial)"})
    if payload.distancia_minutos > 60:
        factors.append({"severity": "medium", "label": f"Tiempo de traslado prolongado ({payload.distancia_minutos:.0f} min)"})
    if inter_corto == 1:
        factors.append({"severity": "medium", "label": "Periodo intergenésico corto (< 24 meses)"})
    if payload.vivienda_servicios_basicos == 0:
        factors.append({"severity": "medium", "label": "Déficit de servicios básicos en vivienda"})

    return VulnerabilityResponse(
        model_code=model_code,
        probability=round(prob, 4),
        probability_pct=round(prob * 100.0, 2),
        risk_level=risk_level,
        threshold_used=round(threshold, 4),
        predicted_class=int(prob >= threshold),
        identified_factors=factors,
        features=record,
    )
