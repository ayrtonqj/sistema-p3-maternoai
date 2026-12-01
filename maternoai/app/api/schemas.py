"""Esquemas Pydantic v2 para los endpoints REST de MaternoAI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    db_connected: bool
    dataset_loaded: bool
    available_models: list[str]


class OverviewResponse(BaseModel):
    db_connected: bool
    total_mothers: int
    total_models: int
    total_experiments: int
    available_models: list[str]
    dataset_rows: int
    is_synthetic: bool


class DashboardKpis(BaseModel):
    total_records: int
    composite_risk_pct: float
    low_birth_weight_pct: float
    preterm_pct: float
    inadequate_cpn_pct: float


class DashboardResponse(BaseModel):
    kpis: DashboardKpis
    age_histogram: list[dict[str, Any]]
    wealth_risk: list[dict[str, Any]]
    birth_weight_by_region: list[dict[str, Any]]
    anemia_preterm: list[dict[str, Any]]
    who_trends: list[dict[str, Any]]


class CpnResponse(BaseModel):
    avg_checks: float
    pct_inadequate: float
    pct_late_start: float
    avg_distance_min: float
    cpn_histogram: list[dict[str, Any]]
    start_week_histogram: list[dict[str, Any]]
    departmental_barriers: list[dict[str, Any]]


class VulnerabilityRequest(BaseModel):
    model_code: str = Field(default="M4", pattern="^M[1-5]$")
    edad_materna: int = Field(default=26, ge=15, le=49)
    area_residencia: Literal["Urbana", "Rural"] = "Urbana"
    region_natural: Literal["Costa", "Sierra", "Selva", "Lima"] = "Costa"
    altitud_msnm: float = Field(default=120.0, ge=0.0, le=5000.0)
    quintil_riqueza: int = Field(default=2, ge=1, le=5)
    educacion_num: int = Field(default=2, ge=0, le=3)
    lengua_originaria: int = Field(default=0, ge=0, le=1)
    tipo_seguro: Literal["SIS", "EsSalud", "Privado", "Ninguno"] = "SIS"
    paridad_previa: int = Field(default=1, ge=0, le=15)
    periodo_intergenesico_meses: int = Field(default=18, ge=0, le=180)
    antecedente_cesarea: int = Field(default=0, ge=0, le=1)
    anemia_gestacional: int = Field(default=1, ge=0, le=2)
    numero_controles_total: int = Field(default=4, ge=0, le=30)
    semana_primer_control: int = Field(default=16, ge=1, le=40)
    distancia_minutos: float = Field(default=45.0, ge=1.0, le=480.0)
    vivienda_servicios_basicos: int = Field(default=1, ge=0, le=1)


class VulnerabilityResponse(BaseModel):
    model_code: str
    probability: float
    probability_pct: float
    risk_level: Literal["low", "moderate", "high"]
    threshold_used: float
    predicted_class: int
    identified_factors: list[dict[str, str]]
    features: dict[str, float | int]


class ModelsComparisonResponse(BaseModel):
    metrics: list[dict[str, Any]]
    roc_curves: dict[str, list[dict[str, float]]]
    pr_curves: dict[str, list[dict[str, float]]]
    dca_curves: dict[str, Any]
    calibration_curves: dict[str, list[dict[str, float]]]


class XaiGlobalResponse(BaseModel):
    model_code: str
    features: list[dict[str, Any]]


class XaiLocalRequest(BaseModel):
    model_code: Literal["M1", "M2", "M3"] = "M3"
    numero_controles_total: int = Field(default=3, ge=0, le=30)
    area_residencia: Literal["Rural", "Urbana"] = "Rural"
    anemia_gestacional: int = Field(default=1, ge=0, le=2)
    semana_primer_control: int = Field(default=18, ge=1, le=40)
    distancia_minutos: float = Field(default=75.0, ge=1.0, le=480.0)
    quintil_riqueza: int = Field(default=1, ge=1, le=5)
    edad_materna: int = Field(default=24, ge=15, le=49)


class XaiLocalResponse(BaseModel):
    model_code: str
    base_value: float
    predicted_risk: float
    contributions: list[dict[str, Any]]


class TerritorialResponse(BaseModel):
    departmental_summary: list[dict[str, Any]]
    fairness_model_code: str
    fairness_rural_urban: dict[str, Any] | None
    fairness_regional: list[dict[str, Any]]


class TrainingStartRequest(BaseModel):
    selected_models: list[Literal["M1", "M2", "M3", "M4", "M5"]] = Field(default_factory=lambda: ["M1", "M2", "M3", "M4", "M5"])
    target_col: Literal["riesgo_compuesto", "bajo_peso_nacer", "parto_pretermino", "control_inadecuado"] = "riesgo_compuesto"
    group_col: str | None = "departamento"
    cv_folds: int = Field(default=5, ge=3, le=10)
    use_optuna: bool = True
    n_trials: int = Field(default=15, ge=3, le=80)
    timeout_seconds: int = Field(default=300, ge=30, le=3600)
    use_nested_cv: bool = False
    imbalance_strategy: Literal["class_weight", "none", "smotenc"] = "class_weight"
    calibration_method: Literal["isotonic", "sigmoid", "none"] = "isotonic"
    threshold_criterion: Literal["f2", "youden", "min_recall"] = "f2"
    seed: int = Field(default=42, ge=1, le=99999)


class TrainingJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "cancelled", "failed"]
    progress: float
    message: str
    live_trials: list[dict[str, Any]]
    result: dict[str, Any] | None = None
    error: str | None = None
