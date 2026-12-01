"""Endpoints de Overview, Dashboard Epidemiológico, Controles Prenatales y Equidad Territorial."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from sklearn.model_selection import train_test_split

from app.api.schemas import CpnResponse, DashboardKpis, DashboardResponse, OverviewResponse, TerritorialResponse
from app.api.services import check_db_counts, load_cohort_df, load_trained_models
from maternoai.config import RANDOM_SEED, TARGET_COLUMN
from maternoai.etl.features import prepare_features
from maternoai.models.fairness import evaluate_fairness_rural_urban, evaluate_regional_fairness

router = APIRouter(prefix="/api/v1", tags=["Dashboard & Vigilancia"])


def _build_histogram(series: pd.Series, group_series: pd.Series, bins: int = 20) -> list[dict]:
    if series.empty:
        return []
    counts, edges = np.histogram(series.dropna().to_numpy(dtype=float), bins=bins)
    rows = []
    for i in range(len(counts)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (series >= lo) & (series <= hi if i == len(counts) - 1 else series < hi)
        urb = int(((group_series == "Urbana") & mask).sum())
        rur = int(((group_series == "Rural") & mask).sum())
        rows.append({
            "bin": f"{lo:.0f}-{hi:.0f}",
            "bin_mid": round((lo + hi) / 2.0, 1),
            "Urbana": urb,
            "Rural": rur,
            "total": int(counts[i]),
        })
    return rows


@router.get("/overview", response_model=OverviewResponse)
def get_overview() -> OverviewResponse:
    db_ok, total_mothers, total_models, total_exps = check_db_counts()
    df = load_cohort_df()
    models = load_trained_models()
    is_synth = bool(df["es_sintetico"].iloc[0]) if (not df.empty and "es_sintetico" in df.columns) else True
    return OverviewResponse(
        db_connected=db_ok,
        total_mothers=total_mothers,
        total_models=total_models,
        total_experiments=total_exps,
        available_models=sorted(models.keys()),
        dataset_rows=len(df),
        is_synthetic=is_synth,
    )


@router.get("/dashboard", response_model=DashboardResponse)
def get_dashboard(
    regions: list[str] | None = Query(default=None),
    areas: list[str] | None = Query(default=None),
) -> DashboardResponse:
    df = load_cohort_df()
    if df.empty:
        return DashboardResponse(
            kpis=DashboardKpis(
                total_records=0,
                composite_risk_pct=0.0,
                low_birth_weight_pct=0.0,
                preterm_pct=0.0,
                inadequate_cpn_pct=0.0,
            ),
            age_histogram=[],
            wealth_risk=[],
            birth_weight_by_region=[],
            anemia_preterm=[],
            who_trends=[],
        )

    reg_filter = regions or ["Costa", "Sierra", "Selva", "Lima"]
    area_filter = areas or ["Urbana", "Rural"]
    df_f = df[df["region_natural"].isin(reg_filter) & df["area_residencia"].isin(area_filter)].copy()

    if df_f.empty:
        kpis = DashboardKpis(
            total_records=0,
            composite_risk_pct=0.0,
            low_birth_weight_pct=0.0,
            preterm_pct=0.0,
            inadequate_cpn_pct=0.0,
        )
        return DashboardResponse(
            kpis=kpis,
            age_histogram=[],
            wealth_risk=[],
            birth_weight_by_region=[],
            anemia_preterm=[],
            who_trends=[],
        )

    kpis = DashboardKpis(
        total_records=int(len(df_f)),
        composite_risk_pct=round(float(df_f["riesgo_compuesto"].mean() * 100), 2),
        low_birth_weight_pct=round(float(df_f["bajo_peso_nacer"].mean() * 100), 2),
        preterm_pct=round(float(df_f["parto_pretermino"].mean() * 100), 2),
        inadequate_cpn_pct=round(float(df_f["control_inadecuado"].mean() * 100), 2),
    )

    age_hist = _build_histogram(df_f["edad_materna"], df_f["area_residencia"], bins=17)

    df_q = df_f.groupby("quintil_riqueza")["riesgo_compuesto"].mean().reset_index().sort_values("quintil_riqueza")
    wealth_risk = [
        {"quintile": f"Q{int(r['quintil_riqueza'])}", "risk_pct": round(float(r["riesgo_compuesto"] * 100), 2)}
        for _, r in df_q.iterrows()
    ]

    bw_stats = []
    for (reg, ar), grp in df_f.groupby(["region_natural", "area_residencia"]):
        s = grp["peso_gramos"].dropna()
        if not s.empty:
            bw_stats.append({
                "region": str(reg),
                "area": str(ar),
                "mean_g": round(float(s.mean()), 1),
                "median_g": round(float(s.median()), 1),
                "q1_g": round(float(s.quantile(0.25)), 1),
                "q3_g": round(float(s.quantile(0.75)), 1),
            })

    anemia_map = {0: "Normal", 1: "Leve", 2: "Moderada-Severa"}
    df_f["anemia_label"] = df_f["anemia_gestacional"].map(anemia_map).fillna("Normal")
    df_an = df_f.groupby("anemia_label")["parto_pretermino"].mean().reset_index()
    anemia_preterm = [
        {"anemia": str(r["anemia_label"]), "preterm_pct": round(float(r["parto_pretermino"] * 100), 2)}
        for _, r in df_an.iterrows()
    ]

    who_trends = [
        {"year": 2000, "mmr_per_100k": 140, "institutional_birth_pct": 58.0},
        {"year": 2005, "mmr_per_100k": 115, "institutional_birth_pct": 71.2},
        {"year": 2010, "mmr_per_100k": 88, "institutional_birth_pct": 82.5},
        {"year": 2015, "mmr_per_100k": 72, "institutional_birth_pct": 90.8},
        {"year": 2018, "mmr_per_100k": 68, "institutional_birth_pct": 93.5},
        {"year": 2020, "mmr_per_100k": 86, "institutional_birth_pct": 92.1},
        {"year": 2022, "mmr_per_100k": 75, "institutional_birth_pct": 94.6},
        {"year": 2023, "mmr_per_100k": 69, "institutional_birth_pct": 95.2},
    ]

    return DashboardResponse(
        kpis=kpis,
        age_histogram=age_hist,
        wealth_risk=wealth_risk,
        birth_weight_by_region=bw_stats,
        anemia_preterm=anemia_preterm,
        who_trends=who_trends,
    )


@router.get("/cpn", response_model=CpnResponse)
def get_cpn_analysis() -> CpnResponse:
    df = load_cohort_df()
    if df.empty:
        return CpnResponse(
            avg_checks=0.0,
            pct_inadequate=0.0,
            pct_late_start=0.0,
            avg_distance_min=0.0,
            cpn_histogram=[],
            start_week_histogram=[],
            departmental_barriers=[],
        )

    cpn_hist = _build_histogram(df["numero_controles_total"], df["area_residencia"], bins=15)
    start_hist = _build_histogram(df["semana_primer_control"], df["area_residencia"], bins=15)

    depto_group = (
        df.groupby(["departamento", "region_natural"])
        .agg(
            distancia_media=("distancia_minutos", "mean"),
            pct_inadecuado=("control_inadecuado", lambda x: float(x.mean() * 100)),
            pct_rural=("area_residencia_rural", lambda x: float(x.mean() * 100)),
            total=("id_madre", "count"),
        )
        .reset_index()
    )
    barriers = [
        {
            "departamento": str(r["departamento"]),
            "region_natural": str(r["region_natural"]),
            "distancia_media": round(float(r["distancia_media"]), 1),
            "pct_inadecuado": round(float(r["pct_inadecuado"]), 2),
            "pct_rural": round(float(r["pct_rural"]), 2),
            "total": int(r["total"]),
        }
        for _, r in depto_group.iterrows()
    ]

    return CpnResponse(
        avg_checks=round(float(df["numero_controles_total"].mean()), 2),
        pct_inadequate=round(float(df["control_inadecuado"].mean() * 100), 2),
        pct_late_start=round(float(df["inicio_tardio"].mean() * 100), 2),
        avg_distance_min=round(float(df["distancia_minutos"].mean()), 1),
        cpn_histogram=cpn_hist,
        start_week_histogram=start_hist,
        departmental_barriers=barriers,
    )


@router.get("/territorial", response_model=TerritorialResponse)
def get_territorial_fairness(model_code: str = Query(default="M4")) -> TerritorialResponse:
    df = load_cohort_df()
    if df.empty:
        return TerritorialResponse(
            departmental_summary=[],
            fairness_model_code=model_code,
            fairness_rural_urban=None,
            fairness_regional=[],
        )

    df_depto = (
        df.groupby("departamento")
        .agg(
            region_natural=("region_natural", lambda s: s.mode().iloc[0]),
            n_mujeres=("id_madre", "count"),
            pct_riesgo=("riesgo_compuesto", lambda x: round(float(x.mean() * 100), 2)),
            pct_bajo_peso=("bajo_peso_nacer", lambda x: round(float(x.mean() * 100), 2)),
            pct_pretermino=("parto_pretermino", lambda x: round(float(x.mean() * 100), 2)),
            pct_cpn_inadecuado=("control_inadecuado", lambda x: round(float(x.mean() * 100), 2)),
            pct_rural=("area_residencia_rural", lambda x: round(float(x.mean() * 100), 2)),
            altitud_media=("altitud_msnm", lambda x: round(float(x.mean()), 1)),
        )
        .reset_index()
        .sort_values(by="pct_riesgo", ascending=False)
    )

    models = load_trained_models()
    chosen_code = model_code.upper()
    if chosen_code not in models and models:
        chosen_code = "M4" if "M4" in models else sorted(models.keys())[0]

    fairness_ru = None
    fairness_reg = []
    if chosen_code in models:
        mod = models[chosen_code]
        X, _ = prepare_features(df)
        y = df[TARGET_COLUMN]
        _, X_test, _, y_test, _, idx_test = train_test_split(
            X, y, df.index, test_size=0.15, random_state=RANDOM_SEED, stratify=y
        )
        probs = mod.predict_proba(X_test)
        thr = float(getattr(mod, "threshold", 0.50))
        fairness_ru = evaluate_fairness_rural_urban(
            y_test.to_numpy(),
            probs,
            X_test["area_residencia_rural"].to_numpy(),
            threshold=thr,
        )
        reg_df = evaluate_regional_fairness(df.loc[idx_test], y_test.to_numpy(), probs)
        fairness_reg = reg_df.to_dict(orient="records") if not reg_df.empty else []

    return TerritorialResponse(
        departmental_summary=df_depto.to_dict(orient="records"),
        fairness_model_code=chosen_code,
        fairness_rural_urban=fairness_ru,
        fairness_regional=fairness_reg,
    )
