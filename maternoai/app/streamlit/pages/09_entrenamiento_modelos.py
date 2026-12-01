"""
09 Entrenamiento y Optimización de Modelos - MaternoAI (INV-03)
Módulo interactivo de entrenamiento con prevención de fuga de información, Optuna TPE,
validación cruzada por conglomerados/grupos, calibración post-hoc y trazabilidad TRIPOD+AI.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import PROCESSED_DATA_DIR, RANDOM_SEED, TARGET_COLUMN
from maternoai.etl.preprocessing import (
    compute_file_sha256,
    get_leakage_free_features,
    summarize_missingness,
)
from maternoai.models.metrics import compute_calibration, compute_dca_curve
from maternoai.models.training_orchestrator import (
    list_recorded_experiments,
    promote_experiment_to_production,
    run_modular_training,
)
from maternoai.ui.i18n import t
from maternoai.ui.theme import apply_plotly_theme, setup_page_ui

st.set_page_config(page_title="Entrenamiento IA - MaternoAI", page_icon="⚙️", layout="wide")
setup_page_ui()

st.title(t("train_title"))
st.markdown(t("train_desc"))
st.warning(
    "Gobernanza clínica (TRIPOD+AI / PROBAST+AI): Los modelos entrenados generan estratificación de riesgo "
    "poblacional y apoyo a la investigación; no sustituyen el criterio clínico ni constituyen diagnóstico autónomo "
    "sin validación externa multicéntrica y evaluación prospectiva."
)

if "train_cancel_event" not in st.session_state:
    st.session_state.train_cancel_event = threading.Event()
if "last_training_output" not in st.session_state:
    st.session_state.last_training_output = None
if "is_training" not in st.session_state:
    st.session_state.is_training = False

data_path = PROCESSED_DATA_DIR / "train.parquet"
if not data_path.exists():
    st.error(f"No se encontró el dataset procesado en `{data_path}`.")
    st.stop()


@st.cache_data(ttl=120)
def load_dataset_summary(path_str: str) -> tuple[pd.DataFrame, str]:
    path = Path(path_str)
    df_loaded = pd.read_parquet(path)
    sha = compute_file_sha256(path)
    return df_loaded, sha


df_preview, dataset_sha = load_dataset_summary(str(data_path))
is_synth = bool(df_preview["es_sintetico"].iloc[0]) if "es_sintetico" in df_preview.columns else True

k1, k2, k3, k4 = st.columns(4)
k1.metric("Registros disponibles", f"{len(df_preview):,}")
k2.metric("Origen de cohorte", "SINTÉTICO" if is_synth else "ENDES OFICIAL")
k3.metric("Prevalencia primaria", f"{df_preview[TARGET_COLUMN].mean() * 100:.2f}%" if TARGET_COLUMN in df_preview.columns else "N/A")
k4.metric("Hash SHA-256", dataset_sha[:12])

with st.expander("1. Configuración del Problema, Reproducibilidad y Control de Fuga", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        target_options = [c for c in [TARGET_COLUMN, "bajo_peso_nacer", "parto_pretermino", "control_inadecuado"] if c in df_preview.columns]
        target_col = st.selectbox("Variable Objetivo (Desenlace)", target_options, index=0)
        seed = st.number_input("Semilla Aleatoria (Reproducibilidad)", min_value=1, max_value=99999, value=RANDOM_SEED)
    with c2:
        selected_models = st.multiselect(
            "Arquitecturas a Entrenar (M1–M5)",
            options=["M1", "M2", "M3", "M4", "M5"],
            default=["M1", "M2", "M3", "M4", "M5"],
        )
        group_options = [c for c in ["departamento", "region_natural"] if c in df_preview.columns] + ["Ninguna"]
        group_col = st.selectbox("Agrupación en Validación Cruzada", group_options, index=0)
    with c3:
        cv_folds = st.slider("Pliegues de Validación Cruzada (K)", min_value=3, max_value=10, value=5)
        use_nested_cv = st.checkbox("Validación Cruzada Anidada (Nested CV)", value=False)

    c4, c5, c6 = st.columns(3)
    with c4:
        use_optuna = st.checkbox("Optimización de Hiperparámetros (Optuna TPE)", value=True)
        n_trials = st.slider("Iteraciones Optuna por modelo", min_value=5, max_value=80, value=15, disabled=not use_optuna)
    with c5:
        imbalance_strategy = st.selectbox("Tratamiento de Desbalance", ["class_weight", "none", "smotenc"])
        calibration_method = st.selectbox("Calibración Probabilística Post-hoc", ["isotonic", "sigmoid", "none"])
    with c6:
        threshold_criterion = st.selectbox("Criterio de Umbral Operativo", ["f2", "youden", "min_recall"])
        timeout_seconds = st.number_input("Timeout por modelo (s)", min_value=30, max_value=3600, value=300)

    valid_feats, leaked_feats = get_leakage_free_features(list(df_preview.columns), target_col)
    st.caption(f"Predictores habilitados ({len(valid_feats)}): {', '.join(valid_feats)}")
    if leaked_feats:
        st.info(f"Control automático anti-fuga: variables excluidas para `{target_col}` -> {', '.join(leaked_feats)}")

    miss_df = summarize_missingness(df_preview, valid_feats)
    if not miss_df.empty:
        st.caption("Valores faltantes detectados (imputados estrictamente por pliegue dentro del Pipeline):")
        st.dataframe(miss_df, use_container_width=True, hide_index=True)

col_start, col_stop, col_reset = st.columns(3)
start_clicked = col_start.button("▶ Iniciar Entrenamiento", type="primary", use_container_width=True, disabled=st.session_state.is_training)
stop_clicked = col_stop.button("⏹ Detener Entrenamiento", use_container_width=True)
reset_clicked = col_reset.button("🔄 Reiniciar Estado", use_container_width=True)

if stop_clicked:
    st.session_state.train_cancel_event.set()
    st.warning("Señal de detención enviada; el entrenamiento se detendrá al finalizar el trial o pliegue en curso.")

if reset_clicked:
    st.session_state.train_cancel_event.clear()
    st.session_state.last_training_output = None
    st.session_state.is_training = False
    st.rerun()

if start_clicked:
    if not selected_models:
        st.error("Debe seleccionar al menos un modelo (M1–M5).")
    else:
        st.session_state.train_cancel_event.clear()
        st.session_state.is_training = True
        progress_bar = st.progress(0.0)
        status_placeholder = st.empty()
        live_chart_placeholder = st.empty()
        live_trials: list[dict] = []

        def on_status(msg: str, frac: float, payload: dict | None):
            progress_bar.progress(min(max(float(frac), 0.0), 1.0))
            status_placeholder.markdown(f"**Estado actual:** {msg}")
            if payload:
                live_trials.append(payload)
                if len(live_trials) >= 2:
                    df_live = pd.DataFrame(live_trials)
                    fig_live = px.line(
                        df_live,
                        x="trial",
                        y="pr_auc_mean",
                        color="model",
                        markers=True,
                        title="Progreso en vivo: PR-AUC promedio en Validación Cruzada",
                    )
                    apply_plotly_theme(fig_live)
                    live_chart_placeholder.plotly_chart(fig_live, use_container_width=True)

        try:
            with st.spinner("Ejecutando entrenamiento reproducible, calibración y evaluación..."):
                output = run_modular_training(
                    selected_models=selected_models,
                    target_col=target_col,
                    dataset_path=data_path,
                    group_col=None if group_col == "Ninguna" else group_col,
                    cv_folds=int(cv_folds),
                    use_optuna=use_optuna,
                    n_trials=int(n_trials),
                    timeout_seconds=int(timeout_seconds),
                    use_nested_cv=use_nested_cv,
                    imbalance_strategy=imbalance_strategy,
                    calibration_method=calibration_method,
                    threshold_criterion=threshold_criterion,
                    seed=int(seed),
                    cancel_event=st.session_state.train_cancel_event,
                    status_callback=on_status,
                )
            st.session_state.last_training_output = output
            if output["cancelled"]:
                st.warning(f"Experimento `{output['experiment_id']}` detenido parcialmente por el usuario.")
            else:
                st.success(
                    f"Experimento `{output['experiment_id']}` completado. "
                    f"Modelo campeón sugerido: **{output['champion_code']}**."
                )
        except Exception as exc:
            st.error(f"Fallo durante el proceso de entrenamiento: {exc}")
        finally:
            st.session_state.is_training = False

if st.session_state.last_training_output:
    out = st.session_state.last_training_output
    df_met = out["metrics_df"]
    st.markdown("---")
    st.subheader(f"Resultados en Conjunto Test Independiente — `{out['experiment_id']}`")

    if not df_met.empty:
        display_cols = [
            c for c in [
                "codigo", "tipo", "roc_auc", "roc_auc_ci95", "pr_auc", "sensibilidad",
                "especificidad", "precision", "f1_score", "brier_score", "ece",
                "calibration_slope", "umbral_optimo", "disparity_ratio_rural_urbano",
                "fairness_compliant", "delong_p_value", "tiempo_seg",
            ]
            if c in df_met.columns
        ]
        st.dataframe(df_met[display_cols], use_container_width=True, hide_index=True)

        if st.button("🚀 Promover artefactos de este experimento a producción (Módulos 03, 04 y 05)"):
            promoted = promote_experiment_to_production(out["experiment_id"])
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success(f"Artefactos promovidos: {', '.join(promoted)}")

        t_cal, t_dca, t_fair, t_hist = st.tabs([
            "Calibración Probabilística",
            "Curva de Decisión (DCA)",
            "Equidad Territorial",
            "Historial Optuna / Hiperparámetros",
        ])

        y_test_arr = out["y_test"]
        probs_map = out["test_probs"]

        with t_cal:
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Calibración Ideal"))
            for code, pr in probs_map.items():
                pt, pp = compute_calibration(y_test_arr, pr, n_bins=10)
                fig_cal.add_trace(go.Scatter(x=pp, y=pt, mode="lines+markers", name=code))
            fig_cal.update_layout(xaxis_title="Probabilidad Predicha Media", yaxis_title="Fracción Observada de Eventos", height=440)
            apply_plotly_theme(fig_cal)
            st.plotly_chart(fig_cal, use_container_width=True)

        with t_dca:
            thresholds = np.linspace(0.05, 0.50, 40)
            fig_dca = go.Figure()
            first_code = next(iter(probs_map))
            _, _, nb_all = compute_dca_curve(y_test_arr, probs_map[first_code], thresholds)
            fig_dca.add_trace(go.Scatter(x=thresholds, y=nb_all, mode="lines", line=dict(dash="dot", color="grey"), name="Tratar a Todas"))
            fig_dca.add_trace(go.Scatter(x=thresholds, y=np.zeros(len(thresholds)), mode="lines", line=dict(dash="dash", color="#64748B"), name="Tratar a Ninguna"))
            for code, pr in probs_map.items():
                _, nb_mod, _ = compute_dca_curve(y_test_arr, pr, thresholds)
                fig_dca.add_trace(go.Scatter(x=thresholds, y=nb_mod, mode="lines", name=f"Beneficio Neto {code}"))
            fig_dca.update_layout(xaxis_title="Umbral de Decisión (pt)", yaxis_title="Beneficio Neto Clínico", height=440)
            apply_plotly_theme(fig_dca)
            st.plotly_chart(fig_dca, use_container_width=True)

        with t_fair:
            reg_choice = st.selectbox("Modelo para desglose macro-regional", list(out["regional_fairness"].keys()))
            st.dataframe(out["regional_fairness"][reg_choice], use_container_width=True, hide_index=True)

        with t_hist:
            hist_rows = [{"modelo": c, **item} for c, items in out["histories"].items() for item in items]
            if hist_rows:
                df_h = pd.DataFrame(hist_rows)
                fig_h = px.line(df_h, x="trial", y="objective", color="modelo", markers=True, title="Función Objetivo Optuna por Trial")
                apply_plotly_theme(fig_h)
                st.plotly_chart(fig_h, use_container_width=True)
            st.json(out["manifest"])

st.markdown("---")
st.subheader("📚 Registro Histórico de Experimentos y Versionado")
manifests = list_recorded_experiments()
if manifests:
    exp_summary = [
        {
            "experiment_id": m.get("experiment_id"),
            "estado": m.get("status"),
            "fecha_utc": m.get("timestamp_utc"),
            "target": m.get("target_col"),
            "campeon": m.get("champion_code"),
            "seed": m.get("seed"),
            "dataset_sha256": str(m.get("dataset_sha256", ""))[:12],
            "modelos": ", ".join(r["codigo"] for r in m.get("results", [])),
        }
        for m in manifests
    ]
    st.dataframe(pd.DataFrame(exp_summary), use_container_width=True, hide_index=True)
else:
    st.caption("Aún no se han registrado experimentos desde el módulo interactivo.")
