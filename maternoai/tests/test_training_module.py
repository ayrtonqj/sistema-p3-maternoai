"""
Suite de pruebas científicas, metodológicas y funcionales para el módulo de entrenamiento (INV-03).
Verifica prevención de fuga de información, OOF M5, calibración, reproducibilidad,
cancelación cooperativa, persistencia y carga en Streamlit AppTest.
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from maternoai.config import ARTIFACTS_DIR, FEATURE_COLUMNS, PROJECT_ROOT, RANDOM_SEED
from maternoai.etl.preprocessing import build_preprocessor, get_leakage_free_features
from maternoai.etl.synthetic_generator import generate_synthetic_cohort
from maternoai.models.base import BaseModel
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier
from maternoai.models.training_orchestrator import run_modular_training


def test_leakage_guard_filters_target_and_postnatal_columns():
    cols = list(FEATURE_COLUMNS) + [
        "peso_gramos",
        "edad_gestacional_semanas",
        "bajo_peso_nacer",
        "parto_pretermino",
        "control_inadecuado",
        "riesgo_compuesto",
    ]
    valid_comp, excluded_comp = get_leakage_free_features(cols, "riesgo_compuesto")
    assert "peso_gramos" not in valid_comp
    assert "bajo_peso_nacer" not in valid_comp
    assert "riesgo_compuesto" not in valid_comp
    assert "peso_gramos" in excluded_comp

    valid_cpn, excluded_cpn = get_leakage_free_features(cols, "control_inadecuado")
    assert "numero_controles_total" not in valid_cpn
    assert "inicio_tardio" not in valid_cpn
    assert "numero_controles_total" in excluded_cpn


def test_preprocessor_isolation_prevents_test_leakage():
    rng = np.random.RandomState(RANDOM_SEED)
    X_train = pd.DataFrame({col: rng.uniform(0, 10, 60) for col in FEATURE_COLUMNS})
    X_train.loc[0:4, "distancia_minutos"] = np.nan

    X_test_a = pd.DataFrame({col: rng.uniform(0, 10, 20) for col in FEATURE_COLUMNS})
    X_test_b = pd.DataFrame({col: rng.uniform(1000, 5000, 20) for col in FEATURE_COLUMNS})

    pre = build_preprocessor(list(FEATURE_COLUMNS), scaler_type="robust", imputer_type="median")
    pre.fit(X_train)

    # Transformar una misma fila usando el preprocesador no debe depender de X_test
    row = X_test_a.iloc[[0]].copy()
    row_b = X_test_b.iloc[[0]].copy()
    out_a = pre.transform(row)
    out_b = pre.transform(row_b)
    assert out_a.shape[1] > len(FEATURE_COLUMNS)  # incluye bandera de missingness
    assert not np.allclose(out_a, out_b)


def test_m5_oof_bayes_boost_fit_and_proba(sample_features_df, sample_target_series):
    clf = OOFBayesBoostClassifier(max_iter=30, n_oof_folds=3, random_state=RANDOM_SEED)
    clf.fit(sample_features_df, sample_target_series)
    probs = clf.predict_proba(sample_features_df)
    assert probs.shape == (len(sample_features_df), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_isotonic_calibration_and_threshold_selection():
    rng = np.random.RandomState(RANDOM_SEED)
    y = rng.choice([0, 1], size=400, p=[0.80, 0.20])
    # Probabilidades intencionalmente sesgadas hacia arriba (simulando class_weight='balanced')
    raw_probs = np.clip(0.35 + 0.40 * y + rng.normal(0, 0.12, size=400), 0.01, 0.99)

    diag_before = compute_calibration_diagnostics(y, raw_probs)
    cal = ProbabilityCalibrator(method="isotonic").fit(y, raw_probs)
    cal_probs = cal.transform(raw_probs)
    diag_after = compute_calibration_diagnostics(y, cal_probs)

    assert diag_after["brier_score"] <= diag_before["brier_score"]
    thr = cal.select_threshold(y, cal_probs, criterion="f2")
    assert 0.05 <= thr <= 0.75


def test_end_to_end_reproducibility_and_cancellation(tmp_path):
    df = generate_synthetic_cohort(n_samples=600, save_parquet=False)
    pq_path = tmp_path / "mini_cohort.parquet"
    df.to_parquet(pq_path, index=False)

    # 1. Reproducibilidad con semilla fija
    res1 = run_modular_training(
        selected_models=["M1", "M5"],
        dataset_path=pq_path,
        cv_folds=3,
        use_optuna=True,
        n_trials=3,
        seed=RANDOM_SEED,
        persist_to_db=False,
    )
    res2 = run_modular_training(
        selected_models=["M1", "M5"],
        dataset_path=pq_path,
        cv_folds=3,
        use_optuna=True,
        n_trials=3,
        seed=RANDOM_SEED,
        persist_to_db=False,
    )
    assert res1["metrics_df"]["roc_auc"].tolist() == res2["metrics_df"]["roc_auc"].tolist()
    assert res1["metrics_df"]["pr_auc"].tolist() == res2["metrics_df"]["pr_auc"].tolist()

    # Verificar que el artefacto guardado se recarga con BaseModel.load y predice idéntico
    art_path = res1["metrics_df"].iloc[0]["artefacto_path"]
    loaded = BaseModel.load(art_path)
    assert loaded.is_fitted
    preds = loaded.predict_proba(df[loaded.feature_names].iloc[:5])
    assert len(preds) == 5

    # Limpiar directorios creados en ARTIFACTS_DIR durante el test
    for exp_id in [res1["experiment_id"], res2["experiment_id"]]:
        exp_dir = ARTIFACTS_DIR / exp_id
        if exp_dir.exists():
            import shutil
            shutil.rmtree(exp_dir, ignore_errors=True)

    # 2. Cancelación cooperativa inmediata
    ev = threading.Event()
    ev.set()
    res_cancel = run_modular_training(
        selected_models=["M1", "M2"],
        dataset_path=pq_path,
        cv_folds=3,
        use_optuna=False,
        seed=RANDOM_SEED,
        cancel_event=ev,
        persist_to_db=False,
    )
    assert res_cancel["cancelled"] is True
    exp_dir_cancel = ARTIFACTS_DIR / res_cancel["experiment_id"]
    if exp_dir_cancel.exists():
        import shutil
        shutil.rmtree(exp_dir_cancel, ignore_errors=True)


def test_streamlit_training_page_apptest():
    page_path = PROJECT_ROOT / "app" / "streamlit" / "pages" / "09_entrenamiento_modelos.py"
    at = AppTest.from_file(str(page_path), default_timeout=30)
    at.run()
    assert not at.exception
