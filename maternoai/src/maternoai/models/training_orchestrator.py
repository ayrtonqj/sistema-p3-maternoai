"""
Orquestador de entrenamiento de extremo a extremo para la interfaz Streamlit y CLI.
Coordina partición sin fuga, optimización M1-M5, calibración, evaluación clínica/fairness,
versionado de artefactos y persistencia transaccional en PostgreSQL/SQLite.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import precision_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from maternoai.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TARGET_COLUMN
from maternoai.db.connection import SessionLocal
from maternoai.db.models import Auditoria, DatasetModel, Experimento, Metrica, ModeloML
from maternoai.etl.preprocessing import compute_file_sha256, get_leakage_free_features
from maternoai.models.base import BaseModel
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics
from maternoai.models.fairness import evaluate_fairness_rural_urban, evaluate_regional_fairness
from maternoai.models.metrics import compute_clinical_metrics
from maternoai.models.optimizer import OptimizationConfig, optimize_and_fit_model
from maternoai.models.stats_tests import (
    bootstrap_ci,
    cluster_bootstrap_ci,
    delong_roc_test,
    mcnemar_test,
    wilcoxon_error_test,
)

MODEL_METADATA = {
    "M1": ("Regresión Logística Calibrada", "Individual", "Logistic Regression"),
    "M2": ("Random Forest Multivariable", "Individual", "Random Forest"),
    "M3": ("XGBoost Classifier", "Individual", "XGBoost"),
    "M4": ("Stacking Ensemble (RF+XGB+LR)", "Híbrido", "Stacking Ensemble"),
    "M5": ("Prior empírico bayesiano OOF + HistGB", "Boosting con prior OOF", "OOF Prior + HistGB"),
}


class CalibratedModelWrapper(BaseModel):
    """
    Wrapper compatible con BaseModel que encapsula el estimador entrenado,
    su calibrador post-hoc y su umbral clínico óptimo para inferencia unificada.
    """

    def __init__(
        self,
        code: str,
        name: str,
        model_type: str,
        algorithm: str,
        estimator: Any,
        calibrator: ProbabilityCalibrator,
        threshold: float,
        feature_names: list[str],
        best_params: dict[str, Any] | None = None,
    ):
        super().__init__(code=code, name=name, model_type=model_type, algorithm=algorithm)
        self.estimator = estimator
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.feature_names = list(feature_names)
        self.best_params = best_params or {}
        self.is_fitted = True

    def fit(self, X: pd.DataFrame, y: pd.Series) -> CalibratedModelWrapper:
        self.feature_names = list(X.columns)
        self.estimator.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError(f"El modelo {self.code} no ha sido entrenado.")
        X_aligned = X[self.feature_names] if isinstance(X, pd.DataFrame) else X
        raw_probs = self.estimator.predict_proba(X_aligned)
        if raw_probs.ndim == 2:
            raw_probs = raw_probs[:, 1]
        return self.calibrator.transform(raw_probs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


def split_development_and_test(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str | None = "departamento",
    test_size: float = 0.18,
    val_size: float = 0.15,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """
    Divide en Train, Validation (umbralización y selección de campeón) y Test independiente
    preservando grupos (departamentos) y garantizando representatividad estratificada de todas
    las macro-regiones naturales en Test cuando están disponibles.
    """
    X = df[feature_cols].copy()
    y = df[target_col].astype(int)
    groups = df[group_col] if group_col and group_col in df.columns else None

    if (
        groups is not None
        and groups.nunique() >= 15
        and "region_natural" in df.columns
        and df["region_natural"].nunique() >= 3
    ):
        meta = (
            pd.DataFrame({"grp": groups, "reg": df["region_natural"]})
            .groupby("grp", observed=False)
            .agg(region=("reg", lambda s: s.mode().iloc[0]), n=("reg", "size"))
            .reset_index()
        )
        test_groups, val_groups = set(), set()
        for _, sub in meta.groupby("region", observed=False):
            sub_shuf = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            if len(sub_shuf) == 2:
                # Evitar que un conglomerado megacentral monopolice el Test; asignar el menor estrato
                small_idx = int(sub_shuf["n"].idxmin())
                test_groups.add(sub_shuf.loc[small_idx, "grp"])
            elif len(sub_shuf) >= 3:
                n_test = max(1, round(len(sub_shuf) * test_size))
                n_val = max(1, round(len(sub_shuf) * val_size))
                chosen = list(sub_shuf["grp"])
                test_groups.update(chosen[:n_test])
                val_groups.update(chosen[n_test : n_test + n_val])

        test_mask = groups.isin(test_groups)
        val_mask = groups.isin(val_groups)
        train_mask = ~(test_mask | val_mask)
        if train_mask.any() and val_mask.any() and test_mask.any():
            X_train, X_val, X_test = X[train_mask], X[val_mask], X[test_mask]
            y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]
            g_train = groups[train_mask]
        else:
            raise RuntimeError("Fallo al construir partición estratificada por macro-región.")
    elif groups is not None and groups.nunique() >= 7:
        n_test_splits = max(3, int(round(1.0 / test_size)))
        sgkf = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
        dev_idx, test_idx = next(sgkf.split(X, y, groups))
        X_dev, X_test = X.iloc[dev_idx], X.iloc[test_idx]
        y_dev, y_test = y.iloc[dev_idx], y.iloc[test_idx]
        g_dev = groups.iloc[dev_idx]

        if g_dev.nunique() >= 5:
            n_val_splits = max(3, int(round(len(X_dev) / max(len(X) * val_size, 1.0))))
            n_val_splits = min(n_val_splits, int(g_dev.nunique()))
            sgkf_val = StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=seed)
            tr_idx, val_idx = next(sgkf_val.split(X_dev, y_dev, g_dev))
            X_train, X_val = X_dev.iloc[tr_idx], X_dev.iloc[val_idx]
            y_train, y_val = y_dev.iloc[tr_idx], y_dev.iloc[val_idx]
            g_train = g_dev.iloc[tr_idx]
        else:
            rel_val = val_size / max(1.0 - test_size, 0.1)
            X_train, X_val, y_train, y_val = train_test_split(
                X_dev, y_dev, test_size=min(0.4, rel_val), stratify=y_dev, random_state=seed
            )
            g_train = None
    else:
        X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
        rel_val = val_size / max(1.0 - test_size, 0.1)
        X_train, X_val, y_train, y_val = train_test_split(
            X_dev, y_dev, test_size=min(0.4, rel_val), stratify=y_dev, random_state=seed
        )
        g_train = None

    return {
        "X_train": X_train,
        "y_train": y_train,
        "groups_train": g_train,
        "X_val": X_val,
        "y_val": y_val,
        "df_val": df.loc[X_val.index],
        "X_test": X_test,
        "y_test": y_test,
        "df_test": df.loc[X_test.index],
    }


def run_modular_training(
    selected_models: list[str],
    target_col: str = TARGET_COLUMN,
    dataset_path: Path | None = None,
    group_col: str | None = "departamento",
    feature_cols: list[str] | None = None,
    cv_folds: int = 5,
    use_optuna: bool = True,
    n_trials: int = 20,
    timeout_seconds: int = 600,
    use_nested_cv: bool = False,
    imbalance_strategy: str = "class_weight",
    imputer_type: str = "median",
    scaler_type: str = "robust",
    calibration_method: str = "sigmoid",
    threshold_criterion: str = "f2",
    seed: int = RANDOM_SEED,
    cancel_event: threading.Event | None = None,
    status_callback: Callable[[str, float, dict[str, Any] | None], None] | None = None,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Ejecuta el entrenamiento versionado completo y persiste artefactos y métricas."""
    data_path = dataset_path or (PROCESSED_DATA_DIR / "train.parquet")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset no encontrado: {data_path}")

    dataset_sha = compute_file_sha256(data_path)
    df = pd.read_parquet(data_path)
    valid_features, excluded_features = get_leakage_free_features(
        list(df.columns), target_col, requested_features=feature_cols
    )

    splits = split_development_and_test(df, valid_features, target_col, group_col=group_col, seed=seed)
    exp_id = f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-S{seed}"
    exp_dir = ARTIFACTS_DIR / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    ordered_codes = [c for c in ["M1", "M2", "M3", "M4", "M5"] if c in selected_models]
    trained_base_estimators: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    test_probs_map: dict[str, np.ndarray] = {}
    test_preds_map: dict[str, np.ndarray] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    nested_reports: dict[str, list[dict[str, float]]] = {}

    total_models = max(1, len(ordered_codes))
    was_cancelled = False

    for idx, code in enumerate(ordered_codes):
        if cancel_event and cancel_event.is_set():
            was_cancelled = True
            break

        if status_callback:
            status_callback(f"Entrenando {code}...", idx / total_models, None)

        opt_cfg = OptimizationConfig(
            model_code=code,
            cv_folds=cv_folds,
            use_group_cv=bool(group_col),
            use_nested_cv=use_nested_cv,
            use_optuna=use_optuna,
            n_trials=n_trials,
            timeout_seconds=timeout_seconds,
            imbalance_strategy=imbalance_strategy,
            imputer_type=imputer_type,
            scaler_type=scaler_type,
            seed=seed,
        )

        opt_res = optimize_and_fit_model(
            splits["X_train"],
            splits["y_train"],
            splits["groups_train"],
            opt_cfg,
            base_estimators=trained_base_estimators if code == "M4" else None,
            cancel_event=cancel_event,
            progress_callback=lambda tr, tot, met, c=code, i=idx: (
                status_callback(
                    f"{c} - Trial {tr}/{tot} | PR-AUC={met['pr_auc_mean']:.4f}",
                    (i + tr / max(tot, 1)) / total_models,
                    {"model": c, "trial": tr, **met},
                )
                if status_callback
                else None
            ),
        )
        if opt_res.cancelled:
            was_cancelled = True
            break

        if code in {"M1", "M2", "M3"}:
            trained_base_estimators[code] = opt_res.best_estimator

        # Calibración post-hoc estrictamente sobre probabilidades Out-of-Fold de Train (separa calibración de umbralización)
        if opt_res.oof_raw_probs is not None:
            calibrator = ProbabilityCalibrator(method=calibration_method).fit(
                splits["y_train"].to_numpy(), opt_res.oof_raw_probs
            )
            calibration_source = "Train-OOF"
        else:
            raw_val_probs = opt_res.best_estimator.predict_proba(splits["X_val"])[:, 1]
            calibrator = ProbabilityCalibrator(method=calibration_method).fit(
                splits["y_val"].to_numpy(), raw_val_probs
            )
            calibration_source = "Validation"

        # Selección de umbral operativo y puntaje de campeón estrictamente sobre X_val independiente
        raw_val_probs = opt_res.best_estimator.predict_proba(splits["X_val"])[:, 1]
        cal_val_probs = calibrator.transform(raw_val_probs)
        y_val_np = splits["y_val"].to_numpy()
        thr = calibrator.select_threshold(
            y_val_np, cal_val_probs, criterion=threshold_criterion
        )
        val_met = compute_clinical_metrics(y_val_np, cal_val_probs, threshold=thr)
        val_cal_diag = compute_calibration_diagnostics(y_val_np, cal_val_probs)
        val_score = round(
            0.5 * val_met["pr_auc"] + 0.3 * val_met["roc_auc"] + 0.2 * (1.0 - val_met["brier_score"]),
            6,
        )

        nombre, tipo, algoritmo = MODEL_METADATA[code]
        wrapped_model = CalibratedModelWrapper(
            code=code,
            name=nombre,
            model_type=tipo,
            algorithm=algoritmo,
            estimator=opt_res.best_estimator,
            calibrator=calibrator,
            threshold=thr,
            feature_names=valid_features,
            best_params=opt_res.best_params,
        )

        # Evaluación final de un solo paso en Test independiente (no ponderada + ponderada ENDES + cluster bootstrap)
        cal_test_probs = wrapped_model.predict_proba(splits["X_test"])
        test_preds = wrapped_model.predict(splits["X_test"])

        y_test_np = splits["y_test"].to_numpy()
        df_test_meta = splits["df_test"]
        sw_test = (
            df_test_meta["factor_ponderacion"].to_numpy(dtype=float)
            if "factor_ponderacion" in df_test_meta.columns
            else None
        )
        clusters_test = (
            df_test_meta["conglomerado"].to_numpy()
            if "conglomerado" in df_test_meta.columns and df_test_meta["conglomerado"].nunique() >= 10
            else None
        )

        met = compute_clinical_metrics(y_test_np, cal_test_probs, threshold=thr)
        weighted_met = (
            compute_clinical_metrics(y_test_np, cal_test_probs, threshold=thr, sample_weight=sw_test)
            if sw_test is not None
            else None
        )
        cal_diag = compute_calibration_diagnostics(y_test_np, cal_test_probs)
        prec_val = float(precision_score(y_test_np, test_preds, zero_division=0))
        ci = bootstrap_ci(y_test_np, cal_test_probs, n_bootstraps=1000)
        cluster_ci = (
            cluster_bootstrap_ci(
                y_test_np, cal_test_probs, clusters=clusters_test, sample_weight=sw_test, n_bootstraps=1000
            )
            if clusters_test is not None
            else ci
        )
        is_rural_np = (
            splits["X_test"]["area_residencia_rural"].to_numpy()
            if "area_residencia_rural" in splits["X_test"].columns
            else np.zeros(len(y_test_np), dtype=int)
        )
        fairness = evaluate_fairness_rural_urban(y_test_np, cal_test_probs, is_rural_np, threshold=thr)

        art_path = exp_dir / f"{code.lower()}_model.joblib"
        wrapped_model.save(art_path)

        test_probs_map[code] = cal_test_probs
        test_preds_map[code] = test_preds
        histories[code] = opt_res.trial_history
        if opt_res.nested_outer_scores:
            nested_reports[code] = opt_res.nested_outer_scores

        records.append({
            "codigo": code,
            "nombre": nombre,
            "tipo": tipo,
            "algoritmo": algoritmo,
            "umbral_optimo": round(thr, 4),
            "precision": round(prec_val, 4),
            "ece": cal_diag["ece"],
            "calibration_slope": cal_diag["calibration_slope"],
            "calibration_intercept": cal_diag["calibration_intercept"],
            "calibration_source": calibration_source,
            "val_roc_auc": val_met["roc_auc"],
            "val_pr_auc": val_met["pr_auc"],
            "val_brier_score": val_met["brier_score"],
            "val_ece": val_cal_diag["ece"],
            "val_slope": val_cal_diag["calibration_slope"],
            "val_score": val_score,
            "roc_auc_ci95": f"[{ci['roc_auc_ci95'][0]:.4f}, {ci['roc_auc_ci95'][1]:.4f}]",
            "brier_ci95": f"[{ci['brier_ci95'][0]:.4f}, {ci['brier_ci95'][1]:.4f}]",
            "cluster_weighted_roc_auc": weighted_met["roc_auc"] if weighted_met else met["roc_auc"],
            "cluster_weighted_pr_auc": weighted_met["pr_auc"] if weighted_met else met["pr_auc"],
            "cluster_weighted_brier": weighted_met["brier_score"] if weighted_met else met["brier_score"],
            "cluster_roc_auc_ci95": f"[{cluster_ci['roc_auc_ci95'][0]:.4f}, {cluster_ci['roc_auc_ci95'][1]:.4f}]",
            "cluster_brier_ci95": f"[{cluster_ci['brier_ci95'][0]:.4f}, {cluster_ci['brier_ci95'][1]:.4f}]",
            "disparity_ratio_rural_urbano": fairness["disparity_ratio_tpr"],
            "fairness_compliant": fairness["fairness_compliant"],
            "tiempo_seg": opt_res.elapsed_seconds,
            "hiperparametros": opt_res.best_params,
            "cv_summary": opt_res.cv_summary,
            "artefacto_path": str(art_path),
            **met,
        })

    if records:
        ref_code = "M1" if "M1" in test_probs_map else records[0]["codigo"]
        y_test_np = splits["y_test"].to_numpy()
        for r in records:
            c = r["codigo"]
            if c == ref_code:
                r["delong_p_value"] = 1.0
                r["mcnemar_p_value"] = 1.0
                r["wilcoxon_p_value"] = 1.0
            else:
                _, _, p_del = delong_roc_test(y_test_np, test_probs_map[c], test_probs_map[ref_code])
                _, p_mcn = mcnemar_test(y_test_np, test_preds_map[c], test_preds_map[ref_code])
                _, p_wil = wilcoxon_error_test(y_test_np, test_probs_map[c], test_probs_map[ref_code])
                r["delong_p_value"] = round(p_del, 6)
                r["mcnemar_p_value"] = round(p_mcn, 6)
                r["wilcoxon_p_value"] = round(p_wil, 6)

    # Selección de campeón multicriterio ESTRICTAMENTE sobre Validación independiente (cero uso de Test)
    champion_code = None
    if records:
        champion_row = max(records, key=lambda x: x["val_score"])
        champion_code = champion_row["codigo"]

    is_synthetic = bool(df["es_sintetico"].iloc[0]) if "es_sintetico" in df.columns else True
    manifest = {
        "experiment_id": exp_id,
        "status": "CANCELLED" if was_cancelled else "COMPLETED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dataset_path": str(data_path),
        "dataset_sha256": dataset_sha,
        "is_synthetic": is_synthetic,
        "n_rows": len(df),
        "n_train": len(splits["X_train"]),
        "n_val": len(splits["X_val"]),
        "n_test": len(splits["X_test"]),
        "target_col": target_col,
        "group_col": group_col,
        "imbalance_strategy": imbalance_strategy,
        "calibration_method": calibration_method,
        "calibration_source": records[0]["calibration_source"] if records else "Train-OOF",
        "selection_split": "Validation",
        "threshold_criterion": threshold_criterion,
        "champion_code": champion_code,
        "valid_features": valid_features,
        "excluded_leakage_features": excluded_features,
        "env": {
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "optuna": optuna.__version__,
        },
        "results": records,
        "nested_reports": nested_reports,
    }
    (exp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    if persist_to_db:
        _persist_experiment_to_db(
            exp_id=exp_id,
            dataset_sha=dataset_sha,
            n_rows=len(df),
            is_synthetic=is_synthetic,
            records=records,
            seed=seed,
            status="CANCELLED" if was_cancelled else "SUCCESS",
            split_desc=f"StratifiedGroup({group_col or 'None'}) Train/Val/Test",
        )

    if status_callback:
        msg = "Entrenamiento detenido por el usuario." if was_cancelled else "Entrenamiento finalizado."
        status_callback(msg, 1.0, None)

    return {
        "experiment_id": exp_id,
        "cancelled": was_cancelled,
        "champion_code": champion_code,
        "metrics_df": pd.DataFrame(records),
        "histories": histories,
        "nested_reports": nested_reports,
        "manifest": manifest,
        "y_test": splits["y_test"].to_numpy(),
        "test_probs": test_probs_map,
        "regional_fairness": {
            r["codigo"]: evaluate_regional_fairness(
                splits["df_test"], splits["y_test"].to_numpy(), test_probs_map[r["codigo"]]
            )
            for r in records
        },
    }


def promote_experiment_to_production(exp_id: str) -> list[str]:
    """
    Copia los artefactos calibrados del experimento seleccionado a models/artifacts/m*_model.joblib
    para que las páginas 03_vulnerabilidad, 04_comparacion_modelos y 05_xai los utilicen.
    """
    exp_dir = ARTIFACTS_DIR / exp_id
    if not exp_dir.exists():
        raise FileNotFoundError(f"No existe el directorio del experimento {exp_id}")

    promoted = []
    for art in exp_dir.glob("m*_model.joblib"):
        dest = ARTIFACTS_DIR / art.name
        shutil.copy2(art, dest)
        promoted.append(art.name)

    if promoted:
        db = SessionLocal()
        try:
            db.add(Auditoria(
                id_auditoria=f"AUD-PROM-{exp_id}-{datetime.now(timezone.utc).strftime('%H%M%S')}",
                tabla_afectada="modelos",
                operacion="PROMOTE_EXPERIMENT",
                registro_id=exp_id,
                usuario_o_proceso="training_orchestrator.py",
                detalle_json=json.dumps({"promoted_artifacts": promoted}),
            ))
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

    return sorted(promoted)


def list_recorded_experiments() -> list[dict[str, Any]]:
    """Lista los manifiestos de experimentos guardados en models/artifacts/EXP-*."""
    manifests = []
    for p in sorted(ARTIFACTS_DIR.glob("EXP-*/manifest.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            manifests.append(data)
        except Exception:
            continue
    return manifests


def _persist_experiment_to_db(
    exp_id: str,
    dataset_sha: str,
    n_rows: int,
    is_synthetic: bool,
    records: list[dict[str, Any]],
    seed: int,
    status: str = "SUCCESS",
    split_desc: str = "StratifiedGroup Train/Val/Test",
) -> None:
    db = SessionLocal()
    try:
        ds_id = f"DS-{dataset_sha[:12]}"
        if not db.query(DatasetModel).filter(DatasetModel.id_dataset == ds_id).first():
            db.add(DatasetModel(
                id_dataset=ds_id,
                nombre="Cohorte MaternoAI",
                version=dataset_sha[:8],
                total_registros=n_rows,
                es_sintetico=1 if is_synthetic else 0,
                fuente="Sintético INV-03" if is_synthetic else "ENDES",
            ))
            db.flush()

        if records:
            db.add(Experimento(
                id_experimento=exp_id,
                codigo_exp=exp_id,
                nombre=f"Entrenamiento Modular {exp_id}",
                descripcion="Experimento ejecutado desde Módulo de Entrenamiento MaternoAI (TRIPOD+AI)",
                dataset_id=ds_id,
                metodo_particion=split_desc,
                seed=seed,
            ))
            db.flush()

            for r in records:
                mod_id = f"MOD-{r['codigo']}-{exp_id}"
                db.add(ModeloML(
                    id_modelo=mod_id,
                    codigo=r["codigo"],
                    nombre=r["nombre"],
                    tipo=r["tipo"],
                    algoritmo=r["algoritmo"],
                    hiperparametros=json.dumps(r["hiperparametros"]),
                    artefacto_path=r["artefacto_path"],
                    experimento_id=exp_id,
                ))
                db.flush()
                db.add(Metrica(
                    id_metrica=f"MET-{r['codigo']}-{exp_id}",
                    modelo_id=mod_id,
                    split="Test",
                    roc_auc=r["roc_auc"],
                    pr_auc=r["pr_auc"],
                    sensibilidad=r["sensibilidad"],
                    especificidad=r["especificidad"],
                    f1_score=r["f1_score"],
                    brier_score=r["brier_score"],
                    balanced_accuracy=r["balanced_accuracy"],
                    disparity_ratio_rural_urbano=r["disparity_ratio_rural_urbano"],
                    delong_p_value=r["delong_p_value"],
                    mcnemar_p_value=r["mcnemar_p_value"],
                ))

        db.add(Auditoria(
            id_auditoria=f"AUD-{exp_id}",
            tabla_afectada="experimentos,modelos,metricas",
            operacion="EXPERIMENT_RUN",
            registro_id=exp_id,
            usuario_o_proceso="training_orchestrator.py",
            detalle_json=json.dumps({"status": status, "models": [r["codigo"] for r in records]}),
        ))
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
