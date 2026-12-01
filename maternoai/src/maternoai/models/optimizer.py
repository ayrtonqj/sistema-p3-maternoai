"""
Motor de Validación Cruzada (StratifiedGroupKFold / StratifiedKFold / Nested CV)
y Optimización Bayesiana de Hiperparámetros (Optuna TPE) con cancelación cooperativa.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from maternoai.etl.preprocessing import CONTINUOUS_FEATURES, build_preprocessor
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class OptimizationConfig:
    model_code: str
    cv_folds: int = 5
    use_group_cv: bool = True
    use_nested_cv: bool = False
    nested_outer_folds: int = 5
    nested_inner_folds: int = 3
    use_optuna: bool = True
    n_trials: int = 30
    timeout_seconds: int = 600
    imbalance_strategy: str = "class_weight"  # 'none', 'class_weight', 'smotenc'
    imputer_type: str = "median"
    scaler_type: str = "robust"
    overfit_penalty: float = 0.5
    seed: int = 42


@dataclass
class OptimizationResult:
    model_code: str
    best_params: dict[str, Any]
    best_estimator: Any
    cv_summary: dict[str, float]
    trial_history: list[dict[str, Any]] = field(default_factory=list)
    nested_outer_scores: list[dict[str, float]] = field(default_factory=list)
    oof_raw_probs: np.ndarray | None = None
    elapsed_seconds: float = 0.0
    cancelled: bool = False


def _make_splitter(n_splits: int, groups: pd.Series | None, seed: int):
    if groups is not None and groups.nunique() >= n_splits:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _wrap_with_imbalance_pipeline(
    feature_cols: list[str],
    estimator: Any,
    cfg: OptimizationConfig,
    need_scaling: bool = False,
) -> Pipeline | ImbPipeline:
    pre = build_preprocessor(
        feature_cols=feature_cols,
        scaler_type=cfg.scaler_type if need_scaling else "robust",
        imputer_type=cfg.imputer_type,
        add_missing_indicators=True,
    )
    if cfg.imbalance_strategy == "smotenc":
        cont_set = set(CONTINUOUS_FEATURES)
        n_cont = sum(1 for c in feature_cols if c in cont_set)
        n_disc = len(feature_cols) - n_cont
        # Solo aplicar SMOTENC si existen variables categóricas/binarias y la clase minoritaria permite k_neighbors
        if n_disc > 0:
            cat_indices = list(range(n_cont, len(feature_cols)))
            return ImbPipeline([
                ("preprocessor", pre),
                ("smote", SMOTENC(categorical_features=cat_indices, random_state=cfg.seed, sampling_strategy="auto")),
                ("classifier", estimator),
            ])
    return Pipeline([
        ("preprocessor", pre),
        ("classifier", estimator),
    ])


def _build_estimator_from_params(
    model_code: str,
    params: dict[str, Any],
    cfg: OptimizationConfig,
    pos_weight: float,
    feature_cols: list[str],
    base_estimators: dict[str, Any] | None = None,
) -> Any:
    cw = "balanced" if cfg.imbalance_strategy == "class_weight" else None

    if model_code == "M1":
        penalty = params.get("penalty", "l2")
        solver = "saga" if penalty in {"l1", "elasticnet"} else "lbfgs"
        l1_ratio = 0.0 if penalty == "l2" else (1.0 if penalty == "l1" else params.get("l1_ratio", 0.5))
        lr_kwargs: dict[str, Any] = {
            "C": params.get("C", 1.0),
            "l1_ratio": l1_ratio,
            "solver": solver,
            "max_iter": 2500 if solver == "saga" else 1000,
            "tol": 1e-4,
            "class_weight": cw,
            "random_state": cfg.seed,
        }
        return _wrap_with_imbalance_pipeline(feature_cols, LogisticRegression(**lr_kwargs), cfg, need_scaling=True)

    if model_code == "M2":
        rf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", 12),
            min_samples_split=params.get("min_samples_split", 10),
            min_samples_leaf=params.get("min_samples_leaf", 5),
            max_features=params.get("max_features", "sqrt"),
            criterion=params.get("criterion", "log_loss"),
            class_weight="balanced_subsample" if cw == "balanced" else None,
            oob_score=True,
            n_jobs=-1,
            random_state=cfg.seed,
        )
        return _wrap_with_imbalance_pipeline(feature_cols, rf, cfg)

    if model_code == "M3":
        return XGBClassifier(
            n_estimators=params.get("n_estimators", 400),
            max_depth=params.get("max_depth", 5),
            learning_rate=params.get("learning_rate", 0.05),
            subsample=params.get("subsample", 0.85),
            colsample_bytree=params.get("colsample_bytree", 0.85),
            min_child_weight=params.get("min_child_weight", 5),
            gamma=params.get("gamma", 0.0),
            reg_alpha=params.get("reg_alpha", 0.1),
            reg_lambda=params.get("reg_lambda", 1.0),
            scale_pos_weight=pos_weight if cw == "balanced" else 1.0,
            tree_method="hist",
            eval_metric="logloss",
            early_stopping_rounds=params.get("early_stopping_rounds", 50),
            n_jobs=-1,
            random_state=cfg.seed,
        )

    if model_code == "M4":
        base = base_estimators or {}
        lr_est = clone(base["M1"]) if "M1" in base else _build_estimator_from_params("M1", {}, cfg, pos_weight, feature_cols)
        rf_est = clone(base["M2"]) if "M2" in base else _build_estimator_from_params("M2", {}, cfg, pos_weight, feature_cols)
        if "M3" in base:
            xgb_est = clone(base["M3"])
            if hasattr(xgb_est, "named_steps") and "classifier" in xgb_est.named_steps:
                xgb_est.named_steps["classifier"].set_params(early_stopping_rounds=None)
        else:
            xgb_raw = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                scale_pos_weight=pos_weight if cw == "balanced" else 1.0,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=cfg.seed,
            )
            xgb_est = _wrap_with_imbalance_pipeline(feature_cols, xgb_raw, cfg)

        meta = LogisticRegression(C=params.get("meta_C", 0.5), max_iter=1000, tol=1e-4, random_state=cfg.seed)
        return StackingClassifier(
            estimators=[("lr", lr_est), ("rf", rf_est), ("xgb", xgb_est)],
            final_estimator=meta,
            cv=min(cfg.cv_folds, 5),
            stack_method="predict_proba",
            passthrough=params.get("passthrough", False),
            n_jobs=1,
        )

    if model_code == "M5":
        return OOFBayesBoostClassifier(
            m_smoothing=params.get("m_smoothing", 10.0),
            learning_rate=params.get("learning_rate", 0.05),
            max_iter=params.get("max_iter", 500),
            max_leaf_nodes=params.get("max_leaf_nodes", 31),
            max_depth=params.get("max_depth", 6),
            min_samples_leaf=params.get("min_samples_leaf", 20),
            l2_regularization=params.get("l2_regularization", 1.0),
            n_iter_no_change=30,
            class_weight=cw,
            random_state=cfg.seed,
        )

    raise ValueError(f"Código de modelo desconocido: {model_code}")


def _suggest_params(trial: optuna.Trial, model_code: str) -> dict[str, Any]:
    if model_code == "M1":
        penalty = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"])
        params: dict[str, Any] = {
            "penalty": penalty,
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        }
        if penalty == "elasticnet":
            params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.9)
        return params
    if model_code == "M2":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
            "max_depth": trial.suggest_int("max_depth", 6, 18),
            "min_samples_split": trial.suggest_int("min_samples_split", 5, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
            "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
        }
    if model_code == "M3":
        return {
            "n_estimators": 800,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.18, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 4.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "early_stopping_rounds": 50,
        }
    if model_code == "M4":
        return {
            "meta_C": trial.suggest_float("meta_C", 0.01, 10.0, log=True),
            "passthrough": trial.suggest_categorical("passthrough", [False, True]),
        }
    if model_code == "M5":
        return {
            "m_smoothing": trial.suggest_float("m_smoothing", 2.0, 40.0),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 60),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-2, 10.0, log=True),
            "max_iter": 700,
        }
    return {}


def _evaluate_cv_params(
    model_code: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
    cfg: OptimizationConfig,
    n_splits: int,
    base_estimators: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, float]:
    splitter = _make_splitter(n_splits, groups if cfg.use_group_cv else None, cfg.seed)
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    feature_cols = list(X.columns)

    aucs_val, pr_aucs_val, briers_val, aucs_tr = [], [], [], []
    split_arg = groups if (cfg.use_group_cv and isinstance(splitter, StratifiedGroupKFold)) else None

    for tr_idx, va_idx in splitter.split(X, y, split_arg):
        if cancel_event and cancel_event.is_set():
            break
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            continue

        est = _build_estimator_from_params(model_code, params, cfg, pos_weight, feature_cols, base_estimators)
        if model_code == "M3":
            pre = build_preprocessor(feature_cols, cfg.scaler_type, cfg.imputer_type, True)
            X_tr_p = pre.fit_transform(X_tr, y_tr)
            X_va_p = pre.transform(X_va)
            est.fit(X_tr_p, y_tr, eval_set=[(X_va_p, y_va)], verbose=False)
            p_tr = est.predict_proba(X_tr_p)[:, 1]
            p_va = est.predict_proba(X_va_p)[:, 1]
        else:
            est.fit(X_tr, y_tr)
            p_tr = est.predict_proba(X_tr)[:, 1]
            p_va = est.predict_proba(X_va)[:, 1]

        aucs_tr.append(roc_auc_score(y_tr, p_tr))
        aucs_val.append(roc_auc_score(y_va, p_va))
        pr_aucs_val.append(average_precision_score(y_va, p_va))
        briers_val.append(brier_score_loss(y_va, p_va))

    mean_auc = float(np.mean(aucs_val)) if aucs_val else 0.0
    mean_pr = float(np.mean(pr_aucs_val)) if pr_aucs_val else 0.0
    mean_tr = float(np.mean(aucs_tr)) if aucs_tr else 0.0
    gap = max(0.0, mean_tr - mean_auc - 0.03)
    objective_score = 0.70 * mean_pr + 0.30 * mean_auc - cfg.overfit_penalty * gap

    return {
        "objective": round(objective_score, 5),
        "roc_auc_mean": round(mean_auc, 5),
        "roc_auc_std": round(float(np.std(aucs_val)), 5) if aucs_val else 0.0,
        "pr_auc_mean": round(mean_pr, 5),
        "brier_mean": round(float(np.mean(briers_val)), 5) if briers_val else 1.0,
        "train_val_gap": round(mean_tr - mean_auc, 5),
    }


def optimize_and_fit_model(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    groups_dev: pd.Series | None,
    cfg: OptimizationConfig,
    base_estimators: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> OptimizationResult:
    """
    Ejecuta optimización de hiperparámetros (o baseline) y entrena el estimador final en X_dev.
    Soporta Validación Cruzada Anidada opcional para estimación insesgada.
    """
    t0 = time.perf_counter()
    trial_history: list[dict[str, Any]] = []
    nested_outer_scores: list[dict[str, float]] = []

    if cfg.use_nested_cv and not (cancel_event and cancel_event.is_set()):
        outer_splitter = _make_splitter(cfg.nested_outer_folds, groups_dev if cfg.use_group_cv else None, cfg.seed)
        split_arg = groups_dev if (cfg.use_group_cv and isinstance(outer_splitter, StratifiedGroupKFold)) else None
        for fold_i, (tr_idx, out_idx) in enumerate(outer_splitter.split(X_dev, y_dev, split_arg)):
            if cancel_event and cancel_event.is_set():
                break
            X_in, y_in = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
            g_in = groups_dev.iloc[tr_idx] if groups_dev is not None else None
            inner_study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=cfg.seed + fold_i),
            )
            inner_study.optimize(
                lambda tr: _evaluate_cv_params(
                    cfg.model_code, _suggest_params(tr, cfg.model_code),
                    X_in, y_in, g_in, cfg, cfg.nested_inner_folds, base_estimators, cancel_event
                )["objective"],
                n_trials=max(3, cfg.n_trials // 2),
                timeout=max(20, cfg.timeout_seconds // max(cfg.nested_outer_folds, 1)),
            )
            best_p = inner_study.best_params if len(inner_study.trials) > 0 else {}
            pos_w = float((y_in == 0).sum() / max((y_in == 1).sum(), 1))
            est_out = _build_estimator_from_params(cfg.model_code, best_p, cfg, pos_w, list(X_dev.columns), base_estimators)
            if cfg.model_code == "M3":
                est_out.set_params(early_stopping_rounds=None)
                est_out = _wrap_with_imbalance_pipeline(list(X_dev.columns), est_out, cfg)
            est_out.fit(X_in, y_in)
            p_out = est_out.predict_proba(X_dev.iloc[out_idx])[:, 1]
            if len(np.unique(y_dev.iloc[out_idx])) == 2:
                nested_outer_scores.append({
                    "outer_fold": fold_i + 1,
                    "roc_auc": round(float(roc_auc_score(y_dev.iloc[out_idx], p_out)), 4),
                    "pr_auc": round(float(average_precision_score(y_dev.iloc[out_idx], p_out)), 4),
                    "brier": round(float(brier_score_loss(y_dev.iloc[out_idx], p_out)), 4),
                })

    best_params: dict[str, Any] = {}
    cv_summary: dict[str, float] = {}
    if cfg.use_optuna and not (cancel_event and cancel_event.is_set()):
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=cfg.seed, multivariate=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
        )

        def objective(trial: optuna.Trial) -> float:
            if cancel_event and cancel_event.is_set():
                trial.study.stop()
                raise optuna.TrialPruned()
            params = _suggest_params(trial, cfg.model_code)
            res = _evaluate_cv_params(
                cfg.model_code, params, X_dev, y_dev, groups_dev,
                cfg, cfg.cv_folds, base_estimators, cancel_event
            )
            if cancel_event and cancel_event.is_set():
                trial.study.stop()
                raise optuna.TrialPruned()
            trial.set_user_attr("metrics", res)
            trial_history.append({"trial": trial.number + 1, **res, **params})
            if progress_callback:
                progress_callback(trial.number + 1, cfg.n_trials, res)
            return res["objective"]

        study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout_seconds)
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if completed:
            best_params = study.best_params
            cv_summary = study.best_trial.user_attrs.get("metrics", {})
    elif not (cancel_event and cancel_event.is_set()):
        cv_summary = _evaluate_cv_params(
            cfg.model_code, {}, X_dev, y_dev, groups_dev, cfg, cfg.cv_folds, base_estimators, cancel_event
        )

    oof_raw_probs: np.ndarray | None = None
    if not (cancel_event and cancel_event.is_set()) and len(X_dev) >= 10 and len(np.unique(y_dev)) == 2:
        oof_raw_probs = np.full(len(X_dev), float(y_dev.mean()), dtype=float)
        oof_splitter = _make_splitter(cfg.cv_folds, groups_dev if cfg.use_group_cv else None, cfg.seed)
        oof_split_arg = groups_dev if (cfg.use_group_cv and isinstance(oof_splitter, StratifiedGroupKFold)) else None
        pos_w_cv = float((y_dev == 0).sum() / max((y_dev == 1).sum(), 1))
        feat_cols = list(X_dev.columns)
        for tr_i, va_i in oof_splitter.split(X_dev, y_dev, oof_split_arg):
            if cancel_event and cancel_event.is_set():
                break
            X_tr_f, y_tr_f = X_dev.iloc[tr_i], y_dev.iloc[tr_i]
            X_va_f, y_va_f = X_dev.iloc[va_i], y_dev.iloc[va_i]
            if len(np.unique(y_tr_f)) < 2:
                continue
            est_f = _build_estimator_from_params(
                cfg.model_code, best_params, cfg, pos_w_cv, feat_cols, base_estimators
            )
            if cfg.model_code == "M3":
                pre_f = build_preprocessor(feat_cols, cfg.scaler_type, cfg.imputer_type, True)
                X_tr_fp = pre_f.fit_transform(X_tr_f, y_tr_f)
                X_va_fp = pre_f.transform(X_va_f)
                est_f.fit(X_tr_fp, y_tr_f, eval_set=[(X_va_fp, y_va_f)], verbose=False)
                oof_raw_probs[va_i] = est_f.predict_proba(X_va_fp)[:, 1]
            else:
                est_f.fit(X_tr_f, y_tr_f)
                oof_raw_probs[va_i] = est_f.predict_proba(X_va_f)[:, 1]

    pos_weight = float((y_dev == 0).sum() / max((y_dev == 1).sum(), 1))
    final_est = _build_estimator_from_params(
        cfg.model_code, best_params, cfg, pos_weight, list(X_dev.columns), base_estimators
    )
    if cfg.model_code == "M3":
        final_est.set_params(early_stopping_rounds=None)
        final_est = _wrap_with_imbalance_pipeline(list(X_dev.columns), final_est, cfg)

    if not (cancel_event and cancel_event.is_set()):
        final_est.fit(X_dev, y_dev)

    elapsed = round(time.perf_counter() - t0, 2)
    return OptimizationResult(
        model_code=cfg.model_code,
        best_params=best_params,
        best_estimator=final_est,
        cv_summary=cv_summary,
        trial_history=trial_history,
        nested_outer_scores=nested_outer_scores,
        oof_raw_probs=oof_raw_probs,
        elapsed_seconds=elapsed,
        cancelled=bool(cancel_event and cancel_event.is_set()),
    )
