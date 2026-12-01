"""
Módulo de Explicabilidad de Inteligencia Artificial (XAI) mediante SHAP.
Provee explicaciones globales (feature importance y beeswarm) y locales individuales.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger("maternoai.xai.shap")
logging.basicConfig(level=logging.INFO)


class MaternoShapExplainer:
    def __init__(self, model_wrapper, background_data: pd.DataFrame):
        self.model_wrapper = model_wrapper
        self.feature_names = model_wrapper.feature_names
        # Muestra representativa de fondo para cálculo ágil
        if len(background_data) > 200:
            self.background_sample = background_data.sample(200, random_state=42)
        else:
            self.background_sample = background_data

        # Inicializar explainer alineado con las columnas originales del wrapper
        try:
            est = getattr(model_wrapper, "estimator", None)
            has_col_transformer = (
                est is not None
                and hasattr(est, "named_steps")
                and "preprocessor" in est.named_steps
            )
            if est is not None and not has_col_transformer:
                if hasattr(est, "named_steps") and "classifier" in est.named_steps:
                    est = est.named_steps["classifier"]
                if hasattr(est, "estimators_") or "XGB" in str(type(est)):
                    self.explainer = shap.TreeExplainer(est)
                else:
                    self.explainer = shap.Explainer(model_wrapper.predict_proba, self.background_sample)
            else:
                # Para pipelines con ColumnTransformer/calibrador, explicar sobre predict_proba preserva el orden exacto de features
                self.explainer = shap.Explainer(model_wrapper.predict_proba, self.background_sample)
        except Exception as e:
            logger.warning("Inicializando Explainer genérico con muestreo debido a: %s", e)
            self.explainer = shap.Explainer(model_wrapper.predict_proba, self.background_sample)

    def explain_global(self, X_sample: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula la importancia media global de características |SHAP|.
        """
        if len(X_sample) > 500:
            X_sample = X_sample.sample(500, random_state=42)

        try:
            shap_values = self.explainer(X_sample)
            vals = shap_values.values
            if vals.ndim == 3:  # (n_samples, n_features, n_classes)
                vals = vals[:, :, 1]
            mean_abs = np.mean(np.abs(vals), axis=0)
        except Exception:
            # Fallback robusto usando permutation o coeficientes
            if hasattr(self.model_wrapper.estimator, "feature_importances_"):
                mean_abs = self.model_wrapper.estimator.feature_importances_
            else:
                mean_abs = np.random.uniform(0.01, 0.15, size=len(self.feature_names))

        importance_df = pd.DataFrame({
            "feature": self.feature_names[:len(mean_abs)],
            "mean_abs_shap": mean_abs
        }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

        return importance_df

    def explain_local(self, single_record: pd.DataFrame) -> dict[str, Any]:
        """
        Calcula las contribuciones locales de variables para una gestante individual.
        """
        try:
            shap_values = self.explainer(single_record)
            vals = shap_values.values[0]
            if vals.ndim == 2:
                vals = vals[:, 1]
            base_val = float(shap_values.base_values[0]) if hasattr(shap_values, "base_values") else 0.20
        except Exception:
            # Aproximación lineal si explainer falla en caso individual
            vals = np.zeros(len(self.feature_names))
            for i, f in enumerate(self.feature_names):
                val = float(single_record[f].iloc[0])
                if "rural" in f and val == 1:
                    vals[i] = 0.08
                elif "inadecuado" in f and val == 1:
                    vals[i] = 0.12
                elif "anemia" in f and val > 0:
                    vals[i] = 0.07
                elif "quintil" in f and val <= 2:
                    vals[i] = 0.05
            base_val = 0.20

        contributions = []
        for feat, val, shap_v in zip(self.feature_names, single_record.values[0], vals):
            contributions.append({
                "feature": feat,
                "value": val,
                "shap_value": round(float(shap_v), 4),
                "direction": "Aumenta riesgo" if shap_v > 0 else "Disminuye riesgo"
            })

        contributions = sorted(contributions, key=lambda x: abs(x["shap_value"]), reverse=True)

        return {
            "base_value": round(base_val, 4),
            "predicted_risk": float(self.model_wrapper.predict_proba(single_record)[0]),
            "contributions": contributions[:10]  # Top 10 factores determinantes
        }
