"""
Modelo M1: Regresión Logística Regularizada (Referencia Interpretable).
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from maternoai.config import RANDOM_SEED
from maternoai.models.base import BaseModel


class LogisticRegressionModel(BaseModel):
    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        super().__init__(
            code="M1",
            name="Regresión Logística Calibrada",
            model_type="Individual",
            algorithm="Logistic Regression",
        )
        self.C = C
        self.max_iter = max_iter
        self.estimator = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                random_state=RANDOM_SEED,
                class_weight="balanced",
                solver="lbfgs"
            ))
        ])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LogisticRegressionModel:
        self.feature_names = list(X.columns)
        self.estimator.fit(X, y)
        self.is_fitted = True
        return self
