"""
Modelo M3: XGBoost (Optimización en Datos Tabulares Heterogéneos).
"""

from __future__ import annotations

import pandas as pd
from xgboost import XGBClassifier

from maternoai.config import RANDOM_SEED
from maternoai.models.base import BaseModel


class XGBoostModel(BaseModel):
    def __init__(self, n_estimators: int = 150, max_depth: int = 5, learning_rate: float = 0.08):
        super().__init__(
            code="M3",
            name="XGBoost Classifier",
            model_type="Individual",
            algorithm="XGBoost",
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.estimator = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            n_jobs=-1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> XGBoostModel:
        self.feature_names = list(X.columns)
        # Calcular ponderación scale_pos_weight
        neg_count = (y == 0).sum()
        pos_count = (y == 1).sum()
        if pos_count > 0:
            self.estimator.scale_pos_weight = neg_count / pos_count
        self.estimator.fit(X, y)
        self.is_fitted = True
        return self
