"""
Modelo M2: Random Forest (Interacciones y Relaciones No Lineales).
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from maternoai.config import RANDOM_SEED
from maternoai.models.base import BaseModel


class RandomForestModel(BaseModel):
    def __init__(self, n_estimators: int = 150, max_depth: int = 12):
        super().__init__(
            code="M2",
            name="Random Forest Multivariable",
            model_type="Individual",
            algorithm="Random Forest",
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.estimator = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RandomForestModel:
        self.feature_names = list(X.columns)
        self.estimator.fit(X, y)
        self.is_fitted = True
        return self
