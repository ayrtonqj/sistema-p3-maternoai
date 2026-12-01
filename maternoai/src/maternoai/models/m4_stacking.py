"""
Modelo M4: Stacking Ensemble Híbrido (Random Forest + XGBoost + Logistic Regression -> Meta LR).
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from maternoai.config import RANDOM_SEED
from maternoai.models.base import BaseModel


class StackingHybridModel(BaseModel):
    def __init__(self):
        super().__init__(
            code="M4",
            name="Stacking Ensemble (RF + XGB + LR -> Meta-LR)",
            model_type="Híbrido",
            algorithm="Stacking Ensemble",
        )
        estimators = [
            ("lr", Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED, class_weight="balanced"))
            ])),
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_SEED, n_jobs=-1)),
            ("xgb", XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=RANDOM_SEED, eval_metric="logloss", n_jobs=-1))
        ]
        meta_learner = LogisticRegression(C=0.5, random_state=RANDOM_SEED)

        self.estimator = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_learner,
            cv=3,
            n_jobs=-1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> StackingHybridModel:
        self.feature_names = list(X.columns)
        self.estimator.fit(X, y)
        self.is_fitted = True
        return self
