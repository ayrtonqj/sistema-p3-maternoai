"""
Modelo M5: Bayesian Network + Gradient Boosting (Híbrido Probabilístico y No Lineal).
Delega en OOFBayesBoostClassifier para garantizar estimación Out-of-Fold del prior
bayesiano (cero fuga de información hacia Capa B) y Early Stopping en Capa B.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from maternoai.config import RANDOM_SEED
from maternoai.models.base import BaseModel
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier

logger = logging.getLogger("maternoai.models.m5")


class BayesBoostHybridModel(BaseModel):
    def __init__(self, n_iter: int = 150, learning_rate: float = 0.08, m_smoothing: float = 10.0):
        super().__init__(
            code="M5",
            name="Bayesian Network + Gradient Boosting Híbrido",
            model_type="Híbrido",
            algorithm="BayesNet + GradientBoosting",
        )
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.m_smoothing = m_smoothing
        self.estimator = OOFBayesBoostClassifier(
            m_smoothing=m_smoothing,
            learning_rate=learning_rate,
            max_iter=n_iter,
            random_state=RANDOM_SEED,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> BayesBoostHybridModel:
        self.feature_names = list(X.columns)
        logger.info("Entrenando M5 (OOF BayesNet DAG + HistGradientBoosting)...")
        self.estimator.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("El modelo M5 no ha sido entrenado.")
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs >= 0.50).astype(int)
