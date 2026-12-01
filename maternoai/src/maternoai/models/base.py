"""
Clase base abstracta para modelos de MaternoAI.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from maternoai.config import ARTIFACTS_DIR


class BaseModel(ABC):
    def __init__(self, code: str, name: str, model_type: str, algorithm: str):
        self.code = code
        self.name = name
        self.model_type = model_type  # 'Individual' o 'Híbrido'
        self.algorithm = algorithm
        self.estimator = None
        self.feature_names = []
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseModel:
        """Ajusta el modelo sobre las características y etiquetas."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predice clases binarias (0 o 1)."""
        if not self.is_fitted:
            raise ValueError(f"El modelo {self.code} no ha sido entrenado.")
        return self.estimator.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predice probabilidades calibradas del evento adverso (clase 1)."""
        if not self.is_fitted:
            raise ValueError(f"El modelo {self.code} no ha sido entrenado.")
        if hasattr(self.estimator, "predict_proba"):
            probs = self.estimator.predict_proba(X)
            if probs.ndim == 2:
                return probs[:, 1]
            return probs
        raise NotImplementedError(f"El estimador {self.code} no soporta predict_proba.")

    def save(self, filepath: Path | None = None) -> Path:
        """Serializa el modelo a disco."""
        if filepath is None:
            filepath = ARTIFACTS_DIR / f"{self.code.lower()}_{self.algorithm.lower().replace(' ', '_')}.joblib"
        joblib.dump(self, filepath)
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> BaseModel:
        """Carga el modelo serializado."""
        return joblib.load(filepath)
