"""
Calibración probabilística post-hoc (Platt / Isotónica) y selección de umbral clínico
mediante índice de Youden, F-beta (priorizando sensibilidad) o sensibilidad mínima garantizada.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, fbeta_score, roc_curve


class ProbabilityCalibrator:
    def __init__(self, method: str = "isotonic"):
        if method not in {"none", "sigmoid", "isotonic"}:
            raise ValueError(f"Método de calibración no soportado: {method}")
        self.method = method
        self.calibrator_ = None
        self.optimal_threshold_: float = 0.50

    def fit(self, y_val: np.ndarray, probs_val: np.ndarray) -> ProbabilityCalibrator:
        y_val = np.asarray(y_val).astype(int)
        probs_val = np.clip(np.asarray(probs_val, dtype=float), 1e-6, 1.0 - 1e-6)

        if self.method == "isotonic":
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
            self.calibrator_.fit(probs_val, y_val)
        elif self.method == "sigmoid":
            logits = np.log(probs_val / (1.0 - probs_val)).reshape(-1, 1)
            self.calibrator_ = LogisticRegression(C=1e6, solver="lbfgs")
            self.calibrator_.fit(logits, y_val)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        probs = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "none" or self.calibrator_ is None:
            return probs
        if self.method == "isotonic":
            return np.clip(self.calibrator_.predict(probs), 0.0, 1.0)
        logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
        return self.calibrator_.predict_proba(logits)[:, 1]

    def select_threshold(
        self,
        y_val: np.ndarray,
        calibrated_probs_val: np.ndarray,
        criterion: str = "f2",
        min_sensitivity: float = 0.70,
    ) -> float:
        """
        Determina el umbral operativo sobre el conjunto de validación.
        - 'youden': maximiza Sensibilidad + Especificidad - 1
        - 'f2': maximiza F2-score (pondera 2x la sensibilidad frente a falsos negativos)
        - 'min_recall': menor umbral que garantiza >= min_sensitivity maximizando especificidad
        """
        y_val = np.asarray(y_val).astype(int)
        p = np.asarray(calibrated_probs_val, dtype=float)

        if len(np.unique(y_val)) < 2:
            self.optimal_threshold_ = 0.50
            return self.optimal_threshold_

        if criterion == "youden":
            fpr, tpr, thresholds = roc_curve(y_val, p)
            idx = int(np.argmax(tpr - fpr))
            self.optimal_threshold_ = float(np.clip(thresholds[idx], 0.05, 0.90))
        elif criterion == "f2":
            grid = np.linspace(0.05, 0.75, 71)
            scores = [fbeta_score(y_val, (p >= t).astype(int), beta=2.0, zero_division=0) for t in grid]
            self.optimal_threshold_ = float(grid[int(np.argmax(scores))])
        elif criterion == "min_recall":
            fpr, tpr, thresholds = roc_curve(y_val, p)
            valid_idx = np.where(tpr >= min_sensitivity)[0]
            if len(valid_idx) > 0:
                best = valid_idx[int(np.argmin(fpr[valid_idx]))]
                self.optimal_threshold_ = float(np.clip(thresholds[best], 0.05, 0.90))
            else:
                self.optimal_threshold_ = 0.25
        else:
            self.optimal_threshold_ = 0.50

        return self.optimal_threshold_


def compute_calibration_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Calcula métricas formales de calibración (TRIPOD+AI):
    - Brier Score
    - Expected Calibration Error (ECE)
    - Calibration-in-the-large (intercepto logístico)
    - Calibration Slope (pendiente logística)
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    brier = float(brier_score_loss(y_true, y_prob))
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))

    slope, intercept = 1.0, 0.0
    if len(np.unique(y_true)) == 2:
        logits = np.log(y_prob / (1.0 - y_prob)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(logits, y_true)
        slope = float(lr.coef_[0][0])
        intercept = float(lr.intercept_[0])

    return {
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "calibration_slope": round(slope, 4),
        "calibration_intercept": round(intercept, 4),
    }
