import numpy as np

from maternoai.models.metrics import compute_clinical_metrics, compute_dca_curve
from maternoai.models.stats_tests import bootstrap_ci, delong_roc_test, mcnemar_test


def test_compute_clinical_metrics():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1])
    metrics = compute_clinical_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["sensibilidad"] == 1.0
    assert metrics["brier_score"] < 0.10


def test_dca_curve():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1])
    thresholds, nb_model, nb_all = compute_dca_curve(y_true, y_prob)
    assert len(thresholds) > 0
    assert len(nb_model) == len(thresholds)


def test_delong_test():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0] * 5)
    y_prob_a = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1] * 5)
    y_prob_b = np.array([0.4, 0.6, 0.5, 0.5, 0.4, 0.6, 0.5, 0.4] * 5)
    auc_a, auc_b, p_val = delong_roc_test(y_true, y_prob_a, y_prob_b)
    assert auc_a > auc_b
    assert 0.0 <= p_val <= 1.0


def test_mcnemar_and_bootstrap():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0] * 5)
    y_pred_a = (np.random.rand(40) > 0.5).astype(int)
    y_pred_b = (np.random.rand(40) > 0.5).astype(int)
    chi2, p_val = mcnemar_test(y_true, y_pred_a, y_pred_b)
    assert chi2 >= 0
    assert 0.0 <= p_val <= 1.0

    ci = bootstrap_ci(y_true, np.random.rand(40), n_bootstraps=50)
    assert "roc_auc_ci95" in ci
