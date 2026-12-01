import numpy as np
import pandas as pd

from maternoai.models.fairness import evaluate_fairness_rural_urban, evaluate_regional_fairness


def test_fairness_rural_urban():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.2, 0.8, 0.3, 0.7, 0.1, 0.9, 0.4, 0.6])
    is_rural = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    res = evaluate_fairness_rural_urban(y_true, y_prob, is_rural)
    assert "tpr_rural" in res
    assert "tpr_urban" in res
    assert "disparity_ratio_tpr" in res
    assert res["disparity_ratio_tpr"] > 0


def test_regional_fairness():
    df = pd.DataFrame({
        "region_Costa": [1] * 30 + [0] * 30,
        "region_Sierra": [0] * 30 + [1] * 30,
    })
    y_true = np.array([0, 1] * 30)
    y_prob = np.random.uniform(0.1, 0.9, 60)
    res_df = evaluate_regional_fairness(df, y_true, y_prob)
    assert isinstance(res_df, pd.DataFrame)
