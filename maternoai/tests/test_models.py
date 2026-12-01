import numpy as np

from maternoai.models.m1_logreg import LogisticRegressionModel
from maternoai.models.m2_rf import RandomForestModel
from maternoai.models.m3_xgb import XGBoostModel
from maternoai.models.m4_stacking import StackingHybridModel
from maternoai.models.m5_bayes_boost import BayesBoostHybridModel


def test_m1_logreg(sample_features_df, sample_target_series):
    m = LogisticRegressionModel()
    m.fit(sample_features_df, sample_target_series)
    assert m.is_fitted
    probs = m.predict_proba(sample_features_df)
    assert len(probs) == len(sample_features_df)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_m2_rf(sample_features_df, sample_target_series):
    m = RandomForestModel(n_estimators=10, max_depth=5)
    m.fit(sample_features_df, sample_target_series)
    assert m.is_fitted
    preds = m.predict(sample_features_df)
    assert len(preds) == len(sample_features_df)


def test_m3_xgb(sample_features_df, sample_target_series):
    m = XGBoostModel(n_estimators=10, max_depth=3)
    m.fit(sample_features_df, sample_target_series)
    assert m.is_fitted
    probs = m.predict_proba(sample_features_df)
    assert len(probs) == len(sample_features_df)


def test_m4_stacking(sample_features_df, sample_target_series):
    m = StackingHybridModel()
    m.fit(sample_features_df, sample_target_series)
    assert m.is_fitted
    probs = m.predict_proba(sample_features_df)
    assert len(probs) == len(sample_features_df)


def test_m5_bayes_boost(sample_features_df, sample_target_series):
    m = BayesBoostHybridModel(n_iter=10)
    m.fit(sample_features_df, sample_target_series)
    assert m.is_fitted
    probs = m.predict_proba(sample_features_df)
    assert len(probs) == len(sample_features_df)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
