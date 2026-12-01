import pandas as pd

from maternoai.models.m1_logreg import LogisticRegressionModel
from maternoai.xai.shap_explainer import MaternoShapExplainer


def test_shap_explainer(sample_features_df, sample_target_series):
    model = LogisticRegressionModel()
    model.fit(sample_features_df, sample_target_series)

    explainer = MaternoShapExplainer(model, sample_features_df.head(20))
    imp_df = explainer.explain_global(sample_features_df.head(20))
    assert isinstance(imp_df, pd.DataFrame)
    assert "mean_abs_shap" in imp_df.columns
    assert len(imp_df) > 0


def test_shap_local(sample_features_df, sample_target_series):
    model = LogisticRegressionModel()
    model.fit(sample_features_df, sample_target_series)

    explainer = MaternoShapExplainer(model, sample_features_df.head(20))
    local_exp = explainer.explain_local(sample_features_df.head(1))
    assert "predicted_risk" in local_exp
    assert "contributions" in local_exp
    assert len(local_exp["contributions"]) > 0
