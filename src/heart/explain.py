"""SHAP explanations and explanation-stability measures."""

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr


def shap_values(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return SHAP values (log-odds scale) and the base value."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    base = float(np.ravel(explainer.expected_value)[0])
    return np.asarray(values), base


def global_importance(model, X: pd.DataFrame) -> pd.Series:
    values, _ = shap_values(model, X)
    return pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)


def shares(importance: pd.Series) -> pd.Series:
    return importance / importance.sum()


def rank_correlation(a: pd.Series, b: pd.Series) -> float:
    return float(spearmanr(a, b.loc[a.index]).statistic)


def topk_overlap(a: pd.Series, b: pd.Series, k: int) -> float:
    top_a = set(a.sort_values(ascending=False).head(k).index)
    top_b = set(b.sort_values(ascending=False).head(k).index)
    return len(top_a & top_b) / k


class ExplainerModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper, so the explainer can be registered and versioned like a model.

    mlflow.shap.log_explainer is not used: with shap 0.54.1 and MLflow 3.18.0
    the explainer it saves fails to reload.
    """

    def load_context(self, context):
        self.explainer = joblib.load(context.artifacts["explainer"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        values = self.explainer.shap_values(model_input)
        return pd.DataFrame(values, columns=model_input.columns)
