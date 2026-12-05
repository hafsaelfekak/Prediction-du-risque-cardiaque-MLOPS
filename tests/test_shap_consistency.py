import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.base import clone

from heart.config import MODELS_DIR, load_config
from heart.explain import global_importance, rank_correlation, shap_values, topk_overlap


def test_additivity(artifacts, splits):
    """Base value + sum of SHAP values must equal the model's raw output."""
    model, X = artifacts[0], splits[1]
    values, base = shap_values(model, X)
    margin = model.predict(X, output_margin=True)
    np.testing.assert_allclose(base + values.sum(axis=1), margin, atol=1e-4)


def test_deterministic(artifacts, splits):
    model, X = artifacts[0], splits[1]
    np.testing.assert_allclose(shap_values(model, X)[0], shap_values(model, X)[0])


def test_ranking_stable_under_resampling(artifacts, splits):
    """Retraining on bootstrap samples should keep a similar feature ranking."""
    model, (X_train, X_test, y_train, _) = artifacts[0], splits
    cfg = load_config()
    reference = global_importance(model, X_test)
    rng = np.random.default_rng(cfg["seed"])
    correlations, overlaps = [], []
    for _ in range(10):
        idx = rng.integers(0, len(X_train), len(X_train))
        other = clone(model).fit(X_train.iloc[idx], y_train.iloc[idx])
        importance = global_importance(other, X_test)
        correlations.append(rank_correlation(reference, importance))
        overlaps.append(topk_overlap(reference, importance, cfg["shap"]["top_k"]))
    assert np.median(correlations) >= cfg["shap"]["min_rank_correlation"]
    assert np.median(overlaps) >= cfg["shap"]["min_topk_overlap"]


def recorded():
    return (pd.read_csv(MODELS_DIR / "shap_samples.csv"),
            pd.read_csv(MODELS_DIR / "shap_reference.csv"))


def test_loaded_explainer_matches_training_values(artifacts, explainer):
    """The explainer reloaded from MLflow format must reproduce the training SHAP values."""
    samples, reference = recorded()
    np.testing.assert_allclose(explainer.shap_values(samples), reference.to_numpy(), atol=1e-5)
    base = float(np.ravel(explainer.expected_value)[0])
    assert np.isclose(base, artifacts[1]["shap_base_value"])


def test_loaded_explainer_ranking_matches_training(artifacts, explainer):
    """SHAP ranking check, run as a dedicated CI step."""
    samples, reference = recorded()
    current = pd.DataFrame(explainer.shap_values(samples), columns=samples.columns).abs().mean()
    expected = reference.abs().mean()
    cfg = load_config()["shap"]
    assert rank_correlation(expected, current) >= 0.99
    assert topk_overlap(expected, current, 3) == 1.0
    assert topk_overlap(expected, current, cfg["top_k"]) == 1.0


def test_loaded_explainer_matches_model(artifacts, explainer):
    """Catches an explainer that does not belong to the deployed model."""
    samples, _ = recorded()
    total = np.ravel(explainer.expected_value)[0] + explainer.shap_values(samples).sum(axis=1)
    np.testing.assert_allclose(total, artifacts[0].predict(samples, output_margin=True), atol=1e-4)


def test_registered_explainer_matches_training_values(artifacts):
    """Reload the version stored in the MLflow registry and compare."""
    cfg = load_config()["mlflow"]
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    version = artifacts[1]["explainer_version"]
    registered = mlflow.pyfunc.load_model(f"models:/{cfg['explainer_name']}/{version}")
    samples, reference = recorded()
    np.testing.assert_allclose(
        registered.predict(samples).to_numpy(), reference.to_numpy(), atol=1e-5
    )


def test_native_mlflow_explainer_reloads(artifacts):
    """Reload the explainer saved with mlflow.shap.log_explainer."""
    import mlflow.shap

    mlflow.set_tracking_uri(load_config()["mlflow"]["tracking_uri"])
    native = mlflow.shap.load_explainer(artifacts[1]["native_explainer_uri"])
    samples, reference = recorded()
    np.testing.assert_allclose(native.shap_values(samples), reference.to_numpy(), atol=1e-5)