from sklearn.metrics import roc_auc_score

from heart.config import load_config


def test_probabilities_are_valid(artifacts, splits):
    proba = artifacts[0].predict_proba(splits[1])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_quality_gate(artifacts, splits):
    model, meta, _ = artifacts
    _, X_test, _, y_test = splits
    gate = load_config()["quality_gate"]
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) >= gate["min_test_roc_auc"]
    assert meta["test_metrics"]["recall"] >= gate["min_test_recall"]
