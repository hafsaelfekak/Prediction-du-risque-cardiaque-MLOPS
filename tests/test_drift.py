from heart.data import CONTINUOUS
from monitoring.drift_report import analyse, psi, simulate


def test_psi_zero_on_identical_data(artifacts):
    reference = artifacts[2]
    for col in CONTINUOUS:
        assert psi(reference[col], reference[col], 5, False) < 1e-9


def test_identical_batch_raises_no_alert(artifacts, explainer):
    model, meta, reference = artifacts
    result = analyse(model, explainer, reference, reference, meta["threshold"])
    assert not any(result["alerts"].values())


def test_strong_shift_is_detected(artifacts, explainer):
    model, meta, reference = artifacts
    batch = simulate(reference, 1.0, "cholesterol", 100, 1)
    result = analyse(model, explainer, reference, batch, meta["threshold"])
    assert "chol" in result["drifted_features"]
    assert set(result["shap_psi"]) == set(result["shap_ks_statistic"])
