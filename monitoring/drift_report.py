"""Drift report: input data, SHAP distributions (PSI and KS), decisions and performance."""

import json

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp
from sklearn.metrics import recall_score, roc_auc_score

from heart.artifacts import load_artifacts, load_explainer
from heart.config import REPORTS_DIR, load_config
from heart.data import CATEGORICAL, CONTINUOUS, FEATURES, RANGES
from heart.explain import rank_correlation, shares

EPS = 1e-4


def psi(reference: pd.Series, current: pd.Series, bins: int, categorical: bool) -> float:
    ref, cur = reference.dropna(), current.dropna()
    if categorical:
        levels = sorted(set(ref) | set(cur))
        p = np.array([(ref == v).mean() for v in levels])
        q = np.array([(cur == v).mean() for v in levels])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        inner = edges[1:-1]
        n = len(inner) + 1
        p = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n) / len(ref)
        q = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n) / len(cur)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def shap_frame(explainer, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(explainer.shap_values(X[FEATURES]), columns=FEATURES)


def statistics(model, explainer, reference: pd.DataFrame, current: pd.DataFrame,
               threshold: float, ref_shap: pd.DataFrame | None = None) -> dict:
    """Raw drift statistics for one batch, without any alert decision."""
    bins = load_config()["drift"]["bins"]
    if ref_shap is None:
        ref_shap = shap_frame(explainer, reference)
    cur_shap = shap_frame(explainer, current)
    data_psi = {c: psi(reference[c], current[c], bins, c in CATEGORICAL) for c in FEATURES}
    shap_psi = {c: psi(ref_shap[c], cur_shap[c], bins, False) for c in FEATURES}
    shap_ks = {c: ks_2samp(ref_shap[c], cur_shap[c]) for c in FEATURES}
    ref_imp, cur_imp = ref_shap.abs().mean(), cur_shap.abs().mean()
    ref_rate = float((model.predict_proba(reference[FEATURES])[:, 1] >= threshold).mean())
    proba = model.predict_proba(current[FEATURES])[:, 1]
    cur_rate = float((proba >= threshold).mean())
    result = {
        "data": max(data_psi.values()),
        "explanation": max(shap_psi.values()),
        "decision": abs(cur_rate - ref_rate),
        "data_psi": data_psi,
        "shap_psi": shap_psi,
        "shap_ks_statistic": {c: float(r.statistic) for c, r in shap_ks.items()},
        "shap_ks_pvalue": {c: float(r.pvalue) for c, r in shap_ks.items()},
        "shap_rank_correlation": rank_correlation(ref_imp, cur_imp),
        "shap_max_share_change": float((shares(cur_imp) - shares(ref_imp)).abs().max()),
        "positive_rate_reference": ref_rate,
        "positive_rate_current": cur_rate,
    }
    # Needs labels. On simulated batches taken from training data, these values are optimistic.
    if "target" in current and current["target"].nunique() == 2:
        result["roc_auc"] = float(roc_auc_score(current["target"], proba))
        result["recall"] = float(recall_score(current["target"], proba >= threshold))
    return result


def calibrate(model, explainer, reference: pd.DataFrame, batch_size: int, threshold: float) -> dict:
    """Alert limits from sampling noise: bootstrap drift-free batches from the reference.

    The three signals get the same false alarm rate, so they can be compared fairly.
    """
    full = load_config()
    cfg = full["drift"]
    rng = np.random.default_rng(full["seed"])
    ref_shap = shap_frame(explainer, reference)
    runs = []
    for _ in range(cfg["calibration_runs"]):
        batch = reference.iloc[rng.integers(0, len(reference), batch_size)]
        runs.append(statistics(model, explainer, reference, batch, threshold, ref_shap))
    q = 1 - cfg["false_alarm_rate"]
    return {k: float(np.quantile([r[k] for r in runs], q))
            for k in ("data", "explanation", "decision")}


def analyse(model, explainer, reference: pd.DataFrame, current: pd.DataFrame,
            threshold: float, limits: dict | None = None) -> dict:
    limits = limits or calibrate(model, explainer, reference, len(current), threshold)
    result = statistics(model, explainer, reference, current, threshold)
    result["batch_size"] = len(current)
    result["limits"] = limits
    result["alerts"] = {k: bool(result[k] > limits[k]) for k in limits}
    result["drifted_features"] = [c for c, v in result["data_psi"].items() if v > limits["data"]]
    result["drifted_explanations"] = [
        c for c, v in result["shap_psi"].items() if v > limits["explanation"]
    ]
    result["data_ks_pvalues"] = {
        c: float(ks_2samp(reference[c].dropna(), current[c].dropna()).pvalue) for c in CONTINUOUS
    }
    return result


def simulate(reference: pd.DataFrame, intensity: float, scenario: str, size: int,
             seed: int) -> pd.DataFrame:
    """Build a synthetic production batch. intensity=0 means no drift."""
    rng = np.random.default_rng(seed)
    batch = reference.iloc[rng.integers(0, len(reference), size)].reset_index(drop=True).copy()
    if scenario == "ageing":
        batch["age"] += round(12 * intensity)
        batch["thalach"] -= round(20 * intensity)
    elif scenario == "cholesterol":
        batch["chol"] += round(80 * intensity)
    elif scenario == "symptoms":
        flip = rng.random(size) < 0.6 * intensity
        batch.loc[flip, "cp"] = 4
        batch.loc[flip, "exang"] = 1
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    for col, (low, high) in RANGES.items():
        batch[col] = batch[col].clip(low, high)
    return batch


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path,
                     numerical: list, categorical: list) -> None:
    definition = DataDefinition(numerical_columns=numerical, categorical_columns=categorical)
    columns = numerical + categorical
    ref = Dataset.from_pandas(reference[columns], data_definition=definition)
    cur = Dataset.from_pandas(current[columns], data_definition=definition)
    Report([DataDriftPreset()]).run(cur, ref).save_html(str(path))


def main() -> None:
    full = load_config()
    cfg, seed = full["drift"], full["seed"]
    model, meta, reference = load_artifacts()
    explainer = load_explainer()
    REPORTS_DIR.mkdir(exist_ok=True)
    size, threshold = cfg["batch_size"], meta["threshold"]
    limits = calibrate(model, explainer, reference, size, threshold)
    ref_shap = shap_frame(explainer, reference)
    rows = []
    for scenario in ["ageing", "cholesterol", "symptoms"]:
        for intensity in [0.0, 0.25, 0.5, 0.75, 1.0]:
            runs = [
                statistics(model, explainer, reference,
                           simulate(reference, intensity, scenario, size, seed + 1 + i),
                           threshold, ref_shap)
                for i in range(cfg["repeats"])
            ]
            row = {"scenario": scenario, "intensity": intensity}
            for key, limit in limits.items():
                row[f"{key}_alert_rate"] = float(np.mean([r[key] > limit for r in runs]))
            for key in ["shap_rank_correlation", "positive_rate_current", "roc_auc", "recall"]:
                row[key] = float(np.mean([r[key] for r in runs]))
            rows.append(row)
        batch = simulate(reference, 1.0, scenario, size, seed)
        evidently_report(reference, batch, REPORTS_DIR / f"drift_data_{scenario}.html",
                         CONTINUOUS, CATEGORICAL)
        evidently_report(ref_shap, shap_frame(explainer, batch),
                         REPORTS_DIR / f"drift_shap_{scenario}.html", FEATURES, [])
        detail = analyse(model, explainer, reference, batch, threshold, limits)
        (REPORTS_DIR / f"drift_{scenario}.json").write_text(json.dumps(detail, indent=2))
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS_DIR / "drift_summary.csv", index=False)
    (REPORTS_DIR / "drift_limits.json").write_text(json.dumps(limits, indent=2))
    print("Alert limits:", {k: round(v, 3) for k, v in limits.items()})
    short = table.rename(columns={"shap_rank_correlation": "rank_corr",
                                  "positive_rate_current": "pos_rate"})
    print(short.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
