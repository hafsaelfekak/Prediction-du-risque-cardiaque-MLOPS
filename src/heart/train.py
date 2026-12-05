"""Training with cross-validation, MLflow tracking, quality gate and export."""

import json
import sys
from datetime import UTC, datetime

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import mlflow.shap
import numpy as np
import pandas as pd
import shap
from mlflow import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from heart.artifacts import EXPLAINER_PATH
from heart.config import MODELS_DIR, REPORTS_DIR, ROOT, load_config
from heart.data import data_path, file_sha256, load_data, split
from heart.explain import ExplainerModel, global_importance, shap_values
from heart.model_card import write_model_card


def pick_threshold(y_true, proba, target_recall: float) -> float:
    """Highest threshold that still reaches the target recall."""
    _, tpr, thresholds = roc_curve(y_true, proba)
    return float(thresholds[np.argmax(tpr >= target_recall)])


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "recall": float(recall_score(y_true, pred)),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, proba)),
        "false_negatives": int(fn),
        "false_positives": int(fp),
    }


def bootstrap_auc_ci(y_true, proba, seed: int, runs: int = 1000) -> list[float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = []
    while len(scores) < runs:
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            scores.append(roc_auc_score(y_true[idx], proba[idx]))
    return [float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))]


def subgroup_metrics(X, y, proba, threshold: float) -> dict:
    groups = {
        "female": X["sex"] == 0, "male": X["sex"] == 1,
        "age_under_55": X["age"] < 55, "age_55_plus": X["age"] >= 55,
    }
    out = {}
    for name, mask in groups.items():
        m = mask.to_numpy()
        yy, pred = y.to_numpy()[m], (proba[m] >= threshold).astype(int)
        out[name] = {
            "n": int(m.sum()),
            "positives": int(yy.sum()),
            "recall": float(recall_score(yy, pred, zero_division=0)),
            "precision": float(precision_score(yy, pred, zero_division=0)),
        }
    return out


def main() -> int:
    cfg = load_config()
    seed = cfg["seed"]
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = split(load_data())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    base = XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=1)
    search = GridSearchCV(base, cfg["model"], scoring="roc_auc", cv=cv, n_jobs=-1)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with mlflow.start_run() as run:
        search.fit(X_train, y_train)
        model = search.best_estimator_

        # Threshold chosen on out-of-fold predictions, never on the test set
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        threshold = pick_threshold(y_train, oof, cfg["decision"]["target_recall"])

        proba = model.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, proba, threshold)
        ci = bootstrap_auc_ci(y_test, proba, seed)
        importance = global_importance(model, X_train)
        groups = subgroup_metrics(X_test, y_test, proba, threshold)

        data_hash = file_sha256(data_path())
        mlflow.log_params({**search.best_params_, "seed": seed, "threshold": threshold})
        mlflow.log_metric("cv_roc_auc", float(search.best_score_))
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.set_tag("data_sha256", data_hash)

        values, _ = shap_values(model, X_train)
        shap.summary_plot(values, X_train, show=False)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=150)
        plt.close("all")

        gate = cfg["quality_gate"]
        passed = (
            metrics["roc_auc"] >= gate["min_test_roc_auc"]
            and metrics["recall"] >= gate["min_test_recall"]
        )

        metadata = {
            "run_id": run.info.run_id,
            "trained_at": datetime.now(UTC).isoformat(),
            "data_sha256": data_hash,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "best_params": search.best_params_,
            "cv_roc_auc": float(search.best_score_),
            "threshold": threshold,
            "test_metrics": metrics,
            "test_roc_auc_ci95": ci,
            "subgroups": groups,
            "shap_importance": importance.to_dict(),
            "quality_gate_passed": passed,
        }

        info = mlflow.xgboost.log_model(
            model, name="model", input_example=X_train.head(3),
            registered_model_name=cfg["mlflow"]["model_name"],
        )
        metadata["model_version"] = str(info.registered_model_version)
        # The explainer is versioned as an MLOps asset, next to the model
        explainer = shap.TreeExplainer(model)
                # SHAP 0.54.1 saves an empty "data" field that it cannot read back: remove it
        native = shap.TreeExplainer(model)
        del native.data
        native_info = mlflow.shap.log_explainer(native, name="shap_explainer_native")
        metadata["native_explainer_uri"] = native_info.model_uri
        joblib.dump(explainer, EXPLAINER_PATH)
        explainer_info = mlflow.pyfunc.log_model(
            name="explainer", python_model=ExplainerModel(),
            artifacts={"explainer": str(EXPLAINER_PATH)},
            registered_model_name=cfg["mlflow"]["explainer_name"],
        )
        metadata["explainer_version"] = str(explainer_info.registered_model_version)

        # SHAP values recorded at training time, used by the consistency test
        X_test.to_csv(MODELS_DIR / "shap_samples.csv", index=False)
        pd.DataFrame(explainer.shap_values(X_test), columns=X_test.columns).to_csv(
            MODELS_DIR / "shap_reference.csv", index=False
        )
        metadata["shap_base_value"] = float(np.ravel(explainer.expected_value)[0])

        client = MlflowClient()
        for name, version in [
            (cfg["mlflow"]["model_name"], info.registered_model_version),
            (cfg["mlflow"]["explainer_name"], explainer_info.registered_model_version),
        ]:
            client.set_model_version_tag(name, version, "run_id", run.info.run_id)
            if passed:
                client.set_registered_model_alias(name, "champion", version)

        model.save_model(MODELS_DIR / "model.json")
        (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
        X_train.assign(target=y_train).to_csv(MODELS_DIR / "reference.csv", index=False)
        write_model_card(metadata, REPORTS_DIR / "model_card.md")
        for name in ["metadata.json", "shap_samples.csv", "shap_reference.csv"]:
            mlflow.log_artifact(str(MODELS_DIR / name))
        mlflow.log_artifacts(str(REPORTS_DIR), artifact_path="reports")
        mlflow.log_artifact(str(ROOT / "config.yaml"))

    print(json.dumps({"metrics": metrics, "auc_ci95": ci, "threshold": threshold}, indent=2))
    if not passed:
        print("Quality gate FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
