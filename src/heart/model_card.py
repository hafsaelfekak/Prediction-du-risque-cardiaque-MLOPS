"""Model card generated automatically at each training run."""

from pathlib import Path


def write_model_card(meta: dict, path: Path) -> None:
    m = meta["test_metrics"]
    low, high = meta["test_roc_auc_ci95"]
    top = list(meta["shap_importance"].items())[:5]
    lines = [
        "# Model card: heart disease risk (XGBoost)",
        "",
        f"- Model version: {meta['model_version']}",
        f"- Explainer version: {meta['explainer_version']}",
        f"- MLflow run: {meta['run_id']}",
        f"- Trained at (UTC): {meta['trained_at']}",
        f"- Data SHA-256: {meta['data_sha256']}",
        f"- Train / test size: {meta['n_train']} / {meta['n_test']}",
        "",
        "## Intended use",
        "Academic decision-support prototype. It is not a medical device and must not",
        "be used for diagnosis or treatment decisions. A clinician stays responsible.",
        "",
        "## Performance (held-out test set)",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in m.items()],
        "",
        f"ROC-AUC 95% bootstrap interval: {low:.3f} to {high:.3f}.",
        f"Cross-validation ROC-AUC: {meta['cv_roc_auc']:.3f}.",
        f"Decision threshold: {meta['threshold']:.3f} (chosen for high recall).",
        "",
        "## Subgroups",
        "| Group | n | Positives | Recall | Precision |",
        "|---|---|---|---|---|",
        *[
            f"| {g} | {s['n']} | {s['positives']} | {s['recall']:.2f} | {s['precision']:.2f} |"
            for g, s in meta["subgroups"].items()
        ],
        "",
        "## Main factors (mean absolute SHAP)",
        *[f"{i}. {f}: {v:.3f}" for i, (f, v) in enumerate(top, 1)],
        "",
        "## Limitations",
        "- Small, old, single-centre dataset; no external validation.",
        "- Subgroup figures rest on very few patients and are indicative only.",
        "- SHAP describes the model's behaviour, not medical causality.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
