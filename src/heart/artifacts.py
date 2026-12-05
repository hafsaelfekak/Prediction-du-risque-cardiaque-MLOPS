"""Loading of the files exported by training."""

import json

import joblib
import pandas as pd
from xgboost import XGBClassifier

from heart.config import MODELS_DIR

EXPLAINER_PATH = MODELS_DIR / "explainer.joblib"


def load_artifacts():
    model = XGBClassifier()
    model.load_model(MODELS_DIR / "model.json")
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    reference = pd.read_csv(MODELS_DIR / "reference.csv")
    return model, metadata, reference


def load_explainer():
    """Load the explainer saved at training (same file as the one versioned in MLflow).

    joblib files can execute code: only load files produced by your own pipeline.
    """
    return joblib.load(EXPLAINER_PATH)
