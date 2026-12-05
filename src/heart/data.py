"""Loading, validation and splitting of the UCI Cleveland dataset."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from heart.config import ROOT, load_config

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = [f for f in FEATURES if f not in CONTINUOUS]
TARGET = "target"

# Plausibility limits (data contract), also enforced by the API
RANGES = {
    "age": (18, 100), "sex": (0, 1), "cp": (1, 4), "trestbps": (70, 250),
    "chol": (100, 600), "fbs": (0, 1), "restecg": (0, 2), "thalach": (60, 220),
    "exang": (0, 1), "oldpeak": (0, 10), "slope": (1, 3), "ca": (0, 3), "thal": (3, 7),
}


def data_path() -> Path:
    return ROOT / load_config()["data"]["path"]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(path: Path | None = None) -> pd.DataFrame:
    path = path or data_path()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See the data section of the guide.")
    df = pd.read_csv(path, header=None, names=[*FEATURES, TARGET], na_values="?")
    df = df.astype(float)
    df[TARGET] = (df[TARGET] > 0).astype(int)  # 0 = no disease, 1-4 = disease
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for col, (low, high) in RANGES.items():
        values = df[col].dropna()
        if not values.between(low, high).all():
            raise ValueError(f"Column {col} has values outside [{low}, {high}]")
    if df[TARGET].nunique() != 2:
        raise ValueError("Target must contain both classes")


def split(df: pd.DataFrame):
    cfg = load_config()
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=cfg["data"]["test_size"],
        stratify=df[TARGET], random_state=cfg["seed"],
    )
