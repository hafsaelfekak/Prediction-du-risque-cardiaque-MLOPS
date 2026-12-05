import pytest

from heart.artifacts import load_artifacts, load_explainer
from heart.config import MODELS_DIR
from heart.data import load_data, split


@pytest.fixture(scope="session")
def splits():
    return split(load_data())


@pytest.fixture(scope="session")
def artifacts():
    if not (MODELS_DIR / "model.json").exists():
        pytest.fail("No model found. Run: python -m heart.train")
    return load_artifacts()


@pytest.fixture(scope="session")
def explainer(artifacts):
    return load_explainer()
