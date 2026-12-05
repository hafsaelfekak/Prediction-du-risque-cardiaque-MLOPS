"""Download the UCI Heart Disease (Cleveland) file."""

from pathlib import Path
from urllib.request import urlretrieve

URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
target = Path(__file__).resolve().parents[1] / "data" / "raw" / "processed.cleveland.data"
target.parent.mkdir(parents=True, exist_ok=True)
urlretrieve(URL, target)
print(f"Saved {target} ({len(target.read_text().splitlines())} rows)")
