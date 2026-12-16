import hashlib
import json
import warnings
from pathlib import Path

import joblib
import pytest
from sklearn.exceptions import InconsistentVersionWarning

from preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
INFO = json.loads((ROOT / "models" / "model_info.json").read_text(encoding="utf-8"))
EXAMPLE = "Aplikasinya sering error pas mau absen, tolong diperbaiki dong"


@pytest.mark.parametrize("family", ["nb", "svm"])
def test_model_file_matches_checksum(family):
    path = ROOT / "models" / f"{family}.joblib"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == INFO["models"][family]["sha256"]


@pytest.mark.parametrize("family", ["nb", "svm"])
def test_model_loads_and_classifies_example_as_negative(family):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        obj = joblib.load(ROOT / "models" / f"{family}.joblib")
    assert obj["name"] == INFO["models"][family]["configuration"]
    pred = obj["pipeline"].predict([preprocess(EXAMPLE)])
    assert list(pred) == ["negative"]


@pytest.mark.parametrize("family", ["nb", "svm"])
def test_model_returns_known_labels(family):
    pipe = joblib.load(ROOT / "models" / f"{family}.joblib")["pipeline"]
    texts = [preprocess(t) for t in ["Sangat membantu kuliah", "Tolong tambah fitur", "lemot banget"]]
    assert set(pipe.predict(texts)) <= {"negative", "neutral", "positive"}
