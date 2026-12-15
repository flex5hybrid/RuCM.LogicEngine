import numpy as np
import pytest

from rle.assets import verified
from rle.engine import features
from train import clean, rows


def test_leakage():
    first = ("train", "en", "claim", "The window is open despite the very cold weather")
    assert list(
        clean(
            [
                first,
                ("test", "en", "claim", first[3].upper() + "!"),
                ("external", "en", "claim", first[3] + "s"),
            ]
        )
    ) == [("train", "en", "claim", first[3].lower())]


def test_sources():
    data = list(rows())
    assert sum(1 for s, l, _, _ in data if (s, l) == ("external", "ru")) == 21
    assert {label for s, l, label, _ in data if s == "train" and l == "ru"} == {
        "non_claim",
        "fallacy",
        "no_fallacy",
    }


def test_normalization():
    np.testing.assert_array_equal(features(" ПРИВЕТ   мир"), features("привет мир"))


def test_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr("rle.assets.ROOT", tmp_path)
    (tmp_path / "model.onnx").write_bytes(b"bad")
    with pytest.raises(ValueError):
        verified("model.onnx")
