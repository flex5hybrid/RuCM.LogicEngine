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


def test_external_pairs():
    from evaluate_nli import records

    ru = list(records("ru"))
    assert len(ru) == 307
    assert {r[2] for r in ru} == {"entailment", "not_entailment"}
    assert {r[2] for r in records("en")} == {"entailment", "contradiction", "neutral"}


def test_original_logits_preserved():
    from rle.engine import Encoder, session

    encoder = Encoder()
    original = session(verified("model.onnx"))
    inputs = encoder.inputs(encoder.tokenizer.encode("Кот спит.", "Кот не спит.").ids)
    np.testing.assert_allclose(
        original.run(None, inputs)[0], encoder.nli.run(["logits"], inputs)[0], atol=1e-4
    )
