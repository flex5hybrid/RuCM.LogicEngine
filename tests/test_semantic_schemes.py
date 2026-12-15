import pytest

from rle.semantic_schemes import (
    HYPOTHESES,
    binary_point,
    calibrate,
    scores_for,
    strongest,
)


def test_semantic_scores_use_all_descriptions():
    calls = []

    def scorer(text, hypothesis):
        calls.append((text, hypothesis))
        return {"entailment": 0.9, "neutral": 0.07, "contradiction": 0.03}

    result = scores_for("An argument", "en", scorer)
    assert list(result) == list(HYPOTHESES["en"])
    assert len(calls) == 6
    assert strongest(result) == "abstain"


def test_incomplete_or_invalid_scores():
    assert scores_for("An argument", "en", lambda *_: {}) == {}
    assert scores_for(" ", "ru", lambda *_: pytest.fail("unexpected inference")) == {}
    with pytest.raises(ValueError, match="invalid NLI"):
        scores_for("An argument", "en", lambda *_: {"entailment": 1.1})


def test_threshold_and_tie_abstain():
    assert strongest({"a": 0.84}) == "abstain"
    assert strongest({"a": 0.9, "b": 0.9}) == "abstain"
    assert strongest({"a": 0.9, "b": 0.8}) == "a"


def test_binary_metrics_keep_blocked_rows():
    p = binary_point([1, 1, 0, 0], [{"a": 0.9}, {}, {"a": 0.9}, {"a": 0.1}], 0.85)
    assert p["precision"] == p["recall"] == p["fpr"] == p["review_rate"] == 0.5
    assert p["n"] == 4


def test_calibration_does_not_promote():
    result = calibrate([1, 0], [{"a": 0.9}, {"a": 0.9}])
    assert result["selected"] is None
    assert result["release_approved"] is False
