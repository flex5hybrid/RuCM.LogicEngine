import numpy as np
import pytest

from audit_nli import decision, project, summarize
from rle.nli import probabilities


def test_probability_mapping_and_stability():
    scores = probabilities([1000, 999, 1004])
    assert max(scores, key=scores.get) == "contradiction"
    assert sum(scores.values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        probabilities([0, np.nan, 1])
    with pytest.raises(ValueError):
        probabilities([0, 1])


def test_independent_decision_stages():
    scores = {"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7}
    assert decision(scores) == "contradiction"
    assert decision(scores, 0.85) == "abstain"
    assert decision(scores, 0.5, "context") == "abstain"
    assert decision({}) == "abstain"


def test_abstentions_remain_in_recall_denominator():
    truth = ["contradiction", "contradiction", "neutral"]
    pred = ["contradiction", "abstain", "neutral"]
    result = summarize(truth, pred, ["contradiction", "neutral"])
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["metrics"]["contradiction"]["recall"] == 0.5
    assert result["confusion"][0] == [1, 0, 1]
    assert project("contradiction", "ru") == "not_entailment"
    assert project("contradiction", "ru-rcb") == "contradiction"


def test_backend_routing_and_identity(monkeypatch):
    from rle.engine import Engine, Request

    class FakeBackend:
        model_id = "candidate"

        def scores(self, premise, hypothesis):
            assert premise == "The door is open."
            assert hypothesis == "The door is closed."
            return {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95}

    monkeypatch.setenv("RLE_NLI_BACKEND", "deberta")
    monkeypatch.setattr("rle.engine.DebertaNLI", FakeBackend)
    result = Engine().analyze(
        Request(language="en", text="The door is closed.", context=["The door is open."])
    )
    assert result.nli_model_id == "candidate"
    assert result.pairs[0].candidate == "contradiction"
    assert result.mode == "shadow"


def test_unknown_backend_fails_closed(monkeypatch):
    from rle.engine import Engine

    monkeypatch.setenv("RLE_NLI_BACKEND", "unknown")
    with pytest.raises(ValueError, match="unknown NLI backend"):
        Engine()
