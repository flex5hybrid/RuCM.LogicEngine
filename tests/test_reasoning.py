import pytest

from rle.engine import Prediction, guard, reasoning

CLAIM = Prediction(label="claim", probability_positive=0.9)


@pytest.mark.parametrize(
    "text,reason,conclusion",
    [
        (
            "  Дорога мокрая, потому что прошёл дождь.  ",
            "прошёл дождь.",
            "Дорога мокрая",
        ),
        ("Шёл дождь, поэтому асфальт мокрый.", "Шёл дождь", "асфальт мокрый."),
        ("I left because the shop was closed.", "the shop was closed.", "I left"),
        ("The shop was closed, therefore I left.", "The shop was closed", "I left."),
    ],
)
def test_evidence(text, reason, conclusion):
    result = reasoning(text, CLAIM, guard(text))
    assert result.status == "explicit_connector"
    assert text[slice(*result.premise_span)] == reason
    assert text[slice(*result.conclusion_span)] == conclusion


@pytest.mark.parametrize(
    "text",
    [
        "«А потому что Б»",
        "X because Y because Z",
        "Потому что нет.",
        "Is it true because you say so?",
    ],
)
def test_uncertain(text):
    assert reasoning(text, CLAIM, guard(text)).status == "uncertain"


def test_no_explicit_basis():
    assert reasoning("It rains.", CLAIM, None).status == "no_explicit_basis"
