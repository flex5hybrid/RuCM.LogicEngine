import pytest

from rle.argument_checks import combine, inspect_argument


def check(p, c, lang):
    text = p + "; " + c
    return inspect_argument(text, lang, (0, len(p)), (len(p) + 2, len(text)))


@pytest.mark.parametrize(
    "p,c,lang,kind",
    [
        ("Three customers complained", "all customers dislike the service", "en", "sample_to_population"),
        ("Три студента не сдали тест", "все студенты не готовы", "ru", "sample_to_population"),
        ("After the update, sales fell", "the update caused the decline", "en", "temporal_to_causal"),
        ("После смены тарифа спрос упал", "смена тарифа стала причиной падения", "ru", "temporal_to_causal"),
        ("he is an idiot", "his proposal is useless", "en", "personal_attack"),
        ("он дурак", "его идея бесполезна", "ru", "personal_attack"),
    ],
)
def test_specific_review_signals(p, c, lang, kind):
    result = check(p, c, lang)
    assert [finding.kind for finding in result] == [kind]
    assert result[0].premise_span == (0, len(p))
    assert result[0].conclusion_span == (len(p) + 2, len(p) + 2 + len(c))


@pytest.mark.parametrize(
    "p,c,lang",
    [
        ("Two students passed", "both passed", "en"),
        ("Два игрока проголосовали", "оба поддержали изменение", "ru"),
        ("Two respondents objected", "not all respondents agree", "en"),
        ("Три участника проголосовали против", "не все участники согласны", "ru"),
        ("After the experiment, demand fell", "the price change caused the decline", "en"),
        ("После обновления онлайн вырос", "возможно, обновление стало причиной роста", "ru"),
        ("he lacks certification", "his proposal is useless", "en"),
        ("он идиот", "его предложение принято", "ru"),
    ],
)
def test_conservative_exclusions(p, c, lang):
    assert check(p, c, lang) == []


def test_review_states():
    findings = check("Two players objected", "all players oppose it", "en")
    assert combine(findings, "no_fallacy", False).status == "structure_only"
    assert combine(findings, "fallacy", False).status == "both_signals"
    assert combine([], "fallacy", False).status == "model_only"
    assert combine([], "no_fallacy", False).status == "no_signal"
    assert combine([], "abstain", False).status == "abstain"
    assert combine(findings, "fallacy", True).model_dump() == {"status": "abstain", "findings": []}
