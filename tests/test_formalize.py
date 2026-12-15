import pytest

from rle.formalize import FormalizationRequest, formalize


@pytest.mark.parametrize(
    "text,lang,expected",
    [
        ("If rain falls, then the road is wet.\nRain falls.\nTherefore, the road is wet.", "en", "valid"),
        ("Если идёт дождь, то асфальт мокрый.\nИдёт дождь.\nСледовательно, асфальт мокрый.", "ru", "valid"),
        ("If A, then B.\nB.\nTherefore, A.", "en", "invalid"),
        ("Если A, то B.\nB.\nСледовательно, A.", "ru", "invalid"),
        ("If A, then B.\nIt is not true that A.\nTherefore, it is not true that B.", "en", "invalid"),
        ("Если A, то B.\nНеверно, что B.\nСледовательно, неверно, что A.", "ru", "valid"),
        ("A.\nНеверно, что A.\nВывод: B.", "ru", "inconsistent_premises"),
        ('If "all birds fly", then "X".\n"all birds fly".\nConclusion: "X".', "en", "valid"),
        ("A.\nTherefore, B.", "en", "invalid"),
    ],
)
def test_candidate_and_solver(text, lang, expected):
    result = formalize(FormalizationRequest(text=text, language=lang))
    assert result.status == "candidate"
    assert result.inference.status == expected
    assert result.requires_human_confirmation
    assert result.truth == "unverified"
    for atom in result.propositions:
        for start, end in atom.spans:
            assert text[start:end].casefold() == atom.text.casefold()
    if expected == "invalid":
        assignment = result.inference.countermodel

        def holds(cnf):
            return all(any(
                not assignment[t[1:]] if t.startswith("!") else assignment[t]
                for t in clause
            ) for clause in cnf)

        assert holds(result.formula.premises)
        assert not holds(result.formula.conclusion)


@pytest.mark.parametrize(
    "text,language",
    [
        ("A therefore B.", "en"),
        ("All birds fly.\nTherefore, a bird flies.", "en"),
        ("Если A или B, то C.\nA.\nСледовательно, C.", "ru"),
        ("A.\nB.", "en"),
        ("A.\nTherefore, B.\nTherefore, C.", "en"),
        ("A?\nTherefore, B.", "en"),
        ("A.\nTherefore, B and C.", "en"),
        ('"A.\nTherefore, B.', "en"),
        ("Я передумал.\nСледовательно, B.", "ru"),
        ("A.\n" * 9 + "Therefore, A.", "en"),
    ],
)
def test_unsupported_abstains(text, language):
    result = formalize(FormalizationRequest(text=text, language=language))
    assert result.status == "abstain"
    assert result.formula is None
    assert result.inference is None
    assert result.propositions == []


def test_semantic_alias_is_advice_only():
    request = FormalizationRequest(
        text="Rain falls.\nTherefore, it rains.", language="en", suggest_aliases=True,
    )
    calls = []

    def scorer(a, b):
        calls.append((a, b))
        return {"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02}

    baseline = formalize(request)
    result = formalize(request, scorer)
    assert len(calls) == 2
    assert result.inference == baseline.inference
    assert result.formula == baseline.formula
    assert result.inference.status == "invalid"
    assert len(result.alias_candidates) == 1


def test_alias_budget_and_direction():
    request = FormalizationRequest(
        text="A.\nB.\nC.\nD.\nTherefore, E.", language="en", suggest_aliases=True,
    )
    calls = []

    def scorer(a, b):
        calls.append((a, b))
        if len(calls) % 2:
            return {"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02}
        return {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}

    result = formalize(request, scorer)
    assert len(calls) == 8
    assert result.alias_candidates_truncated
    assert not result.alias_candidates


def test_alias_not_called_on_valid_or_default():
    for text, enabled in [("A.\nTherefore, A.", True), ("A.\nTherefore, B.", False)]:
        result = formalize(
            FormalizationRequest(text=text, language="en", suggest_aliases=enabled),
            lambda *_: pytest.fail("unexpected NLI call"),
        )
        assert not result.alias_candidates
