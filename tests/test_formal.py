import pytest

from rle.formal import Argument, Formula, check, infer


def test_core():
    assert sorted(check(Formula(clauses=[["a"], ["!a", "b"], ["!b"], ["c"]])).core) == [
        0,
        1,
        2,
    ]
    assert check(Formula(clauses=[["a", "!a"]])).status == "sat"


@pytest.mark.parametrize("bad", [[], [[]], [["!!a"]], [["a"]] * 65, [["a"] * 9]])
def test_limits(bad):
    with pytest.raises(ValueError):
        Formula(clauses=bad)


@pytest.mark.parametrize(
    "premises,conclusion,status",
    [
        ([["!a", "b"], ["a"]], [["b"]], "valid"),
        ([["!a", "b"], ["!b"]], [["!a"]], "valid"),
        ([["!a", "b"], ["b"]], [["a"]], "invalid"),
        ([["!a", "b"], ["!a"]], [["!b"]], "invalid"),
        ([["a"], ["!a"]], [["b"]], "inconsistent_premises"),
        ([], [["a", "!a"]], "valid"),
        ([], [["a"]], "invalid"),
        ([["a"]], [["a"], ["b"]], "invalid"),
        ([["a"], ["b"]], [["a"], ["b"]], "valid"),
    ],
)
def test_inference(premises, conclusion, status):
    result = infer(Argument(premises=premises, conclusion=conclusion))
    assert result.status == status
    if status != "invalid":
        assert result.countermodel == {}
        return

    def holds(cnf):
        return all(
            any(
                not result.countermodel[t[1:]] if t.startswith("!")
                else result.countermodel[t]
                for t in clause
            )
            for clause in cnf
        )

    assert holds(premises)
    assert not holds(conclusion)


@pytest.mark.parametrize(
    "premises,conclusion",
    [([], []), ([["a"]] * 65, [["a"]]), ([], [["a"]] * 65), ([], [["!!a"]])],
)
def test_inference_limits(premises, conclusion):
    with pytest.raises(ValueError):
        Argument(premises=premises, conclusion=conclusion)
