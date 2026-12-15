import pytest

from rle.formal import Formula, check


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
