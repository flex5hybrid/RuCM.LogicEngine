import pytest

from rle.calibration import operating_point, select_threshold, wilson_upper


def test_abstention_counts_in_recall():
    p = operating_point([1, 1, 0, 0], [0.9, None, 0.8, 0.1], 0.7)
    assert p["precision"] == p["recall"] == p["fpr"] == 0.5
    assert p["coverage"] == 0.75


def test_no_threshold_when_classes_overlap():
    result = select_threshold([0, 1], [0.9, 0.9])
    assert result["selected"] is None
    assert result["status"] == "no_feasible_threshold"


def test_feasible_is_not_release_approval():
    result = select_threshold([0] * 10 + [1] * 10, [0.1] * 10 + [0.9] * 10)
    assert result["selected"]["recall"] == 1
    assert result["selected"]["fpr"] == 0
    assert result["selected"]["fpr_wilson_95_upper"] > 0.03
    assert not result["release_approved"]


def test_missing_class_or_invalid_score():
    assert select_threshold([1], [1.0])["selected"] is None
    assert wilson_upper(0, 0) is None
    with pytest.raises(ValueError, match="invalid score"):
        operating_point([0], [float("nan")], 0.7)
