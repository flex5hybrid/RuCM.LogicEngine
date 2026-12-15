import pytest

from rle.argotario import grouped, parse, verify

HEADER = (
    "Row number\tMongo ID\tAuthor\tTopic\tStance\tIntended Fallacy\t"
    "Voted Fallacy\tNumber of Votes\tText\n"
)


def row(i, topic, intended, voted, count, argument):
    return (
        f"{i}\tsecret_id\tsecret_author\t{topic}\tpro\t{intended}\t"
        f"{voted}\t{count}\t{argument}\n"
    )


def test_filters_and_no_identifiers():
    text = HEADER + row(1, "topic", "No Fallacy", "No Fallacy", 3, "A reason.")
    text += row(2, "topic", "Ad Hominem", "Ad Hominem", 2, "Few votes.")
    text += row(3, "topic", "Red Herring", "No Fallacy", 5, "Disagreement.")
    assert list(parse(text)) == [("topic", "no_fallacy", "A reason.")]
    assert "secret" not in repr(list(parse(text)))


def test_grouped_split_and_duplicate_removal():
    text = HEADER
    for i in range(10):
        text += row(i, str(i), "No Fallacy", "No Fallacy", 4, f"Argument {i}")
        text += row(i, str(i), "Red Herring", "Red Herring", 5, f"Other {i}")
    text += row(11, "2", "No Fallacy", "No Fallacy", 4, "Argument 0")
    result = list(grouped(text))
    assert not any(t == "Argument 0" for _, _, t in result)
    for i in range(10):
        expected = "dev" if i in (0, 5) else "train"
        assert (expected, "red_herring", f"Other {i}") in result


def test_calibration_topics_disjoint_from_development():
    text = HEADER
    for i in range(10):
        text += row(i, str(i), "No Fallacy", "No Fallacy", 4, f"Topic {i}")
    splits = {t: split for split, _, t in grouped(text, calibration=True)}
    assert splits["Topic 0"] == splits["Topic 5"] == "dev"
    assert splits["Topic 1"] == splits["Topic 7"] == "calibration"
    assert splits["Topic 2"] == "train"


def test_bad_source_rejected():
    with pytest.raises(ValueError, match="schema"):
        list(parse("bad"))
    with pytest.raises(ValueError, match="hash mismatch"):
        verify(b"wrong")
