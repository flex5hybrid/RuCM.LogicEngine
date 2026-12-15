from collections import Counter

import numpy as np

from corpora import controls, independent, russian_supervision
from evaluate_nli import records
from rle.discourse import indicators


def test_weak_labels():
    rows = list(russian_supervision())
    assert Counter(row[2] for row in rows) == {"non_claim": 431, "plausible": 400}
    assert all(split == "train" and lang == "ru" for split, lang, _, _ in rows)
    assert all("?" in t for _, _, label, t in rows if label == "non_claim")


def test_evaluation_partitions():
    assert Counter(row[0] for row in controls()) == {"solutions": 202, "muserc": 200}
    assert Counter(row[2] for row in independent()) == {
        "fallacy": 163,
        "no_fallacy": 20,
    }
    assert Counter(row[2] for row in records("ru-rcb")) == {
        "neutral": 116,
        "entailment": 74,
        "contradiction": 30,
    }


def test_shared_indicators():
    np.testing.assert_array_equal(indicators("Всегда"), indicators("always"))
    assert indicators("некоторые").any()
    assert not indicators("метель").any()
