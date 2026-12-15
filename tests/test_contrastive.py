import random

from rle.contrastive import argument_parts, grouped_batches, matched_pairs


def test_explicit_connector_canonical_order():
    assert argument_parts("A, therefore B.") == ("A", "B.")
    assert argument_parts("Б, потому что А.") == ("А.", "Б")
    assert argument_parts("A because B therefore C") == ("A because B therefore C", "")
    assert argument_parts("A standalone claim.") == ("A standalone claim.", "")


def test_mutual_neighbors_without_adjacency():
    rows = [
        ("The committee rejected the bid because the applicant is rude", -1, "en"),
        ("Проверка качества выявила дефект", 0, "ru"),
        ("The committee rejected the bid because the applicant lacked certification", 0, "en"),
        ("A different claim altogether", -1, "en"),
    ]
    assert matched_pairs(rows) == [(2, 0)]


def test_duplicates_not_ranked():
    rows = [("Same words", 0, "en"), ("Same words", -1, "en")]
    assert matched_pairs(rows) == []


def test_group_batches_keep_pairs_and_every_row():
    rows = [(str(i), 0 if i % 2 == 0 else -1, "en") for i in range(9)]
    batches = list(grouped_batches(rows, [(0, 1), (2, 3)], 4, random.Random(42)))
    assert sorted(row[0] for batch, _ in batches for row in batch) == sorted(row[0] for row in rows)
    assert all(len(batch) <= 4 for batch, _ in batches)
    assert sum(len(pairs) for _, pairs in batches) == 2
    for batch, pairs in batches:
        for a, b in pairs:
            assert (batch[a][1], batch[b][1]) == (0, -1)
