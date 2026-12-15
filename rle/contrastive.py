"""Training-only helpers for conservative lexical matching and argument input."""

import re
import unicodedata
from collections import Counter

CONNECTOR = re.compile(
    r"\b(?:(?P<reason>because|потому\s+что|поскольку|так\s+как)"
    r"|(?P<result>therefore|thus|hence|поэтому|следовательно|значит))\b",
    re.IGNORECASE,
)


def argument_parts(text):
    """Canonical premise/conclusion when an explicit single connector exists.

    This is a tokenization hint, not a validated argument parse.
    Preserve the original text when segmentation is ambiguous.
    """
    matches = list(CONNECTOR.finditer(text))
    if len(matches) != 1:
        return text, ""
    match = matches[0]
    left = text[:match.start()].strip(" \t\r\n,;:")
    right = text[match.end():].strip(" \t\r\n,;:")
    if not all(re.search(r"\w", part) for part in (left, right)):
        return text, ""
    return (right, left) if match.lastgroup == "reason" else (left, right)


def tokens(text):
    return set(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def matched_pairs(rows, minimum=0.35):
    """Match synthetic binary rows conservatively; no source pair IDs exist.

    Mutual unique nearest lexical neighbors, opposite labels, same language.
    Ambiguous ties and identical texts are excluded from ranking, not CE.
    """
    signatures = [tokens(text) for text, _, _ in rows]
    duplicates = Counter((lang, frozenset(sig)) for sig, (_, _, lang) in zip(signatures, rows, strict=True))
    best = {}
    for i, (_, label, lang) in enumerate(rows):
        if not signatures[i] or duplicates[(lang, frozenset(signatures[i]))] != 1:
            continue
        score = 0.0
        neighbor = None
        for j, (_, other, other_lang) in enumerate(rows):
            if label == other or lang != other_lang or not signatures[j]:
                continue
            if duplicates[(lang, frozenset(signatures[j]))] != 1:
                continue
            similarity = len(signatures[i] & signatures[j]) / len(signatures[i] | signatures[j])
            if similarity >= minimum:
                if similarity > score:
                    score, neighbor = similarity, j
                elif similarity == score:
                    neighbor = None
        if neighbor is not None:
            best[i] = neighbor
    return [
        (i, j) for i, j in best.items()
        if rows[i][1] == 0 and rows[j][1] == -1 and best.get(j) == i
    ]


def grouped_batches(rows, pairs, batch_size, rng):
    """Keep ranking pairs in one batch; each training row appears once."""
    if batch_size < 2:
        raise ValueError("batch size must be at least two")
    used = set()
    groups = []
    for valid, invalid in pairs:
        if (
            valid == invalid or valid in used or invalid in used
            or rows[valid][1] != 0 or rows[invalid][1] != -1
            or rows[valid][2] != rows[invalid][2]
        ):
            raise ValueError("invalid or overlapping contrastive pair")
        groups.append((valid, invalid))
        used.update((valid, invalid))
    groups.extend((i,) for i in range(len(rows)) if i not in used)
    rng.shuffle(groups)
    batch, local_pairs = [], []
    for group in groups:
        if len(batch) + len(group) > batch_size:
            yield batch, local_pairs
            batch, local_pairs = [], []
        if len(group) == 2:
            local_pairs.append((len(batch), len(batch) + 1))
        batch.extend(rows[i] for i in group)
    if batch:
        yield batch, local_pairs
