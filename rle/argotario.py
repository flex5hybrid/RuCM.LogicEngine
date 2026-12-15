"""Rights-cleared English fallacy examples from the Argotario serious game."""
import hashlib
import re
import urllib.request
from pathlib import Path

from .assets import ROOT

URL = (
    "https://raw.githubusercontent.com/UKPLab/argotario/master/"
    "data/arguments-en-2018-01-15.tsv"
)
BLOB = "bd61fb1908c0263f84840bcda4d0d7a0f1f1044b"
LABELS = (
    "no_fallacy",
    "ad_hominem",
    "appeal_to_emotion",
    "irrelevant_authority",
    "hasty_generalization",
    "red_herring",
)
MAPPING = dict(zip((
    "No Fallacy", "Ad Hominem", "Appeal to Emotion", "Irrelevant Authority",
    "Hasty Generalization", "Red Herring",
), LABELS, strict=True))


def verify(data: bytes):
    # Git object hash pins the exact published file, including line endings.
    if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != BLOB:
        raise ValueError("Argotario blob hash mismatch")
    return data


def load(path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError("Argotario download too large")
        temp = path.with_suffix(".part")
        temp.write_bytes(verify(data))
        temp.replace(path)
    return verify(path.read_bytes()).decode("utf-8-sig")


def parse(text):
    lines = iter(text.splitlines())
    header = next(lines).split("\t")
    if header != [
        "Row number", "Mongo ID", "Author", "Topic", "Stance",
        "Intended Fallacy", "Voted Fallacy", "Number of Votes", "Text",
    ]:
        raise ValueError("unexpected Argotario schema")
    for line in lines:
        fields = line.split("\t", 8)
        if len(fields) != 9:
            continue
        _, _, _, topic, _, intended, voted, votes, argument = fields
        if (
            intended != voted
            or voted not in MAPPING
            or not votes.isdecimal()
            or int(votes) < 3
        ):
            continue
        argument = " ".join(argument.split())
        if not 1 <= len(argument) <= 1000:
            continue
        if re.search(r"https?://|\b\S+@\S+\b", argument):
            continue
        # Never retain or return participant IDs.
        yield topic.strip().casefold(), MAPPING[voted], argument


def grouped(text, calibration=False):
    """Hold out entire discussion topics, with exact duplicates removed."""
    rows = list(parse(text))
    topics = sorted({topic for topic, _, _ in rows})
    held = set(topics[::5])
    fit_topics = [topic for topic in topics if topic not in held]
    calibrated = set(fit_topics[::5]) if calibration else set()
    counts = {}
    for topic, label, argument in rows:
        key = argument.casefold()
        counts.setdefault(key, set()).add((topic, label))
    seen = set()
    for topic, label, argument in rows:
        key = argument.casefold()
        # Exclude cross-topic duplicates and conflicting labels.
        if key in seen or len(counts[key]) != 1:
            continue
        seen.add(key)
        split = "dev" if topic in held else "calibration" if topic in calibrated else "train"
        yield split, label, argument


def records(calibration=False):
    return list(grouped(load(ROOT / "argotario.tsv"), calibration=calibration))


if __name__ == "__main__":
    from collections import Counter

    print(dict(Counter((split, label) for split, label, _ in records())))
