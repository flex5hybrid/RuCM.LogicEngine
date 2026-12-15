"""Pinned train-only and evaluation-only adapters. No raw text in reports."""

import json
import re
from zipfile import ZipFile

import pyarrow.parquet as pq

from rle.assets import verified


def rsg(name, split):
    with (
        ZipFile(verified(name + ".zip")) as z,
        z.open(f"{name}/{split}.jsonl") as stream,
    ):
        for line in stream:
            yield json.loads(line)


def russian_supervision():
    for i, row in enumerate(rsg("DaNetQA", "train")):
        if i % 4 == 0 and row["question"].endswith("?"):
            yield "train", "ru", "non_claim", row["question"]
    # PARus asks which cause or effect is more plausible. Only use the chosen
    # relation as a weak negative, never label the distractor a fallacy.
    for row in rsg("PARus", "train"):
        if row["label"] not in (0, 1) or row["question"] not in ("cause", "effect"):
            raise ValueError("unexpected PARus record")
        premise = row["premise"].strip().rstrip(".")
        choice = row["choice" + str(1 + row["label"])].strip()
        connector = "потому что" if row["question"] == "cause" else "поэтому"
        yield "train", "ru", "plausible", f"{premise}, {connector} {choice}"


def controls():
    for row in rsg("MuSeRC", "val"):
        p = row["passage"]
        sentence = re.split(r"\(\d+\)", p["text"])[1:]
        statements = [
            t.strip()
            for t in sentence
            if 20 <= len(t) <= 180 and t.strip().endswith(".") and "?" not in t
        ]
        questions = [
            q["question"] for q in p["questions"] if q["question"].endswith("?")
        ]
        if statements and questions:
            yield "muserc", "ru", "claim", statements[0]
            yield "muserc", "ru", "non_claim", questions[0]
    for lang in ("ru", "en"):
        table = pq.read_table(
            verified(lang + ".parquet"), columns=["solution"], use_threads=False
        )
        if len(table) != 701:
            raise ValueError("unexpected LOGIC-701 release")
        for text in table["solution"].to_pylist()[::7]:
            yield "solutions", lang, "solution", text


def independent():
    for line in verified("sound.jsonl").read_text("utf8").splitlines():
        row = json.loads(line)
        yield (
            "blind",
            "en",
            {"sound": "no_fallacy", "fallacious": "fallacy"}[row["label"]],
            row["text"],
        )
