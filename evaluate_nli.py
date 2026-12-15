"""Report decisions after abstention, using external validation records only."""

import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from sklearn.metrics import classification_report

from corpora import rsg
from rle.assets import verified
from rle.engine import Engine

LABELS = ["entailment", "neutral", "contradiction"]


def records(language):
    if language == "ru":
        with (
            ZipFile(verified("terra.zip")) as archive,
            archive.open("TERRa/val.jsonl") as stream,
        ):
            for line in stream:
                row = json.loads(line)
                if row["label"] not in ("entailment", "not_entailment"):
                    raise ValueError("Unexpected TERRa label")
                yield row["premise"], row["hypothesis"], row["label"]
    elif language == "ru-rcb":
        for row in rsg("RCB", "val"):
            if row["label"] not in LABELS:
                raise ValueError("Unexpected RCB label")
            yield row["premise"], row["hypothesis"], row["label"]
    else:
        table = pq.read_table(verified("snli.parquet"), use_threads=False)
        if (
            json.loads(table.schema.metadata[b"huggingface"])["info"]["features"][
                "label"
            ]["names"]
            != LABELS
        ):
            raise ValueError("Unexpected SNLI schema")
        for row in table.to_pylist()[::30]:
            if row["label"] in range(3):
                yield row["premise"], row["hypothesis"], LABELS[row["label"]]


def evaluate(engine, language):
    truth = []
    predictions = []
    labels = LABELS if language != "ru" else ["entailment", "not_entailment"]
    for a, b, y in records(language):
        pred = (
            engine.pair(0, a, b).candidate if max(len(a), len(b)) <= 1000 else "abstain"
        )
        if language == "ru" and pred in ("neutral", "contradiction"):
            pred = "not_entailment"
        truth.append(y)
        predictions.append(pred)
    return {
        "n": len(truth),
        "coverage": 1 - predictions.count("abstain") / len(truth),
        "abstentions": predictions.count("abstain"),
        "fpr": {
            label: sum(y != label and p == label for y, p in zip(truth, predictions))
            / (len(truth) - truth.count(label))
            for label in labels
        },
        "metrics": classification_report(
            truth, predictions, labels=labels, output_dict=True, zero_division=0
        ),
    }


if __name__ == "__main__":
    engine = Engine()
    scores = {lang: evaluate(engine, lang) for lang in ("ru", "en", "ru-rcb")}
    Path("nli_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    for lang, score in scores.items():
        print(
            lang,
            score["n"],
            score["coverage"],
            score["metrics"]["macro avg"]["f1-score"],
        )
