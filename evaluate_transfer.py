"""Frozen-model diagnostic only. Never feed these translations to training."""

import csv
import json
from pathlib import Path

from sklearn.metrics import classification_report

from rle.assets import ROOT, fetch, verified
from rle.engine import Engine, Request
from train import clean, rows, usable
from translate import FILES, Translator


def translate_external():
    fetch(FILES)
    with verified("em.tsv").open(encoding="utf8", newline="") as src:
        records = list(csv.DictReader(src, delimiter="\t"))
    model = Translator()
    with (ROOT / "external_ru.jsonl").open("w", encoding="utf8") as out:
        for i in range(0, len(records), 8):
            batch = records[i : i + 8]
            for r, t in zip(
                batch, model.batch([r["argument"] for r in batch]), strict=True
            ):
                label = "no_fallacy" if r["fallacy_final"] == "none" else "fallacy"
                print(json.dumps([label, t], ensure_ascii=False), file=out)
            out.flush()


def report():
    engine = Engine()
    data = [r for r in rows() if r[0] in ("train", "cal")]
    truth = []
    predicted = []
    for line in (ROOT / "external_ru.jsonl").read_text("utf8").splitlines():
        label, text = json.loads(line)
        truth.append(label)
        predicted.append("abstain")
        if usable(text):
            data.append(("transfer", "ru", str(len(truth) - 1), text))
    retained = 0
    for part, lang, index, text in clean(data):
        if part == "transfer":
            retained += 1
            predicted[int(index)] = engine.analyze(
                Request(text=text, language=lang)
            ).fallacy.label
    return {
        "model_id": engine.model_id,
        "n": len(truth),
        "excluded_as_abstentions": len(truth) - retained,
        "abstentions": predicted.count("abstain"),
        "coverage": 1 - predicted.count("abstain") / len(truth),
        "fpr": sum(
            y == "no_fallacy" and p == "fallacy" for y, p in zip(truth, predicted)
        )
        / truth.count("no_fallacy"),
        "metrics": classification_report(
            truth,
            predicted,
            labels=["no_fallacy", "fallacy"],
            output_dict=True,
            zero_division=0,
        ),
    }


if __name__ == "__main__":
    translate_external()
    result = report()
    Path("transfer_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["n"], result["coverage"], result["fpr"], result["metrics"]["fallacy"])
