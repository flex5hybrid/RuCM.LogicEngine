"""Report proxy tasks separately from fallacy classification on gold labels."""

import argparse
import json
from pathlib import Path

from sklearn.metrics import classification_report

from corpora import controls, independent
from rle.argument_checks import summarize
from rle.engine import Engine, Request
from train import clean, rows


def translate_holdout():
    from translate import FILES, Translator, fetch

    fetch(FILES)
    model = Translator()
    cases = list(independent())
    for i in range(0, len(cases), 8):
        batch = cases[i : i + 8]
        for row, t in zip(batch, model.batch([r[3] for r in batch]), strict=True):
            yield "blind", "ru", row[2], t


def score(engine, translated=()):
    translated = list(translated)
    fit = [r for r in rows() if r[0] in ("train", "cal")]
    data = list(clean([*fit, *controls(), *independent(), *translated]))
    results = {"model_id": engine.model_id}
    for split, lang in [
        ("muserc", "ru"),
        ("solutions", "ru"),
        ("solutions", "en"),
        ("blind", "en"),
        ("blind", "ru"),
    ]:
        if lang == "ru" and split == "blind" and not translated:
            continue
        cases = [
            (y, engine.analyze(Request(text=t, language=lang)))
            for s, l, y, t in data
            if (s, l) == (split, lang)
        ]
        is_claim = split == "muserc"
        alerts = sum(p.fallacy.label == "fallacy" for _, p in cases)
        truth, preds = zip(
            *[(y, p.claim.label if is_claim else p.fallacy.label) for y, p in cases]
        )
        metrics = {
            "n": len(cases),
            "alerts": alerts,
            "alert_rate": alerts / len(cases),
            "abstentions": preds.count("abstain"),
            "coverage": 1 - preds.count("abstain") / len(cases),
        }
        if split != "solutions":
            neg, pos = ("non_claim", "claim") if is_claim else ("no_fallacy", "fallacy")
            metrics["fpr"] = sum(
                y == neg and p == pos for y, p in zip(truth, preds)
            ) / truth.count(neg)
            metrics["metrics"] = classification_report(
                truth, preds, labels=[neg, pos], output_dict=True, zero_division=0
            )
        if split == "blind":
            metrics["review_signals"] = summarize(cases)
        results[split + "-" + lang] = metrics
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--translate", action="store_true")
    args = parser.parse_args()
    result = score(Engine(), translate_holdout() if args.translate else ())
    output = "validation_transfer.json" if args.translate else "validation.json"
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    for key, v in result.items():
        if isinstance(v, dict):
            print(
                key,
                v["n"],
                v["alerts"],
                v["coverage"],
                v.get("fpr"),
                v.get("metrics", {}).get("macro avg", {}).get("f1-score"),
            )
            if "review_signals" in v:
                print(key, "review_signals", json.dumps(v["review_signals"], sort_keys=True))
