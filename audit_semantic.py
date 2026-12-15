"""Bounded, offline semantic-scheme diagnostic with pinned NLI backends.

Only aggregate results are emitted; no fitting or deployment.
"""
import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

from sklearn.metrics import classification_report
from tokenizers import Tokenizer

from rle.argotario import LABELS, records
from rle.assets import FILES, ROOT, fetch, verified
from rle.engine import Encoder, guard, session
from rle.nli import DebertaNLI, probabilities
from rle.semantic_schemes import (
    HYPOTHESES,
    binary_point,
    calibrate,
    scores_for,
    strongest,
)


class MiniLM:
    model_id = FILES["model.onnx"][1]

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(verified("tokenizer.json")))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.session = session(verified("model.onnx"))

    def scores(self, text, hypothesis):
        ids = self.tokenizer.encode(text, hypothesis).ids
        if len(ids) > 256:
            return {}
        return probabilities(self.session.run(None, Encoder.inputs(ids))[0][0])


def typed_rows():
    typed = records(calibration=True)
    translations = [
        json.loads(line)
        for line in (ROOT / "argotario_ru.jsonl").read_text("utf8").splitlines()
    ]
    if [tuple(row[:3]) for row in translations] != typed:
        raise ValueError("Argotario translation/source alignment mismatch")
    owners = {}
    for split, label, _, text in translations:
        owners.setdefault(" ".join(text.casefold().split()), set()).add((split, label))
    output = {f"{split}_{lang}": [] for split in ("calibration", "dev") for lang in ("en", "ru")}
    seen = set()
    for split, label, source, translated in translations:
        if split == "train":
            continue
        output[f"{split}_en"].append((source, label, "en"))
        key = " ".join(translated.casefold().split())
        usable = (
            len(owners[key]) == 1 and key not in seen
            and 1 <= len(translated) <= 1000
            and len(re.findall(r"[а-яё]", translated, re.IGNORECASE)) >= 10
            and not re.search(r"(.{5,})\1\1|<unk>|https?://|@", translated)
        )
        # Keep failed/ambiguous translations in the recall denominator.
        output[f"{split}_ru"].append((translated if usable else "", label, "ru"))
        if usable:
            seen.add(key)
    return output


def external_rows():
    fetch({name: FILES[name] for name in ("em.tsv", "sound.jsonl")})
    translations = dict(
        line.split("\t", 1)
        for line in Path("translations.tsv").read_text("utf8").splitlines()
    )
    output = {"nllg_en": [], "nllg_ru_translated_subset": [], "sound_en": []}
    with verified("em.tsv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            label = "no_fallacy" if row["fallacy_final"] == "none" else "fallacy"
            output["nllg_en"].append((row["argument"], label, "en"))
            if row["id_gen"] == "-1" and row["id_ori"] in translations:
                output["nllg_ru_translated_subset"].append((translations[row["id_ori"]], label, "ru"))
    for line in verified("sound.jsonl").read_text("utf8").splitlines():
        row = json.loads(line)
        label = {"sound": "no_fallacy", "fallacious": "fallacy"}[row["label"]]
        output["sound_en"].append((row["text"], label, "en"))
    return output


def infer_rows(rows, backend):
    raw, guarded = [], []
    reasons = Counter()
    elapsed = []
    for text, _, lang in rows:
        started = time.perf_counter()
        scores = scores_for(text, lang, backend.scores)
        elapsed.append((time.perf_counter() - started) * 1000)
        raw.append(scores)
        reason = guard(text)
        guarded.append({} if reason else scores)
        if reason:
            reasons[reason] += 1
        elif not scores:
            reasons["unavailable"] += 1
    ordered = sorted(elapsed)
    return raw, guarded, {
        "guard_counts": dict(reasons),
        "median_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
    }


def describe(rows, outputs, threshold, typed):
    labels = [label for _, label, _ in rows]
    report = binary_point([int(label != "no_fallacy") for label in labels], outputs, threshold)
    if typed:
        predicted = [strongest(scores, threshold) for scores in outputs]
        report["subtype_metrics"] = classification_report(
            labels, predicted, labels=list(LABELS[1:]), output_dict=True, zero_division=0,
        )
        report["outside_taxonomy_candidates"] = predicted.count("false_causality")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("minilm", "deberta"), default="minilm")
    args = parser.parse_args()
    if args.backend == "minilm":
        fetch({name: FILES[name] for name in ("model.onnx", "tokenizer.json")})
        backend = MiniLM()
    else:
        from rle.nli import FILES as DEBERTA_FILES

        fetch(DEBERTA_FILES)
        backend = DebertaNLI()
    corpora = typed_rows()
    corpora.update(external_rows())
    output = {
        "status": "development_only_not_formal_proof",
        "backend": args.backend, "model_id": backend.model_id,
        "scheme_ids": list(HYPOTHESES["en"]), "calibration": {}, "corpora": {},
    }
    for name, rows in corpora.items():
        raw, guarded, meta = infer_rows(rows, backend)
        typed = name.startswith(("calibration_", "dev_"))
        lang = rows[0][2]
        if name.startswith("calibration_"):
            output["calibration"][lang] = calibrate(
                [int(label != "no_fallacy") for _, label, _ in rows], guarded,
            )
        data = {
            **meta,
            "raw_fixed": describe(rows, raw, 0.85, typed),
            "guarded_fixed": describe(rows, guarded, 0.85, typed),
        }
        selected = output["calibration"].get(lang, {}).get("selected")
        if selected is not None and not name.startswith("calibration_"):
            data["guarded_calibrated"] = describe(rows, guarded, selected["threshold"], typed)
        output["corpora"][name] = data
        print(name, json.dumps(data, ensure_ascii=False), flush=True)
    print("calibration", json.dumps(output["calibration"], ensure_ascii=False), flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / f"semantic_{args.backend}.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf8",
    )


if __name__ == "__main__":
    main()
