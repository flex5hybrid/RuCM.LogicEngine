"""Decompose NLI errors into raw model, confidence and context-guard stages.

Development diagnostics only: these sets have already informed decisions.
No text, identities or per-record predictions are written to the report.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from evaluate_nli import records
from rle.assets import verified
from rle.engine import Engine, guard, session
from rle.nli import LABELS, DebertaNLI, probabilities


def decision(scores, threshold=0.0, reason=None):
    if not scores or reason:
        return "abstain"
    label = max(scores, key=scores.get)
    return label if scores[label] >= threshold else "abstain"


def summarize(truth, predictions, labels):
    return {
        "n": len(truth),
        "coverage": 1 - predictions.count("abstain") / len(truth),
        "labels": [*labels, "abstain"],
        "confusion": confusion_matrix(
            truth, predictions, labels=[*labels, "abstain"]
        ).tolist(),
        "metrics": classification_report(
            truth, predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "fpr": {
            label: sum(y != label and p == label for y, p in zip(truth, predictions))
            / max(1, len(truth) - truth.count(label))
            for label in labels
        },
    }


def project(label, corpus):
    if corpus == "ru" and label in ("neutral", "contradiction"):
        return "not_entailment"
    return label


def evaluate(corpus, engine, original, candidate=None):
    labels = list(LABELS) if corpus != "ru" else ["entailment", "not_entailment"]
    truth = []
    stages = {name: [] for name in ("raw", "threshold", "guarded")}
    if candidate is not None:
        stages.update({name: [] for name in (
            "deberta_raw", "deberta_threshold", "deberta_guarded"
        )})
    guards = Counter()
    contradiction_loss = Counter()
    parity_max = 0.0
    parity_n = 0
    for a, b, y in records(corpus):
        truth.append(y)
        reason = guard(a) or guard(b)
        scores = {}
        if max(len(a), len(b)) <= 1000:
            enc = engine.tokenizer.encode(a, b)
            if len(enc.ids) <= 256:
                inputs = engine.inputs(enc.ids)
                logits = engine.nli.run(["logits"], inputs)[0][0]
                reference = original.run(None, inputs)[0][0]
                parity_max = max(parity_max, float(np.max(np.abs(reference - logits))))
                parity_n += 1
                scores = probabilities(logits)
            else:
                reason = "length"
        else:
            reason = "length"
        raw = decision(scores)
        thresholded = decision(scores, 0.85)
        guarded = decision(scores, 0.85, reason)
        guards[reason or "none"] += 1
        if y == "contradiction":
            if not scores:
                contradiction_loss["length"] += 1
            elif raw != y:
                contradiction_loss["wrong_argmax"] += 1
            elif thresholded != y:
                contradiction_loss["below_threshold"] += 1
            elif guarded != y:
                contradiction_loss["context_guard"] += 1
            else:
                contradiction_loss["detected"] += 1
        for stage, label in zip(
            ("raw", "threshold", "guarded"), (raw, thresholded, guarded), strict=True
        ):
            stages[stage].append(project(label, corpus))
        if candidate is not None:
            other = candidate.scores(a, b) if max(len(a), len(b)) <= 1000 else {}
            for stage, label in (
                ("deberta_raw", decision(other)),
                ("deberta_threshold", decision(other, 0.85)),
                ("deberta_guarded", decision(other, 0.85, guard(a) or guard(b))),
            ):
                stages[stage].append(project(label, corpus))
    return {
        "stages": {k: summarize(truth, v, labels) for k, v in stages.items()},
        "guard_reasons": dict(guards),
        "contradiction_loss": dict(contradiction_loss),
        "parity": {"n": parity_n, "max_absolute_logit_error": parity_max},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deberta", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/nli_audit.json"))
    args = parser.parse_args()
    engine = Engine()
    original = session(verified("model.onnx"))
    candidate = DebertaNLI() if args.deberta else None
    result = {
        "status": "development_diagnostic",
        "deberta_id": candidate.model_id if candidate else None,
        "corpora": {
            corpus: evaluate(corpus, engine, original, candidate)
            for corpus in ("ru-rcb", "ru", "en")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for corpus, data in result["corpora"].items():
        print(corpus, data["contradiction_loss"], data["parity"])
        for stage, metrics in data["stages"].items():
            print(stage, metrics["coverage"], metrics["metrics"]["macro avg"]["f1-score"])
    if any(
        data["parity"]["n"] == 0 or data["parity"]["max_absolute_logit_error"] > 1e-3
        for data in result["corpora"].values()
    ):
        raise SystemExit("MiniLM derived graph does not match original")


if __name__ == "__main__":
    main()
