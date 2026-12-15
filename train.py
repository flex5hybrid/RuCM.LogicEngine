import csv
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from onnx import TensorProto, checker, load, numpy_helper, save
from onnx import helper as h
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from corpora import russian_supervision
from rle.argument_checks import summarize
from rle.assets import ROOT, digest_file, verified
from rle.discourse import WIDTH
from rle.engine import Encoder, Engine, Request, normalize


def rows():
    yield from russian_supervision()
    for line in Path("examples.tsv").read_text("utf8").splitlines():
        split, lang, label, texts = line.split("\t")
        for text in texts.split("|"):
            yield split, lang, label, text
    pairs = pq.read_table(verified("pairs.parquet"), use_threads=False)
    assert pairs.column_names == ["text", "label"] and len(pairs) == 1406
    russian = [
        json.loads(line)
        for line in Path("pairs_ru.jsonl").read_text("utf8").splitlines()
    ]
    if [row[0] for row in russian] != list(range(len(pairs))):
        raise ValueError("translation/source alignment mismatch")
    for i, r in enumerate(pairs.to_pylist()):
        label = {"valid": "no_fallacy", "fallacy": "fallacy"}[r["label"]]
        yield (
            "train",
            "en",
            label,
            r["text"],
        )
        pair = [russian[i // 2 * 2 + j][1] for j in (0, 1)]
        if all(usable(t) for t in pair) and normalize(pair[0]) != normalize(pair[1]):
            yield "train", "ru", label, russian[i][1]
    translated = dict(
        line.split("\t")
        for line in Path("translations.tsv").read_text("utf8").splitlines()
    )
    with verified("em.tsv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            assert r["fallacy_final"] in {
                "none",
                "ad hominem",
                "ad populum",
                "circular claim",
                "false causality",
                "faulty generalization",
            }
            if r["id_gen"] == "-1" and r["id_ori"] in translated:
                yield (
                    "external",
                    "ru",
                    "no_fallacy" if r["fallacy_final"] == "none" else "fallacy",
                    translated.pop(r["id_ori"]),
                )
            yield (
                "external",
                "en",
                "no_fallacy" if r["fallacy_final"] == "none" else "fallacy",
                r["argument"],
            )
    assert not translated


def usable(text):
    letters = re.findall(r"[а-яё]", text, re.IGNORECASE)
    return (
        len(letters) >= 10
        and len(letters) > len(re.findall("[a-z]", text, re.IGNORECASE))
        and not re.search(r"(.{5,})\1\1|<unk>|https?://|@", text)
    )


def clean(source):
    seen = {}
    for split, lang, label, text in source:
        text = normalize(text)
        if not 1 <= len(text) <= 1000:
            continue
        s = re.sub(r"\W+", " ", text).strip()
        grams = {s[i : i + 5] for i in range(max(1, len(s) - 4))}
        if any(
            len(grams & g) >= 0.8 * max(len(grams), len(g))
            for group, items in seen.items()
            if group != split
            for g in items
            if 0.8 * len(g) <= len(grams) <= 1.25 * len(g)
        ):
            continue
        seen.setdefault(split, []).append(grams)
        yield split, lang, label, text


def export_encoder():
    model = load(verified("model.onnx"))
    source = model.graph.node[-4]
    if source.op_type != "Gather" or model.opset_import[0].version != 11:
        raise ValueError("unexpected encoder layout")
    model.graph.node.append(
        h.make_node("ReduceMean", [source.input[0]], ["pooled"], axes=[1], keepdims=0)
    )
    model.graph.output.append(
        h.make_tensor_value_info("pooled", TensorProto.FLOAT, [None, 384])
    )
    save(model, ROOT / "encoder.onnx")


def fit(data):
    export_encoder()
    encoder = Encoder()
    vectors = {
        t: encoder.vector(t) for part, _, _, t in data if part in ("train", "cal")
    }
    del encoder
    train = np.stack([vectors[t][-384:] for part, _, _, t in data if part == "train"])
    scale_vector = np.ones(WIDTH)
    scale_vector[-384:] = 1 / (np.maximum(train.std(axis=0), 0.01) * np.sqrt(384))
    center = np.zeros(WIDTH)
    center[-384:] = train.mean(axis=0)
    weights = []
    biases = []
    for positive in ["claim", "fallacy"]:

        def sample(split, positive=positive):
            examples = [
                (
                    (vectors[t] - center) * scale_vector,
                    int(y != "non_claim" if positive == "claim" else y == "fallacy"),
                )
                for part, _, y, t in data
                if part == split and (positive == "claim" or y != "non_claim")
            ]
            x, y = zip(*examples)
            matrix = np.stack(x)
            if positive == "fallacy":
                # Preserve the lexical head after failed transfer on external negatives.
                matrix[:, -384:] = 0
                matrix[:, [8197, 8199, 8203, 8204]] = 0
            else:
                matrix[:, 8192:-384] = 0
            return matrix, np.array(y)

        clf = LogisticRegression(alpha=0.125, class_weight="balanced").fit(
            *sample("train")
        )
        x, y = sample("cal")
        platt = LogisticRegression().fit(clf.decision_function(x)[:, None], y)
        scale = platt.coef_[0, 0]
        weights.append(clf.coef_[0] * scale * scale_vector)
        biases.append(
            clf.intercept_[0] * scale + platt.intercept_[0] - center @ weights[-1]
        )

    def info(name, n):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, [None, n])

    graph = h.make_graph(
        [
            h.make_node("Gemm", ["x", "w", "b"], ["z"]),
            h.make_node("Sigmoid", ["z"], ["p"]),
        ],
        "rle",
        [info("x", WIDTH)],
        [info("p", 2)],
        [
            numpy_helper.from_array(np.array(weights, dtype="f").T, "w"),
            numpy_helper.from_array(np.array(biases, dtype="f"), "b"),
        ],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)

    checker.check_model(model)
    temp = ROOT / "heads.onnx.part"
    save(model, temp)
    temp.replace(ROOT / "heads.onnx")
    (ROOT / "heads.sha256").write_text(digest_file(ROOT / "heads.onnx") + "\n", "ascii")


def evaluate(data, engine):
    result = {}
    for split, lang in [
        ("test", "ru"),
        ("test", "en"),
        ("external", "en"),
        ("external", "ru"),
    ]:
        cases = [
            (y, engine.analyze(Request(text=t, language=lang)))
            for part, l, y, t in data
            if (part, l) == (split, lang)
        ]
        for task, pos, neg in [
            ("claim", "claim", "non_claim"),
            ("fallacy", "fallacy", "no_fallacy"),
        ]:
            if task == "claim" and split == "external":
                continue
            truth, pred = zip(
                *[
                    (
                        ("claim" if y != "non_claim" else y) if task == "claim" else y,
                        getattr(out, task).label,
                    )
                    for y, out in cases
                    if task == "claim" or y != "non_claim"
                ]
            )
            result[f"{split}-{lang}-{task}"] = {
                "n": len(pred),
                "abstentions": pred.count("abstain"),
                "coverage": 1 - pred.count("abstain") / len(pred),
                "fpr": sum(y == neg and p == pos for y, p in zip(truth, pred))
                / truth.count(neg),
                "metrics": classification_report(
                    truth, pred, labels=[neg, pos], output_dict=True, zero_division=0
                ),
            }
            if task == "fallacy":
                result[f"{split}-{lang}-{task}"]["review_signals"] = summarize(
                    (y, out) for y, out in cases if y != "non_claim"
                )
    return result


if __name__ == "__main__":
    data = list(
        clean(
            sorted(
                rows(),
                key=lambda r: ["train", "cal", "test", "external"].index(r[0]),
            )
        )
    )
    fit(data)
    scores = evaluate(data, Engine())
    Path("metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    for k, v in scores.items():
        print(k, v["n"], v["coverage"], v["fpr"], v["metrics"]["macro avg"]["f1-score"])
        if "review_signals" in v:
            print(k, "review_signals", json.dumps(v["review_signals"], sort_keys=True))
