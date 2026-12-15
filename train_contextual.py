"""Supervised contextual candidate: partial labels + typed Argotario examples.

This is an offline training command, not a production classifier. The typed
taxonomy is deliberately restricted to the five Argotario error categories.
Binary rows train a separate detection head; only typed positives supervise
the conditional subtype head. Never train on the existing external eval sources.
"""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rle.argotario import LABELS, records
from rle.assets import FILES, ROOT, fetch, verified
from rle.calibration import select_threshold
from rle.contrastive import argument_parts, grouped_batches, matched_pairs

MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
REVISION = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"
SEED = 42
MAX_LENGTH = 128


def binary_rows():
    fetch({"pairs.parquet": FILES["pairs.parquet"]})
    table = pq.read_table(verified("pairs.parquet"), use_threads=False)
    translations = [
        json.loads(line)
        for line in Path("pairs_ru.jsonl").read_text("utf8").splitlines()
    ]
    if [row[0] for row in translations] != list(range(len(table))):
        raise ValueError("translation/source alignment mismatch")
    for i, row in enumerate(table.to_pylist()):
        target = {"valid": 0, "fallacy": -1}[row["label"]]
        yield row["text"], target, "en"
        text = translations[i][1]
        paired = [translations[i // 2 * 2 + j][1] for j in (0, 1)]
        if (
            all(len(re.findall(r"[а-яё]", t, re.IGNORECASE)) >= 10 for t in paired)
            and all(not re.search(r"(.{5,})\1\1|<unk>|https?://|@", t) for t in paired)
            and paired[0].casefold() != paired[1].casefold()
        ):
            yield text, target, "ru"


def prepare():
    typed = records(calibration=True)
    partitions = {split: [] for split in ("train", "calibration", "dev")}
    translations = [
        json.loads(line)
        for line in (ROOT / "argotario_ru.jsonl").read_text("utf8").splitlines()
    ]
    if [tuple(row[:3]) for row in translations] != typed:
        raise ValueError("Argotario translation/source alignment mismatch")
    owners = {}
    for split, label, _, text in translations:
        key = " ".join(text.casefold().split())
        owners.setdefault(key, set()).add((split, label))
    seen = set()
    for split, label, source, text in translations:
        y = LABELS.index(label)
        partitions[split].append((source, y, "en"))
        key = " ".join(text.casefold().split())
        if (
            len(owners[key]) == 1 and key not in seen
            and 1 <= len(text) <= 1000
            and len(re.findall(r"[а-яё]", text, re.IGNORECASE)) >= 10
            and not re.search(r"(.{5,})\1\1|<unk>|https?://|@", text)
        ):
            partitions[split].append((text, y, "ru"))
            seen.add(key)
    train = partitions["train"]
    dev = partitions["dev"]
    calibration = partitions["calibration"]
    # Binary positives have unknown subtype. Repeating typed training records
    # balances their influence without duplicating any development record.
    held = {" ".join(text.casefold().split()) for text, _, _ in [*dev, *calibration]}
    def allowed(row):
        return " ".join(row[0].casefold().split()) not in held and 1 <= len(row[0]) <= 1000

    # Rank only the independently labeled synthetic source, not arbitrary
    # Argotario examples or any held-out data.
    binary = [row for row in binary_rows() if allowed(row)]
    typed_training = [row for row in train * 2 if allowed(row)]
    training = binary + typed_training
    pairs = matched_pairs(binary)
    if not pairs:
        raise ValueError("no unambiguous synthetic contrastive neighbors")
    if {y for _, y, _ in dev} != set(range(len(LABELS))):
        raise ValueError("typed development split is missing a class")
    if {y for _, y, _ in train} != set(range(len(LABELS))):
        raise ValueError("typed training split is missing a class")
    return training, dev, calibration, pairs


def joint_log_probs(logits):
    binary = torch.log_softmax(logits[:, :2], dim=-1)
    subtype = torch.log_softmax(logits[:, 2:], dim=-1)
    return torch.cat((binary[:, :1], binary[:, 1:2] + subtype), dim=1)


def partial_loss(logits, targets):
    # Higher cost for mistaking sound arguments for fallacies.
    weights = logits.new_tensor([2.0, 1.0])
    binary_loss = torch.nn.functional.cross_entropy(
        logits[:, :2], (targets != 0).long(), weight=weights
    )
    typed = targets > 0
    subtype_loss = torch.nn.functional.cross_entropy(
        logits[:, 2:], (targets - 1).clamp_min(0), reduction="none"
    )
    return binary_loss + (subtype_loss * typed).sum() / typed.sum().clamp_min(1)


def ranking_loss(logits, pairs):
    if not pairs:
        return logits[:, :2].sum() * 0
    indices = torch.tensor(pairs, dtype=torch.long, device=logits.device)
    scores = logits[:, 1] - logits[:, 0]
    return torch.nn.functional.softplus(scores[indices[:, 0]] - scores[indices[:, 1]]).mean()


def tokenize_arguments(tokenizer, texts, **kwargs):
    parts = [argument_parts(text) for text in texts]
    return tokenizer(
        [a for a, _ in parts], text_pair=[b for _, b in parts],
        return_token_type_ids=False, **kwargs,
    )


def decide(probabilities, positive_threshold=0.7, negative_threshold=0.3):
    if probabilities is None:
        return "abstain"
    positive = 1 - probabilities[0]
    if positive >= positive_threshold:
        return "fallacy"
    if positive <= negative_threshold:
        return "no_fallacy"
    return "abstain"


def external_rows():
    fetch({name: FILES[name] for name in ("em.tsv", "sound.jsonl")})
    translations = dict(
        line.split("\t", 1)
        for line in Path("translations.tsv").read_text("utf8").splitlines()
    )
    result = {"nllg_en": [], "nllg_ru_translated_subset": [], "sound_en": []}
    with verified("em.tsv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            label = int(row["fallacy_final"] != "none")
            result["nllg_en"].append((row["argument"], label, "en"))
            if row["id_gen"] == "-1" and row["id_ori"] in translations:
                result["nllg_ru_translated_subset"].append(
                    (translations[row["id_ori"]], label, "ru")
                )
    for line in verified("sound.jsonl").read_text("utf8").splitlines():
        row = json.loads(line)
        result["sound_en"].append(
            (row["text"], {"sound": 0, "fallacious": 1}[row["label"]], "en")
        )
    return result


def external_evaluate(model, rows, tokenizer, device, batch_size, training, threshold=0.7, calibrate=False):
    # Keep every row in the denominator, including excessive length and exact
    # overlap with training. These corpora are development diagnostics.
    known = {" ".join(text.casefold().split()) for text, _, _ in training}
    truth = ["fallacy" if label else "no_fallacy" for _, label, _ in rows]
    outputs = [None] * len(rows)
    retained = []
    for index, row in enumerate(rows):
        text = row[0]
        if (
            not 1 <= len(text) <= 1000
            or " ".join(text.casefold().split()) in known
            or len(tokenize_arguments(tokenizer, [text], truncation=False)["input_ids"][0]) > MAX_LENGTH
        ):
            continue
        retained.append((index, row))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(retained), batch_size):
            batch = retained[start:start + batch_size]
            for enc, _ in batches([row for _, row in batch], tokenizer, device, batch_size):
                probs = joint_log_probs(model(**enc).logits).exp().cpu().tolist()
                for (index, _), p in zip(batch, probs, strict=True):
                    outputs[index] = p
    if calibrate:
        return select_threshold([int(y == "fallacy") for y in truth], [None if p is None else 1 - p[0] for p in outputs])
    pred = [decide(p, positive_threshold=threshold) for p in outputs]
    return {
        "n": len(truth),
        "positive_threshold": threshold,
        "excluded_as_abstentions": len(rows) - len(retained),
        "coverage": 1 - pred.count("abstain") / len(truth),
        "fpr": sum(y == "no_fallacy" and p == "fallacy"
                   for y, p in zip(truth, pred, strict=True)) / truth.count("no_fallacy"),
        "metrics": classification_report(
            truth, pred, labels=["no_fallacy", "fallacy"],
            output_dict=True, zero_division=0,
        ),
    }


def batches(rows, tokenizer, device, batch_size):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        enc = tokenize_arguments(
            tokenizer, [row[0] for row in batch], padding=True, truncation=True,
            max_length=MAX_LENGTH, return_tensors="pt",
        )
        yield (
            {name: value.to(device) for name, value in enc.items()},
            torch.tensor([row[1] for row in batch], device=device),
        )


def evaluate(model, rows, tokenizer, device, batch_size):
    truth, predictions, binary_predictions = [], [], []
    model.eval()
    with torch.inference_mode():
        for enc, target in batches(rows, tokenizer, device, batch_size):
            logits = model(**enc).logits
            truth.extend(target.tolist())
            binary = logits[:, :2].argmax(-1)
            subtype = logits[:, 2:].argmax(-1) + 1
            predictions.extend((binary * subtype).tolist())
            binary_predictions.extend(binary.tolist())
    return {
        "n": len(truth),
        "counts": dict(Counter(LABELS[i] for i in truth)),
        "metrics": classification_report(
            truth, predictions, labels=list(range(len(LABELS))),
            target_names=list(LABELS), output_dict=True, zero_division=0,
        ),
        "binary": classification_report(
            [int(i != 0) for i in truth],
            binary_predictions,
            labels=[0, 1], target_names=["no_fallacy", "fallacy"],
            output_dict=True, zero_division=0,
        ),
    }


def export(model, tokenizer, output):
    import onnxruntime as ort

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return joint_log_probs(
                self.inner(input_ids=input_ids, attention_mask=attention_mask).logits
            )

    model = model.cpu().eval()
    wrapper = Wrapper(model).eval()
    example = tokenize_arguments(
        tokenizer, ["A premise, therefore a conclusion.", "Вывод, потому что есть посылка."],
        padding=True, return_tensors="pt",
    )
    names = ["input_ids", "attention_mask"]
    path = output / "contextual.onnx"
    torch.onnx.export(
        wrapper, tuple(example[name] for name in names), str(path),
        input_names=names, output_names=["logits"], opset_version=17,
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = wrapper(*(example[name] for name in names)).numpy()
    actual = session.run(["logits"], {name: example[name].numpy() for name in names})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    tokenizer.save_pretrained(output)
    return {"sha256": digest, "parity_max_abs_error": float(np.max(np.abs(actual - expected)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1, choices=range(1, 4))
    parser.add_argument("--batch-size", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    train, dev, calibration, pairs = prepare()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True,
        num_labels=len(LABELS) + 1, ignore_mismatched_sizes=True,
        attn_implementation="eager",
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for step, (batch, local_pairs) in enumerate(
            grouped_batches(train, pairs, args.batch_size, random), 1
        ):
            enc, targets = next(batches(batch, tokenizer, args.device, args.batch_size))
            optimizer.zero_grad(set_to_none=True)
            logits = model(**enc).logits
            loss = partial_loss(logits, targets) + 0.5 * ranking_loss(logits, local_pairs)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
            if step % 50 == 0:
                print(f"epoch={epoch + 1} step={step} mean_loss={total / step:.4f}", flush=True)
    output = ROOT / "contextual"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "development_candidate_not_for_production",
        "base_model": MODEL, "revision": REVISION, "labels": list(LABELS),
        "epochs": args.epochs, "seed": SEED, "max_length": MAX_LENGTH,
        "architecture": "factorized_binary_and_conditional_subtype",
        "input_format": "explicit_premise_conclusion_pair_else_raw",
        "negative_class_weight": 2.0,
        "ranking_weight": 0.5,
        "matched_training_pairs": dict(Counter(train[a][2] for a, _ in pairs)),
        "train_counts": dict(Counter(
            f"{lang}:{LABELS[y] if y >= 0 else 'untyped_fallacy'}"
            for _, y, lang in train
        )),
        "argotario_topic_holdout_en": evaluate(
            model, [row for row in dev if row[2] == "en"], tokenizer, args.device, args.batch_size
        ),
    }
    report["argotario_topic_holdout_ru_translated"] = evaluate(
        model, [row for row in dev if row[2] == "ru"], tokenizer, args.device, args.batch_size
    )
    report["calibration"] = {
        lang: external_evaluate(
            model, [row for row in calibration if row[2] == lang],
            tokenizer, args.device, args.batch_size, train, calibrate=True,
        )
        for lang in ("en", "ru")
    }
    external = external_rows()
    report["external_development"] = {
        name: external_evaluate(model, rows, tokenizer, args.device, args.batch_size, train)
        for name, rows in external.items()
    }
    report["external_calibrated_development"] = {}
    for name, rows in external.items():
        selected = report["calibration"][rows[0][2]]["selected"]
        if selected is not None:
            report["external_calibrated_development"][name] = external_evaluate(
                model, rows, tokenizer, args.device, args.batch_size, train,
                threshold=selected["threshold"],
            )
    if args.export:
        report["onnx"] = export(model, tokenizer, output)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
