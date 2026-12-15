"""Supervised contextual candidate: partial labels + typed Argotario examples.

This is an offline training command, not a production classifier. The typed
taxonomy is deliberately restricted to the five Argotario error categories.
Binary positive rows contribute a marginal loss over the positive classes,
not invented type labels. Never train on the existing external eval sources.
"""
import argparse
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
            all(len(re.findall(r"[а-яё]", t, re.I)) >= 10 for t in paired)
            and all(not re.search(r"(.{5,})\1\1|<unk>|https?://|@", t) for t in paired)
            and paired[0].casefold() != paired[1].casefold()
        ):
            yield text, target, "ru"


def prepare():
    typed = records()
    dev = [
        (text, LABELS.index(label), "en")
        for split, label, text in typed if split == "dev"
    ]
    train = [
        (text, LABELS.index(label), "en")
        for split, label, text in typed if split == "train"
    ]
    # Binary positives have unknown subtype. Repeating typed training records
    # balances their influence without duplicating any development record.
    held = {" ".join(text.casefold().split()) for text, _, _ in dev}
    training = [
        row for row in [*train * 3, *binary_rows()]
        if " ".join(row[0].casefold().split()) not in held
        and 1 <= len(row[0]) <= 1000
    ]
    if set(y for _, y, _ in dev) != set(range(len(LABELS))):
        raise ValueError("typed development split is missing a class")
    if set(y for _, y, _ in train) != set(range(len(LABELS))):
        raise ValueError("typed training split is missing a class")
    return training, dev


def partial_loss(logits, targets):
    logp = torch.log_softmax(logits, dim=-1)
    typed = logp.gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    unspecified = torch.logsumexp(logp[:, 1:], dim=-1)
    return -torch.where(targets == -1, unspecified, typed).mean()


def batches(rows, tokenizer, device, batch_size):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        enc = tokenizer(
            [row[0] for row in batch], padding=True, truncation=True,
            max_length=MAX_LENGTH, return_tensors="pt",
            return_token_type_ids=False,
        )
        yield (
            {name: value.to(device) for name, value in enc.items()},
            torch.tensor([row[1] for row in batch], device=device),
        )


def evaluate(model, rows, tokenizer, device, batch_size):
    truth, predictions = [], []
    model.eval()
    with torch.inference_mode():
        for enc, target in batches(rows, tokenizer, device, batch_size):
            logits = model(**enc).logits
            truth.extend(target.tolist())
            predictions.extend(logits.argmax(-1).tolist())
    return {
        "n": len(truth),
        "counts": dict(Counter(LABELS[i] for i in truth)),
        "metrics": classification_report(
            truth, predictions, labels=list(range(len(LABELS))),
            target_names=list(LABELS), output_dict=True, zero_division=0,
        ),
        "binary": classification_report(
            [int(i != 0) for i in truth],
            [int(i != 0) for i in predictions],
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
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    model = model.cpu().eval()
    wrapper = Wrapper(model).eval()
    example = tokenizer(
        ["A premise and a conclusion.", "Посылка и заключение."],
        padding=True, return_tensors="pt", return_token_type_ids=False,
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
    train, dev = prepare()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True,
        num_labels=len(LABELS), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
        attn_implementation="eager",
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for epoch in range(args.epochs):
        random.shuffle(train)
        model.train()
        total = 0.0
        for step, (enc, targets) in enumerate(
            batches(train, tokenizer, args.device, args.batch_size), 1
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = partial_loss(model(**enc).logits, targets)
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
        "train_counts": dict(Counter(
            f"{lang}:{LABELS[y] if y >= 0 else 'untyped_fallacy'}"
            for _, y, lang in train
        )),
        "argotario_topic_holdout_en": evaluate(
            model, dev, tokenizer, args.device, args.batch_size
        ),
    }
    if args.export:
        report["onnx"] = export(model, tokenizer, output)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
