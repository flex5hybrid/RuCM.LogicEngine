import re
import unicodedata
import zlib
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from .assets import ROOT, verified

Text = Annotated[str, Field(min_length=1, max_length=1000, pattern=r"\S")]


class Request(BaseModel, extra="forbid"):
    text: Text
    context: list[Text] = Field(default_factory=list, max_length=8)
    language: Literal["ru", "en"]


class Prediction(BaseModel):
    label: str
    probability_positive: float


class Pair(BaseModel):
    index: int
    premise_span: tuple[int, int]
    hypothesis_span: tuple[int, int]
    scores: dict[str, float]
    candidate: str
    caution: str | None


class Report(BaseModel):
    mode: Literal["shadow"] = "shadow"
    claim: Prediction
    fallacy: Prediction
    pairs: list[Pair]
    truth: Literal["unverified"] = "unverified"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def features(text):
    s = " " + normalize(text) + " "
    keys = [s[i : i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1)]
    keys += ["word:" + w for w in re.findall(r"\w+|[?!]", s)] * 3
    x = np.bincount(
        [zlib.crc32(k.encode()) % 8192 for k in keys], minlength=8192
    ).astype("float32")
    return x / max(np.linalg.norm(x), 1e-8)


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def guard(text):
    for reason, pattern in [
        ("quotation", '[«»“”">]|\\b(?:quote|цитата)\\b'),
        ("revision", r"передум|изменил\w* мнение|changed my mind|take that back"),
        ("irony", r"/s\b|сарказм|шутка|sarcasm|just kidding|🙃"),
        (
            "context",
            r"\b(now|today|yesterday|tomorrow|before|if|раньше|теперь|сегодня|вчера|завтра|если|сейчас|[12]\d{3})\b",
        ),
        ("question", r"\?"),
    ]:
        if re.search(pattern, text, re.IGNORECASE):
            return reason
    return None


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(verified("tokenizer.json")))
        self.nli = session(ROOT / "encoder.onnx")

    @staticmethod
    def inputs(ids):
        tokens = np.asarray([ids], dtype=np.int64)
        return {"input_ids": tokens, "attention_mask": np.ones_like(tokens)}

    def vector(self, text):
        text = normalize(text)
        ids = self.tokenizer.encode(text).ids
        if len(ids) > 256:
            ids = ids[:255] + ids[-1:]
        hidden = self.nli.run(["pooled"], self.inputs(ids))[0][0]
        return np.concatenate([features(text), hidden])


class Engine(Encoder):
    def __init__(self):
        super().__init__()
        self.heads = session(ROOT / "heads.onnx")

    def pair(self, index, a, b):
        enc = self.tokenizer.encode(a, b)
        reason = guard(a) or guard(b)
        scores = {}
        label = "abstain"
        if len(enc.ids) > 256:
            reason = "length"
        else:
            logits = self.nli.run(["logits"], self.inputs(enc.ids))[0][0]
            p = np.exp(logits - logits.max())
            scores = dict(
                zip(
                    ("entailment", "neutral", "contradiction"),
                    map(float, p / p.sum()),
                    strict=True,
                )
            )
            if not reason and max(scores.values()) >= 0.85:
                label = max(scores, key=scores.get)
        return Pair(
            index=index,
            premise_span=(0, len(a)),
            hypothesis_span=(0, len(b)),
            scores=scores,
            candidate=label,
            caution=reason,
        )

    def analyze(self, q: Request) -> Report:
        pc, pf = self.heads.run(None, {"x": self.vector(q.text)[None, :]})[0][0]

        def prediction(p, yes, no, blocked=False):
            label = (
                "abstain"
                if blocked
                else yes
                if p >= 0.7
                else no
                if p <= 0.3
                else "abstain"
            )
            return Prediction(label=label, probability_positive=float(p))

        claim = prediction(pc, "claim", "non_claim")
        fallacy = prediction(
            pf,
            "fallacy",
            "no_fallacy",
            claim.label != "claim" or bool(guard(q.text)),
        )
        return Report(
            claim=claim,
            fallacy=fallacy,
            pairs=[
                self.pair(i, q.context[i], q.text)
                for i in range(max(0, len(q.context) - 2), len(q.context))
            ],
        )
