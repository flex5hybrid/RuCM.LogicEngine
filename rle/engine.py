import os
import re
import unicodedata
import zlib
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from .argument_checks import ArgumentReview, combine, inspect_argument
from .assets import FILES, ROOT, digest_file, verified
from .discourse import WIDTH, indicators, review_gate
from .nli import DebertaNLI, probabilities

Text = Annotated[str, Field(min_length=1, max_length=1000, pattern=r"\S")]


class Request(BaseModel, extra="forbid"):
    text: Text
    context: list[Text] = Field(default_factory=list, max_length=8)
    language: Literal["ru", "en"]


class Prediction(BaseModel):
    label: Literal["claim", "non_claim", "fallacy", "no_fallacy", "abstain"]
    probability_positive: float = Field(ge=0, le=1)


class Pair(BaseModel):
    index: int
    premise_span: tuple[int, int]
    hypothesis_span: tuple[int, int]
    scores: dict[str, float]
    candidate: Literal["entailment", "neutral", "contradiction", "abstain"]
    caution: str | None


class Reasoning(BaseModel):
    status: Literal["explicit_connector", "no_explicit_basis", "uncertain"]
    premise_span: tuple[int, int] | None = None
    conclusion_span: tuple[int, int] | None = None
    connector_span: tuple[int, int] | None = None


CONNECTOR = re.compile(
    r"\b(?:(?P<reason>because|потому\s+что|поскольку|так\s+как)"
    r"|(?P<result>therefore|thus|hence|поэтому|следовательно|значит))\b",
    re.IGNORECASE,
)


def reasoning(text: str, claim: Prediction, caution: str | None) -> Reasoning:
    """Expose one explicit discourse relation, without inferring validity."""
    unknown = Reasoning(status="uncertain")
    if claim.label == "non_claim" or caution:
        return unknown
    matches = list(CONNECTOR.finditer(text))
    if not matches:
        return (
            Reasoning(status="no_explicit_basis") if claim.label == "claim" else unknown
        )
    if len(matches) != 1:
        return unknown
    match = matches[0]

    def span(start, end):
        fragment = text[start:end]
        return start + len(fragment) - len(fragment.lstrip(" \t\r\n,;:")), start + len(
            fragment.rstrip(" \t\r\n,;:")
        )

    left = span(0, match.start())
    right = span(match.end(), len(text))
    if any(not re.search(r"\w", text[a:b]) for a, b in (left, right)):
        return unknown
    premise, conclusion = (
        (right, left) if match.lastgroup == "reason" else (left, right)
    )
    return Reasoning(
        status="explicit_connector",
        premise_span=premise,
        conclusion_span=conclusion,
        connector_span=match.span(),
    )


class Report(BaseModel):
    mode: Literal["shadow"] = "shadow"
    model_id: str
    nli_model_id: str
    caution: str | None
    claim: Prediction
    reasoning: Reasoning
    fallacy: Prediction
    argument_review: ArgumentReview = Field(default_factory=lambda: ArgumentReview(status="abstain"))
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
        # The published tokenizer silently truncates pairs before the safety check.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        encoder = ROOT / "encoder.onnx"
        if (
            digest_file(encoder)
            != "df1dc2ed7355bf15ff5dbdb21af246e14b17738dbb621bf4f67367bb36c55068"
        ):
            raise ValueError("unexpected encoder digest")
        self.nli = session(encoder)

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
        return np.concatenate([features(text), indicators(text), hidden])


class Engine(Encoder):
    def __init__(self):
        self.model_id = digest_file(ROOT / "heads.onnx")
        if self.model_id != (ROOT / "heads.sha256").read_text("ascii").strip():
            raise ValueError("classifier digest mismatch")
        super().__init__()
        self.heads = session(ROOT / "heads.onnx")
        if self.heads.get_inputs()[0].shape[-1] != WIDTH:
            raise ValueError("incompatible feature width")
        backend = os.getenv("RLE_NLI_BACKEND", "minilm")
        if backend not in ("minilm", "deberta"):
            raise ValueError("unknown NLI backend")
        self.deberta = DebertaNLI() if backend == "deberta" else None
        self.nli_model_id = (
            self.deberta.model_id if self.deberta else FILES["model.onnx"][1]
        )

    def pair(self, index, a, b):
        reason = guard(a) or guard(b)
        if self.deberta is not None:
            scores = self.deberta.scores(a, b)
        else:
            enc = self.tokenizer.encode(a, b)
            scores = (
                probabilities(self.nli.run(["logits"], self.inputs(enc.ids))[0][0])
                if len(enc.ids) <= 256
                else {}
            )
        label = "abstain"
        if not scores:
            reason = "length"
        elif not reason and max(scores.values()) >= 0.85:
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
        caution = guard(q.text)
        over_limit = len(self.tokenizer.encode(normalize(q.text)).ids) > 256
        if over_limit:
            caution = "length"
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

        claim = prediction(pc, "claim", "non_claim", over_limit)
        evidence = reasoning(q.text, claim, caution)
        fallacy = prediction(
            pf,
            "fallacy",
            "no_fallacy",
            claim.label != "claim" or bool(caution),
        )
        hard_block = bool(caution) or claim.label != "claim"
        if fallacy.label == "fallacy":
            caution = review_gate(
                q.text, pf, evidence.status == "explicit_connector", q.language
            )
            if caution:
                fallacy.label = "abstain"
        findings = (
            inspect_argument(q.text, q.language, evidence.premise_span, evidence.conclusion_span)
            if not hard_block else []
        )
        return Report(
            model_id=self.model_id,
            nli_model_id=self.nli_model_id,
            caution=caution,
            claim=claim,
            reasoning=evidence,
            fallacy=fallacy,
            argument_review=combine(findings, fallacy.label, hard_block),
            pairs=[
                self.pair(i, q.context[i], q.text)
                for i in range(max(0, len(q.context) - 2), len(q.context))
            ],
        )
