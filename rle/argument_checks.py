"""Narrow, explainable argument review signals, never automatic verdicts.

Patterns suggest missing warrants in explicitly segmented arguments.
They are not a natural-language proof, nor estimates of probabilities.
"""
import re
from typing import Literal

from pydantic import BaseModel, Field


class Finding(BaseModel):
    kind: Literal["sample_to_population", "temporal_to_causal", "personal_attack"]
    premise_span: tuple[int, int]
    conclusion_span: tuple[int, int]
    question: str


class ArgumentReview(BaseModel):
    status: Literal["abstain", "no_signal", "model_only", "structure_only", "both_signals"]
    findings: list[Finding] = Field(default_factory=list)


# A deliberately limited grammar, applied to the premise and conclusion
# separately. Avoid generic keyword votes and broad positive overrides.
def pattern(value):
    return re.compile(value, re.IGNORECASE)


RULES = {
    "ru": {
        "sample": pattern(
            r"\b(?:один|одна|два|две|три|четыре|пять|несколько|[1-9])\s+"
            r"(?:игрок\w*|участник\w*|человек\w*|пользовател\w*|студент\w*|"
            r"сотрудник\w*|покупател\w*|опрошенн\w*|респондент\w*)\b"
        ),
        "universal": pattern(
            r"\b(?:все|всё|весь|вся|каждый|каждая|никто|большинство)\b"
        ),
        "bounded": pattern(
            r"\b(?:из\s+них|из\s+этих|опрошенн\w*|выборк\w*|"
            r"обо[ие]\w*|оба|обе|этих|данн\w*\s+групп\w*)\b"
        ),
        "time": pattern(r"^\s*(?:после|вслед\s+за)\b"),
        "cause": pattern(r"\b(?:причин\w*|вызва\w*|привел[аои]?\s+к|привёл\s+к|обуслов\w*)\b"),
        "dismiss": pattern(
            r"\b(?:предложени\w*|аргумент\w*|иде[яию]|довод\w*|мнение)\b"
            r".{0,80}\b(?:бесполез\w*|невер\w*|ложн\w*|глуп\w*|"
            r"не\s+заслужива\w*|не\s+сто[и я]т)\b"
        ),
        "attack": pattern(
            r"^\s*(?:ты|он|она|автор|вы)\s+(?:просто\s+)?"
            r"(?:идиот\w*|дурак\w*|туп\w*|глуп\w*)\b"
        ),
        "qualification": pattern(
            r"\b(?:возможно|вероятно|может|предполож\w*|нельзя|не\s+следует|"
            r"не\s+означает|не\s+доказывает|не\s+является|не\s+все|не\s+всё|"
            r"недостаточно|лишь\s+гипотез\w*|если|однако|но)\b"
        ),
        "extra": pattern(
            r"\b(?:исследован\w*|эксперимент\w*|контрольн\w*\s+групп\w*|"
            r"репрезентатив\w*|перепис\w*|всего|данн\w*|измерен\w*|доказательств\w*)\b"
        ),
    },
    "en": {
        "sample": pattern(
            r"\b(?:one|two|three|four|five|several|[1-9])\s+"
            r"(?:players?|participants?|people|persons?|users?|students?|"
            r"employees?|customers?|respondents?)\b"
        ),
        "universal": pattern(r"\b(?:all|everyone|everybody|every|entire|whole|nobody|most|majority)\b"),
        "bounded": pattern(r"\b(?:of them|of these|surveyed|sample|both|these|respondents)\b"),
        "time": pattern(r"^\s*(?:after|following)\b"),
        "cause": pattern(r"\b(?:cause[ds]?|reason\s+for|led\s+to|resulted\s+in)\b"),
        "dismiss": pattern(
            r"\b(?:proposal|argument|idea|claim|opinion)\b.{0,80}"
            r"\b(?:useless|wrong|false|stupid|worthless|not\s+worth)\b"
        ),
        "attack": pattern(
            r"^\s*(?:you|he|she|they|the\s+author)\s+(?:are|is)\s+"
            r"(?:(?:just|a|an)\s+){0,2}(?:idiot|fool|stupid|dumb)\b"
        ),
        "qualification": pattern(
            r"\b(?:maybe|perhaps|possibly|probably|might|may|could|hypothesis|"
            r"not\s+all|not\s+everyone|does\s+not\s+(?:prove|mean|follow|cause)|"
            r"cannot|insufficient|if|however|but)\b"
        ),
        "extra": pattern(
            r"\b(?:study|studies|research|experiment|control\s+group|"
            r"representative|census|in\s+total|data|measurements?|evidence)\b"
        ),
    },
}

QUESTIONS = {
    "sample_to_population": {
        "ru": "Достаточно ли наблюдений для вывода обо всей группе?",
        "en": "Do these observations justify the conclusion about the broader group?",
    },
    "temporal_to_causal": {
        "ru": "Есть ли основание для причинной связи, кроме порядка событий?",
        "en": "Is there evidence of causation beyond the order of events?",
    },
    "personal_attack": {
        "ru": "Относится ли характеристика автора к истинности его довода?",
        "en": "Is the personal characterization relevant to the merits of the argument?",
    },
}


def inspect_argument(text, language, premise_span, conclusion_span):
    if premise_span is None or conclusion_span is None:
        return []
    p = text[slice(*premise_span)]
    c = text[slice(*conclusion_span)]
    rules = RULES[language]
    if rules["qualification"].search(text):
        return []
    kinds = []
    if (
        rules["sample"].search(p)
        and rules["universal"].search(c)
        and not rules["universal"].search(p)
        and not rules["bounded"].search(c)
        and not rules["extra"].search(p)
    ):
        kinds.append("sample_to_population")
    if (
        rules["time"].search(p)
        and rules["cause"].search(c)
        and not rules["extra"].search(p)
        and not rules["cause"].search(p)
    ):
        kinds.append("temporal_to_causal")
    if rules["dismiss"].search(c) and rules["attack"].search(p):
        kinds.append("personal_attack")
    return [
        Finding(
            kind=kind, premise_span=premise_span, conclusion_span=conclusion_span,
            question=QUESTIONS[kind][language],
        )
        for kind in kinds
    ]


def combine(findings, model_label, blocked):
    if blocked:
        return ArgumentReview(status="abstain")
    if findings:
        return ArgumentReview(
            status="both_signals" if model_label == "fallacy" else "structure_only",
            findings=findings,
        )
    if model_label == "fallacy":
        return ArgumentReview(status="model_only")
    return ArgumentReview(status="abstain" if model_label == "abstain" else "no_signal")


def summarize(cases):
    """Compare candidate review workloads, not confirmed violations."""
    cases = list(cases)
    positives = sum(y == "fallacy" for y, _ in cases)
    negatives = sum(y == "no_fallacy" for y, _ in cases)
    variants = {
        "model": {"model_only", "both_signals"},
        "structure": {"structure_only", "both_signals"},
        "union": {"model_only", "structure_only", "both_signals"},
        "intersection": {"both_signals"},
    }
    output = {}
    for name, states in variants.items():
        tp = sum(y == "fallacy" and report.argument_review.status in states for y, report in cases)
        fp = sum(y == "no_fallacy" and report.argument_review.status in states for y, report in cases)
        output[name] = {
            "tp": tp, "fp": fp, "positives": positives, "negatives": negatives,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / positives if positives else None,
            "fpr": fp / negatives if negatives else None,
        }
    return output
