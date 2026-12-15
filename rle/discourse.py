"""Bilingual lexical features. No single marker constitutes a verdict."""

import re

import numpy as np

_PATTERNS = (
    r"\b(?:all|every(?:one|body)?|always|never|nobody|none|все|всё|всегда|никогда|никто|кажд\w*)\b",
    r"\b(?:only|must|necessarily|surely|обязан\w*|точно|только|непременно|обязательно)\b",
    r"\b(?:most|majority|popular|millions|thousands|большинств\w*|популяр\w*|миллион\w*|тысяч\w*)\b",
    r"\b(?:either|or else|либо|иначе)\b.+\b(?:or|либо|или)\b",
    r"\b(?:one|single|once|один|одна|одно|однажды|единственн\w*)\b",
    r"\b(?:after|since|then|после|затем|сразу|потом)\b",
    r"\b(?:proves?|obviously|clearly|certainly|undeniable|доказыва\w*|очевид\w*|несомненно|безусловно)\b",
    r"\b(?:therefore|thus|hence|so|следовательно|значит|поэтому|таким образом)\b",
    r"\b(?:because|as a result|потому что|поскольку|так как|из-за)\b",
    r"\b(?:may|might|likely|some|sometimes|possibly|возмож\w*|вероят\w*|некотор\w*|иногда|может)\b",
    r"\b(?:sample|measured|measurements|observed|data|records|данн\w*|наблюд\w*|выборк\w*|измер\w*)\b",
    r"\b(?:but|although|however|unless|но|хотя|однако|кроме)\b",
    r"\b(?:not necessarily|insufficient|does not imply|does not prove|недостаточно|не означает|не доказывает|не следует)\b",
    r"\b(?:stupid|idiot|fool|lazy|глуп\w*|дурак\w*|идиот\w*|ленив\w*)\b",
    r"\b(?:true|false|wrong|right|truth|истин\w*|верно|невер\w*|правд\w*|лож\w*)\b",
    r"\b\d+(?:[.,]\d+)?%?",
)
MARKERS = tuple(re.compile(p, re.IGNORECASE) for p in _PATTERNS)
WIDTH = 8192 + len(MARKERS) + 384


def indicators(text):
    return np.array([bool(m.search(text)) for m in MARKERS], dtype=np.float32) * 0.35


# Separate the evidence requirement from model confidence. Neither a connective
# nor an isolated keyword is sufficient to issue a positive label.
CLAUSES = re.compile(
    r"\w[,;:.!]\s+\w|\b(?:so|since|because|either|implies|must|либо|ведь|отсюда|раз|значит|следует)\b",
    re.IGNORECASE,
)
GENERALIZATION = re.compile(
    r"\b(?:all|every\w*|always|never|все|всё|всегда|никогда|кажд\w*)\b", re.IGNORECASE
)
POPULARITY = re.compile(
    r"\b(?:majority|popular|millions|thousands|everyone|большинств\w*|популяр\w*|миллион\w*|тысяч\w*)\b",
    re.IGNORECASE,
)
ATTACK = re.compile(
    r"\b(?:stupid|idiot|fool|lazy|глуп\w*|дурак\w*|идиот\w*|ленив\w*)\b", re.IGNORECASE
)


def review_gate(text, score, explicit, language):
    if not explicit and not CLAUSES.search(text):
        return "insufficient_argument"
    threshold = (
        0.75 if language == "ru" and re.search("[а-яё]", text, re.IGNORECASE) else 0.90
    )
    if score < threshold and not any(
        p.search(text) for p in (GENERALIZATION, POPULARITY, ATTACK)
    ):
        return "low_confidence"
    return None
