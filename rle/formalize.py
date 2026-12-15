"""Conservative bilingual candidate formalization of explicit arguments.

The solver verifies the proposed abstraction, not the original text.
Unquoted clauses are opaque propositions; no automatic equivalence,
quantifier interpretation, implicit premises or factual verification.
"""

import re
import unicodedata
from itertools import combinations
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .formal import Argument, InferenceResult, infer

Language = Literal["ru", "en"]
MAX_LINES = 9
MAX_ATOMS = 12
MAX_ALIASES = 4

CONDITIONAL = {
    "en": re.compile(r"if\s+(.+?),\s*then\s+(.+)", re.IGNORECASE),
    "ru": re.compile(r"если\s+(.+?),\s*то\s+(.+)", re.IGNORECASE),
}
CONCLUSION = {
    "en": re.compile(r"(?:therefore|thus|conclusion:)\s*,?\s*(.+)", re.IGNORECASE),
    "ru": re.compile(r"(?:следовательно|значит|вывод:)\s*,?\s*(.+)", re.IGNORECASE),
}
NEGATION = {
    "en": re.compile(r"it is not true that\s+(.+)", re.IGNORECASE),
    "ru": re.compile(r"неверно,\s*что\s+(.+)", re.IGNORECASE),
}
# Nested connectives, quantifiers, modalities and negation are deliberately
# unsupported in unquoted atoms. Quoted atoms are explicitly opaque.
COMPLEX = {
    "en": re.compile(
        r"\b(?:if|then|unless|and|or|not|never|no|all|every|some|none|"
        r"only|either|neither|because|therefore|thus|may|might|must|could|"
        r"usually|probably|always|can|cannot|should)\b",
        re.IGNORECASE,
    ),
    "ru": re.compile(
        r"\b(?:если|то|иначе|или|либо|и|не|нет|никогда|никто|"
        r"все|всё|весь|вся|кажд\w*|некотор\w*|только|потому|"
        r"поэтому|следовательно|значит|может|могут|долж\w*|"
        r"обычно|вероятно|всегда|возмож\w*)\b",
        re.IGNORECASE,
    ),
}
UNSAFE_CONTEXT = re.compile(
    r"\?|/s\b|\b(?:сарказм|шутка|передум\w*|sarcasm|joking|changed my mind)\b",
    re.IGNORECASE,
)


class FormalizationRequest(BaseModel, extra="forbid"):
    text: Annotated[str, Field(min_length=1, max_length=4000, pattern=r"\S")]
    language: Language
    suggest_aliases: bool = False


class Proposition(BaseModel):
    symbol: str
    text: str
    spans: list[tuple[int, int]] = Field(default_factory=list)


class AliasCandidate(BaseModel):
    left: str
    right: str
    forward_entailment: float = Field(ge=0, le=1)
    reverse_entailment: float = Field(ge=0, le=1)


class FormalizationReport(BaseModel):
    status: Literal["candidate", "abstain"]
    scope: Literal["proposed_propositional_abstraction_only"] = "proposed_propositional_abstraction_only"
    requires_human_confirmation: Literal[True] = True
    reason: str | None = None
    propositions: list[Proposition] = Field(default_factory=list)
    formula: Argument | None = None
    inference: InferenceResult | None = None
    alias_candidates: list[AliasCandidate] = Field(default_factory=list)
    alias_candidates_truncated: bool = False
    truth: Literal["unverified"] = "unverified"


class Unsupported(ValueError):
    pass


def key(text):
    # Do not equate synonyms, inflections or pronouns automatically.
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def trim(text, start):
    left = len(text) - len(text.lstrip())
    return text.strip(), start + left


def clean_line(text, start):
    text, start = trim(text, start)
    if text.endswith("."):
        text = text[:-1].rstrip()
    return text, start


class Parser:
    def __init__(self, language):
        self.language = language
        self.atoms = {}

    def literal(self, text, start):
        text, start = trim(text, start)
        negation = NEGATION[self.language].fullmatch(text)
        if negation:
            text, start = trim(negation[1], start + negation.start(1))
        if text.startswith(('"', '«')):
            close = '"' if text[0] == '"' else '»'
            if len(text) < 3 or text[-1] != close or close in text[1:-1]:
                raise Unsupported("malformed_quoted_atom")
            text, start = trim(text[1:-1], start + 1)
        elif COMPLEX[self.language].search(text) or not re.fullmatch(r"[\w \t-]+", text):
            raise Unsupported("unsupported_atom")
        if not text or len(text) > 160 or not re.search(r"\w", text) or UNSAFE_CONTEXT.search(text):
            raise Unsupported("unsupported_atom")
        if any(ch in text for ch in ('"', '«', '»', "\n", "\r")):
            raise Unsupported("unsupported_atom")
        atom_key = key(text)
        if atom_key not in self.atoms:
            if len(self.atoms) >= MAX_ATOMS:
                raise Unsupported("too_many_atoms")
            self.atoms[atom_key] = Proposition(symbol=f"p{len(self.atoms) + 1}", text=text)
        atom = self.atoms[atom_key]
        atom.spans.append((start, start + len(text)))
        return ("!" if negation else "") + atom.symbol

    def clause(self, text, start):
        conditional = CONDITIONAL[self.language].fullmatch(text)
        if conditional:
            a = self.literal(conditional[1], start + conditional.start(1))
            b = self.literal(conditional[2], start + conditional.start(2))
            return [a[1:] if a.startswith("!") else "!" + a, b]
        return [self.literal(text, start)]


def propose(q):
    """Parse only one explicit statement per line, with final conclusion marker."""
    if UNSAFE_CONTEXT.search(q.text):
        return FormalizationReport(status="abstain", reason="ambiguous_context")
    lines = []
    offset = 0
    for raw in q.text.splitlines(keepends=True):
        line, start = clean_line(raw, offset)
        offset += len(raw)
        if line:
            lines.append((line, start))
    if not 2 <= len(lines) <= MAX_LINES:
        return FormalizationReport(status="abstain", reason="unsupported_line_count")
    parser = Parser(q.language)
    try:
        premises = []
        for line, start in lines[:-1]:
            if CONCLUSION[q.language].fullmatch(line):
                raise Unsupported("multiple_conclusions")
            premises.append(parser.clause(line, start))
        text, start = lines[-1]
        conclusion = CONCLUSION[q.language].fullmatch(text)
        if not conclusion:
            raise Unsupported("missing_explicit_conclusion")
        formula = Argument(
            premises=premises,
            conclusion=[parser.clause(conclusion[1], start + conclusion.start(1))],
        )
    except Unsupported as exc:
        return FormalizationReport(status="abstain", reason=str(exc))
    return FormalizationReport(
        status="candidate", propositions=list(parser.atoms.values()),
        formula=formula, inference=infer(formula),
    )


def suggest_equivalence(report, score_pair, threshold=0.85):
    """Optional bounded semantic hints; never alter symbol identity or proof."""
    if report.status != "candidate" or report.inference.status != "invalid":
        return report
    pairs = list(combinations(report.propositions, 2))
    report.alias_candidates_truncated = len(pairs) > MAX_ALIASES
    for left, right in pairs[:MAX_ALIASES]:
        forward = score_pair(left.text, right.text)
        reverse = score_pair(right.text, left.text)
        if not forward or not reverse:
            continue
        if (
            max(forward, key=forward.get) == max(reverse, key=reverse.get) == "entailment"
            and min(forward["entailment"], reverse["entailment"]) >= threshold
        ):
            report.alias_candidates.append(AliasCandidate(
                left=left.symbol, right=right.symbol,
                forward_entailment=forward["entailment"],
                reverse_entailment=reverse["entailment"],
            ))
    return report


def formalize(q, score_pair=None):
    report = propose(q)
    if q.suggest_aliases and score_pair is not None:
        return suggest_equivalence(report, score_pair)
    return report
