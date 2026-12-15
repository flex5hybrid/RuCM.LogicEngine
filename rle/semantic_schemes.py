"""Zero-shot argument-scheme review using NLI descriptions, not logical proof.

Offline candidate only. An NLI entailment score is not a calibrated
probability that a speaker committed a fallacy.
"""

from math import isclose, isfinite

from .calibration import THRESHOLDS, operating_point

HYPOTHESES = {
    "en": {
        "ad_hominem": "The speaker dismisses an argument on the basis of a personal attack on its author.",
        "appeal_to_emotion": "The speaker uses an emotional reaction instead of a relevant reason for the conclusion.",
        "irrelevant_authority": "The speaker relies on someone's authority outside their relevant expertise.",
        "hasty_generalization": "The speaker draws a broad conclusion about a group from insufficient examples.",
        "red_herring": "The speaker diverts the argument to an unrelated issue instead of addressing the original issue.",
        "false_causality": "The speaker treats the order or coincidence of events as sufficient proof of causation.",
    },
    "ru": {
        "ad_hominem": "Говорящий отвергает довод на основании личного выпада против его автора.",
        "appeal_to_emotion": "Говорящий подменяет относящееся к выводу основание эмоциональной реакцией.",
        "irrelevant_authority": "Говорящий ссылается на авторитет человека вне области его компетенции.",
        "hasty_generalization": "Говорящий делает общий вывод о группе на основании недостаточного числа примеров.",
        "red_herring": "Говорящий уводит спор на постороннюю тему вместо рассмотрения исходного вопроса.",
        "false_causality": "Говорящий считает последовательность или совпадение событий достаточным доказательством причинной связи.",
    },
}


def scores_for(text, language, nli_scores):
    """All scheme descriptions must be evaluated or the candidate abstains."""
    if not 1 <= len(text.strip()) <= 1000:
        return {}
    scores = {}
    for kind, hypothesis in HYPOTHESES[language].items():
        result = nli_scores(text, hypothesis)
        if not result:
            return {}
        if (
            set(result) != {"entailment", "neutral", "contradiction"}
            or not all(isfinite(v) and 0 <= v <= 1 for v in result.values())
            or not isclose(sum(result.values()), 1, abs_tol=1e-5)
        ):
            raise ValueError("invalid NLI probabilities")
        scores[kind] = result["entailment"]
    return scores


def strongest(scores, threshold=0.85):
    """Return at most one candidate; a tie or low support is not a verdict."""
    if not scores:
        return "abstain"
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    kind, value = ranked[0]
    if value < threshold or (len(ranked) > 1 and value == ranked[1][1]):
        return "abstain"
    return kind


def binary_point(truth, results, threshold):
    # Count ties and blocked/overlength records as abstentions.
    values = [
        max(scores.values()) if strongest(scores, threshold) != "abstain" else None
        for scores in results
    ]
    point = operating_point(truth, values, threshold)
    point.pop("tn")
    point.pop("coverage")
    point["review_rate"] = (point["tp"] + point["fp"]) / point["n"] if point["n"] else 0.0
    return point


def calibrate(truth, results):
    points = [binary_point(truth, results, threshold) for threshold in THRESHOLDS]
    eligible = [
        point for point in points
        if point["precision"] is not None and point["precision"] >= 0.9
        and point["recall"] is not None and point["recall"] >= 0.7
        and point["fpr"] is not None and point["fpr"] <= 0.03
    ]
    selected = max(eligible, key=lambda p: (p["recall"], p["precision"], p["threshold"])) if eligible else None
    return {"selected": selected, "points": points, "release_approved": False}
