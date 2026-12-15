"""Development operating-point selection; never tune on external evaluation."""
import math

THRESHOLDS = (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995)


def wilson_upper(errors, count):
    if count == 0:
        return None
    z = 1.959963984540054
    p = errors / count
    d = 1 + z * z / count
    return (p + z * z / (2 * count) + z * math.sqrt(
        p * (1 - p) / count + z * z / (4 * count * count)
    )) / d


def operating_point(truth, scores, threshold):
    pairs = list(zip(truth, scores, strict=True))
    negatives = sum(not label for label, _ in pairs)
    positives = len(pairs) - negatives
    tp = fp = tn = 0
    for label, score in pairs:
        if score is None:
            continue
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid score")
        if score >= threshold:
            tp += int(bool(label))
            fp += int(not label)
        elif score <= 0.3:
            tn += int(not label)
    decided = sum(
        score is not None and (score >= threshold or score <= 0.3)
        for _, score in pairs
    )
    return {
        "threshold": threshold, "n": len(pairs), "positives": positives,
        "negatives": negatives, "tp": tp, "fp": fp, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "fpr": fp / negatives if negatives else None,
        "fpr_wilson_95_upper": wilson_upper(fp, negatives),
        "coverage": decided / len(pairs) if pairs else 0.0,
    }


def select_threshold(truth, scores):
    points = [operating_point(truth, scores, t) for t in THRESHOLDS]
    eligible = [
        p for p in points
        if p["precision"] is not None and p["precision"] >= 0.9
        and p["recall"] is not None and p["recall"] >= 0.7
        and p["fpr"] is not None and p["fpr"] <= 0.03
    ]
    chosen = max(eligible, key=lambda p: (p["recall"], p["precision"], p["threshold"])) if eligible else None
    return {
        "selected": chosen,
        "points": points,
        "status": "development_only" if chosen else "no_feasible_threshold",
        "release_approved": False,
    }
