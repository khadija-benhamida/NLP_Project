"""Part B evaluation helpers: annotator agreement, polarity scores, precision at k."""
from .polarity import LABELS


def norm_label(x):
    """Accept 'pos', 'Positive ', 'neg', 'neu', 'mix'... -> canonical label, '' if empty, ValueError if unknown."""
    x = (x or "").strip().lower()
    if not x:
        return ""
    if len(x) < 3:
        raise ValueError(f"ambiguous polarity label {x!r}: write at least 3 letters (pos, neg, neu, mix)")
    for lab in LABELS:
        if lab.startswith(x[:3]):
            return lab
    raise ValueError(f"unknown polarity label {x!r} (use one of {LABELS})")


def agreement(a, b):
    """a, b: id -> label (non-empty) for the same dialogues. Cohen's kappa and raw agreement."""
    from sklearn.metrics import cohen_kappa_score
    ids = sorted(set(a) & set(b))
    ya, yb = [a[i] for i in ids], [b[i] for i in ids]
    return {"n": len(ids), "raw_agreement": round(sum(x == y for x, y in zip(ya, yb)) / max(1, len(ids)), 4),
            "cohen_kappa": round(float(cohen_kappa_score(ya, yb, labels=LABELS)), 4) if ids else None,
            "disagreements": [i for i, x, y in zip(ids, ya, yb) if x != y]}


def polarity_scores(gold, pred):
    """gold, pred: id -> label. Accuracy, macro-F1 (over the 4 labels) and confusion matrix (rows = gold)."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    ids = sorted(gold)
    y, p = [gold[i] for i in ids], [pred[i] for i in ids]
    return {"n": len(ids), "accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, labels=LABELS, average="macro", zero_division=0), 4),
            "per_class_f1": dict(zip(LABELS, [round(v, 4) for v in
                                              f1_score(y, p, labels=LABELS, average=None, zero_division=0)])),
            "confusion": confusion_matrix(y, p, labels=LABELS).tolist()}


def precision_at(ranked_ids, relevant, k):
    """relevant: set of ids judged relevant. A list shorter than k counts missing ranks as not relevant."""
    return sum(1 for i in ranked_ids[:k] if i in relevant) / k


def confusion_md(conf, title):
    head = "| gold \\ predicted | " + " | ".join(LABELS) + " |"
    rows = [f"| {lab} | " + " | ".join(str(v) for v in conf[r]) + " |" for r, lab in enumerate(LABELS)]
    return "\n".join([f"**{title}**", "", head, "|" + "---|" * (len(LABELS) + 1)] + rows)
