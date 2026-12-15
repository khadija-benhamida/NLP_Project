"""Evaluation harness: multi-reference ROUGE, per-dialogue scores, bootstrap confidence intervals,
paired bootstrap between two systems, human ceiling, and a cheap faithfulness proxy.

ROUGE details (so the report can state them): rouge_score package, stemmer on, F1 x 100, tokenisation lowercases
and drops non-alphanumeric characters (so "#Person1#" counts as the token "person1"). With several references,
the BEST-matching reference is kept for each metric (per dialogue), then scores are averaged over dialogues.
"""
import re

import numpy as np

METRICS = ("rouge1", "rouge2", "rougeL")


def _scorer():
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)


def per_dialogue_rouge(preds, refs):
    """preds {id: str}, refs {id: [ref, ...]} -> {id: {rouge1, rouge2, rougeL}} (F1 in [0, 1], best reference)."""
    sc = _scorer()
    out = {}
    for i in sorted(preds):
        best = sc.score_multi(refs[i], preds[i])
        out[i] = {m: best[m].fmeasure for m in METRICS}
    return out


def rouge_scores(preds, refs):
    """Average over dialogues, F1 x 100."""
    per = per_dialogue_rouge(preds, refs)
    n = max(len(per), 1)
    return {m: round(100 * sum(p[m] for p in per.values()) / n, 2) for m in METRICS}


def bootstrap_ci(per, n_boot=1000, seed=42, alpha=0.05):
    """95% bootstrap CI of the mean score over dialogues. per = output of per_dialogue_rouge."""
    rng = np.random.default_rng(seed)
    ids = sorted(per)
    out = {}
    for m in METRICS:
        v = np.array([per[i][m] for i in ids])
        means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
        out[m] = (round(100 * v.mean(), 2), round(100 * np.quantile(means, alpha / 2), 2),
                  round(100 * np.quantile(means, 1 - alpha / 2), 2))
    return out


def paired_bootstrap(per_a, per_b, metric="rouge1", n_boot=1000, seed=42):
    """Is system A better than B? Resamples dialogues. Returns mean difference (A-B, x100), 95% CI, and the share
    of resamples where A > B (close to 1 or 0 = a real difference; near 0.5 = noise)."""
    rng = np.random.default_rng(seed)
    ids = sorted(set(per_a) & set(per_b))
    d = np.array([per_a[i][metric] - per_b[i][metric] for i in ids])
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"diff": round(100 * d.mean(), 2), "ci": (round(100 * np.quantile(means, 0.025), 2),
                                                      round(100 * np.quantile(means, 0.975), 2)),
            "p_a_better": round(float((means > 0).mean()), 3)}


def human_ceiling(refs):
    """Each human reference scored against the OTHER references (indicative upper bound; uses 2 references
    where systems are scored against 3)."""
    sc = _scorer()
    tot = {m: 0.0 for m in METRICS}
    n = 0
    for rs in refs.values():
        if len(rs) < 2:
            continue
        for k, r in enumerate(rs):
            best = sc.score_multi(rs[:k] + rs[k + 1:], r)
            for m in METRICS:
                tot[m] += best[m].fmeasure
            n += 1
    return {m: round(100 * v / max(n, 1), 2) for m, v in tot.items()}


def _entities(text):
    text = re.sub(r"#Person\d+#", " ", text)
    ents = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        words = sent.split()
        for j, w in enumerate(words):
            w = w.strip(".,;:!?()\"'")
            if not w:
                continue
            if any(c.isdigit() for c in w) or (j > 0 and w[0].isupper() and w != "I"):
                ents.append(w.lower())
    return ents


def faithfulness(preds, dialogues):
    """Share of names/numbers in a summary that also appear in its dialogue (1.0 = nothing invented).
    Rough proxy: misses paraphrases ('two' vs '2') and invented facts that are not names or numbers."""
    found = total = 0
    for i, p in preds.items():
        dl = dialogues[i].lower()
        for e in _entities(p):
            total += 1
            found += e in dl
    return round(found / total, 4) if total else 1.0


def avg_words(preds):
    return round(sum(len(p.split()) for p in preds.values()) / max(len(preds), 1), 1)
