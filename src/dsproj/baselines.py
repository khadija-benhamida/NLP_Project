"""Trivial baselines (required by the brief): they show what the real systems add.
All parameters are derived from TRAIN only.

  lead1 / lead2        : the first 1 / 2 turns, as '#Person1#: text'
  first_n_words        : the first N words of the dialogue (N = mean train summary length)
  centroid (constant)  : ONE fixed sentence for every dialogue: the train summary with the best average unigram F1
                         against other train summaries. It measures how much ROUGE comes from style alone,
                         without reading the dialogue.
"""
import random
import re
from collections import Counter


def lead_turns(item, k=1):
    return " ".join(f"{s}: {t}" for s, t in item["turns"][:k])


def first_n_words(item, n=21):
    words = " ".join(f"{s}: {t}" for s, t in item["turns"]).split()
    return " ".join(words[:n])


def avg_ref_words(train_items):
    lens = [len(it["refs"][0].split()) for it in train_items]
    return round(sum(lens) / len(lens))


def _tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def centroid_summary(train_items, seed=42, n_cand=1500, n_pool=500):
    """The train summary closest on average (unigram F1) to a disjoint pool of other train summaries."""
    refs = [it["refs"][0] for it in train_items]
    idx = random.Random(seed).sample(range(len(refs)), n_cand + n_pool)
    cands, pool = [refs[i] for i in idx[:n_cand]], [refs[i] for i in idx[n_cand:]]
    pool_c = [Counter(_tok(r)) for r in pool]
    pool_n = [sum(c.values()) for c in pool_c]
    best, best_score = "", -1.0
    for c in cands:
        cc = Counter(_tok(c))
        n = sum(cc.values())
        if n == 0:
            continue
        # unigram F1 = 2 * overlap / (len(cand) + len(ref))
        score = sum(2 * sum((cc & pc).values()) / (n + pn) for pc, pn in zip(pool_c, pool_n)) / len(pool_c)
        if score > best_score:
            best, best_score = c, score
    return best
