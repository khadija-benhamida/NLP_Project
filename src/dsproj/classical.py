"""System 1 (classical, no pretrained transformer): supervised turn selector + MMR + rule-based rewrite.

Pipeline:  parse turns -> drop back-channel turns -> score each turn (logistic regression on hand-made
features, labels = overlap with the reference on TRAIN) -> pick k turns with MMR -> rewrite to 3rd person.

Ideas to extend (see TODO.md): fastText/GloVe similarity feature, named entities, POS cues, ablations vs sumy.
"""
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from .rewrite import to_third_person

BACKCHANNEL = set("""yes yeah yep no ok okay oh well right sure thanks thank you bye goodbye hello hi hey please
good fine great alright hmm uh um really see welcome""".split())
STOP = set("""a an the and or but of to in on at for with is are was were be been am i you he she it we they me my
your our this that these those do does did have has had will would can could should not no yes so just very there
here what""".split())
CUES = set("""need want like problem help please how why wonder hope planning going tomorrow today because sorry buy
book job interview price meeting appointment""".split())


def is_backchannel(text):
    toks = re.findall(r"[a-z']+", text.lower())
    return len(toks) <= 2 or all(t in BACKCHANNEL for t in toks)


def content_tokens(text):
    return [t for t in re.findall(r"[a-z]+", text.lower()) if t not in STOP]


def uni_f1(cand, ref):
    """Unigram F1 between two token lists (used to label train turns, no external dependency)."""
    if not cand or not ref:
        return 0.0
    ov = sum((Counter(cand) & Counter(ref)).values())
    if ov == 0:
        return 0.0
    p, r = ov / len(cand), ov / len(ref)
    return 2 * p * r / (p + r)


def dialogue_features(item, vec):
    """One feature row per turn."""
    turns = item["turns"]
    n = len(turns)
    texts = [t for _, t in turns]
    X = vec.transform(texts)
    centroid = np.asarray(X.mean(axis=0))
    sims = cosine_similarity(X, centroid).ravel()
    first_spk = turns[0][0]
    rows = []
    for i, (spk, text) in enumerate(turns):
        words = text.split()
        rows.append([
            i / max(n - 1, 1), i, float(i == 0), float(i == n - 1), len(words), np.log1p(len(words)),
            float(spk == first_spk), float("?" in text), sum(ch.isdigit() for ch in text),
            sum(w[0].isupper() for w in words[1:]), len(CUES & set(re.findall(r"[a-z]+", text.lower()))),
            sims[i], float(is_backchannel(text)),
        ])
    return np.array(rows, dtype=float)


def train_selector(train_items, label_ratio=0.8):
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vec.fit([t for it in train_items for _, t in it["turns"]])
    Xs, ys = [], []
    for it in train_items:
        ref = content_tokens(it["refs"][0])
        scores = np.array([uni_f1(content_tokens(t), ref) for _, t in it["turns"]])
        mx = scores.max() if len(scores) else 0
        Xs.append(dialogue_features(it, vec))
        ys.append((scores >= label_ratio * mx) & (mx > 0))
    X, y = np.vstack(Xs), np.concatenate(ys).astype(int)
    clf = None
    if len(set(y)) > 1:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
    return {"vec": vec, "clf": clf}


def turn_probs(item, model):
    X = dialogue_features(item, model["vec"])
    if model["clf"] is None:  # degenerate fallback: earlier turns are more important
        return 1 - X[:, 0]
    return model["clf"].predict_proba(X)[:, 1]


def select_turns(item, model, k=2, lam=0.7, max_words=40):
    """MMR selection: lam * importance - (1 - lam) * similarity to already selected turns."""
    turns = item["turns"]
    cands = [i for i, (_, t) in enumerate(turns) if not is_backchannel(t)] or list(range(len(turns)))
    p = turn_probs(item, model)
    V = model["vec"].transform([turns[i][1] for i in cands])
    S = cosine_similarity(V)
    chosen, words = [], 0
    while len(chosen) < k and len(chosen) < len(cands):
        best, best_val = None, -1e9
        for a, i in enumerate(cands):
            if a in chosen:
                continue
            red = max((S[a, b] for b in chosen), default=0.0)
            val = lam * p[i] - (1 - lam) * red
            if val > best_val:
                best, best_val = a, val
        n_words = len(turns[cands[best]][1].split())
        if chosen and words + n_words > max_words:
            break
        chosen.append(best)
        words += n_words
    return sorted(cands[a] for a in chosen)


def summarize(item, model, k=2, lam=0.7, max_words=40, variant="frame"):
    turns = item["turns"]
    out = []
    for i in select_turns(item, model, k, lam, max_words):
        spk, text = turns[i]
        oth = next((s for s, _ in turns if s != spk), spk)
        out.append(to_third_person(spk, oth, text, variant))
    return " ".join(out)
