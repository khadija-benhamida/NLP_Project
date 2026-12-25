"""System 1 (classical, no pretrained transformer): rewrite, rank, combine.

  1. Segment   turns -> sentences (optionally clauses, see `compress`); greetings and back-channels dropped.
  2. Rewrite   every candidate is put in the third person by hand-written rules (rewrite.py), BEFORE ranking, so the
               ranker scores exactly the text that would be output.
  3. Rank      gradient-boosted trees (decision trees, hand-made features) predict the ROUGE of each candidate
               (supervised extraction in the spirit of Kupiec et al. 1995). Features: position, dialogue act, length,
               TF-IDF centroid, LexRank centrality, learnt word salience, bigram language model of summaries...
  4. Combine   a second boosted model scores whole summaries (one candidate, or two in dialogue order) built from the
               best candidates; it learns length and redundancy jointly. `select="mmr"` is the simpler alternative
               (Carbonell & Goldstein 1998), kept as an ablation.

Everything is learnt on TRAIN: 35% for the word statistics, 65% for steps 3 and 4 with 3-fold cross-fitting (the ranker
that scores a dialogue for step 4 was not trained on it). The 3 models of each step are averaged at prediction time. Options are chosen on VALIDATION (scripts/02_run_classical.py).
"""
import math
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .rewrite import clauses, is_fragment, is_vague, join_sentences, realize, split_sentences, staff_we

BACKCHANNEL = set("""yes yeah yep no ok okay oh well right sure thanks thank you bye goodbye hello hi hey please
good fine great alright hmm uh um really see welcome""".split())
ACTS = ["request", "offer", "suggest", "advise", "ask", "ask_if", "ask_wh", "ask_other", "tell_to", "want", "think",
        "state_self", "tell", "say", "raw"]
DEICTIC = {"it", "that", "this", "these", "those", "he", "she", "him", "her", "one", "there"}
FUNCTION = set("""a an the and or but of to in on at for with is are was were be been am i you he she it we they me my
your our this that these those do does did have has had will would can could should not no so just very there here what
if as from by about his her its their them person1 person2 person3 tell ask say""".split())


def is_backchannel(text):
    toks = re.findall(r"[a-z']+", text.lower())
    return len(toks) <= 2 or all(t in BACKCHANNEL for t in toks)


# ---------------------------------------------------------------- tokens and ROUGE (same conventions as rouge_score)
_STEM = []


@lru_cache(maxsize=200000)
def _stem(w):
    if not _STEM:
        from nltk.stem import PorterStemmer
        _STEM.append(PorterStemmer())
    return _STEM[0].stem(w) if len(w) > 3 else w


def toks(text):
    return tuple(_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()))


def _f1(overlap, n, m):
    return 2 * overlap / (n + m) if overlap else 0.0


def rouge_n(a, b, n):
    ga = Counter(zip(*[a[i:] for i in range(n)]))
    gb = Counter(zip(*[b[i:] for i in range(n)]))
    return _f1(sum((ga & gb).values()), sum(ga.values()), sum(gb.values()))


def rouge_l(a, b):
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = row[j]
            row[j] = prev + 1 if x == y else max(row[j], row[j - 1])
            prev = cur
    return _f1(row[-1], len(a), len(b))


def mean_rouge(a, b):
    return (rouge_n(a, b, 1) + rouge_n(a, b, 2) + rouge_l(a, b)) / 3


# ---------------------------------------------------------------- statistics learnt from train summaries
class WordStats:
    """Salience: log-odds that a dialogue word is kept in the summary. LM: interpolated bigram model of summaries.
    idf: from dialogues."""

    def fit(self, items, m=20):
        kept, seen, df = Counter(), Counter(), Counter()
        uni, bi = Counter(), defaultdict(Counter)
        for it in items:
            ref = toks(it["refs"][0])
            d = set(toks(it["dialogue"]))
            seen.update(d)
            kept.update(d & set(ref))
            df.update(d)
            seq = ("<s>",) + ref + ("</s>",)
            uni.update(seq[1:])
            for x, y in zip(seq, seq[1:]):
                bi[x][y] += 1
        p0 = sum(kept.values()) / sum(seen.values())
        self.base = math.log(p0 / (1 - p0))
        self.sal = {}
        for w, c in seen.items():
            p = (kept[w] + m * p0) / (c + m)
            self.sal[w] = math.log(p / (1 - p))
        self.idf = {w: math.log((1 + len(items)) / (1 + c)) + 1 for w, c in df.items()}
        self.max_idf = math.log(1 + len(items)) + 1
        self.uni, self.n_uni = uni, sum(uni.values())
        self.bi = {x: (dict(c), sum(c.values())) for x, c in bi.items()}
        return self

    def salience(self, w):
        return self.sal.get(w, self.base)

    def lm(self, seq):
        """Mean log-probability per token."""
        tot, prev = 0.0, "<s>"
        for w in list(seq) + ["</s>"]:
            pu = (self.uni.get(w, 0) + 0.1) / (self.n_uni + 5000)
            c, n = self.bi.get(prev, ({}, 0))
            lam = n / (n + 5)
            tot += math.log(lam * (c.get(w, 0) / n if n else 0) + (1 - lam) * pu)
            prev = w
        return tot / (len(seq) + 1)


def _tfidf(words, st):
    v = Counter(w for w in words if w not in FUNCTION)
    v = {w: c * st.idf.get(w, st.max_idf) for w, c in v.items()}
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / n for w, x in v.items()}


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def lexrank(vecs, d=0.85, iters=30):
    n = len(vecs)
    if n == 1:
        return np.ones(1)
    S = np.array([[cosine(a, b) for b in vecs] for a in vecs])
    P = S / np.maximum(S.sum(1, keepdims=True), 1e-9)
    r = np.full(n, 1 / n)
    for _ in range(iters):
        r = (1 - d) / n + d * P.T @ r
    return r * n


# ---------------------------------------------------------------- candidates and features
def candidates(item, st, rewrite=True, compress=True):
    """All candidate sentences of a dialogue with their features (one dict each)."""
    turns = item["turns"]
    sents = []
    for ti, (spk, text) in enumerate(turns):
        for si, s in enumerate(split_sentences(text)):
            sents.append((ti, si, spk, s))
    if not sents:
        return []
    svec = [_tfidf(toks(s), st) for *_, s in sents]
    centroid = Counter()
    for v in svec:
        for w, x in v.items():
            centroid[w] += x
    cn = math.sqrt(sum(x * x for x in centroid.values())) or 1.0
    centroid = {w: x / cn for w, x in centroid.items()}
    lr = lexrank(svec)
    tf = Counter(w for *_, s in sents for w in toks(s) if w not in FUNCTION)
    n_words = sum(len(t.split()) for _, t in turns)
    first = turns[0][0]
    speakers = list(dict.fromkeys(s for s, _ in turns))
    own = {p: " ".join(t for s, t in turns if s == p) for p in speakers}
    out, seen = [], set()
    for k, (ti, si, spk, s) in enumerate(sents):
        # addressee: the previous other speaker, else the next one
        oth = next((turns[j][0] for j in list(range(ti - 1, -1, -1)) + list(range(ti + 1, len(turns)))
                    if turns[j][0] != spk), None) or next((x for x in speakers if x != spk), "#Person2#")
        reply = turns[ti + 1][1] if ti + 1 < len(turns) else ""
        we_out = staff_we(own[spk])
        for vi, src in enumerate([s] + (clauses(s) if compress else [])):
            wordings = realize(spk, oth, src, we_out) if rewrite else [(f"{spk}: {src}", "raw")]
            for text, act in wordings:
                t = toks(text)
                if text in seen or len(t) < 4 or len(t) > 60:
                    continue
                seen.add(text)
                content = [w for w in t if w not in FUNCTION]
                sal = [st.salience(w) for w in content] or [st.base]
                vec = _tfidf(t, st)
                f = [ti / max(len(turns) - 1, 1), ti, len(turns) - 1 - ti, si, k / len(sents), len(turns), n_words,
                     len(t), len(content), len(content) / len(t), len(src.split()) / max(len(s.split()), 1), min(vi, 2),
                     ACTS.index(act), float(spk == first), float("?" in s), sum(c.isdigit() for c in text),
                     sum(w[0].isupper() for w in text.split()[1:]), sum(w in DEICTIC for w in t),
                     cosine(vec, centroid), lr[k], np.mean([tf[w] for w in content]) if content else 0,
                     np.mean(sal), max(sal), sum(x - st.base for x in sal), st.lm(t),
                     len(reply.split()), float(is_backchannel(reply)), text.count("#Person") / len(t)]
                out.append({"text": text, "toks": t, "vec": vec, "sent": k, "turn": ti, "spk": spk,
                            "act": ACTS.index(act), "f": f, "sal": {w: st.salience(w) - st.base for w in content}})
    return out


FEATURES = ["rel_turn", "turn", "turns_left", "sent_in_turn", "rel_sent", "n_turns", "n_words", "len", "n_content",
            "content_ratio", "kept_ratio", "clause", "act", "first_speaker", "question", "digits", "capitals", "deictic",
            "centroid", "lexrank", "mean_tf", "sal_mean", "sal_max", "sal_sum", "lm", "reply_len", "reply_backchannel",
            "tag_ratio"]


def pair_features(cs, scores, n_words, n_turns, st):
    """Features of a whole candidate summary cs (one or two candidates in dialogue order)."""
    a, b = cs[0], cs[-1]
    two = len(cs) == 2
    t = a["toks"] + (b["toks"] if two else ())
    sal = dict(a["sal"], **b["sal"])
    return [float(two), scores[0], scores[-1] if two else 0.0, max(scores), min(scores), sum(scores), len(t),
            len(a["toks"]), len(b["toks"]) if two else 0, cosine(a["vec"], b["vec"]) if two else 0.0,
            len(set(t)) / len(t), sum(sal.values()), sum(sal.values()) / len(t), st.lm(t), float(a["spk"] == b["spk"]),
            b["turn"] - a["turn"], a["turn"] / max(n_turns - 1, 1), b["turn"] / max(n_turns - 1, 1), a["act"], b["act"],
            n_words, n_turns]


def _gbt(seed, cat=None, **kw):
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = {"max_iter": 300, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 60, "l2_regularization": 1.0}
    return HistGradientBoostingRegressor(random_state=seed, categorical_features=cat, **{**p, **kw})


def _penalty(cs):
    """Readability: never a statement without a verb if there is a choice; a small malus (0.02 ROUGE) for a statement
    about "it / that / he..." unless it follows the previous turn in the summary."""
    vague = [is_vague(c["text"]) and (k == 0 or c["turn"] - cs[0]["turn"] > 1) for k, c in enumerate(cs)]
    return sum(is_fragment(c["text"]) for c in cs) + 0.02 * sum(vague)


def summaries(item, cs, st, top):
    """Candidate summaries: the `top` best candidates of distinct sentences, alone and in ordered pairs."""
    best = {}
    for c in sorted(cs, key=lambda c: -c["score"]):
        best.setdefault(c["sent"], []).append(c)
    pool = [c for v in best.values() for c in v[:2]]
    pool = sorted(pool, key=lambda c: -c["score"])[:top]
    sums = [[c] for c in pool]
    sums += [sorted((a, b), key=lambda c: c["sent"]) for i, a in enumerate(pool) for b in pool[i + 1:]
             if a["sent"] != b["sent"]]
    nw, nt = sum(len(t.split()) for _, t in item["turns"]), len(item["turns"])
    return sums, [pair_features(s, [c["score"] for c in s], nw, nt, st) for s in sums]


def _summaries_batch(rows, st, top):
    X, y = [], []
    for item, cs, ref in rows:
        if cs:
            sums, F = summaries(item, cs, st, top)
            X += F
            y += [mean_rouge(sum((c["toks"] for c in s), ()), ref) for s in sums]
    return X, y


def _candidates_batch(items, st, rewrite, compress):
    return [candidates(it, st, rewrite, compress) for it in items]


class ClassicalSummarizer:
    def __init__(self, rewrite=True, compress=False, lexical=True, top=8, folds=3, seed=42, n_jobs=1):
        """lexical=False removes what is learnt from word statistics (salience, language model) from both models.
        compress=True adds clause candidates; off by default: no gain on validation (outputs/runs/classical_ablations.csv)."""
        self.rewrite, self.compress, self.top, self.seed, self.n_jobs = rewrite, compress, top, seed, n_jobs
        self.folds = folds
        self.keep = [i for i, n in enumerate(FEATURES) if lexical or not (n.startswith("sal_") or n == "lm")]
        self.keep2 = [i for i in range(22) if lexical or i not in (11, 12, 13)]

    def _map(self, func, items, *args):
        """func(batch, *args) over batches of items, in `n_jobs` processes."""
        if self.n_jobs == 1:
            return [func(items, *args)]
        from joblib import Parallel, delayed
        step = -(-len(items) // (4 * self.n_jobs))
        return Parallel(n_jobs=self.n_jobs)(delayed(func)(items[s:s + step], *args) for s in range(0, len(items), step))

    def _all_candidates(self, items):
        return [c for part in self._map(_candidates_batch, items, self.st, self.rewrite, self.compress) for c in part]

    def _cands(self, item, cs=None):
        cs = candidates(item, self.st, self.rewrite, self.compress) if cs is None else cs
        if cs:
            X = np.array([c["f"] for c in cs], dtype=float)[:, self.keep]
            for c, s in zip(cs, np.mean([r.predict(X) for r in self.rankers], axis=0)):
                c["score"] = float(s)
        return cs

    def fit(self, train, log=print):
        items = list(train)
        random.Random(self.seed).shuffle(items)
        n = len(items)
        a = int(0.35 * n)
        self.st = WordStats().fit(items[:a])
        rest = items[a:]
        cands = self._all_candidates(rest)
        refs = [toks(it["refs"][0]) for it in rest]
        fold = [i % self.folds for i in range(len(rest))]
        cat = [k for k, i in enumerate(self.keep) if FEATURES[i] == "act"]
        # ranker: one model per fold, trained on the other folds
        X = np.array([c["f"] for cs in cands for c in cs], dtype=float)[:, self.keep]
        y = np.array([mean_rouge(c["toks"], ref) for cs, ref in zip(cands, refs) for c in cs])
        g = np.array([f for cs, f in zip(cands, fold) for _ in cs])
        self.rankers = [_gbt(self.seed + f, cat or None).fit(X[g != f], y[g != f]) for f in range(self.folds)]
        # combiner: every dialogue is scored by the ranker that has not seen it
        scores = np.zeros(len(y))
        for f in range(self.folds):
            scores[g == f] = self.rankers[f].predict(X[g == f])
        k = 0
        for c in (c for cs in cands for c in cs):
            c["score"], k = float(scores[k]), k + 1
        X2, y2 = [], []
        for F, t in self._map(_summaries_batch, list(zip(rest, cands, refs)), self.st, self.top):
            X2 += F
            y2 += t
        X2 = np.array(X2, dtype=float)[:, self.keep2]
        self.combiners = [_gbt(self.seed + f, max_features=0.5).fit(X2, y2) for f in range(self.folds)]
        self.info = {"n_stats": a, "n_models": len(rest), "folds": self.folds, "candidates": len(y), "summaries": len(y2)}
        log(self.info)
        return self

    def summarize(self, item, select="combine", k=2, lam=0.7, max_words=30):
        cs = self._cands(item)
        if not cs:  # nothing but greetings: fall back to the longest turn, tagged
            spk, text = max(item["turns"], key=lambda t: len(t[1].split()))
            return f"{spk} says {' '.join(text.split()[:20]).rstrip('.!?')}."
        if select == "combine":
            sums, F = summaries(item, cs, self.st, self.top)
            pred = np.mean([m.predict(np.array(F, dtype=float)[:, self.keep2]) for m in self.combiners], axis=0)
            chosen = sums[int(np.argmax(pred - [_penalty(s) for s in sums]))]
        else:  # MMR on candidate scores, one candidate per sentence, word budget
            top = max(c["score"] for c in cs) or 1.0
            chosen = []
            while len(chosen) < k:
                left = [c for c in cs if c["sent"] not in {x["sent"] for x in chosen}
                        and (not chosen or sum(len(x["toks"]) for x in chosen) + len(c["toks"]) <= max_words)]
                if not left:
                    break
                chosen.append(max(left, key=lambda c: lam * c["score"] / top - (1 - lam) * max(
                    (cosine(c["vec"], x["vec"]) for x in chosen), default=0.0)))
            chosen.sort(key=lambda c: c["sent"])
        return join_sentences([c["text"] for c in chosen])
