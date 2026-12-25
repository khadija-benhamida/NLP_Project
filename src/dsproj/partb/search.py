"""Content search: lexical (BM25) vs semantic (sentence embeddings), plus their rank fusion.

- BM25 (Robertson & Zaragoza 2009) over the dialogue text: lowercased, speaker tags removed, English stop words
  removed, Porter-stemmed (so "complained" matches "complaint" at least on the stem).
- Dense (Sentence-BERT, Reimers & Gurevych 2019): the dialogue is cut into windows of 4 turns (stride 2), because
  the encoder truncates long inputs and a request often concerns one part of the conversation. A dialogue's score
  is its best window's cosine similarity with the request.
- Hybrid: reciprocal rank fusion (k=60) of the two rankings; no weight to tune.

Polarity and setting are applied after content ranking (`apply_criteria`):
  filter  = keep only conversations whose predicted labels match (an analyst asked for them explicitly);
  prefer  = matching conversations first, then the others, each group in content order (never an empty list).
"""
import hashlib
import re

import numpy as np

TAG = re.compile(r"#Person\d+#:?")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
METHODS = ["bm25", "dense", "hybrid"]


def _stop_words():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


STOP = _stop_words()


_STEMMER = []


def tokenize(text, stem=True):
    toks = [w for w in WORD.findall(TAG.sub(" ", text).lower()) if w not in STOP and len(w) > 1]
    if not stem:
        return toks
    if not _STEMMER:
        from nltk.stem import PorterStemmer
        _STEMMER.append(PorterStemmer())
    return [_STEMMER[0].stem(w) for w in toks]


class BM25Index:
    def __init__(self, texts):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(t) or ["_empty_"] for t in texts])

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)


def windows(turns, size=4, stride=2):
    """Turns -> overlapping text windows (speaker tags dropped)."""
    texts = [t for _, t in turns] or [""]
    starts = range(0, max(1, len(texts) - size + stride), stride)
    return [" ".join(texts[s:s + size]) for s in starts if texts[s:s + size]]


class DenseIndex:
    def __init__(self, items, model_name, cache=None, batch_size=64):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")
        self.n_params = sum(p.numel() for p in self.model.parameters())
        chunks, owner = [], []
        for d, it in enumerate(items):
            for w in windows(it["turns"]):
                chunks.append(w)
                owner.append(d)
        self.owner = np.asarray(owner)
        self.n = len(items)
        digest = hashlib.md5("|".join([model_name] + [it["id"] for it in items]).encode()).hexdigest()[:10]
        key = f"{len(items)}_{len(chunks)}_{digest}"
        path = cache / f"dense_{model_name.split('/')[-1]}_{key}.npy" if cache else None
        if path is not None and path.exists():
            self.emb = np.load(path)
        else:
            self.emb = self.model.encode(chunks, batch_size=batch_size, normalize_embeddings=True,
                                         show_progress_bar=False, convert_to_numpy=True)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.emb)

    def scores(self, query):
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        sims = self.emb @ q
        best = np.full(self.n, -1.0)
        np.maximum.at(best, self.owner, sims)
        return best


def ranking(scores):
    """Indices sorted by score (desc); ties keep collection order."""
    return list(np.argsort(-np.asarray(scores), kind="stable"))


def rrf(rankings, k=60):
    fused = {}
    for r in rankings:
        for pos, idx in enumerate(r):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(fused, key=lambda i: (-fused[i], i))


def apply_criteria(order, meta, polarity=None, setting=None, mode="filter"):
    """order: indices in content order; meta[i] = {'polarity': .., 'setting': ..}. Empty criteria are ignored."""
    def ok(i):
        return (not polarity or meta[i]["polarity"] == polarity) and (not setting or meta[i]["setting"] == setting)
    if not polarity and not setting:
        return list(order)
    hits = [i for i in order if ok(i)]
    if mode == "filter":
        return hits
    if mode == "prefer":
        return hits + [i for i in order if not ok(i)]
    raise ValueError(f"unknown mode {mode}")


class Searcher:
    """One object for all methods over one collection."""

    def __init__(self, items, dense_model, cache=None):
        self.items = items
        self.bm25 = BM25Index([it["dialogue"] for it in items])
        self.dense = DenseIndex(items, dense_model, cache=cache)

    def order(self, query, method):
        if method == "bm25":
            return ranking(self.bm25.scores(query))
        if method == "dense":
            return ranking(self.dense.scores(query))
        if method == "hybrid":
            return rrf([ranking(self.bm25.scores(query)), ranking(self.dense.scores(query))])
        raise ValueError(f"unknown method {method}")
