"""Conversation polarity = one shared aggregation rule over turn-level opinion scores.

Two turn scorers are compared (brief 4.3: one classical, one pretrained transformer):
  - VaderScorer: VADER lexicon and rules (Hutto & Gilbert 2014), compound score in [-1, 1].
  - HFScorer:    a pretrained sentiment classifier, score = p(positive) - p(negative), also in [-1, 1].
Both see the same cleaned turns and go through the same `aggregate`, so the comparison isolates the scorer.

Politeness formulas ("thank you", "sorry", greetings) are removed before scoring: by our guidelines they are
not opinions. The aggregation parameters are tuned on annotation/polarity_dev.csv (TRAIN dialogues) only;
never on the 80 evaluation dialogues.
"""
import itertools
import re

LABELS = ["positive", "negative", "neutral", "mixed"]
DEFAULT_PARAMS = {"turn_t": 0.5, "min_mass": 0.5, "mix_ratio": 0.5}
GRID = {
    "turn_t": [0.05, 0.2, 0.35, 0.5, 0.65, 0.8],
    "min_mass": [0.3, 0.5, 0.8, 1.2, 1.6, 2.0],
    "mix_ratio": [0.25, 0.4, 0.6, 0.8, 1.01],  # 1.01 = never "mixed"
}

POLITE = re.compile(
    r"\b(?:thank you(?: very much| so much)?|thanks(?: a lot)?|many thanks|please|you'?re welcome|"
    r"no problem|sorry|i'?m sorry|excuse me|pardon(?: me)?|good (?:morning|afternoon|evening|night)|"
    r"hello|hi|hey|good-?bye|bye|see you(?: later| soon| then)?|nice to (?:meet|see) you|"
    r"have a (?:nice|good|great) (?:day|time|trip|weekend|evening))\b[\s,.!]*",
    re.I,
)
TAG = re.compile(r"#Person\d+#")


def clean_turn(text):
    """Remove politeness formulas and speaker tags; '' if nothing evaluative can remain."""
    t = " ".join(POLITE.sub(" ", TAG.sub(" ", text)).split())
    return t if re.search(r"[A-Za-z]{2}", t) else ""


def opinion_turns(item):
    """[(turn_index, speaker, cleaned_text)] for turns that still contain text after cleaning."""
    out = []
    for i, (spk, text) in enumerate(item["turns"]):
        c = clean_turn(text)
        if c:
            out.append((i, spk, c))
    return out


class VaderScorer:
    name = "vader"

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.sia = SentimentIntensityAnalyzer()

    def score(self, texts):
        return [self.sia.polarity_scores(t)["compound"] for t in texts]


class HFScorer:
    name = "roberta"

    def __init__(self, model_name, batch_size=32):
        from transformers import pipeline
        self.pipe = pipeline("text-classification", model=model_name, top_k=None, device=-1)
        self.batch_size = batch_size
        names = {v.lower() for v in self.pipe.model.config.id2label.values()}
        if not any("pos" in n for n in names) or not any("neg" in n for n in names):
            raise ValueError(f"{model_name}: labels {names} do not name positive/negative classes")
        self.n_params = sum(p.numel() for p in self.pipe.model.parameters())

    def score(self, texts):
        if not texts:
            return []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch: less padding
        outs = [None] * len(texts)
        for i, o in zip(order, self.pipe([texts[i] for i in order], batch_size=self.batch_size,
                                         truncation=True, max_length=128)):
            outs[i] = o
        res = []
        for o in outs:
            p = {d["label"].lower(): d["score"] for d in o}
            pos = sum(v for k, v in p.items() if "pos" in k)
            neg = sum(v for k, v in p.items() if "neg" in k)
            res.append(pos - neg)
        return res


def aggregate(scores, turn_t=0.5, min_mass=0.5, mix_ratio=0.5):
    """Turn scores in [-1, 1] -> conversation label.

    A turn is an opinion if |score| >= turn_t. pos/neg = summed strength of positive/negative opinion turns.
    - neither side reaches min_mass                         -> neutral
    - both sides reach min_mass and the weaker side is at
      least mix_ratio of the stronger one                   -> mixed
    - otherwise                                             -> the stronger side
    """
    pos = sum(s for s in scores if s >= turn_t)
    neg = sum(-s for s in scores if s <= -turn_t)
    if pos < min_mass and neg < min_mass:
        return "neutral"
    if min(pos, neg) >= min_mass and min(pos, neg) >= mix_ratio * max(pos, neg):
        return "mixed"
    return "positive" if pos > neg else "negative"


def tune(turn_scores, gold, grid=GRID):
    """Grid search on DEV labels only. turn_scores: id -> [scores]; gold: id -> label.
    Returns (best_params, best_macro_f1, best_accuracy). Ties are broken by accuracy, then grid order."""
    from sklearn.metrics import accuracy_score, f1_score
    ids = [i for i in gold if i in turn_scores]
    if not ids:
        raise ValueError("no dev dialogue has both a label and turn scores")
    y = [gold[i] for i in ids]
    best = None
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals))
        pred = [aggregate(turn_scores[i], **p) for i in ids]
        key = (f1_score(y, pred, labels=LABELS, average="macro", zero_division=0), accuracy_score(y, pred))
        if best is None or key > best[0]:
            best = (key, p)
    return best[1], best[0][0], best[0][1]
