"""Data analysis: how often do the conversations express opinions? Descriptive only, on train.

Uses the VADER lexicon (Hutto & Gilbert, 2014). A turn counts as positive or negative when its compound score is
at least 0.5 in absolute value. Needs: python -m nltk.downloader vader_lexicon
"""
import _path  # noqa: F401
import json
import re

from nltk.sentiment.vader import SentimentIntensityAnalyzer

from dsproj.data import load_items
from dsproj.utils import out_dir

POLITE = re.compile(r"\b(thank you|thanks|you're welcome|nice to meet you)\b[^.!?]*[.!?]?", re.I)


def shares(items, vader, strip_polite):
    pos = neg = both = none = 0
    for it in items:
        scores = []
        for _, turn in it["turns"]:
            if strip_polite:
                turn = POLITE.sub(" ", turn)
            scores.append(vader.polarity_scores(turn)["compound"])
        p, n = any(s >= 0.5 for s in scores), any(s <= -0.5 for s in scores)
        pos += p and not n
        neg += n and not p
        both += p and n
        none += not p and not n
    total = len(items)
    return {k: round(100 * v / total, 1) for k, v in
            [("only_positive", pos), ("only_negative", neg), ("both", both), ("neither", none)]}


items = load_items("train")
vader = SentimentIntensityAnalyzer()
result = {"n": len(items), "all_turns": shares(items, vader, False),
          "without_politeness": shares(items, vader, True)}
(out_dir() / "opinion_stats.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
