"""Postprocess baseline evidence without changing either original model."""
import json
from functools import lru_cache
from pathlib import Path

CONFIGS = {"vader": (0.25, 0.35), "transformer": (0.50, 0.70)}


def predict_label(row, model, mode):
    if mode not in ("baseline", "strict", "conflict"):
        raise ValueError(mode)
    weak, strong = CONFIGS[model]
    votes, confirmed = set(), set()
    for e in row["evidence"]:
        if e.get("origin") == "endorsement":
            continue
        sign = e["sign"]
        if model == "vader":
            score = abs(e["compound"])
            keep, high = score >= weak, score >= strong
        else:
            score = e["probabilities"][sign]
            keep, high = score > weak, score > strong
        if keep:
            votes.add(sign)
        if high:
            confirmed.add(sign)
    if mode == "strict" or (mode == "conflict" and len(votes) == 2):
        votes = confirmed
    return "mixed" if len(votes) == 2 else next(iter(votes), "neutral")


@lru_cache(maxsize=2)
def _mode(model):
    cfg = json.loads(Path(__file__).with_name("polarity_v1.json").read_text())[model]
    if tuple(cfg["thresholds"]) != CONFIGS[model]:
        raise ValueError("Frozen threshold mismatch")
    return cfg["mode"]


def frozen_label(row, model):
    return predict_label(row, model, _mode(model))
