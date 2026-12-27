"""Common multi-criteria retrieval over aligned in-memory indexes."""
import json

from .bm25 import tokenize
from .calibration import frozen_label
from .setting import RULES

SETTINGS = (*RULES, "other")
POLARITIES = ("positive", "negative", "neutral", "mixed")


def load_summaries(path, ids):
    """Read Part A prediction rows. Missing IDs remain unavailable."""
    if path is None:
        return {}
    summaries = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig")):
        key, value = row["id"], row["prediction"]
        if key not in ids or key in summaries or not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid, duplicate or out-of-collection prediction: {key}")
        summaries[key] = value.strip()
    return summaries


def collection_summaries(folder, ids, override=None):
    """Require full ID coverage on the official collection, with no silent fallback."""
    ids = set(ids)
    if override is not None:
        summaries = load_summaries(override, ids)
    else:
        summaries = {}
        for split, prefix in (("validation", "dev_"), ("test", "test_")):
            expected = {k for k in ids if k.startswith(prefix)}
            path = folder / f"t5base_final__{split}.json"
            summaries.update(load_summaries(path, expected))
    missing = ids - summaries.keys()
    if missing:
        raise ValueError(f"Missing Part A predictions for {len(missing)} IDs, e.g. {min(missing)}")
    return summaries


def opinion(row, model):
    # Return the strongest direct evidence per retained sign, in dialogue order.
    best = {}
    for e in row["evidence"]:
        if e.get("origin") == "endorsement":
            continue
        sign = e["sign"]
        score = abs(e["compound"]) if model == "vader" else e["probabilities"][sign]
        if sign not in best or score > best[sign][0]:
            best[sign] = score, e
    evidence = [e for _, e in best.values() if frozen_label({"evidence":[e]}, model) != "neutral"]
    return dict(polarity=frozen_label(row, model), evidence=sorted(evidence,key=lambda e:e["turn"]))


class Search:
    def __init__(self, items, indexes, opinions, settings, summaries=None):
        self.items = {i["id"]:i for i in items}
        self.indexes = indexes
        self.opinions = opinions
        self.settings = settings
        self.summaries = summaries or {}
        if len(self.items) != len(items) or any(set(table) != self.items.keys()
                                               for table in [settings,*opinions.values()]):
            raise ValueError("Inconsistent search collection IDs")

    def search(self, query, *, method="bm25", polarity_method="vader", polarity=None,
               setting=None, mode="hard", limit=10, min_score=None):
        if not query.strip() or limit < 1:
            raise ValueError("Provide a non-empty query and a positive limit")
        if method not in self.indexes or polarity_method not in self.opinions:
            raise ValueError("Requested model is not loaded")
        if (polarity not in (None,*POLARITIES) or setting not in (None,*SETTINGS)
                or mode not in ("hard","soft")):
            raise ValueError("Unknown search criterion")
        labels = self.opinions[polarity_method]
        hits = self.indexes[method].search(query, limit=len(self.items))
        eligible = []
        exact = 0
        for hit in hits:
            key = hit["id"]
            if min_score is not None and hit["score"] < min_score:
                continue
            if polarity and labels[key]["polarity"] != polarity:
                continue
            actual = self.settings[key]["setting"]
            unknown = setting is not None and setting != actual
            if unknown and (mode != "soft" or actual != "other"):
                continue
            exact += int(not unknown)
            cost = hit["rank"] * (2 if unknown else 1)
            eligible.append((cost, unknown, hit["rank"], hit))
        eligible.sort(key=lambda x:x[:3])
        results = []
        for rank, (cost, unknown, original, hit) in enumerate(eligible[:limit],1):
            key = hit["id"]
            meta = self.settings[key]
            turns = self.items[key]["turns"]
            terms = hit["term_scores"] or {}
            preview = max(range(len(turns)),key=lambda i:sum(
                terms.get(t,0) for t in set(tokenize(turns[i][1])))) if terms else 0
            speaker, text = turns[preview]
            results.append(dict(rank=rank, id=key, relevance_score=hit["score"],
                content_rank=original, rank_cost=cost, polarity=labels[key]["polarity"],
                setting=meta["setting"], setting_match="unknown" if unknown else
                ("exact" if setting else "unrestricted"), summary=self.summaries.get(key),
                evidence=dict(term_scores=hit["term_scores"],
                    preview=dict(turn=preview+1, speaker=speaker, text=text),
                    polarity=labels[key]["evidence"], setting=meta)))
        reason = None
        if not results:
            reason = "no_content_matches" if not hits else "no_matches_under_requested_constraints"
        return dict(query=query, method=method, polarity_method=polarity_method, mode=mode,
                    criteria=dict(polarity=polarity,setting=setting,min_score=min_score),
                    content_candidates=len(hits), eligible=len(eligible), exact_candidates=exact,
                    returned=len(results), empty_reason=reason, results=results)
