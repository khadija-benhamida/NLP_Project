"""Classify unresolved settings by cosine similarity to training exemplars."""
import numpy as np

from .setting import RULES

# Descriptions document the intended interaction. Only exemplar vectors are scored.
PROFILES = {
    "restaurant": ("Ordering food, selecting a course or dealing with table service.",
                   [30, 83, 297, 9317]),
    "workplace": ("Applying for a job, discussing employment or coordinating staff.",
                  [7, 1968, 2376, 3778]),
    "healthcare": ("Seeking care, describing symptoms or arranging treatment.",
                   [345, 460, 1732, 1557]),
    "shopping": ("Choosing, purchasing or exchanging goods in a retail transaction.",
                 [489, 2335, 3455, 6216]),
    "leisure": ("Planning outings or discussing sports, music and recreational activities.",
                [1124, 747, 3088, 5930]),
    "travel": ("Arranging transportation, flights, accommodation or a journey.",
               [85, 334, 6495, 992]),
    "education": ("Discussing studies, assignments, admission or academic support.",
                  [3543, 5895, 8516, 5318]),
    "personal": ("Discussing close relationships, family life or living arrangements.",
                 [206, 841, 1187, 7401]),
    "banking": ("Handling financial accounts, bank services, transfers or borrowing.",
                [538, 985, 1128, 1313]),
    "other": ("No clear domain, unrelated requests or competing contexts. Examples are illustrative only.",
              [2, 15]),
}
LABELS = tuple(PROFILES)[:-1]
MIN_SIM = 0.60
MIN_GAP = 0.08


def exemplars(ids, vectors, lexical):
    lookup = {key:i for i,key in enumerate(ids)}
    if set(LABELS) != set(RULES) or len(lookup) != len(ids):
        raise ValueError("Invalid categories or IDs")
    keys = [["train_" + str(n) for n in PROFILES[k][1]] for k in LABELS]
    for label, group in zip(LABELS, keys):
        for key in group:
            row = lexical[lookup[key]]
            if row["id"] != key or row["setting"] != label:
                raise ValueError(f"Unexpected exemplar {key}")
    return keys, np.array([[vectors[lookup[k]] for k in group] for group in keys])


def choose(best, second, minimum=MIN_SIM, margin=MIN_GAP):
    if best < minimum:
        return "weak"
    if best - second < margin:
        return "close"
    return "semantic"


def hybrid(lexical, vectors, bank, minimum=MIN_SIM, margin=MIN_GAP):
    """Vectors must follow lexical row order. The bank comes only from training."""
    keys, anchors = bank
    if len(lexical) != len(vectors) or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):
        raise ValueError("Expected one unit vector per lexical row")
    out = [dict(id=r["id"], setting=r["setting"], source="lexical") for r in lexical]
    idx = [j for j,r in enumerate(lexical) if r["setting"] == "other"]
    if not idx:
        return out
    sims = (vectors[idx] @ anchors.reshape(-1, anchors.shape[-1]).T).reshape(len(idx),len(LABELS),-1)
    scores = sims.max(axis=2)
    order = np.argsort(-scores,axis=1,kind="stable")
    for j,i in enumerate(idx):
        first, second = order[j,:2]
        best, runner = float(scores[j,first]), float(scores[j,second])
        reason = choose(best,runner,minimum,margin)
        out[i].update(source=reason, candidate=LABELS[first], runner_up=LABELS[second],
                      cosine=best, margin=best-runner, exemplar=keys[first][sims[j,first].argmax()])
        if reason == "semantic":
            out[i]["setting"] = LABELS[first]
    return out
