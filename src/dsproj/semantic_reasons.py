"""Cluster signed opinions around examples from the filtered training split only."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .calibration import frozen_label
from .semantic import MODEL, REVISION

MINIMUM = 0.60
GAP = 0.08
ALIASES = {
    "enjoyment of sports and exercise": "enjoyment of sports or outdoor activities",
    "enjoyment of outdoor activities": "enjoyment of sports or outdoor activities",
    "taste": "food or taste",
    "quality": "product quality",
    "helpful service": "helpful people or good service",
    "appealing appearance": "appealing style or appearance",
    "enjoyable experiences": "enjoyment or excitement",
}

SEEDS = Path(__file__).with_name("reason_seeds.json")
SIGNS = ("positive", "negative")
MONEY = re.compile(r"[$£€]\s*\d|\d[\d,. ]*\s*(?:dollars?|yuan|pounds?|cents?|bucks?|euros?)\b", re.I)
REACTION = re.compile(r"^(?:(?:oh|well|yes|no|wow)[ ,!]+)?(?:that|it|this|they|sounds?|looks?|too|you)\b", re.I)
INDIRECT = re.compile(r"\b(?:said|heard|told|reported|says|they think|she thinks|he thinks)\b", re.I)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def normalized(turns):
    return " ".join(" ".join(text.split()).casefold() for _,text in turns)


def direct_events(turns, rows):
    """Retain signed clauses, including more than one occurrence per dialogue."""
    if turns.keys() != rows.keys():
        raise ValueError("Unaligned opinion records")
    for key, row in rows.items():
        for event in row["evidence"]:
            if frozen_label({"evidence":[event]}, "transformer") == "neutral":
                continue
            j, clause = event["turn"], event["clause"]
            speaker, text = turns[key][j-1]
            if event["speaker"] != speaker:
                raise ValueError(f"Speaker mismatch for {key} turn {j}")
            if "?" in clause or INDIRECT.search(clause):
                continue
            if not re.search(r"[a-z]", clause, re.I):
                continue
            yield dict(id=key, turn=j, sign=event["sign"], clause=clause)


def examples(turns, events):
    """Resolve a training ID, turn and substring to one exact retained clause."""
    specs = json.loads(SEEDS.read_text(encoding="utf8"))
    lookup = defaultdict(list)
    for e in events:
        lookup[e["id"],e["turn"],e["sign"]].append(e["clause"])
    bank = []
    for context, source in [(False,specs),(True,specs["context"])]:
        for sign in SIGNS:
            for name, refs in source[sign].items():
                for number,j,substring in refs:
                    key = f"train_{number}"
                    matched = [c for c in lookup[key,j,sign] if substring in c]
                    if len(matched) != 1:
                        raise ValueError(f"Ambiguous or missing example {key} T{j} {substring}")
                    clause = matched[0]
                    text = f"{turns[key][j-2][1]} {clause}" if context else clause
                    bank.append(dict(id=key,turn=j,sign=sign,context=context,name=name,text=text))
    return bank


def views(event, turns):
    clause = event["clause"]
    yield False, clause
    j = event["turn"]
    if (j > 1 and turns[j-2][0] != turns[j-1][0] and len(clause.split()) <= 9
            and REACTION.search(clause)):
        yield True, f"{turns[j-2][1]} {clause}"


def vectors(encoder, texts, cache):
    """An embedding for a whole conversation cannot stand in for one signed clause."""
    cache.mkdir(parents=True,exist_ok=True)
    path = cache / (fingerprint([encoder.version,texts]) + ".npz")
    hit = path.is_file()
    if hit:
        with np.load(path, allow_pickle=False) as saved:
            matrix = saved["embeddings"]
            stats = json.loads(str(saved["stats"]))
    else:
        matrix, stats = encoder.encode(texts)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp,embeddings=matrix,stats=json.dumps(stats))
        tmp.replace(path)
    if matrix.shape != (len(texts),encoder.dim) or not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-5):
        raise ValueError("Invalid clause cache")
    return matrix, dict(stats,cache_hit=hit,unique_strings=len(texts),bytes=path.stat().st_size)


def assign(encoder, cache, bank, turns, events):
    """Nearest example per aspect. Measure the gap against the best different aspect."""
    parts = defaultdict(list)
    for event in events:
        for ctx, text in views(event,turns[event["id"]]):
            parts[event["sign"],ctx].append((event,text))
    texts = sorted({a["text"] for a in bank} | {t for group in parts.values() for _,t in group})
    matrix, stats = vectors(encoder,texts,cache)
    ix = {t:i for i,t in enumerate(texts)}
    candidates = {key:[] for key in turns}
    for (sign,ctx), group in parts.items():
        anchors = [a for a in bank if a["sign"]==sign and a["context"]==ctx]
        names = sorted({a["name"] for a in anchors})
        if len(names)<2:
            raise ValueError("At least two different aspect groups are required")
        sims = matrix[[ix[t] for _,t in group]] @ matrix[[ix[a["text"]] for a in anchors]].T
        scores = np.column_stack([sims[:,[a["name"]==name for a in anchors]].max(1) for name in names])
        best = sims.argmax(1)
        order = np.argsort(-scores,kind="stable")[:,:2]
        for k,(event,_) in enumerate(group):
            a = anchors[best[k]]
            first,second = order[k]
            if a["name"] == "other" or names[first]!=a["name"]:
                continue
            key,j = event["id"],event["turn"]
            if ctx and a["name"] in ("good value","high cost") and not MONEY.search(turns[key][j-2][1]):
                continue
            candidates[key].append(dict(turn=j,clause=event["clause"],sign=sign,
                context=ctx,name=a["name"],anchor_id=a["id"],anchor_turn=a["turn"],
                cosine=float(scores[k,first]),margin=float(scores[k,first]-scores[k,second]),
                runner_up=names[second]))
    return candidates, stats


def collect(hits, turns, candidates, minimum, gap, context=True):
    """At most one vote per ID and aspect, including both signs for mixed IDs."""
    groups = {s:defaultdict(dict) for s in SIGNS}
    for h in hits:
        key = h["id"]
        source = turns[key]
        doc = normalized(source)
        chosen = set()
        for e in sorted(candidates[key],key=lambda e:-e["cosine"]):
            if e["cosine"]<minimum or e["margin"]<gap or (e["context"] and not context):
                continue
            sign,j = e["sign"], e["turn"]
            if re.search(r"\byou (?:must have|will|might|could)\b",e["clause"],re.I):
                continue
            unit = (j,e["clause"],sign)
            if unit in chosen or h["polarity"] not in (sign,"mixed"):
                continue
            chosen.add(unit)
            speaker,text = source[j-1]
            evidence = dict(e, id=key, speaker=speaker, text=text,
                            cue=e["clause"] if e["clause"] in text else text, document=doc)
            if e["context"]:
                person,previous = source[j-2]
                evidence["previous"]=dict(turn=j-1,speaker=person,text=previous)
            groups[sign][e["name"]].setdefault(key,evidence)
    return groups


def extractor(method, candidates, minimum=MINIMUM, gap=GAP):
    if method=="lexical":
        return None
    if method not in ("semantic","clause_only","hybrid"):
        raise ValueError(f"Unknown reason method: {method}")

    def extract(hits, turns, lexical):
        semantic = collect(hits,turns,candidates,minimum,gap,method!="clause_only")
        if method!="hybrid":
            return semantic
        merged = {sign:defaultdict(dict) for sign in SIGNS}
        # A specific recurring activity takes precedence over generic enjoyment at that turn.
        specific = {(key, e["turn"]) for name, records in semantic["positive"].items()
                    if name.startswith("enjoyment of ") and
                    len({v["document"] for v in records.values()}) >= 2
                    for key,e in records.items()}
        for source in (lexical,semantic):
            for sign, groups in source.items():
                for name, by_id in groups.items():
                    for key, e in by_id.items():
                        if name=="enjoyment or excitement" and (key,e["turn"]) in specific:
                            continue
                        merged[sign][ALIASES.get(name,name)].setdefault(key,e)
        return merged
    return extract


def load_candidates(folder, turns, official=True):
    """Reject other splits, stale prototypes, and evidence built for a different corpus."""
    split = "official" if official else "train"
    data = json.loads((folder / f"{split}_candidates.json").read_text(encoding="utf8"))
    meta = data["meta"]
    if (meta["split"] != split or meta["turn_hash"] != fingerprint(turns)
            or meta["spec_hash"] != fingerprint(json.loads(SEEDS.read_text(encoding="utf8")))
            or not meta["model"].startswith(f"{MODEL}@{REVISION}:")
            or data["candidates"].keys() != turns.keys()):
        raise ValueError("Stale or incompatible semantic reason index")
    return data
