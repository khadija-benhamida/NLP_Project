"""Paired replay on identical hits. Do not select settings on the official split."""
import argparse
import hashlib
from statistics import median
from time import perf_counter
import _path
from dsproj.utils import ROOT
from dsproj.synthesis import synthesize, strongest
from dsproj.semantic_reasons import (MINIMUM, GAP, collect, extractor, load_candidates, fingerprint,
                                      normalized, SEEDS)
from part_b_synthesis import BASE, read, save, verify

OUT = BASE/"reasons"
METHODS = ("lexical","clause_only","semantic","hybrid")

# AI inspection of uncertain or unsupported training citations. No human labels.
# A mention alone cannot establish the reason. A different opinion target fails too.
WEAK = {
    ("train_10317",1,"appealing style or appearance"): "Weather, not style.",
    ("train_1242",2,"enjoyment of sports or outdoor activities"): "The preference concerns summer.",
    ("train_2039",2,"discomfort or pain"): "Bleeding observed. The injured speaker denies significant pain.",
    ("train_2786",1,"appealing style or appearance"): "Blue and clear describe the lake without clear approval.",
    ("train_4783",5,"appealing style or appearance"): "Predicted enjoyment of camping.",
    ("train_6595",4,"enjoyment of sports or outdoor activities"): "Destination preference. No activity specified.",
    ("train_666",2,"delays"): "Illness spoiled the start of a trip.",
    ("train_7223",3,"enjoyment of sports or outdoor activities"): "Nature and animals alone do not establish an activity.",
    ("train_9028",1,"delays"): "A factual delay announcement alone conveys no explicit opinion.",
    ("train_9444",7,"enjoyment of sports or outdoor activities"): "Planned exercise. Enjoyment is not explicit."
}


def claims(reasons):
    for groups in reasons.values():
        for claim in groups:
            yield claim


def grid(runs, turns, candidates):
    scores,review = [],{}
    for cosine in (.50,.55,.60,.65,.70):
        for margin in (.04,.08):
            used = set()
            covered = 0
            for r in runs:
                groups = collect(r["results"],turns,candidates,cosine,margin)
                emitted = {k:strongest(v,2,2) for k,v in groups.items()}
                covered += int(any(emitted.values()))
                for c in claims(emitted):
                    for e in c["evidence"]:
                        key = e["id"],e["turn"],c["name"]
                        used.add(key)
                        review[key] = dict(id=key[0],turn=key[1],aspect=key[2],text=e["text"],
                                           supported=key not in WEAK,issue=WEAK.get(key))
            ok = len(used-WEAK.keys())
            scores.append(dict(cosine=cosine,margin=margin,with_reason=covered,
                               distinct_citations=len(used),supported=ok,support_rate=ok/len(used) if used else None))
    return dict(review_type="AI-assisted development review only", grid=scores,
                review=list(review.values()))


def protocol(meta):
    return dict(minimum=MINIMUM,margin=GAP,minimum_distinct_dialogues=2,methods=list(METHODS),
                selected="hybrid",bank_hash=meta["bank_hash"],spec_hash=meta["spec_hash"],
                code_sha256=hashlib.sha256(SEEDS.with_name("semantic_reasons.py").read_bytes()).hexdigest())


def price_demo(turns, candidates, bank):
    """Illustrative training examples selected after inspecting the matches."""
    train_ids = ("train_11277", "train_10415", "train_3420", "train_1028")
    sources = {normalized(turns[e["id"]]) for e in bank}
    frozen = read(BASE/"transformer_frozen_v1.json")
    hits = [dict(id=i, polarity=frozen[i]) for i in train_ids]
    if any(normalized(turns[i]) in sources for i in train_ids):
        raise ValueError("Price demonstration contains prototype dialogue")
    demo = {"note":"Selected training examples, not a test set. Some wording resembles training prototypes."}
    for method in METHODS:
        s = synthesize(hits, turns, reason_extractor=extractor(method,candidates))
        verify(hits,turns,s)
        demo[method]=s
        print(method,s["text"])
    save(OUT/"training_price_demo.json",demo)


def compare(runs,turns,index,baseline):
    out={}
    for method in METHODS:
        provider=extractor(method,index)
        summaries=[]
        times=[]
        for r,b in zip(runs,baseline,strict=True):
            hits=r["results"]
            if r["method"]!=b["method"] or r["query"]!=b["query"]:
                raise ValueError("Wrong replay order")
            for _ in range(3):
                start=perf_counter()
                s=synthesize(hits,turns,reason_extractor=provider)
                times.append((perf_counter()-start)*1000)
            verify(hits,turns,s)
            for key in ("ids","counts","topics"):
                if s[key]!=b[key]:
                    raise ValueError(f"Changed {key}")
            if method=="lexical" and (s["text"]!=b["text"] or s["reasons"]!=b["reasons"]):
                raise ValueError("Lexical reference changed")
            meta={k:r[k] for k in ("qid","query","method","polarity_method","mode","criteria") if k in r}
            summaries.append(dict(**meta,**s))
        selected=[c for s in summaries for c in claims(s["reasons"])]
        out[method]=dict(total=len(runs),with_reason=sum(any(s["reasons"].values()) for s in summaries),
                         groups=len(selected),citations=sum(c["count"] for c in selected),
                         contextual=sum(bool(e.get("context")) for c in selected for e in c["evidence"]),
                         median_ms=median(times),repeats=3,runs=summaries)
    return out


def main(official):
    split="official" if official else "train"
    if official:
        folder=BASE/"official"
        turns=read(folder/"turns.json")
        runs=read(folder/"ranked_t5base_final.json")
        baseline=read(folder/"synthesis.json")["runs"]
        data=load_candidates(OUT,turns)
        if protocol(data["meta"])!=read(OUT/"protocol.json"):
            raise ValueError("Development protocol changed")
    else:
        from dsproj.development import load_development
        turns={i["id"]:i["turns"] for i in load_development()}
        runs=read(BASE/"search_dev.json")["runs"]
        baseline=read(BASE/"synthesis_dev.json")["runs"]
        data=load_candidates(ROOT/".cache/reasons/train",turns,False)
        bank=read(OUT/"training_examples.json")
        if fingerprint(bank)!=data["meta"]["bank_hash"]:
            raise ValueError("Wrong training bank")
        held={normalized(turns[h["id"]]) for r in runs for h in r["results"]}
        if held & {normalized(turns[a["id"]]) for a in bank}:
            raise ValueError("Training example in development replay")
        price_demo(turns,data["candidates"],bank)
        review=grid(runs,turns,data["candidates"])
        save(OUT/"training_review.json",review)
        for item in review["grid"]:
            print(item)
    out=compare(runs,turns,data["candidates"],baseline)
    save(OUT/(split+"_comparison.json"),out)
    if not official:
        save(OUT/"protocol.json",protocol(data["meta"]))
    for name,row in out.items():
        print(name,{k:v for k,v in row.items() if k!="runs"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official",action="store_true")
    main(p.parse_args().official)
