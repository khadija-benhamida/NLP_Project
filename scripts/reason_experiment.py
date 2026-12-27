"""Prepare the signed-clause index and compare reason extraction methods offline."""
import argparse
import os
import sys
from time import perf_counter
import json
import _path
from dsproj.utils import ROOT

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0,str(ROOT/".cache/sbert-libs"))
from dsproj.semantic import Encoder
from dsproj.semantic_reasons import assign, direct_events, examples, fingerprint, normalized
from dsproj.development import load_development
from part_b_synthesis import BASE, read, save

OUT = BASE/"reasons"
CACHE = ROOT/".cache/reasons"


def training():
    turns = {i["id"]: i["turns"] for i in load_development()}
    rows = {r["id"]:r for r in map(json.loads,(BASE/"transformer_predictions.jsonl").open(encoding="utf8"))}
    events = list(direct_events(turns,rows))
    bank = examples(turns,events)
    held = {normalized(turns[h["id"]]) for r in read(BASE/"search_dev.json")["runs"] for h in r["results"]}
    if any(normalized(turns[e["id"]]) in held for e in bank):
        raise ValueError("Prototype overlap with development replay")
    return turns,events,bank


def official():
    from compare_reasons import protocol
    from dsproj.transformer_polarity import RobertaScorer, segments, classify
    from dsproj.search import opinion
    from dsproj.semantic_reasons import SEEDS
    from fetch_sentiment import PATH
    bank = read(OUT/"training_examples.json")
    if protocol(dict(bank_hash=fingerprint(bank),spec_hash=fingerprint(read(SEEDS)))) != read(OUT/"protocol.json"):
        raise ValueError("Freeze and verify the development configuration before replay")
    folder = BASE/"official"
    turns = read(folder/"turns.json")
    retained = read(folder/"roberta.json")
    if len(turns)!=1000 or any(not e["id"].startswith("train_") for e in bank):
        raise ValueError("Invalid collection or training bank")
    items = [dict(id=i,turns=t) for i,t in turns.items()]
    model = RobertaScorer(PATH)
    scores = model.score(list(dict.fromkeys(e["clause"] for i in items for e in segments(i))))
    rows = {i["id"]:classify(i,scores) for i in items}
    for key,row in rows.items():
        if opinion(row,"transformer")["polarity"] != retained[key]["polarity"]:
            raise ValueError(f"Changed frozen prediction for {key}")
    return turns,list(direct_events(turns,rows)),bank


def prepare(is_official):
    from dsproj.semantic_reasons import SEEDS
    import torch
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    split = "official" if is_official else "train"
    start = perf_counter()
    turns, events, bank = official() if is_official else training()
    if not is_official:
        save(OUT/"training_examples.json",bank)
    data_time = perf_counter()-start
    start = perf_counter()
    encoder = Encoder()
    load_time = perf_counter()-start
    start = perf_counter()
    candidates,stats = assign(encoder,CACHE/split,bank,turns,events)
    meta = dict(split=split,model=encoder.version,device=encoder.device,rows=len(turns),
        events=len(events),anchors=len(bank),bank_hash=fingerprint(bank),
        turn_hash=fingerprint(turns),spec_hash=fingerprint(read(SEEDS)),
        source_and_scoring_seconds=data_time,load_seconds=load_time,
        assignment_seconds=perf_counter()-start,stats=stats)
    meta["gpu"]=torch.cuda.get_device_name() if encoder.device=="cuda" else None
    meta["peak_gpu_bytes"]=torch.cuda.max_memory_allocated() if encoder.device=="cuda" else None
    path = (OUT if is_official else CACHE/split)/f"{split}_candidates.json"
    save(path,dict(meta=meta,candidates=candidates))
    save(OUT/(split+("_cached" if stats["cache_hit"] else "_index")+".json"),meta)
    print(meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official",action="store_true",help="Use only after choosing settings on train")
    prepare(p.parse_args().official)
