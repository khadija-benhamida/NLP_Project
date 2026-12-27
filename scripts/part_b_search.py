"""Offline Part B search CLI and paired development benchmark."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import _path
from dsproj.utils import ROOT, out_dir

os.environ["HF_HUB_OFFLINE"] = "1"
from dsproj.search import POLARITIES, SETTINGS
from dsproj.search_dev import development_search

METHODS = ("bm25","sbert")
MODELS = ("vader","roberta")
DEV = [
    ("hotel reservation","negative","travel"),
    ("book accommodation","neutral","travel"),
    ("toothache dentist","negative","healthcare"),
    ("outdoor activities","positive","leisure"),
]


def demo():
    import numpy as np
    start = perf_counter()
    engine = development_search(METHODS,MODELS)
    report = dict(split="filtered_train",size=len(engine.items),
                  setup_seconds=perf_counter()-start,cache_hit=engine.indexes["sbert"].hit,
                  device=engine.indexes["sbert"].encoder.device, runs=[], latency_ms={})
    out = out_dir("part_b")
    for method in METHODS:
        reference = json.loads((out/"semantic_dev.json").read_text())[method]["queries"]
        for q,p,s in DEV:
            content = engine.search(q,method=method)
            if q in reference:
                assert [r["id"] for r in content["results"]] == [r["id"] for r in reference[q]]
            report["runs"].append(content)
            for model in MODELS:
                for mode in ("hard","soft"):
                    run = engine.search(q,method=method,polarity_method=model,mode=mode,polarity=p,setting=s)
                    for hit in run["results"]:
                        assert hit["polarity"]==p
                        assert hit["setting"] == s or (mode=="soft" and hit["setting"]=="other")
                    report["runs"].append(run)
        for mode in ("content","hard","soft"):
            times = []
            for _ in range(5):
                for q,p,s in DEV:
                    for model in MODELS:
                        options = {} if mode=="content" else dict(polarity=p,setting=s,mode=mode)
                        start = perf_counter()
                        engine.search(q,method=method,polarity_method=model,**options)
                        times.append((perf_counter()-start)*1000)
            report["latency_ms"][method+"_"+mode] = dict(n=len(times),
                median=float(np.median(times)),p95=float(np.percentile(times,95)))
    empty = engine.search("toothache", setting="banking", polarity="mixed")
    if empty["results"]:
        empty = engine.search("zzznomatchzzz")
    assert empty["returned"]==0 and empty["empty_reason"]
    report["empty_example"]=empty
    (out/"search_dev.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(report["latency_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query",nargs="?")
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--method",choices=METHODS,default="bm25")
    parser.add_argument("--polarity-method",choices=MODELS,default="vader")
    parser.add_argument("--polarity",choices=POLARITIES)
    parser.add_argument("--setting",choices=SETTINGS)
    parser.add_argument("--mode",choices=("hard","soft"),default="hard")
    parser.add_argument("--limit",type=int,default=10)
    parser.add_argument("--min-score",type=float)
    parser.add_argument("--summaries",type=Path,help="Part A predictions for filtered train IDs")
    args = vars(parser.parse_args())
    if args["demo"] or args["method"]=="sbert":
        sys.path.insert(0,str(ROOT/".cache/sbert-libs"))
    if args.pop("demo"):
        if len(sys.argv)!=2:
            parser.error("--demo must be used alone")
        return demo()
    if not (args["query"] or "").strip() or args["limit"]<1:
        parser.error("Provide a non-empty query and a positive limit")
    engine = development_search([args["method"]],[args["polarity_method"]],args.pop("summaries"))
    print(json.dumps(engine.search(**args),indent=2))


if __name__=="__main__":
    main()
