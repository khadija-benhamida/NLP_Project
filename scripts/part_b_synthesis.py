"""Generate and verify short syntheses from saved development or official rankings."""
import argparse
import hashlib
import json
from math import ceil
import platform
from statistics import median
from time import perf_counter

import _path
from dsproj.search import collection_summaries
from dsproj.synthesis import LABELS, synthesize
from dsproj.utils import ROOT

BASE = ROOT / "outputs/part_b"


def verify(hits, source, summary):
    ids = [hit["id"] for hit in hits]
    if ids != summary["ids"] or len(set(ids)) != len(ids):
        raise ValueError("Result IDs do not match the synthesis")
    predictions = {hit["id"]:hit["polarity"] for hit in hits}
    counts = {label:sum(x == label for x in predictions.values()) for label in LABELS}
    if sum(counts.values()) != len(hits) or counts != summary["counts"]:
        raise ValueError("Count mismatch")
    checked = 0
    for kind, claims in [("topics", summary["topics"]), *summary["reasons"].items()]:
        for claim in claims:
            cited = set()
            docs = set()
            for e in claim["evidence"]:
                i, j = e["id"], e["turn"]
                if i not in predictions or i in cited or not 1 <= j <= len(source[i]):
                    raise ValueError("Invalid evidence ID or turn")
                if kind != "topics" and predictions[i] not in (kind, "mixed"):
                    raise ValueError("Sign mismatch")
                if tuple(source[i][j-1]) != (e["speaker"],e["text"]) or e["cue"] not in e["text"]:
                    raise ValueError("Invalid source quotation")
                if e.get("context"):
                    prev = e.get("previous",{})
                    if (j < 2 or prev.get("turn")!=j-1 or
                            tuple(source[i][j-2])!=(prev.get("speaker"),prev.get("text")) or
                            prev.get("speaker")==e["speaker"]):
                        raise ValueError("Invalid preceding turn")
                cited.add(i)
                docs.add(" ".join(" ".join(x.split()).casefold() for _, x in source[i]))
                checked += 1
            if len(cited) != claim["count"] or len(docs) < (1 if kind=="topics" and len(hits)==1 else 2):
                raise ValueError("Insufficient independent evidence")
    return checked


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run(official):
    timings = []
    if official:
        folder = BASE/"official"
        source = read(folder/"turns.json")
        runs = read(folder/"ranked.json")
        start = perf_counter()
        predictions = collection_summaries(ROOT/"outputs/predictions", source)
        load_ms = (perf_counter()-start)*1000
        if len(source) != 1000 or len(runs) != 12:
            raise ValueError("Unexpected collection or run count")
        for r in runs:
            for hit in r["results"]:
                hit["summary"] = predictions[hit["id"]]
        save(folder/"ranked_t5base_final.json", runs)
        save(folder/"t5base_final.json", [dict(id=i, prediction=predictions[i]) for i in source])
    else:
        from dsproj.development import load_development
        source = {row["id"]:row["turns"] for row in load_development()}
        folder = BASE
        runs = read(folder/"search_dev.json")["runs"]
        load_ms = None
    summaries = []
    for r in runs:
        hits = r["results"]
        if len(hits) != r["returned"]:
            raise ValueError("Inconsistent return count")
        result = synthesize(hits,source)
        n = verify(hits,source,result)
        for _ in range(10):
            start = perf_counter()
            repeated = synthesize(hits,source)
            timings.append((perf_counter()-start)*1000)
            if result != repeated:
                raise ValueError("Non-deterministic synthesis")
        metadata = {k:r[k] for k in ("qid","query","method","polarity_method","mode","criteria") if k in r}
        summaries.append(dict(**metadata,checked_citations=n,**result))
    output = dict(source="official" if official else "filtered_train",
                  rules_sha256=hashlib.sha256((ROOT/"src/dsproj/synthesis.py").read_bytes()).hexdigest(),
                  cpu=platform.processor(),python=platform.python_version(),
                  part_a_loading_ms=load_ms, timing_ms=dict(n=len(timings),median=median(timings),
                      p95=sorted(timings)[ceil(.95*len(timings))-1]),runs=summaries)
    save(folder/("synthesis.json" if official else "synthesis_dev.json"),output)
    print(output["source"],len(summaries),"syntheses",sum(s["checked_citations"] for s in summaries),
          "verified citations",output["timing_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official",action="store_true",help="Replay the fixed official rankings")
    run(parser.parse_args().official)
