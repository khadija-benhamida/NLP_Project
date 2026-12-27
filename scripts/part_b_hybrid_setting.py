"""Training-only benchmark using the existing SBERT cache and lexical predictions."""
import json
from collections import Counter
from time import perf_counter

import _path
from dsproj.development import load_development
from dsproj.hybrid_setting import PROFILES, exemplars, hybrid, MIN_SIM, MIN_GAP
from dsproj.part_b_data import fingerprint
from dsproj.semantic import SemanticIndex, MODEL, REVISION
from dsproj.utils import ROOT, out_dir


class CachedEncoder:
    dim = 384
    version = f"{MODEL}@{REVISION}:turns-space:masked-mean:weighted-v1:126"

    def encode(self, texts):
        raise FileNotFoundError("Run part_b_semantic.py first to build the filtered training cache.")


def main():
    out = out_dir("part_b")
    items = load_development()
    report = json.loads((out/"setting_report.json").read_text())
    with (out/"setting_dev.jsonl").open(encoding="utf-8") as f:
        baseline = list(map(json.loads,f))
    assert report["fingerprint"] == fingerprint(items)
    assert [r["id"] for r in baseline] == [i["id"] for i in items]
    assert Counter(r["setting"] for r in baseline) == report["counts"]
    start = perf_counter()
    index = SemanticIndex(items, CachedEncoder(), ROOT/".cache/part_b")
    loaded = perf_counter()
    bank = exemplars(index.ids, index.matrix, baseline)
    rows = hybrid(baseline, index.matrix, bank)
    elapsed = perf_counter()-loaded
    stats = dict(split="filtered_train",fingerprint=report["fingerprint"],cache=index.file.name,
                 encoder=CachedEncoder.version, cache_seconds=loaded-start, fallback_seconds=elapsed,
                 lexical_seconds=report["seconds"], lexical=report["counts"],
                 hybrid=Counter(r["setting"] for r in rows), sources=Counter(r["source"] for r in rows),
                 minimum=MIN_SIM, margin=MIN_GAP, profiles=PROFILES, sensitivity={})
    for minimum,margin in ((.50,.05),(.55,.08),(.60,.08),(.60,.12),(.65,.10)):
        stats["sensitivity"][f"{minimum}/{margin}"] = sum(
            r["cosine"]>=minimum and r["margin"]>=margin for r in rows if "cosine" in r)
    stats["recoveries"] = Counter(b["reason"] for b,r in zip(baseline,rows) if r["source"]=="semantic")
    print({k:v for k,v in stats.items() if k not in ("profiles","encoder","cache","fingerprint")})
    (out/"hybrid_setting_report.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    with (out/"hybrid_setting_dev.jsonl").open("w",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row)+"\n")


if __name__=="__main__":
    main()
