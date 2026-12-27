"""Build the common interface from training artifacts only."""
import json
from .bm25 import BM25
from .development import load_development
from .part_b_data import fingerprint
from .search import Search, load_summaries, opinion
from .utils import ROOT


def development_search(methods=("bm25",), polarity_methods=("vader",), summaries=None):
    out = ROOT / "outputs/part_b"
    items = load_development()
    ids = {i["id"] for i in items}
    digest = fingerprint(items)

    def verify(name):
        report = json.loads((out/name).read_text())
        if report["fingerprint"] != digest:
            raise ValueError(f"Stale {name}")
        return report

    def records(name):
        with (out/name).open(encoding="utf-8") as f:
            for item, row in zip(items, map(json.loads,f), strict=True):
                if item["id"] != row["id"]:
                    raise ValueError(f"Wrong order in {name}")
                yield row

    hybrid = verify("hybrid_setting_report.json")
    if (hybrid["minimum"],hybrid["margin"]) != (0.60,0.08):
        raise ValueError("Unexpected hybrid setting configuration")
    settings = {}
    for row, lexical in zip(records("hybrid_setting_dev.jsonl"),records("setting_dev.jsonl"),strict=True):
        if row["source"] == "lexical":
            row["cues"] = lexical["evidence"][row["setting"]]
        else:
            row["lexical_reason"] = lexical["reason"]
        settings[row["id"]] = row
    opinions = {}
    for method in polarity_methods:
        name = {"vader":"vader","roberta":"transformer"}[method]
        verify(name+"_dev.json")
        frozen = json.loads((out/(name+"_frozen_v1.json")).read_text())
        table = {row["id"]:opinion(row,name) for row in records(name+"_predictions.jsonl")}
        if {k:v["polarity"] for k,v in table.items()} != frozen:
            raise ValueError("Frozen polarity mismatch")
        opinions[method] = table
    indexes = {}
    if "bm25" in methods:
        indexes["bm25"] = BM25(items)
    if "sbert" in methods:
        from .semantic import Encoder, SemanticIndex
        indexes["sbert"] = SemanticIndex(items,Encoder(),ROOT/".cache/part_b")
    return Search(items,indexes,opinions,settings,load_summaries(summaries,ids))
