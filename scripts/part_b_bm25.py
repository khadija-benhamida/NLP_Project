"""Run offline split checks and a training-only lexical search demonstration."""
import json
import os
from time import perf_counter

import _path
from dsproj.bm25 import BM25
from dsproj.part_b_data import development_data
from dsproj.utils import out_dir

DEV_QUERIES = ("hotel reservation", "book accommodation", "toothache dentist")


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    items, audit = development_data()
    output = out_dir("part_b")
    (output / "integrity.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    start = perf_counter()
    engine = BM25(items)
    print("Index build seconds:", perf_counter() - start)
    report = {"split": "filtered_train", "k1": engine.k1, "b": engine.b,
              "size": len(items), "average_tokens": engine.avg_length, "queries": {}}
    for query in DEV_QUERIES:
        hits = engine.search(query)
        report["queries"][query] = hits
        print(query, hits[:1])
        if hits:
            print(next(i["dialogue"] for i in items if i["id"] == hits[0]["id"])[:350])
    (output / "bm25_dev.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
