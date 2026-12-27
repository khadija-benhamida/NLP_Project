"""Audit saved Transformer predictions against local training IDs and evidence."""
from collections import Counter
import json

import _path
from dsproj.development import load_development
from dsproj.transformer_polarity import decision
from dsproj.utils import out_dir

out = out_dir("part_b")
report = json.loads((out / "transformer_dev.json").read_text())
items = load_development()
bins = {k:Counter() for k in ("1-5", "6-10", "11+")}
counts = Counter()
with (out / "transformer_predictions.jsonl").open(encoding="utf-8") as f:
    for item, line in zip(items, f, strict=True):
        row = json.loads(line)
        assert item["id"] == row["id"]
        signs = set()
        for e in row["evidence"]:
            assert item["turns"][e["turn"] - 1][0] == e["speaker"]
            assert abs(sum(e["probabilities"].values()) - 1) < 1e-5
            if e["origin"] == "model":
                assert decision(e["probabilities"]) == e["sign"]
                signs.add(e["sign"])
            else:
                assert e["sign"] in signs
        assert row["polarity"] == ("mixed" if len(signs) == 2 else next(iter(signs), "neutral"))
        n = len(item["turns"])
        bins["1-5" if n <= 5 else "6-10" if n <= 10 else "11+"][row["polarity"]] += 1
        counts[row["polarity"]] += 1
assert counts == report["counts"]
assert [r["polarity"] for r in report["synthetic_checks"]] == [
    "neutral", "positive", "negative", "mixed", "negative"]
for k, group in bins.items():
    print(k, group["mixed"], sum(group.values()), round(100*group["mixed"]/sum(group.values()), 2))
print(counts)
