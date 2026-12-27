"""Run VADER on audited train only and inspect threshold sensitivity."""
import json
from collections import Counter
from importlib.metadata import version
from time import perf_counter

import _path
from dsproj.development import load_development
from dsproj.part_b_data import fingerprint
from dsproj.polarity import THRESHOLD, VaderPolarity, aggregate
from dsproj.utils import out_dir


def main():
    items = load_development()
    model = VaderPolarity()
    start = perf_counter()
    candidates = [model.predict(item, 0.05) for item in items]
    counts = {}
    for threshold in (0.05, THRESHOLD, 0.35, 0.5):
        counts[str(threshold)] = dict(Counter(
            aggregate(e["sign"] for e in row["evidence"] if abs(e["compound"]) >= threshold)
            for row in candidates))
    for row in candidates:
        row["evidence"] = [e for e in row["evidence"] if abs(e["compound"]) >= THRESHOLD]
        row["polarity"] = aggregate(e["sign"] for e in row["evidence"])
    elapsed = perf_counter() - start
    path = out_dir("part_b")
    with (path / "vader_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in candidates:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    examples = {"train_368", "train_4327", "train_9213", "train_3128", "train_5437", "train_1287"}
    report = dict(split="filtered_train", fingerprint=fingerprint(items), size=len(items),
                  version=version("vaderSentiment"), threshold=THRESHOLD, counts=counts,
                  scoring_and_threshold_seconds=elapsed,
                  examples=[r for r in candidates if r["id"] in examples])
    (path / "vader_dev.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(counts, elapsed)


if __name__ == "__main__":
    main()
