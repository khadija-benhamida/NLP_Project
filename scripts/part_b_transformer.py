"""Run offline sentiment inference only on the audited development split."""
import hashlib
import json
import os
import sys
from collections import Counter
from time import perf_counter

import _path
from dsproj.utils import ROOT, out_dir
from fetch_sentiment import MODEL, REV, SAFE, PATH

sys.path.insert(0, str(ROOT / ".cache/sbert-libs"))
os.environ["HF_HUB_OFFLINE"] = "1"

import psutil
import torch
import transformers
from dsproj.development import load_development
from dsproj.part_b_data import fingerprint
from dsproj.transformer_polarity import RobertaScorer, classify, segments, decision

PROBES = [
    ("The meeting starts at ten.", "Thank you."),
    ("I love this hotel.", "The meeting starts at ten."),
    ("I hate this hotel.", "The meeting starts at ten."),
    ("I love the food.", "I hate the service."),
    ("I don't like it.", "I agree."),
]


def main():
    out = out_dir("part_b")
    items = load_development()
    baseline = json.loads((out / "vader_dev.json").read_text())
    if fingerprint(items) != baseline["fingerprint"]:
        raise ValueError("VADER corpus mismatch")
    with (out / "vader_predictions.jsonl").open(encoding="utf-8") as f:
        vader = {r["id"]:r["polarity"] for r in map(json.loads, f)}
    examples = {r["id"] for r in baseline["examples"]}
    with (PATH / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "9efebad6b828ab4a1d1a33d55bd2b9623d1904f157b16921c0f31a41806939c8":
        raise ValueError("Unexpected model weights")
    torch.manual_seed(42)
    start = perf_counter()
    model = RobertaScorer(PATH)
    load = perf_counter() - start
    probes = [dict(id=f"synthetic_{i}", turns=list(enumerate(lines))) for i, lines in enumerate(PROBES)]
    start = perf_counter()
    texts = list(dict.fromkeys(p["clause"] for item in items for p in segments(item)))
    t = perf_counter()
    scores = model.score(texts)
    inference = perf_counter() - t
    longest = model.longest
    predictions = [classify(i, scores) for i in items]
    elapsed = perf_counter() - start
    table = {}
    for row in predictions:
        table.setdefault(vader[row["id"]], Counter())[row["polarity"]] += 1
    details = []
    for item, row in zip(items, predictions):
        if item["id"] in examples:
            details.append(dict(**row, vader=vader[row["id"]], candidates=[
                dict(text=p["clause"], probabilities=scores[p["clause"]],
                     decision=decision(scores[p["clause"]])) for p in segments(item)]))
    probe_scores = model.score(list(dict.fromkeys(p["clause"] for i in probes for p in segments(i))))
    report = dict(weights_sha256=digest, model=MODEL, revision=REV, safetensors_revision=SAFE, split="filtered_train",
                  fingerprint=fingerprint(items), size=len(items), seed=42, batch_size=128,
                  longest_tokens=longest, unique_clauses=len(texts), counts=dict(Counter(
                  r["polarity"] for r in predictions)), vader_counts=baseline["counts"]["0.25"],
                  vader_rows_transformer_columns=table, examples=details,
                  synthetic_checks=[classify(i, probe_scores) for i in probes],
                  device=model.device, model_bytes=(PATH/"model.safetensors").stat().st_size,
                  parameters=sum(p.numel() for p in model.model.parameters()),
                  load_seconds=load, scoring_seconds=elapsed, inference_seconds=inference,
                  torch=torch.__version__, transformers=transformers.__version__,
                  peak_process_bytes=psutil.Process().memory_info()._asdict().get("peak_wset"))
    if model.device == "cuda":
        report.update(gpu=torch.cuda.get_device_name(), peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                      cuda=torch.version.cuda)
    with (out / "transformer_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "transformer_dev.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["counts"], elapsed)


if __name__ == "__main__":
    main()
