"""Offline Part B benchmark. Read only the pinned training Arrow file."""
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import _path
from dsproj.utils import ROOT, out_dir

sys.path.insert(0, str(ROOT / ".cache/sbert-libs"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import psutil
import pyarrow as pa
import torch
import transformers
from dsproj.data import group_dialogues
from dsproj.part_b_data import fingerprint
from dsproj.semantic import Encoder, SemanticIndex
from dsproj.bm25 import BM25
from part_b_bm25 import DEV_QUERIES

TRAIN = Path.home() / ".cache/huggingface/datasets/knkarthick___dialogsum/default/0.0.0/a968e7aee0602e257935f1321a02e4287f7d5848/dialogsum-train.arrow"


def training(output):
    audit = json.loads((output / "integrity.json").read_text())
    excluded = set(audit["excluded_train_ids"])
    rows = pa.ipc.open_stream(str(TRAIN)).read_all().to_pandas()
    items = [x for x in group_dialogues(rows) if x["id"] not in excluded]
    if (len(items) != 12426 or len(excluded) != 34 or
            fingerprint(items) != audit["sha256_id_dialogue"]["development"]):
        raise ValueError("Training fingerprint mismatch")
    return items


def benchmark(index):
    results = {q: index.search(q) for q in DEV_QUERIES}
    times = []
    for _ in range(10):
        for q in DEV_QUERIES:
            start = perf_counter()
            index.search(q)
            times.append((perf_counter() - start) * 1000)
    return dict(queries=results, median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)))


def main():
    output = out_dir("part_b")
    items = training(output)
    start = perf_counter()
    bm = BM25(items)
    bm_time = perf_counter() - start
    lexical = benchmark(bm)
    baseline = json.loads((output / "bm25_dev.json").read_text())
    if lexical["queries"] != baseline["queries"]:
        raise ValueError("BM25 development rankings changed")
    torch.manual_seed(42)
    start = perf_counter()
    enc = Encoder()
    load_time = perf_counter() - start
    cache = ROOT / ".cache/part_b"
    start = perf_counter()
    index = SemanticIndex(items, enc, cache)
    build_time = perf_counter() - start
    start = perf_counter()
    cached = SemanticIndex(items, enc, cache)
    reload_time = perf_counter() - start
    if not cached.hit or not np.array_equal(index.matrix, cached.matrix):
        raise ValueError("Cache verification failed")
    semantic = benchmark(cached)
    report = dict(split="filtered_train", size=len(items), fingerprint=fingerprint(items),
        model=enc.version, model_bytes=(enc.path / "model.safetensors").stat().st_size,
        parameters=sum(p.numel() for p in enc.model.parameters()), dimensions=enc.dim,
        model_load_s=load_time, index_s=build_time, cache_hit=index.hit,
        cache_reload_s=reload_time, cache_bytes=index.file.stat().st_size,
        tokens=index.stats, bm25_index_s=bm_time, bm25=lexical, sbert=semantic,
        cpu=platform.processor(), device=enc.device, python=platform.python_version(),
        torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
        peak_process_bytes=psutil.Process().memory_info()._asdict().get("peak_wset"))
    if enc.device == "cuda":
        report.update(gpu=torch.cuda.get_device_name(), peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                      cuda=torch.version.cuda)
    name = "semantic_cached.json" if index.hit else "semantic_dev.json"
    (output / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k:v for k,v in report.items() if k not in ("bm25","sbert")})
    for q, hits in semantic["queries"].items():
        print(q, hits[0])
        print(next(i["dialogue"] for i in items if i["id"] == hits[0]["id"])[:420])


if __name__ == "__main__":
    main()
