"""Part B, step 1: draw the polarity samples (reported seed) and write EMPTY label sheets, one per annotator.

  annotation/polarity_eval_A.csv  80 dialogues of the collection (validation + test), labelled by student A
  annotation/polarity_eval_B.csv  the first 30 of them, labelled by student B independently (Cohen's kappa)
  annotation/polarity_dev.csv     40 TRAIN dialogues, labelled by one student, used ONLY to tune the polarity rule
  outputs/partb/annotation_sample.json  seed and ids

Each annotator fills only the `label` column of their own file (positive / negative / neutral / mixed) following
annotation/guidelines.md, without looking at the other file or at any model output. Existing sheets are never
overwritten (use --force only before anyone has started labelling).
  python scripts/11_partb_sheets.py
"""
import _path  # noqa: F401
import argparse
import random

from dsproj.data import load_items
from dsproj.partb.io import ANN, out_root, write_json, write_sheet
from dsproj.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

cfg = load_config()
pb, seed = cfg["part_b"], cfg["seed"]
ANN.mkdir(exist_ok=True)
paths = [ANN / "polarity_eval_A.csv", ANN / "polarity_eval_B.csv", ANN / "polarity_dev.csv"]
if any(p.exists() for p in paths) and not a.force:
    raise SystemExit("A label sheet already exists; refusing to overwrite it (labels may be in it). "
                     "Delete it yourself or pass --force if it is still empty.")

coll = [("validation", it) for it in load_items("validation")] + [("test", it) for it in load_items("test")]
rng = random.Random(seed)
eval_sample = rng.sample(coll, pb["n_polarity_labels"])
dev_sample = random.Random(seed + 1).sample(load_items("train"), pb["n_polarity_dev"])

HEADER = ["id", "label", "notes", "dialogue"]
write_sheet(paths[0], HEADER, [[it["id"], "", "", it["dialogue"]] for _, it in eval_sample])
write_sheet(paths[1], HEADER, [[it["id"], "", "", it["dialogue"]] for _, it in eval_sample[:pb["n_polarity_double"]]])
write_sheet(paths[2], HEADER, [[it["id"], "", "", it["dialogue"]] for it in dev_sample])
write_json(out_root(False) / "annotation_sample.json", {
    "seed": seed, "eval_ids": [it["id"] for _, it in eval_sample],
    "eval_splits": {s: sum(1 for sp, _ in eval_sample if sp == s) for s in ("validation", "test")},
    "double_ids": [it["id"] for _, it in eval_sample[:pb["n_polarity_double"]]],
    "dev_seed": seed + 1, "dev_ids": [it["id"] for it in dev_sample]})
print(f"seed {seed}: {len(eval_sample)} eval dialogues ({pb['n_polarity_double']} double-labelled), "
      f"{len(dev_sample)} train dev dialogues -> {', '.join(p.name for p in paths)}")
