"""Blind manual-evaluation sheet. Picks N random TEST dialogues (seed 42), shuffles the summaries of all systems plus
a hidden human reference (calibration control), hides system names.
Writes outputs/manual_eval_sheet.csv (copy it: each rater fills their own copy independently, 1-5 scores)
and outputs/manual_eval_key.csv (keep it hidden until both raters are done).
Needs the test predictions of every system (produced with --final), so run it at the end.

  python scripts/07_make_manual_eval.py --systems classical t5base_full --n 30"""
import _path  # noqa: F401
import argparse
import csv
import random

from dsproj.data import get_items
from dsproj.utils import load_config, load_predictions, out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--systems", nargs="+", required=True, help="prediction files <name>__test.json (give <name>)")
ap.add_argument("--no-reference", action="store_true", help="do not mix in the hidden human reference")
a = ap.parse_args()

seed = load_config()["seed"]
items = {it["id"]: it for it in get_items("test")}
preds = {s: load_predictions(out_dir() / "predictions" / f"{s}__test.json") for s in a.systems}
rng = random.Random(seed)
chosen = rng.sample(sorted(items), a.n)
sheet, key = [], []
for did in chosen:
    cands = [(s, preds[s][did]) for s in a.systems]
    if not a.no_reference:
        cands.append(("human_reference", items[did]["refs"][0]))
    rng.shuffle(cands)
    for j, (s, text) in enumerate(cands):
        sheet.append({"dialogue_id": did, "candidate": j + 1, "dialogue": items[did]["dialogue"], "summary": text,
                      "correctness_1to5": "", "coverage_1to5": "", "fluency_1to5": ""})
        key.append({"dialogue_id": did, "candidate": j + 1, "system": s})
for fname, rows in [("manual_eval_sheet.csv", sheet), ("manual_eval_key.csv", key)]:
    with open(out_dir() / fname, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print(f"{a.n} dialogues, {len(sheet)} summaries to score. Keep manual_eval_key.csv hidden until scoring is done.")
