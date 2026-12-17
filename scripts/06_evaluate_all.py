"""Results table: all systems x all metrics on ONE split, from the saved prediction files.

  python scripts/06_evaluate_all.py --split validation --ci      (development: choose methods and settings)
  python scripts/06_evaluate_all.py --split test --final --ci    (ONCE, at the very end)

Rows = every outputs/predictions/*__<split>.json. Adds the average summary length, the faithfulness proxy and, on the
test split, the human ceiling. --ci adds 95% bootstrap confidence intervals over dialogues (needed to tell a real
improvement from noise). Writes outputs/results_<split>.csv and .md."""
import _path  # noqa: F401
import argparse
import csv

from dsproj.data import get_items
from dsproj.metrics import (METRICS, avg_words, bootstrap_ci, faithfulness, human_ceiling, per_dialogue_rouge,
                            rouge_scores)
from dsproj.utils import load_predictions, out_dir, require_final

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--final", action="store_true")
ap.add_argument("--ci", action="store_true", help="add 95%% bootstrap confidence intervals")
ap.add_argument("--systems", nargs="*", default=None, help="only these systems (default: every prediction file)")
ap.add_argument("--skip", default="dryrun", help="skip systems whose name starts with this (default: dryrun)")
a = ap.parse_args()
require_final(a.split, a.final)

items = get_items(a.split)
refs = {it["id"]: it["refs"] for it in items}
dlg = {it["id"]: it["dialogue"] for it in items}
n_refs = sorted({len(r) for r in refs.values()})
rows = []
for path in sorted((out_dir() / "predictions").glob(f"*__{a.split}.json")):
    name = path.name.split("__")[0]
    if (a.systems and name not in a.systems) or (not a.systems and a.skip and name.startswith(a.skip)):
        continue
    preds = load_predictions(path)
    if set(preds) != set(refs):
        print(f"WARNING {path.name}: {len(preds)} predictions for {len(refs)} dialogues; scoring the common ids only")
        preds = {i: p for i, p in preds.items() if i in refs}
    row = {"system": path.name.split("__")[0], "n": len(preds)}
    if a.ci:
        for m, (mean, lo, hi) in bootstrap_ci(per_dialogue_rouge(preds, refs)).items():
            row[m] = f"{mean} [{lo}, {hi}]"
    else:
        row.update(rouge_scores(preds, refs))
    row.update({"faithfulness": faithfulness(preds, dlg), "avg_words": avg_words(preds)})
    rows.append(row)
ref_len = round(sum(len(r[0].split()) for r in refs.values()) / len(refs), 1)
rows.append({"system": f"(reference 1, avg length)", "n": len(refs), "avg_words": ref_len})
if a.split == "test":
    rows.append({"system": "(human ceiling: each ref vs the other two)", "n": len(refs), **human_ceiling(refs)})

cols = ["system", *METRICS, "faithfulness", "avg_words", "n"]
stem = f"results_{a.split}" if not a.systems else f"results_{a.split}_selection"  # a selection never overwrites the full table
with open(out_dir() / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
md = [f"Split: {a.split} ({len(refs)} dialogues, {n_refs} reference(s) each; F1 x 100)", "",
      "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
(out_dir() / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
