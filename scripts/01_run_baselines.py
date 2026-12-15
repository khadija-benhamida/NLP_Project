"""Step 4: trivial baselines. Writes outputs/predictions/<system>__<split>.json ({id, prediction}).
Parameters come from TRAIN only. The test split needs --final (run once, at the end).
Score everything afterwards with: python scripts/06_evaluate_all.py --split validation"""
import _path  # noqa: F401
import argparse

from dsproj.baselines import avg_ref_words, centroid_summary, first_n_words, lead_turns
from dsproj.costs import timed
from dsproj.data import get_items, load_items
from dsproj.utils import load_config, require_final, save_predictions, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--final", action="store_true", help="required for the test split")
a = ap.parse_args()
require_final(a.split, a.final)
seed = set_seed()

train = load_items("train")
n_words = avg_ref_words(train)
const = centroid_summary(train, seed=load_config()["seed"])
print(f"N = {n_words} words (mean train summary length)\nconstant summary = {const!r}")

items = get_items(a.split)
systems = {
    "baseline_lead1": lambda it: lead_turns(it, 1),
    "baseline_lead2": lambda it: lead_turns(it, 2),
    f"baseline_first{n_words}words": lambda it: first_n_words(it, n_words),
    "baseline_constant": lambda it: const,
}
for name, fn in systems.items():
    with timed(name, f"inference_{a.split}", params="0", notes=f"n={len(items)}"):
        preds = {it["id"]: fn(it) for it in items}
    print("saved", save_predictions(name, a.split, preds))
