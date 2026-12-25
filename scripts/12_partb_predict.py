"""Part B, step 2: everything the search needs that can be computed once.

  - turn opinion scores of both polarity scorers (VADER, RoBERTa) for the collection and the TRAIN dev dialogues
    -> outputs/partb/turn_scores.json   {method: {dialogue_id: [[turn_index, score], ...]}}
  - setting classifier trained on TRAIN (weak labels from the topic field), measured on validation weak labels,
    applied to the collection -> outputs/partb/settings.json, setting_eval.md
Labels are not produced here: 13_partb_polarity.py aggregates the turn scores with the tuned rule.
Costs go to outputs/costs.csv.
  python scripts/12_partb_predict.py            (CPU, a few minutes)
  python scripts/12_partb_predict.py --dry 60   (60 train dialogues as collection, outputs in outputs/tmp/partb_dry)
"""
import _path  # noqa: F401
import argparse
import random
import time
from collections import Counter

from dsproj.costs import log_cost as _log_cost
from dsproj.data import load_items
from dsproj.partb.io import ANN, collection, out_root, read_sheet, write_json
from dsproj.partb.polarity import HFScorer, VaderScorer, opinion_turns
from dsproj.partb.setting import SETTINGS, SettingClassifier, weak_label
from dsproj.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--dry", type=int, default=0, help="use N random train dialogues as the collection")
a = ap.parse_args()


def cost(*args, **kw):
    """Costs of real runs only; dry runs are not reported."""
    if not a.dry:
        _log_cost(*args, **kw)

cfg = load_config()
pb, seed = cfg["part_b"], cfg["seed"]
out = out_root(a.dry)
tag = "_dry" if a.dry else ""

train = load_items("train")
dev_ids = [r["id"] for r in read_sheet(ANN / "polarity_dev.csv")]
by_id = {it["id"]: it for it in train}
dev = [by_id[i] for i in dev_ids if i in by_id]
coll = collection(a.dry, seed, exclude=dev_ids)
print(f"collection: {len(coll)} dialogues{' (TRAIN, dry run)' if a.dry else ''}; dev: {len(dev)} train dialogues")

# ---- polarity: turn scores
targets = coll + [d for d in dev if d["id"] not in {c["id"] for c in coll}]
turns = {it["id"]: opinion_turns(it) for it in targets}
n_turns = sum(len(v) for v in turns.values())
scores = {}
for name, make in [("vader", VaderScorer), ("roberta", lambda: HFScorer(pb["polarity_model"]))]:
    t0 = time.time()
    sc = make()
    load_s = time.time() - t0
    t0 = time.time()
    flat = [t for v in turns.values() for _, _, t in v]
    s = sc.score(flat)
    k, res = 0, {}
    for i, v in turns.items():
        res[i] = [[ti, round(float(x), 4)] for (ti, _, _), x in zip(v, s[k:k + len(v)])]
        k += len(v)
    scores[name] = res
    secs = time.time() - t0
    params = f"{getattr(sc, 'n_params', 0) / 1e6:.0f}M" if hasattr(sc, "n_params") else "lexicon"
    cost(f"partb_polarity_{name}{tag}", "inference_turns", secs, params,
             notes=f"{len(targets)} dialogues, {n_turns} turns (model load {load_s:.0f} s not included)")
    print(f"{name}: {n_turns} turns in {secs:.1f} s (+ {load_s:.1f} s to load)")
write_json(out / "turn_scores.json", scores)

# ---- setting classifier
t0 = time.time()
fit_items = random.Random(seed).sample(train, 2000) if a.dry else train
clf = SettingClassifier(seed).fit(fit_items)
secs_fit = time.time() - t0
cost(f"partb_setting_tfidf_lr{tag}", "train", secs_fit, "linear",
         notes=f"n_train={len(fit_items)} best_C={clf.cv['best_C']} cv_macro_f1={clf.cv['cv_macro_f1']}")

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402

val = load_items("validation")
yv, pv = [weak_label(it) for it in val], clf.predict(val)
t0 = time.time()
pred = dict(zip([it["id"] for it in coll], clf.predict(coll)))
cost(f"partb_setting_tfidf_lr{tag}", "inference_collection", time.time() - t0, "linear", notes=f"n={len(coll)}")
write_json(out / "settings.json", pred)

train_dist = Counter(weak_label(it) for it in train)
conf = confusion_matrix(yv, pv, labels=SETTINGS)
lines = [
    "# Setting classifier (TF-IDF + logistic regression, trained on train weak labels)", "",
    f"Training: {len(fit_items)} train dialogues, {secs_fit:.0f} s on CPU; C={clf.cv['best_C']} chosen by 3-fold CV "
    f"(macro-F1 {clf.cv['cv_macro_f1']}).",
    f"Check on validation weak labels (500 dialogues; labels from the topic field by the same rules, so noisy): "
    f"accuracy {accuracy_score(yv, pv):.3f}, macro-F1 {f1_score(yv, pv, labels=SETTINGS, average='macro', zero_division=0):.3f}.",
    "", "Weak-label distribution in train: " + ", ".join(f"{k} {v}" for k, v in train_dist.most_common()), "",
    "Predicted settings in the collection: " + ", ".join(f"{k} {v}" for k, v in Counter(pred.values()).most_common()),
    "", "```", classification_report(yv, pv, labels=SETTINGS, zero_division=0), "```", "",
    "Confusion matrix (rows = weak label, columns = predicted; order " + ", ".join(SETTINGS) + "):", "", "```"]
lines += [f"{lab:>16} " + " ".join(f"{v:3d}" for v in row) for lab, row in zip(SETTINGS, conf)] + ["```"]
(out / "setting_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"setting: validation accuracy {accuracy_score(yv, pv):.3f}; written {out / 'setting_eval.md'}")
