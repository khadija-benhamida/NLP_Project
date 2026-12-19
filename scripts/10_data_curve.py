"""T4: data-efficiency curve of Flan-T5-base on validation (how many training examples are needed?).

Points, all with the decoding frozen in T3 (4 beams, lp 1.0, 60 tokens, no n-gram blocking):
  0 examples      -> flan_t5_base_zeroshot_nr0  (falls back to flan_t5_base_zeroshot, decoded with no-repeat 3)
  500, 2,000      -> t5base_500, t5base_2000     (scripts/03 + 04, run on Colab)
  12,460 (all)    -> t5base_full_best
Scores are recomputed from the prediction files, so every point is measured the same way.
Writes outputs/data_curve.md and outputs/data_curve.png (if matplotlib is installed).
  python scripts/10_data_curve.py
"""
import _path  # noqa: F401
import csv

from dsproj.data import get_items
from dsproj.metrics import avg_words, faithfulness, rouge_scores
from dsproj.utils import load_predictions, out_dir

pred_dir = out_dir("predictions")
zero = "flan_t5_base_zeroshot_nr0" if (pred_dir / "flan_t5_base_zeroshot_nr0__validation.json").exists() \
    else "flan_t5_base_zeroshot"
POINTS = [(0, zero), (500, "t5base_500"), (2000, "t5base_2000"), (12460, "t5base_full_best")]

train_s = {}
with open(out_dir() / "costs.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["phase"] == "train":  # keep the longest row: a resumed run that had nothing left to do logs a few seconds
            train_s[r["system"]] = max(train_s.get(r["system"], 0.0), float(r["seconds"]))

items = get_items("validation")
refs = {it["id"]: it["refs"] for it in items}
dlg = {it["id"]: it["dialogue"] for it in items}

rows = []
for n, name in POINTS:
    p = pred_dir / f"{name}__validation.json"
    if not p.exists():
        print(f"missing {p.name}: skipped")
        continue
    preds = load_predictions(p)
    base = name.replace("_best", "")
    rows.append({"n_train": n, "system": name, **rouge_scores(preds, refs), "faithfulness": faithfulness(preds, dlg),
                 "avg_words": avg_words(preds), "train_min": round(train_s.get(base, 0.0) / 60, 1)})

md = ["Data-efficiency curve, Flan-T5-base, validation (500 dialogues, 1 reference)", "",
      "| train examples | system | ROUGE-1 | ROUGE-2 | ROUGE-L | faithfulness | words | training (min, T4) |",
      "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['n_train']:,} | {r['system']} | {r['rouge1']} | {r['rouge2']} | {r['rougeL']} | "
              f"{r['faithfulness']} | {r['avg_words']} | {r['train_min']} |")
if zero == "flan_t5_base_zeroshot":
    md.append("\nNote: the 0-example point was decoded with no-repeat 3, the others without.")
(out_dir() / "data_curve.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))

trained = [r for r in rows if r["n_train"] > 0]
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    print("matplotlib not installed: table only")
if plt is not None and len(trained) >= 2:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    zs = next((r for r in rows if r["n_train"] == 0), None)
    for m, label in [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")]:
        line, = ax.plot([r["n_train"] for r in trained], [r[m] for r in trained], marker="o", label=label)
        if zs:
            ax.axhline(zs[m], color=line.get_color(), linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("training dialogues (log scale)")
    ax.set_ylabel("F1 x 100 (validation)")
    ax.set_title("Flan-T5-base: data efficiency (dotted = zero-shot)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir() / "data_curve.png", dpi=150)
    print("wrote outputs/data_curve.png")
elif plt is not None:
    print("fewer than 2 trained points: no plot yet")
