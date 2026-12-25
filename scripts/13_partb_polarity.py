"""Part B, step 3: polarity labels for the collection, then (once labelled) agreement and scores.

1. Tune the aggregation rule of each method on annotation/polarity_dev.csv (TRAIN dialogues) -> polarity_params.json.
   Fewer than 20 dev labels -> default parameters, with a warning. The 80 evaluation dialogues are NEVER used here.
2. Predict a label for every collection dialogue -> outputs/partb/polarity_pred.json {method: {id: label}}.
3. If annotation/polarity_eval_A.csv is fully labelled:
   - agreement with polarity_eval_B.csv on the double-labelled dialogues (Cohen's kappa);
   - disagreements -> annotation/polarity_disagreements.csv: discuss, write the agreed `final_label`, re-run;
   - gold = A's label, replaced by `final_label` where A and B disagreed;
   - accuracy, macro-F1, confusion matrix per method (+ a majority-class reference) -> polarity_eval.md / .json.
  python scripts/13_partb_polarity.py [--dry 60]
"""
import _path  # noqa: F401
import argparse
from collections import Counter

from dsproj.partb.evaluation import agreement, confusion_md, norm_label, polarity_scores
from dsproj.partb.io import ANN, out_root, read_json, read_sheet, write_json, write_sheet
from dsproj.partb.polarity import DEFAULT_PARAMS, LABELS, aggregate, tune

ap = argparse.ArgumentParser()
ap.add_argument("--dry", type=int, default=0)
a = ap.parse_args()
out = out_root(a.dry)
scores = read_json(out / "turn_scores.json")
coll_ids = sorted(read_json(out / "settings.json"))


def labels_of(path):
    rows = read_sheet(path)
    return {r["id"]: norm_label(r["label"]) for r in rows if norm_label(r["label"])}, len(rows)


def vals(sc):
    return {i: [s for _, s in v] for i, v in sc.items()}


# ---- 1. tune on dev
dev, n_dev_rows = labels_of(ANN / "polarity_dev.csv")
params = {}
for m, sc in scores.items():
    if len(dev) >= 20:
        p, f1, acc = tune(vals(sc), dev)
        params[m] = {**p, "dev_n": len(dev), "dev_macro_f1": round(f1, 4), "dev_accuracy": round(acc, 4)}
    else:
        params[m] = {**DEFAULT_PARAMS, "dev_n": len(dev), "note": "default parameters (not enough dev labels)"}
    print(m, params[m])
if len(dev) < 20:
    print(f"WARNING: only {len(dev)} of {n_dev_rows} dev dialogues labelled; using default parameters.")
write_json(out / "polarity_params.json", params)

# ---- 2. predict
rule = {m: {k: params[m][k] for k in DEFAULT_PARAMS} for m in scores}
pred = {m: {i: aggregate([s for _, s in scores[m][i]], **rule[m]) for i in coll_ids} for m in scores}
write_json(out / "polarity_pred.json", pred)
print("predicted distribution:", {m: dict(Counter(p.values())) for m, p in pred.items()})
if a.dry:
    raise SystemExit(0)

# ---- 3. evaluate (only once the evaluation sheets are filled)
A, n_a = labels_of(ANN / "polarity_eval_A.csv")
B, n_b = labels_of(ANN / "polarity_eval_B.csv")
if n_a == 0 or len(A) < n_a:
    raise SystemExit(f"Evaluation not run: {len(A)} of {n_a} dialogues labelled in polarity_eval_A.csv.")
agr = agreement(A, B) if B else None
dis_path = ANN / "polarity_disagreements.csv"
old = {r["id"]: r for r in read_sheet(dis_path)}
resolved = {i: norm_label(r.get("final_label")) for i, r in old.items()}
if agr and agr["disagreements"]:  # rewritten with the current labels; earlier decisions and notes are kept
    write_sheet(dis_path, ["id", "label_A", "label_B", "final_label", "how_resolved"],
                [[i, A[i], B[i], resolved.get(i, ""), old.get(i, {}).get("how_resolved", "")]
                 for i in agr["disagreements"]])
unresolved = [i for i in (agr["disagreements"] if agr else []) if not resolved.get(i)]
if agr:
    print(f"agreement on {agr['n']} double-labelled dialogues: kappa {agr['cohen_kappa']}, "
          f"raw {agr['raw_agreement']}, {len(agr['disagreements'])} disagreements")
if unresolved:
    raise SystemExit(f"Resolve {len(unresolved)} disagreements in {dis_path.name} (column final_label), then re-run.")

gold = {i: resolved.get(i) or lab for i, lab in A.items()}
missing = [i for i in gold if i not in pred["vader"]]
if missing:
    raise SystemExit(f"{len(missing)} labelled ids are not in the collection predictions (e.g. {missing[:3]}).")
majority = Counter(dev.values()).most_common(1)[0][0] if dev else "neutral"
results = {m: polarity_scores(gold, p) for m, p in pred.items()}
results[f"majority class from dev ({majority})"] = polarity_scores(gold, {i: majority for i in gold})
write_json(out / "polarity_eval.json", {"agreement": agr, "gold_distribution": dict(Counter(gold.values())),
                                        "params": params, "results": results})

lines = ["# Polarity evaluation (80 collection dialogues, never used for tuning)", ""]
if agr:
    lines += [f"Agreement on {agr['n']} dialogues labelled independently by both students: Cohen's kappa "
              f"**{agr['cohen_kappa']}**, raw agreement {agr['raw_agreement']} "
              f"({len(agr['disagreements'])} disagreements, resolved by discussion: see polarity_disagreements.csv).", ""]
lines += ["Gold distribution: " + ", ".join(f"{k} {v}" for k, v in Counter(gold.values()).most_common()), "",
          "| Method | Accuracy | Macro-F1 | " + " | ".join(f"F1 {lab}" for lab in LABELS) + " |",
          "|---|---|---|" + "---|" * len(LABELS)]
for m, r in results.items():
    lines.append(f"| {m} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
                 + " | ".join(f"{r['per_class_f1'][lab]:.2f}" for lab in LABELS) + " |")
for m in pred:
    lines += ["", confusion_md(results[m]["confusion"], f"Confusion matrix, {m}")]
(out / "polarity_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
