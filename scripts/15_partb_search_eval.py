"""Part B, step 5: precision at 5 and 10 per request and method, judge agreement, synthesis check.

Reads outputs/partb/search_runs.json, annotation/relevance_judgments.csv (final_relevant = 1/0; if empty, judge_A
is used when judge_B is empty or agrees) and annotation/synthesis_check.csv (supported / counts_correct = y/n).
Writes outputs/partb/search_eval.md and .json.
  python scripts/15_partb_search_eval.py [--dry 60]
"""
import _path  # noqa: F401
import argparse
from collections import defaultdict

from dsproj.partb.evaluation import precision_at
from dsproj.partb.io import ANN, out_root, read_json, read_sheet, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--dry", type=int, default=0)
a = ap.parse_args()
out = out_root(a.dry)
runs = read_json(out / "search_runs.json")
src = out if a.dry else ANN


def yes(x):
    x = (x or "").strip().lower()
    return None if not x else x in {"1", "y", "yes", "true", "o", "oui"}


rel, missing, double = defaultdict(set), [], []
for r in read_sheet(src / "relevance_judgments.csv"):
    ja, jb, fin = yes(r["judge_A"]), yes(r["judge_B"]), yes(r["final_relevant"])
    if ja is not None and jb is not None:
        double.append((ja, jb))
    if fin is None:
        fin = ja if jb is None or jb == ja else None
    if fin is None:
        missing.append((r["request_id"], r["dialogue_id"]))
    elif fin:
        rel[r["request_id"]].add(r["dialogue_id"])
if missing:
    raise SystemExit(f"{len(missing)} (request, dialogue) pairs are not judged or not resolved, e.g. {missing[:3]}")

methods = sorted({m for v in runs.values() for m in v["methods"]})
res = {rid: {m: {"p5": precision_at(v["methods"][m]["ids"], rel[rid], 5),
                 "p10": precision_at(v["methods"][m]["ids"], rel[rid], 10),
                 "returned": len(v["methods"][m]["ids"])} for m in methods} for rid, v in runs.items()}
lines = ["# Search evaluation (precision at 5 and 10; relevant = all criteria of the request hold)", "",
         "| Request | Type | " + " | ".join(f"{m} P@5 | {m} P@10" for m in methods) + " |",
         "|---|---|" + "---|---|" * len(methods)]
for rid, v in runs.items():
    lines.append(f"| {rid}. {v['query']} | {v['type']} | "
                 + " | ".join(f"{res[rid][m]['p5']:.1f} | {res[rid][m]['p10']:.1f}" for m in methods) + " |")
mean = {m: {k: sum(res[r][m][k] for r in res) / len(res) for k in ("p5", "p10")} for m in methods}
lines.append("| **Mean** | | " + " | ".join(f"**{mean[m]['p5']:.2f}** | **{mean[m]['p10']:.2f}**" for m in methods) + " |")
short = [(rid, m, x["returned"]) for rid, v in res.items() for m, x in v.items() if x["returned"] < 10]
if short:
    lines += ["", "Lists shorter than 10 (filter mode; missing ranks count as not relevant): "
              + ", ".join(f"request {r} {m}: {n}" for r, m, n in short) + "."]
if double:
    from sklearn.metrics import cohen_kappa_score
    k = cohen_kappa_score([x for x, _ in double], [y for _, y in double]) if len({*double}) > 1 else float("nan")
    lines += ["", f"Relevance judged by both students on {len(double)} pairs: raw agreement "
              f"{sum(x == y for x, y in double) / len(double):.2f}, Cohen's kappa {k:.2f}."]

syn = read_sheet(src / "synthesis_check.csv")
syn_res = {}
if syn and all(yes(r["supported"]) is not None for r in syn):
    by = defaultdict(lambda: [0, 0, 0])
    for r in syn:
        b = by[r["method"]]
        b[0] += 1
        b[1] += not yes(r["supported"])
        b[2] += yes(r["counts_correct"]) is False
    syn_res = {m: {"statements": n, "unsupported": u, "wrong_counts": c} for m, (n, u, c) in by.items()}
    lines += ["", "| Synthesis | Statements | Not supported | Wrong counts |", "|---|---|---|---|"]
    lines += [f"| {m} | {v['statements']} | {v['unsupported']} | {v['wrong_counts']} |" for m, v in syn_res.items()]
    errs = [f"- request {r['request_id']} {r['method']}: {r['statement'][:90]}... ({r['notes']})"
            for r in syn if not yes(r["supported"]) or yes(r["counts_correct"]) is False]
    lines += ["", "Errors found:"] + (errs or ["- none"])
else:
    lines += ["", "Synthesis check: not complete yet (fill `supported` for every statement)."]
write_json(out / "search_eval.json", {"per_request": res, "mean": mean, "synthesis": syn_res})
(out / "search_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
