"""Part B, step 4: the search tool.

Batch (evaluation): runs every request of annotation/search_requests.csv with each method (bm25, dense, hybrid).
  - outputs/partb/search_results.md   ranked top-10 with the Part A summary + the synthesis, per request and method
  - outputs/partb/search_runs.json    the ranked ids (used by 15_partb_search_eval.py)
  - annotation/relevance_judgments.csv  POOLED and SHUFFLED top-10s, method hidden: judge each (request, dialogue)
    once, 1 = relevant only if ALL criteria of the request hold. Existing judgements are kept.
  - annotation/synthesis_check.csv    one row per synthesis statement: supported? counts correct?
  Requests must have status `final` (written before looking at any result); --dry allows drafts.
Single query (demo):
  python scripts/14_partb_search.py --query "a customer complains about the food" --polarity negative --setting restaurant
  python scripts/14_partb_search.py                 (batch)
  python scripts/14_partb_search.py --dry 60        (batch on the dry-run train collection)
"""
import _path  # noqa: F401
import argparse
import random
import time

from dsproj.costs import log_cost as _log_cost
from dsproj.partb.io import ANN, collection, out_root, read_json, read_sheet, summaries_for, write_json, write_sheet
from dsproj.partb.polarity import LABELS, opinion_turns
from dsproj.partb.search import METHODS, Searcher, apply_criteria
from dsproj.partb.setting import SETTINGS
from dsproj.partb.synthesis import collection_df, synthesize
from dsproj.utils import ROOT, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--query")
ap.add_argument("--polarity", choices=LABELS)
ap.add_argument("--setting", choices=SETTINGS)
ap.add_argument("--method", choices=METHODS, default="hybrid")
ap.add_argument("--mode", choices=["filter", "prefer"], default=None)
ap.add_argument("--top", type=int, default=None)
ap.add_argument("--dry", type=int, default=0)
a = ap.parse_args()


def cost(*args, **kw):
    """Costs of real runs only; dry runs are not reported."""
    if not a.dry:
        _log_cost(*args, **kw)


cfg = load_config()
pb, seed = cfg["part_b"], cfg["seed"]
mode, top, pmethod = a.mode or pb["search_mode"], a.top or pb["top_k"], pb["polarity_method"]
out = out_root(a.dry)
settings = read_json(out / "settings.json")
pol = read_json(out / "polarity_pred.json")[pmethod]
turn_scores = read_json(out / "turn_scores.json")[pmethod]
turn_t = read_json(out / "polarity_params.json")[pmethod]["turn_t"]

if a.dry:
    dev_ids = [r["id"] for r in read_sheet(ANN / "polarity_dev.csv")]
    items = collection(a.dry, seed, exclude=dev_ids)
else:
    items = collection(0)
assert sorted(it["id"] for it in items) == sorted(settings), "run 12_partb_predict.py (and 13) on this collection first"
by_id = {it["id"]: it for it in items}
meta = [{"polarity": pol[it["id"]], "setting": settings[it["id"]]} for it in items]
summ = summaries_for(items, dry=bool(a.dry))
texts = {}
for it in items:
    t = {ti: txt for ti, _, txt in opinion_turns(it)}
    texts[it["id"]] = [(t[ti], s) for ti, s in turn_scores[it["id"]]]
meta_by_id = {it["id"]: m for it, m in zip(items, meta)}
cdf = collection_df(items)

t0 = time.time()
searcher = Searcher(items, pb["dense_model"], cache=ROOT / "outputs" / "tmp" / "partb_cache")
index_s = time.time() - t0


def run(query, method, polarity=None, setting=None):
    order = apply_criteria(searcher.order(query, method), meta, polarity, setting, mode)
    ids = [items[i]["id"] for i in order[:top]]
    syn = synthesize(ids, by_id, meta_by_id, summ, texts, cdf, pmethod, turn_t)
    return ids, syn


def table(ids):
    rows = ["| # | id | setting | polarity | summary |", "|---|---|---|---|---|"]
    for r, i in enumerate(ids, 1):
        rows.append(f"| {r} | {i} | {meta_by_id[i]['setting']} | {meta_by_id[i]['polarity']} | "
                    f"{summ[i].replace('|', '/')} |")
    return rows


if a.query:
    ids, syn = run(a.query, a.method, a.polarity, a.setting)
    print(f"Request: {a.query!r}  polarity={a.polarity}  setting={a.setting}  method={a.method}  mode={mode}\n")
    print("\n".join(table(ids)), "\n\nSynthesis:\n" + "\n".join(syn))
    raise SystemExit(0)

# ---- batch
reqs = read_sheet(ANN / "search_requests.csv")
if not reqs:
    raise SystemExit("annotation/search_requests.csv has no request")
drafts = [r["id"] for r in reqs if r.get("status", "").strip().lower() != "final"]
if drafts and not a.dry:
    raise SystemExit(f"Requests {drafts} are not marked final. Agree on them (and commit them) before running.")

runs, md, t0 = {}, ["# Part B search results", "",
                    f"Collection: {len(items)} dialogues. Polarity: {pmethod}. Criteria mode: {mode}. "
                    f"Summaries: Part A predictions where available, else `[lead-2]` placeholder.", ""], time.time()
for r in reqs:
    pol_c, set_c = (r.get("polarity") or "").strip() or None, (r.get("setting") or "").strip() or None
    if pol_c and pol_c not in LABELS or set_c and set_c not in SETTINGS:
        raise SystemExit(f"request {r['id']}: unknown polarity {pol_c!r} or setting {set_c!r}")
    runs[r["id"]] = {"query": r["query"], "polarity": pol_c, "setting": set_c, "type": r.get("type", ""),
                     "methods": {}}
    md += [f"## Request {r['id']}: {r['query']}", "",
           f"Type: {r.get('type', '')}. Polarity: {pol_c or '-'}. Setting: {set_c or '-'}.", ""]
    for m in METHODS:
        ids, syn = run(r["query"], m, pol_c, set_c)
        runs[r["id"]]["methods"][m] = {"ids": ids, "synthesis": syn}
        md += [f"### {m}", ""] + table(ids) + ["", "**Synthesis**", ""] + syn + [""]
search_s = time.time() - t0
write_json(out / "search_runs.json", runs)
(out / "search_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
cost("partb_search" + ("_dry" if a.dry else ""), "index", index_s, f"{searcher.dense.n_params / 1e6:.0f}M",
         notes=f"BM25 + dense index of {len(items)} dialogues")
cost("partb_search" + ("_dry" if a.dry else ""), "queries", search_s, "",
         notes=f"{len(reqs)} requests x {len(METHODS)} methods, with synthesis")

# pooled, shuffled, method-blind judgement sheet; existing judgements are kept
jpath = (out if a.dry else ANN) / "relevance_judgments.csv"
old = {(x["request_id"], x["dialogue_id"]): x for x in read_sheet(jpath)}
pairs = sorted({(rid, i) for rid, v in runs.items() for m in v["methods"].values() for i in m["ids"]})
random.Random(seed).shuffle(pairs)
rq = {r["id"]: r for r in reqs}
rows = []
for rid, i in pairs:
    o = old.get((rid, i), {})
    rq_txt = f"{rq[rid]['query']} | polarity={runs[rid]['polarity'] or '-'} | setting={runs[rid]['setting'] or '-'}"
    rows.append([rid, rq_txt, i, o.get("judge_A", ""), o.get("judge_B", ""), o.get("final_relevant", ""),
                 o.get("notes", ""), by_id[i]["dialogue"]])
write_sheet(jpath, ["request_id", "request", "dialogue_id", "judge_A", "judge_B", "final_relevant", "notes",
                    "dialogue"], rows)

spath = (out if a.dry else ANN) / "synthesis_check.csv"
olds = {(x["request_id"], x["method"], x["statement"]): x for x in read_sheet(spath)}
srows = []
for rid, v in runs.items():
    for m, res in v["methods"].items():
        for s in res["synthesis"]:
            o = olds.get((rid, m, s), {})
            srows.append([rid, m, s, o.get("supported", ""), o.get("counts_correct", ""), o.get("notes", "")])
write_sheet(spath, ["request_id", "method", "statement", "supported", "counts_correct", "notes"], srows)
print(f"{len(reqs)} requests x {len(METHODS)} methods in {search_s:.1f} s (index {index_s:.1f} s); "
      f"{len(pairs)} pairs to judge -> {jpath.name}; {len(srows)} statements -> {spath.name}")
