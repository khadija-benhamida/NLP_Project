"""T3: tune the decoding settings of ONE model on VALIDATION (the test split is not an option here by design).

The model is loaded once and every setting is run on the same validation dialogues.
Default: a one-at-a-time sweep around the default setting (beams 4, length penalty 1.0, max 60 tokens, no-repeat 3),
which is cheap and readable. Use --mode grid for the full product of the lists.

  python scripts/09_decode_sweep.py --ckpt checkpoints/t5base_full --name t5base_full
  python scripts/09_decode_sweep.py --ckpt checkpoints/dryrun_cpu --name dryrun_cpu --limit 10 --bs 5   (dry-run)

Selection rule (PROTOCOL.md): the best setting has the highest mean of ROUGE-1/2/L on validation. If another setting
is within the noise (paired bootstrap CI of the difference contains 0), the report keeps the simpler/faster one:
the script prints the paired comparison best-vs-default so you can apply the rule.
Writes outputs/runs/<name>_sweep.json and .md, and the predictions of the best setting as <name>_best (validation).
"""
import _path  # noqa: F401
import argparse
import itertools
import json
import time

from dsproj.costs import hardware
from dsproj.data import get_items
from dsproj.metrics import METRICS, avg_words, faithfulness, paired_bootstrap, per_dialogue_rouge
from dsproj.utils import load_config, out_dir, save_predictions, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="local checkpoint folder or Hugging Face model id")
ap.add_argument("--name", required=True)
ap.add_argument("--mode", choices=["oat", "grid"], default="oat")
ap.add_argument("--beams", type=int, nargs="+", default=[1, 2, 4, 6])
ap.add_argument("--length_penalty", type=float, nargs="+", default=[0.8, 1.0, 1.2])
ap.add_argument("--max_new_tokens", type=int, nargs="+", default=[40, 60])
ap.add_argument("--no_repeat", type=int, nargs="+", default=[0, 3])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=None, help="dry-run on the first N validation dialogues")
a = ap.parse_args()
set_seed()

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT = {"beams": 4, "length_penalty": 1.0, "max_new_tokens": 60, "no_repeat": 3}
axes = {"beams": a.beams, "length_penalty": a.length_penalty, "max_new_tokens": a.max_new_tokens, "no_repeat": a.no_repeat}
if a.mode == "grid":
    settings = [dict(zip(axes, v)) for v in itertools.product(*axes.values())]
else:
    settings = [dict(DEFAULT)]
    for k, vals in axes.items():
        settings += [{**DEFAULT, k: v} for v in vals if v != DEFAULT[k]]
settings = [dict(t) for t in dict.fromkeys(tuple(sorted(s.items())) for s in settings)]  # drop duplicates, keep order

cfg = load_config()["transformer"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.ckpt)
model = AutoModelForSeq2SeqLM.from_pretrained(a.ckpt).to(dev).eval()
items = get_items("validation")[: a.limit]
refs = {it["id"]: it["refs"] for it in items}
dlg = {it["id"]: it["dialogue"] for it in items}
print(f"{len(settings)} settings x {len(items)} validation dialogues on {dev}")

# the encoder input does not depend on the setting: tokenize once
batches = []
for s in range(0, len(items), a.bs):
    b = items[s: s + a.bs]
    enc = tok([cfg["prefix"] + it["dialogue"] for it in b], max_length=cfg["max_source_len"], truncation=True,
              padding=True, return_tensors="pt").to(dev)
    batches.append(([it["id"] for it in b], enc))

results, all_preds, all_per = [], {}, {}
for st in settings:
    key = f"beams={st['beams']} lp={st['length_penalty']} max={st['max_new_tokens']} nr={st['no_repeat']}"
    preds, t0 = {}, time.time()
    for ids, enc in batches:
        with torch.no_grad():
            out = model.generate(**enc, num_beams=st["beams"], length_penalty=st["length_penalty"],
                                 max_new_tokens=st["max_new_tokens"], no_repeat_ngram_size=st["no_repeat"])
        for i, o in zip(ids, tok.batch_decode(out, skip_special_tokens=True)):
            preds[i] = " ".join(o.split())
    sec = time.time() - t0
    per = per_dialogue_rouge(preds, refs)
    n = max(len(per), 1)
    sc = {m: round(100 * sum(p[m] for p in per.values()) / n, 2) for m in METRICS}
    row = {"setting": key, **st, **sc, "mean_rouge": round(sum(sc.values()) / 3, 2), "avg_words": avg_words(preds),
           "faithfulness": faithfulness(preds, dlg), "seconds_per_dialogue": round(sec / n, 3)}
    results.append(row)
    all_preds[key], all_per[key] = preds, per
    print(f"{key:40s} R1={sc['rouge1']:.2f} R2={sc['rouge2']:.2f} RL={sc['rougeL']:.2f} mean={row['mean_rouge']:.2f} "
          f"words={row['avg_words']:.1f} faith={row['faithfulness']:.2f} {row['seconds_per_dialogue']:.2f}s/dlg")

best = max(results, key=lambda r: r["mean_rouge"])
# reference for the paired comparison: the default setting if it was run, else the first setting given
default_key = next((r["setting"] for r in results if all(r[k] == v for k, v in DEFAULT.items())), results[0]["setting"])
cmp = {m: paired_bootstrap(all_per[best["setting"]], all_per[default_key], metric=m) for m in METRICS}
save_predictions(f"{a.name}_best", "validation", all_preds[best["setting"]])

md = [f"Decoding sweep on validation ({len(items)} dialogues, {a.mode}) for `{a.ckpt}`", "",
      "| setting | ROUGE-1 | ROUGE-2 | ROUGE-L | mean | words | faithfulness | s/dialogue |", "|---|---|---|---|---|---|---|---|"]
for r in sorted(results, key=lambda r: -r["mean_rouge"]):
    star = " **best**" if r is best else (" (reference)" if r["setting"] == default_key else "")
    md.append(f"| {r['setting']}{star} | {r['rouge1']} | {r['rouge2']} | {r['rougeL']} | {r['mean_rouge']} | "
              f"{r['avg_words']} | {r['faithfulness']} | {r['seconds_per_dialogue']} |")
md += ["", f"Best vs {default_key} (paired bootstrap, difference x100, 95% CI): " +
       "; ".join(f"{m} {c['diff']:+.2f} [{float(c['ci'][0]):.2f}, {float(c['ci'][1]):.2f}]" for m, c in cmp.items()),
       "Rule: if the CI contains 0, the difference is noise: keep the simpler/faster setting."]
(out_dir("runs") / f"{a.name}_sweep.md").write_text("\n".join(md), encoding="utf-8")
(out_dir("runs") / f"{a.name}_sweep.json").write_text(json.dumps(
    {"ckpt": a.ckpt, "mode": a.mode, "n": len(items), "hardware": hardware(), "default": default_key,
     "best": best["setting"], "best_vs_default": cmp, "results": results}, indent=1), encoding="utf-8")
print("\n" + "\n".join(md))
print(f"\nbest predictions saved as system '{a.name}_best' (validation)")
