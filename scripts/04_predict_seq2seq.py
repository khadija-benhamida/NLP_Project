"""Part A, System 2: generate summaries with a fine-tuned checkpoint OR a hub model (zero-shot, T1).

  python scripts/04_predict_seq2seq.py --ckpt checkpoints/t5base_full --name t5base_full --beams 4
  python scripts/04_predict_seq2seq.py --ckpt google/flan-t5-base --name flan_t5_base_zeroshot           (T1)
  python scripts/04_predict_seq2seq.py --ckpt checkpoints/dryrun_cpu --name dryrun_cpu --limit 10      (quick trial)
Tune --beams / --length_penalty / --max_new_tokens on VALIDATION (T3). Then run ONCE with --split test --final.
Writes outputs/predictions/<name>__<split>.json and outputs/runs/<name>__<split>_predict.json; logs the cost.
Score with: python scripts/06_evaluate_all.py --split validation --ci --systems <name>
"""
import _path  # noqa: F401
import argparse
import json
import time

from dsproj.costs import hardware, timed
from dsproj.data import get_items
from dsproj.metrics import avg_words, faithfulness, rouge_scores
from dsproj.utils import finish_sentence, load_config, out_dir, require_final, save_predictions, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="local checkpoint folder or Hugging Face model id")
ap.add_argument("--name", required=True)
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--final", action="store_true")
ap.add_argument("--beams", type=int, default=4)
ap.add_argument("--length_penalty", type=float, default=1.0)
ap.add_argument("--max_new_tokens", type=int, default=60)
ap.add_argument("--no_repeat", type=int, default=3, help="no_repeat_ngram_size (0 = off)")
ap.add_argument("--finish", action="store_true", help="drop a last sentence cut by the token limit")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=None, help="dry-run on the first N dialogues (validation only)")
a = ap.parse_args()
require_final(a.split, a.final)
if a.split == "test" and a.limit:
    raise SystemExit("--limit is not allowed on the test split: every system is scored on the same dialogues.")
set_seed()

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

cfg = load_config()["transformer"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.ckpt)
model = AutoModelForSeq2SeqLM.from_pretrained(a.ckpt).to(dev).eval()
n_params = sum(p.numel() for p in model.parameters())
items = get_items(a.split)[: a.limit]

preds = {}
t0 = time.time()
with timed(a.name, f"inference_{a.split}", params=f"{n_params / 1e6:.0f}M",
           notes=f"beams={a.beams} lp={a.length_penalty} max_new={a.max_new_tokens} n={len(items)}"):
    for s in range(0, len(items), a.bs):
        batch = items[s: s + a.bs]
        enc = tok([cfg["prefix"] + it["dialogue"] for it in batch], max_length=cfg["max_source_len"],
                  truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**enc, num_beams=a.beams, length_penalty=a.length_penalty,
                                 max_new_tokens=a.max_new_tokens, no_repeat_ngram_size=a.no_repeat)
        for it, o in zip(batch, tok.batch_decode(out, skip_special_tokens=True)):
            preds[it["id"]] = finish_sentence(" ".join(o.split())) if a.finish else " ".join(o.split())
seconds = time.time() - t0

save_predictions(a.name, a.split, preds)
refs = {it["id"]: it["refs"] for it in items}
dlg = {it["id"]: it["dialogue"] for it in items}
scores = rouge_scores(preds, refs)
run = {"name": a.name, "ckpt": a.ckpt, "split": a.split, "n": len(items), "hardware": hardware(),
       "params_M": round(n_params / 1e6, 1), "beams": a.beams, "length_penalty": a.length_penalty,
       "max_new_tokens": a.max_new_tokens, "no_repeat": a.no_repeat, "finish": a.finish, "seconds": round(seconds, 1),
       "seconds_per_dialogue": round(seconds / max(len(items), 1), 3), **scores,
       "faithfulness": faithfulness(preds, dlg), "avg_words": avg_words(preds)}
(out_dir("runs") / f"{a.name}__{a.split}_predict.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
print(json.dumps(run, indent=1))
for i in list(preds)[:3]:
    print(f"\n[{i}] {preds[i]}\n  ref: {refs[i][0]}")
