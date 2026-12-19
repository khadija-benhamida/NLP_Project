"""Part A, extra system (T6): small open decoder-only instruction model, inference only, zero- or few-shot.

  python scripts/05_run_llm_prompting.py --model Qwen/Qwen2.5-0.5B-Instruct --name qwen05_zeroshot --shots 0
  python scripts/05_run_llm_prompting.py --model Qwen/Qwen2.5-0.5B-Instruct --name qwen05_3shot --shots 3
Check each model id and its licence on its Hugging Face card. Edit prompts/summarize.txt on VALIDATION only.
Few-shot examples are drawn from TRAIN with seed 42 (the same examples for every dialogue).
"""
import _path  # noqa: F401
import argparse
import json
import random
import time

from dsproj.costs import hardware, timed
from dsproj.data import get_items, load_items
from dsproj.metrics import avg_words, faithfulness, rouge_scores
from dsproj.utils import ROOT, out_dir, require_final, save_predictions, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--final", action="store_true")
ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--max_new_tokens", type=int, default=60)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--max_shot_words", type=int, default=120,
                help="few-shot examples are drawn only from train dialogues up to this length (keeps prompts short)")
a = ap.parse_args()
require_final(a.split, a.final)
if a.split == "test" and a.limit:
    raise SystemExit("--limit is not allowed on the test split.")
seed = set_seed()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

instruction = (ROOT / "prompts" / "summarize.txt").read_text(encoding="utf-8").strip()
pool = [it for it in load_items("train") if len(it["dialogue"].split()) <= a.max_shot_words]
shots = random.Random(seed).sample(pool, a.shots) if a.shots else []
if shots:
    print("few-shot examples (train ids):", [s["id"] for s in shots])
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32
if dev == "cuda":
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev).eval()
n_params = sum(p.numel() for p in model.parameters())


def prompt(it):
    msgs = [{"role": "system", "content": instruction}]
    for s in shots:
        msgs += [{"role": "user", "content": s["dialogue"]}, {"role": "assistant", "content": s["refs"][0]}]
    msgs.append({"role": "user", "content": it["dialogue"]})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


items = get_items(a.split)[: a.limit]
preds = {}
t0 = time.time()
with timed(a.name, f"inference_{a.split}", params=f"{n_params / 1e6:.0f}M", notes=f"shots={a.shots} n={len(items)}"):
    for s in range(0, len(items), a.bs):
        batch = items[s: s + a.bs]
        enc = tok([prompt(it) for it in batch], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for it, t in zip(batch, texts):
            preds[it["id"]] = " ".join(t.split())
seconds = time.time() - t0

save_predictions(a.name, a.split, preds)
refs = {it["id"]: it["refs"] for it in items}
dlg = {it["id"]: it["dialogue"] for it in items}
run = {"name": a.name, "model": a.model, "split": a.split, "shots": a.shots, "shot_ids": [s["id"] for s in shots],
       "n": len(items), "hardware": hardware(),
       "params_M": round(n_params / 1e6, 1), "seconds": round(seconds, 1),
       "seconds_per_dialogue": round(seconds / max(len(items), 1), 3), **rouge_scores(preds, refs),
       "faithfulness": faithfulness(preds, dlg), "avg_words": avg_words(preds)}
(out_dir("runs") / f"{a.name}__{a.split}_predict.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
print(json.dumps(run, indent=1))
for i in list(preds)[:3]:
    print(f"\n[{i}] {preds[i]}\n  ref: {refs[i][0]}")
