"""Part A, System 2: fine-tune an encoder-decoder (Flan-T5 / BART) on TRAIN; best checkpoint by VALIDATION loss.

Dry-run first (T0), then the real runs:
  python scripts/03_finetune_seq2seq.py --model google/flan-t5-small --n_train 32 --n_val 50 --epochs 1 --bs 8 --out dryrun_cpu
  python scripts/03_finetune_seq2seq.py --model google/flan-t5-base --n_train 64 --n_val 50 --epochs 1 --out dryrun_gpu
  python scripts/03_finetune_seq2seq.py --model google/flan-t5-base --epochs 3 --out t5base_full          (T2)
  python scripts/03_finetune_seq2seq.py --model google/flan-t5-base --n_train 500 --epochs 3 --out t5base_500   (T4)

Precision (--precision auto): bf16 only on GPUs that support it natively (A100, L4: compute capability >= 8);
on a T4 (Colab free) T5 runs in fp32 because T5 is unstable in fp16; BART uses fp16 on a T4; CPU always fp32.
Writes checkpoints/<out>/ (model + tokenizer) and outputs/runs/<out>.json (settings, losses, speed, time estimate).
"""
import _path  # noqa: F401
import argparse
import json
import random
from pathlib import Path

from dsproj.costs import hardware, timed
from dsproj.data import load_items
from dsproj.utils import ROOT, load_config, out_dir, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/flan-t5-base")
ap.add_argument("--n_train", type=int, default=None, help="default: all 12,460 train dialogues")
ap.add_argument("--n_val", type=int, default=None, help="validation dialogues for the loss (default: all 500)")
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--lr", type=float, default=3e-4, help="T5: 1e-4 to 3e-4; BART: 3e-5 to 5e-5")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--grad_accum", type=int, default=1, help="raise it if the GPU runs out of memory (bs x accum = 16)")
ap.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
ap.add_argument("--lora", action="store_true", help="LoRA instead of full fine-tuning (needs peft); merged at the end")
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt_root", default=None,
                help="where checkpoints are written (default: ./checkpoints). On Colab use a Drive folder so a "
                     "disconnect does not lose them, e.g. /content/drive/MyDrive/nlp_project/checkpoints")
ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in <ckpt_root>/<out> if any")
a = ap.parse_args()

import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)


def pick_precision(p, model_name):
    if p != "auto":
        return p
    if not torch.cuda.is_available():
        return "fp32"
    if torch.cuda.get_device_capability(0)[0] >= 8:
        return "bf16"
    return "fp32" if "t5" in model_name.lower() else "fp16"


cfg = load_config()
seed = set_seed()
tcfg = cfg["transformer"]
precision = pick_precision(a.precision, a.model)
ckpt_dir = (Path(a.ckpt_root) if a.ckpt_root else ROOT / "checkpoints") / a.out
resume_from = None
if a.resume:
    if ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*")):
        resume_from = True
        print(f"resuming from the last checkpoint in {ckpt_dir}")
    else:
        print(f"--resume given but no checkpoint in {ckpt_dir}: starting from scratch")

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSeq2SeqLM.from_pretrained(a.model)
if a.lora:
    from peft import LoraConfig, get_peft_model
    targets = ["q", "v"] if "t5" in a.model.lower() else ["q_proj", "v_proj"]
    model = get_peft_model(model, LoraConfig(task_type="SEQ_2_SEQ_LM", r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=targets))
n_total = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

train = load_items("train")
if a.n_train and a.n_train < len(train):
    train = random.Random(seed).sample(train, a.n_train)
val = load_items("validation")
if a.n_val and a.n_val < len(val):
    val = random.Random(seed).sample(val, a.n_val)


def encode(batch):
    enc = tok([tcfg["prefix"] + d for d in batch["dialogue"]], max_length=tcfg["max_source_len"], truncation=True)
    enc["labels"] = tok(text_target=batch["summary"], max_length=tcfg["max_target_len"], truncation=True)["input_ids"]
    return enc


def to_ds(items):
    ds = Dataset.from_dict({"dialogue": [it["dialogue"] for it in items], "summary": [it["refs"][0] for it in items]})
    return ds.map(encode, batched=True, remove_columns=["dialogue", "summary"])


dtrain, dval = to_ds(train), to_ds(val)
truncated = sum(len(x) >= tcfg["max_source_len"] for x in dtrain["input_ids"])
steps_per_epoch = -(-len(dtrain) // (a.bs * a.grad_accum))
print(f"model={a.model} params={n_total / 1e6:.1f}M trainable={n_trainable / 1e6:.2f}M precision={precision} "
      f"hardware={hardware()} train={len(dtrain)} val={len(dval)} truncated_inputs={truncated} "
      f"steps/epoch={steps_per_epoch}")

args = Seq2SeqTrainingArguments(
    output_dir=str(ckpt_dir), learning_rate=a.lr, per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs,
    gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, weight_decay=0.01,
    warmup_steps=max(1, int(0.05 * steps_per_epoch * a.epochs)),  # 5% warmup (warmup_ratio was removed in transformers 5)
    lr_scheduler_type="linear", eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    logging_steps=max(1, min(50, steps_per_epoch // 4)), report_to="none", seed=seed, dataloader_num_workers=0,
    fp16=precision == "fp16", bf16=precision == "bf16",
)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=dtrain, eval_dataset=dval,
                         data_collator=DataCollatorForSeq2Seq(tok, model=model),
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
params = f"{n_total / 1e6:.0f}M total / {n_trainable / 1e6:.2f}M trainable"
with timed(a.out, "train", params=params,
           notes=f"{a.model} n_train={len(dtrain)} epochs={a.epochs} lr={a.lr} bs={a.bs}x{a.grad_accum} {precision} "
                 f"lora={a.lora} resumed={bool(resume_from)}"):
    result = trainer.train(resume_from_checkpoint=resume_from)

final_model = trainer.model.merge_and_unload() if a.lora else trainer.model
final_model.save_pretrained(str(ckpt_dir))
tok.save_pretrained(str(ckpt_dir))

m = result.metrics
sps = m.get("train_samples_per_second") or 0
evals = [(h["epoch"], round(h["eval_loss"], 4)) for h in trainer.state.log_history if "eval_loss" in h]
run = {
    "out": a.out, "model": a.model, "lora": a.lora, "precision": precision, "hardware": hardware(),
    "params_total_M": round(n_total / 1e6, 1), "params_trainable_M": round(n_trainable / 1e6, 2),
    "n_train": len(dtrain), "n_val": len(dval), "epochs": a.epochs, "lr": a.lr, "batch": a.bs * a.grad_accum,
    "truncated_train_inputs": truncated, "train_runtime_s": round(m.get("train_runtime", 0), 1),
    "train_samples_per_second": round(sps, 2), "final_train_loss": round(m.get("train_loss", 0), 4),
    "eval_loss_per_epoch": evals, "best_eval_loss": trainer.state.best_metric,
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "estimated_minutes_for_full_train_3_epochs": round(12460 * 3 / sps / 60, 1) if sps else None,
}
(out_dir("runs") / f"{a.out}.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
print(json.dumps(run, indent=1))
print(f"saved model to {ckpt_dir}")
if len(dtrain) < 1000:
    print("NOTE: the time estimate from a tiny run is rough (start-up overhead); trust the GPU dry-run more.")
