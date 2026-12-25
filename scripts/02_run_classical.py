"""Part A, System 1 (classical): train on TRAIN, compare options and ablations on VALIDATION, predict.

  python scripts/02_run_classical.py                      train, choose the selection step on validation, predict
  python scripts/02_run_classical.py --ablations          + variants without one component (each is retrained)
  python scripts/02_run_classical.py --sumy               standard unsupervised methods (Luhn, LSA, LexRank, TextRank,
                                                          KL-Sum), as they are and with our rewriting rules
  python scripts/02_run_classical.py --split test --final ONCE, at the very end: saved model + frozen options
Selection rule: highest mean of ROUGE-1/2/L on validation.
Writes outputs/predictions/classical*__<split>.json, outputs/runs/classical.json, outputs/runs/classical_*.csv, checkpoints/classical/model.joblib.
"""
import _path  # noqa: F401
import argparse
import itertools
import json
import time

import joblib
import pandas as pd

from dsproj.classical import ClassicalSummarizer
from dsproj.costs import hardware, log_cost
from dsproj.data import get_items, load_items
from dsproj.metrics import METRICS, avg_words, faithfulness, paired_bootstrap, per_dialogue_rouge
from dsproj.rewrite import realize, split_sentences
from dsproj.utils import ROOT, load_config, out_dir, require_final, save_predictions, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--final", action="store_true")
ap.add_argument("--ablations", action="store_true")
ap.add_argument("--sumy", action="store_true")
ap.add_argument("--n_train", type=int, default=None, help="quick check on the first N train dialogues (not saved)")
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()


def score(preds, items):
    per = per_dialogue_rouge(preds, {it["id"]: it["refs"] for it in items})
    r = {m: round(100 * sum(p[m] for p in per.values()) / len(per), 2) for m in METRICS}
    return per, {**r, "mean": round(sum(r.values()) / 3, 2), "words": avg_words(preds),
                 "faithfulness": faithfulness(preds, {it["id"]: it["dialogue"] for it in items})}


def show(name, r):
    print(f"{name:34s} R1 {r['rouge1']:.2f} R2 {r['rouge2']:.2f} RL {r['rougeL']:.2f} mean {r['mean']:.2f} "
          f"words {r['words']} faith {r['faithfulness']}", flush=True)


def table(name, rows):
    pd.DataFrame([{"system": n, **r} for n, r in rows]).to_csv(out_dir("runs") / name, index=False)


def sumy_methods(items):
    from sumy.nlp.stemmers import Stemmer
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.models.dom import ObjectDocumentModel, Paragraph, Sentence
    from sumy.summarizers.kl import KLSummarizer
    from sumy.summarizers.lex_rank import LexRankSummarizer
    from sumy.summarizers.lsa import LsaSummarizer
    from sumy.summarizers.luhn import LuhnSummarizer
    from sumy.summarizers.text_rank import TextRankSummarizer
    from sumy.utils import get_stop_words
    tok, stop, rows = Tokenizer("english"), get_stop_words("english"), []
    for name, cls in [("Luhn", LuhnSummarizer), ("LSA", LsaSummarizer), ("LexRank", LexRankSummarizer),
                      ("TextRank", TextRankSummarizer), ("KL-Sum", KLSummarizer)]:
        s = cls() if name == "KL-Sum" else cls(Stemmer("english"))
        s.stop_words = stop
        for k in (1, 2):
            raw, rew, failed = {}, {}, 0
            for it in items:
                units = [(spk, x) for spk, t in it["turns"] for x in split_sentences(t)]
                sents = [Sentence(x, tok) for _, x in units]
                try:
                    picked = {id(x) for x in s(ObjectDocumentModel([Paragraph(sents)]), k)}
                    chosen = [i for i, x in enumerate(sents) if id(x) in picked]
                except Exception:  # degenerate input for the method (e.g. too few distinct words for the SVD)
                    chosen = []
                if not chosen:
                    failed += 1
                    chosen = list(range(min(k, len(units))))
                raw[it["id"]] = " ".join(f"{units[i][0]}: {units[i][1]}" for i in chosen)
                out = []
                for i in chosen:
                    spk, x = units[i]
                    oth = next((o for o, _ in it["turns"] if o != spk), "#Person2#")
                    out.append((realize(spk, oth, x) or [(f"{spk}: {x}", "raw")])[0][0])
                rew[it["id"]] = " ".join(out)
            for lab, p in (("", raw), (" + our rewrite", rew)):
                rows.append((f"{name}, {k} sentence{'s' * (k > 1)}{lab}", score(p, items)[1]))
                show(*rows[-1])
            if failed:
                print(f"  ({name} k={k}: {failed} dialogues fell back to their first sentence(s))")
    table("classical_sumy.csv", rows)


def main():
    require_final(a.split, a.final)
    seed = set_seed()
    load_config()
    ckpt = ROOT / "checkpoints" / "classical" / "model.joblib"
    best_path = out_dir("runs") / "classical.json"
    items = get_items(a.split)
    if a.split == "test":
        model, opts = joblib.load(ckpt), json.loads(best_path.read_text(encoding="utf-8"))["options"]
        t0 = time.time()
        preds = {it["id"]: model.summarize(it, **opts) for it in items}
        log_cost("classical", "inference_test", time.time() - t0, "boosted trees", notes=f"n={len(items)} {opts}")
        save_predictions("classical", "test", preds)
        show("classical TEST", score(preds, items)[1])
        return
    if a.sumy:
        sumy_methods(items)
        return
    train = load_items("train")[:a.n_train]
    if a.ablations:
        rows, base = [], None
        opts = json.loads(best_path.read_text(encoding="utf-8"))["options"]
        from dsproj.utils import load_predictions
        full = load_predictions(out_dir("predictions") / "classical__validation.json")
        base, r = score(full, items)
        rows.append(("full system", r))
        for name, kw in [("without rewriting (raw tagged sentences)", {"rewrite": False}),
                         ("with clause candidates (compression)", {"compress": True}),
                         ("without learnt word statistics", {"lexical": False})]:
            m = ClassicalSummarizer(seed=seed, n_jobs=a.jobs, **kw).fit(train)
            per, r = score({it["id"]: m.summarize(it, **opts) for it in items}, items)
            rows.append((name, r))
            show(name, r)
            c = [paired_bootstrap(base, per, metric=x) for x in ("rouge1", "rouge2")]
            for col, x in zip(("full_minus_this_R1", "full_minus_this_R2"), c):
                r[col] = f"{x['diff']:+.2f} [{float(x['ci'][0]):.2f}, {float(x['ci'][1]):.2f}]"
            print("   ", r["full_minus_this_R1"], "/", r["full_minus_this_R2"], flush=True)
        table("classical_ablations.csv", rows)
        return

    t0 = time.time()
    model = ClassicalSummarizer(seed=seed, n_jobs=a.jobs).fit(train)
    fit_s = time.time() - t0
    print(f"trained in {fit_s:.0f} s")
    results = []
    for opts in [{"select": "combine"}] + [{"select": "mmr", "k": k, "lam": lam, "max_words": w} for k, lam, w in
                                           itertools.product((1, 2, 3), (0.7, 0.9), (25, 35)) if k > 1 or (lam, w) == (0.9, 35)]:
        t1 = time.time()
        preds = {it["id"]: model.summarize(it, **opts) for it in items}
        secs = time.time() - t1
        per, r = score(preds, items)
        results.append((opts, r, per, preds, secs))
        show(str(opts), r)
    results.sort(key=lambda x: -x[1]["mean"])
    opts, r, per, preds, secs = results[0]
    print("best on validation:", opts)
    if a.n_train:
        return
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ckpt)
    save_predictions("classical", "validation", preds)
    log_cost("classical", "train", fit_s, "boosted trees", notes=f"n_train={len(train)} {a.jobs} processes")
    log_cost("classical", "inference_validation", secs, "boosted trees", notes=f"n={len(items)} {opts}")
    best_path.write_text(json.dumps({"options": opts, "validation": r, "train_seconds": round(fit_s, 1),
        "inference_seconds": round(secs, 1), "hardware": hardware(), "model_MB": round(ckpt.stat().st_size / 1e6, 1),
        "splits": model.info}, indent=1), encoding="utf-8")
    table("classical_selection.csv", [(" ".join(f"{k}={v}" for k, v in o.items()), x) for o, x, *_ in results])


if __name__ == "__main__":  # needed on Windows: joblib starts new Python processes
    main()
