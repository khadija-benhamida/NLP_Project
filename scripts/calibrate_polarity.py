"""Exploratory comparison against AI references only. No official records."""
import hashlib
import json
from collections import Counter

import _path
from dsproj.calibration import CONFIGS, predict_label
from dsproj.utils import ROOT

D = ROOT / "outputs/part_b/calibration"
CLASSES = ("positive", "negative", "neutral", "mixed")


def metrics(rows, weights=None):
    counts = Counter()
    for r in rows:
        counts[r["label"], r["prediction"]] += weights[r["band"]] if weights else 1
    stats = {}
    for c in CLASSES:
        true = sum(counts[c, j] for j in CLASSES)
        predicted = sum(counts[j, c] for j in CLASSES)
        tp = counts[c, c]
        stats[c] = dict(support=true, precision=tp/predicted if predicted else None,
                        recall=tp/true if true else None, f1=2*tp/(true+predicted) if true+predicted else 0)
    return dict(macro=sum(v["f1"] for v in stats.values())/4, classes=stats)


def main():
    sample = json.loads((D/"sample.json").read_text())
    refs = json.loads((D/"ai_reference.json").read_text())
    rows = refs["rows"]
    ids = {r["id"] for r in rows}
    assert len(rows) == len(ids) == 50 and all(i.startswith("train_") for i in ids)
    assert [(r["id"],r["band"]) for r in rows] == [(r["id"],r["band"]) for r in sample["sample"]]
    assert all(r["label"] in CLASSES for r in rows)
    weights = {k:n/sample["quotas"][k] for k,n in sample["population"].items()}
    report = dict(origin=refs["origin"], thresholds=CONFIGS, results={},
                  reference_sha256=hashlib.sha256((D/"ai_reference.json").read_bytes()).hexdigest())
    for model in CONFIGS:
        with (D.parent / f"{model}_predictions.jsonl").open(encoding="utf-8") as f:
            raw = {r["id"]:r for r in map(json.loads,f) if r["id"] in ids}
        assert all(predict_label(r,model,"baseline")==r["polarity"] for r in raw.values())
        for mode in ("baseline","strict","conflict"):
            paired = [dict(r,prediction=predict_label(raw[r["id"]],model,mode)) for r in rows]
            result = metrics(paired)
            result["weighted"] = metrics(paired,weights)["macro"]
            result["clear_only"] = metrics([r for r in paired if r["uncertain"]=="no"])["macro"]
            loo = [metrics(paired[:j]+paired[j+1:])["macro"] for j in range(len(rows))]
            if mode=="baseline":
                base = loo
            result["leave_one_out_delta_range"] = [fn(a-b for a,b in zip(loo,base)) for fn in (min,max)]
            result["bands"] = {}
            for band in weights:
                part = [r for r in paired if r["band"]==band]
                fp = [r for r in part if r["label"]!="mixed" and r["prediction"]=="mixed"]
                result["bands"][band] = dict(n=len(part),nonmixed=sum(r["label"]!="mixed" for r in part),
                    false_mixed=[r["id"] for r in fp],neutral_to_mixed=sum(r["label"]=="neutral" for r in fp),
                    missed_mixed=sum(r["label"]=="mixed" and r["prediction"]!="mixed" for r in part))
            result["paired"] = paired
            report["results"][model+"_"+mode] = result
            print(model,mode,*[round(result[k],4) for k in ("macro","weighted","clear_only")],
                  result["leave_one_out_delta_range"],[(len(b["false_mixed"]),b["nonmixed"],b["missed_mixed"]) for b in result["bands"].values()])
    (D/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
