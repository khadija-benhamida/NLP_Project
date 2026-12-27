"""Train-only setting audit and frozen polarity exports."""
import json
from collections import Counter
from time import perf_counter

import _path
from dsproj.calibration import CONFIGS, frozen_label
from dsproj.development import load_development
from dsproj.part_b_data import fingerprint
from dsproj.setting import classify_setting
from dsproj.utils import out_dir


def main():
    out = out_dir("part_b")
    items = load_development()
    ids = [r["id"] for r in items]
    start = perf_counter()
    results = [classify_setting(i) for i in items]
    elapsed = perf_counter()-start
    report = dict(split="filtered_train",fingerprint=fingerprint(items),size=len(results),
                  seconds=elapsed, counts=Counter(r["setting"] for r in results),
                  reasons=Counter(r["reason"] for r in results),
                  auxiliary_topics=Counter(i["topics"][0] for i in items).most_common(40),
                  examples=[r for r in results if r["id"] in {
                      "train_6495","train_1557","train_9317","train_3368","train_3128",
                      "train_3088","train_8516","train_1032","train_5437","train_10365"}])
    with (out/"setting_dev.jsonl").open("w",encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row)+"\n")
    (out/"setting_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report["counts"],report["reasons"],elapsed)
    print([(r["id"],r["setting"],r["scores"]) for r in report["examples"]])
    for model in CONFIGS:
        with (out/f"{model}_predictions.jsonl").open(encoding="utf-8") as f:
            saved = {r["id"]:r for r in map(json.loads,f)}
        assert set(ids)==set(saved)
        labels = {key:frozen_label(saved[key],model) for key in ids}
        print(model,Counter(labels.values()))
        (out/f"{model}_frozen_v1.json").write_text(json.dumps(labels,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
