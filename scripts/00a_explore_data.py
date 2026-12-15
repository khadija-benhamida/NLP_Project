"""Step 0a: download DialogSum, check split sizes and grouping, print samples, show the dataset card licence.
Writes outputs/data_overview.md (samples to read by hand) and outputs/test_subset_decision.json."""
import _path  # noqa: F401
import json
import random

from datasets import load_dataset

from dsproj.data import group_dialogues
from dsproj.utils import load_config, out_dir

cfg = load_config()
seed = cfg["seed"]
ds = load_dataset(cfg["dataset"])
print("columns:", ds["train"].column_names)
EXPECTED_ROWS = {"train": 12460, "validation": 500, "test": 1500}
EXPECTED_DIALOGUES = {"train": 12460, "validation": 500, "test": 500}

grouped, lines = {}, ["# DialogSum overview (read these by hand)\n"]
for split in ["train", "validation", "test"]:
    df = ds[split].to_pandas()
    grouped[split] = group_dialogues(df)
    refs = sorted({len(g["refs"]) for g in grouped[split]})
    print(f"{split:10s} rows={len(df):6d} (expected {EXPECTED_ROWS[split]})  dialogues={len(grouped[split]):6d} "
          f"(expected {EXPECTED_DIALOGUES[split]})  refs per dialogue={refs}")
    lines.append(f"- {split}: {len(df)} rows, {len(grouped[split])} dialogues, refs per dialogue {refs}")
print("example test ids:", ds["test"]["id"][:6])

rng = random.Random(seed)
lines.append("\n## 10 random train dialogues\n")
for g in rng.sample(grouped["train"], 10):
    lines.append(f"### {g['id']}  (topic: {g['topics'][0]})\n```\n{g['dialogue']}\n```\n**Reference:** {g['refs'][0]}\n")
lines.append("\n## 5 test dialogues with their 3 references\n")
for g in rng.sample(grouped["test"], 5):
    lines.append(f"### {g['id']}  (topics: {g['topics']})\n```\n{g['dialogue']}\n```")
    lines += [f"- **Ref {k + 1}:** {r}" for k, r in enumerate(g["refs"])]
    lines.append("")
(out_dir() / "data_overview.md").write_text("\n".join(lines), encoding="utf-8")

decision = {"seed": seed, "n_test": cfg["eval"]["n_test"],
            "decision": "all 500 test dialogues (3 references each); no subset, so no id list needed"
            if not cfg["eval"]["n_test"] else f"random subset of {cfg['eval']['n_test']}"}
(out_dir() / "test_subset_decision.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")

try:
    from huggingface_hub import DatasetCard
    card = DatasetCard.load(cfg["dataset"])
    print("licence on the dataset card:", card.data.to_dict().get("license"))
except Exception as e:  # noqa: BLE001
    print("could not read the dataset card:", e)
print("wrote outputs/data_overview.md")
