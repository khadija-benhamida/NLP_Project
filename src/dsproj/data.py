"""Loading DialogSum, parsing turns, grouping the 3 test references of one dialogue."""
import json
import random
import re

from .utils import load_config, out_dir

TURN_RE = re.compile(r"(#Person\d+#)\s*:")


def parse_turns(dialogue):
    """'#Person1#: hi\\n#Person2#: hello' -> [('#Person1#', 'hi'), ('#Person2#', 'hello')]"""
    parts = TURN_RE.split(dialogue)
    turns = []
    for i in range(1, len(parts) - 1, 2):
        text = " ".join(parts[i + 1].split())
        if text:
            turns.append((parts[i], text))
    return turns


def dialogue_key(row_id):
    """test_0_1, test_0_2, test_0_3 are the SAME dialogue -> 'test_0'. Other ids are kept."""
    parts = str(row_id).split("_")
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return "_".join(parts[:2])
    return str(row_id)


def group_dialogues(df):
    """DataFrame (id, dialogue, summary, topic) -> list of dialogues with ALL their references."""
    groups = {}
    for r in df.itertuples():
        k = dialogue_key(r.id)
        g = groups.setdefault(k, {"id": k, "dialogue": r.dialogue, "turns": parse_turns(r.dialogue),
                                  "refs": [], "topics": []})
        g["refs"].append(r.summary)
        g["topics"].append(r.topic)
    return list(groups.values())


def load_items(split):
    """split in {'train', 'validation', 'test'} -> list of grouped dialogues (needs `datasets`)."""
    from datasets import load_dataset
    ds = load_dataset(load_config()["dataset"])[split]
    return group_dialogues(ds.to_pandas())


def subset(items, n, seed, tag):
    """Random subset (reported seed + ids saved to outputs/). n=None -> everything."""
    if not n or n >= len(items):
        return items
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(items)), n))
    chosen = [items[i] for i in idx]
    path = out_dir() / f"subset_{tag}_seed{seed}_n{n}.json"
    path.write_text(json.dumps({"seed": seed, "ids": [c["id"] for c in chosen]}, indent=1), encoding="utf-8")
    return chosen


def get_items(split):
    """Items for a split; applies config eval.n_test to the test split only."""
    cfg = load_config()
    items = load_items(split)
    if split == "test":
        items = subset(items, cfg["eval"]["n_test"], cfg["seed"], "test")
    return items
