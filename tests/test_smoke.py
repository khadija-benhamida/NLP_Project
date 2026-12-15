"""Offline smoke test for steps 1-2 (no download): python tests/test_smoke.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from dsproj.data import dialogue_key, group_dialogues, parse_turns
from dsproj.utils import ROOT, load_config, set_seed

D1 = ("#Person1#: Ms. Dawson, I need you to take a dictation for me.\n#Person2#: Yes, sir...\n"
      "#Person1#: This should go out as a memo to all employees by this afternoon.")
rows = [
    ("train_0", D1, "#Person1# asks Ms. Dawson to take a dictation for a memo.", "work"),
    ("test_0_1", D1, "#Person1# asks Ms. Dawson to take a dictation.", "work"),
    ("test_0_2", D1, "#Person1# needs a memo written for all employees.", "memo"),
    ("test_0_3", D1, "#Person1# dictates a memo to Ms. Dawson.", "office"),
]
df = pd.DataFrame(rows, columns=["id", "dialogue", "summary", "topic"])

cfg = load_config()
assert cfg["seed"] == 42 and cfg["dataset"] == "knkarthick/dialogsum" and cfg["eval"]["n_test"] is None
assert set_seed() == 42
assert (ROOT / "config.yaml").exists()

assert dialogue_key("test_0_2") == "test_0" and dialogue_key("train_5") == "train_5"
turns = parse_turns(D1)
assert len(turns) == 3 and turns[0][0] == "#Person1#" and turns[1] == ("#Person2#", "Yes, sir...")
items = group_dialogues(df)
test_item = next(i for i in items if i["id"] == "test_0")
assert len(items) == 2 and len(test_item["refs"]) == 3 and len(test_item["topics"]) == 3
print("ALL OK")
