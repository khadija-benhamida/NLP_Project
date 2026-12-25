"""Offline tests for steps 1-5 (no download, no GPU): python tests/test_smoke.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from dsproj.baselines import centroid_summary, first_n_words, lead_turns
from dsproj.data import dialogue_key, group_dialogues, parse_turns
from dsproj.manual_eval import agreement, scores_by_system
from dsproj.metrics import (avg_words, bootstrap_ci, faithfulness, human_ceiling, paired_bootstrap,
                            per_dialogue_rouge, rouge_scores)
from dsproj.utils import ROOT, finish_sentence, load_config, load_predictions, require_final, save_predictions, set_seed

D1 = ("#Person1#: Ms. Dawson, I need you to take a dictation for me.\n#Person2#: Yes, sir...\n"
      "#Person1#: This should go out as a memo to all employees by this afternoon.")
rows = [
    ("train_0", D1, "#Person1# asks Ms. Dawson to take a dictation for a memo.", "work"),
    ("train_1", D1, "#Person1# needs a memo written.", "work"),
    ("train_2", D1, "#Person1# asks Ms. Dawson for a dictation.", "work"),
    ("test_0_1", D1, "#Person1# asks Ms. Dawson to take a dictation.", "work"),
    ("test_0_2", D1, "#Person1# needs a memo written for all employees.", "memo"),
    ("test_0_3", D1, "#Person1# dictates a memo to Ms. Dawson.", "office"),
]
df = pd.DataFrame(rows, columns=["id", "dialogue", "summary", "topic"])

# ---- step 1-2: config, parsing, grouping
cfg = load_config()
assert cfg["seed"] == 42 and cfg["dataset"] == "knkarthick/dialogsum" and cfg["eval"]["n_test"] is None
assert set_seed() == 42 and (ROOT / "config.yaml").exists()
assert dialogue_key("test_0_2") == "test_0" and dialogue_key("train_5") == "train_5"
turns = parse_turns(D1)
assert len(turns) == 3 and turns[0][0] == "#Person1#" and turns[1] == ("#Person2#", "Yes, sir...")
items = group_dialogues(df)
test_item = next(i for i in items if i["id"] == "test_0")
train_items = [i for i in items if i["id"].startswith("train")]
assert len(items) == 4 and len(test_item["refs"]) == 3 and len(test_item["topics"]) == 3

# ---- step 4: harness
refs = {"test_0": test_item["refs"]}
assert rouge_scores({"test_0": test_item["refs"][0]}, refs) == {"rouge1": 100.0, "rouge2": 100.0, "rougeL": 100.0}
assert rouge_scores({"test_0": ""}, refs) == {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
# multi-reference = best reference: scoring against all 3 is >= scoring against any single one
pred = {"test_0": "#Person1# needs a memo"}
multi = rouge_scores(pred, refs)["rouge1"]
assert all(multi >= rouge_scores(pred, {"test_0": [r]})["rouge1"] - 1e-9 for r in test_item["refs"])
assert 0 < human_ceiling(refs)["rouge1"] < 100
per_good = per_dialogue_rouge({"a": "the cat sat", "b": "the dog ran"}, {"a": ["the cat sat"], "b": ["the dog ran"]})
per_bad = per_dialogue_rouge({"a": "xyz", "b": "qrs"}, {"a": ["the cat sat"], "b": ["the dog ran"]})
ci = bootstrap_ci(per_good, n_boot=200)
assert ci["rouge1"] == (100.0, 100.0, 100.0)
pb = paired_bootstrap(per_good, per_bad, n_boot=200)
assert pb["diff"] == 100.0 and pb["p_a_better"] == 1.0
assert faithfulness({"d": "#Person1# calls John in Paris."}, {"d": "I will call John tomorrow"}) == 0.5  # John yes, Paris no
assert avg_words({"a": "one two", "b": "one two three four"}) == 3.0

with tempfile.TemporaryDirectory():
    path = save_predictions("unit_test_system", "validation", {"b": "second", "a": "first"})
    assert load_predictions(path) == {"a": "first", "b": "second"}
    path.unlink()
assert finish_sentence("#Person1# buys a 2.5 kg bag. #Person2") == "#Person1# buys a 2.5 kg bag."
assert finish_sentence("They like it.") == "They like it." and finish_sentence("Mr. White wants a") == "Mr. White wants a."
assert finish_sentence("") == ""
try:
    require_final("test", False)
    raise AssertionError("the test-set guard did not refuse")
except SystemExit:
    pass
require_final("test", True)
require_final("validation", False)

# ---- baselines
assert lead_turns(test_item, 1).startswith("#Person1#:") and len(first_n_words(test_item, 5).split()) == 5
assert centroid_summary(train_items * 20, n_cand=30, n_pool=20) in {i["refs"][0] for i in train_items}

# ---- manual evaluation scoring
key = pd.DataFrame({"dialogue_id": ["x"] * 3 + ["y"] * 3, "candidate": [1, 2, 3] * 2,
                    "system": ["classical", "transformer", "human_reference"] * 2})
cols = ["correctness_1to5", "coverage_1to5", "fluency_1to5"]


def sheet(vals):
    s = key[["dialogue_id", "candidate"]].copy()
    for c in cols:
        s[c] = vals
    return s


sa, sb = sheet([2, 4, 5, 3, 4, 5]), sheet([2, 4, 5, 3, 5, 5])
assert scores_by_system(sa, key).loc["transformer", "coverage_1to5"] == 4.0
ag = agreement(sa, sb)
assert ag["fluency_1to5"]["exact_agreement"] == round(5 / 6, 3) and ag["fluency_1to5"]["kappa_quadratic"] > 0.5
print("ALL OK")
