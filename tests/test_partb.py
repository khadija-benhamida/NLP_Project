"""Offline tests of the Part B logic (no model download, no dataset).  python tests/test_partb.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsproj.partb.evaluation import agreement, norm_label, polarity_scores, precision_at  # noqa: E402
from dsproj.partb.io import read_sheet, write_sheet  # noqa: E402
from dsproj.partb.polarity import aggregate, clean_turn, opinion_turns, tune  # noqa: E402
from dsproj.partb.search import BM25Index, apply_criteria, ranking, rrf, tokenize, windows  # noqa: E402
from dsproj.partb.setting import topic_to_setting  # noqa: E402
from dsproj.partb.synthesis import collection_df, synthesize  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---- politeness and turns
check(clean_turn("Thank you very much. Goodbye!") == "", "pure politeness must be dropped")
check(clean_turn("Thank you, the room is lovely.") == "the room is lovely.", clean_turn("Thank you, the room is lovely."))
check(clean_turn("#Person1# Sorry, I hate this soup") == "I hate this soup", "tags and 'sorry' removed")
item = {"turns": [("#Person1#", "Hello!"), ("#Person2#", "The food was cold."), ("#Person1#", "Sorry about that.")]}
check([t for _, _, t in opinion_turns(item)] == ["The food was cold.", "about that."], opinion_turns(item))

# ---- aggregation rule
p = {"turn_t": 0.5, "min_mass": 0.5, "mix_ratio": 0.5}
check(aggregate([], **p) == "neutral", "no turn -> neutral")
check(aggregate([0.3, -0.2, 0.4], **p) == "neutral", "weak turns -> neutral")
check(aggregate([0.8, 0.1], **p) == "positive", "one strong positive")
check(aggregate([-0.9, 0.2], **p) == "negative", "one strong negative")
check(aggregate([0.8, -0.7], **p) == "mixed", "two strong opposite opinions -> mixed")
check(aggregate([0.9, 0.9, 0.9, -0.6], **p) == "positive", "weak minority side -> dominant side")
check(aggregate([0.8, -0.7], turn_t=0.5, min_mass=0.5, mix_ratio=1.01) == "positive", "mix_ratio > 1 disables mixed")

# ---- tuning finds a rule that fits a separable toy dev set
dev_scores = {"a": [0.9], "b": [-0.9], "c": [0.1], "d": [0.9, -0.9], "e": [0.7], "f": [-0.6]}
gold = {"a": "positive", "b": "negative", "c": "neutral", "d": "mixed", "e": "positive", "f": "negative"}
best, f1, acc = tune(dev_scores, gold)
check(acc == 1.0 and f1 == 1.0, f"tuning should fit the toy set: {best} {f1} {acc}")

# ---- labels, agreement, scores
check(norm_label(" Positive ") == "positive" and norm_label("neu") == "neutral" and norm_label("MIX") == "mixed", "labels")
check(norm_label("") == "", "empty label")
for bad in ["n", "happy"]:
    try:
        norm_label(bad)
        raise AssertionError(f"{bad!r} should be refused")
    except ValueError:
        pass
A = {"1": "positive", "2": "negative", "3": "neutral", "4": "mixed"}
check(agreement(A, dict(A))["cohen_kappa"] == 1.0, "identical labels -> kappa 1")
ag = agreement(A, {**A, "4": "positive"})
check(ag["disagreements"] == ["4"] and ag["cohen_kappa"] < 1, ag)
sc = polarity_scores(A, {**A, "4": "positive"})
check(sc["accuracy"] == 0.75 and sum(map(sum, sc["confusion"])) == 4, sc)

# ---- search pieces
check(tokenize("#Person1#: He complained about the rooms") == ["complain", "room"], tokenize("He complained about the rooms"))
check(windows([("a", "1"), ("b", "2"), ("a", "3")]) == ["1 2 3"], windows([("a", "1"), ("b", "2"), ("a", "3")]))
check(windows([(s, str(i)) for i, s in enumerate("abababa")]) == ["0 1 2 3", "2 3 4 5", "4 5 6"], "windows stride 2")
bm = BM25Index(["the soup was cold and salty", "we booked a hotel room", "my hotel room was dirty"])
check(ranking(bm.scores("dirty hotel rooms"))[0] == 2, "BM25 ranks the matching document first")
check(rrf([[0, 1, 2], [2, 0, 1]])[0] == 0, "RRF: best average rank first")
meta = [{"polarity": "negative", "setting": "hotel"}, {"polarity": "positive", "setting": "hotel"},
        {"polarity": "negative", "setting": "restaurant"}]
check(apply_criteria([2, 1, 0], meta, "negative", "hotel") == [0], "filter keeps only full matches")
check(apply_criteria([2, 1, 0], meta, "negative", None, "prefer") == [2, 0, 1], "prefer: matches first")
check(apply_criteria([2, 1, 0], meta) == [2, 1, 0], "no criterion -> content order")

# ---- setting weak labels
for topic, want in [("job interview", "job_interview"), ("order food", "restaurant"), ("check in", "hotel"),
                    ("see a doctor", "medical"), ("rent a car", "travel_transport"), ("rent an apartment", "housing"),
                    ("homework", "education"), ("business talk", "workplace"), ("birthday party", "social_leisure"),
                    ("weather", "other"), ("crowbar", "other"), ("update", "other")]:
    check(topic_to_setting(topic) == want, f"{topic!r} -> {topic_to_setting(topic)}, want {want}")

# ---- synthesis: exact counts and citations
items = {f"d{k}": {"id": f"d{k}", "dialogue": d} for k, d in enumerate(
    ["The soup was cold and the waiter rude.", "Cold soup again, terrible.", "Lovely dessert, great waiter.",
     "We talked about the weather."])}
m = {"d0": {"polarity": "negative", "setting": "restaurant"}, "d1": {"polarity": "negative", "setting": "restaurant"},
     "d2": {"polarity": "positive", "setting": "restaurant"}, "d3": {"polarity": "neutral", "setting": "other"}}
ts = {"d0": [("The soup was cold and the waiter rude.", -0.8)], "d1": [("Cold soup again, terrible.", -0.9)],
      "d2": [("Lovely dessert, great waiter.", 0.9)], "d3": []}
syn = synthesize(["d0", "d1", "d2"], items, m, {"d0": "s0"}, ts, collection_df(items.values()), "vader", 0.5)
txt = "\n".join(syn)
check(syn[0].startswith("1. 3 conversations returned: d0, d1, d2"), syn[0])
check("negative 2" in txt and "positive 1" in txt and "restaurant 3" in txt, txt)
check("'soup' in 2 (d0, d1)" in txt and "'cold' in 2 (d0, d1)" in txt, txt)
check(synthesize([], items, m, {}, ts, collection_df(items.values()), "vader", 0.5)[0].startswith("1. No"), "empty")

# ---- sheets: Excel round trip with line breaks and ';' delimiter
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "s.csv"
    write_sheet(path, ["id", "label", "dialogue"], [["x", "", "#Person1#: a, b\n#Person2#: c"]])
    check(read_sheet(path)[0]["dialogue"] == "#Person1#: a, b\n#Person2#: c", "round trip")
    path.write_text("id;label;dialogue\nx;pos;\"a, b; c\"\n", encoding="utf-8-sig")
    check(read_sheet(path)[0]["label"] == "pos", "semicolon sheet (Excel FR)")

print("PART B ALL OK")
