"""Offline tests with synthetic dialogues and tiny Part A fixtures."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from part_b_synthesis import verify, synthesize, collection_summaries


def build(data):
    source = {i:[("Speaker",text) for text in texts] for i,_,texts in data}
    hits = [dict(id=i, polarity=p, summary="Unrelated restaurant praise.") for i,p,_ in data]
    return hits, source


class Summaries(unittest.TestCase):
    def test_complete_coverage_and_split(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = {"test_1", "dev_0"}
            paths = [folder/f"t5base_final__{s}.json" for s in ("test", "validation")]
            for path,i in zip(paths,["test_1","dev_0"]):
                path.write_text(json.dumps([dict(id=i,prediction=i)]))
            self.assertEqual(collection_summaries(folder,ids),{k:k for k in ids})
            with self.assertRaises(ValueError):
                collection_summaries(folder,ids,paths[0])
            paths[1].write_text(paths[0].read_text())
            with self.assertRaises(ValueError):
                collection_summaries(folder,ids)
            paths[1].write_text("[]")
            with self.assertRaises(ValueError):
                collection_summaries(folder,ids)

    def test_empty_and_singleton(self):
        self.assertEqual(synthesize([], {})["ids"],[])
        hits,t = build([("a","negative",["This hotel is too expensive."])])
        s = synthesize(hits,t)
        self.assertFalse(s["reasons"]["negative"])
        self.assertEqual(s["topics"][0]["name"],"lodging")
        self.assertEqual(verify(hits,t,s),1)
        with self.assertRaises(ValueError):
            synthesize(hits*2,t)

    def test_counts_target_coverage_and_tampering(self):
        hits,t = build([
            ("a","mixed",["Too expensive!", "Too expensive!", "It tastes great."]),
            ("b","negative",["That meal is too expensive."]),
            ("c","positive",["Delicious!"]),
            ("d","neutral",["Dinner is at noon."])])
        s = synthesize(hits,t)
        self.assertEqual(list(s["counts"].values()),[1]*4)
        self.assertEqual(s["reasons"]["positive"][0]["count"],2)
        self.assertEqual(s["reasons"]["negative"][0]["count"],2)
        self.assertEqual(verify(hits,t,s),6)
        s["counts"]["positive"] += 1
        with self.assertRaises(ValueError):
            verify(hits,t,s)
        s["counts"]["positive"] -= 1
        s["reasons"]["negative"][0]["evidence"][0]["text"]="Invented support"
        with self.assertRaises(ValueError):
            verify(hits,t,s)

    def test_fail_closed(self):
        hits,t = build([
            ("a","positive",["It doesn't look good.", "That is delicious!"]),
            ("b","positive",["IT  doesn't look good.", "that is delicious!"]),
            ("c","positive",["He said it looks nice.", "Is it tasty?"]),
            ("d","neutral",["It is delicious."])])
        s = synthesize(hits,t)
        self.assertFalse(s["reasons"]["positive"])
        self.assertFalse(s["topics"])
        # One more independent example exposes a negation error if it was counted.
        t["c"].append(("Speaker","It looks good."))
        self.assertFalse(synthesize(hits,t)["reasons"]["positive"])
