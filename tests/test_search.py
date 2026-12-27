"""Exercise both retrieval paths with deterministic local fixtures."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dsproj.bm25 import BM25
from dsproj.semantic import SemanticIndex, normalize
from dsproj.search import Search, opinion, load_summaries


class FixtureEncoder:
    dim = 2
    version = "search-fixture"

    def encode(self, texts):
        return normalize(np.array([[1.,0.1*t.count("extra")] for t in texts])), {}


class Integration(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.folder = Path(cache.name)
        self.items = [dict(id=k,turns=[("A","picnic"+" extra"*j)],refs=["human reference"])
                      for j,k in enumerate("abcd")]
        indexes = dict(bm25=BM25(self.items),
                       sbert=SemanticIndex(self.items,FixtureEncoder(),self.folder))
        settings = {k:dict(setting=s) for k,s in zip("abcd",["other","leisure","leisure","banking"])}
        v = {k:dict(polarity=p,evidence=[]) for k,p in zip("abcd",["positive","positive","mixed","negative"])}
        r = dict(v,b=dict(polarity="neutral",evidence=[]))
        self.search = Search(self.items,indexes,dict(vader=v,roberta=r),settings).search

    def test_exact_conditions_before_cutoff(self):
        for method in ("bm25","sbert"):
            self.assertEqual(self.search("picnic",method=method,limit=1)["results"][0]["id"],"a")
            hit = self.search("picnic",method=method,limit=1,polarity="positive",
                              setting="leisure")["results"][0]
            self.assertEqual((hit["id"],hit["content_rank"],hit["rank"]),("b",2,1))
            self.assertIsNone(hit["summary"])
            self.assertNotIn("human reference",json.dumps(hit))
            self.assertEqual(self.search("picnic",method=method,polarity="mixed")["returned"],1)

    def test_soft_is_explicit_and_never_relaxes_polarity(self):
        for method in ("bm25","sbert"):
            hits = self.search("picnic",method=method,setting="leisure",
                               polarity="positive",mode="soft")["results"]
            self.assertEqual([x["id"] for x in hits],["b","a"])
            self.assertEqual(hits[1]["setting_match"],"unknown")
            self.assertEqual(self.search("picnic",method=method,setting="other",
                                         mode="soft")["returned"],1)
            empty = self.search("picnic",method=method,setting="leisure",
                                polarity="positive",polarity_method="roberta")
            self.assertEqual(empty["results"],[])
            self.assertEqual(empty["exact_candidates"],0)
            self.assertTrue(empty["empty_reason"])

    def test_no_match_and_validation(self):
        self.assertEqual(self.search("absent")["empty_reason"],"no_content_matches")
        self.assertEqual(self.search("picnic",method="sbert",min_score=1.1)["returned"],0)
        for option in (dict(limit=0),dict(mode="relax"),dict(setting="anything"),dict(polarity="both")):
            with self.assertRaises(ValueError):
                self.search("picnic",**option)

    def test_frozen_evidence(self):
        row = dict(evidence=[dict(turn=1,sign="positive",probabilities={"positive":.7}),
                             dict(turn=2,sign="negative",probabilities={"negative":.82})])
        info = opinion(row,"transformer")
        self.assertEqual(info["polarity"],"negative")
        self.assertEqual(len(info["evidence"]),1)

    def test_part_a(self):
        path = self.folder/"predictions.json"
        prediction = dict(id="a",prediction="Generated fixture")
        path.write_text(json.dumps([prediction]))
        self.search.__self__.summaries = load_summaries(path,{"a","b"})
        hits = self.search("picnic")["results"]
        self.assertEqual(hits[0]["summary"],prediction["prediction"])
        self.assertIsNone(hits[1]["summary"])
        path.write_text(json.dumps([prediction]*2))
        with self.assertRaises(ValueError):
            load_summaries(path,{"a"})
