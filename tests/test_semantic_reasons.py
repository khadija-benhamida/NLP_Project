"""Offline regression tests. No checkpoints or evaluation labels required."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from part_b_synthesis import synthesize, verify
from dsproj.semantic_reasons import (assign, collect, direct_events, extractor,
                                    views, MINIMUM, GAP)


def proposal(turn, clause, ctx=False, score=.75, margin=.1):
    return dict(turn=turn,sign="negative",context=ctx,clause=clause,
                name="high cost",cosine=score,margin=margin)


class ToyEncoder:
    dim, version = 2, "fixture"
    calls = 0

    def encode(self, texts):
        self.calls += 1
        values={"first":[1.,0.],"second":[.96,.28],"unrelated":[0.,1.],"Really expensive!":[1.,0.]}
        return np.array([values[t] for t in texts]),{"dropped_tokens":0}


class Reasons(unittest.TestCase):
    def setUp(self):
        self.t={"a":[["A","The rent is $650."],["B","That's outrageous!"]],
                "b":[["A","Too expensive."],["A","Too expensive."]]}
        self.hits=[dict(id="a",polarity="mixed"),dict(id="b",polarity="negative")]
        self.index={"a":[proposal(2,"That's outrageous!",True)],
                    "b":[proposal(1,"Too expensive."),proposal(2,"Too expensive.")]}

    def run_method(self,method):
        return synthesize(self.hits,self.t,reason_extractor=extractor(method,self.index))

    def test_context_and_grounding(self):
        for mode in ("lexical","clause_only"):
            self.assertEqual(self.run_method(mode)["reasons"]["negative"],[])
        for mode in ("semantic","hybrid"):
            s=self.run_method(mode)
            self.assertEqual(s["counts"],dict(mixed=1,negative=1,positive=0,neutral=0))
            self.assertEqual(verify(self.hits,self.t,s),2)
            c=s["reasons"]["negative"][0]
            self.assertEqual(c["count"],2)
            ref=next(e for e in c["evidence"] if e["id"]=="a")
            self.assertEqual(ref["previous"]["text"],"The rent is $650.")
            ref["previous"]["turn"]=2
            with self.assertRaises(ValueError):
                verify(self.hits,self.t,s)

    def test_neutral_and_opposite_sign_cannot_vote(self):
        for p in ("neutral","positive"):
            self.hits[0]["polarity"]=p
            self.assertFalse(self.run_method("semantic")["reasons"]["negative"])
        self.assertEqual(self.run_method("semantic")["topics"],self.run_method("lexical")["topics"])

    def test_margin_and_similarity_are_inclusive(self):
        for score,margin,expected in ((MINIMUM,GAP,True),(MINIMUM-.01,GAP,False),(MINIMUM,GAP-.01,False)):
            self.index["a"][0].update(cosine=score,margin=margin)
            self.assertEqual(bool(self.run_method("semantic")["reasons"]["negative"]),expected)

    def test_repeated_dialogues_do_not_establish_recurrence(self):
        self.t["a"]=[["X","Too expensive.  "],["Z","TOO expensive."]]
        self.index["a"]=self.index["b"]
        self.assertFalse(self.run_method("hybrid")["reasons"]["negative"])

    def test_context_only_for_short_replies_to_another_speaker(self):
        e={"turn":2,"clause":"That's too much."}
        self.assertEqual(len(list(views(e,self.t["a"]))),2)
        self.assertEqual(len(list(views(e,self.t["b"]))),1)
        self.assertEqual(len(list(views(dict(e,turn=1),self.t["a"]))),1)

    def test_sign_gate(self):
        base=dict(speaker="A",turn=1,sign="negative",clause="Too expensive.",probabilities={"negative":.91})
        row=dict(evidence=[base,dict(base,origin="endorsement"),dict(base,probabilities={"negative":.70}),
                           dict(base,clause="Too expensive?"),dict(base,clause="She said it was too expensive.")])
        self.assertEqual(len(list(direct_events({"b":self.t["b"]},{"b":row}))),1)

    def test_best_different_group_and_cache(self):
        bank=[dict(id=f"train_{n}",turn=1,sign="negative",context=False,text=txt,name=aspect)
              for n,(txt,aspect) in enumerate([("first","high cost"),("second","high cost"),("unrelated","other")])]
        e=dict(id="x", turn=1,clause="Really expensive!",sign="negative")
        turns={"x":[["P","Really expensive!"]]}
        encoder=ToyEncoder()
        with tempfile.TemporaryDirectory() as tmp:
            first,info=assign(encoder,Path(tmp),bank,turns,[e])
            second,info2=assign(encoder,Path(tmp),bank,turns,[e])
        self.assertEqual(encoder.calls,1)
        self.assertFalse(info["cache_hit"])
        self.assertTrue(info2["cache_hit"])
        self.assertEqual(first,second)
        self.assertAlmostEqual(first["x"][0]["margin"],1)
