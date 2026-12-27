"""Offline checks for Task 1 outputs. Run in the spreadsheet environment."""
import unittest
import tempfile
from unittest.mock import patch
from solo_evaluation import checked_sheet
from evaluate_part_b import evaluate, resolve
from score_official import *

class TestOfficial(unittest.TestCase):
    def test_independent_agreement_and_scores(self):
        result = evaluate()
        self.assertEqual(result, read("final_metrics"))
        raw = result["inter_annotator_agreement"]
        self.assertEqual(raw, read("agreement"))
        self.assertEqual(raw["n"], 30)
        self.assertEqual(raw["observed"], 27/30)
        self.assertAlmostEqual(raw["kappa"], 0.8600311041990669)
        self.assertEqual(result["changed_from_A"], ["dev_226"])
        self.assertEqual(Counter(r["origin"] for r in result["audit"]),
                         {"A only": 50, "A and B agree": 27, "AI-assisted adjudication": 3})
        for method in ("bm25", "sbert"):
            self.assertEqual(result[method], read("solo_metrics")[method])
        for method, correct in (("vader", 48), ("roberta", 52)):
            self.assertEqual(result[method]["accuracy"], correct/80)
            self.assertEqual(sum(map(sum, result[method]["matrix"])), 80)

    def test_resolution_cannot_change_initial_agreement(self):
        a = labels(D/"blind_A.xlsx", "Polarity", keys)
        b = labels(D/"blind_B.xlsx", "Polarity", keys[:30])
        decisions = read("adjudication")
        decisions["dev_226"]["label"] = "mixed"
        raw, rows = resolve(a, b, decisions)
        self.assertEqual(raw, read("agreement"))
        self.assertEqual([row["label"] for row in rows], a)
        decisions["dev_226"]["evidence"][0][2] = "Not a real quote"
        with self.assertRaisesRegex(ValueError, "quotation"):
            resolve(a, b, decisions)
        del decisions["dev_226"]
        with self.assertRaisesRegex(ValueError, "disagreement"):
            resolve(a, b, decisions)

    def test_roundtrip(self):
        path=D/"AI_preliminary.xlsx"
        pairs=list(map(tuple,pool))
        p=labels(path,"Polarity",keys)
        r=labels(path,"Relevance",pairs)
        original=score(p,dict(zip(pairs,r)),"AI only, preliminary")
        self.assertEqual(original,read("AI_metrics"))
        p[0]="neutral" if p[0]!="neutral" else "mixed"
        r[0]=1-int(r[0])
        edited=score(p,dict(zip(pairs,r)),"test")
        self.assertNotEqual(original["vader"]["matrix"],edited["vader"]["matrix"])
        self.assertTrue(any(original[m]!=edited[m] for m in ("bm25","sbert")))

    def test_blind(self):
        # Submitted files retain their initial names. Test blank exports in isolation.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for name,ids in [("A",keys),("B",keys[:30]),("relevance",list(map(tuple,pool)))]:
            sheet = "Relevance" if name=="relevance" else "Polarity"
            file = f"blind_{name}.xlsx"
            with patch("score_official.D",Path(temp.name)):
                workbook(file,[(sheet,[[i,q,"","","",""] for q,i in ids])])
            w=xl.load_workbook(Path(temp.name)/file,read_only=True)
            self.assertEqual(len(w.sheetnames),2)
            rows=list(w.worksheets[0].values)[1:]
            self.assertEqual([(r[1],r[0]) for r in rows],ids)
            self.assertTrue(all(not any(r[2:7]) for r in rows))
            self.assertEqual(list(w["Dialogues"].values)[1:],
                [(i,j,a,x) for i in dict.fromkeys(i for _,i in ids)
                 for j,(a,x) in enumerate(turns[i],1)])
            w.close()

    def test_submitted_records(self):
        for name,ids in [("A",keys),("B",keys[:30]),("relevance",list(map(tuple,pool)))]:
            sheet = "Relevance" if name=="relevance" else "Polarity"
            file = f"blind_{name}.xlsx"
            w=xl.load_workbook(D/file,read_only=True)
            rows=list(w[sheet].values)[1:]
            self.assertEqual([(r[1],r[0]) for r in rows],ids)
            w.close()
            if any(r[2] is not None for r in rows):
                checked_sheet(file,sheet,ids)
            else:
                self.assertTrue(all(not any(r[2:7]) for r in rows))

    def test_ranked(self):
        self.assertEqual(len(turns),1000)
        self.assertEqual(len(set(sample)),80)
        self.assertEqual(len(set(map(tuple,pool))),101)
        for r in read("ranked"):
            q,p,s,_=queries[r["qid"]-1]
            self.assertEqual(q,r["query"])
            self.assertEqual(len(set(h["id"] for h in r["results"])),10)
            for k,h in enumerate(r["results"],1):
                self.assertEqual(k,h["rank"])
                self.assertTrue(h["summary"] and h["evidence"])
                self.assertTrue((not p or p==h["polarity"]) and (not s or s==h["setting"]))

    def test_math(self):
        self.assertEqual(agreement(L,L)["kappa"],1)
        self.assertIsNone(agreement(L[:1],L[:1])["kappa"])
        self.assertEqual(metrics(L,L)["macro_f1"],1)
        self.assertEqual(metrics(L,L[::-1])["accuracy"],0)

if __name__=="__main__":
    unittest.main()
