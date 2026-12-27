"""Regression tests for the training-exemplar fallback."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dsproj.hybrid_setting import LABELS, choose, hybrid


class TestHybrid(unittest.TestCase):
    def setUp(self):
        self.keys = [[label+"1",label+"2"] for label in LABELS]
        self.bank = self.keys, np.repeat(np.eye(len(LABELS))[:,None,:],2,axis=1)
        self.row = dict(id="x",setting="other")

    def test_thresholds(self):
        self.assertEqual(choose(.59,.12),"weak")
        self.assertEqual(choose(.88,.81),"close")
        self.assertEqual(choose(.75,.75),"close")
        self.assertEqual(choose(.60,.50),"semantic")

    def test_distinct_classes_and_preservation(self):
        vector = np.eye(len(LABELS))[0]
        fixed = dict(id="y",setting="travel")
        rows = hybrid([self.row,fixed], np.stack([vector,vector]),self.bank)
        self.assertEqual(rows[0]["setting"],LABELS[0])
        self.assertEqual(rows[0]["margin"],1)
        self.assertEqual(rows[1]["setting"],"travel")
        self.assertEqual(self.row["setting"],"other")

    def test_rejection(self):
        tie = np.eye(len(LABELS))[:2].sum(axis=0)/np.sqrt(2)
        weak = np.ones(len(LABELS))/np.sqrt(len(LABELS))
        for vector in [weak,tie]:
            self.assertEqual(hybrid([self.row],vector[None],self.bank)[0]["setting"],"other")
        with self.assertRaises(ValueError):
            hybrid([self.row],np.zeros((1,len(LABELS))),self.bank)
