"""Offline checks for lexical ranking."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsproj.bm25 import BM25


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.items = [{"id": key, "turns": [("#Person1#", text)], "refs": ["secret"]}
                      for key, text in [("b", "Hotel! room"), ("a", "hotel room"),
                                        ("c", "hotel hotel")]]
        self.engine = BM25(self.items)

    def test_formula_and_ties(self):
        hits = self.engine.search("HOTEL hotel")
        self.assertEqual([h["id"] for h in hits], ["c", "a", "b"])
        self.assertAlmostEqual(hits[0]["score"], math.log1p(0.5 / 3.5) * 5 / 3.5)

    def test_content_only(self):
        self.assertEqual(self.engine.search("secret Person1"), [])
        self.assertEqual(self.engine.search("?!"), [])
        self.assertEqual(len(self.engine.search("room", 1)), 1)

    def test_length_penalty(self):
        self.items[1]["turns"] = [("speaker", "hotel room extra words")]
        self.assertEqual(BM25(self.items).search("room")[0]["id"], "b")



if __name__ == "__main__":
    unittest.main()
