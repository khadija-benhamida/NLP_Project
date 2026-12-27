"""Semantic retrieval tests without network, model weights or GPU."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsproj.semantic import SemanticIndex, chunks, normalize


class Stub:
    dim = 2
    version = "fixture"
    calls = 0

    def encode(self, texts):
        self.calls += 1
        return normalize(np.array([[3., 4.] if t == "a" else [1., 0.] for t in texts])), {}


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.encoder = Stub()
        self.items = [{"id": k, "turns": [("speaker", t)]}
                      for k, t in [("c", "a"), ("b", "b"), ("a", "a")]]

    def index(self):
        return SemanticIndex(self.items, self.encoder, self.folder)

    def test_cosine_and_ties(self):
        index = self.index()
        hits = index.search("a")
        self.assertEqual([x["id"] for x in hits], ["a", "c", "b"])
        self.assertAlmostEqual(hits[-1]["score"], 0.6)
        self.assertEqual(index.search(" "), [])
        self.assertEqual(len(index.search("b", 1)), 1)
        self.assertEqual(set(hits[0]), {"id", "rank", "score", "term_scores"})

    def test_cache(self):
        self.assertFalse(self.index().hit)
        self.assertTrue(self.index().hit)
        self.assertEqual(self.encoder.calls, 1)
        self.items.reverse()
        self.assertFalse(self.index().hit)
        self.encoder.version = "changed"
        self.assertFalse(self.index().hit)
        self.items[0]["turns"] = [("speaker", "b")]
        self.assertFalse(self.index().hit)

    def test_long_text(self):
        for n in (125, 126, 127, 252, 253):
            ids = list(range(n))
            parts = chunks(ids, 126)
            self.assertEqual(sum(parts, []), ids)
            self.assertTrue(all(0 < len(p) <= 126 for p in parts))

    def test_zero_norm(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((1, 2)))


if __name__ == "__main__":
    unittest.main()
