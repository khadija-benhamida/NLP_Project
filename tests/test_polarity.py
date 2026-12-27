"""Synthetic regression fixtures, independent of the evaluation set."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsproj.polarity import VaderPolarity


class TestVader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = VaderPolarity()

    def classify(self, *texts):
        return self.model.predict({"id": "fixture", "turns": list(enumerate(texts))})

    def test_courtesy(self):
        for text in ("Thank you very much!", "Good morning!", "I'd like a room, please.",
                     "Do you like it?", "She said it was great.", "I disagree."):
            self.assertEqual(self.classify(text)["polarity"], "neutral", text)

    def test_negation(self):
        self.assertEqual(self.classify("I don ' t like caps.")["polarity"], "negative")
        self.assertEqual(self.classify("Ben is not a bad man.")["polarity"], "positive")

    def test_conflict(self):
        row = self.classify("I love the food.", "I hate the food.")
        self.assertEqual(row["polarity"], "mixed")
        self.assertEqual([e["speaker"] for e in row["evidence"]], [0, 1])
        self.assertEqual(row["evidence"][0]["target_hint"], "the food")

    def test_change(self):
        row = self.classify("I loved it, but now I hate it.")
        self.assertEqual(row["polarity"], "mixed")
        self.assertEqual([e["sign"] for e in row["evidence"]], ["positive", "negative"])

    def test_threshold(self):
        item = {"id": "fixture", "turns": [("A", "I don't like caps.")]}
        self.assertEqual(self.model.predict(item, 0.35)["polarity"], "neutral")
        with self.assertRaises(ValueError):
            self.model.predict(item, 0)


if __name__ == "__main__":
    unittest.main()
