"""Synthetic logic tests. Model-level probes run in the development benchmark."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dsproj.transformer_polarity import segments, classify, decision

POS = dict(positive=.75, negative=.10, neutral=.15)
NEG = dict(positive=.15, negative=.70, neutral=.15)
NEU = dict(positive=.25, negative=.30, neutral=.45)


def result(*pairs):
    item = dict(id="fixture", turns=[(i, text) for i, (text, _) in enumerate(pairs)])
    return classify(item, dict(pairs))


class TestPolarityRules(unittest.TestCase):
    def test_neutral_does_not_add_signs(self):
        for prob, label in ((POS, "positive"), (NEG, "negative"), (NEU, "neutral")):
            row = result(("A", prob), ("B", NEU), ("C", NEU))
            self.assertEqual(row["polarity"], label)
        self.assertEqual(decision(dict(positive=.5, negative=.4, neutral=.1)), "neutral")

    def test_endorsement(self):
        row = result(("Bad.", NEG), ("I agree.", POS))
        self.assertEqual(row["polarity"], "negative")
        self.assertEqual(row["evidence"][1]["origin"], "endorsement")
        self.assertEqual(result(("Monday.", NEU), ("I agree.", POS))["polarity"], "neutral")

    def test_titles_and_apologies(self):
        parts = list(segments(dict(turns=[("A", "May I speak to Mr. Thomas? No, I'm sorry.")])) )
        self.assertEqual([p["clause"] for p in parts], ["May I speak to Mr. Thomas?"])

    def test_conflict(self):
        row = result(("Good.", POS), ("Bad.", NEG))
        self.assertEqual(row["polarity"], "mixed")
        self.assertEqual([e["speaker"] for e in row["evidence"]], [0, 1])
        item = dict(id="x", turns=[("A", "Great but awful now.")])
        self.assertEqual(classify(item, {"Great":POS, "awful now.":NEG})["polarity"], "mixed")

    def test_implicit_and_negation(self):
        item = dict(turns=[("A", "But it is too far away. I don ' t like it.")])
        self.assertEqual([p["clause"] for p in segments(item)],
                         ["it is too far away.", "I don't like it."])

    def test_politeness_and_reported_speech(self):
        row = result(("Thank you!", POS), ("She said it was awful.", NEG))
        self.assertEqual(row["polarity"], "neutral")
        self.assertEqual(row["evidence"], [])


if __name__ == "__main__":
    unittest.main()
