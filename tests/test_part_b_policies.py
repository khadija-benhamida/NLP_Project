"""Regression cases for the frozen policies and the setting filter."""
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dsproj.calibration import frozen_label, predict_label
from dsproj.setting import classify_setting, filter_setting


class Policies(unittest.TestCase):
    def test_strict_boundary(self):
        row = dict(evidence=[dict(sign="positive",probabilities={"positive":.70}),
                             dict(sign="negative",probabilities={"negative":.71})])
        self.assertEqual(frozen_label(row,"transformer"),"negative")
        self.assertEqual(predict_label(row,"transformer","baseline"),"mixed")
        row["evidence"][1]["origin"]="endorsement"
        self.assertEqual(frozen_label(row,"transformer"),"neutral")

    def test_vader(self):
        row = dict(evidence=[dict(sign="negative",compound=-.25)])
        self.assertEqual(frozen_label(row,"vader"),"negative")
        self.assertEqual(predict_label(row,"vader","strict"),"neutral")
        self.assertEqual(predict_label(row,"vader","conflict"),"negative")

    @staticmethod
    def classify(text):
        return classify_setting(dict(id="example",turns=[("doctor",text)],topics=["hospital"],refs=["hotel"]))

    def test_cues(self):
        for text,expected in [("A menu, please.","restaurant"),("The dentist.","healthcare"),
                ("My boss","workplace"),("A refund","shopping"),("Let's go hiking.","leisure"),
                ("An airport","travel"),("The university","education"),("An ATM","banking"),
                ("Happy birthday","personal"),("Hi","other")]:
            self.assertEqual(self.classify(text)["setting"],expected)

    def test_tie_and_filter(self):
        self.assertEqual(self.classify("hospital hotel")["reason"],"tie")
        self.assertEqual(self.classify("music music music")["setting"],"other")
        rows=[self.classify("hotel"),self.classify("concert")]
        self.assertEqual(filter_setting(rows),rows)
        self.assertEqual(filter_setting(rows,"travel"),rows[:1])
        with self.assertRaises(ValueError):
            filter_setting(rows,"invalid")
