"""Third criterion: the SETTING of a conversation (where / in what situation it takes place).

Why setting: it is the first thing an analyst filters on ("in a restaurant", "at the doctor's", "job interviews"),
and it is what the brief's own example requests use.

Method (classical, developed on train only):
  1. Weak labels: DialogSum gives every dialogue a free-text `topic` (7,187 distinct values in train). Ordered
     keyword rules map a topic to one of a few settings, or to "other".
  2. A TF-IDF + logistic-regression classifier is trained on the TRAIN dialogue texts with these weak labels, so it
     reads the conversation itself, not the topic. The collection's own topics are never used for prediction;
     validation topics are only used to measure the classifier (with the same rules), as a noisy check.
"""
import re

# Order matters: the first matching rule wins (e.g. "job interview" before "work", "rent a car" before "rent").
SETTING_RULES = [
    ("job_interview", r"interview|job (?:application|hunting|seeking|offer)|apply(?:ing)? for (?:a |the )?job|"
                      r"find(?:ing)? a job|look(?:ing)? for (?:a )?job|resume"),
    ("restaurant", r"restaurant|order(?:ing)? (?:food|dinner|lunch|a meal|meals|drinks?)|menu|waiter|dining|"
                   r"take ?-?out|pay(?:ing)? the bill|(?:book|reserv\w*) (?:a )?table|cafe|coffee shop|bar"),
    ("hotel", r"hotel|check(?:ing)?[ -]?(?:in|out)|book(?:ing)? a room|room (?:service|reservation|booking)|"
              r"reserv\w* (?:a )?room"),
    ("medical", r"doctor|hospital|dentist|clinic|illness|sick|disease|medic\w*|patient|health|injur\w*|"
                r"pharmac\w*|nurse|blood|symptom\w*"),
    ("shopping", r"shop\w*|buy\w*|purchas\w*|bargain\w*|store|supermarket|mall|price|on sale|clothes|"
                 r"refund|exchange (?:a|the) \w+"),
    ("bank_finance", r"bank\w*|account|loan|credit|deposit|withdraw\w*|exchange money|money exchange|currenc\w*|"
                     r"insurance|tax\w*|invest\w*|stock"),
    ("travel_transport", r"taxi|bus|train|flight|airport|plane|direction\w*|(?:ask|show)(?:ing)? the way|travel\w*|"
                         r"trip|tour\w*|vacation|holidays?|rent(?:ing)? a car|car rental|traffic|subway|driv\w*"),
    ("housing", r"apartment|house|rent\w*|flat|landlord|mov(?:e|ing) (?:house|in|out)|roommate|neighbou?r\w*"),
    ("education", r"school|class\w*|student|teacher|exam\w*|study\w*|course|universit\w*|college|homework|"
                  r"lesson|learn\w*|campus|library"),
    ("workplace", r"office|business|work\w*|meeting|colleague|boss|company|project|contract|negotiat\w*|salary|"
                  r"promotion|employ\w*|career|sales|marketing|customer service|conference|ask(?:ing)? for leave"),
    ("social_leisure", r"party|invit\w*|birthday|wedding|dat(?:e|ing)|marriage|family|friends?|gossip|hobb\w*|"
                       r"movies?|films?|music|sports?|games?|weekend|casual|chat|social|concert|tv|dinner"),
]
_COMPILED = [(name, re.compile(r"\b(?:" + pat + r")\b", re.I)) for name, pat in SETTING_RULES]
SETTINGS = [n for n, _ in SETTING_RULES] + ["other"]
TAG = re.compile(r"#Person\d+#:?")


def topic_to_setting(topic):
    for name, rx in _COMPILED:
        if rx.search(topic or ""):
            return name
    return "other"


def weak_label(item):
    """Setting of a dialogue from its first topic (train and validation have one topic per dialogue)."""
    return topic_to_setting(item["topics"][0])


def dialogue_text(item):
    return " ".join(TAG.sub(" ", item["dialogue"]).split())


class SettingClassifier:
    """TF-IDF (word 1-2 grams) + logistic regression. C is chosen by 3-fold CV on train (macro-F1)."""

    def __init__(self, seed=42):
        self.seed = seed
        self.model = None
        self.cv = None

    def fit(self, items, c_grid=(1.0, 4.0, 16.0)):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import make_pipeline
        X = [dialogue_text(it) for it in items]
        y = [weak_label(it) for it in items]
        pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=self.seed),
        )
        gs = GridSearchCV(pipe, {"logisticregression__C": list(c_grid)}, cv=3, scoring="f1_macro", n_jobs=1)
        gs.fit(X, y)
        self.model, self.cv = gs.best_estimator_, {"best_C": gs.best_params_["logisticregression__C"],
                                                  "cv_macro_f1": round(gs.best_score_, 4)}
        return self

    def predict(self, items):
        return list(self.model.predict([dialogue_text(it) for it in items]))
