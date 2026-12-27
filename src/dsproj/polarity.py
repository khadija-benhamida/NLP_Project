"""Turn-level VADER evidence for conversation polarity."""
import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

THRESHOLD = 0.25
BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\s*\b(?:but|however|yet|whereas)\b[,]?\s*", re.I)
COURTESY = re.compile(
    r"\b(?:thank(?:s| you)(?: very much| a lot)?|please|good (?:morning|evening|afternoon)"
    r"|you're welcome|nice to meet you|have a nice day|don't worry|i hate to (?:bother|trouble)"
    r"|(?:i'm |i am )?sorry(?: to bother you)?|yes|okay|ok)\b", re.I)
CUE = re.compile(
    r"\b(?:love|loved|hate|hated|dislike|enjoy(?:ed)?|prefer|recommend|adore|regret"
    r"|(?:i|we) (?:really |do |don't |didn't |do not |wouldn't )*like"
    r"|good|bad|great|excellent|wonderful|amazing|awful|terrible|horrible|fantastic"
    r"|perfect|beautiful|ugly|nice|delicious|boring|interesting|impressive|ridiculous"
    r"|unacceptable|poor|worst|best|useless|disappoint\w*|satisf\w*|dissatisfied"
    r"|pleased|unhappy|happy|frustrat\w*|annoy\w*|upset|angry|unpleasant|unfair)\b", re.I)
REPORTED = re.compile(r"\b(?:he|she|they|you) (?:said|says?|thinks?|likes?|loves?|hates?|prefers?)\b", re.I)


def clauses(text):
    text = re.sub(r"\s*['’]\s*(t|s|ve|ll|re|d|m)\b", r"'\1", text, flags=re.I)
    for part in BOUNDARY.split(text):
        cleaned = COURTESY.sub("", part).strip(" ,")
        if (cleaned and not cleaned.endswith("?") and CUE.search(cleaned)
                and not REPORTED.search(cleaned)):
            yield cleaned


def target_hint(clause, previous):
    """Return a possible target span or contextual evidence, never a resolved entity."""
    match = re.search(r"\b(?:like|love|hate|prefer|enjoy|dislike|disappointed (?:by|with)) (.+)", clause, re.I)
    if match and not re.match(r"(it|that|this|them)\b", match[1], re.I):
        return "object", match[1].rstrip(".!")
    match = re.match(r"(.+?) (?:is|was|are|were|sounds?|seems?) ", clause, re.I)
    if match and not re.search(r"\b(it|that|this|they|he|she|i|we)$", match[1], re.I):
        return "subject", match[1]
    return ("previous_turn", previous) if previous else ("unresolved", None)


def aggregate(signs):
    labels = set(signs)
    if len(labels) > 1:
        return "mixed"
    return next(iter(labels), "neutral")


class VaderPolarity:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def predict(self, item, threshold=THRESHOLD):
        if not 0 < threshold <= 1:
            raise ValueError("Threshold must be in (0, 1]")
        evidence = []
        for turn, (speaker, text) in enumerate(item["turns"], 1):
            for clause in clauses(text):
                score = self.analyzer.polarity_scores(clause)["compound"]
                if abs(score) >= threshold:
                    previous = item["turns"][turn - 2][1] if turn > 1 else None
                    kind, hint = target_hint(clause, previous)
                    evidence.append(dict(turn=turn, speaker=speaker, clause=clause,
                                         target_source=kind, target_hint=hint,
                                         compound=score, sign="positive" if score > 0 else "negative"))
        return dict(id=item["id"], polarity=aggregate(e["sign"] for e in evidence),
                    evidence=evidence)
