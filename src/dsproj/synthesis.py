"""Grounded search synthesis. Count one vote per returned ID and cite original turns."""
from collections import Counter, defaultdict
import re

LABELS = ("positive", "negative", "neutral", "mixed")

# These are explicit mentions, independent of the predicted setting and user query.
TOPICS = {
    "meals and dining": r"restaurant|waiter|waitress|dinner|lunch|breakfast|menu|dessert|meal|dish(?:es)?|steak|sandwich(?:es)?|pizza",
    "employment": r"jobs?|recruit\w*|employment|interviews?|vacanc\w+|salary|hire|hiring|resume|position at|employer",
    "health and treatment": r"doctors?|hospital|dentist|clinic|pharmacy|prescription|surgery|medicine|checkup|treatment|symptoms?|pain|toothache",
    "lodging": r"hotels?|motels?|hostels?|accommodation|book a room|room rate|double room|single room",
    "transport": r"flights?|airports?|airlines?|trains?|railway|taxi|bus(?:es)?|luggage|baggage|subway|boarding pass",
    "sports and exercise": r"sports?|football|basketball|tennis|golf|swim\w*|cycling|biking|volleyball|workout|jogging|fitness",
    "outdoor activities": r"picnic\w*|hiking|camping|fishing|climbing|skiing|sightseeing|beach",
    "music and entertainment": r"music|movies?|films?|theater|cinema|concert|danc\w+|guitar|piano",
    "buying and selling": r"shop(?:s|ping)?|bought|buy(?:ing)?|sell(?:ing)?|sold|on sale|refund|cashier|purchase\w*|receipt",
    "clothing": r"shirts?|shoes?|dress(?:es)?|skirts?|jeans|clothes|sweaters?|jackets?|pants|trousers|fitting room",
    "education": r"school|universit\w+|college|semester|homework|teachers?|professors?|students?|exams?|scholarship",
    "banking": r"bank(?:ing)?|mortgage|bank account|withdraw\w*|deposit|loan|credit card",
    "family life": r"parents?|husband|wife|children|mother|father|marriage|family|wedding",
}

# Narrow assessments. The polarity classifier must independently retain the sign.
POSITIVE = {
    "good value": r"(?:good|great|real) (?:bargain|deal|price|value)|(?:very |so |really )?affordable|worth (?:every|the) (?:penny|money|price)|reasonably priced",
    "appealing appearance": r"looks? (?:so |very |really |pretty )?(?:beautiful|lovely|nice|good|great|amazing|gorgeous)|(?:beautiful|pretty|lovely|gorgeous|nice) (?:dress|shirt|shoes|color|colour|view|skirt|tie|place)|(?:it'?s|they'?re|is|are) (?:so |really |very )?beautiful",
    "enjoyment or excitement": r"(?:i|we) (?:really )?(?:enjoy(?:ed)?|love(?:d)?|had (?:a )?(?:wonderful|great|good) time)|(?:is|was|sounds?|looks?|it'?s|so|really|very|how) (?:like |a lot of |so |really |great )?(?:fun|exciting)|lots? of fun",
    "taste": r"delicious|tasty|tastes? (?:really |very )?(?:good|great|wonderful)",
    "helpful service": r"(?:good|great|excellent) service|(?:very|really|so|been) helpful",
    "comfort or convenience": r"(?:very|so|really|more|quite) (?:convenient|comfortable|relaxing)|fits? (?:perfectly|well)",
    "quality": r"(?:high|great|excellent|good) quality|well made|excellent (?:condition|work|product)",
}
NEGATIVE = {
    "high cost": r"too (?:expensive|costly|pricey)|(?:can'?t|cannot|couldn'?t) afford|(?:price|fare|rent) (?:is |was )?too high|costs? too much|overpriced|highway robbery",
    "poor fit or size": r"too (?:big|small|tight|loose|short|large)|(?:doesn'?t|don'?t|won'?t) fit|wrong size",
    "discomfort or pain": r"uncomfortable|(?:very|really|so|extremely) painful|(?:terrible|bad|worst|awful|severe) (?:toothache|headache|pain|backache|pains)|hurts? (?:a lot|so much|badly)",
    "poor condition": r"filthy|dirty|scratched|(?:large|big) scratch|poor quality|broken|doesn'?t work",
    "poor service": r"(?:terrible|bad|poor|awful|slow) service|(?:waiter|waitress|staff) (?:was|were|is|are) rude",
    "delays": r"too late|taking too long|wait(?:ed|ing)? (?:for )?(?:too long|hours)|badly delayed",
    "noise": r"too (?:loud|noisy)|hate (?:the )?noises?|so noisy",
    "boredom": r"boring|bored with|so dull",
}

def compile_rules(patterns):
    return {name: re.compile(r"\b(?:" + pattern + r")\b", re.I)
            for name, pattern in patterns.items()}


THEMES = compile_rules(TOPICS)
REASONS = {sign: compile_rules(rules) for sign, rules in (
    ("positive", POSITIVE), ("negative", NEGATIVE))}
CLAUSE = re.compile(r"[^.!?;]+[.!?;]*")
INDIRECT = re.compile(r"\b(?:said|says?|told|reported|heard|if|might|would|could|maybe|perhaps)\b", re.I)
NEGATED = re.compile(r"\b(?:not|never|no|hardly|without|\w+n't)\b", re.I)
ACTIVITIES = ("sports and exercise", "outdoor activities", "music and entertainment")


def mentions(text, sign):
    """Match a short aspect phrase, keeping source offsets in the original text."""
    for part in CLAUSE.finditer(text):
        clause = part.group()
        if "?" in clause or INDIRECT.search(clause):
            continue
        for aspect, pattern in REASONS[sign].items():
            match = pattern.search(clause)
            if not match or NEGATED.search(clause[:match.start()].replace("’", "'")):
                continue
            if aspect == "enjoyment or excitement":
                for topic in ACTIVITIES:
                    if THEMES[topic].search(clause):
                        aspect = "enjoyment of " + topic
                        break
            yield aspect, match.group()


def strongest(groups, limit, minimum):
    eligible = [k for k, examples in groups.items()
                if len({e["document"] for e in examples.values()}) >= minimum]
    claims = []
    for name in sorted(eligible, key=lambda k: (-len(groups[k]), k))[:limit]:
        evidence = [{k: v for k, v in e.items() if k != "document"}
                    for e in groups[name].values()]
        claims.append(dict(name=name, count=len(evidence), evidence=evidence))
    return claims


def describe(claims):
    return " and ".join(f'{c["name"]} ({c["count"]})' for c in claims)


def synthesize(hits, turns, *, reason_extractor=None):
    """Use only the returned conversations. Summaries and query text are never evidence."""
    ids = [h["id"] for h in hits]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate result IDs")
    counts = Counter({label: 0 for label in LABELS})
    topics = defaultdict(dict)
    reasons = {sign: defaultdict(dict) for sign in REASONS}
    for h in hits:
        key, label = h["id"], h["polarity"]
        if label not in LABELS:
            raise ValueError(f"Unknown polarity {label}")
        counts[label] += 1
        doc = " ".join(" ".join(x.split()).casefold() for _, x in turns[key])
        for j, (speaker, text) in enumerate(turns[key], 1):
            ref = dict(id=key, turn=j, speaker=speaker, text=text, document=doc)
            for name, pattern in THEMES.items():
                match = pattern.search(text)
                if match:
                    topics[name].setdefault(key, dict(**ref, cue=match.group()))
            for sign in reasons:
                if label not in (sign, "mixed"):
                    continue
                for name, cue in mentions(text, sign):
                    reasons[sign][name].setdefault(key, dict(**ref, cue=cue))
    subjects = strongest(topics, 2, min(2, len(ids)))
    if reason_extractor is not None:
        reasons = reason_extractor(hits, turns, reasons)
    aspects = {s: strongest(g, 2, 2) for s, g in reasons.items()}
    sentences = []
    if not hits:
        sentences.append("No conversations matched the requested criteria.")
    else:
        if len(ids) == 1:
            sentences.append(f"The only result was classified as {hits[0]['polarity']}.")
        else:
            sentences.append(f"Of {len(ids)} conversations, the classifier labeled "
                             + ", ".join(f"{counts[k]} {k}" for k in LABELS[:-1])
                             + f" and {counts['mixed']} mixed.")
        if subjects:
            sentences.append("Topics mentioned include " + describe(subjects) + ".")
        else:
            sentences.append("No common topic was identified.")
        for sign in REASONS:
            if aspects[sign]:
                sentences.append(f"Recurring {sign} cues include " + describe(aspects[sign]) + ".")
        if not any(aspects.values()) and counts["neutral"] != len(ids):
            sentences.append("No recurring reason was identified in distinct dialogues.")
    return dict(text=" ".join(sentences), ids=ids, counts=dict(counts),
                topics=subjects, reasons=aspects)
