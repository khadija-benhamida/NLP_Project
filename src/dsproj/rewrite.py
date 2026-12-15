"""Rule-based first/second person -> third person rewriting (classical system, post-processing).

Variants (use them as an ablation):
  none  : raw turn "#Person1#: I need a room."
  tags  : pronouns replaced by speaker tags, verbs agreed -> "#Person1# needs a room."
  frame : tags + speech-act frames ("#Person1# asks #Person2# to ...", "#Person1# says ...")
"""
import re

VERBS_3SG = {
    "need": "needs", "want": "wants", "think": "thinks", "like": "likes", "wish": "wishes",
    "know": "knows", "hope": "hopes", "love": "loves", "hate": "hates", "try": "tries",
    "work": "works", "live": "lives", "go": "goes", "get": "gets", "take": "takes",
    "make": "makes", "feel": "feels", "mean": "means", "see": "sees", "ask": "asks",
    "have": "has", "do": "does", "don't": "doesn't",
}
OPENERS = re.compile(
    r"(?i)^(?:(?:hi|hello|hey|well|oh|ok|okay|yes|yeah|sure|so|um|uh|right|alright|"
    r"excuse me|sorry|thanks|thank you)\b[,.!]?\s+)+"
)


def _lower_first(t):
    if len(t) > 1 and t[0].isupper() and t[1].isupper():
        return t
    return t[:1].lower() + t[1:]


def _sub(t, spk, oth):
    both = f"{spk} and {oth}"
    rules = [
        (r"\bI'm\b", f"{spk} is"), (r"\bI am\b", f"{spk} is"),
        (r"\bI've\b", f"{spk} has"), (r"\bI have\b", f"{spk} has"),
        (r"\bI'll\b", f"{spk} will"), (r"\bI'd\b", f"{spk} would"),
        (r"\bI don't\b", f"{spk} doesn't"), (r"\bI do not\b", f"{spk} does not"),
        (r"\b[Yy]ou're\b", f"{oth} is"), (r"\b[Yy]ou are\b", f"{oth} is"),
        (r"\b[Yy]ou've\b", f"{oth} has"), (r"\b[Yy]ou'll\b", f"{oth} will"),
        (r"\b[Yy]ou'd\b", f"{oth} would"), (r"\b[Yy]ou don't\b", f"{oth} doesn't"),
        (r"\bI\b", spk), (r"\b[Mm]e\b", spk), (r"\b[Mm]y\b", f"{spk}'s"), (r"\b[Mm]ine\b", f"{spk}'s"),
        (r"\b[Ww]e\b", both), (r"\b[Uu]s\b", both), (r"\b[Oo]ur\b", f"{both}'s"),
        (r"\b[Yy]ours\b", f"{oth}'s"), (r"\b[Yy]our\b", f"{oth}'s"), (r"\b[Yy]ou\b", oth),
    ]
    for pat, rep in rules:
        t = re.sub(pat, lambda m, r=rep: r, t)
    tags = f"({re.escape(spk)}|{re.escape(oth)})"
    for v, nv in VERBS_3SG.items():
        t = re.sub(rf"(?<!and ){tags} {re.escape(v)}\b", lambda m, nv=nv: f"{m.group(1)} {nv}", t)
    return t


def to_third_person(spk, oth, text, variant="frame"):
    if variant == "none":
        return f"{spk}: {text}"
    t = text.strip()
    stripped = OPENERS.sub("", t)
    t = stripped or t
    if variant == "frame":
        m = re.match(r"(?i)^(?:can|could|would|will) you (?:please )?(.*?)\??$", t)
        if m and m.group(1):
            return f"{spk} asks {oth} to {_sub(m.group(1), spk, oth)}."
    question = t.endswith("?")
    t = _sub(t, spk, oth)
    if variant == "tags":
        return t
    if t.startswith(spk) or t.startswith(oth):
        return t if t[-1] in ".!?" else t + "."
    if question:
        return f"{spk} asks {oth} {_lower_first(t.rstrip('?').strip())}."
    return f"{spk} says {_lower_first(t.rstrip('.!').strip())}."
