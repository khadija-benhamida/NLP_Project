"""Three-way clause classification and chronological conversation evidence."""
import re

LABELS = ("negative", "neutral", "positive")
SPLIT = re.compile(r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bDr\.)(?<!\bMs\.)(?<=[.!?;])\s+|\s*\b(?:but|however|whereas)\b[,]?\s*", re.I)
SOCIAL = re.compile(
    r"(?:(?:oh|yes|no|ok(?:ay)?)[, ]+)?(?:thanks?(?: you)?(?: very much| a lot)?"
    r"|you're welcome|good (?:morning|evening|afternoon|night)|hello|hi|bye|goodbye"
    r"|nice to meet you|have a nice day|i hate to (?:bother|trouble)(?: of)? you"
    r"|yes|no|sure|of course|ok(?:ay)?|all right|no problem|(?:i'm |i am )?sorry(?: you feel that way)?|i disagree|please)[.!, ]*", re.I)
PREFIX = re.compile(r"^(?:thanks?(?: you)?(?: very much)?|please|good morning)[, ]+", re.I)
REPORTED = re.compile(r"^(?:she|he|they|you) (?:said|say|says|thinks?|likes?|loves?|hates?)\b", re.I)
ENDORSE = re.compile(r"(?:yes,? )?(?:i agree(?: with you)?|me too|so do i|exactly)[.! ]*", re.I)


def segments(item):
    previous = None
    for turn, (speaker, text) in enumerate(item["turns"], 1):
        text = re.sub(r"\s*['’]\s*(t|s|ve|ll|re|d|m)\b", r"'\1", text, flags=re.I)
        for part in SPLIT.split(text):
            clause = part.strip(" ,")
            if not re.search(r"\w", clause) or SOCIAL.fullmatch(clause):
                continue
            if REPORTED.match(clause) or re.match(r"^(?:would you like|do you like|could you please)\b", clause, re.I):
                continue
            # Remove a conventional regret marker on availability announcements.
            clause = re.sub(r"^unfortunately,? (?=(?:he|she|they) (?:(?:has|have) left|(?:is|are) (?:away|out)))",
                            "", clause, flags=re.I)
            clause = PREFIX.sub("", clause)
            if not clause:
                continue
            reference = bool(re.search(r"\b(?:it|this|that|he|she|they|there)\b", clause, re.I))
            source = "previous_turn" if previous and (reference or ENDORSE.fullmatch(clause)) else "clause"
            yield dict(turn=turn, speaker=speaker, clause=clause, target_source=source,
                       target_hint=previous if source == "previous_turn" else clause)
        previous = text


def decision(probabilities):
    # A single sign must outweigh BOTH alternatives combined.
    for sign in ("positive", "negative"):
        if probabilities[sign] > 0.5:
            return sign
    return "neutral"


def classify(item, scores):
    evidence = []
    for part in segments(item):
        probs = scores[part["clause"]]
        sign = decision(probs)
        origin = "model"
        if ENDORSE.fullmatch(part["clause"]):
            # Transfer only an unambiguous stance from the preceding speaker.
            prior = [e for e in evidence if e["turn"] == part["turn"] - 1
                     and e["speaker"] != part["speaker"]]
            if len({e["sign"] for e in prior}) != 1:
                continue
            sign = prior[-1]["sign"]
            origin = "endorsement"
        if sign != "neutral":
            evidence.append(dict(**part, probabilities=probs, sign=sign, origin=origin))
    signs = {e["sign"] for e in evidence}
    label = "mixed" if len(signs) == 2 else next(iter(signs), "neutral")
    return dict(id=item["id"], polarity=label, evidence=evidence)


class RobertaScorer:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True).eval().to(self.device)
        if tuple(self.model.config.id2label[i] for i in range(3)) != LABELS:
            raise ValueError("Unexpected label order")

    def score(self, texts):
        import torch
        ids = self.tok(texts, padding=False, truncation=False, verbose=False)["input_ids"]
        self.longest = max(map(len, ids))
        if self.longest > 512:
            raise ValueError("Input exceeds RoBERTa limit; split it before scoring")
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        result = {}
        with torch.inference_mode():
            for offset in range(0, len(order), 128):
                indices = order[offset:offset+128]
                batch = self.tok.pad({"input_ids": [ids[i] for i in indices]},
                                     return_tensors="pt", verbose=False).to(self.device)
                probs = self.model(**batch).logits.softmax(-1).cpu().tolist()
                for i, row in zip(indices, probs):
                    result[texts[i]] = dict(zip(LABELS, row))
        return result
