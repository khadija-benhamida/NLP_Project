"""Okapi BM25 with positive Robertson IDF and binary query term counts."""
import math
import re
from collections import Counter, defaultdict

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text):
    return TOKEN.findall(text.casefold().replace("’", "'"))


class BM25:
    def __init__(self, items, k1=1.5, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Expected k1 > 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.lengths = {}
        self.postings = defaultdict(list)
        for item in items:
            key = item["id"]
            if key in self.lengths:
                raise ValueError(f"Duplicate ID: {key}")
            counts = Counter(token for _, text in item["turns"] for token in tokenize(text))
            self.lengths[key] = sum(counts.values())
            for term, tf in counts.items():
                self.postings[term].append((key, tf))
        if not sum(self.lengths.values()):
            raise ValueError("No searchable text")
        self.avg_length = sum(self.lengths.values()) / len(self.lengths)

    def search(self, query, limit=10):
        if limit < 1:
            raise ValueError("Expected a positive result limit")
        scores = defaultdict(dict)
        for term in dict.fromkeys(tokenize(query)):
            matches = self.postings.get(term, ())
            df = len(matches)
            idf = math.log1p((len(self.lengths) - df + 0.5) / (df + 0.5))
            for key, tf in matches:
                norm = 1 - self.b + self.b * self.lengths[key] / self.avg_length
                scores[key][term] = idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores, key=lambda key: (-sum(scores[key].values()), key))
        return [{"rank": rank, "id": key, "score": sum(scores[key].values()),
                 "term_scores": scores[key]}
                for rank, key in enumerate(ranked[:limit], 1)]
