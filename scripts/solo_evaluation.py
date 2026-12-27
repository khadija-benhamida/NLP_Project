"""Reproduce the A-only baseline. Use evaluate_part_b.py for the main analysis."""
from collections import Counter
import hashlib
import re

import openpyxl

from score_official import D, keys, labels, metrics, pool, read, sample, save, score, turns


def checked_sheet(name, sheet, expected):
    path = D / name
    values = labels(path, sheet, expected)
    with path.open("rb") as source:
        book = openpyxl.load_workbook(source, read_only=True)
        try:
            rows = list(book[sheet].values)[1:]
            original = list(book["Dialogues"].values)[1:]
        finally:
            book.close()
    source_turns = {(i, j): (s, x) for i in {i for _, i in expected}
                    for j, (s, x) in enumerate(turns[i], 1)}
    if len(original) != len(source_turns) or {
        (i, j): (s, x) for i, j, s, x in original
    } != source_turns:
        raise ValueError(f"Dialogue mismatch in {name}")
    for i, _, label, evidence, uncertain, note, *_ in rows:
        if uncertain not in ("yes", "no") or not str(note or "").strip():
            raise ValueError(f"Missing flag or note in {name} for {i}")
        if sheet == "Polarity":
            signs = {"positive": "+", "negative": "-", "neutral": "=", "mixed": "+-"}
            refs = str(evidence).split()
            if (any(not re.fullmatch(r"[1-9]\d*[-+=]", x) for x in refs)
                    or {x[-1] for x in refs} != set(signs[label])):
                raise ValueError(f"Inconsistent signs in {name} for {i}")
        elif not re.fullmatch(r"\d+(?:,\s*\d+)*", str(evidence)):
            raise ValueError(f"Missing turn numbers in {name} for {i}")
        if any((i, int(j)) not in source_turns for j in re.findall(r"\d+", str(evidence))):
            raise ValueError(f"Invalid turn in {name} for {i}")
    return values, dict(file=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        rows=len(rows), uncertain=sum(r[4] == "yes" for r in rows))


def evaluate():
    pairs = list(map(tuple, pool))
    a, polarity_file = checked_sheet("blind_A.xlsx", "Polarity", keys)
    rel, relevance_file = checked_sheet("blind_relevance.xlsx", "Relevance", pairs)
    result = score(a, dict(zip(pairs, rel)), "A-only baseline, original A and relevance sheets")
    result.update(inputs=[polarity_file, relevance_file], distribution=Counter(a),
                  inter_annotator_agreement=None,
                  limitation="This baseline excludes B and all resolutions. See final_metrics.json for the independent overlap and adjudicated scores.")
    # Keep the diagnostic model comparison separate from human reliability.
    result["classifier_agreement"] = result.pop("model_agreement")
    save("solo_metrics", result)
    proposal = D / "polarity_proposed.xlsx"
    if proposal.exists():
        other = labels(proposal, "Polarity", keys)
        alt = dict(reference="AI-assisted sensitivity analysis only",
                   changed=[dict(id=i, original=x, proposal=y)
                            for i, x, y in zip(sample, a, other) if x != y])
        for method in ("vader", "roberta"):
            alt[method] = metrics(other, [r[method] for r in result["audit"]])
        save("proposal_sensitivity", alt)
    return result


if __name__ == "__main__":
    result = evaluate()
    for method in ("vader", "roberta", "bm25", "sbert"):
        print(method, result[method])
