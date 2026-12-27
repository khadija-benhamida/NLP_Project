"""Score fixed predictions after independent annotation and AI-assisted arbitration."""
import hashlib
import random
from collections import Counter

from score_official import D, L, agreement, keys, pool, read, sample, save, score, turns
from solo_evaluation import checked_sheet


def resolve(a, b, decisions):
    """Keep the two submitted label lists intact and compute agreement first."""
    if len(a) != len(sample) or len(b) != 30:
        raise ValueError("Expected 80 labels from A and 30 from B")
    overlap = agreement(a[:len(b)], b)
    conflicts = [[i, x, y] for i, x, y in zip(sample, a, b) if x != y]
    overlap["conflicts"] = conflicts
    if set(decisions) != {i for i, _, _ in conflicts}:
        raise ValueError("Record exactly one decision per disagreement")
    for i, x, y in conflicts:
        d = decisions[i]
        if (d["A"], d["B"]) != (x, y) or d["label"] not in L:
            raise ValueError(f"Invalid or outdated decision for {i}")
        if not d["reason"].strip() or not d["evidence"]:
            raise ValueError(f"Missing reasoning or evidence for {i}")
        for turn, speaker, quote in d["evidence"]:
            if not 1 <= turn <= len(turns[i]):
                raise ValueError(f"Invalid turn for {i}")
            original_speaker, text = turns[i][turn - 1]
            if speaker != original_speaker or not quote.strip() or quote not in text:
                raise ValueError(f"Unverified quotation for {i}, turn {turn}")

    rows = []
    for j, (i, x) in enumerate(zip(sample, a, strict=True)):
        y = b[j] if j < len(b) else None
        if i in decisions:
            label, origin = decisions[i]["label"], "AI-assisted adjudication"
        else:
            label, origin = x, "A only" if y is None else "A and B agree"
        rows.append(dict(id=i, A=x, B=y, label=label, origin=origin))
    return overlap, rows


def evaluate():
    if sample != random.Random(42).sample(sorted(turns), 80):
        raise ValueError("Official polarity sample differs from the seeded draw")
    a, file_a = checked_sheet("blind_A.xlsx", "Polarity", keys)
    b, file_b = checked_sheet("blind_B.xlsx", "Polarity", keys[:30])
    pairs = list(map(tuple, pool))
    rel, file_r = checked_sheet("blind_relevance.xlsx", "Relevance", pairs)
    decisions = read("adjudication")
    overlap, rows = resolve(a, b, decisions)
    labels = [row["label"] for row in rows]
    result = score(labels, dict(zip(pairs, rel, strict=True)),
                   "Two independent annotators on 30 dialogues, A alone on 50. "
                   "Codex resolved the three conflicts using the guide and dialogue turns.")
    result["classifier_agreement"] = result.pop("model_agreement")
    result.update(
        inputs=[file_a, file_b, file_r, dict(file="adjudication.json",
                sha256=hashlib.sha256((D / "adjudication.json").read_bytes()).hexdigest())],
        inter_annotator_agreement=overlap,
        distribution=Counter(labels),
        changed_from_A=[r["id"] for r in rows if r["label"] != r["A"]],
        adjudication=decisions,
    )
    for audit, row in zip(result["audit"], rows, strict=True):
        audit.update(A=row["A"], B=row["B"], origin=row["origin"])
    return result


if __name__ == "__main__":
    result = evaluate()
    save("agreement", result["inter_annotator_agreement"])
    save("final_metrics", result)
    print(result["inter_annotator_agreement"])
    for method in ("vader", "roberta"):
        print(method, result[method]["accuracy"], result[method]["macro_f1"])
