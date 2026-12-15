"""Step 3: data analysis for the report. Descriptive statistics only (nothing here is used to tune a system).

Writes outputs/data_stats.json and outputs/data_stats.md (tables ready to paste into report/report.md).
  - lengths, compression ratio, back-channel share, reference style, abstractiveness, topics, speakers
  - human ceiling (test: each reference scored against the other two)
  - extractive oracle (validation only): best 1 or 2 turns chosen WITH the reference = upper bound of extraction
"""
import _path  # noqa: F401
import json
import re
from collections import Counter

import numpy as np

from dsproj.classical import is_backchannel
from dsproj.data import load_items
from dsproj.metrics import _scorer, human_ceiling, rouge_scores
from dsproj.utils import out_dir

TAG = re.compile(r"#Person\d+#")


def toks(text):
    return re.findall(r"[a-z0-9']+", TAG.sub(" ", text).lower())


def r2(x):
    return round(float(x), 2)


def dist(xs):
    a = np.array(list(xs), dtype=float)
    return {"mean": r2(a.mean()), "median": r2(np.median(a)), "p90": r2(np.percentile(a, 90)),
            "min": r2(a.min()), "max": r2(a.max())}


def stats(items, name):
    dlg_words = [sum(len(t.split()) for _, t in it["turns"]) for it in items]
    n_turns = [len(it["turns"]) for it in items]
    refs = [(it, r) for it in items for r in it["refs"]]
    ref_words = [len(TAG.sub("", r).split()) for _, r in refs]
    ref_sents = [max(len(re.findall(r"[.!?]+(?:\s|$)", r)), 1) for _, r in refs]
    bc = [is_backchannel(t) for it in items for _, t in it["turns"]]
    n_speakers = [len({s for s, _ in it["turns"]}) for it in items]

    novel1, novel2 = [], []
    for it, r in refs:
        d = toks(" ".join(t for _, t in it["turns"]))
        dset, dbi = set(d), set(zip(d, d[1:]))
        rt = toks(r)
        if rt:
            novel1.append(sum(w not in dset for w in rt) / len(rt))
        rb = list(zip(rt, rt[1:]))
        if rb:
            novel2.append(sum(b not in dbi for b in rb) / len(rb))

    first_tag = [r.split() for _, r in refs if r.split() and TAG.fullmatch(r.split()[0])]
    verbs = Counter(w[1].lower().strip(".,") for w in first_tag if len(w) > 1)
    topics = Counter(t for it in items for t in it["topics"])
    out = {
        "split": name, "n_dialogues": len(items), "n_reference_rows": len(refs),
        "words_per_dialogue": dist(dlg_words), "turns_per_dialogue": dist(n_turns),
        "words_per_reference": dist(ref_words), "sentences_per_reference_mean": r2(np.mean(ref_sents)),
        "compression_ratio_ref_over_dialogue": round(float(np.mean(ref_words) / np.mean(dlg_words)), 3),
        "share_backchannel_turns": round(float(np.mean(bc)), 3),
        "share_dialogues_with_more_than_2_speakers": round(float(np.mean([n > 2 for n in n_speakers])), 3),
        "share_refs_starting_with_a_tag": round(len(first_tag) / len(refs), 3),
        "share_refs_not_starting_with_a_tag (names or other)": round(1 - len(first_tag) / len(refs), 3),
        "novel_unigram_rate_in_refs": round(float(np.mean(novel1)), 3),
        "novel_bigram_rate_in_refs": round(float(np.mean(novel2)), 3),
        "top_word_after_leading_tag": verbs.most_common(12),
        "n_distinct_topics": len(topics), "top_topics": topics.most_common(10),
    }
    return out


def topic_agreement(items):
    c = Counter()
    for it in items:
        c[len(set(it["topics"]))] += 1
    n = len(items)
    return {"all_3_topics_identical": round(c[1] / n, 3), "2_distinct_topics": round(c[2] / n, 3),
            "3_distinct_topics": round(c[3] / n, 3)}


def reference_length_spread(items):
    sp = [np.std([len(r.split()) for r in it["refs"]]) for it in items if len(it["refs"]) > 1]
    return r2(np.mean(sp))


def oracle_extractive(items):
    """Best single turn / best greedy pair chosen with the reference (upper bound of extractive summarization)."""
    sc = _scorer()
    one, two = {}, {}
    for it in items:
        turns = [t for _, t in it["turns"]]
        refs = it["refs"]
        f = [sc.score_multi(refs, t)["rouge1"].fmeasure for t in turns]
        b = int(np.argmax(f))
        one[it["id"]] = turns[b]
        best, best_f = [b], f[b]
        for j in range(len(turns)):
            if j == b:
                continue
            idx = sorted([b, j])
            s = sc.score_multi(refs, " ".join(turns[i] for i in idx))["rouge1"].fmeasure
            if s > best_f:
                best, best_f = idx, s
        two[it["id"]] = " ".join(turns[i] for i in best)
    r = {it["id"]: it["refs"] for it in items}
    return {"best_single_turn": rouge_scores(one, r), "best_two_turns": rouge_scores(two, r)}


if __name__ == "__main__":
    splits = {s: load_items(s) for s in ["train", "validation", "test"]}
    result = {"per_split": [stats(splits[s], s) for s in splits]}
    test = splits["test"]
    result["test_extra"] = {
        "human_ceiling_each_ref_vs_other_two": human_ceiling({it["id"]: it["refs"] for it in test}),
        "topic_agreement_between_the_3_annotators": topic_agreement(test),
        "std_of_reference_length_within_a_dialogue": reference_length_spread(test),
    }
    result["validation_extra"] = {"extractive_oracle": oracle_extractive(splits["validation"])}

    (out_dir() / "data_stats.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    rows = [
        ("Dialogues", lambda s: s["n_dialogues"]),
        ("Reference summaries (rows)", lambda s: s["n_reference_rows"]),
        ("Words per dialogue (mean / median / p90 / max)", lambda s: "{mean} / {median} / {p90} / {max}".format(**s["words_per_dialogue"])),
        ("Turns per dialogue (mean / median)", lambda s: "{mean} / {median}".format(**s["turns_per_dialogue"])),
        ("Words per summary (mean / median / min / max)", lambda s: "{mean} / {median} / {min} / {max}".format(**s["words_per_reference"])),
        ("Sentences per summary (mean)", lambda s: s["sentences_per_reference_mean"]),
        ("Compression ratio (summary / dialogue words)", lambda s: s["compression_ratio_ref_over_dialogue"]),
        ("Share of back-channel turns", lambda s: s["share_backchannel_turns"]),
        ("Share of dialogues with more than 2 speakers", lambda s: s["share_dialogues_with_more_than_2_speakers"]),
        ("Share of summaries starting with a tag", lambda s: s["share_refs_starting_with_a_tag"]),
        ("Novel unigrams in summaries", lambda s: s["novel_unigram_rate_in_refs"]),
        ("Novel bigrams in summaries", lambda s: s["novel_bigram_rate_in_refs"]),
        ("Distinct topics", lambda s: s["n_distinct_topics"]),
    ]
    md = ["| Statistic | " + " | ".join(s["split"] for s in result["per_split"]) + " |", "|---|---|---|---|"]
    for label, fn in rows:
        md.append(f"| {label} | " + " | ".join(str(fn(s)) for s in result["per_split"]) + " |")
    md += ["", "Top word after the leading tag (train): " + ", ".join(f"{w} ({n})" for w, n in result["per_split"][0]["top_word_after_leading_tag"]),
           "", "Top topics (train): " + ", ".join(f"{w} ({n})" for w, n in result["per_split"][0]["top_topics"]),
           "", "Test extra: " + json.dumps(result["test_extra"]), "",
           "Validation extractive oracle: " + json.dumps(result["validation_extra"])]
    (out_dir() / "data_stats.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
