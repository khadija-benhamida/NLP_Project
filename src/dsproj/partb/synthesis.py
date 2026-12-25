"""Synthesis of the returned conversations: extractive and template-based, so that it stays faithful.

Every statement is computed, not generated: counts are exact counts over the returned list (of PREDICTED labels,
which the text says), and every claim cites the conversations it relies on. Statements are numbered so that each
one can be checked by hand (brief 4.4.3).

  1. how many conversations, and which;
  2. what they are about: the most distinctive words of the returned dialogues (vs the whole collection), each
     with the number of conversations containing it, and the summary of the top result as an example;
  3. settings (predicted) with counts;
  4. how opinions are distributed (predicted polarity) with counts;
  5-6. recurring reasons for negative / positive opinions: content words that occur in the opinion turns
     (turn score beyond the polarity threshold) of at least 2 returned conversations, with their ids.
"""
import math
from collections import Counter

from .search import tokenize

CHAT_STOP = frozenset("""
yes yeah yep no oh ah um uh ok okay well right really just like think know mean sure good great fine bad
want need get got go going come let lets let's say said tell told look see thing things lot way time
maybe actually probably course thank thanks sorry please hi hello bye dear mr mrs ms miss
people person talk talking stuff kind sort bit guess feel try make made take put day today tomorrow
yesterday year week now also ever still even quite pretty
""".split())


def _words(text):
    return {w for w in tokenize(text, stem=False) if w not in CHAT_STOP and not w.isdigit() and "'" not in w}


def _cite(ids, max_cite):
    ids = list(ids)
    shown = ", ".join(ids[:max_cite])
    return shown + (f" and {len(ids) - max_cite} more" if len(ids) > max_cite else "")


def collection_df(items):
    df = Counter()
    for it in items:
        df.update(_words(it["dialogue"]))
    return df, len(items)


def synthesize(ids, items_by_id, meta, summaries, turn_scores, coll_df, polarity_method, turn_t,
               max_cite=5, n_terms=6):
    """Returns a list of numbered statements (strings)."""
    if not ids:
        return ["1. No conversation in the collection matches this request."]
    df, n_coll = coll_df
    st = []
    n = len(ids)
    st.append(f"{n} conversation{'s' if n > 1 else ''} returned: {_cite(ids, max_cite)}.")

    # what they are about
    docs = {i: _words(items_by_id[i]["dialogue"]) for i in ids}
    dfr = Counter(w for ws in docs.values() for w in ws)
    scored = sorted(((c * math.log(n_coll / df.get(w, 1)), w) for w, c in dfr.items() if c >= 2), reverse=True)
    terms = [w for _, w in scored[:n_terms]]
    if terms:
        st.append("Most distinctive words (number of returned conversations containing them): "
                  + ", ".join(f"'{w}' ({dfr[w]})" for w in terms) + ".")
    st.append(f"Top result ({ids[0]}), summary: \"{summaries.get(ids[0], '')}\"")

    # settings and polarity
    sc = Counter(meta[i]["setting"] for i in ids)
    st.append("Predicted settings: " + ", ".join(f"{k} {v}" for k, v in sc.most_common()) + ".")
    pc = Counter(meta[i]["polarity"] for i in ids)
    st.append(f"Predicted opinion polarity ({polarity_method}): "
              + ", ".join(f"{k} {pc[k]}" for k in ["positive", "negative", "mixed", "neutral"] if pc[k]) + ".")

    # recurring reasons
    for side, sign, labels in [("negative", -1, {"negative", "mixed"}), ("positive", 1, {"positive", "mixed"})]:
        cand = [i for i in ids if meta[i]["polarity"] in labels]
        if not cand:
            continue
        where = {}
        for i in cand:
            turns = turn_scores[i]
            ws = set()
            for text, s in turns:
                if sign * s >= turn_t:
                    ws |= _words(text)
            for w in ws:
                where.setdefault(w, []).append(i)
        rec = sorted(((len(v), w) for w, v in where.items() if len(v) >= 2), key=lambda x: (-x[0], x[1]))[:5]
        if rec:
            st.append(f"Recurring words in the {side} opinion turns: "
                      + "; ".join(f"'{w}' in {c} ({_cite(where[w], 3)})" for c, w in rec) + ".")
        else:
            st.append(f"No word recurs in the {side} opinion turns of two or more of the "
                      f"{len(cand)} conversation(s) predicted {side} or mixed.")
    return [f"{k}. {s}" for k, s in enumerate(st, 1)]
