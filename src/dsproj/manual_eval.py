"""Blind manual evaluation: scoring tables and inter-rater agreement.

Two raters fill the same sheet independently (1-5 on three criteria). A hidden HUMAN reference summary is mixed in
with the systems as a calibration control: raters should score it high. Agreement = quadratic-weighted Cohen's kappa
per criterion (ordinal scale)."""
import pandas as pd

CRITERIA = ["correctness_1to5", "coverage_1to5", "fluency_1to5"]


def _merge(sheet, key):
    return sheet.merge(key, on=["dialogue_id", "candidate"])


def scores_by_system(sheet, key):
    """Mean score per system and criterion for one rater."""
    df = _merge(sheet, key)
    df[CRITERIA] = df[CRITERIA].apply(pd.to_numeric, errors="coerce")
    return df.groupby("system")[CRITERIA].mean().round(2)


def agreement(sheet_a, sheet_b):
    """Quadratic-weighted kappa and exact-agreement share per criterion, rater A vs rater B."""
    from sklearn.metrics import cohen_kappa_score
    m = sheet_a.merge(sheet_b, on=["dialogue_id", "candidate"], suffixes=("_a", "_b"))
    out = {}
    for c in CRITERIA:
        a = pd.to_numeric(m[c + "_a"], errors="coerce")
        b = pd.to_numeric(m[c + "_b"], errors="coerce")
        ok = a.notna() & b.notna()
        if ok.sum() < 2:
            out[c] = {"n": int(ok.sum()), "kappa_quadratic": None, "exact_agreement": None}
            continue
        out[c] = {"n": int(ok.sum()),
                  "kappa_quadratic": round(float(cohen_kappa_score(a[ok].astype(int), b[ok].astype(int),
                                                                   weights="quadratic", labels=[1, 2, 3, 4, 5])), 3),
                  "exact_agreement": round(float((a[ok] == b[ok]).mean()), 3)}
    return out
