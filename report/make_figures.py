"""Draw the figures of the report from the result files (no number is typed by hand except the pipeline example).
Usage: python report/make_figures.py"""
import csv
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
INK, SOFT, GREY = "#191919", "#666666", "#b9bec6"
CLASSICAL, TRANSFORMER = "#f47230", "#257de0"
plt.rcParams.update({"font.family": ["Calibri", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": "#cccccc", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def rows(name):
    with open(ROOT / "outputs" / name, encoding="utf-8") as f:
        return {r["system"]: r for r in csv.DictReader(f)}


def one(v):
    """One decimal, 32.15 -> 32.2 (round() would give 32.1)."""
    return str(Decimal(str(v)).quantize(Decimal("0.1"), ROUND_HALF_UP))


def nums(text):
    return [float(x) for x in re.findall(r"\d+\.?\d*", text)]


def results():
    names = [("t5base_final", "Flan-T5-base, fine-tuned"), ("t5small_full", "Flan-T5-small, fine-tuned"),
             ("classical", "Classical system"), ("qwen15_3shot", "Qwen2.5-1.5B, 3-shot"),
             ("qwen05_3shot", "Qwen2.5-0.5B, 3-shot"), ("qwen15_zeroshot", "Qwen2.5-1.5B, zero-shot"),
             ("flan_t5_base_zeroshot_nr0", "Flan-T5-base, zero-shot"), ("baseline_first23words", "First 23 words"),
             ("baseline_lead2", "Lead-2"), ("baseline_constant", "Constant summary"), ("baseline_lead1", "Lead-1")]
    data = rows("results_test.csv")
    human = next(r for k, r in data.items() if k.startswith("(human"))
    fig, ax = plt.subplots(figsize=(6.7, 2.6))
    for i, (key, label) in enumerate(names):
        v, lo, hi = nums(data[key]["rouge1"])
        color = {"t5base_final": TRANSFORMER, "classical": CLASSICAL}.get(key, GREY)
        ax.barh(i, v, height=0.62, color=color)
        ax.plot([lo, hi], [i, i], color=INK, lw=1)
        ax.text(hi + 0.7, i, one(v), va="center", fontsize=9.5,
                fontweight="bold" if color != GREY else "normal")
    h = float(human["rouge1"])
    ax.axvline(h, color=SOFT, lw=1, ls=(0, (4, 3)))
    ax.text(h + 0.6, len(names) - 1, f"humans\n{one(h)}", va="center", fontsize=9, color=SOFT)
    ax.set_yticks(range(len(names)), [n for _, n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 66)
    ax.set_xlabel("ROUGE-1 on the test set (black line: 95% confidence interval)")
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "results.png", dpi=220)


def what_helps():
    sumy, abl, val = rows("runs/classical_sumy.csv"), rows("runs/classical_ablations.csv"), rows("results_validation.csv")
    r1 = lambda d, key: nums(d[key]["rouge1"])[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.35), gridspec_kw={"width_ratios": [1.15, 1]})
    bars = [("Neither (LexRank)", r1(sumy, "LexRank, 2 sentences")),
            ("Rewriting only", r1(sumy, "LexRank, 2 sentences + our rewrite")),
            ("Learned choice only", r1(abl, "without rewriting (raw tagged sentences)")),
            ("Both (our system)", r1(abl, "full system"))]
    for i, (n, v) in enumerate(bars):
        a.barh(i, v, height=0.6, color=CLASSICAL if i == 3 else GREY)
        a.text(v + 0.7, i, one(v), va="center", fontsize=9.5, fontweight="bold" if i == 3 else "normal")
    a.set_yticks(range(4), [n for n, _ in bars])
    a.invert_yaxis()
    a.set_xlim(0, 46)
    a.set_xlabel("ROUGE-1 (validation)")
    a.set_title("Classical: which step helps?", loc="left", fontsize=10.5, fontweight="bold")
    a.tick_params(length=0)
    a.spines["left"].set_visible(False)
    pts = [("0", "flan_t5_base_zeroshot_nr0"), ("500", "t5base_500"), ("2,000", "t5base_2000"), ("12,460", "t5base_full_best")]
    ys = [r1(val, k) for _, k in pts]
    b.plot(range(4), ys, color=TRANSFORMER, lw=2, marker="o", ms=7, clip_on=False)
    for i, y in enumerate(ys):
        b.text(i, y + (2.2 if i else -5.2), one(y), ha="center", fontsize=9.5)
    b.set_xticks(range(4), [n for n, _ in pts])
    b.set_ylim(20, 56)
    b.set_xlim(-0.3, 3.3)
    b.yaxis.grid(True, color="#ececec", lw=0.8)
    b.set_axisbelow(True)
    b.tick_params(length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel("train dialogues used (steps not to scale)")
    b.set_ylabel("ROUGE-1 (validation)")
    b.set_title("Transformer: how much data?", loc="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(pad=0.4, w_pad=2)
    fig.savefig(OUT / "what_helps.png", dpi=220)


def pipeline():
    steps = [("1  Split", "Could you hold my\numbrella when I get\nmy keys out", "sentences, greetings\nremoved"),
             ("2  Rewrite", "#Person1# asks\n#Person2# to hold\n#Person1#'s umbrella ...", "about 25 rules"),
             ("3  Score", "position, length,\ntype, key words ...\n= predicted ROUGE", "decision trees,\n28 features"),
             ("4  Choose", "best sentence\nor best pair\namong the top 8", "decision trees,\n22 features")]
    fig, ax = plt.subplots(figsize=(6.7, 1.62))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.axis("off")
    for i, (head, body, how) in enumerate(steps):
        x = i * 25.6
        ax.add_patch(FancyBboxPatch((x + 0.4, 6.6), 21.6, 16.6, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#fff4ee", ec=CLASSICAL, lw=1.1))
        ax.text(x + 11.2, 20.3, head, ha="center", va="center", fontweight="bold", fontsize=10.5)
        ax.text(x + 11.2, 12.4, body, ha="center", va="center", fontsize=8.8, linespacing=1.25)
        ax.text(x + 11.2, 2.9, how, ha="center", va="center", fontsize=8.8, color=SOFT, linespacing=1.15)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + 22.5, 15), (x + 25.5, 15), arrowstyle="-|>", mutation_scale=10, color=SOFT))
    fig.subplots_adjust(0.003, 0.01, 0.997, 0.99)
    fig.savefig(OUT / "pipeline.png", dpi=220)



if __name__ == "__main__":
    pipeline()
    results()
    what_helps()
    print("saved", *sorted(p.name for p in OUT.glob("*.png")))
