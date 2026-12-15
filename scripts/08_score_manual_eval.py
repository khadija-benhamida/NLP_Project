"""Score the blind manual evaluation after both raters filled their sheet.
  python scripts/08_score_manual_eval.py --a outputs/manual_eval_A.csv --b outputs/manual_eval_B.csv
Prints mean score per system and criterion for each rater and combined, and the inter-rater agreement."""
import _path  # noqa: F401
import argparse

import pandas as pd

from dsproj.manual_eval import CRITERIA, agreement, scores_by_system
from dsproj.utils import out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--key", default=str(out_dir() / "manual_eval_key.csv"))
a = ap.parse_args()

sa, sb, key = pd.read_csv(a.a), pd.read_csv(a.b), pd.read_csv(a.key)
ta, tb = scores_by_system(sa, key), scores_by_system(sb, key)
both = ((ta + tb) / 2).round(2)
report = ["## Mean score per system (1-5)", "", "Rater A:", ta.to_string(), "", "Rater B:", tb.to_string(), "",
          "Average of the two raters:", both.to_string(), "", "## Agreement between raters", ""]
for c, v in agreement(sa, sb).items():
    report.append(f"- {c}: n={v['n']}, quadratic-weighted kappa={v['kappa_quadratic']}, exact agreement={v['exact_agreement']}")
text = "\n".join(report)
(out_dir() / "manual_eval_results.md").write_text(text, encoding="utf-8")
print(text)
