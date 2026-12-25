"""Fill the manual scores in Word instead of a CSV.

  python scripts/07b_scoring_forms.py make          -> outputs/manual_eval_A.docx and _B.docx (blank forms)
  python scripts/07b_scoring_forms.py read A        -> reads the filled form into outputs/manual_eval_A.csv
The forms show only what is in manual_eval_sheet.csv, so the system names stay hidden."""
import _path  # noqa: F401
import csv
import sys

from docx import Document
from docx.shared import Pt

from dsproj.utils import out_dir

COLS = ["correctness_1to5", "coverage_1to5", "fluency_1to5"]
rows = list(csv.DictReader(open(out_dir() / "manual_eval_sheet.csv", encoding="utf-8")))


def make(rater):
    path = out_dir() / f"manual_eval_{rater}.docx"
    if path.exists():
        print("kept (already exists):", path)
        return
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading(f"Manual evaluation, rater {rater}", level=1)
    doc.add_paragraph("Type a whole number from 1 to 5 in each empty cell. 5 is best, 3 is partly right, 1 is wrong. "
                      "Correctness: is every statement in the dialogue? Coverage: are the main points there? "
                      "Fluency: is it natural English in the third person? Work alone and do not discuss scores.")
    last = None
    for r in rows:
        if r["dialogue_id"] != last:
            last = r["dialogue_id"]
            doc.add_heading(last, level=2)
            doc.add_paragraph(r["dialogue"])
        doc.add_paragraph().add_run(f"Summary {r['candidate']}: {r['summary']}").bold = True
        table = doc.add_table(rows=2, cols=3)
        table.style = "Table Grid"
        for j, name in enumerate(["Correctness", "Coverage", "Fluency"]):
            table.cell(0, j).text = name
    doc.save(path)
    print("saved", path)


def read(rater):
    tables = Document(out_dir() / f"manual_eval_{rater}.docx").tables
    assert len(tables) == len(rows), f"the form has {len(tables)} score tables, expected {len(rows)}"
    bad, out = [], []
    for r, table in zip(rows, tables):
        values = [table.cell(1, j).text.strip() for j in range(3)]
        if any(v not in {"1", "2", "3", "4", "5"} for v in values):
            bad.append(f"{r['dialogue_id']} summary {r['candidate']}: {values}")
        out.append({**r, **dict(zip(COLS, values))})
    if bad:
        sys.exit(f"{len(bad)} summaries have a missing or invalid score, nothing was written:\n" + "\n".join(bad[:20]))
    with open(out_dir() / f"manual_eval_{rater}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} scored summaries written to manual_eval_{rater}.csv")


if __name__ == "__main__":
    if sys.argv[1:] == ["make"]:
        make("A")
        make("B")
    elif len(sys.argv) == 3 and sys.argv[1] == "read" and sys.argv[2] in ("A", "B"):
        read(sys.argv[2])
    else:
        sys.exit(__doc__)
