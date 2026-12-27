"""Create the blind calibration packet using the local project and Excel environments."""
import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/part_b/calibration"
BOOK = OUT / "polarity_train_50.xlsx"
MANIFEST = OUT / "sample.json"
SEED = 42
QUOTAS = {"1-5": 12, "6-10": 20, "11+": 18}


def sample():
    import _path
    from dsproj.development import load_development
    from dsproj.part_b_data import fingerprint, normalized

    items = load_development()
    rng = random.Random(SEED)
    groups = {k: [] for k in QUOTAS}
    for item in sorted(items, key=lambda x: x["id"]):
        n = len(item["turns"])
        groups["1-5" if n <= 5 else "6-10" if n <= 10 else "11+"].append(item)
    selected, seen = [], set()
    for band, group in groups.items():
        rng.shuffle(group)
        remaining = QUOTAS[band]
        for item in group:
            key = normalized(item["dialogue"])
            if key in seen:
                continue
            seen.add(key)
            selected.append(dict(id=item["id"], band=band, turns=item["turns"]))
            remaining -= 1
            if remaining == 0:
                break
        assert remaining == 0
    rng.shuffle(selected)
    assert len({i["id"] for i in selected}) == len(seen) == 50
    assert all(i["id"].startswith("train_") and i["turns"] for i in selected)
    return dict(seed=SEED, split="filtered_train", python=sys.version.split()[0],
                fingerprint=fingerprint(items), quotas=QUOTAS,
                population={k:len(v) for k,v in groups.items()}, rows=selected)


def build():
    import openpyxl as xl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    OUT.mkdir(exist_ok=True, parents=True)
    if BOOK.exists() or MANIFEST.exists():
        raise FileExistsError("Refusing to overwrite an existing annotation packet.")
    data = json.loads(subprocess.check_output(
        [ROOT / ".venv/Scripts/python.exe", __file__, "--sample"], cwd=ROOT))
    wb = xl.Workbook()
    sheet = wb.active
    sheet.title = "Annotate"
    guide = wb.create_sheet("Guide")
    navy, teal, ink = "16324B", "12675E", "153349"

    def paint(cell, bg, fg=ink, bold=False):
        cell.fill = PatternFill("solid", fgColor=bg)
        cell.font = Font(name="Calibri", size=11, bold=bold, color=fg)
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for ws in wb:
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 85
    for col, width in zip("ABCDEF", (17, 76, 17, 38, 13, 24)):
        sheet.column_dimensions[col].width = width
    sheet.append(["Turn", "Read the dialogue, then complete the shaded row below it. See Guide for rules.",
                  "Label", "Evidence / neutral rationale", "Uncertain?", "Notes"])
    for c in sheet[1]:
        paint(c, navy, "FFFFFF", True)
    sheet.row_dimensions[1].height = 38
    sheet.freeze_panes = "C2"
    for col, choices in (("C","positive,negative,neutral,mixed"), ("E","yes,no")):
        rule = DataValidation(type="list", formula1=f'"{choices}"', allow_blank=True)
        rule.showErrorMessage = True
        rule.error = "Select a value from the list."
        sheet.add_data_validation(rule)
    rows = data.pop("rows")
    data["openpyxl"] = xl.__version__
    data["sample"] = []
    for seq, item in enumerate(rows, 1):
        sheet.append([f"{seq:02} / 50",item["id"],f'{len(item["turns"])} turns',"","",""])
        for c in sheet[sheet.max_row]:
            paint(c, teal, "FFFFFF", True)
        sheet.row_dimensions[sheet.max_row].height = 25
        for num, (speaker, text) in enumerate(item["turns"], 1):
            sheet.append([f"{num}  {speaker}", text])
            row = sheet.max_row
            sheet.cell(row,2).data_type = "s"
            for c in sheet[row]:
                paint(c, "EFF5F9" if num % 2 else "FFFFFF")
            sheet.row_dimensions[row].height = max(31, 19*len(textwrap.wrap(text, 60))+10)
        sheet.append([item["id"], "Choose one label. Give the turn, speaker, target, quote and sign, or explain a neutral label."])
        row = sheet.max_row
        sheet.row_dimensions[row].height = 95
        for c in sheet[row]:
            paint(c, "FFF2CB" if c.column >= 3 else "DCE9F2", bold=c.column==1)
        for col, rule in zip("CE", sheet.data_validations.dataValidation):
            rule.add(f"{col}{row}")
        data["sample"].append(dict(id=item["id"], band=item["band"], turns=len(item["turns"]), excel_row=row))
    guide.column_dimensions["A"].width = 110
    instructions = (ROOT / "ANNOTATIONpartB.md").read_text(encoding="utf-8-sig").split("## Future evaluation")[0]
    for line in ["# Training calibration | 50 dialogues", "Use the yellow cells in Annotate. Choose a label and provide evidence. Flag uncertainty in column E. Notes are optional. Save a separate completed copy."] + instructions.splitlines():
        if not line.strip() or line.startswith("|---"):
            continue
        guide.append([line.lstrip("# ").strip("|")])
        r = guide.max_row
        title = line.startswith("#")
        paint(guide.cell(r,1), navy if title else "EFF5F9", "FFFFFF" if title else ink, title)
        guide.row_dimensions[r].height = 18*len(textwrap.wrap(line,90))+16
    with BOOK.open("xb") as f:
        wb.save(f)
    saved = xl.load_workbook(BOOK)
    assert saved.sheetnames == ["Annotate","Guide"]
    ws = saved.active
    for item, meta in zip(rows, data["sample"]):
        r = meta["excel_row"]
        assert ws.cell(r,1).value == item["id"]
        assert all(ws.cell(r,c).value is None for c in range(3,7))
        assert all(f"{col}{r}" in rule for col,rule in zip("CE",ws.data_validations.dataValidation))
        for j, (speaker,text) in enumerate(item["turns"],1):
            line = r - meta["turns"] + j - 1
            assert ws.cell(line,2).value == text and ws.cell(line,1).value == f"{j}  {speaker}"
    assert all(d.height <= 409 for d in ws.row_dimensions.values())
    with MANIFEST.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("Verified", len(rows), "blank responses,", sum(len(i["turns"]) for i in rows), "turns")


if __name__ == "__main__":
    if "--sample" in sys.argv:
        print(json.dumps(sample()))
    else:
        build()
