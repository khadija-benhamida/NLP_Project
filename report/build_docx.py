"""Build report/report.docx from report/report.md (headings, paragraphs, bullets, tables, bold, notes).
Usage: python report/build_docx.py            (use --no-notes to drop the '>' notes for the final version)"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
keep_notes = "--no-notes" not in sys.argv
BLUE = RGBColor(0x1F, 0x4E, 0x79)

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.0)
s.top_margin = s.bottom_margin = Cm(2.0)
normal = doc.styles["Normal"]
normal.font.name = "Arial"
normal.font.size = Pt(10.5)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
for name, size in [("Title", 17), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.bold = "Arial", Pt(size), True
    st.font.color.rgb = BLUE
    st.element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    st.element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")


def add_runs(par, text, italic=False, color=None, size=None):
    for i, chunk in enumerate(re.split(r"\*\*", text)):
        for j, sub in enumerate(re.split(r"`", chunk)):
            if not sub:
                continue
            r = par.add_run(sub)
            r.bold = i % 2 == 1
            r.italic = italic
            r.font.name = "Courier New" if j % 2 == 1 else "Arial"
            if color:
                r.font.color.rgb = color
            if size:
                r.font.size = Pt(size)


def shade(cell, fill):
    pr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)
    pr.append(sh)


def add_table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|[\s\-|:]+\|$", r)]
    t = doc.add_table(rows=len(cells), cols=len(cells[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(cells):
        t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))  # keep a row on one page
        for j, text in enumerate(row):
            c = t.cell(i, j)
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
            add_runs(c.paragraphs[0], text, size=9, color=RGBColor(255, 255, 255) if i == 0 else None)
            if i == 0:
                shade(c, "1F4E79")
                for r in c.paragraphs[0].runs:
                    r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


lines = (HERE / "report.md").read_text(encoding="utf-8").splitlines()
i, in_code = 0, False
while i < len(lines):
    ln = lines[i]
    if ln.startswith("```"):
        in_code = not in_code
    elif in_code:
        p = doc.add_paragraph()
        r = p.add_run(ln)
        r.font.name, r.font.size = "Courier New", Pt(9)
    elif ln.startswith("|"):
        block = []
        while i < len(lines) and lines[i].startswith("|"):
            block.append(lines[i])
            i += 1
        add_table(block)
        continue
    elif ln.startswith("# "):
        doc.add_heading(ln[2:], level=0)
    elif ln.startswith("## "):
        doc.add_heading(ln[3:], level=1)
    elif ln.startswith("### "):
        doc.add_heading(ln[4:], level=2)
    elif ln.startswith("> "):
        if keep_notes:
            add_runs(doc.add_paragraph(), ln[2:], italic=True, color=RGBColor(0x80, 0x60, 0x00), size=9.5)
    elif ln.startswith("- "):
        add_runs(doc.add_paragraph(style="List Bullet"), ln[2:])
    elif ln.strip() == "---":
        pass
    elif ln.strip():
        add_runs(doc.add_paragraph(), ln)
    i += 1

out = HERE / "report.docx"
doc.save(out)
print("saved", out)
