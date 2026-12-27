"""Build report/report.docx from report/report.md.
Markdown used: headings, paragraphs, bullets, tables, bold, `code`, images, '*captions*', '>' notes, and one comment:
<!-- widths: 5 2 2 --> gives the column widths (cm) of the next table.
Usage: python report/build_docx.py            (use --no-notes to drop the '>' notes for the final version)"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
keep_notes = "--no-notes" not in sys.argv
FONT, WIDTH = "Times New Roman", 17.0
BLACK, NOTE = RGBColor(0, 0, 0), RGBColor(0x80, 0x80, 0x80)

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.0)
s.top_margin = s.bottom_margin = Cm(2.0)
s.footer_distance = Cm(1.0)


def set_font(style, size, bold=None, color=None, before=0, after=0, line=None):
    st = doc.styles[style]
    st.font.name, st.font.size = FONT, Pt(size)
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib):
        if "Theme" in a:
            del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    if bold is not None:
        st.font.bold = bold
    if color is not None:
        st.font.color.rgb = color
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
    if line:
        st.paragraph_format.line_spacing = line


set_font("Normal", 11, before=0, after=5, line=1.05)
set_font("List Bullet", 11, before=0, after=3, line=1.05)
set_font("Heading 1", 14, True, BLACK, before=12, after=4)
set_font("Heading 2", 11.5, True, BLACK, before=8, after=3)


def element(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn("w:" + k), str(v))
    return e


def add_runs(par, text, italic=False, color=None, size=None):
    for i, chunk in enumerate(text.split("**")):
        for j, sub in enumerate(chunk.split("`")):
            if not sub:
                continue
            r = par.add_run(sub)
            r.bold = i % 2 == 1
            r.italic = italic
            if j % 2 == 1:
                r.font.name = "Consolas"
                r.font.size = Pt((size or 11) - 1.5)
            elif size:
                r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
    return par


def make_table(n_rows, widths, pad=30):
    t = doc.add_table(rows=n_rows, cols=len(widths))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    pr = t._tbl.tblPr
    borders = element("w:tblBorders")
    for side in ("top", "bottom"):
        borders.append(element(f"w:{side}", val="single", sz=8, space=0, color="000000"))
    pr.append(borders)
    mar = element("w:tblCellMar")
    for side, w in (("top", pad), ("left", 90), ("bottom", pad), ("right", 90)):
        mar.append(element(f"w:{side}", w=w, type="dxa"))
    pr.append(mar)
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
        for row in t.rows:
            row.cells[j].width = Cm(w)
            row.cells[j].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            row.cells[j].paragraphs[0].paragraph_format.space_after = Pt(0)
            row.cells[j].paragraphs[0].paragraph_format.line_spacing = 1.0
    return t


def gap(points):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(points)
    return p


def add_table(lines, widths):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in lines
             if not re.match(r"^\|[\s\-|:]+\|$", r)]
    n = len(cells[0])
    if not widths or len(widths) != n:
        widths = [WIDTH / n] * n
    # columns that hold only short values are centred
    short = [all(len(r[j]) <= 22 and not re.search(r"[a-z]{9}", r[j]) for r in cells[1:]) and j > 0 for j in range(n)]
    t = make_table(len(cells), widths)
    for i, row in enumerate(cells):
        pr = t.rows[i]._tr.get_or_add_trPr()
        pr.append(element("w:cantSplit"))
        if i == 0:
            pr.append(element("w:tblHeader"))
        for j, text in enumerate(row):
            c = t.cell(i, j)
            p = c.paragraphs[0]
            if short[j]:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if i < len(cells) - 1 and len(cells) <= 14:
                p.paragraph_format.keep_with_next = True  # keep a small table on one page
            add_runs(p, text, size=9.5)
            if i == 0:  # a thin line under the header
                b = element("w:tcBorders")
                b.append(element("w:bottom", val="single", sz=4, space=0, color="000000"))
                w = c._tc.get_or_add_tcPr()
                w.insert(1, b)
                for r in p.runs:
                    r.bold = True
    gap(8)


def centred(text, size, bold=False, after=0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text)
    r.font.size, r.bold = Pt(size), bold


def add_page_number():
    p = s.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.font.size = Pt(10)
    code = element("w:instrText")
    code.text = "PAGE"
    for e in (element("w:fldChar", fldCharType="begin"), code, element("w:fldChar", fldCharType="end")):
        r._r.append(e)


lines = (HERE / "report.md").read_text(encoding="utf-8").splitlines()
title = next(ln[2:] for ln in lines if ln.startswith("# "))
doc.core_properties.title, doc.core_properties.author = title, "Khadija Benhamida, Tasnime Boujjou"
add_page_number()
i, in_code, widths = 0, False, None
while i < len(lines):
    ln = lines[i]
    if ln.startswith("```"):
        in_code = not in_code
    elif in_code:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(ln)
        r.font.name, r.font.size = "Consolas", Pt(9)
        p.paragraph_format.left_indent = Cm(0.5)
    elif ln.startswith("<!--"):
        m = re.search(r"widths: ([\d. ]+)", ln)
        widths = [float(x) for x in m[1].split()] if m else None
    elif ln.startswith("|"):
        block = []
        while i < len(lines) and lines[i].startswith("|"):
            block.append(lines[i])
            i += 1
        add_table(block, widths)
        widths = None
        continue
    elif ln.startswith("# "):
        centred(title, 18, bold=True, after=6)
        i += 1
        while not lines[i + 1].startswith("## "):  # authors, course
            if lines[i].strip():
                centred(lines[i], 11.5, after=2)
            i += 1
    elif ln.startswith("## "):
        h = doc.add_heading(ln[3:], level=1)
        h.paragraph_format.page_break_before = ln == "## Appendices"
    elif ln.startswith("### "):
        doc.add_heading(ln[4:], level=2)
    elif m := re.match(r"!\[(.*?)\]\((.*?)\)", ln):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next, p.paragraph_format.space_after = True, Pt(2)
        shape = p.add_run().add_picture(str(HERE / m[2]), width=Cm(WIDTH))
        shape._inline.docPr.set("descr", m[1])
    elif re.fullmatch(r"\*[^*].*\*", ln):  # caption: above a table, below a figure
        p = add_runs(doc.add_paragraph(), ln.strip("*"), italic=True, size=10)
        p.paragraph_format.space_after = Pt(3 if ln.startswith("*Table") else 8)
        p.paragraph_format.keep_with_next = ln.startswith("*Table")
    elif ln.startswith("> "):
        if keep_notes:
            add_runs(doc.add_paragraph(), ln[2:], italic=True, color=NOTE)
    elif ln.startswith("- "):
        add_runs(doc.add_paragraph(style="List Bullet"), ln[2:])
    elif ln.strip() and ln.strip() != "---":
        p = add_runs(doc.add_paragraph(), ln)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.keep_with_next = ln.rstrip().endswith(":") or ln.rstrip().endswith(":**")
    i += 1

out = HERE / "report.docx"
doc.save(out)
print("saved", out)
