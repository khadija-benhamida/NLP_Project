"""Build report/report.docx from report/report.md.
Markdown used: headings, paragraphs, bullets, tables, bold, `code`, images, '*captions*', '>' notes, and two comments:
<!-- widths: 5 2 2 --> gives the column widths (cm) of the next table, <!-- tiles --> shows it as large numbers.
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
FONT, WIDTH = "Calibri", 17.0
NAVY, SOFT = RGBColor(0x1B, 0x36, 0x5D), RGBColor(0x59, 0x5F, 0x69)
WHITE, NOTE = RGBColor(255, 255, 255), RGBColor(0x7A, 0x5C, 0x00)
TINT = {"Classical system": "FFF1E8", "Flan-T5-base, fine-tuned (final system)": "E6F0FC"}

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
set_font("Heading 1", 15, True, NAVY, before=13, after=5)
set_font("Heading 2", 12, True, NAVY, before=9, after=3)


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


def shade(cell, fill):
    cell._tc.get_or_add_tcPr().append(element("w:shd", val="clear", color="auto", fill=fill))


def make_table(n_rows, widths, line="D5D9E0", pad=50):
    t = doc.add_table(rows=n_rows, cols=len(widths))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    pr = t._tbl.tblPr
    borders = element("w:tblBorders")
    if line:
        for side in ("top", "bottom", "insideH"):
            borders.append(element(f"w:{side}", val="single", sz=4, space=0, color=line))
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


def add_table(lines, widths, tiles):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in lines
             if not re.match(r"^\|[\s\-|:]+\|$", r)]
    n = len(cells[0])
    if not widths or len(widths) != n:
        widths = [WIDTH / n] * n
    if tiles:
        t = make_table(2, widths, line=None, pad=40)
        for j in range(n):
            for i, (size, color) in enumerate(((24, NAVY), (10.5, SOFT))):
                c = t.cell(i, j)
                shade(c, "F1F4F9")
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = c.paragraphs[0].add_run(cells[i][j])
                r.font.size, r.font.color.rgb, r.bold = Pt(size), color, i == 0
        return gap(4)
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
            add_runs(p, text, size=9.5, color=WHITE if i == 0 else None)
            fill = "1B365D" if i == 0 else TINT.get(row[0].replace("*", "")) if row[0].startswith("**") else None
            if fill:
                shade(c, fill)
            if i == 0:
                for r in p.runs:
                    r.bold = True
    gap(8)


def add_title(title, line):
    t = make_table(1, [WIDTH], line=None, pad=170)
    c = t.cell(0, 0)
    shade(c, "1B365D")
    r = c.paragraphs[0].add_run(title)
    r.font.size, r.bold, r.font.color.rgb = Pt(23), True, WHITE
    for k, text in enumerate(re.split(r"(?<=\.)\s+(?=Team:)", line)):
        p = c.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(4 if k == 0 else 1), Pt(0)
        add_runs(p, text, size=11, color=RGBColor(0xDD, 0xE6, 0xF2))
    gap(8)


def add_note(text):
    t = make_table(1, [WIDTH], line=None, pad=90)
    shade(t.cell(0, 0), "FFF8E1")
    add_runs(t.cell(0, 0).paragraphs[0], text, italic=True, color=NOTE, size=10)
    gap(6)


def add_footer(text):
    p = s.footer.paragraphs[0]
    p.add_run(text + "\t\t")  # the footer style has a centre and a right tab
    r = p.add_run()
    for kind, code in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            r._r.append(element("w:fldChar", fldCharType=kind))
        else:
            e = element("w:instrText")
            e.text = code
            r._r.append(e)
    for r in p.runs:
        r.font.size, r.font.color.rgb = Pt(9), SOFT


lines = (HERE / "report.md").read_text(encoding="utf-8").splitlines()
title = next(ln[2:] for ln in lines if ln.startswith("# "))
doc.core_properties.title, doc.core_properties.author = title, "Khadija Benhamida, Tasnime Boujjou"
add_footer(title)
i, in_code, widths, tiles = 0, False, None, False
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
        widths, tiles = ([float(x) for x in m[1].split()] if m else None), "tiles" in ln
    elif ln.startswith("|"):
        block = []
        while i < len(lines) and lines[i].startswith("|"):
            block.append(lines[i])
            i += 1
        add_table(block, widths, tiles)
        widths, tiles = None, False
        continue
    elif ln.startswith("# "):
        i += 1
        while not lines[i].strip():
            i += 1
        add_title(title, lines[i])
    elif ln.startswith("## "):
        h = doc.add_heading(ln[3:], level=1)
        h.paragraph_format.page_break_before = ln == "## Appendices"
        h._p.get_or_add_pPr().append(element("w:pBdr"))
        h._p.pPr.find(qn("w:pBdr")).append(element("w:bottom", val="single", sz=6, space=2, color="F47230"))
        # the schema wants the border before the spacing
        bdr, sp = h._p.pPr.find(qn("w:pBdr")), h._p.pPr.find(qn("w:spacing"))
        if sp is not None:
            sp.addprevious(bdr)
    elif ln.startswith("### "):
        doc.add_heading(ln[4:], level=2)
    elif m := re.match(r"!\[(.*?)\]\((.*?)\)", ln):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next, p.paragraph_format.space_after = True, Pt(2)
        shape = p.add_run().add_picture(str(HERE / m[2]), width=Cm(WIDTH))
        shape._inline.docPr.set("descr", m[1])
    elif re.fullmatch(r"\*[^*].*\*", ln):  # caption: above a table, below a figure
        p = add_runs(doc.add_paragraph(), ln.strip("*"), color=SOFT, size=9.5)
        p.paragraph_format.space_after = Pt(3 if ln.startswith("*Table") else 8)
        p.paragraph_format.keep_with_next = ln.startswith("*Table")
    elif ln.startswith("> "):
        if keep_notes:
            add_note(ln[2:])
    elif ln.startswith("- "):
        add_runs(doc.add_paragraph(style="List Bullet"), ln[2:])
    elif ln.strip() and ln.strip() != "---":
        p = add_runs(doc.add_paragraph(), ln)
        p.paragraph_format.keep_with_next = ln.rstrip().endswith(":") or ln.rstrip().endswith(":**")
    i += 1

out = HERE / "report.docx"
doc.save(out)
print("saved", out)
