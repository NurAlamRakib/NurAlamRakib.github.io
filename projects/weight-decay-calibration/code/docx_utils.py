"""IEEE-style DOCX building helpers (two-column, OMML equations, booktabs tables)."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Iterable, Sequence

import latex2mathml.converter as l2m
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor, Twips
from lxml import etree

_XSL_PATH = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
if not _XSL_PATH.exists():
    _XSL_PATH = Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL")
_TRANS = etree.XSLT(etree.parse(str(_XSL_PATH)))
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

FONT = "Times New Roman"


def _set_run_font(run, size=10, bold=False, italic=False, small_caps=False, color=None, font=FONT):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.small_caps = small_caps
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), font)


def omml(tex: str):
    """Convert a LaTeX fragment to a Word OMML element."""
    mathml = l2m.convert(tex)
    root = etree.fromstring(mathml.encode("utf-8"))
    om = _TRANS(root).getroot()
    # parse_xml on the serialised element; ensure namespace declaration is present
    xml = etree.tostring(om, encoding="unicode")
    return parse_xml(xml)


def set_cell_margins(cell, top=20, bottom=20, left=45, right=45):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for tag, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tcMar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tcMar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def set_cell_border(cell, **kwargs):
    """Set individual cell borders, e.g. top={'val':'single','sz':8,'color':'000000'}."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge in kwargs:
            data = kwargs[edge]
            el = tcBorders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                tcBorders.append(el)
            for key in ("val", "sz", "space", "color"):
                el.set(qn(f"w:{key}"), str(data[key]))


def remove_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = tblPr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblPr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "nil")


def _append_math(paragraph, tex):
    paragraph._p.append(omml(tex))


_TOKEN = re.compile(r"(\$[^$]+\$|\*\*[^*]+\*\*|__[^_]+__)")


def add_rich_text(paragraph, text, size=10, bold=False, italic=False, small_caps=False, color=None, font=FONT):
    """Append text with $math$ and **bold** / __italic__ markup."""
    parts = _TOKEN.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$") and len(part) > 2:
            _append_math(paragraph, part[1:-1])
        elif part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = paragraph.add_run(part[2:-2])
            _set_run_font(r, size=size, bold=True, italic=italic, small_caps=small_caps, color=color, font=font)
        elif part.startswith("__") and part.endswith("__") and len(part) > 4:
            r = paragraph.add_run(part[2:-2])
            _set_run_font(r, size=size, bold=bold, italic=True, small_caps=small_caps, color=color, font=font)
        else:
            r = paragraph.add_run(part)
            _set_run_font(r, size=size, bold=bold, italic=italic, small_caps=small_caps, color=color, font=font)


def new_document(title="", running_head="IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS", hyphenate=True):
    doc = Document()
    if hyphenate:
        settings = doc.settings.element
        anchor = settings.find(qn("w:defaultTabStop"))
        idx = list(settings).index(anchor) if anchor is not None else 0
        auto = OxmlElement("w:autoHyphenation"); auto.set(qn("w:val"), "1")
        zone = OxmlElement("w:hyphenationZone"); zone.set(qn("w:val"), "288")
        settings.insert(idx + 1, auto)
        settings.insert(idx + 2, zone)
    # base style
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(10)
    rPr = st.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT)
    pf = st.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.0
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True

    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.left_margin = Inches(0.62)
    sec.right_margin = Inches(0.62)
    sec.top_margin = Inches(0.78)
    sec.bottom_margin = Inches(0.72)
    sec.header_distance = Inches(0.28)
    sec.footer_distance = Inches(0.35)
    # section 1: one column
    sectPr = sec._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), "1")

    # header
    header = sec.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.text = ""
    hp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hp.paragraph_format.tab_stops.clear_all()
    hp.paragraph_format.tab_stops.add_tab_stop(Inches(7.26), WD_TAB_ALIGNMENT.RIGHT)
    r = hp.add_run(running_head.upper())
    _set_run_font(r, size=8, small_caps=True)
    hp.add_run("\t")
    # PAGE field
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t"); txt.text = "1"
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    rp = hp.add_run()
    _set_run_font(rp, size=8)
    rp._r.append(fld_begin); rp._r.append(instr); rp._r.append(fld_sep); rp._r.append(txt); rp._r.append(fld_end)
    # bottom border line under header? IEEE header has a thin rule? No, typical IEEE has none on first page, but exemplar no rule.
    return doc


def add_title_block(doc, title, author, second_line=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(11)
    p.paragraph_format.line_spacing = 0.98
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    _set_run_font(r, size=23, bold=False)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(1)
    p2.paragraph_format.keep_with_next = True
    r = p2.add_run(author)
    _set_run_font(r, size=11)
    if second_line:
        p3 = doc.add_paragraph()
        p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p3.paragraph_format.space_before = Pt(0)
        p3.paragraph_format.space_after = Pt(4)
        r = p3.add_run(second_line)
        _set_run_font(r, size=9, italic=True)
    # small blank after author
    b = doc.add_paragraph()
    b.paragraph_format.space_before = Pt(0)
    b.paragraph_format.space_after = Pt(0)
    b.paragraph_format.line_spacing = Pt(6)
    return doc


def start_two_columns(doc):
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    sec2.left_margin = Inches(0.62)
    sec2.right_margin = Inches(0.62)
    sec2.top_margin = Inches(0.78)
    sec2.bottom_margin = Inches(0.72)
    sec2.header_distance = Inches(0.28)
    sec2.footer_distance = Inches(0.35)
    sectPr = sec2._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "288")
    cols.set(qn("w:equalWidth"), "1")
    return sec2


def add_abstract(doc, abstract, index_terms, footnote, footnote_spacer_pt=170):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run("Abstract—")
    _set_run_font(r, size=9, bold=True, italic=True)
    add_rich_text(p, abstract, size=9, bold=True)
    p2 = doc.add_paragraph()
    p2.paragraph_format.first_line_indent = Inches(0)
    p2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p2.paragraph_format.space_after = Pt(0)
    r = p2.add_run("Index Terms—")
    _set_run_font(r, size=9, bold=True, italic=True)
    add_rich_text(p2, index_terms, size=9, bold=True)
    # spacer paragraph with exact height before footnote
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = Pt(footnote_spacer_pt)
    sp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    # footnote with a short top rule
    fp = doc.add_paragraph()
    fp.paragraph_format.first_line_indent = Inches(0)
    fp.paragraph_format.left_indent = Inches(0)
    fp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fp.paragraph_format.space_before = Pt(2)
    fp.paragraph_format.space_after = Pt(0)
    fp.paragraph_format.line_spacing = 1.0
    # top border on paragraph
    pPr = fp._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single"); top.set(qn("w:sz"), "4"); top.set(qn("w:space"), "3"); top.set(qn("w:color"), "000000")
    pBdr.append(top)
    pPr.append(pBdr)
    add_rich_text(fp, footnote, size=8)
    # column break to move the Introduction into the right column
    cb = doc.add_paragraph()
    cb.paragraph_format.space_before = Pt(0)
    cb.paragraph_format.space_after = Pt(0)
    cb.paragraph_format.line_spacing = Pt(1)
    cb.add_run().add_break(WD_BREAK.COLUMN)
    return fp


def h1(doc, number, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    label = f"{number}. " if number else ""
    r = p.add_run(label + text)
    _set_run_font(r, size=10, small_caps=True)
    # outline level
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "0"); pPr.append(ol)
    return p


def h2(doc, label, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(f"{label}. {text}" if label else text)
    _set_run_font(r, size=10, italic=True)
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "1"); pPr.append(ol)
    return p


def para(doc, text, indent=True, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=0, space_before=0, keep_with_next=False, left_indent=0.0, first_line=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.left_indent = Inches(left_indent)
    if first_line is not None:
        p.paragraph_format.first_line_indent = Inches(first_line)
    elif indent:
        p.paragraph_format.first_line_indent = Inches(0.14)
    else:
        p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.keep_with_next = keep_with_next
    add_rich_text(p, text, size=size)
    return p


def item(doc, label, text, size=10):
    """Numbered contribution item with hanging indent."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.24)
    p.paragraph_format.first_line_indent = Inches(-0.24)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.24), WD_TAB_ALIGNMENT.LEFT)
    r = p.add_run(f"{label}\t")
    _set_run_font(r, size=size)
    add_rich_text(p, text, size=size)
    return p


def _tab_stops(p, centers=(), rights=()):
    for x in centers:
        p.paragraph_format.tab_stops.add_tab_stop(Inches(x), WD_TAB_ALIGNMENT.CENTER)
    for x in rights:
        p.paragraph_format.tab_stops.add_tab_stop(Inches(x), WD_TAB_ALIGNMENT.RIGHT)


def equation(doc, tex, number=None):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = False
    _tab_stops(p, centers=(1.72,), rights=(3.43,))
    p.add_run("\t")
    _append_math(p, tex)
    if number is not None:
        r = p.add_run(f"\t({number})")
        _set_run_font(r, size=9)
    return p


def figure(doc, image_path, width_in, caption, number):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(image_path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.first_line_indent = Inches(0)
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(7)
    cp.paragraph_format.line_spacing = 1.0
    r = cp.add_run(f"Fig. {number}. ")
    _set_run_font(r, size=8)
    add_rich_text(cp, caption, size=8)
    return cp


def _set_table_fixed_width(table, widths_in, total_in):
    tbl = table._tbl
    tblPr = tbl.tblPr
    tblW = tblPr.first_child_found_in("w:tblW")
    if tblW is None:
        tblW = OxmlElement("w:tblW"); tblPr.append(tblW)
    tblW.set(qn("w:w"), str(int(total_in * 1440))); tblW.set(qn("w:type"), "dxa")
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblPr.append(layout)
    # update grid and cell widths
    grid = tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths_in[i] * 1440)))
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Inches(widths_in[i])
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW"); tcPr.append(tcW)
            tcW.set(qn("w:w"), str(int(widths_in[i] * 1440))); tcW.set(qn("w:type"), "dxa")


def table(doc, number, title, headers, rows, widths_in, font_size=8, first_col_left=True, mid_rules=(), bold_rows=(), total_in=3.42, align_cells=None, caption_gap=3):
    """Insert a booktabs-like table.

    headers: list of header rows (each list of strings; may use $...$).
    rows: list of data rows.
    mid_rules: data row indices AFTER which to draw a 0.5pt rule (e.g. separator).
    align_cells: optional 2D list of 'l'/'c' per data row.
    """
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.first_line_indent = Inches(0)
    cp.paragraph_format.space_before = Pt(7)
    cp.paragraph_format.space_after = Pt(0)
    cp.paragraph_format.line_spacing = 1.0
    cp.paragraph_format.keep_with_next = True
    r = cp.add_run(f"TABLE {number}")
    _set_run_font(r, size=8, small_caps=True)
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.first_line_indent = Inches(0)
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(caption_gap)
    tp.paragraph_format.line_spacing = 1.0
    tp.paragraph_format.keep_with_next = True
    add_rich_text(tp, title, size=8, small_caps=True)
    ncols = len(widths_in)
    nhead = len(headers)
    t = doc.add_table(rows=nhead + len(rows), cols=ncols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    remove_table_borders(t)
    _set_table_fixed_width(t, widths_in, total_in)
    # header cells
    for hi, hrow in enumerate(headers):
        for j, val in enumerate(hrow):
            cell = t.cell(hi, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (j > 0 or not first_col_left) else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Inches(0)
            add_rich_text(p, str(val), size=font_size)
            set_cell_margins(cell, top=12, bottom=12, left=35, right=35)
            if hi == 0:
                set_cell_border(cell, top={"val": "single", "sz": 10, "space": 0, "color": "000000"})
            if hi == nhead - 1:
                set_cell_border(cell, bottom={"val": "single", "sz": 6, "space": 0, "color": "000000"})
    # data cells
    for ri, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(nhead + ri, j)
            cell.text = ""
            p = cell.paragraphs[0]
            a = "l" if j == 0 and first_col_left else "c"
            if align_cells is not None and ri < len(align_cells) and j < len(align_cells[ri]):
                a = align_cells[ri][j]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if a == "l" else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Inches(0)
            add_rich_text(p, str(val), size=font_size, bold=(ri in bold_rows))
            set_cell_margins(cell, top=10, bottom=10, left=35, right=35)
            if ri in bold_rows:
                set_cell_border(cell, top={"val": "single", "sz": 4, "space": 0, "color": "000000"})
            if ri in mid_rules:
                set_cell_border(cell, bottom={"val": "single", "sz": 4, "space": 0, "color": "000000"})
            if ri == len(rows) - 1:
                set_cell_border(cell, bottom={"val": "single", "sz": 10, "space": 0, "color": "000000"})
    # prevent rows from splitting and keep the entire table in one column/page
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit"); trPr.append(cant)
        if ri < len(t.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    # small spacer after
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = Pt(4)
    return t


def reference(doc, number, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.19)
    p.paragraph_format.first_line_indent = Inches(-0.19)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0.6)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.19), WD_TAB_ALIGNMENT.LEFT)
    r = p.add_run(f"[{number}]\t")
    _set_run_font(r, size=8)
    add_rich_text(p, text, size=8)
    return p


def column_break(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(1)
    p.add_run().add_break(WD_BREAK.COLUMN)
    return p


def page_break(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_break(WD_BREAK.PAGE)
    return p
