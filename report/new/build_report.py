"""Builds the FYDP report from the DIU template (FYDP Report Template_v2.1.docx) and content.py.

    python build_report.py [pages.json]      pass 1 writes placeholder page numbers; pass 2 reads the page numbers measured from the rendered PDF (see run_build.sh)

Front matter keeps the template's own paragraphs (cover, approval, declaration, acknowledgements, abstract); the table of contents and the lists of figures and tables are regenerated;
chapters 1 to 6 and the references are rebuilt from content.py with the template's paragraph styles (Heading1/3/4, BodyText, Century font).
"""
import copy
import json
import os
import re
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph
from docx.enum.text import WD_ALIGN_PARAGRAPH

import content as C

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = next(p for p in (os.path.join(d, "FYDP Report Template_v2.1.docx") for d in (os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE)))) if os.path.exists(p))
OUT = os.path.join(HERE, "FYDP_Report.docx")
PAGES = json.load(open(sys.argv[1])) if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) else {}

doc = Document(TEMPLATE)
body = doc.element.body
kids = list(body)
FINAL_SECT = body.find(qn("w:sectPr"))


def text_of(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


# ------------------------------------------------------------------------------------------------------------------------ prototypes (copied before anything is removed)
P = {k: copy.deepcopy(kids[i]) for k, i in dict(sect_first=183, sect_plain=236, sect_last=361, ch_label=154, sp1=155, h1=156, sp2=157, body=158, h3=190).items()}
P["h4"] = copy.deepcopy(next(k for k in kids[154:] if k.tag == qn("w:p") and k.find(qn("w:pPr")) is not None and k.find(qn("w:pPr")).find(qn("w:pStyle")) is not None
                              and k.find(qn("w:pPr")).find(qn("w:pStyle")).get(qn("w:val")) == "Heading4"))
P["bul"] = copy.deepcopy(next(k for k in kids[154:] if k.tag == qn("w:p") and text_of(k).startswith("For research-oriented FYDP: use “Methodology”")))
P["cap"] = copy.deepcopy(next(k for k in kids[154:] if k.tag == qn("w:p") and text_of(k).startswith("Table 2.1: Summary")))
P["ref"] = copy.deepcopy(next(k for k in kids[154:] if k.tag == qn("w:p") and text_of(k).startswith("J. Kleinberg")))
P["refs_h1"] = copy.deepcopy(next(k for k in kids[154:] if k.tag == qn("w:p") and text_of(k) == "References"))
refs_start = next(i for i, k in enumerate(kids) if k.tag == qn("w:p") and text_of(k) == "References" and i > 300)


def set_text(par, text, first_rpr_from=0):
    """Replace the text of a template paragraph, keeping the paragraph properties and the first run's character formatting."""
    runs = par.findall(qn("w:r"))
    if not runs:
        return
    keep = runs[first_rpr_from]
    for child in list(par):
        if child.tag != qn("w:pPr") and child is not keep:
            par.remove(child)
    for t in keep.findall(qn("w:t")):
        keep.remove(t)
    for extra in keep.findall(qn("w:tab")) + keep.findall(qn("w:br")):
        keep.remove(extra)
    t = OxmlElement("w:t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    keep.append(t)


# ------------------------------------------------------------------------------------------------------------------------ front matter
NAME, SID = C.NAME, "0242310005101419"
TITLE = "Source-Grounded, Corrective Retrieval-Augmented, Domain-Specific Fine-Tuned LLM for Bangla Academic and Technical Writing"
SUP, DESIG = "Dr. S. M. Aminul Haque", "Professor & Associate Head"
COSUP, CODESIG = "Dr. Naznin Sultana", "Associate Professor"
EDITS = {
    0: "Source-Grounded, Corrective Retrieval-Augmented,", 1: "Domain-Specific Fine-Tuned LLM for", 4: NAME, 5: f"ID: {SID}",
    16: SUP, 17: DESIG, 23: COSUP, 24: CODESIG, 32: "November 2026",
    37: f"This project titled “{TITLE}”, submitted by {NAME} (ID: {SID}) to the Department of Computer Science and Engineering, Daffodil International University, has been accepted as satisfactory for the partial fulfillment of the requirements for the degree of B.Sc. in Computer Science and Engineering and approved as to its style and contents. The final presentation/defense was held on [DD Month YYYY].",
    78: f"We hereby declare that this project has been done by us under the supervision of {SUP}, {DESIG}, Department of Computer Science and Engineering, Daffodil International University. We also declare that neither this project nor any part of this project has been submitted elsewhere for the award of any degree or diploma.",
    84: SUP, 85: DESIG, 93: COSUP, 94: CODESIG, 101: NAME, 102: f"Student ID: {SID}",
    120: f"We are grateful and wish our profound indebtedness to {SUP}, {DESIG}, Department of Computer Science and Engineering, Daffodil International University, Dhaka, Bangladesh. Deep knowledge and keen interest of our supervisor in the field of natural language processing and machine learning to carry out this project. His endless patience, scholarly guidance, continual encouragement, constant and energetic supervision, constructive criticism, valuable advice, reading many inferior drafts, and correcting them at all stages have made it possible to complete this project. We are also grateful to our co-supervisor, {COSUP}, {CODESIG}, Department of Computer Science and Engineering, Daffodil International University, for guidance and suggestions during the project.",
    134: C.ABSTRACT,
}
for i, txt in EDITS.items():
    set_text(kids[i], txt)
set_text(kids[134], C.ABSTRACT)
third = copy.deepcopy(kids[1]); set_text(third, "Bangla Academic and Technical Writing"); kids[1].addnext(third)
for blk in (7, 8) + tuple(range(107, 112)):                   # one student: no second member on the cover or in the declaration
    el = kids[blk]
    if el.getparent() is not None:
        body.remove(el)
for el in (kids[0], kids[1], third):                          # a long title must fit the cover page: 15 pt instead of the sample's 20.5 pt
    for rpr in el.iter(qn("w:rPr")):
        for tag in ("w:w", "w:spacing"):
            for e in rpr.findall(qn(tag)):
                rpr.remove(e)
        for e in rpr.findall(qn("w:sz")):
            e.set(qn("w:val"), "30")
    sp = el.find(qn("w:pPr")).find(qn("w:spacing"))
    if sp is not None and sp.get(qn("w:line")):
        sp.set(qn("w:line"), "420")
# the abstract paragraph of the template is justified body text; keep it, but 100 to 300 words is the rule, so report the count
ABSTRACT_WORDS = len(C.ABSTRACT.split())

# ------------------------------------------------------------------------------------------------------------------------ remove the sample body (chapter 1 .. references)
front_toc_title, front_toc_blank = kids[136], kids[137]
for k in kids[154:-1]:
    body.remove(k)
anchor = FINAL_SECT                                   # everything new is inserted before the final section properties


def add(el):
    anchor.addprevious(el)
    return el



PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc",
             "textDirection", "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]
TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook"]


def put(parent, el, order):
    """Insert `el` into `parent` at the position the OOXML schema requires (python-docx append order breaks strict validation)."""
    name = el.tag.split("}")[1]
    for old in parent.findall(el.tag):
        parent.remove(old)
    rank = order.index(name)
    for i, child in enumerate(list(parent)):
        cn = child.tag.split("}")[1]
        if cn in order and order.index(cn) > rank:
            parent.insert(i, el)
            return el
    parent.append(el)
    return el

# ------------------------------------------------------------------------------------------------------------------------ run / paragraph builders
BN = re.compile(r"[ঀ-৿]")


def make_run(text, bold=False, italic=False, size=None):
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    f = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi"):
        f.set(qn(a), "Century")
    f.set(qn("w:cs"), "Nirmala UI")
    rpr.append(f)
    if bold:
        rpr.append(OxmlElement("w:b"))
    if italic:
        rpr.append(OxmlElement("w:i"))
    if size:
        for tag in ("w:sz", "w:szCs"):
            s = OxmlElement(tag)
            s.set(qn("w:val"), str(int(size * 2)))
            rpr.append(s)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r.append(t)
    return r


def fill(par, text, bold=False, size=None, italic=False):
    for child in list(par):
        if child.tag != qn("w:pPr"):
            par.remove(child)
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if seg:
            par.append(make_run(seg, bold=bold or i % 2 == 1, italic=italic, size=size))
    return par


def spacing(par, before=None, after=None, line=None):
    ppr = par.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        par.insert(0, ppr)
    sp = ppr.find(qn("w:spacing"))
    if sp is None:
        sp = put(ppr, OxmlElement("w:spacing"), PPR_ORDER)
    for k, v in (("w:before", before), ("w:after", after), ("w:line", line)):
        if v is not None:
            sp.set(qn(k), str(v))
    if line is not None:
        sp.set(qn("w:lineRule"), "auto")


def keep_next(par):
    ppr = par.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        par.insert(0, ppr)
    if ppr.find(qn("w:keepNext")) is None:
        put(ppr, OxmlElement("w:keepNext"), PPR_ORDER)


def clone(key):
    el = copy.deepcopy(P[key])
    for bm in list(el.iter(qn("w:bookmarkStart"))) + list(el.iter(qn("w:bookmarkEnd"))):    # a cloned bookmark would repeat its id
        bm.getparent().remove(bm)
    return el


# ------------------------------------------------------------------------------------------------------------------------ numbering pass (labels for figures, tables and headings)
labels, headings, figs, tabs = {}, [], [], []
ch = h3 = h4 = fn = tn = 0
app = 0
for b in list(C.BLOCKS) + list(C.APPENDIX):
    if b[0] == "app":
        app += 1; ch = chr(64 + app); fn = tn = 0
        headings.append((3, f"App-{ch}", b[1]))
    elif b[0] == "ch":
        ch += 1; h3 = h4 = fn = tn = 0
        headings.append((0, f"{ch}", b[1]))
    elif b[0] == "h3":
        h3 += 1; h4 = 0
        headings.append((1, f"{ch}.{h3}", b[1]))
    elif b[0] == "h4":
        h4 += 1
        headings.append((2, f"{ch}.{h3}.{h4}", b[1]))
    elif b[0] == "fig":
        fn += 1; labels[f"F:{b[1]}"] = f"Figure {ch}.{fn}"; figs.append((f"Figure {ch}.{fn}", b[4]))
    elif b[0] == "tab":
        tn += 1; labels[f"T:{b[1]}"] = f"Table {ch}.{tn}"; tabs.append((f"Table {ch}.{tn}", b[2]))


def refs(text):
    return re.sub(r"\[\[([TF]:\w+)\]\]", lambda m: labels[m.group(1)], text)


# ------------------------------------------------------------------------------------------------------------------------ tables and figures
def set_cell(cell, text, width, bold=False, size=8.5, align="left", fill_color=None):
    tcpr = cell._tc.get_or_add_tcPr()
    for old in tcpr.findall(qn("w:tcW")):
        tcpr.remove(old)
    w = OxmlElement("w:tcW"); w.set(qn("w:w"), str(width)); w.set(qn("w:type"), "dxa"); tcpr.insert(0, w)
    if fill_color:
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill_color); tcpr.append(shd)
    va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center" if bold else "top"); tcpr.append(va)
    par = cell.paragraphs[0]._p
    for child in list(par):
        if child.tag != qn("w:pPr"):
            par.remove(child)
    ppr = par.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr"); par.insert(0, ppr)
    ps = OxmlElement("w:pStyle"); ps.set(qn("w:val"), "TableParagraph"); put(ppr, ps, PPR_ORDER)
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center" if align == "center" else "left"); put(ppr, jc, PPR_ORDER)
    ind = OxmlElement("w:ind"); ind.set(qn("w:left"), "60"); ind.set(qn("w:right"), "60"); put(ppr, ind, PPR_ORDER)
    sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), "30"); sp.set(qn("w:after"), "30"); put(ppr, sp, PPR_ORDER)
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if seg:
            par.append(make_run(seg, bold=bold or i % 2 == 1, size=size))


def add_table(caption_label, caption, headers, rows, widths, size):
    cap = clone("cap"); fill(cap, f"{caption_label}: {caption}", size=10); keep_next(cap); spacing(cap, before=160, after=80); add(cap)
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = doc.styles["Table Grid"]
    t.autofit = False
    tblpr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); put(tblpr, lay, TBLPR_ORDER)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        m = OxmlElement(f"w:{side}"); m.set(qn("w:w"), "40"); m.set(qn("w:type"), "dxa"); mar.append(m)
    put(tblpr, mar, TBLPR_ORDER)
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); put(tblpr, jc, TBLPR_ORDER)
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))
    for ci, (h, w) in enumerate(zip(headers, widths)):
        set_cell(t.rows[0].cells[ci], h, w, bold=True, size=size, align="center", fill_color="D9E2F3")
    trpr = t.rows[0]._tr.get_or_add_trPr(); trpr.append(OxmlElement("w:tblHeader"))
    for ri, row in enumerate(rows, start=1):
        trpr = t.rows[ri]._tr.get_or_add_trPr(); trpr.append(OxmlElement("w:cantSplit"))
        for ci, (v, w) in enumerate(zip(row, widths)):
            set_cell(t.rows[ri].cells[ci], refs(v), w, size=size, align="center" if (len(v) <= 8 and 0 < ci) else "left")
    for ri in range(len(rows)):                                     # keep every row with the next one, so a table is never broken across pages (all rows but the last)
        for cell in t.rows[ri].cells:
            keep_next(cell.paragraphs[0]._p)
    tbl_el = t._tbl
    anchor.addprevious(tbl_el)                                      # python-docx appended it already before sectPr; keep order explicit
    gap = clone("body"); spacing(gap, before=0, after=60); fill(gap, ""); add(gap)


def add_figure(label, fname, width_in, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    p.add_run().add_picture(os.path.join(HERE, "figures", fname), width=Inches(width_in))
    cap = clone("cap"); fill(cap, f"{label}: {caption}", size=10); spacing(cap, before=40, after=140); add(cap)


def numbered_heading(key, num, title, tab_pos):
    h = clone(key)
    ppr = h.find(qn("w:pPr"))
    for e in ppr.findall(qn("w:numPr")):                          # the template numbers each chapter with its own list; the numbers are written out here instead
        ppr.remove(e)
    for e in ppr.findall(qn("w:tabs")):
        ppr.remove(e)
    tabs = OxmlElement("w:tabs"); tb = OxmlElement("w:tab"); tb.set(qn("w:val"), "left"); tb.set(qn("w:pos"), str(tab_pos)); tabs.append(tb)
    put(ppr, tabs, PPR_ORDER)
    if tab_pos > 1000:                                          # a long number (3.2.10) needs a wider hanging indent
        ind = put(ppr, OxmlElement("w:ind"), PPR_ORDER); ind.set(qn("w:left"), str(tab_pos)); ind.set(qn("w:hanging"), str(tab_pos - 99))
    run0 = h.find(qn("w:r"))
    rpr = copy.deepcopy(run0.find(qn("w:rPr")))
    for child in list(h):
        if child.tag != qn("w:pPr"):
            h.remove(child)
    for piece in (num, None, title):
        r = OxmlElement("w:r"); r.append(copy.deepcopy(rpr))
        if piece is None:
            r.append(OxmlElement("w:tab"))
        else:
            t = OxmlElement("w:t"); t.text = piece; t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(t)
        h.append(r)
    keep_next(h)                                                # a heading never stays alone at the bottom of a page
    return h


# ------------------------------------------------------------------------------------------------------------------------ build chapters
ch = fn = tn = n3 = n4 = 0
first_chapter = True
APP = [0]


def emit(b):
    global ch, fn, tn, n3, n4, first_chapter
    kind = b[0]
    if kind == "app":
        APP[0] += 1
        ch, fn, tn = chr(64 + APP[0]), 0, 0
        h = clone("refs_h1"); set_text(h, b[1])
        ppr = h.find(qn("w:pPr"))
        pb = OxmlElement("w:pageBreakBefore"); put(ppr, pb, PPR_ORDER)
        add(h); add(clone("sp1"))
    elif kind == "code":
        p = clone("body")
        for run in list(p):
            if run.tag != qn("w:pPr"):
                p.remove(run)
        ppr = p.find(qn("w:pPr"))
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F2F2"); put(ppr, shd, PPR_ORDER)
        jc = ppr.find(qn("w:jc"))
        if jc is not None:
            jc.set(qn("w:val"), "left")
        spacing(p, before=40, after=100, line=250)
        lines = b[1].split("\n")
        for li, line in enumerate(lines):
            r = make_run(line, size=8.5)
            f = r.find(qn("w:rPr")).find(qn("w:rFonts"))
            f.set(qn("w:ascii"), "Courier New"); f.set(qn("w:hAnsi"), "Courier New")
            p.append(r)
            if li < len(lines) - 1:
                br = OxmlElement("w:r"); br.append(OxmlElement("w:br")); p.append(br)
        add(p)
    elif kind == "ch":
        if not first_chapter:
            add(clone("sect_first" if ch == 1 else "sect_plain"))        # ends the previous chapter's section (chapter 1's section carries the arabic page numbering that starts at 1)
        first_chapter = False
        ch += 1; fn = tn = n3 = n4 = 0
        lab = clone("ch_label")
        runs = lab.findall(qn("w:r"))
        runs[-1].find(qn("w:t")).text = str(ch)
        add(lab); add(clone("sp1"))
        h = clone("h1"); set_text(h, b[1]); add(h); add(clone("sp2"))
    elif kind == "h3":
        n3 += 1; n4 = 0; add(numbered_heading("h3", f"{ch}.{n3}", b[1], 836))
    elif kind == "h4":
        n4 += 1; add(numbered_heading("h4", f"{ch}.{n3}.{n4}", b[1], 1100))
    elif kind == "p":
        p = clone("body"); fill(p, refs(b[1])); spacing(p, before=0, after=110, line=288); add(p)
    elif kind == "bul":
        for item in b[1]:
            p = clone("bul"); fill(p, refs(item)); spacing(p, before=0, after=60); add(p)
    elif kind == "num":
        for i, item in enumerate(b[1], 1):
            p = clone("body"); fill(p, f"({i})  " + refs(item))
            ppr = p.find(qn("w:pPr")); ind = ppr.find(qn("w:ind"))
            if ind is None:
                ind = OxmlElement("w:ind"); ppr.append(ind)
            ind.set(qn("w:left"), "560"); ind.set(qn("w:hanging"), "460"); spacing(p, before=0, after=60, line=288); add(p)
    elif kind == "fig":
        fn += 1; add_figure(f"Figure {ch}.{fn}", b[2], b[3], b[4])
    elif kind == "tab":
        tn += 1; add_table(f"Table {ch}.{tn}", b[2], b[3], b[4], b[5], b[6])
for blk in C.BLOCKS:
    emit(blk)
add(clone("sect_last"))
h = clone("refs_h1"); add(h)
for i, r in enumerate(C.REFERENCES):
    p = clone("ref"); fill(p, r, size=10); add(p)
for blk in C.APPENDIX:
    emit(blk)

# ------------------------------------------------------------------------------------------------------------------------ table of contents, list of figures, list of tables
def entry(text, page, level=0, bold=False, size=11, before=40):
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs"); tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "right"); tab.set(qn("w:leader"), "dot" if level else "none"); tab.set(qn("w:pos"), "8500"); tabs.append(tab); ppr.append(tabs)
    sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), str(before)); sp.set(qn("w:after"), "20"); ppr.append(sp)
    ind = OxmlElement("w:ind"); ind.set(qn("w:left"), str({0: 100, 1: 400, 2: 800}[level])); ind.set(qn("w:right"), "100"); ppr.append(ind)
    p.append(ppr)
    p.append(make_run(text, bold=bold, size=size))
    r = OxmlElement("w:r"); r.append(OxmlElement("w:tab")); p.append(r)
    p.append(make_run(str(page), bold=bold, size=size))
    return p


def page_of(key, default="0"):
    return PAGES.get(key, default)


toc = [("Approval", "i", True), ("Declaration", "ii", True), ("Acknowledgements", "iii", True), ("Abstract", "iv", True), ("List of Figures", PAGES.get("front:List of Figures", "vii"), True), ("List of Tables", PAGES.get("front:List of Tables", "viii"), True)]
elems = [entry(t, pg, level=0, bold=True, before=140) for t, pg, _ in toc]
refs_done = False
for lvl, num, title in headings:
    if lvl == 3:
        if not refs_done:
            elems.append(entry("References", page_of("h:References"), level=0, bold=True, before=140)); refs_done = True
        elems.append(entry(title, page_of(f"h:{num}"), level=0, bold=True, before=140))
    elif lvl == 0:
        elems.append(entry(f"{num}   {title}", page_of(f"h:{num}"), level=0, bold=True, before=140))
    else:
        elems.append(entry(f"{num}   {title}", page_of(f"h:{num}"), level=lvl, size=10.5 if lvl == 1 else 10, before=20))
if not refs_done:
    elems.append(entry("References", page_of("h:References"), level=0, bold=True, before=140))
# replace the template's table of contents (the entry paragraph and the structured document tag that holds the other entries)
for k in (kids[138], kids[140]):
    if k.getparent() is not None:
        body.remove(k)
cursor = front_toc_blank
for e in elems:
    cursor.addnext(e); cursor = e

lof_title = next(k for k in kids if k.getparent() is not None and k.tag == qn("w:p") and text_of(k) == "List of Figures")
lof_end = kids[144]                                           # carries the section break: keep it but empty it
for r in list(lof_end):
    if r.tag != qn("w:pPr"):
        lof_end.remove(r)
cur = kids[143]
def short(cap):
    cap = re.split(r" \(| with 95| for each", cap.rstrip("."))[0]
    return cap if len(cap) <= 80 else cap[:77].rsplit(" ", 1)[0] + "…"


for label, cap in figs:
    e = entry(f"{label}  {short(cap)}", page_of(f"f:{label}"), level=1, size=10, before=60); cur.addnext(e); cur = e
lot_after = kids[145]
for k in kids[146:153]:
    if k.getparent() is not None:
        body.remove(k)
cur = lot_after
for label, cap in tabs:
    e = entry(f"{label}  {short(cap)}", page_of(f"t:{label}"), level=1, size=10, before=45); cur.addnext(e); cur = e      # 45 instead of 60 twips: 45 tables must still fit on the one page of the list

doc.core_properties.title = TITLE
doc.core_properties.author = "Final Year Design Project, Daffodil International University"
doc.save(OUT)
json.dump(dict(headings=headings, figs=figs, tabs=tabs, abstract_words=ABSTRACT_WORDS), open(os.path.join(HERE, "data", "structure.json"), "w"), ensure_ascii=False, indent=1)
print("saved", OUT, "| headings", len(headings), "figures", len(figs), "tables", len(tabs), "| abstract words", ABSTRACT_WORDS)
