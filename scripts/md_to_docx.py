"""Convert docs/PROJECT_DOCUMENTATION.md to a Word file (issue #22).

A small converter for the Markdown subset used in that document: headings, paragraphs,
bullet and numbered lists (one nested level), tables, images, code blocks, block quotes,
bold / italic / inline code, and <!-- pagebreak -->.

Run:  python scripts/md_to_docx.py
Writes docs/MetalVision_Project_Documentation.docx
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "PROJECT_DOCUMENTATION.md"
OUT = ROOT / "docs" / "MetalVision_Project_Documentation.docx"

INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|(?<![*\w])\*[^*\s][^*]*\*(?!\w))")


def add_runs(par, text: str, size: float | None = None) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt((size or 11) - 1)
            continue
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        if size:
            run.font.size = Pt(size)


def shade(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    ncols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, row in enumerate(rows):
        for c in range(ncols):
            cell = table.cell(r, c)
            cell.text = ""
            par = cell.paragraphs[0]
            add_runs(par, row[c] if c < len(row) else "", size=9)
            par.paragraph_format.space_after = Pt(0)
            if r == 0:
                for run in par.runs:
                    run.bold = True
                shade(cell, "DDE6F0")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i, first_h1 = 0, True
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue
        if stripped == "<!-- pagebreak -->":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            i += 1
            continue
        if stripped.startswith("```"):  # code block
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            par = doc.add_paragraph()
            run = par.add_run("\n".join(code))
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            par.paragraph_format.left_indent = Cm(0.5)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", stripped)
        if m:
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and first_h1:
                p = doc.add_paragraph(style="Title")
                add_runs(p, text)
                first_h1 = False
            else:
                doc.add_heading(text, level=min(level, 3) if level > 1 else 1)
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", stripped)
        if m:
            caption, rel = m.group(1), m.group(2)
            path = (SRC.parent / rel).resolve()
            if path.exists():
                doc.add_picture(str(path), width=Cm(15.5 if "app_" not in rel else 14))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cap.add_run("Figure: " + caption)
                r.italic = True
                r.font.size = Pt(9)
                r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            else:
                raise FileNotFoundError(f"image not found: {path}")
            i += 1
            continue
        if stripped.startswith("|"):  # table
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not re.match(r"^\|[\s:|-]+\|$", lines[i].strip()):
                    rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows)
            continue
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            add_runs(p, stripped.lstrip("> ").strip())
            p.paragraph_format.left_indent = Cm(0.8)
            for run in p.runs:
                run.italic = True
            i += 1
            continue
        m = re.match(r"^(\s*)([-*])\s+(.*)", line)
        if m:
            indent = len(m.group(1))
            p = doc.add_paragraph(style="List Bullet 2" if indent >= 2 else "List Bullet")
            add_runs(p, m.group(3))
            i += 1
            continue
        m = re.match(r"^(\s*)(\d+)[.)]\s+(.*)", line)
        if m:
            # Literal numbers: Word's automatic numbering would continue across separate lists.
            p = doc.add_paragraph()
            add_runs(p, f"{m.group(2)}.\t{m.group(3)}")
            p.paragraph_format.left_indent = Cm(1.0 if len(m.group(1)) >= 2 else 0.7)
            p.paragraph_format.first_line_indent = Cm(-0.7)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0 if len(m.group(1)) >= 2 else 0.7))
            p.paragraph_format.space_after = Pt(3)
            i += 1
            continue
        # plain paragraph (join following non-special lines)
        text = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,4}\s|\||```|!\[|>|\s*[-*]\s|\s*\d+[.)]\s|---|<!--)", lines[i]):
            text.append(lines[i].strip())
            i += 1
        p = doc.add_paragraph()
        add_runs(p, " ".join(text))
        p.paragraph_format.space_after = Pt(6)

    doc.core_properties.title = "MetalVision project documentation"
    doc.core_properties.author = "Akshay Kumar Aithagani"
    doc.save(OUT)
    print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    convert()
