"""Word (.docx) export: one heading per page, one paragraph per recognised line, in reading order.

Text is written exactly as stored (no rewriting). Lines that contain Arabic-script characters are
marked right-to-left (w:bidi / w:rtl) so Urdu displays correctly in Word. Requires python-docx
(pure Python, installed once; no network use at export time).
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

from .text import HEADER_KINDS


def _is_arabic_script(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ" for ch in text)


def _mark_rtl(paragraph, run) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    if ppr.find(qn("w:bidi")) is None:
        ppr.append(OxmlElement("w:bidi"))
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rpr = run._r.get_or_add_rPr()
    if rpr.find(qn("w:rtl")) is None:
        rpr.append(OxmlElement("w:rtl"))


def to_docx(pages: list[dict], out_path: str | Path, include_headers: bool = True, title: str = "") -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.size = Pt(12)
    if title:
        doc.add_heading(title, level=1)
    for i, p in enumerate(pages):
        if i:
            doc.add_page_break()
        doc.add_heading(str(p.get("label") or f"page {i + 1}"), level=3)
        for l in sorted(p["lines"], key=lambda l: l["order"]):
            if not include_headers and l.get("kind") in HEADER_KINDS:
                continue
            text = l.get("text", "")
            para = doc.add_paragraph()
            run = para.add_run(text)
            if _is_arabic_script(text):
                _mark_rtl(para, run)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out
