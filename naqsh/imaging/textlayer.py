"""Use a PDF page's own Unicode text instead of OCR, placed on the page's line boxes.

The page layout (line boxes, order, editing) still comes from our segmenter. For every line box,
the PDF characters whose centre lies inside it are collected in the PDF's own text order, and
that text replaces the OCR text of the line. A line that gets no PDF characters keeps its OCR text.

Only used when the page's text layer is real Unicode Urdu/Arabic (see ``existing_text_info``).
"""
from __future__ import annotations

from .io import existing_text_info


def _pdf_chars(ref, dpi: float):
    """[(index, char, cx_px, cy_px)] in image pixels at ``dpi`` for one PDF page, plus the full text."""
    import pypdfium2 as pdfium
    scale = dpi / 72.0
    pdf = pdfium.PdfDocument(str(ref.source))
    try:
        page = pdf[ref.page_index]
        tp = page.get_textpage()
        # pdfium renders the crop box, so pixels are measured from its left/top edge
        left, _bottom, _right, top = page.get_bbox()
        full = tp.get_text_range()
        out = []
        for i in range(tp.count_chars()):
            ch = tp.get_text_range(i, 1)
            if not ch:
                continue                # spaces are kept: they separate the words
            box = tp.get_charbox(i)
            if not box:
                continue
            l, b, r, t = box
            cx = ((l + r) / 2 - left) * scale
            cy = (top - (b + t) / 2) * scale
            out.append((i, ch, cx, cy))
        return out, full
    finally:
        pdf.close()


def apply_text_layer(res: dict, ref, dpi: float = 300.0) -> dict:
    """Replace OCR line text with the PDF's exact text where the page has a Unicode text layer.

    ``res`` is an ``ocr_page`` result (line boxes in image pixels at ``dpi``). Returns it changed in place.
    """
    if ref is None or ref.kind != "pdf":
        return res
    try:
        chars, full = _pdf_chars(ref, dpi)
    except Exception:
        return res                      # unreadable text layer: keep OCR
    info = existing_text_info(full)
    if not info["looks_unicode_urdu_arabic"] or info["chars"] < 20:
        return res
    taken: set[int] = set()
    replaced = 0
    for ln in res.get("lines", []):
        x0, y0, x1, y1 = ln["bbox"]
        pad = 3
        inside = [c for c in chars if c[0] not in taken and x0 - pad <= c[2] <= x1 + pad and y0 - pad <= c[3] <= y1 + pad]
        if not inside:
            continue
        inside.sort(key=lambda c: c[0])                 # the PDF's own text order
        for c in inside:
            taken.add(c[0])
        text = " ".join("".join(ch for _, ch, _, _ in inside).split())
        if not text:
            continue
        ln["text"] = text
        ln["raw_sweep"] = text
        ln["conf"] = None
        ln["char_conf"] = []
        ln["low_conf_chars"] = []
        ln["suspicious"] = False
        ln["source"] = "pdf-text"
        replaced += 1
    res.setdefault("existing_text_layer", {})
    res["existing_text_layer"] = {**res["existing_text_layer"], **info, "used_as_ocr": replaced > 0}
    res["text_layer_lines"] = replaced
    return res
