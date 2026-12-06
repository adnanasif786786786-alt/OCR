"""Searchable PDF: the original page image (or page) plus an invisible,
Unicode-mapped text layer aligned to each recognised line.

* fontTools builds a tiny "glyph-less" TrueType font (one empty glyph);
* the font is embedded as a Type0/CIDFontType2 font with Identity-H
  encoding, CID = Unicode code point, and a ToUnicode CMap so search,
  selection and copy/paste return the real Unicode text;
* glyphs are placed in *visual* order at their approximate on-page x
  positions (right-to-left for Urdu/Arabic, numbers/Latin left-to-right),
  which is what bidi-aware viewers expect;
* text is drawn with rendering mode 3 (invisible).

pikepdf assembles pages; when the source is a PDF the original page can be
kept as is (``keep_vector=True``) — but a PDF with an existing non-Unicode
text layer (e.g. InPage exports) would then contain *two* text layers, so the
default for such pages is to place the rasterised page under the OCR layer.
"""
from __future__ import annotations

import io
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import pikepdf
from PIL import Image

from ..text.bidi import logical_to_sweep, rtl_levels

GLYPH_UNITS = 1000


def build_glyphless_font() -> bytes:
    """A minimal TrueType font: .notdef + one empty glyph, advance 500."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    fb = FontBuilder(GLYPH_UNITS, isTTF=True)
    glyphs = [".notdef", "blank"]
    fb.setupGlyphOrder(glyphs)
    fb.setupCharacterMap({0x20: "blank"})
    pen = TTGlyphPen(None)
    empty = pen.glyph()
    fb.setupGlyf({".notdef": empty, "blank": empty})
    fb.setupHorizontalMetrics({".notdef": (500, 0), "blank": (500, 0)})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "NaqshGlyphLess", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    fb.setupPost()
    buf = io.BytesIO()
    fb.save(buf)
    return buf.getvalue()


def _tounicode_cmap() -> bytes:
    """CID == Unicode code point for the BMP.  bfrange entries may vary only
    in their last byte, so the BMP is covered by 256 ranges (blocks of 100)."""
    ranges = [f"<{hi:02X}00> <{hi:02X}FF> <{hi:02X}00>" for hi in range(256) if not 0xD8 <= hi <= 0xDF]
    blocks = []
    for k in range(0, len(ranges), 100):
        chunk = ranges[k:k + 100]
        blocks.append(f"{len(chunk)} beginbfrange\n" + "\n".join(chunk) + "\nendbfrange")
    body = "\n".join(blocks)
    return ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
            "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
            + body + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n").encode()


def make_font(pdf: pikepdf.Pdf) -> pikepdf.Object:
    ff = pdf.make_stream(build_glyphless_font())
    cid2gid = pdf.make_stream(zlib.compress(b"\x00\x01" * 65536), Filter=pikepdf.Name.FlateDecode)
    desc = pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name.FontDescriptor, FontName=pikepdf.Name("/NaqshGlyphLess"), Flags=5,
        FontBBox=[0, -200, 500, 800], ItalicAngle=0, Ascent=800, Descent=-200, CapHeight=700,
        StemV=80, FontFile2=ff))
    cid = pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.CIDFontType2, BaseFont=pikepdf.Name("/NaqshGlyphLess"),
        CIDSystemInfo=pikepdf.Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
        FontDescriptor=desc, DW=500, CIDToGIDMap=cid2gid))
    tu = pdf.make_stream(_tounicode_cmap())
    return pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type0, BaseFont=pikepdf.Name("/NaqshGlyphLess"),
        Encoding=pikepdf.Name("/Identity-H"), DescendantFonts=[cid], ToUnicode=tu))


_MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "<": ">", ">": "<",
           "\u00AB": "\u00BB", "\u00BB": "\u00AB", "\u2039": "\u203A", "\u203A": "\u2039",
           "\uFD3E": "\uFD3F", "\uFD3F": "\uFD3E",
           # PDFium also mirrors curly quotes in RTL runs (not Bidi_Mirrored in Unicode)
           "\u201C": "\u201D", "\u201D": "\u201C", "\u2018": "\u2019", "\u2019": "\u2018"}


def _sweep_index(text: str) -> list[int]:
    """For each position of logical_to_sweep(text), the logical index it came from."""
    from ..text.bidi import ltr_runs
    idx = list(range(len(text)))
    for a, b in ltr_runs(text):
        idx[a:b] = idx[a:b][::-1]
    return idx


def visual_slots(text: str, char_x: list[list[int]] | None, x0: float, x1: float) -> list[tuple[str, float, float]]:
    """(char, left, right) in page px for every character, in visual LTR order.

    Uses recogniser frame positions when they match the text, otherwise an
    even distribution across the line box.
    """
    sweep = logical_to_sweep(text)            # right-to-left visual order
    # characters in RTL runs are drawn with their mirrored glyph, so the
    # visual layer carries the mirrored code (viewers mirror it back)
    lv = rtl_levels(text)
    order = _sweep_index(text)
    sweep = "".join(_MIRROR.get(ch, ch) if lv[order[k]] % 2 == 1 else ch for k, ch in enumerate(sweep))
    # combining marks: PDFium expects them *before* their base in the visual
    # stream but in logical order among themselves (tested on stacked harakat)
    sw = list(sweep)
    i = 0
    while i < len(sw):
        if unicodedata.combining(sw[i]):
            j = i
            while j < len(sw) and unicodedata.combining(sw[j]):
                j += 1
            sw[i:j] = sw[i:j][::-1]
            i = j
        else:
            i += 1
    sweep = "".join(sw)
    n = len(sweep)
    if n == 0:
        return []
    if char_x and len(char_x) == n:
        # contiguous slots: boundaries halfway between neighbouring character
        # centres (gaps between glyph boxes would make viewers insert spaces)
        vis = list(zip(sweep, char_x))[::-1]                 # left → right
        cen = [(min(a, b) + max(a, b)) / 2.0 for _, (a, b) in vis]
        for k in range(1, len(cen)):
            cen[k] = max(cen[k], cen[k - 1] + 0.5)
        edges = [float(min(x0, cen[0] - 1))] + [(cen[k] + cen[k + 1]) / 2 for k in range(len(cen) - 1)] \
            + [float(max(x1, cen[-1] + 1))]
        return [(ch, edges[k], edges[k + 1]) for k, (ch, _) in enumerate(vis)]
    else:
        w = (x1 - x0) / n
        slots = [(ch, x1 - (k + 1) * w, x1 - k * w) for k, ch in enumerate(sweep)]
    return slots[::-1]


def _line_ops(text, char_x, bbox, scale, page_h_pt) -> bytes:
    """One text object per line: glyphs in visual LTR order inside a single
    TJ array, each nudged to its slot (viewers such as PDFium ignore
    one-glyph text objects, and expect RTL text in visual order)."""
    x0, y0, x1, y1 = bbox
    h_pt = (y1 - y0) * scale
    size = max(2.0, h_pt * 0.75)
    base_y = page_h_pt - y1 * scale + h_pt * 0.2
    slots = [(ch, a * scale, b * scale) for ch, a, b in visual_slots(text, char_x, x0, x1) if ord(ch) <= 0xFFFF]
    if not slots:
        return b""
    widths = sorted(b - a for _, a, b in slots)
    w_med = max(0.5, widths[len(widths) // 2])
    th = w_med / (0.5 * size)                  # horizontal scale so a glyph ≈ one slot
    adv = 0.5 * size * th
    parts = []
    for k, (ch, a, b) in enumerate(slots):
        parts.append(f"<{ord(ch):04X}>")
        if k + 1 < len(slots):
            gap = slots[k + 1][1] - (a + adv)
            n = -gap * 1000.0 / (size * th)
            if abs(n) > 0.5:
                parts.append(f"{n:.1f}")
    return (f"BT 3 Tr /FNaqsh {size:.2f} Tf {th * 100:.3f} Tz 1 0 0 1 {slots[0][1]:.2f} {base_y:.2f} Tm\n["
            + " ".join(parts) + "] TJ\nET\n").encode()


def text_layer_ops(lines: list[dict], width_px: int, height_px: int, page_w_pt: float, page_h_pt: float) -> bytes:
    scale = page_w_pt / float(width_px)
    ops = b""
    for l in lines:
        if not l.get("text"):
            continue
        # Glyphs are spread evenly over the line box: every glyph then exactly
        # fills its slot.  (Per-character positions from the recogniser leave
        # gaps, and PDF viewers turn gaps into spurious spaces on copy/paste.)
        ops += _line_ops(l["text"], None, l["bbox"], scale, page_h_pt)
    return ops


def write_searchable_pdf(pages: list[dict], out_path: str | Path, dpi: float = 300.0,
                         keep_vector: bool | None = None, jpeg_quality: int = 85) -> Path:
    """pages: [{"image": PIL.Image (RGB), "lines": [...], "source_pdf": path|None,
               "page_index": int, "existing_text_unicode": bool}]"""
    out = pikepdf.Pdf.new()
    font = make_font(out)
    src_cache: dict[str, pikepdf.Pdf] = {}
    for pg in pages:
        img: Image.Image = pg["image"]
        wpx, hpx = img.size
        w_pt, h_pt = wpx * 72.0 / dpi, hpx * 72.0 / dpi
        use_vector = keep_vector
        if use_vector is None:
            # keep the original PDF page only when it has no text layer of its own
            # (a scanned PDF); otherwise its old layer would mix with ours
            use_vector = bool(pg.get("source_pdf")) and int(pg.get("existing_text_chars", 1)) == 0
        if use_vector and pg.get("source_pdf"):
            sp = pg["source_pdf"]
            if sp not in src_cache:
                src_cache[sp] = pikepdf.Pdf.open(sp)
            src_page = src_cache[sp].pages[pg["page_index"]]
            out.pages.append(src_page)
            page = out.pages[-1]
            mb = [float(v) for v in page.mediabox]
            w_pt, h_pt = mb[2] - mb[0], mb[3] - mb[1]
        else:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=jpeg_quality, optimize=True)
            ximg = out.make_stream(buf.getvalue(), Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                                   Width=wpx, Height=hpx, ColorSpace=pikepdf.Name.DeviceRGB,
                                   BitsPerComponent=8, Filter=pikepdf.Name.DCTDecode)
            page = out.add_blank_page(page_size=(w_pt, h_pt))
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=ximg))
            page.Contents = out.make_stream(f"q {w_pt:.3f} 0 0 {h_pt:.3f} 0 0 cm /Im0 Do Q\n".encode())
        res = page.obj.get("/Resources")
        if res is None:
            page.obj.Resources = pikepdf.Dictionary()
            res = page.obj.Resources
        if "/Font" not in res:
            res.Font = pikepdf.Dictionary()
        res.Font.FNaqsh = font
        ops = text_layer_ops(pg["lines"], wpx, hpx, w_pt, h_pt)
        page.contents_add(out.make_stream(b"q\n" + ops + b"Q\n"), prepend=False)
    out.docinfo["/Producer"] = "Naqsh Khwan OCR"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part")
    out.save(tmp)
    tmp.replace(out_path)
    for p in src_cache.values():
        p.close()
    return out_path
