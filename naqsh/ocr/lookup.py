"""Find one exact word in a scan.

``scan_and_find`` is the whole feature in one call: read the picture or PDF with the
chosen engine, then report every place the word occurs **as a word** — with the page,
the line, the box on the page, and how sure the engine was about those glyphs.

Matching rules live in :mod:`naqsh.text.wordmatch`:

* ی/ي, ک/ك, ہ/ه, أ/آ/ا are the same letter, harakat and tatweel are ignored
  (mode ``"urdu"``); mode ``"strict"`` compares codepoints instead;
* a word the scan broke in two («نما ز») still counts as one exact hit;
* «نماز» never matches inside «نمازی» unless ``allow_part`` is asked for.
"""
from __future__ import annotations

from ..text import wordmatch as W
from .scan import scan_bytes
from .words import real_box as _real_box


def find_in_result(res: dict, word: str, *, mode: str = W.DEFAULT_MODE, max_join: int = 4,
                   allow_part: bool = False, limit: int = 500) -> dict:
    """Exact-word hits in a result from :func:`naqsh.ocr.scan.scan_bytes`."""
    lines = []
    for ln in res.get("lines", []):
        lines.append({"text": ln.get("text", ""), "conf": ln.get("conf"), "page": ln.get("page"),
                      "line": ln.get("line"), "bbox": ln.get("bbox"),
                      "words": ln.get("words") or []})
    out = W.find_in_lines(lines, word, mode=mode, max_join=max_join, allow_part=allow_part)
    matches = [m.to_json() for m in out.matches[:limit]]
    for m, src in zip(matches, out.matches[:limit]):
        if m.get("bbox") is None and src.line is not None:
            ln = next((x for x in lines if x.get("line") == src.line and x.get("page") == src.page), None)
            m["bbox"] = ln.get("bbox") if ln else None
    return {"query": word, "mode": mode, "count": out.count, "total": len(out.matches),
            "truncated": len(out.matches) > limit, "matches": matches,
            "pages": res.get("pages"), "page_sizes": res.get("page_sizes"),
            "n_lines": res.get("n_lines", len(lines)), "exact_pages": res.get("exact_pages"),
            "engine": res.get("model"), "engine_error": res.get("engine_error")}


def scan_and_find(raw, word: str, *, engine: str = "own", rec=None, mode: str = W.DEFAULT_MODE,
                  max_join: int = 4, allow_part: bool = False, max_pages: int = 30,
                  with_text: bool = False) -> dict:
    """Scan an upload and find ``word`` in it.  Raises ``naqsh.ocr.scan.ScanError``."""
    res = scan_bytes(raw, engine=engine, rec=rec, max_pages=max_pages)
    out = find_in_result(res, word, mode=mode, max_join=max_join, allow_part=allow_part)
    if with_text:
        out["text"] = res["text"]
    return out


def crops(images: list, matches: list[dict], pad: int = 8) -> list:
    """Picture of each match (for a report or a preview), in match order.

    ``None`` where the match has no box -- a PDF text layer gives exact words with
    no position, and a crop of the page corner would be a lie, not a picture.
    """
    out = []
    for m in matches:
        box, page = m.get("bbox"), m.get("page") or 0
        if not _real_box(box) or page >= len(images):
            out.append(None)
            continue
        im = images[page]
        x0, y0, x1, y1 = box
        out.append(im.crop((max(0, x0 - pad), max(0, y0 - pad),
                            min(im.width, x1 + pad), min(im.height, y1 + pad))))
    return out


def highlight(images: list, matches: list[dict], width: int = 4, color=(220, 40, 40)):
    """Copies of the pages with a box drawn round every match."""
    from PIL import ImageDraw
    out = [im.copy() for im in images]
    for m in matches:
        box, page = m.get("bbox"), m.get("page") or 0
        if not _real_box(box) or page >= len(out):
            continue
        ImageDraw.Draw(out[page]).rectangle(box, outline=color, width=width)
    return out
