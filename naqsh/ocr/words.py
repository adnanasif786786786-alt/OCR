"""Word tokens with page boxes, for every engine.

Exact single-word lookup needs three things per word: the text, how sure the
engine was, and where it is on the page.  The engines give different raw material:

* **built-in CRNN** — one text per line plus ``raw_sweep``/``char_conf``/``char_x``
  (an x-range per recognised character).  Splitting the sweep at its spaces and
  unioning the character ranges gives real word boxes, which is what
  :func:`words_from_line` does.
* **Tesseract** — word boxes natively (``naqsh.ocr.tesseract``); they are already
  in the shape used here.
* **EasyOCR paragraph mode / PDF text layers** — text only.  The word then carries
  the line's own box and the line's confidence, so a search still reports the right
  line, just not the exact glyphs.  A PDF text layer has no box at all: those words
  carry ``bbox`` None, an honestly unknown position rather than a zero box.

All boxes are ``[x0, y0, x1, y1]`` in the coordinates of the page image that was read.
"""
from __future__ import annotations

from ..text.bidi import sweep_to_logical


def real_box(box) -> bool:
    """A box that actually marks a place on the page (not missing, not zero-area)."""
    return bool(box) and len(box) == 4 and box[2] > box[0] and box[3] > box[1]


def _clip(lo: float, hi: float, box) -> list[int]:
    x0, y0, x1, y1 = box
    return [int(max(x0, min(x1, lo))), int(y0), int(max(x0, min(x1, hi))), int(y1)]


def words_from_line(line: dict) -> list[dict]:
    """Word tokens of one OCR line -> ``[{text, conf, bbox, chars}]`` in reading order.

    Uses character boxes when the line has them, and falls back to whitespace
    tokens over the line's own box otherwise -- or ``bbox`` None when the line has
    no box either.  Never raises on a short/odd line.
    """
    if line.get("words"):                                   # engine already gave words
        return [dict(w) for w in line["words"]]
    sweep = line.get("raw_sweep") or ""
    xs = line.get("char_x") or []
    confs = line.get("char_conf") or []
    bbox = line.get("bbox")
    if sweep and len(xs) == len(sweep) and bbox:
        out = []
        start = None
        for i, ch in enumerate(sweep + " "):
            if i < len(sweep) and not ch.isspace():
                start = i if start is None else start
                continue
            if start is None:
                continue
            run = range(start, i)
            text = sweep_to_logical(sweep[start:i]).strip()
            if text:
                lo = min(xs[k][0] for k in run)
                hi = max(xs[k][1] for k in run)
                c = [confs[k] for k in run if k < len(confs)]
                # character ranges can collapse (a model that emits one frame, or a
                # range clipped outside the line); the line's own box still locates
                # the word, so prefer it over a zero-width sliver.
                wb = _clip(lo, hi, bbox)
                out.append({"text": text, "conf": round(min(c), 4) if c else None,
                            "bbox": wb if real_box(wb) else list(bbox), "chars": [start, i - 1]})
            start = None
        if out:
            return out
    # text only: every token gets the line's box and confidence.  A line with no box
    # of its own (a PDF text layer) yields words with ``bbox`` None -- an unknown
    # position, never a zero box, which would point at the page corner.
    from ..text.wordmatch import tokens
    return [{"text": t, "conf": line.get("conf"), "bbox": list(bbox) if bbox else None}
            for t in tokens(line.get("text", ""))]


def attach_words(result: dict) -> dict:
    """Add ``words`` to every line of an ``ocr_page``/scan result (in place)."""
    for ln in result.get("lines", []):
        if not ln.get("words"):
            ln["words"] = words_from_line(ln)
    return result


def line_dicts(result: dict, page: int | None = None) -> list[dict]:
    """Lines of one page in reading order, shaped for ``naqsh.text.wordmatch``."""
    lines = sorted(result.get("lines", []), key=lambda l: l.get("order", 0))
    out = []
    for i, ln in enumerate(lines):
        out.append({"text": ln.get("text", ""), "conf": ln.get("conf"), "line": i,
                    "page": page if page is not None else ln.get("page"),
                    "bbox": ln.get("bbox"), "kind": ln.get("kind"),
                    "words": ln.get("words") or words_from_line(ln)})
    return out
