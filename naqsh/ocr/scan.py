"""One-shot "picture (or PDF) in, text out" scanning, shared by the GUI and the CLI.

This is the single scanning path in the app.  ``naqsh.gui.server`` and
``naqsh find-word`` both call :func:`scan_bytes`, so what the web page shows and
what the command line prints can never drift apart.

Order of preference per page:

1. a PDF page whose **own text layer** is real Unicode Urdu is used verbatim —
   that text is exact, so it is never re-OCR'd;
2. otherwise the chosen engine reads the page:
   ``own`` (built-in CRNN), ``tesseract`` (opt-in, word boxes), ``easyocr``;
3. if the chosen engine fails, the built-in model reads the page instead and the
   failure is reported in ``engine_error`` rather than silently swallowed.

Every line comes back with ``words``: tokens with confidence and a page box, which
is what :mod:`naqsh.text.wordmatch` needs for exact single-word lookup.
"""
from __future__ import annotations

import base64
import io

ENGINES = ("own", "tesseract", "easyocr")
MAX_PAGES = 30      # pages ONE call renders: a memory bound, not a document limit
                    # (a 300 dpi page is ~25 MB, so a book is read in slices)
CHUNK_PAGES = 4     # pages the web page asks for per request, so it can show progress


class ScanError(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def decode_upload(data) -> bytes:
    """Raw bytes from a data URL, a base64 string, or bytes as they are."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    s = str(data or "")
    if s[:5] == "data:" and "," in s[:200]:
        s = s.split(",", 1)[1]
    try:
        return base64.b64decode(s, validate=False)
    except Exception as e:
        raise ScanError("bad_image", f"could not decode upload: {e}") from e


def count_pages(raw: bytes) -> int:
    """How many pages the upload really has, without rendering any of them.

    The whole point is that nothing is read on trust: the caller can compare this
    with what it actually got and tell the user when pages are still unread.
    """
    if raw[:5] == b"%PDF-":
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(io.BytesIO(raw))
            try:
                return len(pdf)
            finally:
                pdf.close()
        except Exception as e:
            raise ScanError("bad_image", f"PDF not readable: {e}") from e
    return 1


def load_pages(raw: bytes, max_pages: int = MAX_PAGES, dpi: int = 300, first_page: int = 0):
    """-> (images, text_layers) for pages ``[first_page, first_page + max_pages)``.

    PDFs are rendered at ``dpi``; pictures pass through.  Only the asked-for pages
    are rendered, so a long book can be read slice by slice instead of whole.
    """
    from PIL import Image, ImageOps
    if raw[:5] == b"%PDF-":
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(io.BytesIO(raw))
            imgs, layers = [], []
            for i in range(max(0, first_page), min(len(pdf), max(0, first_page) + max_pages)):
                page = pdf[i]
                imgs.append(page.render(scale=dpi / 72).to_pil().convert("RGB"))
                layers.append(page.get_textpage().get_text_range())
            pdf.close()
            return imgs, layers
        except Exception as e:
            raise ScanError("bad_image", f"PDF not readable: {e}") from e
    try:
        im = Image.open(io.BytesIO(raw))
        if first_page > 0:
            return [], []          # a picture has one page; there is no page 2 to invent
        return [ImageOps.exif_transpose(im).convert("RGB")], [None]
    except Exception as e:
        raise ScanError("bad_image", f"image not readable: {e}") from e


# Longest side each engine is fed.  Bigger is not better: the built-in model was
# trained near 300 dpi, and Tesseract slows down quadratically.
CAPS = {"own": 2200, "tesseract": 4000, "easyocr": 3000}


def shrink(img, cap: int):
    """-> (image, scale).  ``scale`` is what page coordinates were multiplied by."""
    from PIL import Image
    if cap and max(img.size) > cap:
        s = cap / max(img.size)
        return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS), s
    return img, 1.0


def rescale(lines: list[dict], f: float) -> list[dict]:
    """Put every box back into the coordinates of the page as it was uploaded."""
    if abs(f - 1.0) < 1e-6:
        return lines
    def box(b):
        return [int(round(v * f)) for v in b] if b else b
    for ln in lines:
        if ln.get("bbox"):
            ln["bbox"] = box(ln["bbox"])
        if ln.get("polygon"):
            ln["polygon"] = [[int(round(x * f)), int(round(y * f))] for x, y in ln["polygon"]]
        if ln.get("char_x"):
            ln["char_x"] = [[int(round(a * f)), int(round(b * f))] for a, b in ln["char_x"]]
        for w in ln.get("words") or []:
            if w.get("bbox"):
                w["bbox"] = box(w["bbox"])
    return lines


def engine_available(engine: str) -> bool:
    if engine == "own":
        return True
    if engine == "tesseract":
        from . import tesseract
        return tesseract.available()
    if engine == "easyocr":
        from ..gui import pretrained
        return pretrained.available()
    return False


def available_engines() -> dict:
    return {e: engine_available(e) for e in ENGINES}


# ------------------------------------------------------------------ per engine
def _read_tesseract(img) -> tuple[list[dict] | None, str | None]:
    from . import tesseract
    res = tesseract.read_image(img)
    if res.get("error"):
        return None, res["error"]
    lines = []
    for ln in res["lines"]:
        if not ln["text"].strip():
            continue
        lines.append({"text": ln["text"], "conf": round(ln["conf"], 3), "bbox": ln["bbox"],
                      "suspicious": ln["conf"] < 0.5, "kind": "paragraph", "source": "tesseract",
                      "words": ln["words"]})
    return lines, None


def _read_easyocr(img) -> tuple[list[dict] | None, str | None]:
    from ..gui import pretrained
    res = pretrained.read_image(img)
    if res.get("error"):
        return None, res["error"]
    lines = []
    for l in res["lines"]:
        if not l["text"].strip():
            continue
        # confidence is None in paragraph mode: such lines are not flagged, and not averaged
        lines.append({"text": l["text"], "conf": None if l["conf"] is None else round(l["conf"], 3),
                      "suspicious": l["conf"] is not None and l["conf"] < 0.5,
                      "kind": "paragraph", "source": "easyocr"})
    return lines, None


def _read_builtin(img, rec) -> list[dict]:
    from ..imaging.io import PageImage, PageRef
    from ..pipeline import OcrOptions, ocr_page
    res = ocr_page(PageImage(PageRef("upload", 0, "image", "scan"), img, 300.0), rec, OcrOptions())
    return [dict(l, source="builtin") for l in sorted(res["lines"], key=lambda l: l["order"])]


# ---------------------------------------------------------------------- scan
def scan_bytes(raw, engine: str = "own", rec=None, max_pages: int = MAX_PAGES,
               first_page: int = 0) -> dict:
    """Scan one upload, or one slice of it -> result dict.  Raises ``ScanError``.

    ``first_page`` and ``max_pages`` pick a slice, so a long document can be read in
    several calls.  The result always carries ``pages_total`` (what the document
    really has) and ``truncated`` (whether pages are still unread): a page that was
    never read must never be mistaken for a page with no text on it.
    """
    from ..imaging.io import existing_text_info
    from .words import words_from_line

    if engine not in ENGINES:
        raise ScanError("bad_engine", f"unknown engine {engine!r}; use one of {ENGINES}")
    raw = decode_upload(raw)
    pages_total = count_pages(raw)
    first_page = max(0, int(first_page or 0))
    imgs, layers = load_pages(raw, max_pages, first_page=first_page)
    use_engine = engine if engine != "own" and engine_available(engine) else "own"
    if use_engine == "own" and rec is None:
        # a PDF that is pure Unicode text needs no model at all; anything else does
        needs_ocr = [k for k, lt in enumerate(layers)
                     if not (lt and len(lt.strip()) >= 20 and existing_text_info(lt)["looks_unicode_urdu_arabic"])]
        if needs_ocr:
            raise ScanError("model_missing", "no recognition model is loaded")

    per_page: dict[int, list] = {}
    exact: set[int] = set()
    # 1) PDF pages whose own text is real Unicode Urdu: use that text exactly, no OCR
    for k, lt in enumerate(layers):
        if lt and len(lt.strip()) >= 20 and existing_text_info(lt)["looks_unicode_urdu_arabic"]:
            exact.add(k)
            per_page[k] = [{"text": ln.strip(), "conf": None, "suspicious": False, "kind": "paragraph",
                            "source": "pdf-text"} for ln in lt.splitlines() if ln.strip()]

    engine_name, engine_err = None, None
    ocr_idx = [k for k in range(len(imgs)) if k not in exact]
    if ocr_idx:
        got: list[list[dict]] | None = None
        if use_engine != "own":
            reader = _read_tesseract if use_engine == "tesseract" else _read_easyocr
            got = []
            for k in ocr_idx:
                small, s = shrink(imgs[k], CAPS[use_engine])
                lines, err = reader(small)
                if err:
                    engine_err, got = err, None
                    break
                got.append(rescale(lines, 1 / s))
            if got is not None:
                if use_engine == "tesseract":
                    from . import tesseract
                    engine_name = f"tesseract-{tesseract.lang()}"   # urd_nast when installed
                else:
                    engine_name = "easyocr-ur"
        if got is None:                      # chosen engine unusable -> built-in model
            if rec is None:
                raise ScanError("model_missing", engine_err or "no recognition model is loaded")
            got = []
            for k in ocr_idx:
                small, s = shrink(imgs[k], CAPS["own"])
                got.append(rescale(_read_builtin(small, rec), 1 / s))
            engine_name = rec.info.get("model_version") or "built-in"
        for k, lines in zip(ocr_idx, got):
            per_page[k] = lines

    all_lines, texts = [], []
    for k in range(len(imgs)):
        page_lines = per_page.get(k, [])
        for i, ln in enumerate(page_lines):
            ln["page"] = first_page + k      # absolute: slices must agree on page numbers
            ln["line"] = i
            ln.setdefault("bbox", None)
            ln["words"] = ln.get("words") or words_from_line(ln)
        all_lines += page_lines
        texts.append("\n".join(l["text"] for l in page_lines))
    if engine_name is None and exact:
        engine_name = "pdf-text"
    known = [l["conf"] for l in all_lines if l.get("conf") is not None]
    conf = (sum(known) / len(known)) if known else None
    empty = [first_page + k for k in range(len(imgs))
             if not [l for l in per_page.get(k, []) if (l.get("text") or "").strip()]]
    return {"status": "ok", "text": "\n\n".join(t for t in texts if t),
            "pages": len(imgs), "exact_pages": len(exact),
            "pages_total": pages_total, "page_from": first_page,
            "truncated": first_page + len(imgs) < pages_total,
            "empty_pages": empty,
            "page_sizes": [list(im.size) for im in imgs],
            "lines": all_lines, "avg_conf": None if conf is None else round(conf, 3),
            "n_lines": len(all_lines), "model": engine_name, "engine": use_engine,
            "engine_error": engine_err}


def public_lines(res: dict) -> list[dict]:
    """The line fields the web UI needs (keeps the JSON small: no char boxes)."""
    return [{"text": l["text"], "conf": l.get("conf"), "suspicious": l.get("suspicious"),
             "kind": l.get("kind"), "source": l.get("source"), "page": l.get("page"),
             "line": l.get("line"), "bbox": l.get("bbox"),
             "n_words": len(l.get("words") or [])} for l in res.get("lines", [])]
