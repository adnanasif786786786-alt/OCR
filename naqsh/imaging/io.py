"""Document import: PDF, PNG, JPEG, multipage TIFF, page selections, folders.

Pages are streamed one at a time — a book is never held in RAM as a whole.
The original file is only read, never modified.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageSequence

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_EXT = {".pdf"}
SUPPORTED = IMAGE_EXT | PDF_EXT


class ImportErrorNaqsh(RuntimeError):
    pass


@dataclass
class PageRef:
    """A reference to one page of a source document (no pixels held)."""
    source: str            # absolute path of source file
    page_index: int        # 0-based index inside the source file
    kind: str              # "pdf" | "image" | "tiff"
    file_hash: str
    label: str = ""

    @property
    def key(self) -> str:
        return f"{self.file_hash}:{self.page_index}"


@dataclass
class PageImage:
    ref: PageRef
    image: Image.Image     # RGB
    dpi: float
    existing_text: str = ""
    meta: dict = field(default_factory=dict)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_page_selection(sel: str | None, n_pages: int) -> list[int]:
    """'1-3,7,10-' -> 0-based indices.  None/'' -> all pages."""
    if not sel:
        return list(range(n_pages))
    out: list[int] = []
    for part in sel.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a_i = int(a) if a else 1
            b_i = int(b) if b else n_pages
        else:
            a_i = b_i = int(part)
        if a_i < 1 or b_i > n_pages or a_i > b_i:
            raise ValueError(f"page range {part!r} outside 1..{n_pages}")
        out.extend(range(a_i - 1, b_i))
    seen = set()
    return [i for i in out if not (i in seen or seen.add(i))]


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def count_pages(path: str | Path) -> int:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in PDF_EXT:
        import pypdfium2 as pdfium
        try:
            pdf = pdfium.PdfDocument(str(path))
        except Exception as exc:  # corrupt PDF
            raise ImportErrorNaqsh(f"cannot open PDF {path.name}: {exc}") from exc
        n = len(pdf)
        pdf.close()
        return n
    if ext in IMAGE_EXT:
        try:
            with Image.open(path) as im:
                return getattr(im, "n_frames", 1)
        except Exception as exc:
            raise ImportErrorNaqsh(f"cannot open image {path.name}: {exc}") from exc
    raise ImportErrorNaqsh(f"unsupported file type: {path.suffix}")


def list_pages(inputs: list[str | Path], pages: str | None = None) -> list[PageRef]:
    """Expand files/folders into page references.  ``pages`` applies per file."""
    files: list[Path] = []
    for inp in inputs:
        p = Path(inp).resolve()
        if p.is_dir():
            files.extend(sorted((q for q in p.iterdir() if q.suffix.lower() in SUPPORTED), key=_natural_key))
        elif p.exists():
            files.append(p)
        else:
            raise ImportErrorNaqsh(f"not found: {p}")
    refs: list[PageRef] = []
    for f in files:
        n = count_pages(f)
        fh = file_sha256(f)
        ext = f.suffix.lower()
        kind = "pdf" if ext in PDF_EXT else ("tiff" if ext in (".tif", ".tiff") else "image")
        for i in parse_page_selection(pages, n):
            refs.append(PageRef(str(f), i, kind, fh, label=f"{f.name} #{i + 1}"))
    return refs


def _arabic_ratio(text: str) -> float:
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    if not letters:
        return 0.0
    ar = sum(1 for c in letters if 0x0600 <= ord(c) <= 0x06FF or 0x0750 <= ord(c) <= 0x077F
             or 0xFB50 <= ord(c) <= 0xFEFF)
    return ar / len(letters)


def existing_text_info(text: str) -> dict:
    """Describe a PDF's pre-existing text layer.

    The project editor never uses it as OCR output (it reads the scan). The quick scanner takes
    the text layer of a page as the exact text when it is real Unicode Urdu (see server.scan_image).
    """
    t = text.strip()
    return {
        "chars": len(t),
        "arabic_letter_ratio": round(_arabic_ratio(t), 3),
        "looks_unicode_urdu_arabic": bool(t) and _arabic_ratio(t) > 0.5,
    }


def load_page(ref: PageRef, dpi: float = 300.0) -> PageImage:
    if ref.kind == "pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(ref.source)
        try:
            page = pdf[ref.page_index]
            bitmap = page.render(scale=dpi / 72.0)
            img = bitmap.to_pil().convert("RGB")
            try:
                existing = page.get_textpage().get_text_range()
            except Exception:
                existing = ""
            page.close()
        finally:
            pdf.close()
        return PageImage(ref, img, dpi, existing, {"existing_text": existing_text_info(existing)})
    with Image.open(ref.source) as im:
        if ref.kind == "tiff":
            for i, frame in enumerate(ImageSequence.Iterator(im)):
                if i == ref.page_index:
                    img = frame.convert("RGB")
                    break
            else:
                raise ImportErrorNaqsh(f"frame {ref.page_index} missing in {ref.source}")
        else:
            img = im.convert("RGB")
        d = im.info.get("dpi", (dpi, dpi))
        src_dpi = float(d[0]) if d and d[0] else dpi
    return PageImage(ref, img, src_dpi, "", {})


def iter_pages(inputs: list[str | Path], pages: str | None = None, dpi: float = 300.0) -> Iterator[PageImage]:
    for ref in list_pages(inputs, pages):
        yield load_page(ref, dpi)
