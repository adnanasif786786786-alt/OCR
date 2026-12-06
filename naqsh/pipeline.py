"""Page OCR pipeline: image → layout → line crops → own recogniser → result.

Every result is read from pixels.  A PDF's pre-existing text layer is only
reported (``existing_text_layer``) and never copied into OCR output.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .imaging.io import PageImage, existing_text_info
from .imaging.preprocess import Pipeline, ink_map
from .layout.segment import Line, PageLayout, Segmenter, line_crop
from .model.runtime import Recognizer
from .text.charset import DIACRITICS

# Letters whose identity depends on dots or small marks — flagged more eagerly.
CONFUSABLE = set("بپتٹثنیيىئجچحخدڈذرڑزژسشصضطظعغفقکكگلمںوؤہھۃةےۓ") | DIACRITICS


@dataclass
class OcrOptions:
    dpi: float = 300.0
    beam: int = 5                # beam search default (greedy = 0); beam 5 beat greedy on the unseen test
    low_conf: float = 0.80       # characters below → suspicious (calibrated on validation data)
    low_conf_confusable: float = 0.90
    use_original_for_recognition: bool = True
    skip_kinds: tuple = ()


def char_boxes(d, line: Line, sx: float, net_w: int, stride: int, pad: int = 4) -> list[list[int]]:
    """Approximate page x-range of each recognised (sweep-order) character."""
    x0 = line.bbox[0] - pad
    out = []
    for f0, f1 in d.char_frames:
        a = (net_w - 1 - (f1 * stride + stride - 1)) / sx  # left edge in crop
        b = (net_w - 1 - f0 * stride) / sx                 # right edge in crop
        out.append([int(x0 + max(0, a)), int(x0 + max(0, b))])
    return out


def ocr_page(page: PageImage, recognizer: Recognizer, opts: OcrOptions | None = None,
             preprocess: Pipeline | None = None, segmenter: Segmenter | None = None,
             layout: PageLayout | None = None) -> dict:
    opts = opts or OcrOptions()
    cal = (recognizer.info.get("calibration") or {}).get("suggested_low_conf")
    if cal and opts.low_conf == OcrOptions.low_conf:
        opts.low_conf = float(cal)
        opts.low_conf_confusable = min(0.99, float(cal) + 0.05)
    t0 = time.time()
    img = page.image
    processed = preprocess.apply(img) if preprocess and preprocess.ops else img
    ink = ink_map(processed)
    seg = segmenter or Segmenter()
    lay = layout or seg.segment(processed, ink)
    if layout is not None and lay.ink is None:
        lay.ink = ink
    if preprocess and opts.use_original_for_recognition and len(preprocess.geometric_only().ops) < len(preprocess.ops):
        ink = ink_map(preprocess.geometric_only().apply(img))   # same geometry, original pixels
    lines = [ln for ln in lay.lines if ln.kind not in opts.skip_kinds]
    body_h = [ln.bbox[3] - ln.bbox[1] for ln in lines if ln.kind == "paragraph"]
    ref_page = float(np.median(body_h)) + 8 if body_h else None
    crops, refs = [], []
    for ln in lines:
        crops.append(line_crop(lay, ln, ink))
        refs.append(ref_page if ln.kind in ("paragraph", "verse", "footnote", "margin_note") else None)
    decoded = recognizer.recognize(crops, refs, beam=opts.beam) if crops else []
    out_lines = []
    for ln, d in zip(lines, decoded):
        boxes = char_boxes(d, ln, getattr(d, "sx", 1.0), getattr(d, "net_w", 1), recognizer.cfg.wstride)
        low = []
        for k, (ch, c) in enumerate(zip(d.sweep, d.char_conf)):
            thr = opts.low_conf_confusable if ch in CONFUSABLE else opts.low_conf
            if c < thr:
                low.append(k)
        pts = ln.polygon
        if preprocess and preprocess.ops:
            pts = preprocess.to_original(np.array(pts, float)).round().astype(int).tolist()
        out_lines.append({
            "id": ln.id, "order": ln.order, "kind": ln.kind, "region": ln.region,
            "bbox": ln.bbox, "polygon": pts,
            "text": d.text, "raw_sweep": d.sweep, "raw_ids": d.raw_ids,
            "conf": d.conf, "min_conf": d.min_conf,
            "char_conf": d.char_conf, "char_x": boxes, "low_conf_chars": low,
            "suspicious": bool(low) or d.conf < opts.low_conf,
            "layout_review": ln.review,
        })
    h = hashlib.sha256(np.asarray(img).tobytes()).hexdigest()[:16]
    return {
        "page_key": page.ref.key, "source": page.ref.source, "page_index": page.ref.page_index,
        "label": page.ref.label, "width": img.width, "height": img.height, "dpi": page.dpi,
        "image_hash": h, "file_hash": page.ref.file_hash,
        "model_version": recognizer.info.get("model_version") or recognizer.info.get("weights_hash"),
        "vocab_hash": recognizer.info.get("vocab_hash"),
        "preprocess": preprocess.to_json() if preprocess else [],
        "layout": lay.to_json(), "lines": out_lines,
        "existing_text_layer": existing_text_info(page.existing_text) | {"used_as_ocr": False},
        "seconds": round(time.time() - t0, 3),
    }


def page_text(result: dict, kinds_excluded: tuple = ()) -> str:
    return "\n".join(l["text"] for l in sorted(result["lines"], key=lambda l: l["order"])
                     if l["kind"] not in kinds_excluded)
