"""Segment a book into line crops and write a dataset skeleton (status=unmarked).

Usage:
    python scripts/build_book_dataset.py BOOK.pdf datasets/mybook --source-id mybook --license "own scan"

Existing transcriptions in OUT/transcription.tsv (id<TAB>text<TAB>status) are merged.
The PDF's own text layer is NOT read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from naqsh.data.schema import load_jsonl, save_jsonl  # noqa: E402
from naqsh.imaging.io import list_pages, load_page  # noqa: E402
from naqsh.layout.segment import Segmenter, line_crop, render_overlay  # noqa: E402
from naqsh.text.normalize import normalize_target  # noqa: E402


def read_tsv(path: Path) -> dict[str, tuple[str, str]]:
    out = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        rid = parts[0].strip()
        text = parts[1] if len(parts) > 1 else ""
        status = parts[2].strip() if len(parts) > 2 and parts[2].strip() else ("transcribed" if text.strip() else "unmarked")
        out[rid] = (normalize_target(text), status)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("out")
    ap.add_argument("--source-id", required=True)
    ap.add_argument("--license", default="")
    ap.add_argument("--pages", default=None)
    ap.add_argument("--dpi", type=float, default=300)
    ap.add_argument("--script", default="nastaliq")
    ap.add_argument("--language", default="ur")
    ap.add_argument("--resegment", action="store_true", help="overwrite existing line polygons")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "lines").mkdir(exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    jl = out / "lines.jsonl"
    old = {r["id"]: r for r in load_jsonl(jl)} if jl.exists() else {}
    tsv = read_tsv(out / "transcription.tsv")
    seg = Segmenter()
    recs = []
    for ref in list_pages([a.book], a.pages):
        pg = load_page(ref, a.dpi)
        pno = ref.page_index + 1
        img_rel = f"pages/p{pno:02d}.png"
        pg.image.save(out / img_rel)
        lay = seg.segment(pg.image)
        render_overlay(pg.image, lay).save(out / "overlays" / f"p{pno:02d}.png")
        body_h = [ln.bbox[3] - ln.bbox[1] for ln in lay.lines if ln.kind == "paragraph"]
        ref_h = float(np.median(body_h)) + 8 if body_h else None
        for ln in lay.lines:
            rid = f"{a.source_id}_p{pno:02d}_{ln.id}"
            crop = line_crop(lay, ln)
            crop_rel = f"lines/{rid}.png"
            Image.fromarray(crop).save(out / crop_rel)
            prev = old.get(rid, {})
            text, status = tsv.get(rid, (prev.get("text", ""), prev.get("status", "unmarked")))
            recs.append({
                "id": rid, "source_id": a.source_id, "page": pno, "page_image": img_rel,
                "line_order": ln.order, "bbox": ln.bbox, "polygon": ln.polygon, "crop": crop_rel,
                "ref_h": ref_h if ln.kind in ("paragraph", "verse", "footnote") else None,
                "text": text, "status": status, "language": a.language, "script": a.script,
                "region_kind": ln.kind, "has_diacritics": False, "diacritics_checked": prev.get("diacritics_checked", False),
                "transcriber": prev.get("transcriber", ""), "verified_by": prev.get("verified_by"),
                "license": a.license, "split": prev.get("split", "unused"), "notes": prev.get("notes", ""),
            })
        print(f"page {pno}: {len(lay.lines)} lines")
    save_jsonl(jl, recs)
    print(f"wrote {len(recs)} records to {jl}")


if __name__ == "__main__":
    main()
