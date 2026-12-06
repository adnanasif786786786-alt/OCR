"""Turn human corrections into training data — only those the user opted in.

    naqsh harvest --project MyBook.naqsh --out datasets/my_corrections

Each corrected line whose "تربیت میں شامل" box was ticked becomes a JSONL
record (status ``verified``) with its crop cut from the page by the same
pipeline the recogniser uses.  Nothing leaves the computer.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.schema import load_jsonl, save_jsonl
from ..imaging.io import load_page
from ..imaging.preprocess import Pipeline
from ..layout.segment import line_crop
from .store import Project, _layout_with_labels


def harvest(project_dir: str | Path, out_dir: str | Path, split: str = "train", dpi: float = 300.0) -> int:
    p = Project(project_dir)
    out = Path(out_dir)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    jl = out / "lines.jsonl"
    recs = {r["id"]: r for r in load_jsonl(jl)} if jl.exists() else {}
    rows = p.db.execute("SELECT c.*, p.layout, p.preprocess, p.doc_id, p.page_index FROM corrections c "
                        "JOIN pages p ON p.id=c.page_id WHERE c.add_to_training=1 AND c.text != ''").fetchall()
    n = 0
    for r in rows:
        if not r["layout"]:
            continue
        page = load_page(p.page_ref(r["page_id"]), dpi)
        pre = Pipeline.from_json(json.loads(r["preprocess"] or "[]"))
        lay = _layout_with_labels(json.loads(r["layout"]), page, pre)
        line = next((l for l in lay.lines if l.id == r["line_id"]), None)
        if line is None:
            continue
        crop = line_crop(lay, line)
        doc = p.db.execute("SELECT file_hash FROM documents WHERE id=?", (r["doc_id"],)).fetchone()["file_hash"][:12]
        rid = f"{doc}_p{r['page_index'] + 1:04d}_{r['line_id']}"
        Image.fromarray(crop).save(out / "lines" / f"{rid}.png")
        body = [l.bbox[3] - l.bbox[1] for l in lay.lines if l.kind == "paragraph"]
        recs[rid] = {"id": rid, "source_id": doc, "page": r["page_index"] + 1, "line_order": line.order,
                     "bbox": line.bbox, "polygon": line.polygon, "crop": f"lines/{rid}.png",
                     "ref_h": float(np.median(body)) + 8 if body and line.kind == "paragraph" else None,
                     "text": r["text"], "status": "verified", "language": "ur", "script": "unknown",
                     "region_kind": line.kind, "has_diacritics": False, "diacritics_checked": False,
                     "transcriber": "user correction", "verified_by": "user", "license": "user's own scan",
                     "split": split, "notes": ""}
        n += 1
    save_jsonl(jl, list(recs.values()))
    return n
