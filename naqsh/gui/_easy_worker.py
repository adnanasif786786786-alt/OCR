"""Runs EasyOCR (Urdu) in its own interpreter (.venv_ocr313), so the main app never imports torch.

Two modes:
  _easy_worker.py <image.png> [lang ...]
      whole-page: prints {"lines": [{"text", "conf", "y", "x"}], "error": null|str}
  _easy_worker.py --crops <manifest.json>
      manifest is a JSON list of single-line PNG paths; prints
      {"results": [{"text", "conf"}], "error": null|str}

Weights are read from <project>/models/easyocr when present (offline); otherwise EasyOCR
downloads them once. Settings were chosen on ground-truth pages (paragraph grouping and
mag_ratio=1.5 gave the lowest character error rate; see docs/OCR_ENGINE.md).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "easyocr"


def _reader(langs):
    import easyocr
    kw = dict(gpu=False, verbose=False)
    if (WEIGHTS / "craft_mlt_25k.pth").exists():
        kw.update(model_storage_directory=str(WEIGHTS), user_network_directory=str(WEIGHTS / "user_network"),
                  download_enabled=False)
    return easyocr.Reader(langs, **kw)


def _group_rows(raw):
    """EasyOCR word/line boxes -> visual rows. Each row is one output line, right-to-left inside the row.

    Returns [{"text", "conf", "y", "x"}]. Line structure is kept (the scanner shows one line per row).
    Measured: same character error rate as paragraph mode, but with line breaks.
    """
    boxes = []
    for bbox, text, conf in raw:
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        boxes.append({"t": text, "c": float(conf), "y0": min(ys), "y1": max(ys), "x0": min(xs), "x1": max(xs)})
    if not boxes:
        return []
    heights = sorted(b["y1"] - b["y0"] for b in boxes)
    h = heights[len(heights) // 2] or 1
    boxes.sort(key=lambda b: (b["y0"] + b["y1"]) / 2)
    rows = []
    for b in boxes:
        cy = (b["y0"] + b["y1"]) / 2
        if rows and abs(cy - rows[-1]["cy"]) < h * 0.5:
            rows[-1]["items"].append(b)
            rows[-1]["cy"] = (rows[-1]["cy"] + cy) / 2
        else:
            rows.append({"cy": cy, "items": [b]})
    out = []
    for r in rows:
        items = sorted(r["items"], key=lambda b: -b["x1"])
        out.append({"text": " ".join(x["t"] for x in items).strip(),
                    "conf": sum(x["c"] for x in items) / len(items),
                    "y": float(min(x["y0"] for x in items)), "x": float(min(x["x0"] for x in items))})
    return [o for o in out if o["text"]]


def _page(img_path, langs):
    reader = _reader(langs)
    raw = reader.readtext(img_path, detail=1, paragraph=False, mag_ratio=1.5)
    return {"lines": _group_rows(raw), "error": None}


def _crops(manifest, langs):
    paths = json.loads(Path(manifest).read_text(encoding="utf-8"))
    reader = _reader(langs)
    results = []
    for p in paths:
        raw = reader.readtext(p, detail=1, paragraph=False, mag_ratio=1.5)
        # one crop = one text line: join any fragments left-to-right in reading (RTL) order
        raw.sort(key=lambda it: -min(q[0] for q in it[0]))
        text = " ".join(it[1] for it in raw).strip()
        confs = [float(it[2]) for it in raw]
        results.append({"text": text, "conf": (sum(confs) / len(confs)) if confs else 0.0})
    return {"results": results, "error": None}


def main() -> int:
    try:
        if sys.argv[1] == "--crops":
            out = _crops(sys.argv[2], ["ur"])
        else:
            out = _page(sys.argv[1], sys.argv[2:] or ["ur"])
        print(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as e:  # report instead of crashing the caller
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
