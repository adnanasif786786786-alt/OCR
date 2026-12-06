"""Pretrained OCR engine (EasyOCR, Urdu) for the scanner and the project editor.

It runs in a separate Python environment (``.venv_ocr313``) so the main app keeps its
small, torch-free dependency set. If that environment is missing, ``available()`` is
False and callers fall back to the built-in model.

Two uses:
  * ``read_image``   - whole page/picture in one call (scanner)
  * ``retext_page``  - keep the built-in layout (line boxes) and replace each line's text
                       with EasyOCR's reading of that line crop (project editor)
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("_easy_worker.py")
TIMEOUT = 1800


def _python() -> Path:
    if os.name == "nt":
        return ROOT / ".venv_ocr313" / "Scripts" / "python.exe"
    return ROOT / ".venv_ocr313" / "bin" / "python"


def available() -> bool:
    return _python().exists() and WORKER.exists()


def _run(args: list[str]) -> dict:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.run([str(_python()), str(WORKER), *args], capture_output=True, timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return {"error": "pretrained engine timed out"}
    out = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    if not out:
        err = proc.stderr.decode("utf-8", "replace").strip()[-500:]
        return {"error": err or f"worker exit {proc.returncode}"}
    try:
        return json.loads(out[-1])
    except json.JSONDecodeError:
        return {"error": "pretrained engine returned unreadable output"}


def read_image(pil_img) -> dict:
    """Whole image -> {"lines": [...], "error": str|None}."""
    if not available():
        return {"lines": [], "error": "pretrained engine not installed"}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "page.png")
        pil_img.save(path, "PNG")
        res = _run([path])
    return {"lines": res.get("lines", []), "error": res.get("error")}


def read_crops(pil_imgs: list) -> list[dict] | None:
    """Single-line crops -> [{"text", "conf"}] in order; None if the engine failed."""
    if not pil_imgs:
        return []
    if not available():
        return None
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, im in enumerate(pil_imgs):
            p = os.path.join(d, f"c{i:05d}.png")
            im.save(p, "PNG")
            paths.append(p)
        manifest = os.path.join(d, "manifest.json")
        Path(manifest).write_text(json.dumps(paths), encoding="utf-8")
        res = _run(["--crops", manifest])
    if res.get("error") or len(res.get("results", [])) != len(pil_imgs):
        return None
    return res["results"]


def retext_page(res: dict, processed_img) -> dict:
    """Replace each line's text in an ``ocr_page`` result with EasyOCR's reading.

    Layout (line boxes and order) is kept from the built-in segmenter. Lines that EasyOCR
    could not read keep the built-in text. Returns the same dict, with ``engine`` set.
    """
    lines = res.get("lines", [])
    crops, idx = [], []
    W, H = processed_img.size
    for k, ln in enumerate(lines):
        x0, y0, x1, y1 = ln["bbox"]
        pad = 4
        box = (max(0, int(x0) - pad), max(0, int(y0) - pad), min(W, int(x1) + pad), min(H, int(y1) + pad))
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            continue
        crops.append(processed_img.crop(box).convert("RGB"))
        idx.append(k)
    results = read_crops(crops)
    res["engine"] = "easyocr-ur" if results is not None else "built-in"
    if results is None:
        return res
    for k, r in zip(idx, results):
        ln = lines[k]
        if not r["text"] or ln.get("source") == "pdf-text":   # PDF text is exact: never overwrite it
            continue
        ln["text"] = r["text"]
        ln["raw_sweep"] = r["text"]
        ln["conf"] = round(r["conf"], 3)
        ln["low_conf_chars"] = []
        ln["char_conf"] = []
        ln["suspicious"] = r["conf"] < 0.5
    return res
