"""Tesseract OCR engine (Urdu), opt-in and fully local.

Upstream: https://github.com/tesseract-ocr/tesseract  (Apache-2.0)

Why it is here
--------------
Tesseract gives **word boxes with per-word confidence**, which the built-in model
and EasyOCR's paragraph mode do not.  That is what exact single-word lookup needs:
a word, its confidence, and where it sits on the page.

How it is wired
---------------
* The program is found at run time (``NAQSH_TESSERACT``, a portable copy inside the
  project, ``PATH``, or the standard install folder).  Nothing is downloaded.
* Language files are read from ``models/tesseract/tessdata`` in the project when
  present, so the app stays offline; otherwise the installation's own tessdata.
* Two Urdu models may be installed, and the better one is picked automatically:
  ``urd_nast``, fine-tuned on this project's **Nastaliq** lines by
  ``scripts/tess_finetune.py``, is used when it is there; otherwise Tesseract's own
  ``urd``, which was trained on synthetic **Naskh** and misreads these books.
  ``NAQSH_TESSERACT_LANG`` overrides the choice (``urd`` reproduces the old
  behaviour).  See docs/TESSERACT.md.
* A model may carry a sidecar, ``<model>.map.json`` beside the language file, saying
  how it must be read: the preprocessing it was trained with, and any substitution
  to undo on its output.  ``sidecar()`` reads it; a model without one is read the
  plain way.  This is what keeps a fine-tuned model from needing special cases in
  the engine's code.
* ``naqsh.offline`` blocks third-party OCR programs by default.  Running Tesseract
  is an explicit user choice, so this module calls ``offline.permit("tesseract")``
  right before it runs, and ``naqsh check-offline`` reports it as opt-in rather
  than pretending it is not there.

Output
------
``read_image`` returns lines **and** words, each with a bounding box in the
coordinates of the image that was passed in (the internal upscale is undone).
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT_TESSDATA = ROOT / "models" / "tesseract" / "tessdata"
TIMEOUT = 300

BASE_LANG = "urd"          # Tesseract's own Urdu model: synthetic Naskh, 2017
NAST_LANG = "urd_nast"     # fine-tuned here on the Nastaliq lines of datasets/
LANG_ENV = "NAQSH_TESSERACT_LANG"
PSM_PAGE = 6          # one uniform block of text: best on these Urdu books (see docs/OCR_ENGINE.md)
PSM_LINE = 7          # a single text line (crops)

_bin_cache: list = []        # [Path|None]
_version_cache: list = []    # [str]


# --------------------------------------------------------------------- locate
def _candidates():
    env = os.environ.get("NAQSH_TESSERACT")
    if env:
        yield Path(env)
    exe = "tesseract.exe" if os.name == "nt" else "tesseract"
    yield ROOT / "tools" / "tesseract" / exe          # portable copy shipped with the app
    found = shutil.which("tesseract")
    if found:
        yield Path(found)
    if os.name == "nt":
        for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                     os.environ.get("LOCALAPPDATA", "")):
            if base:
                yield Path(base) / "Tesseract-OCR" / exe
    else:
        for base in ("/usr/bin", "/usr/local/bin", "/opt/homebrew/bin", "/snap/bin"):
            yield Path(base) / exe


def binary() -> Path | None:
    """The tesseract program, or None if it is not installed."""
    if _bin_cache:
        return _bin_cache[0]
    hit = None
    for p in _candidates():
        try:
            if p.is_file():
                hit = p
                break
        except OSError:
            continue
    _bin_cache.append(hit)
    return hit


def _tessdata_candidates():
    """Every folder that may hold language files, project copy first."""
    yield PROJECT_TESSDATA
    env = os.environ.get("TESSDATA_PREFIX")
    if env:
        yield Path(env)
    b = binary()
    if b:
        yield b.parent / "tessdata"
        yield b.parent.parent / "share" / "tessdata"
    yield Path("/usr/share/tesseract-ocr/5/tessdata")
    yield Path("/usr/share/tessdata")


def _has(d: Path, name: str) -> bool:
    try:
        return (d / f"{name}.traineddata").is_file()
    except OSError:
        return False


def lang() -> str:
    """Which Urdu model to read with.

    The Nastaliq fine-tune when it is installed, else Tesseract's own ``urd``.
    ``NAQSH_TESSERACT_LANG`` wins over both, so a reading can always be repeated
    with the model it was made by.
    """
    env = (os.environ.get(LANG_ENV) or "").strip()
    if env:
        return env
    for d in _tessdata_candidates():
        if _has(d, NAST_LANG):
            return NAST_LANG
    return BASE_LANG


def tessdata_dir(name: str | None = None) -> Path | None:
    """Language-data folder for one model: the project's own copy first."""
    want = name or lang()
    for d in _tessdata_candidates():
        if _has(d, want):
            return d
    if PROJECT_TESSDATA.exists():
        return PROJECT_TESSDATA
    return None


def sidecar(name: str | None = None) -> dict:
    """What a model needs its reader to know, from ``<model>.map.json`` beside it.

    A fine-tuned model is not interchangeable with the one it came from: it expects the
    line crops at the scale it was taught at, and it may have been taught a character
    the book writes differently (see ``scripts/tess_finetune.py``).  Keeping that beside
    the model means the engine needs no per-model special cases, and a model built later
    with other choices still reads correctly.

    Keys: ``prep`` (fields of :class:`Prep`), ``map_back`` (output substitutions).
    Missing or unreadable file -> ``{}``, i.e. plain Tesseract behaviour.
    """
    want = name or lang()
    d = tessdata_dir(want)
    if not d:
        return {}
    p = d / f"{want}.map.json"
    try:
        if not p.is_file():
            return {}
        got = json.loads(p.read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}      # a damaged sidecar must not stop the engine from reading


def _prep_for(model: str, prep: "Prep | None", mode: str = "line") -> "Prep | None":
    """An explicit prep from the caller wins; otherwise the model's own, if it has one.

    Only for single-line crops.  A sidecar records the scale the model was *trained*
    at, and it was trained on line crops; a whole page goes through layout analysis
    first, where the engine's own rule (upscale a small photo until its short side
    reaches ``page_min_side``) is still the right one.
    """
    if prep is not None:
        return prep
    if mode != "line":
        return None
    want = sidecar(model).get("prep")
    if not isinstance(want, dict):
        return None
    fields = {k: v for k, v in want.items() if k in DEFAULT_PREP.__dataclass_fields__}
    return replace(DEFAULT_PREP, **fields) if fields else None


def _map_back(text: str, table: dict) -> str:
    if not text or not table:
        return text
    return text.translate({ord(k): v for k, v in table.items() if len(k) == 1})


def languages() -> list[str]:
    seen: dict[str, None] = {}
    for d in _tessdata_candidates():
        try:
            if d.exists():
                for p in d.glob("*.traineddata"):
                    seen[p.stem] = None
        except OSError:
            continue
    return sorted(seen)


def available() -> bool:
    """True when the program and an Urdu language file are both present."""
    return binary() is not None and lang() in languages()


def version() -> str:
    if _version_cache:
        return _version_cache[0]
    v = ""
    if binary():
        try:
            out = _exec(["--version"], capture_err=True)
            v = out.splitlines()[0].strip() if out else ""
        except Exception:
            v = ""
    _version_cache.append(v)
    return v


def info() -> dict:
    b = binary()
    picked = lang()
    return {"available": available(), "binary": str(b) if b else None,
            "version": version(), "tessdata": str(tessdata_dir() or ""),
            "languages": languages(), "lang": picked,
            # the fine-tuned model reads Nastaliq; Tesseract's own urd does not
            "nastaliq": picked == NAST_LANG,
            "model_notes": sidecar(picked) or None}


class TesseractMissingError(RuntimeError):
    pass


# ------------------------------------------------------------------ preprocess
@dataclass(frozen=True)
class Prep:
    """Image clean-up applied before Tesseract reads it.

    Defaults come from ``scripts/bench_engines.py --grid`` over the transcribed lines in
    ``datasets/`` — see docs/OCR_ENGINE.md for the numbers.
    """
    upscale: float = 0.0       # 0 = pick automatically from the image size
    max_upscale: float = 4.0
    min_scale: float = 0.25    # how far down a very large scan may be resampled
    line_target_h: int = 64    # wanted height of a single-line crop, in pixels
    page_min_side: int = 1400  # upscale a small page photo until its short side reaches this
    binarize: str = "none"     # "none" | "otsu" | "adaptive"
    median: int = 0            # median-blur kernel (0 = off, else 3/5)
    pad: int = 16              # white border, helps Tesseract find the first/last glyph
    invert_ink: bool = True    # dataset "ink" crops are light-on-dark: flip them back


DEFAULT_PREP = Prep()


def _auto_scale(w: int, h: int, mode: str, p: Prep) -> float:
    if p.upscale:
        return p.upscale
    if mode == "line":
        # Tesseract reads best at an x-height of ~30-40 px, so a 200 px-tall crop from a
        # 300 dpi scan is resampled *down*, not only up.
        return max(p.min_scale, min(p.max_upscale, p.line_target_h / max(1, h)))
    short = max(1, min(w, h))
    return 1.0 if short >= p.page_min_side else min(p.max_upscale, p.page_min_side / short)


def prepare(img, mode: str = "page", prep: Prep | None = None):
    """-> (PIL.Image ready for Tesseract, scale that was applied)."""
    import cv2
    import numpy as np
    from PIL import Image

    p = prep or DEFAULT_PREP
    g = np.asarray(img.convert("L"))
    if p.invert_ink:
        border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
        if float(np.median(border)) < 60:          # dark border = ink map (light strokes)
            g = 255 - g
    h, w = g.shape[:2]
    scale = _auto_scale(w, h, mode, p)
    if abs(scale - 1.0) > 0.01:
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        g = cv2.resize(g, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                       interpolation=interp)
    if p.median >= 3:
        g = cv2.medianBlur(g, p.median if p.median % 2 else p.median + 1)
    if p.binarize == "otsu":
        g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif p.binarize == "adaptive":
        block = max(15, (min(g.shape[:2]) // 2) | 1)
        g = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                  min(51, block), 12)
    if p.pad:
        g = cv2.copyMakeBorder(g, p.pad, p.pad, p.pad, p.pad, cv2.BORDER_CONSTANT, value=255)
    return Image.fromarray(g), scale


# ------------------------------------------------------------------------ run
def _exec(args: list[str], capture_err: bool = False, data_dir: Path | None = None) -> str:
    b = binary()
    if b is None:
        raise TesseractMissingError("Tesseract is not installed (see docs/TESSERACT.md)")
    from .. import offline
    offline.permit("tesseract")        # the user chose this engine; the guard logs it as opt-in
    env = dict(os.environ)
    d = data_dir or tessdata_dir()
    if d:
        env["TESSDATA_PREFIX"] = str(d)
    env["OMP_THREAD_LIMIT"] = env.get("OMP_THREAD_LIMIT", "1")   # faster for one page at a time
    proc = subprocess.run([str(b), *args], capture_output=True, timeout=TIMEOUT, env=env)
    if proc.returncode != 0 and not capture_err:
        err = proc.stderr.decode("utf-8", "replace").strip()[-400:]
        raise RuntimeError(f"tesseract failed ({proc.returncode}): {err}")
    out = proc.stdout.decode("utf-8", "replace")
    return out if out.strip() or not capture_err else proc.stderr.decode("utf-8", "replace")


def _config(psm: int, model: str, data_dir: Path | None, extra: dict | None = None) -> list[str]:
    args = ["-l", model, "--psm", str(psm), "--oem", "1"]
    if data_dir:
        args += ["--tessdata-dir", str(data_dir)]
    cfg = {"preserve_interword_spaces": "1"}     # keep the spacing Tesseract saw
    cfg.update(extra or {})
    for k, v in cfg.items():
        args += ["-c", f"{k}={v}"]
    return args


def _tsv(img, psm: int, model: str, extra: dict | None = None) -> list[dict]:
    data_dir = tessdata_dir(model)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.png")
        img.save(src, "PNG")
        # TSV is asked for with a parameter, not the ``tsv`` config file: that file lives
        # under the *installation's* tessdata/configs, which --tessdata-dir replaces.
        cfg = dict(extra or {}, tessedit_create_tsv="1")
        out = _exec([src, "stdout", *_config(psm, model, data_dir, cfg)], data_dir=data_dir)
    rows = []
    for r in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        if not r.get("level"):
            continue
        try:
            rows.append({k: r[k] for k in r})
        except Exception:
            continue
    return rows


def _box(r, scale: float, pad: int) -> list[int]:
    x, y = int(r["left"]) - pad, int(r["top"]) - pad
    w, h = int(r["width"]), int(r["height"])
    s = scale or 1.0
    return [int(round(x / s)), int(round(y / s)), int(round((x + w) / s)), int(round((y + h) / s))]


def _lines_from_tsv(rows: list[dict], scale: float, pad: int) -> list[dict]:
    """TSV levels -> [{text, conf, bbox, words:[{text, conf, bbox}]}] in reading order."""
    order: list[tuple] = []
    lines: dict[tuple, dict] = {}
    for r in rows:
        try:
            lvl = int(r["level"])
            key = (int(r["page_num"]), int(r["block_num"]), int(r["par_num"]), int(r["line_num"]))
        except (KeyError, TypeError, ValueError):
            continue
        if lvl == 4:
            if key not in lines:
                lines[key] = {"bbox": _box(r, scale, pad), "words": []}
                order.append(key)
        elif lvl == 5:
            text = (r.get("text") or "").strip()
            if not text:
                continue
            if key not in lines:
                lines[key] = {"bbox": _box(r, scale, pad), "words": []}
                order.append(key)
            try:
                conf = float(r.get("conf") or -1)
            except ValueError:
                conf = -1.0
            lines[key]["words"].append({"text": text, "conf": max(0.0, conf) / 100.0,
                                        "bbox": _box(r, scale, pad),
                                        "num": int(r.get("word_num") or 0)})
    out = []
    for key in order:
        ln = lines[key]
        words = sorted(ln["words"], key=lambda w: w["num"])
        if not words:
            continue
        confs = [w["conf"] for w in words]
        for w in words:
            w.pop("num", None)
        out.append({"text": " ".join(w["text"] for w in words).strip(),
                    "conf": sum(confs) / len(confs), "bbox": ln["bbox"], "words": words})
    return out


def read_image(img, model: str | None = None, psm: int = PSM_PAGE, prep: Prep | None = None,
               mode: str = "page") -> dict:
    """Whole page/picture -> {"lines": [...], "words": [...], "error": None|str}.

    ``model`` names the language file; the default is whatever ``lang()`` picks.
    """
    if not available():
        return {"lines": [], "words": [], "error": "Tesseract (Urdu) is not installed"}
    name = model or lang()
    side = sidecar(name)
    try:
        p = _prep_for(name, prep, mode) or DEFAULT_PREP
        proc, scale = prepare(img, mode, p)
        rows = _tsv(proc, psm, name)
        lines = _lines_from_tsv(rows, scale, p.pad)
    except Exception as e:
        return {"lines": [], "words": [], "error": f"{type(e).__name__}: {e}"}
    back = side.get("map_back") if isinstance(side.get("map_back"), dict) else None
    if back:
        for ln in lines:
            ln["text"] = _map_back(ln["text"], back)
            for w in ln["words"]:
                w["text"] = _map_back(w["text"], back)
    words = [dict(w, line=i) for i, ln in enumerate(lines) for w in ln["words"]]
    return {"lines": lines, "words": words, "error": None,
            "engine": f"tesseract-{name}", "psm": psm}


def read_line(img, model: str | None = None, prep: Prep | None = None) -> dict:
    """One single-line crop -> {"text", "conf", "words"}.  Empty text when nothing was read."""
    res = read_image(img, model=model, psm=PSM_LINE, prep=prep, mode="line")
    if res["error"]:
        return {"text": "", "conf": 0.0, "words": [], "error": res["error"]}
    words = [w for ln in res["lines"] for w in ln["words"]]
    confs = [w["conf"] for w in words]
    return {"text": " ".join(w["text"] for w in words).strip(),
            "conf": (sum(confs) / len(confs)) if confs else 0.0, "words": words, "error": None}


def read_crops(imgs: list, model: str | None = None, prep: Prep | None = None) -> list[dict] | None:
    """Single-line crops -> [{"text", "conf"}] in order; None when the engine is unusable."""
    if not imgs:
        return []
    if not available():
        return None
    out = []
    for im in imgs:
        r = read_line(im, model=model, prep=prep)
        if r.get("error"):
            return None
        out.append({"text": r["text"], "conf": r["conf"], "words": r["words"]})
    return out


def retext_page(res: dict, processed_img) -> dict:
    """Keep the built-in layout, replace each line's text with Tesseract's reading.

    Mirrors ``naqsh.gui.pretrained.retext_page`` so the editor can switch engines.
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
    got = read_crops(crops)
    res["engine"] = f"tesseract-{lang()}" if got is not None else "built-in"
    if got is None:
        return res
    for k, r in zip(idx, got):
        ln = lines[k]
        if not r["text"] or ln.get("source") == "pdf-text":   # PDF text is exact: never overwrite
            continue
        ln["text"] = r["text"]
        ln["raw_sweep"] = r["text"]
        ln["conf"] = round(r["conf"], 3)
        ln["words"] = r.get("words", [])
        ln["low_conf_chars"] = []
        ln["char_conf"] = []
        ln["suspicious"] = r["conf"] < 0.5
    return res


def with_prep(**kw) -> Prep:
    """DEFAULT_PREP with some fields changed (used by the benchmark script)."""
    return replace(DEFAULT_PREP, **kw)
