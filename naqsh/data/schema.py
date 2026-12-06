"""Line-level dataset schema (JSONL, one record per text line) and validation.

Example record (see datasets/hajj_guide/lines.jsonl for real ones)::

    {"id": "hajj_p05_l003", "source_id": "hajj_guide_2022", "page": 5,
     "page_image": "pages/p05.png", "line_order": 3,
     "bbox": [61, 166, 1012, 238], "polygon": [[61,170], ...],
     "crop": "lines/hajj_p05_l003.png", "ref_h": 68.0,
     "text": "ہوجائے، جیسے ایک معلم اور قائد سے ہوتی ہے ...",
     "status": "transcribed", "language": "ur", "script": "nastaliq",
     "region_kind": "paragraph", "has_diacritics": false,
     "diacritics_checked": false, "transcriber": "...", "verified_by": null,
     "license": "...", "split": "train", "notes": ""}

``text`` is always logical-order UTF-8.  Statuses:
  verified    – a human compared the transcription with the scan
  transcribed – transcription exists, not yet human-verified
  empty       – the polygon contains no text (e.g. ornament)
  illegible   – text exists but cannot be read; excluded from training
  unmarked    – not transcribed yet; excluded from training
"""
from __future__ import annotations

import json
from pathlib import Path

from ..text.charset import DIACRITICS, Charset
from ..text.normalize import normalize_target

STATUSES = {"verified", "transcribed", "empty", "illegible", "unmarked"}
TRAINABLE = {"verified", "transcribed"}
SPLITS = {"train", "val", "test", "unused"}
REQUIRED = ["id", "source_id", "page", "crop", "text", "status", "language", "script", "split", "license"]


def load_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
    return out


def save_jsonl(path: str | Path, recs: list[dict]) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def validate(recs: list[dict], base: str | Path | None = None, charset: Charset | None = None) -> dict:
    """Return {'errors': [...], 'warnings': [...], 'stats': {...}}."""
    charset = charset or Charset()
    errors, warnings = [], []
    ids = set()
    stats = {"lines": 0, "trainable": 0, "chars": 0, "by_status": {}, "by_split": {}, "unsupported": {}}
    page_split: dict[tuple, str] = {}
    for r in recs:
        rid = r.get("id", "?")
        for k in REQUIRED:
            if k not in r:
                errors.append(f"{rid}: missing field {k}")
        if rid in ids:
            errors.append(f"{rid}: duplicate id")
        ids.add(rid)
        st = r.get("status")
        if st not in STATUSES:
            errors.append(f"{rid}: bad status {st!r}")
        sp = r.get("split")
        if sp not in SPLITS:
            errors.append(f"{rid}: bad split {sp!r}")
        stats["by_status"][st] = stats["by_status"].get(st, 0) + 1
        stats["by_split"][sp] = stats["by_split"].get(sp, 0) + 1
        text = r.get("text", "")
        if st in TRAINABLE and not text.strip():
            errors.append(f"{rid}: status {st} but empty text")
        if st in ("empty", "unmarked") and text.strip():
            warnings.append(f"{rid}: status {st} but text present")
        if text != normalize_target(text):
            warnings.append(f"{rid}: text not in normalised form")
        bad = charset.unsupported(normalize_target(text))
        for ch in bad:
            stats["unsupported"][f"U+{ord(ch):04X}"] = stats["unsupported"].get(f"U+{ord(ch):04X}", 0) + 1
        if bad:
            warnings.append(f"{rid}: unsupported glyphs {[f'U+{ord(c):04X}' for c in bad]}")
        if any(c in DIACRITICS for c in text) and not r.get("diacritics_checked"):
            warnings.append(f"{rid}: has diacritics/Quranic marks not yet separately checked")
        key = (r.get("source_id"), r.get("page"))
        if key in page_split and page_split[key] != sp:
            errors.append(f"{rid}: page {key} appears in splits {page_split[key]} and {sp}")
        page_split[key] = sp
        if base is not None and "crop" in r and not (Path(base) / r["crop"]).exists():
            errors.append(f"{rid}: crop file missing {r['crop']}")
        stats["lines"] += 1
        if st in TRAINABLE:
            stats["trainable"] += 1
            stats["chars"] += len(text)
    # leakage check: same source split across train and test at source level is allowed only
    # when the split is page-level; report it so the evaluation report can say so.
    src_splits: dict[str, set] = {}
    for r in recs:
        src_splits.setdefault(r.get("source_id"), set()).add(r.get("split"))
    stats["sources_in_multiple_splits"] = sorted(s for s, v in src_splits.items() if len(v - {"unused"}) > 1)
    return {"errors": errors, "warnings": warnings, "stats": stats}
