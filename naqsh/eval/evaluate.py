"""Evaluation on held-out data: line crops AND full pages, reported separately.

* line level  – ground-truth line crops → recogniser (isolates recognition)
* page level  – the page image → own segmentation → recogniser; lines are
                matched to ground truth by overlap, missed/extra lines and
                reading-order errors are counted, and page CER is computed on
                the concatenated text, so segmentation errors cannot hide.
Every report carries sample counts, hardware and model hash.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data.schema import TRAINABLE, load_jsonl
from ..imaging.io import PageRef, load_page
from ..pipeline import OcrOptions, ocr_page
from ..text.charset import DIACRITICS
from ..text.normalize import normalize_target
from .metrics import Report, Score, edit_ops

HEADER_KINDS = ("running_header", "running_footer", "page_number")


def hardware() -> dict:
    return {"machine": platform.machine(), "processor": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(), "python": platform.python_version(), "os": platform.platform()}


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process (Linux/macOS: getrusage; Windows: PSAPI)."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)
    except ImportError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        return round(pmc.PeakWorkingSetSize / 1048576.0, 1)
    except Exception:
        return None


def category(rec: dict) -> str:
    t = rec["text"]
    has_dia = any(c in DIACRITICS for c in t)
    if rec.get("region_kind") in HEADER_KINDS:
        return "header_or_page_number"
    if rec.get("script") == "naskh" or (has_dia and sum(c in DIACRITICS for c in t) >= 3):
        return "arabic_diacritised"
    if any(c.isascii() and c.isalnum() for c in t):
        return "mixed_rtl_ltr"
    return "urdu_nastaliq"


def line_level(recognizer, dataset: str | Path, split: str = "test", beam: int = 0) -> dict:
    import cv2
    d = Path(dataset)
    recs = [r for r in load_jsonl(d / "lines.jsonl") if r["split"] == split and r["status"] in TRAINABLE]
    crops = [cv2.imread(str(d / r["crop"]), cv2.IMREAD_GRAYSCALE) for r in recs]
    t0 = time.time()
    dec = recognizer.recognize(crops, [r.get("ref_h") for r in recs], beam=beam)
    dt = time.time() - t0
    overall, body = Report(), Report()
    cats: dict[str, Report] = defaultdict(Report)
    rows = []
    for r, dd in zip(recs, dec):
        overall.add(r["text"], dd.text)
        if r.get("region_kind") not in HEADER_KINDS:
            body.add(r["text"], dd.text)
        cats[category(r)].add(r["text"], dd.text)
        rows.append({"id": r["id"], "ref": r["text"], "hyp": dd.text, "conf": dd.conf,
                     "cer": round(Score_rate(r["text"], dd.text), 4)})
    return {"split": split, "lines": len(recs), "seconds": round(dt, 2),
            "all_lines": overall.to_json(), "body_lines": body.to_json(),
            "by_category": {k: v.to_json() for k, v in sorted(cats.items())}, "rows": rows}


def Score_rate(ref, hyp):
    s = Score()
    s.add(normalize_target(ref), normalize_target(hyp))
    return s.rate


def _overlap(b1, b2) -> float:
    x0, y0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x1, y1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    a = (b1[2] - b1[0]) * (b1[3] - b1[1])
    return inter / max(1, a)


def page_level(recognizer, dataset: str | Path, source_pdf: str, split: str = "test", dpi: float = 300.0,
               beam: int = 0) -> dict:
    d = Path(dataset)
    recs = [r for r in load_jsonl(d / "lines.jsonl") if r["split"] == split]
    by_page: dict[int, list] = defaultdict(list)
    for r in recs:
        by_page[r["page"]].append(r)
    from ..imaging.io import file_sha256
    fh = file_sha256(source_pdf)
    page_rep, body_rep = Report(), Report()
    missed = extra = order_err = total_gt = 0
    times, pages_out = [], []
    for pno in sorted(by_page):
        gt = sorted([r for r in by_page[pno] if r["status"] in TRAINABLE], key=lambda r: r["line_order"])
        if not gt:
            continue
        ref = PageRef(str(source_pdf), pno - 1, "pdf", fh, f"p{pno}")
        page = load_page(ref, dpi)
        t0 = time.time()
        res = ocr_page(page, recognizer, OcrOptions(dpi=dpi, beam=beam))
        times.append(time.time() - t0)
        pred = sorted(res["lines"], key=lambda l: l["order"])
        # match each GT line to the predicted line covering most of it
        used, match = set(), {}
        for g in gt:
            best, bi = 0.0, None
            for i, p in enumerate(pred):
                o = _overlap(g["bbox"], p["bbox"])
                if o > best:
                    best, bi = o, i
            if bi is not None and best > 0.5:
                match[g["id"]] = bi
                used.add(bi)
        missed += sum(1 for g in gt if g["id"] not in match)
        extra += sum(1 for i, p in enumerate(pred) if i not in used and p["text"].strip())
        seq = [match[g["id"]] for g in gt if g["id"] in match]
        order_err += sum(1 for a, b in zip(seq, seq[1:]) if b < a)
        total_gt += len(gt)
        ref_text = "\n".join(g["text"] for g in gt)
        hyp_text = "\n".join(p["text"] for p in pred)
        page_rep.add(ref_text.replace("\n", " "), hyp_text.replace("\n", " "))
        ref_b = " ".join(g["text"] for g in gt if g.get("region_kind") not in HEADER_KINDS)
        hyp_b = " ".join(p["text"] for p in pred if p["kind"] not in HEADER_KINDS)
        body_rep.add(ref_b, hyp_b)
        pages_out.append({"page": pno, "gt_lines": len(gt), "pred_lines": len(pred),
                          "cer": round(Score_rate(ref_text.replace("\n", " "), hyp_text.replace("\n", " ")), 4),
                          "hyp": hyp_text})
    return {"split": split, "pages": len(pages_out), "gt_lines": total_gt, "missed_lines": missed,
            "extra_lines": extra, "reading_order_inversions": order_err,
            "page_text": page_rep.to_json(), "body_text": body_rep.to_json(),
            "seconds_per_page": round(float(np.mean(times)), 2) if times else None,
            "peak_rss_mb": peak_rss_mb(), "per_page": pages_out}


def calibrate(recognizer, dataset: str | Path, split: str = "val") -> dict:
    """Reliability of character confidences on validation lines."""
    import cv2
    d = Path(dataset)
    recs = [r for r in load_jsonl(d / "lines.jsonl") if r["split"] == split and r["status"] in TRAINABLE]
    crops = [cv2.imread(str(d / r["crop"]), cv2.IMREAD_GRAYSCALE) for r in recs]
    dec = recognizer.recognize(crops, [r.get("ref_h") for r in recs])
    bins = np.linspace(0, 1, 11)
    tot = np.zeros(10)
    ok = np.zeros(10)
    from ..text.bidi import logical_to_sweep
    for r, dd in zip(recs, dec):
        ref = logical_to_sweep(normalize_target(r["text"]))
        flags = _hyp_correct(ref, dd.sweep)
        for c, f in zip(dd.char_conf, flags):
            b = min(9, int(c * 10))
            tot[b] += 1
            ok[b] += f
    table = [{"conf": f"{bins[i]:.1f}-{bins[i + 1]:.1f}", "chars": int(tot[i]),
              "accuracy": round(float(ok[i] / tot[i]), 4) if tot[i] else None} for i in range(10)]
    # threshold: lowest bin edge from which every populated bin (>= 10 chars)
    # is at least 95 % accurate; characters below it are flagged as suspicious
    thr = 0.9
    for i in range(10):
        if all(tot[j] < 10 or ok[j] / tot[j] >= 0.95 for j in range(i, 10)):
            thr = float(bins[i])
            break
    ece = float(sum(abs(ok[i] / tot[i] - (bins[i] + 0.05)) * tot[i] for i in range(10) if tot[i]) / max(1, tot.sum()))
    return {"split": split, "chars": int(tot.sum()), "table": table, "suggested_low_conf": thr, "ECE": round(ece, 4)}


def _hyp_correct(ref: str, hyp: str) -> list[int]:
    """1/0 per hypothesis character: is it aligned to an identical reference char."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    flags = [0] * m
    i, j = n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            flags[j - 1] = int(ref[i - 1] == hyp[j - 1])
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return flags


def full_report(model_dir, dataset, source_pdf, split="test", beam=0) -> dict:
    from ..model.runtime import load_recognizer
    rec = load_recognizer(model_dir)
    out = {"model": {"version": rec.info.get("model_version"), "weights_hash": rec.info.get("weights_hash"),
                     "vocab_hash": rec.info.get("vocab_hash"), "n_params": rec.info.get("n_params")},
           "hardware": hardware(), "decoder": f"beam{beam}" if beam > 1 else "greedy",
           "dataset": str(dataset), "split_note": "held-out PAGES of the same book (page-level split); "
           "no second book/edition/scan source was available, so this is not a cross-book test",
           "ground_truth_note": "reference transcriptions were made by Claude (AI) from the page images and "
           "have not been verified by a human; reference errors inflate the measured error"}
    out["line_level"] = line_level(rec, dataset, split, beam)
    out["page_level"] = page_level(rec, dataset, source_pdf, split, beam=beam)
    out["peak_rss_mb"] = peak_rss_mb()
    return out
