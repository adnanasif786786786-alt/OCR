"""Page-level benchmark (segmentation + recognition) on the UNSEEN test pages of every book.

Usage (from project root):
    python scripts/benchmark_pages.py OUT_JSON MODEL_DIR [MODEL_DIR ...]

Pages are read from datasets/<book>/pages/*.png (the same page images the line crops came from),
because not every book has its source PDF in this project. For each page the full pipeline
(segmentation -> recognition) runs; predicted lines are matched to ground-truth lines by bbox
overlap (> 0.5), the same rule as naqsh.eval.evaluate.page_level. Page CER/WER are computed on the
concatenated page text. Only the "test" split is scored.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from PIL import Image  # noqa: E402

from naqsh.data.schema import TRAINABLE, load_jsonl  # noqa: E402
from naqsh.eval.evaluate import _overlap  # noqa: E402
from naqsh.eval.metrics import Report  # noqa: E402
from naqsh.imaging.io import PageImage, PageRef  # noqa: E402
from naqsh.model.runtime import load_recognizer  # noqa: E402
from naqsh.pipeline import OcrOptions, ocr_page  # noqa: E402

DATASETS = ["hajj_guide", "namaz", "aulad", "ittihad", "qurbani", "panj_more"]


def page_image(path: Path) -> PageImage:
    im = Image.open(path).convert("RGB")
    dpi = float((Image.open(path).info.get("dpi") or (300, 300))[0] or 300)
    return PageImage(PageRef(str(path), 0, "image", "", path.name), im, dpi)


def bench_model(model_dir: str) -> dict:
    rec = load_recognizer(model_dir, backend="numpy")
    overall = Report()
    stats_all = dict(pages=0, gt_lines=0, missed=0, extra=0, order_errors=0, exact_pages=0)
    per = {}
    for ds in DATASETS:
        d = ROOT / "datasets" / ds
        recs = [r for r in load_jsonl(d / "lines.jsonl") if r["split"] == "test"]
        by_page: dict[int, list] = defaultdict(list)
        for r in recs:
            by_page[r["page"]].append(r)
        dsrep = Report()
        st = dict(pages=0, gt_lines=0, missed=0, extra=0, order_errors=0, exact_pages=0)
        for pno in sorted(by_page):
            gt = sorted([r for r in by_page[pno] if r["status"] in TRAINABLE], key=lambda r: r["line_order"])
            if not gt:
                continue
            page = page_image(d / gt[0]["page_image"])
            res = ocr_page(page, rec, OcrOptions(dpi=page.dpi, beam=0))
            pred = sorted(res["lines"], key=lambda l: l["order"])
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
            missed = sum(1 for g in gt if g["id"] not in match)
            extra = sum(1 for i, p in enumerate(pred) if i not in used and p["text"].strip())
            seq = [match[g["id"]] for g in gt if g["id"] in match]
            order = sum(1 for a, b in zip(seq, seq[1:]) if b < a)
            ref_text = " ".join(g["text"] for g in gt)
            hyp_text = " ".join(p["text"] for p in pred)
            dsrep.add(ref_text, hyp_text)
            overall.add(ref_text, hyp_text)
            st["pages"] += 1
            st["gt_lines"] += len(gt)
            st["missed"] += missed
            st["extra"] += extra
            st["order_errors"] += order
            st["exact_pages"] += int(ref_text.strip() == hyp_text.strip())
        per[ds] = {"CER": dsrep.to_json()["CER"]["rate"], "WER": dsrep.to_json()["WER"]["rate"], **st}
        for k in stats_all:
            stats_all[k] += st[k]
        print(f"  {ds}: pages={st['pages']} CER={per[ds]['CER']*100:.2f}% WER={per[ds]['WER']*100:.2f}%", flush=True)
    j = overall.to_json()
    return {"model_dir": model_dir, "overall": {"CER": j["CER"]["rate"], "WER": j["WER"]["rate"], **stats_all},
            "per_dataset": per}


def main() -> None:
    out = Path(sys.argv[1])
    models = sys.argv[2:]
    result = {"split": "test", "input": "datasets/<book>/pages/*.png", "decoder": "greedy", "backend": "numpy",
              "models": {}}
    for m in models:
        print("page-level:", m, flush=True)
        result["models"][m] = bench_model(m)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in models:
        o = result["models"][m]["overall"]
        print(f"{m}: pages={o['pages']} CER={o['CER']*100:.2f}% WER={o['WER']*100:.2f}% "
              f"missed={o['missed']} extra={o['extra']} order_err={o['order_errors']} "
              f"exact_pages={o['exact_pages']}/{o['pages']}", flush=True)


if __name__ == "__main__":
    main()
