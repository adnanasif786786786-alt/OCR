"""Line-level benchmark of OCR recognizers on the UNSEEN test split of every book dataset.

Usage (from project root):
    python scripts/benchmark_panj.py OUT_JSON MODEL_DIR [MODEL_DIR ...]

Uses the same code path for every model (naqsh.eval.evaluate.line_level, NumPy backend,
greedy decoding). Only the split "test" is scored; the validation split is not used.
Aggregated numbers are computed from summed edit counts (S, D, I, N), not by averaging rates.
Also checks whether any test reference text appears verbatim in the train/val references.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from naqsh.data.schema import TRAINABLE, load_jsonl  # noqa: E402
from naqsh.eval.evaluate import line_level  # noqa: E402
from naqsh.model.runtime import load_recognizer  # noqa: E402

DATASETS = ["hajj_guide", "namaz", "aulad", "ittihad", "qurbani", "panj_more"]
COUNT_KEYS = ["CER", "CER_no_diacritics", "CER_no_spaces", "WER"]


def _sum_block(blocks: list[dict]) -> dict:
    out = {"lines": sum(b["lines"] for b in blocks), "exact_lines": sum(b["exact_lines"] for b in blocks)}
    for k in COUNT_KEYS:
        c = {x: sum(b[k][x] for b in blocks) for x in ("S", "D", "I", "N")}
        errors = c["S"] + c["D"] + c["I"]
        out[k] = {**c, "rate": round(errors / max(1, c["N"]), 5)}
    out["exact_rate"] = round(out["exact_lines"] / max(1, out["lines"]), 5)
    return out


def leakage_report() -> dict:
    test_texts: dict[str, list[str]] = {}
    train_texts: set[str] = set()
    for ds in DATASETS:
        d = ROOT / "datasets" / ds
        for r in load_jsonl(d / "lines.jsonl"):
            if r.get("status") not in TRAINABLE:
                continue
            if r["split"] == "test":
                test_texts.setdefault(ds, []).append(r["text"])
            elif r["split"] in ("train", "val"):
                train_texts.add(r["text"])
    total = sum(len(v) for v in test_texts.values())
    hits = {ds: sum(1 for t in v if t in train_texts) for ds, v in test_texts.items()}
    return {"test_lines": total, "test_lines_with_identical_train_text": sum(hits.values()),
            "per_dataset": hits}


def bench(model_dir: str) -> dict:
    rec = load_recognizer(model_dir, backend="numpy")
    per = {}
    for ds in DATASETS:
        rep = line_level(rec, ROOT / "datasets" / ds, split="test", beam=0)
        per[ds] = {k: v for k, v in rep.items() if k != "rows"}
    overall_blocks = [per[ds]["all_lines"] for ds in DATASETS]
    body_blocks = [per[ds]["body_lines"] for ds in DATASETS]
    return {"model_dir": model_dir,
            "overall_all_lines": _sum_block(overall_blocks),
            "overall_body_lines": _sum_block(body_blocks),
            "per_dataset": {ds: _sum_block([per[ds]["all_lines"]]) for ds in DATASETS}}


def main() -> None:
    out_path = Path(sys.argv[1])
    models = sys.argv[2:]
    result = {"datasets": DATASETS, "split": "test", "decoder": "greedy", "backend": "numpy",
              "leakage_check": leakage_report(), "models": {}}
    for m in models:
        print("benchmarking", m, flush=True)
        result["models"][m] = bench(m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in models:
        o = result["models"][m]["overall_all_lines"]
        print(f"{m}: lines={o['lines']} CER={o['CER']['rate']*100:.2f}% WER={o['WER']['rate']*100:.2f}% "
              f"exact={o['exact_lines']}/{o['lines']} ({o['exact_rate']*100:.1f}%)", flush=True)
    print("leakage:", result["leakage_check"]["test_lines_with_identical_train_text"], "of",
          result["leakage_check"]["test_lines"], "test lines have identical train/val text", flush=True)


if __name__ == "__main__":
    main()
