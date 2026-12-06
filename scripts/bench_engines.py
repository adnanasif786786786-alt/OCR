"""Measure every OCR engine on the transcribed lines in ``datasets/``.

Numbers reported
----------------
``cer``       character error rate of the line reading (naqsh.eval.metrics).
``cer_ns``    the same with spaces removed — separates letter errors from the
              spurious word breaks that Nastaliq print causes.
``word_hit``  share of ground-truth words that an exact-word search finds in the
              reading (naqsh.text.wordmatch).  This is the number the
              "look up one word" feature lives or dies by.
``word_fp``   tokens the reading has that no ground-truth word matches — how much
              noise a word search has to sift through.

Usage
-----
    python scripts/bench_engines.py --split test --engine builtin tesseract
    python scripts/bench_engines.py --engine tesseract --grid        # tune Tesseract
    python scripts/bench_engines.py --split test --all --out docs/results/engines.json

    # Tesseract's own Urdu model against the Nastaliq fine-tune (scripts/tess_finetune.py)
    python scripts/bench_engines.py --split test --engine tesseract \
        --tess-model urd urd_nast --out docs/results/tess_finetune.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from naqsh.eval.metrics import Score                       # noqa: E402
from naqsh.text import wordmatch as W                      # noqa: E402
from naqsh.text.normalize import normalize_target          # noqa: E402

ENGINES = ("tesseract", "builtin", "easyocr")


# --------------------------------------------------------------------- dataset
def load_lines(limit: int = 0, split: str = "test", seed: int = 7) -> list[dict]:
    """Transcribed lines with their crop and ground truth, sampled evenly per book."""
    books = sorted(p for p in (ROOT / "datasets").iterdir() if (p / "transcription.tsv").exists())
    out: list[dict] = []
    per = max(1, limit // max(1, len(books))) if limit else 0
    for b in books:
        splits = {}
        jl = b / "lines.jsonl"
        if jl.exists():
            for raw in jl.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    d = json.loads(raw)
                    splits[d["id"]] = d.get("split", "train")
        rows = []
        with (b / "transcription.tsv").open(encoding="utf-8", newline="") as fh:
            for r in csv.reader(fh, delimiter="\t"):
                if len(r) < 3 or r[2] != "transcribed" or not r[1].strip():
                    continue
                if split != "all" and splits.get(r[0], "train") != split:
                    continue
                crop = b / "lines" / f"{r[0]}.png"
                if crop.exists():
                    rows.append({"id": r[0], "book": b.name, "crop": crop, "truth": r[1].strip()})
        random.Random(seed).shuffle(rows)
        out += rows[:per] if per else rows
    return out


# --------------------------------------------------------------------- engines
def _tesseract_runner(psm: int | None = None, model: str | None = None, **prep_kw):
    from PIL import Image

    from naqsh.ocr import tesseract as T
    if not T.available():
        raise SystemExit("Tesseract (Urdu) is not installed: " + json.dumps(T.info()))
    name = model or T.lang()
    if name not in T.languages():
        raise SystemExit(f"Tesseract model {name!r} is not installed; have {T.languages()}")
    prep = T.with_prep(**prep_kw) if prep_kw else None

    def run(item):
        with Image.open(item["crop"]) as im:
            r = T.read_line(im.copy(), model=name, prep=prep) if psm in (None, T.PSM_LINE) else \
                T.read_image(im.copy(), model=name, psm=psm, prep=prep, mode="line")
        if "text" in r:
            return r["text"], r.get("words", [])
        words = [w for ln in r["lines"] for w in ln["words"]]
        return " ".join(w["text"] for w in words), words
    return run, f"tesseract-{name}{'' if psm is None else f' psm{psm}'}"


def _builtin_runner(model_dir: str):
    from PIL import Image

    from naqsh.cli import _line_ink
    from naqsh.model.runtime import load_recognizer
    rec = load_recognizer(model_dir)

    def run(item):
        with Image.open(item["crop"]) as im:
            crop = _line_ink(im.copy())
        d = rec.recognize([crop])[0]
        return d.text, [{"text": t, "conf": d.conf} for t in W.tokens(d.text)]
    return run, "built-in " + str(rec.info.get("model_version"))


def _easyocr_runner():
    from PIL import Image

    from naqsh.gui import pretrained
    if not pretrained.available():
        raise SystemExit("EasyOCR environment (.venv_ocr313) not found")

    def run(item):
        with Image.open(item["crop"]) as im:
            r = pretrained.read_crops([im.copy().convert("RGB")])
        if not r:
            return "", []
        return r[0]["text"], [{"text": t, "conf": r[0]["conf"]} for t in W.tokens(r[0]["text"])]
    return run, "easyocr-ur"


def runner(engine: str, model_dir: str, psm: int | None = None, **prep_kw):
    if engine == "tesseract":
        return _tesseract_runner(psm, **prep_kw)
    prep_kw.pop("model", None)
    if engine == "builtin":
        return _builtin_runner(model_dir)
    if engine == "easyocr":
        return _easyocr_runner()
    raise ValueError(engine)


# ---------------------------------------------------------------------- score
def score(results: list[dict], mode: str = W.DEFAULT_MODE) -> dict:
    cer, cer_ns = Score(), Score()
    found = total = fp = hyp_tokens = 0
    for r in results:
        ref, hyp = normalize_target(r["truth"]), normalize_target(r["hyp"])
        cer.add(ref, hyp)
        cer_ns.add(ref.replace(" ", ""), hyp.replace(" ", ""))
        gt = [w for w in W.tokens(ref) if W.key(w, mode)]
        words = r["words"] or [{"text": t} for t in W.tokens(hyp)]
        total += len(gt)
        hyp_tokens += len(words)
        matched_idx: set[int] = set()
        for gw in gt:
            hits = W.find_in_line_words(words, gw, mode=mode)
            if hits:
                found += 1
                for h in hits:
                    matched_idx.update(range(h.word_index, h.word_index + h.n_tokens))
        fp += len(words) - len(matched_idx)
    return {"lines": len(results), "cer": round(cer.rate, 4), "cer_ns": round(cer_ns.rate, 4),
            "word_hit": round(found / max(1, total), 4), "words": total,
            "word_fp": round(fp / max(1, hyp_tokens), 4),
            "secs_per_line": round(sum(r["secs"] for r in results) / max(1, len(results)), 3)}


def measure(items, run, jobs: int) -> list[dict]:
    def one(item):
        t0 = time.time()
        try:
            text, words = run(item)
        except Exception as e:
            text, words = "", []
            print(f"  ! {item['id']}: {type(e).__name__}: {e}", file=sys.stderr)
        return {**item, "hyp": text, "words": words, "secs": time.time() - t0}
    if jobs <= 1:
        return [one(i) for i in items]
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(one, items))


# Tesseract tuning grid (preprocess + page-segmentation mode).
GRID = [
    ("native, psm7",      dict(upscale=1.0),                               7),
    ("h40, psm7",         dict(line_target_h=40),                          7),
    ("h64, psm7",         dict(line_target_h=64),                          7),
    ("h80, psm7",         dict(line_target_h=80),                          7),
    ("h96, psm7",         dict(line_target_h=96),                          7),
    ("h80, psm13",        dict(line_target_h=80),                         13),
    ("h80, psm6",         dict(line_target_h=80),                          6),
    ("h80 otsu, psm7",    dict(line_target_h=80, binarize="otsu"),         7),
    ("h80 adapt, psm7",   dict(line_target_h=80, binarize="adaptive"),     7),
    ("h80 med3, psm7",    dict(line_target_h=80, median=3),                7),
    ("h80 nopad, psm7",   dict(line_target_h=80, pad=0),                   7),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", nargs="*", default=["tesseract"], choices=list(ENGINES))
    ap.add_argument("--all", action="store_true", help="every engine that is installed")
    ap.add_argument("--grid", action="store_true", help="Tesseract preprocess/psm grid")
    ap.add_argument("--tess-model", nargs="*", default=[], dest="tess_model", metavar="LANG",
                    help="Tesseract language file(s) to measure, e.g. 'urd urd_nast' to compare "
                         "Tesseract's own Urdu model with the Nastaliq fine-tune "
                         "(default: whichever one the app picks). Add '@native' to a name to "
                         "read it at the crops' own resolution, e.g. 'urd urd@native urd_nast'")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--lines", type=int, default=0, help="0 = every line of the split")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--mode", default=W.DEFAULT_MODE, choices=list(W.MODES))
    ap.add_argument("--model", default=str(ROOT / "models" / "default"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    items = load_lines(a.lines, a.split)
    if not items:
        print(f"no transcribed lines in split {a.split!r}", file=sys.stderr)
        return 2
    books = sorted({i["book"] for i in items})
    print(f"{len(items)} lines, split={a.split}, books={', '.join(books)}", flush=True)
    report = {"split": a.split, "lines": len(items), "mode": a.mode, "runs": []}

    plan: list[tuple] = []
    if a.grid:
        plan = [(f"tesseract {name}", "tesseract", dict(prep, psm=psm)) for name, prep, psm in GRID]
    else:
        engines = list(ENGINES) if a.all else a.engine
        for e in engines:
            if e == "tesseract" and a.tess_model:
                for m in a.tess_model:
                    # "urd@native" = that model read at the crops' own resolution, so the
                    # fine-tune can be separated from the preprocessing change that came
                    # with it.  Plain "urd" uses whatever the model itself asks for.
                    name, _, how = m.partition("@")
                    kw: dict = {"model": name}
                    if how == "native":
                        kw["upscale"] = 1.0
                    elif how:
                        raise SystemExit(f"unknown model option {how!r} (only 'native')")
                    plan.append((f"tesseract {m}", "tesseract", kw))
            else:
                plan.append((e, e, {}))

    for label, engine, kw in plan:
        psm = kw.pop("psm", None)
        try:
            run, name = runner(engine, a.model, psm, **kw)
        except SystemExit as e:
            print(f"{label:28s} skipped: {e}", flush=True)
            continue
        jobs = 1 if engine == "easyocr" else a.jobs
        res = measure(items, run, jobs)
        s = score(res, a.mode)
        s.update(label=label, engine=name, config=dict(kw, psm=psm) if engine == "tesseract" else {})
        report["runs"].append(s)
        print(f"{label:28s} cer={s['cer']:.3f} cer_ns={s['cer_ns']:.3f} "
              f"word_hit={s['word_hit']:.3f} word_fp={s['word_fp']:.3f} {s['secs_per_line']:.2f}s/line",
              flush=True)

    if report["runs"]:
        best = max(report["runs"], key=lambda r: r["word_hit"])
        print(f"\nbest exact-word recall: {best['label']}  ({best['word_hit']:.3f})")
        report["best"] = best["label"]
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print("written", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
