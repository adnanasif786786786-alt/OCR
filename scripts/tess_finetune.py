"""Fine-tune Tesseract's Urdu LSTM on this project's Nastaliq lines.

Why
---
Tesseract ships ``urd.traineddata`` (``4.00.00alpha:urd:synth20170629``): an LSTM
trained in 2017 on **synthetic Naskh** text.  The books here are set in
**Nastaliq**, and on the held-out test split that model reads at a character error
rate near 49 % — see ``docs/results/engines_test.json``.  Two things are wrong with
it for this job:

1. it has never seen Nastaliq;
2. its unicharset has **no Arabic comma** (``،`` U+060C), which occurs 379 times in
   the transcriptions, so that character can never be produced, however good the
   image.

Both are fixed the way the upstream project documents: fine-tune the existing LSTM
on real line images of the target script, extending the character set as we go
(tesseract-ocr/tesseract, "Fine tuning for impact" / tesstrain).  Nothing is
downloaded: every binary used here (``lstmtraining``, ``lstmeval``,
``combine_tessdata``, ``unicharset_extractor``, ``merge_unicharsets``,
``combine_lang_model``) ships with the Tesseract installation that
``naqsh.ocr.tesseract`` already finds, and the training data is this project's own
``datasets/``.

What it does
------------
=========  ======================================================================
prepare    every non-test transcribed line -> a line image preprocessed exactly as
           at inference (``naqsh.ocr.tesseract.prepare``), its ``.gt.txt`` and a
           WordStr ``.box`` **in visual left-to-right order** (see ``target_text``);
           plus ``list.train`` / ``list.eval``
charset    unicharset of the ground truth, merged with Tesseract's own urd
           unicharset -> a starter ``urd_nast.traineddata`` (charset extension)
lstmf      ``tesseract ... --psm 13 lstm.train`` -> one ``.lstmf`` record per line
train      ``lstmtraining`` fine-tune from ``urd.lstm``, resumable
finish     ``--stop_training`` -> ``models/tesseract/tessdata/urd_nast.traineddata``
eval       ``lstmeval`` for the base model and the new one on the eval list
=========  ======================================================================

The **test split is never used**: training reads ``train``, evaluation reads
``val``.  ``scripts/bench_engines.py --split test`` then scores the result on lines
neither model has seen.

Usage
-----
    python scripts/tess_finetune.py all                  # the whole pipeline
    python scripts/tess_finetune.py all --iterations 6000
    python scripts/tess_finetune.py train --iterations 2000   # resumes a checkpoint
    python scripts/tess_finetune.py eval
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BASE_LANG = "urd"            # the model we start from
NEW_LANG = "urd_nast"        # the model we build
PSM_TRAIN = 13               # a pre-cropped single line, no page-layout guessing
# Fine-tuning rate.  lstmtraining defaults to 0.001, which is a from-scratch rate: at
# 0.001 this model collapses to empty output within a few hundred iterations (CTC
# collapse to blank — 97.7 % BCER against the base model's 60.1 % on the same lines).
# 0.0001 is what upstream's own tesstrain uses whenever it continues from a model.
FINETUNE_RATE = 0.0001
WORK = ROOT / "runs" / "tess_urd_nast"
TESSDATA_OUT = ROOT / "models" / "tesseract" / "tessdata"

# combine_lang_model insists on reading a radical-stroke table even when the
# character set holds no Han characters at all.  A comments-only file satisfies the
# reader and leaves the table empty, which is correct here.
RADICAL_STROKE = "# This character set has no Han characters; the table is empty by design.\n"

# ---------------------------------------------------------------- charset modes
# Two recipes, both upstream's.  "extend" adds the missing characters to the
# character set, which replaces the output layer and moves the CTC blank, so the net
# has to relearn that layer.  "keep" leaves the trained output layer alone and
# instead writes the training text in characters the base model already knows.
#
# Substitutions for "keep" mode.  The Arabic comma is the one that matters: it occurs
# 315 times in the non-test ground truth and is absent from Tesseract's urd character
# set, while the ASCII comma is *in* that set and occurs zero times in these books —
# so the swap is lossless and can be undone on the model's output (``MAP_BACK``).
SUBST = {
    "،": ",",        # ، Arabic comma      -> ASCII comma   (undone at inference)
    "ٱ": "ا",   # ٱ alef wasla        -> ا alef
    "﴾": "(",        # ﴾ ornate parenthesis
    "﴿": ")",        # ﴿
    "☆": "*",        # ☆ white star
}
# Marks and ligatures with no equivalent in the base character set: dropped from the
# training text (9 + 21 occurrences, all rare).
DROP = set("ٖؐؒؓۚﷺ")
# What a reader of this model's output must undo.  Only the unambiguous one: '(' and
# '*' occur in these books in their own right, so those are not reversed.
MAP_BACK = {",": "،"}


# ----------------------------------------------------------------- charset mode
def mode_file() -> Path:
    return WORK / "mode.json"


def set_mode(keep_charset: bool, native_scale: bool = False) -> None:
    mode_file().write_text(json.dumps({"charset": "keep" if keep_charset else "extend",
                                       "native_scale": bool(native_scale)}), encoding="utf-8")


def mode(args) -> str:
    """"keep" or "extend" — from the flag, checked against what prepare actually wrote."""
    want = "keep" if getattr(args, "keep_charset", False) else "extend"
    if mode_file().is_file():
        had = json.loads(mode_file().read_text(encoding="utf-8")).get("charset")
        if had != want:
            raise SystemExit(
                f"the records in {WORK} were built for charset mode {had!r}, not {want!r}.\n"
                "Re-run the prepare and lstmf steps with the same flag before training.")
    return want


def map_text(text: str) -> str:
    """Ground truth rewritten in characters Tesseract's own urd model can encode."""
    return "".join(SUBST.get(c, c) for c in text if c not in DROP)


def target_text(logical: str) -> str:
    """The ground truth in the order Tesseract's recogniser emits characters.

    Tesseract scans a line image **left to right** and its LSTM emits labels in that
    order; the API turns the result back into logical order on the way out, because
    the language is marked right-to-left.  So the training target must be the visual
    left-to-right string, not the logical one.

    This is not a detail to get wrong: with logical-order targets every sample is
    reversed with respect to its image, the fine-tune cannot learn even twenty lines
    (training error climbs from 66 % to 96 %), and what looks like a bad learning rate
    is really an unlearnable target.  ``naqsh.text.bidi`` already does this mapping for
    the project's own recogniser, which reads the mirrored image instead.
    """
    from naqsh.text.bidi import visual_ltr
    return visual_ltr(logical)


# ------------------------------------------------------------------ text files
def write_lf(path: Path, text: str) -> None:
    r"""Write text with Unix line endings.

    Not cosmetic.  The Tesseract training programs read one file name per line from
    the list files, and a CRLF leaves a stray carriage return inside the name, so
    every record comes back as "Deserialize header failed".  The same stray byte
    inside a ``.box`` file would land in the ground truth and make the line
    unencodable.
    """
    path.write_text(text, encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ binaries
def tess_bin() -> Path:
    from naqsh.ocr import tesseract as T
    b = T.binary()
    if b is None:
        raise SystemExit("Tesseract is not installed (see docs/TESSERACT.md)")
    return b


def tool(name: str) -> Path:
    """A Tesseract training program, from the same folder as tesseract itself."""
    b = tess_bin()
    exe = f"{name}.exe" if b.name.lower().endswith(".exe") else name
    p = b.parent / exe
    if not p.is_file():
        found = shutil.which(name)
        if not found:
            raise SystemExit(
                f"{name} not found next to {b}.\n"
                "The Tesseract training tools are needed; on Windows re-run the\n"
                "installer and tick 'Training tools', on Debian/Ubuntu install\n"
                "tesseract-ocr and the training utilities."
            )
        p = Path(found)
    return p


def run(args: list, cwd: Path | None = None, quiet: bool = False) -> str:
    """Run a training program and return its combined output."""
    proc = subprocess.run([str(a) for a in args], cwd=str(cwd or WORK),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        print(out[-3000:], file=sys.stderr)
        raise SystemExit(f"{Path(str(args[0])).name} failed ({proc.returncode})")
    if not quiet:
        print(out.rstrip()[-2000:])
    return out


# ------------------------------------------------------------------- dataset
def lines_of(split: str) -> list[dict]:
    """[{id, book, crop, truth}] for one split, from datasets/ (shared with the benchmark)."""
    from bench_engines import load_lines
    return load_lines(0, split)


# ------------------------------------------------------------------ step: prepare
def step_prepare(args) -> None:
    """Line images preprocessed as at inference, their ground truth and box files."""
    from PIL import Image

    from naqsh.ocr import tesseract as T

    img_dir = WORK / "lines"
    img_dir.mkdir(parents=True, exist_ok=True)
    keep = getattr(args, "keep_charset", False)
    # Whatever scale the model is taught at, it must be read at: the choice is
    # recorded in the model's sidecar so the engine uses the same one.
    prep = T.with_prep(upscale=1.0) if getattr(args, "native_scale", False) else None
    counts, gt_all, changed = {}, [], 0
    for split, listname in (("train", "list.train"), ("val", "list.eval")):
        items = lines_of(split)
        kept = []
        for it in items:
            with Image.open(it["crop"]) as im:
                proc, _scale = T.prepare(im.copy(), "line", prep)
            stem = img_dir / it["id"]
            proc.save(stem.with_suffix(".png"))
            truth = it["truth"]
            if keep:
                mapped = map_text(truth)
                changed += mapped != truth
                truth = mapped
            gt_all.append(truth)                       # logical order, for the charset
            target = target_text(truth)                # the order the net is taught
            write_lf(stem.with_suffix(".gt.txt"), target + "\n")
            # WordStr box: the whole image is one word string, as tesstrain does for
            # pre-cropped lines.  Box coordinates are bottom-left origin.
            w, h = proc.size
            write_lf(stem.with_suffix(".box"),
                     f"WordStr 0 0 {w} {h} 0 #{target}\n\t {w - 1} 0 {w} {h} 0\n")
            kept.append(f"./lines/{it['id']}.lstmf")
        write_lf(WORK / listname, "\n".join(kept) + "\n")
        counts[split] = len(kept)
    write_lf(WORK / "gt_all.txt", "\n".join(gt_all) + "\n")
    write_lf(WORK / "README.txt",
             "lines/*.box and lines/*.gt.txt hold the ground truth in VISUAL\n"
             "left-to-right order, which is the order Tesseract's recogniser emits\n"
             "characters in and therefore the order it must be taught (see\n"
             "target_text() in scripts/tess_finetune.py).  Read as logical Urdu they\n"
             "look reversed; that is correct.  gt_all.txt keeps the logical order.\n")
    set_mode(keep, getattr(args, 'native_scale', False))
    held = len(lines_of("test"))
    print(f"prepared train={counts['train']} val={counts['val']} lines "
          f"({held} test lines left untouched)")
    if keep:
        print(f"charset mode 'keep': the base character set, {changed} line(s) rewritten "
              f"({''.join(SUBST)} -> {''.join(SUBST.values())}, dropped {''.join(sorted(DROP))})")
    else:
        print("charset mode 'extend': the ground truth is used as written")


# ------------------------------------------------------------------ step: charset
def train_model_name(args) -> str:
    """The ``-l`` name and the traineddata the training runs use."""
    return BASE_LANG if mode(args) == "keep" else NEW_LANG


def step_charset(args) -> None:
    """Extract the base LSTM and, in 'extend' mode, a starter traineddata for the union charset."""
    WORK.mkdir(parents=True, exist_ok=True)
    keep = mode(args) == "keep"
    from naqsh.ocr import tesseract as T

    src = T.tessdata_dir()
    base_td = Path(src) / f"{BASE_LANG}.traineddata" if src else None
    if not base_td or not base_td.is_file():
        raise SystemExit(f"{BASE_LANG}.traineddata not found (see docs/TESSERACT.md)")
    shutil.copy2(base_td, WORK / f"{BASE_LANG}.traineddata")

    # the base model's own pieces: the LSTM to continue from, and its unicharset
    run([tool("combine_tessdata"), "-u", f"{BASE_LANG}.traineddata", f"{BASE_LANG}."], quiet=True)
    base_uni = WORK / f"{BASE_LANG}.lstm-unicharset"
    if not base_uni.is_file():
        raise SystemExit(f"{base_td} carries no LSTM component; it cannot be fine-tuned "
                         "(use the float model from tessdata_best, not tessdata_fast)")

    made = None
    if not keep:
        # ground truth -> unicharset, then the union with the base model's
        run([tool("unicharset_extractor"), "--norm_mode", "2",
             "--output_unicharset", "gt.unicharset", "gt_all.txt"], quiet=True)
        run([tool("merge_unicharsets"), base_uni.name, "gt.unicharset", "merged.unicharset"])

        script_dir = WORK / "script_dir"
        script_dir.mkdir(exist_ok=True)
        write_lf(script_dir / "radical-stroke.txt", RADICAL_STROKE)
        starter = WORK / "starter"
        shutil.rmtree(starter, ignore_errors=True)
        starter.mkdir()
        out = run([tool("combine_lang_model"), "--input_unicharset", "merged.unicharset",
                   "--script_dir", "script_dir", "--lang", NEW_LANG, "--lang_is_rtl",
                   "--output_dir", "starter"], quiet=True)
        made = starter / NEW_LANG / f"{NEW_LANG}.traineddata"
        if not made.is_file():
            print(out[-2000:], file=sys.stderr)
            raise SystemExit("combine_lang_model produced no traineddata")

    # a tessdata folder for the training runs: configs (lstm.train lives there),
    # the base model, and the starter
    td = WORK / "tessdata_train"
    shutil.rmtree(td, ignore_errors=True)
    td.mkdir()
    cfg_src = tess_bin().parent / "tessdata" / "configs"
    if cfg_src.is_dir():
        shutil.copytree(cfg_src, td / "configs")
    else:
        raise SystemExit(f"Tesseract's config files are missing: {cfg_src}")
    shutil.copy2(WORK / f"{BASE_LANG}.traineddata", td)
    if made:
        shutil.copy2(made, td)

    def size_of(path: Path) -> int:
        return int(path.read_text(encoding="utf-8").splitlines()[0])

    if keep:
        print(f"charset: keeping the base character set, {size_of(base_uni)} codes; "
              f"the trained output layer is left alone")
    else:
        print(f"charset: base {size_of(base_uni)} + ground truth {size_of(WORK / 'gt.unicharset')} "
              f"-> {size_of(WORK / 'merged.unicharset')} codes; starter {made.name} ready")


# -------------------------------------------------------------------- step: lstmf
def step_lstmf(args) -> None:
    """One .lstmf training record per line image."""
    td = WORK / "tessdata_train"
    model = train_model_name(args)
    if not (td / f"{model}.traineddata").is_file():
        raise SystemExit("run the charset step first")
    pngs = sorted((WORK / "lines").glob("*.png"))
    if not pngs:
        raise SystemExit("run the prepare step first")
    tess = tess_bin()

    def one(png: Path) -> tuple[Path, str]:
        base = str(png)[:-4]
        proc = subprocess.run(
            [str(tess), str(png), base, "--psm", str(PSM_TRAIN), "-l", model,
             "--tessdata-dir", str(td), "lstm.train"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**__import__("os").environ, "OMP_THREAD_LIMIT": "1"})
        return png, (proc.stdout or "") + (proc.stderr or "")

    t0 = time.time()
    bad = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for png, out in ex.map(one, pngs):
            if not Path(str(png)[:-4] + ".lstmf").is_file():
                bad.append((png.stem, out.strip().splitlines()[-1] if out.strip() else "?"))
    made = len(list((WORK / "lines").glob("*.lstmf")))
    print(f"lstmf: {made}/{len(pngs)} records in {time.time() - t0:.0f}s")
    for stem, why in bad[:10]:
        print(f"  ! {stem}: {why}")
    if bad:
        print(f"  ({len(bad)} line(s) produced no record)")
    # keep the lists honest: drop records that were not produced
    for name in ("list.train", "list.eval"):
        p = WORK / name
        if not p.is_file():
            continue
        rows = [r for r in p.read_text(encoding="utf-8").splitlines()
                if r.strip() and (WORK / r.lstrip("./")).is_file()]
        write_lf(p, "\n".join(rows) + "\n")
        print(f"  {name}: {len(rows)} records")


# -------------------------------------------------------------------- step: train
def _checkpoint() -> Path | None:
    p = WORK / "out" / f"{NEW_LANG}_checkpoint"
    return p if p.is_file() else None


def step_train(args) -> None:
    """Fine-tune the base LSTM on the Nastaliq lines (resumes if a checkpoint exists).

    ``lstmtraining`` block-buffers its output when it is not writing to a console, so
    the progress lines reach ``runs/tess_urd_nast/train.log`` in bursts rather than
    one by one.  A long silence does not mean it has stopped: it checkpoints every
    100 iterations, so ``out/`` shows that it is moving, and the run can be
    interrupted and resumed from the last checkpoint.
    """
    td = WORK / "tessdata_train"
    out = WORK / "out"
    out.mkdir(parents=True, exist_ok=True)
    train_list = WORK / "list.train"
    if not train_list.is_file() or not train_list.read_text(encoding="utf-8").strip():
        raise SystemExit("no training records; run the prepare, charset and lstmf steps first")

    keep = mode(args) == "keep"
    model = train_model_name(args)
    args_ = [tool("lstmtraining"),
             "--model_output", f"out/{NEW_LANG}",
             "--traineddata", f"tessdata_train/{model}.traineddata",
             "--train_listfile", "list.train",
             "--max_iterations", str(args.iterations),
             "--target_error_rate", str(args.target_error_rate),
             "--debug_interval", "0"]
    if (WORK / "list.eval").is_file() and (WORK / "list.eval").read_text(encoding="utf-8").strip():
        args_ += ["--eval_listfile", "list.eval"]
    ckpt = _checkpoint()
    if ckpt and not args.restart:
        # the checkpoint carries its own learning rates; let it keep them
        args_ += ["--continue_from", f"out/{NEW_LANG}_checkpoint"]
        if args.learning_rate:
            args_ += ["--learning_rate", str(args.learning_rate)]
        print(f"resuming from {ckpt.name}")
    else:
        args_ += ["--continue_from", f"{BASE_LANG}.lstm",
                  "--learning_rate", str(args.learning_rate or FINETUNE_RATE),
                  "--reset_learning_rate"]
        if not keep:
            # charset extension: same weights, new character set -> lstmtraining
            # remaps the output layer (and the CTC blank) from the old one
            args_ += ["--old_traineddata", f"{BASE_LANG}.traineddata"]
        print(f"starting from {BASE_LANG}.lstm, charset mode {mode(args)!r}, "
              f"learning rate {args.learning_rate or FINETUNE_RATE}")

    log = WORK / "train.log"
    t0 = time.time()
    proc = subprocess.Popen([str(a) for a in args_], cwd=str(WORK), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(str(a) for a in args_)}\n")
        for raw in proc.stdout:
            fh.write(raw)
            if "At iteration" in raw or "Finished" in raw or "error" in raw.lower():
                print(raw.rstrip())
    rc = proc.wait()
    print(f"lstmtraining finished rc={rc} in {(time.time() - t0) / 60:.1f} min; log {log}")
    if rc != 0:
        raise SystemExit(rc)


# ------------------------------------------------------------------- step: finish
def step_finish(args) -> None:
    """Freeze the checkpoint into a traineddata the app can load."""
    if not _checkpoint():
        raise SystemExit("no checkpoint to freeze; run the train step first")
    TESSDATA_OUT.mkdir(parents=True, exist_ok=True)
    tmp = WORK / f"{NEW_LANG}.traineddata"
    run([tool("lstmtraining"), "--stop_training",
         "--continue_from", f"out/{NEW_LANG}_checkpoint",
         "--traineddata", f"tessdata_train/{train_model_name(args)}.traineddata",
         "--model_output", tmp.name])
    if not tmp.is_file():
        raise SystemExit("--stop_training produced no traineddata")

    # --stop_training copies the base model's version string, so a fine-tune would
    # claim to be "4.00.00alpha:urd:synth20170629".  Stamp what it really is: this
    # model is a derivative, and `combine_tessdata -d` should say so by itself.
    base_version = "unknown"
    vf = WORK / f"{BASE_LANG}.version"
    if vf.is_file():
        base_version = vf.read_text(encoding="utf-8").strip().replace(":", "-")
    stamp = WORK / f"{NEW_LANG}.version"
    write_lf(stamp, f"naqsh-{NEW_LANG}:{mode(args)}-charset:from-{base_version}:"
                    f"{time.strftime('%Y%m%d')}\n")
    run([tool("combine_tessdata"), "-o", tmp.name, stamp.name], quiet=True)
    for leftover in WORK.glob(f"{NEW_LANG}.traineddata.__tmp__*"):
        leftover.unlink()          # combine_tessdata -o leaves its scratch file behind

    dest = TESSDATA_OUT / f"{NEW_LANG}.traineddata"
    shutil.copy2(tmp, dest)
    # What a reader of this model has to know, written beside it so that the engine
    # does not have to carry per-model knowledge in its code:
    #   prep      the model must be read at the scale it was taught at;
    #   map_back  in 'keep' mode it writes an ASCII comma where the book has an
    #             Arabic one, because that is how it was taught.
    stored = json.loads(mode_file().read_text(encoding="utf-8")) if mode_file().is_file() else {}
    side: dict = {"trained_by": "scripts/tess_finetune.py",
                  "base_model": BASE_LANG,
                  "charset": stored.get("charset", "keep")}
    if stored.get("native_scale"):
        side["prep"] = {"upscale": 1.0}
    if mode(args) == "keep":
        side["map_back"] = MAP_BACK
    sidecar = TESSDATA_OUT / f"{NEW_LANG}.map.json"
    write_lf(sidecar, json.dumps(side, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {sidecar.name}: {json.dumps(side, ensure_ascii=False)}")
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    print(run([tool("combine_tessdata"), "-d", str(dest)], quiet=True).rstrip())


# --------------------------------------------------------------------- step: eval
def _lstmeval(model: str, traineddata: str, listfile: str = "list.eval") -> dict:
    out = run([tool("lstmeval"), "--model", model, "--traineddata", traineddata,
               "--eval_listfile", listfile], quiet=True)
    res = {"model": model}
    for raw in out.splitlines():
        if "BCER eval" in raw or "Eval Char error rate" in raw:
            res["line"] = raw.strip()
    for key, token in (("cer", "BCER eval="), ("wer", "BWER eval=")):
        if token in out:
            tail = out.split(token, 1)[1]
            num = tail.split()[0].rstrip("%,")
            try:
                res[key] = float(num) / 100.0
            except ValueError:
                pass
    return res


def step_eval(args) -> None:
    """Character/word error of the base model and the fine-tuned one on the val split.

    ``lstmeval`` runs the recogniser alone on the stored line records, so these
    figures compare the two models on equal footing but are *not* the app's numbers:
    for those run ``scripts/bench_engines.py --split test``, which goes through the
    whole engine (layout, preprocessing, word boxes) on lines neither model saw.
    """
    if not (WORK / "list.eval").is_file():
        raise SystemExit("no eval list; run the prepare and lstmf steps first")
    rows = []
    base = _lstmeval(f"{BASE_LANG}.lstm", f"{BASE_LANG}.traineddata")
    base["label"] = f"{BASE_LANG} (Tesseract's own, Naskh-trained)"
    rows.append(base)
    dest = TESSDATA_OUT / f"{NEW_LANG}.traineddata"
    if dest.is_file():
        shutil.copy2(dest, WORK / f"{NEW_LANG}.traineddata")
        # the character set the model was trained against, which in 'keep' mode is
        # the base model's own, not a urd_nast one (there is none)
        new = _lstmeval(f"{NEW_LANG}.traineddata",
                        f"tessdata_train/{train_model_name(args)}.traineddata")
        new["label"] = f"{NEW_LANG} (fine-tuned here)"
        rows.append(new)
    for r in rows:
        cer = f"{r['cer']:.4f}" if "cer" in r else "?"
        wer = f"{r['wer']:.4f}" if "wer" in r else "?"
        print(f"{r['label']:44s} cer={cer} wer={wer}")
    (WORK / "lstmeval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print("written", WORK / "lstmeval.json")


# ---------------------------------------------------------------------- main
STEPS = {"prepare": step_prepare, "charset": step_charset, "lstmf": step_lstmf,
         "train": step_train, "finish": step_finish, "eval": step_eval}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--iterations", type=int, default=4000)
    ap.add_argument("--target-error-rate", type=float, default=0.5,
                    dest="target_error_rate", help="stop early below this training BCER (%%)")
    ap.add_argument("--learning-rate", type=float, default=0.0, dest="learning_rate",
                    help=f"0 = {FINETUNE_RATE} when starting from the base model, and the "
                         "rate stored in the checkpoint when resuming")
    ap.add_argument("--native-scale", action="store_true", dest="native_scale",
                    help="feed the line crops at their own resolution instead of resampling "
                         "them to the inference default, so Tesseract resamples once not twice")
    ap.add_argument("--keep-charset", action="store_true", dest="keep_charset",
                    help="do not extend the character set: keep the trained output layer and "
                         "write the training text in characters the base model knows "
                         f"({''.join(SUBST)} -> {''.join(SUBST.values())}), undoing the "
                         "reversible ones on the model's output")
    ap.add_argument("--jobs", type=int, default=8, help="parallel lstmf generation")
    ap.add_argument("--restart", action="store_true",
                    help="ignore an existing checkpoint and fine-tune from the base model")
    a = ap.parse_args(argv)

    WORK.mkdir(parents=True, exist_ok=True)
    order = ["prepare", "charset", "lstmf", "train", "finish", "eval"] if a.step == "all" \
        else [a.step]
    for name in order:
        print(f"\n--- {name} " + "-" * (60 - len(name)))
        STEPS[name](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
