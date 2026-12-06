"""Command line interface.  Run ``python -m naqsh --help``.

All commands work without network access; the network guard is active for
every command (loopback only, for the local GUI).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import offline
from .brand import app_name, version

def default_model_dir() -> Path:
    """NAQSH_MODEL_DIR → <exe folder>/models/default (installed app) → <repo>/models/default."""
    import os
    if os.environ.get("NAQSH_MODEL_DIR"):
        return Path(os.environ["NAQSH_MODEL_DIR"])
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "models" / "default"
    return Path(__file__).resolve().parent.parent / "models" / "default"


DEFAULT_MODEL_DIR = default_model_dir()


def _model_dir(a) -> Path:
    return Path(a.model) if getattr(a, "model", None) else DEFAULT_MODEL_DIR


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------ commands

def _line_ink(im):
    """Ink crop (0=paper, 255=ink) for either a normal photo of a line (dark
    text on light paper) or an already-inked crop (light strokes on a dark
    background, as stored by the dataset builder)."""
    import numpy as np

    from .imaging.preprocess import ink_map
    g = np.asarray(im.convert("L"))
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    if np.median(border) < 60:                       # dark border = already an ink crop
        return np.asarray(im.convert("L")).astype(np.uint8)
    return ink_map(im.convert("RGB"))


def cmd_infer(a):
    """Recognise line images (or whole pages with --page) → UTF-8 text."""
    import cv2
    import numpy as np
    from PIL import Image

    from .model.runtime import load_recognizer
    rec = load_recognizer(_model_dir(a), a.backend)
    outs = []
    for img_path in a.images:
        if a.page:
            from .imaging.io import list_pages, load_page
            from .pipeline import OcrOptions, ocr_page, page_text
            for ref in list_pages([img_path]):
                res = ocr_page(load_page(ref, a.dpi), rec, OcrOptions(beam=a.beam))
                outs.append(page_text(res))
        else:
            im = Image.open(img_path)
            crop = _line_ink(im)
            ys, xs = np.nonzero(crop > 40)
            if ys.size:
                crop = crop[max(0, ys.min() - 3):ys.max() + 4, max(0, xs.min() - 3):xs.max() + 4]
            d = rec.recognize([crop], beam=a.beam)[0]
            outs.append(d.text)
            if a.verbose:
                print(f"# {img_path}: conf {d.conf:.3f} min {d.min_conf:.3f}", file=sys.stderr)
    text = "\n".join(outs) + "\n"
    if a.out:
        from .project.store import atomic_write
        atomic_write(a.out, text)
        print(f"wrote {a.out} ({len(text)} chars, UTF-8)")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(text)


def cmd_ocr(a):
    from .model.runtime import ModelMissingError, find_model, load_recognizer
    from .project.store import BookQueue, Project
    proj_dir = Path(a.project)
    p = Project(proj_dir, create=True)
    for inp in a.inputs:
        ids = p.add_document(inp, a.pages, copy=not a.no_copy)
        print(f"added {len(ids)} pages from {inp}")
    try:
        rec = load_recognizer(_model_dir(a))
    except ModelMissingError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(3)
    q = BookQueue(p, rec, str(find_model(_model_dir(a))), {"beam": a.beam},
                  progress=lambda d: print(f"  page {d.get('page_id')}: {d.get('state')} {d.get('error', '')}"))
    try:
        stats = q.run(dpi=a.dpi)
    except KeyboardInterrupt:
        q.pause()
        print("paused; run the same command again to resume")
        return
    _print({k: v for k, v in stats.items()})


def _pages_for_export(p, run_id, verified_only: bool = False):
    out = []
    for row in p.pages():
        lines = p.page_lines(run_id, row["id"])
        if verified_only:   # keep only lines a person has checked; unchecked lines are left out
            lines = [l for l in lines if l.get("verified")]
        res = p.result(run_id, row["id"]) or {}
        out.append({"page_id": row["id"], "label": row["label"], "width": res.get("width"),
                    "height": res.get("height"), "lines": lines, "existing_text_layer": res.get("existing_text_layer", {}),
                    "page_index": row["page_index"], "doc_id": row["doc_id"]})
    return out


def cmd_export(a):
    from .export import text as tx
    from .project.store import Project, atomic_write
    p = Project(a.project)
    run_id = a.run or p.latest_run()
    if not run_id:
        print("no OCR run in this project", file=sys.stderr)
        sys.exit(2)
    pages = _pages_for_export(p, run_id)
    status = p.status_report(run_id)
    blank = [pg for pg in pages if not [l for l in pg["lines"] if (l.get("text") or "").strip()]]
    if blank:
        # a page that yielded nothing must not be indistinguishable from a blank page
        which = ", ".join(str(pg.get("page_index", 0) + 1) for pg in blank[:12])
        print(f"NOTE: {len(blank)} page(s) produced no text: {which}"
              f"{' …' if len(blank) > 12 else ''}. They may be blank, picture-only, or "
              f"unreadable; --mark-empty-pages writes a marker into txt/html output.",
              file=sys.stderr)
    out = Path(a.out)
    if a.mark_suspicious and a.format != "html":
        # only to_html() marks them; silently writing an unmarked file would let
        # someone proofread a copy they believe has the uncertain lines flagged
        print(f"WARNING: --mark-suspicious only affects --format html, not {a.format}; "
              "the file is written without marks (every line's confidence and "
              "'suspicious' flag are in --format json)", file=sys.stderr)
    if a.format == "txt":
        atomic_write(out, tx.to_txt(pages, include_headers=not a.no_headers,
                                    mark_empty=a.mark_empty_pages))
    elif a.format == "json":
        atomic_write(out, tx.to_json(pages, {"run_id": run_id, "status": status}))
    elif a.format == "html":
        atomic_write(out, tx.to_html(pages, title=a.title or "", mark_suspicious=a.mark_suspicious))
    elif a.format == "book-html":
        chapters = json.loads(Path(a.chapters).read_text(encoding="utf-8")) if a.chapters else []
        opt = tx.BookOptions(exclude_footnotes=not a.keep_footnotes, exclude_page_numbers=not a.keep_page_numbers,
                             exclude_running_headers=not a.keep_headers,
                             exclude_toc_pages=[int(x) for x in a.toc_pages.split(",") if x] if a.toc_pages else [],
                             chapters=chapters)
        html_doc, excluded = tx.to_book_html(pages, opt, a.title or "")
        if a.preview:
            _print(excluded)
            return
        atomic_write(out, html_doc)
        print(f"excluded {len(excluded)} items (use --preview to list them)")
    elif a.format == "docx":
        from .export.docx import to_docx
        to_docx(pages, out, include_headers=not a.no_headers, title=a.title or "")
    elif a.format == "pdf":
        from .export.pdf import write_searchable_pdf
        from .imaging.io import load_page
        items = []
        for pg in pages:
            ref = p.page_ref(pg["page_id"])
            img = load_page(ref, a.dpi)
            items.append({"image": img.image, "lines": pg["lines"],
                          "source_pdf": ref.source if ref.kind == "pdf" else None, "page_index": ref.page_index,
                          "existing_text_chars": img.meta.get("existing_text", {}).get("chars", 0)})
        write_searchable_pdf(items, out, dpi=a.dpi, keep_vector=True if a.keep_vector else None)
    if status["pending"] or status["error"]:
        print(f"WARNING: {status['pending']} pending and {status['error']} failed pages are missing from the export",
              file=sys.stderr)
    print(f"wrote {out}")


def cmd_train(a):
    from .model.crnn import ModelConfig
    from .model.train import TrainConfig, Trainer
    cfgp = Path(a.run) / "config.json"
    if cfgp.exists() and not a.dataset:
        cfg = TrainConfig(**json.loads(cfgp.read_text(encoding="utf-8")))
        if a.steps:
            cfg.steps = a.steps
    else:
        if not a.dataset:
            print("--dataset is required for a new run", file=sys.stderr)
            sys.exit(2)
        mc = ModelConfig(xscale=a.xscale, lstm_layers=a.lstm_layers, lstm_hidden=a.lstm_hidden,
                         channels=tuple(int(x) for x in a.channels.split(",")), dropout=a.dropout)
        cfg = TrainConfig(datasets=a.dataset, out=a.run, seed=a.seed, batch=a.batch, lr=a.lr,
                          steps=a.steps or 4000, eval_every=a.eval_every, synth_ratio=a.synth_ratio,
                          fonts=a.fonts, augment=a.augment, word_mix=a.word_mix, model=mc.to_json(),
                          init_from=a.init_from)
    res = Trainer(cfg, log=lambda *x: print(*x, flush=True)).fit()
    _print(res)


def cmd_validate(a):
    from .model.crnn import CRNN
    from .model.runtime import NumpyRecognizer
    from .eval.evaluate import line_level
    rec = NumpyRecognizer(CRNN.load(Path(a.run) / a.which))
    for d in a.dataset:
        r = line_level(rec, d, a.split)
        r.pop("rows")
        _print(r)


def cmd_evaluate(a):
    from .eval.evaluate import calibrate, full_report
    from .model.runtime import load_recognizer
    rep = full_report(_model_dir(a), a.dataset, a.source, a.split, a.beam)
    if a.calibrate:
        rep["calibration"] = calibrate(load_recognizer(_model_dir(a)), a.dataset, "val")
    if a.report:
        from .project.store import atomic_write
        atomic_write(a.report, json.dumps(rep, ensure_ascii=False, indent=1))
    rep["line_level"].pop("rows", None)
    for p in rep["page_level"].get("per_page", []):
        p.pop("hyp", None)
    _print(rep)


def cmd_export_model(a):
    from .model.packaging import export_pack
    from .model.train import load_samples
    from .text.charset import Charset
    samples = []
    if a.dataset:
        samples, _ = load_samples(a.dataset, ["val"], Charset())
    info = export_pack(Path(a.run) / a.which, a.out, a.name, samples,
                       calib_dataset=a.dataset[0] if a.dataset else None)
    _print({"model_version": info["model_version"], "parity": info["parity"], "out": a.out,
            "calibration": {k: info.get("calibration", {}).get(k) for k in ("suggested_low_conf", "ECE", "chars")}})


def cmd_dataset(a):
    from .data.schema import load_jsonl, validate
    rep = validate(load_jsonl(Path(a.dataset) / "lines.jsonl"), a.dataset)
    _print({"errors": rep["errors"][:50], "n_warnings": len(rep["warnings"]), "warnings": rep["warnings"][:20],
            "stats": rep["stats"]})
    if rep["errors"]:
        sys.exit(1)


def cmd_segment(a):
    from .imaging.io import list_pages, load_page
    from .layout.segment import Segmenter, render_overlay
    seg = Segmenter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ref in list_pages([a.input], a.pages):
        pg = load_page(ref, a.dpi)
        lay = seg.segment(pg.image)
        render_overlay(pg.image, lay).save(out / f"page{ref.page_index + 1:03d}_overlay.png")
        (out / f"page{ref.page_index + 1:03d}_layout.json").write_text(json.dumps(lay.to_json(), ensure_ascii=False), encoding="utf-8")
        print(f"page {ref.page_index + 1}: {len(lay.lines)} lines, {len(lay.regions)} regions")


def cmd_check_offline(a):
    rep = offline.check_forbidden(a.bundle, strict_installed=a.strict, allow=set(getattr(a, "allow", []) or []))
    out = {"forbidden": rep}
    if a.selftest:
        from .model.runtime import ModelMissingError, load_recognizer
        try:
            rec = load_recognizer(_model_dir(a))
            import numpy as np
            rec.recognize([(np.random.default_rng(0).random((60, 300)) * 255).astype("uint8")])
            out["selftest"] = "ok"
        except ModelMissingError as e:
            out["selftest"] = f"model missing: {e}"
    out.update({k: v for k, v in offline.report().items() if k != "forbidden"})
    _print(out)
    if not rep["ok"] or out.get("network_attempts"):
        sys.exit(1)


def cmd_harvest(a):
    from .project.harvest import harvest
    n = harvest(a.project, a.out, a.split)
    print(f"{n} opted-in corrected lines written to {a.out}/lines.jsonl")


def cmd_gui(a):
    from .gui.server import serve
    host = "0.0.0.0" if getattr(a, "lan", False) else "127.0.0.1"
    landing = "/scan.html" if getattr(a, "scanner", False) else "/"
    serve(project=a.project, model_dir=str(_model_dir(a)), port=a.port,
          open_browser=not a.no_browser, url_file=a.url_file, host=host, landing=landing)


def cmd_scan(a):
    """Launch the simple 'upload a picture, get text' scanner page."""
    from .gui.server import serve
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    serve(project=a.project, model_dir=str(_model_dir(a)), port=a.port,
          open_browser=not a.no_browser, url_file=a.url_file, host=host, landing="/scan.html")


def cmd_engines(a):
    """What can read a page on this machine, and where Tesseract was found."""
    from .ocr.scan import available_engines
    from .ocr.tesseract import info as tess_info
    out = {"engines": available_engines(), "tesseract": tess_info()}
    try:
        from .model.runtime import load_recognizer
        out["built_in_model"] = load_recognizer(_model_dir(a)).info.get("model_version")
    except Exception as e:
        out["built_in_model"] = f"not loaded: {e}"
    _print(out)


def cmd_find_word(a):
    """Find one word in a picture or PDF, exactly — page, line, box and confidence."""
    from .ocr.lookup import find_in_result
    from .ocr.scan import ScanError, available_engines, scan_bytes

    engine = a.engine
    if not available_engines().get(engine):
        print(f"engine {engine!r} is not installed; using the built-in model", file=sys.stderr)
        engine = "own"
    rec = None
    if engine == "own" or not a.no_fallback:
        from .model.runtime import ModelMissingError, load_recognizer
        try:
            rec = load_recognizer(_model_dir(a))
        except (ModelMissingError, Exception) as e:
            if engine == "own":
                print(f"ERROR: {e}", file=sys.stderr)
                return sys.exit(4)

    total = 0
    reports = []
    for path in a.images:
        raw = Path(path).read_bytes()
        try:
            res = scan_bytes(raw, engine=engine, rec=rec, max_pages=a.max_pages)
        except ScanError as e:
            print(f"ERROR {path}: {e}", file=sys.stderr)
            continue
        if res.get("truncated"):
            # a word that is only on page 40 must not look like a word that is absent
            print(f"WARNING {path}: read {res['pages']} of {res['pages_total']} pages "
                  f"(--max-pages {a.max_pages}); the rest was not searched", file=sys.stderr)
        out = find_in_result(res, a.word, mode=a.mode, allow_part=a.part)
        out["file"] = path
        total += out["count"]
        reports.append(out)
        if a.save_crops or a.highlight:
            from .ocr.lookup import crops, highlight
            from .ocr.scan import load_pages
            imgs, _ = load_pages(raw, a.max_pages)
            stem = Path(path).stem
            if a.save_crops:
                d = Path(a.save_crops)
                d.mkdir(parents=True, exist_ok=True)
                for i, c in enumerate(crops(imgs, out["matches"])):
                    if c:
                        c.save(d / f"{stem}_{i + 1:03d}.png")
            if a.highlight:
                d = Path(a.highlight)
                d.mkdir(parents=True, exist_ok=True)
                for i, im in enumerate(highlight(imgs, out["matches"])):
                    im.save(d / f"{stem}_p{i + 1:03d}.png")
        if not a.json:
            print(f"{path}: {out['count']} exact match(es) for {a.word!r}"
                  f"  [engine {out['engine']}, {out['pages']} page(s), {out['n_lines']} lines]")
            for m in out["matches"]:
                conf = "–" if m["conf"] is None else f"{m['conf'] * 100:.0f}%"
                mark = "" if m["exact"] else "  (part of a longer token)"
                box = m["bbox"] if m["bbox"] else "–"      # a PDF text layer gives no box
                print(f"  page {(m['page'] or 0) + 1} line {(m['line'] or 0) + 1}  "
                      f"{m['text']}   conf {conf}  box {box}  [{m['kind']}]{mark}")
                if a.context:
                    print(f"      … {m['line_text']}")
    if a.json:
        _print(reports if len(reports) != 1 else reports[0])
    sys.exit(0 if total else 1)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="naqsh", description=f"{app_name('en')} {version()} — offline Urdu/Arabic OCR")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("infer", help="recognise line images (or pages with --page)")
    p.add_argument("images", nargs="+")
    p.add_argument("--model")
    p.add_argument("--backend", choices=["onnx", "numpy"], default="onnx")
    p.add_argument("--beam", type=int, default=0)
    p.add_argument("--page", action="store_true")
    p.add_argument("--dpi", type=float, default=300)
    p.add_argument("--out")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("ocr", help="OCR documents into a project (resumable)")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--project", required=True)
    p.add_argument("--pages")
    p.add_argument("--model")
    p.add_argument("--beam", type=int, default=0)
    p.add_argument("--dpi", type=float, default=300)
    p.add_argument("--no-copy", action="store_true", help="reference sources instead of copying them")
    p.set_defaults(func=cmd_ocr)

    p = sub.add_parser("export", help="export a project")
    p.add_argument("--project", required=True)
    p.add_argument("--format", choices=["txt", "json", "html", "book-html", "pdf", "docx"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run", type=int)
    p.add_argument("--title")
    p.add_argument("--dpi", type=float, default=300)
    p.add_argument("--no-headers", action="store_true")
    p.add_argument("--mark-suspicious", action="store_true")
    p.add_argument("--mark-empty-pages", action="store_true",
                   help="write a visible marker where a page produced no text")
    p.add_argument("--keep-vector", action="store_true", help="PDF: keep original PDF pages under the OCR layer")
    p.add_argument("--chapters", help="JSON list of approved chapter starts")
    p.add_argument("--toc-pages")
    p.add_argument("--keep-footnotes", action="store_true")
    p.add_argument("--keep-page-numbers", action="store_true")
    p.add_argument("--keep-headers", action="store_true")
    p.add_argument("--preview", action="store_true", help="book-html: only list what would be excluded")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("train", help="train or resume a recogniser")
    p.add_argument("run")
    p.add_argument("--dataset", action="append")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--synth-ratio", type=float, default=0.0)
    p.add_argument("--fonts")
    p.add_argument("--augment", type=float, default=1.0)
    p.add_argument("--word-mix", type=float, default=0.0)
    p.add_argument("--xscale", type=float, default=1.5)
    p.add_argument("--lstm-layers", type=int, default=1)
    p.add_argument("--lstm-hidden", type=int, default=128)
    p.add_argument("--channels", default="16,32,64,96")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--init-from")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("validate", help="line-level validation of a checkpoint")
    p.add_argument("run")
    p.add_argument("--which", default="best")
    p.add_argument("--dataset", action="append", required=True)
    p.add_argument("--split", default="val")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("evaluate", help="held-out evaluation: line crops and full pages")
    p.add_argument("--model")
    p.add_argument("--dataset", required=True)
    p.add_argument("--source", required=True, help="the book file the dataset was made from")
    p.add_argument("--split", default="test")
    p.add_argument("--beam", type=int, default=0)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--report")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export-model", help="checkpoint → ONNX model pack (+ parity check)")
    p.add_argument("run")
    p.add_argument("--which", default="best")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="naqsh-ur-ar")
    p.add_argument("--dataset", action="append")
    p.set_defaults(func=cmd_export_model)

    p = sub.add_parser("dataset", help="validate a dataset folder")
    p.add_argument("dataset")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("segment", help="page segmentation with numbered overlays")
    p.add_argument("input")
    p.add_argument("--out", required=True)
    p.add_argument("--pages")
    p.add_argument("--dpi", type=float, default=300)
    p.set_defaults(func=cmd_segment)

    p = sub.add_parser("check-offline", help="verify no forbidden OCR parts, no network use")
    p.add_argument("--bundle")
    p.add_argument("--strict", action="store_true", help="also fail if a forbidden package is merely installed")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--allow", nargs="*", default=[], metavar="ENGINE",
                   help="opt-in engines the user enabled (e.g. tesseract): listed, not refused")
    p.add_argument("--model")
    p.set_defaults(func=cmd_check_offline)

    p = sub.add_parser("engines", help="which OCR engines are installed on this machine")
    p.add_argument("--model")
    p.set_defaults(func=cmd_engines)

    p = sub.add_parser("find-word", help="find one word in a picture or PDF, exactly")
    p.add_argument("images", nargs="+", help="PNG/JPG/PDF files to read")
    p.add_argument("--word", required=True, help="the word to look for")
    p.add_argument("--engine", default="own", choices=["own", "tesseract", "easyocr"],
                   help="own = built-in model (default, most accurate on Nastaliq books)")
    p.add_argument("--mode", default="urdu", choices=["urdu", "strict"],
                   help="urdu: fold ی/ي ک/ك ہ/ه and ignore harakat (default); strict: codepoint-exact")
    p.add_argument("--part", action="store_true", help="also report the word inside a longer token")
    p.add_argument("--context", action="store_true", help="print the whole line of each match")
    p.add_argument("--save-crops", metavar="DIR", help="write a picture of each match here")
    p.add_argument("--highlight", metavar="DIR", help="write the pages with every match boxed")
    p.add_argument("--max-pages", type=int, default=30)
    p.add_argument("--no-fallback", action="store_true",
                   help="do not load the built-in model as a back-up for another engine")
    p.add_argument("--json", action="store_true")
    p.add_argument("--model")
    p.set_defaults(func=cmd_find_word)

    p = sub.add_parser("harvest", help="corrected lines the user opted in → local training dataset")
    p.add_argument("--project", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="train")
    p.set_defaults(func=cmd_harvest)

    p = sub.add_parser("gui", help="open the proofreading editor")
    p.add_argument("--project")
    p.add_argument("--model")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--lan", action="store_true", help="also accept connections from phones on the same Wi-Fi")
    p.add_argument("--scanner", action="store_true", help="open the simple scanner page instead of the editor")
    p.add_argument("--url-file", help="write the chosen http://127.0.0.1:PORT/ URL here (for launchers)")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("scan", help="simple 'upload a picture, get text' web scanner")
    p.add_argument("--project")
    p.add_argument("--model")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--lan", action="store_true", help="also accept connections from phones on the same Wi-Fi")
    p.add_argument("--url-file")
    p.set_defaults(func=cmd_scan)
    return ap


def main(argv=None):
    offline.install_guards()
    rep = offline.check_forbidden()
    if not rep["ok"]:
        print("ERROR: " + rep["error"], file=sys.stderr)
        sys.exit(4)
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
