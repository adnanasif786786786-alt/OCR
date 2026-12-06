"""Local proofreading editor: a loopback-only HTTP server + RTL web UI.

The UI runs in a desktop window (PySide6 QtWebEngine, if installed) or in the
system browser.  It binds to 127.0.0.1 only; the network guard blocks any
other connection.  No CDN, no external fonts or scripts.
"""
from __future__ import annotations

import io
import json
import mimetypes
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..brand import brand
from ..model.runtime import ModelMissingError, find_model, load_recognizer
from . import pretrained

STATIC = Path(__file__).resolve().parent / "static"


class App:
    KEEP_SCANS = 5                        # how many recent scans stay in memory
    KEEP_UPLOADS = 2                      # uploads mid-read (raw bytes: a book is megabytes)

    def __init__(self, project: str | None, model_dir: str):
        self.project = None
        self.model_dir = model_dir
        self.rec = None
        self.model_error = None
        self.queue = None
        self.queue_thread = None
        self.ocr_engine = "own"           # editor default (PANJ V3 promoted); also "easyocr"/"tesseract"
        self.scans: dict[str, dict] = {}   # scan_id -> last scan results, for word lookup
        self.uploads: dict[str, dict] = {}  # upload_id -> a document being read slice by slice
        self.queue_log: list[dict] = []
        self.train_thread = None
        self.train_log: list[str] = []
        self.lock = threading.RLock()
        self.lan_url = None
        self.load_model()
        if project:
            self.open_project(project, create=True)

    # ------------------------------------------------------------ model
    def load_model(self):
        try:
            self.rec = load_recognizer(self.model_dir)
            self.model_error = None
        except (ModelMissingError, Exception) as e:  # missing or unreadable → training/import screen
            self.rec = None
            self.model_error = str(e)

    def model_info(self) -> dict:
        if not self.rec:
            return {"status": "missing", "error": self.model_error, "dir": self.model_dir}
        i = self.rec.info
        return {"status": "ok", "version": i.get("model_version"), "vocab_hash": i.get("vocab_hash"),
                "n_params": i.get("n_params"), "dir": self.model_dir, "metrics": i.get("metrics", {})}

    # ------------------------------------------------------------ quick scan
    def scan_image(self, body: dict) -> dict:
        """Base64 image/PDF (data URL or raw) -> extracted Unicode text.

        A document is read **a slice of pages at a time**: the first call takes the
        upload and returns an ``upload_id``; each later call with that id reads the
        next slice.  So the page can report real progress, every page of a long book
        is read rather than the first few, and only a few pages are in memory at once.
        ``done`` says when the whole document has been read.

        The reading itself lives in ``naqsh.ocr.scan``, so the web page and
        ``naqsh find-word`` go down exactly the same path.  The text so far is kept
        under ``scan_id`` so a word search afterwards does not re-read the pages.
        """
        from ..ocr.scan import (CHUNK_PAGES, ScanError, available_engines, decode_upload,
                                public_lines, scan_bytes)
        up = None
        uid = body.get("upload_id") or ""
        with self.lock:
            if uid:
                up = self.uploads.get(uid)
                if up is None:
                    return {"error": "that upload is no longer in memory — choose the file again",
                            "status": "no_upload"}
        if up is not None:
            engine = up["engine"]
        else:
            engine = body.get("engine") or "own"
            if engine not in available_engines() or not available_engines()[engine]:
                engine = "own"
        if engine == "own" and not self.rec:
            return {"error": self.model_error or "model missing", "status": "model_missing"}

        chunk = max(1, int(body.get("chunk") or CHUNK_PAGES))
        if up is None:
            try:
                raw = decode_upload(body.get("image", ""))
            except ScanError as e:
                return {"error": str(e), "status": e.status}
            import uuid
            uid = uuid.uuid4().hex[:12]
            up = {"raw": raw, "engine": engine, "acc": None, "scan_id": None, "done": 0}
            with self.lock:
                self.uploads[uid] = up
                for old in list(self.uploads)[:-self.KEEP_UPLOADS]:
                    self.uploads.pop(old, None)
        try:
            res = scan_bytes(up["raw"], engine=engine, rec=self.rec,
                             max_pages=chunk, first_page=up["done"])
        except ScanError as e:
            with self.lock:
                self.uploads.pop(uid, None)
            return {"error": str(e), "status": e.status}

        acc = self._merge_scan(up["acc"], res)
        up["acc"] = acc
        up["done"] = res["page_from"] + res["pages"]
        done = up["done"] >= res["pages_total"] or res["pages"] == 0
        if up["scan_id"]:
            with self.lock:
                self.scans[up["scan_id"]] = acc
        else:
            up["scan_id"] = self.remember_scan(acc)
        if done:
            with self.lock:
                self.uploads.pop(uid, None)      # free the raw bytes; the text is kept
        return {"status": "ok", "scan_id": up["scan_id"], "upload_id": None if done else uid,
                "done": done, "pages_done": up["done"], "pages_total": res["pages_total"],
                "truncated": not done, "empty_pages": acc["empty_pages"],
                "text": acc["text"], "pages": acc["pages"], "exact_pages": acc["exact_pages"],
                "page_sizes": acc["page_sizes"], "lines": public_lines(acc),
                "avg_conf": acc["avg_conf"], "n_lines": acc["n_lines"], "model": acc["model"],
                "engine": acc["engine"], "engine_error": acc["engine_error"]}

    def scan_all(self, body: dict, max_calls: int = 10000) -> dict:
        """Read every page of an upload, slice by slice.

        For callers that need the whole document in one answer (a word search over a
        fresh upload).  Still reads a few pages at a time, so memory does not grow
        with the length of the book.
        """
        out = self.scan_image(body)
        for _ in range(max_calls):
            if out.get("status") != "ok" or out.get("done") or not out.get("upload_id"):
                return out
            out = self.scan_image({"upload_id": out["upload_id"], "chunk": body.get("chunk")})
        return out

    @staticmethod
    def _merge_scan(acc: dict | None, res: dict) -> dict:
        """Add one slice of pages to the text read so far (slices arrive in order)."""
        if acc is None:
            acc = {"status": "ok", "parts": [], "pages": 0, "exact_pages": 0, "lines": [],
                   "page_sizes": [], "empty_pages": [], "model": None, "engine": res["engine"],
                   "engine_error": None, "pages_total": res["pages_total"]}
        if res["text"]:
            acc["parts"].append(res["text"])
        acc["pages"] += res["pages"]
        acc["exact_pages"] += res["exact_pages"]
        acc["lines"] += res["lines"]
        acc["page_sizes"] += res["page_sizes"]
        acc["empty_pages"] += res["empty_pages"]
        acc["model"] = res["model"] or acc["model"]
        acc["engine_error"] = acc["engine_error"] or res["engine_error"]
        acc["text"] = '\n\n'.join(acc["parts"])
        acc["n_lines"] = len(acc["lines"])
        known = [l["conf"] for l in acc["lines"] if l.get("conf") is not None]
        acc["avg_conf"] = round(sum(known) / len(known), 3) if known else None
        return acc

    def remember_scan(self, res: dict) -> str:
        """Keep the last few scans in memory so word lookups are instant."""
        import uuid
        sid = uuid.uuid4().hex[:12]
        with self.lock:
            self.scans[sid] = res
            for old in list(self.scans)[:-self.KEEP_SCANS]:
                self.scans.pop(old, None)
        return sid

    def find_word(self, body: dict) -> dict:
        """Exact single-word lookup in a scan (by ``scan_id``) or in a fresh upload."""
        from ..ocr.lookup import find_in_result
        from ..ocr.scan import ScanError, scan_bytes
        from ..text import wordmatch as W
        word = (body.get("word") or "").strip()
        if not word:
            return {"error": "no word given", "status": "bad_request"}
        mode = body.get("mode") or W.DEFAULT_MODE
        if mode not in W.MODES:
            return {"error": f"unknown match mode {mode!r}", "status": "bad_request"}
        res = self.scans.get(body.get("scan_id") or "")
        if res is None:
            if not body.get("image"):
                return {"error": "that scan is no longer in memory — read the picture again",
                        "status": "no_scan"}
            scanned = self.scan_all(body)
            if scanned.get("status") != "ok":
                return scanned
            res = self.scans.get(scanned["scan_id"])
        out = find_in_result(res, word, mode=mode, allow_part=bool(body.get("allow_part")))
        out["status"] = "ok"
        out["scan_id"] = body.get("scan_id") or ""
        return out

    # ------------------------------------------------------------ project
    def open_project(self, path: str, create: bool = False):
        from ..project.store import Project
        if self.project:
            self.project.close()
        self.project = Project(path, create=create)

    def state(self) -> dict:
        d = {"brand": brand(), "model": self.model_info(), "project": None}
        if self.project:
            p = self.project
            run = self.active_run(p)
            pages = []
            for r in p.pages():
                st = None
                if run:
                    x = p.db.execute("SELECT status FROM page_results WHERE run_id=? AND page_id=?", (run, r["id"])).fetchone()
                    st = x["status"] if x else None
                n_corr = p.db.execute("SELECT COUNT(*) FROM corrections WHERE page_id=?", (r["id"],)).fetchone()[0]
                v, t = p.verify_stats(run, r["id"]) if st == "done" else (0, 0)
                pages.append({"id": r["id"], "label": r["label"], "status": st or "pending", "corrections": n_corr,
                              "verified": v, "lines": t})
            runs = [dict(x) for x in p.db.execute("SELECT id, model_version, status, started_at FROM runs ORDER BY id")]
            d["project"] = {"path": str(p.folder), "pages": pages, "runs": runs, "run": run,
                            "report": p.status_report(run) if run else None}
        d["queue"] = {"running": bool(self.queue_thread and self.queue_thread.is_alive()), "log": self.queue_log[-20:]}
        from ..ocr.scan import available_engines
        from ..ocr import tesseract as tess
        d["engines"] = dict(available_engines(), current=self.ocr_engine)
        # which Urdu model Tesseract would use, so the UI does not call the Nastaliq
        # fine-tune "weak on Nastaliq" (naqsh.ocr.tesseract.lang)
        d["tess_nastaliq"] = tess.lang() == tess.NAST_LANG
        d["training"] = {"running": bool(self.train_thread and self.train_thread.is_alive()), "log": self.train_log[-30:]}
        return d

    def effective_engine(self) -> str:
        from ..ocr.scan import engine_available
        e = self.ocr_engine
        return e if e in ("easyocr", "tesseract") and engine_available(e) else "own"

    def active_run(self, p):
        return p.run_for(self.effective_engine())

    # ------------------------------------------------------------ ocr queue
    def start_queue(self, page_ids=None, engine: str | None = None):
        from ..project.store import BookQueue
        if not self.rec:
            raise ModelMissingError(self.model_error or "no model")
        if self.queue_thread and self.queue_thread.is_alive():
            return
        if engine:
            self.ocr_engine = engine
        # another engine only when it is really installed; otherwise the built-in model
        chosen = self.effective_engine()
        self.queue_log.clear()
        self.queue = BookQueue(self.project, self.rec, str(find_model(self.model_dir)),
                               options={"engine": chosen} if chosen != "own" else {},
                               progress=lambda d: self.queue_log.append(d))

        def run():
            stats = self.queue.run(page_ids)
            self.queue_log.append({"state": "finished", "stats": {k: v for k, v in stats.items() if k != "report"}})
        self.queue_thread = threading.Thread(target=run, daemon=True)
        self.queue_thread.start()

    # ------------------------------------------------------------ training
    def start_training(self, run_dir: str, datasets: list[str], steps: int):
        from ..model.train import TrainConfig, Trainer
        if self.train_thread and self.train_thread.is_alive():
            return
        cfgp = Path(run_dir) / "config.json"
        cfg = TrainConfig(**json.loads(cfgp.read_text(encoding="utf-8"))) if cfgp.exists() else \
            TrainConfig(datasets=datasets, out=run_dir, steps=steps)
        self.train_log.clear()
        self._stop_train = False

        def run():
            try:
                Trainer(cfg, log=lambda *a: self.train_log.append(" ".join(map(str, a)))).fit(
                    stop_flag=lambda: self._stop_train)
            except Exception as e:
                self.train_log.append(f"ERROR {e}")
        self.train_thread = threading.Thread(target=run, daemon=True)
        self.train_thread.start()


def _json(h, obj, code=200):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    h.send_response(code)
    h.send_header("Content-Type", "application/json; charset=utf-8")
    h.send_header("Content-Length", str(len(data)))
    h.send_header("Cache-Control", "no-store")
    h.end_headers()
    h.wfile.write(data)


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        def do_GET(self):
            try:
                self.route("GET")
            except Exception as e:
                _json(self, {"error": str(e), "trace": traceback.format_exc(limit=3)}, 500)

        def do_POST(self):
            try:
                self.route("POST")
            except Exception as e:
                _json(self, {"error": str(e), "trace": traceback.format_exc(limit=3)}, 500)

        def route(self, method):
            u = urllib.parse.urlparse(self.path)
            q = dict(urllib.parse.parse_qsl(u.query))
            parts = [p for p in u.path.split("/") if p]
            if not parts or parts[0] != "api":
                return self.static(u.path)
            api = parts[1:]
            p = app.project
            if api == ["scan"] and method == "POST":
                return _json(self, app.scan_image(self._body()))
            if api == ["find-word"] and method == "POST":
                return _json(self, app.find_word(self._body()))
            if api == ["info"]:
                from ..ocr.scan import available_engines
                from ..ocr.tesseract import info as tess_info
                from ..text import wordmatch
                return _json(self, {"brand": app.state()["brand"], "model": app.model_info(),
                                    "lan_url": app.lan_url, "engines": available_engines(),
                                    "tesseract": tess_info(), "match_modes": list(wordmatch.MODES)})
            if api == ["state"]:
                return _json(self, app.state())
            if api == ["project", "open"] and method == "POST":
                b = self._body()
                app.open_project(b["path"], create=bool(b.get("create")))
                return _json(self, app.state())
            if api == ["import"] and method == "POST":
                b = self._body()
                ids = p.add_document(b["path"], b.get("pages") or None)
                return _json(self, {"added": ids})
            if api[:1] == ["page"] and len(api) >= 3:
                pid = int(api[1])
                return self.page_api(pid, api[2:], method, q)
            if api == ["ocr", "start"] and method == "POST":
                b = self._body()
                app.start_queue(b.get("page_ids"), engine=b.get("engine"))
                return _json(self, {"ok": True})
            if api == ["ocr", "pause"] and method == "POST":
                if app.queue:
                    app.queue.pause()
                return _json(self, {"ok": True})
            if api == ["ocr", "cancel"] and method == "POST":
                if app.queue:
                    app.queue.cancel()
                return _json(self, {"ok": True})
            if api == ["search"]:
                return _json(self, self.search(q.get("q", ""), q.get("exact"), q.get("mode")))
            if api == ["suspicious"]:
                return _json(self, self.suspicious())
            if api == ["export"] and method == "POST":
                return _json(self, self.export(self._body()))
            if api == ["model", "import"] and method == "POST":
                b = self._body()
                app.model_dir = b["path"]
                app.load_model()
                return _json(self, app.model_info())
            if api == ["train", "start"] and method == "POST":
                b = self._body()
                app.start_training(b["run"], b.get("datasets", []), int(b.get("steps", 4000)))
                return _json(self, {"ok": True})
            if api == ["quit"] and method == "POST":
                _json(self, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if api == ["train", "stop"] and method == "POST":
                app._stop_train = True
                return _json(self, {"ok": True})
            return _json(self, {"error": "not found"}, 404)

        # ---------------------------------------------------- page api
        def page_api(self, pid, rest, method, q):
            from ..imaging.io import load_page
            from ..imaging.preprocess import Pipeline, op_from_json
            from ..layout import edit
            p = app.project
            run = int(q["run"]) if q.get("run") else app.active_run(p)
            if rest == ["image"]:
                row = p.db.execute("SELECT preprocess FROM pages WHERE id=?", (pid,)).fetchone()
                page = load_page(p.page_ref(pid), 150)
                ops = json.loads(q["ops"]) if q.get("ops") else json.loads(row["preprocess"] or "[]")
                img = Pipeline.from_json(ops).apply(page.image) if ops else page.image
                buf = io.BytesIO()
                img.save(buf, "PNG")
                data = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if rest == ["lines"]:
                res = p.result(run, pid) if run else None
                lines = p.page_lines(run, pid) if run else []
                row = p.db.execute("SELECT layout FROM pages WHERE id=?", (pid,)).fetchone()
                return _json(self, {"page_id": pid, "run": run, "lines": lines,
                                    "width": res["width"] if res else None, "height": res["height"] if res else None,
                                    "existing_text_layer": res.get("existing_text_layer") if res else None,
                                    "layout": json.loads(row["layout"]) if row["layout"] else None})
            if len(rest) >= 2 and rest[0] == "line":
                lid = rest[1]
                if rest[2:] == ["undo"] and method == "POST":
                    return _json(self, {"text": p.undo_correction(pid, lid)})
                if rest[2:] == ["history"]:
                    return _json(self, p.history(pid, lid))
                if rest[2:] == ["train"] and method == "POST":
                    b = self._body()
                    p.set_training_flag(pid, lid, bool(b.get("add_to_training")))
                    return _json(self, {"ok": True})
                if method == "POST":
                    b = self._body()
                    p.correct(pid, lid, b["text"], b.get("old"), bool(b.get("add_to_training")))
                    return _json(self, {"ok": True})
            if rest == ["preprocess"] and method == "POST":
                b = self._body()
                Pipeline.from_json(b["ops"])  # validate
                with p.lock, p.db:
                    p.db.execute("UPDATE pages SET preprocess=?, layout=NULL WHERE id=?", (json.dumps(b["ops"]), pid))
                return _json(self, {"ok": True})
            if rest == ["layout"] and method == "POST":
                b = self._body()
                row = p.db.execute("SELECT layout FROM pages WHERE id=?", (pid,)).fetchone()
                lay = json.loads(row["layout"])
                act = b["action"]
                if act == "split":
                    lay = edit.split_line(lay, b["line_id"], int(b["x"]))
                elif act == "merge":
                    lay = edit.merge_lines(lay, b["line_ids"])
                elif act == "reorder":
                    lay = edit.reorder(lay, b["line_ids"])
                elif act == "add":
                    lay = edit.add_line(lay, b["bbox"], b.get("kind", "paragraph"))
                elif act == "delete":
                    lay = edit.delete_line(lay, b["line_id"])
                elif act == "kind":
                    lay = edit.set_kind(lay, b["line_id"], b["kind"])
                with p.lock, p.db:
                    p.db.execute("UPDATE pages SET layout=?, layout_manual=1 WHERE id=?", (json.dumps(lay, ensure_ascii=False), pid))
                    if run:
                        p.db.execute("DELETE FROM page_results WHERE run_id=? AND page_id=?", (run, pid))
                return _json(self, {"ok": True, "layout": lay, "needs_ocr": True})
            if rest == ["verify"] and method == "POST":
                # {"line_id": "..", "on": true} for one line, or {"all": true, "on": true} for the page
                b = self._body()
                run = app.active_run(p)
                if not run:
                    return _json(self, {"error": "no OCR result for this page yet"}, 400)
                if b.get("all"):
                    res = p.result(run, pid) or {}
                    ids = [l["id"] for l in res.get("lines", [])]
                else:
                    ids = [b["line_id"]]
                p.set_verified(pid, ids, bool(b.get("on", True)))
                v, t = p.verify_stats(run, pid)
                return _json(self, {"ok": True, "verified": v, "lines": t})
            if rest == ["reocr"] and method == "POST":
                with p.lock, p.db:
                    if run:
                        p.db.execute("DELETE FROM page_results WHERE run_id=? AND page_id=?", (run, pid))
                app.start_queue([pid], engine=self._body().get("engine"))
                return _json(self, {"ok": True})
            return _json(self, {"error": "not found"}, 404)

        def search(self, text, exact=None, mode=None):
            """Plain substring search, or whole-word search when ``exact`` is set.

            Whole-word search uses naqsh.text.wordmatch: letter variants and harakat
            are folded, a word the scan split in two still counts, and «نماز» does
            not match inside «نمازی».
            """
            from ..ocr.words import words_from_line
            from ..text import wordmatch as W
            p = app.project
            run = app.active_run(p)
            out = []
            if not text or not run:
                return out
            whole = str(exact).lower() in ("1", "true", "yes", "on")
            mode = mode if mode in W.MODES else W.DEFAULT_MODE
            for r in p.pages():
                for l in p.page_lines(run, r["id"]):
                    item = {"page_id": r["id"], "label": r["label"], "line_id": l["id"], "text": l["text"]}
                    if not whole:
                        if text in l["text"]:
                            out.append(item)
                        continue
                    hits = W.find_in_line_words(words_from_line(l), text, mode=mode)
                    for h in hits:
                        out.append(dict(item, match=h.text, kind=h.kind, bbox=h.bbox, conf=h.conf))
            return out[:500]

        def suspicious(self):
            p = app.project
            run = app.active_run(p)
            out = []
            if not run:
                return out
            for r in p.pages():
                for l in p.page_lines(run, r["id"]):
                    if l.get("suspicious") and not l.get("corrected"):
                        out.append({"page_id": r["id"], "label": r["label"], "line_id": l["id"], "text": l["text"],
                                    "conf": l.get("conf")})
            out.sort(key=lambda d: d["conf"] or 0)
            return out[:1000]

        def export(self, b):
            from ..cli import _pages_for_export
            from ..export import text as tx
            from ..project.store import atomic_write
            p = app.project
            run = b.get("run") or app.active_run(p)
            pages = _pages_for_export(p, run, verified_only=bool(b.get("verified_only")))
            fmt = b["format"]
            out = Path(b.get("out") or (p.folder / "exports" / {"txt": "book.txt", "json": "book.json", "html": "book.html",
                                                                 "book-html": "book_chapters.html", "pdf": "book_searchable.pdf"}[fmt]))
            excluded = []
            if fmt == "txt":
                atomic_write(out, tx.to_txt(pages))
            elif fmt == "json":
                atomic_write(out, tx.to_json(pages, {"run": run}))
            elif fmt == "html":
                atomic_write(out, tx.to_html(pages))
            elif fmt == "book-html":
                o = b.get("options", {})
                opt = tx.BookOptions(exclude_footnotes=o.get("exclude_footnotes", True),
                                     exclude_page_numbers=o.get("exclude_page_numbers", True),
                                     exclude_running_headers=o.get("exclude_running_headers", True),
                                     exclude_toc_pages=o.get("toc_pages", []), chapters=o.get("chapters", []))
                html_doc, excluded = tx.to_book_html(pages, opt)
                if not b.get("preview"):
                    atomic_write(out, html_doc)
                else:
                    return {"preview": excluded}
            elif fmt == "pdf":
                from ..export.pdf import write_searchable_pdf
                from ..imaging.io import load_page
                items = []
                for pg in pages:
                    ref = p.page_ref(pg["page_id"])
                    img = load_page(ref, 300)
                    items.append({"image": img.image, "lines": pg["lines"],
                                  "source_pdf": ref.source if ref.kind == "pdf" else None, "page_index": ref.page_index,
                                  "existing_text_chars": img.meta.get("existing_text", {}).get("chars", 0)})
                write_searchable_pdf(items, out)
            return {"ok": True, "out": str(out), "excluded": len(excluded),
                    "report": p.status_report(run)}

        def static(self, path):
            if path in ("", "/"):
                path = "/index.html"
            f = (STATIC / path.lstrip("/")).resolve()
            if STATIC not in f.parents or not f.exists():
                self.send_response(404)
                self.end_headers()
                return
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", (mimetypes.guess_type(str(f))[0] or "application/octet-stream")
                             + ("; charset=utf-8" if f.suffix in (".html", ".js", ".css") else ""))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    return H


def _bind(port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """Bind to ``host`` on ``port``; if busy, try the next few, then any free port."""
    candidates = ([port, port + 1, port + 2, port + 3, port + 4, 0] if port else [0])
    last = None
    for p in candidates:
        try:
            return ThreadingHTTPServer((host, p), None)
        except OSError as e:
            last = e
    raise last


def _lan_ip() -> str | None:
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packets sent; just picks the egress interface
        ip = s.getsockname()[0]
        s.close()
        return ip if not ip.startswith("127.") else None
    except OSError:
        return None


def serve(project: str | None = None, model_dir: str = "models/default", port: int = 0, open_browser: bool = True,
          block: bool = True, url_file: str | None = None, host: str = "127.0.0.1", landing: str = "/"):
    app = App(project, model_dir)
    httpd = _bind(port, host)
    httpd.RequestHandlerClass = make_handler(app)
    chosen = httpd.server_address[1]
    url = f"http://127.0.0.1:{chosen}{landing}"
    print(f"{brand()['name_en']}: {url}", flush=True)
    lan = _lan_ip() if host == "0.0.0.0" else None
    app.lan_url = f"http://{lan}:{chosen}/scan.html" if lan else None
    if lan:
        print(f"  mobile (same Wi-Fi): http://{lan}:{chosen}{landing}", flush=True)
    if url_file:
        try:
            Path(url_file).write_text(url, encoding="utf-8")
        except OSError:
            pass
    if open_browser:
        if not _open_qt_window(url, httpd):
            webbrowser.open(url)
    if block:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return None
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, url, app


def _open_qt_window(url: str, httpd) -> bool:
    """Desktop window via PySide6 QtWebEngine when available (Windows build)."""
    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QIcon
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication
    except Exception:
        return False
    import sys
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    qa = QApplication.instance() or QApplication(sys.argv)
    view = QWebEngineView()
    view.setWindowTitle(brand()["name_ur"])
    icon = Path(__file__).resolve().parents[2] / brand().get("icon_ico", "")
    if icon.exists():
        view.setWindowIcon(QIcon(str(icon)))
    view.resize(1400, 900)
    view.load(QUrl(url))
    view.show()
    qa.exec()
    httpd.shutdown()
    raise SystemExit(0)
