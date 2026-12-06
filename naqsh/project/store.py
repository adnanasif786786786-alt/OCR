"""Local project storage (SQLite, WAL, transactional) and the book queue.

Layout of a project folder::

    MyBook.naqsh/
        project.sqlite      pages, runs, results, corrections, history
        sources/            copies of the original files (read-only use)
        exports/            TXT / JSON / HTML / PDF outputs
        training/           corrected lines the user chose to add to local training

Guarantees
* the original file is never modified; its SHA-256 is recorded per page;
* one row per (run, page): re-running never duplicates pages;
* a new model version gets a new run, earlier runs stay intact;
* human corrections live in their own table and survive every re-run;
* every page write is a single transaction; exports are written atomically.
"""
from __future__ import annotations

import datetime as _dt
import errno
import json
import os
import shutil
import sqlite3
import threading
import traceback
from pathlib import Path
from typing import Callable, Iterable

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents(
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, original_path TEXT, file_hash TEXT NOT NULL,
    n_pages INTEGER, added_at TEXT, UNIQUE(file_hash));
CREATE TABLE IF NOT EXISTS pages(
    id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id),
    page_index INTEGER NOT NULL, label TEXT, ord INTEGER NOT NULL,
    preprocess TEXT DEFAULT '[]', layout TEXT, layout_manual INTEGER DEFAULT 0,
    updated_at TEXT, UNIQUE(doc_id, page_index));
CREATE TABLE IF NOT EXISTS runs(
    id INTEGER PRIMARY KEY, model_version TEXT NOT NULL, vocab_hash TEXT, model_path TEXT,
    options TEXT, status TEXT, started_at TEXT, finished_at TEXT);
CREATE TABLE IF NOT EXISTS page_results(
    run_id INTEGER NOT NULL REFERENCES runs(id), page_id INTEGER NOT NULL REFERENCES pages(id),
    status TEXT NOT NULL, image_hash TEXT, result TEXT, seconds REAL, error TEXT, updated_at TEXT,
    PRIMARY KEY(run_id, page_id));
CREATE TABLE IF NOT EXISTS corrections(
    page_id INTEGER NOT NULL, line_id TEXT NOT NULL, text TEXT NOT NULL, status TEXT DEFAULT 'corrected',
    add_to_training INTEGER DEFAULT 0, updated_at TEXT, PRIMARY KEY(page_id, line_id));
CREATE TABLE IF NOT EXISTS history(
    id INTEGER PRIMARY KEY, page_id INTEGER, line_id TEXT, old TEXT, new TEXT, source TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS chapters(
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, page_id INTEGER NOT NULL, line_id TEXT NOT NULL,
    approved INTEGER DEFAULT 0);
"""


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


class DiskFullError(RuntimeError):
    pass


def atomic_write(path: str | Path, data: bytes | str, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        if isinstance(data, str):
            data = data.encode(encoding)
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as e:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        if e.errno == errno.ENOSPC:
            raise DiskFullError(f"disk full while writing {path}") from e
        raise
    return path


class Project:
    def __init__(self, folder: str | Path, create: bool = False):
        self.folder = Path(folder)
        if create:
            self.folder.mkdir(parents=True, exist_ok=True)
            for sub in ("sources", "exports", "training"):
                (self.folder / sub).mkdir(exist_ok=True)
        elif not (self.folder / "project.sqlite").exists():
            raise FileNotFoundError(f"not a project: {self.folder}")
        self.db = sqlite3.connect(self.folder / "project.sqlite", timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.db.executescript(SCHEMA)
            # migration for projects made before line verification existed
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(corrections)")}
            if "verified" not in cols:
                self.db.execute("ALTER TABLE corrections ADD COLUMN verified INTEGER DEFAULT 0")
            self.db.commit()

    def close(self):
        self.db.close()

    # ---------------------------------------------------------------- import
    def add_document(self, path: str | Path, pages: str | None = None, copy: bool = True) -> list[int]:
        from ..imaging.io import list_pages
        refs = list_pages([path], pages)
        if not refs:
            return []
        src = Path(refs[0].source)
        stored = src
        if copy:
            dest = self.folder / "sources" / f"{refs[0].file_hash[:12]}_{src.name}"
            if not dest.exists():
                shutil.copy2(src, dest)
            stored = dest
        with self.lock, self.db:
            cur = self.db.execute("SELECT id FROM documents WHERE file_hash=?", (refs[0].file_hash,))
            row = cur.fetchone()
            if row:
                doc_id = row["id"]
            else:
                from ..imaging.io import count_pages
                doc_id = self.db.execute(
                    "INSERT INTO documents(path, original_path, file_hash, n_pages, added_at) VALUES(?,?,?,?,?)",
                    (str(stored), str(src), refs[0].file_hash, count_pages(src), now())).lastrowid
            base = self.db.execute("SELECT COALESCE(MAX(ord), 0) FROM pages").fetchone()[0]
            ids = []
            for k, r in enumerate(refs):
                self.db.execute("INSERT OR IGNORE INTO pages(doc_id, page_index, label, ord, updated_at) VALUES(?,?,?,?,?)",
                                (doc_id, r.page_index, r.label, base + k + 1, now()))
                ids.append(self.db.execute("SELECT id FROM pages WHERE doc_id=? AND page_index=?",
                                           (doc_id, r.page_index)).fetchone()["id"])
        return ids

    def page_ref(self, page_id: int):
        from ..imaging.io import PageRef
        r = self.db.execute("SELECT p.*, d.path, d.file_hash FROM pages p JOIN documents d ON d.id=p.doc_id WHERE p.id=?",
                            (page_id,)).fetchone()
        ext = Path(r["path"]).suffix.lower()
        kind = "pdf" if ext == ".pdf" else ("tiff" if ext in (".tif", ".tiff") else "image")
        return PageRef(r["path"], r["page_index"], kind, r["file_hash"], r["label"] or "")

    def pages(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM pages ORDER BY ord").fetchall()

    # ---------------------------------------------------------------- runs
    def get_or_create_run(self, model_version: str, vocab_hash: str, model_path: str, options: dict) -> int:
        with self.lock, self.db:
            row = self.db.execute("SELECT id FROM runs WHERE model_version=? AND options=? ORDER BY id DESC LIMIT 1",
                                  (model_version, json.dumps(options, sort_keys=True))).fetchone()
            if row:
                return row["id"]
            return self.db.execute(
                "INSERT INTO runs(model_version, vocab_hash, model_path, options, status, started_at) VALUES(?,?,?,?,?,?)",
                (model_version, vocab_hash, model_path, json.dumps(options, sort_keys=True), "open", now())).lastrowid

    def run_for(self, engine: str | None) -> int | None:
        """Newest run made with this OCR engine ("easyocr"/"tesseract", built-in otherwise)."""
        opts = {"engine": engine} if engine in ("easyocr", "tesseract") else {}
        r = self.db.execute("SELECT id FROM runs WHERE options=? ORDER BY id DESC LIMIT 1",
                            (json.dumps(opts, sort_keys=True),)).fetchone()
        return r["id"] if r else self.latest_run()

    def latest_run(self) -> int | None:
        r = self.db.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        return r["id"] if r else None

    def save_result(self, run_id: int, page_id: int, status: str, result: dict | None = None,
                    error: str | None = None, layout: dict | None = None) -> None:
        payload = json.dumps(result, ensure_ascii=False) if result is not None else None
        try:
            with self.lock, self.db:
                self.db.execute(
                    "INSERT INTO page_results(run_id, page_id, status, image_hash, result, seconds, error, updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(run_id, page_id) DO UPDATE SET status=excluded.status, "
                    "image_hash=excluded.image_hash, result=excluded.result, seconds=excluded.seconds, "
                    "error=excluded.error, updated_at=excluded.updated_at",
                    (run_id, page_id, status, (result or {}).get("image_hash"), payload,
                     (result or {}).get("seconds"), error, now()))
                if layout is not None:
                    self.db.execute("UPDATE pages SET layout=?, updated_at=? WHERE id=? AND layout IS NULL",
                                    (json.dumps(layout, ensure_ascii=False), now(), page_id))
        except sqlite3.OperationalError as e:
            if "full" in str(e).lower():
                raise DiskFullError(str(e)) from e
            raise

    def result(self, run_id: int, page_id: int) -> dict | None:
        r = self.db.execute("SELECT result FROM page_results WHERE run_id=? AND page_id=? AND status='done'",
                            (run_id, page_id)).fetchone()
        return json.loads(r["result"]) if r and r["result"] else None

    def status_report(self, run_id: int) -> dict:
        rows = self.db.execute(
            "SELECT p.id, p.label, pr.status, pr.error FROM pages p LEFT JOIN page_results pr "
            "ON pr.page_id=p.id AND pr.run_id=? ORDER BY p.ord", (run_id,)).fetchall()
        rep = {"total": len(rows), "done": 0, "error": 0, "pending": 0, "incomplete": []}
        for r in rows:
            st = r["status"] or "pending"
            if st == "done":
                rep["done"] += 1
            elif st == "error":
                rep["error"] += 1
                rep["incomplete"].append({"page_id": r["id"], "label": r["label"], "status": st, "error": r["error"]})
            else:
                rep["pending"] += 1
                rep["incomplete"].append({"page_id": r["id"], "label": r["label"], "status": st})
        return rep

    # ---------------------------------------------------------------- corrections
    def correct(self, page_id: int, line_id: str, text: str, old: str | None = None,
                add_to_training: bool = False, source: str = "user") -> None:
        from ..text.normalize import normalize_target
        text = normalize_target(text)
        with self.lock, self.db:
            prev = self.db.execute("SELECT text FROM corrections WHERE page_id=? AND line_id=?",
                                   (page_id, line_id)).fetchone()
            self.db.execute(
                "INSERT INTO corrections(page_id, line_id, text, add_to_training, updated_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(page_id, line_id) DO UPDATE SET text=excluded.text, "
                "add_to_training=excluded.add_to_training, updated_at=excluded.updated_at",
                (page_id, line_id, text, int(add_to_training), now()))
            self.db.execute("INSERT INTO history(page_id, line_id, old, new, source, at) VALUES(?,?,?,?,?,?)",
                            (page_id, line_id, prev["text"] if prev else old, text, source, now()))

    def set_training_flag(self, page_id: int, line_id: str, on: bool) -> None:
        """Toggle whether a line feeds local training, without touching its text
        or writing a history entry.  Creates a correction row (text = current
        prediction is unknown here, so an empty-text row only when none exists)."""
        with self.lock, self.db:
            row = self.db.execute("SELECT text FROM corrections WHERE page_id=? AND line_id=?",
                                  (page_id, line_id)).fetchone()
            if row is None:
                # no human text yet: still record the opt-in, text filled on next correction
                self.db.execute("INSERT INTO corrections(page_id, line_id, text, add_to_training, updated_at) "
                                "VALUES(?,?,?,?,?)", (page_id, line_id, "", int(on), now()))
            else:
                self.db.execute("UPDATE corrections SET add_to_training=?, updated_at=? WHERE page_id=? AND line_id=?",
                                (int(on), now(), page_id, line_id))

    def corrections(self, page_id: int) -> dict[str, dict]:
        return {r["line_id"]: dict(r) for r in
                self.db.execute("SELECT * FROM corrections WHERE page_id=?", (page_id,)).fetchall()}

    # ---------------------------------------------------------------- verification
    def set_verified(self, page_id: int, line_ids: list[str], on: bool) -> None:
        """Mark lines as human-checked (text is final). Does not change the text itself."""
        with self.lock, self.db:
            for line_id in line_ids:
                row = self.db.execute("SELECT 1 FROM corrections WHERE page_id=? AND line_id=?",
                                      (page_id, line_id)).fetchone()
                if row is None:
                    self.db.execute("INSERT INTO corrections(page_id, line_id, text, verified, updated_at) "
                                    "VALUES(?,?,?,?,?)", (page_id, line_id, "", int(on), now()))
                else:
                    self.db.execute("UPDATE corrections SET verified=?, updated_at=? WHERE page_id=? AND line_id=?",
                                    (int(on), now(), page_id, line_id))

    def verify_stats(self, run_id: int | None, page_id: int) -> tuple[int, int]:
        """(verified lines, total lines) of one page in one run."""
        res = self.result(run_id, page_id) if run_id else None
        if not res:
            return 0, 0
        total = len(res.get("lines", []))
        ids = {l["id"] for l in res.get("lines", [])}
        v_ids = {r[0] for r in self.db.execute("SELECT line_id FROM corrections WHERE page_id=? AND verified=1",
                                               (page_id,))}
        return len(ids & v_ids), total

    def history(self, page_id: int, line_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM history WHERE page_id=? AND line_id=? ORDER BY id", (page_id, line_id)).fetchall()]

    def undo_correction(self, page_id: int, line_id: str) -> str | None:
        """Revert the last edit of a line (redo = correct() again)."""
        with self.lock, self.db:
            h = self.db.execute("SELECT * FROM history WHERE page_id=? AND line_id=? ORDER BY id DESC LIMIT 1",
                                (page_id, line_id)).fetchone()
            if not h:
                return None
            if h["old"] is None:
                self.db.execute("DELETE FROM corrections WHERE page_id=? AND line_id=?", (page_id, line_id))
            else:
                self.db.execute("UPDATE corrections SET text=?, updated_at=? WHERE page_id=? AND line_id=?",
                                (h["old"], now(), page_id, line_id))
            self.db.execute("DELETE FROM history WHERE id=?", (h["id"],))
            return h["old"]

    # ---------------------------------------------------------------- merged view
    def page_lines(self, run_id: int, page_id: int) -> list[dict]:
        res = self.result(run_id, page_id)
        if not res:
            return []
        corr = self.corrections(page_id)
        out = []
        for l in sorted(res["lines"], key=lambda l: l["order"]):
            c = corr.get(l["id"])
            has_text = bool(c and c["text"])        # flag-only rows have empty text
            d = dict(l)
            d["prediction"] = l["text"]
            d["text"] = c["text"] if has_text else l["text"]
            d["corrected"] = has_text
            d["add_to_training"] = bool(c["add_to_training"]) if c else False
            d["verified"] = bool(c and c.get("verified"))
            out.append(d)
        return out


# -------------------------------------------------------------------- queue

class BookQueue:
    """Process pages in order; pause/cancel/resume; survives crashes."""

    def __init__(self, project: Project, recognizer, model_path: str, options: dict | None = None,
                 progress: Callable[[dict], None] | None = None):
        self.p = project
        self.rec = recognizer
        self.options = options or {}
        mv = recognizer.info.get("model_version") or recognizer.info.get("weights_hash")
        self.run_id = project.get_or_create_run(mv, recognizer.info.get("vocab_hash", ""), model_path, self.options)
        self.stop_event = threading.Event()
        self.cancelled = False
        self.progress = progress or (lambda d: None)

    def pause(self):
        self.stop_event.set()

    def cancel(self):
        self.cancelled = True
        self.stop_event.set()

    def todo(self, page_ids: Iterable[int] | None = None) -> list[int]:
        done = {r["page_id"] for r in self.p.db.execute(
            "SELECT page_id FROM page_results WHERE run_id=? AND status='done'", (self.run_id,))}
        ids = [r["id"] for r in self.p.pages()] if page_ids is None else list(page_ids)
        return [i for i in ids if i not in done]

    def run(self, page_ids: Iterable[int] | None = None, dpi: float = 300.0) -> dict:
        from ..imaging.io import load_page
        from ..imaging.preprocess import Pipeline
        from ..layout.segment import PageLayout
        from ..pipeline import OcrOptions, ocr_page
        todo = self.todo(page_ids)
        stats = {"run_id": self.run_id, "processed": 0, "errors": 0, "stopped": False, "disk_full": False}
        for k, pid in enumerate(todo):
            if self.stop_event.is_set():
                stats["stopped"] = True
                break
            self.progress({"page_id": pid, "index": k, "total": len(todo), "state": "running"})
            try:
                row = self.p.db.execute("SELECT * FROM pages WHERE id=?", (pid,)).fetchone()
                page = load_page(self.p.page_ref(pid), dpi)
                pre = Pipeline.from_json(json.loads(row["preprocess"] or "[]"))
                layout = None
                if row["layout"]:
                    layout = _layout_with_labels(json.loads(row["layout"]), page, pre)
                res = ocr_page(page, self.rec, OcrOptions(dpi=dpi, beam=int(self.options.get("beam", 5))),
                               preprocess=pre, layout=layout)
                if not (pre and pre.ops):
                    # PDF page with its own Unicode text: that text is exact, use it on our line boxes
                    from ..imaging.textlayer import apply_text_layer
                    res = apply_text_layer(res, page.ref, dpi)
                engine = self.options.get("engine")
                if engine in ("easyocr", "tesseract"):
                    # built-in layout + the other engine's text; lines it cannot read keep ours
                    if engine == "easyocr":
                        from ..gui.pretrained import retext_page
                    else:
                        from ..ocr.tesseract import retext_page
                    processed = pre.apply(page.image) if pre and pre.ops else page.image
                    res = retext_page(res, processed)
                self.p.save_result(self.run_id, pid, "done", res, layout=res["layout"])
                stats["processed"] += 1
            except DiskFullError:
                stats["disk_full"] = True
                stats["stopped"] = True
                self.progress({"page_id": pid, "state": "disk_full"})
                break
            except Exception as e:  # damaged page: record and continue
                stats["errors"] += 1
                try:
                    self.p.save_result(self.run_id, pid, "error", None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
                except DiskFullError:
                    stats["disk_full"] = True
                    break
                self.progress({"page_id": pid, "state": "error", "error": str(e)})
        if self.cancelled:
            with self.p.lock, self.p.db:
                self.p.db.execute("UPDATE runs SET status='cancelled' WHERE id=?", (self.run_id,))
        elif not self.todo(page_ids):
            with self.p.lock, self.p.db:
                self.p.db.execute("UPDATE runs SET status='complete', finished_at=? WHERE id=?", (now(), self.run_id))
        stats["report"] = self.p.status_report(self.run_id)
        return stats


def _layout_with_labels(layout_json: dict, page, pre):
    """Re-derive component labels for a stored layout so own-pixel crops work.

    Stored (possibly hand-edited) layouts keep their line ids; manual lines
    are cropped by polygon."""
    from ..imaging.preprocess import ink_map
    from ..layout.segment import PageLayout, Segmenter
    img = pre.apply(page.image) if pre.ops else page.image
    fresh = Segmenter().segment(img)
    lay = PageLayout.from_json(layout_json)
    lay.ink = fresh.ink
    lay.labels = fresh.labels
    # stored automatic lines reuse the fresh components when the box is identical;
    # anything else (hand-drawn, split, merged) is cropped by its polygon
    for ln in lay.lines:
        if ln.manual or fresh.labels is None:
            ln.manual = True
            continue
        same = [f for f in fresh.lines if f.bbox == ln.bbox]
        if same:
            ln.comp_ids = same[0].comp_ids
        else:
            ln.manual = True
    return lay
