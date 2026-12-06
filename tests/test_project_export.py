"""Project storage, book queue (pause/resume/errors/disk-full), exports."""
import json
import subprocess
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image

from naqsh.export import text as tx
from naqsh.export.pdf import write_searchable_pdf
from naqsh.model.runtime import ModelMissingError, find_model, load_recognizer
from naqsh.project.store import BookQueue, DiskFullError, Project

FX = Path(__file__).parent / "fixtures"
MODEL = FX / "tiny_model"
ACCEPT = ["جلد ۲ (ص ۱۲۳)، باب 4", "عَلِمَ / عُلِمَ"]


@pytest.fixture(scope="module")
def rec():
    return load_recognizer(MODEL)


def _texts(p, run):
    return [[l["text"] for l in p.page_lines(run, r["id"])] for r in p.pages()]


def test_missing_model_is_explicit(tmp_path):
    with pytest.raises(ModelMissingError):
        find_model(tmp_path)
    with pytest.raises(ModelMissingError):
        load_recognizer(tmp_path)


def test_resume_equals_continuous_and_no_duplicates(tmp_path, rec):
    a = Project(tmp_path / "A", create=True)
    a.add_document(FX / "book3.pdf")
    q = BookQueue(a, rec, str(MODEL))
    seen = []

    def prog(d):
        if d.get("state") == "running":
            seen.append(d["page_id"])
            if len(seen) == 2:
                q.pause()  # stop after the current page
    q.progress = prog
    s1 = q.run(dpi=200)
    assert s1["stopped"] and s1["processed"] == 2
    rep = a.status_report(q.run_id)
    assert rep["done"] == 2 and rep["pending"] == 1 and rep["incomplete"][0]["status"] == "pending"
    # human correction survives resume and re-runs
    first = a.pages()[0]["id"]
    l0 = a.page_lines(q.run_id, first)[0]
    a.correct(first, l0["id"], "حج گائیڈ", old=l0["text"])
    q2 = BookQueue(a, rec, str(MODEL))
    assert q2.run_id == q.run_id
    s2 = q2.run(dpi=200)
    assert s2["processed"] == 1 and a.status_report(q.run_id)["done"] == 3
    q3 = BookQueue(a, rec, str(MODEL))
    assert q3.run(dpi=200)["processed"] == 0  # nothing duplicated
    n = a.db.execute("SELECT COUNT(*) FROM page_results WHERE run_id=?", (q.run_id,)).fetchone()[0]
    assert n == 3
    b = Project(tmp_path / "B", create=True)
    b.add_document(FX / "book3.pdf")
    qb = BookQueue(b, rec, str(MODEL))
    qb.run(dpi=200)
    ta, tb = _texts(a, q.run_id), _texts(b, qb.run_id)
    assert ta[0][0] == "حج گائیڈ" and ta[0][1:] == tb[0][1:] and ta[1:] == tb[1:]
    # adding the same document again does not duplicate pages
    a.add_document(FX / "book3.pdf")
    assert len(a.pages()) == 3


def test_new_model_new_run_and_undo(tmp_path, rec):
    p = Project(tmp_path / "P", create=True)
    p.add_document(FX / "book3.pdf", "1")
    q = BookQueue(p, rec, str(MODEL))
    q.run(dpi=200)
    pid = p.pages()[0]["id"]
    line = p.page_lines(q.run_id, pid)[2]
    p.correct(pid, line["id"], "پہلی ترمیم")
    p.correct(pid, line["id"], "دوسری ترمیم")
    assert p.page_lines(q.run_id, pid)[2]["text"] == "دوسری ترمیم"
    assert p.undo_correction(pid, line["id"]) == "پہلی ترمیم"
    assert len(p.history(pid, line["id"])) == 1
    rec.info = dict(rec.info, model_version="other-model")
    q2 = BookQueue(p, rec, str(MODEL))
    assert q2.run_id != q.run_id
    q2.run(dpi=200)
    assert p.page_lines(q2.run_id, pid)[2]["text"] == "پہلی ترمیم"  # correction applies to the new run too
    assert p.result(q.run_id, pid) is not None                       # old run kept


def test_damaged_and_blank_pages(tmp_path, rec):
    p = Project(tmp_path / "D", create=True)
    p.add_document(FX / "blank.png")
    bad = tmp_path / "bad.png"
    Image.new("RGB", (100, 100), "white").save(bad)
    p.add_document(bad, copy=True)
    copied = Path(p.db.execute("SELECT path FROM documents ORDER BY id DESC").fetchone()["path"])
    copied.write_bytes(b"\x89PNG broken")  # damage the project copy, original untouched
    q = BookQueue(p, rec, str(MODEL))
    st = q.run()
    assert st["errors"] == 1 and st["processed"] == 1
    blank = p.result(q.run_id, p.pages()[0]["id"])
    assert blank["lines"] == []
    assert st["report"]["error"] == 1 and st["report"]["incomplete"][0]["status"] == "error"


def test_disk_full_stops_cleanly(tmp_path, rec, monkeypatch):
    p = Project(tmp_path / "F", create=True)
    p.add_document(FX / "book3.pdf")
    real = p.save_result
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise DiskFullError("simulated ENOSPC")
        return real(*a, **k)
    monkeypatch.setattr(p, "save_result", flaky)
    q = BookQueue(p, rec, str(MODEL))
    st = q.run(dpi=200)
    assert st["disk_full"] and st["report"]["done"] == 1 and st["report"]["pending"] == 2
    monkeypatch.setattr(p, "save_result", real)
    assert BookQueue(p, rec, str(MODEL)).run(dpi=200)["report"]["done"] == 3


# ------------------------------------------------------------------ exports

def _accept_pages():
    lines = [{"id": f"l{k:03d}", "order": k + 1, "kind": "paragraph", "text": t, "prediction": t,
              "bbox": [100, 80 + 120 * k, 1100, 160 + 120 * k], "polygon": [], "conf": 0.9}
             for k, t in enumerate(ACCEPT + ["وَاَتِمُّ الْحَجَّ وَالْعُمْرَةَ لِلّٰهِ (سورہ بقرہ)", "a < b & \"c\" <script>",
                                                 "مسجد “مشعر حرام” میں"])]
    lines.insert(0, {"id": "l000", "order": 0, "kind": "running_header", "text": "حج گائیڈ", "bbox": [800, 10, 1100, 60],
                     "polygon": []})
    lines.insert(1, {"id": "l00p", "order": 0.5, "kind": "page_number", "text": "۴", "bbox": [50, 10, 90, 60], "polygon": []})
    return [{"page_id": 1, "label": "p1", "width": 1200, "height": 700, "lines": lines}]


def test_txt_json_html_preserve_text():
    pages = _accept_pages()
    txt = tx.to_txt(pages)
    for t in ACCEPT:
        assert t in txt
    j = json.loads(tx.to_json(pages))
    assert [l["text"] for l in j["pages"][0]["lines"]][2:4] == ACCEPT
    h = tx.to_html(pages)
    assert 'dir="rtl"' in h and "<script>" not in h and "&lt;script&gt;" in h
    assert "جلد ۲ (ص ۱۲۳)، باب 4" in h
    # Arabic font span ends before the Urdu reference
    assert '<span class="ar" lang="ar">وَاَتِمُّ الْحَجَّ وَالْعُمْرَةَ لِلّٰهِ</span> (سورہ بقرہ)' in h


def test_book_html_chapters_and_exclusions():
    pages = _accept_pages()
    pages[0]["lines"].append({"id": "f1", "order": 99, "kind": "footnote", "text": "(۱) حاشیہ", "bbox": [1, 1, 2, 2], "polygon": []})
    pages[0]["lines"][2]["text"] = "جلد ۲ (ص ۱۲۳)، باب 4 (۱)"
    opt = tx.BookOptions(chapters=[{"title": "دیباچہ", "page_id": 1, "line_id": "l001"}])
    doc, excl = tx.to_book_html(pages, opt)
    assert '<h1><a id="chapter_0" class="c4" style="display: none;" href="#">دیباچہ</a>' in doc
    reasons = {e["reason"] for e in excl}
    assert {"running header", "page number", "footnote", "footnote marker"} <= reasons
    assert "حاشیہ" not in doc and "حج گائیڈ" not in doc
    assert "باب 4" in doc and "(۱)" not in doc.split("باب 4")[1][:10]
    assert pages[0]["lines"][2]["text"].endswith("(۱)")  # preview/export never edits the source


def test_searchable_pdf_copy_paste(tmp_path):
    pages = _accept_pages()
    assert "مسجد “مشعر حرام” میں" in [l["text"] for l in pages[0]["lines"]]
    out = write_searchable_pdf([{"image": Image.new("RGB", (1200, 900), "white"), "lines": pages[0]["lines"]}],
                               tmp_path / "a.pdf")
    doc = pdfium.PdfDocument(str(out))
    tp = doc[0].get_textpage()
    text = tp.get_text_range()
    for t in ACCEPT + ["وَاَتِمُّ الْحَجَّ وَالْعُمْرَةَ لِلّٰهِ (سورہ بقرہ)"]:
        assert t in text, (t, text)            # copy/paste text (PDFium = Chrome/Edge viewer)
    assert "مسجد “مشعر حرام” میں" in text   # curly quotes keep their direction
    s = tp.search("ص ۱۲۳")
    assert s.get_next() is not None           # search works
    # selection rectangles sit inside the line box (alignment)
    i = text.index("عَلِمَ")
    box = tp.get_charbox(i)
    page_h = doc[0].get_height()
    y_top_px = (page_h - box[3]) * 300 / 72
    assert 200 - 10 <= y_top_px <= 280 + 10


def test_pdf_keeps_vector_page_when_requested(tmp_path):
    out = write_searchable_pdf([{"image": Image.new("RGB", (1050, 1567), "white"), "lines": [],
                                 "source_pdf": str(FX / "book3.pdf"), "page_index": 0}], tmp_path / "v.pdf", keep_vector=True)
    assert pdfium.PdfDocument(str(out))[0].get_width() == pytest.approx(252, abs=1)


def test_harvest_only_opted_in_corrections(tmp_path, rec):
    from naqsh.data.schema import load_jsonl, validate
    from naqsh.project.harvest import harvest
    p = Project(tmp_path / "H", create=True)
    p.add_document(FX / "book3.pdf", "1")
    q = BookQueue(p, rec, str(MODEL))
    q.run(dpi=200)
    pid = p.pages()[0]["id"]
    ls = p.page_lines(q.run_id, pid)
    p.correct(pid, ls[3]["id"], "متن ایک", add_to_training=True)
    p.correct(pid, ls[4]["id"], "متن دو", add_to_training=False)
    p.close()
    n = harvest(tmp_path / "H", tmp_path / "ds", dpi=200)
    recs = load_jsonl(tmp_path / "ds" / "lines.jsonl")
    assert n == 1 and [r["text"] for r in recs] == ["متن ایک"] and recs[0]["status"] == "verified"
    assert not validate(recs, tmp_path / "ds")["errors"]


def test_a_page_that_produced_no_text_can_be_marked_but_is_not_by_default():
    pages = [{"page_id": 1, "label": "p1", "lines": []},
             {"page_id": 2, "label": "p2",
              "lines": [{"id": "l1", "order": 1, "kind": "paragraph", "text": "سلام",
                         "bbox": [0, 0, 9, 9], "polygon": []}]}]
    plain = tx.to_txt(pages)
    marked = tx.to_txt(pages, mark_empty=True)
    assert tx.EMPTY_PAGE_MARK not in plain      # nothing is added to the text unasked
    assert tx.EMPTY_PAGE_MARK in marked
    assert "سلام" in plain and "سلام" in marked
