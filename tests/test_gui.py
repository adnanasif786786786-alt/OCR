"""Editor: HTTP API and a real headless-browser check of the RTL UI."""
import base64
import json
import shutil
import time
import urllib.request
from pathlib import Path

import pytest

from naqsh.gui.server import serve
from naqsh.model.runtime import load_recognizer
from naqsh.project.store import BookQueue, Project

FX = Path(__file__).parent / "fixtures"
MODEL = FX / "tiny_model"


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    d = tmp_path_factory.mktemp("gui") / "proj"
    p = Project(d, create=True)
    p.add_document(FX / "book3.pdf", "1-2")
    BookQueue(p, load_recognizer(MODEL), str(MODEL)).run(dpi=200)
    p.close()
    httpd, url, app = serve(project=str(d), model_dir=str(MODEL), open_browser=False, block=False)
    yield url, app, d
    httpd.shutdown()


def test_api_roundtrip(server):
    url, app, d = server
    st = _get(url + "api/state")
    assert st["model"]["status"] == "ok" and len(st["project"]["pages"]) == 2
    pid = st["project"]["pages"][0]["id"]
    lines = _get(url + f"api/page/{pid}/lines")
    assert lines["existing_text_layer"]["used_as_ocr"] is False
    lid = lines["lines"][2]["id"]
    _post(url + f"api/page/{pid}/line/{lid}", {"text": "جلد ۲ (ص ۱۲۳)، باب 4", "add_to_training": True})
    l2 = _get(url + f"api/page/{pid}/lines")["lines"][2]
    assert l2["text"] == "جلد ۲ (ص ۱۲۳)، باب 4" and l2["corrected"] and l2["add_to_training"]
    assert l2["prediction"] != l2["text"]
    hits = _get(url + "api/search?q=" + urllib.parse.quote("ص ۱۲۳"))
    assert hits and hits[0]["line_id"] == lid
    for fmt in ("txt", "json", "html", "pdf"):
        r = _post(url + "api/export", {"format": fmt})
        assert Path(r["out"]).exists()
    assert "جلد ۲ (ص ۱۲۳)، باب 4" in (d / "exports" / "book.txt").read_text(encoding="utf-8")
    prev = _post(url + "api/export", {"format": "book-html", "preview": True, "options": {}})
    assert any(x["reason"] in ("running header", "page number") for x in prev["preview"])
    u = _post(url + f"api/page/{pid}/line/{lid}/undo", {})
    assert u["text"] is None  # back to the model's prediction


def test_model_missing_shows_training_screen(tmp_path):
    httpd, url, app = serve(project=None, model_dir=str(tmp_path / "nomodel"), open_browser=False, block=False)
    try:
        st = _get(url + "api/state")
        assert st["model"]["status"] == "missing"
    finally:
        httpd.shutdown()


def _browser():
    pw = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("no Chrome/Chromium for UI test")
    return pw, chrome


def test_ui_in_headless_browser(server):
    pw, chrome = _browser()
    url, app, d = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        page = b.new_page(viewport={"width": 1500, "height": 950})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_selector(".line > input", timeout=20000)
        assert page.evaluate("document.documentElement.dir") == "rtl"
        assert "نقش" in page.title()
        n_lines = page.locator(".line").count()
        n_polys = page.locator("#overlay polygon").count()
        assert n_lines > 5 and n_polys == n_lines
        # scan → text link
        page.locator("#overlay polygon").nth(4).click(force=True)
        assert page.locator(".line.sel").count() == 1
        sel_id = page.locator(".line.sel").get_attribute("id")
        # text → scan link and keyboard navigation
        page.locator(".line > input").nth(6).focus()
        assert page.locator("#overlay polygon.sel").count() == 1
        page.keyboard.press("Alt+ArrowDown")
        assert page.locator(".line.sel").get_attribute("id") != sel_id
        # edit, save with Enter, verify persisted via API
        inp = page.locator(".line > input").nth(3)
        inp.fill("عَلِمَ / عُلِمَ")
        inp.press("Enter")
        time.sleep(0.5)
        pid = _get(url + "api/state")["project"]["pages"][0]["id"]
        assert any(l["text"] == "عَلِمَ / عُلِمَ" for l in _get(url + f"api/page/{pid}/lines")["lines"])
        page.screenshot(path=str(Path(__file__).parent.parent / "docs" / "screenshot_editor.png"))
        assert not errors, errors
        b.close()


def test_scan_pdf_text_layer_is_used_exactly(server):
    """A PDF page whose own text is Unicode Urdu is returned as that text (no OCR); others are OCR'd."""
    import base64
    from naqsh.imaging.io import existing_text_info
    import pypdfium2 as pdfium
    url, app, d = server
    raw = (FX / "urdu_text_layer.pdf").read_bytes()
    pdf = pdfium.PdfDocument(raw)
    layers = [pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]
    pdf.close()
    expected_exact = [t for t in layers if len(t.strip()) >= 20 and existing_text_info(t)["looks_unicode_urdu_arabic"]]
    assert expected_exact, "fixture must carry a Unicode Urdu text layer"
    body = {"image": "data:application/pdf;base64," + base64.b64encode(raw).decode(), "engine": "own"}
    r = app.scan_image(body)
    assert r["status"] == "ok" and r["pages"] == len(layers)
    assert r["exact_pages"] == len(expected_exact)
    exact_lines = [l["text"] for l in r["lines"] if l["source"] == "pdf-text"]
    for t in expected_exact:
        for ln in t.splitlines():
            if ln.strip():
                assert ln.strip() in exact_lines


def test_api_info_advertises_engines_and_match_modes(server):
    url, app, d = server
    info = _get(url + "api/info")
    assert info["engines"]["own"] is True and set(info["match_modes"]) == {"urdu", "strict"}
    assert "tesseract" in info and "lan_url" in info


def _pdf_body():
    import base64
    raw = (FX / "urdu_text_layer.pdf").read_bytes()
    return "data:application/pdf;base64," + base64.b64encode(raw).decode()


def test_find_word_over_http_reports_place_and_reuses_the_scan(server):
    """The word search is the same code path as the CLI, reached over the API."""
    url, app, d = server
    r = _post(url + "api/find-word", {"word": "حضرت", "image": _pdf_body()})
    assert r["status"] == "ok" and r["count"] == 4 and r["engine"] == "pdf-text"
    assert sorted({m["page"] for m in r["matches"]}) == [0, 1]
    assert all(m["exact"] and "حضرت" in m["line_text"] for m in r["matches"])
    # the scan is remembered, so searching again needs no upload and no re-read
    sid = app.scan_image({"image": _pdf_body(), "engine": "own"})["scan_id"]
    again = _post(url + "api/find-word", {"word": "اللہ", "scan_id": sid})
    assert again["status"] == "ok" and again["count"] >= 1 and again["scan_id"] == sid


def test_find_word_match_mode_over_http(server):
    url, app, d = server
    sid = app.scan_image({"image": _pdf_body(), "engine": "own"})["scan_id"]
    assert _post(url + "api/find-word", {"word": "الحج", "scan_id": sid})["count"] == 2
    strict = _post(url + "api/find-word", {"word": "الحج", "scan_id": sid, "mode": "strict"})
    assert strict["count"] == 0


def test_find_word_rejects_bad_requests(server):
    url, app, d = server
    assert _post(url + "api/find-word", {"word": "  "})["status"] == "bad_request"
    sid = app.scan_image({"image": _pdf_body(), "engine": "own"})["scan_id"]
    bad = _post(url + "api/find-word", {"word": "اللہ", "scan_id": sid, "mode": "lenient"})
    assert bad["status"] == "bad_request"
    # a scan that is no longer in memory, with nothing to re-read, says so plainly
    gone = _post(url + "api/find-word", {"word": "اللہ", "scan_id": "deadbeefcafe"})
    assert gone["status"] == "no_scan" and "again" in gone["error"]


# --------------------------------------------- a long document is read to the end
def test_scan_reads_every_page_in_slices_and_reports_where_it_is(server):
    url, app, d = server
    b64 = base64.b64encode((FX / "book3.pdf").read_bytes()).decode()
    j = _post(url + "api/scan", {"image": b64, "engine": "own", "chunk": 1})
    assert j["status"] == "ok" and j["pages_total"] == 3
    assert j["pages_done"] == 1 and j["done"] is False and j["upload_id"]
    first_text = j["text"]
    for _ in range(9):
        if j["done"]:
            break
        j = _post(url + "api/scan", {"upload_id": j["upload_id"], "chunk": 1})
        assert j["status"] == "ok"
    assert j["done"] is True and j["pages_done"] == 3 and j["truncated"] is False
    assert j["upload_id"] is None and len(j["page_sizes"]) == 3
    assert j["text"].startswith(first_text)        # slices accumulate, never rewrite
    assert not app.uploads                         # raw bytes are freed once read


def test_a_word_search_on_a_fresh_upload_still_covers_the_whole_document(server):
    """Reading in slices must not quietly shrink a search to the first slice."""
    url, app, d = server
    b64 = base64.b64encode((FX / "book3.pdf").read_bytes()).decode()
    out = _post(url + "api/find-word", {"image": b64, "word": "نماز", "chunk": 1})
    assert out["status"] == "ok"
    res = list(app.scans.values())[-1]
    assert res["pages"] == 3 and res["pages_total"] == 3
    assert not app.uploads


def test_an_upload_no_longer_in_memory_is_named_not_silently_restarted(server):
    url, app, d = server
    j = _post(url + "api/scan", {"upload_id": "nosuchupload"})
    assert j["status"] == "no_upload" and "again" in j["error"]
