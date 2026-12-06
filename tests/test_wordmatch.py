"""Exact single-word lookup: matching rules, word boxes, scanning and the CLI.

The feature's promise is narrow and worth pinning down: find a word *as a word*,
in Urdu spelling as a reader understands it, and say where it is.  These tests
cover the three things that make it more than string search — spelling variants,
spaces the scan invented, and substrings that are not the word — plus the box
and confidence that come back with every hit.
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

from naqsh.ocr import words as WD
from naqsh.ocr.lookup import crops, find_in_result, highlight, scan_and_find
from naqsh.ocr.scan import (ENGINES, ScanError, available_engines, count_pages, decode_upload,
                            load_pages, public_lines, scan_bytes)
from naqsh.text import wordmatch as W

ROOT = Path(__file__).resolve().parents[1]
FX = Path(__file__).parent / "fixtures"
MODEL = FX / "tiny_model"
TEXT_PDF = FX / "urdu_text_layer.pdf"
PAGE = FX / "acceptance_page.png"


# --------------------------------------------------------------- comparison form
def test_fold_urdu_mode_ignores_harakat_tatweel_and_letter_shapes():
    assert W.same_word("الْحَجَّ", "الحج")              # harakat
    assert W.same_word("کتـــاب", "کتاب")              # tatweel
    assert W.same_word("كتابي", "کتابی")               # Arabic kaf/yeh -> Urdu
    assert W.same_word("مسئلہ", "مسئله")               # he / heh goal
    assert W.same_word("آدم", "ادم")                   # alef madda


def test_urdu_mode_keeps_genuinely_different_letters_apart():
    """ن/ں, ر/ڑ, د/ڈ, ت/ٹ are different letters — folding them would merge real words."""
    for a, b in [("ان", "اں"), ("بر", "بڑ"), ("باد", "باڈ"), ("بات", "باٹ")]:
        assert not W.same_word(a, b), (a, b)


def test_strict_mode_is_codepoint_exact():
    assert not W.same_word("الْحَجَّ", "الحج", mode="strict")
    assert not W.same_word("كتابي", "کتابی", mode="strict")
    assert W.same_word("کتاب", "کتاب", mode="strict")


def test_unknown_mode_refused():
    with pytest.raises(ValueError):
        W.fold("کتاب", "lenient")


def test_key_ignores_spaces_and_edge_punctuation():
    assert W.key("نما ز") == W.key("نماز")
    assert W.key("(نماز)،") == W.key("نماز")
    assert W.key("۱۲نماز") == W.key("نماز")
    assert W.key("") == "" and not W.same_word("", "")


# ------------------------------------------------------------------- whole words
def _line(text, **kw):
    return dict({"text": text}, **kw)


def test_whole_token_match_and_substring_guard():
    assert W.count_exact("یہ نماز ہے", "نماز") == 1
    assert W.count_exact("نمازی", "نماز") == 0            # a longer word, not the word
    assert W.count_exact("بےنماز", "نماز") == 0
    assert W.count_exact("نماز نماز نماز", "نماز") == 3


def test_scan_split_word_counts_once_as_joined():
    r = W.find_in_text("یہ نما ز ہے", "نماز")
    assert r.count == 1
    m = r.matches[0]
    assert m.kind == "joined" and m.exact and m.n_tokens == 2 and m.text == "نما ز"


def test_join_respects_max_join_and_does_not_cross_other_words():
    assert W.count_exact("نم ا ز", "نماز", ) == 1                      # three fragments
    assert W.find_in_text("نم ا ز", "نماز", max_join=2).count == 0      # not allowed to glue 3
    # gluing must stop as soon as the run cannot become the word
    assert W.count_exact("نما ہے ز", "نماز") == 0


def test_part_mode_is_opt_in_and_marked_inexact():
    r = W.find_in_text("نمازی", "نماز", allow_part=True)
    assert len(r.matches) == 1 and r.count == 0            # reported, but not an exact hit
    m = r.matches[0]
    assert m.kind == "part" and not m.exact


def test_match_carries_place_confidence_and_box():
    lines = [_line("الف ب", page=0, line=0,
                   words=[{"text": "الف", "conf": 0.9, "bbox": [10, 5, 40, 25]},
                          {"text": "ب", "conf": 0.5, "bbox": [45, 5, 60, 25]}]),
             _line("نما ز", page=2, line=7,
                   words=[{"text": "نما", "conf": 0.8, "bbox": [10, 50, 30, 70]},
                          {"text": "ز", "conf": 0.6, "bbox": [32, 50, 44, 70]}])]
    r = W.find_in_lines(lines, "الف")
    assert r.matches[0].bbox == [10, 5, 40, 25] and r.matches[0].conf == 0.9
    assert r.matches[0].page == 0 and r.matches[0].line == 0
    j = W.find_in_lines(lines, "نماز").matches[0]
    assert j.bbox == [10, 50, 44, 70]                      # union of the glued tokens
    assert j.conf == 0.7 and j.page == 2 and j.line == 7    # mean of the two
    assert j.line_text == "نما ز" and j.word_index == 0


def test_result_json_shape():
    d = W.find_in_text("نماز نمازی", "نماز", allow_part=True).to_json()
    assert d["query"] == "نماز" and d["mode"] == "urdu" and d["count"] == 1 and d["total"] == 2
    assert {"text", "kind", "exact", "conf", "page", "line", "bbox"} <= set(d["matches"][0])


def test_empty_query_and_empty_lines_find_nothing():
    assert W.count_exact("نماز", "") == 0
    assert W.count_exact("نماز", "   ") == 0
    assert W.find_in_lines([], "نماز").count == 0
    assert W.find_in_line_words([], "نماز") == []


# -------------------------------------------------------------------- word boxes
def test_words_from_character_boxes():
    line = {"text": "اب ج", "bbox": [100, 10, 200, 40], "raw_sweep": "ba j",
            "char_x": [[100, 120], [120, 140], [140, 150], [150, 170]],
            "char_conf": [0.9, 0.8, 0.5, 0.7]}
    ws = WD.words_from_line(line)
    assert len(ws) == 2
    assert ws[0]["bbox"] == [100, 10, 140, 40] and ws[0]["conf"] == 0.8   # min of its chars
    assert ws[1]["bbox"] == [150, 10, 170, 40] and ws[1]["conf"] == 0.7


def test_words_fall_back_to_the_line_box_when_char_boxes_collapse():
    """A model that emits one frame gives every char the same x-range: use the line."""
    line = {"text": "اب ج", "bbox": [100, 10, 200, 40], "raw_sweep": "ba j",
            "char_x": [[300, 300]] * 4, "char_conf": [0.9] * 4}
    for w in WD.words_from_line(line):
        assert w["bbox"] == [100, 10, 200, 40]


def test_text_only_line_uses_its_own_box_and_conf():
    ws = WD.words_from_line({"text": "الف ب", "bbox": [5, 6, 7, 8], "conf": 0.42})
    assert [w["text"] for w in ws] == ["الف", "ب"]
    assert all(w["bbox"] == [5, 6, 7, 8] and w["conf"] == 0.42 for w in ws)


def test_line_with_no_box_yields_no_box_never_a_zero_box():
    """A PDF text layer knows the word exactly but not where it is: say so."""
    ws = WD.words_from_line({"text": "الف ب", "bbox": None, "conf": None})
    assert [w["bbox"] for w in ws] == [None, None]
    assert not WD.real_box(None) and not WD.real_box([0, 0, 0, 0]) and WD.real_box([0, 0, 1, 1])


def test_engine_supplied_words_pass_through_untouched():
    given = [{"text": "کتاب", "conf": 0.93, "bbox": [1, 2, 3, 4]}]
    out = WD.words_from_line({"text": "کتاب", "words": given, "bbox": [0, 0, 9, 9]})
    assert out == given and out[0] is not given[0]          # copied, not aliased


def test_attach_words_and_line_dicts():
    res = {"lines": [{"text": "الف ب", "bbox": [0, 0, 10, 10], "conf": 0.5, "order": 1},
                     {"text": "ج", "bbox": [0, 20, 10, 30], "conf": 0.7, "order": 0}]}
    WD.attach_words(res)
    assert all(l["words"] for l in res["lines"])
    ld = WD.line_dicts(res, page=3)
    assert [l["text"] for l in ld] == ["ج", "الف ب"]        # reading order
    assert [l["line"] for l in ld] == [0, 1] and all(l["page"] == 3 for l in ld)


# ---------------------------------------------------------------------- uploads
def test_decode_upload_accepts_bytes_base64_and_data_url():
    assert decode_upload(b"hello") == b"hello"
    assert decode_upload(base64.b64encode(b"hello").decode()) == b"hello"
    url = "data:image/png;base64," + base64.b64encode(b"hello").decode()
    assert decode_upload(url) == b"hello"


def test_load_pages_reads_pdf_and_image_and_refuses_rubbish():
    imgs, layers = load_pages(TEXT_PDF.read_bytes())
    assert len(imgs) == 2 and layers[0] and "حضرت" in layers[0]
    imgs, layers = load_pages(PAGE.read_bytes())
    assert len(imgs) == 1 and layers == [None]
    with pytest.raises(ScanError) as e:
        load_pages(b"%PDF-1.4 not really a pdf")
    assert e.value.status == "bad_image"
    with pytest.raises(ScanError):
        load_pages(b"certainly not an image")


def test_load_pages_honours_max_pages():
    assert len(load_pages(TEXT_PDF.read_bytes(), max_pages=1)[0]) == 1


def test_unknown_engine_refused():
    with pytest.raises(ScanError) as e:
        scan_bytes(PAGE.read_bytes(), engine="cloud-magic")
    assert e.value.status == "bad_engine"


def test_image_without_a_model_is_refused_not_guessed():
    with pytest.raises(ScanError) as e:
        scan_bytes(PAGE.read_bytes(), engine="own", rec=None)
    assert e.value.status == "model_missing"


def test_available_engines_lists_every_engine(monkeypatch):
    from naqsh import offline
    monkeypatch.setattr(offline, "OPT_IN", set())      # probing Tesseract must not leak
    av = available_engines()
    assert set(av) == set(ENGINES) and av["own"] is True


# ------------------------------------------------------- scanning a real document
def test_pdf_text_layer_is_used_verbatim_and_never_re_ocrd():
    """Exact text needs no model and no engine, and is reported as exact."""
    res = scan_bytes(TEXT_PDF.read_bytes(), engine="own", rec=None)
    assert res["status"] == "ok" and res["model"] == "pdf-text"
    assert res["pages"] == 2 and res["exact_pages"] == 2
    assert all(l["source"] == "pdf-text" for l in res["lines"])
    assert "حضرت مولانا" in res["text"]
    assert res["page_sizes"] and len(res["page_sizes"]) == 2
    assert all(l.get("words") for l in res["lines"])        # every line is searchable


def test_find_word_in_text_layer_pdf_reports_every_page():
    res = scan_bytes(TEXT_PDF.read_bytes(), engine="own", rec=None)
    out = find_in_result(res, "حضرت")
    assert out["count"] == 4 and out["engine"] == "pdf-text"
    assert sorted({m["page"] for m in out["matches"]}) == [0, 1]
    assert all(m["kind"] == "word" and m["exact"] for m in out["matches"])
    assert all("حضرت" in m["line_text"] for m in out["matches"])


def test_harakat_in_the_page_is_found_by_a_plain_query():
    """The scan says الْحَجَّ; the user types الحج.  urdu mode finds it, strict does not."""
    res = scan_bytes(TEXT_PDF.read_bytes(), engine="own", rec=None)
    assert find_in_result(res, "الحج", mode="urdu")["count"] == 2
    assert find_in_result(res, "الحج", mode="strict")["count"] == 0
    assert find_in_result(res, "الْحَجَّ", mode="strict")["count"] == 2


def test_word_that_is_absent_is_reported_as_absent():
    res = scan_bytes(TEXT_PDF.read_bytes(), engine="own", rec=None)
    out = find_in_result(res, "ہاتھی")
    assert out["count"] == 0 and out["matches"] == [] and out["total"] == 0


def test_truncation_is_flagged():
    res = scan_bytes(TEXT_PDF.read_bytes(), engine="own", rec=None)
    out = find_in_result(res, "اللہ", limit=1)
    assert len(out["matches"]) == 1 and out["truncated"] and out["total"] > 1


def test_boxless_matches_yield_no_crop_rather_than_a_corner_of_the_page():
    raw = TEXT_PDF.read_bytes()
    out = scan_and_find(raw, "حضرت", engine="own", rec=None)
    assert out["count"] == 4 and all(m["bbox"] is None for m in out["matches"])
    imgs, _ = load_pages(raw)
    assert crops(imgs, out["matches"]) == [None] * 4
    pages = highlight(imgs, out["matches"])                 # draws nothing, but still returns pages
    assert len(pages) == 2 and pages[0].size == imgs[0].size


def test_scan_and_find_can_return_the_text_too():
    out = scan_and_find(TEXT_PDF.read_bytes(), "اللہ", engine="own", rec=None, with_text=True)
    assert "اللہ" in out["text"] and out["count"] >= 1


def test_public_lines_is_small_and_complete():
    res = scan_bytes(TEXT_PDF.read_bytes(), engine="own", rec=None)
    pl = public_lines(res)
    assert len(pl) == res["n_lines"]
    assert set(pl[0]) == {"text", "conf", "suspicious", "kind", "source", "page", "line",
                          "bbox", "n_words"}
    assert pl[0]["n_words"] >= 1


# --------------------------------------------------------- the built-in model path
def test_builtin_model_scan_gives_searchable_words_with_boxes():
    from naqsh.model.runtime import load_recognizer
    res = scan_bytes(PAGE.read_bytes(), engine="own", rec=load_recognizer(MODEL))
    assert res["status"] == "ok" and res["n_lines"] > 0
    assert res["engine"] == "own" and res["engine_error"] is None
    assert res["avg_conf"] is not None
    for ln in res["lines"]:
        assert ln["words"], ln["text"]
        for w in ln["words"]:
            assert WD.real_box(w["bbox"])                   # every word is placed on the page
    # whatever the demo model read, searching for it finds it where it was read
    word = next(w for ln in res["lines"] for w in ln["words"] if len(w["text"]) > 2)
    out = find_in_result(res, word["text"])
    assert out["count"] >= 1
    hit = next(m for m in out["matches"] if m["bbox"] == word["bbox"])
    imgs, _ = load_pages(PAGE.read_bytes())
    assert crops(imgs, [hit])[0] is not None


# ------------------------------------------------------------- opt-in Tesseract
def _tesseract(monkeypatch):
    """Enable the opt-in engine for one test only.

    Probing or running Tesseract calls ``offline.permit("tesseract")``, which would
    otherwise stay set for the whole session and quietly disarm the guard that
    ``test_offline_model`` checks.  A fresh ``OPT_IN`` keeps it local.
    """
    from naqsh import offline
    monkeypatch.setattr(offline, "OPT_IN", set())
    offline.permit("tesseract")
    if not available_engines().get("tesseract"):
        pytest.skip("Tesseract is opt-in and not installed here")


def test_tesseract_gives_native_word_boxes_and_confidence(monkeypatch):
    _tesseract(monkeypatch)
    raw = PAGE.read_bytes()
    res = scan_bytes(raw, engine="tesseract")
    from naqsh.ocr import tesseract as T
    assert res["model"] == f"tesseract-{T.lang()}" and res["engine_error"] is None
    ws = [w for ln in res["lines"] for w in ln["words"]]
    assert len(ws) > 3
    assert all(WD.real_box(w["bbox"]) for w in ws)
    assert len({tuple(w["bbox"]) for w in ws}) > 1          # distinct, not one line box
    assert any(w["conf"] is not None for w in ws)
    out = find_in_result(res, ws[0]["text"])
    assert out["count"] >= 1
    assert crops(load_pages(raw)[0], out["matches"])[0] is not None


def test_tesseract_boxes_are_in_uploaded_page_coordinates(monkeypatch):
    """Pages are shrunk before the engine reads them; boxes must come back unscaled."""
    _tesseract(monkeypatch)
    raw = PAGE.read_bytes()
    w, h = load_pages(raw)[0][0].size
    res = scan_bytes(raw, engine="tesseract")
    for ln in res["lines"]:
        for b in [ln["bbox"]] + [x["bbox"] for x in ln["words"]]:
            assert 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h, b


# ------------------------------------------------------------------------- CLI
def _cli(*args):
    return subprocess.run([sys.executable, "-m", "naqsh.cli", *args], capture_output=True,
                          text=True, encoding="utf-8", cwd=ROOT)


def test_cli_find_word_prints_matches_and_exits_zero_on_a_hit():
    r = _cli("find-word", str(TEXT_PDF), "--word", "حضرت", "--context")
    assert r.returncode == 0, r.stderr
    assert "4 exact match(es)" in r.stdout and "pdf-text" in r.stdout
    assert "حضرت مولانا" in r.stdout                         # --context printed the line
    assert "box –" in r.stdout and "[0, 0, 0, 0]" not in r.stdout


def test_cli_exits_one_when_the_word_is_absent():
    r = _cli("find-word", str(TEXT_PDF), "--word", "ہاتھی")
    assert r.returncode == 1 and "0 exact match(es)" in r.stdout


def test_cli_json_output_is_machine_readable():
    r = _cli("find-word", str(TEXT_PDF), "--word", "اللہ", "--json")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["query"] == "اللہ" and d["count"] >= 1 and d["file"] == str(TEXT_PDF)
    assert d["engine"] == "pdf-text" and len(d["matches"]) == d["total"]


def test_cli_strict_mode_is_honoured():
    assert _cli("find-word", str(TEXT_PDF), "--word", "الحج", "--mode", "strict").returncode == 1
    assert _cli("find-word", str(TEXT_PDF), "--word", "الحج", "--mode", "urdu").returncode == 0


def test_cli_highlight_writes_one_picture_per_page(tmp_path):
    out = tmp_path / "hl"
    r = _cli("find-word", str(TEXT_PDF), "--word", "حضرت", "--highlight", str(out))
    assert r.returncode == 0, r.stderr
    assert len(sorted(out.glob("*.png"))) == 2


def test_cli_engines_reports_what_can_read_a_page():
    r = _cli("engines", "--model", str(MODEL))
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert set(d["engines"]) == set(ENGINES) and d["engines"]["own"] is True
    assert "built_in_model" in d and "tesseract" in d


# ------------------------------------------------- every page, and nothing invented
def test_count_pages_tells_the_truth_without_rendering():
    assert count_pages(TEXT_PDF.read_bytes()) == 2
    assert count_pages(PAGE.read_bytes()) == 1
    with pytest.raises(ScanError):
        count_pages(b"%PDF-1.4 not really a pdf")


def test_a_slice_reports_the_whole_document_and_numbers_pages_absolutely():
    raw = TEXT_PDF.read_bytes()
    first = scan_bytes(raw, engine="own", rec=None, max_pages=1, first_page=0)
    assert (first["pages"], first["pages_total"], first["truncated"]) == (1, 2, True)
    assert {l["page"] for l in first["lines"]} == {0}
    second = scan_bytes(raw, engine="own", rec=None, max_pages=1, first_page=1)
    assert (second["pages"], second["pages_total"], second["truncated"]) == (1, 2, False)
    assert {l["page"] for l in second["lines"]} == {1}      # absolute, not 0 again


def test_reading_in_slices_gives_exactly_the_text_of_reading_it_whole():
    raw = TEXT_PDF.read_bytes()
    whole = scan_bytes(raw, engine="own", rec=None)
    parts = [scan_bytes(raw, engine="own", rec=None, max_pages=1, first_page=k)["text"]
             for k in (0, 1)]
    assert (chr(10) * 2).join(x for x in parts if x) == whole["text"]
    assert whole["truncated"] is False and whole["pages_total"] == 2


def test_a_picture_has_no_second_page_to_invent():
    res = scan_bytes(PAGE.read_bytes(), engine="own", rec=None, first_page=1)
    assert (res["pages"], res["pages_total"], res["truncated"]) == (0, 1, False)
    assert res["lines"] == [] and res["text"] == ""


def test_a_page_that_yields_no_text_is_reported_not_hidden():
    from naqsh.model.runtime import load_recognizer
    res = scan_bytes((FX / "blank.png").read_bytes(), engine="own", rec=load_recognizer(MODEL))
    assert res["empty_pages"] == [0]
