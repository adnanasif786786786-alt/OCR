"""Pretrained OCR engine (EasyOCR) wiring: fallbacks, engine choice and run selection.

These tests do not load EasyOCR itself (that needs the separate .venv_ocr313 and is slow);
they check the logic around it, so they stay fast and run everywhere.
"""
import json

import pytest
from PIL import Image

from naqsh.gui import pretrained
from naqsh.gui import server as server_mod


def test_worker_module_imports_without_easyocr():
    # the main app imports the worker path only as a file; it must not import torch/easyocr itself
    import naqsh.gui._easy_worker as worker
    assert callable(worker.main)


def test_read_crops_empty_list_needs_no_engine(monkeypatch):
    monkeypatch.setattr(pretrained, "available", lambda: False)
    assert pretrained.read_crops([]) == []


def test_read_crops_reports_failure_when_engine_missing(monkeypatch):
    monkeypatch.setattr(pretrained, "available", lambda: False)
    assert pretrained.read_crops([Image.new("RGB", (10, 10))]) is None


def test_retext_page_keeps_builtin_text_when_engine_missing(monkeypatch):
    monkeypatch.setattr(pretrained, "available", lambda: False)
    res = {"lines": [{"text": "کتاب", "bbox": [0, 0, 50, 20], "conf": 0.9, "suspicious": False}]}
    out = pretrained.retext_page(res, Image.new("RGB", (100, 100), "white"))
    assert out["engine"] == "built-in"
    assert out["lines"][0]["text"] == "کتاب"          # untouched


def test_retext_page_replaces_text_and_keeps_layout(monkeypatch):
    monkeypatch.setattr(pretrained, "available", lambda: True)
    monkeypatch.setattr(pretrained, "read_crops",
                        lambda crops: [{"text": "نیا متن", "conf": 0.8} for _ in crops])
    res = {"lines": [{"text": "پرانا", "bbox": [5, 5, 60, 30], "conf": 0.2, "suspicious": True,
                      "low_conf_chars": [0], "char_conf": [0.2], "raw_sweep": "پرانا", "order": 1}]}
    out = pretrained.retext_page(res, Image.new("RGB", (100, 100), "white"))
    ln = out["lines"][0]
    assert out["engine"] == "easyocr-ur"
    assert ln["text"] == "نیا متن" and ln["conf"] == 0.8
    assert ln["low_conf_chars"] == [] and ln["suspicious"] is False
    assert ln["order"] == 1 and ln["bbox"] == [5, 5, 60, 30]     # layout unchanged


def test_effective_engine_falls_back_to_own_without_easyocr(monkeypatch):
    app = server_mod.App.__new__(server_mod.App)
    app.ocr_engine = "easyocr"
    monkeypatch.setattr(server_mod.pretrained, "available", lambda: False)
    assert app.effective_engine() == "own"
    monkeypatch.setattr(server_mod.pretrained, "available", lambda: True)
    assert app.effective_engine() == "easyocr"
    app.ocr_engine = "own"
    assert app.effective_engine() == "own"


def test_run_for_selects_run_by_engine(tmp_path):
    from naqsh.project.store import Project
    p = Project(tmp_path / "proj", create=True)
    own = p.get_or_create_run("mv", "vh", "m", {})
    easy = p.get_or_create_run("mv", "vh", "m", {"engine": "easyocr"})
    assert p.run_for("own") == own
    assert p.run_for("easyocr") == easy
    assert json.loads(p.db.execute("SELECT options FROM runs WHERE id=?", (easy,)).fetchone()[0]) == {"engine": "easyocr"}


# ------------------------------------------------- which Tesseract model is used
# Tesseract's own urd model was trained on synthetic Naskh and misreads Nastaliq;
# scripts/tess_finetune.py builds urd_nast from the lines in datasets/.  When both
# are installed the fine-tune must win, without the caller asking for it.
def _fake_tessdata(monkeypatch, *dirs):
    from naqsh.ocr import tesseract as T
    monkeypatch.setattr(T, "_tessdata_candidates", lambda: iter(dirs))
    monkeypatch.setattr(T, "binary", lambda: dirs[0] / "tesseract")
    return T


def test_tesseract_prefers_the_nastaliq_finetune_when_it_is_installed(monkeypatch, tmp_path):
    monkeypatch.delenv("NAQSH_TESSERACT_LANG", raising=False)
    d = tmp_path / "tessdata"
    d.mkdir()
    (d / "urd.traineddata").write_bytes(b"x")
    T = _fake_tessdata(monkeypatch, d)
    assert T.lang() == "urd"                      # only Tesseract's own model is there
    (d / "urd_nast.traineddata").write_bytes(b"x")
    assert T.lang() == "urd_nast"
    assert T.info()["nastaliq"] is True


def test_tesseract_model_can_be_pinned_so_a_reading_can_be_repeated(monkeypatch, tmp_path):
    d = tmp_path / "tessdata"
    d.mkdir()
    for name in ("urd", "urd_nast"):
        (d / f"{name}.traineddata").write_bytes(b"x")
    T = _fake_tessdata(monkeypatch, d)
    monkeypatch.setenv("NAQSH_TESSERACT_LANG", "urd")
    assert T.lang() == "urd" and T.info()["nastaliq"] is False


def test_tessdata_dir_follows_the_model_not_the_other_way_round(monkeypatch, tmp_path):
    """The fine-tune lives in the project, Tesseract's own model in the installation."""
    monkeypatch.delenv("NAQSH_TESSERACT_LANG", raising=False)
    proj, inst = tmp_path / "project", tmp_path / "install"
    proj.mkdir(), inst.mkdir()
    (proj / "urd_nast.traineddata").write_bytes(b"x")
    (inst / "urd.traineddata").write_bytes(b"x")
    T = _fake_tessdata(monkeypatch, proj, inst)
    assert T.lang() == "urd_nast"
    assert T.tessdata_dir() == proj                 # the picked model
    assert T.tessdata_dir("urd") == inst            # and the other one, where it really is
    assert T.languages() == ["urd", "urd_nast"]


def test_a_model_is_read_the_way_it_was_trained(monkeypatch, tmp_path):
    """The sidecar beside a language file, not special cases in the engine."""
    monkeypatch.delenv("NAQSH_TESSERACT_LANG", raising=False)
    d = tmp_path / "tessdata"
    d.mkdir()
    (d / "urd.traineddata").write_bytes(b"x")
    (d / "urd_nast.traineddata").write_bytes(b"x")
    T = _fake_tessdata(monkeypatch, d)

    assert T.sidecar("urd_nast") == {}                 # no sidecar yet
    assert T._prep_for("urd_nast", None) is None       # so: plain Tesseract behaviour

    (d / "urd_nast.map.json").write_text(
        '{"prep": {"upscale": 1.0}, "map_back": {",": "\u060c"}}', encoding="utf-8")
    prep = T._prep_for("urd_nast", None)
    assert prep is not None and prep.upscale == 1.0
    assert prep.pad == T.DEFAULT_PREP.pad               # only the named field changes
    assert T._prep_for("urd", None) is None             # the other model is unaffected

    caller = T.with_prep(upscale=3.0)                   # an explicit prep still wins
    assert T._prep_for("urd_nast", caller) is caller

    # the sidecar scale was measured on line crops; a whole page still gets the
    # engine's own rule, so a small page photo is not left un-upscaled
    assert T._prep_for("urd_nast", None, "page") is None
    assert T._prep_for("urd_nast", None, "line") is not None

    back = T.sidecar("urd_nast")["map_back"]
    assert T._map_back("نماز, روزہ", back) == "نماز، روزہ"
    assert T._map_back("نماز، روزہ", {}) == "نماز، روزہ"


def test_a_damaged_sidecar_does_not_stop_the_engine(monkeypatch, tmp_path):
    monkeypatch.delenv("NAQSH_TESSERACT_LANG", raising=False)
    d = tmp_path / "tessdata"
    d.mkdir()
    (d / "urd_nast.traineddata").write_bytes(b"x")
    (d / "urd_nast.map.json").write_text("{not json", encoding="utf-8")
    T = _fake_tessdata(monkeypatch, d)
    assert T.sidecar("urd_nast") == {} and T._prep_for("urd_nast", None) is None
