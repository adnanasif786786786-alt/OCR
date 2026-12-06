import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from naqsh import offline
from naqsh.model.crnn import CRNN, ModelConfig
from naqsh.model.onnx_export import export_onnx
from naqsh.model.runtime import NumpyRecognizer, OnnxRecognizer
from naqsh.text.charset import Charset

ROOT = Path(__file__).resolve().parents[1]


def test_network_guard_blocks_external_allows_loopback():
    offline.install_guards()
    with pytest.raises((ConnectionRefusedError, socket.gaierror, OSError)):
        socket.create_connection(("example.com", 80), timeout=2)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    c = socket.create_connection(srv.getsockname(), timeout=2)  # loopback is fine (local GUI)
    c.close()
    srv.close()
    assert any("example.com" in a for a in offline.ATTEMPTS["network"])


def test_forbidden_ocr_executable_blocked(monkeypatch):
    # an earlier test that merely probed Tesseract would have left it permitted;
    # the guard is checked here with nothing opted in
    monkeypatch.setattr(offline, "OPT_IN", set())
    offline.install_guards()
    with pytest.raises(offline.ForbiddenComponentError):
        subprocess.run(["tesseract", "--version"])


def test_forbidden_import_detected(monkeypatch):
    monkeypatch.setitem(sys.modules, "pytesseract", object())
    rep = offline.check_forbidden()
    assert not rep["ok"] and "pytesseract" in rep["error"]


def test_bundle_scan(tmp_path):
    (tmp_path / "tessdata").mkdir()
    (tmp_path / "tessdata" / "urd.traineddata").write_bytes(b"x")
    assert offline.bundle_forbidden_files(tmp_path)
    # the package itself carries no engine and no weights — only the Tesseract driver module
    assert offline.bundle_forbidden_files(ROOT / "naqsh") == []
    (tmp_path / "naqsh" / "ocr").mkdir(parents=True)
    (tmp_path / "naqsh" / "ocr" / "tesseract.exe").write_bytes(b"x")   # a real engine, not source
    assert any("tesseract.exe" in h for h in offline.bundle_forbidden_files(tmp_path))


def test_opt_in_engine_is_allowed_but_still_reported(tmp_path, monkeypatch):
    """Tesseract runs only after permit(), and the run is always disclosed."""
    monkeypatch.setattr(offline, "OPT_IN", set())
    (tmp_path / "models" / "tesseract" / "tessdata").mkdir(parents=True)
    (tmp_path / "models" / "tesseract" / "tessdata" / "urd.traineddata").write_bytes(b"x")
    assert not offline.check_forbidden(tmp_path)["ok"]                     # not asked for: refused
    rep = offline.check_forbidden(tmp_path, allow={"tesseract"})
    assert rep["ok"] and rep["opt_in"] == ["tesseract"] and rep["opt_in_files"]
    assert not offline.permitted("tesseract")
    offline.permit("tesseract")
    assert offline.permitted("tesseract") and offline.permitted("/usr/bin/tesseract")
    assert not offline.permitted("easyocr")


def test_the_finetuning_work_folder_is_declared_not_hidden(tmp_path, monkeypatch):
    """scripts/tess_finetune.py copies language files into runs/; they must be disclosed."""
    monkeypatch.setattr(offline, "OPT_IN", set())    # an earlier test may have permitted it
    work = tmp_path / "runs" / "tess_urd_nast" / "tessdata_train"
    work.mkdir(parents=True)
    (work / "urd.traineddata").write_bytes(b"x")
    assert not offline.check_forbidden(tmp_path)["ok"]          # not asked for: refused
    rep = offline.check_forbidden(tmp_path, allow={"tesseract"})
    assert rep["ok"] and rep["opt_in"] == ["tesseract"]
    assert any("urd.traineddata" in f for f in rep["opt_in_files"])


def test_package_does_not_import_any_ocr_engine():
    code = ("import sys, naqsh.cli, naqsh.pipeline, naqsh.gui.server, naqsh.model.train, naqsh.export.pdf;"
            "from naqsh.offline import FORBIDDEN_MODULES as F;"
            "print([m for m in F if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip() == "[]", out.stderr


def test_checkpoint_roundtrip_and_onnx_parity(tmp_path):
    cs = Charset()
    m = CRNN(ModelConfig(channels=(8, 16, 16, 24), lstm_hidden=32), cs, seed=3)
    m.save(tmp_path / "ck", {"step": 5})
    m2 = CRNN.load(tmp_path / "ck")
    assert m2.weights_hash() == m.weights_hash()
    meta = json.loads((tmp_path / "ck" / "meta.json").read_text(encoding="utf-8"))
    assert meta["vocab_hash"] == cs.hash and meta["step"] == 5
    export_onnx(m2, tmp_path / "m.onnx")
    o, n = OnnxRecognizer(tmp_path / "m.onnx"), NumpyRecognizer(m2)
    rng = np.random.default_rng(1)
    crops = [(rng.random((50, w)) * 255).astype(np.uint8) for w in (120, 333, 260)]
    a = [d.text for d in o.recognize(crops)]
    b = [d.text for d in n.recognize(crops)]
    assert a == b


def test_vocab_mismatch_refused(tmp_path):
    m = CRNN(ModelConfig(channels=(8, 8, 8, 8), lstm_hidden=8), Charset(), seed=1)
    m.save(tmp_path / "ck")
    meta = json.loads((tmp_path / "ck" / "meta.json").read_text(encoding="utf-8"))
    meta["charset"]["tokens"] = meta["charset"]["tokens"][:-1]
    (tmp_path / "ck" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        CRNN.load(tmp_path / "ck")
