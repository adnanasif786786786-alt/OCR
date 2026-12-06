"""Offline guarantees: forbidden-OCR detection, network and subprocess guards.

* No third-party OCR engine may be imported, bundled or executed — not even
  as a fallback.  ``check_forbidden`` fails loudly if one is found.
* ``install_guards`` blocks every non-loopback network connection and every
  launch of a forbidden executable, and records all attempts so the
  ``check-offline`` command can prove that a run made none.
* One exception, and only by explicit user action: an *opt-in* engine such as
  Tesseract.  ``permit("tesseract")`` lets that one program run; the guard still
  records it, and ``report()`` / ``check-offline`` list it under ``opt_in`` so a
  build that uses it can never claim to be engine-free.
"""
from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path

FORBIDDEN_MODULES = [
    "pytesseract", "tesserocr", "pyocr", "easyocr", "paddleocr", "paddle", "kraken", "ocrmypdf",
    "doctr", "mmocr", "rapidocr", "rapidocr_onnxruntime", "surya", "keras_ocr", "calamari_ocr",
    "cnocr", "winocr", "pywinrt_ocr", "google.cloud.vision", "azure.cognitiveservices.vision",
    "boto3_textract", "textract", "pix2text", "nougat", "transformers_ocr",
]
FORBIDDEN_FILE_PATTERNS = ["tesseract", "tessdata", ".traineddata", "easyocr", "paddleocr", "paddle_inference",
                           "kraken", "ocrmypdf", "craft_mlt", "latin_g2.pth", "doctr"]
FORBIDDEN_EXECUTABLES = ["tesseract", "ocrmypdf", "kraken", "easyocr", "paddleocr"]

ATTEMPTS: dict[str, list] = {"network": [], "subprocess": [], "opt_in": []}

# Programs the user explicitly enabled this run (lowercase executable name stems).
OPT_IN: set[str] = set()
OPT_IN_ENV = {"tesseract": "NAQSH_ALLOW_TESSERACT"}
_installed = False


def permit(name: str) -> None:
    """Allow one otherwise-forbidden OCR program to run (explicit user choice)."""
    OPT_IN.add(os.path.basename(str(name)).lower().removesuffix(".exe"))


def permitted(name: str) -> bool:
    stem = os.path.basename(str(name)).lower().removesuffix(".exe")
    if any(stem.startswith(p) for p in OPT_IN):
        return True
    for engine, var in OPT_IN_ENV.items():
        if stem.startswith(engine) and os.environ.get(var) in ("1", "true", "yes"):
            return True
    return False


class ForbiddenComponentError(RuntimeError):
    pass


def imported_forbidden() -> list[str]:
    return sorted(m for m in FORBIDDEN_MODULES if m in sys.modules)


def installed_forbidden() -> list[str]:
    out = []
    for m in FORBIDDEN_MODULES:
        try:
            if importlib.util.find_spec(m) is not None:
                out.append(m)
        except (ImportError, ValueError):
            pass
    return out


OPT_IN_DIRS = {"tesseract": ("models/tesseract", "tools/tesseract",
                             # where scripts/tess_finetune.py keeps the training run:
                             # language files copied out of the installation, the
                             # starter model and the checkpoints.  Declared, not
                             # hidden — the point of this list.
                             "runs/tess_urd_nast")}

# Our own source files whose *name* matches a pattern above.  They drive an engine
# through its command line; they are not the engine, carry no weights, and run
# nothing unless the user picks that engine.
OWN_SOURCE = ("naqsh/ocr/tesseract.py", "ocr/tesseract.py", "tesseract.py")


def _is_own_source(rel: str) -> bool:
    """True for this repo's own tesseract.py (or its .pyc), never for a real binary."""
    path = f"/{rel}"
    if rel.endswith(OWN_SOURCE) and "/ocr/" in path:
        return True
    return "/ocr/__pycache__/tesseract." in path and rel.endswith(".pyc")


def bundle_forbidden_files(root: str | Path, allow: set[str] | None = None) -> list[str]:
    """Forbidden OCR files inside a build tree.

    ``allow`` names opt-in engines (e.g. ``{"tesseract"}``) whose own folders are
    reported separately by ``check_forbidden`` instead of failing the build.
    """
    root = Path(root)
    skip = tuple(d for e in (allow or set()) for d in OPT_IN_DIRS.get(e, ()))
    hits = []
    for p in root.rglob("*"):
        low = p.name.lower()
        if any(pat in low for pat in FORBIDDEN_FILE_PATTERNS):
            rel = p.relative_to(root).as_posix()
            if (skip and rel.startswith(skip)) or _is_own_source(rel):
                continue
            hits.append(str(p.relative_to(root)))
    return hits


def check_forbidden(bundle_root: str | Path | None = None, strict_installed: bool = False,
                    allow: set[str] | None = None) -> dict:
    """``allow`` = opt-in engines the user enabled; their files are listed, not refused."""
    allow = {e for e in (allow or set()) | set(OPT_IN) if e in OPT_IN_DIRS}
    rep = {"imported": imported_forbidden(), "installed": installed_forbidden(), "bundle_files": [],
           "opt_in": sorted(allow)}
    if bundle_root:
        rep["bundle_files"] = bundle_forbidden_files(bundle_root, allow)
        if allow:
            rep["opt_in_files"] = sorted(set(bundle_forbidden_files(bundle_root)) - set(rep["bundle_files"]))
    bad = rep["imported"] + rep["bundle_files"] + (rep["installed"] if strict_installed else [])
    rep["ok"] = not bad
    if bad:
        rep["error"] = "Forbidden OCR components found: " + ", ".join(bad)
    return rep


def _is_loopback(addr) -> bool:
    try:
        host = addr[0] if isinstance(addr, tuple) else addr
        if host in ("localhost",):
            return True
        if isinstance(host, str) and (host.startswith("127.") or host in ("::1", "0.0.0.0")):
            return True
    except Exception:
        pass
    return False


def install_guards() -> None:
    """Block non-loopback sockets and forbidden executables for this process."""
    global _installed
    if _installed:
        return
    _installed = True
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_gai = socket.getaddrinfo

    def connect(self, addr):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(addr):
            ATTEMPTS["network"].append(repr(addr))
            raise ConnectionRefusedError(f"Naqsh offline mode: network connection to {addr!r} blocked")
        return orig_connect(self, addr)

    def connect_ex(self, addr):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(addr):
            ATTEMPTS["network"].append(repr(addr))
            return 111
        return orig_connect_ex(self, addr)

    def getaddrinfo(host, *a, **k):
        if host not in (None, "localhost", "127.0.0.1", "::1", "0.0.0.0") and not str(host).startswith("127."):
            ATTEMPTS["network"].append(f"dns:{host}")
            raise socket.gaierror(f"Naqsh offline mode: DNS lookup for {host!r} blocked")
        return orig_gai(host, *a, **k)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo

    orig_popen_init = subprocess.Popen.__init__

    def popen_init(self, args, *a, **k):
        argv0 = args if isinstance(args, str) else (args[0] if args else "")
        name = os.path.basename(str(argv0)).lower()
        ATTEMPTS["subprocess"].append(str(args)[:200])
        if any(name.startswith(x) for x in FORBIDDEN_EXECUTABLES):
            if not permitted(name):
                raise ForbiddenComponentError(f"execution of forbidden OCR program blocked: {argv0}")
            ATTEMPTS["opt_in"].append(str(args)[:200])
        return orig_popen_init(self, args, *a, **k)

    subprocess.Popen.__init__ = popen_init


def report() -> dict:
    return {"network_attempts": list(ATTEMPTS["network"]), "subprocesses": list(ATTEMPTS["subprocess"]),
            "opt_in_engines": sorted(OPT_IN), "opt_in_runs": list(ATTEMPTS["opt_in"]),
            "forbidden": check_forbidden()}
