# PyInstaller spec — one-folder Windows build with two executables:
#   naqsh.exe      (console: CLI)
#   naqsh-gui.exe  (windowed: proofreading editor)
# Build:  pyinstaller packaging/naqsh.spec --noconfirm --clean
# STATUS: written for Windows x64; NOT executed in the development environment (Linux).
import json
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent
brand = json.loads((ROOT / "naqsh" / "brand.json").read_text(encoding="utf-8"))

FORBIDDEN = ["pytesseract", "tesserocr", "pyocr", "easyocr", "paddleocr", "paddle", "kraken", "ocrmypdf",
             "doctr", "mmocr", "rapidocr", "surya", "keras_ocr", "calamari_ocr", "cnocr", "winocr",
             "torch", "tensorflow", "tkinter", "matplotlib", "scipy", "sklearn", "skimage", "pandas"]

datas = [
    (str(ROOT / "naqsh" / "brand.json"), "naqsh"),
    (str(ROOT / "naqsh" / "gui" / "static"), "naqsh/gui/static"),
]
datas += collect_data_files("pypdfium2") + collect_data_files("pypdfium2_raw") + collect_data_files("onnxruntime")
binaries = collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("pypdfium2_raw") + collect_dynamic_libs("pikepdf")

common = dict(pathex=[str(ROOT)], binaries=binaries, datas=datas,
              hiddenimports=["naqsh.gui.server", "naqsh.export.pdf", "naqsh.export.text"],
              excludes=FORBIDDEN, noarchive=False)

a_cli = Analysis([str(ROOT / "packaging" / "entry_cli.py")], **common)
a_gui = Analysis([str(ROOT / "packaging" / "entry_gui.py")], **common)
pyz_cli = PYZ(a_cli.pure)
pyz_gui = PYZ(a_gui.pure)
icon = str(ROOT / brand.get("icon_ico", "assets/icon.ico"))
exe_cli = EXE(pyz_cli, a_cli.scripts, [], exclude_binaries=True, name="naqsh", console=True, icon=icon)
exe_gui = EXE(pyz_gui, a_gui.scripts, [], exclude_binaries=True, name="naqsh-gui", console=False, icon=icon)
coll = COLLECT(exe_cli, a_cli.binaries, a_cli.datas, exe_gui, a_gui.binaries, a_gui.datas,
               name=brand["app_id"], strip=False, upx=False)
