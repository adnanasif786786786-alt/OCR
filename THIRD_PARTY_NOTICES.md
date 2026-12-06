# Third-party notices

Naqsh Khwan OCR's own code (everything under `naqsh/`, `scripts/`, `tests/`, `packaging/`) is the project's.
It contains **no third-party OCR engine, OCR model or OCR weights**. The recognition network is trained from a
seeded random initialisation by the project's own NumPy code.

That statement is about the app as it is built and shipped. The **optional** Tesseract engine is a separate
matter, and what it brings in is set out under "Optional Tesseract engine" below.

Components redistributed in the user installer / training kit (exact versions in `requirements-runtime.txt`):

| Component | Licence | Notes |
|---|---|---|
| CPython 3.13 | PSF License | embedded by PyInstaller / python.org installer in the training kit |
| NumPy | BSD-3-Clause | bundles OpenBLAS (BSD-3-Clause) |
| OpenCV (opencv-python-headless) | Apache-2.0 | bundles FFmpeg-free headless build; see wheel's LICENSE-3RD-PARTY |
| Pillow | MIT-CMU (HPND) | bundles libjpeg-turbo, libpng, zlib, libtiff, FreeType (FTL), HarfBuzz (MIT), FriBiDi (LGPL-2.1, dynamically loaded), Raqm (MIT) |
| pypdfium2 / PDFium | Apache-2.0 and BSD-3-Clause | PDFium binary from pypdfium2-raw |
| pikepdf / qpdf | MPL-2.0 / Apache-2.0 | |
| fontTools | MIT | |
| ONNX Runtime | MIT | CPU execution provider only |
| PySide6 (optional) | LGPL-3.0 | only if the build includes the desktop window; dynamic linking |
| PyInstaller bootloader | GPL-2.0 with bootloader exception | build tool; the exception permits distributing the frozen app |

Fonts used for synthetic training data are **not** redistributed with the user app; they are referenced from
the system (`fonts/fonts.json` records each licence): GNU FreeFont (GPLv3 + font exception), DejaVu (Bitstream
Vera / DejaVu licence).

The full licence texts are shipped inside each wheel's `*.dist-info` folder and are copied to
`docs/licenses/` by the build script.

Training data: `datasets/hajj_guide` is derived from a book supplied by the user for local training and
testing only. Do not redistribute it without the rights holder's permission.

## Optional Tesseract engine

Tesseract is **not** part of the user installer and is never required. It is installed by the user and
switched on by choice; `naqsh check-offline --bundle dist/ --allow tesseract` is what declares it in a build
(see `docs/TESSERACT.md`).

| Component | Licence | Notes |
|---|---|---|
| Tesseract OCR (the program and its training tools) | Apache-2.0 | <https://github.com/tesseract-ocr/tesseract>; installed by the user, not redistributed here |
| `urd.traineddata` (Urdu model) | Apache-2.0 | trained and distributed by the Tesseract project (the float LSTM model, `4.00.00alpha:urd:synth20170629`); copied into `models/tesseract/tessdata/` by the user |
| `urd_nast.traineddata` (Urdu Nastaliq model) | Apache-2.0 | **a derivative of `urd.traineddata`**: produced by `scripts/tess_finetune.py` on this machine, continuing Tesseract's own LSTM weights. It therefore carries Tesseract's Apache-2.0 terms and attribution, not only this project's. Built locally; not in the user installer |

`urd_nast.traineddata` is a fine-tune, not a fresh model: it starts from the weights inside Tesseract's
`urd.traineddata` and keeps most of them. Anyone redistributing it must carry the Apache-2.0 notice above and
say what it was derived from. The character set it adds, and the line images it was fine-tuned on, come from
`datasets/`, so the training-data note above applies to it as well.

To see for yourself what a model is made of, `combine_tessdata -d <file>.traineddata` prints its components
and version string.
