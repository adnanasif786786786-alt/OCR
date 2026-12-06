# Test report — Naqsh Khwan OCR 0.1.0

Date: 2026-11-28 · Hardware: x86_64, **2 CPU cores**, no GPU, Linux (Python 3.13.18) · all runs offline.
Every number below comes from a run whose JSON output is in `runs/*_test.json`; nothing is estimated.

## 1. Test book and ground truth
* **HAJJ_GUIDE.pdf** — 21 pages, InPage export, Noori Nastaliq body text, Arabic in Naskh and Nastaliq with harakat,
  coloured text (red/blue/green/purple) on yellow paper. Pages rasterised at 300 dpi.
* The PDF's own text layer is **non-Unicode InPage glyph codes** (e.g. `ì]iYZÅ)®SÃ`). It was reported, never used —
  neither for ground truth nor for OCR. Every OCR result is read from pixels.
* Ground truth: 329 lines, of which 318 trainable (16,264 characters). **Transcribed by Claude (AI) from the page
  images and not verified by a human.** Errors in the reference (harakat, spacing such as «ہوجائے / ہو جائے») count
  as OCR errors here, so the true error may be somewhat lower or higher.
* Split by **page** (only one book was available): test = pages 6, 10, 14, 18, 21 (77 lines, 3,702 characters);
  validation = pages 12, 20 (35 lines); train = the other 14 pages (206 lines). The model never saw a test page.
  Because train and test come from the same book (same font, same printer, some repeated phrases such as the
  talbiyah), **this measures accuracy on new pages of this book, not on new books.**

## 2. Methods tried
| | method | why | outcome |
|---|---|---|---|
| A | synthetic lines only | no Nastaliq font was available (Windows Fonts access was declined; only Naskh-style FreeSerif/DejaVu on the machine) | **not run**: a Naskh-only model cannot be expected to read Noori Nastaliq; compute was spent on B–D |
| B | real training lines + heavy augmentation (affine, elastic, thickness, blur, noise, JPEG, low-res) | baseline | stopped at step 2150/4000 to start C; best checkpoint = step 2000 |
| C | B + **word recombination** (training lines force-aligned with CTC Viterbi, cut at the space frames, words re-composed into new lines on a common baseline) + 15 % synthetic Naskh lines (HarfBuzz-shaped, FreeSerif/DejaVu, digits) | more varied sequences of the book's own glyphs; Arabic harakat and digits | **best so far** |
| D | C + second BiLSTM layer (grown from C's weights: 16 of 22 tensors copied), 2,500 steps | more sequence capacity | validation 5.22 % (C: 4.85 %) → not selected; test numbers in section 3 |
| — | beam search (CTC prefix, width 8, no language model) | decoding | 8.27 % → 8.19 % on B: negligible, greedy kept |
| — | test-time tricks on validation (min-width padding, 3-scale max-confidence) | page numbers | validation CER worse (4.85 → 4.96 / 5.17 %): rejected |

## 3. Results on the held-out test pages
CER = (S + D + I) / reference characters. "Line" = ground-truth line crops (recognition only).
"Page" = the page image through the program's own segmentation and recognition, all lines concatenated, so
segmentation errors cannot hide.

| method / model | test lines | line CER | line CER (no harakat) | line CER (no spaces) | WER | page CER | missed / extra lines | order errors | s/page |
|---|---|---|---|---|---|---|---|---|---|
| B `hajj-B-fd0e0100` | 77 | 8.27% | 7.53% | 7.81% | 28.34% | 8.32% | 0 / 0 | 0 | 1.0 |
| C `hajj-C-b909b92f` | 77 | **5.59%** | **5.10%** | **5.08%** | **20.42%** | **5.56%** | 0 / 0 | 0 | 1.01 |
| D `hajj-D-f7a44e71` (2 BiLSTM layers) | 77 | 5.51% | 4.94% | 4.88% | 20.79% | 5.14% | 0 / 0 | 0 | 0.95 |

**Model selection is by the validation pages, never by the test pages:** best validation CER — C 4.85 %, D 5.22 %
(B 7.81 %). So **C is the shipped default** (`models/default`, version `naqsh-hajj-b909b92f`, same weights as
`hajj-C-b909b92f`). D's slightly lower test CER (5.51 vs 5.59 % line, 5.14 vs 5.56 % page) is within the noise of
77 test lines; D's pack is kept in `runs/packs/D_bilstm2` for comparison.

By category (line level):

| model | category | lines | CER | CER (no harakat) |
|---|---|---|---|---|
| B | Urdu Nastaliq body | 62 | 7.18% | 7.07% |
| B | Arabic with harakat | 5 | 20.80% | 14.60% |
| B | running header / page number | 10 | 6.25% | 6.25% |
| C | Urdu Nastaliq body | 62 | **4.95%** | 4.92% |
| C | Arabic with harakat | 5 | 13.09% | 7.96% |
| C | running header / page number | 10 | 4.17% | 4.17% |
| D | Urdu Nastaliq body | 62 | 4.71% | 4.62% |
| D | Arabic with harakat | 5 | 14.77% | 9.74% |
| D | running header / page number | 10 | 4.17% | 4.17% |

* "Mixed RTL/LTR" and "damaged scans" categories: **no such lines exist in the test pages** of this book, so no
  number is given. Mixed text is covered by the acceptance fixture (section 5).
* Peak RAM of the evaluation process: 355 MB. Model size: 2.3 MB (ONNX), 0.57 M parameters.
* Speed: ≈ 1.0 s per page (segmentation + recognition) on 2 CPU cores.

### Typical remaining errors (model C)
* single page-number digits dropped (`۹` → empty, `۱۷` → `۱`) — only 16 page numbers in training;
* large bold headings (`میدان عرفات` → `میالعرقات`) — only ~10 headings in training;
* Arabic in Nastaliq style with stacked harakat (`زَادَکَ اللّٰہُ شَرْفاً` → largely wrong);
* in body text: missing dots / similar letters (`کی`/`گی`, `توفیق` → `تومق`) and spaces after non-joining letters.

## 4. Confidence calibration (validation pages, model C)
| confidence | characters | accuracy |
|---|---|---|
| 0.9–1.0 | 1701 | 99.59% |
| 0.8–0.9 | 54 | 88.89% |
| 0.7–0.8 | 33 | 72.73% |
| 0.6–0.7 | 21 | 76.19% |
| 0.5–0.6 | 24 | 66.67% |
| < 0.5 | 25 | 64.00% |

ECE 0.05. The model pack stores the derived threshold (0.9; +0.05 for dot/harakat-dependent letters); characters
below it are highlighted in the editor and the line is listed under «مشکوک».

## 5. Acceptance fixture (`tests/fixtures/acceptance_page.png`)
Two columns, a heading, a two-misra verse, a footnote under a short rule, a running header + page number, the
reference «جلد ۲ (ص ۱۲۳)، باب 4» and «عَلِمَ / عُلِمَ». (Rendered with FreeSerif, i.e. Naskh, by
`make_acceptance.py`; HarfBuzz shaping.)

| check | result |
|---|---|
| layout: header → page number → heading → right column → left column → verse (right misra first) → footnote | **pass** (`test_acceptance_layout`) |
| «جلد ۲ (ص ۱۲۳)، باب 4» and «عَلِمَ / عُلِمَ» stored and shown unchanged — editor (typed in a real headless Chrome, saved, re-read), TXT, JSON, HTML | **pass** |
| same strings in searchable-PDF copy/paste and search (PDFium = Chrome/Edge viewer) | **pass**; character boxes lie inside the line box |
| same in poppler `pdftotext` | digits/brackets order **wrong** (poppler's RTL heuristics); in pdfminer text comes out in visual order (no bidi) — viewer limitations, recorded honestly |
| OCR of this fixture with model C (it never saw this font except as 15 % synthetic data) | CER 4.3 %; digit/bracket order correct (`جلد ۲ ( ۱۲۳) باب 4`, «ص» and «،» missed); **harakat not recognised** (`عَلِمَ / عُلِمَ` → `علم علم`) |

## 6. Whole-book run, resume and robustness
* `naqsh ocr` on all 21 pages: 21/21 done, 0 errors; picture page (cover) recognised as an image region.
* Searchable PDF of the whole book (default model): **306 of 327** recognised lines appear verbatim in the PDFium
  copy text. The rest: 8 page numbers that the viewer joins with the running header on the same baseline, and 13
  lines where PDFium's own bidi differs from UAX #9 — a hyphen between a Latin letter or Arabic word and digits
  (`C-78` → `-78C`, `(دہلی-95)` → `(دہلی95-)`) and an Arabic comma directly after a vowel mark (`الْحَمْدَ،` →
  `الْحَمْد،َ`). poppler and pdfminer differ more (section 5).
* Pause after 2 pages → resume → identical page count, text and order as an uninterrupted run; the human
  correction made in between survived; re-running created no duplicates; a new model version created a separate
  run and the correction applied to it as well (`test_resume_equals_continuous_and_no_duplicates`,
  `test_new_model_new_run_and_undo`).
* Blank page → 0 lines, no invented text; damaged file → page marked `error`, queue continued; simulated disk-full →
  clean stop, pending pages listed, resumable (`test_damaged_and_blank_pages`, `test_disk_full_stops_cleanly`).
* Missing model → explicit error / training-import screen, never fake text (`test_missing_model_is_explicit`,
  `test_model_missing_shows_training_screen`).

## 7. Offline / forbidden components
* `naqsh check-offline --selftest`: 0 network attempts, 0 subprocesses, no forbidden module imported, none in the
  package tree. `--strict` correctly **fails on this development machine** because `pytesseract` happens to be
  installed here (never imported); the Windows build runs `--strict` inside a clean venv.
* Runtime guard blocks non-loopback sockets/DNS and execution of `tesseract`/`ocrmypdf`/… (tested).

## 8. Automated tests
`python -m pytest tests` → **all pass** (gradient checks, CTC vs brute force, BiDi vs FriBiDi, imaging, layout,
tables, project/queue, exports incl. PDF, offline guard, ONNX parity, editor API, headless-browser UI).

## 9. Not tested here (no Windows machine)
PyInstaller build, Inno Setup installer, clean Windows install with network disabled and empty caches, the
optional PySide6 desktop window, `peak RAM` on Windows. Scripts: `packaging/`. Status: **غیر آزمودہ**.
