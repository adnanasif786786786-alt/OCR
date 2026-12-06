# OCR engines (Urdu)

Three engines are available, in the scanner and in the project editor. Pick one
with `--engine` on the command line, or from the engine list in the UI.

| Engine | `--engine` | What it does | Word boxes | Speed (CPU) | Where |
|---|---|---|---|---|---|
| **Built-in model** | `own` (default) | Our CRNN+CTC model, trained on ~1000 lines from 5 books. | from character ranges | fast | `models/default/` |
| **EasyOCR (Urdu)** | `easyocr` | Pretrained recognizer (`arabic.pth`) + CRAFT detector. Runs in `.venv_ocr313`. | no (paragraph mode) | ~30 s per page | `models/easyocr/` (bundled weights) |
| **Tesseract (Urdu)** | `tesseract` | Opt-in external program; the only engine with native per-word boxes and per-word confidence. | **yes, per word** | 1–4 s per page | see `docs/TESSERACT.md` |

`naqsh engines` reports which of them this machine can actually use.

Tesseract timings measured here on one CPU: 1.2 s for a clean synthetic page
(1589 px wide) and 3.4–3.7 s for a page of `PANJ-WAQTA_NAMAZ.pdf` rendered at
300 dpi (2481 × 3509). No CER has been measured for it on these books yet.

A PDF page that already carries real Unicode Urdu text is used **verbatim** by
every engine — that text is exact, so it is never re-read.

For finding a single word in a scan, and what the engines' boxes mean for it,
see `docs/WORD_SEARCH.md`.

The editor keeps the **layout** from our own segmenter and takes the **text** from the chosen engine.
Lines that EasyOCR cannot read keep the built-in text. Each engine's results are stored as a separate run,
so switching engines does not overwrite the other one.

## Setup

1. Python 3.13 must be installed (`py -3.13`).
2. `START_WINDOWS.bat` creates `.venv_ocr313` once, when `models/easyocr/craft_mlt_25k.pth` is present
   (`requirements-ocr.txt`, about 2 GB with torch). If this fails the app still runs with the built-in model.
3. Weights are read from `models/easyocr/` only (`download_enabled=False`), so no internet is needed.

If `.venv_ocr313` or the weights are missing, EasyOCR is disabled in the UI and the built-in model is used.

## Measurements

Two independent sets of numbers are kept below, because they measure different
things and were produced by different methods:

* **Per line, on the held-out test split** — `scripts/bench_engines.py`, the table
  immediately below. Each engine reads the same 138 transcribed line crops.
  This is the measurement to use when comparing engines or judging word search.
* **Per page, on whole pages** — the older tables further down, from the page
  scanner path (layout + recognition together) on synthetic and scanned pages.

### Per line, held-out test split

138 transcribed lines from 5 books (`datasets/`, `split=test`; 1,693 ground-truth
words), `scripts/bench_engines.py --split test`. Full output:
`docs/results/engines_test.json`.

| Engine | CER | CER, spaces ignored | Words an exact search finds | Noise tokens | Seconds/line |
|---|---|---|---|---|---|
| Built-in model | **4.7 %** | **4.0 %** | **87.5 %** | 0.12 | 0.04 |
| EasyOCR (ur) | 27.3 % | 22.1 % | 24.3 % | 0.67 | 14.4 |
| Tesseract (urd_nast) | 39.1 % | 39.1 % | 42.9 % | 0.45 | 0.37 |

The Tesseract row is the **Nastaliq fine-tune** `urd_nast`, which is what the app uses
when it is installed (`scripts/tess_finetune.py`, see `docs/TESSERACT.md`). Against
Tesseract's own `urd` model on the same lines it is a large gain where it matters for
word search, and a modest one in character error:

| Tesseract model | CER | Words an exact search finds | Noise tokens |
|---|---|---|---|
| `urd` — Tesseract's own, Naskh-trained | 49.1 % | 17.7 % | 0.76 |
| `urd` read at the crops' own resolution | 51.6 % | 18.1 % | 0.75 |
| `urd_nast` — fine-tuned on these books | **39.1 %** | **42.9 %** | **0.45** |

The middle row is there to answer an obvious objection: the fine-tune is read at the
crops' own resolution rather than resampled first, so is the gain just preprocessing?
No — that change on its own makes Tesseract's own model slightly *worse* here. The
improvement is the fine-tune. Full output: `docs/results/tess_finetune.json`.

*CER, spaces ignored* separates letter errors from the spurious word breaks that
Nastaliq print causes. *Words an exact search finds* is the share of ground-truth
words that `naqsh.text.wordmatch` locates in the reading — the number the "look up
one word" feature lives or dies by (see `docs/WORD_SEARCH.md`). *Noise tokens* is
the share of tokens in the reading that match no ground-truth word, i.e. how much
rubbish a search has to sift through.

All of these are deterministic here: every figure above was reproduced by two
independent runs, identical to four decimal places — including when the fine-tune was
measured, which reproduced the built-in and `urd` rows exactly. One further EasyOCR run
came back far worse (CER 62.6 %) because its subprocess bridge returned empty text for
part of the split — a degraded run rather than a second reading, but worth knowing
about: if an EasyOCR score comes out near 60 %, re-run it before believing it. The
EasyOCR row was not re-measured when the Tesseract row changed; nothing about that
engine changed, and it takes about 35 minutes for the split.

On these books the built-in model is still better than every pretrained engine by a
wide margin, and about 380 times faster than EasyOCR per line.

**Read two of these rows with the same caveat.** The built-in model was trained on
other lines of these same books, so 4.7 % is optimistic for a book it has never seen —
and that now applies to `urd_nast` as well, which was fine-tuned on those same lines.
Both numbers should be expected to be worse on new material; EasyOCR and Tesseract's
own `urd` have seen none of these books.

The remaining gap is still far too wide to be explained by that overlap alone. What the
fine-tune shows is where Tesseract's Urdu problem actually lay: its model was trained on
synthetic **Naskh**, and teaching it 548 lines of **Nastaliq** more than doubled the
share of words an exact search can find (17.7 % → 42.9 %) while character error fell by
only ten points. The script shape was the binding constraint, not the engine.

### Per page, whole pages

Character error rate (CER, lower is better). Ground truth is known for every test page.

**Unseen synthetic Urdu pages** (Tahoma and Arial fonts, text not in the training data; 4 pages of 8 lines,
scanner path = whole page at once):

| Setup | CER |
|---|---|
| Built-in model | 23.8 % |
| EasyOCR, first settings (`paragraph=False`) | 14.9 % |
| EasyOCR, final settings (`paragraph=True`, `mag_ratio=1.5`) | 9.0 % |

**Editor pipeline** (our layout + EasyOCR text, 2 synthetic pages, same run that the editor shows):

| Engine | tahoma_p1 | arial_p1 |
|---|---|---|
| EasyOCR | 9.5 % | 9.5 % |
| Built-in model | 26.8 % | 16.8 % |

**Real scanned book** (HAJJ_GUIDE, pages 2–4, about 1,300 characters in total). The built-in model was
trained on this book, so its result here is optimistic:

| Engine | p02 | p03 | p04 | Overall (7 pages incl. synthetic, final settings) |
|---|---|---|---|---|
| Built-in model | 3.7 % | 33.9 % | 3.4 % | 13.5 % (3 pages only) |
| EasyOCR, final settings | 20 % | 44 % | 17 % | 19.6 % (7 pages) |

### EasyOCR settings

Tried on the 7 pages above (overall CER):

| Settings | Overall CER |
|---|---|
| default (`paragraph=False`) | 23.8 % |
| `paragraph=True` | 20.8 % |
| `paragraph=True`, `width_ths=0.3` | 20.9 % |
| `paragraph=True`, `mag_ratio=2.0` | 19.7 % |
| `paragraph=True`, `mag_ratio=1.5` | 19.6 % (but one block of text, no line breaks) |
| **`paragraph=False`, `mag_ratio=1.5`, rows grouped by our code** (chosen, scanner) | **19.7 %** with line breaks |

## Honest limits

- None of these numbers is "exact text". Expect a few wrong characters per line, more on diacritics (harakat)
  and on dense or damaged scans.
- The synthetic pages are clean printed text. Real scans, photographs and handwriting are harder.
- The confidence number shown is the model's own certainty, **not an accuracy score**. Built-in model
  lines showed about 96 % certainty while their CER was 17–27 %.
- For a true estimate on your books, make a few pages with a checked transcription and compare the
  engines with the same CER method (Levenshtein distance over letters, spaces and harakat removed).
  The measurement scripts were run from a scratch folder and are not yet part of the repository.
