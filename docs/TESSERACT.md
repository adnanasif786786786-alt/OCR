# Tesseract (optional engine)

Naqsh Khwan reads pages with its **own built-in model** and needs nothing else.
Tesseract is an *extra* engine you may switch on. The one thing it adds is
**word boxes with a confidence per word**, which is what exact single-word
lookup uses to say *where* on the page a word is and how sure the reading was.

Everything here stays on your machine. Nothing is downloaded at run time.

> Upstream project: <https://github.com/tesseract-ocr/tesseract> (Apache-2.0).
> See `THIRD_PARTY_NOTICES.md`.

## Do I need it?

No. Without it:

* the built-in model still reads every page, and word search still works;
* for a PDF that already carries real Unicode Urdu text, the text is used
  verbatim — no engine is involved at all.

Turn it on if you want per-word boxes and per-word confidence, or a second
opinion on a page the built-in model finds hard.

## Install

**Windows** — install Tesseract (tick the **Urdu** language during setup), or
drop a portable copy into `tools/tesseract/` inside this folder.

**Linux** — `sudo apt install tesseract-ocr tesseract-ocr-urd`

**macOS** — `brew install tesseract tesseract-lang`

Then check that the app can see it:

```
naqsh engines
```

```json
{
  "engines": { "own": true, "tesseract": true, "easyocr": false },
  "tesseract": { "available": true, "version": "tesseract v5.4.0",
                 "lang": "urd_nast", "nastaliq": true,
                 "languages": ["eng", "urd", "urd_nast"] }
}
```

`"tesseract": true` means the program **and** an Urdu language file were both
found. If the program is there but Urdu is not, install the `urd` language data
or copy `urd.traineddata` into `models/tesseract/tessdata/`.

## Which Urdu model

Two can be installed, and the app picks the better one without being asked:

| Model | Where it comes from | Reads Nastaliq |
|---|---|---|
| `urd_nast` | fine-tuned here by `scripts/tess_finetune.py` on the lines in `datasets/` | yes, it was trained on it |
| `urd` | Tesseract's own, trained on synthetic **Naskh** in 2017 | poorly |

`urd_nast` is used whenever it is present in a tessdata folder, otherwise `urd`.
To pin one — to repeat an old reading, or to compare them — set
`NAQSH_TESSERACT_LANG=urd` (or `urd_nast`). `naqsh engines` reports which one is in
use as `"lang"`, and `"nastaliq": true` when it is the fine-tune.

A model may carry a **sidecar**, `<model>.map.json` next to the language file,
saying how it must be read: the preprocessing it was trained with, and any
substitution to undo on its output. The engine reads it (`naqsh.ocr.tesseract.sidecar`)
rather than keeping per-model special cases in its code, so a model you build later
with other choices still reads correctly. A model without a sidecar is read the
plain way.

## How the Nastaliq model was made

`scripts/tess_finetune.py` does it, in six resumable steps, entirely offline: every
program it uses (`lstmtraining`, `lstmeval`, `combine_tessdata`,
`unicharset_extractor`, `merge_unicharsets`, `combine_lang_model`) ships with the
Tesseract installation, and the training data is this project's own `datasets/`.

```
python scripts/tess_finetune.py all --keep-charset --native-scale
python scripts/tess_finetune.py train --keep-charset --native-scale --iterations 8000  # train more
python scripts/tess_finetune.py eval                                                   # base vs fine-tune
```

It fine-tunes Tesseract's own LSTM — it does not train a model from nothing — so
the result is a **derivative of `urd.traineddata`** and carries its Apache-2.0
terms; see `THIRD_PARTY_NOTICES.md`.

**The test split is never trained on.** 548 `train` lines teach the model, 57 `val`
lines are its eval set, and the 138 `test` lines are left alone so that
`scripts/bench_engines.py --split test` still measures a model on lines it has never
seen.

### Three things that have to be right

These each cost a failed run, and each one looks like something else:

1. **The target order.** Tesseract scans a line image left to right and its LSTM
   emits characters in that order; the API turns the result back into logical order
   on the way out, because the language is marked right-to-left. So the *training*
   target must be the visual left-to-right string. With logical-order targets every
   sample is reversed with respect to its image: the fine-tune cannot learn even
   twenty lines — training error climbs from 66 % to 96 % — and it looks exactly like
   a learning rate that is too high. `naqsh.text.bidi` already had the mapping
   (`visual_ltr`), because the project's own recogniser has the mirror-image problem.
2. **Line endings.** The training programs read one file name per line from the list
   files. Written on Windows with the usual text mode, each name ends with a carriage
   return, every record is reported as `Deserialize header failed`, and the run stops
   with `Load of images failed!!`. The script writes LF.
3. **The scale.** The model must be read at the scale it was trained at. Feeding the
   crops at their own resolution (`--native-scale`) beat resampling them to the
   inference default first — 37.9 % against 46.6 % training error after 600
   iterations — because Tesseract normalises line height itself, and doing it twice
   throws away detail that Nastaliq needs. The choice is recorded in the sidecar, so
   the engine reads what it was taught.

Two further notes, for anyone changing the script:

* `combine_lang_model` refuses to run without a radical-stroke table even for a
  character set with no Han characters in it; a comments-only file satisfies it.
* `lstmtraining --learning_rate` had no effect here, with or without
  `--reset_learning_rate`: two runs an order of magnitude apart produced
  byte-identical statistics. The rate stored in the model is what is used.

### Why the character set is kept, not extended

Tesseract's `urd` character set has 129 entries and **no Arabic comma** (`،`
U+060C), which occurs 379 times in the transcriptions — that character could never
be produced, however good the image. It does carry Latin ASCII and bidi controls.

There are two ways round it, both upstream's, and the one that works here is not the
obvious one:

* **extend** the character set (129 → 156 codes) so `،` becomes expressible. This
  replaces the output layer and moves the CTC blank, and the net then has to relearn
  that layer: training error *climbs* (57 % → 78 % over 600 iterations) instead of
  falling. `--keep-charset` off selects this; it is kept in the script because it is
  the documented route and may work with a different rate or far longer training.
* **keep** it (the default used here) and write the training text in characters the
  base model already knows, so the trained output layer is left alone. The Arabic
  comma becomes an ASCII comma — which is *in* the character set and occurs zero
  times in these books, so the swap is lossless — and the model's output is mapped
  back through its sidecar. `ٱ→ا`, `﴾﴿→()`, `☆→*` likewise; `ﷺ` and a few rare
  Quranic marks have no equivalent and are dropped from the training text (30
  occurrences in all).

## Where it is looked for

The program, in this order:

1. `NAQSH_TESSERACT` — the full path to the executable, if you set it;
2. `tools/tesseract/` inside this folder (a portable copy that travels with the app);
3. your `PATH`;
4. the standard install folder (`C:\Program Files\Tesseract-OCR`, `/usr/bin`,
   `/usr/local/bin`, `/opt/homebrew/bin`, `/snap/bin`).

The Urdu language file (`urd_nast.traineddata` if it exists, else
`urd.traineddata`), in this order:

1. `models/tesseract/tessdata/` inside this folder — put it here to keep the app
   self-contained; this is where `scripts/tess_finetune.py` writes the fine-tune;
2. `TESSDATA_PREFIX`;
3. the installation's own `tessdata`.

The two models need not live in the same folder: each is looked up on its own, so
the fine-tune can sit in the project while Tesseract's own model stays in the
installation.

## Using it

```
naqsh find-word page.jpg --word نماز --engine tesseract
naqsh find-word book.pdf --word نماز --engine tesseract --highlight boxed/
```

In the browser scanner and the editor, pick the engine from the engine list.

If Tesseract is asked for but is not installed, the app says so and falls back
to the built-in model rather than failing; `--no-fallback` turns that off.

## Offline mode and why it is reported

`naqsh.offline` blocks third-party OCR programs by default, so a build cannot
quietly depend on one. Choosing this engine is an explicit decision, so the
module calls `offline.permit("tesseract")` immediately before it runs — and the
run is then disclosed in two places:

* **inside the run that used it**, `offline.report()` lists the engine under
  `opt_in_engines` and each command line under `opt_in_runs`. These are
  per-process, so a separate `naqsh check-offline` shows its own (empty) state,
  not an earlier run's;
* **when checking a build**, `--allow` moves the engine's own files out of the
  failure list and into `opt_in_files`, so they are declared rather than hidden:

```
naqsh check-offline --bundle dist/                      # fails: tessdata is a forbidden component
naqsh check-offline --bundle dist/ --allow tesseract    # ok, with opt_in_files listed
```

So a build that ships Tesseract can never quietly claim to be engine-free. The
network guard is unaffected: Tesseract is a local program and makes no
connections.

## Notes on accuracy

Measured on the 138 held-out test lines of `datasets/`
(`scripts/bench_engines.py --split test`, full numbers in
`docs/results/engines_test.json`):

| | character error rate | words an exact search finds |
|---|---|---|
| Built-in model (`own`) | **4.7 %** | **87 %** |
| EasyOCR (`easyocr`) | 27.3 % | 24 % |
| Tesseract, fine-tuned (`urd_nast`) | 39.1 % | 43 % |
| Tesseract, its own model (`urd`) | 49.1 % | 18 % |

The fine-tune is the one the app uses when it is installed. It is a real gain where
word search is concerned — the share of words an exact search can find went from 18 %
to 43 % and the noise tokens a search has to sift through fell from 0.76 to 0.45 —
while character error improved by only ten points. Full comparison, including the
preprocessing change measured on its own: `docs/results/tess_finetune.json`.

**It still loses to the built-in model, by a wide margin.** Use `--engine own` (the
default) for reading and for searching these books. Reach for Tesseract when you
specifically need a box per word, or for a second opinion on a hard page — and expect
to check the hits by eye.

Both the built-in model and `urd_nast` were trained on other lines of these same books,
so their numbers here are optimistic for a book neither has seen; EasyOCR and
Tesseract's own `urd` have seen none of them. The gap is wide enough that the advice
holds anyway.

The fine-tune was stopped at 8,000 iterations with its training error still falling, so
there is accuracy left on the table. `python scripts/tess_finetune.py train
--keep-charset --native-scale --iterations 20000` continues from the last checkpoint,
and `finish` then replaces the model.

Page-segmentation mode `6` (one uniform block) is used for pages and `7` for
single-line crops; see `docs/OCR_ENGINE.md`.
