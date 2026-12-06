# Exact word search in a scan

Find one word in a picture or a PDF and get back **every place it occurs**: the
page, the line, the box on the page, and how sure the engine was about those
glyphs.

```
naqsh find-word page.jpg --word نماز
naqsh find-word book.pdf --word نماز --context
```

```
page 3 line 12  نماز   conf 94%  box [1533, 481, 1588, 522]  [word]
      … پانچ وقت کی نماز فرض ہے
```

Exit status is `0` when the word was found and `1` when it was not, so the
command can be used in a script.

In the browser there is a search box on the scanner page; it posts to
`POST /api/find-word` and goes down exactly the same code path, so the page and
the command line can never disagree.

## Why this is not string search

Searching a scan for a word is not `"نماز" in text`, for three reasons.

### 1. The same word is spelled several ways

Urdu text uses Arabic look-alike letters, optional harakat, and tatweel
stretching. All of these are the **same word** to a reader, so by default they
all match:

| Written | Also matches | Why |
|---|---|---|
| `الْحَجَّ` | `الحج` | harakat (diacritics) ignored |
| `کتـــاب` | `کتاب` | tatweel removed |
| `كتابي` | `کتابی` | Arabic `ك` `ي` → Urdu `ک` `ی` |
| `مسئله` | `مسئلہ` | `ه` / `ة` / `ۃ` → `ہ` |
| `آدم` | `ادم` | `أ` `إ` `آ` `ٱ` → `ا` |

Letters that are **genuinely different** are never folded together, because
folding them would merge different words:

`ن`/`ں` · `ر`/`ڑ` · `د`/`ڈ` · `ت`/`ٹ` · `ک`/`گ`

So `ان` does not match `اں`, and `بر` does not match `بڑ`.

### 2. The scan invents spaces

Nastaliq print — and every OCR engine — breaks words at non-joining letters, so
`نماز` can come back as `نما ز`. Neighbouring tokens are therefore glued back
together (up to four) and still count as **one exact hit**, reported as
`kind="joined"`:

```
page 1 line 4  نما ز   conf 88%  box [410, 220, 505, 268]  [joined]
```

### 3. A substring is not a word

`نماز` must **not** match inside `نمازی`. Matching is done on whole tokens, or
whole runs of tokens — never on a character offset. If you do want the longer
token reported, pass `--part`; such hits are marked `kind="part"` and are
**excluded from the count**, because they are not the word.

## Modes

| Mode | What it compares |
|---|---|
| `urdu` (default) | the folding above: harakat, tatweel and letter variants ignored |
| `strict` | codepoint-exact, after Unicode clean-up only (NFC, presentation forms unfolded, invisible bidi/joiner marks dropped) |

Use `strict` when diacritics or a `ی`/`ي` distinction are the point of the search:

```
naqsh find-word book.pdf --word الحج --mode strict     # finds nothing
naqsh find-word book.pdf --word الْحَجَّ --mode strict     # finds the harakat spelling
```

## What every hit tells you

| Field | Meaning |
|---|---|
| `text` | what the scan actually says, as it was read |
| `kind` | `word` (one token) · `joined` (the scan split it) · `part` (inside a longer token) |
| `exact` | `true` for `word` and `joined`; `false` for `part` |
| `conf` | mean confidence of the matched tokens, `0`–`1`, or `null` if unknown |
| `page`, `line` | zero-based in the JSON; the printed output adds 1 |
| `line_text` | the whole line the word sits in |
| `bbox` | `[x0, y0, x1, y1]` in the coordinates of the page **as uploaded** |

`conf` is the engine's own certainty, **not** an accuracy score — see the
"Honest limits" section of `docs/OCR_ENGINE.md`.

### When there is no box

`bbox` is `null`, and the printed box is `–`, when the position genuinely is not
known. That happens for a PDF that already carries real Unicode Urdu text: the
word is **exact** there, but the text layer says nothing about where it sits.
Such hits produce no crop and nothing is drawn for them, rather than a box
around the corner of the page.

## Pictures of the matches

```
naqsh find-word book.pdf --word نماز --save-crops cuts/      # one picture per hit
naqsh find-word book.pdf --word نماز --highlight boxed/      # each page, every hit boxed
```

## Engines

| `--engine` | Word boxes | Words an exact search finds | Notes |
|---|---|---|---|
| `own` (default) | from the model's character ranges, else the line's box | **87 %** | built-in CRNN; best on Nastaliq |
| `easyocr` | the line's box (paragraph mode gives no words) | 24 % | ~14 s per line |
| `tesseract` | native, per word | 43 % | opt-in, with the Nastaliq fine-tune installed |
| `tesseract` | native, per word | 18 % | opt-in, with Tesseract's own `urd` model |

**Pick `own` for searching.** The recall column is the share of known words that an
exact search actually finds, measured on the 138 held-out test lines of
`datasets/` (`scripts/bench_engines.py --split test`,
`docs/results/engines_test.json`). It is easy to choose Tesseract *because* it has
a box for every word — but a search can only find a word the engine read
correctly, and on Nastaliq Tesseract misreads many of them even after fine-tuning
(39 % character error rate against 4.7 % for the built-in model). Precise boxes
around 43 % of the hits are worth less than the line-level boxes around 87 % of
them. EasyOCR is no better for this (24 %), and takes about 14 seconds a line.

The fine-tuned model (`urd_nast`, see `docs/TESSERACT.md`) did change the picture
for this feature: recall went from 18 % to 43 %, and the noise a search has to sift
through — tokens matching no real word — fell from 0.76 to 0.45. If you need a box
per word, it is now worth having. It still does not beat `own`.

(The built-in model was trained on other lines of these same books, and so was
`urd_nast`, so 87 % and 43 % are both optimistic for an unseen book. The gap is wide
enough that the advice stands.)

A PDF page whose own text layer is real Unicode Urdu is always used verbatim and
never re-read by an engine, whichever engine is chosen.

If the chosen engine is missing or fails, the built-in model reads the page
instead and the failure is reported in `engine_error` rather than being
swallowed. `--no-fallback` turns that off.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--word` | required | the word to look for |
| `--engine` | `own` | `own` · `tesseract` · `easyocr` |
| `--mode` | `urdu` | `urdu` · `strict` |
| `--part` | off | also report the word inside a longer token |
| `--context` | off | print the whole line of each match |
| `--save-crops DIR` | — | a picture of each match |
| `--highlight DIR` | — | the pages with every match boxed |
| `--max-pages` | `30` | pages read from a PDF |
| `--no-fallback` | off | do not fall back to the built-in model |
| `--json` | off | machine-readable output |
| `--model DIR` | `$NAQSH_MODEL_DIR`, else `models/default` | which built-in model to read with |

## From Python

```python
from naqsh.ocr.lookup import scan_and_find

out = scan_and_find(open("book.pdf", "rb").read(), "نماز", engine="own", rec=recognizer)
print(out["count"])
for m in out["matches"]:
    print(m["page"], m["line"], m["text"], m["conf"], m["bbox"])
```

`naqsh.text.wordmatch` is the matching layer on its own, with no OCR involved —
useful for searching text you already have:

```python
from naqsh.text import wordmatch as W

W.count_exact("پانچ وقت کی نما ز فرض ہے", "نماز")   # 1
W.count_exact("نمازی", "نماز")                      # 0
W.same_word("الْحَجَّ", "الحج")                       # True
```

## Limits

* A word the OCR misread is not found — the search is exact about the *text it
  was given*, and that text is only as good as the reading. Check `avg_conf` and
  the `suspicious` flag on a page that looks wrong, and correct it in the editor.
* Gluing split tokens stops at four fragments (`max_join` in the API).
* Only the first 500 hits are returned per document; `truncated` says when more
  were found, and `total` how many.
