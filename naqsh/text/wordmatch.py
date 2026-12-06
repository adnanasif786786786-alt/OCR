"""Exact single-word lookup in OCR output (Urdu / Arabic script).

Finding "the same word" in a scan is not plain string search, for three reasons:

1. **Spelling variants.** The same Urdu word can be written with Arabic look-alikes
   (ي vs ی, ك vs ک, ه vs ہ, أ/آ vs ا), with or without harakat, and with tatweel
   stretching (کتـــاب).  All of those are the *same word* to a reader.
2. **Spurious spaces.** Nastaliq print and every OCR engine break words at
   non-joining letters, so «نماز» can come back as «نما ز».  A word-boundary match
   therefore has to allow a run of neighbouring tokens to be glued back together.
3. **Substrings are not words.** «نماز» must not match inside «نمازی».  Matching is
   done on whole tokens (or whole runs of tokens), never on a character offset.

Modes
-----
``"strict"``  codepoint-exact after Unicode clean-up only (NFC, presentation forms
              unfolded, invisible bidi/joiner controls dropped).  Use this when the
              search must honour diacritics and ی/ي-style distinctions.
``"urdu"``    the default: ``strict`` plus tatweel and diacritics removed and the
              Arabic/Urdu letter variants folded together.

Every match says which kind it is, so a caller can show "exact" and "glued-space"
hits differently:

``kind="word"``    one token is the word          (exact)
``kind="joined"``  n neighbouring tokens are it   (exact; the scan split the word)
``kind="part"``    the word sits inside a bigger token (NOT exact; off by default)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

from .charset import DIACRITICS
from .normalize import normalize_target

MODES = ("strict", "urdu")
DEFAULT_MODE = "urdu"

TATWEEL = "\u0640"
# Letter shapes that stand for the same Urdu letter.  Only true look-alikes are folded:
# ن/ں, ر/ڑ, د/ڈ, ت/ٹ and the like stay apart, because those *are* different words.
FOLD = {
    "ي": "ی", "ى": "ی", "ئ": "ئ", "ۍ": "ی", "ے": "ے",
    "ك": "ک", "ڪ": "ک",
    "ه": "ہ", "ۀ": "ہ", "ة": "ہ", "ۃ": "ہ", "ھ": "ھ",
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ﺍ": "ا",
    "ؤ": "ؤ", "ٷ": "ؤ",
    "ۇ": "و", "ۋ": "و",
    "ٮ": "ب",
}
_WS = re.compile(r"\s+")
_SPLIT = re.compile(r"[\s\u00a0]+")
# Punctuation that hangs off a word in print; stripped from both sides before comparing.
EDGE_PUNCT = "()[]{}«»\"'“”‘’،۔؟!:;.,-–—/\\|*_۰۱۲۳۴۵۶۷۸۹0123456789٠١٢٣٤٥٦٧٨٩"


def clean(text: str) -> str:
    """Unicode clean-up only: NFC, presentation forms unfolded, invisibles dropped."""
    return normalize_target(text or "")


def fold(text: str, mode: str = DEFAULT_MODE) -> str:
    """Comparison form of a word or line, per ``mode``."""
    out = clean(text)
    if mode == "strict":
        return out
    if mode not in MODES:
        raise ValueError(f"unknown match mode {mode!r}; use one of {MODES}")
    out = out.replace(TATWEEL, "")
    out = "".join(FOLD.get(c, c) for c in out if c not in DIACRITICS)
    return unicodedata.normalize("NFC", out)


def strip_edges(token: str) -> str:
    """Drop print punctuation and digits clinging to a token's edges."""
    return token.strip().strip(EDGE_PUNCT).strip()


def key(text: str, mode: str = DEFAULT_MODE) -> str:
    """Space-free comparison key: what makes «نما ز» and «نماز» the same word."""
    return _WS.sub("", fold(strip_edges(text), mode))


def tokens(text: str) -> list[str]:
    """Whitespace tokens of a line, empty ones dropped."""
    return [t for t in _SPLIT.split(text or "") if t.strip()]


@dataclass
class Match:
    """One hit.  ``bbox`` is in the coordinates of the image that was scanned."""
    text: str                       # what the scan actually says, as read
    kind: str = "word"              # word | joined | part
    exact: bool = True
    conf: float | None = None       # mean confidence of the tokens, 0..1, None if unknown
    page: int | None = None
    line: int | None = None
    line_text: str = ""
    word_index: int = 0             # index of the first token inside the line
    n_tokens: int = 1
    bbox: list[int] | None = None

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    query: str
    mode: str = DEFAULT_MODE
    matches: list[Match] = field(default_factory=list)

    @property
    def exact(self) -> list[Match]:
        return [m for m in self.matches if m.exact]

    @property
    def count(self) -> int:
        return len(self.exact)

    def to_json(self) -> dict:
        return {"query": self.query, "mode": self.mode, "count": self.count,
                "total": len(self.matches), "matches": [m.to_json() for m in self.matches]}


def _union(boxes: list) -> list[int] | None:
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _mean_conf(confs: list) -> float | None:
    vals = [c for c in confs if c is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def find_in_line_words(words: list[dict], query: str, *, mode: str = DEFAULT_MODE,
                       max_join: int = 4, allow_part: bool = False,
                       page: int | None = None, line: int | None = None,
                       line_text: str = "") -> list[Match]:
    """Exact-word hits inside one line, given its word tokens.

    ``words`` items: ``{"text", "conf"?, "bbox"?}`` in reading order.  Tokens are
    glued together (up to ``max_join``) so a word the scan broke apart still counts.
    """
    want = key(query, mode)
    out: list[Match] = []
    if not want or not words:
        return out
    keys = [key(w.get("text", ""), mode) for w in words]
    i = 0
    n = len(words)
    while i < n:
        hit = None
        if keys[i] == want:                                   # whole token
            hit = (1, "word", True)
        else:
            glued = keys[i]
            for span in range(2, max_join + 1):               # the scan split the word
                if i + span > n:
                    break
                glued += keys[i + span - 1]
                if glued == want:
                    hit = (span, "joined", True)
                    break
                if not want.startswith(glued):                # cannot grow into the word
                    break
            if hit is None and allow_part and keys[i] and want in keys[i] and keys[i] != want:
                hit = (1, "part", False)                      # word glued to its neighbour
        if hit is None:
            i += 1
            continue
        span, kind, exact = hit
        grp = words[i:i + span]
        out.append(Match(text=" ".join(w.get("text", "") for w in grp).strip(), kind=kind, exact=exact,
                         conf=_mean_conf([w.get("conf") for w in grp]), page=page, line=line,
                         line_text=line_text or " ".join(w.get("text", "") for w in words),
                         word_index=i, n_tokens=span, bbox=_union([w.get("bbox") for w in grp])))
        i += span
    return out


def find_in_lines(lines: list[dict], query: str, *, mode: str = DEFAULT_MODE, max_join: int = 4,
                  allow_part: bool = False) -> Result:
    """Search OCR lines.  Each line may carry ``words`` (with boxes) or only ``text``."""
    res = Result(query=query, mode=mode)
    for i, ln in enumerate(lines):
        text = ln.get("text", "") or ""
        words = ln.get("words")
        if not words:
            words = [{"text": t, "conf": ln.get("conf")} for t in tokens(text)]
        res.matches += find_in_line_words(words, query, mode=mode, max_join=max_join,
                                          allow_part=allow_part, page=ln.get("page"),
                                          line=ln.get("line", i), line_text=text)
    return res


def find_in_text(text: str, query: str, *, mode: str = DEFAULT_MODE, max_join: int = 4,
                 allow_part: bool = False) -> Result:
    """Search a block of plain text, one line at a time."""
    lines = [{"text": t, "line": i} for i, t in enumerate((text or "").splitlines())]
    return find_in_lines(lines, query, mode=mode, max_join=max_join, allow_part=allow_part)


def count_exact(text_or_lines, query: str, *, mode: str = DEFAULT_MODE) -> int:
    """How many times the word appears as a whole word."""
    if isinstance(text_or_lines, str):
        return find_in_text(text_or_lines, query, mode=mode).count
    return find_in_lines(text_or_lines, query, mode=mode).count


def same_word(a: str, b: str, mode: str = DEFAULT_MODE) -> bool:
    """True when two strings are the same word under ``mode`` (spaces ignored)."""
    ka, kb = key(a, mode), key(b, mode)
    return bool(ka) and ka == kb
