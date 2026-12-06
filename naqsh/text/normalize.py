"""Unicode normalisation policy (see docs/UNICODE_POLICY.md).

* Raw model output is stored exactly as decoded — never normalised in place.
* Training targets and metric comparison use ``normalize_target``:
    1. canonical composition (NFC) — *not* NFKC, so ی/ي, ک/ك, ہ/ھ stay distinct;
    2. Arabic presentation forms (U+FB50–FDFF, U+FE70–FEFF) are mapped to their
       base letters, except the honorific ligatures ﷺ ﷻ ﷲ ﷽ which are tokens;
    3. invisible bidi / joiner controls are removed;
    4. runs of whitespace collapse to one space, line is stripped.
* ``strip_diacritics`` is used only for the secondary metric.
"""
from __future__ import annotations

import re
import unicodedata

from .charset import DIACRITICS, INVISIBLE

_KEEP_LIGATURES = {"ﷺ", "ﷻ", "ﷲ", "﷽"}
_WS = re.compile(r"\s+")


def _unpresent(ch: str) -> str:
    cp = ord(ch)
    if ch in _KEEP_LIGATURES:
        return ch
    if 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
        return unicodedata.normalize("NFKC", ch)
    return ch


def normalize_target(text: str) -> str:
    text = "".join(_unpresent(c) for c in text if c not in INVISIBLE)
    text = unicodedata.normalize("NFC", text)
    text = _WS.sub(" ", text).strip()
    return text


def strip_diacritics(text: str) -> str:
    return "".join(c for c in text if c not in DIACRITICS)
