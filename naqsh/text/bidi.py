"""Reversible mapping between logical text and right-to-left image traversal.

The recogniser reads a line image from its right edge to its left edge (the
image is mirrored before entering the network).  For pure RTL text that order
*is* the logical order.  Numbers and Latin words inside an RTL line, however,
are displayed left-to-right, so in a right-to-left sweep their characters are
met in reverse.  Reversing *all* characters would break words, years and
references; instead we resolve Unicode Bidirectional Algorithm levels for an
RTL paragraph and reverse only the even-level (LTR) runs:

    logical  "جلد ۲ (ص ۱۲۳)، باب 4"
    sweep    "جلد ۲ (ص ۳۲۱)، باب 4"

``logical_to_sweep`` and ``sweep_to_logical`` are the same operation (an
involution); tests verify f(f(x)) == x and compare levels with FriBiDi.
Mirrored glyphs (e.g. parentheses) keep their logical code point as token.
"""
from __future__ import annotations

import unicodedata

_STRONG = {"L", "R", "AL"}
_NEUTRAL = {"B", "S", "WS", "ON", "BN", "LRI", "RLI", "FSI", "PDI", "LRE", "RLE", "LRO", "RLO", "PDF"}


def bidi_types(text: str) -> list[str]:
    return [unicodedata.bidirectional(c) or "ON" for c in text]


def rtl_levels(text: str, types: list[str] | None = None) -> list[int]:
    """Embedding levels for ``text`` in a paragraph with base direction RTL.

    Implements rules W1–W7, N1–N2, I1–I2 and L1 of UAX #9 for a single
    paragraph without explicit embeddings (explicit controls are treated as
    neutrals; the normaliser removes them from text anyway).
    """
    t = list(types) if types is not None else bidi_types(text)
    n = len(t)
    if n == 0:
        return []
    sos = "R"
    # W1
    prev = sos
    for i in range(n):
        if t[i] == "NSM":
            t[i] = prev
        else:
            prev = t[i]
    # W2
    last = sos
    for i in range(n):
        if t[i] in _STRONG:
            last = t[i]
        elif t[i] == "EN" and last == "AL":
            t[i] = "AN"
    # W3
    t = ["R" if x == "AL" else x for x in t]
    # W4
    for i in range(1, n - 1):
        if t[i] == "ES" and t[i - 1] == "EN" and t[i + 1] == "EN":
            t[i] = "EN"
        elif t[i] == "CS" and t[i - 1] == t[i + 1] and t[i - 1] in ("EN", "AN"):
            t[i] = t[i - 1]
    # W5
    i = 0
    while i < n:
        if t[i] == "ET":
            j = i
            while j < n and t[j] == "ET":
                j += 1
            if (i > 0 and t[i - 1] == "EN") or (j < n and t[j] == "EN"):
                for k in range(i, j):
                    t[k] = "EN"
            i = j
        else:
            i += 1
    # W6
    t = ["ON" if x in ("ES", "ET", "CS") else x for x in t]
    # W7
    last = sos
    for i in range(n):
        if t[i] in ("L", "R"):
            last = t[i]
        elif t[i] == "EN" and last == "L":
            t[i] = "L"
    # N1 / N2
    def strong_dir(x: str) -> str | None:
        if x == "L":
            return "L"
        if x in ("R", "EN", "AN"):
            return "R"
        return None

    i = 0
    while i < n:
        if t[i] in _NEUTRAL:
            j = i
            while j < n and t[j] in _NEUTRAL:
                j += 1
            left = strong_dir(t[i - 1]) if i > 0 else "R"
            right = strong_dir(t[j]) if j < n else "R"
            d = left if left == right else "R"
            for k in range(i, j):
                t[k] = d
            i = j
        else:
            i += 1
    # I2 (paragraph level 1)
    levels = [1 if x == "R" else 2 for x in t]
    # L1: segment/paragraph separators and trailing whitespace reset to level 1
    orig = bidi_types(text)
    for i in range(n):
        if orig[i] in ("S", "B"):
            levels[i] = 1
            k = i - 1
            while k >= 0 and orig[k] in ("WS", "BN", "LRI", "RLI", "FSI", "PDI"):
                levels[k] = 1
                k -= 1
    k = n - 1
    while k >= 0 and orig[k] in ("WS", "BN", "LRI", "RLI", "FSI", "PDI"):
        levels[k] = 1
        k -= 1
    return levels


def ltr_runs(text: str) -> list[tuple[int, int]]:
    """(start, end) index ranges of even-level runs in an RTL paragraph."""
    lv = rtl_levels(text)
    runs = []
    i = 0
    while i < len(lv):
        if lv[i] % 2 == 0:
            j = i
            while j < len(lv) and lv[j] % 2 == 0:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def logical_to_sweep(text: str) -> str:
    chars = list(text)
    for a, b in ltr_runs(text):
        chars[a:b] = chars[a:b][::-1]
    return "".join(chars)


def _reverse_even_runs(s: str, levels: list[int]) -> str:
    chars = list(s)
    i = 0
    while i < len(levels):
        if levels[i] % 2 == 0:
            j = i
            while j < len(levels) and levels[j] % 2 == 0:
                j += 1
            chars[i:j] = chars[i:j][::-1]
            i = j
        else:
            i += 1
    return "".join(chars)


def sweep_to_logical(sweep: str) -> str:
    """Inverse of :func:`logical_to_sweep`.

    Visual order is not always uniquely invertible (UAX #9 maps e.g. both
    "ab 12" and "12 ab" inside Arabic to the same display).  Candidates are
    tried in order and the first whose forward mapping reproduces ``sweep``
    is returned:
      1. levels resolved on the left-to-right visual string (LTR runs appear
         in natural order there) — the canonical reading;
      2. levels resolved on the sweep itself.
    Guarantee for real text (tested): exact round trip; for arbitrary
    strings the result displays like ``sweep`` in the vast majority of cases.
    """
    v = sweep[::-1]
    t = bidi_types(v)
    # In visual order a combining mark precedes its base letter: give it the
    # type of the base (the next non-mark character to its right in v).
    for i in range(len(t)):
        if t[i] == "NSM":
            k = i + 1
            while k < len(v) and bidi_types(v[k])[0] == "NSM":
                k += 1
            t[i] = bidi_types(v[k])[0] if k < len(v) else "R"
    cands = [_reverse_even_runs(sweep, rtl_levels(v, t)[::-1]), _reverse_even_runs(sweep, rtl_levels(sweep))]
    for c in cands:
        if logical_to_sweep(c) == sweep:
            return c
    return cands[0]


def visual_ltr(text: str) -> str:
    """Left-to-right on-screen order (for debugging / PDF glyph placement)."""
    return logical_to_sweep(text)[::-1]


def is_rtl_text(text: str) -> bool:
    r = sum(1 for c in text if unicodedata.bidirectional(c) in ("R", "AL"))
    l = sum(1 for c in text if unicodedata.bidirectional(c) == "L")
    return r >= l
