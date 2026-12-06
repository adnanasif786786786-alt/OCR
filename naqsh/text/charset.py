"""Token inventory for Urdu and Arabic recognition.

Every token is a single Unicode code point.  Visually similar but distinct
letters are kept apart on purpose: ی (U+06CC) vs ي (U+064A), ک (U+06A9) vs
ك (U+0643), ہ (U+06C1) vs ه (U+0647) vs ھ (U+06BE), ے (U+06D2) vs ی.

Index 0 is the CTC blank.  The vocabulary hash is stored in every checkpoint
and ONNX model; a model refuses to load against a different vocabulary.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field

BLANK = "␀"  # display symbol for CTC blank (never emitted)


def _rng(a: int, b: int) -> list[str]:
    return [chr(c) for c in range(a, b + 1)]


GROUPS: dict[str, list[str]] = {
    "arabic_letters": _rng(0x0621, 0x063A) + _rng(0x0641, 0x064A),
    "urdu_persian_letters": [
        "ٱ",  # ٱ alef wasla
        "ٹ",  # ٹ
        "پ",  # پ
        "چ",  # چ
        "ڈ",  # ڈ
        "ڑ",  # ڑ
        "ژ",  # ژ
        "ک",  # ک
        "گ",  # گ
        "ں",  # ں
        "ڻ",  # ڻ
        "ھ",  # ھ  (do chashmi he)
        "ۀ",  # ۀ
        "ہ",  # ہ
        "ۂ",  # ۂ
        "ۃ",  # ۃ
        "ی",  # ی
        "ے",  # ے  (bari ye)
        "ۓ",  # ۓ
        "ە",  # ە
    ],
    "harakat": _rng(0x064B, 0x065F) + ["ٰ"],
    "quranic_marks": _rng(0x0610, 0x061A) + _rng(0x06D6, 0x06DC) + _rng(0x06DE, 0x06ED),
    "ayah_end": ["۝"],
    "tatweel": ["ـ"],
    "digits_western": _rng(0x30, 0x39),
    "digits_arabic_indic": _rng(0x0660, 0x0669),
    "digits_extended_urdu": _rng(0x06F0, 0x06F9),
    "arabic_punct": ["،", "؛", "؟", "۔", "٪", "٫", "٬", "٭",
                     "؍", "؉", "؊"],
    "ligature_symbols": ["ﷺ", "ﷻ", "ﷲ", "﷽"],
    "latin_upper": _rng(0x41, 0x5A),
    "latin_lower": _rng(0x61, 0x7A),
    "brackets": list("()[]{}") + ["«", "»", "﴾", "﴿"],
    "punct": list(" .,:;!?\"'-/\\*+=%&#@_|~<>") + ["–", "—", "‘", "’",
                                                     "“", "”", "…", "°"],
    "symbols": ["☆", "★", "•", "●", "◆", "■", "✓", "※", "❖",
                "؁", "؀", "؂", "؃"],
}

# Characters dropped from recognition targets (invisible); documented policy.
INVISIBLE = {"‌", "‍", "‎", "‏", "؜", "‪", "‫",
             "‬", "‭", "‮", "⁦", "⁧", "⁨", "⁩", "﻿"}

# Marks used to compute the secondary "without diacritics" CER.
DIACRITICS = set(GROUPS["harakat"]) | set(GROUPS["quranic_marks"]) | {"۝"}


def default_tokens() -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for grp in GROUPS.values():
        for ch in grp:
            if unicodedata.category(ch) == "Cn":
                continue  # unassigned code point in this Python's Unicode DB
            if ch not in seen:
                seen.add(ch)
                out.append(ch)
    return out


@dataclass
class Charset:
    tokens: list[str] = field(default_factory=default_tokens)

    def __post_init__(self) -> None:
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("duplicate tokens in charset")
        self.index = {ch: i + 1 for i, ch in enumerate(self.tokens)}  # 0 = blank

    @property
    def size(self) -> int:
        return len(self.tokens) + 1

    @property
    def hash(self) -> str:
        payload = json.dumps(self.tokens, ensure_ascii=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def encode(self, text: str, strict: bool = True) -> list[int]:
        ids = []
        for ch in text:
            i = self.index.get(ch)
            if i is None:
                if strict:
                    raise KeyError(f"unsupported glyph U+{ord(ch):04X} {ch!r}")
                continue
            ids.append(i)
        return ids

    def unsupported(self, text: str) -> list[str]:
        return sorted({ch for ch in text if ch not in self.index})

    def decode(self, ids) -> str:
        return "".join(self.tokens[i - 1] for i in ids if i > 0)

    def to_json(self) -> dict:
        return {"tokens": self.tokens, "hash": self.hash}

    @classmethod
    def from_json(cls, data: dict) -> "Charset":
        cs = cls(list(data["tokens"]))
        if "hash" in data and data["hash"] != cs.hash:
            raise ValueError("charset hash mismatch")
        return cs


def describe(ch: str) -> str:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        name = "?"
    return f"U+{ord(ch):04X} {name}"
