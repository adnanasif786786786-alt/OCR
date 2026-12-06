"""Synthetic text-line renderer with real OpenType shaping.

Text is shaped by HarfBuzz and reordered by FriBiDi through Pillow's Raqm
layout engine (``ImageFont.Layout.RAQM``), so joining forms, ligatures and
mark positioning are the font's own — not presentation-form hacks.  The
renderer outputs an ink crop (0 = paper) like the page pipeline does.

Fonts: only fonts listed in ``fonts/fonts.json`` (with their licence) or
passed explicitly are used.  See docs/DATASET.md (fonts and their licences).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from ..text.charset import Charset
from ..text.normalize import normalize_target


@dataclass
class FontSpec:
    path: str
    name: str
    license: str
    scripts: tuple = ("arabic", "urdu")
    size_range: tuple = (34, 56)


def raqm_available() -> bool:
    return bool(features.check("raqm"))


def font_covers(path: str, text: str) -> bool:
    from fontTools.ttLib import TTFont
    f = TTFont(path, lazy=True, fontNumber=0)
    cmap = f.getBestCmap() or {}
    return all(ord(c) in cmap or c == " " for c in set(text))


def load_font_registry(path: str | Path) -> list[FontSpec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(path).parent
    out = []
    for d in data["fonts"]:
        p = Path(d["path"])
        if not p.is_absolute():
            p = base / p
        if p.exists():
            out.append(FontSpec(str(p), d["name"], d["license"], tuple(d.get("scripts", ["arabic"])),
                                tuple(d.get("size_range", [34, 56]))))
    return out


class Renderer:
    def __init__(self, fonts: list[FontSpec], seed: int = 0):
        if not raqm_available():
            raise RuntimeError("Pillow was built without Raqm; complex-script shaping unavailable")
        self.fonts = fonts
        self.rng = random.Random(seed)
        self._cache: dict = {}
        self._cover: dict = {}

    def _font(self, spec: FontSpec, size: int):
        k = (spec.path, size)
        if k not in self._cache:
            self._cache[k] = ImageFont.truetype(spec.path, size, layout_engine=ImageFont.Layout.RAQM)
        return self._cache[k]

    def usable_fonts(self, text: str) -> list[FontSpec]:
        out = []
        for f in self.fonts:
            key = (f.path, text)
            ok = self._cover.get(key)
            if ok is None:
                ok = font_covers(f.path, text)
                if len(self._cover) < 200000:
                    self._cover[key] = ok
            if ok:
                out.append(f)
        return out

    def render(self, text: str, spec: FontSpec | None = None, size: int | None = None) -> np.ndarray | None:
        text = normalize_target(text)
        fonts = [spec] if spec else self.usable_fonts(text)
        if not fonts or not text:
            return None
        spec = self.rng.choice(fonts)
        size = size or self.rng.randint(*spec.size_range)
        font = self._font(spec, size)
        bbox = font.getbbox(text, direction="rtl", language="ur")
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= 0 or h <= 0:
            return None
        pad = size // 3
        img = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
        d = ImageDraw.Draw(img)
        d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=255, direction="rtl", language="ur")
        a = np.asarray(img)
        ys, xs = np.nonzero(a > 20)
        if ys.size == 0:
            return None
        return a[max(0, ys.min() - 3): ys.max() + 4, max(0, xs.min() - 3): xs.max() + 4].copy()


class TextSampler:
    """Draws training strings from a corpus (lines, shuffled words, numbers)."""

    def __init__(self, lines: list[str], charset: Charset, seed: int = 0, max_len: int = 70):
        self.rng = random.Random(seed)
        self.charset = charset
        self.lines = [normalize_target(l) for l in lines if l.strip()]
        self.lines = [l for l in self.lines if not charset.unsupported(l)]
        words = []
        for l in self.lines:
            words.extend(l.split())
        self.words = words or ["متن"]
        self.max_len = max_len

    def _number(self) -> str:
        style = self.rng.random()
        n = str(self.rng.randint(0, 2100))
        if style < 0.4:
            n = n.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
        elif style < 0.55:
            n = n.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
        if self.rng.random() < 0.3:
            n = f"({n})"
        return n

    def sample(self) -> str:
        r = self.rng.random()
        if r < 0.12:
            # stand-alone numbers: page numbers, list markers "(۱۷)", years "۱۴۴۲ھ"
            n = self._number()
            if self.rng.random() < 0.2:
                n += self.rng.choice(["ھ", "ء"])
            return n
        if r < 0.40 and self.lines:
            s = self.rng.choice(self.lines)
        else:
            k = self.rng.randint(1, 12)
            parts = []
            for _ in range(k):
                if self.rng.random() < 0.08:
                    parts.append(self._number())
                else:
                    parts.append(self.rng.choice(self.words))
            s = " ".join(parts)
        if len(s) > self.max_len:
            cut = s.rfind(" ", 0, self.max_len)
            s = s[: cut if cut > 10 else self.max_len].strip()
        return s
