"""Single place for brand name, icon and UI language.

Edit ``brand.json`` (next to this file) to rename the product; every other
module, the GUI title, exports metadata and the installer read from here.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PKG_DIR.parent


@lru_cache(maxsize=1)
def brand() -> dict:
    with open(PKG_DIR / "brand.json", encoding="utf-8") as fh:
        data = json.load(fh)
    return data


def app_name(lang: str | None = None) -> str:
    b = brand()
    lang = lang or b.get("ui_language", "ur")
    return b["name_ur"] if lang == "ur" else b["name_en"]


def version() -> str:
    return brand()["version"]
