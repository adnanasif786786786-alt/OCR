"""The static UI assets: translations, wiring, scripts and the rules that hide things.

Every failure checked here is silent in the browser, which is why it is checked here:

* the app is Urdu-first with an English switch, and ``t()`` falls back quietly — a key
  missing from ``en`` shows Urdu to an English reader, and a key missing from both
  shows the raw identifier (``find_count``) to everyone;
* a mistyped element id gives a dead control, or a ``TypeError`` that stops the whole
  script before the page finishes setting itself up;
* ``style.css`` gives buttons a ``display``, which silently defeats ``hidden``.

These read the files as text (Node is used only as a parser), so they need no browser
and run everywhere — the Playwright test in ``test_gui.py`` is skipped on most machines.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "naqsh" / "gui" / "static"
I18N = STATIC / "i18n.js"
PAGES = (("scan.js", "scan.html"), ("app.js", "index.html"))

KEY_LINE = r'^\s{4}([A-Za-z_][A-Za-z0-9_]*):'
KEY_VALUE = r'^\s{4}([A-Za-z_][A-Za-z0-9_]*):\s*"((?:[^"\\]|\\.)*)"'


def _src(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _block(lang: str) -> str:
    m = re.search(r"^  %s: \{$(.*?)^  \},?$" % lang, _src(I18N), re.S | re.M)
    assert m, f"could not find the {lang!r} block in i18n.js"
    return m.group(1)


def _keys(lang: str) -> set[str]:
    keys = set(re.findall(KEY_LINE, _block(lang), re.M))
    assert len(keys) > 150, f"only parsed {len(keys)} {lang} keys — has i18n.js changed shape?"
    return keys


def _values(lang: str) -> dict[str, str]:
    vals = dict(re.findall(KEY_VALUE, _block(lang), re.M))
    assert len(vals) == len(_keys(lang)), "some entries are not plain double-quoted strings"
    return vals


def _used_keys() -> set[str]:
    """Keys named literally in the UI: ``t("key")`` and ``data-i18n[-title|-ph]``."""
    used = set()
    for f in list(STATIC.glob("*.js")) + list(STATIC.glob("*.html")):
        if f.name == "i18n.js":
            continue
        txt = _src(f)
        used |= set(re.findall(r'\bt\(\s*"([A-Za-z_][A-Za-z0-9_]*)"', txt))
        used |= set(re.findall(r'data-i18n(?:-title|-ph)?="([A-Za-z_][A-Za-z0-9_]*)"', txt))
    assert len(used) > 100, f"only found {len(used)} used keys — did the UI move?"
    return used


def test_both_languages_define_exactly_the_same_keys():
    ur, en = _keys("ur"), _keys("en")
    assert not (ur - en), f"missing from English (would silently show Urdu): {sorted(ur - en)}"
    assert not (en - ur), f"missing from Urdu (the default language): {sorted(en - ur)}"


def test_every_key_the_ui_asks_for_is_defined():
    """An undefined key is rendered as its own name, e.g. a button reading 'find_count'."""
    defined = _keys("ur") | _keys("en")
    # keys built at run time from a fixed list are checked separately below
    dynamic = {"kind_"}
    missing = sorted(k for k in _used_keys() - defined if k not in dynamic)
    assert not missing, f"used in the UI but not translated: {missing}"


def test_runtime_built_line_kind_labels_all_exist():
    """``kindLabel`` does t("kind_" + k) for each KIND_KEYS entry."""
    app = _src(STATIC / "app.js")
    m = re.search(r"const KIND_KEYS = \[(.*?)\]", app, re.S)
    assert m, "KIND_KEYS has moved"
    kinds = re.findall(r'"([a-z_]+)"', m.group(1))
    assert len(kinds) >= 5
    for lang in ("ur", "en"):
        defined = _keys(lang)
        for k in kinds:
            assert f"kind_{k}" in defined, f"kind_{k} missing from {lang}"


def test_placeholders_match_between_the_two_languages():
    """``t("scan_conf", 90, 12)`` fills {0} and {1}: a language that drops one loses data."""
    ur, en = _values("ur"), _values("en")
    for k in sorted(set(ur) & set(en)):
        a = set(re.findall(r"\{\d\}", ur[k]))
        b = set(re.findall(r"\{\d\}", en[k]))
        assert a == b, f"{k}: Urdu has {sorted(a)} but English has {sorted(b)}"


def test_no_label_is_blank():
    for lang in ("ur", "en"):
        blank = sorted(k for k, v in _values(lang).items() if not v.strip())
        assert not blank, f"blank {lang} labels: {blank}"


def test_urdu_labels_are_actually_urdu():
    """Guard against an English string pasted into the Urdu block and left there."""
    ur = _values("ur")
    # Deliberately Latin: the language button, keyboard shortcuts, and the export
    # format names ("RTL HTML", "JSON (IDs، polygons)"), which are proper nouns.
    allowed = {"lang_toggle"}
    suspect = []
    for k, v in ur.items():
        if k in allowed or k.startswith(("key_", "sc_", "fmt_")):
            continue
        letters = [c for c in v if c.isalpha()]
        if letters and not any("؀" <= c <= "ۿ" for c in letters):
            suspect.append((k, v))
    assert not suspect, f"Urdu entries with no Urdu/Arabic letters: {suspect}"


@pytest.mark.parametrize("js,html", PAGES)
def test_every_element_the_script_drives_exists(js, html):
    """A typo'd id means a dead control, or a TypeError that stops the whole script."""
    j, h = _src(STATIC / js), _src(STATIC / html)
    ids = set(re.findall(r'\$\("#([A-Za-z0-9_-]+)"\)', j))
    ids |= set(re.findall(r'getElementById\("([A-Za-z0-9_-]+)"\)', j))
    assert len(ids) > 20, f"only found {len(ids)} ids in {js}"
    # an id lives either in the page, or in a panel the script builds itself
    have = set(re.findall(r'id="([A-Za-z0-9_-]+)"', h)) | set(re.findall(r'id="([A-Za-z0-9_-]+)"', j))
    missing = sorted(i for i in ids if i not in have)
    assert not missing, f"{js} drives ids that exist in neither {html} nor its own templates: {missing}"


def test_word_search_ui_is_fully_wired_and_translated():
    """The word-search panel: its controls exist and every message it shows is translated."""
    html, js = _src(STATIC / "scan.html"), _src(STATIC / "scan.js")
    for el in ("findq", "findgo", "findstat", "findlist", "findstrict", "findpart"):
        assert f'id="{el}"' in html, f"#{el} is missing from scan.html"
    assert "/api/find-word" in js
    ur, en = _keys("ur"), _keys("en")
    for k in ("find_count", "find_none", "find_where", "find_conf", "find_joined",
              "find_working", "find_expired", "find_part_note"):
        assert k in ur and k in en, f"{k} is not translated in both languages"


def test_every_engine_has_a_label_in_both_languages():
    from naqsh.ocr.scan import ENGINES
    ur, en = _keys("ur"), _keys("en")
    short = {"own": "own", "tesseract": "tess", "easyocr": "easy"}
    for e in ENGINES:
        k = f"engine_{short[e]}"
        assert k in ur and k in en, f"engine {e!r} has no label ({k})"


# ------------------------------------------------------------------ the scripts
# Node is used only as a JavaScript parser/runner here; the app itself never needs it.
NODE = shutil.which("node") or shutil.which("nodejs")
needs_node = pytest.mark.skipif(not NODE, reason="Node is not installed (JS checks skipped)")


@needs_node
@pytest.mark.parametrize("js", sorted(p.name for p in STATIC.glob("*.js")))
def test_scripts_parse(js):
    """A syntax error in a static script breaks the whole page silently."""
    r = subprocess.run([NODE, "--check", str(STATIC / js)], capture_output=True, text=True)
    assert r.returncode == 0, f"{js} does not parse:\n{r.stderr}"


@needs_node
def test_copy_button_collects_each_matched_line_once_in_order():
    """``hitLines`` feeds the "copy the lines" button: no duplicates, no blanks, in order."""
    src = _src(STATIC / "scan.js")
    m = re.search(r"function hitLines\(j\) \{[\s\S]*?\n\}", src)
    assert m, "hitLines has moved"
    script = m.group(0) + """
const j = { matches: [
  { page: 1, line: 5, line_text: "b2" },
  { page: 0, line: 2, line_text: "a1" },
  { page: 0, line: 2, line_text: "a1" },   // same line matched twice
  { page: 0, line: 9, line_text: "   " },  // blank line_text
  { page: 0, line: 4, line_text: "a2" },
]};
console.log(JSON.stringify([hitLines(j), hitLines(null), hitLines({})]));
"""
    r = subprocess.run([NODE, "-e", script], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    hits, none, empty = json.loads(r.stdout)
    assert hits == ["a1", "a2", "b2"]        # deduped, blank dropped, page/line order
    assert none == [] and empty == []


# ---------------------------------------------------------------------- the CSS
def test_buttons_toggled_with_the_hidden_attribute_are_really_hidden():
    """``style.css`` gives every button a display value.

    An author rule beats the browser's own ``[hidden]{display:none}``, so setting
    ``el.hidden = true`` on a button does nothing unless a rule says so again.
    """
    css = _src(STATIC / "style.css")
    assert re.search(r"(^|\})\s*button\s*\{[^}]*display:", css), \
        "style.css no longer sets display on button — this check can be dropped"
    for _, html in PAGES:
        page = _src(STATIC / html)
        for tag in re.findall(r"<button[^>]*>", page):
            if not re.search(r"\shidden(\s|>|=)", tag):
                continue
            el = re.search(r'id="([A-Za-z0-9_-]+)"', tag)
            assert el, f"a hidden button in {html} has no id, so no rule can target it: {tag}"
            rule = rf"#{el.group(1)}\[hidden\]\s*\{{[^}}]*display:\s*none"
            assert re.search(rule, page) or re.search(rule, css), \
                f"#{el.group(1)} in {html} sets hidden but nothing hides it"
