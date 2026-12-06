"""TXT, JSON, RTL HTML and "book HTML" exports.

Input everywhere is a list of page dicts::

    {"page_id": 3, "label": "book.pdf #3", "width": .., "height": ..,
     "lines": [{"id": "l004", "order": 4, "kind": "paragraph", "text": "...",
                "prediction": "...", "corrected": bool, "polygon": [...], "bbox": [...],
                "conf": 0.93, "char_conf": [...], "low_conf_chars": [...]}]}

Nothing here modifies a project; exclusions only affect the exported copy.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass, field

from ..brand import app_name, version
from ..text.charset import DIACRITICS

HEADER_KINDS = ("running_header", "running_footer", "page_number")

# ------------------------------------------------------------------ helpers

_URDU_ONLY = set("ٹڈڑںھہےۓۂۃیکگپچژ")
_ARABIC_ONLY = set("ةيكىٱ")
_NUM_RE = re.compile(r"^[\d٠-٩۰-۹]+$")


def is_page_number(text: str) -> bool:
    return bool(_NUM_RE.match(text.strip()))


def word_lang(w: str) -> str | None:
    """'ar', 'ur' or None (undecided) for one whitespace-separated word."""
    harakat = sum(1 for c in w if c in DIACRITICS)
    if harakat >= 2:
        return "ar"
    if any(c in _URDU_ONLY for c in w):
        return "ur"
    if any(c in _ARABIC_ONLY for c in w) or harakat >= 1:
        return "ar"
    return None


def lang_spans(text: str) -> list[tuple[str, str]]:
    """Split a line into (lang, chunk) spans at word boundaries.

    Undecided words take the language of the preceding word, so an Arabic
    quotation stays together, while a following Urdu reference such as
    "(سورہ بقرہ)" starts a new Urdu span and never inherits the Arabic font.
    """
    words = text.split(" ")
    langs = [word_lang(w) for w in words]
    cur = "ur"
    for i, l in enumerate(langs):
        if l is None:
            nxt = next((x for x in langs[i + 1:] if x), cur)
            langs[i] = cur if cur == nxt else cur
        cur = langs[i]
    spans: list[tuple[str, str]] = []
    for w, l in zip(words, langs):
        if spans and spans[-1][0] == l:
            spans[-1] = (l, spans[-1][1] + " " + w)
        else:
            spans.append((l, w))
    return spans


def line_html(text: str) -> str:
    out = []
    for i, (lang, chunk) in enumerate(lang_spans(text)):
        sep = " " if i else ""
        esc = html.escape(chunk, quote=True)
        out.append(sep + (f'<span class="ar" lang="ar">{esc}</span>' if lang == "ar" else esc))
    return "".join(out)


# ------------------------------------------------------------------ TXT / JSON

EMPTY_PAGE_MARK = "[no text was read from this page]"


def to_txt(pages: list[dict], page_breaks: bool = True, include_headers: bool = True,
           mark_empty: bool = False) -> str:
    """Plain text, one page per form-feed-separated chunk.

    ``mark_empty`` writes :data:`EMPTY_PAGE_MARK` where a page produced no text, so a
    page that could not be read is not mistaken for a page with nothing printed on it.
    It is off by default: nothing that is not in the document is added to the text
    unless the caller asks for it.
    """
    chunks = []
    for p in pages:
        ls = [l["text"] for l in sorted(p["lines"], key=lambda l: l["order"])
              if include_headers or l["kind"] not in HEADER_KINDS]
        if mark_empty and not [x for x in ls if x.strip()]:
            ls = [EMPTY_PAGE_MARK]
        chunks.append("\n".join(ls))
    return ("\n\f\n" if page_breaks else "\n").join(chunks) + "\n"


def to_json(pages: list[dict], meta: dict | None = None) -> str:
    doc = {"producer": f"{app_name('en')} {version()}", "meta": meta or {}, "pages": []}
    for p in pages:
        doc["pages"].append({
            "page_id": p.get("page_id"), "label": p.get("label"), "width": p.get("width"), "height": p.get("height"),
            "lines": [{
                "id": f"p{p.get('page_id')}_{l['id']}", "line_id": l["id"], "order": l["order"], "kind": l["kind"],
                "text": l["text"], "prediction": l.get("prediction", l["text"]), "corrected": l.get("corrected", False),
                "confidence": l.get("conf"), "suspicious": l.get("suspicious", False),
                "polygon": l["polygon"], "bbox": l["bbox"],
            } for l in sorted(p["lines"], key=lambda l: l["order"])]})
    return json.dumps(doc, ensure_ascii=False, indent=1)


CSS = """
body{direction:rtl;font-family:"Jameel Noori Nastaleeq","Noto Nastaliq Urdu","Urdu Typesetting","Alvi Nastaleeq",serif;
font-size:20px;line-height:2.1;max-width:46em;margin:2em auto;padding:0 1em;color:#111;background:#fff}
.ar{font-family:"Traditional Arabic","Amiri","Scheherazade New","Noto Naskh Arabic",serif;font-size:1.05em}
.page{border-top:1px solid #ccc;margin-top:1.5em;padding-top:.5em}
.page>h6{color:#888;font:12px sans-serif;direction:ltr;text-align:left}
.line.heading{font-weight:bold;font-size:1.3em;text-align:center}
.line.verse{text-align:center}
.line.running_header,.line.page_number{color:#999;font-size:.8em}
.low{background:#ffe08a}
"""


def to_html(pages: list[dict], title: str = "", mark_suspicious: bool = False) -> str:
    title = html.escape(title or app_name())
    body = []
    for p in pages:
        body.append(f'<section class="page" id="page_{p.get("page_id")}"><h6>{html.escape(str(p.get("label", "")))}</h6>')
        for l in sorted(p["lines"], key=lambda l: l["order"]):
            cls = f'line {l["kind"]}' + (" low" if mark_suspicious and l.get("suspicious") and not l.get("corrected") else "")
            body.append(f'<div class="{cls}" id="p{p.get("page_id")}_{l["id"]}">{line_html(l["text"])}</div>')
        body.append("</section>")
    return (f'<!DOCTYPE html>\n<html lang="ur" dir="rtl"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")


# ------------------------------------------------------------------ book HTML

@dataclass
class BookOptions:
    exclude_footnotes: bool = True
    exclude_toc_pages: list = field(default_factory=list)   # page ids of the front table of contents
    exclude_page_numbers: bool = True
    exclude_running_headers: bool = True
    chapters: list = field(default_factory=list)            # [{"title", "page_id", "line_id"}] approved
    qa_labels: tuple = ("سوال", "جواب", "س", "ج")
    chapter_class: str = "c4"


_FOOTNOTE_MARK = re.compile(r"[\(\[]\s*[\d۰-۹٠-٩]{1,3}\s*[\)\]]|[¹²³⁰-⁹]+")
_ENDS_SENTENCE = ("۔", ".", "؟", "?", "!", ":", "؛")


def book_items(pages: list[dict], opt: BookOptions) -> tuple[list[dict], list[dict]]:
    """Flatten pages into ordered items and the list of excluded items (preview)."""
    items, excluded = [], []
    chap_keys = {(c["page_id"], c["line_id"]): c for c in opt.chapters}
    for p in pages:
        pid = p.get("page_id")
        for l in sorted(p["lines"], key=lambda l: l["order"]):
            kind, text = l["kind"], l["text"]
            reason = None
            if pid in opt.exclude_toc_pages:
                reason = "table of contents"
            elif kind in ("running_header", "running_footer") and opt.exclude_running_headers and not is_page_number(text):
                reason = "running header"
            elif (kind == "page_number" or (kind in HEADER_KINDS and is_page_number(text))) and opt.exclude_page_numbers:
                reason = "page number"
            elif kind == "footnote" and opt.exclude_footnotes:
                reason = "footnote"
            if reason:
                excluded.append({"page_id": pid, "line_id": l["id"], "reason": reason, "text": text})
                continue
            if opt.exclude_footnotes and kind != "footnote":
                stripped = _FOOTNOTE_MARK.sub("", text) if _has_footnotes(p) else text
                if stripped != text:
                    excluded.append({"page_id": pid, "line_id": l["id"], "reason": "footnote marker",
                                     "text": text, "after": stripped})
                    text = stripped
            it = {"page_id": pid, "line_id": l["id"], "kind": kind, "text": text.strip(),
                  "bbox": l.get("bbox"), "chapter": chap_keys.get((pid, l["id"]))}
            items.append(it)
    return items, excluded


def _has_footnotes(page: dict) -> bool:
    return any(l["kind"] == "footnote" for l in page["lines"])


def to_book_html(pages: list[dict], opt: BookOptions | None = None, title: str = "") -> tuple[str, list[dict]]:
    """Returns (html, excluded_preview)."""
    opt = opt or BookOptions()
    items, excluded = book_items(pages, opt)
    widths = [it["bbox"][2] - it["bbox"][0] for it in items if it["kind"] == "paragraph" and it.get("bbox")]
    full = sorted(widths)[int(len(widths) * 0.9)] if widths else 0
    out: list[str] = []
    para: list[str] = []
    chap_no = 0

    def flush():
        if para:
            out.append("<p>" + _qa(" ".join(para), opt) + "</p>")
            para.clear()

    for it in items:
        t = it["text"]
        if not t:
            continue
        if it["chapter"]:
            flush()
            title = it["chapter"].get("title") or t      # the approved title wins over raw OCR text
            ct = html.escape(title)
            out.append(f'<h1><a id="chapter_{chap_no}" class="{opt.chapter_class}" style="display: none;" '
                       f'href="#">{ct}</a>{line_html(title)}</h1>')
            chap_no += 1
            continue
        if it["kind"] == "heading":
            flush()
            out.append(f"<h2>{line_html(t)}</h2>")
            continue
        if it["kind"] == "verse":
            flush()
            misras = [m for m in re.split(r"\s{3,}|\t", t) if m.strip()] or [t]
            out.append('<div class="verse">' + "".join(f'<span class="misra">{line_html(m.strip())}</span>'
                                                     for m in misras) + "</div>")
            continue
        para.append(t)
        short = full and it.get("bbox") and (it["bbox"][2] - it["bbox"][0]) < 0.82 * full
        if t.endswith(_ENDS_SENTENCE) and short:
            flush()
    flush()
    css = CSS + ".verse{text-align:center;margin:.6em 0}.misra{display:inline-block;min-width:40%;padding:0 1em}"
    doc = (f'<!DOCTYPE html>\n<html lang="ur" dir="rtl"><head><meta charset="utf-8"><title>'
           f"{html.escape(title or app_name())}</title><style>{css}</style></head><body>\n"
           + "\n".join(out) + "\n</body></html>\n")
    return doc, excluded


def _qa(text: str, opt: BookOptions) -> str:
    for lab in opt.qa_labels:
        for sep in (":", "：", "؛"):
            pre = lab + sep
            if text.startswith(pre):
                return f"<strong>{html.escape(pre)}</strong>" + line_html(text[len(pre):])
    return line_html(text)
