"""Generate the acceptance fixture page (two columns, verse, footnote,
in-text reference, harakat contrast) with real shaping (Raqm/HarfBuzz).

    python tests/fixtures/make_acceptance.py  → acceptance_page.png + acceptance_truth.json
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
FONT_B = "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"

W, H = 1700, 2300
M = 110          # outer margin
GUTTER = 90

HEADER = ("کتاب الاختبار", "۱۲")
HEADING = "باب اول: آزمائشی صفحہ"
COL_R = [
    "یہ دائیں کالم کی پہلی سطر ہے",
    "اردو متن دائیں سے بائیں پڑھا جاتا ہے",
    "حوالہ: جلد ۲ (ص ۱۲۳)، باب 4 دیکھیں",
    "اس صفحے پر ایک شعر بھی ہے(۱)",
    "اور نیچے ایک حاشیہ موجود ہے",
]
COL_L = [
    "یہ بائیں کالم کی پہلی سطر ہے",
    "عربی اعراب کا فرق: عَلِمَ / عُلِمَ",
    "پہلا جاننا ہے اور دوسرا جانا گیا",
    "سن 2022ء میں یہ نسخہ تیار ہوا",
    "دونوں کالم الگ ترتیب رکھتے ہیں",
]
VERSE = ("دل سے جو بات نکلتی ہے اثر رکھتی ہے", "پر نہیں طاقت پرواز مگر رکھتی ہے")
FOOTNOTE = ["(۱) یہ حاشیہ کی آزمائشی عبارت ہے۔"]


def draw_rtl(d, font, text, right_x, y):
    bbox = font.getbbox(text, direction="rtl", language="ur")
    w = bbox[2] - bbox[0]
    d.text((right_x - w - bbox[0], y), text, font=font, fill=(20, 20, 20), direction="rtl", language="ur")
    return [right_x - w, y + bbox[1], right_x, y + bbox[3]]


def main():
    img = Image.new("RGB", (W, H), (250, 248, 240))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 44, layout_engine=ImageFont.Layout.RAQM)
    fb = ImageFont.truetype(FONT_B, 58, layout_engine=ImageFont.Layout.RAQM)
    fs = ImageFont.truetype(FONT, 34, layout_engine=ImageFont.Layout.RAQM)
    truth = []
    y = 70
    truth.append({"kind": "running_header", "text": HEADER[0], "bbox": draw_rtl(d, f, HEADER[0], W - M, y)})
    truth.append({"kind": "page_number", "text": HEADER[1], "bbox": draw_rtl(d, f, HEADER[1], M + 60, y)})
    d.rectangle([M, 160, W - M, 165], fill=(30, 30, 30))
    y = 230
    hb = fb.getbbox(HEADING, direction="rtl", language="ur")
    truth.append({"kind": "heading", "text": HEADING, "bbox": draw_rtl(d, fb, HEADING, (W + (hb[2] - hb[0])) // 2, y)})
    y0 = 380
    colw = (W - 2 * M - GUTTER) // 2
    for k, t in enumerate(COL_R):
        truth.append({"kind": "paragraph", "column": "right", "text": t,
                      "bbox": draw_rtl(d, f, t, W - M, y0 + k * 95)})
    for k, t in enumerate(COL_L):
        truth.append({"kind": "paragraph", "column": "left", "text": t,
                      "bbox": draw_rtl(d, f, t, M + colw, y0 + k * 95)})
    yv = y0 + 5 * 95 + 120
    r1 = draw_rtl(d, f, VERSE[0], W - M - 40, yv)
    r2 = draw_rtl(d, f, VERSE[1], W // 2 - 60, yv)
    truth.append({"kind": "verse", "text": VERSE[0], "bbox": r1})
    truth.append({"kind": "verse", "text": VERSE[1], "bbox": r2})
    yf = H - 330
    d.rectangle([W - M - 520, yf, W - M, yf + 4], fill=(30, 30, 30))
    for k, t in enumerate(FOOTNOTE):
        truth.append({"kind": "footnote", "text": t, "bbox": draw_rtl(d, fs, t, W - M, yf + 40 + k * 70)})
    img.save(HERE / "acceptance_page.png", dpi=(300, 300))
    (HERE / "acceptance_truth.json").write_text(json.dumps({"lines": truth}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", HERE / "acceptance_page.png")


if __name__ == "__main__":
    main()
