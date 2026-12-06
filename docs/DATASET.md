# تربیتی ڈیٹا: schema، statuses، اجازت نامے

## JSONL schema (`naqsh/data/schema.py`)
ہر سطر ایک record؛ فائل `DATASET/lines.jsonl`، تصاویر `DATASET/lines/*.png` (ink crop، 0 = کاغذ)۔

لازمی: `id, source_id, page, crop, text, status, language, script, split, license`
اختیاری: `page_image, line_order, bbox, polygon, ref_h, region_kind, has_diacritics, diacritics_checked, transcriber, verified_by, notes`

مکمل مثال (اس کتاب سے، حقیقی record):
```json
{"id": "hajj_p07_l008", "source_id": "hajj", "page": 7, "page_image": "pages/p07.png", "line_order": 8,
 "bbox": [45, 603, 1001, 675], "polygon": [[45, 647], [45, 659], [62, 657], [67, 666], "…"],
 "crop": "lines/hajj_p07_l008.png", "ref_h": 79.0,
 "text": "پر پہنچیں گے تو ایک چکر پورا ہوگا۔ اس طرح آپ کو سات چکر لگانا ہے اور ہر چکر",
 "status": "transcribed", "language": "ur", "script": "nastaliq", "region_kind": "paragraph",
 "has_diacritics": false, "diacritics_checked": false,
 "transcriber": "Claude (AI) from page images; not human-verified", "verified_by": null,
 "license": "user-supplied book; local training/testing only; not redistributed", "split": "train", "notes": ""}
```
(polygon یہاں مختصر کیا گیا ہے؛ مکمل record `datasets/hajj_guide/lines.jsonl` میں ہے۔)

## Statuses
| status | مطلب | تربیت میں |
|---|---|---|
| `verified` | انسان نے اسکین سے ملا کر تصدیق کی | ہاں |
| `transcribed` | متن موجود، انسانی تصدیق باقی | ہاں (رپورٹ میں نشان کے ساتھ) |
| `empty` | polygon میں متن نہیں (نقش، ٹوٹا ہوا نشان) | نہیں |
| `illegible` | متن ہے مگر پڑھا نہیں جا سکتا / خطاطی | نہیں |
| `unmarked` | ابھی نقل نہیں ہوا | نہیں |

## قرآن اور بااعراب عبارت
`has_diacritics` خودکار؛ `diacritics_checked` صرف اس وقت `true` کریں جب کسی نے حرف، حرکات، تشدید اور علامتِ وقف **الگ الگ** اسکین سے ملائی ہوں۔ `dataset validate` ایسی ہر غیر جانچی سطر کی warning دیتا ہے۔

## تقسیم (train/val/test)
* درست طریقہ: **کتاب، ایڈیشن اور scan source** کے اعتبار سے تقسیم؛ ایک صفحے کی فصلیں یا ملتی جلتی مصنوعی سطریں دونوں جانب نہ جائیں۔ `validate` ایک ہی صفحہ دو splits میں ہو تو error دیتا ہے۔
* اس حوالگی میں صرف **ایک** کتاب دستیاب تھی، اس لیے تقسیم **صفحات** کی سطح پر ہے: test = صفحات 6، 10، 14، 18، 21؛ val = 12، 20؛ باقی train۔ اسی کتاب کے ملتے جلتے فقرے (مثلاً تلبیہ صفحہ 6 test اور 9 train میں) دونوں طرف آتے ہیں — اس لیے نتیجہ «اسی کتاب کے نئے صفحات» کا ہے، نئی کتاب کا نہیں۔
* word-mix (الفاظ کی ترکیبِ نو) صرف train صفحات کے الفاظ سے بنتا ہے۔

## اس کتاب کا ڈیٹا (`datasets/hajj_guide`)
* 21 صفحات، 329 سطریں؛ 318 قابلِ تربیت (16,264 حروف)، 3 empty، 8 illegible (بسم اللہ کی خطاطی، سرورق کا بڑا عنوان، فارم والی سطریں)۔
* **نقل Claude (AI) نے صفحات کی تصاویر دیکھ کر کی ہے، کسی انسان نے تصدیق نہیں کی۔** اعراب اور بعض فاصلوں (مثلاً «ہوجائے» / «ہو جائے») میں غلطی ممکن ہے؛ یہ غلطیاں ماپی گئی CER کو بڑھا سکتی ہیں۔
* PDF کی اپنی text layer (InPage کی non-Unicode encoding) نہ ڈیٹا بنانے میں استعمال ہوئی نہ جانچ میں۔
* لائسنس: صارف کی فراہم کردہ کتاب؛ صرف مقامی تربیت/جانچ؛ آگے تقسیم نہ کریں۔

## فونٹس (`fonts/fonts.json`)
مصنوعی سطروں کے لیے صرف درج شدہ فونٹس استعمال ہوتے ہیں، ہر ایک کا لائسنس درج ہے: FreeSerif/FreeMono (GPLv3 + font exception)، DejaVu Sans (Bitstream Vera/DejaVu)۔ ان میں نستعلیق نہیں — اس لیے اس کتاب کے لیے اصل طاقت حقیقی سطروں سے آئی۔ اگر آپ کے پاس قابلِ تقسیم نستعلیق فونٹ ہو (مثلاً Noto Nastaliq Urdu، OFL) تو `fonts.json` میں درج کریں اور `--synth-ratio 0.3 --fonts fonts/fonts.json` سے تربیت دیں۔

## annotation کا طریقہ
1. نئی کتاب، ماڈل کے بغیر: `python scripts/build_book_dataset.py BOOK.pdf datasets/mybook --source-id mybook --license "..."` → سطروں کی تصاویر + `overlays/`؛ پھر `datasets/mybook/transcription.tsv` میں `id<TAB>متن<TAB>status` لکھیں اور `python scripts/apply_transcription.py datasets/mybook --test 5,9 --val 7`۔
2. ماڈل ہو تو: editor میں OCR → تصحیح → «تربیت میں شامل» ✓ → `naqsh harvest --project P --out datasets/my_corrections` (صرف آپ کے منتخب کردہ)۔
