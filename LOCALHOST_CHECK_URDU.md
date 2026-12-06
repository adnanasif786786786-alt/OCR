# لوکل ہوسٹ پر چلا کر جانچنے کا طریقہ (مکمل اردو گائیڈ)

یہ سافٹ ویئر مکمل طور پر **آف لائن** ہے۔ editor صرف آپ کی اپنی مشین پر `127.0.0.1` (localhost) پر چلتا ہے — انٹرنیٹ پر کچھ نہیں جاتا۔ نیچے قدم بہ قدم طریقہ ہے۔

---

## پہلے سے کیا چاہیے
* **Python 3.11 یا اس سے نیا** (3.13 پر آزمایا گیا)۔ جانچنے کے لیے:
  * Windows: `py --version`
  * Linux/Mac: `python3 --version`
* بس اتنا۔ کوئی اکاؤنٹ، کوئی key، کوئی انٹرنیٹ لازمی نہیں۔

---

## قدم ۱ — zip کھولیں
`naqsh_khwan_ocr_full_v0.1.0.zip` کو کسی فولڈر میں extract کریں، پھر اس فولڈر میں terminal/PowerShell کھولیں:

```
cd naqsh_ocr
```

## قدم ۲ — libraries نصب کریں
ایک بار کے لیے انٹرنیٹ چاہیے (صرف libraries download کرنے کو؛ اس کے بعد سب آف لائن)۔

**Windows**
```
py -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-runtime.txt
```

**Linux / Mac**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-runtime.txt
```

> اگر انٹرنیٹ بالکل نہیں ہے: training kit میں `wheelhouse/` فولڈر رکھ کر
> `pip install --no-index --find-links wheelhouse -r requirements-runtime.txt` چلائیں
> (تفصیل `packaging/collect_deps.ps1` میں)۔

## قدم ۳ — تیز جانچ: ایک صفحہ پہچانیں (localhost کے بغیر)
یہ ثابت کرتا ہے کہ انجن اور ماڈل چل رہے ہیں:

**Windows**
```
py -m naqsh infer datasets\hajj_guide\pages\p14.png --page
```
**Linux / Mac**
```
python3 -m naqsh infer datasets/hajj_guide/pages/p14.png --page
```
اسکرین پر اردو متن آنا چاہیے (عمرہ کا طریقہ والا صفحہ)۔

## قدم ۴ — **localhost پر editor کھولیں** (اصل طریقہ)

```
py -m naqsh gui              ::  Windows
python3 -m naqsh gui         ::  Linux / Mac
```

چلتے ہی ایک لائن آئے گی، مثلاً:
```
Naqsh Khwan OCR editor: http://127.0.0.1:53421/
```
* اگر PySide6 نصب ہو تو ایک desktop کھڑکی خود کھل جائے گی۔
* ورنہ یہی **پتہ (http://127.0.0.1:…) اپنے براؤزر (Edge/Chrome) میں کھولیں**۔

مقررہ port پر چلانا ہو تو:
```
py -m naqsh gui --port 8000
```
پھر براؤزر میں: `http://127.0.0.1:8000/`

### editor میں جانچ کے قدم
1. اوپر **«پروجیکٹ»** → کوئی خالی فولڈر کا راستہ لکھیں (مثلاً `D:\OCR\test` یا `~/ocr-test`) → «کھولیں»۔
2. **«درآمد»** → اپنی PDF/تصویر کا راستہ لکھیں (آزمانے کے لیے zip میں موجود `datasets/hajj_guide/pages/p06.png`، یا پوری کتاب کی PDF) → «درآمد کریں»۔
3. **«OCR شروع»** دبائیں — صفحات پہچانے جائیں گے (progress اوپر دکھتی ہے)۔
4. بائیں **اسکین پر کسی سطر پر کلک کریں** → دائیں اسی سطر کا متن نمایاں ہوگا (اور متن پر کلک کریں تو اسکین پر)۔ کم اعتماد والے حروف پیلے رنگ میں۔
5. متن درست کر کے **Enter**۔ «مشکوک» ٹیب میں کم اعتماد سطریں، «تلاش» (Ctrl+F) سے متن ڈھونڈیں۔
6. **«برآمد»** → TXT / JSON / HTML / Searchable PDF / کتابی HTML۔ فائلیں پروجیکٹ فولڈر کے `exports/` میں بنتی ہیں۔

## قدم ۵ — آف لائن ہونے کی تصدیق
```
py -m naqsh check-offline --selftest        ::  Windows
python3 -m naqsh check-offline --selftest   ::  Linux / Mac
```
نتیجہ: کوئی network کوشش نہیں، کوئی ممنوعہ OCR جزو نہیں، اور ماڈل سے ایک جعلی تصویر پہچان کر `"selftest": "ok"`۔

## قدم ۶ — (اختیاری) خودکار tests چلائیں
```
pip install -r requirements-dev.txt
py -m pytest -q tests        ::  Windows
python3 -m pytest -q tests   ::  Linux / Mac
```
71 tests پاس ہونے چاہئیں۔ (headless-browser والا test تب چلتا ہے جب Chrome نصب ہو؛ ورنہ خود skip ہو جاتا ہے۔)

---

## عام مسائل
| مسئلہ | حل |
|---|---|
| براؤزر خود نہیں کھلا | terminal میں دکھایا گیا `http://127.0.0.1:…` خود براؤزر میں paste کریں |
| «ماڈل موجود نہیں» کا پیغام | `--model models\default` دیں، یا editor کے training/import اسکرین سے `models/default` فولڈر درآمد کریں |
| اردو/نستعلیق فونٹ ٹھیک نہیں دکھتا | براؤزر سسٹم فونٹ استعمال کرتا ہے؛ "Jameel Noori Nastaleeq" یا "Noto Nastaliq Urdu" نصب ہو تو بہتر دکھے گا (OCR کی درستی پر اثر نہیں) |
| port پہلے سے مصروف | `--port 8000` (یا کوئی اور نمبر) دیں |
| «بند» کرنا ہو | editor میں «بند» بٹن، یا terminal میں Ctrl+C۔ سارا کام DB میں محفوظ رہتا ہے |

> نوٹ: نتائج اور باقی تفصیل `docs/TEST_REPORT.md` میں؛ مکمل commands `README.md` میں۔
