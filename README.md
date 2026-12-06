# نقش خوان OCR — آف لائن اردو و عربی OCR

اپنا شناختی ماڈل (random initialization سے تربیت یافتہ، CNN + BiLSTM + CTC)، اپنا segmentation، اپنا ڈیٹا۔
کوئی Tesseract/EasyOCR/PaddleOCR/Kraken/OCRmyPDF، کوئی تیار OCR weight، کوئی API key، اکاؤنٹ، telemetry یا download نہیں۔
برانڈ کا نام، آئیکن اور UI زبان ایک جگہ سے بدلیں: `naqsh/brand.json`۔

> **حیثیت:** انجن، تربیت، جانچ، editor اور برآمدات اس Linux ماحول میں چلا کر آزمائے گئے ہیں۔
> Windows installer، PyInstaller build اور صاف Windows مشین پر offline تنصیب **غیر آزمودہ** ہیں (یہاں Windows دستیاب نہیں تھا) — scripts موجود ہیں: `packaging/`۔
> **HAJJ_GUIDE پر نتیجہ** (5 test صفحات جو ماڈل نے کبھی نہیں دیکھے، 77 سطریں): CER **5.6%** (یعنی ~94.4% حروف درست)،
> اردو نستعلیق متن 4.95%، بااعراب عربی 13%؛ صفحہ کی سطح پر 5.6%، کوئی سطر نہیں چھوٹی، ترتیب کی کوئی غلطی نہیں۔
> یہ اسی کتاب کے نئے صفحات کا نتیجہ ہے، کسی نئی کتاب کا نہیں؛ اور حوالہ نقل AI نے کی ہے، انسانی تصدیق باقی ہے۔
> نتائج کی تفصیل: [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md)۔

## سب سے آسان: double-click (تصویر سے متن)
کچھ ٹائپ کیے بغیر چلانے کے لیے **`START_WINDOWS.bat`** کو double-click کریں (Linux: `start_linux.sh`، Mac: `start_mac.command`)۔
یہ خود براؤزر میں **سکینر** کھول دیتا ہے: تصویر/PDF ڈالیں → **متن نکالیں** → کاپی یا .txt۔
پہلی بار Python/libraries سیٹ ہوتی ہیں (انٹرنیٹ)؛ اگلی بار سیدھا، آف لائن۔
**موبائل سے:** لانچر «موبائل URL» بھی دکھاتا ہے (مثلاً `http://192.168.x.x:8700/scan.html`) — فون اسی Wi-Fi پر وہی کھولے۔
مکمل تصحیح/برآمد کے لیے سکینر صفحے پر «مکمل ایڈیٹر» کا لنک ہے۔ تفصیل: `PEHLE_YE_PARHEN.txt`۔

## فوری آغاز (Windows، installer سے)
1. `NaqshKhwanOCR-Setup-0.1.0.exe` چلائیں (Python کی ضرورت نہیں، network کی ضرورت نہیں)۔
2. Start menu سے **Naqsh Khwan OCR** کھولیں → «پروجیکٹ» → فولڈر → «درآمد» → اپنی PDF/تصویر → «OCR شروع»۔
3. اسکین پر سطر پر کلک کریں: متن والی سطر کھل جائے گی (اور الٹا بھی)۔ تصحیح کر کے Enter۔
4. «برآمد» → TXT / JSON / HTML / Searchable PDF / کتابی HTML۔

## ماڈل (`models/`) — git clone کے بعد پہلا قدم

`models/` فولڈر **repo میں شامل نہیں** (`.gitignore` میں ہے): یہ 356 MB ہے اور اس کا بڑا حصہ (285 MB) اختیاری
موازنہ انجنوں کے تیار weights ہیں۔ installer سے چلانے والوں کو اس سے کوئی سروکار نہیں — ماڈل اس میں شامل ہے۔
**clone سے چلانے والوں کو صرف ایک چیز درکار ہے: `models/default`۔** باقی سب اختیاری ہے۔

### 1. `models/default` — ایپ کا اپنا ماڈل (لازمی، ~4.5 MB)

`naqsh-ur-ar-panj-v4`: 574,315 parameters، CNN + BiLSTM + CTC، random initialization سے اسی پروجیکٹ کے NumPy
کوڈ نے تربیت دی — کوئی تیار OCR weight نہیں۔ فولڈر میں چار فائلیں ہوتی ہیں: `model.onnx`، `model.json`،
`weights.npz`، `meta.json`۔

تین میں سے کوئی ایک طریقہ:

**(a) installer یا training kit سے نقل کریں** — سب سے آسان۔ `NaqshKhwanOCR-Setup-0.1.0.exe` یا
`NaqshKhwan-TrainingKit.zip` آپ کے پاس ہو تو اس میں `models/default/` موجود ہے؛ پورا فولڈر سیدھا یہاں رکھ دیں۔

**(b) Release سے** — جب release شائع ہو تو ماڈل اس کے ساتھ منسلک ہوگا:
<https://github.com/adnanasif786786786-alt/OCR/releases>

**(c) خود تربیت دیں** — `datasets/` بھی repo میں نہیں (اس کتاب کا ڈیٹا دوبارہ تقسیم نہیں کیا جا سکتا، دیکھیں
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md))، تو یہ راستہ **اپنے ڈیٹا** کے ساتھ ہے:
```bat
python -m naqsh dataset datasets\my_data
python -m naqsh train runs\my_model --dataset datasets\my_data --steps 4000
python -m naqsh export-model runs\my_model --out models\default --dataset datasets\my_data
```
ڈیٹا کی ساخت اور تربیت: [`docs/DATASET.md`](docs/DATASET.md) · [`docs/TRAINING.md`](docs/TRAINING.md)۔

ماڈل کہیں اور رکھنا ہو تو راستہ بتا دیں — `NAQSH_MODEL_DIR`، یا command میں `--model <folder>`:
```bat
set NAQSH_MODEL_DIR=D:\naqsh_models\default
python -m naqsh infer page.png --page
```
ماڈل موجود نہ ہو تو editor پہلی بار کھلنے پر training/import اسکرین دکھاتا ہے۔

### 2. اختیاری انجن (موازنہ اور فی‑لفظ box کے لیے)

ایپ کو ان میں سے کسی کی ضرورت **نہیں**۔ `naqsh.offline` انہیں طے شدہ طور پر روکتا ہے، اور
`naqsh check-offline` ہر opt-in جزو کی کھل کر اطلاع دیتا ہے۔ اس مشین پر کیا موجود ہے: `naqsh engines`۔

| فولڈر | کیا ہے | کہاں سے آتا ہے |
|---|---|---|
| `models/tesseract/tessdata/urd.traineddata` | فی لفظ box + اعتماد (جو اپنا ماڈل نہیں دیتا) | Tesseract پروجیکٹ کا اپنا Urdu ماڈل — **float LSTM**، یعنی `tessdata_best` سے (نہ کہ `tessdata_fast`): <https://github.com/tesseract-ocr/tessdata_best>۔ پروگرام الگ انسٹال ہوتا ہے: <https://github.com/tesseract-ocr/tesseract> |
| `models/tesseract/tessdata/urd_nast.traineddata` | نستعلیق پر fine-tuned (`urd` کی derivative) | **مقامی طور پر بنتا ہے**، download نہیں: `python scripts/tess_finetune.py all` |
| `models/easyocr/` (~285 MB) | `craft_mlt_25k.pth`، `arabic.pth` | EasyOCR پہلی بار خود download کرتا ہے (الگ venv، `.venv_ocr313`)؛ فولڈر پہلے سے موجود ہو تو offline پڑھ لیتا ہے |
| `models/rapidocr/` | `arabic_PP-OCRv5_rec_mobile.onnx` + dict | صرف `scripts/bench_engines.py` کے موازنے کے لیے؛ ایپ اسے کبھی import نہیں کرتی |

Tesseract یا EasyOCR چلانا صریح انتخاب ہے — خودبخود کچھ نہیں ہوتا:
```bat
naqsh find-word "نماز" page.png --engine tesseract
```
یا `NAQSH_ALLOW_TESSERACT=1`؛ زبان `NAQSH_TESSERACT_LANG` سے، پروگرام کا راستہ `NAQSH_TESSERACT` سے۔
لائسنس، حوالہ اور یہ کہ کون سا ماڈل کس سے بنا: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) ·
[`docs/TESSERACT.md`](docs/TESSERACT.md) · انجنوں کا موازنہ: [`docs/OCR_ENGINE.md`](docs/OCR_ENGINE.md)۔

### 3. تربیتی تاریخ (نقل کرنے کی ضرورت نہیں)

`models/versions/`، `models/candidate_*`، `models/default_before_*`، `models/alternatives/` اور
`models/overfit_demo/` صرف مقامی snapshots ہیں — ریکارڈ کہ کس تبدیلی سے CER کتنا بدلا۔ ایپ چلانے کے لیے ان کی
ضرورت نہیں۔ نتائج: [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md)۔

## commands (installer کے بعد `naqsh.exe`؛ سورس سے `python -m naqsh`)

### پہلی تصویر
```bat
naqsh infer line.png --out line.txt
naqsh infer page.png --page --out page.txt
```

### ایک لفظ تلاش کریں (تصویر یا PDF میں)
```bat
naqsh find-word page.jpg --word نماز
naqsh find-word book.pdf --word نماز --context
naqsh find-word book.pdf --word نماز --highlight boxed/
naqsh engines                  :: کون سا engine اس مشین پر چل سکتا ہے
```
ہر مماثلت کے ساتھ صفحہ، سطر، صفحے پر خانہ (box) اور engine کا اعتماد (confidence) آتا ہے۔
`نماز` اور `نما ز` ایک ہی لفظ گنے جاتے ہیں؛ اعراب، تطویل اور ی/ي ک/ك ہ/ه کا فرق نظر انداز
ہوتا ہے؛ مگر `نمازی` کے اندر `نماز` نہیں گنا جاتا۔ تفصیل: [`docs/WORD_SEARCH.md`](docs/WORD_SEARCH.md)

### پہلی پوری کتاب
```bat
naqsh ocr "D:\Books\HAJJ_GUIDE.pdf" --project "D:\OCR\HajjGuide.naqsh"
naqsh export --project "D:\OCR\HajjGuide.naqsh" --format txt  --out "D:\OCR\hajj.txt"
naqsh export --project "D:\OCR\HajjGuide.naqsh" --format pdf  --out "D:\OCR\hajj_searchable.pdf"
naqsh export --project "D:\OCR\HajjGuide.naqsh" --format html --out "D:\OCR\hajj.html"
naqsh export --project "D:\OCR\HajjGuide.naqsh" --format book-html --chapters chapters.json --preview
naqsh scan                     :: صرف تصویر سے متن (آسان)
naqsh gui --project "D:\OCR\HajjGuide.naqsh"
```
کام درمیان میں روکنا: Ctrl+C (یا editor میں «روکیں»)۔ دوبارہ وہی command چلائیں تو باقی صفحات سے جاری ہوگا؛ مکمل صفحات دوبارہ نہیں بنتے، دستی تصحیح برقرار رہتی ہے۔

### تربیت (training kit)
```bat
python -m naqsh dataset datasets\hajj_guide
python -m naqsh train runs\my_model --dataset datasets\hajj_guide --steps 4000
:: رُک جائے یا بند ہو جائے تو یہی command دوبارہ — آخری checkpoint سے جاری (resume):
python -m naqsh train runs\my_model
python -m naqsh export-model runs\my_model --out models\default --dataset datasets\hajj_guide
python -m naqsh evaluate --model models\default --dataset datasets\hajj_guide --source HAJJ_GUIDE.pdf --calibrate --report report.json
```
اپنی تصحیحات سے نیا ڈیٹا (صرف وہ سطریں جن پر «تربیت میں شامل» ✓ ہو):
```bat
python -m naqsh harvest --project "D:\OCR\HajjGuide.naqsh" --out datasets\my_corrections
```

### offline دوبارہ تنصیب (نئی مشین، network بند)
```powershell
# user app:
.\NaqshKhwanOCR-Setup-0.1.0.exe /SILENT
# training kit: zip کھولیں، پھر
.\packaging\install_training_kit.ps1
# جانچ: کوئی ممنوعہ OCR جزو یا network کوشش نہیں
naqsh check-offline --strict --selftest
```

### build (build مشین پر)
```powershell
.\packaging\collect_deps.ps1     # صرف ایک بار، internet کے ساتھ: wheelhouse + hashes + Python installer
.\packaging\build_windows.ps1    # اس کے بعد بغیر internet: tests → PyInstaller → check-offline → Inno Setup → training kit
```

## نیا editor UI (0.1.0)
* صاف کارڈ نما سطریں: نمبر، اعتماد کی پٹی (سبز/پیلا/سرخ)، اصل پیش گوئی، اور عمل کے بٹن۔
* **تاریک/روشن موڈ**، اردو متن کا سائز سلائیڈر، اور «؟» میں شارٹ کٹ کی مدد۔
* **اگلی مشکوک سطر** پر چھلانگ (Tab) — کم اعتماد سطریں تیزی سے درست کریں؛ «مشکوک فلٹر» سے صرف وہی دکھیں۔
* OCR کے دوران لائیو **پیش رفت پٹی** اور صفحہ شمار؛ غلطی/کامیابی کے لیے toast پیغام (پرانے alert کی جگہ)۔
* پہلی بار کھلنے پر خوش آمدید اسکرین؛ ماڈل نہ ہو تو training/import اسکرین۔
* «تربیت میں شامل» (★) اب تاریخ آلودہ نہیں کرتا؛ پہلی تصحیح کا undo سطر کو مکمل پیش گوئی پر واپس لاتا ہے۔

![editor](docs/screenshot_editor.png)

## حوالگی کی فہرستیں
**User installer** (`NaqshKhwanOCR-Setup-*.exe`): `naqsh-gui.exe`، `naqsh.exe`، `models/default/model.onnx` + `model.json`، docs، third-party notices۔

**Developer/Training kit** (`NaqshKhwan-TrainingKit.zip`): پورا source (`naqsh/`)، `scripts/`، `tests/` + fixtures، `datasets/` (schema، اس کتاب کا ڈیٹا)، `fonts/fonts.json`، `wheelhouse/` + `requirements-all.lock` (hashes)، Python installer، `packaging/`، docs۔

## ڈھانچہ
```
naqsh/text      charset (token inventory)، normalization، bidi (RTL sweep ↔ منطقی)
naqsh/imaging   PDF/PNG/JPEG/TIFF درآمد، ink map، preprocessing (undo + inverse mapping)
naqsh/layout    blocks → کالم → سطریں (نستعلیق کے لیے component-based)، دستی ترمیم
naqsh/model     NumPy CRNN+CTC (اپنا)، training/resume، ONNX writer، runtime، packaging
naqsh/data      dataset schema، augmentation، مصنوعی سطریں (HarfBuzz)، word-mix
naqsh/project   SQLite منصوبہ، کتابی قطار (pause/resume/disk-full)، harvest
naqsh/export    TXT، JSON، RTL HTML، کتابی HTML، searchable PDF
naqsh/gui       مقامی editor (loopback server + RTL UI)
naqsh/eval      CER/WER/اعراب کے بغیر CER، line اور page سطح کی جانچ، calibration
```
مزید: [`docs/WORD_SEARCH.md`](docs/WORD_SEARCH.md) · [`docs/OCR_ENGINE.md`](docs/OCR_ENGINE.md) · [`docs/TESSERACT.md`](docs/TESSERACT.md) · [`docs/TOOLKIT.md`](docs/TOOLKIT.md) · [`docs/UNICODE_POLICY.md`](docs/UNICODE_POLICY.md) · [`docs/DATASET.md`](docs/DATASET.md) · [`docs/TRAINING.md`](docs/TRAINING.md) · [`docs/IMPROVEMENT_GUIDE_URDU.md`](docs/IMPROVEMENT_GUIDE_URDU.md) · [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md)
