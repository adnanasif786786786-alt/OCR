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
