# A to Z ٹول کِٹ — اجزا، ورژن، کام، لائسنس، تقسیم

صرف وہی dependencies درج ہیں جو کوڈ واقعی import کرتا ہے (`grep -r "^import\|^from" naqsh` سے تصدیق شدہ)۔ ورژن وہی ہیں جن پر یہ build آزمایا گیا۔

| جزو | ورژن (آزمودہ) | کام | لائسنس | تقسیم |
|---|---|---|---|---|
| Python | 3.13 | پوری pipeline، CLI | PSF | user installer میں PyInstaller کے اندر؛ training kit میں python.org installer |
| pathlib, argparse, logging, sqlite3, json, http.server, threading, hashlib | stdlib | فائلیں، CLI، منصوبہ DB (WAL + transactions)، قطار، مقامی editor server | PSF | ساتھ |
| NumPy | 2.5.3 | **اپنا neural network** (CNN + BiLSTM + CTC، forward/backward، Adam)، تصویری حساب | BSD-3 | wheel |
| OpenCV (opencv-python-headless) | 5.0.0.93 | ink map، connected components، morphology، rotation/deskew/dewarp، resize | Apache-2.0 | wheel |
| Pillow | 12.3.0 (Raqm 0.10.5، HarfBuzz 14.2.1، FriBiDi 1.0.13، FreeType 2.14.3) | تصاویر/TIFF، **مصنوعی سطروں کی shaping** (HarfBuzz + FriBiDi بذریعہ Raqm) | MIT-CMU (HPND) + اندرونی libs کے اپنے لائسنس | wheel |
| pypdfium2 | 5.14.0 (PDFium 156) | PDF صفحات کی rasterization، پرانی text layer کی *صرف رپورٹ*، searchable PDF کی جانچ | Apache-2.0 / BSD-3 | wheel |
| pikepdf | 10.16.0 (qpdf) | searchable PDF: صفحات، تصویر، invisible text layer، اصل PDF صفحہ برقرار رکھنا | MPL-2.0 | wheel |
| fontTools | 4.67.0 | glyph-less embedded فونٹ؛ فونٹ coverage جانچ | MIT | wheel |
| ONNX Runtime (CPU) | 1.29.0 | مقامی inference؛ ماڈل `model.onnx` | MIT | wheel |
| (اپنا) ONNX writer | — | `naqsh/model/onnx_export.py`: protobuf خود لکھتا ہے، `onnx` package کی ضرورت نہیں | منصوبے کا | ساتھ |
| pytest | 9.1.1 | جانچ | MIT | صرف dev/training kit |
| Playwright + Chrome | 1.63.0 | editor کی headless browser جانچ (اختیاری) | Apache-2.0 | صرف dev |
| PyInstaller | build مشین پر pin کریں | standalone Windows build | GPL-2.0 + bootloader exception | صرف build |
| Inno Setup | 6.x | offline installer | Inno Setup License | صرف build |
| PySide6 (QtWebEngine) | اختیاری | editor کی desktop کھڑکی؛ نہ ہو تو system browser | LGPL-3.0 | اختیاری — **غیر آزمودہ** |

## مطلوبہ فہرست سے جان بوجھ کر فرق

* **PyTorch استعمال نہیں ہوا۔** اس ترقیاتی ماحول میں PyTorch نصب نہیں تھا اور network بند تھا، اس لیے recognizer کی تربیت کا انجن NumPy میں خود لکھا گیا (`naqsh/model/nn.py`)، جس کی ہر layer کی gradient عددی طور پر جانچی گئی ہے (`tests/test_nn.py`، CTC کا brute-force موازنہ بھی)۔ فائدہ: training kit ہلکا ہے (PyTorch کے ~2 GB کے بجائے چند MB)۔ نقصان: GPU تربیت ابھی ممکن نہیں؛ CPU پر ~0.85 s فی batch (12 سطریں)۔ مستقبل میں یہی architecture PyTorch میں لکھ کر وزن `weights.npz` میں تبدیل کیے جا سکتے ہیں۔
* **PyTorch ↔ ONNX کے بجائے NumPy ↔ ONNX Runtime کا تقابل** ہوتا ہے: `export-model` ہر برآمد پر validation سطروں سے logits اور متن ملاتا ہے (`model.json → parity`)۔
* **GUI**: PySide6 دستیاب نہیں تھا، اس لیے editor مقامی loopback server + RTL web UI ہے جو headless Chrome میں خودکار طور پر جانچا گیا۔ Windows پر PySide6 نصب ہو تو یہی UI QtWebEngine کی desktop کھڑکی میں کھلتا ہے، ورنہ Edge/Chrome میں۔ کوئی CDN، بیرونی فونٹ یا script نہیں۔
* **uharfbuzz/freetype-py/python-bidi** الگ سے نہیں: shaping Pillow کے اندر موجود HarfBuzz/FriBiDi سے ہوتی ہے؛ اپنے bidi کی جانچ FriBiDi کے levels سے کی جاتی ہے۔

## ممنوعہ اجزا

Tesseract، pytesseract، tessdata، OCRmyPDF، EasyOCR، PaddleOCR، Kraken اور کوئی تیار OCR weight استعمال نہیں ہوا۔ `naqsh check-offline` انہیں imports، bundle فائلوں اور subprocess میں تلاش کرتا ہے اور ملنے پر ناکام ہوتا ہے۔ (ترقیاتی Linux مشین پر ایک `tesseract` binary پہلے سے موجود تھی؛ اسے کبھی نہیں چلایا گیا، اور runtime guard اسے چلانے کی ہر کوشش روکتا ہے — `tests/test_offline_model.py`۔)
