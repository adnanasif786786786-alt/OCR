# تربیت: architecture، commands، resume، overfit ثبوت

## Architecture (`naqsh/model/crnn.py`)
* ان پٹ: ایک مکمل سطر، ink map (0 = کاغذ)، اونچائی 48 px، aspect ratio محفوظ؛ چوڑائی صفحے کی اوسط سطر اونچائی (`ref_h`) کے حساب سے، `xscale` = 1.5 (نستعلیق کے ترچھے ligatures کے لیے زیادہ frames)؛ variable width، batch میں padding + حقیقی lengths۔
* تصویر **mirror** کی جاتی ہے: column 0 = سطر کا دایاں کنارہ → traversal دائیں سے بائیں۔
* CNN: 4 × (Conv3×3 + ReLU + MaxPool) — channels 16/32/64/96، pools (2,2)(2,2)(2,1)(2,1) → 4 px فی frame۔
* BiLSTM (128 + 128) → Linear → CTC (blank = 0)۔ پیرامیٹر ≈ 0.57 M۔
* CTC: log-space forward-backward، حقیقی input/target lengths، repeated letters کے لیے blank کی شرط، ناممکن alignment پر loss = ∞ اور gradient صفر — سب `tests/test_nn.py` میں (brute-force CTC سے موازنہ، عددی gradients)۔
* Decoding: greedy (baseline)؛ اختیاری CTC prefix beam search بغیر لغت/زبان ماڈل۔ لغت سے کوئی خودکار درستی نہیں۔

## Commands
```bash
python -m naqsh train runs/X --dataset datasets/hajj_guide --steps 4000 --seed 11
python -m naqsh train runs/X                      # resume: weights + Adam state + RNG + step
python -m naqsh validate runs/X --dataset datasets/hajj_guide
python -m naqsh export-model runs/X --out models/default --dataset datasets/hajj_guide
python -m naqsh evaluate --model models/default --dataset datasets/hajj_guide --source BOOK.pdf --calibrate
```
Run فولڈر: `config.json` (seed، vocabulary hash، preprocessing config)، `history.jsonl`، `last/` (resume point: `weights.npz`, `optim.npz`, `state.pkl`)، `best/` (کم ترین validation CER)۔ ماڈل version = `نام-<weights hash>`۔

## ثبوت کہ pipeline سیکھتی ہے (overfit demo)
4 حقیقی سطریں (سرورق، صفحہ 1)، augmentation بند، lr 1e-3، batch 4، seed 7:

| step | CER (انہی 4 سطروں پر) |
|---|---|
| 100 | 1.000 |
| 300 | 0.699 |
| 400 | 0.147 (یہاں رکا، پھر **resume**) |
| 500 | 0.019 |
| 650 | **0.000** |

ONNX برآمد کے بعد `naqsh infer` نے یہی 4 سطریں بالکل درست پڑھیں (`models/overfit_demo`، parity: logits کا زیادہ سے زیادہ فرق 7.6e-6)۔ رنگین صفحے سے دوبارہ کاٹی گئی پہلی سطر پر یہ ماڈل جزوی طور پر غلط تھا — یہ متوقع ہے: 4 سطریں حفظ کرنا عمومیت نہیں۔ یہ صرف یہ ثابت کرتا ہے کہ مکمل راستہ (تصویر → اپنا ماڈل → قابلِ تدوین متن → UTF-8 فائل) کام کرتا ہے۔

## اس کتاب پر آزمائے گئے طریقے (test صفحات پر CER)
| طریقہ | validation CER | test CER (سطر) | test CER (صفحہ) |
|---|---|---|---|
| B: صرف حقیقی سطریں + augmentation (step 2000) | 7.81% | 8.27% | 8.32% |
| C: B + الفاظ کی ترکیبِ نو (CTC alignment سے) + 15% مصنوعی نسخ سطریں (+3000 steps) — **default** | **4.85%** | 5.59% | 5.56% |
| D: C + دوسری BiLSTM تہہ (+2500 steps) | 5.22% | 5.51% | 5.14% |

ماڈل کا انتخاب صرف validation سے ہوتا ہے (C)۔ مکمل تفصیل: [`TEST_REPORT.md`](TEST_REPORT.md)۔

## اگلا تربیتی batch (درستی مزید بڑھانے کے لیے)
* کم از کم 3–5 **مزید کتابیں** (مختلف ناشر/اسکین)، ہر ایک سے 15–25 صفحات کی انسانی تصدیق شدہ نقل — تاکہ book-level test ممکن ہو۔
* خصوصاً: بااعراب عربی (قرآن/ادعیہ) کے 300+ سطریں، صفحہ نمبر/ہندسے، بڑے عنوانات، شعر۔
* ایک قابلِ تقسیم نستعلیق فونٹ (مثلاً Noto Nastaliq Urdu، OFL) `fonts/fonts.json` میں — مصنوعی نستعلیق سطروں کے لیے۔
* اس کتاب کی نقل کی انسانی تصدیق (اعراب اور فاصلے)۔
