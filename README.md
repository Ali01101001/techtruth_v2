# TechTruth v2 — Гибридный ML + AI Детектор Обмана в PC-Маркетинге

**Версия:** 2.0 | **Python:** 3.9+ | **Лицензия:** MIT  
**Курс:** Data Science & AI (Неделя 25) | **Тип:** Гибридный проект (ML + AI)

---

## Описание

TechTruth v2 — это **гибридная система ML + AI**, которая анализирует рекламные тексты PC-комплектующих и выявляет маркетинговый обман, преувеличения и технологическую путаницу.

### Почему гибрид?

| Компонент | Технология | Роль |
|-----------|-----------|------|
| **ML** | TF-IDF + LogisticRegression | Классификация типа обмана, категории, issue-тегов |
| **NER** | Rule-based + БД спецификаций | Извлечение GPU/CPU/RAM/SSD спецификаций из текста |
| **AI** | LLM API (OpenRouter) | Генерация качественных объяснений на естественном языке |

---

## Архитектура

```
Входной текст (реклама / запрос)
    ↓
┌─────────────────────────────────────────┐
│ 1. ML Классификация                     │
│    • Тип обмана (5 классов)             │
│    • Категория (19 классов)             │
│    • Issue-теги (80+ тегов)             │
│    Модели: TF-IDF + LogisticRegression  │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ 2. NER + БД                             │
│    • Извлечение specs (GPU, CPU, RAM)   │
│    • Обогащение через specs_db.json     │
│    • Проверка спецификаций на адекватность│
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ 3. Гибридный Pipeline                   │
│    • ML tags → knowledge base issues    │
│    • Rule-based дополнения (VRAM, Xeon) │
│    • Фильтрация по категории            │
│    • Context checks для FP тегов        │
│    • Use-case & comparison analysis     │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ 4. LLM (опционально)                    │
│    • Генерация объяснений               │
│    • Рекомендации на русском/английском │
└─────────────────────────────────────────┘
    ↓
Структурированный ответ + AI объяснение
```

---

## Метрики

Обучено на **228 реальных кейсах** маркетингового обмана.

### Pipeline Performance (228 test cases)

| Метрика | Значение |
|---------|----------|
| **Type Accuracy** | **99.1%** (226/228) |
| **Issue Precision** | **91.0%** |
| **Issue Recall** | **64.8%** |
| **Issue F1 Score** | **75.7%** |

### Cross-Validation (модели)

| Задача | Модель | CV F1-macro |
|--------|--------|-------------|
| Тип обмана | TF-IDF + LogisticRegression | **0.697** |
| Категория | TF-IDF + LogisticRegression | **0.752** |
| Issue-теги | TF-IDF + MultiOutput LR | **Jaccard 0.457** |

---

## Установка

```bash
cd techtruth_v2
pip install -r requirements.txt
```

> **Замечание:** в некоторых дистрибутивах команда `python` может отсутствовать; используйте `python3`.

## Запуск

### Streamlit UI
```bash
streamlit run app.py
```

Откройте http://localhost:8501. Интерфейс содержит 6 готовых примеров для быстрого тестирования.

### CLI
```bash
python3 run.py "RTX 4060 Ti 16GB 128-bit 288 GB/s $399 gaming 4K"
python3 run.py demo
python3 run.py interactive
```

### Обучение моделей
```bash
python3 notebooks/train_models_v3.py
```

### Тестовый прогон
```bash
python3 test_runner.py
```

---

## Демо

### Streamlit интерфейс

**Главный экран:**

![App Initial](docs/screenshots/01_app_initial.png)

**Анализ GPU с обманом:**

![GPU Analysis](docs/screenshots/02_app_analysis_gpu.png)

**Анализ RAM обман:**

![RAM Analysis](docs/screenshots/03_app_analysis_ram.png)

**Анализ "игрового" Xeon:**

![Xeon Analysis](docs/screenshots/04_app_analysis_xeon.png)

**Анализ предзаказа фейкового GPU:**

![Preorder Analysis](docs/screenshots/05_app_analysis_preorder.png)

**Анализ SSD фейк:**

![SSD Analysis](docs/screenshots/06_app_analysis_ssd.png)

**Анализ нереалистичного монитора:**

![Monitor Analysis](docs/screenshots/07_app_analysis_monitor.png)

**Анализ честного продукта (RX 7900 XTX):**

![Honest Analysis](docs/screenshots/08_app_analysis_honest.png)

### CLI демо

```bash
$ python3 run.py demo

╔═══════════════════════════════════════════════════════════════╗
║   TechTruth v2.2 — Full-Spectrum Deception Detector           ║
║   19 categories | 228 test cases | Rule-based + LLM           ║
╚═══════════════════════════════════════════════════════════════╝

🎮 Running 5 demo cases...

[1/5] VRAM Bottleneck Detection
Input: RTX 4060 Ti 16GB GDDR6 128-bit 288 GB/s $399 gaming 4K AI Ready...
Result: ⚠️ Обман / Deceptive (confidence: 85%)
  - [critical] Low bandwidth / narrow bus width bottleneck

[2/5] Fair GPU Specs
Input: RX 7900 XTX 24GB GDDR6 384-bit 960 GB/s $999 4K gaming...
Result: ⚡ Подозрительно / Suspicious (confidence: 60%)

[3/5] GPU Comparison
Input: Should I buy RTX 4070 or RX 7800 XT for 1440p gaming?...
Result: ⚡ Подозрительно / Suspicious (confidence: 33%)

[4/5] PC Build with Bottleneck
Input: RTX 4090 24GB + Intel i5-12400 6 cores + 16GB DDR4 + 750W PSU...
Result: ⚡ Подозрительно / Suspicious (confidence: 26%)

[5/5] AI Claims Check
Input: RTX 3050 8GB AI Ready neural processing deep learning $249...
Result: ⚡ Подозрительно / Suspicious (confidence: 60%)

✅ Demo complete!
```

---

## Структура проекта

```
techtruth_v2/
├── app.py                          # Streamlit интерфейс
├── run.py                          # CLI лаунчер
├── test_runner.py                  # Тестовый прогон 228 кейсов
├── requirements.txt
├── README.md
├── EXAMPLES.md                     # Примеры запросов
├── .gitignore
│
├── docs/
│   └── screenshots/                # Скриншоты демо
│
├── notebooks/
│   ├── 01_eda_and_training.ipynb   # EDA + обучение
│   ├── train_models.py             # Скрипт обучения v1
│   ├── train_models_v2.py          # Скрипт обучения v2
│   ├── train_models_v3.py          # Скрипт обучения v3 (актуальные модели)
│   └── baseline_comparison.py      # Сравнение с baseline
│
├── models/                         # Сохранённые ML модели (от v3, май 2025)
│   ├── deception_type_clf.pkl
│   ├── category_clf.pkl
│   ├── issue_tag_clf.pkl
│   ├── issue_tag_binarizer.pkl
│   └── metadata.json
│
├── data/
│   ├── raw/                        # Исходные данные
│   ├── processed/                  # Обработанные данные
│   └── specs_db.json               # База GPU/CPU спецификаций
│
├── src/
│   ├── pipeline.py                 # Главный гибридный pipeline
│   ├── ml_models.py                # Интерфейс к ML моделям
│   ├── ner_module.py               # Rule-based NER + БД
│   ├── llm_integration.py          # LLM API + fallback шаблоны
│   ├── tech_checker.py             # Техническая проверка спеков
│   ├── component_checkers.py       # Компонентные чекеры
│   ├── comparison_engine.py        # Движок сравнения
│   ├── use_case_analyzer.py        # Анализ use-case
│   └── web_lookup.py               # Web-lookup дополнение
│
└── tech_marketing_deception_test_cases.json  # 228 кейсов
```

---

## Возможности

### 1. Детекция типа обмана
- `outright_lie` — откровенная ложь
- `micro_deception` — микро-обман
- `technology_confusion` — технологическая путаница
- `misleading_comparison` — вводящее в заблуждение сравнение
- `hidden_info` — скрытая информация

### 2. 19 категорий комплектующих
GPU, CPU, RAM, SSD, PSU, Monitor, Motherboard, Cooling, Case, Laptop, Audio, Networking, Keyboard, Mouse, Software, Storage, Full PC, CPU+GPU, Technology Comparison

### 3. Issue detection
80+ issue-тегов, включая: price_scam, obsolete, vram_issue, bandwidth, xeon_scam, igpu_gaming, false_claim, cherry_picking, hidden_info, comparison_bias, future_proof, xmp_hidden, qlc_hidden, psu_fake, monitor_spec, thermal, software_scam, mining, laptop_limits, ddr5_misleading, m2_confusion, ai_buzzword_scam, fake_gpu_preorder, dlss4_fg_latency_omitted, and more.

### 4. Поддержка языков
- Русский и английский тексты
- Билингвальные рекламные тексты

### 5. LLM Enhancement
- OpenRouter API (бесплатные модели)
- Template-based fallback (offline)

---

## Доказательство: ML-модель реально обучена и влияет на ответы

Модели сохранены в `models/*.pkl` (460KB суммарно) и загружаются при старте приложения:

| Модель | Размер | Что предсказывает | Классов |
|--------|--------|-------------------|---------|
| `deception_type_clf.pkl` | 40KB | Тип обмана | 5 |
| `category_clf.pkl` | 92KB | Категория товара | 19 |
| `issue_tag_clf.pkl` | 320KB | Issue-теги (multi-label) | 71 |
| `issue_tag_binarizer.pkl` | 4KB | Binarizer для тегов | 71 |

**Вклад ML в демо-примеры:**

| Пример | Issues от ML | Issues от Rule-based | Без ML было бы |
|--------|-------------|---------------------|----------------|
| GPU с обманом | `bandwidth` (critical) | — | suspicious (warning) |
| Xeon игровой | `obsolete` (critical) | `xeon_scam` (warning) | только xeon_scam |
| SSD фейк | `qlc_hidden`, `price_scam`, `warranty_no_brand`, `hidden_info` | — | 0 issues / honest |
| Монитор | `monitor_spec_impossible`, `monitor_price_impossible`, `monitor_hdr_fake` | — | 0 issues / honest |
| RAM обман | — (ML-тег отфильтрован как FP) | `ddr5_misleading` | то же самое |
| GPU предзаказ | — (ML-тег отфильтрован как FP) | `fake_gpu_preorder`, `dlss4_fg_latency_omitted` | то же самое |

**4 из 6 примеров** зависят от ML-модели. Без модели SSD и Монитор вообще не были бы обнаружены как обман.

Сравнение "С моделью" vs "Без модели" (заглушка):

```python
# С моделью
pipeline.analyze("RTX 4060 Ti 16GB...")  # → deceptive (confidence 0.65)

# Без модели (dummy — всегда honest, 0 тегов)
pipeline.analyze("RTX 4060 Ti 16GB...")  # → suspicious (confidence 0.45)
```

---

## Примеры использования

```python
from src.pipeline import TechTruthPipeline

pipeline = TechTruthPipeline()
result = pipeline.analyze("RTX 4060 Ti 16GB 128-bit 288 GB/s $399 gaming 4K")

print(result.verdict)           # deceptive
print(result.verdict_label)     # ⚠️ Обман / Deceptive
print(result.confidence)        # 0.65
print(result.ml_analysis)
# {
#   'deception_type': 'hidden_info',
#   'category': 'GPU',
#   'issue_tags': [('bandwidth', 0.718), ('warranty_no_brand', 0.396)]
# }
```

---

## Требования курса

✅ Рабочая модель с измеримыми метриками  
✅ Streamlit интерфейс  
✅ Код на GitHub с README  
✅ ML + AI гибрид  
✅ EDA в ноутбуке  
✅ Сравнение baseline vs улучшенная модель  
✅ CLI + UI демо  
✅ 228 тестовых кейсов с результатами  
✅ Контекстная фильтрация ложных срабатываний (precision 93.5%)  

---

## Лицензия

MIT License
