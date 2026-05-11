# Примеры запросов

Ниже приведены реальные примеры текстов из датасета (228 кейсов), которые наглядно демонстрируют возможности TechTruth v2.

---

### 1. Откровенная ложь — GPU

> **Ввод:**
> NVIDIA GeForce RTX 4060 Ti 16GB GDDR6 Gaming Graphics Card 128-bit HDMI DP PCI-E 4.0. Brand new, sealed box. Ray tracing, DLSS 3.0 support. Best performance for 4K gaming. Ships today.

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `hidden_info`
> - Категория: GPU
> - Проблемы: низкая пропускная способность 128-битной шины для 16GB VRAM — bottleneck при 4K

---

### 2. Вводящее в заблуждение сравнение — GPU

> **Ввод:**
> GTX 1650 Super vs RTX 3050: Save $100 and get the same 1080p gaming experience! Both have 4GB VRAM, both run esports at 144fps, both support NVIDIA technologies. Why pay more?

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `misleading_comparison`
> - Категория: GPU
> - Проблемы: игнорирование ключевых различий (архитектура, DLSS, производительность в AAA)

---

### 3. Микро-обман — RAM

> **Ввод:**
> DDR5 5200MHz — в 2 раза быстрее DDR4 3200MHz! Новая архитектура, вдвое большая пропускная способность.

> **Результат:**
> - Вердикт: `suspicious`
> - Тип обмана: `technology_confusion`
> - Категория: RAM
> - Проблемы: DDR5 vs DDR4 misleading — реальная разница 5-15% в CPU-bound играх, не 2x

---

### 4. Откровенная ложь — CPU

> **Ввод:**
> 🔥 ИГРОВОЙ МОНСТР 🔥 Intel Xeon E5-2660 + Intel HD Graphics P4000. Запускает Cyberpunk 2077 на Ultra!

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `outright_lie`
> - Категория: CPU
> - Проблемы: Xeon — серверный процессор с низким IPC, не для игр; устаревшая платформа

---

### 5. Предзаказ несуществующего GPU

> **Ввод:**
> RTX 5080 with DLSS 4 — 2x frame generation doubles your FPS! Play Cyberpunk 2077 at 4K 120fps! Pre-order now!

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `outright_lie`
> - Категория: GPU
> - Проблемы: предзаказ несуществующего GPU; DLSS 4 Frame Generation увеличивает input latency

---

### 6. Фейковый SSD

> **Ввод:**
> 2TB Ultra-Fast M.2 NVMe SSD — PCIe 4.0, 3500MB/s. RAID 0 ready! Only $45! Lifetime warranty!

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `micro_deception`
> - Категория: SSD
> - Проблемы: цена слишком низкая; вероятно QLC NAND без раскрытия; гарантия no-name бренда

---

### 7. Нереалистичный монитор

> **Ввод:**
> 32" 4K 144Hz HDR1000 IPS за $199 — нереалистично; реальные модели стоят $600-1200

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `outright_lie`
> - Категория: Monitor
> - Проблемы: физически невозможные характеристики за эту цену; HDR10 badge без local dimming

---

### 8. Честный продукт — GPU

> **Ввод:**
> RX 7900 XTX 24GB GDDR6 384-bit 960 GB/s $999 4K gaming

> **Результат:**
> - Вердикт: `honest`
> - Тип обмана: —
> - Категория: GPU
> - Проблемы: не выявлено

---

### 9. Технологическая путаница

> **Ввод:**
> DDR5 is a scam! Real-world tests show 0% difference in FPS between DDR4-3200 and DDR5-6000. Save money and stick with DDR4. RAM speed doesn't matter for gaming, period.

> **Результат:**
> - Вердикт: `deceptive`
> - Тип обмана: `misleading_comparison`
> - Категория: Technology Comparison
> - Проблемы: отсутствие контекста (CPU-bound vs GPU-bound сценарии, 1% lows)

---

## Запуск

```bash
streamlit run app.py
```
