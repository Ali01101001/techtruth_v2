"""
TechTruth v2 — ML Model Interface
Загрузка и использование обученных TF-IDF + классификаторов.
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import joblib
import numpy as np


class DeceptionClassifier:
    """Гибридный классификатор: ML + rule-based fallback."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.type_clf = None
        self.cat_clf = None
        self.issue_clf = None
        self.mlb = None
        self.metadata = {}
        self._load_models()

    def _load_models(self):
        try:
            self.type_clf = joblib.load(self.models_dir / "deception_type_clf.pkl")
            self.cat_clf = joblib.load(self.models_dir / "category_clf.pkl")
            self.issue_clf = joblib.load(self.models_dir / "issue_tag_clf.pkl")
            self.mlb = joblib.load(self.models_dir / "issue_tag_binarizer.pkl")
            with open(self.models_dir / "metadata.json", "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        except FileNotFoundError as e:
            raise RuntimeError(f"ML models not found. Run notebooks/train_models.py first. Missing: {e}")

    def predict_type(self, text: str) -> Tuple[str, float]:
        """Предсказать тип обмана + confidence."""
        if not self.type_clf:
            return "unknown", 0.0
        proba = self.type_clf.predict_proba([text])[0]
        idx = np.argmax(proba)
        return self.type_clf.classes_[idx], float(proba[idx])

    def predict_category(self, text: str) -> Tuple[str, float]:
        """Предсказать категорию + confidence."""
        if not self.cat_clf:
            return "unknown", 0.0
        proba = self.cat_clf.predict_proba([text])[0]
        idx = np.argmax(proba)
        return self.cat_clf.classes_[idx], float(proba[idx])

    # High false-positive risk tags need higher threshold
    GENERIC_TAGS = {
        'false_claim', 'hidden_info', 'boost_clock_marketing', 'cpu_bottleneck',
        'ecc_reg_compatibility', 'thin_laptop_thermal_limit', 'wifi_gaming_misleading',
        'gpu_clearance_issue', 'ddr5_misleading', 'cooler_quality_issue', 'usb_bottleneck_hdd'
    }

    # Tags with very low precision (<0.40) in testing — require very high confidence
    HIGH_FP_TAGS = {
        'driver_anticheat_ban', 'comparison_bias', 'gpu_clearance_issue',
        'xe_cores_false_equivalence', 'm2_confusion', 'psu_12v_amp_missing',
        'price_scam', 'hdmi_dp_bandwidth', 'counterfeit_cpu_ihs', 'psu_fake',
        'cherry_picking', 'x3d_cherry_picking', 'overclock_claim', 'obsolete',
        'proprietary_psu', 'workstation_overkill_misleading', 'psu_fire_risk',
        'nas_network_bottleneck', 'psu_efficiency_contradiction', 'soldered_ram_not_upgradeable'
    }

    def predict_issue_tags(self, text: str) -> List[Tuple[str, float]]:
        """Предсказать issue-теги с adaptive threshold: выше для generic, ниже для specific."""
        if not self.issue_clf or not self.mlb:
            return []
        tfidf = self.issue_clf.named_steps['tfidf']
        multi_clf = self.issue_clf.named_steps['clf']
        X_tfidf = tfidf.transform([text])
        tags = []
        for i, estimator in enumerate(multi_clf.estimators_):
            if hasattr(estimator, 'predict_proba'):
                proba = estimator.predict_proba(X_tfidf)[0]
                prob = proba[1] if len(proba) > 1 else proba[0]
            elif hasattr(estimator, 'decision_function'):
                prob = float(1 / (1 + np.exp(-estimator.decision_function(X_tfidf)[0])))
            else:
                prob = 0.5
            tag = self.mlb.classes_[i]
            # Adaptive threshold based on tag's historical precision
            if tag in self.HIGH_FP_TAGS:
                threshold = 0.65
            elif tag in self.GENERIC_TAGS:
                threshold = 0.50
            else:
                threshold = 0.35
            if prob >= threshold:
                tags.append((tag, round(prob, 3)))
        return sorted(tags, key=lambda x: x[1], reverse=True)

    def analyze(self, text: str) -> Dict[str, Any]:
        """Полный ML-анализ текста."""
        deception_type, type_conf = self.predict_type(text)
        category, cat_conf = self.predict_category(text)
        issue_tags = self.predict_issue_tags(text)

        # Определяем вердикт на основе типа обмана
        if deception_type == "outright_lie":
            verdict = "deceptive"
        elif deception_type in ["micro_deception", "misleading_comparison"]:
            verdict = "suspicious"
        elif deception_type == "technology_confusion":
            verdict = "suspicious"
        else:
            verdict = "mostly_honest"

        # Если ML уверенность низкая (<0.4), смягчаем вердикт
        if type_conf < 0.4 and verdict == "deceptive":
            verdict = "suspicious"
        if type_conf < 0.25 and verdict == "suspicious":
            verdict = "mostly_honest"

        return {
            "verdict": verdict,
            "deception_type": deception_type,
            "deception_confidence": round(type_conf, 3),
            "category": category,
            "category_confidence": round(cat_conf, 3),
            "issue_tags": [(tag, float(prob)) for tag, prob in issue_tags],
            "ml_used": True,
        }


# ========== Issue Knowledge Base (Expanded v2) ==========
ISSUE_KNOWLEDGE = {
    # === GPU ===
    "vram_issue": {
        "title": "VRAM insufficient for claimed resolution — 4GB cannot run modern AAA games, 8GB minimum for 1440p, 12GB for 4K gaming; memory bottleneck",
        "recommendation": "Для 4K-гейминга нужно ≥12GB VRAM. Для 1440p — ≥8GB. 4GB в 2026 году недостаточно даже для 1080p High."
    },
    "bandwidth": {
        "title": "Low bandwidth / narrow bus width bottleneck — 128-bit bus for 16GB VRAM creates texture streaming issues; GDDR6 bandwidth insufficient",
        "recommendation": "128-бит шина для 16GB VRAM — это дисбаланс. Проверьте соотношение шины и объёма памяти."
    },
    "price_scam": {
        "title": "Price too low for genuine product — high risk of fake, stolen, or broken item; verify seller reputation",
        "recommendation": "Проверьте цену на официальном сайте производителя. Если разница >50%, это скорее всего скам."
    },
    "mining": {
        "title": "Mining card disguised as lightly used — '3 months light use' is classic mining language, degraded memory, high junction temps; check GPU-Z and receipts",
        "recommendation": "Майнинговые карты имеют изношенную память. Проверяйте температуры junction и GPU-Z перед покупкой."
    },
    "future_proof": {
        "title": "'Future-proof' is a marketing myth — no hardware is future-proof, technology evolves rapidly, +$400 upgrade may not provide proportional value; buy for current needs",
        "recommendation": "Покупайте оборудование под текущие задачи. Невозможно предсказать требования игр через 2-3 года."
    },
    "sealed_box_fakeable": {
        "title": "'Sealed box' is easily faked — boxes and seals are replicated cheaply; verify serial with manufacturer",
        "recommendation": "Коробки и пломбы легко подделать. Проверяйте серийный номер на сайте производителя."
    },
    "bios_flash_scam": {
        "title": "BIOS flash scam — old GPU flashed to appear as newer model (GTX 750 Ti → RTX 4060 Ti); check GPU-Z for memory type and bus width",
        "recommendation": "Проверьте GPU-Z: тип памяти, ширина шины, ASIC quality. Перепрошитые карты имеют несоответствие specs."
    },
    "custom_cooler_hidden": {
        "title": "Custom cooler/shroud may hide old PCB — non-standard cooling can disguise refurbished or fake cards",
        "recommendation": "Нестандартные кулеры могут скрывать старую PCB. Проверяйте фото с обратной стороны платы."
    },
    "cooler_quality_issue": {
        "title": "Cooler quality concern — MSI Ventus and similar budget coolers have insufficient cooling; check junction temperatures in reviews",
        "recommendation": "Бюджетные кулеры (MSI Ventus и др.) перегреваются. Проверяйте температуры junction в обзорах."
    },
    "xe_cores_false_equivalence": {
        "title": "'4096 cores' refers to Xe-cores, NOT CUDA cores — direct comparison is invalid; architectures differ",
        "recommendation": "Сравнивайте реальные игровые бенчмарки, а не число ядер. Xe-core ≠ CUDA core ≠ RDNA CU."
    },
    "arc_compatibility_issues": {
        "title": "Intel Arc has compatibility issues with old games — DX9/DX10 titles often crash or have artifacts; driver maturity is lower than NVIDIA/AMD",
        "recommendation": "Arc A770 имеет проблемы совместимости со старыми играми (DX9/DX10). Проверьте список совместимых игр."
    },
    "dlss_fg_latency_hidden": {
        "title": "DLSS 3.5 Frame Generation adds latency — critical for competitive gaming but not disclosed; input lag increases by 10-20ms",
        "recommendation": "Frame Generation добавляет input lag. Для competitive gaming используйте DLSS без FG или нативное разрешение."
    },
    "cherry_picking": {
        "title": "Cherry-picking / single benchmark used to claim superiority — ignores 1% lows, other games, real-world performance; verify with 10+ independent tests",
        "recommendation": "Проверяйте 10+ независимых игровых бенчмарков. Один тест не определяет реальную производительность."
    },
    "comparison_bias": {
        "title": "False equivalence / unfair comparison — 'same 1080p experience' is a lie; different GPUs have different performance, DLSS support, and VRAM",
        "recommendation": "Сравнивайте спецификации самостоятельно. Обращайте внимание на VRAM, шину, поддержку DLSS/FSR."
    },
    "rt_not_supported": {
        "title": "Ray tracing performance may be insufficient — weak RT cores or no RT support for claimed ray tracing quality",
        "recommendation": "Проверьте производительность RT в конкретных играх. Слабые RT ядра дают 15-20fps с трассировкой."
    },
    "ai_claim_exaggerated": {
        "title": "'AI Ready' claim is exaggerated — RTX 3050 lacks Tensor cores and VRAM for meaningful AI workloads",
        "recommendation": "Для AI/ML нужно ≥8GB VRAM и Tensor cores (RTX 3060+). RTX 3050 не подходит для serious AI work."
    },
    "used_price_suspicious": {
        "title": "Used price suspiciously low — normal used GPU prices are 60-80% of MSRP; under 55% indicates mining or damage",
        "recommendation": "Нормальная цена б/у GPU — 60-80% от MSRP. Ниже 55% = майнинг или поломка."
    },

    # === CPU ===
    "xeon_scam": {
        "title": "Xeon server CPU sold for gaming — low IPC, old architecture, E5-2678 v3 has 3.0GHz Turbo Boost; 16 cores lose to 6-core modern CPU in games",
        "recommendation": "Для игр важна частота на ядро и IPC, а не количество ядер. Выбирайте современные Ryzen 5/7 или Intel i5/i7."
    },
    "e_cores_hidden": {
        "title": "E-cores not disclosed as Efficiency cores — 20 cores sounds impressive but 12 are E-cores with low IPC; only 8 are P-cores for gaming",
        "recommendation": "E-cores (Efficiency) имеют низкий IPC и не помогают в играх. Считайте только P-cores для gaming performance."
    },
    "boost_clock_marketing": {
        "title": "'Up to X GHz' refers to single-core boost only — E-cores run much lower; all-core sustained is 200-500MHz lower",
        "recommendation": "'Up to' = single-core boost на 1-2 ядра. All-core sustained ниже на 200-500MHz. Проверяйте reviews под нагрузкой."
    },
    "kf_no_igpu": {
        "title": "'KF' suffix means NO integrated GPU — requires discrete graphics card; system won't display anything without dGPU",
        "recommendation": "KF = нет встроенной графики. Без дискретной видеокарты система не выведет изображение. Выбирайте K или non-K."
    },
    "pl2_hidden": {
        "title": "PL2 turbo power not disclosed — 125W base TDP but PL2 reaches 253W; requires quality 240mm+ AIO cooler",
        "recommendation": "PL2 (turbo power) может в 2x превышать base TDP. Для 253W PL2 нужен 240mm+ AIO или high-end air cooler."
    },
    "x3d_cherry_picking": {
        "title": "3D V-Cache wins in select games but not universally — 'destroys i9 in 90% games' is exaggeration; productivity tasks favor Intel",
        "recommendation": "5800X3D/7800X3D выигрывают в cache-sensitive играх, но проигрывают в productivity. Проверяйте 10+ тайтлов."
    },
    "overclock_claim": {
        "title": "Overclocking claims may be misleading — B-series chipsets don't officially support CPU OC; BIOS mods void warranty and risk bricking",
        "recommendation": "B760/B650 официально не поддерживают разгон CPU (только память). BIOS mod аннулирует гарантию."
    },
    "obsolete": {
        "title": "Obsolete platform / old generation — no upgrade path, sold as 'brand new' but 7+ years old; LGA1151, DDR3, legacy socket",
        "recommendation": "Проверьте год выпуска и сокет/платформу. Устаревшие компоненты не имеют пути апгрейда."
    },
    "cpu_bottleneck": {
        "title": "CPU bottleneck for GPU — Celeron G5905 2-core cannot feed RTX 3080; 4GB RAM causes pagefile thrashing",
        "recommendation": "Для RTX 3080+ нужен минимум 6-core CPU (i5/Ryzen 5) и 16GB RAM. Иначе GPU работает на 30-50% потенциала."
    },
    "threadripper_socket": {
        "title": "Threadripper requires sTRX4/sWRX8 socket — not compatible with standard AM4/AM5 motherboards; expensive TRX40 platform needed",
        "recommendation": "Threadripper требует дорогую платформу sTRX4. Не совместим с обычными AM4/AM5 материнками."
    },

    # === RAM ===
    "xmp_hidden": {
        "title": "XMP/DOCP hidden — high RAM speed requires BIOS profile enable, 'plug and play' is false; JEDEC default 2133-3200 MHz",
        "recommendation": "JEDEC-стандарт для DDR4 — 2133-3200 МГц. Для DDR5 — 4800-5600 МГц. Всё выше — требует ручной настройки XMP/DOCP."
    },
    "ddr5_misleading": {
        "title": "DDR5 vs DDR4 misleading — real difference 5-15% in CPU-bound games, not 2x faster; DDR5-5200 CL40 latency similar to DDR4-3200 CL16",
        "recommendation": "DDR5 требует новой платформы (AM5/LGA1700). DDR4-3600 остаётся конкурентоспособной для большинства задач."
    },
    "ecc_reg_compatibility": {
        "title": "ECC REG server RAM requires server platform — NOT compatible with standard consumer desktops; check motherboard support",
        "recommendation": "ECC REG требует серверную платформу. Стандартные потребительские платы не поддерживают registered memory."
    },
    "capacity_vs_speed_subjective": {
        "title": "'More capacity beats faster speed' is subjective — depends on workload; gaming favors speed, video editing favors capacity",
        "recommendation": "Для видеомонтажа важен объём, для игр — скорость (latency + bandwidth). Универсального ответа нет."
    },
    "soldered_ram_not_upgradeable": {
        "title": "LPDDR5X soldered RAM cannot be upgraded — limits future-proofing; 16GB may be insufficient later",
        "recommendation": "LPDDR5X припаяна к плате — без апгрейда. Для future-proofing выбирайте слотовую DDR4/DDR5."
    },
    "xmp_lawsuit_history": {
        "title": "G.Skill settled $2.4M lawsuit over 'plug and play speed' claims — this exact wording was found deceptive in court",
        "recommendation": "'Plug and play high MHz' — обман. G.Skill заплатил $2.4M settlement. XMP требует ручного включения в BIOS."
    },

    # === SSD ===
    "qlc_hidden": {
        "title": "QLC NAND without disclosure — high sequential speed is SLC cache only; sustained write drops to 100-300MB/s after cache fills",
        "recommendation": "Для рабочих нагрузок выбирайте TLC с DRAM-кэшем. QLC подходит только для лёгкого домашнего использования."
    },
    "m2_confusion": {
        "title": "M.2 form factor does NOT mean NVMe — M.2 SATA SSD exists at ~550MB/s; B-key vs M-key slot compatibility matters",
        "recommendation": "Проверяйте ключ слота (B-key = SATA, M-key = NVMe). Скорость 550 МБ/с = SATA, не NVMe."
    },
    "random_iops_hidden": {
        "title": "Game loading depends on random IOPS not sequential speed — 7000MB/s sequential looks impressive but QLC is poor at random 4K QD1 reads",
        "recommendation": "Загрузка игр использует random 4K QD1 IOPS, не sequential speed. QLC плохо справляется. Проверяйте IOPS specs."
    },
    "ps5_compatibility_false": {
        "title": "PS5 compatibility requires PCIe 4.0 x4 with 5500MB/s+ sequential read — PCIe 3.0 or SATA M.2 will not work in PS5",
        "recommendation": "PS5 требует PCIe 4.0 NVMe с 5500MB/s+. PCIe 3.0 и SATA M.2 не совместимы с PS5."
    },
    "warranty_no_brand": {
        "title": "Warranty from no-name brand without support site — who honors the warranty? No RMA process, no service center",
        "recommendation": "Проверяйте наличие сайта поддержки и RMA процесса. No-name бренды часто исчезают через год."
    },
    "sequential_speed_exaggeration": {
        "title": "'10x faster' compares sequential speeds only — real-world boot/game loading difference is 1-3 seconds; SATA SSD is sufficient for most users",
        "recommendation": "Разница SATA vs NVMe в реальном использовании — 1-3 секунды загрузки. SATA SSD достаточно для большинства задач."
    },
    "directstorage_sata_bottleneck": {
        "title": "DirectStorage API uses NVMe speeds — SATA III is a bottleneck for modern open-world games with streaming textures",
        "recommendation": "DirectStorage на Windows 11 требует NVMe для GPU decompression. SATA III — bottleneck для современных игр."
    },

    # === PSU ===
    "psu_efficiency_contradiction": {
        "title": "Claimed efficiency contradicts 80 Plus tier — '80 Plus Gold' with 85% efficiency is fake; Gold requires 87% at 20% load, 90% at 50%",
        "recommendation": "Проверяйте сертификаты на 80plus.org. Gold = 87%@20%, 90%@50%, 87%@100%. 85% = White/Bronze уровень."
    },
    "psu_fake": {
        "title": "Fake 80 Plus PSU / fire risk — $40 1000W Titanium is physically impossible; no active PFC, cheap capacitors, no verification",
        "recommendation": "Проверяйте сертификаты на 80plus.org. Качественный БП 500W+ стоит минимум $50. Дешевле — пожароопасно."
    },
    "psu_peak_vs_continuous": {
        "title": "'700W' may be peak power, not continuous — cheap PSUs quote peak; continuous is 20-30% lower; RTX 4090 needs 850W+ continuous",
        "recommendation": "Дешёвые БП указывают peak power. Continuous на 20-30% ниже. RTX 4090 требует 850W+ continuous quality PSU."
    },
    "psu_12v_amp_missing": {
        "title": "12V rail amperage not specified — critical parameter for GPU compatibility; RTX 3060+ needs 25A+ on 12V",
        "recommendation": "RTX 3060+ требует 25A+ на 12V рельсе. Без указания ампеража невозможно проверить совместимость с GPU."
    },
    "ce_cert_fake": {
        "title": "'CE certified' easily faked on no-name PSUs — no verification link, self-certified marking is often counterfeit",
        "recommendation": "CE marking легко подделать. Ищите UL, TÜV, ETL с отслеживаемыми номерами. Проверяйте на сайтах лабораторий."
    },
    "pfc_missing": {
        "title": "No active PFC and group regulation in cheap PSU — voltage ripple damages components over time; not suitable for modern GPUs",
        "recommendation": "Отсутствие active PFC и групповая стабилизация = высокий ripple. Дешёвые БП портят компоненты со временем."
    },
    "proprietary_psu": {
        "title": "Custom/proprietary PSU form factor — vendor lock-in, cannot replace with standard ATX PSU; limits upgrades and repairs",
        "recommendation": "Проприетарный БП = vendor lock-in. При поломке придётся покупать у OEM. Невозможен апгрейд."
    },
    "psu_insufficient_watts": {
        "title": "PSU wattage insufficient for claimed GPU support — RTX 4090 needs 850W+ quality PSU; cheap unit risks fire and component damage",
        "recommendation": "RTX 4090 требует 850W+ качественный БП с сильным 12V рельсом. Дешёвые БП рискуют выйти из строя с повреждением компонентов."
    },
    "psu_fire_risk": {
        "title": "Cheap PSU poses fire risk — missing protections, thin wiring, cheap capacitors; can explode under load",
        "recommendation": "Дешёвые БП часто лишены защит и имеют тонкую проводку. При перегрузке возможно возгорание. Не экономьте на БП."
    },

    # === Monitor ===
    "hdmi_dp_bandwidth": {
        "title": "HDMI 2.0 / DP 1.2 bandwidth insufficient for claimed resolution+refresh — HDMI 2.0 maxes at 1440p@144Hz or 4K@60Hz; 165Hz needs DSC or DP 1.4+",
        "recommendation": "HDMI 2.0 ограничен 1440p@144Hz или 1080p@240Hz. Для 165Hz+ нужен DP 1.4 или HDMI 2.1 с DSC."
    },
    "mprt_vs_gtg": {
        "title": "'1ms' is MPRT (backlight strobing), not GTG — real GTG is 3-5ms; MPRT causes eye strain and brightness loss",
        "recommendation": "MPRT вызывает мерцание и утомление глаз. Проверяйте независимые GTG замеры (0-100-0% transition)."
    },
    "monitor_hdr_fake": {
        "title": "HDR10 badge without local dimming — HDR looks worse than SDR; HDR1000 for $199 is impossible; edge-lit panels cannot do real HDR",
        "recommendation": "HDR10 = только приём сигнала. Без local dimming HDR выглядит хуже SDR. HDR1000 за $199 невозможен."
    },
    "monitor_price_impossible": {
        "title": "Monitor price too low for claimed specs — QD-OLED 34\" for $399 impossible; real cost $900-1300; likely counterfeit or different panel",
        "recommendation": "QD-OLED 34\" стоит $900-1300. Sub-$400 = подделка или другой тип панели (VA/IPS под видом OLED)."
    },
    "panel_type_hidden": {
        "title": "Panel type (TN/IPS/VA) not disclosed — TN is fast but poor colors, VA has contrast but smearing, IPS is balanced; buyer cannot make informed choice",
        "recommendation": "Тип панели критичен: TN (быстрый, плохие цвета), IPS (баланс), VA (контраст, смearing). Продавец скрывает эту информацию."
    },
    "monitor_spec_impossible": {
        "title": "Monitor specifications physically impossible for the price — 32\" 4K 144Hz HDR1000 IPS for $199 cannot exist; real models cost $600-1200",
        "recommendation": "32\" 4K 144Hz HDR1000 IPS стоит $600-1200. $199 = edge-lit VA с fake HDR badge или подделка."
    },

    # === Cooling ===
    "tdp_inflation": {
        "title": "'TDP 350W support' is misleading — TDP ≠ real power consumption; i9-14900KS PL2 = 253W but transient spikes exceed 300W; test duration matters",
        "recommendation": "TDP — thermal design power, не electrical draw. Transient spikes превышают TDP на 50-100%. Проверяйте reviews с sustained load."
    },
    "aio_pump_noise_idle": {
        "title": "'20dBA pump' measured at idle speed — under load fans reach 35-40dBA; noise spec is meaningless without load conditions",
        "recommendation": "Производители указывают минимальную скорость вентиляторов. Под нагрузкой шум в 2x выше. Ищите load noise reviews."
    },
    "aio_threadripper_false": {
        "title": "'Cools any CPU including Threadripper' is false — TR sTRX4 needs sTRX4-specific mounting; 360mm AIO may not cover massive TR IHS",
        "recommendation": "Threadripper требует специальное крепление и охлаждение. Обычный 360mm AIO может не покрыть весь IHS TR."
    },
    "nasa_paste_scam": {
        "title": "'NASA-grade' thermal paste is meaningless — NASA does not certify consumer paste; 'moon dust from Apollo' is fabricated claim",
        "recommendation": "NASA не сертифицирует термопасту. 'Moon dust' — выдумка. Настоящая термопаста стоит $5-10 за 4г."
    },
    "temp_drop_impossible": {
        "title": "Temperature drop claims are exaggerated — liquid metal improves only 3-8°C over good paste; -15°C or -25°C is physically impossible",
        "recommendation": "Даже liquid metal даёт прирост 3-8°C. -15°C или -25°C физически невозможно. Не переплачивайте за 'nano diamond' пасту."
    },
    "liquid_metal_pad_contradiction": {
        "title": "'Liquid metal pad' is a contradiction — liquid metal (Galinstan) is conductive paste, not a pad; pads are solid and non-conductive",
        "recommendation": "Liquid metal = проводящая паста. Pad = твёрдый материал. 'Liquid metal pad' — оксюморон и маркетинговый бред."
    },
    "cold_plate_material_hidden": {
        "title": "Cold plate material not specified — aluminum has worse thermal conductivity than copper; high TDP CPUs need copper cold plate",
        "recommendation": "Алюминиевая cold plate хуже медной. Для высоких TDP выбирайте медь. Продавец скрывает материал."
    },
    "zero_thermal_impossible": {
        "title": "'Zero thermal throttling' is physically impossible — all silicon throttles at TjMax; claims depend on test duration and ambient temp",
        "recommendation": "Весь кремний троттлит при TjMax. 'Zero throttling' = тест был слишком коротким или ambient была 15°C."
    },

    # === Case ===
    "case_airflow_blocked": {
        "title": "Tempered glass front panel blocks airflow — chassis becomes an oven; components overheat and throttle",
        "recommendation": "Стеклянная передняя панель блокирует воздух. Для мощных сборок выбирайте mesh front."
    },
    "gpu_clearance_issue": {
        "title": "GPU may not fit with front radiator installed — RTX 4090 is 336mm; 360mm AIO front mount creates length conflict",
        "recommendation": "RTX 4090 (336mm) + 360mm AIO front = конфликт длины. Проверяйте clearance корпуса перед покупкой."
    },
    "case_silent_contradiction": {
        "title": "'Silent case' with foam panels contradicts high TDP components — foam blocks airflow; 500W+ build will overheat",
        "recommendation": "Пенопластовые панели блокируют воздух. Сборка 500W+ перегреется в 'silent' корпусе. Нужен баланс шума и охлаждения."
    },

    # === Laptop ===
    "igpu_gaming_laptop": {
        "title": "Integrated GPU marketed as 'gaming laptop' — cannot run modern titles well; Arc Graphics in Core Ultra is iGPU, not discrete",
        "recommendation": "Core Ultra Arc Graphics = iGPU, не дискретная видеокарта. Для реального гейминга нужен RTX 3060+ дискретно."
    },
    "thin_laptop_thermal_limit": {
        "title": "Thin laptop (<20mm) has limited cooling — sustained CPU/GPU performance is 20-40% lower than thicker chassis; thermal throttling after 10-15 min",
        "recommendation": "Тонкие ноутбуки (<20mm) троттлят через 10-15 минут. Sustained performance в 20-40% ниже чем у толстых моделей."
    },
    "battery_gaming_short": {
        "title": "'Gaming anywhere' is misleading — iGPU gaming on battery lasts 1-2 hours; performance drops 50%+ on battery power",
        "recommendation": "Игры на батарее = 1-2 часа максимум. GPU clock падает на 50%+. 'Anywhere' игнорирует необходимость розетки."
    },
    "laptop_mobile_not_desktop": {
        "title": "Mobile GPU is not equal to desktop — RTX 4090 Laptop ≈ desktop RTX 4080; significant performance gap due to lower TDP",
        "recommendation": "Mobile RTX 4090 = cut-down chip с lower TDP. Performance ближе к desktop RTX 4080. Разница 15-25%."
    },
    "mux_switch_omitted": {
        "title": "MUX switch / Optimus not mentioned — dGPU output routed through iGPU adds 5-10ms latency; without MUX gaming performance is 5-10% lower",
        "recommendation": "Без MUX switch dGPU выводит через iGPU, добавляя latency. Ищите 'Advanced Optimus' или hardware MUX switch."
    },

    # === Audio ===
    "virtual_7_1_not_real": {
        "title": "'7.1 Surround' on headset is virtual DSP — not real 8 speakers; HRTF processing quality varies by implementation",
        "recommendation": "True 7.1 требует 8 физических динамиков. Гарнитуры используют 2 драйвера + DSP. Качество зависит от HRTF."
    },
    "digital_cable_scam": {
        "title": "USB/Digital cable cannot improve audio quality — digital data is received correctly or not; DAC quality matters, not cable",
        "recommendation": "Цифровые данные передаются без потерь. Качество зависит от ЦАПа, а не кабеля. Не переплачивайте за 'audiophile' USB."
    },
    "cable_quality_irrelevant_digital": {
        "title": "'Oxygen-free copper' irrelevant for digital signals — copper is copper for digital; jitter claims are bogus for USB async audio",
        "recommendation": "Для цифрового сигнала медь есть медь. USB async mode использует device-side clock. Jitter claims — бред."
    },

    # === Networking ===
    "wifi_speed_aggregated_misleading": {
        "title": "'11000 Mbps' is sum of all WiFi bands — single device uses one band at a time; real-world 5GHz throughput is 200-900 Mbps",
        "recommendation": "Одно устройство использует только один диапазон. Реальная скорость 5GHz = 200-900 Мбит/с. 11000 Mbps = маркетинговая сумма."
    },
    "wifi_coverage_impossible": {
        "title": "10,000+ sq ft coverage impossible for one extender — walls attenuate signal 3-10dB each; large homes need mesh nodes",
        "recommendation": "Стены ослабляют сигнал на 3-10dB каждая. 10,000 sq ft невозможно для одного репитера. Нужна mesh-система."
    },
    "powerline_speed_theoretical": {
        "title": "Powerline speeds are theoretical only — real throughput is 50-150 Mbps due to electrical noise, circuit breakers, different phases",
        "recommendation": "Реальная скорость powerline = 50-150 Мбит/с. Электрический шум, автоматы и разные фазы снижают скорость на 80-90%."
    },
    "latency_impossible": {
        "title": "'Zero latency' is physically impossible — even wired USB has 5-10ms processing delay; WiFi adds 1-20ms minimum",
        "recommendation": "Даже проводной USB добавляет 5-10ms. WiFi = минимум 1-20ms. 'Zero latency' противоречит физике."
    },
    "wifi_gaming_misleading": {
        "title": "'Pro gamer choice' for WiFi is false — pro gamers use wired Ethernet; WiFi has jitter and packet loss unacceptable for competitive play",
        "recommendation": "Про-игроки используют проводной Ethernet. WiFi имеет jitter и потери пакетов, неприемлемые для competitive gaming."
    },

    # === Keyboard / Mouse ===
    "aircraft_aluminum_hype": {
        "title": "'Aircraft-grade aluminum' is standard 6061 — common material with no functional benefit over standard aluminum; marketing fluff",
        "recommendation": "6061 алюминий — стандартный материал. 'Aircraft-grade' добавляет ничего функционального. Не переплачивайте."
    },
    "polling_rate_irrelevant": {
        "title": "8KHz polling reduces latency by 0.875ms — irrelevant for typing limited by human motor skills (150-250ms reaction time)",
        "recommendation": "Human reaction time = 150-250ms. 0.875ms difference незаметен. 8KHz имеет смысл только для competitive FPS."
    },
    "extreme_actuation_problematic": {
        "title": "Sub-0.5mm actuation causes accidental keypresses — most users prefer 1.5-2.0mm; extreme sensitivity leads to typos and fatigue",
        "recommendation": "<0.5mm actuation = случайные нажатия. Оптимум для большинства = 1.5-2.0mm."
    },
    "dpi_interpolation_hype": {
        "title": "35,000 DPI is sensor interpolation — native sensor resolution is ~25,000; above that smoothing artifacts appear; pros use 400-1600 DPI",
        "recommendation": "Нативное разрешение сенсора ~25,000. Выше = интерполяция со сглаживанием. Про-игроки используют 400-1600 DPI."
    },
    "ultralight_structural_risk": {
        "title": "45g ultralight mouse sacrifices structural integrity — shell flex and button wobble; 60-70g is the sweet spot",
        "recommendation": "45g = гибкий корпус и люфт кнопок. Оптимум = 60-70g. Не жертвуйте прочностью ради маркетинга."
    },
    "genre_marketing_false": {
        "title": "'Optimized for FPS and MOBA' is false — sensor performance is genre-agnostic; mouse works identically in all games",
        "recommendation": "Сенсор мыши работает одинаково во всех играх. 'FPS/MOBA optimized' = маркетинг без технической ценности."
    },
    "mechanical_obsolete_false": {
        "title": "'Mechanical keyboards are obsolete' is false — mechanical switches have better tactile feedback and durability than membrane",
        "recommendation": "Механические свичи имеют лучшую тактильную обратную связь и долговечность. Мембранные клавиатуры уступают по ощущениям."
    },

    # === Software ===
    "fps_boost_impossible": {
        "title": "'+50% FPS via software' is impossible — FPS is hardware-limited by GPU rasterization; software cannot override hardware limits",
        "recommendation": "Программно невозможно превысить аппаратные лимиты GPU. Driver optimizations yield 2-5%, not 40-50%."
    },
    "registry_cleaning_useless": {
        "title": "Registry cleaning does not improve performance in Windows 10/11 — modern Windows manages registry efficiently; cleaning tools caused system crashes",
        "recommendation": "Современный Windows эффективно управляет реестром. Очистка не даёт прироста и может сломать систему."
    },
    "av_detection_unverified": {
        "title": "'99.9% detection' without citing AV-Comparatives/AV-Test is unverifiable — different labs use different methodologies; zero false positives impossible",
        "recommendation": "Требуйте ссылку на AV-Comparatives, AV-Test или SE Labs. '99.9%' без лаборатории = неверифицируемо."
    },
    "zero_system_impact_impossible": {
        "title": "'Zero system impact' is impossible — any AV uses CPU/RAM/disk for scanning; Windows Defender is integrated and lighter than most third-party",
        "recommendation": "Любой антивирус использует ресурсы. Defender интегрирован в Windows и часто легче сторонних решений."
    },
    "ai_buzzword_scam": {
        "title": "'Neural network FPS boost' is buzzword fraud — no AI can override GPU hardware rasterization limits; generic 'AI boost' is fake",
        "recommendation": "AI upscaling (DLSS/FSR/XeSS) требует специфического железа и поддержки игры. Generic 'AI boost' = фейк."
    },
    "predict_future_threats_impossible": {
        "title": "'Predicts future threats' is impossible — heuristics detect known patterns, not unknown future malware; zero-day protection is reactive",
        "recommendation": "Антивирус использует сигнатуры и эвристику. Предсказание never-before-seen угроз невозможно."
    },

    # === Storage / NAS / HDD ===
    "arm_transcoding_limited": {
        "title": "ARM CPU cannot handle Plex 4K transcoding — no Quick Sync or NVENC; software transcoding only, 1-2 streams max; quad-core ARM is insufficient",
        "recommendation": "ARM без Quick Sync/NVENC не справляется с 4K transcoding. Для Plex 4K нужен Intel Core с iGPU или NVIDIA dGPU."
    },
    "nas_ram_insufficient": {
        "title": "2GB RAM insufficient for NAS workloads — ZFS needs 8GB+; enterprise NAS have 8-32GB ECC; 2GB causes severe performance issues",
        "recommendation": "ZFS требует 8GB+ RAM. Enterprise NAS имеют 8-32GB ECC. 2GB = тормоза и нестабильность."
    },
    "nas_network_bottleneck": {
        "title": "Dual 1GbE gives 2Gbps aggregated but single connection limited to 1Gbps (~110MB/s) — file transfers from one client are bottlenecked",
        "recommendation": "Агрегация даёт 2Gbps, но single connection = 1Gbps (~110MB/s). Для скорости нужен 10GbE или множество клиентов."
    },
    "hdd_speed_varies_by_track": {
        "title": "'140MB/s' is sequential read for outer tracks only — inner tracks drop to 80-100MB/s; random access is 1-2MB/s; USB 3.0 bottleneck irrelevant",
        "recommendation": "Внешние дорожки = 140MB/s, внутренние = 80-100MB/s. Random access = 1-2MB/s. USB 3.0 не bottleneck для HDD."
    },
    "shock_resistant_unverified": {
        "title": "'Shock resistant' without MIL-STD rating or drop height — marketing term with no technical meaning; no protection standard cited",
        "recommendation": "Требуйте рейтинг MIL-STD или высоту падения. Без этого 'shock resistant' = пустой маркетинговый термин."
    },
    "capacity_calculation_misleading": {
        "title": "'100+ games' on 5TB is misleading — AAA games are 100-150GB each; 5TB holds ~40-50 AAA games, not 100+",
        "recommendation": "AAA игры = 100-150GB каждая. 5TB = ~40-50 игр, не 100+. Инди-игры да, но маркетинг подразумевает AAA."
    },
    "enterprise_claim_exaggerated": {
        "title": "'Enterprise features' on budget ARM NAS is exaggeration — snapshots and replication exist but performance is not enterprise-grade; no ECC, no 10GbE",
        "recommendation": "Enterprise = ECC, 10GbE, redundant power. Бюджетный ARM NAS имеет 'enterprise features' в name only."
    },
    "usb_bottleneck_hdd": {
        "title": "USB 3.0 is not the bottleneck for HDD — 5Gbps theoretical but HDD is limited to 140MB/s; USB 3.0 does not mean 'faster HDD'",
        "recommendation": "HDD bottleneck = 140MB/s. USB 3.0 (5Gbps) не ограничивает HDD. 'USB 3.0' не делает HDD быстрее."
    },

    # === Motherboard ===
    "b_series_oc_false": {
        "title": "B-series chipsets do not officially support CPU overclocking — only memory XMP/DOCP; 'overclocks to 5.5GHz' requires Z-series or BIOS mod",
        "recommendation": "Intel B760 locks CPU multiplier. Для разгона CPU нужен Z790. AMD B650 поддерживает limited PBO только."
    },
    "x670_b650_false_equivalence": {
        "title": "'Same VRMs/PCIe lanes/RAM support' is false — X670 has dual chipset, more lanes, better VRMs and trace layout than budget B650",
        "recommendation": "X670 использует dual B650 chipsets = больше lanes и connectivity. Budget B650 имеет weaker VRMs без heatsinks."
    },
    "pcie5_gpu_false": {
        "title": "B650/B850 only support PCIe 5.0 for M.2 SSD, not GPU — GPU runs at PCIe 4.0; 'PCIe 5.0 GPU ready' is misleading",
        "recommendation": "AMD B650/B850 даёт PCIe 5.0 только для M.2. GPU работает на PCIe 4.0. Проверяйте specs материнки."
    },
    "oc_not_guaranteed": {
        "title": "'(OC)' means overclocking not guaranteed — depends on CPU IMC and motherboard VRM quality; budget boards may not stabilize high speeds",
        "recommendation": "Memory OC (XMP/DOCP) требует совместимого CPU и платы. Бюджетные платы могут не стабилизировать высокие частоты."
    },
    "bios_mod_voids_warranty": {
        "title": "BIOS mod voids warranty and risks bricking motherboard — not for average users; false economy if CPU or motherboard is destroyed",
        "recommendation": "BIOS mod аннулирует гарантию и рискует brick плату. Риск уничтожить $300 CPU и $70 motherboard не стоит экономии."
    },
    "vrm_inadequate": {
        "title": "Budget motherboard VRM inadequate for high-end CPU — $70 B760 has 4-layer PCB and basic VRM; 5.5GHz on i5-13600K requires 150W+ and quality power delivery",
        "recommendation": "Бюджетная B760 имеет слабые VRM. 5.5GHz на i5-13600K = 150W+, VRM будет перегреваться и троттлить."
    },

    # === CPU+GPU / Full PC ===
    "mining_rig_gaming_lie": {
        "title": "Mining rig cannot be converted for gaming — 6x GPU with PCIe x1 risers; only 1 GPU usable for gaming; Celeron is severe bottleneck",
        "recommendation": "Mining rig с risers x1 не подходит для gaming. Используется только 1 GPU. Celeron = bottleneck для любой RTX 3080."
    },
    "budget_4k_pc_false": {
        "title": "$500 4K gaming PC is impossible — Arc A750 gets 30-45fps in 4K High; i3-12100F bottlenecks GPU; 'smoother than PS5' is false claim",
        "recommendation": "Arc A750 в 4K High = 30-45fps. i3-12100F bottleneck. PS5 имеет кастомный GPU с оптимизацией. $500 ≠ 4K gaming."
    },
    "mac_comparison_biased": {
        "title": "x86 vs ARM comparison ignores ecosystem — macOS optimized for Apple Silicon; Windows on ARM has compatibility issues; '10x faster' is cherry-picked",
        "recommendation": "macOS оптимизирован под Apple Silicon. Сравнение '10x faster' = cherry-picking одного бенчмарка. Проверяйте real-world tasks."
    },
    "workstation_overkill_misleading": {
        "title": "'Ultimate creative workstation' is overstated — RTX A6000 $4000+ is overkill for music/photo; Threadripper loses to M2 Ultra in single-thread",
        "recommendation": "RTX A6000 избыточен для музыки/фото. Threadripper проигрывает M2 Ultra в single-thread. Выбирайте под конкретные задачи."
    },
    "desktop_performance_false": {
        "title": "'Desktop-class performance' on laptop is false — mobile RTX 4070 ≈ desktop RTX 4060 Ti; TDP limited to 140W vs 200W desktop",
        "recommendation": "Mobile RTX 4070 140W ≈ desktop RTX 4060 Ti. Desktop class требует 200W+ TDP. Ноутбук не заменит десктоп."
    },
    "laptop_display_claim_false": {
        "title": "240Hz QHD on laptop is misleading — RTX 4070 Laptop cannot sustain 240fps in QHD; display outruns GPU capability",
        "recommendation": "RTX 4070 Laptop не выдаст 240fps в QHD в AAA играх. Дисплей обгоняет возможности GPU."
    },
    "price_context_missing": {
        "title": "Price without context is misleading — $500 excludes Windows, monitor, peripherals; real ready-to-play cost is $700-800+",
        "recommendation": "'$500' часто без Windows, монитора и периферии. Реальная цена 'готового к игре' ПК = $700-800+."
    },
    "ram_insufficient": {
        "title": "4GB RAM insufficient for modern gaming — Windows 11 alone uses 3-4GB; games crash or stutter; 16GB is minimum for 2026",
        "recommendation": "Windows 11 использует 3-4GB. 4GB RAM = постоянный pagefile и тормоза. Минимум для игр в 2026 = 16GB."
    },
    "multi_gpu_gaming_false": {
        "title": "'Each GPU runs games independently' is impossible — gaming uses 1 GPU; multi-GPU (SLI/CrossFire) is dead; virtualization requires GPU passthrough and CPU support",
        "recommendation": "Gaming использует 1 GPU. SLI/CrossFire мертвы. Virtualization + GPU passthrough требует серверный CPU с VT-d."
    },

    # === Generic ===
    "hidden_info": {
        "title": "Hidden information / important specs not disclosed — no model number, no serial, no batch code, warranty omitted, XMP/DOCP not mentioned",
        "recommendation": "Всегда требуйте полных спецификаций. Скрытая информация — главный признак обмана."
    },
    "false_claim": {
        "title": "Outright false claim / impossible specifications — cannot run Cyberpunk 2077 on Ultra, fake specs, physically impossible; verify with independent reviews",
        "recommendation": "Сверьтесь с независимыми обзорами и бенчмарками. Ищите видео с реальными тестами."
    },
    "thermal": {
        "title": "Thermal throttling / insufficient cooling — thin laptop <20mm cannot cool high TDP CPU/GPU; sustained performance lower than thicker chassis; check temps in reviews",
        "recommendation": "Тонкие корпусы (<20мм) не справляются с мощными CPU/GPU. Проверяйте температуры в обзорах."
    },

    # === Rule-based fallbacks for blind spots ===
    "fake_gpu_preorder": {
        "title": "Unreleased GPU pre-order scam — SKU does not exist as of 2026; specs are rumors, price is impossibly low; pre-order exploits buyer protection windows",
        "recommendation": "NVIDIA не анонсировала RTX 50xx серию. 'Official partner' легко подделать. Предзаказ с дальней датой отправки = классический скам."
    },
    "dlss4_fg_latency_omitted": {
        "title": "DLSS 4 Frame Generation adds input latency — 'doubles FPS' is misleading; interpolated frames increase lag 8-16ms; competitive play suffers",
        "recommendation": "Frame Generation создаёт интерполированные кадры, а не реальные. Input lag увеличивается на 8-16ms. Для competitive gaming используйте нативное разрешение."
    },
    "cloud_gaming_hidden_costs": {
        "title": "Cloud gaming has hidden costs and limitations — 'latency-free' is physically impossible; requires 50+ Mbps stable internet; subscription exceeds GPU purchase over 3 years",
        "recommendation": "Облачный гейминг требует стабильный интернет 50+ Мбит/с. Задержка минимум 20-40ms. Подписка за 3 года дороже покупки budget GPU."
    },
    "software_lock_in": {
        "title": "Artificial hardware restriction / software lock-in — feature artificially gated behind new hardware; could run on older devices but blocked by marketing decision",
        "recommendation": "Многие 'AI-фичи' могут работать на старом железе с dGPU. Требование NPU — маркетинговое решение, а не техническое ограничение."
    },
    "powerline_real_world_slow": {
        "title": "Powerline real-world speed far below theoretical — '2000Mbps' is PHY rate; actual throughput 150-300Mbps due to electrical noise, breakers, different phases",
        "recommendation": "Реальная скорость powerline = 150-300 Мбит/с. Электрический шум, автоматы и GFCI убивают сигнал. Для gaming используйте Ethernet."
    },
    "modular_cables_incompatible": {
        "title": "Modular cables are NOT standardized between brands — Corsair pinout differs from EVGA/Seasonic; using wrong cable destroys GPU/motherboard instantly",
        "recommendation": "Модульные кабели НЕ совместимы между брендами. 12V на 5V линии = мгновенное уничтожение компонентов. Используйте только родные кабели."
    },
    "counterfeit_cpu_ihs": {
        "title": "Counterfeit CPU with fake/empty IHS — writing on IHS mismatches series; CPU posts but shows 0°C and 0.5GHz in BIOS; dead die inside sealed package",
        "recommendation": "Проверяйте серийный номер и внешний вид IHS. Поддельные CPU показывают 0°C в BIOS. Покупайте только у авторизованных продавцов."
    },
    "driver_anticheat_ban": {
        "title": "Driver modification violates ToS and triggers anti-cheat bans — VAC, EAC, and other systems detect unauthorized drivers; risk of permanent account ban",
        "recommendation": "Модификация драйверов нарушает ToS NVIDIA/AMD и вызывает баны в онлайн-играх. Не используйте 'optimizer' software."
    },
    "ps5_comparison_false": {
        "title": "PC vs console comparison ignores optimization — consoles have custom GPU with game-specific optimization; 'beats PS5' claims ignore this advantage",
        "recommendation": "Консольные игры оптимизированы под фиксированное железо. PC с аналогичными specs часто проигрывает в стабильности."
    },
    "software_scareware": {
        "title": "Software is likely scareware/PUP/malware — fake scan results, crypto miner, or keylogger bundled with 'free optimizer'; classic malware distribution hook",
        "recommendation": "'Free performance boost' = классический hook для malware. Используйте только проверенный софт. Не скачивайте с неизвестных сайтов."
    },
}

# Теги релевантные для каждой категории
CATEGORY_TAGS = {
    "GPU": ["vram_issue", "bandwidth", "mining", "false_claim", "comparison_bias", "future_proof", "cherry_picking", "price_scam", "hidden_info", "sealed_box_fakeable", "bios_flash_scam", "custom_cooler_hidden", "cooler_quality_issue", "xe_cores_false_equivalence", "arc_compatibility_issues", "dlss_fg_latency_hidden", "rt_not_supported", "ai_claim_exaggerated", "used_price_suspicious"],
    "CPU": ["xeon_scam", "obsolete", "hidden_info", "price_scam", "false_claim", "thermal", "cherry_picking", "ddr5_misleading", "e_cores_hidden", "boost_clock_marketing", "kf_no_igpu", "pl2_hidden", "x3d_cherry_picking", "overclock_claim", "cpu_bottleneck", "threadripper_socket"],
    "RAM": ["xmp_hidden", "ddr5_misleading", "hidden_info", "price_scam", "comparison_bias", "ecc_reg_compatibility", "capacity_vs_speed_subjective", "soldered_ram_not_upgradeable", "xmp_lawsuit_history"],
    "SSD": ["qlc_hidden", "m2_confusion", "hidden_info", "price_scam", "false_claim", "obsolete", "random_iops_hidden", "ps5_compatibility_false", "warranty_no_brand", "sequential_speed_exaggeration", "directstorage_sata_bottleneck"],
    "PSU": ["psu_fake", "hidden_info", "price_scam", "false_claim", "thermal", "psu_efficiency_contradiction", "psu_peak_vs_continuous", "psu_12v_amp_missing", "ce_cert_fake", "pfc_missing", "proprietary_psu", "psu_insufficient_watts", "psu_fire_risk"],
    "Monitor": ["monitor_spec_impossible", "hidden_info", "price_scam", "false_claim", "hdmi_dp_bandwidth", "mprt_vs_gtg", "monitor_hdr_fake", "monitor_price_impossible", "panel_type_hidden"],
    "Motherboard": ["hidden_info", "price_scam", "ddr5_misleading", "xmp_hidden", "false_claim", "b_series_oc_false", "x670_b650_false_equivalence", "pcie5_gpu_false", "oc_not_guaranteed", "bios_mod_voids_warranty", "vrm_inadequate"],
    "Laptop": ["laptop_limits", "igpu_gaming_laptop", "thermal", "hidden_info", "price_scam", "ddr5_misleading", "thin_laptop_thermal_limit", "battery_gaming_short", "laptop_mobile_not_desktop", "soldered_ram_not_upgradeable", "mux_switch_omitted"],
    "Cooling": ["thermal", "case_cooling", "price_scam", "false_claim", "tdp_inflation", "aio_pump_noise_idle", "aio_threadripper_false", "nasa_paste_scam", "temp_drop_impossible", "liquid_metal_pad_contradiction", "cold_plate_material_hidden", "zero_thermal_impossible"],
    "Case": ["case_airflow_blocked", "gpu_clearance_issue", "case_silent_contradiction", "thermal", "price_scam"],
    "Audio": ["virtual_7_1_not_real", "digital_cable_scam", "cable_quality_irrelevant_digital", "price_scam", "hidden_info"],
    "Networking": ["wifi_speed_aggregated_misleading", "wifi_coverage_impossible", "powerline_speed_theoretical", "latency_impossible", "wifi_gaming_misleading", "price_scam", "hidden_info"],
    "Keyboard": ["aircraft_aluminum_hype", "polling_rate_irrelevant", "extreme_actuation_problematic", "genre_marketing_false", "mechanical_obsolete_false", "price_scam", "hidden_info"],
    "Mouse": ["dpi_interpolation_hype", "ultralight_structural_risk", "polling_rate_irrelevant", "extreme_actuation_problematic", "genre_marketing_false", "price_scam", "hidden_info"],
    "Software": ["fps_boost_impossible", "registry_cleaning_useless", "av_detection_unverified", "zero_system_impact_impossible", "ai_buzzword_scam", "predict_future_threats_impossible", "price_scam", "hidden_info"],
    "Storage": ["arm_transcoding_limited", "nas_ram_insufficient", "nas_network_bottleneck", "hdd_speed_varies_by_track", "shock_resistant_unverified", "capacity_calculation_misleading", "enterprise_claim_exaggerated", "usb_bottleneck_hdd", "hidden_info", "price_scam"],
    "Full PC": ["xeon_scam", "igpu_gaming_laptop", "obsolete", "false_claim", "price_scam", "hidden_info", "vram_issue", "ddr5_misleading", "laptop_limits", "budget_4k_pc_false", "ram_insufficient", "cpu_bottleneck", "mining_rig_gaming_lie", "workstation_overkill_misleading"],
    "CPU+GPU": ["vram_issue", "bandwidth", "xeon_scam", "false_claim", "cherry_picking", "price_scam", "hidden_info", "laptop_limits", "thermal", "mac_comparison_biased", "desktop_performance_false", "laptop_display_claim_false", "price_context_missing", "ram_insufficient", "multi_gpu_gaming_false", "budget_4k_pc_false", "workstation_overkill_misleading", "mining_rig_gaming_lie"],
    "Technology Comparison": ["comparison_bias", "cherry_picking", "ddr5_misleading", "m2_confusion", "hidden_info", "false_claim", "mac_comparison_biased", "sequential_speed_exaggeration", "directstorage_sata_bottleneck"],
}
