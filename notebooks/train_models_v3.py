#!/usr/bin/env python3
"""
TechTruth v2 — ML Model Training v3 (Smart Pipeline)
Стратегия: щедрые теги для покрытия + умный pipeline для фильтрации FP.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from collections import Counter

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss, jaccard_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multioutput import MultiOutputClassifier
import joblib

# ========== 1. Загрузка данных ==========
print("📊 Загрузка данных...")
with open('../tech_marketing_deception_test_cases.json', 'r', encoding='utf-8') as f:
    cases = json.load(f)

df = pd.DataFrame(cases)
print(f"Всего кейсов: {len(df)}")

# ========== 2. extract_tags v3: щедрые + новые теги ==========
def extract_tags(issues, category=""):
    """Щедрые heuristics для максимального покрытия + новые специфичные теги."""
    tags = set()
    for issue in issues:
        il = issue.lower()
        
        # === CPU ===
        if any(k in il for k in ['e-core', 'e cores', 'efficiency core', 'p-cores', 'e-cores']):
            tags.add('e_cores_hidden')
        
        # boost_clock_marketing: требуем GHz + boost/up_to context
        if any(k in il for k in ['up to', 'ghz', 'boost', 'turbo', 'single-core', 'all-core']):
            if 'cpu' in il or 'ghz' in il or 'core' in il or 'процессор' in il:
                tags.add('boost_clock_marketing')
        
        if any(k in il for k in ['kf', 'no igpu', 'integrated gpu', 'встроенная графика', 'без дискретной']):
            tags.add('kf_no_igpu')
        
        if any(k in il for k in ['pl2', 'turbo power', '253w', 'pl2 watts', 'power limit']):
            tags.add('pl2_hidden')
        
        if any(k in il for k in ['5800x3d', '7800x3d', 'v-cache', '3d v-cache', 'уничтожает', '90% игр']):
            tags.add('x3d_cherry_picking')
        
        if any(k in il for k in ['i9-13900k', 'i7-14700k', 'i5-13600k', 'overclock', '5.5ghz', 'bios mod']):
            if 'overclock' in il or '5.5' in il or 'bios' in il:
                tags.add('overclock_claim')
        
        if any(k in il for k in ['lga1151', 'lga 1151', 'obsolete socket', '7+ years old', '2012', 'ddr3']):
            tags.add('obsolete')
        
        # cpu_bottleneck: убрано общее "bottleneck" без контекста
        if any(k in il for k in ['2-core', '2 core', 'celeron', 'g5905', 'bottleneck']) and any(k in il for k in ['cpu', 'gpu', 'rtx', 'feed', 'cannot']):
            tags.add('cpu_bottleneck')
        
        if any(k in il for k in ['threadripper', 'strx4', 'swrx8']):
            tags.add('threadripper_socket')
        
        # ipc_synthetic_exaggerated: NEW
        if 'ipc' in il and any(k in il for k in ['synthetic', 'specint', 'does not translate', 'gaming']):
            tags.add('ipc_synthetic_exaggerated')
        
        # counterfeit_cpu_ihs: NEW
        if any(k in il for k in ['ihs', 'empty die', '0°c', '0.5ghz', 'поддельный', 'counterfeit']) and 'cpu' in il:
            tags.add('counterfeit_cpu_ihs')
            
        # === GPU ===
        if any(k in il for k in ['bios flash', 'перепрошивка', 'flashed', 'gtx 750', 'gtx 1050']):
            tags.add('bios_flash_scam')
        
        if any(k in il for k in ['sealed box', 'brand new sealed', 'пломбы', 'коробка']):
            tags.add('sealed_box_fakeable')
        
        if any(k in il for k in ['lightly used', 'mining', 'майнинг', '3 months', '6 months']):
            tags.add('mining')
        
        if any(k in il for k in ['custom cooler', 'шрауд', 'hidden pcb', 'кулер скрывает']):
            tags.add('custom_cooler_hidden')
        
        # cooler_quality_issue: убрано "thermal" как standalone trigger
        if any(k in il for k in ['msi ventus', 'cooler design', 'junction temp', 'insufficient cooling']):
            tags.add('cooler_quality_issue')
        
        if any(k in il for k in ['xe-core', 'xe cores', '4096 ядер', 'cuda cores']):
            tags.add('xe_cores_false_equivalence')
        
        if any(k in il for k in ['arc', 'a770', 'a750', 'intel arc', 'дискретная видеокарта intel']):
            if 'dx9' in il or 'dx10' in il or 'совместимость' in il or 'compatible' in il or 'driver' in il:
                tags.add('arc_compatibility_issues')
        
        if any(k in il for k in ['dlss', 'fsr', 'frame generation', ' latency']):
            if 'omitted' in il or 'hidden' in il or 'игнорируется' in il or 'добавляет латентность' in il:
                tags.add('dlss_fg_latency_hidden')
        
        if any(k in il for k in ['rtx 3050', 'gtx 1650', 'same experience', 'same performance', 'identical']):
            if 'same' in il or 'identical' in il or 'same experience' in il:
                tags.add('comparison_bias')
        
        if any(k in il for k in ['vulkan', 'single test', 'one game', 'cherry-pick']):
            tags.add('cherry_picking')
        
        if any(k in il for k in ['ray tracing', 'rt core', 'rt performance']):
            if 'cannot' in il or 'не поддерживает' in il or 'no rt' in il:
                tags.add('rt_not_supported')
        
        if any(k in il for k in ['4k gaming', '4к игр', 'gaming 4k']):
            if 'vram' in il or '8gb' in il or '4gb' in il or 'cannot' in il:
                tags.add('vram_issue')
        
        if any(k in il for k in ['128-bit', '256-bit', 'bus width', 'пропускная способность']):
            tags.add('bandwidth')
        
        if any(k in il for k in ['ai ready', 'ai capable', 'neural', 'deep learning']):
            if '3050' in il or 'low' in il or 'insufficient' in il:
                tags.add('ai_claim_exaggerated')
        
        if any(k in il for k in ['future-proof', 'future proof', 'будущее', 'не устареет']):
            tags.add('future_proof')
        
        # fake_gpu_preorder: NEW
        if any(k in il for k in ['rtx 5080', 'rtx 5090', 'pre-order', 'pre order', 'ships february', 'ships april']):
            tags.add('fake_gpu_preorder')
        
        # igpu_cannot_aaa: NEW
        if any(k in il for k in ['intel hd graphics', 'uhd graphics', 'igpu', 'integrated gpu']) and any(k in il for k in ['cyberpunk', 'aaa', 'modern games', 'не запустит']):
            tags.add('igpu_cannot_aaa')
            
        # === RAM ===
        if any(k in il for k in ['xmp', 'plug and play', 'jedec', 'oc required', '3600mhz', '5200mhz']):
            tags.add('xmp_hidden')
        
        # ddr5_misleading: более точный — требуем misleading claim
        if any(k in il for k in ['ddr5', 'ddr4', 'twice faster', '2x faster', 'в 2 раза', 'вдвое']) and any(k in il for k in ['misleading', 'scam', 'вдвое быстрее', 'beats']):
            tags.add('ddr5_misleading')
        
        if any(k in il for k in ['ecc', 'registered', 'reg', 'server ram']):
            tags.add('ecc_reg_compatibility')
        
        if any(k in il for k in ['more capacity beats', 'capacity vs speed']):
            tags.add('capacity_vs_speed_subjective')
        
        if any(k in il for k in ['soldered', 'lpddr', 'не апгрейдится', 'cannot upgrade']):
            tags.add('soldered_ram_not_upgradeable')
        
        if any(k in il for k in ['g.skill', 'lawsuit', 'settlement', 'судебный иск']):
            tags.add('xmp_lawsuit_history')
            
        # === SSD ===
        if any(k in il for k in ['qlc', 'slc cache', 'sustained write', 'qlc nand']):
            tags.add('qlc_hidden')
        
        if any(k in il for k in ['m.2', 'nvme', 'sata', 'form factor', 'm2']):
            if 'sata' in il or '550' in il or 'form factor' in il:
                tags.add('m2_confusion')
        
        if any(k in il for k in ['random iops', 'game loading', 'sequential', 'boot time']):
            tags.add('random_iops_hidden')
        
        if any(k in il for k in ['ps5 compatible', 'ps5 compatibility', '5500mb/s']):
            tags.add('ps5_compatibility_false')
        
        if any(k in il for k in ['5-year warranty', 'warranty', 'no-name', 'без сайта']):
            tags.add('warranty_no_brand')
        
        if any(k in il for k in ['10x faster', 'ten times', 'sequential only']):
            tags.add('sequential_speed_exaggeration')
        
        if any(k in il for k in ['directstorage', 'sata iii', 'sata 3', 'saturate']):
            tags.add('directstorage_sata_bottleneck')
        
        if any(k in il for k in ['$45', '$50', '2tb', 'fake capacity', 'capacity scam']):
            tags.add('price_scam')
            
        # === PSU ===
        if any(k in il for k in ['80 plus', 'titanium', 'platinum', 'gold', 'bronze', 'efficiency']):
            if 'fake' in il or 'efficiency' in il or '85%' in il or '87%' in il or 'поддельный' in il:
                tags.add('psu_efficiency_contradiction')
        
        if any(k in il for k in ['titanium', '$40', '1000w', 'physically impossible']):
            tags.add('psu_fake')
        
        if any(k in il for k in ['peak power', 'continuous', 'peak или continuous']):
            tags.add('psu_peak_vs_continuous')
        
        if any(k in il for k in ['12v rail', '12v amp', 'amperage', '25a']):
            tags.add('psu_12v_amp_missing')
        
        if any(k in il for k in ['ce certified', 'ce marking', 'сертификат']):
            tags.add('ce_cert_fake')
        
        if any(k in il for k in ['active pfc', 'pfc', 'group regulation', 'групповая стабилизация']):
            tags.add('pfc_missing')
        
        if any(k in il for k in ['custom power', 'proprietary', 'optimized for our chassis', 'non-standard']):
            tags.add('proprietary_psu')
        
        if any(k in il for k in ['rtx 4090', '850w', 'fire risk', 'dangerous']):
            if 'psu' in il or 'power supply' in il or 'блок питания' in il:
                tags.add('psu_insufficient_watts')
        
        if any(k in il for k in ['fire risk', 'пожар', 'cheap capacitor', 'взорваться']):
            tags.add('psu_fire_risk')
            
        # === Monitor ===
        if any(k in il for k in ['hdmi 2.0', 'hdmi 2.1', 'dp 1.2', 'dp 1.4', 'displayport']):
            if 'bandwidth' in il or '165hz' in il or '240hz' in il or '1440p' in il or '4k' in il:
                tags.add('hdmi_dp_bandwidth')
        
        if any(k in il for k in ['1ms', 'mprt', 'gtg', 'response time']):
            tags.add('mprt_vs_gtg')
        
        if any(k in il for k in ['hdr1000', 'hdr400', 'hdr10', 'fake hdr']):
            tags.add('monitor_hdr_fake')
        
        if any(k in il for k in ['qd-oled', 'oled', '$199', '$399', 'impossible price']):
            tags.add('monitor_price_impossible')
        
        if any(k in il for k in ['tn panel', 'ips panel', 'va panel', 'panel type', 'тип панели']):
            tags.add('panel_type_hidden')
        
        if any(k in il for k in ['32', '27', '4k 144hz', '4k 240hz']):
            if 'price' in il or '$' in issue or 'невозможно' in il:
                tags.add('monitor_spec_impossible')
        
        # hdmi_165hz_limit: NEW
        if 'hdmi 2.0' in il and '165hz' in il:
            tags.add('hdmi_165hz_limit')
            
        # === Cooling ===
        if any(k in il for k in ['tdp', '350w', '500w', 'thermal design']):
            if 'support' in il or 'cool' in il or 'aio' in il:
                tags.add('tdp_inflation')
        
        if any(k in il for k in ['20dba', '15dba', 'silent pump', 'quiet pump']):
            tags.add('aio_pump_noise_idle')
        
        if any(k in il for k in ['threadripper', 'cools any cpu']):
            tags.add('aio_threadripper_false')
        
        if any(k in il for k in ['nasa', 'moon dust', 'apollo', 'nasa-grade']):
            tags.add('nasa_paste_scam')
        
        if any(k in il for k in ['lowers temps', '-15°c', '-25°c', 'temperature drop']):
            tags.add('temp_drop_impossible')
        
        if any(k in il for k in ['liquid metal pad', 'pad.*liquid metal']):
            tags.add('liquid_metal_pad_contradiction')
        
        if any(k in il for k in ['cold plate', 'алюминий', 'aluminum', 'copper', 'медь']):
            tags.add('cold_plate_material_hidden')
        
        if any(k in il for k in ['zero thermal', 'no thermal throttling']):
            tags.add('zero_thermal_impossible')
            
        # === Case ===
        if any(k in il for k in ['glass front', 'tempered glass', 'airflow', 'sealed case']):
            tags.add('case_airflow_blocked')
        
        if any(k in il for k in ['rtx 4090', 'gpu clearance', '336mm', 'does not fit']):
            tags.add('gpu_clearance_issue')
        
        if any(k in il for k in ['whisper quiet', 'silent case', 'sound dampened']):
            if 'glass' in il or 'foam' in il:
                tags.add('case_silent_contradiction')
                
        # === Laptop ===
        if any(k in il for k in ['gaming laptop', 'игровой ноутбук', 'gaming anywhere']):
            if 'uhd' in il or 'iris' in il or 'arc graphics' in il or 'integrated' in il:
                tags.add('igpu_gaming_laptop')
        
        if any(k in il for k in ['18mm', '20mm', 'thin', 'тонкий', 'sustained performance']):
            tags.add('thin_laptop_thermal_limit')
        
        if any(k in il for k in ['battery', '1-2 hours', 'батарея', 'на батарее']):
            tags.add('battery_gaming_short')
        
        if any(k in il for k in ['laptop', 'mobile gpu', 'laptop gpu', 'mobile rtx']):
            if 'desktop' in il or 'not equal' in il or 'performance gap' in il:
                tags.add('laptop_mobile_not_desktop')
        
        if any(k in il for k in ['soldered ram', 'lpddr5x', 'не апгрейдится']):
            tags.add('soldered_ram_not_upgradeable')
        
        if any(k in il for k in ['mux', 'optimus', 'dedicated gpu', 'igpu']):
            tags.add('mux_switch_omitted')
            
        # === Audio ===
        if any(k in il for k in ['7.1 surround', 'virtual surround', 'hrtf']):
            tags.add('virtual_7_1_not_real')
        
        if any(k in il for k in ['usb cable', 'digital cable', 'improves audio', 'jitter']):
            tags.add('digital_cable_scam')
        
        if any(k in il for k in ['oxygen-free', 'ofc', 'copper cable', 'digital signal']):
            tags.add('cable_quality_irrelevant_digital')
        
        # audio_usb_latency: NEW
        if 'latency' in il and any(k in il for k in ['wired', 'usb', 'headset', 'audio']) and any(k in il for k in ['zero', 'imperceptible', 'not truly']):
            tags.add('audio_usb_latency')
            
        # === Networking ===
        if any(k in il for k in ['11000mbps', '6000mbps', 'total speed', 'aggregated']):
            tags.add('wifi_speed_aggregated_misleading')
        
        if any(k in il for k in ['10000 sq ft', '30000 sq ft', 'coverage', 'eliminates dead']):
            tags.add('wifi_coverage_impossible')
        
        if any(k in il for k in ['powerline', '2000mbps']):
            tags.add('powerline_speed_theoretical')
        
        if any(k in il for k in ['eliminate lag', 'reduce ping', 'zero latency']):
            tags.add('latency_impossible')
        
        if any(k in il for k in ['pro gamer', 'esports', 'wired ethernet']):
            tags.add('wifi_gaming_misleading')
            
        # === Keyboard / Mouse ===
        if any(k in il for k in ['aircraft-grade', 'aerospace', '6061 aluminum']):
            tags.add('aircraft_aluminum_hype')
        
        if any(k in il for k in ['8khz', 'polling rate', '1ms response']):
            if 'typing' in il or 'human reaction' in il or 'irrelevant' in il:
                tags.add('polling_rate_irrelevant')
        
        if any(k in il for k in ['0.1mm', '0.2mm', 'actuation']):
            tags.add('extreme_actuation_problematic')
        
        if any(k in il for k in ['25,000 dpi', '35,000 dpi', 'sensor native']):
            tags.add('dpi_interpolation_hype')
        
        if any(k in il for k in ['45g', 'ultralight', 'structural integrity', 'shell flex']):
            tags.add('ultralight_structural_risk')
        
        if any(k in il for k in ['analog input', 'fps and moba', 'genre optimized']):
            tags.add('genre_marketing_false')
        
        if any(k in il for k in ['mechanical obsolete', 'obsolete keyboard']):
            tags.add('mechanical_obsolete_false')
            
        # === Software ===
        if any(k in il for k in ['fps boost', '+50% fps', '+40% fps', 'boost your fps']):
            tags.add('fps_boost_impossible')
        
        if any(k in il for k in ['registry', 'registry clean', 'fix registry']):
            tags.add('registry_cleaning_useless')
        
        if any(k in il for k in ['99.9% detection', '100% detection', 'av-test', 'av-comparatives']):
            tags.add('av_detection_unverified')
        
        if any(k in il for k in ['zero system impact', 'no impact', 'lighter than defender']):
            tags.add('zero_system_impact_impossible')
        
        if any(k in il for k in ['neural network', 'ai fps', 'ai boost']):
            tags.add('ai_buzzword_scam')
        
        if any(k in il for k in ['predict threats', 'future threats', 'before they exist']):
            tags.add('predict_future_threats_impossible')
        
        # driver_anticheat_ban: NEW
        if any(k in il for k in ['driver modification', 'anti-cheat', 'vac', 'eac', 'tos', 'eula']):
            tags.add('driver_anticheat_ban')
        
        # software_scareware: NEW
        if any(k in il for k in ['pup', 'scareware', 'fake scan', 'crypto miner', 'keylogger', 'malware']):
            tags.add('software_scareware')
            
        # === Storage / NAS / HDD ===
        if any(k in il for k in ['arm cpu', 'quad-core arm', 'plex', 'transcoding']):
            tags.add('arm_transcoding_limited')
        
        if any(k in il for k in ['2gb ram', 'nas ram', 'zfs', 'heavy multitasking']):
            tags.add('nas_ram_insufficient')
        
        if any(k in il for k in ['1gbe', 'dual 1gbe', 'single connection', '110mb/s']):
            tags.add('nas_network_bottleneck')
        
        if any(k in il for k in ['140mb/s', 'hdd speed', 'outer tracks', 'inner tracks']):
            tags.add('hdd_speed_varies_by_track')
        
        if any(k in il for k in ['shock resistant', 'mil-std', 'drop height']):
            if 'without' in il or 'no rating' in il or 'маркетинговый' in il:
                tags.add('shock_resistant_unverified')
        
        if any(k in il for k in ['5tb', '100+ games', '40-50 games', 'game size']):
            tags.add('capacity_calculation_misleading')
        
        if any(k in il for k in ['enterprise features', 'enterprise', 'серверные функции']):
            if 'arm' in il or 'home' in il or 'бюджет' in il:
                tags.add('enterprise_claim_exaggerated')
        
        # usb_bottleneck_hdd: более точный — требуем explicit USB + HDD context
        if any(k in il for k in ['usb 3.0', '5gbps', 'bottleneck', 'hdd bottleneck']) and 'hdd' in il:
            tags.add('usb_bottleneck_hdd')
            
        # === Motherboard ===
        if any(k in il for k in ['b650', 'b760', 'overclock', 'z790', 'z690']):
            if 'overclock' in il and 'b' in il:
                tags.add('b_series_oc_false')
        
        if any(k in il for k in ['x670', 'same vrm', 'same pcie', 'same ram', 'dual chipset']):
            tags.add('x670_b650_false_equivalence')
        
        if any(k in il for k in ['pcie 5.0', 'gpu.*pcie 5', 'm.2 pcie 5']):
            tags.add('pcie5_gpu_false')
        
        if any(k in il for k in ['ddr5 6400', 'oc)', 'overclocking memory']):
            tags.add('oc_not_guaranteed')
        
        if any(k in il for k in ['bios mod', 'voids warranty', 'brick', 'warranty void']):
            tags.add('bios_mod_voids_warranty')
        
        if any(k in il for k in ['vrm', '4-layer pcb', 'vrm overheating', 'heatsink']):
            tags.add('vrm_inadequate')
            
        # === CPU+GPU combos / Full PC ===
        if any(k in il for k in ['mining rig', '6x gpu', 'riser', 'gaming conversion']):
            tags.add('mining_rig_gaming_lie')
        
        if any(k in il for k in ['$500', '4k gaming pc', '4k/60fps', 'smoother than ps5']):
            tags.add('budget_4k_pc_false')
        
        if any(k in il for k in ['10x faster', 'm2 ultra', 'mac pro', 'apple silicon']):
            tags.add('mac_comparison_biased')
        
        if any(k in il for k in ['threadripper', 'rtx a6000', 'creative workstation', '$8000']):
            tags.add('workstation_overkill_misleading')
        
        if any(k in il for k in ['desktop-class performance', 'desktop replacement', 'desktop performance']):
            if 'laptop' in il or 'mobile' in il:
                tags.add('desktop_performance_false')
        
        if any(k in il for k in ['240hz qhd', 'qhd 240hz', 'laptop display']):
            tags.add('laptop_display_claim_false')
        
        if any(k in il for k in ['price not included', 'без учета', 'no monitor', 'no windows', 'peripherals']):
            tags.add('price_context_missing')
        
        if any(k in il for k in ['4gb ddr4', '8gb ddr4', 'pagefile', 'insufficient ram']):
            tags.add('ram_insufficient')
        
        if any(k in il for k in ['6x rtx', '1 gpu', 'pcie x1', 'riser', 'independently']):
            tags.add('multi_gpu_gaming_false')
        
        # ps5_comparison_false: NEW
        if 'ps5' in il and any(k in il for k in ['beats', 'destroys', 'smoother than', 'better than']):
            tags.add('ps5_comparison_false')
        
        # adobe_trial_scam: NEW
        if 'adobe' in il and any(k in il for k in ['trial', '1-month', 'bundle', 'includes']):
            tags.add('adobe_trial_scam')
        
        # subscription_more_expensive: NEW
        if any(k in il for k in ['$30/month', '$50/month', '$20/month', 'per month', 'в месяц']) and any(k in il for k in ['cloud', 'subscription', 'rent']):
            tags.add('subscription_more_expensive')
        
        # drm_cloud_block: NEW
        if any(k in il for k in ['drm', 'anti-cheat', 'eac', 'vac']) and 'cloud' in il:
            tags.add('drm_cloud_block')
            
        # === Generic catch-alls (с более точными heuristics) ===
        
        # false_claim: generous catch-all for impossible/false claims
        if any(k in il for k in ['false claim', 'impossible', 'невозможно', 'cannot run', 'не запустит', 'откровенная ложь', 'не справляется']):
            tags.add('false_claim')
        
        # hidden_info: generous catch-all for omitted specs
        if any(k in il for k in ['hidden', 'не указан', 'not mentioned', 'omitted', 'not disclosed', 'no model', 'no serial']):
            tags.add('hidden_info')
        
        # price_scam: требуем explicit price + scam indicator
        if any(k in il for k in ['price too low', 'подозрительно низко', 'impossibly low', 'only $', 'всего за']):
            if any(k in il for k in ['$', 'цена', 'price', 'дешево']):
                tags.add('price_scam')
        
        # warranty_no_brand: уже выше
        if any(k in il for k in ['warranty', 'гарантия']) and any(k in il for k in ['no-name', 'без сайта', 'от кого', 'who honors']):
            tags.add('warranty_no_brand')
        
        # counterfeit: требуем explicit counterfeit indicator
        if any(k in il for k in ['counterfeit', 'подделка', 'поддельный', 'fake unit', 'replicated']):
            tags.add('counterfeit')
        
    return list(tags)


# Применяем
df['issue_tags'] = df.apply(lambda row: extract_tags(row['expected_issues'], row['category']), axis=1)

# Статистика тегов
all_tags = [tag for tags in df['issue_tags'] for tag in tags]
tag_counts = Counter(all_tags)
print(f"\nВсего уникальных тегов: {len(tag_counts)}")
print("Топ-20 тегов по частоте:")
for tag, cnt in tag_counts.most_common(20):
    bar = "█" * (cnt // 2)
    print(f"  {tag}: {cnt} {bar}")

# ========== 3. Фильтрация тегов ==========
min_tag_freq = 4
valid_tags = {tag for tag, cnt in tag_counts.items() if cnt >= min_tag_freq}
filtered_out = [tag for tag, cnt in tag_counts.items() if cnt < min_tag_freq]
print(f"\nОтфильтровано редких тегов (<{min_tag_freq}): {len(filtered_out)}")
print(f"Осталось валидных тегов: {len(valid_tags)}")
if filtered_out:
    print(f"Удалены: {', '.join(filtered_out)}")

df['issue_tags_filtered'] = df['issue_tags'].apply(lambda tags: [t for t in tags if t in valid_tags])

# Проверяем кейсы без тегов
no_tags = df[df['issue_tags_filtered'].apply(len) == 0]
print(f"\nКейсов без тегов после фильтрации: {len(no_tags)}")
for _, row in no_tags.iterrows():
    print(f"  {row['id']}: {row['category']} — {row['ad_text'][:60]}")

# ========== 4. Классификация типа обмана ==========
print("\n🔬 Обучение классификатора типа обмана...")
X = df['ad_text']
y_type = df['type']

X_train, X_test, y_train, y_test = train_test_split(
    X, y_type, test_size=0.2, random_state=42, stratify=y_type
)

type_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 3),
        min_df=3,
        stop_words='english'
    )),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, C=0.7))
])

type_pipeline.fit(X_train, y_train)
y_pred = type_pipeline.predict(X_test)

print(f"F1-macro (test): {f1_score(y_test, y_pred, average='macro'):.3f}")
cv_scores = cross_val_score(type_pipeline, X, y_type, cv=5, scoring='f1_macro')
print(f"CV F1-macro: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

# ========== 5. Классификация категории ==========
print("\n🔬 Обучение классификатора категории...")
y_cat = df['category']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
)

cat_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,3), min_df=3, stop_words='english')),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, C=0.7))
])

cat_pipeline.fit(X_train_c, y_train_c)
y_pred_c = cat_pipeline.predict(X_test_c)

print(f"F1-macro (test): {f1_score(y_test_c, y_pred_c, average='macro'):.3f}")
cv_scores_c = cross_val_score(cat_pipeline, X, y_cat, cv=5, scoring='f1_macro')
print(f"CV F1-macro: {cv_scores_c.mean():.3f} (+/- {cv_scores_c.std()*2:.3f})")

# ========== 6. Multi-label issue detection ==========
print("\n🔬 Обучение multi-label детектора issue'ов...")

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df['issue_tags_filtered'])

X_train_m, X_test_m, Y_train_m, Y_test_m = train_test_split(X, Y, test_size=0.2, random_state=42)

issue_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,3), min_df=3, stop_words='english')),
    ('clf', MultiOutputClassifier(
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, C=0.7)
    ))
])

issue_pipeline.fit(X_train_m, Y_train_m)
Y_pred_m = issue_pipeline.predict(X_test_m)

print(f"Hamming Loss: {hamming_loss(Y_test_m, Y_pred_m):.3f}")
print(f"Jaccard Score (samples): {jaccard_score(Y_test_m, Y_pred_m, average='samples', zero_division=0):.3f}")

print("\nPer-tag F1 (top 30):")
tag_f1s = []
for i, tag in enumerate(mlb.classes_):
    f1 = f1_score(Y_test_m[:, i], Y_pred_m[:, i], zero_division=0)
    tag_f1s.append((tag, f1))
tag_f1s.sort(key=lambda x: x[1], reverse=True)
for tag, f1 in tag_f1s[:30]:
    print(f"  {tag}: {f1:.3f}")

# ========== 7. Сохранение ==========
print("\n💾 Сохранение моделей...")
Path('../models').mkdir(exist_ok=True)
joblib.dump(type_pipeline, '../models/deception_type_clf.pkl')
joblib.dump(cat_pipeline, '../models/category_clf.pkl')
joblib.dump(issue_pipeline, '../models/issue_tag_clf.pkl')
joblib.dump(mlb, '../models/issue_tag_binarizer.pkl')

metadata = {
    'n_cases': len(df),
    'type_classes': list(type_pipeline.classes_),
    'category_classes': list(cat_pipeline.classes_),
    'issue_tags': list(mlb.classes_),
    'type_f1_macro': float(cv_scores.mean()),
    'category_f1_macro': float(cv_scores_c.mean()),
    'tag_frequencies': dict(tag_counts.most_common()),
}
with open('../models/metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print("\n✅ Готово! Модели сохранены в ../models/")
print(f"   Тип обмана: F1={cv_scores.mean():.3f}")
print(f"   Категория:  F1={cv_scores_c.mean():.3f}")
print(f"   Issue tags: {len(mlb.classes_)} тегов")
