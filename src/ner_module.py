"""
TechTruth v2 — Universal NER Module
Multi-tier extraction for ALL hardware categories:
GPU, CPU, RAM, PSU, SSD, Monitor, Motherboard, Cooler, Case, Laptop, Peripherals
Handles natural queries and marketing texts in English and Russian.
"""

import re
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ExtractedSpec:
    spec_type: str
    value: Any
    raw_text: str
    confidence: float = 1.0


class RuleBasedExtractor:
    """Universal rule-based extractor for all component types."""

    # === GPU patterns ===
    GPU_PATTERNS = [
        r"RTX\s*50(?:90|80|70|60)\s*(?:Ti|SUPER)?",
        r"RTX\s*40(?:90|80|70|60|50)\s*(?:Ti|SUPER)?",
        r"RTX\s*30(?:90|80|70|60|50)\s*(?:Ti|SUPER)?",
        r"GTX\s*\d{3,4}\s*(?:Ti|SUPER)?",
        r"RX\s*\d{4}\s*(?:XT|XTX|GRE)?",
        r"R(?:9|7)\s*\d{3}X?",
        r"Arc\s*[AB]\d{3,4}",
        r"(?:GeForce|Radeon|Graphics?\s*Card)",
        r"Quadro\s*(?:RTX|P|K)\s*\d{4}",
    ]

    # === CPU patterns ===
    CPU_PATTERNS = [
        r"i[3579]-\d{4,5}[KFHXBP]*(?:F)?",
        r"Core\s*Ultra\s*\d+",
        r"Ryzen\s*(?:[579])\s*\d{4}X?3D?",
        r"Threadripper\s*\d+",
        r"Apple\s*M[1234](?:\s*(?:Pro|Max|Ultra))?",
        r"Snapdragon\s*X\s*(?:Elite|Plus)",
        r"Xeon\s*(?:E5|E3|W|D)-\d{4}\s*v?\d?",
        r"Xeon\b",
        r"Celeron\s*(?:G|N|J)?\d{3,4}",
        r"Pentium\s*G\d{4}",
        r"Intel\s*N\d{3,4}",
        r"Atom\s*[A-Z]?\d{4}",
    ]

    # === RAM patterns ===
    RAM_PATTERNS = [
        r"(\d{1,3})\s*GB\s*(DDR[45]|LPDDR[45X])",
        r"(DDR[45])\s*(\d{1,3})\s*GB",
        r"(\d{1,3})\s*Г[БB]\s*ОЗУ",
        r"(\d{1,3})\s*GB\s*RAM",
        r"(\d{1,3})\s*Г[БB]\s*RAM",
        r"(\d{1,3})\s*Г[БB]\s*DDR[45]",
        r"(\d{1,3})\s*GB\s*(?:DDR[45X])?\s*(?:Memory|ОЗУ|память)",
    ]

    # === PSU patterns ===
    PSU_PATTERNS = [
        r"(\d{3,4})\s*(?:W|Вт|ватт|Watt)",
        r"(\d{3,4})W",
    ]

    # === Storage patterns ===
    SSD_PATTERNS = [
        r"(\d{1,4})\s*(GB|TB|gb|tb|Gb|Tb)\s*(NVMe|SSD|HDD|M\.2)",
        r"(NVMe|SSD)\s*(\d{1,4})\s*(GB|TB|gb|tb|Gb|Tb)",
        r"(\d{1,4})\s*(GB|TB|gb|tb|Gb|Tb)\s*(?:M\.2|2280|2230)",
    ]

    # === Monitor patterns ===
    MONITOR_PATTERNS = [
        r"(\d{2,3})\s*(?:\"|inch|дюйм)",
        r"(4K|2K|1440p|1080p|Ultrawide|Ultra\s*Wide|UWQHD)",
        r"(\d{3})\s*Hz",
        r"(IPS|VA|TN|OLED|QD-OLED|Mini\s*LED|ADS)",
        r"(HDR\d{3,4})",
    ]

    # === Motherboard patterns ===
    MB_CHIPSET_PATTERNS = [
        r"(Z\d{3}|B\d{3}|X\d{3}|H\d{3}|A\d{3})",
    ]

    # === Generic spec patterns (bilingual) ===
    VRAM_PATTERN = r"(\d+)\s*(?:GB|ГБ|Гб|gb)\s*(?:GDDR[567X]|DDR[45]|HBM[23])?"
    BUS_WIDTH_PATTERN = r"(\d+)\s*[-]?\s*(?:bit|бит)"
    BANDWIDTH_PATTERN = r"(\d+)\s*(?:GB/s|ГБ/с|GB/s|Гб/с)"
    TDP_PATTERN = r"(\d+)\s*(?:W|Вт|ватт|Watt)"
    PRICE_PATTERN = r"[\$€£]\s*(\d{1,5})|(\d{1,5})\s*(?:USD|EUR|€|\$|₽|руб)"
    CORES_PATTERN = r"(\d+)\s*(?:cores?|ядер|потоков|threads?)"
    FREQ_PATTERN = r"(\d+\.?\d*)\s*(?:GHz|ГГц|MHz|МГц)"
    CACHE_PATTERN = r"(\d+)\s*(?:MB|МБ|GB|ГБ)\s*(?:Cache|Кэш|L[23])?"
    RESPONSE_TIME_PATTERN = r"(\d+)\s*ms"

    # === Tech features / claims ===
    TECH_FEATURES = [
        "DLSS", "FSR", "XeSS", "Ray Tracing", "Ray-Tracing", "Path Tracing",
        "AI", "AI-Ready", "AI Ready", "AI Boost", "Neural", "Tensor",
        "Frame Generation", "Reflex", "G-SYNC", "FreeSync", "VRR",
        "NPU", "Copilot+", "Copilot Plus",
    ]

    RESOLUTION_CLAIMS = [
        "4K", "4k", "2160p", "1440p", "2K", "1080p", "8K", "2160p",
        "Full HD", "Quad HD", "Ultra HD", "UHD",
    ]

    # === 80 Plus patterns ===
    EIGHTY_PLUS_PATTERN = r"80\s*Plus\s*(?:White|Bronze|Silver|Gold|Platinum|Titanium)"

    def extract(self, text: str) -> list[ExtractedSpec]:
        specs = []
        text_lower = text.lower()

        # GPU
        gpu_name = self._extract_gpu_name(text)
        if gpu_name:
            specs.append(ExtractedSpec("gpu_name", gpu_name, gpu_name))

        # CPU
        cpu_name = self._extract_cpu_name(text)
        if cpu_name:
            specs.append(ExtractedSpec("cpu_name", cpu_name, cpu_name))

        # RAM
        ram_match = None
        for pattern in self.RAM_PATTERNS:
            ram_match = re.search(pattern, text, re.IGNORECASE)
            if ram_match:
                break
        if ram_match:
            groups = ram_match.groups()
            cap = None
            type_ = None
            for g in groups:
                if g is None:
                    continue
                if g.upper().startswith("DDR"):
                    type_ = g
                elif g.isdigit():
                    cap = int(g)
            if cap is None and groups:
                cap = int(groups[0])
            if cap is not None:
                specs.append(ExtractedSpec("ram_gb", cap, ram_match.group(0)))
            if type_:
                specs.append(ExtractedSpec("ram_type", type_, ram_match.group(0)))

        # PSU wattage
        psu_match = re.search(self.PSU_PATTERNS[0], text, re.IGNORECASE)
        if psu_match:
            specs.append(ExtractedSpec("psu_watts", int(psu_match.group(1)), psu_match.group(0)))

        # Storage
        for pattern in self.SSD_PATTERNS:
            stor_match = re.search(pattern, text, re.IGNORECASE)
            if stor_match:
                # Try to extract capacity and unit
                cap_str = None
                unit = "GB"
                for g in stor_match.groups():
                    if g and g.isdigit():
                        cap_str = g
                    elif g and ("TB" in g.upper() or "GB" in g.upper()):
                        unit = g.upper()
                if cap_str:
                    cap = int(cap_str)
                    if "TB" in unit:
                        cap *= 1000
                    specs.append(ExtractedSpec("storage_gb", cap, stor_match.group(0)))
                break

        # Monitor size
        size_match = re.search(self.MONITOR_PATTERNS[0], text, re.IGNORECASE)
        if size_match:
            specs.append(ExtractedSpec("monitor_size", int(size_match.group(1)), size_match.group(0)))

        # Monitor refresh
        refresh_match = re.search(self.MONITOR_PATTERNS[2], text, re.IGNORECASE)
        if refresh_match:
            specs.append(ExtractedSpec("refresh_hz", int(refresh_match.group(1)), refresh_match.group(0)))

        # Monitor panel
        panel_match = re.search(self.MONITOR_PATTERNS[3], text, re.IGNORECASE)
        if panel_match:
            specs.append(ExtractedSpec("panel_type", panel_match.group(1), panel_match.group(0)))

        # HDR
        hdr_match = re.search(self.MONITOR_PATTERNS[4], text, re.IGNORECASE)
        if hdr_match:
            specs.append(ExtractedSpec("hdr", hdr_match.group(1), hdr_match.group(0)))

        # Chipset
        chipset_match = re.search(self.MB_CHIPSET_PATTERNS[0], text, re.IGNORECASE)
        if chipset_match:
            specs.append(ExtractedSpec("chipset", chipset_match.group(1).upper(), chipset_match.group(0)))

        # 80 Plus
        eighty_match = re.search(self.EIGHTY_PLUS_PATTERN, text, re.IGNORECASE)
        if eighty_match:
            specs.append(ExtractedSpec("efficiency", eighty_match.group(0), eighty_match.group(0)))

        # VRAM (avoid confusing with system RAM)
        vram_matches = re.finditer(self.VRAM_PATTERN, text, re.IGNORECASE)
        for match in vram_matches:
            val = int(match.group(1))
            match_text = match.group(0).lower()
            if "ddr" in match_text and "gddr" not in match_text:
                continue
            if any(kw in text[max(0, match.start()-10):match.end()+10].lower() for kw in ["ram", "озу", "память"]):
                prefix = text[max(0, match.start()-30):match.start()].lower()
                if not any(g in prefix for g in ["rtx", "gtx", "rx", "arc", "gb", "гб", "vram", "видео"]):
                    continue
            if 2 <= val <= 64:
                specs.append(ExtractedSpec("vram_gb", val, match.group(0)))
                break

        # Bus width
        bus_match = re.search(self.BUS_WIDTH_PATTERN, text, re.IGNORECASE)
        if bus_match:
            specs.append(ExtractedSpec("bus_width", int(bus_match.group(1)), bus_match.group(0)))

        # Bandwidth
        bw_matches = re.finditer(self.BANDWIDTH_PATTERN, text, re.IGNORECASE)
        for match in bw_matches:
            val = int(match.group(1))
            if 50 <= val <= 3000:
                specs.append(ExtractedSpec("bandwidth_gbs", val, match.group(0)))
                break

        # TDP
        tdp_match = re.search(self.TDP_PATTERN, text, re.IGNORECASE)
        if tdp_match:
            val = int(tdp_match.group(1))
            if 10 <= val <= 1000:
                specs.append(ExtractedSpec("tdp_watts", val, tdp_match.group(0)))

        # Price — extract all prices, use minimum (scam price is usually the lowest)
        prices = []
        for m in re.finditer(self.PRICE_PATTERN, text):
            price_str = m.group(1) or m.group(2)
            if price_str:
                prices.append(int(price_str))
        if prices:
            valid_prices = [p for p in prices if p > 0]
            if valid_prices:
                min_price = min(valid_prices)
                specs.append(ExtractedSpec("price_usd", min_price, str(min_price)))

        # Cores
        cores_match = re.search(self.CORES_PATTERN, text, re.IGNORECASE)
        if cores_match:
            specs.append(ExtractedSpec("cpu_cores", int(cores_match.group(1)), cores_match.group(0)))

        # Frequency
        freq_match = re.search(self.FREQ_PATTERN, text, re.IGNORECASE)
        if freq_match:
            specs.append(ExtractedSpec("cpu_ghz", float(freq_match.group(1)), freq_match.group(0)))

        # Response time
        rt_match = re.search(self.RESPONSE_TIME_PATTERN, text, re.IGNORECASE)
        if rt_match:
            specs.append(ExtractedSpec("response_time_ms", int(rt_match.group(1)), rt_match.group(0)))

        # Tech features
        tech_features = []
        for feature in self.TECH_FEATURES:
            if feature.lower() in text_lower:
                tech_features.append(feature)
        if tech_features:
            specs.append(ExtractedSpec("tech_features", tech_features, ", ".join(tech_features)))

        # Resolution claims
        resolution_claims = []
        for res in self.RESOLUTION_CLAIMS:
            if res.lower() in text_lower:
                resolution_claims.append(res)
        if resolution_claims:
            specs.append(ExtractedSpec("resolution_claims", resolution_claims, ", ".join(resolution_claims)))

        # Gaming claims
        gaming_keywords = ["gaming", "игров", "gamer", "game", "игры", "для игр", "гейминг"]
        if any(kw in text_lower for kw in gaming_keywords):
            specs.append(ExtractedSpec("gaming_claim", True, "gaming"))

        # AI claims
        ai_keywords = ["ai ready", "ai-ready", "ai boost", "neural", "deep learning", "copilot+", "copilot plus", "npu", "нейросет", "искусственный интеллект"]
        if any(kw in text_lower for kw in ai_keywords):
            specs.append(ExtractedSpec("ai_claim", True, "AI"))

        # Modeling claims
        modeling_keywords = ["3d modeling", "3d моделировани", "blender", "maya", "3ds max", "viewport", "рендер", "render", "cinema 4d", "c4d"]
        if any(kw in text_lower for kw in modeling_keywords):
            specs.append(ExtractedSpec("modeling_claim", True, "3D modeling"))

        # Video editing claims
        video_keywords = ["video editing", "видеомонтаж", "premiere", "davinci", "after effects", "монтаж", "видео монтаж"]
        if any(kw in text_lower for kw in video_keywords):
            specs.append(ExtractedSpec("video_editing_claim", True, "video editing"))

        # Ray tracing claims
        rt_keywords = ["ray tracing", "рейтрейсинг", "path tracing", "трассировка"]
        if any(kw in text_lower for kw in rt_keywords):
            specs.append(ExtractedSpec("ray_tracing_claim", True, "ray tracing"))

        # VR claims
        vr_keywords = ["vr", "virtual reality", "вр шлем", "meta quest", "oculus", "виртуальная реальност"]
        if any(kw in text_lower for kw in vr_keywords):
            specs.append(ExtractedSpec("vr_claim", True, "VR"))

        # Esports claims
        esports_keywords = ["esports", "киберспорт", "competitive", "турнир"]
        if any(kw in text_lower for kw in esports_keywords):
            specs.append(ExtractedSpec("esports_claim", True, "esports"))

        # PCIe version
        pcie_match = re.search(r"PCIe\s*(\d+\.?\d*)", text, re.IGNORECASE)
        if pcie_match:
            specs.append(ExtractedSpec("pcie_version", pcie_match.group(1), pcie_match.group(0)))

        # HDMI version
        hdmi_match = re.search(r"HDMI\s*(\d+\.?\d*)", text, re.IGNORECASE)
        if hdmi_match:
            specs.append(ExtractedSpec("hdmi_version", hdmi_match.group(1), hdmi_match.group(0)))

        # DisplayPort version
        dp_match = re.search(r"DisplayPort\s*(\d+\.?\d*)", text, re.IGNORECASE)
        if dp_match:
            specs.append(ExtractedSpec("dp_version", dp_match.group(1), dp_match.group(0)))

        return specs

    def _extract_gpu_name(self, text: str) -> Optional[str]:
        matches = []
        for pattern in self.GPU_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                name = re.sub(r'\s+', ' ', match.group(0)).strip()
                # Skip generic matches like "Graphics Card" if we have specific models
                if name.lower() in ["graphics card", "geforce", "radeon"]:
                    continue
                matches.append((match.start(), name))
        if not matches:
            return None
        # Prefer earliest match in text (main product, not comparison target)
        matches.sort(key=lambda x: x[0])
        return matches[0][1]

    def _extract_cpu_name(self, text: str) -> Optional[str]:
        for pattern in self.CPU_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                name = re.sub(r'\s+', ' ', match.group(0)).strip()
                return name
        return None

    def to_dict(self, specs: list[ExtractedSpec]) -> dict[str, Any]:
        result = {}
        for spec in specs:
            result[spec.spec_type] = spec.value
        return result


class ComponentDBLookup:
    """Universal database lookup for all component types."""

    def __init__(self, db_path: str = "data/specs_db.json"):
        self.db_path = Path(db_path)
        self._data = {}
        self._load_db()

    def _load_db(self):
        if self.db_path.exists():
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._data = {}

    def find_gpu(self, gpu_name: str, vram_gb: int = None) -> Optional[dict]:
        if not gpu_name:
            return None
        gpu_name_norm = gpu_name.lower().replace(" ", "").replace("-", "")
        candidates = []
        # Suffixes that differentiate models
        suffixes = ["ti", "super", "xt", "xtx", "gre", "m"]
        for gpu in self._data.get("gpus", []):
            db_name = gpu.get("name", "").lower().replace(" ", "").replace("-", "")
            db_vram = gpu.get("vram_gb", 0)
            if gpu_name_norm == db_name:
                # Exact match
                if vram_gb is not None and db_vram == vram_gb:
                    return gpu
                candidates.append((gpu, 0, abs((vram_gb or 0) - db_vram)))
                continue
            if db_name.startswith(gpu_name_norm):
                candidates.append((gpu, 1, abs((vram_gb or 0) - db_vram)))
                continue
            if gpu_name_norm.startswith(db_name):
                # Check for suffix mismatch: e.g., query has 'ti' but db doesn't
                query_suffixes = [s for s in suffixes if s in gpu_name_norm[len(db_name):]]
                db_has_suffix = any(s in db_name for s in query_suffixes)
                if query_suffixes and not db_has_suffix:
                    continue
                candidates.append((gpu, 2, abs((vram_gb or 0) - db_vram)))
                continue
        if not candidates:
            return None
        # Sort by: exactness priority, then vram match, then name length
        candidates.sort(key=lambda x: (x[1], x[2], len(x[0].get("name", ""))))
        return candidates[0][0]
        for gpu in self._data.get("gpus", []):
            db_name = gpu.get("name", "").lower().replace(" ", "").replace("-", "")
            if gpu_name_norm in db_name or db_name in gpu_name_norm:
                if len(gpu_name_norm) >= len(db_name) * 0.65 or db_name.startswith(gpu_name_norm[:5]):
                    if len(db_name) < best_len:
                        best_match = gpu
                        best_len = len(db_name)
        return best_match

    def find_cpu(self, cpu_name: str) -> Optional[dict]:
        if not cpu_name:
            return None
        cpu_name_norm = cpu_name.lower().replace(" ", "").replace("-", "")
        best_match = None
        best_len = 9999
        for cpu in self._data.get("cpus", []):
            db_name = cpu.get("name", "").lower().replace(" ", "").replace("-", "")
            if cpu_name_norm == db_name:
                return cpu
            if db_name.startswith(cpu_name_norm) or cpu_name_norm.startswith(db_name):
                if len(db_name) < best_len:
                    best_match = cpu
                    best_len = len(db_name)
        return best_match

    def find_ssd(self, ssd_name: str) -> Optional[dict]:
        if not ssd_name:
            return None
        ssd_name_norm = ssd_name.lower().replace(" ", "")
        for ssd in self._data.get("ssds", []):
            db_name = ssd.get("name", "").lower().replace(" ", "")
            if ssd_name_norm == db_name or ssd_name_norm in db_name:
                return ssd
        return None

    def find_monitor(self, monitor_name: str) -> Optional[dict]:
        if not monitor_name:
            return None
        monitor_name_norm = monitor_name.lower().replace(" ", "")
        for mon in self._data.get("monitors", []):
            db_name = mon.get("name", "").lower().replace(" ", "")
            if monitor_name_norm == db_name or monitor_name_norm in db_name:
                return mon
        return None

    def find_psu(self, psu_name: str) -> Optional[dict]:
        if not psu_name:
            return None
        psu_name_norm = psu_name.lower().replace(" ", "")
        for psu in self._data.get("psus", []):
            db_name = psu.get("name", "").lower().replace(" ", "")
            if psu_name_norm == db_name or psu_name_norm in db_name:
                return psu
        return None

    def find_motherboard(self, mb_name: str) -> Optional[dict]:
        if not mb_name:
            return None
        mb_name_norm = mb_name.lower().replace(" ", "")
        for mb in self._data.get("motherboards", []):
            db_name = mb.get("name", "").lower().replace(" ", "")
            if mb_name_norm == db_name or mb_name_norm in db_name:
                return mb
        return None

    def find_cooler(self, cooler_name: str) -> Optional[dict]:
        if not cooler_name:
            return None
        cooler_name_norm = cooler_name.lower().replace(" ", "")
        for cooler in self._data.get("coolers", []):
            db_name = cooler.get("name", "").lower().replace(" ", "")
            if cooler_name_norm == db_name or cooler_name_norm in db_name:
                return cooler
        return None

    def find_case(self, case_name: str) -> Optional[dict]:
        if not case_name:
            return None
        case_name_norm = case_name.lower().replace(" ", "")
        for case in self._data.get("cases", []):
            db_name = case.get("name", "").lower().replace(" ", "")
            if case_name_norm == db_name or case_name_norm in db_name:
                return case
        return None

    def get_scam_thresholds(self) -> dict:
        return self._data.get("scam_thresholds", {})


class GPUDBLookup(ComponentDBLookup):
    def find_gpu(self, gpu_name: str) -> Optional[dict]:
        return super().find_gpu(gpu_name)


class CPUDBLookup(ComponentDBLookup):
    def find_cpu(self, cpu_name: str) -> Optional[dict]:
        return super().find_cpu(cpu_name)


def extract_specs(text: str) -> dict[str, Any]:
    extractor = RuleBasedExtractor()
    specs_list = extractor.extract(text)
    return extractor.to_dict(specs_list)


def enrich_specs(specs: dict[str, Any], db: ComponentDBLookup = None) -> dict[str, Any]:
    if db is None:
        db = ComponentDBLookup()

    # Enrich GPU
    gpu_name = specs.get("gpu_name")
    if gpu_name:
        vram = specs.get("vram_gb")
        gpu_data = db.find_gpu(gpu_name, vram_gb=vram)
        if gpu_data:
            for key, value in gpu_data.items():
                if key not in specs or specs[key] is None:
                    specs[key] = value

    # Enrich CPU
    cpu_name = specs.get("cpu_name")
    if cpu_name:
        cpu_data = db.find_cpu(cpu_name)
        if cpu_data:
            for key, value in cpu_data.items():
                cpu_key = f"cpu_{key}" if key in ["tier", "tdp_watts", "cores", "threads", "price_usd", "brand"] else key
                if cpu_key not in specs or specs[cpu_key] is None:
                    specs[cpu_key] = value
            if "cores" in cpu_data and "cpu_cores" not in specs:
                specs["cpu_cores"] = cpu_data["cores"]
            if "threads" in cpu_data and "cpu_threads" not in specs:
                specs["cpu_threads"] = cpu_data["threads"]
            if "tdp_watts" in cpu_data and "cpu_tdp" not in specs:
                specs["cpu_tdp"] = cpu_data["tdp_watts"]
            if "tier" in cpu_data and "cpu_tier" not in specs:
                specs["cpu_tier"] = cpu_data["tier"]
            if "price_usd" in cpu_data and "cpu_price" not in specs:
                specs["cpu_price"] = cpu_data["price_usd"]

    # Enrich SSD
    ssd_name = specs.get("ssd_name")
    if ssd_name:
        ssd_data = db.find_ssd(ssd_name)
        if ssd_data:
            for key, value in ssd_data.items():
                if key not in specs or specs[key] is None:
                    specs[key] = value

    return specs
