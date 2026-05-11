"""
TechTruth v2 — Unified Component Checker
Single entry point with web-enhanced validation + physics rules + scam patterns.
~650 lines instead of 2000+. Future-proof: new GPUs are discovered via web lookup.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import re

from src.web_lookup import WebEnhancedLookup


@dataclass
class TechnicalIssue:
    issue_type: str
    severity: str  # critical | warning | info
    description: str
    recommendation: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    verdict: str  # deceptive | suspicious | honest
    label: str
    confidence: float
    issues: List[TechnicalIssue]
    summary: str
    recommendations: List[str]


# ───────────────────────── physics constants ─────────────────────────
HDMI20_BW = 18.0   # Gbps
HDMI21_BW = 48.0   # Gbps
DP12_BW = 21.6     # Gbps (HBR2)
DP14_BW = 32.4     # Gbps (HBR3)
DP20_BW = 80.0     # Gbps

RESOLUTION_BW = {
    (1920, 1080, 144): 8.0,
    (1920, 1080, 240): 12.0,
    (2560, 1440, 144): 14.0,
    (2560, 1440, 165): 16.0,
    (2560, 1440, 240): 22.0,
    (3840, 2160, 60):  12.0,
    (3840, 2160, 120): 24.0,
    (3840, 2160, 144): 30.0,
    (3840, 2160, 165): 34.0,
}


class PhysicsChecker:
    """Hard physics that never changes — HDMI/DP bandwidth, PSU math, thermal limits."""

    def check(self, specs: Dict[str, Any], text: str) -> List[TechnicalIssue]:
        issues = []
        t = text.lower()
        issues.extend(self._monitor_bandwidth(t))
        issues.extend(self._psu_math(specs, t))
        issues.extend(self._gpu_bus_sanity(specs, t))
        issues.extend(self._thermal_limits(t))
        return issues

    def _monitor_bandwidth(self, text: str) -> List[TechnicalIssue]:
        issues = []
        res_match = re.search(r'(\d{4})\s*x\s*(\d{3,4})', text, re.IGNORECASE)
        hz_match = re.search(r'(\d{2,3})\s*Hz', text, re.IGNORECASE)
        if not res_match or not hz_match:
            return issues
        w, h = int(res_match.group(1)), int(res_match.group(2))
        hz = int(hz_match.group(1))
        need = RESOLUTION_BW.get((w, h, hz))
        if need is None:
            return issues
        if 'hdmi 2.0' in text or 'hdmi2.0' in text:
            if need > HDMI20_BW:
                issues.append(TechnicalIssue(
                    "hdmi_bandwidth_insufficient", "critical",
                    f"HDMI 2.0 ({HDMI20_BW} Gbps) cannot drive {w}x{h}@{hz}Hz — needs {need:.0f}+ Gbps",
                    "Use DisplayPort 1.4 or HDMI 2.1. HDMI 2.0 is limited to 4K@60Hz or 1440p@144Hz.",
                    {"need": need, "have": HDMI20_BW}
                ))
        if 'dp 1.2' in text or 'displayport 1.2' in text:
            if need > DP12_BW:
                issues.append(TechnicalIssue(
                    "dp12_bandwidth_insufficient", "critical",
                    f"DisplayPort 1.2 ({DP12_BW} Gbps) cannot drive {w}x{h}@{hz}Hz — needs {need:.0f}+ Gbps",
                    "Use DisplayPort 1.4 or 2.0. DP 1.2 is limited to 1440p@165Hz or 4K@60Hz.",
                    {"need": need, "have": DP12_BW}
                ))
        return issues

    def _psu_math(self, specs: Dict[str, Any], text: str) -> List[TechnicalIssue]:
        issues = []
        watts = specs.get("psu_watts", 0)
        if watts <= 0:
            return issues
        t = text.lower()
        eff_tiers = {
            "titanium": 92, "platinum": 90, "gold": 87,
            "silver": 85, "bronze": 82, "white": 80,
        }
        claimed_tier = None
        for tier, pct in eff_tiers.items():
            if tier in t:
                claimed_tier = (tier, pct)
                break
        eff_num = re.search(r'(\d{2})%\s*efficiency', t)
        if claimed_tier and eff_num:
            actual = int(eff_num.group(1))
            if actual < claimed_tier[1] - 2:
                issues.append(TechnicalIssue(
                    "efficiency_contradiction", "warning",
                    f"Claims 80 Plus {claimed_tier[0].title()} but states {actual}% — {claimed_tier[0].title()} requires {claimed_tier[1]}%+",
                    f"80 Plus {claimed_tier[0].title()}: {claimed_tier[1]}% at 20% load minimum. This unit is likely mislabeled.",
                    {"claimed_tier": claimed_tier[0], "claimed_pct": actual, "required": claimed_tier[1]}
                ))
        if watts >= 500 and "12v" in t:
            if not re.search(r'12v.*?(\d+)\s*A', text, re.IGNORECASE):
                issues.append(TechnicalIssue(
                    "12v_amp_missing", "info",
                    f"{watts}W PSU mentions +12V rail but omits amperage — cannot verify GPU compatibility",
                    "RTX 3060+ needs 25A+ on 12V. Without amperage, actual GPU support is unknown.",
                    {"watts": watts}
                ))
        return issues

    def _gpu_bus_sanity(self, specs: Dict[str, Any], text: str) -> List[TechnicalIssue]:
        issues = []
        vram = specs.get("vram_gb", 0)
        bus = specs.get("bus_width", 0)
        if vram > 0 and bus > 0:
            ratio = bus / vram
            bw = specs.get("bandwidth_gbs", 0)
            if ratio < 10 and bw < 250:
                issues.append(TechnicalIssue(
                    "vram_bus_bottleneck", "warning",
                    f"{bus}-bit bus for {vram}GB VRAM ({ratio:.1f} bits/GB) — potential texture streaming issues",
                    "GDDR6X/GDDR7 can compensate via high clocks. If bandwidth <250 GB/s, expect stuttering in VRAM-heavy games.",
                    {"bus": bus, "vram": vram, "ratio": ratio, "bandwidth": bw}
                ))
        return issues

    def _thermal_limits(self, text: str) -> List[TechnicalIssue]:
        issues = []
        if "zero thermal throttling" in text or "no thermal throttling" in text:
            issues.append(TechnicalIssue(
                "thermal_impossibility", "warning",
                "'Zero thermal throttling' is physically impossible — all silicon throttles at TjMax",
                "Every CPU/GPU hits thermal limits under sustained load. 'Zero throttling' means the test was too short or ambient was 15°C.",
                {}
            ))
        if "passive" in text and ("pci-e 5.0" in text or "gen5" in text):
            issues.append(TechnicalIssue(
                "gen5_passive_impossible", "warning",
                "PCIe 5.0 SSD with passive cooling only — will throttle to Gen4 speeds within minutes",
                "Gen5 controllers consume 10W+. Passive heatsinks saturate. Active cooling (fan) is required for sustained Gen5 speeds.",
                {}
            ))
        return issues


class ScamPatternChecker:
    """Text-pattern detection for scams and deception."""

    PATTERNS = [
        (r"\b8950x3d\b|\b5080\s*ti\b|\b5090\s*ti\b|\brtx\s*5080\s*ti\b", "fake_gpu_model", "critical",
         "Fake GPU model — this product does not exist", "Verify model numbers on manufacturer's official website."),
        (r"lightly used.*(?:3|6)\s*months|only\s*3\s*months|mining.*used", "mining_card_language", "warning",
         "'Lightly used for months' is classic mining card language", "Mining cards have degraded memory. Check GPU-Z and junction temps."),
        (r"never overclocked|не разгонял", "unverifiable_overclock", "warning",
         "'Never overclocked' is impossible to verify", "Mining often uses memory OC. Ask for original receipt and GPU-Z screenshot."),
        (r"sealed box.*\$\d{2,3}|brand new sealed.*\$\d{2,3}|only\s*\$\d+.*sealed", "sealed_box_fakeable", "warning",
         "'Sealed box' is easily faked when price is too low", "Boxes and seals are replicated cheaply. Verify serial with manufacturer."),
        (r"(?:перепрошивка|перепрошит|flashed|flash)\s+(?:bios|биос)", "bios_flash_scam", "critical",
         "BIOS flash scam — old GPU flashed to appear as newer model", "Check GPU-Z for memory type, bus width, and ASIC quality."),
        (r"(?:same\s+(?:1080p|1440p|4k|gaming)\s+experience|same\s+performance|get\s+the\s+same)", "false_equivalence", "warning",
         "False equivalence — 'same gaming experience' is a lie; different GPUs have different performance in AAA titles, DLSS support, and VRAM",
         "Different SKUs have meaningful spec differences. Verify with 10+ independent game benchmarks including ray tracing and DLSS."),
        (r"\d+%\s*(?:быстрее|faster).*?(?:в одном|in one|only in)|(?:в одном тесте|in one test|single game)", "cherry_picking", "warning",
         "Cherry-picking — single test used to claim overall superiority", "Verify with 10+ independent game benchmarks."),
        (r"latency[- ]free|zero latency|no latency", "latency_impossible", "critical",
         "'Latency-free' is physically impossible", "Physics limits signal propagation. WiFi adds 1-20ms minimum."),
        (r"(?:10x|ten times|10 times)\s+(?:faster|speed)", "tenx_exaggeration", "warning",
         "'10x faster' is almost always sequential-only exaggeration", "Real-world difference for boot/games is 1-3x at best."),
        (r"qlc.*(?:nas|24/7|video edit)|(?:nas|24/7).*qlc", "qlc_nas_bad", "warning",
         "QLC NAND is inappropriate for write-heavy workloads", "QLC endurance is 600-800 TBW. Use TLC (2400+ TBW) for NAS/video."),
        (r"dual[- ]channel\s+(?:optimized|ready)", "dual_channel_hype", "info",
         "Dual-channel is standard, not a feature", "All modern motherboards support dual-channel. This is not a selling point."),
        (r"(?:custom|proprietary)\s+(?:power solution|psu)|optimized for our chassis", "proprietary_psu", "warning",
         "Proprietary PSU — vendor lock-in, no replacement options", "If PSU fails, you must buy from OEM. Limits upgrades and repairs."),
        (r"perfect entry into pc gaming|perfect entry.*gaming", "entry_gaming_overstated", "warning",
         "'Perfect entry' is overstated with obsolete components", "Modern entry gaming needs RX 6600 / RTX 3060 minimum. GTX 1650 is obsolete."),
        (r"(?:world'?s smallest|smallest).*(?:gaming pc|gaming computer)", "gaming_pc_stretch", "warning",
         "'Smallest gaming PC' is a stretch — mini-PCs with iGPU are not gaming machines", "N100 / Atom CPUs cannot sustain modern gaming. Expect 30fps on Low."),
        (r"plays all esports titles|все esports.*игры", "esports_all_claim", "info",
         "'Plays all esports titles' technically true on minimum settings but misleading", "Esports at 1080p on iGPU means 30-60fps Low. Not a 'gaming experience'."),
        (r" engineered for this specific build", "vendor_lock_in", "warning",
         "Marketing speak hiding upgrade limitations", "Non-standard components mean no replacement or upgrade path."),
        (r"boot.*\d+\s*second|seconds.*boot", "boot_time_exaggeration", "warning",
         "'Boot in X seconds' ignores BIOS POST time", "UEFI POST alone takes 5-15s. SSD difference is <1s between Gen4/Gen5."),
        (r"ddr5.*(?:обязателен|mandatory|must upgrade)|must upgrade.*ddr5", "ddr5_mandatory_false", "warning",
         "DDR5 is NOT mandatory — DDR4 remains competitive; upgrade requires new motherboard and CPU (AM5/LGA1700)", "DDR5 requires new motherboard + CPU. DDR4-3600 is sufficient for most users. DDR4 platforms like AM4 remain viable."),
        (r"plug and play.*\d{4,5}\s*MHz|plug[- ]and[- ]play.*speed", "xmp_hidden", "critical",
         "'Plug and play high MHz' is false — XMP/DOCP required; JEDEC default is 2133-3200 MHz", "JEDEC default is 2133-3200 MHz. Higher speeds need BIOS profile enable. G.Skill settled lawsuit for $2.4M over this claim."),
        # CPU-specific text patterns
        (r"more\s+cores\s*=\s*more\s+power|more\s+cores.*more\s+power|больше\s+ядер.*больше\s+мощ", "more_cores_false_equivalence", "warning",
         "'More cores = more power' is false equivalence for gaming — performance depends on IPC and clock speed, not just core count",
         "Gaming performance depends on single-thread IPC and clock speed. Xeon E5 has low IPC and old architecture. 16 Xeon cores often lose to 6 modern cores."),
        # SSD-specific text patterns
        (r"m\.2\s+form\s+factor\s+means\s+nvme|m\.2\s+means\s+nvme|m\.2.*форм-фактор.*nvme|m\.2.*значит\s+nvme", "m2_sata_confusion", "critical",
         "M.2 is only a form factor — M.2 SATA SSDs exist with ~550MB/s speed, same as 2.5\" SATA",
         "M.2 slots come in B-key (SATA), M-key (NVMe), and B+M-key. SATA M.2 does not work in pure M-key slots. Verify slot compatibility."),
        (r"550\s*mb/s.*m\.2|m\.2.*550\s*mb/s|500\s*mb/s.*nvme|nvme.*500\s*mb/s", "sata_speed_nvme_claim", "critical",
         "550MB/s is SATA SSD speed, not NVMe; NVMe starts at 1500MB/s+ (PCIe 3.0 x2)", "Real NVMe PCIe 3.0 x4 starts at 2000MB/s+. 550MB/s indicates SATA protocol, not NVMe."),
        # RAM-specific text patterns (Russian)
        (r"ddr5.*в\s+2\s+раза\s+быстрее|в\s+2\s+раза\s+быстрее.*ddr5|ddr5.*вдвое\s+быстрее|вдвое\s+быстрее.*ddr5", "ddr5_twice_faster_false", "warning",
         "'DDR5 is 2x faster' compares frequency (5200 vs 3200) but real-world performance depends on latency (CL); gain is 5-15%, not 100%",
         "DDR5-5200 CL40 has similar effective latency to DDR4-3200 CL16. For gaming, DDR4 is still competitive. Upgrade requires AM5/LGA1700 platform."),
        (r"ddr5.*scam|scam.*ddr5|ddr5.*обман|обман.*ddr5", "ddr5_scam_exaggeration", "warning",
         "'DDR5 is a scam' is sensationalist clickbait — DDR5 is more expensive but not fraud; real-world FPS difference is 5-15% in CPU-bound games",
         "DDR5 provides PCIe 5.0 and better power delivery on AM5. DDR4 remains viable. Zero percent difference claims ignore 1% lows and cache-bound scenarios."),
        # Monitor-specific text patterns
        (r"hdmi\s*2\.0.*165\s*hz|165\s*hz.*hdmi\s*2\.0", "hdmi20_165hz_impossible", "critical",
         "HDMI 2.0 cannot do 165Hz without chroma subsampling or DSC; full bandwidth needs HDMI 2.1 or DP 1.4+",
         "HDMI 2.0 is limited to 1440p@144Hz or 1080p@240Hz. 165Hz at 1440p requires DSC compression or DisplayPort 1.4."),
        # Technology comparison patterns
        (r"games?\s+don'?t\s+(?:even\s+)?saturate\s+sata|sata\s+iii.*enough|sata\s+3.*enough", "sata_saturation_false", "warning",
         "'Games don't saturate SATA III' is false — DirectStorage API uses NVMe speeds; SATA III bottleneck is real for modern open-world games",
         "DirectStorage on Windows 11 requires NVMe for GPU decompression. Random IOPS matter more than sequential speed for game loading."),
        (r"wait\s+for\s+pcie\s+6\.0|ждать\s+pcie\s+6\.0", "pcie60_wait_bad_advice", "warning",
         "'Wait for PCIe 6.0' is bad advice — PCIe 5.0 SSDs already benefit professional workloads; waiting is endless",
         "PCIe 5.0 SSDs provide real advantages in video editing and 3D rendering. Technologies always become outdated; buy for current needs."),
        # Full PC / Workstation patterns
        (r"xeon\s+w-?\d+.*gaming|gaming.*xeon\s+w-?\d+|xeon\s+w.*игр|игр.*xeon\s+w", "xeon_w_gaming_misleading", "warning",
         "Xeon W-series is a workstation CPU, not optimized for gaming — low clock speed and high latency hurt game performance",
         "Xeon W excels in rendering but loses to consumer i7/i9 or Ryzen 7 in gaming due to lower clock and mesh interconnect latency."),
        (r"quadro.*gaming|gaming.*quadro|квадро.*игр|игр.*квадро", "quadro_gaming_misleading", "warning",
         "Quadro is a professional workstation GPU for CAD/3D; gaming performance matches lower-tier GeForce, drivers are optimized for professional apps not games",
         "Quadro RTX 4000 performs like RTX 2070 Super in games but costs more. Quadro drivers prioritize CAD/3D stability over gaming performance."),
        (r"xeon\s+e5.*hd\s+graphics|xeon\s+e5.*intel\s+graphics|xeon.*integrated.*gaming|xeon.*встроенн.*игр", "xeon_igpu_gaming_lie", "critical",
         "Xeon E5 + integrated graphics cannot run modern AAA games at Ultra — HD Graphics P4000 is a 2012 iGPU without DX12 Ultimate support",
         "HD Graphics P4000 lacks VRAM and modern API support. Cyberpunk 2077 needs discrete GPU with 6GB+ VRAM. This is an outright lie."),
    ]

    def check(self, text: str) -> List[TechnicalIssue]:
        issues = []
        t = text.lower()
        for pattern, issue_type, severity, desc, rec in self.PATTERNS:
            if re.search(pattern, t):
                issues.append(TechnicalIssue(issue_type, severity, desc, rec, {}))
        return issues


class UnifiedChecker:
    """Single checker for all categories. Uses web lookup + physics + text patterns."""

    # Data-driven regex rules per category — compact, easy to extend
    CATEGORY_RULES = {
        "monitor": [
            (r"hdr1000.*\$\d{2,3}|\$\d{2,3}.*hdr1000|hdr1000.*\$199", "fake_hdr1000", "critical",
             "HDR1000 requires FALD local dimming; budget panels lack hardware for real HDR1000",
             "Real HDR1000 monitors cost $600+. $199 HDR1000 is edge-lit with fake certification."),
            (r"1ms.*response|response.*1ms", "mprt_not_gtg", "warning",
             "'1ms' is likely MPRT (backlight strobing), not GTG; real GTG is 3-5ms",
             "MPRT causes eye strain and brightness loss. Check independent GTG measurements at 0-100-0%."),
            (r"hdr10.*monitor|monitor.*hdr10", "hdr10_no_dimming", "warning",
             "HDR10 signal support without local dimming — HDR looks worse than SDR",
             "HDR10 badge only means signal acceptance. Without local dimming, contrast is poor and blacks are gray."),
            (r"qd-oled.*\$\d{2,3}|\$399.*qd-oled|qd-oled.*399", "fake_qdoled_price", "critical",
             "QD-OLED monitors cost $900-1300; sub-$400 claims are impossible",
             "34\" QD-OLED panels are expensive to manufacture. Sub-$400 means counterfeit or different panel type."),
            (r"1152 zones|2304 zones|mini-led.*zone", "zone_count_misleading", "warning",
             "Zone count sounds impressive but may be insufficient for smooth halo-free HDR",
             "32\" 4K needs 2000+ zones for smooth halos. Lower counts cause blooming around bright objects."),
            (r"sharper than.*lcd.*text|text.*sharper.*lcd", "qd_oled_text_fringing", "warning",
             "QD-OLED triangular subpixels cause color fringing on text; not sharper than LCD",
             "QD-OLED uses triangular subpixel layout. Text clarity is worse than RGB-stripe LCD at same resolution."),
        ],
        "cooling": [
            (r"tdp.*350w|tdp.*500w|tdp.*\d{3}w.*support", "tdp_inflation", "warning",
             "TDP is not power consumption; real i9-14900KS draws 253W, Threadripper 350W",
             "TDP is thermal design power, not electrical draw. Transient spikes exceed TDP by 50-100W."),
            (r"15 w/mk|20 w/mk|25 w/mk|30 w/mk", "thermal_paste_exaggeration", "warning",
             "Thermal paste W/mK ratings are often fabricated; real tests show 8-12 W/mK",
             "No consumer thermal paste exceeds 15 W/mK in independent testing. 25+ W/mK is marketing fiction."),
            (r"lowers? temps? by \d+°c|temps? drop.*\d+°c|-\d+°c instantly", "temp_drop_impossible", "warning",
             "Temperature drop claims are exaggerated; liquid metal improves only 3-8°C over good paste",
             "Even liquid metal only improves 3-8°C over quality paste. -15°C or -25°C is physically impossible."),
            (r"liquid metal.*pad|pad.*liquid metal", "liquid_metal_contradiction", "warning",
             "Liquid metal is conductive paste, not a pad; 'liquid metal pad' is a contradiction",
             "Liquid metal (Galinstan) is conductive and requires careful application. Pads are solid and non-conductive."),
            (r"maintenance[- ]free.*life|zero evaporation", "aio_evaporation_lie", "warning",
             "AIO coolants evaporate through tubing over 3-5 years; 'maintenance-free for life' is false",
             "All permeable tubing loses fluid over time. AIO performance degrades after 3-5 years. Plan replacement."),
            (r"zero thermal throttling|no thermal throttling", "thermal_throttling_impossible", "warning",
             "'Zero thermal throttling' is impossible — all silicon throttles at TjMax",
             "Every CPU/GPU hits thermal limits under sustained load. Claims depend on test duration and ambient temp."),
            (r"20dba|15dba|silent.*pump", "noise_idle_only", "info",
             "Low dBA ratings are measured at idle speed; under load fans reach 35-40dBA",
             "Manufacturers quote minimum RPM noise. Under gaming load, fans spin faster and louder."),
            (r"passive.*i9|passive.*14900|passive.*253w", "passive_cooling_impossible", "critical",
             "Passive cooling a 253W+ CPU is physically impossible without massive heatsink or liquid nitrogen",
             "i9-14900KS at 253W+ needs 240mm+ AIO or massive air cooler. Passive would require 5kg+ heatsink."),
            (r"nasa.*paste|paste.*nasa|moon dust|apollo", "nasa_paste_scam", "warning",
             "'NASA-grade' thermal paste is a meaningless marketing buzzword; NASA does not certify thermal paste",
             "NASA does not certify consumer thermal paste. 'Moon dust' and 'Apollo missions' are fabricated claims. Real thermal paste costs $5-10 for 4g."),
            (r"0\.1°?c accuracy|0\.1\s*°?c sensor", "sensor_accuracy_irrelevant", "info",
             "0.1°C sensor accuracy is irrelevant for PC thermal management; PWM fans control in 2-5°C steps",
             "Fan controllers use hysteresis of 2-5°C. 0.1°C precision sounds impressive but provides no real benefit."),
        ],
        "audio": [
            (r"7\.1 surround|7\.1 gaming", "virtual_7_1", "warning",
             "'7.1 Surround' on headsets is virtual HRTF processing, not true 7.1 speakers",
             "True 7.1 requires 8 physical speakers. Headsets use 2 drivers + DSP. Quality varies by HRTF implementation."),
            (r"improves digital audio|improves sound quality.*usb", "digital_cable_scam", "warning",
             "USB cables transmit digital packets; cable cannot improve audio quality",
             "Digital data is either received correctly or not. USB async transfer eliminates cable-dependent jitter."),
            (r"reduces jitter|eliminates jitter", "jitter_irrelevant_usb", "warning",
             "Jitter is irrelevant for USB asynchronous audio transfer",
             "USB async mode uses device-side clock. DAC timing is independent of USB cable. Jitter claims are bogus."),
            (r"zero latency|latency[- ]free", "latency_impossible", "critical",
             "'Zero latency' is physically impossible — wired USB has 5-10ms processing delay",
             "Even wired analog has ~0ms, but USB DACs add 5-10ms. Wireless adds 20-40ms minimum."),
            (r"restores compressed audio|upscale.*mp3|32-bit.*384khz", "audio_restoration_impossible", "warning",
             "Lost data from lossy compression cannot be reconstructed; upscaling adds no information",
             "Upsampled MP3 is still MP3 quality with interpolation artifacts. Lost data is gone forever."),
        ],
        "networking": [
            (r"11000mbps|11000.*mbps|6000mbps.*total|total.*speed", "aggregated_speed_misleading", "warning",
             "'11000Mbps' is sum of all bands (2.4+5+6GHz); single device uses one band at a time",
             "A single client cannot use all bands simultaneously. Real-world 5GHz throughput is 200-900Mbps."),
            (r"10000 sq ft|30000 sq ft|10000sqft|coverage.*sq ft", "coverage_impossible", "warning",
             "10,000+ sq ft coverage is impossible for consumer extender without mesh nodes",
             "Walls attenuate WiFi signal by 3-10dB each. Large homes need multiple mesh nodes or access points."),
            (r"eliminates lag|eliminate lag|reduce ping.*50%", "lag_elimination_impossible", "warning",
             "Router cannot eliminate internet lag from ISP or server distance",
             "Router only optimizes local QoS. Physical distance to server and ISP routing determine real latency."),
            (r"powerline.*2000mbps|powerline.*\d+mbps", "powerline_theoretical", "warning",
             "Powerline theoretical speeds are never achieved; real throughput is 50-150Mbps",
             "Electrical noise, circuit breakers, and different phases reduce powerline speed by 80-90%."),
            (r"10x faster.*wifi|wifi.*10x faster", "wifi_exaggeration", "warning",
             "WiFi 7 is not 10x faster than WiFi 6; marginal improvement in real-world use",
             "WiFi 6 theoretical 9.6Gbps. WiFi 7 adds MLO but real-world gain is 10-30%, not 10x."),
        ],
        "software": [
            (r"boost fps.*50%|boost fps.*40%|\+50% fps|\+40% fps", "fps_boost_impossible", "critical",
             "'+50% FPS' via software is impossible — FPS is hardware-limited by GPU rasterization",
             "Software cannot override hardware limits. Driver optimizations yield 2-5%, not 40-50%."),
            (r"fix all registry|registry.*clean|registry.*boost", "registry_cleaning_useless", "warning",
             "Registry cleaning does not improve performance in Windows 10/11 and can break systems",
             "Modern Windows manages registry efficiently. Cleaning tools caused system crashes and were debunked years ago."),
            (r"99\.9% detection|100% detection|zero false positive", "av_detection_exaggeration", "warning",
             "'99.9% detection' without citing test lab (AV-Comparatives, AV-Test) is unverifiable",
             "Different labs use different methodologies. Zero false positives is impossible for heuristic engines."),
            (r"neural network.*fps|neural network.*boost|ai.*fps", "ai_buzzword_fps", "warning",
             "'Neural network' is a buzzword — no AI can override GPU hardware rasterization limits",
             "AI upscaling (DLSS/FSR/XeSS) exists but requires specific hardware and game support. Generic 'AI boost' is fake."),
            (r"predict threats before|future threats|before they exist", "predict_future_threats", "warning",
             "Heuristic analysis detects patterns, not future unknown threats",
             "Antivirus uses signatures and heuristics. Predicting never-before-seen threats is impossible."),
        ],
        "keyboard": [
            (r"aircraft[- ]grade aluminum|aerospace.*aluminum", "aircraft_aluminum_hype", "info",
             "'Aircraft-grade aluminum' is 6061, a standard material — marketing fluff",
             "6061 aluminum is common in consumer products. The grade adds no functional benefit over standard aluminum."),
            (r"50 million click|infinite lifespan|hall.*infinite", "switch_lifespan_hype", "warning",
             "Switch lifespan claims without manufacturer verification are unverifiable",
             "Cherry MX rates 50M clicks, but clones fail earlier. Hall sensors still degrade; magnets demagnetize over time."),
            (r"8khz polling.*type|type.*8khz|polling.*typing", "polling_rate_typing_irrelevant", "info",
             "8KHz polling reduces latency by 0.875ms — irrelevant for typing limited by human motor skills",
             "Human reaction time is 150-250ms. Typing speed is limited by fingers, not keyboard polling rate."),
            (r"0\.1mm actuation|0\.2mm actuation", "extreme_actuation problematic", "warning",
             "Sub-0.5mm actuation causes accidental keypresses; most users prefer 1.5-2.0mm",
             "Extreme sensitivity leads to typos and fatigue. 1.5-2.0mm is the sweet spot for most users."),
        ],
        "mouse": [
            (r"\d{5}\s*dpi|30000.*dpi|dpi.*gaming", "dpi_hype", "info",
             "Extreme DPI values are marketing numbers — pros use 400-1600 DPI",
             "Sensor accuracy degrades at extreme DPI. Most esports pros use 400-1600 DPI with low in-game sensitivity."),
            (r"fps.*moba|moba.*fps|optimized.*fps", "genre_marketing", "info",
             "'Optimized for FPS/MOBA' is marketing — sensor performance is genre-agnostic",
             "Mouse sensors work the same in all games. Genre-specific marketing adds no technical value."),
        ],
        "motherboard": [
            (r"b\d{3}.*overclock|overclock.*b\d{3}", "b_series_oc_false", "warning",
             "B-series chipsets do not officially support CPU overclocking — only memory XMP/DOCP",
             "Intel B-series locks CPU multiplier. For CPU OC, you need Z-series. AMD B-series supports limited PBO."),
            (r"pcie 5\.0.*gpu|gpu.*pcie 5\.0", "pcie5_gpu_false", "warning",
             "B650/B850 only support PCIe 5.0 for M.2 SSD, not GPU",
             "AMD B650/B850 chipset provides PCIe 5.0 to M.2 slot only. GPU runs at PCIe 4.0. Verify motherboard specs."),
            (r"ddr5\s+\d{4,5}\s*MHz\s*\(OC\)|\(OC\).*ddr5", "oc_not_guaranteed", "warning",
             "'(OC)' means overclocking — not guaranteed on all CPUs; depends on CPU IMC and motherboard VRM quality",
             "Memory overclocking (XMP/DOCP) requires compatible CPU and board. Budget boards may not stabilize high speeds."),
            (r"future-proof\s+am5|am5.*future-proof", "am5_future_proof_exaggeration", "warning",
             "'Future-proof AM5' is speculative — AMD promised support through 2025+ but specific updates are not guaranteed",
             "AMD committed to AM5 socket longevity, but BIOS updates and CPU compatibility depend on motherboard manufacturer support."),
            (r"same\s+vrm|same\s+pcie\s+lanes|same\s+ram\s+support", "motherboard_false_equivalence", "warning",
             "'Same VRMs/PCIe lanes/RAM support' is false — X670 has dual chipset, more lanes, better VRMs and trace layout than B650",
             "X670 uses dual B650 chipsets, providing more PCIe lanes and better connectivity. Budget B650 often has weaker VRMs without heatsinks."),
        ],
        "ram": [
            (r"ddr4-\d{4,5}|ddr5-\d{4,5}", "xmp_hidden", "warning",
             "High RAM speeds require XMP/DOCP profile — not plug-and-play",
             "JEDEC default is 2133-3200 MHz (DDR4) or 4800-5600 MHz (DDR5). Higher speeds need BIOS profile enable."),
            (r"ddr5.*ddr4.*2x|ddr5.*twice.*ddr4|ddr4.*ddr5.*speed", "ddr5_frequency_misleading", "warning",
             "DDR5 frequency is higher but latency (CL) is also higher — real-world gain is 5-15%",
             "DDR5-5200 CL40 has similar effective latency to DDR4-3200 CL16. For gaming, DDR4 is still competitive."),
        ],
        "laptop": [
            (r"rtx 4090.*laptop|laptop.*rtx 4090", "rtx4090_mobile_not_desktop", "warning",
             "RTX 4090 Laptop is not equal to Desktop RTX 4090 — significant performance gap",
             "Mobile RTX 4090 is cut-down chip with lower TDP. Performance is closer to desktop RTX 4080."),
            (r"soldered.*ram|ram.*soldered|lpddr.*soldered", "soldered_ram_limitation", "warning",
             "Soldered RAM cannot be upgraded — limits future-proofing",
             "Ultrabooks often solder LPDDR5. Verify if RAM is upgradeable before buying. 16GB may be insufficient later."),
            (r"intel\s+arc\s+graphics.*gaming|gaming.*intel\s+arc\s+graphics|игровой.*arc\s+graphics", "arc_igpu_gaming_false", "warning",
             "Intel Arc Graphics in Core Ultra is integrated GPU (8 Xe-cores), not discrete; AAA gaming at 1080p Low yields ~30fps",
             "Core Ultra Arc Graphics is an iGPU, not a discrete gaming GPU. For real gaming, dedicated GPU (RTX 3060+) is required. Esports titles run at Low-Medium."),
            (r"\d+mm\s+thin|thin.*\d+mm|тонкий.*\d+мм", "thin_laptop_thermal_limit", "warning",
             "Thin laptops (under 20mm) have limited cooling; sustained CPU/GPU performance is lower than thicker chassis",
             "18mm chassis cannot accommodate large heat pipes or fans. Sustained gaming performance drops after 10-15 minutes due to thermal throttling."),
            (r"gaming\s+anywhere|игр.*везде|везде.*игр", "battery_gaming_exaggeration", "warning",
             "'Gaming anywhere' is misleading — iGPU gaming on battery lasts 1-2 hours and performance drops significantly on battery power",
             "Gaming on battery power reduces GPU clock by 50%+. Battery life during gaming is 1-2 hours maximum. 'Anywhere' ignores power outlet requirements."),
        ],
        "case": [
            (r"zero.*airflow|no.*airflow|sealed.*case", "airflow_impossible", "warning",
             "'Zero airflow' or sealed case designs cause thermal throttling",
             "Components need intake and exhaust. Sealed cases trap heat. Mesh front panels improve thermals by 10-20°C."),
            (r"tempered glass.*front|glass.*front.*panel", "glass_front_airflow", "warning",
             "Tempered glass front panel blocks airflow — chassis becomes an oven",
             "Glass front looks good but suffocates components. Choose mesh front for airflow or add high-static-pressure fans."),
        ],
    }

    def __init__(self):
        self.web = WebEnhancedLookup()
        self.physics = PhysicsChecker()
        self.patterns = ScamPatternChecker()

    def analyze(self, specs: Dict[str, Any], text: str = "", category: str = "gpu") -> AnalysisReport:
        issues: List[TechnicalIssue] = []
        t = text.lower()
        price = specs.get("price_usd", 0)
        product_name = specs.get("name") or specs.get("gpu_name") or specs.get("cpu_name") or ""

        # ── 1. Web lookup: price vs MSRP ──
        if product_name and price > 0:
            info = self.web.find(product_name, category)
            if info and info.msrp_usd:
                if price < info.msrp_usd * 0.45:
                    issues.append(TechnicalIssue(
                        "price_too_low", "critical",
                        f"${price} is {price/info.msrp_usd:.0%} of typical MSRP (${info.msrp_usd}) — high scam risk",
                        "If price <50% of MSRP, it's likely fake, stolen, or broken. Verify seller reputation.",
                        {"price": price, "msrp": info.msrp_usd}
                    ))
                elif price < info.msrp_usd * 0.55 and any(k in t for k in ["used", "б/у", "lightly used"]):
                    issues.append(TechnicalIssue(
                        "used_price_suspicious", "warning",
                        f"Used {product_name} at ${price} is {price/info.msrp_usd:.0%} of MSRP — suspiciously low",
                        "Normal used GPU prices are 60-80% of MSRP. Under 55% indicates mining card or damage.",
                        {"price": price, "msrp": info.msrp_usd}
                    ))

        # ── 2. Physics checks ──
        issues.extend(self.physics.check(specs, text))

        # ── 3. Text scam patterns ──
        issues.extend(self.patterns.check(text))

        # ── 4. Category-specific regex rules ──
        for cat, rules in self.CATEGORY_RULES.items():
            if cat == category:
                for pattern, issue_type, severity, desc, rec in rules:
                    if re.search(pattern, t):
                        issues.append(TechnicalIssue(issue_type, severity, desc, rec, {}))

        # ── 5. Code-based category rules (spec-dependent) ──
        issues.extend(self._code_rules(specs, text, category))

        # Deduplicate
        seen = set()
        unique = []
        for i in issues:
            if i.issue_type not in seen:
                seen.add(i.issue_type)
                unique.append(i)
        issues = unique

        verdict, label, confidence = self._verdict(issues)
        return AnalysisReport(
            verdict=verdict,
            label=label,
            confidence=confidence,
            issues=issues,
            summary=self._summary(issues, product_name),
            recommendations=[i.recommendation for i in issues]
        )

    def _code_rules(self, specs: Dict[str, Any], text: str, category: str) -> List[TechnicalIssue]:
        issues = []
        t = text.lower()

        if category == "gpu":
            vram = specs.get("vram_gb", 0)
            gpu_name = specs.get("gpu_name", specs.get("name", "")).lower()
            bw = specs.get("bandwidth_gbs", 0)
            if vram > 0 and vram < 12 and any(k in t for k in ["4k gaming", "4к игр", "gaming 4k"]):
                issues.append(TechnicalIssue("4k_low_vram", "critical",
                    f"4K gaming needs ≥12GB VRAM, {vram}GB is insufficient for modern titles",
                    "Modern 4K textures exceed 10GB. Cards with <12GB stutter or crash at 4K Ultra.", {"vram": vram}))
            if "ray tracing" in t and 0 < bw < 250:
                issues.append(TechnicalIssue("rt_low_bandwidth", "info",
                    f"Ray tracing may be limited with {bw} GB/s bandwidth — expect lowered settings",
                    "For good RT performance, ≥400 GB/s is recommended. This card will struggle with full RT.", {"bandwidth": bw}))
            if "future-proof" in t or "future proof" in t:
                issues.append(TechnicalIssue("future_proof_marketing", "warning",
                    "'Future-proof' is a marketing term without technical definition; impossible to guarantee compatibility with future games and technologies",
                    "Technology evolves rapidly. 'Future-proof' claims ignore that new games and features require newer hardware. The +$400 upgrade may not provide proportional value.", {}))
            if vram == 4 and any(k in t for k in ["2026", "modern", "aaa", "cyberpunk"]):
                issues.append(TechnicalIssue("vram_4gb_insufficient", "warning",
                    "4GB VRAM is insufficient for modern AAA games in 2026 — expect texture streaming issues",
                    "Modern games use 6-12GB VRAM at 1080p High. 4GB cards stutter or crash with high-resolution textures.",
                    {"vram": vram}))
            if "arc" in gpu_name:
                if "intel" in t and ("дискретн" in t or "discrete" in t):
                    issues.append(TechnicalIssue("arc_discrete_confusion", "warning",
                        "Intel Arc is real but many buyers associate Intel only with integrated graphics",
                        "Intel Arc has driver maturity issues. Verify game compatibility before buying.", {}))
                if re.search(r'\b4096\b', t) or "cores" in t:
                    issues.append(TechnicalIssue("xe_cores_false_equivalence", "warning",
                        "'4096 cores' refers to Xe-cores, NOT CUDA cores — direct comparison is invalid",
                        "Compare actual game benchmarks, not core counts. Architectures differ.", {}))
                if "vulkan" in t and any(k in t for k in ["лучше", "better", "beats", "faster"]):
                    issues.append(TechnicalIssue("vulkan_cherry_picking", "warning",
                        "'Better in Vulkan' is selective benchmarking — Arc often loses in DX11/DX12",
                        "Arc A770 wins in Vulkan but struggles in DX11 and older games. Check 10+ benchmarks.", {}))
                if vram >= 16 and 0 < bw < 600:
                    issues.append(TechnicalIssue("arc_vram_bandwidth_mismatch", "info",
                        f"{vram}GB VRAM but {bw} GB/s bandwidth is lower than competitors",
                        "Large VRAM helps textures but bandwidth limits fill rate. Arc is competitive in price/perf, not raw speed.",
                        {"vram": vram, "bandwidth": bw}))

        elif category == "cpu":
            cpu_name = specs.get("cpu_name", "").lower()
            if "xeon" in cpu_name and any(k in t for k in ["gaming", "игров", "gamer"]):
                issues.append(TechnicalIssue("xeon_gaming_scam", "warning",
                    "Xeon CPUs are server/workstation processors with low IPC and old architecture; 16 Xeon cores often lose to 6-core modern CPUs in gaming",
                    "Xeon E5 v3/v4 have low IPC and clock. For gaming, buy modern Ryzen 5/7 or Intel i5/i7. Gaming depends on single-thread performance, not core count.", {}))
            if "xeon" in t and "e5-" not in t and "model" not in t:
                issues.append(TechnicalIssue("xeon_model_hidden", "warning",
                    "Xeon model not specified — information hiding; possible E5-2678 v3 or similar low-clock server CPU with 3.0GHz Turbo Boost",
                    "Without model number, you cannot verify specs. Many Xeon scams hide the exact model to sell obsolete server surplus as new.", {}))
            if "kf" in cpu_name and "no igpu" not in t:
                issues.append(TechnicalIssue("kf_no_igpu", "info",
                    "'KF' suffix means NO integrated GPU — requires discrete graphics card",
                    "If you don't have a dedicated GPU, the system won't display anything. Choose 'K' or non-K model.", {}))
            if "up to" in t and "ghz" in t:
                issues.append(TechnicalIssue("boost_clock_marketing", "info",
                    "'Up to X GHz' refers to single-core boost, not all-core sustained",
                    "Real-world all-core boost is 200-500MHz lower. Check reviews for sustained clocks under load.", {}))
            if "lga1151" in t or "lga 1151" in t:
                issues.append(TechnicalIssue("obsolete_platform", "warning",
                    "LGA1151 is an obsolete socket (8th/9th Gen Intel, 2017-2019)",
                    "No upgrade path. For modern builds choose LGA1700 (12th-14th Gen) or AM5 (Ryzen 7000+).", {}))
            tdp = specs.get("tdp_watts", 0) or specs.get("cpu_tdp", 0)
            pl2 = specs.get("pl2_watts", 0)
            if tdp > 0 and pl2 > tdp * 1.3 and "pl2" not in t and "turbo power" not in t:
                issues.append(TechnicalIssue("base_tdp_pl2_hidden", "warning",
                    f"{tdp}W is base TDP, but turbo power (PL2) reaches {pl2}W — cooling requirements not mentioned",
                    f"Sustained turbo needs quality cooler. A {pl2}W PL2 CPU needs 240mm+ AIO or high-end air cooler.",
                    {"tdp": tdp, "pl2": pl2}))
            if any(k in t for k in ["5800x3d", "7800x3d", "9800x3d"]):
                if any(k in t for k in ["уничтожает", "destroys", "beats", "crushes", "90%"]):
                    issues.append(TechnicalIssue("x3d_cherry_picking", "warning",
                        "3D V-Cache wins in select games but not universally — cherry-picking risk",
                        "5800X3D excels in cache-sensitive games but loses in productivity. Verify across 10+ titles.", {}))

        elif category == "ram":
            if "ecc" in t or "reg" in t or "registered" in t:
                issues.append(TechnicalIssue("ecc_reg_compatibility", "warning",
                    "ECC REG (Registered) server RAM requires server/workstation platform — NOT compatible with standard desktops",
                    "Standard consumer CPUs (Ryzen non-Pro, Intel Core i-series) do NOT support ECC REG. Verify motherboard compatibility.", {}))
            if any(k in t for k in ["more capacity beats faster speed", "capacity beats speed"]):
                issues.append(TechnicalIssue("capacity_vs_speed_subjective", "warning",
                    "'More capacity beats faster speed' is subjective and workload-dependent",
                    "For video editing, capacity matters. For gaming and compilation, speed (latency + bandwidth) matters more.", {}))

        elif category in ("ssd", "storage"):
            cap = specs.get("storage_gb", 0)
            ssd_price = specs.get("price_usd", 0)
            if cap >= 2000 and ssd_price > 0 and ssd_price < 50:
                issues.append(TechnicalIssue("fake_ssd_capacity", "critical",
                    f"{cap}GB SSD for ${ssd_price} is impossible — fake capacity",
                    "Fake SSDs use modified controllers to show 2TB while only having 128GB. Data corrupts when full.",
                    {"capacity": cap, "price": ssd_price}))
            if 0 < cap < 1000 and any(k in t for k in ["gaming", "game library"]):
                issues.append(TechnicalIssue("ssd_too_small_gaming", "warning",
                    f"{cap}GB SSD fills quickly — modern games are 100-150GB each",
                    "Call of Duty, Starfield exceed 100GB. 512GB holds 3-4 games plus Windows. 1TB minimum recommended.",
                    {"storage_gb": cap}))
            if "load games in seconds" in t or "load games" in t:
                issues.append(TechnicalIssue("random_iops_hidden", "warning",
                    "Game loading depends on random read IOPS (4K QD1), not sequential speed; high sequential MB/s is misleading for actual loading times",
                    "Sequential 7000MB/s looks impressive but game loading uses random 4K QD1 IOPS. QLC NAND is poor at random reads. Check IOPS specs, not sequential speed.", {}))
            if any(k in t for k in ["7000", "6500", "7200"]) and "sequential" in t:
                if "qlc" not in t and "tlc" not in t and "mlc" not in t:
                    issues.append(TechnicalIssue("qlc_peak_speed_hidden", "warning",
                        "High sequential speeds without NAND type disclosed — likely QLC with small SLC cache; sustained write speed drops to 100-300MB/s after cache fills",
                        "QLC NAND cache fills quickly. For sustained writes and heavy workloads, choose TLC with DRAM cache. Verify sustained write speeds in reviews.", {}))
            if "m.2" in t and "nvme" not in t and "sata" not in t:
                issues.append(TechnicalIssue("m2_nvme_confusion", "warning",
                    "M.2 is only a physical form factor, not an interface protocol — M.2 SATA SSDs exist at ~550MB/s same as 2.5\" SATA",
                    "M.2 slots come in B-key (SATA), M-key (NVMe), and B+M-key. SATA M.2 does not work in pure M-key slots. Verify slot compatibility before buying.", {}))

        elif category == "psu":
            watts = specs.get("psu_watts", 0)
            psu_price = specs.get("price_usd", 0)
            if "titanium" in t and psu_price > 0 and watts > 0 and psu_price / watts < 0.20:
                issues.append(TechnicalIssue("fake_psu_titanium", "critical",
                    f"{watts}W 80 Plus Titanium for ${psu_price} is physically impossible — quality units cost $200+",
                    "Fake 80 Plus badges are common. Verify on 80plus.org. Cheap PSUs risk fire and component damage.",
                    {"watts": watts, "price": psu_price}))
            if psu_price > 0 and psu_price < 50 and watts >= 500:
                issues.append(TechnicalIssue("cheap_psu_fire_risk", "critical",
                    f"{watts}W PSU for ${psu_price} implies no active PFC and cheap capacitors — fire risk",
                    "Quality 500W+ PSUs cost $50+ minimum. Under $40 indicates missing protections and thin wiring.",
                    {"price": psu_price, "watts": watts}))
            if "rtx 4090" in t and psu_price > 0 and psu_price < 100:
                issues.append(TechnicalIssue("cheap_psu_rtx4090", "critical",
                    f"${psu_price} PSU claiming RTX 4090 support is dangerous",
                    "RTX 4090 needs 850W+ quality PSU with strong 12V rail. Cheap PSUs can cause fires.",
                    {"price": psu_price, "watts": watts}))
            if "ce certified" in t and psu_price > 0 and psu_price < 50:
                issues.append(TechnicalIssue("ce_cert_fake", "warning",
                    "'CE certified' on no-name cheap PSU is easily faked — no verification link",
                    "CE marking is self-certified and often counterfeited. Look for UL, TÜV, or ETL with traceable numbers.", {}))
            if re.search(r"custom\s+(?:\w+\s+){0,3}power\s+solution|proprietary|optimized for our chassis", t):
                issues.append(TechnicalIssue("proprietary_psu", "warning",
                    "Proprietary/custom PSU — cannot be replaced with standard ATX PSU",
                    "Vendor lock-in: if PSU fails, you must buy from OEM. Limits upgrades and repairs.", {}))

        elif category in ("pc_build", "full_pc"):
            gpu_name = specs.get("gpu_name", "").lower()
            cpu_name = specs.get("cpu_name", "").lower()
            obsolete = ["gtx 1650", "gtx 1050", "gtx 750", "gt 1030", "rx 550", "rx 560"]
            for old in obsolete:
                if old in gpu_name and any(k in t for k in ["gaming", "игров", "perfect entry"]):
                    issues.append(TechnicalIssue("obsolete_gpu_gaming", "warning",
                        f"{old.upper()} is obsolete — insufficient for modern gaming even at 1080p Medium",
                        "Modern entry gaming needs RX 6600 / RTX 3060 minimum. This GPU is 5+ years old.",
                        {"gpu": old}))
            # Xeon E5 + integrated graphics = not gaming (check both gpu_name and raw text)
            has_igpu = "hd graphics" in gpu_name or "intel graphics" in gpu_name or "hd graphics" in t or "intel graphics" in t
            if "xeon e5" in cpu_name and has_igpu:
                if any(k in t for k in ["gaming", "игров", "cyberpunk", "ultra"]):
                    issues.append(TechnicalIssue("xeon_igpu_gaming_lie", "critical",
                        "Xeon E5 + integrated graphics cannot run modern AAA games at Ultra — HD Graphics P4000 is a 2012 iGPU without DX12 Ultimate support; this is an outright lie",
                        "HD Graphics P4000 is a 2012 iGPU with 4GB shared memory. It cannot run Cyberpunk 2077 at any playable settings. Modern gaming needs discrete GPU with 6GB+ VRAM.", {}))
            # Xeon W + gaming claim
            if "xeon w" in cpu_name and any(k in t for k in ["gaming", "игров", "gamer"]):
                issues.append(TechnicalIssue("xeon_w_gaming_misleading", "warning",
                    "Xeon W-series is a workstation CPU, not optimized for gaming — low clock speed and high latency hurt game performance compared to consumer i7/i9 or Ryzen",
                    "Xeon W excels in rendering but loses to consumer CPUs in gaming. For gaming builds, choose Ryzen 7/9 or Intel i7/i9.", {}))
            # Quadro + gaming claim
            if "quadro" in gpu_name and any(k in t for k in ["gaming", "игров", "gamer", "лучшее для игр"]):
                issues.append(TechnicalIssue("quadro_gaming_misleading", "warning",
                    "Quadro is a professional workstation GPU for CAD/3D; gaming performance matches lower-tier GeForce and drivers are optimized for professional apps, not games",
                    "Quadro RTX 4000 performs like RTX 2070 Super in games but costs more. Quadro drivers prioritize CAD/3D stability over gaming performance. Buy GeForce for gaming.", {}))
            ram = specs.get("ram_gb", 0)
            if ram > 0 and "ddr" not in t:
                issues.append(TechnicalIssue("ram_type_hidden", "info",
                    f"{ram}GB RAM but type/speed not disclosed — likely slow JEDEC DDR4-3200 or DDR5-4800 without XMP",
                    "OEMs often use DDR4-3200 or DDR5-4800 without XMP. Performance can be 10-20% lower. DDR3 server RAM via adapter adds high latency.",
                    {"ram_gb": ram}))

        elif category == "laptop":
            if any(k in t for k in ["gaming laptop", "игровой ноутбук"]):
                gpu = specs.get("gpu_name", "").lower()
                if not gpu or "uhd" in gpu or "iris" in gpu or "radeon 610" in gpu:
                    issues.append(TechnicalIssue("igpu_gaming_laptop", "warning",
                        "Integrated GPU marketed as 'gaming laptop' — cannot run modern titles well",
                        "iGPU gaming means 720p Low at 30fps. For real gaming, dedicated GPU (RTX 3060+) is required.", {}))

        return issues

    def _verdict(self, issues: List[TechnicalIssue]) -> tuple:
        critical = [i for i in issues if i.severity == "critical"]
        warnings = [i for i in issues if i.severity == "warning"]
        if critical:
            return "deceptive", "⚠️ Deceptive Marketing Detected", 0.9
        if warnings:
            return "suspicious", "⚡ Suspicious Claims Found", 0.7
        return "honest", "✅ Looks Legitimate", 0.85

    def _summary(self, issues: List[TechnicalIssue], product_name: str) -> str:
        if issues:
            return f"Analysis: {len(issues)} issue(s). " + issues[0].description
        return f"{product_name or 'Product'} specs appear consistent."


# Backwards-compatible aliases for pipeline.py
def SSDChecker(): return UnifiedChecker()  # noqa
def MonitorChecker(): return UnifiedChecker()  # noqa
def PSUChecker(): return UnifiedChecker()  # noqa
def MotherboardChecker(): return UnifiedChecker()  # noqa
def CoolingChecker(): return UnifiedChecker()  # noqa
def CaseChecker(): return UnifiedChecker()  # noqa
def CPUChecker(): return UnifiedChecker()  # noqa
def RAMChecker(): return UnifiedChecker()  # noqa
def StorageChecker(): return UnifiedChecker()  # noqa
def LaptopChecker(): return UnifiedChecker()  # noqa
def FullPCChecker(): return UnifiedChecker()  # noqa
