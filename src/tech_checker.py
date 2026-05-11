"""
TechTruth v2 — Enhanced Technical Checker
Rule-based analysis with multi-level detection and detailed recommendations.
Supports English and Russian marketing texts.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import re


@dataclass
class TechnicalIssue:
    """Detected technical issue with recommendation"""
    issue_type: str
    severity: str  # 'critical', 'warning', 'info'
    description: str
    recommendation: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    """Complete analysis report"""
    verdict: str
    label: str
    confidence: float
    issues: List[TechnicalIssue]
    summary: str
    recommendations: List[str]


class TechChecker:
    """
    Enhanced technical checker with comprehensive analysis.
    Uses rule-based checks with physical constraints validation.
    """

    # Physical thresholds
    THRESHOLDS = {
        # VRAM to bus width ratio (bits per GB)
        "vram_ratio_critical": 10,   # < 10 bits/GB = critical bottleneck
        "vram_ratio_warning": 16,    # < 16 bits/GB = potential bottleneck
        
        # Bandwidth requirements by resolution (GB/s)
        "bw_4k_min": 400,
        "bw_1440p_min": 250,
        "bw_1080p_min": 150,
        "bw_8k_min": 1200,
        
        # AI workload requirements
        "ai_vram_min": 8,
        "ai_vram_recommended": 12,
        "ai_vram_pro": 24,
        
        # Power supply recommendations
        "psu_headroom": 1.5,  # 50% headroom recommended
        
        # Price/performance thresholds
        "price_per_gb_vram_max": 50,  # $/GB VRAM
    }

    # GPU Tiers for context-aware analysis
    GPU_TIERS = {
        "entry": {"min_bw": 100, "min_vram": 4, "typical_bus": 128},
        "mid_range": {"min_bw": 250, "min_vram": 8, "typical_bus": 128},
        "upper_mid": {"min_bw": 400, "min_vram": 8, "typical_bus": 192},
        "high_end": {"min_bw": 500, "min_vram": 12, "typical_bus": 256},
        "enthusiast": {"min_bw": 800, "min_vram": 16, "typical_bus": 384},
    }

    def analyze(self, specs: Dict[str, Any], text: str = "") -> AnalysisReport:
        """
        Perform full technical analysis of specs.
        
        Args:
            specs: Dictionary of extracted specifications
            text: Original text for context analysis
            
        Returns:
            AnalysisReport with full analysis results
        """
        issues = []
        recommendations = []
        text_lower = text.lower()
        
        # Extract claims from text
        claims = self._extract_claims(text_lower)
        
        # 1. VRAM Bottleneck Analysis
        vram_issue = self._check_vram_bottleneck(specs)
        if vram_issue:
            issues.append(vram_issue)
            recommendations.append(vram_issue.recommendation)
        
        # 2. Bandwidth Analysis
        bw_issues = self._check_bandwidth(specs, claims)
        issues.extend(bw_issues)
        for issue in bw_issues:
            recommendations.append(issue.recommendation)
        
        # 3. AI Claims Analysis
        ai_issues = self._check_ai_claims(specs, claims)
        issues.extend(ai_issues)
        for issue in ai_issues:
            recommendations.append(issue.recommendation)
        
        # 4. Gaming Claims Analysis
        gaming_issues = self._check_gaming_claims(specs, claims)
        issues.extend(gaming_issues)
        for issue in gaming_issues:
            recommendations.append(issue.recommendation)
        
        # 5. Price/Value Analysis
        price_issue = self._check_price_value(specs)
        if price_issue:
            issues.append(price_issue)
            recommendations.append(price_issue.recommendation)
        
        # 6. Memory Type Consistency
        mem_issue = self._check_memory_consistency(specs)
        if mem_issue:
            issues.append(mem_issue)
            recommendations.append(mem_issue.recommendation)
        
        # 7. Technical Impossibilities
        imposs_issues = self._check_impossibilities(specs)
        issues.extend(imposs_issues)
        for issue in imposs_issues:
            recommendations.append(issue.recommendation)
        
        # 8. Marketing Hype Detection
        hype_issues = self._detect_marketing_hype(specs, claims, text_lower)
        issues.extend(hype_issues)
        for issue in hype_issues:
            recommendations.append(issue.recommendation)
        
        # 9. Intel Arc-specific issues
        arc_issues = self._check_arc_issues(specs, text_lower)
        issues.extend(arc_issues)
        for issue in arc_issues:
            recommendations.append(issue.recommendation)
        
        # Generate verdict
        verdict, label, confidence = self._generate_verdict(issues, specs)
        summary = self._generate_summary(issues, specs, verdict)
        
        return AnalysisReport(
            verdict=verdict,
            label=label,
            confidence=confidence,
            issues=issues,
            summary=summary,
            recommendations=list(set(recommendations))  # Remove duplicates
        )

    def _extract_claims(self, text_lower: str) -> Dict[str, bool]:
        """Extract marketing claims from text (bilingual)"""
        return {
            "4k_gaming": any(k in text_lower for k in ["4k gaming", "4к игр", "4k гейминг", "gaming 4k", "4к гейминг", "игры в 4к"]),
            "1440p_gaming": any(k in text_lower for k in ["1440p gaming", "2k gaming", "1440p гейминг", "игры в 1440p", "2к игр"]),
            "ai_ready": any(k in text_lower for k in ["ai ready", "ai-ready", "ai boost", "нейросет", "искусственный интеллект", "готов к ai"]),
            "pro_gaming": any(k in text_lower for k in ["pro gaming", "ultimate gaming", "extreme gaming", "про игр", "профессиональный гейминг", "киберспорт"]),
            "budget_gaming": any(k in text_lower for k in ["budget gaming", "дешев", "недорог", "бюджетн"]),
            "ray_tracing": any(k in text_lower for k in ["ray tracing", "ray-tracing", "рейтрейсинг", "трассировка лучей"]),
            "vr_ready": any(k in text_lower for k in ["vr ready", "vr-ready", "виртуальн", "готов к vr"]),
            "content_creation": any(k in text_lower for k in ["content creation", "видеомонтаж", "рендеринг", "монтаж", "3d modeling"]),
        }

    def _check_vram_bottleneck(self, specs: Dict[str, Any]) -> Optional[TechnicalIssue]:
        """Check for VRAM bottleneck due to narrow bus"""
        vram = specs.get("vram_gb")
        bus = specs.get("bus_width")
        bw = specs.get("bandwidth_gbs", 0)
        
        if vram is None or bus is None or vram <= 0 or bus <= 0:
            return None
        
        ratio = bus / vram
        
        # High-speed memory (GDDR6/GDDR6X) can compensate for narrow bus
        if bw >= 250 and ratio >= 6:
            return None
        
        if ratio < self.THRESHOLDS["vram_ratio_critical"]:
            return TechnicalIssue(
                issue_type="vram_bottleneck_critical",
                severity="critical",
                description=f"Critical bottleneck: {bus}-bit bus cannot effectively feed {vram}GB VRAM ({ratio:.1f} bits/GB)",
                recommendation=f"With {bus}-bit bus, effective usable VRAM is ~{int(bus/16)}GB. Expect texture streaming issues in VRAM-heavy games.",
                details={"bus_width": bus, "vram_gb": vram, "ratio": ratio}
            )
        elif ratio < self.THRESHOLDS["vram_ratio_warning"]:
            return TechnicalIssue(
                issue_type="vram_bottleneck_warning",
                severity="warning",
                description=f"Narrow bus: {bus}-bit for {vram}GB VRAM ({ratio:.1f} bits/GB, recommended 16+)",
                recommendation="VRAM capacity exists but bus width may limit effective throughput in high-texture scenarios.",
                details={"bus_width": bus, "vram_gb": vram, "ratio": ratio}
            )
        return None

    def _check_bandwidth(self, specs: Dict[str, Any], claims: Dict[str, bool]) -> List[TechnicalIssue]:
        """Check bandwidth adequacy for claimed use cases"""
        issues = []
        bw = specs.get("bandwidth_gbs")
        
        if bw is None:
            return issues
        
        # 4K gaming claim check
        if claims.get("4k_gaming") and bw < self.THRESHOLDS["bw_4k_min"]:
            issues.append(TechnicalIssue(
                issue_type="insufficient_bandwidth_4k",
                severity="critical",
                description=f"4K gaming claimed but bandwidth {bw} GB/s is below {self.THRESHOLDS['bw_4k_min']} GB/s minimum",
                recommendation=f"For 4K gaming, you need ≥{self.THRESHOLDS['bw_4k_min']} GB/s bandwidth. This GPU is suitable for 1440p at best.",
                details={"bandwidth": bw, "required": self.THRESHOLDS["bw_4k_min"]}
            ))
        
        # 1440p gaming check
        if claims.get("1440p_gaming") and bw < self.THRESHOLDS["bw_1440p_min"]:
            issues.append(TechnicalIssue(
                issue_type="insufficient_bandwidth_1440p",
                severity="warning",
                description=f"1440p gaming with only {bw} GB/s bandwidth may require lowered settings",
                recommendation=f"For comfortable 1440p, ≥{self.THRESHOLDS['bw_1440p_min']} GB/s is recommended.",
                details={"bandwidth": bw, "required": self.THRESHOLDS["bw_1440p_min"]}
            ))
        
        # Ray tracing bandwidth needs (only flag truly insufficient cards; 4060 Ti has ~288 GB/s and supports RT)
        if claims.get("ray_tracing") and bw < 250:
            issues.append(TechnicalIssue(
                issue_type="insufficient_bandwidth_rt",
                severity="info",
                description=f"Ray tracing may be limited with {bw} GB/s bandwidth — expect lowered settings",
                recommendation="For good ray tracing performance, ≥400 GB/s bandwidth is recommended (RTX 4070+).",
                details={"bandwidth": bw}
            ))
        
        return issues

    def _check_ai_claims(self, specs: Dict[str, Any], claims: Dict[str, bool]) -> List[TechnicalIssue]:
        """Check AI-related claims against hardware capabilities"""
        issues = []
        vram = specs.get("vram_gb", 0)
        has_ai_claim = claims.get("ai_ready") or specs.get("ai_claim", False)
        
        if not has_ai_claim:
            return issues
        
        if vram < self.THRESHOLDS["ai_vram_min"]:
            issues.append(TechnicalIssue(
                issue_type="ai_claim_false",
                severity="critical",
                description=f"AI claims with only {vram}GB VRAM - insufficient for any serious AI workload",
                recommendation="AI workloads need ≥8GB VRAM minimum. For Stable Diffusion: ≥12GB. For LLM inference: ≥16GB.",
                details={"vram": vram, "required_min": self.THRESHOLDS["ai_vram_min"]}
            ))
        elif vram < self.THRESHOLDS["ai_vram_recommended"]:
            issues.append(TechnicalIssue(
                issue_type="ai_claim_limited",
                severity="warning",
                description=f"AI possible but limited: {vram}GB VRAM restricts model size (recommend ≥{self.THRESHOLDS['ai_vram_recommended']}GB)",
                recommendation=f"With {vram}GB you can run basic AI inference. For training/fine-tuning: upgrade to ≥{self.THRESHOLDS['ai_vram_recommended']}GB.",
                details={"vram": vram}
            ))
        elif vram >= self.THRESHOLDS["ai_vram_pro"]:
            issues.append(TechnicalIssue(
                issue_type="ai_capable",
                severity="info",
                description=f"{vram}GB VRAM is excellent for AI/ML workloads",
                recommendation="Sufficient for LLM inference (7B-13B), Stable Diffusion training, and AI development.",
                details={"vram": vram}
            ))
        
        return issues

    def _check_gaming_claims(self, specs: Dict[str, Any], claims: Dict[str, bool]) -> List[TechnicalIssue]:
        """Check gaming claims against hardware"""
        issues = []
        vram = specs.get("vram_gb", 0)
        bus = specs.get("bus_width", 0)
        
        # Pro gaming claims on weak hardware
        if claims.get("pro_gaming"):
            if bus < 256:
                issues.append(TechnicalIssue(
                    issue_type="pro_gaming_weak_bus",
                    severity="warning",
                    description=f"'Pro/Extreme/Ultimate' gaming claim with {bus}-bit bus is misleading",
                    recommendation="Pro gaming requires ≥256-bit bus width. Consider high-end GPUs (RTX 4070+ or RX 7800 XT+).",
                    details={"bus_width": bus}
                ))
            if vram < 12:
                issues.append(TechnicalIssue(
                    issue_type="pro_gaming_low_vram",
                    severity="warning",
                    description=f"'Pro gaming' with {vram}GB VRAM - may struggle with max texture settings",
                    recommendation="Pro gaming benefits from ≥12GB VRAM for max texture quality.",
                    details={"vram": vram}
                ))
        
        # VRAM check for modern games
        if claims.get("4k_gaming") and vram < 12:
            issues.append(TechnicalIssue(
                issue_type="4k_low_vram",
                severity="critical",
                description=f"4K gaming needs ≥12GB VRAM, {vram}GB is insufficient for modern titles",
                recommendation="For 4K gaming: RTX 4070 Ti Super (16GB), RX 7900 XT (20GB), or RTX 4090 (24GB).",
                details={"vram": vram, "required": 12}
            ))
        
        return issues

    def _check_price_value(self, specs: Dict[str, Any]) -> Optional[TechnicalIssue]:
        """Check if price is reasonable for specs"""
        price = specs.get("price_usd")
        vram = specs.get("vram_gb", 0)
        bus = specs.get("bus_width", 0)
        bw = specs.get("bandwidth_gbs", 0)
        
        if not price or price <= 0:
            return None
        
        # Price per GB VRAM check
        if vram > 0:
            price_per_gb = price / vram
            if price_per_gb > self.THRESHOLDS["price_per_gb_vram_max"]:
                return TechnicalIssue(
                    issue_type="overpriced",
                    severity="warning",
                    description=f"${price} for {vram}GB = ${price_per_gb:.0f}/GB VRAM (expensive)",
                    recommendation=f"At ${price_per_gb:.0f}/GB, this is overpriced. Fair value is ~${self.THRESHOLDS['price_per_gb_vram_max']}/GB or less.",
                    details={"price": price, "vram": vram, "price_per_gb": price_per_gb}
                )
        
        # 128-bit bus GPUs over $500
        if bus == 128 and price > 500:
            return TechnicalIssue(
                issue_type="overpriced_128bit",
                severity="warning",
                description=f"${price} for 128-bit bus GPU is overpriced (128-bit cards should be <$400)",
                recommendation="128-bit bus GPUs are mid-range. Paying >$500 only makes sense for exceptional features.",
                details={"price": price, "bus_width": bus}
            )
        
        return None

    def _check_memory_consistency(self, specs: Dict[str, Any]) -> Optional[TechnicalIssue]:
        """Check if memory specs are physically consistent"""
        bus = specs.get("bus_width")
        bw = specs.get("bandwidth_gbs")
        mem_type = specs.get("memory_type", "GDDR6")
        
        if not bus or not bw:
            return None
        
        # Expected bandwidth calculation (simplified)
        mem_type = str(mem_type).upper()
        if "GDDR6X" in mem_type:
            expected_factor = 2.8
        elif "GDDR7" in mem_type:
            expected_factor = 4.0
        elif "GDDR6" in mem_type:
            expected_factor = 2.0
        elif "GDDR5" in mem_type:
            expected_factor = 1.4
        else:
            expected_factor = 2.0
        
        expected_bw = bus * expected_factor
        
        if bw < expected_bw * 0.7:
            return TechnicalIssue(
                issue_type="inconsistent_bandwidth",
                severity="warning",
                description=f"Bandwidth {bw} GB/s seems low for {bus}-bit {mem_type} (expected ~{expected_bw:.0f} GB/s)",
                recommendation="Verify specifications - this bandwidth is unusually low for the given bus width and memory type.",
                details={"bus": bus, "bandwidth": bw, "memory_type": mem_type, "expected": expected_bw}
            )
        
        return None

    def _check_impossibilities(self, specs: Dict[str, Any]) -> List[TechnicalIssue]:
        """Check for technically impossible specs"""
        issues = []
        
        bus = specs.get("bus_width", 0)
        if bus > 0 and bus not in [32, 64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 1024]:
            issues.append(TechnicalIssue(
                issue_type="invalid_bus_width",
                severity="critical",
                description=f"{bus}-bit is not a standard bus width",
                recommendation="Standard GPU bus widths: 64, 96, 128, 192, 256, 320, 384, 512-bit.",
                details={"bus_width": bus}
            ))
        
        vram = specs.get("vram_gb", 0)
        if vram > 0 and vram not in [2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 80, 96, 128]:
            issues.append(TechnicalIssue(
                issue_type="unusual_vram",
                severity="info",
                description=f"{vram}GB is an unusual VRAM capacity",
                recommendation="Common VRAM sizes: 4, 6, 8, 12, 16, 24, 32 GB. Verify if this is correct.",
                details={"vram": vram}
            ))
        
        return issues

    def _detect_marketing_hype(self, specs: Dict[str, Any], claims: Dict[str, bool], text_lower: str) -> List[TechnicalIssue]:
        """Detect marketing hype and misleading language (bilingual)"""
        issues = []
        
        # Check for superlative claims without substance
        hype_words = ["ultimate", "лучший", "best", "unbeatable", "revolutionary", "прорыв", "превосходный", "самый мощный"]
        found_hype = [w for w in hype_words if w in text_lower]
        
        if found_hype and not (claims.get("4k_gaming") or claims.get("ray_tracing")):
            # Hype without specific claims
            pass  # Not necessarily an issue, just marketing
        
        # Check for "future proof" claims — always skeptical
        if "future proof" in text_lower or "будущее" in text_lower or "запасом на будущее" in text_lower:
            vram = specs.get("vram_gb", 0)
            bus = specs.get("bus_width", 0)
            issues.append(TechnicalIssue(
                issue_type="future_proof_claim",
                severity="info",
                description="'Future proof' is a marketing term with no technical definition — be skeptical",
                recommendation=f"No hardware can guarantee compatibility with unreleased software. 'Future proof' typically requires ≥16GB VRAM and robust cooling.",
                details={"vram": vram, "bus_width": bus}
            ))
        
        # Check for misleading generation claims
        gen_markers = ["новое поколение", "next gen", "latest generation", "новейшее поколение"]
        if any(m in text_lower for m in gen_markers):
            if specs.get("vram_gb", 0) < 8:
                issues.append(TechnicalIssue(
                    issue_type="generation_hype",
                    severity="info",
                    description="'Next generation' marketing on low-spec hardware",
                    recommendation="New generation doesn't always mean better specs. Check actual performance numbers.",
                    details={}
                ))

        # DLSS Frame Generation latency not disclosed
        if "frame generation" in text_lower and "dlss" in text_lower:
            if "latency" not in text_lower and "lag" not in text_lower:
                issues.append(TechnicalIssue(
                    issue_type="dlss_latency_hidden",
                    severity="info",
                    description="DLSS Frame Generation increases input latency — critical for competitive gaming but not disclosed",
                    recommendation="Frame Generation adds 10-20ms latency. Disable for competitive FPS. Fine for single-player and visuals.",
                    details={}
                ))
        
        return issues

    def _check_arc_issues(self, specs: Dict[str, Any], text_lower: str) -> List[TechnicalIssue]:
        """Intel Arc specific deception detection"""
        issues = []
        gpu_name = specs.get("name", specs.get("gpu_name", "")).lower()
        
        if "arc" not in gpu_name:
            return issues
        
        # 1. Intel Arc as discrete GPU — buyer confusion risk
        if "intel" in text_lower and ("дискретн" in text_lower or "discrete" in text_lower):
            issues.append(TechnicalIssue(
                issue_type="arc_discrete_confusion",
                severity="warning",
                description="Intel Arc is a real discrete GPU, but many buyers associate Intel only with integrated graphics",
                recommendation="Intel Arc has driver maturity issues. Verify game compatibility before buying. Not all titles run well on Arc.",
                details={}
            ))
        
        # 2. Xe-cores vs CUDA cores false equivalence
        if re.search(r'\b4096\b', text_lower) or "cores" in text_lower:
            issues.append(TechnicalIssue(
                issue_type="xe_cores_false_equivalence",
                severity="warning",
                description="'4096 cores' refers to Xe-cores/Execution Units, NOT CUDA cores — direct number comparison is invalid",
                recommendation="Xe-cores, CUDA cores, and Stream Processors have different architectures. Compare actual game benchmarks, not core counts.",
                details={}
            ))
        
        # 3. Vulkan cherry-picking
        if "vulkan" in text_lower and any(k in text_lower for k in ["лучше", "better", "beats", "faster"]):
            issues.append(TechnicalIssue(
                issue_type="vulkan_cherry_picking",
                severity="warning",
                description="'Better than RTX 3060 in Vulkan' is selective benchmarking — Arc often loses in DX11/DX12",
                recommendation="Arc A770 wins in Vulkan but struggles in DX11 and older games due to immature drivers. Check 10+ game benchmarks.",
                details={}
            ))
        
        # 4. DX9/DX10 compatibility hidden
        if any(k in text_lower for k in ["ray tracing", "av1", "编码", "кодирование"]):
            issues.append(TechnicalIssue(
                issue_type="arc_dx9_dx10_issues",
                severity="info",
                description="Arc GPUs have known compatibility issues with older DX9/DX10 games",
                recommendation="If you play legacy titles (pre-2015), Arc may have rendering bugs or poor performance. Verify your specific games on Arc forums.",
                details={}
            ))
        
        # 5. 16GB VRAM but lower bandwidth than competitors
        vram = specs.get("vram_gb", 0)
        bw = specs.get("bandwidth_gbs", 0)
        if vram >= 16 and 0 < bw < 600:
            issues.append(TechnicalIssue(
                issue_type="arc_vram_bandwidth_mismatch",
                severity="info",
                description=f"{vram}GB VRAM is impressive, but {bw} GB/s bandwidth is lower than RTX 4060 Ti / RX 7700 XT competitors",
                recommendation="Large VRAM helps in texture-heavy scenarios, but bandwidth limits fill rate. Arc A770 is competitive in price/performance, not raw speed.",
                details={"vram": vram, "bandwidth": bw}
            ))
        
        return issues

    def _generate_verdict(self, issues: List[TechnicalIssue], specs: Dict[str, Any]) -> tuple:
        """Generate final verdict from issues"""
        critical = [i for i in issues if i.severity == "critical"]
        warnings = [i for i in issues if i.severity == "warning"]
        
        if critical:
            return "deceptive", "⚠️ Deceptive Marketing Detected", 0.85
        elif warnings:
            return "suspicious", "⚡ Suspicious Claims Found", 0.65
        elif issues:
            return "mostly_honest", "✅ Mostly Honest", 0.85
        else:
            return "honest", "✅ Honest Marketing", 0.95

    def _generate_summary(self, issues: List[TechnicalIssue], specs: Dict[str, Any], verdict: str) -> str:
        """Generate human-readable summary"""
        critical = [i for i in issues if i.severity == "critical"]
        warnings = [i for i in issues if i.severity == "warning"]
        
        gpu = specs.get("gpu_name", "This GPU")
        
        if critical:
            return f"{gpu}: Found {len(critical)} critical issue(s) indicating deceptive marketing. " + \
                   "; ".join([i.description for i in critical[:2]])
        elif warnings:
            return f"{gpu}: Found {len(warnings)} warning(s). Marketing may be misleading. " + \
                   "; ".join([i.description for i in warnings[:2]])
        elif issues:
            return f"{gpu}: Minor observations found, but marketing appears generally accurate."
        else:
            return f"{gpu}: No issues detected. Marketing appears accurate."


# Convenience function
def check_specs(specs: Dict[str, Any], text: str = "") -> AnalysisReport:
    """Quick check function"""
    checker = TechChecker()
    return checker.analyze(specs, text)
