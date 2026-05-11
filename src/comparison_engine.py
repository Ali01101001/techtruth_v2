"""
TechTruth v2 — GPU Comparison Engine
Advanced comparison of 2+ GPUs with fairness analysis and deception detection.
Handles natural language comparison queries.
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum


class ComparisonType(Enum):
    SIDE_BY_SIDE = "side_by_side"
    VS_STYLE = "vs"
    RECOMMENDATION = "recommendation"
    VALUE_COMPARISON = "value"


@dataclass
class GPUSpec:
    """GPU specification for comparison"""
    name: str
    brand: str = ""
    vram_gb: int = 0
    bus_width: int = 0
    bandwidth_gbs: float = 0
    tdp_watts: int = 0
    price_usd: int = 0
    tier: str = "unknown"
    cuda_cores: int = 0
    stream_processors: int = 0
    ai_tops: float = 0.0
    score_gaming: float = 0.0  # Normalized gaming score
    score_ai: float = 0.0  # Normalized AI score
    score_value: float = 0.0  # Value score


@dataclass
class ComparisonResult:
    """Result of GPU comparison"""
    gpus: List[GPUSpec]
    comparison_type: ComparisonType
    is_fair: bool
    deception_markers: List[str]
    winner: Optional[str]
    value_winner: Optional[str]
    analysis: str
    detailed_comparison: Dict[str, Any]
    recommendations: List[str]


class GPUComparer:
    """
    Advanced GPU comparison engine.
    Detects cherry-picking, unfair comparisons, and marketing tricks.
    """

    # Known deceptive comparison patterns
    DECEPTIVE_PATTERNS = [
        (r"\d+%\s*(?:быстрее|faster).*?(?:в одном|in one|only in)", "cherry_picking_single_test"),
        (r"(?:быстрее|faster).*?\d+%.*?(?:только|only).*?(?:в|in)", "cherry_picking_single_test"),
        (r"(?:лучший|best|winner|champion).*?(?:в категории|in category)", "narrow_category_win"),
        (r"(?:дешевле|cheaper).*?(?:на|by).*?\d+%.*?\$", "price_only_comparison"),
        (r"\$\d+.*?(?:vs|против|versus).*?\$\d+", "price_only_no_performance"),
        (r"(?:ситуативно|situational|в определенных|in specific)", "situational_advantage"),
        (r"(?:только при|only when|в режиме|in mode)", "conditional_performance"),
    ]

    # Fair comparison indicators
    FAIR_INDICATORS = [
        r"(?:полный|full|complete).*?(?:тест|benchmark|review)",
        r"(?:средний|average).*?(?:результат|result|fps)",
        r"(?:все|all).*?(?:разрешения|resolutions|games)",
        r"(?:производительность|performance).*?(?:в целом|overall)",
    ]

    # GPU tier scores for gaming performance estimation
    TIER_GAMING_SCORES = {
        "entry": 25,
        "mid_range": 45,
        "upper_mid": 65,
        "high_end": 80,
        "enthusiast": 95,
    }

    def compare(self, gpu1: Dict[str, Any], gpu2: Dict[str, Any], 
                context_text: str = "") -> ComparisonResult:
        """
        Compare two GPUs with fairness analysis.
        
        Args:
            gpu1: First GPU specs
            gpu2: Second GPU specs
            context_text: Original text for deception detection
            
        Returns:
            ComparisonResult with full analysis
        """
        # Convert to GPUSpec
        spec1 = self._to_spec(gpu1)
        spec2 = self._to_spec(gpu2)
        
        # Detect comparison type
        comp_type = self._detect_comparison_type(context_text)
        
        # Check for deception markers
        deception_markers = self._detect_deception(context_text)
        
        # Detect cherry-picking
        cherry_picked = self._detect_cherry_picking(context_text)
        if cherry_picked:
            deception_markers.append("cherry_picking")
        
        # Calculate scores
        spec1.score_gaming = self._calc_gaming_score(spec1)
        spec1.score_ai = self._calc_ai_score(spec1)
        spec1.score_value = self._calc_value_score(spec1)
        
        spec2.score_gaming = self._calc_gaming_score(spec2)
        spec2.score_ai = self._calc_ai_score(spec2)
        spec2.score_value = self._calc_value_score(spec2)
        
        # Determine winner
        winner = self._determine_winner(spec1, spec2)
        value_winner = spec1.name if spec1.score_value > spec2.score_value else spec2.name
        
        # Generate detailed comparison
        detailed = self._generate_detailed_comparison(spec1, spec2)
        
        # Check fairness
        is_fair = len(deception_markers) == 0
        
        # Generate analysis text
        analysis = self._generate_analysis(spec1, spec2, winner, deception_markers, detailed)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(spec1, spec2, winner, detailed, context_text)
        
        return ComparisonResult(
            gpus=[spec1, spec2],
            comparison_type=comp_type,
            is_fair=is_fair,
            deception_markers=list(set(deception_markers)),
            winner=winner,
            value_winner=value_winner,
            analysis=analysis,
            detailed_comparison=detailed,
            recommendations=recommendations
        )

    def compare_multiple(self, gpus: List[Dict[str, Any]], context_text: str = "") -> Dict[str, Any]:
        """Compare multiple GPUs and rank them"""
        specs = [self._to_spec(g) for g in gpus]
        
        # Calculate scores for all
        for spec in specs:
            spec.score_gaming = self._calc_gaming_score(spec)
            spec.score_ai = self._calc_ai_score(spec)
            spec.score_value = self._calc_value_score(spec)
        
        # Rank by gaming score
        gaming_ranked = sorted(specs, key=lambda x: x.score_gaming, reverse=True)
        value_ranked = sorted(specs, key=lambda x: x.score_value, reverse=True)
        ai_ranked = sorted(specs, key=lambda x: x.score_ai, reverse=True)
        
        return {
            "by_gaming": [(s.name, round(s.score_gaming, 1)) for s in gaming_ranked],
            "by_value": [(s.name, round(s.score_value, 1)) for s in value_ranked],
            "by_ai": [(s.name, round(s.score_ai, 1)) for s in ai_ranked],
            "overall_winner": gaming_ranked[0].name if gaming_ranked else None,
            "value_winner": value_ranked[0].name if value_ranked else None,
            "ai_winner": ai_ranked[0].name if ai_ranked else None,
        }

    def _to_spec(self, gpu: Dict[str, Any]) -> GPUSpec:
        """Convert dict to GPUSpec"""
        return GPUSpec(
            name=gpu.get("name", "Unknown"),
            brand=gpu.get("brand", ""),
            vram_gb=gpu.get("vram_gb", 0),
            bus_width=gpu.get("bus_width", 0),
            bandwidth_gbs=gpu.get("bandwidth_gbs", 0),
            tdp_watts=gpu.get("tdp_watts", 0),
            price_usd=gpu.get("price_usd", 0),
            tier=gpu.get("tier", "unknown"),
            cuda_cores=gpu.get("cuda_cores", 0),
            stream_processors=gpu.get("stream_processors", 0),
            ai_tops=gpu.get("ai_tops", 0.0)
        )

    def _calc_gaming_score(self, spec: GPUSpec) -> float:
        """Calculate normalized gaming score (0-100)"""
        # Base score from tier
        base_score = self.TIER_GAMING_SCORES.get(spec.tier, 40)
        
        # Bandwidth contribution (up to +20 points)
        bw_bonus = min(20, (spec.bandwidth_gbs / 1200) * 20)
        
        # VRAM contribution (up to +10 points)
        vram_bonus = min(10, (spec.vram_gb / 24) * 10)
        
        # Core count bonus (up to +10 points)
        cores = spec.cuda_cores or spec.stream_processors or 0
        core_bonus = min(10, (cores / 16000) * 10)
        
        # Bus width bonus (up to +5 points)
        bus_bonus = min(5, (spec.bus_width / 512) * 5)
        
        return base_score + bw_bonus + vram_bonus + core_bonus + bus_bonus

    def _calc_ai_score(self, spec: GPUSpec) -> float:
        """Calculate normalized AI/ML score (0-100)"""
        # If we have ai_tops from database, use it directly
        if spec.ai_tops > 0:
            ai_tops_score = min(70, (spec.ai_tops / 2000) * 70)
        else:
            ai_tops_score = 0
        
        # VRAM is critical for AI (up to 25 points)
        vram_score = min(25, (spec.vram_gb / 32) * 25)
        
        # Bandwidth matters for training (up to +5 points)
        bw_score = min(5, spec.bandwidth_gbs / 200)
        
        # Brand ecosystem bonus
        brand_bonus = 10 if spec.brand.upper() == "NVIDIA" else 5 if spec.brand.upper() == "AMD" else 0
        
        return ai_tops_score + vram_score + bw_score + brand_bonus

    def _calc_value_score(self, spec: GPUSpec) -> float:
        """Calculate value score (performance per dollar)"""
        if spec.price_usd <= 0:
            return 0
        gaming_score = self._calc_gaming_score(spec)
        # Normalize: score per $100, scaled to be comparable
        return (gaming_score / spec.price_usd) * 100

    def _detect_comparison_type(self, text: str) -> ComparisonType:
        """Detect the type of comparison from text"""
        text_lower = text.lower()
        
        if any(k in text_lower for k in ["vs", "versus", "против", "against"]):
            return ComparisonType.VS_STYLE
        elif any(k in text_lower for k in ["рекоменд", "recommend", "лучше выбрать", "which", "стоит ли", "какой купить"]):
            return ComparisonType.RECOMMENDATION
        elif any(k in text_lower for k in ["цена", "price", "дешевле", "cheaper", "value", "выгоднее"]):
            return ComparisonType.VALUE_COMPARISON
        
        return ComparisonType.SIDE_BY_SIDE

    def _detect_deception(self, text: str) -> List[str]:
        """Detect deceptive comparison patterns"""
        markers = []
        text_lower = text.lower()
        
        for pattern, marker_type in self.DECEPTIVE_PATTERNS:
            if re.search(pattern, text_lower):
                markers.append(marker_type)
        
        return markers

    def _detect_cherry_picking(self, text: str) -> bool:
        """Detect cherry-picking in comparison text"""
        text_lower = text.lower()
        
        # Single test cherry-picking
        single_test_indicators = [
            "в одном тесте", "in one test", "only one test",
            "в одной игре", "in one game", "single game",
            "в одном бенчмарке", "single benchmark",
            "выбранный тест", "selected test", "handpicked",
        ]
        
        has_single = any(ind in text_lower for ind in single_test_indicators)
        
        # Percentage without context
        has_percentage = bool(re.search(r'\d+%', text))
        has_context = any(ind in text_lower for ind in [
            "в среднем", "on average", "overall", "в целом",
            "все тесты", "all tests", "все игры", "all games"
        ])
        
        return has_single or (has_percentage and not has_context)

    def _determine_winner(self, spec1: GPUSpec, spec2: GPUSpec) -> Optional[str]:
        """Determine overall winner based on scores"""
        if spec1.score_gaming > spec2.score_gaming * 1.05:
            return spec1.name
        elif spec2.score_gaming > spec1.score_gaming * 1.05:
            return spec2.name
        return "Tie"  # Within 5%

    def _generate_detailed_comparison(self, spec1: GPUSpec, spec2: GPUSpec) -> Dict[str, Any]:
        """Generate detailed comparison metrics"""
        return {
            "vram": {
                spec1.name: spec1.vram_gb,
                spec2.name: spec2.vram_gb,
                "difference": spec1.vram_gb - spec2.vram_gb,
                "winner": spec1.name if spec1.vram_gb > spec2.vram_gb else spec2.name if spec2.vram_gb > spec1.vram_gb else "Tie"
            },
            "bandwidth": {
                spec1.name: spec1.bandwidth_gbs,
                spec2.name: spec2.bandwidth_gbs,
                "difference": spec1.bandwidth_gbs - spec2.bandwidth_gbs,
                "winner": spec1.name if spec1.bandwidth_gbs > spec2.bandwidth_gbs else spec2.name if spec2.bandwidth_gbs > spec1.bandwidth_gbs else "Tie"
            },
            "bus_width": {
                spec1.name: spec1.bus_width,
                spec2.name: spec2.bus_width,
                "difference": spec1.bus_width - spec2.bus_width,
                "winner": spec1.name if spec1.bus_width > spec2.bus_width else spec2.name if spec2.bus_width > spec1.bus_width else "Tie"
            },
            "price": {
                spec1.name: spec1.price_usd,
                spec2.name: spec2.price_usd,
                "difference": spec1.price_usd - spec2.price_usd,
                "winner": spec2.name if spec2.price_usd < spec1.price_usd else spec1.name if spec1.price_usd < spec2.price_usd else "Tie"
            },
            "tdp": {
                spec1.name: spec1.tdp_watts,
                spec2.name: spec2.tdp_watts,
                "difference": spec1.tdp_watts - spec2.tdp_watts,
                "winner": spec2.name if spec2.tdp_watts < spec1.tdp_watts else spec1.name if spec1.tdp_watts < spec2.tdp_watts else "Tie"
            },
            "gaming_score": {
                spec1.name: round(spec1.score_gaming, 1),
                spec2.name: round(spec2.score_gaming, 1),
                "winner": spec1.name if spec1.score_gaming > spec2.score_gaming else spec2.name if spec2.score_gaming > spec1.score_gaming else "Tie"
            },
            "ai_score": {
                spec1.name: round(spec1.score_ai, 1),
                spec2.name: round(spec2.score_ai, 1),
                "winner": spec1.name if spec1.score_ai > spec2.score_ai else spec2.name if spec2.score_ai > spec1.score_ai else "Tie"
            },
            "value_score": {
                spec1.name: round(spec1.score_value, 1),
                spec2.name: round(spec2.score_value, 1),
                "winner": spec1.name if spec1.score_value > spec2.score_value else spec2.name if spec2.score_value > spec1.score_value else "Tie"
            },
        }

    def _generate_analysis(self, spec1: GPUSpec, spec2: GPUSpec, 
                          winner: Optional[str], deception_markers: List[str],
                          detailed: Dict[str, Any]) -> str:
        """Generate human-readable analysis"""
        parts = []
        
        # Headline
        if winner and winner != "Tie":
            parts.append(f"**{winner}** leads in overall gaming performance.")
        else:
            parts.append("Both GPUs are closely matched in overall performance.")
        
        # VRAM comparison
        vram_diff = detailed["vram"]["difference"]
        if abs(vram_diff) >= 4:
            more_vram = spec1.name if vram_diff > 0 else spec2.name
            parts.append(f"{more_vram} has {abs(vram_diff)}GB more VRAM, beneficial for high-resolution textures and AI workloads.")
        elif abs(vram_diff) >= 2:
            more_vram = spec1.name if vram_diff > 0 else spec2.name
            parts.append(f"{more_vram} has {abs(vram_diff)}GB more VRAM.")
        
        # Bandwidth comparison
        bw_diff = detailed["bandwidth"]["difference"]
        if abs(bw_diff) >= 200:
            more_bw = spec1.name if bw_diff > 0 else spec2.name
            parts.append(f"{more_bw} has significantly higher bandwidth (+{abs(bw_diff):.0f} GB/s).")
        elif abs(bw_diff) >= 100:
            more_bw = spec1.name if bw_diff > 0 else spec2.name
            parts.append(f"{more_bw} has higher bandwidth (+{abs(bw_diff):.0f} GB/s).")
        
        # Value comparison
        val_winner = detailed["value_score"]["winner"]
        if val_winner and val_winner != "Tie":
            parts.append(f"{val_winner} offers better value for money.")
        
        # AI comparison
        ai_winner = detailed["ai_score"]["winner"]
        if ai_winner and ai_winner != "Tie" and abs(spec1.score_ai - spec2.score_ai) > 10:
            parts.append(f"For AI/ML workloads: **{ai_winner}** is better suited.")
        
        # Deception warnings
        if deception_markers:
            parts.append(f"\n⚠️ **Warning**: Detected potential {', '.join(deception_markers)} in the comparison.")
        
        return " ".join(parts)

    def _generate_recommendations(self, spec1: GPUSpec, spec2: GPUSpec,
                                  winner: Optional[str], detailed: Dict,
                                  context_text: str = "") -> List[str]:
        """Generate purchase recommendations"""
        recs = []
        text_lower = context_text.lower()
        
        # Detect use case from context
        is_ai = any(k in text_lower for k in ["ai", "machine learning", "deep learning", "stable diffusion", "llm", "нейросет"])
        is_4k = any(k in text_lower for k in ["4k", "4к", "2160p"])
        is_1440p = any(k in text_lower for k in ["1440p", "2k", "2560x1440"])
        
        # Gaming recommendation
        gaming_winner = detailed["gaming_score"]["winner"]
        if gaming_winner and gaming_winner != "Tie":
            if is_4k:
                recs.append(f"For 4K gaming: **{gaming_winner}** provides better performance.")
            elif is_1440p:
                recs.append(f"For 1440p gaming: **{gaming_winner}** is the better choice.")
            else:
                recs.append(f"For gaming: **{gaming_winner}** provides better overall performance.")
        
        # AI recommendation
        ai_winner = detailed["ai_score"]["winner"]
        if ai_winner and ai_winner != "Tie":
            if abs(spec1.score_ai - spec2.score_ai) > 15:
                recs.append(f"For AI/ML: **{ai_winner}** is significantly better (VRAM and CUDA matter).")
            elif is_ai:
                recs.append(f"For AI/ML: **{ai_winner}** has the edge.")
        
        # Value recommendation
        val_winner = detailed["value_score"]["winner"]
        price_diff = abs(spec1.price_usd - spec2.price_usd)
        if price_diff > 50 and val_winner and val_winner != "Tie":
            recs.append(f"For budget: **{val_winner}** offers better price/performance ratio.")
        
        # VRAM warning
        if spec1.vram_gb < 8 and spec2.vram_gb < 8:
            recs.append("⚠️ Both GPUs have limited VRAM. Consider 8GB+ models for modern games.")
        elif spec1.vram_gb < 12 and spec2.vram_gb < 12 and (is_4k or is_ai):
            recs.append("⚠️ For 4K/AI workloads, 12GB+ VRAM is strongly recommended.")
        
        # Bottleneck warning
        for spec in [spec1, spec2]:
            if spec.bus_width > 0 and spec.vram_gb > 0:
                ratio = spec.bus_width / spec.vram_gb
                if ratio < 16:
                    recs.append(f"⚠️ {spec.name}: {spec.bus_width}-bit bus may bottleneck {spec.vram_gb}GB VRAM.")
        
        return recs

    def natural_compare(self, text: str, db_lookup) -> Optional[ComparisonResult]:
        """
        Parse natural language comparison text and compare GPUs.
        
        Args:
            text: Natural language text like "Should I get RTX 4070 or RX 7800 XT?"
            db_lookup: GPU database lookup object
            
        Returns:
            ComparisonResult or None if can't parse
        """
        # Extract GPU names from text
        gpu_names = self._extract_gpu_names(text)
        
        if len(gpu_names) < 2:
            return None
        
        # Look up specs
        gpu_specs = []
        for name in gpu_names[:2]:  # Compare first 2 found
            spec = db_lookup.find_gpu(name)
            if spec:
                gpu_specs.append(spec)
        
        if len(gpu_specs) < 2:
            return None
        
        return self.compare(gpu_specs[0], gpu_specs[1], text)

    def _extract_gpu_names(self, text: str) -> List[str]:
        """Extract GPU model names from natural text"""
        patterns = [
            r"RTX\s*\d{4}\s*(?:Ti|SUPER)?",
            r"RX\s*\d{4}\s*(?:XT|XTX|GRE)?",
            r"GTX\s*\d{3,4}\s*(?:Ti)?",
            r"Arc\s*[AB]\d{3,4}",
        ]
        
        found = []
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                name = match.group(0).replace(" ", "")
                if name not in found:
                    found.append(name)
        
        return found


# Convenience functions
def compare_two_gpus(gpu1: Dict[str, Any], gpu2: Dict[str, Any], text: str = "") -> ComparisonResult:
    """Quick comparison of two GPUs"""
    comparer = GPUComparer()
    return comparer.compare(gpu1, gpu2, text)


def rank_gpus(gpus: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rank multiple GPUs"""
    comparer = GPUComparer()
    return comparer.compare_multiple(gpus)
