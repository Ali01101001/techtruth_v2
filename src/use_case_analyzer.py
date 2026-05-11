"""
TechTruth v2 — Use Case Analyzer
Analyzes hardware combinations for specific use cases:
- Gaming (1080p, 1440p, 4K)
- 3D Modeling & Rendering
- AI/ML Workloads
- Video Editing
- Ray Tracing
- VR
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class UseCase(Enum):
    GAMING_1080P = "gaming_1080p"
    GAMING_1440P = "gaming_1440p"
    GAMING_4K = "gaming_4k"
    MODELING_3D = "3d_modeling"
    AI_ML = "ai_ml"
    VIDEO_EDITING = "video_editing"
    RAY_TRACING = "ray_tracing"
    VR = "vr"


@dataclass
class UseCaseResult:
    """Result of use case analysis"""
    use_case: str
    suitable: bool
    suitability_score: float  # 0-100
    bottlenecks: List[str]
    recommendations: List[str]
    minimum_gpu_tier: str
    recommended_gpu_tier: str
    ram_recommendation: str


@dataclass
class ComponentCombo:
    """PC component combination"""
    gpu: Dict[str, Any]
    cpu: Optional[Dict[str, Any]] = None
    ram: Optional[Dict[str, Any]] = None
    psu: Optional[Dict[str, Any]] = None
    monitor: Optional[Dict[str, Any]] = None


class UseCaseAnalyzer:
    """
    Analyzes hardware component combinations for specific use cases.
    Provides detailed recommendations based on synergy between components.
    """

    # Use case requirements
    REQUIREMENTS = {
        UseCase.GAMING_1080P: {
            "min_gpu_tier": "entry",
            "recommended_gpu_tier": "mid_range",
            "min_vram": 6,
            "recommended_vram": 8,
            "min_bandwidth": 150,
            "min_ram": 16,
            "recommended_ram": 16,
            "needs_fast_cpu": False,
            "description": "1080p Gaming - most modern GPUs handle this well",
        },
        UseCase.GAMING_1440P: {
            "min_gpu_tier": "mid_range",
            "recommended_gpu_tier": "upper_mid",
            "min_vram": 8,
            "recommended_vram": 12,
            "min_bandwidth": 300,
            "min_ram": 16,
            "recommended_ram": 32,
            "needs_fast_cpu": True,
            "description": "1440p Gaming - needs solid mid-range GPU or better",
        },
        UseCase.GAMING_4K: {
            "min_gpu_tier": "high_end",
            "recommended_gpu_tier": "enthusiast",
            "min_vram": 12,
            "recommended_vram": 16,
            "min_bandwidth": 500,
            "min_ram": 32,
            "recommended_ram": 32,
            "needs_fast_cpu": True,
            "description": "4K Gaming - requires high-end GPU with ample VRAM",
        },
        UseCase.MODELING_3D: {
            "min_gpu_tier": "upper_mid",
            "recommended_gpu_tier": "high_end",
            "min_vram": 8,
            "recommended_vram": 12,
            "min_bandwidth": 300,
            "min_ram": 32,
            "recommended_ram": 64,
            "needs_fast_cpu": True,
            "description": "3D Modeling - viewport performance needs bandwidth and VRAM",
        },
        UseCase.AI_ML: {
            "min_gpu_tier": "high_end",
            "recommended_gpu_tier": "enthusiast",
            "min_vram": 12,
            "recommended_vram": 24,
            "min_bandwidth": 400,
            "min_ram": 32,
            "recommended_ram": 64,
            "needs_fast_cpu": True,
            "description": "AI/ML Workloads - VRAM is critical, CUDA/ROCm support needed",
        },
        UseCase.VIDEO_EDITING: {
            "min_gpu_tier": "mid_range",
            "recommended_gpu_tier": "upper_mid",
            "min_vram": 8,
            "recommended_vram": 16,
            "min_bandwidth": 250,
            "min_ram": 32,
            "recommended_ram": 64,
            "needs_fast_cpu": True,
            "description": "Video Editing - VRAM helps with timeline scrubbing and effects",
        },
        UseCase.RAY_TRACING: {
            "min_gpu_tier": "upper_mid",
            "recommended_gpu_tier": "high_end",
            "min_vram": 8,
            "recommended_vram": 12,
            "min_bandwidth": 400,
            "min_ram": 16,
            "recommended_ram": 32,
            "needs_fast_cpu": False,
            "description": "Ray Tracing - needs RT cores and high bandwidth",
        },
        UseCase.VR: {
            "min_gpu_tier": "upper_mid",
            "recommended_gpu_tier": "high_end",
            "min_vram": 8,
            "recommended_vram": 12,
            "min_bandwidth": 350,
            "min_ram": 16,
            "recommended_ram": 32,
            "needs_fast_cpu": True,
            "description": "VR - needs consistent 90fps, bandwidth critical",
        },
    }

    # GPU tier ranking
    TIER_RANKS = {
        "entry": 1,
        "mid_range": 2,
        "upper_mid": 3,
        "high_end": 4,
        "enthusiast": 5,
    }

    # CPU tier ranking
    CPU_TIER_RANKS = {
        "entry": 1,
        "mid_range": 2,
        "upper_mid": 3,
        "high_end": 4,
        "enthusiast": 5,
    }

    def analyze_combo(self, components: ComponentCombo, use_case: UseCase) -> UseCaseResult:
        """
        Analyze a component combination for a specific use case.
        
        Args:
            components: ComponentCombo with GPU, CPU, RAM, etc.
            use_case: Target use case
            
        Returns:
            UseCaseResult with suitability analysis
        """
        req = self.REQUIREMENTS[use_case]
        gpu = components.gpu or {}
        cpu = components.cpu or {}
        ram = components.ram or {}
        
        bottlenecks = []
        recommendations = []
        score = 100

        # 1. GPU Tier Check
        gpu_tier = gpu.get("tier", "unknown")
        gpu_tier_rank = self.TIER_RANKS.get(gpu_tier, 0)
        min_tier_rank = self.TIER_RANKS.get(req["min_gpu_tier"], 0)
        rec_tier_rank = self.TIER_RANKS.get(req["recommended_gpu_tier"], 0)

        if gpu_tier_rank < min_tier_rank:
            bottlenecks.append(f"GPU tier '{gpu_tier}' below minimum '{req['min_gpu_tier']}' for {use_case.value}")
            score -= 40
            recommendations.append(f"Upgrade to at least {req['min_gpu_tier']} tier GPU (e.g., {self._get_example_gpu(req['min_gpu_tier'])})")
        elif gpu_tier_rank < rec_tier_rank:
            score -= 15
            recommendations.append(f"Consider upgrading to {req['recommended_gpu_tier']} tier for optimal {use_case.value} performance")

        # 2. VRAM Check
        vram = gpu.get("vram_gb", 0)
        if vram < req["min_vram"]:
            bottlenecks.append(f"VRAM {vram}GB below minimum {req['min_vram']}GB")
            score -= 30
            recommendations.append(f"Need ≥{req['min_vram']}GB VRAM, recommend ≥{req['recommended_vram']}GB")
        elif vram < req["recommended_vram"]:
            score -= 10
            recommendations.append(f"VRAM is acceptable but ≥{req['recommended_vram']}GB recommended")

        # 3. Bandwidth Check
        bw = gpu.get("bandwidth_gbs", 0)
        if bw < req["min_bandwidth"]:
            bottlenecks.append(f"Bandwidth {bw} GB/s below minimum {req['min_bandwidth']} GB/s")
            score -= 25
            recommendations.append(f"Need ≥{req['min_bandwidth']} GB/s bandwidth for {use_case.value}")
        elif bw < req["min_bandwidth"] * 1.3:
            score -= 5

        # 4. CPU Check (if gaming or CPU-intensive)
        if req.get("needs_fast_cpu", False):
            cpu_cores = cpu.get("cores", 0) or cpu.get("cpu_cores", 0)
            cpu_tier = cpu.get("tier", "")
            cpu_tier_rank = self.CPU_TIER_RANKS.get(cpu_tier, 0)
            
            if cpu_cores == 0:
                # Unknown CPU — assume worst if high-end GPU
                if gpu_tier_rank >= 4:
                    bottlenecks.append(f"CPU specifications unknown — potential bottleneck with {gpu.get('name', 'high-end GPU')}")
                    score -= 15
                    recommendations.append("Specify your CPU model to check for bottlenecks")
            elif cpu_cores < 6:
                bottlenecks.append(f"CPU with {cpu_cores} cores may bottleneck GPU in {use_case.value}")
                score -= 20
                recommendations.append("Recommend 6+ core CPU (Ryzen 5 or Intel i5) to avoid bottleneck")
            elif cpu_cores < 8 and gpu_tier_rank >= 4:
                score -= 10
                recommendations.append("8+ core CPU recommended to match high-end GPU")
            elif cpu_cores < 8:
                score -= 5
                recommendations.append("8+ core CPU recommended for optimal performance")
            
            # CPU-GPU tier balance check
            if cpu_tier_rank > 0 and gpu_tier_rank - cpu_tier_rank >= 2:
                bottlenecks.append(f"CPU tier '{cpu_tier}' may bottleneck GPU tier '{gpu_tier}'")
                score -= 15
                recommendations.append(f"CPU is underpowered for this GPU. Consider upgrading to {self._get_example_cpu(gpu_tier)}")

        # 5. RAM Check
        ram_gb = ram.get("capacity_gb", 0) or ram.get("ram_gb", 0)
        if ram_gb < req["min_ram"]:
            bottlenecks.append(f"System RAM {ram_gb}GB below minimum {req['min_ram']}GB")
            score -= 20
            recommendations.append(f"Upgrade to ≥{req['min_ram']}GB RAM (recommend {req['recommended_ram']}GB)")
        elif ram_gb < req["recommended_ram"]:
            score -= 5
            recommendations.append(f"Consider {req['recommended_ram']}GB RAM for best experience")

        # 6. GPU Brand-specific notes
        brand = gpu.get("brand", "").upper()
        if use_case == UseCase.AI_ML and brand == "AMD":
            recommendations.append("Note: AI/ML ecosystem favors NVIDIA (CUDA). ROCm support is improving but limited.")
            score -= 5
        elif use_case == UseCase.AI_ML and brand == "INTEL":
            recommendations.append("Note: Intel Arc has limited AI/ML software support. Verify compatibility.")
            score -= 10

        # 7. Check for VRAM bottleneck (narrow bus)
        bus_width = gpu.get("bus_width", 0)
        if vram > 0 and bus_width > 0:
            ratio = bus_width / vram
            if ratio < 16:
                bottlenecks.append(f"VRAM bottleneck: {bus_width}-bit bus with {vram}GB VRAM")
                score -= 15
                recommendations.append(f"VRAM capacity is good but {bus_width}-bit bus limits effective throughput")

        # Determine suitability
        suitable = score >= 60 and len([b for b in bottlenecks if "below minimum" in b or "bottleneck" in b]) == 0

        return UseCaseResult(
            use_case=use_case.value,
            suitable=suitable,
            suitability_score=max(0, min(100, score)),
            bottlenecks=bottlenecks,
            recommendations=recommendations,
            minimum_gpu_tier=req["min_gpu_tier"],
            recommended_gpu_tier=req["recommended_gpu_tier"],
            ram_recommendation=f"{req['recommended_ram']}GB recommended, {req['min_ram']}GB minimum"
        )

    def analyze_all_use_cases(self, components: ComponentCombo) -> Dict[str, UseCaseResult]:
        """Analyze component combination for all use cases"""
        results = {}
        for use_case in UseCase:
            result = self.analyze_combo(components, use_case)
            results[use_case.value] = result
        return results

    def detect_use_case_from_text(self, text: str) -> List[UseCase]:
        """Detect likely use cases from text description with flexible matching"""
        text_lower = text.lower()
        detected = []
        
        # Helper for flexible Russian matching (checks substring presence)
        def has_any(keywords):
            return any(kw in text_lower for kw in keywords)
        
        # Gaming detection
        if has_any(["4k gaming", "4к игр", "4k гейминг", "gaming 4k", "4к гейминг", "игры в 4к", "4к разрешение"]):
            detected.append(UseCase.GAMING_4K)
        elif has_any(["1440p gaming", "2k gaming", "1440p игр", "1440p гейминг", "игры в 1440p", "2к игр", "2к гейминг"]):
            detected.append(UseCase.GAMING_1440P)
        elif has_any(["gaming", "игров", "gamer", "игры", "для игр", "гейминг", "играть", "игра", "видеоигр"]):
            detected.append(UseCase.GAMING_1080P)
        
        # 3D modeling
        if has_any(["3d modeling", "3d моделировани", "blender", "maya", "3ds max", "viewport", "рендер", "render", "cinema 4d", "c4d"]):
            detected.append(UseCase.MODELING_3D)
        
        # AI/ML
        if has_any(["ai", "machine learning", "deep learning", "нейросет", "stable diffusion", "llm", "искусственный интеллект", "обучение нейросет"]):
            detected.append(UseCase.AI_ML)
        
        # Video editing
        if has_any(["video editing", "видеомонтаж", "premiere", "davinci", "after effects", "монтаж", "видео монтаж"]):
            detected.append(UseCase.VIDEO_EDITING)
        
        # Ray tracing
        if has_any(["ray tracing", "рейтрейсинг", "path tracing", "трассировка"]):
            detected.append(UseCase.RAY_TRACING)
        
        # VR
        if has_any(["vr", "virtual reality", "вр шлем", "meta quest", "oculus", "виртуальная реальност"]):
            detected.append(UseCase.VR)
        
        return detected if detected else [UseCase.GAMING_1080P]  # Default

    def _get_example_gpu(self, tier: str) -> str:
        """Get example GPU for a tier"""
        examples = {
            "entry": "GTX 1650 / RX 6500 XT",
            "mid_range": "RTX 4060 / RX 7600",
            "upper_mid": "RTX 4070 / RX 7800 XT",
            "high_end": "RTX 4080 Super / RX 7900 XT",
            "enthusiast": "RTX 4090 / RX 7900 XTX",
        }
        return examples.get(tier, "Unknown")

    def _get_example_cpu(self, gpu_tier: str) -> str:
        """Get example CPU balanced for a GPU tier"""
        examples = {
            "entry": "Ryzen 5 5600 / i5-12400",
            "mid_range": "Ryzen 5 7600 / i5-13400",
            "upper_mid": "Ryzen 7 7700X / i5-13600K",
            "high_end": "Ryzen 7 7800X3D / i7-14700K",
            "enthusiast": "Ryzen 9 7950X / i9-14900K",
        }
        return examples.get(gpu_tier, "a modern 6+ core CPU")

    def generate_combo_report(self, components: ComponentCombo, text: str = "") -> Dict[str, Any]:
        """
        Generate comprehensive report for component combination.
        
        Args:
            components: ComponentCombo with all hardware
            text: Original text for context
            
        Returns:
            Dictionary with full analysis report
        """
        # Detect use cases from text
        use_cases = self.detect_use_case_from_text(text)
        
        # Analyze for detected use cases
        results = {}
        for uc in use_cases:
            result = self.analyze_combo(components, uc)
            results[uc.value] = {
                "suitable": result.suitable,
                "score": result.suitability_score,
                "bottlenecks": result.bottlenecks,
                "recommendations": result.recommendations,
            }
        
        # Find best and worst use cases
        sorted_results = sorted(results.items(), key=lambda x: x[1]["score"], reverse=True)
        best_use_case = sorted_results[0] if sorted_results else None
        worst_use_case = sorted_results[-1] if sorted_results else None
        
        # Overall assessment uses MINIMUM score (worst case matters most)
        min_score = min(r["score"] for r in results.values()) if results else 0
        avg_score = sum(r["score"] for r in results.values()) / len(results) if results else 0
        
        if min_score >= 70:
            overall = "Excellent build for detected use cases"
        elif min_score >= 50:
            overall = "Good build with minor compromises"
        elif min_score >= 30:
            overall = "Build has significant limitations for intended use — upgrades recommended"
        else:
            overall = "Build not recommended for detected use cases — major upgrades needed"
        
        return {
            "overall_assessment": overall,
            "average_score": round(avg_score, 1),
            "minimum_score": round(min_score, 1),
            "use_case_analysis": results,
            "best_for": best_use_case[0] if best_use_case else None,
            "needs_attention": worst_use_case[0] if worst_use_case and worst_use_case[1]["score"] < 60 else None,
            "component_summary": {
                "gpu": components.gpu.get("name", "Unknown"),
                "cpu": components.cpu.get("name", "Unknown") if components.cpu else "Not specified",
                "ram": f"{components.ram.get('capacity_gb', 'Unknown')}GB" if components.ram else "Not specified",
            }
        }


# Convenience function
def analyze_for_games(gpu: Dict[str, Any], target_resolution: str = "1080p") -> UseCaseResult:
    """Quick analysis for gaming at specific resolution"""
    analyzer = UseCaseAnalyzer()
    combo = ComponentCombo(gpu=gpu)
    
    use_case_map = {
        "1080p": UseCase.GAMING_1080P,
        "1440p": UseCase.GAMING_1440P,
        "4k": UseCase.GAMING_4K,
    }
    
    uc = use_case_map.get(target_resolution.lower(), UseCase.GAMING_1080P)
    return analyzer.analyze_combo(combo, uc)
