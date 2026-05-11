"""
TechTruth v2 — LLM Integration Module
Uses LLM API for generating high-quality, detailed responses.
Primary analysis is rule-based; LLM enhances the final output.

Design principle: "Don't rely ONLY on neural networks, but DO use them"
- Rule-based analysis provides the facts and detections
- LLM provides the human-readable explanation and context
"""

import os
import re
import json
import requests
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


def detect_language(text: str) -> str:
    """Detect if text is primarily Russian or English"""
    # Count Cyrillic characters
    cyrillic_count = len(re.findall(r'[\u0400-\u04FF]', text))
    latin_count = len(re.findall(r'[a-zA-Z]', text))
    
    if cyrillic_count > latin_count * 0.5:
        return "ru"
    return "en"


@dataclass
class LLMResponse:
    """Response from LLM"""
    text: str
    success: bool
    error: Optional[str] = None


class LLMIntegration:
    """
    LLM integration for TechTruth.
    Uses OpenRouter API (free tier available) for quality responses.
    Falls back to template-based responses if LLM is unavailable.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.model = "deepseek/deepseek-chat:free"  # Free tier model
        self.enabled = bool(self.api_key)
        
        # Fallback template responses
        self.templates = ResponseTemplates()

    def generate_analysis_response(self, 
                                   product_type: str,
                                   verdict: str,
                                   issues: list,
                                   specs: Dict[str, Any],
                                   text: str = "") -> str:
        """
        Generate quality analysis response.
        Uses LLM if available, otherwise uses templates.
        """
        lang = detect_language(text)
        
        if not self.enabled:
            return self.templates.analysis_response(product_type, verdict, issues, specs, lang)
        
        try:
            # Build prompt with all analysis data
            prompt = self._build_analysis_prompt(product_type, verdict, issues, specs, text, lang)
            
            response = self._call_llm(prompt)
            if response.success:
                return response.text
            else:
                return self.templates.analysis_response(product_type, verdict, issues, specs, lang)
        except Exception as e:
            return self.templates.analysis_response(product_type, verdict, issues, specs, lang)

    def generate_comparison_response(self,
                                     gpu1: Dict[str, Any],
                                     gpu2: Dict[str, Any],
                                     comparison_data: Dict[str, Any],
                                     text: str = "") -> str:
        """
        Generate quality comparison response.
        """
        lang = detect_language(text)
        
        if not self.enabled:
            return self.templates.comparison_response(gpu1, gpu2, comparison_data, lang)
        
        try:
            prompt = self._build_comparison_prompt(gpu1, gpu2, comparison_data, text, lang)
            response = self._call_llm(prompt)
            if response.success:
                return response.text
            else:
                return self.templates.comparison_response(gpu1, gpu2, comparison_data, lang)
        except Exception:
            return self.templates.comparison_response(gpu1, gpu2, comparison_data, lang)

    def generate_use_case_response(self,
                                    components: Dict[str, Any],
                                    use_case_results: Dict[str, Any],
                                    text: str = "") -> str:
        """
        Generate quality use case analysis response.
        """
        lang = detect_language(text)
        
        if not self.enabled:
            return self.templates.use_case_response(components, use_case_results, lang)
        
        try:
            prompt = self._build_use_case_prompt(components, use_case_results, text, lang)
            response = self._call_llm(prompt)
            if response.success:
                return response.text
            else:
                return self.templates.use_case_response(components, use_case_results, lang)
        except Exception:
            return self.templates.use_case_response(components, use_case_results, lang)

    def _call_llm(self, prompt: str) -> LLMResponse:
        """Call LLM API"""
        if not self.api_key:
            return LLMResponse("", False, "No API key")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://techtruth.local",
            "X-Title": "TechTruth Deception Detector"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are TechTruth, an expert hardware analyst. Provide concise, accurate technical analysis. Always be factual and point out marketing deception when detected. Respond in the same language as the user's query."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 800,
            "temperature": 0.3  # Low temperature for factual accuracy
        }
        
        try:
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if "choices" in data and len(data["choices"]) > 0:
                    text = data["choices"][0]["message"]["content"]
                    return LLMResponse(text, True)
                return LLMResponse("", False, "No response content")
            else:
                return LLMResponse("", False, f"API error: {resp.status_code}")
        except requests.exceptions.Timeout:
            return LLMResponse("", False, "Timeout")
        except Exception as e:
            return LLMResponse("", False, str(e))

    def _build_analysis_prompt(self, product_type: str, verdict: str, 
                               issues: list, specs: Dict[str, Any], text: str, lang: str) -> str:
        """Build prompt for analysis"""
        issues_text = "\n".join([
            f"- [{i.get('severity', 'warning')}] {i.get('description', '')}"
            for i in issues[:5]
        ])
        
        specs_text = "\n".join([f"- {k}: {v}" for k, v in specs.items() if v is not None][:10])
        
        if lang == "ru":
            return f"""Проанализируй этот {product_type} продукт и дай экспертную оценку.

Обнаруженный вердикт: {verdict}

Найденные технические проблемы:
{issues_text}

Характеристики:
{specs_text}

Исходный текст: {text[:200]}

Дай:
1. Краткое резюме (2-3 предложения)
2. Ключевые проблемы и почему они важны
3. Конкретную рекомендацию покупателю

Не более 200 слов."""
        else:
            return f"""Analyze this {product_type} product and provide a concise expert assessment.

Detected Verdict: {verdict}

Technical Issues Found:
{issues_text}

Specifications:
{specs_text}

Original Text: {text[:200]}

Provide:
1. A brief summary (2-3 sentences)
2. Key issues and why they matter
3. Specific recommendation for buyer

Keep it under 200 words."""

    def _build_comparison_prompt(self, gpu1: Dict, gpu2: Dict, 
                                  comparison: Dict, text: str, lang: str) -> str:
        """Build prompt for GPU comparison"""
        if lang == "ru":
            return f"""Сравни эти две видеокарты и дай экспертный совет по покупке.

GPU 1: {gpu1.get('name', 'Unknown')} — VRAM: {gpu1.get('vram_gb')}GB, Пропускная способность: {gpu1.get('bandwidth_gbs')} GB/s, Цена: ${gpu1.get('price_usd')}
GPU 2: {gpu2.get('name', 'Unknown')} — VRAM: {gpu2.get('vram_gb')}GB, Пропускная способность: {gpu2.get('bandwidth_gbs')} GB/s, Цена: ${gpu2.get('price_usd')}

Данные сравнения:
- Победитель в играх: {comparison.get('gaming_score', {}).get('winner', 'N/A')}
- Победитель по цене: {comparison.get('value_score', {}).get('winner', 'N/A')}
- Победитель в AI: {comparison.get('ai_score', {}).get('winner', 'N/A')}

Запрос пользователя: {text[:200]}

Дай:
1. Какую видеокарту выбрать и почему
2. Для каких задач лучше каждая
3. Любые подвохи или обман в сравнении

Не более 200 слов."""
        else:
            return f"""Compare these two GPUs and provide expert buying advice.

GPU 1: {gpu1.get('name', 'Unknown')} - VRAM: {gpu1.get('vram_gb')}GB, Bandwidth: {gpu1.get('bandwidth_gbs')} GB/s, Price: ${gpu1.get('price_usd')}
GPU 2: {gpu2.get('name', 'Unknown')} - VRAM: {gpu2.get('vram_gb')}GB, Bandwidth: {gpu2.get('bandwidth_gbs')} GB/s, Price: ${gpu2.get('price_usd')}

Comparison Data:
- Gaming winner: {comparison.get('gaming_score', {}).get('winner', 'N/A')}
- Value winner: {comparison.get('value_score', {}).get('winner', 'N/A')}
- AI winner: {comparison.get('ai_score', {}).get('winner', 'N/A')}

User Query: {text[:200]}

Provide:
1. Which GPU to choose and why
2. For what use cases each is better
3. Any caveats or deception in the comparison

Keep it under 200 words."""

    def _build_use_case_prompt(self, components: Dict, results: Dict, text: str, lang: str) -> str:
        """Build prompt for use case analysis"""
        if lang == "ru":
            return f"""Проанализируй эту сборку ПК для заявленных сценариев использования.

Компоненты:
- GPU: {components.get('gpu', 'Unknown')}
- CPU: {components.get('cpu', 'Unknown')}
- RAM: {components.get('ram', 'Unknown')}

Оценки по сценариям:
{json.dumps(results, indent=2)[:500]}

Запрос пользователя: {text[:200]}

Дай:
1. Общую оценку (1 предложение)
2. Лучший сценарий для этой сборки
3. Узкие места и рекомендации по апгрейду

Не более 150 слов."""
        else:
            return f"""Analyze this PC build for its intended use cases.

Components:
- GPU: {components.get('gpu', 'Unknown')}
- CPU: {components.get('cpu', 'Unknown')}
- RAM: {components.get('ram', 'Unknown')}

Use Case Scores:
{json.dumps(results, indent=2)[:500]}

User Query: {text[:200]}

Provide:
1. Overall assessment (1 sentence)
2. Best use case for this build
3. Any bottlenecks or upgrade recommendations

Keep it under 150 words."""


class ResponseTemplates:
    """
    Template-based responses when LLM is not available.
    Provides quality responses using pre-built templates.
    Supports English and Russian.
    """

    RU_TRANSLATIONS = {
        "deceptive": "⚠️ Обнаружен обман в маркетинге",
        "suspicious": "⚡ Найдены подозрительные заявления",
        "mostly_honest": "✅ Маркетинг в целом честный",
        "honest": "✅ Честный маркетинг",
        "issues_found": "Найденные проблемы",
        "recommendation": "Рекомендация",
        "avoid": "⚠️ **Избегайте этого продукта.** Маркетинг содержит значительный обман.",
        "caution": "⚡ **Действуйте с осторожностью.** Проверьте характеристики независимо перед покупкой.",
        "acceptable": "✅ **В целом приемлемо.** Есть небольшие замечания, но продукт соответствует заявлениям.",
        "recommended": "✅ **Рекомендуется.** Маркетинг точен, продукт соответствует заявлениям.",
        "comparison_title": "📊 **{n1} vs {n2}**",
        "performance_winner": "Победитель по производительности",
        "value_winner": "Победитель по цене",
        "quick_take": "Краткий вывод",
        "build_analysis": "🖥️ **Анализ сборки**",
        "overall": "Общая оценка",
        "best_for": "Лучше всего подходит для",
        "well_suited": "хорошо подходит",
        "moderately_suited": "подходит с оговорками",
        "not_ideal": "не идеально подходит",
    }

    EN_TRANSLATIONS = {
        "deceptive": "⚠️ Deceptive Marketing Detected",
        "suspicious": "⚡ Suspicious Claims Found",
        "mostly_honest": "✅ Mostly Honest Marketing",
        "honest": "✅ Honest Marketing",
        "issues_found": "Issues Found",
        "recommendation": "Recommendation",
        "avoid": "⚠️ **Avoid this product.** The marketing contains significant deception.",
        "caution": "⚡ **Proceed with caution.** Verify specifications independently before purchasing.",
        "acceptable": "✅ **Generally acceptable.** Minor concerns exist but product delivers on main claims.",
        "recommended": "✅ **Recommended.** Marketing is accurate and product delivers as advertised.",
        "comparison_title": "📊 **{n1} vs {n2}**",
        "performance_winner": "Performance Winner",
        "value_winner": "Value Winner",
        "quick_take": "Quick Take",
        "build_analysis": "🖥️ **Build Analysis**",
        "overall": "Overall",
        "best_for": "Best For",
        "well_suited": "well-suited",
        "moderately_suited": "moderately suited",
        "not_ideal": "not ideal",
    }

    def _t(self, key: str, lang: str) -> str:
        """Get translation"""
        if lang == "ru":
            return self.RU_TRANSLATIONS.get(key, key)
        return self.EN_TRANSLATIONS.get(key, key)

    def analysis_response(self, product_type: str, verdict: str, 
                         issues: list, specs: Dict[str, Any], lang: str = "en") -> str:
        """Generate analysis response from templates"""
        gpu_name = specs.get('name', specs.get('gpu_name', 'This product'))
        
        if verdict == "deceptive":
            header = f"{self._t('deceptive', lang)}: {gpu_name}"
        elif verdict == "suspicious":
            header = f"{self._t('suspicious', lang)}: {gpu_name}"
        elif verdict == "mostly_honest":
            header = f"{self._t('mostly_honest', lang)}: {gpu_name}"
        else:
            header = f"{self._t('honest', lang)}: {gpu_name}"
        
        issue_lines = []
        for issue in issues[:3]:
            sev_emoji = {"critical": "🔴", "warning": "🟡", "info": "🔵"}.get(issue.get('severity', ''), "⚪")
            issue_lines.append(f"{sev_emoji} {issue.get('description', '')}")
        
        issues_text = "\n".join(issue_lines) if issue_lines else "No issues detected."
        
        # Generate recommendation
        rec = self._generate_recommendation(verdict, specs, lang)
        
        return f"""{header}

**{self._t('issues_found', lang)}:**
{issues_text}

**{self._t('recommendation', lang)}:**
{rec}"""

    def comparison_response(self, gpu1: Dict, gpu2: Dict, comparison: Dict, lang: str = "en") -> str:
        """Generate comparison response from templates"""
        n1 = gpu1.get('name', 'GPU 1')
        n2 = gpu2.get('name', 'GPU 2')
        
        winner = comparison.get('overall_winner', 'N/A')
        val_winner = comparison.get('value_winner', 'N/A')
        
        vram1 = gpu1.get('vram_gb', 0)
        vram2 = gpu2.get('vram_gb', 0)
        bw1 = gpu1.get('bandwidth_gbs', 0)
        bw2 = gpu2.get('bandwidth_gbs', 0)
        p1 = gpu1.get('price_usd', 0)
        p2 = gpu2.get('price_usd', 0)
        
        if lang == "ru":
            return f"""📊 **{n1} vs {n2}**

**Победитель по производительности:** {winner}
**Победитель по цене:** {val_winner}

| Характеристика | {n1} | {n2} |
|---|---|---|
| VRAM | {vram1}GB | {vram2}GB |
| Пропускная способность | {bw1} GB/s | {bw2} GB/s |
| Цена | ${p1} | ${p2} |

**Краткий вывод:**
- По производительности: **{winner}**
- По цене: **{val_winner}**
- Преимущество в VRAM: **{n1 if vram1 > vram2 else n2}** (+{abs(vram1-vram2)}GB)
- Преимущество в пропускной способности: **{n1 if bw1 > bw2 else n2}** (+{abs(bw1-bw2):.0f} GB/s)"""
        else:
            return f"""📊 **{n1} vs {n2}**

**Performance Winner:** {winner}
**Value Winner:** {val_winner}

| Spec | {n1} | {n2} |
|------|------|------|
| VRAM | {vram1}GB | {vram2}GB |
| Bandwidth | {bw1} GB/s | {bw2} GB/s |
| Price | ${p1} | ${p2} |

**Quick Take:**
- For raw performance: **{winner}**
- For best value: **{val_winner}**
- VRAM advantage: **{n1 if vram1 > vram2 else n2}** (+{abs(vram1-vram2)}GB)
- Bandwidth advantage: **{n1 if bw1 > bw2 else n2}** (+{abs(bw1-bw2):.0f} GB/s)"""

    def use_case_response(self, components: Dict, results: Dict, lang: str = "en") -> str:
        """Generate use case response from templates"""
        overall = results.get('overall_assessment', 'Analysis complete')
        avg_score = results.get('average_score', 0)
        min_score = results.get('minimum_score', 0)
        best = results.get('best_for', 'N/A')
        
        if lang == "ru":
            suited_text = (
                "хорошо подходит" if min_score >= 70 
                else "подходит с оговорками" if min_score >= 50 
                else "не идеально подходит"
            )
            return f"""🖥️ **Анализ сборки**

**Общая оценка:** {overall} (Средний балл: {avg_score}/100, Минимальный: {min_score}/100)
**Лучше всего подходит для:** {best}

Эта конфигурация {suited_text} для обнаруженных сценариев использования."""
        else:
            suited_text = (
                "well-suited" if min_score >= 70 
                else "moderately suited" if min_score >= 50 
                else "not ideal"
            )
            return f"""🖥️ **Build Analysis**

**Overall:** {overall} (Avg Score: {avg_score}/100, Min Score: {min_score}/100)
**Best For:** {best}

This build configuration is {suited_text} for the detected use cases."""

    def _generate_recommendation(self, verdict: str, specs: Dict, lang: str = "en") -> str:
        """Generate recommendation based on verdict"""
        if verdict == "deceptive":
            return self._t("avoid", lang) + " " + self._suggest_alternative(specs)
        elif verdict == "suspicious":
            return self._t("caution", lang)
        elif verdict == "mostly_honest":
            return self._t("acceptable", lang)
        else:
            return self._t("recommended", lang)

    def _suggest_alternative(self, specs: Dict) -> str:
        """Suggest alternative GPU based on tier"""
        tier = specs.get('tier', 'mid_range')
        alternatives = {
            'entry': 'RX 6600 or RTX 3060',
            'mid_range': 'RTX 4070 or RX 7800 XT',
            'upper_mid': 'RTX 4070 Super or RX 7900 XT',
            'high_end': 'RTX 4080 Super or RX 7900 XTX',
            'enthusiast': 'RTX 4090 or RTX 5090',
        }
        return f"Consider alternatives: {alternatives.get(tier, 'a comparable model from a reputable brand')}."


# Singleton instance
_llm_instance = None

def get_llm(api_key: Optional[str] = None) -> LLMIntegration:
    """Get or create LLM integration instance"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMIntegration(api_key)
    return _llm_instance


def generate_response(analysis_type: str, data: Dict[str, Any]) -> str:
    """Convenience function to generate response"""
    llm = get_llm()
    
    if analysis_type == "analysis":
        return llm.generate_analysis_response(
            data.get('product_type', 'gpu'),
            data.get('verdict', 'unknown'),
            data.get('issues', []),
            data.get('specs', {}),
            data.get('text', '')
        )
    elif analysis_type == "comparison":
        return llm.generate_comparison_response(
            data.get('gpu1', {}),
            data.get('gpu2', {}),
            data.get('comparison_data', {}),
            data.get('text', '')
        )
    elif analysis_type == "use_case":
        return llm.generate_use_case_response(
            data.get('components', {}),
            data.get('results', {}),
            data.get('text', '')
        )
    
    return "Unknown analysis type"
