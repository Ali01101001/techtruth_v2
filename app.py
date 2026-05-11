import streamlit as st
import json
from src.pipeline import TechTruthPipeline

st.set_page_config(
    page_title="TechTruth v2 — Детектор обмана в PC-маркетинге",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS стили
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ff6b6b, #feca57);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.verdict-deceptive {
    background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
    padding: 1.5rem;
    border-radius: 1rem;
    color: white;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    margin: 1rem 0;
}
.verdict-suspicious {
    background: linear-gradient(135deg, #feca57 0%, #ff9f43 100%);
    padding: 1.5rem;
    border-radius: 1rem;
    color: white;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    margin: 1rem 0;
}
.verdict-honest {
    background: linear-gradient(135deg, #1dd1a1 0%, #10ac84 100%);
    padding: 1.5rem;
    border-radius: 1rem;
    color: white;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    margin: 1rem 0;
}
.issue-critical {
    border-left: 5px solid #ff6b6b;
    background: rgba(255, 107, 107, 0.1);
    padding: 1rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
.issue-warning {
    border-left: 5px solid #feca57;
    background: rgba(254, 202, 87, 0.1);
    padding: 1rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
.metric-card {
    background: #1e1e2e;
    padding: 1rem;
    border-radius: 0.5rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2910/2910791.png", width=80)
    st.title("TechTruth v2")
    st.markdown("**Гибридный ML + AI детектор обмана**")
    st.markdown("---")
    
    st.markdown("**О проекте:**")
    st.markdown("- 228 реальных кейсов обмана")
    st.markdown("- TF-IDF + LogisticRegression")
    st.markdown("- Multi-label issue detection")
    st.markdown("- Rule-based NER для спецификаций")
    st.markdown("- Гибридный ML + AI pipeline")
    
    st.markdown("---")
    st.markdown("**Категории:**")
    st.markdown("GPU, CPU, RAM, SSD, PSU, Монитор, Материнка, Ноутбук, Охлаждение, Аудио, Сеть, и др.")

# Main content
st.markdown('<p class="main-header">🛡️ TechTruth v2</p>', unsafe_allow_html=True)
st.markdown("### Детектор маркетингового обмана в PC-комплектующих")

# Input
st.markdown("---")
col1, col2 = st.columns([3, 1])

# Session state for text input
if "text_input" not in st.session_state:
    st.session_state["text_input"] = ""

with col2:
    st.markdown("**🎯 Быстрые примеры:**")
    examples = {
        "GPU с обманом": "RTX 4060 Ti 16GB 128-bit 288 GB/s $399 gaming 4K",
        "RAM обман": "DDR5 5200MHz — в 2 раза быстрее DDR4 3200MHz! Новая архитектура, вдвое большая пропускная способность.",
        "Xeon игровой": "🔥 ИГРОВОЙ МОНСТР 🔥 Intel Xeon E5-2660 + Intel HD Graphics P4000. Запускает Cyberpunk 2077 на Ultra!",
        "GPU предзаказ": "RTX 5080 with DLSS 4 — 2x frame generation doubles your FPS! Play Cyberpunk 2077 at 4K 120fps! Pre-order now!",
        "SSD фейк": "2TB Ultra-Fast M.2 NVMe SSD — PCIe 4.0, 3500MB/s. RAID 0 ready! Only $45! Lifetime warranty!",
        "Монитор": "32' 4K 144Hz HDR1000 IPS за $199 — нереалистично; реальные модели стоят $600-1200",
    }
    for name, ex_text in examples.items():
        if st.button(name, use_container_width=True, key=f"btn_{name}"):
            st.session_state["text_input"] = ex_text
            st.rerun()
    
    st.markdown("---")
    if st.button("🗑️ Очистить", use_container_width=True, key="btn_clear"):
        st.session_state["text_input"] = ""
        st.rerun()

with col1:
    text_input = st.text_area(
        "📋 Вставьте рекламный текст или описание товара:",
        height=150,
        value=st.session_state.get("text_input", ""),
        placeholder=(
            "Пример: RTX 4060 Ti 16GB 128-bit 288 GB/s $399 gaming 4K\n"
            "Или: DDR5 5200MHz — в 2 раза быстрее DDR4! Новая архитектура!"
        )
    )
    # Save manual edits back to session state
    st.session_state["text_input"] = text_input

# Анализ
if st.button("🔍 Анализировать текст", use_container_width=True):
    if not text_input.strip():
        st.warning("Введите текст для анализа")
    else:
        with st.spinner("Анализируем с помощью ML + AI..."):
            try:
                pipeline = TechTruthPipeline()
                result = pipeline.analyze(text_input)
                
                # Вердикт
                verdict_class = f"verdict-{result.verdict}"
                st.markdown(f'<div class="{verdict_class}">{result.verdict_label}<br><small>Confidence: {result.confidence:.0%}</small></div>', unsafe_allow_html=True)
                st.caption("💡 Confidence показывает уверенность ML-модели. Система может давать ложные срабатывания — всегда проверяйте ключевые claims независимыми источниками.")
                
                # ML метрики
                st.markdown("---")
                st.subheader("📊 ML Анализ")
                
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Категория", result.ml_analysis.get("category", "?"), f"{result.ml_analysis.get('category_confidence', 0):.0%}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with m2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Тип обмана", result.ml_analysis.get("deception_type", "?"), f"{result.ml_analysis.get('deception_confidence', 0):.0%}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with m3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Issue'ов найдено", len(result.technical_issues))
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Specs
                if result.specs:
                    with st.expander("🔧 Извлечённые спецификации (NER)"):
                        st.json(result.specs)
                
                # Issues
                st.markdown("---")
                st.subheader("⚠️ Найденные проблемы")
                
                if result.technical_issues:
                    for issue in result.technical_issues:
                        severity = issue["severity"]
                        issue_class = f"issue-{severity}"
                        icon = "🔴" if severity == "critical" else "🟡" if severity == "warning" else "🔵"
                        
                        st.markdown(f'''
                        <div class="{issue_class}">
                            <strong>{icon} {issue["description"]}</strong><br>
                            <small>Confidence: {issue.get("confidence", 0):.0%} | Source: {issue.get("source", "ml")}</small><br>
                            {issue["recommendation"]}
                        </div>
                        ''', unsafe_allow_html=True)
                else:
                    st.success("✅ Критических проблем не выявлено. Текст выглядит достоверно, но рекомендуем перепроверить спецификации.")
                
                # Raw ML + internal log
                with st.expander("📈 Сырые ML-данные / Лог pipeline"):
                    import json
                    log_data = {
                        "ml_analysis": result.ml_analysis,
                        "specs": result.specs,
                        "technical_issues": result.technical_issues,
                        "verdict": result.verdict,
                        "confidence": result.confidence,
                    }
                    st.json(log_data)
                
            except Exception as e:
                st.error(f"Ошибка анализа: {e}")
                import traceback
                st.code(traceback.format_exc())

# Footer
st.markdown("---")
st.markdown("<center><small>TechTruth v2 — Итоговый проект Data Science & AI (Неделя 25) | Гибрид ML + AI</small></center>", unsafe_allow_html=True)
