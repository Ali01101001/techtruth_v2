#!/usr/bin/env python3
"""
TechTruth v2 — CLI Launcher
One-command entry point for analysis.
"""

import sys
import os

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# ANSI colors
GREEN = '\033[0;32m'
YELLOW = '\033[1;33m'
CYAN = '\033[0;36m'
BLUE = '\033[0;34m'
RED = '\033[0;31m'
BOLD = '\033[1m'
NC = '\033[0m'


def print_banner():
    """Print startup banner"""
    print(f"""
{GREEN}╔═══════════════════════════════════════════════════════════════╗{NC}
{GREEN}║{NC}   TechTruth {CYAN}v2.2{NC} — Full-Spectrum Deception Detector    {GREEN}║{NC}
{GREEN}║{NC}   19 categories | 228 test cases | Rule-based + LLM       {GREEN}║{NC}
{GREEN}╚═══════════════════════════════════════════════════════════════╝{NC}
""")


def print_result(result):
    """Pretty print analysis result"""
    print(f"\n{'='*60}")
    print(f"{BOLD}Product:{NC} {result.product_name}")
    print(f"{BOLD}Type:{NC} {result.product_type}")
    print(f"{BOLD}Verdict:{NC} {result.verdict_label}")
    print(f"{BOLD}Confidence:{NC} {result.confidence:.0%}")
    print(f"{'='*60}")
    
    if result.enhanced_response:
        print(f"\n{BOLD}📋 Analysis:{NC}")
        print(result.enhanced_response)
    
    if result.technical_summary:
        print(f"\n{BOLD}🔍 Summary:{NC}")
        print(result.technical_summary)
    
    if result.technical_issues:
        print(f"\n{BOLD}⚠️ Issues Found ({len(result.technical_issues)}):{NC}")
        for issue in result.technical_issues:
            sev = issue.get('severity', 'info').upper()
            emoji = {'CRITICAL': '🔴', 'WARNING': '🟡', 'INFO': '🔵', 'ERROR': '🔴'}.get(sev, '⚪')
            desc = issue.get('description', '')
            rec = issue.get('recommendation', '')
            print(f"  {emoji} [{sev}] {desc}")
            if rec:
                print(f"     💡 {rec}")
    
    # Use Case Analysis
    if result.use_case_analysis:
        print(f"\n{BOLD}🎯 Use Case Analysis:{NC}")
        if isinstance(result.use_case_analysis, dict):
            for uc_name, uc_data in result.use_case_analysis.items():
                if isinstance(uc_data, dict) and 'score' in uc_data:
                    score = uc_data.get('score', 0)
                    suitable = "✅" if uc_data.get('suitable', False) else "❌"
                    print(f"  {suitable} {uc_name.replace('_', ' ').title()}: {score}/100")
                    if uc_data.get('bottlenecks'):
                        for b in uc_data['bottlenecks'][:2]:
                            print(f"     ⚠️ {b}")
    
    # Comparison
    if result.comparison_analysis:
        print(f"\n{BOLD}📊 Comparison:{NC}")
        comp = result.comparison_analysis
        if comp.get('winner'):
            print(f"  🏆 Performance: {comp['winner']}")
        if comp.get('value_winner'):
            print(f"  💰 Value: {comp['value_winner']}")
        if not comp.get('is_fair', True):
            print(f"  {YELLOW}⚠️ Warning: This comparison may be biased!{NC}")
    
    # Recommendations
    if result.recommendations:
        print(f"\n{BOLD}💡 Recommendations:{NC}")
        for rec in result.recommendations[:5]:
            print(f"  • {rec}")
    
    print(f"\n{'='*60}\n")


def run_demo():
    """Run demo with test cases"""
    from src.pipeline import TechTruthPipeline
    
    pipeline = TechTruthPipeline()
    
    EXAMPLES = [
        {
            "name": "VRAM Bottleneck Detection",
            "text": "RTX 4060 Ti 16GB GDDR6 128-bit 288 GB/s $399 gaming 4K AI Ready"
        },
        {
            "name": "Fair GPU Specs",
            "text": "RX 7900 XTX 24GB GDDR6 384-bit 960 GB/s $999 4K gaming"
        },
        {
            "name": "GPU Comparison",
            "text": "Should I buy RTX 4070 or RX 7800 XT for 1440p gaming?"
        },
        {
            "name": "PC Build with Bottleneck",
            "text": "RTX 4090 24GB + Intel i5-12400 6 cores + 16GB DDR4 + 750W PSU for 3D modeling and gaming"
        },
        {
            "name": "AI Claims Check",
            "text": "RTX 3050 8GB AI Ready neural processing deep learning $249"
        },
    ]
    
    print(f"{CYAN}🎮 Running {len(EXAMPLES)} demo cases...{NC}\n")
    
    for i, ex in enumerate(EXAMPLES, 1):
        print(f"{CYAN}[{i}/{len(EXAMPLES)}] {ex['name']}{NC}")
        print(f"Input: {ex['text'][:70]}...")
        
        result = pipeline.analyze(ex['text'])
        print(f"Result: {result.verdict_label} (confidence: {result.confidence:.0%})")
        
        if result.technical_issues:
            for issue in result.technical_issues[:2]:
                sev = issue.get('severity', 'info')
                desc = issue.get('description', '')[:60]
                print(f"  - [{sev}] {desc}")
        
        print()
    
    print(f"{GREEN}✅ Demo complete!{NC}")
    print(f"Run with a custom query: python run.py \"your query here\"")


def run_analysis(text: str, use_llm: bool = False):
    """Run analysis on a single text"""
    from src.pipeline import TechTruthPipeline
    
    print(f"{CYAN}🔍 Analyzing...{NC}\n")
    
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    pipeline = TechTruthPipeline(use_llm=use_llm and bool(api_key), api_key=api_key)
    
    result = pipeline.analyze(text)
    print_result(result)


def run_interactive():
    """Interactive mode"""
    print_banner()
    
    from src.pipeline import TechTruthPipeline
    pipeline = TechTruthPipeline()
    
    print(f"{CYAN}Interactive Mode — Enter queries (or 'quit' to exit){NC}\n")
    
    while True:
        try:
            query = input(f"{GREEN}TechTruth>{NC} ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print(f"{CYAN}Goodbye!{NC}")
                break
            
            if len(query) < 5:
                print(f"{YELLOW}Query too short. Please enter at least 5 characters.{NC}")
                continue
            
            result = pipeline.analyze(query)
            print_result(result)
            
        except KeyboardInterrupt:
            print(f"\n{CYAN}Goodbye!{NC}")
            break
        except Exception as e:
            print(f"{RED}Error: {e}{NC}")


def main():
    """Main entry point"""
    print_banner()
    
    args = sys.argv[1:]
    
    if not args:
        print(HELP_TEXT)
        return
    
    command = args[0].lower()
    
    if command in ['demo', 'test']:
        run_demo()
    elif command in ['interactive', 'i', 'repl']:
        run_interactive()
    elif command in ['--help', '-h', 'help']:
        print(HELP_TEXT)
    elif command == '--llm':
        text = ' '.join(args[1:])
        run_analysis(text, use_llm=True)
    else:
        text = ' '.join(args)
        run_analysis(text)


HELP_TEXT = f"""
{GREEN}TechTruth v2.0 — Marketing Deception Detector{NC}

{CYAN}Usage:{NC}
  python run.py [command] [options]

{CYAN}Commands:{NC}
  {GREEN}demo{NC}                Run demo with test cases
  {GREEN}interactive{NC}         Start interactive mode
  {GREEN}--llm "query"{NC}       Use LLM enhancement (needs API key)
  {GREEN}--help{NC}             Show this help

{CYAN}Examples:{NC}
  python run.py demo
  python run.py "RTX 4060 Ti 16GB 128-bit $399"
  python run.py "RTX 4070 vs RX 7800 XT for 1440p gaming"
  python run.py interactive

{CYAN}Environment Variables:{NC}
  OPENROUTER_API_KEY     API key for LLM enhancement (optional)

{CYAN}Streamlit UI:{NC}
  streamlit run app.py
"""


if __name__ == "__main__":
    main()
