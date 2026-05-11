#!/usr/bin/env python3
"""
TechTruth v2 — Test Suite Runner
Оценка гибридного ML + AI pipeline на 228 реальных кейсах.
"""

import json
import sys
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Tuple

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import TechTruthPipeline


class TestRunner:
    def __init__(self, test_file: str = "tech_marketing_deception_test_cases.json"):
        self.pipeline = TechTruthPipeline()
        self.cases = self._load_cases(test_file)
        self.results = []

    def _load_cases(self, path: str) -> List[Dict]:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _extract_keywords(self, text: str) -> set:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        words = text.split()
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                      'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in',
                      'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
                      'through', 'during', 'before', 'after', 'above', 'below',
                      'between', 'under', 'and', 'but', 'or', 'yet', 'so', 'if',
                      'because', 'although', 'though', 'while', 'where', 'when',
                      'that', 'which', 'who', 'whom', 'whose', 'what', 'this',
                      'these', 'those', 'i', 'me', 'my', 'myself', 'we', 'our',
                      'ours', 'ourselves', 'you', 'your', 'yours', 'yourself',
                      'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
                      'herself', 'it', 'its', 'itself', 'they', 'them', 'their',
                      'theirs', 'themselves', 'what', 'which', 'who', 'whom',
                      'this', 'that', 'these', 'those', 'am', 'it', 'its'}
        keywords = {w for w in words if len(w) >= 3 and w not in stop_words and not w.isdigit()}
        return keywords

    def _match_issue(self, expected: str, detected_issues: List[Dict]) -> Tuple[bool, float]:
        expected_lower = expected.lower()
        exp_keywords = self._extract_keywords(expected)

        best_score = 0.0
        best_match = None

        for issue in detected_issues:
            desc = issue.get('description', '').lower()
            rec = issue.get('recommendation', '').lower()
            combined = desc + ' ' + rec

            # Direct substring match
            if expected_lower in combined or any(kw in combined for kw in exp_keywords if len(kw) >= 5):
                return True, 1.0

            # Keyword overlap score
            det_keywords = self._extract_keywords(combined)
            if not exp_keywords or not det_keywords:
                continue
            overlap = len(exp_keywords & det_keywords)
            score = overlap / max(len(exp_keywords), len(det_keywords))
            if score > best_score:
                best_score = score
                best_match = issue

        if best_score >= 0.3:
            return True, best_score
        return False, 0.0

    def run_case(self, case: Dict) -> Dict:
        result = self.pipeline.analyze(case['ad_text'])
        detected_issues = result.technical_issues

        expected_issues = case.get('expected_issues', [])
        matched = 0
        match_scores = []

        for expected in expected_issues:
            found, score = self._match_issue(expected, detected_issues)
            if found:
                matched += 1
            match_scores.append(score)

        deception_type = case.get('type', 'unknown')
        has_critical = any(i.get('severity') == 'critical' for i in detected_issues)
        has_warning = any(i.get('severity') == 'warning' for i in detected_issues)

        type_correct = False
        if deception_type == 'outright_lie' and result.verdict == 'deceptive':
            type_correct = True
        elif deception_type == 'micro_deception' and (result.verdict in ('suspicious', 'deceptive')):
            type_correct = True
        elif deception_type == 'technology_confusion' and (result.verdict in ('suspicious', 'mostly_honest', 'deceptive')):
            type_correct = True
        elif deception_type == 'misleading_comparison' and (result.verdict in ('suspicious', 'deceptive')):
            type_correct = True
        elif deception_type == 'hidden_info' and (result.verdict in ('mostly_honest', 'suspicious', 'deceptive')):
            type_correct = True

        recall = matched / len(expected_issues) if expected_issues else 0.0

        return {
            'id': case['id'],
            'category': case['category'],
            'type': deception_type,
            'difficulty': case.get('difficulty', 'medium'),
            'verdict': result.verdict,
            'detected_issues_count': len(detected_issues),
            'expected_issues_count': len(expected_issues),
            'matched_issues': matched,
            'recall': recall,
            'type_correct': type_correct,
            'match_scores': match_scores,
            'detected': detected_issues,
            'expected': expected_issues,
            'ml_category': result.ml_analysis.get('category'),
            'ml_type': result.ml_analysis.get('deception_type'),
        }

    def run_all(self, limit: int = None) -> Dict:
        cases = self.cases[:limit] if limit else self.cases
        total = len(cases)

        print(f"Running {total} test cases...\n")

        category_stats = defaultdict(lambda: {'total': 0, 'type_correct': 0, 'recall_sum': 0, 'matched': 0, 'expected': 0})
        type_stats = defaultdict(lambda: {'total': 0, 'type_correct': 0, 'recall_sum': 0})
        difficulty_stats = defaultdict(lambda: {'total': 0, 'type_correct': 0, 'recall_sum': 0})

        for i, case in enumerate(cases, 1):
            result = self.run_case(case)
            self.results.append(result)

            cat = result['category']
            typ = result['type']
            diff = result['difficulty']

            category_stats[cat]['total'] += 1
            category_stats[cat]['type_correct'] += int(result['type_correct'])
            category_stats[cat]['recall_sum'] += result['recall']
            category_stats[cat]['matched'] += result['matched_issues']
            category_stats[cat]['expected'] += result['expected_issues_count']

            type_stats[typ]['total'] += 1
            type_stats[typ]['type_correct'] += int(result['type_correct'])
            type_stats[typ]['recall_sum'] += result['recall']

            difficulty_stats[diff]['total'] += 1
            difficulty_stats[diff]['type_correct'] += int(result['type_correct'])
            difficulty_stats[diff]['recall_sum'] += result['recall']

            if i % 50 == 0:
                print(f"  Progress: {i}/{total} cases completed...")

        total_type_correct = sum(r['type_correct'] for r in self.results)
        total_recall = sum(r['recall'] for r in self.results)
        total_matched = sum(r['matched_issues'] for r in self.results)
        total_expected = sum(r['expected_issues_count'] for r in self.results)

        overall = {
            'total_cases': total,
            'type_accuracy': total_type_correct / total if total else 0,
            'average_recall': total_recall / total if total else 0,
            'issue_precision': total_matched / sum(r['detected_issues_count'] for r in self.results) if sum(r['detected_issues_count'] for r in self.results) else 0,
            'issue_recall': total_matched / total_expected if total_expected else 0,
            'category_stats': dict(category_stats),
            'type_stats': dict(type_stats),
            'difficulty_stats': dict(difficulty_stats),
        }

        return overall

    def print_report(self, overall: Dict):
        print("\n" + "="*70)
        print(" TECHTRUTH V2 — ML+AI TEST SUITE REPORT ".center(70, "="))
        print("="*70)

        print(f"\n📊 Overall Metrics:")
        print(f"   Total Cases:        {overall['total_cases']}")
        print(f"   Type Accuracy:      {overall['type_accuracy']:.1%}")
        print(f"   Avg Issue Recall:   {overall['average_recall']:.1%}")
        print(f"   Issue Precision:    {overall['issue_precision']:.1%}")
        print(f"   Issue Recall:       {overall['issue_recall']:.1%}")
        if overall['issue_precision'] + overall['issue_recall'] > 0:
            f1 = 2 * overall['issue_precision'] * overall['issue_recall'] / (overall['issue_precision'] + overall['issue_recall'])
            print(f"   F1 Score:           {f1:.1%}")

        print(f"\n📁 By Category:")
        for cat, stats in sorted(overall['category_stats'].items()):
            acc = stats['type_correct'] / stats['total'] if stats['total'] else 0
            rec = stats['recall_sum'] / stats['total'] if stats['total'] else 0
            print(f"   {cat:22s} | Cases: {stats['total']:3d} | Acc: {acc:5.1%} | Recall: {rec:5.1%} | Matched: {stats['matched']}/{stats['expected']}")

        print(f"\n🔖 By Deception Type:")
        for typ, stats in sorted(overall['type_stats'].items()):
            acc = stats['type_correct'] / stats['total'] if stats['total'] else 0
            rec = stats['recall_sum'] / stats['total'] if stats['total'] else 0
            print(f"   {typ:20s} | Cases: {stats['total']:3d} | Acc: {acc:5.1%} | Recall: {rec:5.1%}")

        print(f"\n🎯 By Difficulty:")
        for diff, stats in sorted(overall['difficulty_stats'].items()):
            acc = stats['type_correct'] / stats['total'] if stats['total'] else 0
            rec = stats['recall_sum'] / stats['total'] if stats['total'] else 0
            print(f"   {diff:10s} | Cases: {stats['total']:3d} | Acc: {acc:5.1%} | Recall: {rec:5.1%}")

        print(f"\n🔍 Worst Cases (recall < 20%):")
        worst = [r for r in self.results if r['recall'] < 0.2]
        for r in worst[:10]:
            print(f"   {r['id']} ({r['category']}, {r['type']}) — Recall: {r['recall']:.0%}, Detected: {r['detected_issues_count']}, Expected: {r['expected_issues_count']}, ML_cat: {r['ml_category']}, ML_type: {r['ml_type']}")

        print("\n" + "="*70)

    def save_results(self, path: str = "test_results.json"):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'results': self.results
            }, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Results saved to {path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TechTruth v2 ML+AI Test Suite")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases")
    parser.add_argument("--save", action="store_true", help="Save detailed results to JSON")
    args = parser.parse_args()

    runner = TestRunner()
    overall = runner.run_all(limit=args.limit)
    runner.print_report(overall)

    if args.save:
        runner.save_results()

    if overall['type_accuracy'] < 0.3:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
