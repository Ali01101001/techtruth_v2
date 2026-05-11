#!/usr/bin/env python3
"""
TechTruth v2 — ML Model Training
Обучение TF-IDF + классификаторов на 228 кейсах маркетингового обмана.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, hamming_loss, jaccard_score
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
print(f"Категории: {df['category'].nunique()}")
print(f"Типы обмана: {df['type'].nunique()}")

# ========== 2. Классификация типа обмана ==========
print("\n🔬 Обучение классификатора типа обмана...")
X = df['ad_text']
y_type = df['type']

X_train, X_test, y_train, y_test = train_test_split(
    X, y_type, test_size=0.2, random_state=42, stratify=y_type
)

type_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words='english'
    )),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])

type_pipeline.fit(X_train, y_train)
y_pred = type_pipeline.predict(X_test)

print(f"F1-macro (test): {f1_score(y_test, y_pred, average='macro'):.3f}")
cv_scores = cross_val_score(type_pipeline, X, y_type, cv=5, scoring='f1_macro')
print(f"CV F1-macro: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

# ========== 3. Классификация категории ==========
print("\n🔬 Обучение классификатора категории...")
y_cat = df['category']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
)

cat_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2, stop_words='english')),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])

cat_pipeline.fit(X_train_c, y_train_c)
y_pred_c = cat_pipeline.predict(X_test_c)

print(f"F1-macro (test): {f1_score(y_test_c, y_pred_c, average='macro'):.3f}")
cv_scores_c = cross_val_score(cat_pipeline, X, y_cat, cv=5, scoring='f1_macro')
print(f"CV F1-macro: {cv_scores_c.mean():.3f} (+/- {cv_scores_c.std()*2:.3f})")

# ========== 4. Multi-label issue detection ==========
print("\n🔬 Обучение multi-label детектора issue'ов...")

def extract_tags(issues):
    tags = set()
    for issue in issues:
        issue_lower = issue.lower()
        patterns = {
            'price_scam': ['price too low', 'низкая цена', 'подделка', 'fake', 'scam price'],
            'obsolete': ['obsolete', 'устарел', 'old generation', '2012', '2015', 'legacy'],
            'vram_issue': ['vram', 'memory', '4gb insufficient', '8gb', '16gb'],
            'bandwidth': ['bandwidth', 'пропускная', 'bus width', '128-bit', '256-bit'],
            'xeon_scam': ['xeon', 'серверный', 'server cpu', 'low ipc'],
            'igpu_gaming': ['integrated', 'встроенн', 'hd graphics', 'igpu', 'intel graphics'],
            'false_claim': ['outright lie', 'откровенная ложь', 'cannot run', 'не запускает', 'impossible'],
            'cherry_picking': ['cherry-picking', 'один тест', 'single benchmark', 'в одном', 'one game'],
            'hidden_info': ['hidden', 'не указан', 'not mentioned', 'omitted', 'not disclosed'],
            'comparison_bias': ['false equivalence', 'ложная эквивалентность', 'same experience', 'identical'],
            'future_proof': ['future-proof', 'будущее', 'не устареет', 'future proof'],
            'xmp_hidden': ['xmp', 'plug and play', 'jedec', 'oc required', 'mhz default'],
            'qlc_hidden': ['qlc', 'slc cache', 'sustained write', 'qlc nand'],
            'psu_fake': ['fake psu', '80 plus fake', 'fire risk', 'titanium fake'],
            'monitor_spec': ['hdmi 2.0', 'dp 1.2', '1ms', 'hdr1000', 'qd-oled', '4k 144hz'],
            'thermal': ['thermal', 'throttling', 'temps', 'temperature', 'cooling'],
            'software_scam': ['fps boost', 'registry', 'optimizer', '99.9% detection', 'virus'],
            'mining': ['mining', 'майнинг', 'lightly used', 'mine'],
            'laptop_limits': ['laptop', 'mobile', 'soldered', 'thin', 'battery', 'portable'],
            'ddr5_misleading': ['ddr5', 'ddr4', 'twice faster', '2x faster', 'в 2 раза'],
            'm2_confusion': ['m.2', 'nvme', 'sata', 'form factor'],
            'audio_scam': ['usb dac', '7.1', 'jitter', 'audiophile', 'digital cable'],
            'networking_misleading': ['wifi', 'router', 'extender', 'coverage', 'mbps total'],
            'keyboard_mouse': ['keyboard', 'mouse', 'dpi', 'polling', 'mechanical', 'actuation'],
            'case_cooling': ['case', 'cooling', 'aio', 'thermal paste', 'airflow'],
        }
        for tag, keywords in patterns.items():
            if any(kw in issue_lower for kw in keywords):
                tags.add(tag)
    return list(tags)

df['issue_tags'] = df['expected_issues'].apply(extract_tags)

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df['issue_tags'])

X_train_m, X_test_m, Y_train_m, Y_test_m = train_test_split(X, Y, test_size=0.2, random_state=42)

issue_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2, stop_words='english')),
    ('clf', MultiOutputClassifier(
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    ))
])

issue_pipeline.fit(X_train_m, Y_train_m)
Y_pred_m = issue_pipeline.predict(X_test_m)

print(f"Hamming Loss: {hamming_loss(Y_test_m, Y_pred_m):.3f}")
print(f"Jaccard Score (samples): {jaccard_score(Y_test_m, Y_pred_m, average='samples', zero_division=0):.3f}")

# ========== 5. Сохранение ==========
print("\n💾 Сохранение моделей...")
Path('../models').mkdir(exist_ok=True)
joblib.dump(type_pipeline, '../models/deception_type_clf.pkl')
joblib.dump(cat_pipeline, '../models/category_clf.pkl')
joblib.dump(issue_pipeline, '../models/issue_tag_clf.pkl')
joblib.dump(mlb, '../models/issue_tag_binarizer.pkl')

# Сохраним метаданные
metadata = {
    'n_cases': len(df),
    'type_classes': list(type_pipeline.classes_),
    'category_classes': list(cat_pipeline.classes_),
    'issue_tags': list(mlb.classes_),
    'type_f1_macro': float(cv_scores.mean()),
    'category_f1_macro': float(cv_scores_c.mean()),
}
with open('../models/metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print("\n✅ Готово! Модели сохранены в ../models/")
print(f"   Тип обмана: F1={cv_scores.mean():.3f}")
print(f"   Категория:  F1={cv_scores_c.mean():.3f}")
print(f"   Issue tags: {len(mlb.classes_)} тегов")
