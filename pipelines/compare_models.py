"""
Academic ML Model Comparison Benchmark for VeriFact AI.
Compares LogisticRegression, LinearSVC, MultinomialNB, and RandomForestClassifier
on English (ISOT) and/or Bangla (BanFakeNews) datasets and exports a Markdown report
with Accuracy, Precision, Recall, Macro F1-Score, and Confusion Matrix.

Usage:
    python pipelines/compare_models.py --lang en
    python pipelines/compare_models.py --lang bn
    python pipelines/compare_models.py --lang both
"""
import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import settings


def load_english_dataset() -> Tuple[pd.Series, pd.Series]:
    true_path = settings.EN_TRUE_CSV
    fake_path = settings.EN_FAKE_CSV
    if not true_path.exists() or not fake_path.exists():
        raise FileNotFoundError(
            f"English ISOT dataset not found. Place True.csv and Fake.csv inside '{settings.DATA_DIR}'."
        )
    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)
    df_true["label"] = 1
    df_fake["label"] = 0
    df = pd.concat([df_true, df_fake], ignore_index=True)
    text = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    return text, df["label"].astype(int)


def load_bangla_dataset() -> Tuple[pd.Series, pd.Series]:
    auth_path = settings.BN_AUTHENTIC_CSV
    fake_path = settings.BN_FAKE_CSV
    if not auth_path.exists() or not fake_path.exists():
        raise FileNotFoundError(
            f"Bangla BanFakeNews dataset not found. Place Authentic-48K.csv and Fake-1K.csv inside '{settings.DATA_DIR}'."
        )
    df_auth = pd.read_csv(auth_path)
    df_fake = pd.read_csv(fake_path)
    df_auth["label"] = 1
    df_fake["label"] = 0
    df = pd.concat([df_auth, df_fake], ignore_index=True)
    title_col = "headline" if "headline" in df.columns else "title"
    text_col = "content" if "content" in df.columns else "text"
    text = (df[title_col].fillna("") + " " + df[text_col].fillna("")).str.strip()
    return text, df["label"].astype(int)


def build_vectorizer(lang: str):
    if lang == "bn":
        return FeatureUnion([
            ("word_tfidf", TfidfVectorizer(token_pattern=r"[\u0980-\u09FF\w]+", ngram_range=(1, 2), max_features=35000)),
            ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=35000)),
        ])
    return TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.7, max_features=50000)


def benchmark_language(lang: str) -> List[Dict[str, object]]:
    X, y = load_bangla_dataset() if lang == "bn" else load_english_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LinearSVC (Balanced)": LinearSVC(class_weight="balanced", random_state=42),
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "RandomForest (60 trees)": RandomForestClassifier(
            n_estimators=60, max_depth=20, max_features="sqrt", n_jobs=-1, random_state=42, class_weight="balanced_subsample"
        ),
    }

    vec = build_vectorizer(lang)
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)

    rows: List[Dict[str, object]] = []
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        elapsed = round(time.perf_counter() - t0, 2)

        cm = confusion_matrix(y_test, preds).tolist()
        row = {
            "language": "Bangla (BanFakeNews)" if lang == "bn" else "English (ISOT)",
            "model": name,
            "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
            "precision_macro": round(precision_score(y_test, preds, average="macro", zero_division=0) * 100, 2),
            "recall_macro": round(recall_score(y_test, preds, average="macro", zero_division=0) * 100, 2),
            "f1_macro": round(f1_score(y_test, preds, average="macro", zero_division=0) * 100, 2),
            "train_eval_sec": elapsed,
            "confusion_matrix": cm,
        }
        rows.append(row)
        print(
            f"[{lang.upper()}] {name:30s} | Acc={row['accuracy']:6.2f}% | "
            f"Macro-F1={row['f1_macro']:6.2f}% | Time={elapsed}s"
        )
    return rows


def write_markdown_report(all_rows: List[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# VeriFact AI — ML Model Comparison Report",
        "",
        "| Dataset | Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Time (s) | Confusion Matrix `[[TN,FP],[FN,TP]]` |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['language']} | {r['model']} | {r['accuracy']} | {r['precision_macro']} | "
            f"{r['recall_macro']} | {r['f1_macro']} | {r['train_eval_sec']} | `{r['confusion_matrix']}` |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved comparison report to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ML classifiers for VeriFact AI.")
    parser.add_argument("--lang", choices=["en", "bn", "both"], default="both")
    parser.add_argument("--out", default=str(BASE_DIR / "project_reports" / "model_comparison_report.md"))
    args = parser.parse_args()

    langs = ["en", "bn"] if args.lang == "both" else [args.lang]
    all_rows: List[Dict[str, object]] = []
    for lang in langs:
        try:
            all_rows.extend(benchmark_language(lang))
        except FileNotFoundError as exc:
            print(f"[SKIP] {exc}")

    if all_rows:
        write_markdown_report(all_rows, Path(args.out))
    else:
        print("No datasets found to benchmark. Place CSVs in data/ and re-run.")


if __name__ == "__main__":
    main()
