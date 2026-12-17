import os
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))

# Strip publisher/wire-service leakage (e.g. "WASHINGTON (Reuters) - "), URLs, and bylines
_REUTERS_DATELINE_RE = re.compile(r"^[A-Z0-9\s,./-]{2,45}\(\s*Reuters\s*\)\s*[-–—:]?\s*", re.MULTILINE)
_WIRE_TAG_RE = re.compile(
    r"\b(?:Reuters|Associated Press|AP Photo|Getty Images|21st Century Wire|21WIRE|Breitbart|Daily Caller|InfoWars)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]{2,30}")
_BYLINE_RE = re.compile(r"(?:^|\n)\s*By\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s*(?:\n|$)")
_BOILERPLATE_RE = re.compile(
    r"(?:Featured image via|Image via|Photo by|Read more:|Subscribe to|Follow us on)[^\n]*",
    re.IGNORECASE,
)


def clean_en_leakage(text: str) -> str:
    if not text:
        return ""
    s = _REUTERS_DATELINE_RE.sub("", text)
    s = _WIRE_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _HANDLE_RE.sub(" ", s)
    s = _BYLINE_RE.sub(" ", s)
    s = _BOILERPLATE_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def train_english_pipeline():
    print("==================================================")
    print("🤖 VeriFact AI — Leakage-Free English Training Pipeline")
    print("==================================================")

    true_path = DATA_DIR / "True.csv"
    fake_path = DATA_DIR / "Fake.csv"

    if not true_path.exists():
        true_path = BASE_DIR / "True.csv"
    if not fake_path.exists():
        fake_path = BASE_DIR / "Fake.csv"

    if not true_path.exists() or not fake_path.exists():
        print(f"\n❌ Error: English dataset not found!\nLooked in:\n  - {true_path}\n  - {fake_path}")
        sys.exit(1)

    print(f"Loading datasets from {DATA_DIR}...")
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    true_df["label"] = 1
    fake_df["label"] = 0

    df = pd.concat([true_df, fake_df], ignore_index=True)
    df["title_clean"] = df["title"].fillna("").astype(str).map(clean_en_leakage)
    df["body_clean"] = df["text"].fillna("").astype(str).map(clean_en_leakage)
    df["full_text"] = (df["title_clean"] + " " + df["body_clean"]).str.strip()

    # Deduplicate normalized text BEFORE splitting to prevent train/test leakage
    df["dedup_norm"] = df["full_text"].str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
    df = df[df["full_text"].str.len() > 20].drop_duplicates(subset=["dedup_norm"]).drop(columns=["dedup_norm"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  - Clean Real articles: {(df['label'] == 1).sum()}")
    print(f"  - Clean Fake articles: {(df['label'] == 0).sum()}")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    # Headline augmentation on BOTH classes inside train split only
    train_full = train_df[["full_text", "label"]].rename(columns={"full_text": "text"})
    train_hl = train_df[train_df["title_clean"].str.len() >= 15][["title_clean", "label"]].rename(
        columns={"title_clean": "text"}
    )
    aug_train = pd.concat([train_full, train_hl], ignore_index=True).sample(frac=1, random_state=42)

    X_train = aug_train["text"]
    y_train = aug_train["label"]
    X_test = test_df["full_text"]
    y_test = test_df["label"]

    print(f"Training Leakage-Free Headline-Augmented EN TF-IDF + LogisticRegression on {len(X_train)} samples...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            min_df=3,
            ngram_range=(1, 2),
            max_features=100000,
            sublinear_tf=True,
            dtype=np.float32,
        )),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    print("\nEvaluating English model performance (Full Articles)...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"✅ Full-Article Accuracy:  {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["Fake (0)", "Real (1)"]))

    test_hl = test_df[test_df["title_clean"].str.len() >= 15]
    if len(test_hl) > 0:
        hl_pred = pipeline.predict(test_hl["title_clean"])
        print(f"✅ Headline-Only Accuracy: {accuracy_score(test_hl['label'], hl_pred) * 100:.2f}% "
              f"(Macro F1: {f1_score(test_hl['label'], hl_pred, average='macro') * 100:.2f}%)")

    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, y_pred))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "fake_news_model.joblib"
    joblib.dump(pipeline, out_path, compress=3)
    print(f"✅ Saved trained pipeline to '{out_path}'")

    try:
        joblib.dump(pipeline, BASE_DIR / "fake_news_model.joblib", compress=3)
    except Exception:
        pass


if __name__ == "__main__":
    train_english_pipeline()
