import os
import re
import sys
import unicodedata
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

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]{2,30}")
_BN_LEAKAGE_RE = re.compile(
    r"(?:নিজস্ব প্রতিবেদক|প্রতিনিধি|অনলাইন ডেস্ক|স্টাফ রিপোর্টার|ফাইল ছবি|সংগৃহীত|বিস্তারিত পড়ুন|আরও পড়ুন|"
    r"প্রথম আলো|যুগান্তর|কালের কণ্ঠ|ইত্তেফাক|সমকাল|বিবিসি বাংলা|বাংলানিউজ|জাগোনিউজ|ডেইলি স্টার)[^\n।]*",
    re.IGNORECASE,
)


def normalize_bangla_unicode(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    return (
        s.replace("\u09af\u09bc", "\u09df")
        .replace("\u09a1\u09bc", "\u09dc")
        .replace("\u09a2\u09bc", "\u09dd")
    )


def clean_bn_leakage(text: str) -> str:
    if not text:
        return ""
    s = normalize_bangla_unicode(text)
    s = _URL_RE.sub(" ", s)
    s = _HANDLE_RE.sub(" ", s)
    s = _BN_LEAKAGE_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def train_bangla_pipeline():
    print("==================================================")
    print("🤖 VeriFact AI — Leakage-Free Bangla Training Pipeline")
    print("==================================================")

    auth_path = DATA_DIR / "Authentic-48K.csv"
    fake_path = DATA_DIR / "Fake-1K.csv"

    if not auth_path.exists():
        auth_path = BASE_DIR / "Authentic-48K.csv"
    if not fake_path.exists():
        fake_path = BASE_DIR / "Fake-1K.csv"

    if not auth_path.exists() or not fake_path.exists():
        print(f"\n❌ Error: Bangla dataset not found!\nLooked in:\n  - {auth_path}\n  - {fake_path}")
        sys.exit(1)

    print(f"Loading datasets from {DATA_DIR}...")
    true_df = pd.read_csv(auth_path)
    fake_df = pd.read_csv(fake_path)

    true_df["label"] = 1
    fake_df["label"] = 0

    df = pd.concat([true_df, fake_df], ignore_index=True)

    title_col = "headline" if "headline" in df.columns else "title"
    text_col = "content" if "content" in df.columns else "text"
    df["headline_clean"] = df[title_col].fillna("").astype(str).map(clean_bn_leakage)
    df["content_clean"] = df[text_col].fillna("").astype(str).map(clean_bn_leakage)
    df["full_text"] = (df["headline_clean"] + " " + df["content_clean"]).str.strip()

    # Deduplicate normalized Bangla text BEFORE splitting to prevent train/test leakage
    df["dedup_norm"] = df["full_text"].str.replace(r"[^\u0980-\u09FFa-zA-Z0-9]+", "", regex=True)
    df = df[df["full_text"].str.len() > 10].drop_duplicates(subset=["dedup_norm"]).drop(columns=["dedup_norm"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  - Clean Authentic articles: {(df['label'] == 1).sum()}")
    print(f"  - Clean Fake articles:      {(df['label'] == 0).sum()}")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    # Augment training set ONLY with standalone headlines across both classes
    train_full = train_df[["full_text", "label"]].rename(columns={"full_text": "text"})
    train_hl = train_df[train_df["headline_clean"].str.len() >= 12][["headline_clean", "label"]].rename(
        columns={"headline_clean": "text"}
    )
    aug_train = pd.concat([train_full, train_hl], ignore_index=True).sample(frac=1, random_state=42)

    X_train = aug_train["text"]
    y_train = aug_train["label"]
    X_test = test_df["full_text"]
    y_test = test_df["label"]

    print(f"Training Leakage-Free Headline-Augmented Bangla TF-IDF + LogisticRegression on {len(X_train)} samples...")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            token_pattern=r"[\u0980-\u09FF\w]+|[!?।]{1,3}",
            max_df=0.85,
            min_df=2,
            ngram_range=(1, 2),
            max_features=80000,
            sublinear_tf=True,
            dtype=np.float32,
        )),
        ("clf", LogisticRegression(
            C=3.0,
            solver="liblinear",
            class_weight="balanced",
            max_iter=300,
            random_state=42,
        ))
    ])

    pipeline.fit(X_train, y_train)

    print("\nEvaluating Bangla model performance (Full Articles)...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"✅ Full-Article Accuracy:  {acc * 100:.2f}%")
    print(f"✅ Full-Article Macro F1:  {macro_f1 * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["Fake (0)", "Authentic (1)"]))

    test_hl = test_df[test_df["headline_clean"].str.len() >= 12]
    if len(test_hl) > 0:
        hl_pred = pipeline.predict(test_hl["headline_clean"])
        hl_acc = accuracy_score(test_hl["label"], hl_pred)
        hl_f1 = f1_score(test_hl["label"], hl_pred, average="macro")
        print(f"✅ Headline-Only Accuracy: {hl_acc * 100:.2f}% (Macro F1: {hl_f1 * 100:.2f}%)")

    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, y_pred))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "fake_news_model_bn.joblib"
    joblib.dump(pipeline, out_path, compress=3)
    print(f"\n✅ Saved trained Bangla pipeline to '{out_path}'")

    try:
        joblib.dump(pipeline, BASE_DIR / "fake_news_model_bn.joblib", compress=3)
    except Exception:
        pass


if __name__ == "__main__":
    train_bangla_pipeline()
