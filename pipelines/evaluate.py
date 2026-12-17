import json
import os
import sys
from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))


def evaluate_models():
    print("==================================================")
    print("📊 VeriFact AI — Short-Claim Holdout Evaluation")
    print("==================================================")

    en_model_path = MODELS_DIR / "fake_news_model.joblib"
    bn_model_path = MODELS_DIR / "fake_news_model_bn.joblib"
    eval_path = DATA_DIR / "eval_claims.json"

    if not eval_path.exists():
        print(f"❌ Missing evaluation set: {eval_path}")
        sys.exit(1)

    records = json.loads(eval_path.read_text(encoding="utf-8"))

    for lang, model_path, name in (
        ("en", en_model_path, "English"),
        ("bn", bn_model_path, "Bangla"),
    ):
        subset = [r for r in records if r.get("lang") == lang]
        print(f"\n--- {name} Short-Claim Benchmark ({len(subset)} claims) ---")
        if not model_path.exists():
            print(f"⚠️ Model not found: {model_path}")
            continue
        model = joblib.load(model_path)
        texts = [r["text"] for r in subset]
        y_true = [int(r["label"]) for r in subset]
        y_pred = [int(p) if str(p) in {"0", "1"} else (1 if str(p).lower() in {"real", "true"} else 0) for p in model.predict(texts)]

        acc = accuracy_score(y_true, y_pred) * 100
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100
        print(f"Accuracy: {acc:.2f}% | Macro-F1: {macro_f1:.2f}%")
        print(classification_report(y_true, y_pred, target_names=["Fake (0)", "Real (1)"], zero_division=0))


if __name__ == "__main__":
    evaluate_models()
