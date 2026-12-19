import os
import unicodedata
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np
from app.core.config import settings

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    joblib = None
    JOBLIB_AVAILABLE = False


# Precomposed Bangla nukta forms match the dominant encoding in Authentic-48K / Fake-1K
_BN_UNICODE_MAP = (
    ("\u09af\u09bc", "\u09df"),  # য় -> য়
    ("\u09a1\u09bc", "\u09dc"),  # ড় -> ড়
    ("\u09a2\u09bc", "\u09dd"),  # ঢ় -> ঢ়
)

# Common grammatical stopwords / filler words filtered from explainability output only
_EXPLAIN_STOPWORDS_BN = frozenset({
    "ও", "এবং", "আর", "বা", "কিন্তু", "তবে", "যে", "যা", "যার", "যাকে", "যারা",
    "এই", "সেই", "ওই", "এটি", "সেটি", "তা", "তার", "তাকে", "তারা", "তাদের",
    "এর", "এতে", "করে", "করা", "করার", "করেন", "করেছে", "করেছেন", "হয়", "হয়",
    "হয়ে", "হয়ে", "হয়েছে", "হয়েছে", "হওয়ার", "হওয়ার", "হবে", "হবেন", "ছিলেন",
    "থেকে", "থাকা", "থাকে", "থাকেন", "নিয়ে", "নিয়ে", "দিয়ে", "দিয়ে", "জন্য",
    "সাথে", "সঙ্গে", "মধ্যে", "উপর", "নিচে", "কাছে", "পর", "আগে", "পরে", "বলে",
    "বলেন", "জানান", "জানিয়েছেন", "জানিয়েছেন", "একটি", "একজন", "কোনো", "কোন",
    "সব", "সকল", "ওপর", "যাতে", "যেন", "হলে", "না", "নয়", "নয়", "নেই", "কি", "কী",
    "ও", "ই", "তো", "আরও", "আরো", "তাই", "ফলে", "কারণে", "মাধ্যমে", "বিষয়ে", "বিষয়ে",
})

_EXPLAIN_STOPWORDS_EN = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "their", "they", "them",
    "been", "will", "would", "could", "should", "about", "into", "over", "after",
    "before", "more", "some", "also", "said", "says", "one", "two", "all", "can",
    "its", "his", "her", "who", "what", "when", "where", "which", "while", "than",
})


def normalize_bangla_unicode(text: str) -> str:
    """Normalizes Bangla Unicode nukta sequences to precomposed NFC forms."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    for decomposed, precomposed in _BN_UNICODE_MAP:
        s = s.replace(decomposed, precomposed)
    return s


def detect_language(text: str) -> str:
    """Automatically detects Bangla ('bn') vs English ('en') from Unicode script distribution."""
    if not text:
        return "en"
    bn_count = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff")
    if bn_count == 0:
        return "en"
    en_count = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    if en_count == 0:
        return "bn"
    return "bn" if (bn_count / (bn_count + en_count)) >= 0.30 else "en"


SENSATIONAL_EN_TRIGGERS = (
    "breaking", "secretly", "exposed", "shocking",
    "they don't want you to know", "miracle", "conspiracy", "unbelievable"
)
SENSATIONAL_BN_TRIGGERS = (
    "ভাইরাল", "ফাঁস", "গোপন", "অবাক হবেন", "তোলপাড়",
    "গুজব", "ষড়যন্ত্র", "মাত্র ৩ দিনে", "চমকে যাবেন", "বিস্ময়কর",
    "জাদুকরী", "চিরতরে", "রাতারাতি", "১০০% গ্যারান্টি",
    "অবিশ্বাস্য", "চমকপ্রদ", "শেয়ার করুন", "শেয়ার করুন", "আবিষ্কার!",
)


def extract_stylometric_patterns(text: str, lang_code: str) -> List[str]:
    """Extracts surface-level clickbait, sensationalist, and stylometric patterns."""
    reasons = []

    if text.count("!") >= 2 or "??" in text:
        reasons.append("Excessive exclamation/question marks (sensationalist punctuation cue).")

    if lang_code == "en":
        caps_words = [w for w in text.split() if len(w) >= 4 and w.isupper()]
        if len(caps_words) >= 2:
            reasons.append(f"Heavy ALL-CAPS emphasis detected ({', '.join(caps_words[:3])}).")
        found = [t for t in SENSATIONAL_EN_TRIGGERS if t in text.lower()]
        if found:
            reasons.append(f"Clickbait/sensational phrasing detected: {', '.join(found)}.")
    else:
        found = [t for t in SENSATIONAL_BN_TRIGGERS if t in text]
        if found:
            reasons.append(f"Bangla clickbait/rumor keywords detected: {', '.join(found)}.")

    return reasons


class ClassifierService:
    """
    ML Classifier Service managing bilingual classification models.
    Supports English (ISOT-trained) and Bangla (BanFakeNews-trained) pipelines.
    Provides inference, probabilistic confidence, and linguistic/model pattern explainability.
    """

    def __init__(self):
        self.en_model = None
        self.bn_model = None
        if JOBLIB_AVAILABLE:
            self._load_models()

    def _resolve_model_path(self, primary_path: Path, legacy_path: Path) -> Optional[Path]:
        """Resolves model path from models/ directory or project root fallback."""
        if primary_path.exists():
            return primary_path
        if legacy_path.exists():
            return legacy_path
        return None

    def _load_models(self):
        """Loads serialized model pipelines safely without crashing on missing artifacts."""
        if not JOBLIB_AVAILABLE:
            return

        en_path = self._resolve_model_path(settings.EN_MODEL_PATH, settings.LEGACY_EN_MODEL_PATH)
        bn_path = self._resolve_model_path(settings.BN_MODEL_PATH, settings.LEGACY_BN_MODEL_PATH)

        if en_path:
            try:
                self.en_model = joblib.load(en_path)
                print(f"✅ Loaded English classification model from '{en_path}'")
            except Exception as e:
                print(f"⚠️ Error loading English model from '{en_path}': {e}")
        else:
            print(f"⚠️ English model artifact not found. (Expected at '{settings.EN_MODEL_PATH}')")

        if bn_path:
            try:
                self.bn_model = joblib.load(bn_path)
                print(f"✅ Loaded Bangla classification model from '{bn_path}'")
            except Exception as e:
                print(f"⚠️ Error loading Bangla model from '{bn_path}': {e}")
        else:
            print(f"⚠️ Bangla model artifact not found. (Expected at '{settings.BN_MODEL_PATH}')")

    @property
    def is_english_ready(self) -> bool:
        return self.en_model is not None

    @property
    def is_bangla_ready(self) -> bool:
        return self.bn_model is not None

    def explain_patterns(self, text: str, language: str = "auto") -> List[str]:
        """
        Extracts explainability signals:
        1. Stylometric / clickbait triggers.
        2. Top influential lexical tokens from trained TF-IDF / FeatureUnion steps.
        """
        lang = (language or "auto").lower().strip()
        if lang in ("auto", "detect", ""):
            lang = detect_language(text)
        model_text = normalize_bangla_unicode(text) if lang == "bn" else text
        model = self.bn_model if lang == "bn" else self.en_model
        reasons = extract_stylometric_patterns(model_text, lang)

        if model is None:
            return reasons or ["Model weights not loaded; analyzed via baseline lexical patterns."]

        # 2. Extract top influential features from trained pipeline
        try:
            # Handle both Pipeline([('tfidf', ...), ('clf', ...)]) and Pipeline([('features', FeatureUnion), ('clf', ...)])
            vec = (
                model.named_steps.get("tfidf") or
                model.named_steps.get("features") or
                model.named_steps.get("tfidfvectorizer") or
                model.steps[0][1]
            )
            clf = (
                model.named_steps.get("clf") or
                model.named_steps.get("logisticregression") or
                model.steps[-1][1]
            )

            tfidf_row = vec.transform([model_text])
            feature_names = np.array(vec.get_feature_names_out())
            coefs = clf.coef_[0]

            nonzero_idx = tfidf_row.nonzero()[1]
            if len(nonzero_idx) > 0:
                contributions = tfidf_row.data * coefs[nonzero_idx]
                sorted_order = np.argsort(contributions)
                stopwords = _EXPLAIN_STOPWORDS_BN if lang == "bn" else _EXPLAIN_STOPWORDS_EN

                def clean_token(name: str) -> str:
                    # Strip FeatureUnion step prefixes like 'word_tfidf__' or 'char_tfidf__'
                    if "__" in name:
                        return name.split("__", 1)[1].strip()
                    return name.strip()

                def pick_informative(indices: np.ndarray, limit: int = 3) -> List[str]:
                    selected: List[str] = []
                    seen = set()
                    for idx in indices:
                        tok = clean_token(str(feature_names[nonzero_idx[idx]]))
                        tok_key = tok.lower()
                        if not tok or tok_key in seen:
                            continue
                        if len(tok) <= 1 or tok_key in stopwords:
                            continue
                        seen.add(tok_key)
                        selected.append(tok)
                        if len(selected) >= limit:
                            break
                    if not selected:
                        for idx in indices[:limit]:
                            tok = clean_token(str(feature_names[nonzero_idx[idx]]))
                            if tok and tok.lower() not in seen:
                                seen.add(tok.lower())
                                selected.append(tok)
                    return selected

                top_fake = pick_informative(sorted_order)
                top_real = pick_informative(sorted_order[::-1])

                reasons.append(
                    f"Key model indicators — Fake signals: [{', '.join(top_fake)}] | "
                    f"Authentic signals: [{', '.join(top_real)}]"
                )
        except Exception:
            pass

        return reasons or ["Standard lexical and structural distribution analyzed by TF-IDF classifier."]

    def predict(self, text: str, language: str = "auto") -> Tuple[str, float, Optional[str]]:
        """
        Classifies input claim/article text.
        Returns:
            verdict: 'Real', 'Fake', or 'Unverified'
            confidence: float (0.0 to 100.0)
            note: diagnostic message if model was uninitialized
        """
        lang = (language or "auto").lower().strip()
        if lang in ("auto", "detect", ""):
            lang = detect_language(text)
        model_text = normalize_bangla_unicode(text) if lang == "bn" else text
        model = self.bn_model if lang == "bn" else self.en_model
        lang_name = "Bangla" if lang == "bn" else "English"

        if not JOBLIB_AVAILABLE:
            return (
                "Unverified",
                50.0,
                "Joblib package is not installed. Install requirements.txt."
            )

        if model is None:
            return (
                "Unverified",
                50.0,
                f"{lang_name} ML model is not loaded. Run 'python pipelines/train_{lang}.py' to train it."
            )

        try:
            pred = model.predict([model_text])[0]
            probabilities = model.predict_proba([model_text])[0]
            prob = float(probabilities.max())
            verdict = "Real" if str(pred) in ["1", "Real", "REAL", "True"] else "Fake"
            return verdict, round(prob * 100, 2), None
        except Exception as e:
            raise RuntimeError(f"Model inference failed: {str(e)}")
