import os
from pathlib import Path
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Base directory of the repository
BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings:
    # Project Info
    PROJECT_NAME: str = os.getenv("PROJECT_NAME", "VeriFact AI")
    VERSION: str = os.getenv("VERSION", "2.2.0")
    DESCRIPTION: str = "Enterprise Bilingual (English & Bangla) Fake News Detection, AI Image Forensics & Fact Verification Platform"
    API_V1_STR: str = "/api/v1"
    
    # Server Settings
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    
    # CORS Origins
    CORS_ORIGINS: List[str] = [
        "http://localhost",
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
        "*"
    ]
    
    # Directory Paths
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
    MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
    UPLOADS_DIR: Path = Path(os.getenv("UPLOADS_DIR", DATA_DIR / "uploads"))
    DATABASE_PATH: Path = Path(os.getenv("DATABASE_PATH", DATA_DIR / "verifact.db"))
    
    # Model Artifact Paths
    EN_MODEL_PATH: Path = MODELS_DIR / "fake_news_model.joblib"
    BN_MODEL_PATH: Path = MODELS_DIR / "fake_news_model_bn.joblib"
    
    # Fallback paths for legacy artifacts in root directory
    LEGACY_EN_MODEL_PATH: Path = BASE_DIR / "fake_news_model.joblib"
    LEGACY_BN_MODEL_PATH: Path = BASE_DIR / "fake_news_model_bn.joblib"
    
    # Dataset File Paths
    EN_TRUE_CSV: Path = DATA_DIR / "True.csv"
    EN_FAKE_CSV: Path = DATA_DIR / "Fake.csv"
    BN_AUTHENTIC_CSV: Path = DATA_DIR / "Authentic-48K.csv"
    BN_FAKE_CSV: Path = DATA_DIR / "Fake-1K.csv"
    
    # Retriever & Search Thresholds
    EN_SIMILARITY_THRESHOLD: float = 0.20
    BN_SIMILARITY_THRESHOLD: float = 0.18
    LIVE_SEARCH_FALLBACK_THRESHOLD: float = 0.25
    DEFAULT_TOP_K: int = 2

    # External Fact-Check, Reverse Image & LLM API Keys (all optional with graceful fallback)
    GOOGLE_FACTCHECK_API_KEY: str = os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()
    SERPAPI_KEY: str = os.getenv("SERPAPI_KEY", "").strip()
    GOOGLE_VISION_API_KEY: str = os.getenv("GOOGLE_VISION_API_KEY", "").strip()
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()

    # Deep Learning AI-Image Detector Settings
    ENABLE_HF_AI_IMAGE_DETECTOR: bool = os.getenv("ENABLE_HF_AI_IMAGE_DETECTOR", "false").lower() == "true"
    HF_AI_IMAGE_MODEL: str = os.getenv("HF_AI_IMAGE_MODEL", "Ateeqq/ai-vs-human-image-detector").strip()
    HF_TOKEN: str = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or "").strip()

    # Media Upload & Perceptual Hash Limits
    PHASH_HAMMING_THRESHOLD: int = int(os.getenv("PHASH_HAMMING_THRESHOLD", "10"))
    MAX_VIDEO_BYTES: int = int(os.getenv("MAX_VIDEO_BYTES", str(25 * 1024 * 1024)))
    VIDEO_MAX_KEYFRAMES: int = int(os.getenv("VIDEO_MAX_KEYFRAMES", "4"))

    # Stateless server mode (skips server-side DB/upload disk persistence when history lives in browser)
    STATELESS_STORAGE: bool = os.getenv("STATELESS_STORAGE", "false").lower() == "true"

settings = Settings()
