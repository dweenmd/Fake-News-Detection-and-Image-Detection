import threading

from app.core.config import settings
from app.services.ai_image_detector import AIImageDetectorService
from app.services.classifier import ClassifierService
from app.services.database import VerificationDatabase
from app.services.fact_check import FactCheckService
from app.services.image_detector import ImageDetectorService
from app.services.llm_synthesizer import LLMSynthesizerService
from app.services.retriever import RetrieverService
from app.services.reverse_image import ReverseImageService
from app.services.verifier import VerificationOrchestrator

_lock = threading.Lock()
_classifier = None
_retriever = None
_image_detector = None
_ai_image_detector = None
_reverse_image = None
_fact_check = None
_llm_synthesizer = None
_db = None
_orchestrator = None


def get_classifier() -> ClassifierService:
    global _classifier
    if _classifier is None:
        with _lock:
            if _classifier is None:
                _classifier = ClassifierService()
    return _classifier


def get_retriever() -> RetrieverService:
    global _retriever
    if _retriever is None:
        with _lock:
            if _retriever is None:
                _retriever = RetrieverService()
    return _retriever


def get_image_detector() -> ImageDetectorService:
    global _image_detector
    if _image_detector is None:
        with _lock:
            if _image_detector is None:
                _image_detector = ImageDetectorService(quality=90)
    return _image_detector


def preload_core_services() -> None:
    """Pre-warms ML models and retriever caches in the background so /health responds instantly."""
    try:
        get_classifier()
        get_image_detector()
        get_retriever()
    except Exception as exc:
        print(f"[Startup Preload] Warning: {exc}")


def get_ai_image_detector() -> AIImageDetectorService:
    global _ai_image_detector
    if _ai_image_detector is None:
        _ai_image_detector = AIImageDetectorService()
    return _ai_image_detector


def get_fact_check_service() -> FactCheckService:
    global _fact_check
    if _fact_check is None:
        _fact_check = FactCheckService()
    return _fact_check


def get_llm_synthesizer() -> LLMSynthesizerService:
    global _llm_synthesizer
    if _llm_synthesizer is None:
        _llm_synthesizer = LLMSynthesizerService()
    return _llm_synthesizer


def get_database() -> VerificationDatabase:
    global _db
    if _db is None:
        _db = VerificationDatabase(settings.DATABASE_PATH)
    return _db


def get_reverse_image_service() -> ReverseImageService:
    global _reverse_image
    if _reverse_image is None:
        _reverse_image = ReverseImageService(db=get_database())
    return _reverse_image


def get_orchestrator() -> VerificationOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = VerificationOrchestrator(
            classifier=get_classifier(),
            retriever=get_retriever(),
            image_detector=get_image_detector(),
            db=get_database(),
            ai_image_detector=get_ai_image_detector(),
            reverse_image_service=get_reverse_image_service(),
            fact_check_service=get_fact_check_service(),
            llm_synthesizer=get_llm_synthesizer(),
        )
    return _orchestrator
