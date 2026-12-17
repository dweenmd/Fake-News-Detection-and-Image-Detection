import os
from pathlib import Path
from typing import Optional
import re
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.schemas.news import (
    HistoryListResponse,
    UrlPreviewResponse,
    VerifyResponse,
    VerifyTextRequest,
    VerifyUrlRequest,
)
from app.services.container import (
    get_ai_image_detector,
    get_classifier,
    get_database,
    get_fact_check_service,
    get_image_detector,
    get_llm_synthesizer,
    get_orchestrator,
    get_retriever,
    get_reverse_image_service,
)
from app.services.verifier import VerificationOrchestrator

router = APIRouter()

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/avif",
}
ALLOWED_VIDEO_TYPES = {
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
}
ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB


async def validate_and_read_image(file: UploadFile) -> bytes:
    if file.content_type and file.content_type.lower() not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '{file.content_type}'. Allowed: JPEG, PNG, WebP, AVIF.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MB limit.")
    return image_bytes


@router.post("/verify/text", response_model=VerifyResponse, tags=["Verification API"])
def verify_text(
    request: VerifyTextRequest,
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    lang = request.language.value if hasattr(request.language, "value") else str(request.language or "auto")
    clean_text = request.text.strip()
    if len(clean_text) < 3:
        raise HTTPException(status_code=400, detail="Please enter at least 3 characters to analyze.")
    return orchestrator.verify_text(text=clean_text, language=lang)


@router.post("/verify/url/preview", response_model=UrlPreviewResponse, tags=["Verification API"])
def preview_url(
    request: VerifyUrlRequest,
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    try:
        return orchestrator.preview_url(request.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/verify/url", response_model=VerifyResponse, tags=["Verification API"])
def verify_url(
    request: VerifyUrlRequest,
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    lang = request.language.value if hasattr(request.language, "value") else str(request.language or "auto")
    try:
        return orchestrator.verify_url(url=request.url, language=lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/verify/image", response_model=VerifyResponse, tags=["Verification API"])
async def verify_image(
    request: Request,
    file: UploadFile = File(...),
    claim_text: Optional[str] = Form(default=None),
    quality: int = Query(default=90, ge=50, le=98),
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    image_bytes = await validate_and_read_image(file)
    public_base_url = (os.getenv("PUBLIC_BASE_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    if not public_base_url:
        host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "https").split(",")[0].strip()
        if host and not any(local in host.lower() for local in ("localhost", "127.0.0.1", "testserver")):
            public_base_url = f"{proto}://{host}"
    try:
        return await run_in_threadpool(
            orchestrator.verify_image,
            image_bytes=image_bytes,
            filename=file.filename,
            content_type=file.content_type,
            quality=quality,
            claim_text=claim_text,
            public_base_url=public_base_url or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to analyze uploaded image.")


@router.post("/verify/video", response_model=VerifyResponse, tags=["Verification API"])
async def verify_video(
    file: UploadFile = File(...),
    claim_text: Optional[str] = Form(default=None),
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    if file.content_type and file.content_type.lower() not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video type '{file.content_type}'. Allowed: MP4, WebM, MOV, AVI, MKV.",
        )

    video_bytes = await file.read()
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(video_bytes) > settings.MAX_VIDEO_BYTES:
        limit_mb = round(settings.MAX_VIDEO_BYTES / (1024 * 1024), 1)
        raise HTTPException(status_code=413, detail=f"Video exceeds the {limit_mb} MB limit.")

    try:
        return await run_in_threadpool(
            orchestrator.verify_video,
            video_bytes=video_bytes,
            filename=file.filename,
            content_type=file.content_type,
            claim_text=claim_text,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to analyze uploaded video.")


@router.get("/history", response_model=HistoryListResponse, tags=["Verification History"])
def get_history(
    type: Optional[str] = Query(default=None, description="Filter by 'text', 'url', 'image', or 'all'"),
    status: Optional[str] = Query(default=None, description="Filter by verdict status"),
    q: Optional[str] = Query(default=None, description="Search query in title or submitted input"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=8, ge=1, le=50),
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    return orchestrator.db.list_verifications(
        verification_type=type,
        status=status,
        query=q,
        page=page,
        page_size=page_size,
    )


@router.get("/history/{verification_id}", tags=["Verification History"])
def get_history_detail(
    verification_id: str,
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    if not re.match(r"^[a-f0-9_-]{6,64}$", verification_id):
        raise HTTPException(status_code=400, detail="Invalid verification ID format.")
    record = orchestrator.db.get_verification(verification_id)
    if not record:
        raise HTTPException(status_code=404, detail="Verification record not found.")
    return record


@router.delete("/history/{verification_id}", tags=["Verification History"])
def delete_history_item(
    verification_id: str,
    orchestrator: VerificationOrchestrator = Depends(get_orchestrator),
):
    if not re.match(r"^[a-f0-9_-]{6,64}$", verification_id):
        raise HTTPException(status_code=400, detail="Invalid verification ID format.")
    deleted = orchestrator.delete_verification_and_files(verification_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Verification record not found.")
    return {"success": True, "deleted_id": verification_id}


@router.delete("/history", tags=["Verification History"])
def clear_history(orchestrator: VerificationOrchestrator = Depends(get_orchestrator)):
    orchestrator.clear_history_and_files()
    return {"success": True, "cleared": True}


@router.get("/uploads/{filename}", tags=["Forensic Artifacts"])
def serve_uploaded_artifact(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename or not re.match(r"^[a-zA-Z0-9_-]+\.[a-z0-9]{2,5}$", safe_name):
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported artifact type.")
    file_path = settings.UPLOADS_DIR / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(str(file_path))


@router.get("/system/about", tags=["System Metadata"])
def get_system_about():
    classifier = get_classifier()
    retriever = get_retriever()
    image_detector = get_image_detector()
    ai_image_detector = get_ai_image_detector()
    reverse_image = get_reverse_image_service()
    fact_check = get_fact_check_service()
    llm = get_llm_synthesizer()
    db = get_database()

    history_summary = db.list_verifications(page=1, page_size=1)
    en_count = int(len(retriever.true_df)) if retriever.true_df is not None else 0
    bn_count = int(len(retriever.auth_df)) if retriever.auth_df is not None else 0

    return {
        "project_name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "description": settings.DESCRIPTION,
        "models": {
            "english_classifier": {
                "architecture": "TF-IDF N-grams (1,2) + LogisticRegression",
                "dataset_target": "ISOT Fake News Dataset (True.csv / Fake.csv)",
                "loaded": classifier.is_english_ready,
            },
            "bangla_classifier": {
                "architecture": "FeatureUnion (Word TF-IDF + Char 3-5 N-grams) + Balanced LogisticRegression",
                "dataset_target": "BanFakeNews Dataset (Authentic-48K.csv / Fake-1K.csv)",
                "loaded": classifier.is_bangla_ready,
            },
            "image_forensics": {
                "architecture": "Error Level Analysis (JPEG Q=90 diff) + Edge/HSV Features + ML / Heuristic",
                "loaded": image_detector.model is not None,
                "active_mode": "ml_model" if image_detector.model is not None else "heuristic_baseline",
            },
            "ai_image_detector": {
                "architecture": f"EXIF/PNG/C2PA Signature Inspector + Optional ViT ({ai_image_detector.hf_model_name})",
                "hf_vit_enabled": ai_image_detector.is_hf_available,
                "hf_model_name": ai_image_detector.hf_model_name,
                "hf_token_configured": bool(settings.HF_TOKEN),
                "gemini_vision_fallback": bool(llm.is_configured and ai_image_detector.enable_gemini),
            },
        },
        "retrieval": {
            "english_indexed_articles": en_count,
            "bangla_indexed_articles": bn_count,
            "web_fallback": "DuckDuckGo Live Search + SSRF-Guarded Trafilatura Scraper",
            "google_fact_check_api": fact_check.is_configured,
            "reverse_image_live_search": reverse_image.is_live_search_configured,
            "local_perceptual_hash_memory": True,
            "gemini_evidence_synthesis": llm.is_configured,
            "gemini_model": llm.model_name if llm.is_configured else None,
        },
        "storage": {
            "engine": "SQLite (verifact.db) + local uploads directory + perceptual hash index",
            "total_saved_verifications": history_summary["total"],
        },
        "technologies": [
            "FastAPI", "Pydantic", "Scikit-Learn", "Pandas", "NumPy",
            "Pillow (PIL)", "Trafilatura", "DuckDuckGo Search", "Google Fact Check API",
            "Reverse Image Search / dHash", "C2PA / AI Forensics", "SQLite", "Tailwind CSS"
        ],
    }
