from contextlib import asynccontextmanager
from pathlib import Path
import threading
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.api.v1.router import api_router
from app.api.v1.endpoints.image_prediction import predict_image as v1_predict_image
from app.api.v1.endpoints.prediction import predict_news
from app.api.verify_router import router as verify_api_router
from app.schemas.news import PredictResponse
from app.services.container import preload_core_services


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=preload_core_services, daemon=True).start()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=settings.DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Versioned & Standardized Verification/History API Routers
app.include_router(api_router, prefix=settings.API_V1_STR)
app.include_router(verify_api_router, prefix="/api")

# Top-level backward-compatible endpoints (allows clients targeting /predict directly to continue working)
app.add_api_route(
    "/predict",
    predict_news,
    methods=["POST"],
    response_model=PredictResponse,
    tags=["Root Endpoints"],
    include_in_schema=True
)


@app.post("/predict-image", tags=["Image Forensics"])
async def predict_image(
    file: UploadFile = File(...),
    quality: int = Query(default=90, ge=10, le=100),
):
    return await v1_predict_image(file=file, quality=quality)


# Optionally serve static frontend under /ui cleanly
_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if _frontend_dir.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend-ui")


@app.api_route("/", methods=["GET", "HEAD"], tags=["Root Endpoints"])
def root():
    """Root metadata & API discovery."""
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "online",
        "documentation": "/docs",
        "ui": "/ui",
        "endpoints": {
            "verify_text": "/api/verify/text",
            "verify_url": "/api/verify/url",
            "verify_url_preview": "/api/verify/url/preview",
            "verify_image": "/api/verify/image",
            "verify_video": "/api/verify/video",
            "history": "/api/history",
            "about": "/api/system/about",
            "predict_v1": f"{settings.API_V1_STR}/predict",
            "predict_root": "/predict",
            "predict_image": "/predict-image",
            "health": f"{settings.API_V1_STR}/health"
        }
    }


@app.api_route("/health", methods=["GET", "HEAD"], tags=["Root Endpoints"])
def health_redirect():
    return {"status": "ok", "service": settings.PROJECT_NAME, "version": settings.VERSION}