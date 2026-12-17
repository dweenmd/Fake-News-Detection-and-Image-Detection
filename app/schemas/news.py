from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LanguageEnum(str, Enum):
    AUTO = "auto"
    EN = "en"
    BN = "bn"


class VerdictEnum(str, Enum):
    SUPPORTED = "SUPPORTED"
    FALSE = "FALSE"
    MISLEADING = "MISLEADING"
    UNVERIFIED = "UNVERIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"


class NewsRequest(BaseModel):
    text: Optional[str] = Field(
        None,
        description="Raw text, headline, or claim to be verified",
        examples=["NASA announces new discovery of water ice deposits on the Moon."]
    )
    url: Optional[str] = Field(
        None,
        description="Public news article URL to scrape and analyze",
        examples=["https://www.bbc.com/news/articles/c04901g7x9vo"]
    )
    language: Optional[LanguageEnum] = Field(
        LanguageEnum.AUTO,
        description="Language code: 'auto' (automatic detection, default), 'en' for English, or 'bn' for Bangla"
    )


class VerifyTextRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=25000, description="News claim, headline, or article text")
    language: Optional[LanguageEnum] = Field(
        LanguageEnum.AUTO,
        description="Language code: 'auto' (default), 'en', or 'bn'"
    )


class VerifyUrlRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048, description="Public HTTP/HTTPS article URL")
    language: Optional[LanguageEnum] = Field(
        LanguageEnum.AUTO,
        description="Language code: 'auto' (default), 'en', or 'bn'"
    )


class RetrievalMatch(BaseModel):
    source_type: str = Field(..., description="'local_historical' or 'live_web_search'")
    source_label: str = Field(..., description="Human-readable origin badge")
    title: str = Field(..., description="Headline of the matching authentic report")
    subject: str = Field(..., description="News category or subject tag")
    date: str = Field(..., description="Publication date or archive status")
    similarity_score: float = Field(..., description="Cosine or keyword overlap similarity (0.0 to 1.0)")
    snippet: str = Field(..., description="Short summary snippet of the verified news")
    url: Optional[str] = Field(None, description="Direct URL if retrieved from live web search")


class PredictResponse(BaseModel):
    language: str = Field(..., description="Full language name ('English' or 'Bangla')")
    language_code: str = Field(..., description="Language ISO code ('en' or 'bn')")
    prediction: str = Field(..., description="Classification verdict: 'Real', 'Fake', or 'Unverified'")
    confidence: float = Field(..., description="Percentage confidence score (0 to 100)")
    explanations: List[str] = Field(
        default_factory=list,
        description="Explainability signals (stylometrics, sensationalism, model indicators)"
    )
    actual_news_matches: List[RetrievalMatch] = Field(
        default_factory=list,
        description="Matched verified ground-truth records or web references"
    )
    evidence: str = Field(..., description="Aggregated evidence statement for UI display")
    sources: List[str] = Field(default_factory=list, description="List of external URL links")
    input_preview: str = Field(..., description="Preview snippet of the analyzed input text")
    note: Optional[str] = Field(None, description="Diagnostic or operational notes")


class VerificationResultSummary(BaseModel):
    verdict: VerdictEnum
    predicted_class: str
    confidence: Optional[float] = Field(None, description="0.0 to 1.0 normalized probability when model active")
    confidence_percent: Optional[float] = Field(None, description="0.0 to 100.0 percentage when model active")
    status_label: str
    summary: str


class SourceAnalysisItem(BaseModel):
    publisher: str
    title: str
    url: Optional[str] = None
    date: Optional[str] = None
    subject: Optional[str] = None
    snippet: Optional[str] = None
    similarity_score: float = 0.0
    relevance: str
    relationship: str
    source_type: str


class EvidenceOverview(BaseModel):
    supporting_sources: int = 0
    contradicting_sources: int = 0
    unverified_details: int = 0
    sources: List[SourceAnalysisItem] = Field(default_factory=list)


class TechnicalDetails(BaseModel):
    model_name: str
    predicted_class: str
    confidence: Optional[float] = None
    detected_language: str
    processing_time: float
    pipeline: str
    model_loaded: bool = False
    corpus_indexed: bool = False
    api_status: Dict[str, Any] = Field(default_factory=dict)


class UrlArticleDetails(BaseModel):
    original_url: str
    domain: str
    title: str
    author: Optional[str] = None
    publication_date: Optional[str] = None
    summary: str
    word_count: int = 0


class AIGenerationAnalysis(BaseModel):
    label: str = Field(..., description="'AI_GENERATED', 'LIKELY_REAL', or 'UNCERTAIN'")
    ai_probability: Optional[float] = Field(None, description="0.0 to 100.0 probability that the image is AI-generated")
    real_probability: Optional[float] = Field(None, description="0.0 to 100.0 probability that the image is authentic")
    confidence: Optional[float] = Field(None, description="0.0 to 100.0 confidence of the AI-generation assessment")
    detector_mode: str = Field(..., description="Active detector backend (e.g., 'huggingface_vit', 'metadata_signature', 'heuristic_fallback')")
    model_name: Optional[str] = None
    metadata_signals: List[str] = Field(default_factory=list)
    manipulation_suspected: bool = False
    note: Optional[str] = None
    error: Optional[str] = None


class ReverseImageMatch(BaseModel):
    title: str
    url: Optional[str] = None
    domain: Optional[str] = None
    date: Optional[str] = None
    source: str = "web"
    is_fact_check: bool = False
    match_type: str = "visual_match"
    similarity: Optional[float] = None


class ReverseImageAnalysis(BaseModel):
    status: str = Field(..., description="'matches_found', 'no_matches', or 'not_configured'")
    provider: str = Field(..., description="Active reverse image search provider(s)")
    perceptual_hash: Optional[str] = None
    local_duplicates: List[Dict[str, Any]] = Field(default_factory=list)
    web_matches: List[ReverseImageMatch] = Field(default_factory=list)
    earliest_date: Optional[str] = None
    recycled_media_suspected: bool = False
    context_mismatch_warning: Optional[str] = None
    note: Optional[str] = None
    error: Optional[str] = None


class FactCheckClaimItem(BaseModel):
    claim_text: str
    claimant: Optional[str] = None
    publisher: str
    rating: str
    url: Optional[str] = None
    review_date: Optional[str] = None
    language: Optional[str] = None


class VideoFrameReport(BaseModel):
    frame_index: int
    timestamp_seconds: float
    frame_image_url: Optional[str] = None
    ai_generation: Optional[AIGenerationAnalysis] = None
    reverse_image: Optional[ReverseImageAnalysis] = None
    ela_anomaly: bool = False


class VideoForensicsDetails(BaseModel):
    filename: Optional[str] = None
    content_type: Optional[str] = None
    duration_seconds: Optional[float] = None
    frame_count_analyzed: int = 0
    claim_text: Optional[str] = None
    aggregated_ai_probability: Optional[float] = None
    earliest_web_date: Optional[str] = None
    recycled_media_suspected: bool = False
    context_mismatch_warning: Optional[str] = None
    frames: List[VideoFrameReport] = Field(default_factory=list)
    forensic_assessment: str
    review_badge: str


class ImageForensicsDetails(BaseModel):
    filename: Optional[str] = None
    content_type: Optional[str] = None
    claim_text: Optional[str] = None
    original_image_url: Optional[str] = None
    ela_image_url: Optional[str] = None
    dimensions: str
    width: int
    height: int
    format: str
    quality: int
    perceptual_hash: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    ela_metrics: Dict[str, Any] = Field(default_factory=dict)
    ai_generation: Optional[AIGenerationAnalysis] = None
    reverse_image: Optional[ReverseImageAnalysis] = None
    context_assessment: Optional[str] = None
    detected_anomalies: List[str] = Field(default_factory=list)
    manipulation_indicators: List[str] = Field(default_factory=list)
    forensic_assessment: str
    review_badge: str


class VerifyResponse(BaseModel):
    success: bool = True
    verification_id: str
    verification_type: str
    submitted_content: str
    result: VerificationResultSummary
    language: str
    language_code: str
    evidence: EvidenceOverview
    fact_check_claims: List[FactCheckClaimItem] = Field(default_factory=list)
    key_insights: List[str] = Field(default_factory=list)
    explanation: str
    technical: TechnicalDetails
    url_details: Optional[UrlArticleDetails] = None
    image_forensics: Optional[ImageForensicsDetails] = None
    video_forensics: Optional[VideoForensicsDetails] = None
    processing_time: float
    created_at: str


class UrlPreviewResponse(BaseModel):
    success: bool = True
    url: str
    domain: str
    title: str
    author: Optional[str] = None
    publication_date: Optional[str] = None
    summary: str
    word_count: int
    detected_language: str
    detected_language_code: str


class HistorySummaryItem(BaseModel):
    id: str
    verification_type: str
    title: str
    submitted_input: Optional[str] = None
    verdict: str
    predicted_class: Optional[str] = None
    confidence: Optional[float] = None
    language: Optional[str] = None
    original_image_path: Optional[str] = None
    ela_image_path: Optional[str] = None
    processing_time: Optional[float] = None
    created_at: str


class HistoryListResponse(BaseModel):
    items: List[HistorySummaryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    models_status: dict
