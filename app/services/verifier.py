import base64
from concurrent.futures import ThreadPoolExecutor
import gc
from io import BytesIO
import mimetypes
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from app.core.config import settings
from app.services.ai_image_detector import AIImageDetectorService
from app.services.classifier import (
    ClassifierService,
    SENSATIONAL_BN_TRIGGERS,
    SENSATIONAL_EN_TRIGGERS,
    detect_language,
)
from app.services.database import VerificationDatabase
from app.services.fact_check import FactCheckService
from app.services.image_detector import EDITING_SOFTWARE_MARKERS, ImageDetectorService
from app.services.llm_synthesizer import LLMSynthesizerService
from app.services.retriever import RetrieverService
from app.services.reverse_image import ReverseImageService
from app.services.scraper import ScraperService
from app.services.video_verifier import VideoKeyframeExtractor
DEBUNK_MARKERS = (
    "fake", "hoax", "false", "debunk", "fact check", "fact-check", "misleading", "rumor",
    "গুজব", "মিথ্যা", "ভুয়া", "ভুয়া", "ফ্যাক্টচেক", "ফ্যাক্ট চেক", "অপপ্রচার"
)
SATIRE_FAKE_DOMAINS = (
    "theonion.com",
    "babylonbee.com",
    "clickhole.com",
    "worldnewsdailyreport.com",
    "empirenews.net",
    "waterfordwhispersnews.com",
    "duffelblog.com",
    "earki.co",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _extract_publisher_name(match: Dict[str, Any]) -> str:
    source_type = match.get("source_type", "")
    url = match.get("url")
    source_label = str(match.get("source_label") or "").strip()
    pub_domain = str(match.get("publisher_domain") or "").strip().lower()
    if pub_domain.startswith("www."):
        pub_domain = pub_domain[4:]

    if source_type == "local_historical":
        return source_label or "Verified News Archive"

    if source_type == "google_news_rss" or (url and "news.google.com" in str(url).lower()):
        if source_label and source_label.lower() != "google news":
            if pub_domain and pub_domain not in source_label.lower():
                return f"{source_label} ({pub_domain})"
            return source_label
        if pub_domain:
            return pub_domain

    if url:
        try:
            netloc = urlparse(url).netloc.lower()
            if netloc.startswith("www."):
                netloc = netloc[4:]
            if netloc and netloc != "news.google.com":
                return netloc
        except Exception:
            pass
    return source_label or pub_domain or "Web Reference"


def _classify_evidence_relationship(match: Dict[str, Any], claim_text: str) -> str:
    explicit = match.get("explicit_relationship")
    if explicit:
        return str(explicit)

    sim = float(match.get("similarity_score", 0.0) or 0.0)
    combined_source = f"{match.get('title', '')} {match.get('snippet', '')}".lower()
    claim_lower = claim_text.lower()

    # Check if external fact-check or news report explicitly labels a similar topic as debunked/rumor
    # while the claim itself does not already phrase itself as a debunk report.
    has_debunk = any(m in combined_source for m in DEBUNK_MARKERS) and not any(
        m in claim_lower for m in ("fact check", "fact-check", "debunk")
    )
    if has_debunk and sim >= 0.40:
        return "Contradicts Claim"

    if match.get("source_type") == "local_historical":
        if sim >= 0.42:
            return "Supports Claim"
        if sim >= 0.20:
            return "Related Information"
        return "Insufficient Evidence"

    if sim >= 0.72:
        return "Supports Claim"
    if sim >= 0.35:
        return "Related Information"
    return "Insufficient Evidence"


class VerificationOrchestrator:
    """
    Coordinates end-to-end Text, Article URL, and Image Forensics verification,
    structured evidence analysis, SQLite history persistence, and safe upload management.
    """

    def __init__(
        self,
        classifier: Optional[ClassifierService] = None,
        retriever: Optional[RetrieverService] = None,
        image_detector: Optional[ImageDetectorService] = None,
        db: Optional[VerificationDatabase] = None,
        ai_image_detector: Optional[AIImageDetectorService] = None,
        reverse_image_service: Optional[ReverseImageService] = None,
        fact_check_service: Optional[FactCheckService] = None,
        llm_synthesizer: Optional[LLMSynthesizerService] = None,
    ):
        self.classifier = classifier or ClassifierService()
        self.retriever = retriever or RetrieverService()
        self.image_detector = image_detector or ImageDetectorService(quality=90)
        self.db = db or VerificationDatabase(settings.DATABASE_PATH)
        self.ai_image_detector = ai_image_detector or AIImageDetectorService()
        self.reverse_image_service = reverse_image_service or ReverseImageService(db=self.db)
        self.fact_check_service = fact_check_service or FactCheckService()
        self.llm_synthesizer = llm_synthesizer or LLMSynthesizerService()
        self.video_extractor = VideoKeyframeExtractor()
        if not settings.STATELESS_STORAGE:
            settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _resize_and_encode_image(
        image_bytes: bytes,
        max_dim: int = 560,
        as_png: bool = False,
        quality: int = 80,
    ) -> Optional[Tuple[bytes, str]]:
        """Resizes image proportionally and encodes as JPEG or PNG bytes with MIME type."""
        try:
            from PIL import Image

            with Image.open(BytesIO(image_bytes)) as img:
                if max(img.size) > max_dim:
                    img = img.copy()
                    img.thumbnail((max_dim, max_dim))
                buf = BytesIO()
                if as_png:
                    img.convert("RGB").save(buf, format="PNG", optimize=True)
                    return buf.getvalue(), "image/png"
                img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
                return buf.getvalue(), "image/jpeg"
        except Exception:
            return None

    @classmethod
    def _encode_compact_image_data_url(
        cls,
        image_bytes: bytes,
        content_type: Optional[str] = None,
        max_dim: int = 560,
        as_png: bool = False,
    ) -> str:
        """Encodes an image into a compact base64 data URL for stateless/browser-cached rendering."""
        resized = cls._resize_and_encode_image(image_bytes, max_dim=max_dim, as_png=as_png)
        if resized is not None:
            raw_bytes, mime = resized
        else:
            raw_bytes = image_bytes
            mime = content_type or ("image/png" if as_png else "image/jpeg")
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    @classmethod
    def _prepare_lens_jpeg_bytes(cls, image_bytes: bytes) -> bytes:
        """Produces a JPEG payload sized for Google Lens reverse image search."""
        resized = cls._resize_and_encode_image(image_bytes, max_dim=1024, as_png=False, quality=85)
        return resized[0] if resized is not None else image_bytes

    def _build_sources_and_overview(
        self, raw_matches: List[Dict[str, Any]], input_text: str
    ) -> Tuple[List[Dict[str, Any]], int, int, int]:
        analyzed_sources: List[Dict[str, Any]] = []
        supporting = 0
        contradicting = 0
        unverified = 0

        for m in raw_matches:
            sim = float(m.get("similarity_score", 0.0) or 0.0)
            relationship = _classify_evidence_relationship(m, input_text)

            if relationship == "Supports Claim":
                supporting += 1
            elif relationship == "Contradicts Claim":
                contradicting += 1
            else:
                unverified += 1

            analyzed_sources.append({
                "publisher": _extract_publisher_name(m),
                "title": str(m.get("title") or "Matched Record"),
                "url": m.get("url"),
                "date": str(m.get("date") or "Unknown"),
                "subject": str(m.get("subject") or "General"),
                "snippet": str(m.get("snippet") or ""),
                "similarity_score": round(sim, 4),
                "relevance": f"{round(sim * 100)}% Lexical Overlap" if sim > 0 else "Web Result",
                "relationship": relationship,
                "source_type": str(m.get("source_type") or "live_web_search"),
            })

        return analyzed_sources, supporting, contradicting, unverified

    def _synthesize_text_verdict(
        self,
        raw_prediction: str,
        raw_confidence_pct: float,
        model_loaded: bool,
        input_text: str,
        lang_code: str,
        supporting: int,
        contradicting: int,
        analyzed_sources: List[Dict[str, Any]],
        model_note: Optional[str],
    ) -> Tuple[str, str, Optional[float], Optional[float], str, str, str]:
        """
        Determines an honest 5-state verification verdict grounded in actual model outputs
        and retrieved sources without forcing every prediction into binary Real/Fake.
        """
        text_lower = input_text.lower()
        triggers = SENSATIONAL_BN_TRIGGERS if lang_code == "bn" else SENSATIONAL_EN_TRIGGERS
        matched_triggers = [t for t in triggers if t in text_lower]
        has_sensational_cues = (
            bool(matched_triggers)
            or input_text.count("!") >= 2
            or (len(input_text) <= 200 and "!" in input_text)
        )
        strong_clickbait_framing = (len(matched_triggers) >= 2) or (
            bool(matched_triggers) and ("!" in input_text or "??" in input_text)
        )

        if not model_loaded or raw_prediction == "Unverified":
            if contradicting > 0 and supporting == 0:
                return (
                    "FALSE",
                    "unverified",
                    None,
                    None,
                    "Contradicted by Retrieved Sources",
                    "Retrieved fact-check/web references raise direct contradictions. Local ML classifier artifact is not loaded.",
                    f"Retrieved evidence contains debunking or contradicting reports ({contradicting} source(s)), while offline ML model weights are currently uninitialized ({model_note or 'models not trained'}).",
                )
            if supporting > 0 and contradicting == 0 and any(
                (s["source_type"] == "local_historical" and s["similarity_score"] >= 0.50)
                or (s["source_type"] in {"google_news_rss", "live_web_search"} and s["similarity_score"] >= 0.65)
                for s in analyzed_sources
            ):
                is_live = any(s["source_type"] in {"google_news_rss", "live_web_search"} for s in analyzed_sources)
                return (
                    "SUPPORTED",
                    "unverified",
                    None,
                    None,
                    "Corroborated by Live News Sources" if is_live else "Verified by Archive Records",
                    "Substantiated by matching news/archive reports. Offline ML classifier weights are not loaded yet.",
                    f"Found {supporting} corroborating report(s) matching this headline/claim via live news retrieval; offline ML text weights are not loaded yet.",
                )
            if analyzed_sources:
                return (
                    "INCONCLUSIVE",
                    "unverified",
                    None,
                    None,
                    "Partial Web References Found",
                    "Related web or archive references were retrieved, but offline ML weights are not loaded for automated classification.",
                    f"Retrieved {len(analyzed_sources)} related reference(s), but the trained TF-IDF classifier weights for {('Bangla' if lang_code == 'bn' else 'English')} are not currently loaded on disk.",
                )
            return (
                "UNVERIFIED",
                "unverified",
                None,
                None,
                "Unable to Verify Automatically",
                "No ML classifier artifact is loaded and no corroborating external sources were retrieved.",
                model_note or "Neither local ML classifier weights nor matching ground-truth articles were available to verify this input.",
            )

        # Model artifact IS loaded cleanly
        predicted_class = "real" if raw_prediction == "Real" else "fake"
        conf_norm = round(raw_confidence_pct / 100.0, 4)
        conf_pct = round(raw_confidence_pct, 1)

        has_fact_check_support = any(
            s.get("source_type") == "fact_check_api" and s.get("relationship") == "Supports Claim"
            for s in analyzed_sources
        )
        strong_source_support = has_fact_check_support or any(
            s.get("relationship") == "Supports Claim" and float(s.get("similarity_score", 0.0)) >= 0.78
            for s in analyzed_sources
        )

        if predicted_class == "real":
            if contradicting > 0:
                return (
                    "MISLEADING",
                    predicted_class,
                    conf_norm,
                    conf_pct,
                    "Conflicting Signals Detected",
                    "Writing style looks authentic, but retrieved fact-checks or sources contradict the claim.",
                    f"The ML classifier scored the text as likely real ({conf_pct}%), yet {contradicting} retrieved source(s) indicate contradictions or debunking coverage.",
                )
            if supporting >= 1 and conf_pct >= 55.0 and (not has_sensational_cues or strong_source_support):
                return (
                    "SUPPORTED",
                    predicted_class,
                    conf_norm,
                    conf_pct,
                    "Supported by Model & Sources",
                    "Both the trained ML classifier and retrieved news/archive sources support this claim.",
                    f"The bilingual ML pipeline classified this content as authentic ({conf_pct}% confidence) alongside {supporting} corroborating source(s).",
                )
            if supporting >= 1 and strong_source_support:
                return (
                    "SUPPORTED",
                    predicted_class,
                    conf_norm,
                    conf_pct,
                    "Corroborated by Trusted Sources",
                    "Retrieved news/fact-check sources strongly corroborate this claim.",
                    f"Found {supporting} strongly corroborating source(s) supporting this claim (ML authentic lean: {conf_pct}%).",
                )
            if strong_clickbait_framing and supporting >= 1 and not strong_source_support:
                return (
                    "MISLEADING",
                    predicted_class,
                    conf_norm,
                    conf_pct,
                    "Sensationalist Clickbait Framing",
                    "Clickbait or rumor phrasing detected without strong corroborating news sources.",
                    f"Sensationalist/rumor triggers ({', '.join(matched_triggers[:3]) or 'clickbait punctuation'}) appeared without decisive corroborating coverage.",
                )
            return (
                "UNVERIFIED",
                predicted_class,
                conf_norm,
                conf_pct,
                (
                    "Uncorroborated • ML Leans Authentic"
                    if conf_pct >= 70.0
                    else "Low Confidence • Borderline Lean"
                    if conf_pct < 65.0
                    else "Low Confidence • Uncorroborated"
                ),
                "No external corroborating or debunking sources were retrieved; ML style score alone cannot verify truth.",
                f"Local ML model leaned authentic ({conf_pct}%, {'borderline' if conf_pct < 65.0 else 'moderate'} style score), but no corroborating sources were retrieved to verify this claim.",
            )

        # Model predicted Fake
        if supporting > 0:
            return (
                "MISLEADING",
                predicted_class,
                conf_norm,
                conf_pct,
                "Mixed Evidence & Stylistic Red Flags",
                "Language matches misinformation indicators despite overlap with some published reports.",
                f"The ML classifier flagged fake/misleading linguistic markers ({conf_pct}% confidence), even though {supporting} source(s) share topical overlap.",
            )
        if contradicting > 0:
            return (
                "FALSE",
                predicted_class,
                conf_norm,
                conf_pct,
                "Debunked by Fact-Check & ML Signals",
                "Retrieved fact-check/source evidence contradicts this claim alongside misinformation markers.",
                f"Retrieved evidence contains {contradicting} contradicting report(s), corroborated by misinformation signals ({conf_pct}% confidence).",
            )
        return (
            "UNVERIFIED",
            predicted_class,
            conf_norm,
            conf_pct,
            "Uncorroborated • ML Flags Suspicious Pattern" if conf_pct >= 60.0 else "Borderline Suspicious Pattern",
            "No external debunking or corroborating sources were retrieved; ML pattern score alone cannot prove falsehood.",
            f"Local ML model flagged misinformation style patterns ({conf_pct}%), but no external evidence was retrieved.",
        )

    def _finalize_text_or_url_report(
        self,
        verification_type: str,
        submitted_content: str,
        display_title: str,
        analysis_text: str,
        language: str,
        url_details: Optional[Dict[str, Any]] = None,
        t_start: Optional[float] = None,
        search_query_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        start_time = t_start if t_start is not None else time.perf_counter()

        raw_lang = (language or "auto").lower().strip()
        if raw_lang in ("auto", "detect", ""):
            lang_source = f"{display_title} {analysis_text}".strip()
            lang_code = detect_language(lang_source)
        elif raw_lang == "bn":
            lang_code = "bn"
        else:
            lang_code = "en"
        lang_name = "Bangla" if lang_code == "bn" else "English"

        model_loaded = (
            self.classifier.is_bangla_ready if lang_code == "bn" else self.classifier.is_english_ready
        )
        corpus_indexed = (
            self.retriever.is_bangla_indexed if lang_code == "bn" else self.retriever.is_english_indexed
        )

        retrieval_query = (search_query_hint or analysis_text).strip()
        raw_verdict, raw_conf_pct, model_note = self.classifier.predict(analysis_text, language=lang_code)
        explanations = self.classifier.explain_patterns(analysis_text, language=lang_code)

        # Run local+live retrieval and Google Fact Check API concurrently to avoid sequential delays
        retrieval_top_k = 5 if len(retrieval_query.split()) > 16 else 3
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_matches = pool.submit(self.retriever.find_matches, retrieval_query, lang_code, retrieval_top_k)
            fut_fc = pool.submit(
                self.fact_check_service.search_claims_with_status,
                retrieval_query,
                lang_code,
                4,
            )
            matches_raw = fut_matches.result()
            fc_res = fut_fc.result()

        fact_check_claims = fc_res.get("claims") or []
        fc_matches = self.fact_check_service.to_evidence_matches(fact_check_claims)

        submitted_domain = str((url_details or {}).get("domain") or "").lower().strip()
        if submitted_domain:
            filtered_matches = []
            for m in matches_raw:
                m_url = m.get("url") or ""
                m_dom = str(m.get("publisher_domain") or "").lower().strip()
                if m_dom.startswith("www."):
                    m_dom = m_dom[4:]
                if not m_dom and m_url:
                    try:
                        m_dom = urlparse(m_url).netloc.lower()
                        if m_dom.startswith("www."):
                            m_dom = m_dom[4:]
                    except Exception:
                        m_dom = ""
                if m_dom and (m_dom == submitted_domain or m_dom.endswith("." + submitted_domain)):
                    continue
                filtered_matches.append(m)
            matches_raw = filtered_matches

        combined_raw_matches = fc_matches + matches_raw

        analyzed_sources, supporting, contradicting, unverified_cnt = self._build_sources_and_overview(
            combined_raw_matches, analysis_text
        )

        (
            verdict,
            predicted_class,
            conf_norm,
            conf_pct,
            status_label,
            summary,
            explanation_text,
        ) = self._synthesize_text_verdict(
            raw_prediction=raw_verdict,
            raw_confidence_pct=raw_conf_pct,
            model_loaded=model_loaded,
            input_text=analysis_text,
            lang_code=lang_code,
            supporting=supporting,
            contradicting=contradicting,
            analyzed_sources=analyzed_sources,
            model_note=model_note,
        )

        llm_input_text = (
            f"{display_title}\n\n{analysis_text}"
            if verification_type == "url" and display_title and display_title not in analysis_text[:200]
            else analysis_text
        )
        llm_res = self.llm_synthesizer.analyze_and_synthesize(
            verification_type=verification_type,
            language_code=lang_code,
            verdict=verdict,
            submitted_summary=llm_input_text,
            fact_check_claims=fact_check_claims,
            sources=analyzed_sources,
            ml_prediction=raw_verdict if model_loaded else None,
            ml_confidence=round(raw_conf_pct, 1) if model_loaded else None,
        )

        # Apply Gemini evidence-grounded stance refinement with strict safety guards
        is_satire_domain = bool(
            submitted_domain
            and any(submitted_domain == sd or submitted_domain.endswith("." + sd) for sd in SATIRE_FAKE_DOMAINS)
        )
        if is_satire_domain:
            verdict = "FALSE"
            predicted_class = "fake"
            conf_pct = 95.0
            conf_norm = 0.95
            status_label = "Satire / Fabricated News Portal"
            summary = f"This article originates from '{submitted_domain}', a known satire/parody publication rather than factual journalism."
            if llm_res.get("status") == "ok" and llm_res.get("explanation"):
                explanation_text = llm_res["explanation"]
            else:
                explanation_text = summary
        elif llm_res.get("status") == "ok":
            if llm_res.get("explanation"):
                explanation_text = llm_res["explanation"]

            stance = llm_res.get("evidence_stance")
            sug_verdict = llm_res.get("suggested_verdict")
            llm_conf = llm_res.get("confidence_percent")

            has_fc_contradiction = any(
                s.get("source_type") == "fact_check_api" and s.get("relationship") == "Contradicts Claim"
                for s in analyzed_sources
            )
            has_fc_support = any(
                s.get("source_type") == "fact_check_api" and s.get("relationship") == "Supports Claim"
                for s in analyzed_sources
            )
            triggers = SENSATIONAL_BN_TRIGGERS if lang_code == "bn" else SENSATIONAL_EN_TRIGGERS
            text_lower = analysis_text.lower()
            matched_triggers = [t for t in triggers if t in text_lower]
            strong_clickbait = (len(matched_triggers) >= 2) or (
                bool(matched_triggers) and ("!" in analysis_text or "??" in analysis_text)
            )

            if analyzed_sources and not has_fc_contradiction:
                if (
                    stance == "SUPPORTS"
                    and supporting >= 1
                    and contradicting == 0
                    and not strong_clickbait
                    and verdict in ("MISLEADING", "UNVERIFIED", "INCONCLUSIVE")
                ):
                    verdict = "SUPPORTED"
                    predicted_class = "real"
                    status_label = "Supported by Sources & AI Analysis"
                    summary = "Retrieved live/archive sources corroborate this claim when evaluated alongside AI evidence reasoning."
                    if llm_conf is not None:
                        conf_pct = round(max(65.0, llm_conf), 1)
                        conf_norm = round(conf_pct / 100.0, 4)
                elif stance == "CONTRADICTS" and not has_fc_support and sug_verdict in ("FALSE", "MISLEADING"):
                    if sug_verdict == "FALSE" and (llm_conf or 0.0) >= 75.0 and supporting == 0:
                        verdict = "FALSE"
                        predicted_class = "fake"
                        status_label = "Contradicted by Sources & AI Analysis"
                        summary = "Retrieved evidence directly contradicts this claim."
                    elif verdict in ("SUPPORTED", "UNVERIFIED", "INCONCLUSIVE"):
                        verdict = "MISLEADING"
                        status_label = "Conflicting Evidence (AI Review)"
                        summary = "Retrieved sources raise contradictions or missing context against this claim."
                    if llm_conf is not None:
                        conf_pct = round(max(60.0, llm_conf), 1)
                        conf_norm = round(conf_pct / 100.0, 4)
                elif stance == "MIXED" and verdict == "SUPPORTED" and not has_fc_support:
                    verdict = "MISLEADING"
                    status_label = "Mixed Evidence (AI Review)"
                    summary = "Retrieved evidence shows mixed or nuanced context requiring caution."
                elif (
                    stance == "INSUFFICIENT"
                    and not has_fc_support
                    and verdict == "SUPPORTED"
                    and sug_verdict in ("UNVERIFIED", None)
                ):
                    verdict = "UNVERIFIED"
                    predicted_class = "unverified"
                    status_label = "Insufficient Evidence (AI Review)"
                    summary = "Retrieved sources do not substantiate the main factual claim(s) in the submitted text."
                elif (
                    stance == "INSUFFICIENT"
                    and supporting == 0
                    and contradicting == 0
                    and (conf_pct or 0.0) < 75.0
                    and verdict in ("SUPPORTED", "FALSE")
                ):
                    verdict = "UNVERIFIED"
                    predicted_class = "unverified"
                    status_label = "Insufficient Evidence to Verify"
                    summary = "No decisive corroborating or debunking evidence was retrieved for this claim."

        # Ensure Unverified detail count reflects missing corroboration accurately
        if len(analyzed_sources) == 0 and verdict in ("UNVERIFIED", "INCONCLUSIVE"):
            unverified_cnt = max(1, unverified_cnt)

        processing_time = round(time.perf_counter() - start_time, 3)
        verification_id = uuid.uuid4().hex[:12]
        created_at = _utc_now_iso()

        model_name = (
            "BanFakeNews Word+Char TF-IDF + LogisticRegression"
            if lang_code == "bn"
            else "ISOT Word TF-IDF + LogisticRegression"
        )
        pipeline_parts = [model_name if model_loaded else "Heuristic Pattern (ML Offline)"]
        pipeline_parts.append(f"Retrieval ({len(matches_raw)})")
        if fc_res["status"] == "ok":
            pipeline_parts.append(f"Fact Check API ({len(fact_check_claims)})")
        elif fc_res["status"] == "error":
            pipeline_parts.append("Fact Check API (Unavailable)")
        if llm_res["status"] == "ok":
            pipeline_parts.append("AI API (Active)")
        elif llm_res["status"] == "error":
            pipeline_parts.append("AI API (Unavailable)")
        pipeline_desc = " + ".join(pipeline_parts)

        api_status = {
            "gemini": {
                "configured": self.llm_synthesizer.is_configured,
                "status": llm_res["status"],
                "model": llm_res.get("model_used"),
                "stance": llm_res.get("evidence_stance"),
                "error": llm_res.get("error"),
            },
            "google_fact_check": {
                "configured": self.fact_check_service.is_configured,
                "status": fc_res["status"],
                "matches": len(fact_check_claims),
                "error": fc_res.get("error"),
            },
            "live_web_retrieval": {
                "status": "ok" if matches_raw else "no_matches",
                "matches": len(matches_raw),
            },
        }

        report = {
            "success": True,
            "verification_id": verification_id,
            "verification_type": verification_type,
            "submitted_content": submitted_content,
            "result": {
                "verdict": verdict,
                "predicted_class": predicted_class,
                "confidence": conf_norm,
                "confidence_percent": conf_pct,
                "status_label": status_label,
                "summary": summary,
            },
            "language": lang_name,
            "language_code": lang_code,
            "evidence": {
                "supporting_sources": supporting,
                "contradicting_sources": contradicting,
                "unverified_details": unverified_cnt,
                "sources": analyzed_sources,
            },
            "fact_check_claims": fact_check_claims,
            "key_insights": explanations,
            "explanation": explanation_text,
            "technical": {
                "model_name": model_name,
                "predicted_class": predicted_class,
                "confidence": conf_pct,
                "detected_language": f"{lang_name} ({lang_code})",
                "processing_time": processing_time,
                "pipeline": pipeline_desc,
                "model_loaded": model_loaded,
                "corpus_indexed": corpus_indexed,
                "api_status": api_status,
            },
            "url_details": url_details,
            "image_forensics": None,
            "video_forensics": None,
            "processing_time": processing_time,
            "created_at": created_at,
        }

        if not settings.STATELESS_STORAGE:
            self.db.save_verification(
                verification_id=verification_id,
                verification_type=verification_type,
                title=display_title[:160],
                submitted_input=submitted_content[:2000],
                verdict=verdict,
                predicted_class=predicted_class,
                confidence=conf_pct,
                language=lang_name,
                processing_time=processing_time,
                created_at=created_at,
                report=report,
            )

        return report

    def verify_text(self, text: str, language: str = "auto") -> Dict[str, Any]:
        clean = (text or "").strip()
        first_line = clean.splitlines()[0] if clean else "Text Claim"
        title = (first_line[:110] + "...") if len(first_line) > 110 else first_line
        return self._finalize_text_or_url_report(
            verification_type="text",
            submitted_content=clean,
            display_title=title,
            analysis_text=clean,
            language=language,
        )

    def preview_url(self, url: str) -> Dict[str, Any]:
        scrape_res = ScraperService.scrape_article(url)
        if not scrape_res["success"]:
            raise ValueError(scrape_res["error"] or "Failed to extract article from URL.")

        content = scrape_res["content"]
        title = scrape_res["title"] or urlparse(scrape_res["url"]).netloc
        domain = urlparse(scrape_res["url"]).netloc
        if domain.startswith("www."):
            domain = domain[4:]
        words = len(re.findall(r"\S+", content))
        lang_code = detect_language(f"{title} {content[:1000]}")
        lang_name = "Bangla" if lang_code == "bn" else "English"

        return {
            "success": True,
            "url": scrape_res["url"],
            "domain": domain,
            "title": title,
            "author": scrape_res.get("author") or None,
            "publication_date": scrape_res.get("date") or None,
            "summary": (content[:380] + "...") if len(content) > 380 else content,
            "word_count": words,
            "detected_language": lang_name,
            "detected_language_code": lang_code,
        }

    def verify_url(self, url: str, language: str = "auto") -> Dict[str, Any]:
        t_start = time.perf_counter()
        scrape_res = ScraperService.scrape_article(url)
        if not scrape_res["success"]:
            raise ValueError(scrape_res["error"] or "Failed to extract article from URL.")

        content = scrape_res["content"]
        clean_url = scrape_res["url"]
        domain = urlparse(clean_url).netloc
        if domain.startswith("www."):
            domain = domain[4:]
        title = scrape_res["title"] or clean_url
        summary = (content[:420] + "...") if len(content) > 420 else content
        word_count = len(re.findall(r"\S+", content))

        url_details = {
            "original_url": clean_url,
            "domain": domain,
            "title": title,
            "author": scrape_res.get("author") or None,
            "publication_date": scrape_res.get("date") or None,
            "summary": summary,
            "word_count": word_count,
        }

        return self._finalize_text_or_url_report(
            verification_type="url",
            submitted_content=clean_url,
            display_title=title,
            analysis_text=content,
            language=language,
            url_details=url_details,
            t_start=t_start,
            search_query_hint=title if title and title != clean_url else None,
        )

    def verify_image(
        self,
        image_bytes: bytes,
        filename: Optional[str],
        content_type: Optional[str],
        quality: int = 90,
        claim_text: Optional[str] = None,
        public_base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        clean_claim = (claim_text or "").strip() or None
        claim_lang = detect_language(clean_claim) if clean_claim else "en"

        verification_id = uuid.uuid4().hex[:12]
        created_at = _utc_now_iso()

        # Expose a short-lived public image URL only while SerpAPI Google Lens fetches it,
        # then remove immediately so stateless deployments accumulate zero files on disk.
        tmp_lens_path: Optional[Path] = None
        public_image_url: Optional[str] = None
        if self.reverse_image_service.serpapi_key and public_base_url:
            try:
                settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                tmp_lens_name = f"_tmp_lens_{verification_id}.jpg"
                tmp_lens_path = settings.UPLOADS_DIR / tmp_lens_name
                tmp_lens_path.write_bytes(self._prepare_lens_jpeg_bytes(image_bytes))
                public_image_url = f"{public_base_url.rstrip('/')}/api/uploads/{tmp_lens_name}"
            except Exception:
                tmp_lens_path = None
                public_image_url = None

        try:
            # Run ELA first and free its numpy buffers before parallel AI/reverse-image calls
            # to avoid simultaneous multi-thread image decoding OOM spikes on 512MB hosts.
            analysis = self.image_detector.analyze_for_report(image_bytes, quality)

            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_ai = pool.submit(self.ai_image_detector.analyze, image_bytes)
                fut_rev = pool.submit(
                    self.reverse_image_service.analyze,
                    image_bytes,
                    clean_claim,
                    public_image_url,
                    verification_id,
                )
                fut_fc = (
                    pool.submit(
                        self.fact_check_service.search_claims_with_status,
                        clean_claim,
                        claim_lang,
                        3,
                    )
                    if clean_claim
                    else None
                )

                ai_generation = fut_ai.result()
                reverse_image = fut_rev.result()
                fc_res = (
                    fut_fc.result()
                    if fut_fc is not None
                    else {
                        "status": "skipped" if self.fact_check_service.is_configured else "not_configured",
                        "claims": [],
                        "error": None,
                    }
                )
        finally:
            if tmp_lens_path is not None:
                try:
                    tmp_lens_path.unlink(missing_ok=True)
                except Exception:
                    pass

        fact_check_claims: List[Dict[str, Any]] = fc_res.get("claims") or []

        # Persist uploaded original image & generated ELA visualization safely on filesystem
        # (or return compact inline data URLs when STATELESS_STORAGE=true so server disk stays clean)
        fmt_ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "AVIF": ".avif"}
        fmt_upper = str(analysis["features"].get("format") or "").upper()
        ext = fmt_ext_map.get(fmt_upper) or mimetypes.guess_extension(content_type or "") or ".png"
        if not re.match(r"^\.[a-z0-9]{2,5}$", ext):
            ext = ".png"

        orig_filename = f"{verification_id}_orig{ext}"
        ela_filename = f"{verification_id}_ela.png" if analysis.get("ela_png_bytes") else None

        if settings.STATELESS_STORAGE:
            original_image_url = self._encode_compact_image_data_url(
                image_bytes, content_type=content_type, max_dim=560, as_png=False
            )
            ela_image_url = (
                self._encode_compact_image_data_url(
                    analysis["ela_png_bytes"], content_type="image/png", max_dim=560, as_png=True
                )
                if analysis.get("ela_png_bytes")
                else None
            )
        else:
            settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            (settings.UPLOADS_DIR / orig_filename).write_bytes(image_bytes)
            if ela_filename:
                (settings.UPLOADS_DIR / ela_filename).write_bytes(analysis["ela_png_bytes"])
            original_image_url = f"/api/uploads/{orig_filename}"
            ela_image_url = f"/api/uploads/{ela_filename}" if ela_filename else None
        analysis["ela_png_bytes"] = None

        anomaly_flagged = bool(analysis["anomaly_flagged"])
        ai_label = str(ai_generation.get("label") or "UNCERTAIN")
        recycled_suspected = bool(reverse_image.get("recycled_media_suspected"))
        feats = analysis["features"]
        strong_ela_tampering = (
            float(feats.get("ela_mean", 0.0)) >= 3.5
            or float(feats.get("high_error_ratio", 0.0)) >= 0.05
        )
        exif_software = str(((analysis.get("metadata") or {}).get("exif") or {}).get("Software") or "").lower()
        editing_software_detected = bool(
            exif_software and any(marker in exif_software for marker in EDITING_SOFTWARE_MARKERS)
        )
        visual_manipulation_suspected = bool(ai_generation.get("manipulation_suspected"))

        # Synthesize honest multimodal image verdict prioritizing strong forensic findings.
        # Clean ELA alone CANNOT verify whether a PNG/photo is real vs AI-generated.
        conf_pct: Optional[float]
        if ai_label == "AI_GENERATED":
            verdict = "FALSE"
            predicted_class = "ai_generated"
            conf_pct = float(ai_generation.get("confidence") or ai_generation.get("ai_probability") or 85.0)
            status_label = "AI-Generated Image Detected"
            summary = "Generative AI signatures or Vision Transformer classification indicate this image is AI-generated rather than a real photograph."
        elif recycled_suspected:
            verdict = "MISLEADING"
            predicted_class = "recycled_out_of_context"
            conf_pct = 82.0
            status_label = "Old / Recycled Media Suspected"
            summary = reverse_image.get("context_mismatch_warning") or (
                "Earlier web or archive appearances suggest this image may be recycled or presented out of context."
            )
        elif ai_label == "LIKELY_REAL" and (editing_software_detected or visual_manipulation_suspected):
            verdict = "MISLEADING"
            predicted_class = "possible_edited_media"
            conf_pct = float(analysis.get("confidence", 72.0))
            status_label = "Edited / Post-Processed Photo Indicators"
            summary = (
                "Image appears to originate from a real photograph, but editing software metadata or visual "
                "manipulation indicators were detected."
            )
        elif ai_label == "LIKELY_REAL" and not strong_ela_tampering:
            verdict = "SUPPORTED"
            predicted_class = "likely_real_photo"
            conf_pct = float(ai_generation.get("real_probability") or analysis.get("confidence", 75.0))
            status_label = "Likely Real Photograph"
            summary = "Deep-learning AI image check indicates a real photograph with no strong tampering or recycled-media match."
        elif strong_ela_tampering:
            verdict = "MISLEADING"
            predicted_class = "possible_edited_media"
            conf_pct = float(analysis.get("confidence", 70.0))
            status_label = "Possible Edited / Manipulated Regions"
            summary = "Strong localized JPEG compression discrepancies were detected across parts of the image."
        elif anomaly_flagged:
            verdict = "UNVERIFIED"
            predicted_class = "anomaly_detected"
            conf_pct = float(analysis.get("confidence", 55.0))
            status_label = "Compression Anomaly • Low Confidence"
            summary = "Mild compression discrepancy detected without conclusive AI or tampering proof."
        else:
            verdict = "UNVERIFIED"
            predicted_class = "inconclusive_ai_check"
            if ai_generation.get("detector_mode") == "metadata_only_fallback":
                conf_pct = None
                status_label = "AI Check Offline • No ELA Anomaly"
            else:
                conf_pct = ai_generation.get("confidence")
                status_label = "Inconclusive • AI Check Borderline"
            summary = (
                "No AI metadata marker or JPEG splicing anomaly was detected, "
                "but AI generation could not be conclusively ruled out."
            )

        conf_norm = round(conf_pct / 100.0, 4) if conf_pct is not None else None

        # Build evidence sources from reverse image matches + fact-check claims
        evidence_raw: List[Dict[str, Any]] = []
        if fact_check_claims:
            evidence_raw.extend(self.fact_check_service.to_evidence_matches(fact_check_claims))
        for wm in reverse_image.get("web_matches") or []:
            evidence_raw.append({
                "source_type": "reverse_image_search",
                "source_label": wm.get("source") or "Reverse Image Search",
                "title": wm.get("title") or "Earlier Web Appearance",
                "subject": "Fact-Check Visual Match" if wm.get("is_fact_check") else "Earlier Visual Appearance",
                "date": wm.get("date") or "Unknown Date",
                "similarity_score": float(wm.get("similarity") or 0.8),
                "snippet": f"Visual match found on {wm.get('domain') or 'web'} ({wm.get('match_type', 'visual_match')}).",
                "url": wm.get("url"),
                "explicit_relationship": "Contradicts Claim" if (wm.get("is_fact_check") or recycled_suspected) else "Related Information",
            })

        analyzed_sources, supporting, contradicting, unverified_cnt = self._build_sources_and_overview(
            evidence_raw, clean_claim or (filename or "")
        )
        if not analyzed_sources and (anomaly_flagged or ai_label == "AI_GENERATED" or recycled_suspected):
            unverified_cnt = max(1, unverified_cnt)

        # Assemble combined forensic explanation
        context_assessment = reverse_image.get("context_mismatch_warning") or (
            f"Earliest detected appearance: {reverse_image['earliest_date']}."
            if reverse_image.get("earliest_date")
            else "No earlier web appearance date confirmed."
        )

        explanation_parts = [analysis["forensic_assessment"]]
        if ai_generation.get("note"):
            explanation_parts.append(f"AI-Generation Check: {ai_generation['note']}")
        if reverse_image.get("context_mismatch_warning"):
            explanation_parts.append(f"Context/Origin Check: {reverse_image['context_mismatch_warning']}")
        explanation_text = " ".join(explanation_parts)

        llm_res = self.llm_synthesizer.analyze_and_synthesize(
            verification_type="image",
            language_code=claim_lang,
            verdict=verdict,
            submitted_summary=clean_claim or (filename or "Uploaded Image"),
            fact_check_claims=fact_check_claims,
            sources=analyzed_sources,
            ai_generation=ai_generation,
            reverse_image=reverse_image,
        )
        if llm_res.get("status") == "ok" and llm_res.get("explanation"):
            explanation_text = llm_res["explanation"]

        features = analysis["features"]
        dimensions = f"{features['width']} x {features['height']} px"
        mode_name = str(analysis.get("mode", "heuristic_baseline"))
        model_label = (
            "ELA + Edge/HSV RandomForest Pipeline"
            if mode_name == "ml_random_forest_extended"
            else ("ELA LogisticRegression Pipeline" if mode_name == "ml_logistic_regression" else "ELA Heuristic Baseline")
        )
        processing_time = round(time.perf_counter() - t_start, 3)

        ai_mode = str(ai_generation.get("detector_mode") or "unknown")
        ai_part = "AI Image API (Active)" if (not ai_generation.get("error") and ai_generation.get("ai_probability") is not None) else "AI Image API (Metadata)"
        rev_part = "Local dHash" if not self.reverse_image_service.is_live_search_configured else (
            "Reverse Search API (Unavailable)" if reverse_image.get("error") else "Reverse Search API + dHash"
        )

        img_pipeline_parts = [f"ELA (Q={features['quality']})", ai_part, rev_part]
        if llm_res.get("status") == "ok":
            img_pipeline_parts.append("AI API (Active)")
        elif llm_res.get("status") == "error":
            img_pipeline_parts.append("AI API (Unavailable)")

        img_api_status = {
            "gemini": {
                "configured": self.llm_synthesizer.is_configured,
                "status": llm_res.get("status"),
                "model": llm_res.get("model_used"),
                "error": llm_res.get("error"),
            },
            "ai_image_detector": {
                "status": "error" if ai_generation.get("error") else ("ok" if ai_generation.get("ai_probability") is not None else "metadata_only"),
                "mode": ai_mode,
                "model": ai_generation.get("model_name"),
                "error": ai_generation.get("error"),
            },
            "reverse_image_search": {
                "configured": self.reverse_image_service.is_live_search_configured,
                "status": reverse_image.get("status"),
                "provider": reverse_image.get("provider"),
                "error": reverse_image.get("error"),
            },
            "google_fact_check": {
                "configured": self.fact_check_service.is_configured,
                "status": fc_res.get("status"),
                "matches": len(fact_check_claims),
                "error": fc_res.get("error"),
            },
        }

        key_insights = list(analysis["detected_anomalies"]) + list(analysis["manipulation_indicators"])
        for sig in ai_generation.get("metadata_signals") or []:
            if sig not in key_insights:
                key_insights.append(sig)
        if reverse_image.get("context_mismatch_warning"):
            key_insights.insert(0, reverse_image["context_mismatch_warning"])

        image_forensics_payload = {
            "filename": filename or "uploaded_image",
            "content_type": content_type or f"image/{fmt_upper.lower()}",
            "claim_text": clean_claim,
            "original_image_url": original_image_url,
            "ela_image_url": ela_image_url,
            "dimensions": dimensions,
            "width": features["width"],
            "height": features["height"],
            "format": features["format"],
            "quality": features["quality"],
            "perceptual_hash": reverse_image.get("perceptual_hash"),
            "metadata": analysis["metadata"],
            "ela_metrics": {
                "ela_mean": features["ela_mean"],
                "ela_std": features["ela_std"],
                "ela_max": features["ela_max"],
                "high_error_ratio": features["high_error_ratio"],
                "edge_mean": features.get("edge_mean"),
                "edge_std": features.get("edge_std"),
                "sat_mean": features.get("sat_mean"),
                "sat_std": features.get("sat_std"),
                "val_std": features.get("val_std"),
            },
            "ai_generation": ai_generation,
            "reverse_image": reverse_image,
            "context_assessment": context_assessment,
            "detected_anomalies": analysis["detected_anomalies"],
            "manipulation_indicators": analysis["manipulation_indicators"],
            "forensic_assessment": analysis["forensic_assessment"],
            "review_badge": status_label,
        }

        report = {
            "success": True,
            "verification_id": verification_id,
            "verification_type": "image",
            "submitted_content": clean_claim or (filename or "Uploaded Image"),
            "result": {
                "verdict": verdict,
                "predicted_class": predicted_class,
                "confidence": conf_norm,
                "confidence_percent": conf_pct,
                "status_label": status_label,
                "summary": summary,
            },
            "language": features["format"],
            "language_code": "img",
            "evidence": {
                "supporting_sources": supporting,
                "contradicting_sources": contradicting,
                "unverified_details": unverified_cnt,
                "sources": analyzed_sources,
            },
            "fact_check_claims": fact_check_claims,
            "key_insights": key_insights,
            "explanation": explanation_text,
            "technical": {
                "model_name": f"{model_label} + AI Image Classifier",
                "predicted_class": predicted_class,
                "confidence": conf_pct,
                "detected_language": f"Image ({features['format']})",
                "processing_time": processing_time,
                "pipeline": " + ".join(img_pipeline_parts),
                "model_loaded": self.image_detector.model is not None or self.ai_image_detector.is_hf_available,
                "corpus_indexed": bool(reverse_image.get("perceptual_hash")),
                "api_status": img_api_status,
            },
            "url_details": None,
            "image_forensics": image_forensics_payload,
            "video_forensics": None,
            "processing_time": processing_time,
            "created_at": created_at,
        }

        if not settings.STATELESS_STORAGE:
            self.db.save_verification(
                verification_id=verification_id,
                verification_type="image",
                title=(clean_claim or filename or "Uploaded Image")[:160],
                submitted_input=(clean_claim or filename or "Uploaded Image")[:255],
                verdict=verdict,
                predicted_class=predicted_class,
                confidence=conf_pct,
                language=features["format"],
                processing_time=processing_time,
                created_at=created_at,
                report=report,
                original_image_file=orig_filename,
                ela_image_file=ela_filename,
            )

            if reverse_image.get("perceptual_hash"):
                self.db.save_media_hash(
                    verification_id=verification_id,
                    perceptual_hash=reverse_image["perceptual_hash"],
                    filename=filename or orig_filename,
                    claim_text=clean_claim,
                    verdict=verdict,
                    created_at=created_at,
                )

        gc.collect()
        return report

    def verify_video(
        self,
        video_bytes: bytes,
        filename: Optional[str],
        content_type: Optional[str],
        claim_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        clean_claim = (claim_text or "").strip() or None
        suffix = Path(filename or "clip.mp4").suffix.lower() or ".mp4"
        duration, keyframes = self.video_extractor.extract_keyframes(video_bytes, suffix=suffix)

        verification_id = uuid.uuid4().hex[:12]
        created_at = _utc_now_iso()
        settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        frame_reports: List[Dict[str, Any]] = []
        ai_probs: List[float] = []
        earliest_dates: List[str] = []
        recycled_suspected = False
        context_warning: Optional[str] = None
        first_frame_file: Optional[str] = None
        evidence_raw: List[Dict[str, Any]] = []

        for idx, (frame_idx, ts, frame_jpg) in enumerate(keyframes):
            frame_filename = f"{verification_id}_frame_{idx}.jpg"
            (settings.UPLOADS_DIR / frame_filename).write_bytes(frame_jpg)
            if first_frame_file is None:
                first_frame_file = frame_filename

            ela_res = self.image_detector.predict(frame_jpg)
            ela_anomaly = "EDITED" in str(ela_res.get("verdict", "")).upper()
            ai_res = self.ai_image_detector.analyze(frame_jpg)
            rev_res = self.reverse_image_service.analyze(
                frame_jpg,
                claim_text=clean_claim,
                exclude_verification_id=verification_id,
            )

            if ai_res.get("ai_probability") is not None:
                ai_probs.append(float(ai_res["ai_probability"]))
            if rev_res.get("earliest_date"):
                earliest_dates.append(str(rev_res["earliest_date"]))
            if rev_res.get("recycled_media_suspected"):
                recycled_suspected = True
                if not context_warning and rev_res.get("context_mismatch_warning"):
                    context_warning = rev_res["context_mismatch_warning"]

            for wm in (rev_res.get("web_matches") or [])[:3]:
                evidence_raw.append({
                    "source_type": "reverse_image_search",
                    "source_label": f"Video Frame #{idx + 1} ({wm.get('source') or 'Reverse Search'})",
                    "title": wm.get("title") or "Matched Video Frame",
                    "subject": "Fact-Check Visual Match" if wm.get("is_fact_check") else "Earlier Video Appearance",
                    "date": wm.get("date") or "Unknown Date",
                    "similarity_score": float(wm.get("similarity") or 0.8),
                    "snippet": f"Frame at {ts}s matched on {wm.get('domain') or 'web'}.",
                    "url": wm.get("url"),
                    "explicit_relationship": "Contradicts Claim" if (wm.get("is_fact_check") or recycled_suspected) else "Related Information",
                })

            frame_reports.append({
                "frame_index": frame_idx,
                "timestamp_seconds": ts,
                "frame_image_url": f"/api/uploads/{frame_filename}",
                "ai_generation": ai_res,
                "reverse_image": rev_res,
                "ela_anomaly": ela_anomaly,
            })

        claim_lang = detect_language(clean_claim) if clean_claim else "en"
        if clean_claim:
            fc_res = self.fact_check_service.search_claims_with_status(
                clean_claim, language=claim_lang, max_results=3
            )
            fact_check_claims: List[Dict[str, Any]] = fc_res.get("claims") or []
            evidence_raw = self.fact_check_service.to_evidence_matches(fact_check_claims) + evidence_raw
        else:
            fc_res = {
                "status": "skipped" if self.fact_check_service.is_configured else "not_configured",
                "claims": [],
                "error": None,
            }
            fact_check_claims = []

        analyzed_sources, supporting, contradicting, unverified_cnt = self._build_sources_and_overview(
            evidence_raw, clean_claim or (filename or "")
        )

        agg_ai_prob = round(sum(ai_probs) / len(ai_probs), 2) if ai_probs else None
        earliest_date = sorted(earliest_dates)[0] if earliest_dates else None

        if agg_ai_prob is not None and agg_ai_prob >= 65.0:
            verdict = "FALSE"
            predicted_class = "ai_generated_video"
            conf_pct = agg_ai_prob
            status_label = "AI-Generated Video Suspected"
            summary = f"Extracted video key-frames show high AI-generation probability ({agg_ai_prob}%)."
        elif recycled_suspected:
            verdict = "MISLEADING"
            predicted_class = "recycled_old_video"
            conf_pct = 82.0
            status_label = "Old / Recycled Video Suspected"
            summary = context_warning or "Key-frames match earlier web appearances, indicating an older/recycled video."
        else:
            verdict = "INCONCLUSIVE"
            predicted_class = "video_keyframes_checked"
            conf_pct = 55.0
            status_label = "Key-Frames Inspected"
            summary = f"Analyzed {len(frame_reports)} key-frame(s); no conclusive AI-generation or earlier recycled match flagged."

        conf_norm = round(conf_pct / 100.0, 4)
        processing_time = round(time.perf_counter() - t_start, 3)

        forensic_assessment = (
            f"Extracted and analyzed {len(frame_reports)} key-frame(s)"
            + (f" from {duration}s clip." if duration else ".")
            + (f" Earliest detected web appearance: {earliest_date}." if earliest_date else "")
        )

        video_payload = {
            "filename": filename or "uploaded_video.mp4",
            "content_type": content_type or "video/mp4",
            "duration_seconds": duration,
            "frame_count_analyzed": len(frame_reports),
            "claim_text": clean_claim,
            "aggregated_ai_probability": agg_ai_prob,
            "earliest_web_date": earliest_date,
            "recycled_media_suspected": recycled_suspected,
            "context_mismatch_warning": context_warning,
            "frames": frame_reports,
            "forensic_assessment": forensic_assessment,
            "review_badge": status_label,
        }

        explanation_text = summary
        llm_res = self.llm_synthesizer.analyze_and_synthesize(
            verification_type="video",
            language_code=claim_lang,
            verdict=verdict,
            submitted_summary=clean_claim or (filename or "Uploaded Video"),
            fact_check_claims=fact_check_claims,
            sources=analyzed_sources,
            ai_generation={"label": "AI_GENERATED" if (agg_ai_prob and agg_ai_prob >= 65.0) else "UNCERTAIN", "ai_probability": agg_ai_prob, "detector_mode": "video_keyframes"},
            reverse_image={"status": "matches_found" if recycled_suspected else "no_matches", "earliest_date": earliest_date, "recycled_media_suspected": recycled_suspected, "context_mismatch_warning": context_warning},
        )
        if llm_res.get("status") == "ok" and llm_res.get("explanation"):
            explanation_text = llm_res["explanation"]

        vid_api_status = {
            "gemini": {
                "configured": self.llm_synthesizer.is_configured,
                "status": llm_res.get("status"),
                "model": llm_res.get("model_used"),
                "error": llm_res.get("error"),
            },
            "google_fact_check": {
                "configured": self.fact_check_service.is_configured,
                "status": fc_res.get("status"),
                "matches": len(fact_check_claims),
                "error": fc_res.get("error"),
            },
        }

        report = {
            "success": True,
            "verification_id": verification_id,
            "verification_type": "video",
            "submitted_content": clean_claim or (filename or "Uploaded Video"),
            "result": {
                "verdict": verdict,
                "predicted_class": predicted_class,
                "confidence": conf_norm,
                "confidence_percent": conf_pct,
                "status_label": status_label,
                "summary": summary,
            },
            "language": "VIDEO",
            "language_code": "vid",
            "evidence": {
                "supporting_sources": supporting,
                "contradicting_sources": contradicting,
                "unverified_details": max(1, unverified_cnt) if not analyzed_sources else unverified_cnt,
                "sources": analyzed_sources,
            },
            "fact_check_claims": fact_check_claims,
            "key_insights": [forensic_assessment] + ([context_warning] if context_warning else []),
            "explanation": explanation_text,
            "technical": {
                "model_name": "OpenCV Key-Frame Forensics + AI/Reverse Image Pipeline",
                "predicted_class": predicted_class,
                "confidence": conf_pct,
                "detected_language": "Video",
                "processing_time": processing_time,
                "pipeline": f"Key-Frame Extraction ({len(frame_reports)} frames) + AI Inspector + {self.reverse_image_service.is_live_search_configured and 'Live' or 'Local'} Reverse Search" + (f" + Gemini ({llm_res.get('model_used')})" if llm_res.get("status") == "ok" else (f" + Gemini (Failed: {llm_res.get('error')})" if llm_res.get("status") == "error" else "")),
                "model_loaded": self.video_extractor.is_available,
                "corpus_indexed": True,
                "api_status": vid_api_status,
            },
            "url_details": None,
            "image_forensics": None,
            "video_forensics": video_payload,
            "processing_time": processing_time,
            "created_at": created_at,
        }

        self.db.save_verification(
            verification_id=verification_id,
            verification_type="video",
            title=(clean_claim or filename or "Uploaded Video")[:160],
            submitted_input=(clean_claim or filename or "Uploaded Video")[:255],
            verdict=verdict,
            predicted_class=predicted_class,
            confidence=conf_pct,
            language="VIDEO",
            processing_time=processing_time,
            created_at=created_at,
            report=report,
            original_image_file=first_frame_file,
        )

        return report

    def delete_verification_and_files(self, verification_id: str) -> bool:
        deleted, files = self.db.delete_verification(verification_id)
        if not deleted:
            return False
        for fname in files:
            safe_name = Path(fname).name
            fpath = settings.UPLOADS_DIR / safe_name
            try:
                if fpath.is_file():
                    fpath.unlink()
            except Exception:
                pass
        # Also remove any extracted video keyframe files for this verification
        for extra in settings.UPLOADS_DIR.glob(f"{Path(verification_id).name}_frame_*.jpg"):
            try:
                if extra.is_file():
                    extra.unlink()
            except Exception:
                pass
        return True

    def clear_history_and_files(self) -> None:
        files = self.db.clear_all()
        for fname in files:
            safe_name = Path(fname).name
            fpath = settings.UPLOADS_DIR / safe_name
            try:
                if fpath.is_file():
                    fpath.unlink()
            except Exception:
                pass
        for extra in settings.UPLOADS_DIR.glob("*_frame_*.jpg"):
            try:
                if extra.is_file():
                    extra.unlink()
            except Exception:
                pass
