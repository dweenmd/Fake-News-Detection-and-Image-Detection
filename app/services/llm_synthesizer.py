from typing import Any, Dict, List, Optional
import requests

from app.core.config import settings


class LLMSynthesizerService:
    """
    Optional Gemini-powered evidence synthesizer that generates concise, strictly grounded
    fact-check explanations in Bangla or English from all collected verification signals.
    Returns None gracefully when GEMINI_API_KEY is not configured.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.api_key = settings.GEMINI_API_KEY if api_key is None else api_key
        self.model_name = model_name or settings.GEMINI_MODEL

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def synthesize_explanation(
        self,
        verification_type: str,
        language_code: str,
        verdict: str,
        submitted_summary: str,
        fact_check_claims: Optional[List[Dict[str, Any]]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        ai_generation: Optional[Dict[str, Any]] = None,
        reverse_image: Optional[Dict[str, Any]] = None,
        timeout: int = 12,
    ) -> Optional[str]:
        if not self.api_key:
            return None

        target_lang = "Bangla (বাংলা)" if language_code == "bn" else "English"
        fc_lines = [
            f"- {c.get('publisher')}: rated '{c.get('rating')}' ({c.get('review_date') or 'date n/a'}) — {c.get('claim_text', '')[:140]}"
            for c in (fact_check_claims or [])[:4]
        ]
        src_lines = [
            f"- {s.get('publisher')} [{s.get('relationship')}]: {s.get('title', '')[:120]} ({s.get('date') or 'n/a'})"
            for s in (sources or [])[:4]
        ]

        media_lines: List[str] = []
        if ai_generation:
            media_lines.append(
                f"- AI Image Detector: label={ai_generation.get('label')}, "
                f"ai_prob={ai_generation.get('ai_probability')}, mode={ai_generation.get('detector_mode')}"
            )
        if reverse_image:
            media_lines.append(
                f"- Reverse Image Search: status={reverse_image.get('status')}, "
                f"earliest_date={reverse_image.get('earliest_date')}, "
                f"recycled_suspected={reverse_image.get('recycled_media_suspected')}, "
                f"warning={reverse_image.get('context_mismatch_warning')}"
            )

        prompt = (
            f"You are VeriFact AI, a strict, neutral fact-checking analyst.\n"
            f"Write a concise 2-3 sentence verification explanation in {target_lang} grounded ONLY in the evidence below. "
            f"Never invent dates, URLs, or facts not listed.\n\n"
            f"Type: {verification_type}\n"
            f"System Verdict: {verdict}\n"
            f"Input Summary: {submitted_summary[:300]}\n"
            f"Fact-Check Matches:\n{chr(10).join(fc_lines) if fc_lines else '- None'}\n"
            f"Web/Archive Sources:\n{chr(10).join(src_lines) if src_lines else '- None'}\n"
            f"Media Forensics:\n{chr(10).join(media_lines) if media_lines else '- N/A'}\n"
        )

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 260},
        }

        candidate_models: List[str] = []
        for m in (self.model_name, "gemini-flash-latest", "gemini-2.0-flash", "gemini-2.5-flash"):
            if m and m not in candidate_models:
                candidate_models.append(m)

        last_exc: Optional[Exception] = None
        for model_id in candidate_models:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_id}:generateContent?key={self.api_key}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=timeout)
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    return None
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = " ".join(str(p.get("text", "")).strip() for p in parts if p.get("text")).strip()
                if text:
                    self.model_name = model_id
                    return text
            except Exception as exc:
                last_exc = exc

        if last_exc is not None:
            print(f"[LLMSynthesizerService] Gemini synthesis notice: {last_exc}")
        return None
