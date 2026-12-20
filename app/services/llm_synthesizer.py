import json
import re
from typing import Any, Dict, List, Optional
import requests

from app.core.config import settings


def _sanitize_gemini_error(exc: Exception) -> str:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        if code == 429:
            return "HTTP 429 (Quota)"
        if code == 503:
            return "HTTP 503 (Busy)"
        if code == 403:
            return "HTTP 403 (Forbidden)"
        return f"HTTP {code}"
    if isinstance(exc, requests.Timeout):
        return "Timed out"
    msg = re.sub(r"([?&]key=)[^&\s]+", r"\1***", str(exc), flags=re.IGNORECASE)
    return msg[:60] or type(exc).__name__


class LLMSynthesizerService:
    """
    Optional Gemini-powered evidence analyst and synthesizer.
    1. Evaluates retrieved evidence vs. submitted claim (evidence stance + suggested verdict).
    2. Generates concise, strictly grounded explanations in Bangla or English.
    3. Tracks explicit runtime status ('ok', 'error', 'not_configured') without leaking keys.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.api_key = settings.GEMINI_API_KEY if api_key is None else api_key
        self.model_name = model_name or settings.GEMINI_MODEL
        self._unavailable_models: set = set()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _candidate_models(self) -> List[str]:
        candidates: List[str] = []
        for m in (
            self.model_name,
            "gemini-3.1-flash-lite",
            "gemini-3.1-flash-lite-preview",
            "gemini-3-flash-preview",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-flash-latest",
        ):
            if m and m not in candidates and m not in self._unavailable_models:
                candidates.append(m)
        return candidates or [self.model_name or "gemini-3.1-flash-lite"]

    @staticmethod
    def _parse_json_response(raw_text: str) -> Optional[Dict[str, Any]]:
        if not raw_text:
            return None
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def analyze_and_synthesize(
        self,
        verification_type: str,
        language_code: str,
        verdict: str,
        submitted_summary: str,
        fact_check_claims: Optional[List[Dict[str, Any]]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        ai_generation: Optional[Dict[str, Any]] = None,
        reverse_image: Optional[Dict[str, Any]] = None,
        ml_prediction: Optional[str] = None,
        ml_confidence: Optional[float] = None,
        timeout: int = 12,
    ) -> Dict[str, Any]:
        if not self.api_key:
            return {
                "status": "not_configured",
                "model_used": None,
                "error": None,
                "evidence_stance": None,
                "suggested_verdict": None,
                "confidence_percent": None,
                "explanation": None,
            }

        target_lang = "Bangla (বাংলা)" if language_code == "bn" else "English"
        fc_lines = [
            f"- {c.get('publisher')}: rated '{c.get('rating')}' ({c.get('review_date') or 'date n/a'}) — {c.get('claim_text', '')[:140]}"
            for c in (fact_check_claims or [])[:4]
        ]
        src_lines = [
            f"- {s.get('publisher')} [{s.get('relationship')}]: {s.get('title', '')[:140]} ({s.get('date') or 'n/a'})"
            + (f" — {str(s.get('snippet') or '')[:160]}" if s.get("snippet") else "")
            for s in (sources or [])[:6]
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

        ml_line = (
            f"Local Stylometric ML Lean: {ml_prediction} ({ml_confidence}%)"
            if ml_prediction
            else "Local Stylometric ML Lean: N/A"
        )

        prompt = (
            f"You are VeriFact AI, a strict, neutral fact-checking analyst.\n"
            f"Read the ENTIRE submitted claim/content carefully—do NOT focus only on the opening line or rhetorical hook.\n"
            f"Evaluate ONLY the evidence listed below against ALL core factual claims in the submitted text. "
            f"If retrieved sources only match a peripheral phrase or one minor detail while the main factual claims are "
            f"unverified or contradicted, set evidence_stance to MIXED or INSUFFICIENT (never SUPPORTS), and explain "
            f"which main claims are supported vs. unsupported/contradicted. "
            f"Never invent dates, URLs, or external facts not listed.\n\n"
            f"Return ONLY valid JSON with keys:\n"
            f'{{"evidence_stance": "SUPPORTS|CONTRADICTS|MIXED|INSUFFICIENT", '
            f'"suggested_verdict": "SUPPORTED|FALSE|MISLEADING|UNVERIFIED", '
            f'"confidence_percent": <number 0-100>, '
            f'"explanation": "<2-4 concise sentences in {target_lang} grounded ONLY in the evidence below; '
            f'for multi-claim posts, explicitly state which sub-claims are corroborated by sources vs. unverified or contradicted>"}}\n\n'
            f"Type: {verification_type}\n"
            f"Preliminary System Verdict: {verdict}\n"
            f"{ml_line}\n"
            f"Submitted Claim / Content:\n{submitted_summary[:1800]}\n"
            f"Fact-Check Matches:\n{chr(10).join(fc_lines) if fc_lines else '- None'}\n"
            f"Web/Archive Sources:\n{chr(10).join(src_lines) if src_lines else '- None'}\n"
            f"Media Forensics:\n{chr(10).join(media_lines) if media_lines else '- N/A'}\n"
        )

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.15,
                "maxOutputTokens": 520,
                "responseMimeType": "application/json",
            },
        }

        last_error: Optional[str] = None
        for model_id in self._candidate_models():
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_id}:generateContent?key={self.api_key}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=timeout)
                if resp.status_code == 404:
                    self._unavailable_models.add(model_id)
                    last_error = f"HTTP 404 ({model_id})"
                    continue
                if resp.status_code in (429, 503):
                    last_error = f"HTTP {resp.status_code} (Busy)"
                    continue
                if resp.status_code == 400 and "responseMimeType" in resp.text:
                    # Fallback if older model endpoint rejects responseMimeType
                    payload_plain = {
                        "contents": payload["contents"],
                        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 520},
                    }
                    resp = requests.post(url, json=payload_plain, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    block_reason = str((data.get("promptFeedback") or {}).get("blockReason") or "empty candidates")
                    last_error = f"Blocked/empty response ({block_reason})"
                    break

                parts = (candidates[0].get("content") or {}).get("parts") or []
                raw_text = " ".join(str(p.get("text", "")).strip() for p in parts if p.get("text")).strip()
                if not raw_text:
                    last_error = "Empty model output"
                    break

                self.model_name = model_id
                parsed = self._parse_json_response(raw_text)
                if parsed:
                    stance = str(parsed.get("evidence_stance") or "").upper().strip()
                    if stance not in {"SUPPORTS", "CONTRADICTS", "MIXED", "INSUFFICIENT"}:
                        stance = None
                    sug_verdict = str(parsed.get("suggested_verdict") or "").upper().strip()
                    if sug_verdict not in {"SUPPORTED", "FALSE", "MISLEADING", "UNVERIFIED"}:
                        sug_verdict = None
                    conf_val = None
                    try:
                        if parsed.get("confidence_percent") is not None:
                            conf_val = round(max(0.0, min(100.0, float(parsed["confidence_percent"]))), 1)
                    except (TypeError, ValueError):
                        conf_val = None
                    expl = str(parsed.get("explanation") or "").strip() or None
                    return {
                        "status": "ok",
                        "model_used": model_id,
                        "error": None,
                        "evidence_stance": stance,
                        "suggested_verdict": sug_verdict,
                        "confidence_percent": conf_val,
                        "explanation": expl,
                    }

                return {
                    "status": "ok",
                    "model_used": model_id,
                    "error": None,
                    "evidence_stance": None,
                    "suggested_verdict": None,
                    "confidence_percent": None,
                    "explanation": raw_text,
                }
            except requests.Timeout as exc:
                last_error = _sanitize_gemini_error(exc)
                continue
            except Exception as exc:
                last_error = _sanitize_gemini_error(exc)
                # Do not burn latency retrying other models on auth or hard client errors
                break

        if last_error:
            print(f"[LLMSynthesizerService] Gemini synthesis notice: {last_error}")
        return {
            "status": "error",
            "model_used": None,
            "error": last_error or "Unknown Gemini error",
            "evidence_stance": None,
            "suggested_verdict": None,
            "confidence_percent": None,
            "explanation": None,
        }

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
        timeout: int = 8,
    ) -> Optional[str]:
        res = self.analyze_and_synthesize(
            verification_type=verification_type,
            language_code=language_code,
            verdict=verdict,
            submitted_summary=submitted_summary,
            fact_check_claims=fact_check_claims,
            sources=sources,
            ai_generation=ai_generation,
            reverse_image=reverse_image,
            timeout=timeout,
        )
        return res.get("explanation")
