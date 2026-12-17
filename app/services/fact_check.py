import re
import threading
from typing import Any, Dict, List, Optional
import requests

from app.core.config import settings
from app.services.retriever import extract_search_terms


def _sanitize_error(exc: Exception) -> str:
    msg = str(exc)
    msg = re.sub(r"([?&](?:key|api_key|token)=)[^&\s]+", r"\1***", msg, flags=re.IGNORECASE)
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, requests.Timeout):
        return "Request timed out"
    return msg[:140] or type(exc).__name__


FALSE_RATING_TOKENS = (
    "false", "fake", "altered", "manipulated", "miscaptioned", "misleading",
    "out of context", "hoax", "rumor", "fabricated", "satire", "pants on fire",
    "mostly false", "partly false", "distorted", "old photo", "old video", "ai-generated",
    "মিথ্যা", "ভুয়া", "ভুয়া", "গুজব", "বিভ্রান্তিকর", "পুরনো", "বিকৃত", "এডিটেড", "সাজানো",
)

TRUE_RATING_TOKENS = (
    "true", "correct", "authentic", "accurate", "verified", "সত্য", "সঠিক",
)


def classify_fact_check_rating(rating: str) -> str:
    """Maps publisher fact-check textual ratings to VeriFact evidence relationships."""
    r = (rating or "").lower().strip()
    if any(tok in r for tok in FALSE_RATING_TOKENS):
        return "Contradicts Claim"
    if any(tok in r for tok in TRUE_RATING_TOKENS):
        return "Supports Claim"
    return "Related Information"


class FactCheckService:
    """
    Integrates Google Fact Check Tools API (ClaimReview schema) to retrieve verified
    fact-checks from organizations like Rumor Scanner, Dismislab, FactWatch, AFP,
    BoomBD, Reuters, Snopes, and PolitiFact in both Bangla and English.
    """

    ENDPOINT = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = settings.GOOGLE_FACTCHECK_API_KEY if api_key is None else api_key
        self._tls = threading.local()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search_claims_with_status(
        self,
        text: str,
        language: Optional[str] = None,
        max_results: int = 4,
        timeout: int = 7,
    ) -> Dict[str, Any]:
        """
        Searches Google Fact Check Tools API and returns both matched claims and
        explicit runtime status ('ok', 'no_matches', 'not_configured', 'error').
        Delegates through search_claims() so callers/mocks overriding search_claims work seamlessly.
        """
        self._tls.last_result = None
        claims = self.search_claims(
            text=text,
            language=language,
            max_results=max_results,
            timeout=timeout,
        )
        recorded = getattr(self._tls, "last_result", None)
        if claims:
            if recorded and recorded.get("status") == "ok":
                return recorded
            return {"status": "ok", "claims": claims, "error": None, "query": extract_search_terms(text or "", max_words=12)}
        if recorded is not None:
            return recorded
        return {
            "status": "not_configured" if not self.api_key else "no_matches",
            "claims": [],
            "error": None,
            "query": "",
        }

    def search_claims(
        self,
        text: str,
        language: Optional[str] = None,
        max_results: int = 4,
        timeout: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Searches Google Fact Check Tools API for matching ClaimReview records.
        Returns an empty list gracefully when no API key is configured.
        """
        if not self.api_key:
            self._tls.last_result = {"status": "not_configured", "claims": [], "error": None, "query": ""}
            return []
        if not text or not text.strip():
            self._tls.last_result = {"status": "no_matches", "claims": [], "error": None, "query": ""}
            return []

        query = extract_search_terms(text, max_words=12)
        if not query:
            self._tls.last_result = {"status": "no_matches", "claims": [], "error": None, "query": ""}
            return []

        params: Dict[str, Any] = {
            "key": self.api_key,
            "query": query,
            "pageSize": max(1, min(10, int(max_results))),
        }
        if language in ("en", "bn"):
            params["languageCode"] = language

        try:
            resp = requests.get(self.ENDPOINT, params=params, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            claims = data.get("claims") or []

            results: List[Dict[str, Any]] = []
            seen_urls = set()
            for claim in claims:
                claim_text = str(claim.get("text") or "").strip()
                claimant = claim.get("claimant")
                reviews = claim.get("claimReview") or []
                for rev in reviews:
                    url = rev.get("url")
                    if url and url in seen_urls:
                        continue
                    if url:
                        seen_urls.add(url)
                    pub = rev.get("publisher") or {}
                    publisher_name = str(pub.get("name") or pub.get("site") or "Fact-Check Publisher").strip()
                    rating = str(rev.get("textualRating") or "Reviewed").strip()
                    review_date = str(rev.get("reviewDate") or "")[:10] or None
                    lang_code = rev.get("languageCode")
                    results.append({
                        "claim_text": claim_text or str(rev.get("title") or "Matched Fact-Check Claim"),
                        "claimant": str(claimant).strip() if claimant else None,
                        "publisher": publisher_name,
                        "rating": rating,
                        "url": url,
                        "review_date": review_date,
                        "language": lang_code,
                    })
                    if len(results) >= max_results:
                        self._tls.last_result = {"status": "ok", "claims": results, "error": None, "query": query}
                        return results
            self._tls.last_result = {
                "status": "ok" if results else "no_matches",
                "claims": results,
                "error": None,
                "query": query,
            }
            return results
        except Exception as exc:
            err = _sanitize_error(exc)
            print(f"[FactCheckService] Google Fact Check API notice: {err}")
            self._tls.last_result = {"status": "error", "claims": [], "error": err, "query": query}
            return []

    @staticmethod
    def to_evidence_matches(claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Converts FactCheckClaimItem dicts into raw retrieval match dicts for EvidenceOverview."""
        converted: List[Dict[str, Any]] = []
        for item in claims:
            rating = item.get("rating", "Reviewed")
            relationship = classify_fact_check_rating(rating)
            converted.append({
                "source_type": "fact_check_api",
                "source_label": f"Fact-Check ({item.get('publisher', 'Verified')})",
                "title": f"[{rating}] {item.get('claim_text', 'Fact-Check Report')}",
                "subject": f"Fact-Check • {rating}",
                "date": item.get("review_date") or "Fact-Check Archive",
                "similarity_score": 0.88 if relationship == "Contradicts Claim" else 0.80,
                "snippet": f"Rated '{rating}' by {item.get('publisher', 'Fact-Checker')}. Claim: {item.get('claim_text', '')[:240]}",
                "url": item.get("url"),
                "explicit_relationship": relationship,
            })
        return converted
