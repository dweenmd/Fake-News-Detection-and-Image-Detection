from typing import Any, Dict, List, Optional
import requests

from app.core.config import settings
from app.services.retriever import extract_search_terms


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

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search_claims(
        self,
        text: str,
        language: Optional[str] = None,
        max_results: int = 4,
        timeout: int = 8,
    ) -> List[Dict[str, Any]]:
        """
        Searches Google Fact Check Tools API for matching ClaimReview records.
        Returns an empty list gracefully when no API key is configured.
        """
        if not self.api_key or not text or not text.strip():
            return []

        query = extract_search_terms(text, max_words=12)
        if not query:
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
                        return results
            return results
        except Exception as exc:
            print(f"[FactCheckService] Google Fact Check API notice: {exc}")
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
