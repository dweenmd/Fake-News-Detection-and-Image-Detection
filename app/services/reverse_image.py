import base64
from datetime import datetime, timezone
from io import BytesIO
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from app.core.config import settings
from app.services.database import VerificationDatabase

try:
    import numpy as np
    from PIL import Image
    IMAGING_AVAILABLE = True
except ImportError:
    np = None
    Image = None
    IMAGING_AVAILABLE = False


FACT_CHECK_DOMAINS = (
    "rumorscanner.com",
    "dismislab.com",
    "fact-watch.org",
    "boombd.com",
    "boomlive.in",
    "factcheck.afp.com",
    "snopes.com",
    "politifact.com",
    "altnews.in",
    "fullfact.org",
    "factcheck.org",
    "checkyourfact.com",
    "vishvasnews.com",
    "newschecker.in",
    "misbar.com",
    "leadstories.com",
)

RECENCY_CLAIM_MARKERS = (
    "today", "breaking", "just now", "happening now", "right now", "yesterday", "latest", "recent",
    "আজ", "আজকের", "এইমাত্র", "বর্তমান", "এখন", "সর্বশেষ", "গতকাল", "নতুন", "সাম্প্রতিক",
)

DATE_PATTERN_ISO = re.compile(r"\b(20[0-2]\d)[-/](0?[1-9]|1[0-2])(?:[-/](0?[1-9]|[12]\d|3[01]))?\b")
YEAR_PATTERN = re.compile(r"\b(20[0-2]\d)\b")


def compute_dhash(image_bytes: bytes, hash_size: int = 8) -> Optional[str]:
    """
    Computes a 64-bit perceptual difference hash (dHash) using Pillow + NumPy.
    Robust to resizing, JPEG re-compression, and minor brightness/color adjustments.
    """
    if not IMAGING_AVAILABLE:
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.int16)
        diff = pixels[:, 1:] > pixels[:, :-1]
        bits = 0
        for val in diff.flatten():
            bits = (bits << 1) | int(bool(val))
        return f"{bits:0{hash_size * hash_size // 4}x}"
    except Exception:
        return None


def extract_domain(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return None


def is_fact_check_url(url: Optional[str], title: str = "") -> bool:
    domain = extract_domain(url) or ""
    if any(fc in domain for fc in FACT_CHECK_DOMAINS):
        return True
    lower = f"{url or ''} {title}".lower()
    return any(tok in lower for tok in ("fact-check", "factcheck", "fact check", "ফ্যাক্টচেক", "ফ্যাক্ট চেক", "গুজব"))


def extract_date_hint(*texts: Optional[str]) -> Optional[str]:
    """Extracts the earliest plausible publication date (YYYY-MM-DD or YYYY-MM or YYYY) from URL/title."""
    current_year = datetime.now(timezone.utc).year
    candidates: List[str] = []
    for text in texts:
        if not text:
            continue
        for m in DATE_PATTERN_ISO.finditer(text):
            year = int(m.group(1))
            if 2005 <= year <= current_year:
                month = int(m.group(2))
                day = int(m.group(3)) if m.group(3) else 1
                candidates.append(f"{year:04d}-{month:02d}-{day:02d}")
        if not candidates:
            for m in YEAR_PATTERN.finditer(text):
                year = int(m.group(1))
                if 2005 <= year <= current_year - 1:
                    candidates.append(f"{year:04d}-01-01")
    if not candidates:
        return None
    return sorted(candidates)[0]


class ReverseImageService:
    """
    Detects recycled / out-of-context images using:
    1. Local Perceptual Hash (dHash) memory in SQLite (works 100% offline).
    2. Live Reverse Image Search via Google Cloud Vision Web Detection API (direct binary upload)
       and/or SerpAPI Google Lens (when API keys are configured in .env).
    """

    def __init__(
        self,
        db: Optional[VerificationDatabase] = None,
        google_vision_api_key: Optional[str] = None,
        serpapi_key: Optional[str] = None,
    ):
        self.db = db
        self.google_vision_api_key = (
            settings.GOOGLE_VISION_API_KEY if google_vision_api_key is None else google_vision_api_key
        )
        self.serpapi_key = settings.SERPAPI_KEY if serpapi_key is None else serpapi_key
        self._last_errors: List[str] = []

    @staticmethod
    def _sanitize_error(exc: Exception) -> str:
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            return f"HTTP {exc.response.status_code}"
        if isinstance(exc, requests.Timeout):
            return "Request timed out"
        msg = re.sub(r"([?&](?:key|api_key|token)=)[^&\s]+", r"\1***", str(exc), flags=re.IGNORECASE)
        return msg[:120] or type(exc).__name__

    @property
    def is_live_search_configured(self) -> bool:
        return bool(self.google_vision_api_key or self.serpapi_key)

    def _query_google_vision_web_detection(self, image_bytes: bytes, timeout: int = 12) -> List[Dict[str, Any]]:
        if not self.google_vision_api_key:
            return []
        endpoint = f"https://vision.googleapis.com/v1/images:annotate?key={self.google_vision_api_key}"
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "requests": [
                {
                    "image": {"content": b64},
                    "features": [{"type": "WEB_DETECTION", "maxResults": 10}],
                }
            ]
        }
        try:
            resp = requests.post(endpoint, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            responses = data.get("responses") or []
            if not responses:
                return []
            web = responses[0].get("webDetection") or {}
            pages = web.get("pagesWithMatchingImages") or []

            matches: List[Dict[str, Any]] = []
            seen_urls = set()
            for page in pages[:8]:
                url = page.get("url")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                title = str(page.get("pageTitle") or extract_domain(url) or "Matched Web Page").strip()
                # Strip simple HTML bold tags that Vision API sometimes includes
                title = re.sub(r"<[^>]+>", "", title)
                date_hint = extract_date_hint(url, title)
                has_full = bool(page.get("fullMatchingImages"))
                matches.append({
                    "title": title,
                    "url": url,
                    "domain": extract_domain(url),
                    "date": date_hint,
                    "source": "Google Vision Web Detection",
                    "is_fact_check": is_fact_check_url(url, title),
                    "match_type": "exact_match" if has_full else "partial_visual_match",
                    "similarity": 0.95 if has_full else 0.78,
                })
            return matches
        except Exception as exc:
            err = self._sanitize_error(exc)
            self._last_errors.append(f"Google Vision: {err}")
            print(f"[ReverseImageService] Google Vision Web Detection notice: {err}")
            return []

    def _query_serpapi_lens(self, image_url: Optional[str] = None, timeout: int = 12) -> List[Dict[str, Any]]:
        if not self.serpapi_key or not image_url:
            return []
        try:
            params = {
                "engine": "google_lens",
                "url": image_url,
                "api_key": self.serpapi_key,
            }
            resp = requests.get("https://serpapi.com/search.json", params=params, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            visual_matches = data.get("visual_matches") or []
            matches: List[Dict[str, Any]] = []
            seen = set()
            for item in visual_matches[:8]:
                link = item.get("link")
                if not link or link in seen:
                    continue
                seen.add(link)
                title = str(item.get("title") or item.get("source") or "Visual Match").strip()
                date_hint = extract_date_hint(link, title, item.get("date"))
                matches.append({
                    "title": title,
                    "url": link,
                    "domain": extract_domain(link),
                    "date": date_hint,
                    "source": "SerpAPI Google Lens",
                    "is_fact_check": is_fact_check_url(link, title),
                    "match_type": "visual_match",
                    "similarity": 0.85,
                })
            return matches
        except Exception as exc:
            err = self._sanitize_error(exc)
            self._last_errors.append(f"SerpAPI Lens: {err}")
            print(f"[ReverseImageService] SerpAPI Lens notice: {err}")
            return []

    def analyze(
        self,
        image_bytes: bytes,
        claim_text: Optional[str] = None,
        public_image_url: Optional[str] = None,
        exclude_verification_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Runs local perceptual-hash lookup + configured live reverse image search
        to detect earlier appearances and out-of-context / recycled media.
        """
        phash = compute_dhash(image_bytes)
        local_dups: List[Dict[str, Any]] = []
        if self.db is not None and phash:
            local_dups = self.db.find_similar_media_hashes(
                perceptual_hash=phash,
                max_distance=settings.PHASH_HAMMING_THRESHOLD,
                exclude_verification_id=exclude_verification_id,
            )

        web_matches: List[Dict[str, Any]] = []
        providers: List[str] = ["Local Perceptual Hash (dHash)"]
        self._last_errors = []

        if self.google_vision_api_key:
            providers.append("Google Vision Web Detection")
            web_matches.extend(self._query_google_vision_web_detection(image_bytes))
        if self.serpapi_key and public_image_url:
            providers.append("SerpAPI Google Lens")
            web_matches.extend(self._query_serpapi_lens(public_image_url))

        api_error = "; ".join(self._last_errors) if self._last_errors else None

        # Determine earliest known appearance date across web & local records
        candidate_dates: List[str] = []
        for m in web_matches:
            if m.get("date"):
                candidate_dates.append(str(m["date"])[:10])
        for dup in local_dups:
            if dup.get("created_at"):
                candidate_dates.append(str(dup["created_at"])[:10])

        earliest_date = sorted(candidate_dates)[0] if candidate_dates else None

        # Evaluate recycled / out-of-context suspicion
        fact_check_hits = [m for m in web_matches if m.get("is_fact_check")]
        recycled_suspected = False
        warning: Optional[str] = None

        claim_lower = (claim_text or "").lower()
        claims_recent = any(marker in claim_lower for marker in RECENCY_CLAIM_MARKERS)

        if fact_check_hits:
            recycled_suspected = True
            fc_domains = ", ".join(sorted({m["domain"] for m in fact_check_hits if m.get("domain")})) or "fact-checkers"
            warning = (
                f"This image matches existing fact-check coverage ({fc_domains}). "
                "It is likely recycled, miscaptioned, or previously debunked."
            )
        elif earliest_date:
            try:
                earliest_dt = datetime.strptime(earliest_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                age_days = (datetime.now(timezone.utc) - earliest_dt).days
                if age_days >= 180 or (claims_recent and age_days >= 30):
                    recycled_suspected = True
                    warning = (
                        f"Earlier appearance detected from {earliest_date} ({age_days} days ago). "
                        "This image may be old/recycled media presented out of context."
                    )
            except ValueError:
                pass

        if not recycled_suspected and local_dups:
            first_dup = local_dups[0]
            prior_verdict = str(first_dup.get("verdict") or "").upper()
            prior_claim = str(first_dup.get("claim_text") or "").strip().lower()
            curr_claim = (claim_text or "").strip().lower()

            has_adverse_prior = any(
                str(d.get("verdict") or "").upper() in {"FALSE", "MISLEADING"}
                for d in local_dups
            )
            has_conflicting_claim = bool(curr_claim and prior_claim and curr_claim != prior_claim)

            prior_is_old = False
            prior_date_str = str(first_dup.get("created_at") or "")[:10]
            if prior_date_str:
                try:
                    p_dt = datetime.strptime(prior_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    prior_is_old = (datetime.now(timezone.utc) - p_dt).days >= 30
                except ValueError:
                    pass

            if has_adverse_prior:
                recycled_suspected = True
                warning = (
                    f"Visually identical/near-duplicate image was previously flagged as {prior_verdict} on "
                    f"{prior_date_str}."
                )
            elif has_conflicting_claim:
                recycled_suspected = True
                warning = (
                    f"This image was previously submitted on {prior_date_str} under a different claim/context. "
                    "Reusing the same photo for a different claim indicates possible out-of-context media."
                )
            elif prior_is_old and claims_recent:
                recycled_suspected = True
                warning = (
                    f"This image was already recorded in local archive on {prior_date_str}, "
                    "conflicting with a recent/breaking claim."
                )

        if web_matches or local_dups:
            status = "matches_found"
            if local_dups and not recycled_suspected and not web_matches:
                first_dup = local_dups[0]
                note = (
                    f"Previously verified on {str(first_dup.get('created_at', ''))[:10]} "
                    f"(Verdict: {first_dup.get('verdict')}) with no conflicting claim detected."
                )
            else:
                note = f"Found {len(web_matches)} web match(es) and {len(local_dups)} local archive match(es)."
        elif self.is_live_search_configured:
            if api_error:
                status = "error"
                note = f"Live reverse image search encountered an error ({api_error}); local perceptual-hash check completed."
            else:
                status = "no_matches"
                note = "No earlier visual matches found in local archive or live reverse image search."
        else:
            status = "not_configured"
            note = (
                "Local perceptual-hash check completed (0 duplicates). Configure GOOGLE_VISION_API_KEY "
                "or SERPAPI_KEY in .env to enable live internet reverse image search for old/recycled photos."
            )

        return {
            "status": status,
            "provider": " + ".join(providers),
            "perceptual_hash": phash,
            "local_duplicates": local_dups,
            "web_matches": web_matches,
            "earliest_date": earliest_date,
            "recycled_media_suspected": recycled_suspected,
            "context_mismatch_warning": warning,
            "note": note,
            "error": api_error,
        }
