import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import requests

from app.core.config import settings

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    pd = None
    PANDAS_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None
    SKLEARN_AVAILABLE = False

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    joblib = None
    JOBLIB_AVAILABLE = False

try:
    from duckduckgo_search import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False


BN_STOPWORDS = {
    "এবং", "আর", "বা", "ও", "এই", "সেই", "তা", "তারা", "তার", "তাদের", "একটি", "এক", "হয়ে", "হয়ে",
    "হয়", "হয়", "হবে", "হচ্ছে", "হয়েছে", "হয়েছে", "করা", "করে", "করছে", "করেছে", "থেকে", "জন্য",
    "নিয়ে", "নিয়ে", "দিয়ে", "দিয়ে", "বলে", "বলেন", "দেবে", "নেবে", "আছে", "ছিল", "নয়", "নয়",
    "কথা", "সব", "এবার", "নতুন", "কি", "কী", "যে", "যেন", "তবে", "কিন্তু", "সকল", "উপর", "মধ্যে",
}
EN_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "will", "would", "can",
    "could", "may", "might", "this", "that", "these", "those", "it", "its", "as", "not", "no", "new",
    "now", "says", "said", "report", "news", "latest",
}


def _extract_content_tokens(text: str, lang: str) -> set:
    stops = BN_STOPWORDS if lang == "bn" else EN_STOPWORDS
    raw = re.findall(r"[\u0980-\u09FF\w]+", (text or "").lower())
    filtered = {w for w in raw if len(w) >= 2 and w not in stops}
    if filtered:
        return filtered
    return {w for w in raw if len(w) >= 2}


def extract_search_terms(text: str, max_words: int = 10) -> str:
    """Extracts a concise, clean query suitable for search engines."""
    if not text:
        return ""
    clean = re.sub(r"https?://\S+|www\.\S+", "", text)
    clean = re.sub(r"[\r\n\t]+", " ", clean)
    sentences = re.split(r"[।\.\?\!\n]", clean)
    first_sentence = sentences[0].strip() if sentences else clean.strip()
    words = first_sentence.split()
    if len(words) > max_words:
        return " ".join(words[:max_words])
    return first_sentence if first_sentence else " ".join(clean.split()[:max_words])


class RetrieverService:
    """
    Production Hybrid Ground-Truth Retriever with Cross-Referencing:
    1. Indexes verified local datasets (True.csv & Authentic-48K.csv) with TF-IDF.
    2. Caches vectorized matrices for near-instantaneous startup.
    3. Cross-references claims across both local ground-truth archives and live regional web sources.
    4. Computes multi-source consensus to evaluate source agreement.
    """

    def __init__(self):
        self.data_dir = settings.DATA_DIR
        self.true_df = None
        self.en_vectorizer = None
        self.en_vectors = None

        self.auth_df = None
        self.bn_vectorizer = None
        self.bn_vectors = None

        if PANDAS_AVAILABLE and SKLEARN_AVAILABLE and JOBLIB_AVAILABLE:
            self._initialize_english_index()
            self._initialize_bangla_index()

    def _initialize_english_index(self):
        """Indexes English verified articles from True.csv."""
        true_path = settings.EN_TRUE_CSV
        if not true_path.exists():
            legacy = settings.DATA_DIR.parent / "True.csv"
            if legacy.exists():
                true_path = legacy
            else:
                return

        try:
            cache_path = self.data_dir / "en_retriever_cache.joblib"
            if cache_path.exists():
                cached = joblib.load(cache_path)
                self.true_df = cached["df"]
                self.en_vectorizer = cached["vectorizer"]
                self.en_vectors = cached["vectors"]
                print(f"✅ Loaded {len(self.true_df)} cached English verified articles.")
                return

            print("Indexing English verified records from True.csv...")
            df = pd.read_csv(true_path)
            df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
            vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, max_features=50000)
            vectors = vectorizer.fit_transform(df["content"])

            self.true_df = df[["title", "subject", "date", "text"]].copy()
            self.en_vectorizer = vectorizer
            self.en_vectors = vectors
            print(f"✅ Indexed {len(self.true_df)} English verified articles.")

            try:
                joblib.dump({"df": self.true_df, "vectorizer": vectorizer, "vectors": vectors}, cache_path)
            except Exception:
                pass
        except Exception as e:
            print(f"⚠️ Notice: English indexer initialization bypassed: {e}")

    def _initialize_bangla_index(self):
        """Indexes Bangla verified articles from Authentic-48K.csv."""
        auth_path = settings.BN_AUTHENTIC_CSV
        if not auth_path.exists():
            legacy = settings.DATA_DIR.parent / "Authentic-48K.csv"
            if legacy.exists():
                auth_path = legacy
            else:
                return

        try:
            cache_path = self.data_dir / "bn_retriever_cache.joblib"
            if cache_path.exists():
                cached = joblib.load(cache_path)
                self.auth_df = cached["df"]
                self.bn_vectorizer = cached["vectorizer"]
                self.bn_vectors = cached["vectors"]
                print(f"✅ Loaded {len(self.auth_df)} cached Bangla verified articles.")
                return

            print("Indexing Bangla verified records from Authentic-48K.csv...")
            df = pd.read_csv(auth_path)
            title_col = "headline" if "headline" in df.columns else "title"
            text_col = "content" if "content" in df.columns else "text"

            df["full_content"] = df[title_col].fillna("") + " " + df[text_col].fillna("")
            vectorizer = TfidfVectorizer(token_pattern=r"[\u0980-\u09FF\w]+", max_df=0.8, max_features=50000)
            vectors = vectorizer.fit_transform(df["full_content"])

            save_cols = [c for c in [title_col, text_col, "category", "date"] if c in df.columns]
            self.auth_df = df[save_cols].copy()
            self.bn_vectorizer = vectorizer
            self.bn_vectors = vectors
            print(f"✅ Indexed {len(self.auth_df)} Bangla verified articles.")

            try:
                joblib.dump({"df": self.auth_df, "vectorizer": vectorizer, "vectors": vectors}, cache_path)
            except Exception:
                pass
        except Exception as e:
            print(f"⚠️ Notice: Bangla indexer initialization bypassed: {e}")

    @property
    def is_english_indexed(self) -> bool:
        return self.en_vectorizer is not None and self.en_vectors is not None

    @property
    def is_bangla_indexed(self) -> bool:
        return self.bn_vectorizer is not None and self.bn_vectors is not None

    def _query_local_archive(self, text: str, lang: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Queries local ground-truth archive via cosine similarity."""
        matches = []
        if lang == "en" and self.is_english_indexed:
            try:
                query_vec = self.en_vectorizer.transform([text])
                sims = cosine_similarity(query_vec, self.en_vectors).flatten()
                if len(sims) > 0:
                    top_indices = sims.argsort()[-top_k:][::-1]
                    for idx in top_indices:
                        sim = float(sims[idx])
                        if sim >= settings.EN_SIMILARITY_THRESHOLD:
                            row = self.true_df.iloc[idx]
                            matches.append({
                                "source_type": "local_historical",
                                "source_label": "Verified Archive (True.csv)",
                                "title": str(row.get("title", "Verified Report")),
                                "subject": str(row.get("subject", "General")),
                                "date": str(row.get("date", "Historical Archive")),
                                "similarity_score": round(sim, 4),
                                "snippet": str(row.get("text", ""))[:320] + "...",
                                "url": None
                            })
            except Exception as e:
                print(f"English local retrieval error: {e}")

        elif lang == "bn" and self.is_bangla_indexed:
            try:
                query_vec = self.bn_vectorizer.transform([text])
                sims = cosine_similarity(query_vec, self.bn_vectors).flatten()
                if len(sims) > 0:
                    top_indices = sims.argsort()[-top_k:][::-1]
                    for idx in top_indices:
                        sim = float(sims[idx])
                        if sim >= settings.BN_SIMILARITY_THRESHOLD:
                            row = self.auth_df.iloc[idx]
                            title_col = "headline" if "headline" in self.auth_df.columns else "title"
                            text_col = "content" if "content" in self.auth_df.columns else "text"
                            matches.append({
                                "source_type": "local_historical",
                                "source_label": "Verified Archive (Authentic-48K)",
                                "title": str(row.get(title_col, "সত্য সংবাদ রেকর্ড")),
                                "subject": str(row.get("category", "সাধারণ")),
                                "date": str(row.get("date", "ঐতিহাসিক রেকর্ড")),
                                "similarity_score": round(sim, 4),
                                "snippet": str(row.get(text_col, ""))[:320] + "...",
                                "url": None
                            })
            except Exception as e:
                print(f"Bangla local retrieval error: {e}")

        return matches

    def _query_google_news_rss(self, text: str, lang: str, top_k: int = 3, timeout: int = 6) -> List[Dict[str, Any]]:
        """
        Free, zero-API-key live news search via Google News RSS.
        Supports both Bangla (BD) and English news outlets (Prothom Alo, Daily Star, BBC, Reuters, etc.).
        """
        results: List[Dict[str, Any]] = []
        search_query = extract_search_terms(text, max_words=10)
        if not search_query:
            return results

        if lang == "bn":
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(search_query)}&hl=bn&gl=BD&ceid=BD:bn"
        else:
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(search_query)}&hl=en-US&gl=US&ceid=US:en"

        try:
            resp = requests.get(
                rss_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; VeriFactAI/2.2)"},
                timeout=timeout,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            items = root.findall(".//item")

            q_tokens = _extract_content_tokens(search_query, lang)
            min_shared = 2 if len(q_tokens) >= 3 else 1
            for item in items[: max(top_k * 2, 5)]:
                raw_title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "Recent News").strip()
                source_el = item.find("source")
                publisher = (source_el.text or "").strip() if source_el is not None and source_el.text else "Google News"

                # Google News titles often end with " - Publisher Name"
                clean_title = raw_title
                if " - " in raw_title and publisher and raw_title.endswith(publisher):
                    clean_title = raw_title[: -(len(publisher) + 3)].strip()

                t_tokens = _extract_content_tokens(clean_title, lang)
                shared = q_tokens.intersection(t_tokens)
                if len(shared) < min_shared:
                    continue
                overlap = len(shared) / max(len(q_tokens), 1)
                if overlap < 0.30:
                    continue

                # Honest similarity score: only very high content-token overlap reaches >= 0.72 ("Supports Claim")
                score = round(min(0.20 + (overlap * 0.76), 0.96), 2)
                results.append({
                    "source_type": "google_news_rss",
                    "source_label": publisher,
                    "title": clean_title or raw_title,
                    "subject": "Live News (Google News RSS)",
                    "date": pub_date[:22],
                    "similarity_score": score,
                    "snippet": f"Published by {publisher}: {clean_title}",
                    "url": link,
                })
                if len(results) >= top_k:
                    break
        except Exception as exc:
            print(f"Google News RSS search notice: {exc}")

        return results

    def _query_live_search(self, text: str, lang: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Queries Google News RSS and DuckDuckGo search for live web cross-referencing."""
        results = self._query_google_news_rss(text, lang, top_k=top_k)
        if len(results) >= top_k or not DDGS_AVAILABLE:
            return results[:top_k]

        try:
            search_query = extract_search_terms(text, max_words=10)
            if not search_query:
                return results

            region = "bn-bd" if lang == "bn" else "wt-wt"
            q_tokens = _extract_content_tokens(search_query, lang)
            min_shared = 2 if len(q_tokens) >= 3 else 1
            with DDGS() as ddgs:
                live_items = list(ddgs.text(search_query, max_results=top_k, region=region))
                for item in live_items:
                    body = item.get("body", "")
                    title = item.get("title", "")
                    b_tokens = _extract_content_tokens(f"{title} {body}", lang)
                    shared = q_tokens.intersection(b_tokens)
                    if len(shared) < min_shared:
                        continue
                    overlap = len(shared) / max(len(q_tokens), 1)
                    if overlap < 0.25:
                        continue
                    score = round(min(0.20 + (overlap * 0.75), 0.95), 2)

                    results.append({
                        "source_type": "live_web_search",
                        "source_label": "Live Web Search (DuckDuckGo)",
                        "title": item.get("title", "Live Search Match"),
                        "subject": "Real-Time Web",
                        "date": "Current Web",
                        "similarity_score": score,
                        "snippet": (body[:320] + "...") if len(body) > 320 else body,
                        "url": item.get("href", "")
                    })
        except Exception as e:
            print(f"Live web search notice: {e}")

        return results

    def find_matches(
        self,
        text: str,
        language: str = "en",
        top_k: int = 2,
        enable_cross_reference: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Retrieves matching authentic news with multi-source cross-referencing:
        1. Queries local verified vector spaces.
        2. Cross-references against live web search.
        3. Merges, ranks, and deduplicates evidence.
        """
        if not text:
            return []

        lang = (language or "en").lower().strip()
        local_matches = self._query_local_archive(text, lang, top_k=top_k)

        # If cross-referencing is enabled, fetch live search to corroborate local findings
        # Or fall back if local matches are weak
        live_matches = []
        if enable_cross_reference or not local_matches:
            # If we already have strong local matches, we request live search only if needed
            need_live = (
                not local_matches or
                (local_matches and local_matches[0]["similarity_score"] < settings.LIVE_SEARCH_FALLBACK_THRESHOLD) or
                enable_cross_reference
            )
            if need_live:
                live_matches = self._query_live_search(text, lang, top_k=top_k)

        # Merge and deduplicate by title/url
        combined = []
        seen_titles = set()

        for item in local_matches + live_matches:
            clean_title = item.get("title", "").strip().lower()
            if clean_title and clean_title not in seen_titles:
                seen_titles.add(clean_title)
                combined.append(item)

        # Sort by similarity score descending
        combined.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
        return combined[:top_k]
