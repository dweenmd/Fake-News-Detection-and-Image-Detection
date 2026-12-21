import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from urllib.parse import quote_plus, urlparse
import xml.etree.ElementTree as ET

import requests

from app.core.config import settings
from app.services.classifier import detect_language, normalize_bangla_unicode

from importlib.util import find_spec
PANDAS_AVAILABLE = find_spec("pandas") is not None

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
    "নিয়ে", "নিয়ে", "দিয়ে", "দিয়ে", "বলে", "বলেন", "দেবে", "নেবে", "আছে", "ছিল", "ছিলো", "নয়", "নয়",
    "কথা", "সব", "এবার", "নতুন", "কি", "কী", "যে", "যেন", "তবে", "কিন্তু", "সকল", "উপর", "মধ্যে",
    "তখন", "এখন", "তিনি", "তাকে", "আমি", "তুই", "তুমি", "আপনি", "আমরা", "নাই", "না", "বরং", "ধরা",
    "যায়", "যায়", "মানে", "হলেন", "হলো", "হল", "করছিলো", "দিয়েছেন", "দিয়েছেন", "দিছে", "দিয়েছে",
    "দিয়েছে", "নেন", "বলছিলো", "এতদিন", "একদিন", "একবার", "এজন্যই", "এজন্য", "আসবে", "থাকব",
    "পাশে", "ঐ", "ওই", "আরও", "আসলেই", "আসলে", "নাকি", "যদি", "তাহলে", "পারবে", "পারে",
    "বলায়", "বলায়", "থেকেই", "মনে", "রাখিস", "পর", "করতে", "দেওয়া", "দেওয়া", "নেওয়া", "নেওয়া",
}
EN_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "will", "would", "can",
    "could", "may", "might", "this", "that", "these", "those", "it", "its", "as", "not", "no", "new",
    "now", "says", "said", "report", "news", "latest", "really", "actually", "just", "very", "breaking",
    "here", "there", "then", "than", "when", "where", "while", "after", "before", "about", "into",
    "once", "today", "ever", "never", "always", "you", "your", "they", "them", "their", "he", "she",
}

_BN_CASE_SUFFIXES = (
    "গুলোকে", "গুলোর", "দেরকে", "টাকে", "টিকে", "গুলো", "দের", "টার", "টির",
    "য়ের", "য়ের", "ের", "কে", "তে", "টা", "টি",
)

# Maps colloquial social-media Bangla loanwords / spelling variants to standard journalistic Bangla
_BN_JOURNALISTIC_MAP = {
    "ওয়ার্ল্ডকাপ": "বিশ্বকাপ",
    "পডকাস্ট": "সাক্ষাৎকার",
    "ক্যাপ্টেন": "অধিনায়ক",
    "রিমুভ": "বাদ",
    "ব্যান": "নিষিদ্ধ",
    "বস": "সভাপতি",
    "ইলেকশন": "নির্বাচন",
    "গভর্নমেন্ট": "সরকার",
    "এক্সিডেন্ট": "দুর্ঘটনা",
    "অ্যাওয়ার্ড": "পুরস্কার",
    "শাকিব": "সাকিব",
}


def _canonicalize_token(token: str, lang: str) -> str:
    """Normalizes Unicode, strips Bangla nominal inflections, and aligns colloquial loanwords."""
    tok = (token or "").strip().lower()
    if not tok:
        return ""
    if lang == "bn":
        tok = normalize_bangla_unicode(tok)
        for suf in _BN_CASE_SUFFIXES:
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                tok = tok[: -len(suf)]
                break
        tok = _BN_JOURNALISTIC_MAP.get(tok, tok)
    return tok


def _extract_content_tokens(text: str, lang: str) -> set:
    stops = BN_STOPWORDS if lang == "bn" else EN_STOPWORDS
    norm_text = normalize_bangla_unicode(text or "") if lang == "bn" else (text or "")
    raw = re.findall(r"[\u0980-\u09FF\w]+", norm_text.lower())
    filtered = set()
    for w in raw:
        if len(w) < 2 or w in stops:
            continue
        canon = _canonicalize_token(w, lang)
        if len(canon) >= 2 and canon not in stops:
            filtered.add(canon)
    if filtered:
        if lang == "bn" and "ক্রিকেট" in filtered and "বোর্ড" in filtered:
            filtered.add("বিসিবি")
        return filtered
    return {_canonicalize_token(w, lang) for w in raw if len(w) >= 2}


def _split_sentences_with_flags(clean_text: str) -> List[Tuple[str, bool]]:
    """Splits cleaned text into (sentence_text, is_exclamatory_or_question) pairs."""
    parts = re.findall(r"[^।\.\?\!\n]+[।\.\?\!\n]*", clean_text)
    sentences: List[Tuple[str, bool]] = []
    for part in parts:
        raw_p = part.strip()
        if not raw_p:
            continue
        is_exclam = raw_p.endswith(("!", "?"))
        body = re.sub(r"[।\.\?\!\n]+$", "", raw_p).strip()
        if body:
            sentences.append((body, is_exclam))
    return sentences


def _rank_document_tokens(text: str, lang: str) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Scores content tokens across the entire document so repeated entities and core
    factual claims outrank short rhetorical opening/closing hooks.
    """
    stops = BN_STOPWORDS if lang == "bn" else EN_STOPWORDS
    sentences = _split_sentences_with_flags(text)
    weights: Dict[str, float] = Counter()
    preferred_surface: Dict[str, str] = {}

    for sent, is_exclam in sentences:
        raw_words = re.findall(r"[\u0980-\u09FF\w]+", sent)
        content_pairs: List[Tuple[str, str, int]] = []
        for idx, raw_w in enumerate(raw_words):
            norm_w = normalize_bangla_unicode(raw_w) if lang == "bn" else raw_w
            low = norm_w.lower()
            if len(low) < 2 or low in stops:
                continue
            canon = _canonicalize_token(low, lang)
            if len(canon) < 2 or canon in stops:
                continue
            content_pairs.append((canon, norm_w, idx))

        # Downweight short exclamatory/rhetorical hooks (e.g., "পৃথিবী কিন্তু আসলেই গোল!", "Breaking news!")
        is_short_hook = len({c for c, _, _ in content_pairs}) <= 3 and (is_exclam or len(sentences) >= 3)
        is_quote = any(q in sent for q in ('"', "“", "”", "‘", "’"))
        sent_factor = 0.25 if is_short_hook else (0.70 if is_quote else 1.0)

        for canon, surface, idx in content_pairs:
            bonus = 0.0
            if re.search(r"[\d\u09E6-\u09EF]", surface):
                bonus += 1.0
            if lang == "en" and idx > 0 and surface[0].isupper():
                bonus += 0.7
            if len(canon) >= 5:
                bonus += 0.25
            weights[canon] += sent_factor * (1.0 + bonus * 0.4)

            # Prefer clean, shorter base surface forms (e.g., "তামিম" over "তামিমকে")
            candidate_surface = canon if lang == "bn" else surface
            prev = preferred_surface.get(canon)
            if prev is None or len(candidate_surface) < len(prev):
                preferred_surface[canon] = candidate_surface

    return dict(weights), preferred_surface


def extract_search_queries(
    text: str,
    lang: Optional[str] = None,
    max_words: int = 10,
    max_queries: int = 3,
) -> List[str]:
    """
    Extracts up to `max_queries` concise, entity-grounded search queries from full text.
    - Short single-sentence claims/headlines return the clean sentence directly.
    - Multi-sentence posts/articles build concise (4-word) entity- and claim-focused
      journalistic queries across distinct sub-claims so Google News RSS / Fact-Check
      APIs retrieve coverage for all major claims in a post.
    """
    if not text:
        return []
    clean = re.sub(r"https?://\S+|www\.\S+", "", text)
    clean = re.sub(r"[\r\n\t]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return []

    detected_lang = (lang or "").lower().strip()
    if detected_lang not in ("bn", "en"):
        detected_lang = detect_language(clean)

    sentences = _split_sentences_with_flags(clean)
    all_words = clean.split()

    # Short or single-sentence inputs: keep exact concise headline behavior
    if len(sentences) <= 1 or len(all_words) <= max_words + 2:
        base = sentences[0][0] if sentences else clean
        words = base.split()
        q = " ".join(words[:max_words]) if len(words) > max_words else base
        return [q] if q else []

    token_weights, preferred_surface = _rank_document_tokens(clean, detected_lang)
    stops = BN_STOPWORDS if detected_lang == "bn" else EN_STOPWORDS
    core_word_cap = min(max_words, 4)
    sent_word_cap = min(max_words, 4)

    selected_queries: List[str] = []
    selected_token_sets: List[set] = []

    # Query 1: Top document-wide core entities / repeated subject terms (4 words)
    ranked_doc_tokens = [
        (tok, w)
        for tok, w in sorted(token_weights.items(), key=lambda kv: kv[1], reverse=True)
        if not re.fullmatch(r"[\d\u09E6-\u09EF]+", tok)
    ]
    if len(ranked_doc_tokens) >= 3:
        core_keys = [tok for tok, _ in ranked_doc_tokens[:core_word_cap]]
        core_query = " ".join(preferred_surface.get(k, k) for k in core_keys).strip()
        if core_query:
            selected_queries.append(core_query)
            selected_token_sets.append(set(core_keys))

    # Additional queries from highest-scoring distinct factual sub-claims (4 top terms each)
    scored_sentences: List[Tuple[float, int, str, set]] = []
    for s_idx, (sent, is_exclam) in enumerate(sentences):
        raw_words = re.findall(r"[\u0980-\u09FF\w]+", sent)
        sent_tokens_ordered: List[Tuple[str, str]] = []
        seen_canon = set()
        for raw_w in raw_words:
            norm_w = normalize_bangla_unicode(raw_w) if detected_lang == "bn" else raw_w
            low = norm_w.lower()
            if len(low) < 2 or low in stops:
                continue
            canon = _canonicalize_token(low, detected_lang)
            if len(canon) < 2 or canon in stops or canon in seen_canon:
                continue
            seen_canon.add(canon)
            sent_tokens_ordered.append((canon, preferred_surface.get(canon, norm_w)))

        if not sent_tokens_ordered:
            continue

        base_score = sum(token_weights.get(c, 0.5) for c, _ in sent_tokens_ordered)
        score = base_score / (1.0 + 0.06 * max(0, len(sent_tokens_ordered) - 6))
        if len(sent_tokens_ordered) <= 3:
            score *= 0.20 if is_exclam else 0.45
        if any(q in sent for q in ('"', "“", "”")):
            score *= 0.65

        if len(sent_tokens_ordered) > sent_word_cap:
            core_already = selected_token_sets[0] if selected_token_sets else set()
            # Keep the top 2 anchor entities from the sentence plus high-signal event/year/action terms
            def _sent_term_priority(pair: Tuple[str, str]) -> float:
                c_tok, _ = pair
                w = token_weights.get(c_tok, 0.5)
                if re.search(r"[\d\u09E6-\u09EF]", c_tok):
                    w += 2.0  # preserve year/date anchors like 2023 / ২০২৩
                if c_tok not in core_already:
                    w += 1.2  # preserve specific event/claim nouns (e.g., বিশ্বকাপ, সভাপতি)
                return w

            top_set = {
                c for c, _ in sorted(sent_tokens_ordered, key=_sent_term_priority, reverse=True)[:sent_word_cap]
            }
            kept = [(c, surf) for c, surf in sent_tokens_ordered if c in top_set]
        else:
            kept = sent_tokens_ordered

        query_str = " ".join(surf for _, surf in kept).strip()
        kept_set = {c for c, _ in kept}
        if query_str:
            scored_sentences.append((score, s_idx, query_str, kept_set))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)

    for _, _, q_str, q_toks in scored_sentences:
        if len(selected_queries) >= max_queries:
            break
        if selected_token_sets:
            max_jaccard = max(
                len(q_toks & prev) / max(len(q_toks | prev), 1)
                for prev in selected_token_sets
            )
            if max_jaccard >= 0.65:
                continue
        selected_queries.append(q_str)
        selected_token_sets.append(q_toks)

    if not selected_queries:
        selected_queries.append(" ".join(all_words[:max_words]))

    return selected_queries


def extract_search_terms(text: str, max_words: int = 10) -> str:
    """Extracts the primary concise, entity-grounded query suitable for search engines."""
    queries = extract_search_queries(text, max_words=max_words, max_queries=1)
    return queries[0] if queries else ""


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
            import pandas as pd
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
            import pandas as pd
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

    @staticmethod
    def _score_candidate_overlap(
        candidate_text: str,
        search_query: str,
        lang: str,
        doc_tokens: set,
        core_tokens: set,
        is_multi_claim: bool,
        min_overlap: float = 0.30,
        max_score: float = 0.96,
        is_snippet: bool = False,
    ) -> Optional[float]:
        """
        Computes an honest lexical relevance score against BOTH the search query and
        the full submitted document so peripheral/hook-only matches cannot inflate overlap.
        """
        q_tokens = _extract_content_tokens(search_query, lang)
        c_tokens = _extract_content_tokens(candidate_text, lang)
        if not q_tokens or not c_tokens:
            return None

        shared_query = q_tokens.intersection(c_tokens)
        shared_doc = doc_tokens.intersection(c_tokens)
        shared_core = core_tokens.intersection(c_tokens)

        min_shared = 2 if len(q_tokens) >= 3 else 1
        if len(shared_doc) < min_shared or len(shared_query) < 1:
            return None

        # Multi-sentence posts must match at least one core entity/topic from the full post
        if is_multi_claim and len(shared_core) == 0:
            return None

        query_overlap = len(shared_query) / max(len(q_tokens), 1)
        candidate_precision = len(shared_doc) / max(len(c_tokens), 1)

        if is_snippet:
            effective_overlap = (0.70 * query_overlap) + (0.30 * candidate_precision)
        else:
            effective_overlap = (0.60 * query_overlap) + (0.40 * candidate_precision)

        if effective_overlap < min_overlap:
            return None

        score = round(min(0.20 + (effective_overlap * (max_score - 0.20)), max_score), 2)

        # In long multi-claim posts, a headline sharing fewer than 2 core entities is
        # topical context ("Related Information") rather than full-claim corroboration.
        if is_multi_claim and len(shared_core) < 2:
            score = min(score, 0.64)

        return score

    def _fetch_rss_for_query(
        self,
        search_query: str,
        lang: str,
        doc_tokens: set,
        core_tokens: set,
        is_multi_claim: bool,
        per_query_limit: int,
        timeout: int,
    ) -> List[Dict[str, Any]]:
        if lang == "bn":
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(search_query)}&hl=bn&gl=BD&ceid=BD:bn"
        else:
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(search_query)}&hl=en-US&gl=US&ceid=US:en"

        fetched: List[Dict[str, Any]] = []
        try:
            resp = requests.get(
                rss_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; VeriFactAI/2.2)"},
                timeout=timeout,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            items = root.findall(".//item")

            for item in items[: max(per_query_limit * 3, 6)]:
                raw_title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "Recent News").strip()
                source_el = item.find("source")
                publisher = (source_el.text or "").strip() if source_el is not None and source_el.text else "Google News"
                source_site_url = (source_el.attrib.get("url") or "").strip() if source_el is not None else ""
                publisher_domain = ""
                if source_site_url:
                    try:
                        dom = urlparse(source_site_url).netloc.lower()
                        publisher_domain = dom[4:] if dom.startswith("www.") else dom
                    except Exception:
                        publisher_domain = ""

                # Google News titles often end with " - Publisher Name"
                clean_title = raw_title
                if " - " in raw_title and publisher and raw_title.endswith(publisher):
                    clean_title = raw_title[: -(len(publisher) + 3)].strip()

                score = self._score_candidate_overlap(
                    candidate_text=clean_title,
                    search_query=search_query,
                    lang=lang,
                    doc_tokens=doc_tokens,
                    core_tokens=core_tokens,
                    is_multi_claim=is_multi_claim,
                    min_overlap=0.30,
                    max_score=0.96,
                    is_snippet=False,
                )
                if score is None:
                    continue

                fetched.append({
                    "source_type": "google_news_rss",
                    "source_label": publisher,
                    "publisher_domain": publisher_domain,
                    "title": clean_title or raw_title,
                    "subject": "Live News (Google News RSS)",
                    "date": pub_date[:22],
                    "similarity_score": score,
                    "snippet": f"Published by {publisher}: {clean_title}",
                    "url": link,
                })
        except Exception as exc:
            print(f"Google News RSS search notice: {exc}")

        fetched.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
        return fetched[:per_query_limit]

    def _query_google_news_rss(self, text: str, lang: str, top_k: int = 3, timeout: int = 6) -> List[Dict[str, Any]]:
        """
        Free, zero-API-key live news search via Google News RSS.
        Supports both Bangla (BD) and English news outlets (Prothom Alo, Daily Star, BBC, Reuters, etc.).
        Runs up to 3 entity/sub-claim queries concurrently for multi-sentence posts.
        """
        doc_tokens = _extract_content_tokens(text, lang)
        token_weights, _ = _rank_document_tokens(text, lang)
        is_multi_claim = len(doc_tokens) > 12
        max_q = 3 if is_multi_claim else 1
        queries = extract_search_queries(text, lang=lang, max_words=10, max_queries=max_q)
        if not queries:
            return []

        if is_multi_claim and token_weights:
            core_tokens = {
                tok for tok, _ in sorted(token_weights.items(), key=lambda kv: kv[1], reverse=True)[:10]
            }
        else:
            core_tokens = doc_tokens

        per_query_limit = max(2, top_k if len(queries) == 1 else (top_k + len(queries) - 1) // len(queries) + 1)

        if len(queries) == 1:
            query_batches = [
                self._fetch_rss_for_query(
                    queries[0], lang, doc_tokens, core_tokens, is_multi_claim, per_query_limit, timeout
                )
            ]
        else:
            with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                futs = [
                    pool.submit(
                        self._fetch_rss_for_query,
                        q,
                        lang,
                        doc_tokens,
                        core_tokens,
                        is_multi_claim,
                        per_query_limit,
                        timeout,
                    )
                    for q in queries
                ]
                query_batches = [f.result() for f in futs]

        # Interleave across sub-claim batches so every sub-claim gets source representation
        results: List[Dict[str, Any]] = []
        seen_titles: set = set()
        max_batch_len = max((len(b) for b in query_batches), default=0)
        for rank_idx in range(max_batch_len):
            for batch in query_batches:
                if rank_idx >= len(batch):
                    continue
                item = batch[rank_idx]
                title_key = item.get("title", "").strip().lower()
                if title_key and title_key not in seen_titles:
                    seen_titles.add(title_key)
                    results.append(item)
                if len(results) >= top_k:
                    break
            if len(results) >= top_k:
                break

        results.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
        return results[:top_k]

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
            doc_tokens = _extract_content_tokens(text, lang)
            token_weights, _ = _rank_document_tokens(text, lang)
            is_multi_claim = len(doc_tokens) > 12
            if is_multi_claim and token_weights:
                core_tokens = {
                    tok for tok, _ in sorted(token_weights.items(), key=lambda kv: kv[1], reverse=True)[:10]
                }
            else:
                core_tokens = doc_tokens

            with DDGS() as ddgs:
                live_items = list(ddgs.text(search_query, max_results=top_k, region=region))
                for item in live_items:
                    body = item.get("body", "")
                    title = item.get("title", "")
                    score = self._score_candidate_overlap(
                        candidate_text=f"{title} {body}",
                        search_query=search_query,
                        lang=lang,
                        doc_tokens=doc_tokens,
                        core_tokens=core_tokens,
                        is_multi_claim=is_multi_claim,
                        min_overlap=0.25,
                        max_score=0.95,
                        is_snippet=True,
                    )
                    if score is None:
                        continue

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
