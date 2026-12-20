from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from app.core.config import settings
from app.main import app
from app.services.ai_image_detector import AIImageDetectorService
from app.services.classifier import ClassifierService
from app.services.container import get_image_detector, get_orchestrator
from app.services.database import VerificationDatabase
from app.services.fact_check import FactCheckService, classify_fact_check_rating
from app.services.retriever import RetrieverService, extract_search_queries, extract_search_terms
from app.services.reverse_image import ReverseImageService, compute_dhash
from app.services.verifier import VerificationOrchestrator


def _make_sample_jpeg(seed_color=(40, 90, 150), size=(96, 64)) -> bytes:
    img = Image.new("RGB", size, color=seed_color)
    for x in range(10, 44):
        for y in range(12, 50):
            img.putpixel((x, y), (225, 180, 40))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_ai_tagged_png() -> bytes:
    img = Image.new("RGB", (64, 64), color=(100, 50, 180))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "A futuristic city\nNegative prompt: blurry\nSteps: 30, Sampler: Euler a, CFG scale: 7, Stable Diffusion")
    buf = BytesIO()
    img.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


class TestMultimodalFactCheckCapabilities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._orig_uploads_dir = settings.UPLOADS_DIR
        cls._orig_db_path = settings.DATABASE_PATH

        tmp_root = Path(cls._tmpdir.name)
        settings.UPLOADS_DIR = tmp_root / "uploads"
        settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        settings.DATABASE_PATH = tmp_root / "verifact_multimodal_test.db"

        cls.test_db = VerificationDatabase(settings.DATABASE_PATH)
        cls.test_orchestrator = VerificationOrchestrator(
            classifier=ClassifierService(),
            retriever=RetrieverService(),
            image_detector=get_image_detector(),
            db=cls.test_db,
            ai_image_detector=AIImageDetectorService(enable_hf=False),
            reverse_image_service=ReverseImageService(db=cls.test_db, google_vision_api_key="", serpapi_key=""),
            fact_check_service=FactCheckService(api_key=""),
        )
        app.dependency_overrides[get_orchestrator] = lambda: cls.test_orchestrator
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()
        settings.UPLOADS_DIR = cls._orig_uploads_dir
        settings.DATABASE_PATH = cls._orig_db_path
        cls._tmpdir.cleanup()

    def setUp(self):
        self.client.delete("/api/history")

    def test_extended_9_image_features_computed(self):
        detector = get_image_detector()
        feats = detector.compute_ela_features(_make_sample_jpeg())
        for key in ("ela_mean", "ela_std", "ela_max", "high_error_ratio", "edge_mean", "edge_std", "sat_mean", "sat_std", "val_std"):
            self.assertIn(key, feats)

    def test_ai_metadata_signature_detected_as_ai_generated(self):
        ai_png = _make_ai_tagged_png()
        res = self.client.post(
            "/api/verify/image",
            files={"file": ("sd_output.png", ai_png, "image/png")},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["result"]["verdict"], "FALSE")
        self.assertEqual(data["result"]["predicted_class"], "ai_generated")
        ai_gen = data["image_forensics"]["ai_generation"]
        self.assertEqual(ai_gen["label"], "AI_GENERATED")
        self.assertGreaterEqual(ai_gen["ai_probability"], 90.0)

    def test_perceptual_hash_detects_reused_image_offline(self):
        img1 = _make_sample_jpeg(size=(96, 64))
        # Create a genuinely resized & recompressed copy of img1
        with Image.open(BytesIO(img1)) as im:
            resized = im.resize((80, 54))
            buf = BytesIO()
            resized.save(buf, format="JPEG", quality=80)
            img2 = buf.getvalue()
        h1 = compute_dhash(img1)
        h2 = compute_dhash(img2)
        self.assertIsNotNone(h1)
        self.assertIsNotNone(h2)

        # 1) First upload with a claim -> SUPPORTED (no prior match)
        first = self.client.post(
            "/api/verify/image",
            files={"file": ("orig.jpg", img1, "image/jpeg")},
            data={"claim_text": "আজকের ঘটনার ছবি"},
        )
        self.assertEqual(first.status_code, 200)
        self.assertFalse(first.json()["image_forensics"]["reverse_image"]["recycled_media_suspected"])

        # 2) Re-upload WITHOUT conflicting claim -> stays SUPPORTED (informational duplicate only)
        same_repeat = self.client.post(
            "/api/verify/image",
            files={"file": ("repeat.jpg", img2, "image/jpeg")},
        )
        self.assertEqual(same_repeat.status_code, 200)
        rep_data = same_repeat.json()
        self.assertGreaterEqual(len(rep_data["image_forensics"]["reverse_image"]["local_duplicates"]), 1)
        self.assertFalse(rep_data["image_forensics"]["reverse_image"]["recycled_media_suspected"])
        self.assertNotEqual(rep_data["result"]["verdict"], "MISLEADING")

        # 3) Re-upload WITH a DIFFERENT claim -> flagged as MISLEADING / recycled out-of-context
        second = self.client.post(
            "/api/verify/image",
            files={"file": ("reused.jpg", img2, "image/jpeg")},
            data={"claim_text": "চট্টগ্রামের নতুন ভাইরাল ঘটনা"},
        )
        self.assertEqual(second.status_code, 200)
        sec_data = second.json()
        rev = sec_data["image_forensics"]["reverse_image"]
        self.assertTrue(rev["recycled_media_suspected"])
        self.assertGreaterEqual(len(rev["local_duplicates"]), 1)
        self.assertEqual(sec_data["result"]["verdict"], "MISLEADING")

    def test_google_news_rss_corroborates_bangla_article(self):
        sample_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>\xe0\xa6\xae\xe0\xa7\x81\xe0\xa6\x95\xe0\xa7\x8d\xe0\xa6\xa4\xe0\xa6\xbf\xe0\xa6\xaf\xe0\xa7\x81\xe0\xa6\xa6\xe0\xa7\x8d\xe0\xa6\xa7\xe0\xa7\x87\xe0\xa6\xb0 \xe0\xa6\xb2\xe0\xa6\xbe\xe0\xa6\x96\xe0\xa7\x8b \xe0\xa6\xaa\xe0\xa7\x83\xe0\xa6\xb7\xe0\xa7\x8d\xe0\xa6\xa0\xe0\xa6\xbe\xe0\xa6\xb0 \xe0\xa6\xa6\xe0\xa6\xb2\xe0\xa6\xbf\xe0\xa6\xb2 \xe0\xa6\x9c\xe0\xa6\xbe\xe0\xa6\xa4\xe0\xa7\x80\xe0\xa7\x9f \xe0\xa6\x9c\xe0\xa6\xbe\xe0\xa6\xa6\xe0\xa7\x81\xe0\xa6\x98\xe0\xa6\xb0\xe0\xa7\x87 \xe0\xa6\x9a\xe0\xa6\xbe\xe0\xa6\xb0 \xe0\xa6\xa6\xe0\xa6\xb6\xe0\xa6\x95 \xe0\xa6\xac\xe0\xa6\xa8\xe0\xa7\x8d\xe0\xa6\xa6\xe0\xa7\x80 - Prothom Alo</title>
            <link>https://www.prothomalo.com/bangladesh/m7sjpm8t2a</link>
            <pubDate>Sun, 13 Dec 2026 04:00:00 GMT</pubDate>
            <source url="https://www.prothomalo.com">Prothom Alo</source>
          </item>
        </channel></rss>"""

        class _FakeResp:
            content = sample_rss
            def raise_for_status(self):
                return None

        with patch("app.services.retriever.requests.get", return_value=_FakeResp()):
            matches = self.test_orchestrator.retriever._query_google_news_rss(
                "মুক্তিযুদ্ধের লাখো পৃষ্ঠার দলিল জাতীয় জাদুঘরে চার দশক বন্দী", "bn", top_k=3
            )
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["source_label"], "Prothom Alo")
        self.assertGreaterEqual(matches[0]["similarity_score"], 0.85)

    def test_reverse_image_fact_check_match_flags_old_media(self):
        mock_web = [
            {
                "title": "Fact Check: 2021 protest photo falsely shared as today's incident",
                "url": "https://rumorscanner.com/2021/05/14/old-protest-photo-fact-check",
                "domain": "rumorscanner.com",
                "date": "2021-05-14",
                "source": "Google Vision Web Detection",
                "is_fact_check": True,
                "match_type": "exact_match",
                "similarity": 0.95,
            }
        ]
        self.test_orchestrator.reverse_image_service.google_vision_api_key = "fake-key"
        try:
            with patch.object(
                self.test_orchestrator.reverse_image_service,
                "_query_google_vision_web_detection",
                return_value=mock_web,
            ):
                res = self.client.post(
                    "/api/verify/image",
                    files={"file": ("protest.jpg", _make_sample_jpeg((15, 45, 95)), "image/jpeg")},
                    data={"claim_text": "আজকের ঢাকার ভাঙচুরের ছবি"},
                )
        finally:
            self.test_orchestrator.reverse_image_service.google_vision_api_key = ""

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["result"]["verdict"], "MISLEADING")
        rev = data["image_forensics"]["reverse_image"]
        self.assertTrue(rev["recycled_media_suspected"])
        self.assertEqual(rev["earliest_date"], "2021-05-14")
        self.assertGreaterEqual(data["evidence"]["contradicting_sources"], 1)

    def test_fact_check_api_contradicts_false_claim(self):
        self.assertEqual(classify_fact_check_rating("False - পুরনো ছবি"), "Contradicts Claim")
        self.assertEqual(classify_fact_check_rating("True"), "Supports Claim")

        mock_claims = [
            {
                "claim_text": "পুরনো ভিডিওটিকে আজকের ঘটনা দাবি করে প্রচার করা হচ্ছে",
                "claimant": "Social Media",
                "publisher": "Rumor Scanner Bangladesh",
                "rating": "মিথ্যা (পুরনো ভিডিও)",
                "url": "https://rumorscanner.com/fact-check/old-video",
                "review_date": "2024-08-10",
                "language": "bn",
            }
        ]
        with patch.object(self.test_orchestrator.retriever, "find_matches", return_value=[]), patch.object(
            self.test_orchestrator.fact_check_service, "search_claims", return_value=mock_claims
        ):
            res = self.client.post(
                "/api/verify/text",
                json={"text": "আজকের ভাঙচুরের ভাইরাল ভিডিও দেখুন!", "language": "bn"},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["fact_check_claims"]), 1)
        self.assertEqual(data["evidence"]["contradicting_sources"], 1)
        self.assertEqual(data["result"]["verdict"], "FALSE")

    def test_video_endpoint_validation_and_mocked_keyframes(self):
        bad_vid = self.client.post(
            "/api/verify/video",
            files={"file": ("doc.txt", b"not a video", "text/plain")},
        )
        self.assertEqual(bad_vid.status_code, 400)

        sample_frame = _make_sample_jpeg((60, 120, 40))
        with patch.object(
            self.test_orchestrator.video_extractor,
            "extract_keyframes",
            return_value=(4.0, [(0, 0.0, sample_frame), (30, 1.0, sample_frame)]),
        ):
            res = self.client.post(
                "/api/verify/video",
                files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
                data={"claim_text": "আজকের ভিডিও"},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["verification_type"], "video")
        self.assertEqual(data["video_forensics"]["frame_count_analyzed"], 2)

    def test_clean_png_without_hf_detector_is_unverified_not_supported(self):
        # Clean PNG without AI metadata must NOT be marked SUPPORTED (Likely Real) when AI ViT is offline
        img = Image.new("RGB", (256, 256), color=(120, 150, 190))
        buf = BytesIO()
        img.save(buf, format="PNG")
        res = self.client.post(
            "/api/verify/image",
            files={"file": ("clean_ai_like.png", buf.getvalue(), "image/png")},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["result"]["verdict"], "UNVERIFIED")
        self.assertEqual(data["result"]["predicted_class"], "inconclusive_ai_check")
        self.assertIsNone(data["result"]["confidence_percent"])

    def test_ai_detector_parses_ai_and_hum_labels(self):
        ai_parsed = AIImageDetectorService._parse_classification_scores([
            {"label": "ai", "score": 0.992},
            {"label": "hum", "score": 0.008},
        ])
        self.assertIsNotNone(ai_parsed)
        self.assertGreater(ai_parsed["ai_probability"], 99.0)
        self.assertLess(ai_parsed["real_probability"], 1.0)

        real_parsed = AIImageDetectorService._parse_classification_scores([
            {"label": "hum", "score": 0.94},
            {"label": "ai", "score": 0.06},
        ])
        self.assertIsNotNone(real_parsed)
        self.assertGreater(real_parsed["real_probability"], 93.0)

    def test_unrelated_bangla_rss_headline_does_not_support_sensational_claim(self):
        unrelated_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>\xe0\xa6\xae\xe0\xa6\xa8\xe0\xa7\x87\xe0\xa6\xb0 \xe0\xa6\x96\xe0\xa6\xac\xe0\xa6\xb0 \xe0\xa6\x95\xe0\xa6\xbf \xe0\xa6\x8f\xe0\xa6\xac\xe0\xa6\xbe\xe0\xa6\xb0 \xe0\xa6\xac\xe0\xa6\xb2\xe0\xa7\x87 \xe0\xa6\xa6\xe0\xa7\x87\xe0\xa6\xac\xe0\xa7\x87 \xe0\xa6\xa8\xe0\xa6\xa4\xe0\xa7\x81\xe0\xa6\xa8 \xe0\xa6\xaa\xe0\xa7\x8d\xe0\xa6\xb0\xe0\xa6\xaf\xe0\xa7\x81\xe0\xa6\x95\xe0\xa7\x8d\xe0\xa6\xa4\xe0\xa6\xbf - Channel 24</title>
            <link>https://www.channel24bd.tv/tech/example</link>
            <pubDate>Sun, 29 Nov 2026 08:41:00 GMT</pubDate>
            <source url="https://www.channel24bd.tv">Channel 24</source>
          </item>
        </channel></rss>"""

        class _FakeResp:
            content = unrelated_rss
            def raise_for_status(self):
                return None

        claim = "প্রযুক্তি সংবাদ: নতুন AI আবিষ্কার! এবার AI নিজেই শিক্ষার্থীদের হয়ে পরীক্ষার হলে বসতে চায়!"
        with patch("app.services.retriever.requests.get", return_value=_FakeResp()):
            matches = self.test_orchestrator.retriever._query_google_news_rss(claim, "bn", top_k=3)
        self.assertTrue(all(m["similarity_score"] < 0.72 for m in matches))

        with patch("app.services.retriever.RetrieverService._query_live_search", return_value=matches), patch.object(
            self.test_orchestrator.retriever, "_query_local_archive", return_value=[]
        ):
            res = self.client.post("/api/verify/text", json={"text": claim, "language": "bn"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertNotEqual(data["result"]["verdict"], "SUPPORTED")

    def test_gemini_evidence_reasoning_resolves_tfidf_conflict_and_reports_api_status(self):
        mock_matches = [
            {
                "source_type": "google_news_rss",
                "source_label": "NASA News",
                "title": "NASA confirms discovery of water molecules on the sunlit surface of the Moon",
                "subject": "Live News (Google News RSS)",
                "date": "2026-12-17",
                "similarity_score": 0.78,
                "snippet": "Published by NASA News: water molecules on sunlit lunar surface.",
                "url": "https://www.nasa.gov/moon-water",
            }
        ]
        mock_gemini = {
            "status": "ok",
            "model_used": "gemini-2.5-flash",
            "error": None,
            "evidence_stance": "SUPPORTS",
            "suggested_verdict": "SUPPORTED",
            "confidence_percent": 91.0,
            "explanation": "Retrieved NASA News coverage directly corroborates the lunar water discovery claim.",
        }
        with patch.object(self.test_orchestrator.classifier, "predict", return_value=("Fake", 71.0, None)), patch.object(
            self.test_orchestrator.retriever, "find_matches", return_value=mock_matches
        ), patch.object(
            self.test_orchestrator.llm_synthesizer, "analyze_and_synthesize", return_value=mock_gemini
        ):
            res = self.client.post(
                "/api/verify/text",
                json={"text": "NASA confirms discovery of water molecules on the sunlit surface of the Moon.", "language": "en"},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["result"]["verdict"], "SUPPORTED")
        self.assertIn("AI API (Active)", data["technical"]["pipeline"])
        self.assertEqual(data["technical"]["api_status"]["gemini"]["status"], "ok")
        self.assertEqual(data["technical"]["api_status"]["gemini"]["stance"], "SUPPORTS")
        self.assertEqual(data["explanation"], mock_gemini["explanation"])

    def test_gemini_and_fact_check_errors_surfaced_without_leaking_keys(self):
        secret_key = "AIzaSySecretTestKey123456"
        self.test_orchestrator.llm_synthesizer.api_key = secret_key
        self.test_orchestrator.fact_check_service.api_key = secret_key
        try:
            with patch("app.services.llm_synthesizer.requests.post", side_effect=RuntimeError(f"Failed for ?key={secret_key}")), patch(
                "app.services.fact_check.requests.get", side_effect=RuntimeError(f"Auth error ?key={secret_key}")
            ), patch.object(self.test_orchestrator.retriever, "find_matches", return_value=[]):
                res = self.client.post(
                    "/api/verify/text",
                    json={"text": "Public scientific report on solar panels efficiency.", "language": "en"},
                )
        finally:
            self.test_orchestrator.llm_synthesizer.api_key = ""
            self.test_orchestrator.fact_check_service.api_key = ""

        self.assertEqual(res.status_code, 200)
        data = res.json()
        api_status = data["technical"]["api_status"]
        self.assertEqual(api_status["gemini"]["status"], "error")
        self.assertNotIn(secret_key, str(api_status))
        self.assertNotIn(secret_key, data["technical"]["pipeline"])
        self.assertEqual(api_status["google_fact_check"]["status"], "error")

    def test_edited_real_photo_with_manipulation_signal_is_misleading(self):
        mock_ai = {
            "label": "LIKELY_REAL",
            "ai_probability": 4.0,
            "real_probability": 96.0,
            "confidence": 96.0,
            "detector_mode": "gemini_vision",
            "model_name": "gemini-2.5-flash",
            "metadata_signals": [],
            "manipulation_suspected": True,
            "note": "Analyzed with Gemini Vision.",
            "error": None,
        }
        with patch.object(self.test_orchestrator.ai_image_detector, "analyze", return_value=mock_ai):
            res = self.client.post(
                "/api/verify/image",
                files={"file": ("edited_real.jpg", _make_sample_jpeg(), "image/jpeg")},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["result"]["verdict"], "MISLEADING")
        self.assertEqual(data["result"]["predicted_class"], "possible_edited_media")
        self.assertEqual(data["technical"]["api_status"]["ai_image_detector"]["mode"], "gemini_vision")

    def test_ai_image_detector_gemini_vision_fallback_and_sanitized_error(self):
        detector = AIImageDetectorService(enable_hf=True, hf_token="hf_secret_tok", gemini_api_key="gem_secret_key")

        class _Resp403:
            status_code = 403
            text = "Forbidden"
            def raise_for_status(self):
                import requests
                raise requests.HTTPError("403 Forbidden", response=self)

        class _RespGeminiOk:
            status_code = 200
            def raise_for_status(self):
                return None
            def json(self):
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '{"ai_probability": 91, "real_probability": 9, "manipulation_suspected": false}'}
                                ]
                            }
                        }
                    ]
                }

        def _fake_post(url, **kwargs):
            if "huggingface.co" in url:
                return _Resp403()
            return _RespGeminiOk()

        with patch.object(detector, "_run_hf_classifier", return_value=None), patch.object(
            detector, "_run_onnx_cnn_classifier", return_value=None
        ), patch(
            "app.services.ai_image_detector.requests.post", side_effect=_fake_post
        ):
            out = detector.analyze(_make_sample_jpeg())

        self.assertEqual(out["label"], "AI_GENERATED")
        self.assertEqual(out["detector_mode"], "gemini_vision")
        self.assertGreaterEqual(out["ai_probability"], 90.0)

    def test_ml_high_confidence_without_evidence_returns_unverified(self):
        for pred_label, conf in (("Real", 94.0), ("Fake", 94.0)):
            with patch.object(self.test_orchestrator.classifier, "predict", return_value=(pred_label, conf, None)), patch.object(
                self.test_orchestrator.retriever, "find_matches", return_value=[]
            ):
                res = self.client.post(
                    "/api/verify/text",
                    json={"text": "Some claim without any retrieved external evidence.", "language": "en"},
                )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["result"]["verdict"], "UNVERIFIED")

    def test_multi_sentence_hook_line_does_not_hijack_search_or_overlap(self):
        fb_post = (
            "পৃথিবী কিন্তু আসলেই গোল! ২০২৩ ওয়ার্ল্ডকাপের সময় তামিমকে বাচ্চা বলে পডকাস্ট করছিলো সাকিব আল হাসান। "
            "তখন দলের ক্যাপ্টেন ছিলো সাকিব। তখন তামিমকে নিচে ব্যাটিং করতে বলায় কান্না করে অবসর নেন। "
            "এতদিন পর তামিম ইকবাল হলেন সেই ক্রিকেট বোর্ডের বস, মানে সভাপতি। "
            "এখন তিনি সাকিব হাসানকে বাংলাদেশ ক্রিকেট থেকেই রিমুভ করে দিয়েছেন।"
        )
        queries = extract_search_queries(fb_post, lang="bn", max_words=10, max_queries=3)
        primary = extract_search_terms(fb_post, max_words=10)
        self.assertGreaterEqual(len(queries), 2)
        self.assertNotIn("পৃথিবী", primary)
        self.assertTrue(any("তামিম" in q and "সাকিব" in q for q in queries))
        # Colloquial Bangla "ওয়ার্ল্ডকাপ" should map to journalistic "বিশ্বকাপ" in sub-claim queries
        self.assertTrue(any("বিশ্বকাপ" in q for q in queries))

        mixed_rss = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>পৃথিবী কি আসলেই গোল, জানুন এই গ্রহটি সম্পর্কে চমকপ্রদ দশটি তথ্য - The Daily Ittefaq</title>
            <link>https://www.ittefaq.com.bd/science/earth-round</link>
            <pubDate>Sat, 22 Apr 2023 07:00:00 GMT</pubDate>
            <source url="https://www.ittefaq.com.bd">The Daily Ittefaq</source>
          </item>
          <item>
            <title>সাকিবের ফেরা নিয়ে যা বললেন তামিম ইকবাল ও ক্রিকেট বোর্ড - The Daily Ittefaq</title>
            <link>https://www.ittefaq.com.bd/sports/shakib-tamim</link>
            <pubDate>Thu, 18 Dec 2026 09:00:00 GMT</pubDate>
            <source url="https://www.ittefaq.com.bd">The Daily Ittefaq</source>
          </item>
        </channel></rss>""".encode("utf-8")

        class _FakeResp:
            content = mixed_rss
            def raise_for_status(self):
                return None

        with patch("app.services.retriever.requests.get", return_value=_FakeResp()):
            matches = self.test_orchestrator.retriever._query_google_news_rss(fb_post, "bn", top_k=3)

        self.assertEqual(len(matches), 1)
        self.assertIn("তামিম", matches[0]["title"])
        self.assertNotIn("গ্রহটি", matches[0]["title"])
        self.assertEqual(matches[0]["publisher_domain"], "ittefaq.com.bd")

        # Publisher display name must show real outlet name + domain, never raw news.google.com
        from app.services.verifier import _extract_publisher_name
        rss_wrapped = dict(matches[0], url="https://news.google.com/rss/articles/CBMiTest")
        pub_display = _extract_publisher_name(rss_wrapped)
        self.assertEqual(pub_display, "The Daily Ittefaq (ittefaq.com.bd)")
        self.assertNotIn("news.google.com", pub_display)

    def test_llm_receives_full_claim_and_insufficient_stance_downgrades_lexical_support(self):
        long_claim = (
            "পৃথিবী কিন্তু আসলেই গোল!\n"
            "২০২৩ ওয়ার্ল্ডকাপের সময় তামিমকে নিয়ে বিতর্ক হয়েছিল সাকিব আল হাসানের। "
            "এতদিন পর তামিম ইকবাল হলেন ক্রিকেট বোর্ডের সভাপতি এবং সাকিবকে বাংলাদেশ ক্রিকেট থেকে রিমুভ করে দিয়েছেন।"
        )
        captured = {}

        def _fake_llm(**kwargs):
            captured["submitted_summary"] = kwargs.get("submitted_summary", "")
            return {
                "status": "ok",
                "model_used": "gemini-2.5-flash-lite",
                "error": None,
                "evidence_stance": "INSUFFICIENT",
                "suggested_verdict": "UNVERIFIED",
                "confidence_percent": 40.0,
                "explanation": "প্রাপ্ত সংবাদে মূল দাবিটির পর্যাপ্ত প্রমাণ নেই।",
            }

        mock_matches = [
            {
                "source_type": "google_news_rss",
                "source_label": "Example Sports",
                "title": "তামিম ইকবাল ও সাকিব আল হাসানকে নিয়ে বাংলাদেশ ক্রিকেট বোর্ডের আলোচনা",
                "subject": "Live News (Google News RSS)",
                "date": "2026-12-18",
                "similarity_score": 0.78,
                "snippet": "Published by Example Sports",
                "url": "https://example.com/sports",
            }
        ]
        with patch.object(self.test_orchestrator.classifier, "predict", return_value=("Real", 88.0, None)), patch.object(
            self.test_orchestrator.retriever, "find_matches", return_value=mock_matches
        ), patch.object(
            self.test_orchestrator.llm_synthesizer, "analyze_and_synthesize", side_effect=_fake_llm
        ):
            res = self.client.post("/api/verify/text", json={"text": long_claim, "language": "bn"})

        self.assertEqual(res.status_code, 200)
        # LLM must receive the full multi-line claim, not just first line truncated at 110 chars
        self.assertIn("সভাপতি", captured["submitted_summary"])
        self.assertIn("রিমুভ", captured["submitted_summary"])
        # AI semantic review returning INSUFFICIENT must prevent false lexical-only SUPPORTED
        self.assertEqual(res.json()["result"]["verdict"], "UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
