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
from app.services.retriever import RetrieverService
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

        first = self.client.post(
            "/api/verify/image",
            files={"file": ("orig.jpg", img1, "image/jpeg")},
            data={"claim_text": "আজকের ঘটনার ছবি"},
        )
        self.assertEqual(first.status_code, 200)
        self.assertFalse(first.json()["image_forensics"]["reverse_image"]["recycled_media_suspected"])

        second = self.client.post(
            "/api/verify/image",
            files={"file": ("reused.jpg", img2, "image/jpeg")},
            data={"claim_text": "আজকের নতুন ভাইরাল ছবি"},
        )
        self.assertEqual(second.status_code, 200)
        sec_data = second.json()
        rev = sec_data["image_forensics"]["reverse_image"]
        self.assertTrue(rev["recycled_media_suspected"])
        self.assertGreaterEqual(len(rev["local_duplicates"]), 1)
        self.assertEqual(sec_data["result"]["verdict"], "MISLEADING")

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


if __name__ == "__main__":
    unittest.main()
