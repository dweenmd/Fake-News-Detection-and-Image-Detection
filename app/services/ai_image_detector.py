import base64
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import requests

from app.core.config import settings

try:
    from PIL import Image, ExifTags
    PIL_AVAILABLE = True
except ImportError:
    Image = None
    ExifTags = None
    PIL_AVAILABLE = False

hf_pipeline = None
TRANSFORMERS_AVAILABLE = find_spec("transformers") is not None
ORT_AVAILABLE = find_spec("onnxruntime") is not None
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


AI_METADATA_MARKERS = {
    "midjourney": "Midjourney",
    "dall-e": "OpenAI DALL-E",
    "dall·e": "OpenAI DALL-E",
    "openai": "OpenAI Image Generator",
    "chatgpt": "ChatGPT / OpenAI Image Generator",
    "gpt-image": "OpenAI GPT-Image",
    "stable diffusion": "Stable Diffusion",
    "automatic1111": "Stable Diffusion (Automatic1111)",
    "comfyui": "ComfyUI / Stable Diffusion",
    "invokeai": "InvokeAI",
    "novelai": "NovelAI",
    "adobe firefly": "Adobe Firefly",
    "firefly": "Adobe Firefly",
    "made with google ai": "Google AI / Imagen",
    "google imagen": "Google Imagen",
    "synthid": "Google SynthID / Imagen",
    "trainedalgorithmicmedia": "C2PA Trained Algorithmic Media (AI)",
    "digitalcapture": None,
    "bing image creator": "Microsoft Designer / Bing Image Creator",
    "leonardo.ai": "Leonardo AI",
    "ideogram": "Ideogram AI",
    "flux.1": "Flux AI",
    "recraft": "Recraft AI",
    "runwayml": "Runway AI",
    "kling ai": "Kling AI",
    "grok aurora": "Grok Aurora AI",
    "imagine with meta ai": "Meta AI",
}

AI_LABEL_TOKENS = {"artificial", "ai", "fake", "generated", "synthetic"}
REAL_LABEL_TOKENS = {"human", "hum", "real", "authentic", "natural"}

AI_PNG_INFO_KEYS = ("parameters", "prompt", "workflow", "sd-metadata", "Dream", "Comment")


class AIImageDetectorService:
    """
    Detects whether an uploaded image is AI-generated vs. a real photograph using:
    1. Metadata / EXIF / PNG chunk / C2PA AI-generator signature inspection (always available).
    2. Optional pretrained HuggingFace Vision Transformer classifier (when enabled & installed).
    """

    def __init__(
        self,
        enable_hf: Optional[bool] = None,
        hf_model_name: Optional[str] = None,
        hf_token: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
    ):
        self.enable_hf = settings.ENABLE_HF_AI_IMAGE_DETECTOR if enable_hf is None else enable_hf
        self.hf_model_name = hf_model_name or settings.HF_AI_IMAGE_MODEL
        self.hf_token = settings.HF_TOKEN if hf_token is None else hf_token
        self.gemini_api_key = settings.GEMINI_API_KEY if gemini_api_key is None else gemini_api_key
        # Keep Gemini Vision fallback active in production even when HF ViT is off,
        # while allowing tests passing enable_hf=False explicitly to stay deterministic/offline.
        self.enable_gemini = (enable_hf is not False) if gemini_api_key is None else bool(gemini_api_key)
        self._hf_clf = None
        self._hf_load_attempted = False
        self._onnx_sess = None
        self._onnx_load_attempted = False
        self._hf_error: Optional[str] = None
        self._gemini_error: Optional[str] = None
        self._unavailable_gemini_models: set = set()
        self._lock = threading.Lock()

    @staticmethod
    def _sanitize_error(exc: Exception) -> str:
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            code = exc.response.status_code
            if code == 402:
                return "HTTP 402 (Quota)"
            if code == 403:
                return "HTTP 403 (Forbidden)"
            if code == 429:
                return "HTTP 429 (Rate limit)"
            if code == 503:
                return "HTTP 503 (Busy)"
            return f"HTTP {code}"
        if isinstance(exc, requests.Timeout):
            return "Timed out"
        msg = re.sub(r"([?&](?:key|token)=)[^&\s]+", r"\1***", str(exc), flags=re.IGNORECASE)
        return msg[:60] or type(exc).__name__

    @property
    def is_hf_available(self) -> bool:
        onnx_exists = (settings.MODELS_DIR / "image_cnn.onnx").exists()
        return bool(
            (self.enable_hf and (TRANSFORMERS_AVAILABLE or self.hf_token or (ORT_AVAILABLE and onnx_exists)))
            or (self.enable_gemini and self.gemini_api_key)
        )

    def _ensure_hf_pipeline(self):
        if not self.enable_hf:
            return None
        if not TRANSFORMERS_AVAILABLE:
            self._hf_error = "transformers/torch not installed."
            return None
        if self._hf_clf is not None or self._hf_load_attempted:
            return self._hf_clf

        with self._lock:
            if self._hf_clf is not None or self._hf_load_attempted:
                return self._hf_clf
            self._hf_load_attempted = True
            try:
                global hf_pipeline
                if hf_pipeline is None:
                    from transformers import pipeline as _hf_pipeline
                    hf_pipeline = _hf_pipeline
                self._hf_clf = hf_pipeline("image-classification", model=self.hf_model_name)
                print(f"[AIImageDetectorService] Loaded HuggingFace AI-image model: {self.hf_model_name}")
            except Exception as exc:
                self._hf_error = str(exc)
                print(f"[AIImageDetectorService] Warning: could not load HF model '{self.hf_model_name}': {exc}")
                self._hf_clf = None
        return self._hf_clf

    def _scan_metadata_and_c2pa(self, img: "Image.Image", image_bytes: bytes) -> Dict[str, Any]:
        ai_signals: List[str] = []
        camera_signals: List[str] = []
        has_c2pa_box = False

        # 1. Inspect PNG/WebP/JPEG info dictionary (Common for Stable Diffusion / ComfyUI / Midjourney)
        info = getattr(img, "info", {}) or {}
        combined_text_parts: List[str] = []

        for key, val in info.items():
            key_str = str(key)
            if isinstance(val, (bytes, bytearray)):
                try:
                    val_str = val.decode("utf-8", errors="ignore")[:4000]
                except Exception:
                    val_str = ""
            else:
                val_str = str(val)[:4000]

            if key_str in AI_PNG_INFO_KEYS and val_str.strip():
                if any(tok in val_str.lower() for tok in ("steps:", "sampler:", "cfg scale:", "negative prompt", "ksampler", "checkpoint")):
                    ai_signals.append(f"Generative AI prompt/workflow chunk found in image metadata ('{key_str}').")
            combined_text_parts.append(f"{key_str}: {val_str}")

        # 2. Inspect EXIF tags
        try:
            exif = img.getexif()
            if exif:
                make = None
                model = None
                dt_orig = None
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id)) if ExifTags else str(tag_id)
                    val_str = str(val).strip()
                    combined_text_parts.append(f"{tag_name}: {val_str}")
                    if tag_name == "Make" and val_str:
                        make = val_str
                    elif tag_name == "Model" and val_str:
                        model = val_str
                    elif tag_name == "DateTimeOriginal" and val_str:
                        dt_orig = val_str
                if make or model:
                    camera_signals.append(f"Camera EXIF hardware signature present ({' '.join(filter(None, [make, model]))}).")
                if dt_orig:
                    camera_signals.append(f"Original capture timestamp in EXIF ({dt_orig}).")
        except Exception:
            pass

        # 3. Inspect raw header/trailer bytes for C2PA / XMP / generator markers (bounded scan)
        head_tail = image_bytes[:65536] + (image_bytes[-32768:] if len(image_bytes) > 65536 else b"")
        raw_lower = head_tail.decode("latin-1", errors="ignore").lower()
        if "c2pa" in raw_lower or "jumb" in raw_lower:
            has_c2pa_box = True

        haystack = (" ".join(combined_text_parts)).lower() + " " + raw_lower
        detected_generators = set()
        for marker, label in AI_METADATA_MARKERS.items():
            if label and marker in haystack:
                detected_generators.add(label)

        for gen in sorted(detected_generators):
            ai_signals.append(f"AI generator signature detected in metadata/header: {gen}.")

        if has_c2pa_box and not detected_generators:
            camera_signals.append("C2PA Content Credentials container present (verify provenance chain).")

        return {
            "ai_signals": ai_signals,
            "camera_signals": camera_signals,
            "has_c2pa": has_c2pa_box,
        }

    @staticmethod
    def _parse_classification_scores(outputs: Any) -> Optional[Dict[str, float]]:
        if not isinstance(outputs, list) or not outputs:
            return None

        ai_score = 0.0
        real_score = 0.0
        for item in outputs:
            if not isinstance(item, dict):
                continue
            lbl = str(item.get("label", "")).lower().strip()
            tokens = {t for t in re.split(r"[^a-z0-9]+", lbl) if t}
            score = float(item.get("score", 0.0))
            if tokens & AI_LABEL_TOKENS:
                ai_score = max(ai_score, score)
            elif tokens & REAL_LABEL_TOKENS:
                real_score = max(real_score, score)

        if ai_score == 0.0 and real_score == 0.0:
            return None
        if real_score == 0.0:
            real_score = max(0.0, 1.0 - ai_score)
        if ai_score == 0.0:
            ai_score = max(0.0, 1.0 - real_score)

        total = ai_score + real_score
        if total > 0:
            ai_score /= total
            real_score /= total

        return {
            "ai_probability": round(ai_score * 100.0, 2),
            "real_probability": round(real_score * 100.0, 2),
        }

    def _ensure_onnx_session(self):
        if not self.enable_hf or not ORT_AVAILABLE:
            return None
        if self._onnx_sess is not None or self._onnx_load_attempted:
            return self._onnx_sess
        onnx_path = settings.MODELS_DIR / "image_cnn.onnx"
        with self._lock:
            if self._onnx_sess is not None or self._onnx_load_attempted:
                return self._onnx_sess
            self._onnx_load_attempted = True
            if not onnx_path.exists():
                return None
            try:
                import onnxruntime as ort
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 1
                sess_opts.inter_op_num_threads = 1
                sess_opts.enable_cpu_mem_arena = False
                sess_opts.enable_mem_pattern = False
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self._onnx_sess = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                print(f"[AIImageDetectorService] Loaded MobileNetV3 ONNX model: {onnx_path}")
            except Exception as exc:
                print(f"[AIImageDetectorService] Warning: could not load ONNX CNN: {exc}")
                self._onnx_sess = None
        return self._onnx_sess

    def _run_onnx_cnn_classifier(self, img: "Image.Image") -> Optional[Dict[str, float]]:
        sess = self._ensure_onnx_session()
        if sess is None:
            return None
        try:
            rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            chw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            logits = sess.run(None, {"input": chw})[0][0]
            exp_x = np.exp(logits - np.max(logits))
            probs = exp_x / np.sum(exp_x)
            real_p = round(float(probs[0]) * 100.0, 2)
            ai_p = round(float(probs[1]) * 100.0, 2)
            return {"ai_probability": ai_p, "real_probability": real_p}
        except Exception:
            return None

    def _run_hf_classifier(self, img: "Image.Image") -> Optional[Dict[str, float]]:
        clf = self._ensure_hf_pipeline()
        if clf is None:
            return None

        try:
            rgb = img.convert("RGB")
            outputs = clf(rgb)
            return self._parse_classification_scores(outputs)
        except Exception as exc:
            self._hf_error = str(exc)
            return None

    def _run_hf_inference_api(self, image_bytes: bytes, timeout: int = 8) -> Optional[Dict[str, Any]]:
        if not self.enable_hf or not self.hf_token:
            return None
        url = f"https://router.huggingface.co/hf-inference/models/{self.hf_model_name}"
        headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "application/octet-stream",
        }
        try:
            resp = requests.post(url, headers=headers, data=image_bytes, timeout=timeout)
            resp.raise_for_status()
            parsed = self._parse_classification_scores(resp.json())
            return parsed
        except Exception as exc:
            self._hf_error = f"HF Router: {self._sanitize_error(exc)}"
            return None

    def _run_gemini_vision_classifier(self, img: "Image.Image", timeout: int = 9) -> Optional[Dict[str, Any]]:
        if not self.enable_gemini or not self.gemini_api_key:
            return None
        try:
            buf = BytesIO()
            rgb = img.convert("RGB")
            if max(rgb.size) > 1024:
                rgb = rgb.copy()
                rgb.thumbnail((1024, 1024))
            rgb.save(buf, format="JPEG", quality=88)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as exc:
            self._gemini_error = f"Image encode failed: {type(exc).__name__}"
            return None

        prompt = (
            "Analyze this image strictly for signs of AI generation vs authentic camera photography "
            "(lighting physics, skin/hair/fabric micro-texture, anatomy/hands/eyes, background coherence, "
            "rendered text artifacts, synthetic smoothness) AND whether a real photo shows obvious digital editing/splicing. "
            "Return ONLY valid JSON with keys: "
            '{"ai_probability": 0-100, "real_probability": 0-100, "manipulation_suspected": false}.'
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 150,
                "responseMimeType": "application/json",
            },
        }

        candidates_models: List[str] = []
        for m in (
            settings.GEMINI_MODEL,
            "gemini-3.1-flash-lite",
            "gemini-3.1-flash-lite-preview",
            "gemini-3-flash-preview",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-flash-latest",
        ):
            if m and m not in candidates_models and m not in self._unavailable_gemini_models:
                candidates_models.append(m)
        if not candidates_models:
            candidates_models = [settings.GEMINI_MODEL or "gemini-3.1-flash-lite"]

        for model_id in candidates_models:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_id}:generateContent?key={self.gemini_api_key}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=timeout)
                if resp.status_code == 404:
                    self._unavailable_gemini_models.add(model_id)
                    self._gemini_error = f"Gemini: HTTP 404"
                    continue
                if resp.status_code in (429, 503):
                    self._gemini_error = f"Gemini: HTTP {resp.status_code} (Busy)"
                    continue
                if resp.status_code == 400 and "responseMimeType" in resp.text:
                    payload_plain = {
                        "contents": payload["contents"],
                        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 150},
                    }
                    resp = requests.post(url, json=payload_plain, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    self._gemini_error = "Gemini Vision: empty candidates"
                    break
                parts = (candidates[0].get("content") or {}).get("parts") or []
                raw_text = " ".join(str(p.get("text", "")) for p in parts).strip()
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE)
                m = re.search(r"\{[\s\S]*?\}", cleaned)
                if not m:
                    self._gemini_error = "Gemini Vision: invalid JSON output"
                    break
                parsed = json.loads(m.group(0))
                ai_p = max(0.0, min(100.0, float(parsed.get("ai_probability", 0.0))))
                real_p = max(0.0, min(100.0, float(parsed.get("real_probability", 100.0 - ai_p))))
                total = ai_p + real_p
                if total <= 0:
                    self._gemini_error = "Gemini Vision: zero score output"
                    break
                ai_p = round((ai_p / total) * 100.0, 2)
                real_p = round(100.0 - ai_p, 2)
                self._gemini_error = None
                return {
                    "ai_probability": ai_p,
                    "real_probability": real_p,
                    "manipulation_suspected": bool(parsed.get("manipulation_suspected", False)),
                    "model_used": model_id,
                }
            except requests.Timeout as exc:
                self._gemini_error = f"Gemini: {self._sanitize_error(exc)}"
                continue
            except Exception as exc:
                self._gemini_error = f"Gemini: {self._sanitize_error(exc)}"
                break
        return None

    def analyze(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Returns a structured AI-generation assessment dictionary matching AIGenerationAnalysis schema.
        """
        if not PIL_AVAILABLE:
            return {
                "label": "UNCERTAIN",
                "ai_probability": None,
                "real_probability": None,
                "confidence": None,
                "detector_mode": "unavailable",
                "model_name": None,
                "metadata_signals": [],
                "note": "Pillow is required for AI image inspection.",
            }

        self._hf_error = None
        self._gemini_error = None
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                meta_scan = self._scan_metadata_and_c2pa(img, image_bytes)
                detector_backend = "huggingface_vit"
                detector_model = self.hf_model_name
                hf_scores = self._run_hf_classifier(img)
                if hf_scores is None and self.enable_hf and self.hf_token:
                    hf_scores = self._run_hf_inference_api(image_bytes)
                    if hf_scores is not None:
                        detector_backend = "huggingface_inference_api"
                if hf_scores is None and self.enable_gemini and self.gemini_api_key:
                    hf_scores = self._run_gemini_vision_classifier(img)
                    if hf_scores is not None:
                        detector_backend = "gemini_vision"
                        detector_model = str(hf_scores.get("model_used") or settings.GEMINI_MODEL)
                if hf_scores is None and self.enable_hf:
                    hf_scores = self._run_onnx_cnn_classifier(img)
                    if hf_scores is not None:
                        detector_backend = "mobilenetv3_onnx"
                        detector_model = "MobileNetV3-Small ONNX (Local CNN)"
        except Exception as exc:
            return {
                "label": "UNCERTAIN",
                "ai_probability": None,
                "real_probability": None,
                "confidence": None,
                "detector_mode": "error",
                "model_name": None,
                "metadata_signals": [],
                "note": f"Could not inspect image for AI generation: {exc}",
                "error": str(exc),
            }

        ai_signals: List[str] = meta_scan["ai_signals"]
        camera_signals: List[str] = meta_scan["camera_signals"]
        all_signals = ai_signals + camera_signals

        # Case 1: Explicit AI generator signature found in metadata / C2PA
        if ai_signals:
            ai_prob = 95.0
            mode = "metadata_signature"
            model_name = "EXIF/PNG/C2PA AI Signature Inspector"
            if hf_scores:
                ai_prob = round(max(92.0, (ai_prob * 0.6) + (hf_scores["ai_probability"] * 0.4)), 2)
                mode = f"{detector_backend}+metadata"
                model_name = f"{detector_model} + Metadata/C2PA"
            real_prob = round(max(0.0, 100.0 - ai_prob), 2)
            return {
                "label": "AI_GENERATED",
                "ai_probability": ai_prob,
                "real_probability": real_prob,
                "confidence": ai_prob,
                "detector_mode": mode,
                "model_name": model_name,
                "metadata_signals": all_signals,
                "note": "Explicit generative AI metadata or C2PA provenance marker was detected in the file.",
            }

        # Case 2: Deep Learning / Vision AI classifier active
        if hf_scores:
            ai_prob = hf_scores["ai_probability"]
            real_prob = hf_scores["real_probability"]
            if ai_prob >= 60.0:
                label = "AI_GENERATED"
                conf = ai_prob
            elif real_prob >= 70.0:
                label = "LIKELY_REAL"
                conf = real_prob
            else:
                label = "UNCERTAIN"
                conf = round(max(ai_prob, real_prob), 2)

            return {
                "label": label,
                "ai_probability": ai_prob,
                "real_probability": real_prob,
                "confidence": conf,
                "detector_mode": detector_backend,
                "model_name": detector_model,
                "metadata_signals": all_signals,
                "manipulation_suspected": bool(hf_scores.get("manipulation_suspected", False)),
                "note": "Analyzed with deep-learning AI-image classifier.",
                "error": None,
            }

        # Case 3: Graceful fallback (no AI metadata marker, HF ViT / Gemini Vision unavailable or errored)
        errors = [e for e in (self._hf_error, self._gemini_error) if e]
        error_summary = "; ".join(errors) if errors else None
        fallback_note = (
            "No AI generator metadata found; deep-learning detector is currently unavailable."
            if errors
            else "No AI generator metadata found (deep-learning detector offline)."
        )

        return {
            "label": "UNCERTAIN",
            "ai_probability": None,
            "real_probability": None,
            "confidence": None,
            "detector_mode": "metadata_only_fallback",
            "model_name": "EXIF/PNG/C2PA Inspector (ViT Offline)",
            "metadata_signals": all_signals or ["No AI generator signature or camera EXIF found (social platforms often strip metadata)."],
            "note": fallback_note,
            "error": error_summary,
        }
