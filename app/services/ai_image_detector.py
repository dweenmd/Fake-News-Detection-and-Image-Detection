from importlib.util import find_spec
from io import BytesIO
import threading
from typing import Any, Dict, List, Optional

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


AI_METADATA_MARKERS = {
    "midjourney": "Midjourney",
    "dall-e": "OpenAI DALL-E",
    "dall·e": "OpenAI DALL-E",
    "openai": "OpenAI Image Generator",
    "stable diffusion": "Stable Diffusion",
    "automatic1111": "Stable Diffusion (Automatic1111)",
    "comfyui": "ComfyUI / Stable Diffusion",
    "invokeai": "InvokeAI",
    "novelai": "NovelAI",
    "adobe firefly": "Adobe Firefly",
    "firefly": "Adobe Firefly",
    "made with google ai": "Google AI / Imagen",
    "google imagen": "Google Imagen",
    "trainedalgorithmicmedia": "C2PA Trained Algorithmic Media (AI)",
    "digitalcapture": None,
    "bing image creator": "Microsoft Designer / Bing Image Creator",
    "leonardo.ai": "Leonardo AI",
    "ideogram": "Ideogram AI",
    "flux.1": "Flux AI",
    "recraft": "Recraft AI",
}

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
    ):
        self.enable_hf = settings.ENABLE_HF_AI_IMAGE_DETECTOR if enable_hf is None else enable_hf
        self.hf_model_name = hf_model_name or settings.HF_AI_IMAGE_MODEL
        self._hf_clf = None
        self._hf_load_attempted = False
        self._hf_error: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def is_hf_available(self) -> bool:
        return bool(self.enable_hf and TRANSFORMERS_AVAILABLE)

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

    def _run_hf_classifier(self, img: "Image.Image") -> Optional[Dict[str, float]]:
        clf = self._ensure_hf_pipeline()
        if clf is None:
            return None

        try:
            rgb = img.convert("RGB")
            outputs = clf(rgb)
            if not isinstance(outputs, list) or not outputs:
                return None

            ai_score = 0.0
            real_score = 0.0
            for item in outputs:
                lbl = str(item.get("label", "")).lower()
                score = float(item.get("score", 0.0))
                if any(k in lbl for k in ("artificial", "ai", "fake", "generated", "synthetic")):
                    ai_score = max(ai_score, score)
                elif any(k in lbl for k in ("human", "real", "authentic", "natural")):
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
        except Exception as exc:
            self._hf_error = str(exc)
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

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                meta_scan = self._scan_metadata_and_c2pa(img, image_bytes)
                hf_scores = self._run_hf_classifier(img)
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
                mode = "huggingface_vit+metadata"
                model_name = f"{self.hf_model_name} + Metadata/C2PA"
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

        # Case 2: Deep Learning HuggingFace ViT model active
        if hf_scores:
            ai_prob = hf_scores["ai_probability"]
            real_prob = hf_scores["real_probability"]
            if ai_prob >= 65.0:
                label = "AI_GENERATED"
                conf = ai_prob
            elif real_prob >= 65.0:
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
                "detector_mode": "huggingface_vit",
                "model_name": self.hf_model_name,
                "metadata_signals": all_signals,
                "note": f"Analyzed with pretrained Vision Transformer model ({self.hf_model_name}).",
            }

        # Case 3: Graceful fallback (no AI metadata marker, HF ViT disabled or not installed)
        fallback_note = (
            "No explicit AI generator metadata found. Enable ENABLE_HF_AI_IMAGE_DETECTOR=true "
            "(with transformers + torch) for deep-learning AI-image classification."
        )
        if self.enable_hf and self._hf_error:
            fallback_note = f"Deep-learning AI detector unavailable ({self._hf_error}); fell back to metadata inspection."

        return {
            "label": "UNCERTAIN",
            "ai_probability": None,
            "real_probability": None,
            "confidence": None,
            "detector_mode": "metadata_only_fallback",
            "model_name": "EXIF/PNG/C2PA Inspector (ViT Offline)",
            "metadata_signals": all_signals or ["No AI generator signature or camera EXIF found (social platforms often strip metadata)."],
            "note": fallback_note,
        }
