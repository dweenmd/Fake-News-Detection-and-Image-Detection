from io import BytesIO
import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    np = None
    NUMPY_AVAILABLE = False

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    joblib = None
    JOBLIB_AVAILABLE = False

try:
    from PIL import Image, ImageChops, ImageFilter, ExifTags
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

FEATURE_COLS = ["ela_mean", "ela_std", "ela_max", "high_error_ratio"]
EXTENDED_FEATURE_COLS = [
    "ela_mean",
    "ela_std",
    "ela_max",
    "high_error_ratio",
    "edge_mean",
    "edge_std",
    "sat_mean",
    "sat_std",
    "val_std",
]
HIGH_ERROR_THRESHOLD = 25.0

SAFE_EXIF_TAGS = {
    "Make",
    "Model",
    "Software",
    "DateTime",
    "DateTimeOriginal",
    "DateTimeDigitized",
    "Orientation",
    "ColorSpace",
    "ExifImageWidth",
    "ExifImageHeight",
}

EDITING_SOFTWARE_MARKERS = (
    "photoshop",
    "gimp",
    "lightroom",
    "canva",
    "picsart",
    "snapseed",
    "affinity",
    "pixlr",
)


class ImageDetectorService:
    def __init__(self, quality: int = 90, model_path: Optional[str] = None):
        self.quality = quality
        project_root = Path(__file__).resolve().parents[2]
        candidate_paths = [
            project_root / "models" / "image_forensics_model.joblib",
            project_root / "image_forensics_model.joblib",
        ]

        if model_path:
            self.model_path = Path(model_path)
        else:
            resolved = None
            for p in candidate_paths:
                if p.exists():
                    resolved = p
                    break
            self.model_path = resolved or candidate_paths[1]

        self.model = self._load_model()

    def _load_model(self):
        if not JOBLIB_AVAILABLE:
            return None
        if self.model_path.exists():
            try:
                model = joblib.load(self.model_path)
                print(f"[ImageDetectorService] Loaded Image Forensics model from '{self.model_path}'")
                return model
            except Exception as exc:
                print(
                    f"[ImageDetectorService] Warning: failed to load model "
                    f"'{self.model_path}' ({exc}). Falling back to heuristic baseline."
                )
        return None

    def _extract_safe_metadata(self, img: "Image.Image", byte_size: int) -> Dict[str, Any]:
        """Extracts non-sensitive technical metadata and safe EXIF headers."""
        meta: Dict[str, Any] = {
            "format": img.format or "UNKNOWN",
            "color_mode": img.mode,
            "file_size_kb": round(byte_size / 1024.0, 2),
            "has_icc_profile": bool(img.info.get("icc_profile")),
        }

        dpi = img.info.get("dpi")
        if isinstance(dpi, (tuple, list)) and len(dpi) >= 2:
            meta["dpi"] = f"{int(round(dpi[0]))}x{int(round(dpi[1]))}"

        try:
            exif = img.getexif()
            if exif:
                exif_summary: Dict[str, str] = {}
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if tag_name in SAFE_EXIF_TAGS and val is not None:
                        exif_summary[tag_name] = str(val).strip()[:120]
                if exif_summary:
                    meta["exif"] = exif_summary
        except Exception:
            pass

        return meta

    def _compute_ela_core(
        self, image_bytes: bytes, quality: Optional[int] = None, render_ela_png: bool = False
    ) -> Tuple[dict, Dict[str, Any], Optional[bytes]]:
        if not PIL_AVAILABLE:
            raise RuntimeError("Pillow is not installed. Install requirements.txt (pip install pillow).")
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy is not installed. Install requirements.txt.")

        target_quality = quality if quality is not None else self.quality

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                original_format = img.format or "UNKNOWN"
                metadata = self._extract_safe_metadata(img, len(image_bytes))
                rgb_img = img.convert("RGB")
                width, height = rgb_img.size
                # Cap working resolution to 1024px to prevent 512MB OOM spikes on Render Free Tier
                if max(width, height) > 1024:
                    rgb_img.thumbnail((1024, 1024))

                # Re-compress in memory without writing temporary files to disk
                buffer = BytesIO()
                rgb_img.save(buffer, format="JPEG", quality=target_quality)
                buffer.seek(0)

                with Image.open(buffer) as recompressed_img:
                    diff_img = ImageChops.difference(rgb_img, recompressed_img.convert("RGB"))
                    diff_arr = np.asarray(diff_img, dtype=np.float32)

                # Additional edge & HSV statistics aligned with scripts/collect_ela_dataset.py
                edges = rgb_img.convert("L").filter(ImageFilter.FIND_EDGES)
                edge_arr = np.asarray(edges, dtype=np.float32)
                hsv_arr = np.asarray(rgb_img.convert("HSV"), dtype=np.float32)
                sat_channel = hsv_arr[:, :, 1] / 255.0
                val_channel = hsv_arr[:, :, 2] / 255.0
        except Exception as exc:
            raise ValueError(f"Invalid or unreadable image bytes: {exc}") from exc

        pixel_error = diff_arr.mean(axis=2)
        ela_mean = float(np.mean(pixel_error))
        ela_std = float(np.std(pixel_error))
        ela_max = float(np.max(pixel_error))
        high_error_ratio = float(np.mean(pixel_error >= HIGH_ERROR_THRESHOLD))

        features = {
            "format": original_format,
            "width": int(width),
            "height": int(height),
            "quality": int(target_quality),
            "ela_mean": round(ela_mean, 4),
            "ela_std": round(ela_std, 4),
            "ela_max": round(ela_max, 2),
            "high_error_ratio": round(high_error_ratio, 5),
            "edge_mean": round(float(np.mean(edge_arr)), 4),
            "edge_std": round(float(np.std(edge_arr)), 4),
            "sat_mean": round(float(np.mean(sat_channel)), 4),
            "sat_std": round(float(np.std(sat_channel)), 4),
            "val_std": round(float(np.std(val_channel)), 4),
        }

        ela_png_bytes: Optional[bytes] = None
        if render_ela_png:
            # Use 99.5th percentile instead of absolute max so single outlier edge pixels
            # do not crush the entire ELA heatmap to black.
            ref_chan = float(np.percentile(diff_arr, 99.5)) if diff_arr.size > 0 else 0.0
            if ref_chan <= 0.0:
                ref_chan = float(np.max(diff_arr)) if diff_arr.size > 0 else 0.0
            gain = 18.0 if ref_chan <= 0.0 else min(32.0, max(10.0, 220.0 / ref_chan))
            scaled = np.clip(diff_arr * gain, 0, 255).astype(np.uint8)
            ela_vis = Image.fromarray(scaled, mode="RGB")
            out_buf = BytesIO()
            ela_vis.save(out_buf, format="PNG")
            ela_png_bytes = out_buf.getvalue()

        del diff_arr, edge_arr, hsv_arr, pixel_error
        gc.collect()

        return features, metadata, ela_png_bytes

    def compute_ela_features(self, image_bytes: bytes, quality: Optional[int] = None) -> dict:
        features, _, _ = self._compute_ela_core(image_bytes=image_bytes, quality=quality, render_ela_png=False)
        return features

    def _predict_with_heuristic(self, features: dict) -> dict:
        ela_mean = features["ela_mean"]
        ela_std = features["ela_std"]
        high_error_ratio = features["high_error_ratio"]

        score = 0
        if ela_mean >= 2.0:
            score += 1
        if ela_std >= 5.0:
            score += 1
        if high_error_ratio >= 0.02:
            score += 1

        is_edited = score >= 2
        confidence = round(min(92.0, max(55.0, 55.0 + score * 12.0)), 2)

        return {
            "verdict": "POTENTIALLY EDITED (BASELINE)" if is_edited else "LIKELY AUTHENTIC (BASELINE)",
            "mode": "heuristic_baseline",
            "confidence": confidence,
            "features": features,
            "note": "Baseline ELA forensic analysis; prior JPEG re-compression or format differences can influence error values.",
        }

    def _resolve_model_feature_cols(self) -> List[str]:
        """Selects 4-feature or 9-feature columns dynamically based on the loaded sklearn model."""
        if self.model is not None:
            if hasattr(self.model, "feature_names_in_"):
                cols = [str(c) for c in self.model.feature_names_in_]
                if cols:
                    return cols
            if hasattr(self.model, "n_features_in_"):
                if int(self.model.n_features_in_) == len(EXTENDED_FEATURE_COLS):
                    return list(EXTENDED_FEATURE_COLS)
        return list(FEATURE_COLS)

    def _predict_with_ml(self, features: dict) -> dict:
        if not NUMPY_AVAILABLE:
            return self._predict_with_heuristic(features)

        cols = self._resolve_model_feature_cols()
        row = np.array([[float(features[col]) for col in cols]], dtype=np.float32)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            pred = int(self.model.predict(row)[0])

            confidence = 75.0
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(row)[0]
                confidence = round(float(np.max(probs)) * 100, 2)

        is_edited = pred == 1
        uses_extended = len(cols) == len(EXTENDED_FEATURE_COLS)
        mode_name = "ml_random_forest_extended" if uses_extended else "ml_logistic_regression"
        note_text = (
            "Classified using trained 9-feature ELA + Edge/HSV ML pipeline."
            if uses_extended
            else "Classified using trained ELA LogisticRegression pipeline."
        )
        return {
            "verdict": "POTENTIALLY EDITED" if is_edited else "LIKELY AUTHENTIC",
            "mode": mode_name,
            "confidence": confidence,
            "features": features,
            "note": note_text,
        }

    def predict(self, image_bytes: bytes, quality: Optional[int] = None) -> dict:
        features = self.compute_ela_features(image_bytes=image_bytes, quality=quality)

        if self.model is not None:
            try:
                return self._predict_with_ml(features)
            except Exception as exc:
                print(
                    f"[ImageDetectorService] Warning: ML prediction failed ({exc}). "
                    "Using heuristic baseline."
                )

        return self._predict_with_heuristic(features)

    def analyze_for_report(self, image_bytes: bytes, quality: Optional[int] = None) -> dict:
        """
        Full forensic inspection returning ELA features, safe EXIF/technical metadata,
        rendered ELA visualization PNG bytes, and cautious non-binary forensic indicators.
        """
        features, metadata, ela_png_bytes = self._compute_ela_core(
            image_bytes=image_bytes, quality=quality, render_ela_png=True
        )

        raw_result: Dict[str, Any]
        if self.model is not None:
            try:
                raw_result = self._predict_with_ml(features)
            except Exception as exc:
                print(f"[ImageDetectorService] ML fallback ({exc}); using heuristic.")
                raw_result = self._predict_with_heuristic(features)
        else:
            raw_result = self._predict_with_heuristic(features)

        verdict_upper = str(raw_result.get("verdict", "")).upper()
        anomaly_flagged = "EDITED" in verdict_upper or "SUSPICIOUS" in verdict_upper

        detected_anomalies: List[str] = []
        manipulation_indicators: List[str] = []

        if features["ela_mean"] >= 2.0:
            detected_anomalies.append(
                f"Elevated global mean compression delta (ela_mean = {features['ela_mean']})."
            )
        if features["ela_std"] >= 5.0:
            detected_anomalies.append(
                f"Uneven spatial error variance across blocks (ela_std = {features['ela_std']})."
            )
        if features["high_error_ratio"] >= 0.02:
            pct = round(features["high_error_ratio"] * 100, 2)
            detected_anomalies.append(
                f"Localized high-error pixel cluster concentration ({pct}% of pixels >= {HIGH_ERROR_THRESHOLD})."
            )

        exif_data = metadata.get("exif", {})
        software_tag = str(exif_data.get("Software", "")).lower()
        if software_tag:
            if any(marker in software_tag for marker in EDITING_SOFTWARE_MARKERS):
                manipulation_indicators.append(
                    f"Post-processing software header found in EXIF metadata ('{exif_data.get('Software')}')."
                )
            else:
                detected_anomalies.append(
                    f"Encoder software signature recorded in metadata ('{exif_data.get('Software')}')."
                )

        if features["format"] != "JPEG":
            detected_anomalies.append(
                f"Source format is {features['format']}; converting non-JPEG uploads to JPEG during ELA introduces baseline quantization noise."
            )

        if anomaly_flagged:
            if not detected_anomalies:
                detected_anomalies.append(
                    "ML image forensics classifier flagged statistical edge, color, or compression pattern anomaly."
                )
            manipulation_indicators.append(
                "Error Level Analysis indicates localized compression inconsistency that warrants manual visual inspection."
            )
            manipulation_indicators.append(
                "Important caveat: ELA compression anomalies alone do not conclusively prove malicious manipulation (resaving, cropping, or social platform re-encoding can produce similar artifacts)."
            )
            forensic_assessment = (
                "Compression inconsistencies were detected across parts of the frame. Inspect bright regions in the "
                "ELA Visualization alongside surrounding edges before drawing conclusions."
            )
            review_badge = "Review Required"
        else:
            if not detected_anomalies:
                detected_anomalies.append("Uniform error level distribution across the image canvas.")
            manipulation_indicators.append(
                "No strong JPEG error-level tampering indicators were flagged; note that clean ELA does not exclude all forms of editing or AI generation."
            )
            forensic_assessment = (
                "Error variance appears relatively uniform at the tested quality setting with no concentrated "
                "re-compression discrepancy flagged."
            )
            review_badge = "No Strong Anomaly"

        return {
            **raw_result,
            "metadata": metadata,
            "ela_png_bytes": ela_png_bytes,
            "anomaly_flagged": anomaly_flagged,
            "detected_anomalies": detected_anomalies,
            "manipulation_indicators": manipulation_indicators,
            "forensic_assessment": forensic_assessment,
            "review_badge": review_badge,
        }
