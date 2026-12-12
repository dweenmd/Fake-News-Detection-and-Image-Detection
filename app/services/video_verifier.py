from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False


class VideoKeyframeExtractor:
    """
    Extracts representative evenly-spaced key-frames from uploaded short video clips
    for multimodal AI-generation and Reverse Image Search verification.
    Requires optional opencv-python-headless package.
    """

    @property
    def is_available(self) -> bool:
        return CV2_AVAILABLE

    def extract_keyframes(
        self,
        video_bytes: bytes,
        suffix: str = ".mp4",
        max_frames: Optional[int] = None,
    ) -> Tuple[Optional[float], List[Tuple[int, float, bytes]]]:
        """
        Returns (duration_seconds, [(frame_idx, timestamp_sec, jpeg_bytes), ...]).
        """
        if not CV2_AVAILABLE:
            raise RuntimeError(
                "OpenCV is not installed. Run 'pip install opencv-python-headless' to enable video key-frame verification."
            )

        target_frames = max(1, min(8, int(max_frames or settings.VIDEO_MAX_KEYFRAMES)))
        safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 6 else ".mp4"

        with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = Path(tmp.name)

        cap = None
        try:
            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                raise ValueError("Could not decode uploaded video file.")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            duration = round(total_frames / fps, 2) if (total_frames > 0 and fps > 0) else None

            if total_frames <= 0:
                # Fallback: grab first frame sequentially
                indices = [0]
            elif total_frames <= target_frames:
                indices = list(range(total_frames))
            else:
                step = total_frames / float(target_frames + 1)
                indices = [max(0, min(total_frames - 1, int(round(step * (i + 1))))) for i in range(target_frames)]

            extracted: List[Tuple[int, float, bytes]] = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                encoded_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if not encoded_ok:
                    continue
                ts = round(idx / fps, 2) if fps > 0 else float(len(extracted))
                extracted.append((idx, ts, buf.tobytes()))

            if not extracted:
                raise ValueError("No readable video frames could be extracted.")

            return duration, extracted
        finally:
            if cap is not None:
                cap.release()
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
