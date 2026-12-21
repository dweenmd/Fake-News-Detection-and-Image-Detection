from pathlib import Path
from typing import Dict, Optional

import numpy as np

from app.core.config import settings

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ort = None
    ORT_AVAILABLE = False

try:
    from tokenizers import Tokenizer
    TOKENIZERS_AVAILABLE = True
except ImportError:
    Tokenizer = None
    TOKENIZERS_AVAILABLE = False


class NLIVerifierService:
    """
    Lightweight ONNX INT8 Claim-vs-Evidence NLI verifier (no PyTorch required in production).
    Loads models/nli_int8/model_quantized.onnx + tokenizer.json when present.
    """

    LABELS = ("SUPPORTS", "NEUTRAL", "CONTRADICTS")

    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = Path(model_dir) if model_dir else (settings.MODELS_DIR / "nli_int8")
        self.session = None
        self.tokenizer = None
        self._load()

    def _load(self) -> None:
        if not (ORT_AVAILABLE and TOKENIZERS_AVAILABLE):
            return
        model_path = self.model_dir / "model_quantized.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        if not (model_path.exists() and tok_path.exists()):
            return
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.enable_mem_pattern = False
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.tokenizer = Tokenizer.from_file(str(tok_path))
            self.tokenizer.enable_truncation(max_length=256)
            self.tokenizer.enable_padding(length=256)
            print(f"[NLIVerifierService] Loaded INT8 NLI ONNX model from '{model_path}'")
        except Exception as exc:
            print(f"[NLIVerifierService] Could not load ONNX NLI model: {exc}")
            self.session = None
            self.tokenizer = None

    @property
    def is_ready(self) -> bool:
        return self.session is not None and self.tokenizer is not None

    def score_pair(self, premise: str, hypothesis: str) -> Optional[Dict[str, float]]:
        if not self.is_ready or not premise or not hypothesis:
            return None
        enc = self.tokenizer.encode(premise, hypothesis)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if any(inp.name == "token_type_ids" for inp in self.session.get_inputs()):
            inputs["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)

        logits = self.session.run(None, inputs)[0][0]
        exp_x = np.exp(logits - np.max(logits))
        probs = exp_x / np.sum(exp_x)
        top_idx = int(np.argmax(probs))
        return {
            "label": self.LABELS[top_idx],
            "supports": round(float(probs[0]) * 100.0, 2),
            "neutral": round(float(probs[1]) * 100.0, 2),
            "contradicts": round(float(probs[2]) * 100.0, 2),
        }
