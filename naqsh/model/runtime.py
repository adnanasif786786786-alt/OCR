"""Inference back-ends: ONNX Runtime CPU (default) and the NumPy reference."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..text.charset import Charset
from .crnn import CRNN, Decoded, ModelConfig, batch_lines, beam_decode, greedy_decode, prepare_line


class ModelMissingError(RuntimeError):
    """Raised when no trained model is available — never fall back to fake text."""


class Recognizer:
    """Common API: ``recognize(crops, ref_hs) -> list[Decoded]``."""

    cfg: ModelConfig
    charset: Charset
    info: dict

    def logits(self, x: np.ndarray, lens: np.ndarray) -> np.ndarray:  # T,N,V
        raise NotImplementedError

    def recognize(self, crops: list[np.ndarray], ref_hs: list[float | None] | None = None,
                  beam: int = 0, batch: int = 8) -> list[Decoded]:
        ref_hs = ref_hs or [None] * len(crops)
        out: list[Decoded] = [None] * len(crops)  # type: ignore
        prepared = [prepare_line(c, self.cfg, r) for c, r in zip(crops, ref_hs)]
        order = sorted(range(len(crops)), key=lambda i: prepared[i][0].shape[1])
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            x, lens = batch_lines([prepared[i][0] for i in idx], self.cfg)
            lg = self.logits(x, lens)
            for j, i in enumerate(idx):
                L = int(min(lens[j], lg.shape[0]))
                d = beam_decode(lg[:, j], L, self.charset, beam) if beam > 1 else greedy_decode(lg[:, j], L, self.charset)
                d.sx = prepared[i][1]  # type: ignore[attr-defined]
                d.net_w = prepared[i][0].shape[1]  # type: ignore[attr-defined]
                out[i] = d
        return out


class NumpyRecognizer(Recognizer):
    def __init__(self, model: CRNN):
        self.model = model
        model.train(False)
        self.cfg, self.charset = model.cfg, model.charset
        self.info = model.meta()

    @classmethod
    def load(cls, path) -> "NumpyRecognizer":
        import json
        from pathlib import Path
        r = cls(CRNN.load(path))
        mj = Path(path) / "model.json"
        if mj.exists():
            info = json.loads(mj.read_text(encoding="utf-8"))
            for k in ("model_version", "name", "calibration", "metrics"):
                if k in info:
                    r.info[k] = info[k]
        return r

    def logits(self, x, lens):
        return self.model.forward(x, lens)


class OnnxRecognizer(Recognizer):
    def __init__(self, onnx_path: str | Path, threads: int = 0):
        import onnxruntime as ort
        p = Path(onnx_path)
        if not p.exists():
            raise ModelMissingError(f"model file not found: {p}")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        meta = json.loads(self.sess.get_modelmeta().custom_metadata_map["naqsh_meta"])
        self.info = meta
        self.cfg = ModelConfig.from_json(meta["config"])
        self.charset = Charset.from_json(meta["charset"])
        if self.charset.hash != meta["vocab_hash"]:
            raise ValueError("vocabulary hash mismatch in ONNX model")

    def logits(self, x, lens):
        xn = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        T = x.shape[2] // self.cfg.wstride
        sl = np.minimum(np.maximum(lens, 1), T).astype(np.int32)
        return self.sess.run(["logits"], {"image": xn, "seq_lens": sl})[0]


def find_model(model_dir: str | Path) -> Path:
    """Locate the ONNX model in a model pack directory."""
    d = Path(model_dir)
    if d.is_file() and d.suffix == ".onnx":
        return d
    cands = sorted(d.glob("*.onnx")) if d.exists() else []
    if not cands:
        raise ModelMissingError(
            f"No trained recognition model in {d}. Train one (naqsh train) or import a model pack; "
            "the program never shows OCR text without a model.")
    return cands[0]


def load_recognizer(model_dir: str | Path, backend: str = "onnx") -> Recognizer:
    if backend == "numpy":
        d = Path(model_dir)
        if not (d / "weights.npz").exists():
            raise ModelMissingError(f"no NumPy checkpoint in {d}")
        return NumpyRecognizer.load(d)
    return OnnxRecognizer(find_model(model_dir))
