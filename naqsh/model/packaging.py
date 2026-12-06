"""Model packs: best checkpoint → ONNX + model.json, with NumPy↔ONNX parity check."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from ..data.schema import TRAINABLE
from .crnn import CRNN, batch_lines, greedy_decode, prepare_line
from .onnx_export import export_onnx


def export_pack(ckpt_dir: str | Path, out_dir: str | Path, name: str = "naqsh-ur-ar",
                parity_samples: list | None = None, metrics: dict | None = None,
                calib_dataset: str | None = None) -> dict:
    ckpt_dir, out_dir = Path(ckpt_dir), Path(out_dir)
    m = CRNN.load(ckpt_dir)
    meta_in = getattr(m, "meta_loaded", {})
    version = f"{name}-{m.weights_hash()[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # the version string must be inside the ONNX metadata as well
    orig_meta = m.meta

    def meta_with_version(extra=None):
        d = orig_meta(extra)
        d["model_version"] = version
        d["name"] = name
        d["source_step"] = meta_in.get("step")
        return d

    m.meta = meta_with_version  # type: ignore[assignment]
    calib = None
    if calib_dataset:
        from ..eval.evaluate import calibrate
        from .runtime import NumpyRecognizer
        calib = calibrate(NumpyRecognizer(m), calib_dataset, "val")
        base_meta = m.meta

        def meta_with_calib(extra=None):
            d = base_meta(extra)
            d["calibration"] = calib
            return d
        m.meta = meta_with_calib  # type: ignore[assignment]
    onnx_path = export_onnx(m, out_dir / "model.onnx")
    parity = parity_check(m, onnx_path, parity_samples or [])
    info = m.meta({"parity": parity, "metrics": metrics or {}, "train_meta": {
        k: meta_in.get(k) for k in ("step", "best_val_cer", "train_config", "preprocessing", "val_report")}})
    info["exported_on"] = {"python": platform.python_version(), "machine": platform.machine()}
    (out_dir / "model.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    # also drop the NumPy checkpoint (weights.npz + meta.json, ~2 MB) so the
    # reference back-end and further training work from the pack too
    m.save(out_dir)
    return info


def parity_check(model: CRNN, onnx_path: Path, samples: list) -> dict:
    """Run the same inputs through NumPy and ONNX Runtime and compare."""
    from .runtime import OnnxRecognizer
    ort = OnnxRecognizer(onnx_path)
    rng = np.random.default_rng(0)
    crops = [s.crop for s in samples[:24]] or [(rng.random((60, 400)) * 255).astype(np.uint8)]
    refs = [getattr(s, "ref_h", None) for s in samples[:24]] or [None]
    arrs = [prepare_line(c, model.cfg, r)[0] for c, r in zip(crops, refs)]
    max_diff, same_text = 0.0, 0
    for a in arrs:
        x, lens = batch_lines([a], model.cfg)
        l1 = model.forward(x, lens)
        l2 = ort.logits(x, lens)
        max_diff = max(max_diff, float(np.abs(l1 - l2).max()))
        t1 = greedy_decode(l1[:, 0], int(lens[0]), model.charset).text
        t2 = greedy_decode(l2[:, 0], int(lens[0]), model.charset).text
        same_text += int(t1 == t2)
    return {"samples": len(arrs), "max_abs_logit_diff": max_diff, "identical_text": same_text,
            "ok": same_text == len(arrs) and max_diff < 1e-2}
