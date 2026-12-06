"""Line recogniser: CNN feature extractor → BiLSTM encoder → CTC head.

Input: one whole text line, height-normalised, aspect ratio kept (optionally
stretched horizontally by ``xscale``), mirrored so that column 0 is the right
edge of the line — the network therefore traverses features right-to-left
and the CTC target is the *sweep order* (see naqsh.text.bidi).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..text.bidi import sweep_to_logical
from ..text.charset import Charset
from ..text.normalize import normalize_target
from . import nn


@dataclass
class ModelConfig:
    height: int = 48
    channels: tuple = (16, 32, 64, 96)
    pools: tuple = ((2, 2), (2, 2), (2, 1), (2, 1))
    lstm_hidden: int = 128
    lstm_layers: int = 1
    dropout: float = 0.2
    xscale: float = 1.0
    max_width: int = 3000

    @property
    def wstride(self) -> int:
        s = 1
        for _, kw in self.pools:
            s *= kw
        return s

    @property
    def hout(self) -> int:
        h = self.height
        for kh, _ in self.pools:
            h //= kh
        return h

    def to_json(self) -> dict:
        d = asdict(self)
        d["channels"] = list(self.channels)
        d["pools"] = [list(p) for p in self.pools]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        d["channels"] = tuple(d["channels"])
        d["pools"] = tuple(tuple(p) for p in d["pools"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def prepare_line(crop: np.ndarray, cfg: ModelConfig, ref_h: float | None = None) -> tuple[np.ndarray, float]:
    """uint8 ink crop (0 = paper) → float32 (H, W) mirrored, W multiple of stride.

    Returns (array, sx) where sx is the horizontal scale original→network.
    """
    if crop.ndim == 3:
        crop = crop.max(axis=2)
    h, w = crop.shape
    h = max(h, 1)
    sy = cfg.height / h
    sx = cfg.height / float(ref_h or h) * cfg.xscale
    nw = int(round(w * sx))
    nw = max(cfg.wstride * 2, min(nw, cfg.max_width))
    sx = nw / max(w, 1)
    img = cv2.resize(crop, (nw, cfg.height), interpolation=cv2.INTER_AREA if sy < 1 else cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = img[:, ::-1]
    pad = (-nw) % cfg.wstride
    if pad:
        img = np.pad(img, ((0, 0), (0, pad)))
    return np.ascontiguousarray(img), sx


def batch_lines(arrs: list[np.ndarray], cfg: ModelConfig) -> tuple[np.ndarray, np.ndarray]:
    W = max(a.shape[1] for a in arrs)
    x = np.zeros((len(arrs), cfg.height, W, 1), np.float32)
    lens = np.zeros(len(arrs), np.int64)
    for i, a in enumerate(arrs):
        x[i, :, :a.shape[1], 0] = a
        lens[i] = a.shape[1] // cfg.wstride
    return x, lens


class CRNN:
    def __init__(self, cfg: ModelConfig, charset: Charset, seed: int = 1234, dtype=np.float32):
        self.cfg = cfg
        self.charset = charset
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.convs: list[nn.Conv2D] = []
        cin = 1
        for k, cout in enumerate(cfg.channels):
            self.convs.append(nn.Conv2D(f"conv{k}", cin, cout, rng, dtype))
            cin = cout
        self.convs[0].need_dx = False
        self.relus = [nn.ReLU() for _ in cfg.channels]
        self.pools = [nn.MaxPool(kh, kw) for kh, kw in cfg.pools]
        feat = cfg.channels[-1] * cfg.hout
        self.drop_in = nn.Dropout(cfg.dropout, rng)
        self.lstms = []
        din = feat
        for k in range(cfg.lstm_layers):
            self.lstms.append(nn.BiLSTM(f"lstm{k}", din, cfg.lstm_hidden, rng, dtype))
            din = 2 * cfg.lstm_hidden
        self.drop_out = nn.Dropout(cfg.dropout, rng)
        self.head = nn.Linear("head", din, charset.size, rng, dtype)

    # ------------------------------------------------------------ params
    def params(self) -> list[nn.Param]:
        ps = []
        for c in self.convs:
            ps += c.params()
        for l in self.lstms:
            ps += l.params()
        ps += self.head.params()
        return ps

    def n_params(self) -> int:
        return int(sum(p.value.size for p in self.params()))

    def train(self, on: bool = True):
        for d in (self.drop_in, self.drop_out):
            d.training = on

    # ------------------------------------------------------------ compute
    def forward(self, x: np.ndarray, lens: np.ndarray) -> np.ndarray:
        """x: N,H,W,1 → logits T,N,V"""
        h = x
        for conv, relu, pool in zip(self.convs, self.relus, self.pools):
            h = pool.forward(relu.forward(conv.forward(h)))
        n, hh, ww, c = h.shape
        self._cnn_shape = h.shape
        seq = h.transpose(2, 0, 3, 1).reshape(ww, n, c * hh)  # T,N,(C*H) — ONNX-compatible order
        seq = self.drop_in.forward(seq)
        lens = np.minimum(np.maximum(lens, 1), ww)
        for l in self.lstms:
            seq = l.forward(seq, lens)
        seq = self.drop_out.forward(seq)
        return self.head.forward(seq)

    def backward(self, dlogits: np.ndarray) -> None:
        d = self.head.backward(dlogits)
        d = self.drop_out.backward(d)
        for l in reversed(self.lstms):
            d = l.backward(d)
        d = self.drop_in.backward(d)
        n, hh, ww, c = self._cnn_shape
        d = d.reshape(ww, n, c, hh).transpose(1, 3, 0, 2)
        for conv, relu, pool in zip(reversed(self.convs), reversed(self.relus), reversed(self.pools)):
            d = relu.backward(pool.backward(d))
            d = conv.backward(d)
            if d is None:
                break

    # ------------------------------------------------------------ io
    def state_dict(self) -> dict[str, np.ndarray]:
        return {p.name: p.value for p in self.params()}

    def load_state_dict(self, sd: dict[str, np.ndarray]) -> None:
        for p in self.params():
            if p.name not in sd:
                raise KeyError(f"missing parameter {p.name}")
            if sd[p.name].shape != p.value.shape:
                raise ValueError(f"shape mismatch for {p.name}: {sd[p.name].shape} vs {p.value.shape}")
            p.value[...] = sd[p.name]

    def weights_hash(self) -> str:
        h = hashlib.sha256()
        for p in self.params():
            h.update(p.name.encode())
            h.update(np.ascontiguousarray(p.value, dtype=np.float32).tobytes())
        return h.hexdigest()[:12]

    def meta(self, extra: dict | None = None) -> dict:
        m = {
            "format": "naqsh-crnn-ctc/1",
            "config": self.cfg.to_json(),
            "charset": self.charset.to_json(),
            "vocab_hash": self.charset.hash,
            "seed": self.seed,
            "weights_hash": self.weights_hash(),
            "n_params": self.n_params(),
            "traversal": "rtl-sweep (input mirrored; targets = naqsh.text.bidi.logical_to_sweep)",
        }
        if extra:
            m.update(extra)
        return m

    def save(self, path: str | Path, extra: dict | None = None) -> dict:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = self.meta(extra)
        tmp = path / "weights.npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, **self.state_dict())
        os.replace(tmp, path / "weights.npz")
        tmpm = path / "meta.json.tmp"
        tmpm.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmpm, path / "meta.json")
        return meta

    @classmethod
    def load(cls, path: str | Path) -> "CRNN":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        cs = Charset.from_json(meta["charset"])
        if cs.hash != meta["vocab_hash"]:
            raise ValueError("vocabulary hash mismatch")
        m = cls(ModelConfig.from_json(meta["config"]), cs, meta.get("seed", 0))
        with np.load(path / "weights.npz") as z:
            m.load_state_dict({k: z[k] for k in z.files})
        m.train(False)
        m.meta_loaded = meta
        return m


# ---------------------------------------------------------------- decoding

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class Decoded:
    sweep: str                      # characters in right-to-left sweep order
    text: str                       # logical Unicode text
    char_conf: list[float]          # per sweep character
    char_frames: list[tuple[int, int]]  # [first,last] frame of each sweep char
    conf: float                     # line confidence (geometric mean)
    min_conf: float
    raw_ids: list[int] = field(default_factory=list)


def greedy_decode(logits: np.ndarray, length: int, charset: Charset) -> Decoded:
    """logits: T,V for one line."""
    p = softmax(logits[:length].astype(np.float64))
    best = p.argmax(1)
    ids, conf, frames = [], [], []
    prev = 0
    for t, k in enumerate(best):
        if k != 0 and k != prev:
            ids.append(int(k))
            conf.append(float(p[t, k]))
            frames.append([t, t])
        elif k != 0 and k == prev:
            conf[-1] = max(conf[-1], float(p[t, k]))
            frames[-1][1] = t
        prev = k
    sweep = charset.decode(ids)
    text = normalize_target(sweep_to_logical(sweep))  # raw sweep/ids are kept unchanged
    c = np.array(conf) if conf else np.array([1.0])
    blank_conf = p[best == 0, 0]
    allc = np.concatenate([c, blank_conf]) if blank_conf.size else c
    g = float(np.exp(np.mean(np.log(np.clip(allc, 1e-6, 1)))))
    return Decoded(sweep, text, [round(v, 4) for v in conf], [tuple(f) for f in frames], round(g, 4),
                   round(float(c.min()), 4), ids)


def beam_decode(logits: np.ndarray, length: int, charset: Charset, beam: int = 8) -> Decoded:
    """CTC prefix beam search without any language model or lexicon."""
    lp = nn.log_softmax(logits[:length].astype(np.float64))
    T, V = lp.shape
    NEG = -np.inf
    beams = {(): (0.0, NEG)}  # prefix -> (log p_blank, log p_nonblank)
    for t in range(T):
        nxt: dict = {}
        top = np.argsort(lp[t])[::-1][:max(beam, 4)]
        for prefix, (pb, pnb) in beams.items():
            for k in top:
                k = int(k)
                p = lp[t, k]
                if k == 0:
                    b, nb = nxt.get(prefix, (NEG, NEG))
                    nxt[prefix] = (np.logaddexp(b, np.logaddexp(pb, pnb) + p), nb)
                    continue
                last = prefix[-1] if prefix else None
                new = prefix + (k,)
                b, nb = nxt.get(new, (NEG, NEG))
                if k == last:
                    nxt[new] = (b, np.logaddexp(nb, pb + p))
                    b2, nb2 = nxt.get(prefix, (NEG, NEG))
                    nxt[prefix] = (b2, np.logaddexp(nb2, pnb + p))
                else:
                    nxt[new] = (b, np.logaddexp(nb, np.logaddexp(pb, pnb) + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    best = max(beams.items(), key=lambda kv: np.logaddexp(*kv[1]))[0]
    g = greedy_decode(logits, length, charset)
    sweep = charset.decode(list(best))
    if sweep == g.sweep:
        return g
    score = float(np.exp(np.logaddexp(*beams[best]) / max(1, len(best) + 1)))
    return Decoded(sweep, normalize_target(sweep_to_logical(sweep)), [score] * len(best), [(0, 0)] * len(best),
                   round(score, 4), round(score, 4), list(best))
