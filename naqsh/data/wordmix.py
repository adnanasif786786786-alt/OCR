"""Word recombination from real training lines (no test data involved).

1. A model trained on the real training lines force-aligns each training
   line to its own transcription (CTC Viterbi over the known label path).
2. The frames of every space token give the cut points between words, so
   each training line yields word images with exactly known text.
3. New training lines are composed from random word sequences, kept on a
   common baseline, right-to-left.  The glyphs are the book's own printing,
   so the font matches exactly, while word sequences are new.

Only lines from the *training* split are ever used.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..text.bidi import logical_to_sweep
from . import augment as _aug  # noqa: F401  (kept for symmetry)


def ctc_viterbi(logp: np.ndarray, ids: list[int], blank: int = 0) -> list[int] | None:
    """Best alignment of label sequence ``ids`` to frames.

    Returns, per frame, the index into the extended label sequence
    (blank, l1, blank, l2, ..., blank), or None if infeasible."""
    T = logp.shape[0]
    ext = [blank]
    for i in ids:
        ext += [i, blank]
    S = len(ext)
    NEG = -1e30
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), np.int32)
    dp[0, 0] = logp[0, ext[0]]
    if S > 1:
        dp[0, 1] = logp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], s
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], s - 2
            dp[t, s] = best + logp[t, ext[s]]
            bp[t, s] = arg
    ends = [S - 1] + ([S - 2] if S > 1 else [])
    s = max(ends, key=lambda e: dp[T - 1, e])
    if dp[T - 1, s] <= NEG / 2:
        return None
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = bp[t, s]
    return path


@dataclass
class Word:
    img: np.ndarray      # ink crop of the word (0 = paper)
    text: str            # logical text
    base: int            # baseline row inside img
    ref_h: float | None


def _baseline(img: np.ndarray) -> int:
    prof = (img > 100).sum(1)
    return int(np.argmax(prof)) if prof.any() else img.shape[0] // 2


class WordBank:
    def __init__(self, words: list[Word], space_frac: float = 0.28):
        self.words = words
        self.space_frac = space_frac

    @classmethod
    def from_samples(cls, samples, cache_dir: Path, model_dir: str | None = None, log=print) -> "WordBank":
        cache_dir = Path(cache_dir)
        cache = cache_dir / "words.pkl"
        if cache.exists():
            with open(cache, "rb") as fh:
                words = pickle.load(fh)
            log(f"word bank: {len(words)} words (cached)")
            return cls(words)
        if model_dir is None:
            raise RuntimeError("word_mix needs an aligner model: set NAQSH_ALIGNER or pass model_dir")
        from ..model.crnn import CRNN, batch_lines, prepare_line
        from ..model.nn import log_softmax
        m = CRNN.load(model_dir)
        words: list[Word] = []
        space_id = m.charset.index[" "]
        for smp in samples:
            text = smp.text
            if any(c.isascii() and c.isalnum() for c in text) or any("۰" <= c <= "۹" or "٠" <= c <= "٩" for c in text):
                continue  # keep pure RTL lines only (LTR runs would reorder words)
            arr, sx = prepare_line(smp.crop, m.cfg, smp.ref_h)
            x, lens = batch_lines([arr], m.cfg)
            lp = log_softmax(m.forward(x, lens)[:, 0].astype(np.float64))
            sweep = logical_to_sweep(text)
            ids = m.charset.encode(sweep)
            path = ctc_viterbi(lp[: lens[0]], ids)
            if path is None:
                continue
            # frames where each label index is active
            lab_frames: dict[int, list[int]] = {}
            for t, s in enumerate(path):
                if s % 2 == 1:
                    lab_frames.setdefault(s // 2, []).append(t)
            cuts = []
            for k, tok in enumerate(ids):
                if tok == space_id and k in lab_frames:
                    cuts.append(int(np.mean(lab_frames[k])))
            nw = int(round(smp.crop.shape[1] * sx))
            xs = [int(round((nw - 1 - (t * m.cfg.wstride + m.cfg.wstride / 2)) / sx)) for t in cuts]
            # snap every cut to the emptiest column nearby (the visible word gap)
            colink = (smp.crop > 60).sum(0).astype(np.float64)
            win = max(2, int(0.08 * (smp.ref_h or smp.crop.shape[0])))
            snapped = []
            for xc in xs:
                a, b = max(1, xc - win), min(len(colink) - 1, xc + win)
                if b <= a:
                    snapped.append(xc)
                    continue
                seg = colink[a:b] + 0.02 * np.abs(np.arange(a, b) - xc)  # prefer the closest of equal gaps
                snapped.append(int(a + np.argmin(seg)))
            xs = snapped
            bounds = [smp.crop.shape[1]] + xs + [0]  # right edge → cuts → left edge
            wtexts = text.split(" ")
            if len(wtexts) != len(bounds) - 1:
                continue
            for wt, (r, l) in zip(wtexts, zip(bounds[:-1], bounds[1:])):
                if r - l < 6 or not wt:
                    continue
                img = smp.crop[:, max(0, l): r]
                cols = np.nonzero(img.max(0) > 40)[0]
                if cols.size == 0:
                    continue
                img = img[:, cols.min(): cols.max() + 1]
                words.append(Word(img, wt, _baseline(smp.crop), smp.ref_h))
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(words, fh)
        log(f"word bank: {len(words)} words from {len(samples)} lines")
        return cls(words)

    def sample_line(self, rng: np.random.Generator, n_min: int = 3, n_max: int = 11):
        if len(self.words) < 10:
            return None
        n = int(rng.integers(n_min, n_max + 1))
        picks = [self.words[int(rng.integers(len(self.words)))] for _ in range(n)]
        ref = float(np.median([w.ref_h for w in picks if w.ref_h] or [70.0]))
        gap = max(4, int(self.space_frac * ref * rng.uniform(0.7, 1.3)))
        up = max(w.base for w in picks)
        down = max(w.img.shape[0] - w.base for w in picks)
        H = up + down
        W = sum(w.img.shape[1] for w in picks) + gap * (n - 1)
        canvas = np.zeros((H, W), np.uint8)
        x = W
        for w in picks:  # logical order = right to left on the page
            h, ww = w.img.shape
            y = up - w.base
            x -= ww
            canvas[y:y + h, x:x + ww] = np.maximum(canvas[y:y + h, x:x + ww], w.img)
            x -= gap
        text = " ".join(w.text for w in picks)
        return np.pad(canvas, 4), text, ref
