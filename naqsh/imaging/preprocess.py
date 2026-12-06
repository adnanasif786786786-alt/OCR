"""Page preprocessing with a recorded, undoable chain and coordinate mapping.

Every operation records its parameters (JSON) and its geometric effect, so a
point found on the processed page can be mapped back to the original scan
(``Pipeline.to_original``).  Photometric operations have identity geometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------- ink map


def ink_map(img: Image.Image | np.ndarray, bg_kernel: int = 61) -> np.ndarray:
    """Colour-aware ink strength, uint8 (0 = paper, 255 = full ink).

    Works for black, red, blue, green or purple text on white, yellow or
    tinted paper: the local paper colour is estimated by a large max-filter;
    ink is the darkening in CIE-L* plus chroma change (only where the pixel is
    also darker, so white boxes on tinted paper do not count as ink).
    """
    a = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    a = a.astype(np.float32) / 255.0
    h, w = a.shape[:2]
    f = 4
    small = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    k = max(3, (bg_kernel // f) | 1)
    lab_s = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    # paper = brightest neighbourhood (dilate on L), take its colour
    l_bg = cv2.dilate(lab_s[..., 0], np.ones((k, k), np.uint8))
    l_bg = cv2.GaussianBlur(l_bg, (k, k), 0)
    ab_bg = cv2.GaussianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)), (k, k), 0)
    ab_bg = cv2.cvtColor(np.clip(ab_bg, 0, 1), cv2.COLOR_RGB2LAB)[..., 1:]
    l_bg = cv2.resize(l_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    ab_bg = cv2.resize(ab_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    dl = np.maximum(l_bg - lab[..., 0], 0.0)
    dc = np.sqrt(((lab[..., 1:] - ab_bg) ** 2).sum(-1))
    ink = np.maximum(dl / 40.0, np.where(dl > 8.0, dc / 60.0, 0.0))
    ink = np.clip(ink, 0, 1)
    return (ink * 255).astype(np.uint8)


def binarize(ink: np.ndarray) -> np.ndarray:
    thr, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(max(thr, 60), 160)
    return (ink >= thr).astype(np.uint8)


# ---------------------------------------------------------- operations

def _affine_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], 1)
    out = hom @ m.T
    return out[:, :2]


@dataclass
class Op:
    name: str
    params: dict = field(default_factory=dict)

    # forward geometry: 3x3 matrix mapping input -> output pixel coords
    def matrix(self, size: tuple[int, int]) -> np.ndarray:
        return np.eye(3)

    def out_size(self, size: tuple[int, int]) -> tuple[int, int]:
        return size

    def apply(self, img: Image.Image) -> Image.Image:
        return img

    def to_json(self) -> dict:
        return {"name": self.name, "params": self.params}


class Rotate(Op):
    """Rotate counter-clockwise by ``angle`` degrees, expanding the canvas."""

    def __init__(self, angle: float):
        super().__init__("rotate", {"angle": float(angle)})

    def _geom(self, size):
        w, h = size
        a = math.radians(self.params["angle"])
        c, s = math.cos(a), math.sin(a)
        nw = int(math.ceil(abs(w * c) + abs(h * s)))
        nh = int(math.ceil(abs(w * s) + abs(h * c)))
        # rotation about centre, image coords (y down): ccw visual rotation
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), self.params["angle"], 1.0)
        m[0, 2] += nw / 2.0 - w / 2.0
        m[1, 2] += nh / 2.0 - h / 2.0
        return np.vstack([m, [0, 0, 1]]), (nw, nh)

    def matrix(self, size):
        return self._geom(size)[0]

    def out_size(self, size):
        return self._geom(size)[1]

    def apply(self, img):
        m, (nw, nh) = self._geom(img.size)
        a = np.asarray(img)
        bg = tuple(int(v) for v in np.median(a.reshape(-1, a.shape[-1]), 0)) if a.ndim == 3 else int(np.median(a))
        out = cv2.warpAffine(a, m[:2], (nw, nh), flags=cv2.INTER_LINEAR, borderValue=bg)
        return Image.fromarray(out)


class Crop(Op):
    def __init__(self, x0: int, y0: int, x1: int, y1: int):
        super().__init__("crop", {"box": [int(x0), int(y0), int(x1), int(y1)]})

    def matrix(self, size):
        x0, y0, _, _ = self.params["box"]
        return np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)

    def out_size(self, size):
        x0, y0, x1, y1 = self.params["box"]
        return (x1 - x0, y1 - y0)

    def apply(self, img):
        return img.crop(tuple(self.params["box"]))


class SplitHalf(Op):
    """Take one page of a two-page spread.  RTL books: 'right' is read first."""

    def __init__(self, side: str = "right", overlap: float = 0.0):
        if side not in ("left", "right"):
            raise ValueError(side)
        super().__init__("split_half", {"side": side, "overlap": float(overlap)})

    def _box(self, size):
        w, h = size
        mid = w // 2
        ov = int(w * self.params["overlap"])
        if self.params["side"] == "right":
            return (max(0, mid - ov), 0, w, h)
        return (0, 0, min(w, mid + ov), h)

    def matrix(self, size):
        x0, y0, _, _ = self._box(size)
        return np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)

    def out_size(self, size):
        x0, y0, x1, y1 = self._box(size)
        return (x1 - x0, y1 - y0)

    def apply(self, img):
        return img.crop(self._box(img.size))


def estimate_skew(img: Image.Image, max_angle: float = 6.0, step: float = 0.1) -> float:
    """Angle (degrees, ccw) that makes text lines horizontal."""
    ink = ink_map(img)
    h, w = ink.shape
    scale = 800.0 / max(h, w)
    small = cv2.resize(ink, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    small = (small > 80).astype(np.float32)
    best, best_a = -1.0, 0.0
    sh, sw = small.shape
    for a in np.arange(-max_angle, max_angle + 1e-9, step):
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), a, 1.0)
        r = cv2.warpAffine(small, m, (sw, sh), flags=cv2.INTER_NEAREST)
        prof = r.sum(1)
        score = float(np.var(prof))
        if score > best:
            best, best_a = score, float(a)
    return round(best_a, 2)


class Deskew(Rotate):
    def __init__(self, angle: float | None = None):
        super().__init__(0.0 if angle is None else angle)
        self.name = "deskew"
        self.params["auto"] = angle is None

    def resolve(self, img: Image.Image) -> "Deskew":
        if self.params.get("auto"):
            self.params["angle"] = estimate_skew(img)
            self.params["auto"] = False
        return self


class Contrast(Op):
    def __init__(self, mode: str = "auto", clip: float = 2.0):
        super().__init__("contrast", {"mode": mode, "clip": float(clip)})

    def apply(self, img):
        a = np.asarray(img.convert("RGB"))
        if self.params["mode"] == "clahe":
            lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
            cl = cv2.createCLAHE(clipLimit=self.params["clip"], tileGridSize=(8, 8))
            lab[..., 0] = cl.apply(lab[..., 0])
            return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
        lo = np.percentile(a, 1, axis=(0, 1))
        hi = np.percentile(a, 99, axis=(0, 1))
        out = (a.astype(np.float32) - lo) / np.maximum(hi - lo, 1) * 255
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class Denoise(Op):
    """Remove isolated specks.  Small dots *near* text (nuqte, harakat) are
    kept: a speck is removed only if no larger component lies within
    ``protect_px``.  Recognition can still use the original image."""

    def __init__(self, min_area: int = 6, protect_px: int = 25, median: int = 0):
        super().__init__("denoise", {"min_area": int(min_area), "protect_px": int(protect_px), "median": int(median)})

    def apply(self, img):
        a = np.asarray(img.convert("RGB")).copy()
        if self.params["median"]:
            a = cv2.medianBlur(a, self.params["median"] | 1)
        ink = ink_map(a)
        b = binarize(ink)
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        big = np.zeros_like(b)
        small_ids = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= self.params["min_area"]:
                big[lab == i] = 1
            else:
                small_ids.append(i)
        if small_ids:
            k = self.params["protect_px"] * 2 + 1
            near = cv2.dilate(big, np.ones((k, k), np.uint8)) > 0
            bgc = np.median(a.reshape(-1, 3), 0).astype(np.uint8)
            for i in small_ids:
                m = lab == i
                if not near[m].any():
                    a[m] = bgc
        return Image.fromarray(a)


class Dewarp(Op):
    """Experimental page-curl correction: vertical displacement per column,
    fitted as a quadratic from local text-line offsets.  Its geometry is a
    column-wise shift (not affine) and is mapped back exactly per x."""

    def __init__(self, coeffs: list[float] | None = None, strips: int = 8):
        super().__init__("dewarp", {"coeffs": coeffs, "strips": int(strips)})

    def resolve(self, img: Image.Image) -> "Dewarp":
        if self.params["coeffs"] is None:
            ink = ink_map(img).astype(np.float32)
            h, w = ink.shape
            n = self.params["strips"]
            xs, offs = [], []
            ref = None
            for i in range(n):
                x0, x1 = i * w // n, (i + 1) * w // n
                prof = ink[:, x0:x1].sum(1)
                prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 31), 0).ravel()
                if ref is None:
                    ref = prof
                    xs.append((x0 + x1) / 2)
                    offs.append(0.0)
                    continue
                best, best_d = -1, 0
                for d in range(-40, 41):
                    s = float(np.dot(np.roll(prof, d), ref))
                    if s > best:
                        best, best_d = s, d
                xs.append((x0 + x1) / 2)
                offs.append(float(best_d))
            c = np.polyfit(np.array(xs) / w, np.array(offs), 2)
            self.params["coeffs"] = [float(v) for v in c]
        return self

    def shift(self, x: np.ndarray, w: int) -> np.ndarray:
        c = self.params["coeffs"] or [0, 0, 0]
        return np.polyval(c, np.asarray(x, dtype=np.float64) / w)

    def apply(self, img):
        a = np.asarray(img)
        h, w = a.shape[:2]
        dy = self.shift(np.arange(w), w).astype(np.float32)
        mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        my = my - dy[None, :]
        bg = tuple(int(v) for v in np.median(a.reshape(-1, a.shape[-1]), 0)) if a.ndim == 3 else int(np.median(a))
        return Image.fromarray(cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderValue=bg))


OPS = {"rotate": Rotate, "crop": Crop, "split_half": SplitHalf, "deskew": Deskew,
       "contrast": Contrast, "denoise": Denoise, "dewarp": Dewarp}


def op_from_json(d: dict) -> Op:
    name, p = d["name"], dict(d.get("params", {}))
    if name == "rotate":
        return Rotate(p["angle"])
    if name == "deskew":
        o = Deskew(None if p.get("auto") else p["angle"])
        return o
    if name == "crop":
        return Crop(*p["box"])
    if name == "split_half":
        return SplitHalf(p["side"], p.get("overlap", 0.0))
    if name == "contrast":
        return Contrast(p.get("mode", "auto"), p.get("clip", 2.0))
    if name == "denoise":
        return Denoise(p.get("min_area", 6), p.get("protect_px", 25), p.get("median", 0))
    if name == "dewarp":
        return Dewarp(p.get("coeffs"), p.get("strips", 8))
    raise ValueError(f"unknown op {name}")


class Pipeline:
    """Ordered, undoable list of operations with coordinate mapping."""

    def __init__(self, ops: list[Op] | None = None):
        self.ops: list[Op] = list(ops or [])
        self._sizes: list[tuple[int, int]] = []

    def push(self, op: Op) -> None:
        self.ops.append(op)

    def undo(self) -> Op | None:
        return self.ops.pop() if self.ops else None

    def apply(self, img: Image.Image) -> Image.Image:
        self._sizes = []
        for op in self.ops:
            if hasattr(op, "resolve"):
                op.resolve(img)
            self._sizes.append(img.size)
            img = op.apply(img)
        self._sizes.append(img.size)
        return img

    def preview(self, img: Image.Image, max_side: int = 1000) -> Image.Image:
        s = max_side / max(img.size)
        if s < 1:
            img = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
        return self.apply(img)

    def to_original(self, pts) -> np.ndarray:
        """Map points from the processed page back to original coordinates.
        Requires ``apply`` to have been run on the original (sizes known)."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        for op, size in zip(reversed(self.ops), reversed(self._sizes[:-1])):
            if isinstance(op, Dewarp):
                pts = pts.copy()
                pts[:, 1] = pts[:, 1] - op.shift(pts[:, 0], size[0])
            else:
                m = np.linalg.inv(op.matrix(size))
                pts = _affine_points(m, pts)
        return pts

    def from_original(self, pts) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        for op, size in zip(self.ops, self._sizes[:-1]):
            if isinstance(op, Dewarp):
                pts = pts.copy()
                pts[:, 1] = pts[:, 1] + op.shift(pts[:, 0], size[0])
            else:
                pts = _affine_points(op.matrix(size), pts)
        return pts

    def geometric_only(self) -> "Pipeline":
        """Same geometry, no photometric changes (contrast/denoise) — used to
        re-read small dots and harakat from the original pixels."""
        return Pipeline([o for o in self.ops if not isinstance(o, (Contrast, Denoise))])

    def to_json(self) -> list[dict]:
        return [o.to_json() for o in self.ops]

    @classmethod
    def from_json(cls, data: list[dict]) -> "Pipeline":
        return cls([op_from_json(d) for d in data])
