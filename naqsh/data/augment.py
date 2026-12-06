"""Augmentations on ink crops (uint8, 0 = paper, 255 = ink)."""
from __future__ import annotations

import cv2
import numpy as np


def _affine(img: np.ndarray, rng: np.random.Generator, max_rot: float, max_shear: float, sx_range) -> np.ndarray:
    h, w = img.shape
    ang = np.deg2rad(rng.uniform(-max_rot, max_rot))
    shear = rng.uniform(-max_shear, max_shear)
    sx = rng.uniform(*sx_range)
    c, s = np.cos(ang), np.sin(ang)
    m = np.array([[c * sx, -s + shear, 0], [s * sx, c, 0]], np.float64)
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ m.T
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    m[:, 2] = [-x0, -y0]
    nw, nh = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)


def _elastic(img: np.ndarray, rng: np.random.Generator, alpha: float, sigma: float) -> np.ndarray:
    h, w = img.shape
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, x + dx, y + dy, cv2.INTER_LINEAR, borderValue=0)


def augment(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Random, label-preserving distortions.  ``strength`` 0 disables."""
    if strength <= 0:
        return img
    out = img
    if rng.random() < 0.7 * strength:
        out = _affine(out, rng, 1.2 * strength, 0.12 * strength, (1 - 0.12 * strength, 1 + 0.12 * strength))
    if rng.random() < 0.3 * strength:
        out = _elastic(out, rng, alpha=1.2 * strength, sigma=4.0)
    # stroke thickness
    r = rng.random()
    if r < 0.25 * strength:
        out = cv2.erode(out, np.ones((2, 2), np.uint8))
    elif r < 0.5 * strength:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8))
    # resolution loss (low-dpi scan)
    if rng.random() < 0.4 * strength:
        f = rng.uniform(0.35, 0.8)
        h, w = out.shape
        small = cv2.resize(out, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3 * strength:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    # ink strength / contrast
    if rng.random() < 0.5 * strength:
        gain = rng.uniform(0.55, 1.15)
        out = np.clip(out.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    # paper noise & speckles
    if rng.random() < 0.4 * strength:
        noise = rng.normal(0, rng.uniform(3, 18), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.15 * strength:
        sp = rng.random(out.shape) < rng.uniform(0.0005, 0.003)
        out = out.copy()
        out[sp] = 255
    # JPEG artefacts
    if rng.random() < 0.2 * strength:
        q = int(rng.integers(25, 70))
        ok, enc = cv2.imencode(".jpg", 255 - out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = 255 - cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    # random padding / crop jitter
    if rng.random() < 0.5 * strength:
        t, b, l, r_ = (int(v) for v in rng.integers(0, 6, 4))
        out = np.pad(out, ((t, b), (l, r_)))
    return out
