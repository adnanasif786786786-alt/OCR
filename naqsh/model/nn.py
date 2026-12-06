"""A small neural-network library in NumPy: exactly what the recogniser needs.

Layout is NHWC for convolutions.  Every layer implements ``forward`` and
``backward``; gradients are verified numerically in tests/test_nn.py.
No pretrained weights exist anywhere: all parameters start from a seeded
random initialisation.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Param:
    __slots__ = ("name", "value", "grad")

    def __init__(self, name: str, value: np.ndarray):
        self.name = name
        self.value = value
        self.grad = np.zeros_like(value)


class Layer:
    training = True

    def params(self) -> list[Param]:
        return []


# --------------------------------------------------------------- conv

class Conv2D(Layer):
    """3x3 convolution, stride 1, zero padding 1, NHWC."""

    def __init__(self, name: str, cin: int, cout: int, rng: np.random.Generator, dtype=np.float32):
        std = np.sqrt(2.0 / (cin * 9))
        self.W = Param(f"{name}.W", (rng.standard_normal((cout, cin, 3, 3)) * std).astype(dtype))
        self.b = Param(f"{name}.b", np.zeros(cout, dtype))
        self.cin, self.cout = cin, cout
        self.need_dx = True

    def params(self):
        return [self.W, self.b]

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, h, w, c = x.shape
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        win = sliding_window_view(xp, (3, 3), axis=(1, 2))           # n,h,w,c,3,3
        cols = np.ascontiguousarray(win.transpose(0, 1, 2, 4, 5, 3))  # n,h,w,3,3,c
        cols = cols.reshape(n * h * w, 9 * c)
        wm = self.W.value.transpose(0, 2, 3, 1).reshape(self.cout, -1)  # cout,(3,3,c)
        out = cols @ wm.T
        out += self.b.value
        self._cache = (cols, x.shape)
        return out.reshape(n, h, w, self.cout)

    def backward(self, dout: np.ndarray) -> np.ndarray | None:
        cols, (n, h, w, c) = self._cache
        d = dout.reshape(-1, self.cout)
        gw = (d.T @ cols).reshape(self.cout, 3, 3, c).transpose(0, 3, 1, 2)
        self.W.grad += gw
        self.b.grad += d.sum(0)
        self._cache = None
        if not self.need_dx:
            return None
        wm = self.W.value.transpose(0, 2, 3, 1).reshape(self.cout, -1)
        dcols = (d @ wm).reshape(n, h, w, 3, 3, c)
        dxp = np.zeros((n, h + 2, w + 2, c), dtype=dout.dtype)
        for i in range(3):
            for j in range(3):
                dxp[:, i:i + h, j:j + w, :] += dcols[:, :, :, i, j, :]
        return dxp[:, 1:-1, 1:-1, :]


class ReLU(Layer):
    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, d):
        return d * self._mask


class MaxPool(Layer):
    def __init__(self, kh: int, kw: int):
        self.kh, self.kw = kh, kw

    def forward(self, x):
        n, h, w, c = x.shape
        kh, kw = self.kh, self.kw
        assert h % kh == 0 and w % kw == 0, (x.shape, kh, kw)
        r = x.reshape(n, h // kh, kh, w // kw, kw, c)
        out = r.max(axis=(2, 4))
        self._cache = (r, out)
        return out

    def backward(self, d):
        r, out = self._cache
        mask = (r == out[:, :, None, :, None, :]).astype(d.dtype)
        # split gradient among ties so the total is preserved
        cnt = mask.sum(axis=(2, 4), keepdims=True)
        g = mask * (d[:, :, None, :, None, :] / cnt)
        n, h2, kh, w2, kw, c = r.shape
        return g.reshape(n, h2 * kh, w2 * kw, c)


class Dropout(Layer):
    def __init__(self, p: float, rng: np.random.Generator):
        self.p, self.rng = p, rng

    def forward(self, x):
        if not self.training or self.p <= 0:
            self._mask = None
            return x
        self._mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1.0 - self.p)
        return x * self._mask

    def backward(self, d):
        return d if self._mask is None else d * self._mask


class Linear(Layer):
    """y = x W^T + b over the last axis."""

    def __init__(self, name: str, din: int, dout: int, rng: np.random.Generator, dtype=np.float32):
        std = np.sqrt(1.0 / din)
        self.W = Param(f"{name}.W", (rng.standard_normal((dout, din)) * std).astype(dtype))
        self.b = Param(f"{name}.b", np.zeros(dout, dtype))

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        self._x = x
        return x @ self.W.value.T + self.b.value

    def backward(self, d):
        x = self._x
        x2 = x.reshape(-1, x.shape[-1])
        d2 = d.reshape(-1, d.shape[-1])
        self.W.grad += d2.T @ x2
        self.b.grad += d2.sum(0)
        return d @ self.W.value


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class LSTMDir(Layer):
    """One LSTM direction, ONNX gate order (i, o, f, c)."""

    def __init__(self, name: str, din: int, hid: int, rng: np.random.Generator, dtype=np.float32):
        s = 1.0 / np.sqrt(hid)
        self.Wx = Param(f"{name}.Wx", rng.uniform(-s, s, (4 * hid, din)).astype(dtype))
        self.Wh = Param(f"{name}.Wh", rng.uniform(-s, s, (4 * hid, hid)).astype(dtype))
        b = np.zeros(4 * hid, dtype)
        b[2 * hid:3 * hid] = 1.0  # forget-gate bias
        self.b = Param(f"{name}.b", b)
        self.H = hid

    def params(self):
        return [self.Wx, self.Wh, self.b]

    def forward(self, x):  # x: T,N,D
        T, N, _ = x.shape
        H = self.H
        xw = x @ self.Wx.value.T + self.b.value
        h = np.zeros((N, H), x.dtype)
        c = np.zeros((N, H), x.dtype)
        hs = np.empty((T, N, H), x.dtype)
        cache = []
        WhT = self.Wh.value.T
        for t in range(T):
            z = xw[t] + h @ WhT
            i = _sigmoid(z[:, :H]); o = _sigmoid(z[:, H:2 * H])
            f = _sigmoid(z[:, 2 * H:3 * H]); g = np.tanh(z[:, 3 * H:])
            c_prev = c
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            hs[t] = h
            cache.append((i, o, f, g, c_prev, tc))
        self._cache = (x, hs, cache)
        return hs

    def backward(self, dh_all):
        x, hs, cache = self._cache
        T, N, D = x.shape
        H = self.H
        dz_all = np.empty((T, N, 4 * H), x.dtype)
        dh_next = np.zeros((N, H), x.dtype)
        dc_next = np.zeros((N, H), x.dtype)
        Wh = self.Wh.value
        for t in range(T - 1, -1, -1):
            i, o, f, g, c_prev, tc = cache[t]
            dh = dh_all[t] + dh_next
            do = dh * tc
            dc = dc_next + dh * o * (1 - tc * tc)
            di = dc * g
            dg = dc * i
            df = dc * c_prev
            dz = dz_all[t]
            dz[:, :H] = di * i * (1 - i)
            dz[:, H:2 * H] = do * o * (1 - o)
            dz[:, 2 * H:3 * H] = df * f * (1 - f)
            dz[:, 3 * H:] = dg * (1 - g * g)
            dh_next = dz @ Wh
            dc_next = dc * f
        h_prev = np.concatenate([np.zeros((1, N, H), x.dtype), hs[:-1]], 0)
        dz2 = dz_all.reshape(-1, 4 * H)
        self.Wx.grad += dz2.T @ x.reshape(-1, D)
        self.Wh.grad += dz2.T @ h_prev.reshape(-1, H)
        self.b.grad += dz2.sum(0)
        self._cache = None
        return dz_all @ self.Wx.value


def reverse_index(T: int, lengths: np.ndarray) -> np.ndarray:
    """idx[t, n] such that x[idx[t,n], n] reverses each sequence within its length."""
    t = np.arange(T)[:, None]
    L = np.asarray(lengths)[None, :]
    return np.where(t < L, L - 1 - t, t)


class BiLSTM(Layer):
    def __init__(self, name: str, din: int, hid: int, rng: np.random.Generator, dtype=np.float32):
        self.fw = LSTMDir(f"{name}.fw", din, hid, rng, dtype)
        self.bw = LSTMDir(f"{name}.bw", din, hid, rng, dtype)

    def params(self):
        return self.fw.params() + self.bw.params()

    def forward(self, x, lengths):
        T, N, _ = x.shape
        self._idx = reverse_index(T, lengths)
        cols = np.arange(N)[None, :]
        hf = self.fw.forward(x)
        hb = self.bw.forward(x[self._idx, cols])[self._idx, cols]
        return np.concatenate([hf, hb], -1)

    def backward(self, d):
        H = self.fw.H
        N = d.shape[1]
        cols = np.arange(N)[None, :]
        dxf = self.fw.backward(d[..., :H])
        dxb = self.bw.backward(d[..., H:][self._idx, cols])[self._idx, cols]
        return dxf + dxb


# --------------------------------------------------------------- CTC

def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    y = x - m
    return y - np.log(np.exp(y).sum(axis=axis, keepdims=True))


def _lse3(a, b, c):
    m = np.maximum(np.maximum(a, b), c)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.exp(a - m_safe) + np.exp(b - m_safe) + np.exp(c - m_safe)
    with np.errstate(divide="ignore"):
        return np.where(np.isfinite(m), m_safe + np.log(s), -np.inf)


def ctc_loss(logits: np.ndarray, targets: list[np.ndarray], in_lens: np.ndarray, blank: int = 0):
    """CTC negative log-likelihood and gradient w.r.t. ``logits`` (T,N,V).

    Returns (loss_per_sample[N], grad[T,N,V]).  Infeasible samples get loss
    inf and zero gradient.  Computation in float64 log-space.
    """
    T, N, V = logits.shape
    lp = log_softmax(logits.astype(np.float64))
    Lmax = max(1, max(len(t) for t in targets))
    S = 2 * Lmax + 1
    ext = np.full((N, S), blank, np.int64)
    S_n = np.zeros(N, np.int64)
    for n, tg in enumerate(targets):
        ext[n, 1:2 * len(tg):2] = tg
        S_n[n] = 2 * len(tg) + 1
    valid_s = np.arange(S)[None, :] < S_n[:, None]
    allow2 = np.zeros((N, S), bool)
    allow2[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    E = np.take_along_axis(lp, np.broadcast_to(ext[None], (T, N, S)), axis=2)
    E = np.where(valid_s[None], E, -np.inf)
    NEG = -np.inf
    alpha = np.full((T, N, S), NEG)
    alpha[0, :, 0] = E[0, :, 0]
    alpha[0, :, 1] = np.where(S_n > 1, E[0, :, 1], NEG)
    for t in range(1, T):
        a = alpha[t - 1]
        a1 = np.concatenate([np.full((N, 1), NEG), a[:, :-1]], 1)
        a2 = np.concatenate([np.full((N, 2), NEG), a[:, :-2]], 1)
        a2 = np.where(allow2, a2, NEG)
        alpha[t] = _lse3(a, a1, a2) + E[t]
    Tn = np.asarray(in_lens, np.int64)
    nidx = np.arange(N)
    last_a = alpha[Tn - 1, nidx]
    logp = np.logaddexp(last_a[nidx, S_n - 1], np.where(S_n > 1, last_a[nidx, np.maximum(S_n - 2, 0)], NEG))
    beta = np.full((T, N, S), NEG)
    init = np.full((N, S), NEG)
    init[nidx, S_n - 1] = 0.0
    init[nidx, np.maximum(S_n - 2, 0)] = np.where(S_n > 1, 0.0, init[nidx, np.maximum(S_n - 2, 0)])
    allow2_next = np.zeros((N, S), bool)
    allow2_next[:, :-2] = allow2[:, 2:]
    for t in range(T - 1, -1, -1):
        if t + 1 < T:
            b = beta[t + 1] + E[t + 1]
            b1 = np.concatenate([b[:, 1:], np.full((N, 1), NEG)], 1)
            b2 = np.concatenate([b[:, 2:], np.full((N, 2), NEG)], 1)
            b2 = np.where(allow2_next, b2, NEG)
            rec = _lse3(b, b1, b2)
        else:
            rec = np.full((N, S), NEG)
        beta[t] = np.where((t == Tn - 1)[:, None], init, np.where((t < Tn - 1)[:, None], rec, NEG))
    feasible = np.isfinite(logp)
    gam = alpha + beta - np.where(feasible, logp, 0.0)[None, :, None]
    with np.errstate(under="ignore"):
        occ_s = np.exp(np.where(np.isfinite(gam), gam, -np.inf))
    onehot = np.zeros((N, S, V))
    onehot[nidx[:, None], np.arange(S)[None, :], ext] = valid_s.astype(np.float64)
    occ = np.einsum("tns,nsv->tnv", occ_s, onehot, optimize=True)
    tmask = (np.arange(T)[:, None] < Tn[None, :]).astype(np.float64)
    grad = (np.exp(lp) - occ) * tmask[..., None]
    grad[:, ~feasible, :] = 0.0
    loss = np.where(feasible, -logp, np.inf)
    return loss, grad.astype(logits.dtype)


# --------------------------------------------------------------- optim

class Adam:
    def __init__(self, params: list[Param], lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999,
                 eps: float = 1e-8, clip: float = 5.0, weight_decay: float = 0.0):
        self.params = params
        self.lr, self.b1, self.b2, self.eps, self.clip, self.wd = lr, b1, b2, eps, clip, weight_decay
        self.m = [np.zeros_like(p.value) for p in params]
        self.v = [np.zeros_like(p.value) for p in params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad[...] = 0

    def step(self) -> float:
        self.t += 1
        gn = float(np.sqrt(sum(float((p.grad.astype(np.float64) ** 2).sum()) for p in self.params)))
        scale = 1.0 if (self.clip <= 0 or gn <= self.clip) else self.clip / (gn + 1e-12)
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad * scale
            if self.wd:
                g = g + self.wd * p.value
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p.value -= (self.lr * mh / (np.sqrt(vh) + self.eps)).astype(p.value.dtype)
        return gn

    def state(self) -> dict:
        d = {"t": np.array(self.t)}
        for i, (m, v) in enumerate(zip(self.m, self.v)):
            d[f"m{i}"] = m
            d[f"v{i}"] = v
        return d

    def load_state(self, d: dict):
        self.t = int(d["t"])
        for i in range(len(self.m)):
            self.m[i][...] = d[f"m{i}"]
            self.v[i][...] = d[f"v{i}"]
