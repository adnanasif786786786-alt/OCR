"""Numerical gradient checks for the hand-written NumPy network."""
import numpy as np
import pytest

from naqsh.model import nn
from naqsh.model.crnn import CRNN, ModelConfig
from naqsh.text.charset import Charset

F64 = np.float64


def num_grad(f, x, eps=1e-6, n=12, rng=None):
    rng = rng or np.random.default_rng(0)
    idx = [tuple(rng.integers(0, s) for s in x.shape) for _ in range(n)]
    out = []
    for i in idx:
        old = x[i]
        x[i] = old + eps
        a = f()
        x[i] = old - eps
        b = f()
        x[i] = old
        out.append((i, (a - b) / (2 * eps)))
    return out


def rel_err(a, b):
    return abs(a - b) / max(1e-8, abs(a) + abs(b))


def test_conv_pool_relu_grad():
    rng = np.random.default_rng(1)
    conv = nn.Conv2D("c", 2, 3, rng, F64)
    relu, pool = nn.ReLU(), nn.MaxPool(2, 2)
    x = rng.standard_normal((2, 4, 6, 2))
    r = rng.standard_normal((2, 2, 3, 3))

    def f():
        return float((pool.forward(relu.forward(conv.forward(x))) * r).sum())

    f()
    dx = conv.backward(relu.backward(pool.backward(r)))
    for i, g in num_grad(f, x):
        assert rel_err(g, dx[i]) < 1e-5 or abs(g - dx[i]) < 1e-7
    conv.W.grad[...] = 0
    f(); conv.backward(relu.backward(pool.backward(r)))
    for i, g in num_grad(f, conv.W.value):
        assert rel_err(g, conv.W.grad[i]) < 1e-5


def test_bilstm_grad():
    rng = np.random.default_rng(2)
    lstm = nn.BiLSTM("l", 3, 4, rng, F64)
    x = rng.standard_normal((5, 2, 3))
    lens = np.array([5, 3])
    r = rng.standard_normal((5, 2, 8))
    r[3:, 1] = 0  # padded frames carry no loss

    def f():
        return float((lstm.forward(x, lens) * r).sum())

    f()
    dx = lstm.backward(r)
    for i, g in num_grad(f, x, n=20):
        assert abs(g - dx[i]) < 1e-6 + 1e-5 * abs(g)
    for p in lstm.params():
        p.grad[...] = 0
    f(); lstm.backward(r)
    for p in lstm.params():
        for i, g in num_grad(f, p.value, n=6):
            assert abs(g - p.grad[i]) < 1e-6 + 1e-5 * abs(g), p.name


def test_bilstm_padding_invariance():
    """Outputs within a sample's length must not depend on padding."""
    rng = np.random.default_rng(3)
    lstm = nn.BiLSTM("l", 3, 4, rng, F64)
    x = rng.standard_normal((6, 1, 3))
    y_full = lstm.forward(x[:4], np.array([4]))
    xp = x.copy(); xp[4:] = 99.0
    y_pad = lstm.forward(xp, np.array([4]))[:4]
    assert np.allclose(y_full, y_pad)


def ctc_bruteforce(logits, target):
    """Sum over all alignments (tiny T only)."""
    import itertools
    T, V = logits.shape
    lp = nn.log_softmax(logits)
    total = -np.inf
    for path in itertools.product(range(V), repeat=T):
        col = []
        prev = None
        for k in path:
            if k != prev and k != 0:
                col.append(k)
            prev = k
        if col == list(target):
            total = np.logaddexp(total, sum(lp[t, k] for t, k in enumerate(path)))
    return -total


@pytest.mark.parametrize("target", [[1], [1, 2], [1, 1], [2, 1, 2]])
def test_ctc_matches_bruteforce(target):
    rng = np.random.default_rng(4)
    logits = rng.standard_normal((5, 1, 3))
    loss, _ = nn.ctc_loss(logits, [np.array(target)], np.array([5]))
    assert abs(loss[0] - ctc_bruteforce(logits[:, 0], target)) < 1e-9


def test_ctc_grad_and_lengths():
    rng = np.random.default_rng(5)
    logits = rng.standard_normal((7, 2, 4))
    targets = [np.array([1, 2, 2]), np.array([3])]
    lens = np.array([7, 4])
    loss, grad = nn.ctc_loss(logits, targets, lens)

    def f():
        return float(nn.ctc_loss(logits, targets, lens)[0].sum())

    for i, g in num_grad(f, logits, n=30):
        assert abs(g - grad[i]) < 1e-6, (i, g, grad[i])
    assert np.all(grad[4:, 1] == 0)  # frames beyond length 4 for sample 1


def test_ctc_infeasible():
    logits = np.zeros((2, 1, 3))
    loss, grad = nn.ctc_loss(logits, [np.array([1, 1])], np.array([2]))  # needs 3 frames
    assert np.isinf(loss[0]) and not grad.any()


def test_full_model_grad():
    cs = Charset(list("abc"))
    cfg = ModelConfig(height=8, channels=(2, 3), pools=((2, 2), (2, 1)), lstm_hidden=3, dropout=0.0)
    m = CRNN(cfg, cs, seed=0, dtype=F64)
    rng = np.random.default_rng(6)
    x = rng.random((2, 8, 12, 1))
    lens = np.array([6, 4])
    tg = [np.array([1, 2]), np.array([3])]

    def f():
        lg = m.forward(x, lens)
        return float(nn.ctc_loss(lg, tg, lens)[0].sum())

    lg = m.forward(x, lens)
    _, g = nn.ctc_loss(lg, tg, lens)
    for p in m.params():
        p.grad[...] = 0
    m.backward(g)
    for p in m.params():
        for i, ng in num_grad(f, p.value, n=4):
            assert abs(ng - p.grad[i]) < 1e-5 + 1e-4 * abs(ng), p.name
