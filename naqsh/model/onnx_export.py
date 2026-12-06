"""Export the recogniser to ONNX without the `onnx` package.

A tiny protobuf writer emits ModelProto directly (field numbers from
onnx.proto, proto2).  The graph uses only standard operators — Conv, Relu,
MaxPool, Transpose, Reshape, LSTM, MatMul, Add — so ONNX Runtime CPU runs it.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- protobuf

def _varint(n: int) -> bytes:
    if n < 0:
        n += 1 << 64
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def f_int(field: int, v: int) -> bytes:
    return _key(field, 0) + _varint(int(v))


def f_bytes(field: int, b: bytes) -> bytes:
    return _key(field, 2) + _varint(len(b)) + b


def f_str(field: int, s: str) -> bytes:
    return f_bytes(field, s.encode("utf-8"))


def f_float(field: int, v: float) -> bytes:
    return _key(field, 5) + struct.pack("<f", v)


FLOAT, INT32, INT64 = 1, 6, 7
_NP2ONNX = {np.dtype(np.float32): FLOAT, np.dtype(np.int32): INT32, np.dtype(np.int64): INT64}


def tensor(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr)
    if arr.dtype == np.float64:
        arr = arr.astype(np.float32)
    b = b"".join(f_int(1, d) for d in arr.shape)
    b += f_int(2, _NP2ONNX[arr.dtype])
    b += f_str(8, name)
    b += f_bytes(9, arr.astype(arr.dtype.newbyteorder("<")).tobytes())
    return b


def attr_int(name, v):
    return f_str(1, name) + f_int(3, v) + f_int(20, 2)


def attr_ints(name, vs):
    return f_str(1, name) + b"".join(f_int(8, v) for v in vs) + f_int(20, 7)


def attr_str(name, s):
    return f_str(1, name) + f_bytes(4, s.encode()) + f_int(20, 3)


def node(op: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] = ()) -> bytes:
    b = b"".join(f_str(1, i) for i in inputs)
    b += b"".join(f_str(2, o) for o in outputs)
    b += f_str(3, name) + f_str(4, op)
    b += b"".join(f_bytes(5, a) for a in attrs)
    return b


def value_info(name: str, elem: int, dims: list) -> bytes:
    shape = b""
    for d in dims:
        shape += f_bytes(1, f_int(1, d) if isinstance(d, int) else f_str(2, d))
    tt = f_int(1, elem) + f_bytes(2, shape)
    return f_str(1, name) + f_bytes(2, f_bytes(1, tt))


# ---------------------------------------------------------------- graph

def build_onnx(model, opset: int = 17) -> bytes:
    cfg = model.cfg
    nodes, inits = [], []

    def init(name, arr):
        inits.append(tensor(name, arr))
        return name

    x = "image"  # N,1,H,W (already mirrored, see prepare_line)
    for k, (conv, (kh, kw)) in enumerate(zip(model.convs, cfg.pools)):
        w = init(f"conv{k}.W", conv.W.value)
        b = init(f"conv{k}.b", conv.b.value)
        nodes.append(node("Conv", [x, w, b], [f"c{k}"], f"Conv{k}",
                          [attr_ints("kernel_shape", [3, 3]), attr_ints("pads", [1, 1, 1, 1])]))
        nodes.append(node("Relu", [f"c{k}"], [f"r{k}"], f"Relu{k}"))
        nodes.append(node("MaxPool", [f"r{k}"], [f"p{k}"], f"Pool{k}",
                          [attr_ints("kernel_shape", [kh, kw]), attr_ints("strides", [kh, kw])]))
        x = f"p{k}"
    nodes.append(node("Transpose", [x], ["seq_t"], "ToSeq", [attr_ints("perm", [3, 0, 1, 2])]))
    shp = init("shape_t_n_m1", np.array([0, 0, -1], np.int64))
    nodes.append(node("Reshape", ["seq_t", shp], ["seq0"], "Flatten"))
    x = "seq0"
    H = cfg.lstm_hidden
    for k, l in enumerate(model.lstms):
        W = init(f"lstm{k}.W", np.stack([l.fw.Wx.value, l.bw.Wx.value]))
        R = init(f"lstm{k}.R", np.stack([l.fw.Wh.value, l.bw.Wh.value]))
        z = np.zeros(4 * H, np.float32)
        B = init(f"lstm{k}.B", np.stack([np.concatenate([l.fw.b.value, z]), np.concatenate([l.bw.b.value, z])]))
        nodes.append(node("LSTM", [x, W, R, B, "seq_lens"], [f"lstm{k}_y"], f"LSTM{k}",
                          [attr_int("hidden_size", H), attr_str("direction", "bidirectional")]))
        nodes.append(node("Transpose", [f"lstm{k}_y"], [f"lstm{k}_t"], f"LSTMT{k}", [attr_ints("perm", [0, 2, 1, 3])]))
        nodes.append(node("Reshape", [f"lstm{k}_t", shp], [f"lstm{k}_o"], f"LSTMR{k}"))
        x = f"lstm{k}_o"
    hw = init("head.WT", model.head.W.value.T.copy())
    hb = init("head.b", model.head.b.value)
    nodes.append(node("MatMul", [x, hw], ["head_mm"], "HeadMatMul"))
    nodes.append(node("Add", ["head_mm", hb], ["logits"], "HeadAdd"))

    g = b"".join(f_bytes(1, n) for n in nodes)
    g += f_str(2, "naqsh_crnn")
    g += b"".join(f_bytes(5, t) for t in inits)
    g += f_bytes(11, value_info("image", FLOAT, ["N", 1, cfg.height, "W"]))
    g += f_bytes(11, value_info("seq_lens", INT32, ["N"]))
    g += f_bytes(12, value_info("logits", FLOAT, ["T", "N", model.charset.size]))

    meta = model.meta()
    props = {
        "naqsh_meta": json.dumps(meta, ensure_ascii=False),
        "vocab_hash": meta["vocab_hash"],
        "weights_hash": meta["weights_hash"],
    }
    m = f_int(1, 8)
    m += f_str(2, "naqsh-khwan-ocr") + f_str(3, "0.1")
    m += f_bytes(7, g)
    m += f_bytes(8, f_str(1, "") + f_int(2, opset))
    for k, v in props.items():
        m += f_bytes(14, f_str(1, k) + f_str(2, v))
    return m


def export_onnx(model, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = build_onnx(model)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path
