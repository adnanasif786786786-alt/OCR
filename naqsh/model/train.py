"""Training loop: from random initialisation, resumable, reproducible.

Run directory layout::

    RUN/config.json          training + model configuration
    RUN/history.jsonl        one line per evaluation (step, loss, val CER ...)
    RUN/last/                weights.npz, meta.json, optim.npz, state.pkl (resume point)
    RUN/best/                weights.npz, meta.json (lowest validation CER)
"""
from __future__ import annotations

import json
import math
import os
import pickle
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..data.augment import augment
from ..data.schema import TRAINABLE, load_jsonl
from ..eval.metrics import Report
from ..text.bidi import logical_to_sweep
from ..text.charset import Charset
from ..text.normalize import normalize_target
from . import nn
from .crnn import CRNN, ModelConfig, batch_lines, greedy_decode, prepare_line


@dataclass
class TrainConfig:
    datasets: list = field(default_factory=list)
    out: str = "runs/run"
    seed: int = 1234
    batch: int = 12
    lr: float = 1e-3
    min_lr: float = 5e-5
    warmup: int = 100
    steps: int = 3000
    eval_every: int = 250
    ckpt_every: int = 100          # save the resume point (last/) every N steps (atomic)
    synth_ratio: float = 0.0
    fonts: str | None = None
    augment: float = 1.0
    train_splits: list = field(default_factory=lambda: ["train"])
    val_split: str = "val"
    max_lines: int = 0             # >0: use only the first N training lines (overfit demo)
    word_mix: float = 0.0          # probability of a recombined real-word line (needs alignments)
    init_from: str | None = None   # optional: continue from own earlier checkpoint dir
    clip: float = 0.0              # global grad-norm clip (0 = off; Adam is scale-invariant)
    aligner: str | None = None     # checkpoint used to force-align training lines for word_mix
    model: dict = field(default_factory=lambda: ModelConfig().to_json())

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Sample:
    crop: np.ndarray
    text: str
    ref_h: float | None
    rid: str = ""


def load_samples(datasets: list[str], splits: list[str], charset: Charset) -> tuple[list[Sample], list[str]]:
    out, skipped = [], []
    for d in datasets:
        d = Path(d)
        for r in load_jsonl(d / "lines.jsonl"):
            if r.get("status") not in TRAINABLE or r.get("split") not in splits:
                continue
            text = normalize_target(r["text"])
            bad = charset.unsupported(text)
            if bad:
                skipped.append(f"{r['id']}: unsupported {bad}")
                continue
            crop = cv2.imread(str(d / r["crop"]), cv2.IMREAD_GRAYSCALE)
            if crop is None:
                skipped.append(f"{r['id']}: missing crop")
                continue
            out.append(Sample(crop, text, r.get("ref_h"), r["id"]))
    return out, skipped


def ctc_min_frames(ids: list[int]) -> int:
    rep = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return len(ids) + rep


class Trainer:
    def __init__(self, cfg: TrainConfig, log=print):
        self.cfg = cfg
        self.log = log
        self.out = Path(cfg.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.charset = Charset()
        self.mcfg = ModelConfig.from_json(cfg.model)
        self.model = CRNN(self.mcfg, self.charset, seed=cfg.seed)
        if cfg.init_from:
            # copy every parameter whose name and shape match (allows growing the
            # network, e.g. adding a second BiLSTM layer, from an own checkpoint)
            src = CRNN.load(cfg.init_from)
            if src.charset.hash != self.charset.hash:
                raise ValueError("init_from model has a different vocabulary")
            sd = src.state_dict()
            copied = 0
            for prm in self.model.params():
                if prm.name in sd and sd[prm.name].shape == prm.value.shape:
                    prm.value[...] = sd[prm.name]
                    copied += 1
            self.log(f"init_from {cfg.init_from}: copied {copied}/{len(self.model.params())} parameter tensors")
        self.opt = nn.Adam(self.model.params(), lr=cfg.lr, clip=cfg.clip)
        self.rng = np.random.default_rng(cfg.seed)
        self.prng = random.Random(cfg.seed)
        self.step = 0
        self.best = math.inf
        self.train_set, sk = load_samples(cfg.datasets, cfg.train_splits, self.charset)
        if cfg.max_lines:
            self.train_set = self.train_set[: cfg.max_lines]
        self.val_set, sk2 = load_samples(cfg.datasets, [cfg.val_split], self.charset)
        for s in sk + sk2:
            self.log(f"skip {s}")
        self.renderer = self.sampler = None
        if cfg.synth_ratio > 0:
            from ..data.synth import Renderer, TextSampler, load_font_registry
            fonts = load_font_registry(cfg.fonts) if cfg.fonts else []
            if not fonts:
                raise RuntimeError("synth_ratio > 0 needs a font registry with existing fonts")
            self.renderer = Renderer(fonts, cfg.seed)
            self.sampler = TextSampler([s.text for s in self.train_set], self.charset, cfg.seed)
        self.words = None
        if cfg.word_mix > 0:
            from ..data.wordmix import WordBank
            self.words = WordBank.from_samples(self.train_set, self.out / "wordbank", cfg.aligner, log=self.log)
        (self.out / "config.json").write_text(json.dumps(cfg.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
        self.log(f"train lines {len(self.train_set)}  val lines {len(self.val_set)}  params {self.model.n_params()}"
                 f"  vocab {self.charset.size} ({self.charset.hash})")

    # ------------------------------------------------------------ state
    def _meta_extra(self, extra: dict | None = None) -> dict:
        meta_extra = {"step": self.step, "best_val_cer": self.best, "train_config": self.cfg.to_json(),
                      "preprocessing": {"input": "ink map 0=paper", "height": self.mcfg.height,
                                        "xscale": self.mcfg.xscale, "mirror": True}}
        if extra:
            meta_extra.update(extra)
        return meta_extra

    def save(self, which: str, extra: dict | None = None):
        if which == "last":
            return self._save_last(extra)
        self.model.save(self.out / which, self._meta_extra(extra))

    def _save_last(self, extra: dict | None = None):
        """Write the resume point as one unit: stage in last.tmp, then swap into last/.

        The previous valid copy is kept as last.prev until the new one is in place, so an
        interruption at any moment leaves at least one complete checkpoint on disk.
        """
        stage = self.out / "last.tmp"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        self.model.save(stage, self._meta_extra(extra))
        with open(stage / "optim.npz", "wb") as fh:
            np.savez(fh, **self.opt.state())
        st = {"step": self.step, "best": self.best, "rng": self.rng.bit_generator.state,
              "prng": self.prng.getstate()}
        with open(stage / "state.pkl", "wb") as fh:
            pickle.dump(st, fh)
        last, prev = self.out / "last", self.out / "last.prev"
        if prev.exists():
            shutil.rmtree(prev)
        if last.exists():
            os.rename(last, prev)
        os.rename(stage, last)
        if prev.exists():
            shutil.rmtree(prev)

    @staticmethod
    def _checkpoint_ok(d: Path) -> bool:
        """A checkpoint is valid only if all four files exist and meta.json and state.pkl agree on the step."""
        if not all((d / f).exists() for f in ("weights.npz", "meta.json", "optim.npz", "state.pkl")):
            return False
        try:
            with open(d / "state.pkl", "rb") as fh:
                st = pickle.load(fh)
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            return int(meta["step"]) == int(st["step"])
        except Exception:
            return False

    def try_resume(self) -> bool:
        d = next((c for c in (self.out / "last", self.out / "last.prev") if self._checkpoint_ok(c)), None)
        if d is None:
            return False
        m = CRNN.load(d)
        if m.charset.hash != self.charset.hash:
            raise ValueError("checkpoint vocabulary differs from current charset")
        self.model.load_state_dict(m.state_dict())
        with np.load(d / "optim.npz") as z:
            self.opt.load_state({k: z[k] for k in z.files})
        with open(d / "state.pkl", "rb") as fh:
            st = pickle.load(fh)
        self.step, self.best = st["step"], st["best"]
        self.rng.bit_generator.state = st["rng"]
        self.prng.setstate(st["prng"])
        self.log(f"resumed from {d} at step {self.step} (best val CER {self.best:.4f})")
        return True

    # ------------------------------------------------------------ data
    def _one(self):
        cfg = self.cfg
        r = self.rng.random()
        if self.renderer is not None and r < cfg.synth_ratio:
            for _ in range(5):
                text = self.sampler.sample()
                img = self.renderer.render(text)
                if img is not None:
                    return augment(img, self.rng, cfg.augment), text, None
        if self.words is not None and r < cfg.synth_ratio + cfg.word_mix:
            got = self.words.sample_line(self.rng)
            if got is not None:
                img, text, ref_h = got
                return augment(img, self.rng, cfg.augment), text, ref_h
        s = self.train_set[int(self.rng.integers(len(self.train_set)))]
        img = augment(s.crop, self.rng, cfg.augment) if cfg.augment > 0 else s.crop
        ref = s.ref_h
        if ref and img.shape[0] != s.crop.shape[0]:
            ref = ref * img.shape[0] / s.crop.shape[0]
        return img, s.text, ref

    def batch(self):
        arrs, tgts = [], []
        tries = 0
        while len(arrs) < self.cfg.batch and tries < self.cfg.batch * 10:
            tries += 1
            img, text, ref_h = self._one()
            a, _ = prepare_line(img, self.mcfg, ref_h)
            ids = self.charset.encode(logical_to_sweep(text))
            if not ids or ctc_min_frames(ids) > a.shape[1] // self.mcfg.wstride:
                continue
            arrs.append(a)
            tgts.append(np.array(ids))
        x, lens = batch_lines(arrs, self.mcfg)
        return x, lens, tgts

    def lr_at(self, step: int) -> float:
        c = self.cfg
        if step < c.warmup:
            return c.lr * (step + 1) / c.warmup
        p = min(1.0, (step - c.warmup) / max(1, c.steps - c.warmup))
        return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1 + math.cos(math.pi * p))

    # ------------------------------------------------------------ eval
    def evaluate(self, samples: list[Sample], limit: int = 0) -> tuple[Report, list]:
        self.model.train(False)
        rep = Report()
        rows = []
        items = samples[:limit] if limit else samples
        prepared = [prepare_line(s.crop, self.mcfg, s.ref_h)[0] for s in items]
        order = sorted(range(len(items)), key=lambda i: prepared[i].shape[1])
        for k in range(0, len(order), 8):
            idx = order[k:k + 8]
            x, lens = batch_lines([prepared[i] for i in idx], self.mcfg)
            lg = self.model.forward(x, lens)
            for j, i in enumerate(idx):
                d = greedy_decode(lg[:, j], int(lens[j]), self.charset)
                rep.add(items[i].text, d.text)
                rows.append((items[i].rid, items[i].text, d.text, d.conf))
        self.model.train(True)
        return rep, rows

    # ------------------------------------------------------------ loop
    def fit(self, stop_flag=None) -> dict:
        self.try_resume()
        self.model.train(True)
        hist = open(self.out / "history.jsonl", "a", encoding="utf-8")
        t0 = time.time()
        losses = []
        while self.step < self.cfg.steps:
            if stop_flag is not None and stop_flag():
                self.log("stop requested; saving")
                self.save("last")
                break
            x, lens, tgts = self.batch()
            if not tgts:
                continue
            self.opt.lr = self.lr_at(self.step)
            logits = self.model.forward(x, lens)
            loss, g = nn.ctc_loss(logits, tgts, lens)
            ok = np.isfinite(loss)
            n = max(1, int(ok.sum()))
            self.opt.zero_grad()
            self.model.backward(g / n)
            gn = self.opt.step()
            self.step += 1
            losses.append(float(loss[ok].mean()) if ok.any() else float("nan"))
            if self.step % 25 == 0:
                self.log(f"step {self.step} loss {np.nanmean(losses[-25:]):.3f} lr {self.opt.lr:.2e} "
                         f"gnorm {gn:.2f} {(time.time() - t0) / max(1, len(losses)):.2f}s/step")
            if self.step % self.cfg.eval_every == 0 or self.step == self.cfg.steps:
                rec = {"step": self.step, "loss": float(np.nanmean(losses[-self.cfg.eval_every:])),
                       "time": round(time.time() - t0, 1)}
                if self.val_set:
                    rep, _ = self.evaluate(self.val_set)
                    rec["val"] = rep.to_json()
                    v = rep.cer.rate
                    if v < self.best:
                        self.best = v
                        self.save("best", {"val_report": rep.to_json()})
                    rec["best"] = self.best
                    self.log(f"== step {self.step} val CER {v:.4f} (no-diac {rep.cer_nodiac.rate:.4f}, "
                             f"no-space {rep.cer_nospace.rate:.4f}) WER {rep.wer.rate:.4f} best {self.best:.4f}")
                hist.write(json.dumps(rec, ensure_ascii=False) + "\n")
                hist.flush()
                self.save("last")
            elif self.step % self.cfg.ckpt_every == 0:
                self.save("last")
        hist.close()
        if not (self.out / "best" / "weights.npz").exists():
            self.save("best")
        return {"step": self.step, "best_val_cer": self.best}
