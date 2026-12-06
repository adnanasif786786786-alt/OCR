"""Thin wrapper: python scripts/train_run.py RUN_DIR key=value ...  (values parsed as JSON when possible)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from naqsh.model.train import TrainConfig, Trainer
from naqsh.model.crnn import ModelConfig

out = sys.argv[1]
kw, mkw = {}, {}
for a in sys.argv[2:]:
    k, v = a.split("=", 1)
    try:
        v = json.loads(v)
    except Exception:
        pass
    (mkw if k.startswith("m.") else kw)[k[2:] if k.startswith("m.") else k] = v
cfgp = Path(out) / "config.json"
if cfgp.exists() and not kw and not mkw:
    cfg = TrainConfig(**json.loads(cfgp.read_text(encoding="utf-8")))
else:
    m = ModelConfig(**{**{}, **mkw}).to_json() if mkw else ModelConfig().to_json()
    cfg = TrainConfig(out=out, model=m, **kw)
Trainer(cfg, log=lambda *a: print(*a, flush=True)).fit()
