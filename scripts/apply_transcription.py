"""Merge transcription.tsv (id<TAB>text<TAB>status) and page-level splits into lines.jsonl.

Does NOT re-segment: line polygons/crops stay frozen once a dataset exists.

    python scripts/apply_transcription.py datasets/hajj_guide --test 6,10,14,18,21 --val 12,20 \
        --transcriber "Claude (AI), from page images" [--group 1=2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from naqsh.data.schema import load_jsonl, save_jsonl, validate  # noqa: E402
from naqsh.text.charset import DIACRITICS  # noqa: E402
from naqsh.text.normalize import normalize_target  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_book_dataset import read_tsv  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--test", default="")
    ap.add_argument("--val", default="")
    ap.add_argument("--transcriber", default="")
    a = ap.parse_args(argv)
    d = Path(a.dataset)
    recs = load_jsonl(d / "lines.jsonl")
    tsv = read_tsv(d / "transcription.tsv")
    test = {int(x) for x in a.test.split(",") if x}
    val = {int(x) for x in a.val.split(",") if x}
    for r in recs:
        if r["id"] in tsv:
            r["text"], r["status"] = tsv[r["id"]]
            r["text"] = normalize_target(r["text"])
            if a.transcriber and r["status"] in ("transcribed",):
                r["transcriber"] = a.transcriber
        r["has_diacritics"] = any(c in DIACRITICS for c in r["text"])
        r["split"] = "test" if r["page"] in test else "val" if r["page"] in val else "train"
    save_jsonl(d / "lines.jsonl", recs)
    rep = validate(recs, d)
    print("errors:", len(rep["errors"]), rep["errors"][:5])
    print("warnings:", len(rep["warnings"]))
    print(rep["stats"])


if __name__ == "__main__":
    main()
