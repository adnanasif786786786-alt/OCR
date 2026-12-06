"""Move the proofread pilot pages from the TEST split to TRAIN and apply the proofread text.

Pilot pages: hajj_guide p10, aulad p19, panj_more p62.
For every transcribed line of those pages, the proofread line (runs/pilot_proofreading/<tag>_corrected.tsv)
that best matches the old ground truth replaces the text, but only if the match is close (CER < 0.30).
Lines that do not match (e.g. the hajj page number "۹") keep the original text.

Run ONLY after the original lines.jsonl files are backed up (runs/split_backup_before_pilot_*).
Usage (project root): python -I scripts/apply_pilot_proofread.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from naqsh.data.schema import load_jsonl  # noqa: E402
from naqsh.eval.evaluate import Score_rate  # noqa: E402

PILOT = [("hajj_guide", 10, "hajj_guide_p10"), ("aulad", 19, "aulad_p19"), ("panj_more", 62, "panj_more_p62")]
MATCH_LIMIT = 0.30


def read_corrected(tag: str) -> list[str]:
    path = ROOT / "runs" / "pilot_proofreading" / f"{tag}_corrected.tsv"
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    out = []
    for raw in lines:
        cells = raw.split("\t") + [""] * 5
        text = cells[2].strip()
        if text.startswith("(حذف"):
            continue
        if text:
            out.append(text)
    return out


def main() -> None:
    log = {}
    for ds, page, tag in PILOT:
        path = ROOT / "datasets" / ds / "lines.jsonl"
        recs = load_jsonl(path)
        corrected = read_corrected(tag)
        changes = []
        for r in recs:
            if r["page"] != page or r.get("status") != "transcribed":
                continue
            best = min(corrected, key=lambda c: Score_rate(r["text"], c))
            if Score_rate(r["text"], best) < MATCH_LIMIT and best != r["text"]:
                changes.append({"id": r["id"], "old": r["text"], "new": best})
                r["text"] = best
        for r in recs:
            if r["page"] == page:
                r["split"] = "train"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        log[tag] = changes
        print(f"{tag}: moved to train, text changed on {len(changes)} lines")
    out = ROOT / "runs" / "pilot_text_changes.json"
    out.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("log:", out)


if __name__ == "__main__":
    main()
