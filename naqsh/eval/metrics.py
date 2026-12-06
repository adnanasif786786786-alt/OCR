"""OCR metrics.

CER = (substitutions + deletions + insertions) / reference characters.
Variants: with diacritics (primary), without diacritics (secondary),
without spaces (diagnostic: separates spacing ambiguity from letters).
WER on whitespace-separated words.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..text.normalize import normalize_target, strip_diacritics


def edit_ops(ref, hyp) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of a minimum edit alignment."""
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]  # (cost, S, D, I)
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        r = ref[i - 1]
        for j in range(1, m + 1):
            c_sub = prev[j - 1]
            sub = (c_sub[0] + (r != hyp[j - 1]), c_sub[1] + (r != hyp[j - 1]), c_sub[2], c_sub[3])
            d = prev[j]
            dele = (d[0] + 1, d[1], d[2] + 1, d[3])
            ins_ = cur[j - 1]
            ins = (ins_[0] + 1, ins_[1], ins_[2], ins_[3] + 1)
            cur.append(min(sub, dele, ins))
        prev = cur
    _, s, d, i = prev[m]
    return s, d, i


@dataclass
class Score:
    S: int = 0
    D: int = 0
    I: int = 0
    N: int = 0

    def add(self, ref, hyp):
        s, d, i = edit_ops(ref, hyp)
        self.S += s
        self.D += d
        self.I += i
        self.N += len(ref)

    @property
    def rate(self) -> float:
        return (self.S + self.D + self.I) / max(1, self.N)

    def to_json(self) -> dict:
        return {"rate": round(self.rate, 5), "S": self.S, "D": self.D, "I": self.I, "N": self.N}


@dataclass
class Report:
    cer: Score = field(default_factory=Score)
    cer_nodiac: Score = field(default_factory=Score)
    cer_nospace: Score = field(default_factory=Score)
    wer: Score = field(default_factory=Score)
    lines: int = 0
    exact_lines: int = 0

    def add(self, ref: str, hyp: str):
        ref, hyp = normalize_target(ref), normalize_target(hyp)
        self.cer.add(ref, hyp)
        self.cer_nodiac.add(strip_diacritics(ref), strip_diacritics(hyp))
        self.cer_nospace.add(ref.replace(" ", ""), hyp.replace(" ", ""))
        self.wer.add(ref.split(), hyp.split())
        self.lines += 1
        self.exact_lines += int(ref == hyp)

    def to_json(self) -> dict:
        return {"lines": self.lines, "exact_lines": self.exact_lines,
                "CER": self.cer.to_json(), "CER_no_diacritics": self.cer_nodiac.to_json(),
                "CER_no_spaces": self.cer_nospace.to_json(), "WER": self.wer.to_json()}


def cer(ref: str, hyp: str) -> float:
    s = Score()
    s.add(normalize_target(ref), normalize_target(hyp))
    return s.rate
