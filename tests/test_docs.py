"""The docs: links that resolve, and published numbers that match the measurements.

Two kinds of rot are worth failing a build over:

* a reference to a file that is not there — including the one an error message
  sends the user to, which is worse than no reference at all;
* an accuracy figure in a table that no longer matches the run it came from.
  This project states its numbers carefully and flags where they are optimistic,
  so a stale percentage is a real defect, not a typo.
"""
import io
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = DOCS / "results" / "engines_test.json"
MD = [ROOT / "README.md"] + sorted(DOCS.glob("*.md"))

# label in engines_test.json -> how the per-line table names it
TABLE_NAME = {"builtin": "Built-in model", "easyocr": "EasyOCR (ur)",
              "tesseract": "Tesseract (urd_nast)"}


def _src(p: Path) -> str:
    return io.open(p, encoding="utf-8").read()


@pytest.mark.parametrize("doc", MD, ids=lambda p: p.name)
def test_every_reference_resolves(doc):
    """Markdown links, and `docs/X.md` written in prose or printed by the code."""
    s = _src(doc)
    refs = set(re.findall(r"\]\(([^)#]+)\)", s)) | set(re.findall(r"`(docs/[A-Za-z_0-9]+\.md)`", s))
    missing = sorted(t for t in refs if not t.startswith(("http", "mailto"))
                     and not (Path(t).exists() or (doc.parent / t).exists()))
    assert not missing, f"{doc.name} points at files that do not exist: {missing}"


def test_paths_named_in_error_messages_exist():
    """A message that sends the user to a missing file is worse than saying nothing."""
    missing = []
    for py in sorted((ROOT / "naqsh").rglob("*.py")):
        for ref in re.findall(r"(docs/[A-Za-z_0-9]+\.md)", _src(py)):
            if not (ROOT / ref).exists():
                missing.append(f"{py.relative_to(ROOT).as_posix()} -> {ref}")
    assert not missing, f"code points users at missing docs: {missing}"


def test_published_engine_numbers_match_the_measurements():
    """The per-line table in docs/OCR_ENGINE.md must say what the run actually measured."""
    runs = {r["label"]: r for r in json.loads(_src(RESULTS))["runs"]}
    assert set(runs) == set(TABLE_NAME), f"results file has {sorted(runs)}"
    table = _src(DOCS / "OCR_ENGINE.md")
    for label, name in TABLE_NAME.items():
        row = re.search(r"^\|\s*%s\s*\|(.+)$" % re.escape(name), table, re.M)
        assert row, f"no row for {name!r} in the per-line table"
        cells = [c.strip().strip("*").strip() for c in row.group(1).split("|")]
        got = [c for c in cells if c.endswith("%")]
        assert len(got) >= 3, f"{name}: expected three percentages, found {got}"
        want = [f"{runs[label]['cer'] * 100:.1f} %", f"{runs[label]['cer_ns'] * 100:.1f} %",
                f"{runs[label]['word_hit'] * 100:.1f} %"]
        assert got[:3] == want, f"{name}: table says {got[:3]}, measurement says {want}"


def test_the_line_count_and_word_count_are_quoted_correctly():
    rep = json.loads(_src(RESULTS))
    for doc in ("OCR_ENGINE.md", "WORD_SEARCH.md", "TESSERACT.md"):
        s = _src(DOCS / doc)
        if str(rep["lines"]) not in s:
            pytest.fail(f"{doc} does not quote the {rep['lines']}-line split it relies on")
    assert f"{rep['runs'][0]['words']:,}" in _src(DOCS / "OCR_ENGINE.md")


def test_word_search_doc_covers_the_features_the_cli_offers():
    """Every find-word option is documented, so the doc cannot fall behind the command."""
    from naqsh.cli import build_parser
    sub = build_parser()._subparsers._group_actions[0].choices["find-word"]
    flags = {o for a in sub._actions for o in a.option_strings if o.startswith("--")}
    doc = _src(DOCS / "WORD_SEARCH.md")
    undocumented = sorted(f for f in flags if f not in doc and f not in ("--help",))
    assert not undocumented, f"not in docs/WORD_SEARCH.md: {undocumented}"
