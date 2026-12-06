"""Line verification: a person marks a line as checked; progress counts and export filter."""
import sqlite3

from naqsh.cli import _pages_for_export
from naqsh.project.store import Project

FX = __import__("pathlib").Path(__file__).parent / "fixtures"


def _line(i, text):
    return {"id": f"L{i}", "order": i, "kind": "paragraph", "region": "body", "bbox": [0, 0, 10, 10],
            "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]], "text": text, "raw_sweep": text, "raw_ids": [],
            "conf": 0.9, "min_conf": 0.9, "char_conf": [], "char_x": [], "low_conf_chars": [],
            "suspicious": False, "layout_review": False}


def _project_with_result(tmp_path):
    p = Project(tmp_path / "proj", create=True)
    pid = p.add_document(FX / "book3.pdf", "1")[0]
    run = p.get_or_create_run("mv", "vh", "m", {})
    res = {"lines": [_line(1, "پہلی"), _line(2, "دوسری"), _line(3, "تیسری")], "width": 100, "height": 100,
           "existing_text_layer": {}}
    p.save_result(run, pid, "done", res)
    return p, pid, run


def test_verify_single_line_and_stats(tmp_path):
    p, pid, run = _project_with_result(tmp_path)
    assert p.verify_stats(run, pid) == (0, 3)
    p.set_verified(pid, ["L2"], True)
    assert p.verify_stats(run, pid) == (1, 3)
    lines = {l["id"]: l for l in p.page_lines(run, pid)}
    assert lines["L2"]["verified"] is True and lines["L1"]["verified"] is False
    p.set_verified(pid, ["L2"], False)
    assert p.verify_stats(run, pid) == (0, 3)


def test_verify_all_lines_of_page(tmp_path):
    p, pid, run = _project_with_result(tmp_path)
    p.set_verified(pid, ["L1", "L2", "L3"], True)
    assert p.verify_stats(run, pid) == (3, 3)


def test_verifying_does_not_change_text(tmp_path):
    p, pid, run = _project_with_result(tmp_path)
    p.correct(pid, "L1", "درست متن")
    p.set_verified(pid, ["L1"], True)
    line = next(l for l in p.page_lines(run, pid) if l["id"] == "L1")
    assert line["text"] == "درست متن" and line["verified"] and line["corrected"]


def test_export_verified_only_keeps_checked_lines(tmp_path):
    p, pid, run = _project_with_result(tmp_path)
    p.set_verified(pid, ["L1", "L3"], True)
    all_lines = _pages_for_export(p, run)[0]["lines"]
    only = _pages_for_export(p, run, verified_only=True)[0]["lines"]
    assert [l["id"] for l in all_lines] == ["L1", "L2", "L3"]
    assert [l["id"] for l in only] == ["L1", "L3"]


def test_old_project_gets_verified_column(tmp_path):
    # a project created before this feature has no 'verified' column; opening it must migrate it
    folder = tmp_path / "old"
    p = Project(folder, create=True)
    p.close()
    db = sqlite3.connect(folder / "project.sqlite")
    db.execute("DROP TABLE corrections")
    db.execute("CREATE TABLE corrections(page_id INTEGER NOT NULL, line_id TEXT NOT NULL, text TEXT NOT NULL, "
               "status TEXT DEFAULT 'corrected', add_to_training INTEGER DEFAULT 0, updated_at TEXT, "
               "PRIMARY KEY(page_id, line_id))")
    db.commit()
    db.close()
    p2 = Project(folder)
    cols = {r[1] for r in p2.db.execute("PRAGMA table_info(corrections)")}
    assert "verified" in cols
    p2.close()
