import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from naqsh.imaging.io import ImportErrorNaqsh, list_pages, load_page, parse_page_selection
from naqsh.imaging.preprocess import (Contrast, Crop, Denoise, Deskew, Pipeline, Rotate, SplitHalf, estimate_skew,
                                      ink_map)
from naqsh.layout import edit
from naqsh.layout.segment import Segmenter, line_crop

FX = Path(__file__).parent / "fixtures"


def test_page_selection():
    assert parse_page_selection("1-3,7,10-", 12) == [0, 1, 2, 6, 9, 10, 11]
    assert parse_page_selection(None, 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        parse_page_selection("5-9", 6)


def test_import_pdf_tiff_png_folder_and_corrupt(tmp_path):
    refs = list_pages([FX / "book3.pdf"], "2-3")
    assert [r.page_index for r in refs] == [1, 2] and refs[0].kind == "pdf"
    pg = load_page(refs[0], 100)
    assert pg.image.mode == "RGB" and pg.existing_text  # this PDF has an (InPage) text layer …
    assert pg.meta["existing_text"]["looks_unicode_urdu_arabic"] is False  # … that is not Unicode Urdu
    t = list_pages([FX / "two_pages.tif"])
    assert len(t) == 2 and t[1].kind == "tiff"
    assert load_page(t[1]).image.size == (526, 784)
    d = tmp_path / "scans"
    d.mkdir()
    for n in ("p10.png", "p2.png", "p1.png"):
        Image.new("RGB", (50, 60), "white").save(d / n)
    assert [Path(r.source).name for r in list_pages([d])] == ["p1.png", "p2.png", "p10.png"]
    with pytest.raises(ImportErrorNaqsh):
        list_pages([FX / "corrupt.pdf"])


def test_original_file_untouched(tmp_path):
    import hashlib
    h = hashlib.sha256((FX / "book3.pdf").read_bytes()).hexdigest()
    for r in list_pages([FX / "book3.pdf"]):
        load_page(r, 72)
    assert hashlib.sha256((FX / "book3.pdf").read_bytes()).hexdigest() == h


def test_ink_map_reads_coloured_text_on_yellow():
    img = Image.new("RGB", (200, 80), (255, 249, 115))
    a = np.asarray(img).copy()
    a[20:40, 20:60] = (200, 30, 40)   # red
    a[20:40, 80:120] = (30, 30, 140)  # blue
    a[20:40, 140:180] = (40, 140, 60)  # green
    ink = ink_map(Image.fromarray(a))
    assert ink[30, 40] > 150 and ink[30, 100] > 150 and ink[30, 160] > 150
    assert ink[60, 100] < 20  # paper


def test_pipeline_inverse_mapping_and_undo():
    img = Image.open(FX / "acceptance_page.png").convert("RGB")
    p = Pipeline([Rotate(2.5), Crop(30, 40, 1500, 2000), SplitHalf("right"), Contrast("clahe"), Denoise()])
    out = p.apply(img)
    pts = np.array([[10, 20], [300, 400], [700, 1500]], float)
    back = p.from_original(p.to_original(pts))
    assert np.abs(back - pts).max() < 1e-6
    assert p.undo().name == "denoise" and len(p.ops) == 4
    p2 = Pipeline.from_json(json.loads(json.dumps(p.to_json())))
    assert [o.name for o in p2.ops] == [o.name for o in p.ops]
    assert out.size[0] < img.size[0]


def test_deskew_recovers_rotation():
    img = Image.open(FX / "acceptance_page.png").convert("RGB")
    tilted = Rotate(-2.0).apply(img)
    assert abs(estimate_skew(tilted) - 2.0) <= 0.3
    d = Deskew().resolve(tilted)
    assert abs(d.params["angle"] - 2.0) <= 0.3


def test_denoise_keeps_dots_near_text():
    a = np.full((120, 200, 3), 255, np.uint8)
    a[50:60, 40:160] = 0      # a stroke
    a[40:43, 90:93] = 0       # a dot (nuqta) just above it
    a[5:7, 5:7] = 0           # isolated speck far away
    out = np.asarray(Denoise(min_area=12, protect_px=20).apply(Image.fromarray(a)))
    assert out[41, 91].max() < 100      # dot kept
    assert out[6, 6].min() > 200        # speck removed


def test_acceptance_layout():
    img = Image.open(FX / "acceptance_page.png").convert("RGB")
    lay = Segmenter().segment(img)
    truth = json.loads((FX / "acceptance_truth.json").read_text(encoding="utf-8"))["lines"]
    kinds = [l.kind for l in lay.lines]
    assert kinds[:3] == ["running_header", "page_number", "heading"]
    assert kinds.count("verse") == 2 and kinds[-1] == "footnote"
    # right column (x > middle) entirely before left column in reading order
    body = [l for l in lay.lines if l.kind == "paragraph"]
    xs = [(l.bbox[0] + l.bbox[2]) / 2 for l in body]
    switch = [x < img.width / 2 for x in xs]
    assert switch == sorted(switch) and any(switch) and not all(switch)
    # verse: right misra first
    v = [l for l in lay.lines if l.kind == "verse"]
    assert v[0].bbox[0] > v[1].bbox[0]
    # every truth line is covered by one predicted line
    def cover(t):
        best = 0
        for l in lay.lines:
            x0, y0 = max(t[0], l.bbox[0]), max(t[1], l.bbox[1])
            x1, y1 = min(t[2], l.bbox[2]), min(t[3], l.bbox[3])
            if x1 > x0 and y1 > y0:
                best = max(best, (x1 - x0) * (y1 - y0) / ((t[2] - t[0]) * (t[3] - t[1])))
        return best
    assert all(cover(t["bbox"]) > 0.7 for t in truth)  # truth boxes include font side-bearings


def test_line_crop_excludes_neighbour_pixels():
    img = Image.open(FX / "acceptance_page.png").convert("RGB")
    lay = Segmenter().segment(img)
    l = [x for x in lay.lines if x.kind == "paragraph"][0]
    crop = line_crop(lay, l)
    assert crop.shape[0] < 3 * (l.bbox[3] - l.bbox[1]) and crop.max() > 200


def test_layout_edit_ops():
    img = Image.open(FX / "acceptance_page.png").convert("RGB")
    lay = Segmenter().segment(img).to_json()
    n = len(lay["lines"])
    tgt = [l for l in lay["lines"] if l["kind"] == "paragraph"][0]
    mid = (tgt["bbox"][0] + tgt["bbox"][2]) // 2
    s = edit.split_line(lay, tgt["id"], mid)
    assert len(s["lines"]) == n + 1
    parts = sorted([l for l in s["lines"] if l.get("manual")], key=lambda l: l["order"])
    assert parts[0]["bbox"][0] >= parts[1]["bbox"][0]  # right part read first
    m = edit.merge_lines(s, [p["id"] for p in parts])
    assert len(m["lines"]) == n
    ids = [l["id"] for l in m["lines"]]
    r = edit.reorder(m, ids[::-1])
    assert [l["id"] for l in r["lines"]] == ids[::-1]
    a = edit.add_line(r, [100, 1500, 600, 1560])
    assert len(a["lines"]) == n + 1
    d = edit.delete_line(a, a["lines"][0]["id"])
    assert len(d["lines"]) == n
    assert [l["order"] for l in d["lines"]] == list(range(1, n + 1))


def test_ruled_table_cells_right_to_left():
    img = Image.open(FX / "table_page.png").convert("RGB")
    lay = Segmenter().segment(img)
    assert any(r.kind == "table" for r in lay.regions)
    cells = [l for l in lay.lines if l.kind == "table_cell"]
    assert len(cells) == 8
    for a, b in zip(cells[0::2], cells[1::2]):   # each row: right cell first
        assert a.bbox[0] > b.bbox[0]
