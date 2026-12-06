"""Manual layout tools: draw, split, merge, reorder, delete lines.

They operate on the stored layout JSON of a page and never touch the
original scan.  Edited lines are marked ``manual`` and are cropped by their
polygon from then on.
"""
from __future__ import annotations

import copy
import uuid


def _rect(x0, y0, x1, y1):
    return [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]


def _renumber(lay: dict) -> dict:
    lay["lines"].sort(key=lambda l: l["order"])
    for k, l in enumerate(lay["lines"]):
        l["order"] = k + 1
    return lay


def _new_id(prefix="m") -> str:
    return f"{prefix}{uuid.uuid4().hex[:6]}"


def _find(lay, line_id):
    for i, l in enumerate(lay["lines"]):
        if l["id"] == line_id:
            return i, l
    raise KeyError(f"line {line_id} not found")


def add_line(layout: dict, bbox: list[int], kind: str = "paragraph", after: str | None = None) -> dict:
    lay = copy.deepcopy(layout)
    x0, y0, x1, y1 = bbox
    order = len(lay["lines"]) + 1
    if after:
        _, ref = _find(lay, after)
        order = ref["order"] + 0.5
    else:
        # place by vertical position
        before = [l for l in lay["lines"] if l["center_y"] < (y0 + y1) / 2 and l["kind"] == kind]
        if before:
            order = max(l["order"] for l in before) + 0.5
    lay["lines"].append({"id": _new_id(), "bbox": [x0, y0, x1, y1], "polygon": _rect(x0, y0, x1, y1),
                         "kind": kind, "order": order, "region": "manual", "center_y": (y0 + y1) / 2,
                         "review": [], "manual": True})
    return _renumber(lay)


def split_line(layout: dict, line_id: str, x: int) -> dict:
    """Split at page x.  For RTL text the right part keeps reading priority."""
    lay = copy.deepcopy(layout)
    i, l = _find(lay, line_id)
    x0, y0, x1, y1 = l["bbox"]
    if not x0 < x < x1:
        raise ValueError("split position outside the line")
    right = dict(l, id=_new_id("s"), bbox=[x, y0, x1, y1], polygon=_rect(x, y0, x1, y1), manual=True)
    left = dict(l, id=_new_id("s"), bbox=[x0, y0, x, y1], polygon=_rect(x0, y0, x, y1), manual=True,
                order=l["order"] + 0.5)
    lay["lines"][i] = right
    lay["lines"].append(left)
    return _renumber(lay)


def merge_lines(layout: dict, line_ids: list[str]) -> dict:
    lay = copy.deepcopy(layout)
    ls = [_find(lay, i)[1] for i in line_ids]
    x0 = min(l["bbox"][0] for l in ls); y0 = min(l["bbox"][1] for l in ls)
    x1 = max(l["bbox"][2] for l in ls); y1 = max(l["bbox"][3] for l in ls)
    first = min(ls, key=lambda l: l["order"])
    merged = dict(first, id=_new_id("g"), bbox=[x0, y0, x1, y1], polygon=_rect(x0, y0, x1, y1), manual=True,
                  center_y=(y0 + y1) / 2)
    lay["lines"] = [l for l in lay["lines"] if l["id"] not in set(line_ids)] + [merged]
    return _renumber(lay)


def reorder(layout: dict, ordered_ids: list[str]) -> dict:
    lay = copy.deepcopy(layout)
    pos = {lid: k for k, lid in enumerate(ordered_ids)}
    rest = [l for l in lay["lines"] if l["id"] not in pos]
    for l in lay["lines"]:
        if l["id"] in pos:
            l["order"] = pos[l["id"]] + 1
    for k, l in enumerate(sorted(rest, key=lambda l: l["order"])):
        l["order"] = len(pos) + k + 1
    return _renumber(lay)


def delete_line(layout: dict, line_id: str) -> dict:
    lay = copy.deepcopy(layout)
    lay["lines"] = [l for l in lay["lines"] if l["id"] != line_id]
    return _renumber(lay)


def set_kind(layout: dict, line_id: str, kind: str) -> dict:
    lay = copy.deepcopy(layout)
    _, l = _find(lay, line_id)
    l["kind"] = kind
    return lay
