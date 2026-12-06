"""Page → regions → text lines, designed for Nastaliq as well as Naskh.

Nastaliq lines cascade diagonally, letters such as ے ی ں hang far below the
baseline and harakat of the next line sit close above it, so a white gap
between lines often does not exist.  Instead of cutting at white rows we:

1. build a colour-aware ink map and connected components;
2. separate *main* bodies from *small* marks (nuqte, harakat);
3. find line centres from the smoothed row profile of main bodies only;
4. assign each main body to the line band holding most of its ink
   (bodies touching two lines are split at the profile valley);
5. attach each small mark to the line whose ink is nearest in pixels;
6. crop each line with *its own* pixels only, so tails of the line above
   and marks of the line below never leak into the recogniser input.

Regions: running_header, page_number, heading, paragraph, verse, footnote,
margin_note, table, image, rule.  Ambiguous results are flagged for review.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from PIL import Image

from ..imaging.preprocess import binarize, ink_map


@dataclass
class Line:
    id: str
    bbox: list[int]                       # x0, y0, x1, y1 (page px)
    polygon: list[list[int]]              # outline points
    kind: str = "paragraph"               # paragraph|heading|verse|running_header|page_number|footnote|margin_note
    order: int = 0
    region: str = ""
    center_y: float = 0.0
    review: list[str] = field(default_factory=list)
    comp_ids: list[int] = field(default_factory=list)   # internal (label ids)
    manual: bool = False

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("comp_ids", None)
        return d


@dataclass
class Region:
    id: str
    kind: str
    bbox: list[int]
    order: int = 0
    review: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class PageLayout:
    width: int
    height: int
    regions: list[Region]
    lines: list[Line]
    stroke: float
    pitch: float
    labels: np.ndarray | None = None        # component label image (not serialised)
    ink: np.ndarray | None = None

    def to_json(self) -> dict:
        return {
            "width": self.width, "height": self.height, "stroke": self.stroke, "pitch": self.pitch,
            "regions": [r.to_json() for r in self.regions],
            "lines": [ln.to_json() for ln in self.lines],
        }

    @classmethod
    def from_json(cls, d: dict) -> "PageLayout":
        lines = [Line(**{k: v for k, v in ln.items() if k in Line.__dataclass_fields__}) for ln in d["lines"]]
        regs = [Region(**r) for r in d["regions"]]
        return cls(d["width"], d["height"], regs, lines, d.get("stroke", 3.0), d.get("pitch", 60.0))


# ------------------------------------------------------------------ helpers

def _stroke_width(b: np.ndarray) -> float:
    dist = cv2.distanceTransform(b, cv2.DIST_L2, 3)
    ridge = dist[(dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)))]
    if ridge.size == 0:
        return 3.0
    return float(max(1.5, 2.0 * np.median(ridge)))


def _rules(b: np.ndarray, min_len: int, horizontal: bool = True) -> list[tuple[int, int, int, int]]:
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1) if horizontal else (1, min_len))
    m = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def _smooth(v: np.ndarray, sigma: float) -> np.ndarray:
    r = int(max(1, round(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / max(sigma, 0.5)) ** 2)
    k /= k.sum()
    return np.convolve(v, k, mode="same")


def _peaks(prof: np.ndarray, min_dist: int, rel_height: float) -> list[int]:
    thr = rel_height * prof.max() if prof.size and prof.max() > 0 else 1e9
    cand = [i for i in range(1, len(prof) - 1)
            if prof[i] >= prof[i - 1] and prof[i] > prof[i + 1] and prof[i] >= thr]
    cand.sort(key=lambda i: -prof[i])
    chosen: list[int] = []
    for c in cand:
        if all(abs(c - o) >= min_dist for o in chosen):
            chosen.append(c)
    return sorted(chosen)


def _estimate_pitch(prof: np.ndarray, stroke: float) -> float:
    p = prof - prof.mean()
    if not np.any(p):
        return 20 * stroke
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    lo, hi = int(4 * stroke), min(len(ac) - 1, int(45 * stroke))
    if hi <= lo + 2:
        return 20 * stroke
    seg = ac[lo:hi]
    loc = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1] and seg[i] > 0]
    if not loc:
        return 20 * stroke
    best = max(loc, key=lambda i: seg[i])
    # prefer the fundamental: an earlier peak at about half the lag with comparable height
    for i in loc:
        if i < best and abs((lo + i) * 2 - (lo + best)) < 0.15 * (lo + best) and seg[i] > 0.6 * seg[best]:
            best = i
            break
    return float(lo + best)


# ------------------------------------------------------------------ main

class Segmenter:
    def __init__(self, min_rule_frac: float = 0.45):
        self.min_rule_frac = min_rule_frac

    def segment(self, img: Image.Image | np.ndarray, ink: np.ndarray | None = None) -> PageLayout:
        if ink is None:
            ink = ink_map(img)
        h, w = ink.shape
        b = binarize(ink)
        stroke = _stroke_width(b)

        regions: list[Region] = []
        # ---- rules and frames
        hrules = [r for r in _rules(b, max(20, int(w * 0.12)), True)]
        long_h = [r for r in hrules if (r[2] - r[0]) >= self.min_rule_frac * w]
        vrules = _rules(b, max(20, int(h * 0.04)), False)
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
        is_frame = np.zeros(n, bool)
        for i in range(1, n):
            x, y, cw, ch, area = st[i]
            fill = area / float(max(1, cw * ch))
            if cw > 0.5 * w and ch < 3 * stroke:
                is_frame[i] = True
            elif ch > 0.02 * h and cw > 0.03 * w and fill < 0.12:
                # hollow rectangle (box/frame): ink concentrated along its bbox edges
                m = lab[y:y + ch, x:x + cw] == i
                e = int(max(2, 2 * stroke))
                border = m[:e].sum() + m[-e:].sum() + m[e:-e, :e].sum() + m[e:-e, -e:].sum()
                if border > 0.85 * area:
                    is_frame[i] = True
        for (x0, y0, x1, y1) in hrules:
            ids = np.unique(lab[y0:y1, x0:x1])
            for i in ids:
                if i and st[i, 2] >= 0.8 * (x1 - x0):
                    is_frame[i] = True
        for (x0, y0, x1, y1) in vrules:
            ids = np.unique(lab[y0:y1, x0:x1])
            for i in ids:
                if i and st[i, 3] >= 0.8 * (y1 - y0) and st[i, 2] < 4 * stroke:
                    is_frame[i] = True
        for (x0, y0, x1, y1) in long_h:
            regions.append(Region(f"rule{len(regions)}", "rule", [x0, y0, x1, y1]))
        # ruled tables: components made mostly of straight horizontal+vertical lines
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(w * 0.06)), 1))
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, int(h * 0.025))))
        hv = (cv2.morphologyEx(b, cv2.MORPH_OPEN, kh) | cv2.morphologyEx(b, cv2.MORPH_OPEN, kv)).astype(np.float64)
        on_rule = np.bincount(lab.ravel(), weights=hv.ravel(), minlength=n)
        tables = []
        for i in range(1, n):
            x, y, cw, ch, area = st[i]
            if area > 50 and on_rule[i] > 0.6 * area and cw > 0.15 * w and ch > 0.04 * h:
                is_frame[i] = True
                inner = hv[y:y + ch, x:x + cw]
                hlines = int((inner.sum(1) > 0.5 * cw).sum() > 0) + int(np.count_nonzero(np.diff((inner.sum(1) > 0.5 * cw).astype(int)) == 1))
                vlines = int(np.count_nonzero(np.diff((inner.sum(0) > 0.5 * ch).astype(int)) == 1))
                if hlines >= 3 and vlines >= 2:
                    colmask = inner.sum(0) > 0.5 * ch
                    xs_v = [int(x + j) for j in np.nonzero(np.diff(colmask.astype(int)) == 1)[0]]
                    tables.append([int(x), int(y), int(x + cw), int(y + ch), xs_v])
                    regions.append(Region(f"table{len(tables)}", "table", tables[-1][:4]))

        # ---- pictures: areas dense in mid-tones (photos, halftones)
        is_image = np.zeros(n, bool)
        mid = ((ink > 50) & (ink < 200)).astype(np.uint8)
        f = 8
        ms = cv2.resize(mid.astype(np.float32), (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        dens = cv2.blur(ms, (9, 9))
        pic = (dens > 0.18).astype(np.uint8)
        pic = cv2.morphologyEx(pic, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        pn, plab, pst, _ = cv2.connectedComponentsWithStats(pic, connectivity=8)
        pic_boxes = []
        for j in range(1, pn):
            x, y, cw, ch, area = pst[j]
            if area * f * f > 0.03 * w * h:
                box = [int(x * f), int(y * f), int(min(w, (x + cw) * f)), int(min(h, (y + ch) * f))]
                pic_boxes.append(box)
                regions.append(Region(f"img{len(regions)}", "image", box))
        if pic_boxes:
            for i in range(1, n):
                cx, cy = cen[i]
                for (x0, y0, x1, y1) in pic_boxes:
                    if x0 <= cx <= x1 and y0 <= cy <= y1:
                        is_image[i] = True
                        break
        if sum((b[2] - b[0]) * (b[3] - b[1]) for b in pic_boxes) > 0.6 * w * h:
            for r in regions:
                if r.kind == "image":
                    r.review.append("page is mostly a picture; no text lines extracted")
            return PageLayout(w, h, regions, [], stroke, 0.0, lab, ink)

        # ---- header / footer zones from long rules
        def pure_rule(r):
            ids = np.unique(lab[r[1]:r[3], r[0]:r[2]])
            return all(st[i, 3] < max(4 * stroke, 0.025 * h) and st[i, 2] >= 0.8 * (r[2] - r[0]) for i in ids if i)
        top_rules = [r for r in long_h if r[3] < 0.22 * h and pure_rule(r)]
        bot_rules = [r for r in long_h if r[1] > 0.80 * h and pure_rule(r)]
        header_bottom = max((r[3] for r in top_rules), default=0)
        footer_top = min((r[1] for r in bot_rules), default=h)

        text_ids = [i for i in range(1, n) if not is_frame[i] and not is_image[i] and st[i, 4] >= 2]
        areas = np.array([st[i, 4] for i in text_ids]) if text_ids else np.array([1])
        small_area = max(8.0, 6.0 * stroke * stroke)
        small_h = 3.2 * stroke

        def zone(i: int) -> str:
            cy = st[i, 1] + st[i, 3] / 2
            if cy < header_bottom:
                return "header"
            if cy > footer_top:
                return "footer"
            return "body"

        zones: dict[str, list[int]] = {"header": [], "body": [], "footer": []}
        for i in text_ids:
            zones[zone(i)].append(i)

        lines: list[Line] = []
        pitch_all = []
        # header: cluster by x gaps into separate items (page number box / title)
        if zones["header"]:
            for grp in self._x_clusters(zones["header"], st, gap=6 * stroke):
                xs0 = min(st[i, 0] for i in grp); ys0 = min(st[i, 1] for i in grp)
                xs1 = max(st[i, 0] + st[i, 2] for i in grp); ys1 = max(st[i, 1] + st[i, 3] for i in grp)
                kind_h = "page_number" if (xs1 - xs0) < 0.07 * w and (xs0 < 0.25 * w or xs1 > 0.75 * w) else "running_header"
                lines.append(Line("", [int(xs0), int(ys0), int(xs1), int(ys1)], [], kind=kind_h,
                                  region="header", center_y=(ys0 + ys1) / 2, comp_ids=list(map(int, grp))))
            regions.append(Region("header", "header", [0, 0, w, int(header_bottom)]))

        # body: footnote separator = short rule in lower half
        body = zones["body"]
        foot_sep = None
        short = [r for r in hrules if (r[2] - r[0]) < self.min_rule_frac * w and r[1] > 0.5 * h
                 and r[1] < footer_top and r[1] > header_bottom]
        if short:
            foot_sep = min(r[1] for r in short)
        foot = [i for i in body if foot_sep is not None and st[i, 1] > foot_sep]
        body = [i for i in body if i not in set(foot)]

        for blk_name, ids, kind in (("body", body, "paragraph"), ("footnote", foot, "footnote"),
                                    ("footer", zones["footer"], "running_footer")):
            if not ids:
                continue
            blocks = self._blocks(ids, st, w, stroke, small_area) if blk_name == "body" else \
                [(c, "text") for c in self._columns(ids, st, w, stroke)]
            n_cols = max((sum(1 for b in blocks if b[1] == "column"), 1))
            for ci, (col, hint) in enumerate(blocks):
                ls, pitch = self._lines_in_block(col, lab, st, stroke, small_area, small_h, kind)
                if pitch and hint != "verse":
                    pitch_all.append(pitch)
                rid = f"{blk_name}{ci}"
                for ln in ls:
                    ln.region = rid
                    if hint == "verse":
                        ln.kind = "verse"
                if ls:
                    x0 = min(l.bbox[0] for l in ls); y0 = min(l.bbox[1] for l in ls)
                    x1 = max(l.bbox[2] for l in ls); y1 = max(l.bbox[3] for l in ls)
                    rk = {"body": "text", "footnote": "footnote", "footer": "footer"}[blk_name]
                    if hint == "verse":
                        rk = "verse"
                    elif blk_name == "body" and hint == "column" and (x1 - x0) < 0.25 * w and n_cols > 1:
                        rk = "margin_note"
                        for ln in ls:
                            ln.kind = "margin_note"
                    regions.append(Region(rid, rk, [x0, y0, x1, y1]))
                lines.extend(ls)

        pitch = float(np.median(pitch_all)) if pitch_all else 0.0
        self._classify(lines, lab, st, stroke, w)
        if tables:
            out_lines = []
            for ln in lines:
                cx, cy = (ln.bbox[0] + ln.bbox[2]) / 2, (ln.bbox[1] + ln.bbox[3]) / 2
                t = next((t for t in tables if t[0] <= cx <= t[2] and t[1] <= cy <= t[3]), None)
                if t is None:
                    out_lines.append(ln)
                    continue
                # one line per table cell, cells read right to left
                edges = sorted(set([t[0]] + t[4] + [t[2]]))
                cells: dict[int, list[int]] = {}
                for i in ln.comp_ids:
                    ccx = st[i, 0] + st[i, 2] / 2
                    k = max(0, np.searchsorted(edges, ccx) - 1)
                    cells.setdefault(int(k), []).append(i)
                for k in sorted(cells, reverse=True):
                    ids_k = cells[k]
                    bx0 = min(st[i, 0] for i in ids_k); by0 = min(st[i, 1] for i in ids_k)
                    bx1 = max(st[i, 0] + st[i, 2] for i in ids_k); by1 = max(st[i, 1] + st[i, 3] for i in ids_k)
                    out_lines.append(Line("", [int(bx0), int(by0), int(bx1), int(by1)], [], kind="table_cell",
                                          region=ln.region, center_y=ln.center_y, comp_ids=sorted(ids_k)))
            lines = out_lines
        self._order(lines, regions, w)
        for k, ln in enumerate(lines):
            ln.polygon = self._polygon(ln, lab)
        return PageLayout(w, h, regions, lines, stroke, pitch, lab, ink)

    # ---------------------------------------------------------------- parts
    @staticmethod
    def _x_clusters(ids, st, gap):
        ids = sorted(ids, key=lambda i: st[i, 0])
        groups, cur, right = [], [], -1e9
        for i in ids:
            x0, x1 = st[i, 0], st[i, 0] + st[i, 2]
            if cur and x0 > right + gap:
                groups.append(cur)
                cur, right = [], -1e9
            cur.append(i)
            right = max(right, x1)
        if cur:
            groups.append(cur)
        return groups

    def _blocks(self, ids, st, w, stroke, small_area):
        """Recursive-XY style blocking: horizontal bands, then vertical cuts per
        band; consecutive bands with the same cuts form a multi-column block.
        A single-line band with one central cut is a verse (two misras).
        Returns [(ids, hint)] in reading order, hint ∈ text|column|verse."""
        main = [i for i in ids if st[i, 4] > small_area]
        if not main:
            return [(ids, "text")]
        hmed = float(np.median([st[i, 3] for i in main]))
        y_lo = min(st[i, 1] for i in main)
        y_hi = max(st[i, 1] + st[i, 3] for i in main)
        occ = np.zeros(y_hi - y_lo + 1, bool)
        for i in main:
            occ[st[i, 1] - y_lo: st[i, 1] + st[i, 3] - y_lo] = True
        min_gap = max(3 * stroke, 0.25 * hmed)
        bands, start, y = [], 0, 0
        while y < len(occ):
            if not occ[y]:
                k = y
                while k < len(occ) and not occ[k]:
                    k += 1
                if k - y >= min_gap:
                    bands.append((start + y_lo, y + y_lo))
                    start = k
                y = k
            else:
                y += 1
        bands.append((start + y_lo, y_hi + 1))
        band_ids = [[] for _ in bands]
        for i in ids:
            cy = st[i, 1] + st[i, 3] / 2
            k = min(range(len(bands)), key=lambda b: 0 if bands[b][0] <= cy <= bands[b][1]
                    else min(abs(cy - bands[b][0]), abs(cy - bands[b][1])))
            band_ids[k].append(i)
        info = []
        for (a, b), bi in zip(bands, band_ids):
            if not bi:
                continue
            cuts = self._vcuts([i for i in bi if st[i, 4] > small_area] or bi, st, w, stroke)
            info.append({"ids": bi, "cuts": cuts, "h": b - a, "top": a, "bot": b})
        groups = []
        for it in info:
            g = groups[-1] if groups else None
            same = g is not None and len(g["cuts"]) == len(it["cuts"]) and all(
                abs(c1 - c2) < 0.06 * w for c1, c2 in zip(g["cuts"], it["cuts"]))
            if same and it["cuts"]:
                gap = it["top"] - g["bot"]
                limit = max(1.5 * hmed, 1.6 * g["h"] / g["bands"])
                if g["gaps"]:
                    limit = max(limit, 2.0 * float(np.median(g["gaps"])))
                same = gap <= limit
            if same:
                g["gaps"].append(it["top"] - g["bot"])
                g["ids"] += it["ids"]
                g["bands"] += 1
                g["h"] += it["h"]
                g["bot"] = it["bot"]
            else:
                groups.append({"ids": list(it["ids"]), "cuts": it["cuts"], "bands": 1, "h": it["h"],
                               "bot": it["bot"], "gaps": []})
        out = []
        for g in groups:
            if not g["cuts"]:
                out.append((g["ids"], "text"))
                continue
            bounds = [-1] + g["cuts"] + [10 ** 9]
            parts = []
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                part = [i for i in g["ids"] if lo <= st[i, 0] + st[i, 2] / 2 < hi]
                if part:
                    parts.append(part)
            parts = parts[::-1]  # right to left
            if g["bands"] == 1:
                widths = [max(st[i, 0] + st[i, 2] for i in pt) - min(st[i, 0] for i in pt) for pt in parts]
                x_l = min(st[i, 0] for i in g["ids"])
                x_r = max(st[i, 0] + st[i, 2] for i in g["ids"])
                gap_w = (min(st[i, 0] for i in parts[0]) - max(st[i, 0] + st[i, 2] for i in parts[1])) if len(parts) == 2 else 0
                verse = (len(parts) == 2 and min(widths) / max(1, max(widths)) > 0.55
                         and min(widths) > 0.2 * w and g["h"] < 2.2 * hmed
                         and gap_w > 0.05 * w and abs((x_l + x_r) / 2 - w / 2) < 0.06 * w)
                if verse:
                    out.extend((pt, "verse") for pt in parts)
                else:
                    out.append((g["ids"], "text"))
                continue
            for part in parts:
                out.append((part, "column"))
        return out

    @staticmethod
    def _vcuts(ids, st, w, stroke):
        x_lo = min(st[i, 0] for i in ids)
        x_hi = max(st[i, 0] + st[i, 2] for i in ids)
        occ = np.zeros(w + 2, bool)
        for i in ids:
            occ[st[i, 0]: st[i, 0] + st[i, 2]] = True
        min_gap = max(int(0.035 * w), int(10 * stroke))
        cuts, x = [], x_lo
        while x < x_hi:
            if not occ[x]:
                j = x
                while j < x_hi and not occ[j]:
                    j += 1
                if j - x >= min_gap and x - x_lo > 0.15 * (x_hi - x_lo) and x_hi - j > 0.15 * (x_hi - x_lo):
                    cuts.append((x + j) // 2)
                x = j + 1
            else:
                x += 1
        return cuts

    @staticmethod
    def _columns(ids, st, w, stroke):
        """Split into columns at tall vertical white gaps (returns right→left)."""
        if not ids:
            return []
        occ = np.zeros(w + 1, np.int32)
        ys = [st[i, 1] for i in ids] + [st[i, 1] + st[i, 3] for i in ids]
        height = max(ys) - min(ys) + 1
        for i in ids:
            if st[i, 4] > 6 * stroke * stroke:
                occ[st[i, 0]: st[i, 0] + st[i, 2]] += st[i, 3]
        x_lo = min(st[i, 0] for i in ids)
        x_hi = max(st[i, 0] + st[i, 2] for i in ids)
        cuts = []
        min_gap = max(int(0.035 * w), int(8 * stroke))
        x = x_lo
        while x < x_hi:
            if occ[x] < 0.02 * height:
                j = x
                while j < x_hi and occ[j] < 0.02 * height:
                    j += 1
                if j - x >= min_gap and x - x_lo > 0.1 * w and x_hi - j > 0.1 * w:
                    cuts.append((x + j) // 2)
                x = j + 1
            else:
                x += 1
        if not cuts:
            return [ids]
        bounds = [x_lo] + cuts + [x_hi + 1]
        cols = []
        for a, bnd in zip(bounds[:-1], bounds[1:]):
            c = [i for i in ids if a <= st[i, 0] + st[i, 2] / 2 < bnd]
            if c:
                cols.append(c)
        return cols[::-1]

    def _lines_in_block(self, ids, lab, st, stroke, small_area, small_h, kind):
        main = [i for i in ids if st[i, 4] > small_area or st[i, 3] > small_h]
        small = [i for i in ids if i not in set(main)]
        if not main:
            main, small = ids, []
        y0 = min(st[i, 1] for i in ids)
        y1 = max(st[i, 1] + st[i, 3] for i in ids)
        x0 = min(st[i, 0] for i in ids)
        x1 = max(st[i, 0] + st[i, 2] for i in ids)
        sub = lab[y0:y1, x0:x1]
        main_set = np.zeros(lab.max() + 1, bool)
        main_set[main] = True
        prof = (main_set[sub]).sum(1).astype(np.float64)
        sm = _smooth(prof, max(2.0, 1.5 * stroke))
        pitch = _estimate_pitch(sm, stroke)
        peaks = _peaks(sm, int(0.55 * pitch), 0.04)
        if not peaks:
            peaks = [int(np.argmax(sm))]
        peaks_abs = [p + y0 for p in peaks]
        band = 0.32 * pitch

        # per-component row mass
        assign: dict[int, int] = {}
        review: dict[int, list[str]] = {}
        split_parts: dict[int, list[tuple[int, int, int]]] = {}
        for i in main:
            x, y, cw, ch, _ = st[i]
            m = lab[y:y + ch, x:x + cw] == i
            rows = m.sum(1).astype(np.float64)
            ry = np.arange(y, y + ch)
            score = []
            for p in peaks_abs:
                sel = np.abs(ry - p) <= band
                score.append(rows[sel].sum())
            score = np.array(score)
            if score.max() <= 0:
                cy = float((rows * ry).sum() / max(rows.sum(), 1))
                k = int(np.argmin([abs(cy - p) for p in peaks_abs]))
            else:
                k = int(np.argmax(score))
                srt = np.sort(score)[::-1]
                if len(srt) > 1 and srt[1] > 0.3 * srt[0] and ch > 1.3 * pitch:
                    review.setdefault(k, []).append("component spans two lines")
            assign[i] = k
        # small marks: nearest ink of each line (pixel distance)
        if small:
            line_masks = []
            for k in range(len(peaks_abs)):
                ids_k = [i for i, kk in assign.items() if kk == k]
                mk = np.zeros(lab.max() + 1, bool)
                mk[ids_k] = True
                line_masks.append(mk[sub])
            best = {i: (1e9, -1) for i in small}
            pix = {i: np.argwhere(sub == i) for i in small}
            for k, msk in enumerate(line_masks):
                if not msk.any():
                    continue
                dist = cv2.distanceTransform((~msk).astype(np.uint8), cv2.DIST_L2, 3)
                for i in small:
                    p = pix[i]
                    if p.size == 0:
                        continue
                    d = float(dist[p[:, 0], p[:, 1]].min())
                    if d < best[i][0]:
                        best[i] = (d, k)
            for i in small:
                d, k = best[i]
                if k < 0:
                    cy = st[i, 1] + st[i, 3] / 2
                    k = int(np.argmin([abs(cy - p) for p in peaks_abs]))
                if d > 1.2 * pitch:
                    continue  # isolated speck far from text: ignore
                assign[i] = k
        # lines made only of marks much smaller than their neighbour's letters
        # (e.g. the ط of ڈ above a giant title) are merged into that neighbour
        def comps_of(k):
            return [i for i, kk in assign.items() if kk == k]
        changed = True
        while changed and len(peaks_abs) > 1:
            changed = False
            for k in range(len(peaks_abs)):
                ids_k = [i for i in comps_of(k) if i in set(main)]
                if not ids_k:
                    continue
                nbrs = [j for j in (k - 1, k + 1) if 0 <= j < len(peaks_abs) and comps_of(j)]
                if not nbrs:
                    continue
                j = min(nbrs, key=lambda j: abs(peaks_abs[j] - peaks_abs[k]))
                hj = np.median([st[i, 3] for i in comps_of(j) if i in set(main)] or [0])
                if hj and max(st[i, 3] for i in ids_k) < 0.45 * hj:
                    xs0 = min(st[i, 0] for i in comps_of(j)); xs1 = max(st[i, 0] + st[i, 2] for i in comps_of(j))
                    if all(xs0 - stroke * 4 <= st[i, 0] and st[i, 0] + st[i, 2] <= xs1 + stroke * 4 for i in ids_k):
                        for i in comps_of(k):
                            assign[i] = j
                        changed = True
        lines = []
        for k, p in enumerate(peaks_abs):
            ids_k = [i for i, kk in assign.items() if kk == k]
            if not ids_k:
                continue
            if not any(i in set(main) for i in ids_k):
                continue
            bx0 = min(st[i, 0] for i in ids_k); by0 = min(st[i, 1] for i in ids_k)
            bx1 = max(st[i, 0] + st[i, 2] for i in ids_k); by1 = max(st[i, 1] + st[i, 3] for i in ids_k)
            ln = Line("", [int(bx0), int(by0), int(bx1), int(by1)], [], kind=kind, center_y=float(p),
                      comp_ids=sorted(map(int, ids_k)), review=review.get(k, []))
            lines.append(ln)
        return lines, pitch

    def _classify(self, lines, lab, st, stroke, w):
        body = [l for l in lines if l.kind == "paragraph"]
        if not body:
            return
        hts = []
        for l in body:
            mains = [st[i, 3] for i in l.comp_ids if st[i, 4] > 6 * stroke * stroke]
            hts.append(np.median(mains) if mains else 0)
        med = float(np.median([h for h in hts if h > 0])) if any(hts) else 0
        widths = [l.bbox[2] - l.bbox[0] for l in body]
        full = float(np.percentile(widths, 90)) if widths else w
        x_lo = min(l.bbox[0] for l in body)
        x_hi = max(l.bbox[2] for l in body)
        text_cx, block_w = (x_lo + x_hi) / 2.0, float(x_hi - x_lo)
        for l, hh in zip(body, hts):
            lw = l.bbox[2] - l.bbox[0]
            cx = (l.bbox[0] + l.bbox[2]) / 2
            centred = abs(cx - text_cx) < 0.06 * w
            if centred and lw < 0.6 * block_w and not self._has_center_gap(l, st, stroke):
                # RTL paragraph tails are right-aligned; a short *centred* line is a heading
                l.kind = "heading"
                continue
            if med and lw < 0.8 * full and (hh > 1.45 * med or (hh > 1.25 * med and centred)):
                l.kind = "heading"
            elif centred and lw < 0.75 * full and self._has_center_gap(l, st, stroke):
                l.kind = "verse"

    @staticmethod
    def _has_center_gap(l, st, stroke):
        x0, _, x1, _ = l.bbox
        occ = np.zeros(x1 - x0 + 1, bool)
        for i in l.comp_ids:
            occ[st[i, 0] - x0: st[i, 0] + st[i, 2] - x0] = True
        mid = len(occ) // 2
        lo, hi = int(len(occ) * 0.3), int(len(occ) * 0.7)
        gaps = []
        j = lo
        while j < hi:
            if not occ[j]:
                k = j
                while k < hi and not occ[k]:
                    k += 1
                gaps.append(k - j)
                j = k
            else:
                j += 1
        return bool(gaps) and max(gaps) > 12 * stroke

    @staticmethod
    def _order(lines, regions, w):
        prio = {"running_header": 0, "page_number": 0, "running_footer": 2}
        reg_order = {}
        k = 0
        for r in regions:
            if r.kind in ("rule", "image"):
                continue
            reg_order[r.id] = k
            r.order = k
            k += 1
        def key(l):
            p = prio.get(l.kind, 1)
            if p != 1:  # header/footer items: right to left
                return (p, 0, 0, -l.bbox[2])
            return (p, reg_order.get(l.region, 99), l.center_y, -l.bbox[2])
        lines.sort(key=key)
        for idx, l in enumerate(lines):
            l.order = idx + 1
            l.id = f"l{idx + 1:03d}"

    @staticmethod
    def _polygon(l, lab):
        x0, y0, x1, y1 = l.bbox
        sub = np.isin(lab[y0:y1, x0:x1], l.comp_ids).astype(np.uint8)
        if not sub.any():
            return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))
        d = cv2.dilate(sub, k)
        cnts, _ = cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = np.concatenate(cnts, 0).reshape(-1, 2)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        if len(cnts) == 1:
            eps = 2.0
            poly = cv2.approxPolyDP(cnts[0], eps, True).reshape(-1, 2)
            if len(poly) <= 400:
                hull = poly
        return [[int(px + x0), int(py + y0)] for px, py in hull]


# ------------------------------------------------------------- line crops

def line_mask(layout: PageLayout, line: Line) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Binary mask (bbox-sized) of the pixels that belong to ``line``."""
    x0, y0, x1, y1 = line.bbox
    if layout.labels is not None and line.comp_ids and not line.manual:
        sub = layout.labels[y0:y1, x0:x1]
        own = np.isin(sub, line.comp_ids)
        other = (sub > 0) & ~own
        own_d = cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        other_d = cv2.dilate(other.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        m = own_d & ~(other_d & ~own)
        return m, (x0, y0, x1, y1)
    poly = np.array(line.polygon, np.int32) - np.array([x0, y0])
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [poly], 1)
    return m > 0, (x0, y0, x1, y1)


def line_crop(layout: PageLayout, line: Line, ink: np.ndarray | None = None, pad: int = 4) -> np.ndarray:
    """Ink crop (uint8, 0 = paper) containing only this line's pixels."""
    ink = layout.ink if ink is None else ink
    m, (x0, y0, x1, y1) = line_mask(layout, line)
    crop = ink[y0:y1, x0:x1].copy()
    crop[~m] = 0
    return np.pad(crop, pad)


def render_overlay(img: Image.Image, layout: PageLayout) -> Image.Image:
    """Scan with numbered line polygons for checking reading order."""
    a = np.asarray(img.convert("RGB")).copy()
    colors = {"paragraph": (0, 120, 255), "heading": (200, 0, 200), "verse": (0, 160, 0),
              "running_header": (128, 128, 128), "page_number": (128, 128, 128),
              "footnote": (255, 128, 0), "margin_note": (0, 160, 160)}
    for r in layout.regions:
        if r.kind == "image":
            x0, y0, x1, y1 = r.bbox
            cv2.rectangle(a, (x0, y0), (x1, y1), (255, 0, 0), 3)
    for ln in layout.lines:
        c = colors.get(ln.kind, (255, 0, 0))
        if ln.review:
            c = (255, 0, 0)
        pts = np.array(ln.polygon, np.int32)
        cv2.polylines(a, [pts], True, c, 2)
        x1, y0 = ln.bbox[2], ln.bbox[1]
        cv2.putText(a, str(ln.order), (min(a.shape[1] - 40, x1 + 4), y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    return Image.fromarray(a)
