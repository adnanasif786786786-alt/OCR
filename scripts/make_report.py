"""Collect evaluation JSONs into the markdown tables used in docs/TEST_REPORT.md.

    python scripts/make_report.py runs/B_step2000_test.json runs/C_test.json ...
"""
import json
import sys


def pct(x):
    return f"{100 * x:.2f}%"


def main(paths):
    rows = []
    for p in paths:
        r = json.load(open(p, encoding="utf-8"))
        ll, pl = r["line_level"], r["page_level"]
        rows.append((p, r, ll, pl))
    print("| method / model | test lines | line CER | line CER (no harakat) | line CER (no spaces) | WER | page CER | missed / extra lines | order errors | s/page |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p, r, ll, pl in rows:
        a = ll["all_lines"]
        print(f"| {r['model']['version']} | {ll['lines']} | {pct(a['CER']['rate'])} | {pct(a['CER_no_diacritics']['rate'])} | "
              f"{pct(a['CER_no_spaces']['rate'])} | {pct(a['WER']['rate'])} | {pct(pl['page_text']['CER']['rate'])} | "
              f"{pl['missed_lines']} / {pl['extra_lines']} | {pl['reading_order_inversions']} | {pl['seconds_per_page']} |")
    print()
    print("| model | category | lines | CER | CER (no harakat) |")
    print("|---|---|---|---|---|")
    for p, r, ll, pl in rows:
        for k, v in ll["by_category"].items():
            print(f"| {r['model']['version']} | {k} | {v['lines']} | {pct(v['CER']['rate'])} | {pct(v['CER_no_diacritics']['rate'])} |")


if __name__ == "__main__":
    main(sys.argv[1:])
