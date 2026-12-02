import csv
import json
import os
import runpy
import sys

from crag.kb_extract import COLUMNS

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb", "build_kb.py")


def sheet(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(COLUMNS)
        for rid, status in rows:
            w.writerow([rid, "math", "সেট", "সেট", f"সেট হলো সংগ্রহ {rid}।", "", "textbook", "গণিত", "", "p", "", "", status, ""])


def test_only_ok_rows_from_every_sheet_reach_the_kb(tmp_path, monkeypatch):
    a, b, out = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "kb.jsonl"
    sheet(a, [("A1", "ok"), ("A2", "draft"), ("A3", "bad"), ("A4", "check")])
    sheet(b, [("B1", "OK"), ("B2", "draft")])
    monkeypatch.setattr(sys, "argv", ["build_kb", "--sheet", str(a), "--sheet", str(b), "--out", str(out)])
    runpy.run_path(SCRIPT, run_name="__main__")
    ids = [json.loads(l)["id"] for l in open(out, encoding="utf-8")]
    assert ids == ["A1", "B1"]                                   # draft, check and bad never become verified entries
