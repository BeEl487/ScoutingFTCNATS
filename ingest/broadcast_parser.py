"""Parse the 1920x1080 FTC broadcast graphics: frame-type classifier, live match bar, results screen.

Frame types: "match_live" (top scoring bar over the field), "results" (post-match breakdown), "other".
Classification is cheap pixel statistics (no OCR). OCR (easyocr, GPU) only runs on small crops.
scan_vod() walks a VOD at low process priority and writes data/schedule/results.csv.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REF_W, REF_H = 1920, 1080

# ---- crop boxes (x0, y0, x1, y1) in 1920x1080 coordinates ----
LIVE = {
    "header": (300, 0, 1560, 75),
    "red_team1": (455, 97, 635, 175), "red_team2": (455, 177, 635, 255),
    "blue_team1": (1285, 97, 1465, 175), "blue_team2": (1285, 177, 1465, 255),
    "red_score": (650, 150, 850, 245), "blue_score": (1075, 150, 1270, 245),
    "clock": (865, 95, 1060, 245),
    "red_house": (230, 150, 300, 205), "blue_house": (1600, 150, 1670, 205),
    "red_lock": (385, 180, 435, 228), "blue_lock": (1485, 180, 1540, 228),
}
# 2x2 check/cross grids: robot (leave) row on top, park row below; two robots per alliance
LIVE_ICONS = {"red": (68, 128, 165, 225), "blue": (1812, 128, 1908, 225)}

RES = {
    "header": (400, 0, 1520, 75),
    "red_score": (600, 170, 960, 300), "blue_score": (960, 170, 1320, 300),
    "red_team1": (140, 460, 410, 515), "red_team2": (140, 550, 410, 605),
    "blue_team1": (1470, 460, 1745, 515), "blue_team2": (1470, 550, 1745, 605),
}
RES_ROWS = ["leave_park", "hive", "flower", "garden", "foul"]
RES_ROW_Y = [(318, 380), (383, 445), (448, 510), (513, 575), (578, 638)]
RES_RED_X, RES_BLUE_X = (610, 770), (1150, 1310)
RES_LABEL_X = (770, 1150)

_reader = None


def get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    return _reader


def _crop(img, box):
    h, w = img.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    x0, y0, x1, y1 = box
    return img[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]


def _prep(c, scale=2):
    return cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def ocr_text(img, box, allow=None, scale=2):
    c = _prep(_crop(img, box), scale)
    kw = {"allowlist": allow} if allow else {}
    out = get_reader().readtext(c, detail=0, paragraph=False, **kw)
    return " ".join(out).strip()


def ocr_int(img, box, scale=2):
    t = ocr_text(img, box, allow="0123456789", scale=scale)
    d = re.sub(r"\D", "", t)
    return int(d) if d else None


def parse_clock(t: str):
    """'1:54' / '154' / '1.54' -> seconds remaining, or None."""
    d = re.sub(r"\D", "", t)
    if not 2 <= len(d) <= 3:
        return None
    m, s = (int(d[:-2] or 0), int(d[-2:]))
    return m * 60 + s if s < 60 else None


# ---- classification ----
def _mean(img, box):
    c = _crop(img, box)
    return c.reshape(-1, 3).mean(0) if c.size else np.zeros(3)


def classify_frame(img) -> str:
    """match_live / results / other, from colour layout only (BGR image)."""
    red_hdr = _mean(img, (700, 80, 800, 105))        # red 'Red' score box band (bright red both screens)
    blue_hdr = _mean(img, (1100, 80, 1250, 105))
    is_red = red_hdr[2] > 170 and red_hdr[0] < 90
    is_blue = blue_hdr[0] > 130 and blue_hdr[2] < 60
    if not (is_red and is_blue):
        return "other"
    clock_white = _mean(img, (880, 200, 1040, 245))
    if clock_white.min() > 200:                       # white clock box under the red/blue boxes
        left = _crop(img, (60, 270, 440, 420))        # camera feed: textured
        return "match_live" if left.reshape(-1, 3).std(0).max() > 12 else "other"
    table = _crop(img, (610, 320, 760, 640))          # white/grey breakdown table
    panel = _crop(img, (60, 130, 540, 440))           # flat dark red panel
    if table.mean() > 170 and panel.reshape(-1, 3).std(0).max() < 12:
        return "results"
    return "other"


# ---- live bar ----
def _icon_cell_state(cell) -> str:
    g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    ink = g < 110
    if ink.mean() < 0.03:
        return "empty"
    h, w = ink.shape
    tl = ink[: h // 3, : w // 3].mean()
    return "cross" if tl > 0.045 else "check"


def parse_live_icons(img, side: str):
    """Returns {'robot':[s1,s2], 'park':[s1,s2]} with states check/cross/empty (best effort)."""
    x0, y0, x1, y1 = LIVE_ICONS[side]
    mx, my = (x0 + x1) // 2, (y0 + y1) // 2
    cells = {"robot": [(x0, y0, mx, my), (mx, y0, x1, my)],
             "park": [(x0, my, mx, y1), (mx, my, x1, y1)]}
    return {k: [_icon_cell_state(_crop(img, b)) for b in v] for k, v in cells.items()}


def parse_match_live(img) -> dict:
    hdr = ocr_text(img, LIVE["header"])
    m = re.search(r"(\d+)\s*of\s*(\d+)", hdr, re.I)
    clock_txt = ocr_text(img, LIVE["clock"], allow="0123456789:.", scale=1)
    d = {
        "frame_type": "match_live", "header": hdr,
        "match": int(m.group(1)) if m else None, "n_matches": int(m.group(2)) if m else None,
        "clock_text": clock_txt, "clock_s": parse_clock(clock_txt),
        "red_teams": [ocr_int(img, LIVE["red_team1"]), ocr_int(img, LIVE["red_team2"])],
        "blue_teams": [ocr_int(img, LIVE["blue_team1"]), ocr_int(img, LIVE["blue_team2"])],
        "red_score": ocr_int(img, LIVE["red_score"]), "blue_score": ocr_int(img, LIVE["blue_score"]),
        "red_house": ocr_int(img, LIVE["red_house"]), "blue_house": ocr_int(img, LIVE["blue_house"]),
        "red_lock": ocr_int(img, LIVE["red_lock"]), "blue_lock": ocr_int(img, LIVE["blue_lock"]),
        "red_icons": parse_live_icons(img, "red"), "blue_icons": parse_live_icons(img, "blue"),
    }
    return d


# ---- results ----
def parse_results(img) -> dict:
    hdr = ocr_text(img, RES["header"])
    m = re.search(r"(\d+)\s*of\s*(\d+)", hdr, re.I)
    d = {
        "frame_type": "results", "header": hdr,
        "match": int(m.group(1)) if m else None, "n_matches": int(m.group(2)) if m else None,
        "red_score": ocr_int(img, RES["red_score"], scale=1),
        "blue_score": ocr_int(img, RES["blue_score"], scale=1),
        "red_teams": [ocr_int(img, RES["red_team1"]), ocr_int(img, RES["red_team2"])],
        "blue_teams": [ocr_int(img, RES["blue_team1"]), ocr_int(img, RES["blue_team2"])],
    }
    rows = {}
    for name, (y0, y1) in zip(RES_ROWS, RES_ROW_Y):
        rows[name] = (ocr_int(img, (RES_RED_X[0], y0, RES_RED_X[1], y1)),
                      ocr_int(img, (RES_BLUE_X[0], y0, RES_BLUE_X[1], y1)))
    d["breakdown"] = rows
    d["valid"] = results_consistent(d)
    return d


def results_consistent(d: dict) -> bool:
    """Official rows should sum to the final score for each alliance."""
    try:
        for i, k in enumerate(("red_score", "blue_score")):
            if d[k] is None or sum(d["breakdown"][r][i] for r in RES_ROWS) != d[k]:
                return False
        return d["match"] is not None and all(d["red_teams"] + d["blue_teams"])
    except TypeError:
        return False


def parse_frame(img) -> dict:
    t = classify_frame(img)
    if t == "match_live":
        return parse_match_live(img)
    if t == "results":
        return parse_results(img)
    return {"frame_type": "other"}


# ---- VOD scan ----
CSV_FIELDS = ["match", "t_s", "red_team1", "red_team2", "blue_team1", "blue_team2", "red_score", "blue_score"] + \
    [f"{s}_{r}" for r in RES_ROWS for s in ("red", "blue")] + ["valid"]


def _lower_priority():
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000040)  # IDLE
        else:
            os.nice(19)
    except Exception:
        pass


def result_to_row(d: dict, t_s: float) -> dict:
    row = {"match": d["match"], "t_s": round(t_s, 1), "red_score": d["red_score"], "blue_score": d["blue_score"],
           "red_team1": d["red_teams"][0], "red_team2": d["red_teams"][1],
           "blue_team1": d["blue_teams"][0], "blue_team2": d["blue_teams"][1], "valid": d["valid"]}
    for r in RES_ROWS:
        row[f"red_{r}"], row[f"blue_{r}"] = d["breakdown"][r]
    return row


def scan_vod(path, step_s: float = 2, out_csv="data/schedule/results.csv", start_s: float = 0, end_s: float | None = None,
             cooldown_s: float = 30) -> list[dict]:
    """Scan VOD every step_s seconds; OCR results screens; keep best (valid) read per match; write CSV."""
    _lower_priority()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    end_s = min(end_s or dur, dur)
    best: dict[int, dict] = {}
    t = start_s
    while t < end_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            break
        if classify_frame(img) == "results":
            d = parse_results(img)
            if d["match"] is not None:
                row = result_to_row(d, t)
                old = best.get(d["match"])
                if old is None or (row["valid"] and not old["valid"]):
                    best[d["match"]] = row
                    print(f"t={t:.0f} match {d['match']} valid={row['valid']}", flush=True)
                if row["valid"]:
                    t += cooldown_s
                    continue
        t += step_s
    cap.release()
    rows = [best[k] for k in sorted(best)]
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("vod")
    ap.add_argument("--step", type=float, default=2)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=None)
    a = ap.parse_args()
    scan_vod(a.vod, a.step, start_s=a.start, end_s=a.end)
