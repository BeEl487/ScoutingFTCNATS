"""Read the official results screen that the livestream shows ~1-3 min after each match.

Gives the real final score, the breakdown (LEAVE & PARK, HIVE, FLOWER, GARDEN, FOUL), current team ranks and
which RP each alliance earned (lit icons: 3 trophies = win, robot = SWARM, house 1/2 = POLLINATOR 1/2).
HIVE = 20 x TIPs + 2 x balls left in cells, so it checks our TIP and make counts.

Boxes measured on Q02 (tools/dbg/results_grid.jpg), 1920x1080.
python -m ingest.results_screen [Q02 Q03 ...]   -> data/scouting/official_results.csv (one row per match x alliance)
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VOD = "videos/FIRST Tech Challenge National Championship.mp4"
OUT = Path("data/scouting/official_results.csv")
TITLE = (745, 10, 440, 55)
SCORE = {"red": (660, 170, 240, 120), "blue": (1045, 170, 175, 120)}
ROWS = {"leave_park": 320, "hive": 384, "flower": 447, "garden": 511, "foul": 575}
NUM_X = {"red": (600, 150), "blue": (1180, 140)}
TEAM = {"red": [(130, 455, 160, 60), (130, 545, 160, 60)], "blue": [(1465, 455, 160, 60), (1465, 545, 160, 60)]}
RANK = {"red": [(415, 455, 70, 65), (415, 545, 70, 65)], "blue": [(1745, 455, 70, 65), (1745, 545, 70, 65)]}
RP_X = {"red": [73, 184, 293, 403, 513, 624], "blue": [1293, 1404, 1513, 1624, 1733, 1844]}
RP_Y = 873
RP_NAMES = ["win", "win", "win", "swarm", "pollinator1", "pollinator2"]


def is_results(img):
    """White score table in the middle, red block left, blue block right."""
    tab = img[330:630, 640:1280]
    left, right = img[700:780, 50:600].reshape(-1, 3).mean(0), img[700:780, 1320:1870].reshape(-1, 3).mean(0)
    return (tab.mean() > 150 and left[2] > left[0] + 40 and right[0] > right[2] + 40)


def crop(img, b):
    x, y, w, h = b
    return img[y:y + h, x:x + w]


def ocr_num(rd, img, b, scale=2.0):
    c = cv2.resize(crop(img, b), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    r = rd.readtext(c, allowlist="0123456789", detail=1)
    if not r:
        return None
    txt = max(r, key=lambda z: (z[0][1][0] - z[0][0][0]) * (z[0][2][1] - z[0][0][1]))[1]
    return int(txt) if txt.isdigit() else None


def rp_lit(img, x):
    c = img[RP_Y - 30:RP_Y + 30, x - 30:x + 30]
    v = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 2]
    return float((v > 225).mean()) > 0.12


def read_screen(rd, img):
    title = " ".join(t for _, t, _ in rd.readtext(crop(img, TITLE)))
    m = re.search(r"(\d+)\s*of", title)
    out = {"title": title, "qual": int(m.group(1)) if m else None}
    for al in ("red", "blue"):
        d = {"score": ocr_num(rd, img, SCORE[al], 1.0)}
        x, w = NUM_X[al]
        for k, y in ROWS.items():
            d[k] = ocr_num(rd, img, (x, y, w, 62))
        d["teams"] = [ocr_num(rd, img, b) for b in TEAM[al]]
        d["ranks"] = [ocr_num(rd, img, b) for b in RANK[al]]
        lit = [rp_lit(img, x) for x in RP_X[al]]
        d["rp_win"] = 3 if all(lit[:3]) else (1 if lit[0] and not lit[1] else 0)
        d["rp_swarm"], d["rp_pollinator1"], d["rp_pollinator2"] = int(lit[3]), int(lit[4]), int(lit[5])
        d["rp_total"] = d["rp_win"] + d["rp_swarm"] + d["rp_pollinator1"] + d["rp_pollinator2"]
        out[al] = d
    return out


def find(mid, rd, cap):
    meta = json.load(open(f"data/matches/{mid}/match_meta.json"))
    t_end = meta["vod_start_s"] + meta.get("match_start_in_clip_s", 6.0) + 158
    for dt in range(30, 420, 5):
        cap.set(cv2.CAP_PROP_POS_MSEC, (t_end + dt) * 1000)
        ok, img = cap.read()
        if not ok:
            break
        if is_results(img):
            cap.set(cv2.CAP_PROP_POS_MSEC, (t_end + dt + 4) * 1000)   # let the screen finish animating in
            ok, img2 = cap.read()
            img = img2 if ok and is_results(img2) else img
            r = read_screen(rd, img)
            r["vod_t"] = round(t_end + dt + 4, 1)
            return r, img
    return None, None


def main(ids):
    import easyocr
    rd = easyocr.Reader(["en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(VOD)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    rows = []
    shots_dir = Path("data/scouting/screenshots")
    for mid in ids:
        r, img = find(mid, rd, cap)
        if r is None:
            print(mid, "no results screen found", flush=True); continue
        want = int(mid[1:])
        ok_title = r["qual"] == want
        (shots_dir / mid).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(shots_dir / mid / "official_results.jpg"), cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        for al in ("red", "blue"):
            d = r[al]
            rows.append(dict(match=mid, alliance=al, title_ok=ok_title, title=r["title"], vod_t=r["vod_t"],
                             team1=d["teams"][0], team2=d["teams"][1], rank1=d["ranks"][0], rank2=d["ranks"][1],
                             score=d["score"], leave_park=d["leave_park"], hive=d["hive"], flower=d["flower"],
                             garden=d["garden"], foul=d["foul"], rp_win=d["rp_win"], rp_swarm=d["rp_swarm"],
                             rp_pollinator1=d["rp_pollinator1"], rp_pollinator2=d["rp_pollinator2"], rp_total=d["rp_total"]))
        s = rows[-2:]
        for x in s:   # one misread digit (this font: 1 <-> 7) is repaired when the total proves the right value
            parts = ["leave_park", "hive", "flower", "garden", "foul"]
            if x["score"] is None or any(x[k] is None for k in parts):
                continue
            res = x["score"] - sum(x[k] for k in parts)
            if res:
                for k in sorted(parts, key=lambda k: x[k]):
                    c = x[k] + res
                    a_, b_ = str(x[k]), str(c)
                    if c >= 0 and len(a_) == len(b_) and sum(u != v for u, v in zip(a_, b_)) == 1:
                        x["repaired"] = f"{k} {x[k]}->{c}"; x[k] = c; break
        chk = all(x["score"] is not None and None not in (x["leave_park"], x["hive"], x["flower"], x["garden"], x["foul"])
                  and x["leave_park"] + x["hive"] + x["flower"] + x["garden"] + x["foul"] == x["score"] for x in s)
        for x in s:
            x["sum_ok"] = chk
        print(mid, "title", r["qual"], "red", s[0]["score"], "blue", s[1]["score"], "sum ok" if chk else "SUM MISMATCH", flush=True)
    new = pd.DataFrame(rows)
    if len(old) and len(new):
        old = old[~old.match.isin(new.match)]
    pd.concat([old, new], ignore_index=True).to_csv(OUT, index=False)


def scan_all(step=6):
    """Walk the whole VOD for results screens (matches with no clip too: Q11-Q14, anything after Q26)."""
    import easyocr
    rd = easyocr.Reader(["en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(VOD)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    have = set(old.match) if len(old) else set()
    rows, t = [], 0.0
    while t < dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if ok and is_results(img):
            cap.set(cv2.CAP_PROP_POS_MSEC, (t + 4) * 1000); ok2, img2 = cap.read()
            img = img2 if ok2 and is_results(img2) else img
            r = read_screen(rd, img)
            mid = f"Q{r['qual']:02d}" if r["qual"] else None
            if mid and mid not in have and "ualification" in r["title"]:
                have.add(mid)
                for al in ("red", "blue"):
                    d = r[al]; parts = ["leave_park", "hive", "flower", "garden", "foul"]
                    x = dict(match=mid, alliance=al, title_ok=True, title=r["title"], vod_t=round(t + 4, 1),
                             team1=d["teams"][0], team2=d["teams"][1], rank1=d["ranks"][0], rank2=d["ranks"][1],
                             score=d["score"], **{k: d[k] for k in parts}, rp_win=d["rp_win"], rp_swarm=d["rp_swarm"],
                             rp_pollinator1=d["rp_pollinator1"], rp_pollinator2=d["rp_pollinator2"], rp_total=d["rp_total"])
                    if x["score"] is not None and all(x[k] is not None for k in parts):
                        res = x["score"] - sum(x[k] for k in parts)
                        for k in sorted(parts, key=lambda k: x[k]):
                            if not res:
                                break
                            c = x[k] + res; a_, b_ = str(x[k]), str(c)
                            if c >= 0 and len(a_) == len(b_) and sum(u != v for u, v in zip(a_, b_)) == 1:
                                x["repaired"] = f"{k} {x[k]}->{c}"; x[k] = c; res = 0
                        x["sum_ok"] = res == 0
                    rows.append(x)
                print(mid, "at", round(t), rows[-2]["score"], rows[-1]["score"], flush=True)
                Path(f"data/scouting/screenshots/{mid}").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(f"data/scouting/screenshots/{mid}/official_results.jpg", cv2.resize(img, (1280, 720)))
            t += 60   # one screen per match
        t += step
    if rows:
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(OUT, index=False)
    print("found", len(rows) // 2, "new matches")


if __name__ == "__main__":
    if sys.argv[1:] == ["--scan"]:
        scan_all(); sys.exit()
    ids = sys.argv[1:] or sorted(p.parent.name for p in Path("data/matches").glob("Q*/match_meta.json")
                                 if p.parent.name != "Q01" and "_" not in p.parent.name)
    main(ids)
