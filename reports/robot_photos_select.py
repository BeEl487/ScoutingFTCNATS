"""Stage 2 of reports/robot_photos.py: rank plate reads per team, crop, write photos/index/contact sheet."""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "scouting" / "robot_photos"
VID = ROOT / "videos" / "matches"
W, H = 1920, 1080
MIN_OUT_W = 400
OVERRIDES = OUT / "_overrides.json"   # {"team": [match, vframe]} manual picks after eyeballing candidates


def _dets(match: str):
    for d in (ROOT / "data" / "matches" / f"{match}_full", ROOT / "data" / "matches" / match):
        f = d / "robot_dets.parquet"
        if f.exists():
            trk = ROOT / "data" / "scouting" / "all_robot_track.csv"
            return pd.read_parquet(f)
    return None


def _offsets():
    t = pd.read_csv(ROOT / "data" / "scouting" / "all_robot_track.csv", usecols=["match", "frame", "clip_t"])
    t = t[t.frame == 0].groupby("match").clip_t.first()
    return {m: int(round(v * 30)) for m, v in t.items()}


def band(match: str):
    """usable y range of the frame (overlay bar excluded): bottom bar Q01-Q04, top bar Q06+, both for Q05."""
    n = int(match[1:])
    return (0 if n < 5 else 275), (820 if n <= 5 else H)


def candidates() -> pd.DataFrame:
    r = pd.read_csv(OUT / "_reads.csv")
    r["pw"] = r.x2 - r.x1
    r["ph"] = r.y2 - r.y1
    r["cx"] = (r.x1 + r.x2) / 2
    r["cy"] = (r.y1 + r.y2) / 2
    # overlay / static text: same match + team + place seen many times
    key = (r.match + "_" + r.team.astype(str) + "_" + (r.cx // 20).astype(int).astype(str) + "_"
           + (r.cy // 20).astype(int).astype(str))
    r["static"] = key.map(key.value_counts()) >= 6
    r = r[(~r.static) & (r.conf >= 0.5) & (r.pw >= 25)].copy()
    off = _offsets()
    dets = {}
    rows = []
    allr = r.groupby(["match", "vframe"])
    for _, c in r.iterrows():
        ymin, ymax = band(c.match)
        if c.cy < ymin or c.cy > ymax:
            continue
        side = max(5.0 * c.pw, 260)                     # crop side around the plate
        rob = 3.4 * c.pw                                # estimated robot extent
        x0, y0 = c.cx - side / 2, c.cy - 0.62 * side
        inside = x0 >= 0 and y0 >= ymin and x0 + side <= W and y0 + side <= ymax
        # shift crop into frame rather than reject if only slightly out
        sx = min(max(x0, 0), W - side)
        sy = min(max(y0, ymin), ymax - side)
        shift = abs(sx - x0) + abs(sy - y0)
        rx1, ry1, rx2, ry2 = c.cx - rob / 2, c.cy - rob / 2, c.cx + rob / 2, c.cy + rob / 2
        full_in = rx1 >= 0 and ry1 >= ymin and rx2 <= W and ry2 <= ymax
        # nearest other robot evidence: other plate reads in same frame + robot_dets boxes
        gap = 9999.0
        g = allr.get_group((c.match, c.vframe))
        for _, o in g.iterrows():
            if o.team != c.team or abs(o.cx - c.cx) > 5:
                gap = min(gap, float(np.hypot(o.cx - c.cx, o.cy - c.cy)) - rob)
        if c.match not in dets:
            dets[c.match] = _dets(c.match)
        d = dets[c.match]
        if d is not None and c.match in off:
            f = c.vframe - off[c.match]
            dd = d[(d.frame == f) & (d.conf > 0.5)]
            for _, b in dd.iterrows():
                # a det that contains the plate centre is the robot itself
                if b.x1 - 10 <= c.cx <= b.x2 + 10 and b.y1 - 10 <= c.cy <= b.y2 + 10:
                    continue
                ex = max(rx1 - b.x2, b.x1 - rx2, 0)
                ey = max(ry1 - b.y2, b.y1 - ry2, 0)
                gap = min(gap, float(np.hypot(ex, ey)))
        rows.append(dict(**c.to_dict(), side=side, sx=sx, sy=sy, cshift=shift, full_in=full_in, gap=gap))
    return pd.DataFrame(rows)


def sharpness(img) -> float:
    g = cv2.cvtColor(cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def grab(match: str, vframe: int):
    cap = cv2.VideoCapture(str(VID / f"{match}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(vframe))
    ok, img = cap.read()
    return img if ok else None


def crop(img, c):
    s = int(round(c.side))
    x, y = int(round(c.sx)), int(round(c.sy))
    cr = img[y:y + s, x:x + s]
    if cr.shape[1] < MIN_OUT_W:
        k = MIN_OUT_W / cr.shape[1]
        cr = cv2.resize(cr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return cr


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return img


def select(top: int = 4):
    OUT.mkdir(parents=True, exist_ok=True)
    teams = sorted(int(t) for t in pd.read_csv(ROOT / "data" / "scouting" / "team_names.csv").team)
    cand = candidates()
    cand.to_csv(OUT / "_candidates.csv", index=False)
    over = json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
    index, tiles = [], []
    cand_dir = OUT / "_cands"
    cand_dir.mkdir(exist_ok=True)
    for t in teams:
        c = cand[cand.team == t].copy()
        c = c[(c.gap >= 60) & (c.full_in) & (c.cshift < 0.25 * c.side)]
        if c.empty:
            (OUT / f"{t}.jpg").unlink(missing_ok=True)   # never keep a stale photo
            index.append(dict(team=t, match="", clip_t="", source="", plate_confirmed=False, sharpness="",
                              note="no clean isolated frame with a legible plate"))
            tiles.append(label(np.full((300, 300, 3), 60, np.uint8), f"{t} MISSING"))
            continue
        c["pre"] = c.conf * np.minimum(c.pw, 140) * np.minimum(c.gap, 200) ** 0.25
        c = c.sort_values("pre", ascending=False).drop_duplicates(["match", "vframe"]).head(12)
        scored = []
        for _, r in c.iterrows():
            img = grab(r.match, r.vframe)
            if img is None:
                continue
            cr = crop(img, r)
            scored.append((sharpness(cr) ** 0.5 * r.pre, r, cr))
        scored.sort(key=lambda x: -x[0])
        for k, (_, r, cr) in enumerate(scored[:top]):
            cv2.imwrite(str(cand_dir / f"{t}_{k}.jpg"), label(cr, f"{t} {r.match} t={r.clip_t:.0f}s"))
        pick = scored[0]
        if str(t) in over:
            m, vf = over[str(t)]
            hit = [s for s in scored if s[1].match == m and int(s[1].vframe) == int(vf)]
            pick = hit[0] if hit else pick
        _, r, cr = pick
        cv2.imwrite(str(OUT / f"{t}.jpg"), cr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        index.append(dict(team=t, match=r.match, clip_t=round(float(r.clip_t), 2),
                          source=f"videos/matches/{r.match}.mp4", plate_confirmed=True,
                          sharpness=round(sharpness(cr), 1),
                          note=f"plate OCR read '{int(r.team)}' conf {r.conf:.2f}, plate {int(r.pw)}px wide, nearest robot gap {min(r.gap, 999):.0f}px"))
        tiles.append(label(cv2.resize(cr, (300, 300)), f"{t} {r.match} {r.clip_t:.0f}s"))
    pd.DataFrame(index).to_csv(OUT / "index.csv", index=False)
    cols = 7
    while len(tiles) % cols:
        tiles.append(np.zeros((300, 300, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(OUT / "_contact.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(pd.DataFrame(index)[["team", "match", "clip_t", "plate_confirmed"]].to_string())
