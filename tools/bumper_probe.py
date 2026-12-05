"""Test bumper-strip red/blue rules on the robots the user followed with the mouse (ground-truth alliance)."""
import json
import cv2, numpy as np, pandas as pd
from tools.eval_tracking import labels

RULES = {
    "detector": (((0, 120, 90), (8, 255, 255)), ((170, 120, 90), (180, 255, 255)), ((100, 140, 80), (125, 255, 255))),
    "relaxed": (((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (180, 255, 255)), ((95, 70, 40), (130, 255, 255))),
    "wide_blue": (((0, 100, 70), (9, 255, 255)), ((168, 100, 70), (180, 255, 255)), ((90, 50, 30), (135, 255, 255))),
}


def vote(img, box, rule, frac=0.4):
    x1, y1, x2, y2 = [int(v) for v in box]
    c = img[max(0, int(y2 - (y2 - y1) * frac)):y2, max(0, x1):x2]
    if c.size == 0:
        return 0.0
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    r1, r2, b = rule
    red = cv2.inRange(hsv, *r1) | cv2.inRange(hsv, *r2); blue = cv2.inRange(hsv, *b)
    r, bl = np.count_nonzero(red), np.count_nonzero(blue)
    return (bl - r) / max(1, r + bl)   # >0 blue


res = {k: [0, 0] for k in RULES}
for name, m, team, lab in labels():
    run = f"data/matches/{m}_full"; meta = json.load(open(f"{run}/match_meta.json"))
    al = [a for a, ts in meta["teams"].items() if team in ts][0]
    k0 = int(round(max(0, meta["match_start_in_clip_s"] - 0.5) * 30))
    tr = pd.read_parquet(f"{run}/slot_tracks_raw.parquet"); tr = tr[tr.seen & tr.box.notna()]
    g = {f: x for f, x in tr.groupby("frame")}
    cap = cv2.VideoCapture(f"videos/matches/{m}.mp4")
    for t, x, y in list(zip(lab.clip_t, lab.x, lab.y))[::10]:
        f = int(round((t - 0.15) * 30)) - k0; c = g.get(f)
        if c is None: continue
        d = np.hypot(c.x - x, c.y - (y + 40)); i = int(np.argmin(d.values))
        if d.values[i] > 80: continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f + k0); ok, img = cap.read()
        if not ok: continue
        for k, rule in RULES.items():
            v = vote(img, c.box.iloc[i], rule)
            if v != 0:
                res[k][0] += (v > 0) == (al == "blue"); res[k][1] += 1
    print(name, al, {k: f"{a}/{n}" for k, (a, n) in res.items()}, flush=True)
print({k: round(a / max(n, 1), 3) for k, (a, n) in res.items()})
