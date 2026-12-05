"""Fixed 4-robot slot tracker + plate-OCR identity + quick review video.

Works on an existing run dir (robot_dets/ball_dets parquet). Each robot is one slot with a
constant-velocity Kalman filter in image ground-point space; when a robot is hidden (person
leaning over, merged with another robot) its slot coasts on the prediction and is drawn dashed.
Team = whole-window vote of plate OCR reads per slot, assigned one-to-one (Hungarian).

python -m track.slots --video videos/matches/Q01.mp4 --run data/matches/Q01_live --start 102 --duration 72
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MAX_W, MAX_H, MIN_W = 300, 260, 50       # px at 1920x1080: drop blobs bigger than one robot
GATE = 140                               # px: max jump between prediction and detection
COAST_S = 4.0                            # seconds a slot may coast before it is shown as lost
OCR_EVERY = 6                            # frames


class Slot:
    def __init__(self, sid, xy, f):
        self.id, self.x, self.P = sid, np.array([xy[0], xy[1], 0, 0], float), np.eye(4) * 50
        self.last, self.box, self.votes = f, None, {}

    def predict(self):
        F = np.eye(4); F[0, 2] = F[1, 3] = 1
        self.x = F @ self.x; self.x[2:] *= 0.9
        self.P = F @ self.P @ F.T + np.diag([4, 4, 2, 2])

    def update(self, xy, box, f):
        H = np.eye(2, 4); S = H @ self.P @ H.T + np.eye(2) * 25
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(xy) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.last, self.box = f, box


def hive_mask_boxes(bc):
    return [tuple(b) for b in bc.get("hive_boxes", [])]


def in_any(cx, cy, boxes):
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in boxes)


def track(rd, fps, n_frames, hives):
    rd = rd[(rd.x2 - rd.x1 <= MAX_W) & (rd.y2 - rd.y1 <= MAX_H) & (rd.x2 - rd.x1 >= MIN_W)].copy()
    rd["cx"], rd["gy"] = (rd.x1 + rd.x2) / 2, rd.y2 - (rd.y2 - rd.y1) * 0.15
    rd = rd[[not in_any(cx, y, hives) for cx, y in zip(rd.cx, (rd.y1 + rd.y2) / 2)]]
    by = {f: g for f, g in rd.groupby("frame")}
    slots, rows, nid = [], [], 0
    for f in range(n_frames):
        for s in slots:
            s.predict()
        g = by.get(f)
        dets = [] if g is None else list(zip(g.cx, g.gy, g[["x1", "y1", "x2", "y2"]].to_numpy()))
        used = set()
        if slots and dets:
            C = np.array([[np.hypot(s.x[0] - d[0], s.x[1] - d[1]) for d in dets] for s in slots])
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < GATE * (1 + (f - slots[i].last) / fps):  # gate widens while coasting
                    slots[i].update(dets[j][:2], dets[j][2], f); used.add(j)
        for j, d in enumerate(dets):
            if j in used:
                continue
            if len(slots) < 4:
                slots.append(Slot(nid, d[:2], f)); slots[-1].box = d[2]; nid += 1
            else:  # re-acquire the slot that has been lost longest
                s = min(slots, key=lambda s: s.last)
                if (f - s.last) / fps > 1.0:
                    s.x[:2], s.x[2:] = d[:2], 0; s.P = np.eye(4) * 50; s.update(d[:2], d[2], f)
        for s in slots:
            rows.append(dict(frame=f, slot=s.id, x=s.x[0], y=s.x[1], seen=s.last == f,
                             coast_s=(f - s.last) / fps, box=s.box))
    return pd.DataFrame(rows)


def read_plates(video, start, n, tr, fps, teams):
    import easyocr
    rd = easyocr.Reader(["en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    votes = {}
    by = {f: g for f, g in tr[tr.seen].groupby("frame")}
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        if f % OCR_EVERY or f not in by:
            continue
        for _, r in by[f].iterrows():
            x1, y1, x2, y2 = [int(v) for v in r.box]
            crop = img[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, None, fx=2, fy=2)
            for _, txt, conf in rd.readtext(crop, allowlist="0123456789"):
                if conf > 0.3 and len(txt) >= 4:
                    for t in teams:
                        if str(t) == txt or (len(txt) == 4 and str(t).endswith(txt)):
                            votes.setdefault(int(r.slot), {}).setdefault(t, 0)
                            votes[int(r.slot)][t] += conf
    return votes


def assign(votes, slot_ids, teams):
    C = np.zeros((len(slot_ids), len(teams)))
    for i, s in enumerate(slot_ids):
        for j, t in enumerate(teams):
            C[i, j] = -votes.get(s, {}).get(t, 0)
    ri, ci = linear_sum_assignment(C)
    return {slot_ids[i]: (teams[j], -C[i, j]) for i, j in zip(ri, ci)}


def field_base(S=720):
    """Top-down BioBuzz field image (assets/biobuzz_field.png); camera side at the bottom."""
    img = cv2.imread(str(Path(__file__).resolve().parents[1] / "assets" / "biobuzz_field.png"))
    return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)


def render(video, start, n, tr, bd, team_of, alliance, out, fps, Hm=None):
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    W, H = 1280, 720
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W + H, H))
    base = field_base(H); k = H / 144; ftrail = {}
    by = {f: g for f, g in tr.groupby("frame")}
    bb = {f: g for f, g in bd.groupby("frame")} if len(bd) else {}
    trail = {}
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        for _, b in bb.get(f, pd.DataFrame()).iterrows():
            cv2.circle(img, (int((b.x1 + b.x2) / 2), int((b.y1 + b.y2) / 2)), 9, (0, 255, 255), 2)
        for _, r in by.get(f, pd.DataFrame()).iterrows():
            team, conf = team_of.get(int(r.slot), ("?", 0))
            col = (60, 60, 255) if alliance.get(team) == "red" else (255, 150, 40)
            p = (int(r.x), int(r.y))
            trail.setdefault(r.slot, []).append(p); trail[r.slot] = trail[r.slot][-45:]
            cv2.polylines(img, [np.array(trail[r.slot])], False, col, 2)
            if r.seen and r.box is not None:
                x1, y1, x2, y2 = [int(v) for v in r.box]
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 3); lab = f"{team}"
            else:  # estimated: uncertainty circle grows while coasting
                cv2.circle(img, p, int(min(160, 30 + 40 * r.coast_s)), col, 2, cv2.LINE_4)
                lab = f"{team} est {r.coast_s:.1f}s"
            cv2.circle(img, p, 6, col, -1)
            cv2.putText(img, lab, (p[0] - 40, p[1] + 30), 0, 0.9, (0, 0, 0), 5)
            cv2.putText(img, lab, (p[0] - 40, p[1] + 30), 0, 0.9, col, 2)
        cv2.putText(img, f"t={start + f / fps:.1f}s  solid=seen  circle=estimated  yellow=ball", (20, 40), 0, 1, (255, 255, 255), 2)
        fm = base.copy()
        for _, r in by.get(f, pd.DataFrame()).iterrows():
            team = team_of.get(int(r.slot), ("?", 0))[0]
            col = (60, 60, 255) if alliance.get(team) == "red" else (255, 150, 40)
            gx, gy = cv2.perspectiveTransform(np.array([[[r.x, r.y]]], np.float32), Hm)[0, 0]
            gx, gy = float(np.clip(gx, 6, 138)), float(np.clip(gy, 6, 138))
            q = (int(gx * k), int((144 - gy) * k))
            ftrail.setdefault(r.slot, []).append(q); ftrail[r.slot] = ftrail[r.slot][-90:]
            cv2.polylines(fm, [np.array(ftrail[r.slot])], False, col, 2)
            if r.seen:
                cv2.rectangle(fm, (q[0] - 18, q[1] - 18), (q[0] + 18, q[1] + 18), col, -1)
            else:
                cv2.rectangle(fm, (q[0] - 18, q[1] - 18), (q[0] + 18, q[1] + 18), col, 2)
            cv2.putText(fm, str(team), (q[0] - 26, q[1] - 24), 0, .6, (255, 255, 255), 2)
        for _, b in bb.get(f, pd.DataFrame()).iterrows():
            gx, gy = cv2.perspectiveTransform(np.array([[[(b.x1 + b.x2) / 2, b.y2]]], np.float32), Hm)[0, 0]
            if 0 <= gx <= 144 and 0 <= gy <= 144:
                cv2.circle(fm, (int(gx * k), int((144 - gy) * k)), 4, (0, 230, 255), -1)
        cv2.putText(fm, "filled = seen, outline = estimated", (10, H - 12), 0, .55, (255, 255, 255), 1)
        vw.write(np.hstack([cv2.resize(img, (W, H)), fm]))
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--broadcast", required=True)
    ap.add_argument("--start", type=float, required=True); ap.add_argument("--duration", type=float, required=True)
    a = ap.parse_args()
    import yaml
    bc = yaml.safe_load(open(a.broadcast))
    run = Path(a.run); meta = json.load(open(run / "match_meta.json"))
    alliance = {t: al for al, ts in meta["teams"].items() for t in ts}
    teams = list(alliance)
    fps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS) or 30
    n = int(a.duration * fps)
    rd = pd.read_parquet(run / "robot_dets.parquet")
    bd = pd.read_parquet(run / "ball_dets.parquet")
    tr = track(rd, fps, n, hive_mask_boxes(bc))
    votes = read_plates(a.video, a.start, n, tr, fps, teams)
    team_of = assign(votes, sorted(tr.slot.unique()), teams)
    print("plate votes:", {s: {t: round(v, 1) for t, v in d.items()} for s, d in votes.items()})
    print("slot -> team:", team_of)
    tr["team"] = tr.slot.map(lambda s: team_of.get(s, ("?", 0))[0])
    tr.drop(columns="box").to_parquet(run / "slot_tracks.parquet")
    cal = bc["calibration"]
    Hm = cv2.getPerspectiveTransform(np.float32(cal["image_points"]), np.float32(cal["field_points"]))
    render(a.video, a.start, n, tr, bd, team_of, alliance, run / "review" / "slots.mp4", fps, Hm)
    print("seen frac per slot:", tr.groupby("team").seen.mean().round(2).to_dict())


if __name__ == "__main__":
    main()
