"""Synthetic FTC match generator (test clip + ground truth + YOLO training set).

Run from repo root:
    .venv/Scripts/python -m tests.synth.synth --out data/synth --seed 0 --duration 60 --fps 30 --train-frames 800

Outputs (see docs/ARCHITECTURE.md "Synthetic test assets"):
    <out>/test/{clip.mp4, gt_robots.csv, gt_balls.csv, gt_events.csv, gt_meta.json,
                broadcast.yaml, match_meta.json, reference.png}
    <out>/train/{images,labels}/{train,val}, data.yaml     (YOLO; 0 robot_red, 1 robot_blue, 2 ball)
    <out>/preview/*.png                                    (visual self-check)

Conventions (ground truth):
  * field x 0..144 right, y 0..144 away from camera; theta = heading angle atan2(dy,dx) in radians,
    the robot FRONT is along theta, the number plate sits on the REAR face.
  * gt_balls.h = height of the ball CENTRE above the floor (ball on the ground: 2.5 in).
  * gt_robots.px,py = projected ground point of the robot centre; gt_balls.px,py = rendered ball centre.
    Both use the per-frame (camera-shaken) homography, so they are true image positions.
  * gt_meta.H_f2i is the nominal (un-shaken) homography; the actual per-frame one wobbles a few px.
  * cut_intervals are inclusive [f0, f1] frame ranges where the picture is NOT the wide view.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
W, HP = 1920, 1080
FIELD = 144.0
BALL_R = 2.5
CAM_F = np.array([72.0, -130.0])           # approx camera position in field coords (face visibility)
RED = (35, 35, 215)                         # BGR
BLUE = (215, 95, 25)
BALL_COL = (40, 215, 255)
FIELD_PTS = [[0, 0], [144, 0], [144, 144], [0, 144]]
BASE_IMG_PTS = [[260, 1030], [1660, 1030], [1370, 300], [550, 300]]
OVERLAY = {"clock": [880, 10, 160, 50], "red_score": [700, 10, 120, 50], "blue_score": [1100, 10, 120, 50]}
TEAMS = {"red": [16091, 23567], "blue": [8565, 19237]}
TEST_APPS = {
    16091: dict(body=(60, 55, 55), shape="rect", L=17, W=15, h=15, mark="stripes", accent=(120, 230, 60)),
    23567: dict(body=(228, 228, 225), shape="wedge", L=18, W=17, h=13, mark="turret", accent=(170, 50, 200)),
    8565: dict(body=(60, 150, 60), shape="chamfer", L=16, W=16, h=16, mark="roller", accent=(0, 150, 255)),
    19237: dict(body=(28, 28, 32), shape="rect", L=18, W=14, h=14, mark="arm", accent=(235, 225, 40)),
}


# ----------------------------------------------------------------------------- geometry
def proj(Hm, pts):
    p = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ Hm.T
    return q[:, :2] / q[:, 2:3]


def ppi(Hm, pts):
    p = np.asarray(pts, float).reshape(-1, 2)
    return np.linalg.norm(proj(Hm, p + [1.0, 0.0]) - proj(Hm, p), axis=1)


def p3(Hm, x, y, z):
    """Project 3-D field point (inches) -> pixel using the local_ppi height convention."""
    p = np.c_[np.asarray(x, float).ravel(), np.asarray(y, float).ravel()]
    b = proj(Hm, p)
    k = ppi(Hm, p)
    return b - np.c_[np.zeros(len(p)), np.asarray(z, float).ravel() * k]


def base_H(img_pts=None):
    return cv2.getPerspectiveTransform(np.float32(FIELD_PTS), np.float32(img_pts or BASE_IMG_PTS)).astype(float)


def footprint(shape, L, Wd):
    if shape == "rect":
        v = [(-L / 2, -Wd / 2), (L / 2, -Wd / 2), (L / 2, Wd / 2), (-L / 2, Wd / 2)]
    elif shape == "chamfer":
        c = 4.0
        v = [(-L / 2, -Wd / 2), (L / 2 - c, -Wd / 2), (L / 2, -Wd / 2 + c), (L / 2, Wd / 2 - c),
             (L / 2 - c, Wd / 2), (-L / 2, Wd / 2)]
    else:  # wedge
        v = [(-L / 2, -Wd / 2), (L / 2, -Wd * 0.28), (L / 2, Wd * 0.28), (-L / 2, Wd / 2)]
    return np.array(v, float)     # CCW, rear edge = last -> first


def shade(col, f):
    return tuple(int(np.clip(c * f, 0, 255)) for c in col)


def blit_quad(img, tex, quad):
    q = np.float32(quad)
    x0, y0 = np.floor(q.min(0)).astype(int) - 1
    x1, y1 = np.ceil(q.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, HP)
    if x1 <= x0 or y1 <= y0:
        return
    tw = max(16, int(1.6 * np.linalg.norm(q[1] - q[0])))
    th = max(8, int(1.6 * np.linalg.norm(q[3] - q[0])))
    t = cv2.resize(tex, (tw, th), interpolation=cv2.INTER_AREA)
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    M = cv2.getPerspectiveTransform(src, q - np.float32([x0, y0]))
    w, h = x1 - x0, y1 - y0
    wr = cv2.warpPerspective(t, M, (w, h), flags=cv2.INTER_LINEAR)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(q - [x0, y0]).astype(np.int32), 255)
    roi = img[y0:y1, x0:x1]
    roi[mask > 0] = wr[mask > 0]


def make_plate(team, alliance):
    tex = np.full((120, 220, 3), 245, np.uint8)
    col = RED if alliance == "red" else BLUE
    cv2.rectangle(tex, (0, 0), (219, 119), col, 12)
    txt = str(team)
    sc = 2.6
    while True:
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, 5)
        if tw <= 176 or sc < 0.5:
            break
        sc -= 0.1
    cv2.putText(tex, txt, ((220 - tw) // 2, (120 + th) // 2), cv2.FONT_HERSHEY_DUPLEX, sc, (15, 15, 15), 5, cv2.LINE_AA)
    return tex


# ----------------------------------------------------------------------------- simulation
class Sim:
    ACC = 70.0

    def __init__(self, cfg, teams, fps, seed, n_frames, n_balls=14):
        self.cfg, self.fps, self.dt, self.n = cfg, fps, 1.0 / fps, n_frames
        self.rng = np.random.default_rng(seed)
        self.goals = {a: np.array([g["x"], g["y"]], float) for a, g in cfg["goals"].items()}
        self.goal_h = {a: float(g["height_in"]) for a, g in cfg["goals"].items()}
        self.maxheld = int(cfg["max_balls_held"])
        self.pts = cfg["points"]
        self.auto_s = cfg["match"]["auto_s"]
        self.total_s = cfg["match"]["auto_s"] + cfg["match"]["transition_s"] + cfg["match"]["teleop_s"]
        rng = self.rng
        starts = {"red": [(104, 28), (122, 62)], "blue": [(40, 28), (22, 62)]}
        self.robots = []
        for al in ("red", "blue"):
            for i, team in enumerate(teams[al]):
                x, y = np.array(starts[al][i]) + rng.uniform(-4, 4, 2)
                self.robots.append(dict(team=team, alliance=al, pos=np.array([x, y]), vel=np.zeros(2),
                                        theta=float(rng.uniform(0, 2 * math.pi)), mode="seek", held=[], ball=None,
                                        pause=0.0, want=int(rng.integers(2, self.maxheld + 1)), skill=float(rng.uniform(0.5, 0.85)),
                                        vmax=float(rng.uniform(42, 60)), spot=None, timer=0.0, next_rel=0.0, wander=None, wt=0.0))
        self.balls = {}
        self.next_id = 0
        self.claims = {}
        for _ in range(n_balls):
            self._spawn()
        self.events, self.makes, self.respawns, self.snaps = [], [], [], []

    def _spawn(self):
        for _ in range(50):
            p = self.rng.uniform([14, 14], [130, 112])
            if all(np.linalg.norm(p - g) > 30 for g in self.goals.values()) and \
               all(np.linalg.norm(p - b["pos"]) > 8 for b in self.balls.values() if b["state"] == "ground") and \
               all(np.linalg.norm(p - r["pos"]) > 14 for r in self.robots):
                break
        self.balls[self.next_id] = dict(id=self.next_id, pos=p, h=BALL_R, state="ground", owner=None)
        self.next_id += 1

    # --- motion helpers
    def _move(self, r, target, vmax):
        to = target - r["pos"]
        d = np.linalg.norm(to)
        if d > 1e-6:
            vdes = min(vmax, math.sqrt(2 * self.ACC * 0.55 * max(d - 1.0, 0.0)))
            vd = to / d * vdes
        else:
            vd = np.zeros(2)
        dv = vd - r["vel"]
        m = np.linalg.norm(dv)
        mx = self.ACC * self.dt
        if m > mx:
            dv *= mx / m
        r["vel"] = r["vel"] + dv
        r["pos"] = r["pos"] + r["vel"] * self.dt
        sp = np.linalg.norm(r["vel"])
        if sp > 6:
            self._turn(r, math.atan2(r["vel"][1], r["vel"][0]), 4.0)
        for g in self.goals.values():
            dd = r["pos"] - g
            nd = np.linalg.norm(dd)
            if nd < 26:
                r["pos"] = g + dd / max(nd, 1e-6) * 26
        r["pos"] = np.clip(r["pos"], 9, 135)

    def _turn(self, r, want, rate):
        e = (want - r["theta"] + math.pi) % (2 * math.pi) - math.pi
        r["theta"] += float(np.clip(e, -rate * self.dt, rate * self.dt))
        return abs(e)

    def _free_balls(self, ri):
        return [b for b in self.balls.values() if b["state"] == "ground"
                and self.claims.get(b["id"], ri) == ri
                and all(np.linalg.norm(b["pos"] - g) > 26 for g in self.goals.values())]

    # --- one robot
    def _robot(self, ri, r, f, t):
        rng = self.rng
        if r["pause"] > 0:
            r["pause"] -= self.dt
            self._move(r, r["pos"], 0)
            return
        mode = r["mode"]
        if mode == "seek":
            b = self.balls.get(r["ball"]) if r["ball"] is not None else None
            if b is None or b["state"] != "ground" or self.claims.get(b["id"], ri) != ri:
                r["ball"] = None
                cands = sorted(self._free_balls(ri), key=lambda b: np.linalg.norm(b["pos"] - r["pos"]))
                if cands:
                    b = cands[int(rng.integers(0, min(2, len(cands))))]
                    r["ball"] = b["id"]
                    self.claims[b["id"]] = ri
                else:
                    b = None
            if b is None:
                if r["held"]:
                    r["mode"] = "goto"
                    return
                if r["wander"] is None or t > r["wt"]:
                    r["wander"] = rng.uniform([14, 14], [130, 110])
                    r["wt"] = t + 3.0
                self._move(r, r["wander"], r["vmax"] * 0.6)
                return
            self._move(r, b["pos"], r["vmax"])
            if np.linalg.norm(b["pos"] - r["pos"]) < 5.0 and len(r["held"]) < self.maxheld:
                b["state"], b["owner"] = "held", ri
                r["held"].append(b["id"])
                self.claims.pop(b["id"], None)
                r["ball"] = None
                r["pause"] = 0.25
                self.events.append((f, t, "intake", r["team"], b["id"]))
                if len(r["held"]) >= r["want"] or (not self._free_balls(ri)):
                    r["mode"] = "goto"
                    r["spot"] = None
        elif mode == "goto":
            g = self.goals[r["alliance"]]
            if r["spot"] is None:
                d = r["pos"] - g
                ang = math.atan2(d[1], d[0]) + rng.uniform(-0.35, 0.35)
                R = rng.uniform(45, 75)
                sp = g + R * np.array([math.cos(ang), math.sin(ang)])
                sp[1] = min(sp[1], 118)
                r["spot"] = np.clip(sp, 12, 132)
            self._move(r, r["spot"], r["vmax"])
            if np.linalg.norm(r["spot"] - r["pos"]) < 2.5 and np.linalg.norm(r["vel"]) < 6:
                r["mode"], r["timer"] = "aim", float(rng.uniform(0.9, 1.6))
        elif mode == "aim":
            g = self.goals[r["alliance"]]
            self._move(r, r["pos"], 0)
            err = self._turn(r, math.atan2(*(g - r["pos"])[::-1]), 5.0)
            r["timer"] -= self.dt
            if r["timer"] <= 0 and err < 0.12:
                r["mode"], r["next_rel"] = "shoot", t
        elif mode == "shoot":
            self._move(r, r["pos"], 0)
            if r["held"] and t >= r["next_rel"] - 1e-9:
                self._release(r, f, t)
                r["next_rel"] = t + 0.45
            if not r["held"]:
                r["mode"], r["pause"], r["spot"] = "seek", 0.5, None
                r["want"] = int(rng.integers(2, self.maxheld + 1))

    def _release(self, r, f, t):
        rng = self.rng
        bid = r["held"].pop(0)
        b = self.balls[bid]
        al = r["alliance"]
        g = self.goals[al]
        make = rng.random() < r["skill"]
        if make:
            p1, h1 = g.copy(), self.goal_h[al]
        else:
            d = np.array([72.0, 60.0]) - g
            d /= np.linalg.norm(d)
            ang = rng.uniform(-0.6, 0.6)
            c, s = math.cos(ang), math.sin(ang)
            d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
            p1, h1 = np.clip(g + d * rng.uniform(26, 40), 4, 140), BALL_R
        p0 = r["pos"].copy()
        dist = np.linalg.norm(p1 - p0)
        b.update(state="air", owner=None, p0=p0, p1=p1, h0=14.0, h1=h1, t0=t, T=0.55 + dist / 160.0,
                 A=float(rng.uniform(22, 34)), make=bool(make), alliance=al, team=r["team"], pos=p0.copy(), h=14.0)
        self.events.append((f, t, "shot", r["team"], bid))

    def _step(self, f):
        t = f * self.dt
        for sf in [x for x in self.respawns if x <= f]:
            self.respawns.remove(sf)
            self._spawn()
        for b in list(self.balls.values()):
            if b["state"] == "air":
                s = (t - b["t0"]) / b["T"]
                if s >= 1:
                    if b["make"]:
                        b.update(state="scored", pos=self.goals[b["alliance"]].copy(), h=b["h1"], sf=f)
                        remaining = self.total_s - t
                        pts = self.pts["ball_auto"] if remaining > self.total_s - self.auto_s else self.pts["ball_teleop"]
                        self.makes.append((f, b["alliance"], pts))
                        self.events.append((f, t, "make", b["team"], b["id"]))
                        self.respawns.append(f + int(3 * self.fps))
                    else:
                        b.update(state="ground", pos=b["p1"].copy(), h=BALL_R)
                        self.events.append((f, t, "miss", b["team"], b["id"]))
                else:
                    b["pos"] = b["p0"] + (b["p1"] - b["p0"]) * s
                    b["h"] = b["h0"] + (b["h1"] - b["h0"]) * s + b["A"] * 4 * s * (1 - s)
        for ri, r in enumerate(self.robots):
            self._robot(ri, r, f, t)

    def run(self):
        for f in range(self.n):
            if f > 0:
                self._step(f)
            robots = [dict(team=r["team"], alliance=r["alliance"], x=float(r["pos"][0]), y=float(r["pos"][1]),
                           theta=float(r["theta"]), held=len(r["held"])) for r in self.robots]
            balls = []
            for b in list(self.balls.values()):
                if b["state"] == "held":
                    p, h = self.robots[b["owner"]]["pos"], 7.0
                else:
                    p, h = b["pos"], b["h"]
                if b["state"] == "scored" and f - b["sf"] > 10:
                    del self.balls[b["id"]]
                    continue
                balls.append((b["id"], float(p[0]), float(p[1]), float(h), b["state"]))
            self.snaps.append(dict(robots=robots, balls=balls))
        return self.snaps


# ----------------------------------------------------------------------------- rendering
class Shake:
    def __init__(self, rng, amp, zoom, rot):
        self.p = rng.uniform(0, 2 * math.pi, 8)
        self.f = rng.uniform(0.2, 0.8, 8)
        self.amp, self.zoom, self.rot = amp, zoom, rot

    def mat(self, t):
        s = lambda i, m=1.0: math.sin(2 * math.pi * self.f[i] * m * t + self.p[i])
        dx = self.amp * (0.6 * s(0) + 0.4 * s(1, 3.1))
        dy = self.amp * (0.6 * s(2) + 0.4 * s(3, 2.7))
        M = cv2.getRotationMatrix2D((W / 2, HP / 2), self.rot * s(5), 1 + self.zoom * s(4))
        M3 = np.eye(3)
        M3[:2] = M
        M3[0, 2] += dx
        M3[1, 2] += dy
        return M3


def make_style(rng, train):
    st = {}
    if train:
        st["tile"] = [tuple(int(v) for v in rng.integers(150, 235, 3) * np.array([1, 1, 1]) * rng.uniform(0.9, 1.05, 3)),
                      tuple(int(v) for v in rng.integers(105, 190, 3))]
        st["arena"] = tuple(int(v) for v in rng.integers(20, 90, 3))
        st["gain"], st["gain_amp"] = float(rng.uniform(0.75, 1.25)), float(rng.uniform(0.05, 0.15))
        st["cast"] = rng.uniform(0.9, 1.1, 3)
        st["noise"], st["blur"] = float(rng.uniform(1.5, 5)), float(rng.uniform(0.3, 1.1))
        st["shake"] = (float(rng.uniform(2, 7)), 0.01, 0.25)
        st["jit"] = 22
    else:
        st["tile"] = [(212, 212, 208), (150, 150, 154)]
        st["arena"] = (48, 44, 40)
        st["gain"], st["gain_amp"] = 1.0, 0.07
        st["cast"] = np.ones(3)
        st["noise"], st["blur"] = 2.5, 0.7
        st["shake"] = (3.0, 0.004, 0.10)
        st["jit"] = 0
    st["seed"] = int(rng.integers(0, 2 ** 31))
    return st


class Renderer:
    def __init__(self, cfg, Hb, style, shake_seed):
        self.cfg, self.H, self.st = cfg, Hb, style
        self.goals = {a: np.array([g["x"], g["y"]], float) for a, g in cfg["goals"].items()}
        self.goal_h = {a: float(g["height_in"]) for a, g in cfg["goals"].items()}
        self.goal_r = {a: float(g["radius_px_per_ppi"]) for a, g in cfg["goals"].items()}
        rng = np.random.default_rng(style["seed"])
        self.shake = Shake(np.random.default_rng(shake_seed), *style["shake"])
        self.bg = self._build_bg(rng)
        s = style["noise"]
        bank = [rng.normal(0, s, (HP, W, 3)) for _ in range(4)]
        self.npos = [np.clip(n, 0, 255).astype(np.uint8) for n in bank]
        self.nneg = [np.clip(-n, 0, 255).astype(np.uint8) for n in bank]
        self.plates = {}
        self.lastn = 0
        self.rng = np.random.default_rng(shake_seed + 99)

    # static background -------------------------------------------------
    def _build_bg(self, rng):
        st = self.st
        canvas = np.zeros((HP, W, 3), np.uint8)
        grad = np.linspace(0.6, 1.25, HP)[:, None, None]
        canvas[:] = (np.array(st["arena"], float) * grad).clip(0, 255).astype(np.uint8)
        for _ in range(500):   # crowd / banners in the background
            x, y = int(rng.integers(0, W)), int(rng.integers(0, 330))
            c = tuple(int(v) for v in rng.integers(20, 200, 3))
            cv2.rectangle(canvas, (x, y), (x + int(rng.integers(6, 40)), y + int(rng.integers(6, 30))), c, -1)
        tex = np.zeros((1440, 1440, 3), np.uint8)
        for i in range(6):
            for j in range(6):
                tex[i * 240:(i + 1) * 240, j * 240:(j + 1) * 240] = st["tile"][(i + j) % 2]
        n = rng.normal(0, 5, tex.shape)
        tex = np.clip(tex + n, 0, 255).astype(np.uint8)
        for k in range(0, 1441, 240):
            cv2.line(tex, (k, 0), (k, 1440), (70, 70, 72), 6)
            cv2.line(tex, (0, k), (1440, k), (70, 70, 72), 6)
        cv2.rectangle(tex, (960, 8), (1432, 480), (60, 60, 190), 8)
        cv2.rectangle(tex, (8, 8), (480, 480), (190, 90, 40), 8)
        cv2.putText(tex, "BIOBUZZ", (380, 780), cv2.FONT_HERSHEY_DUPLEX, 4.5, (120, 160, 120), 14, cv2.LINE_AA)
        for _ in range(60):  # stickers / scuffs: feature points for ORB
            c = tuple(int(v) for v in rng.integers(30, 220, 3))
            x, y = int(rng.integers(30, 1400)), int(rng.integers(30, 1400))
            if rng.random() < 0.5:
                cv2.circle(tex, (x, y), int(rng.integers(5, 16)), c, -1)
            else:
                cv2.rectangle(tex, (x, y), (x + int(rng.integers(8, 30)), y + int(rng.integers(8, 30))), c, -1)
        Ht = self.H @ np.diag([0.1, 0.1, 1.0])
        cv2.warpPerspective(tex, Ht, (W, HP), dst=canvas, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        Hb = self.H

        def quad(pts3, col):
            q = np.vstack([p3(Hb, *p) for p in pts3])
            cv2.fillConvexPoly(canvas, np.round(q).astype(np.int32), col, cv2.LINE_AA)

        wh = 12.0
        quad([(0, 144, 0), (144, 144, 0), (144, 144, wh), (0, 144, wh)], (118, 112, 105))
        quad([(0, 0, 0), (0, 144, 0), (0, 144, wh), (0, 0, wh)], (96, 92, 88))
        quad([(144, 0, 0), (144, 144, 0), (144, 144, wh), (144, 0, wh)], (88, 85, 82))
        quad([(0, 144, wh), (144, 144, wh), (144, 147, wh), (0, 147, wh)], (170, 165, 160))
        quad([(-3, 0, wh), (0, 0, wh), (0, 144, wh), (-3, 144, wh)], (150, 146, 142))
        quad([(144, 0, wh), (147, 0, wh), (147, 144, wh), (144, 144, wh)], (150, 146, 142))
        cv2.polylines(canvas, [np.round(proj(Hb, [[0, 0], [144, 0]])).astype(np.int32)], False, (50, 50, 50), 4, cv2.LINE_AA)
        for al, g in self.goals.items():
            col = RED if al == "red" else BLUE
            poly = np.array([(g[0] - 11, g[1] - 11), (g[0] + 11, g[1] - 11), (g[0] + 11, g[1] + 11), (g[0] - 11, g[1] + 11)], float)
            self._prism(canvas, Hb, poly, self.goal_h[al], col)
            ang = np.linspace(0, 2 * math.pi, 40, endpoint=False)
            circ = np.c_[g[0] + self.goal_r[al] * np.cos(ang) * 0.9, g[1] + self.goal_r[al] * np.sin(ang) * 0.9]
            tp = p3(Hb, circ[:, 0], circ[:, 1], np.full(40, self.goal_h[al]))
            cv2.fillConvexPoly(canvas, np.round(tp).astype(np.int32), (25, 25, 28), cv2.LINE_AA)
        return canvas

    def _prism(self, img, Hm, poly, z, col, bump=None, bump_col=None, topcol=None):
        base = proj(Hm, poly)
        k = ppi(Hm, poly)
        top = base - np.c_[np.zeros(len(poly)), z * k]
        n = len(poly)
        faces = []
        for i in range(n):
            j = (i + 1) % n
            d = poly[j] - poly[i]
            nr = np.array([d[1], -d[0]])
            nr /= np.linalg.norm(nr)
            v = CAM_F - (poly[i] + poly[j]) / 2
            c = float(nr @ v / np.linalg.norm(v))
            faces.append((i, j, c))
            if c > 0:
                sh = 0.55 + 0.35 * max(-nr[1], 0) + 0.1 * nr[0]
                q = np.round([top[i], top[j], base[j], base[i]]).astype(np.int32)
                cv2.fillConvexPoly(img, q, shade(col, sh), cv2.LINE_AA)
                if bump:
                    fr = bump / z
                    bi, bj = base[i] + (top[i] - base[i]) * fr, base[j] + (top[j] - base[j]) * fr
                    q2 = np.round([bi, bj, base[j], base[i]]).astype(np.int32)
                    cv2.fillConvexPoly(img, q2, shade(bump_col, sh), cv2.LINE_AA)
        cv2.fillConvexPoly(img, np.round(top).astype(np.int32), topcol or shade(col, 1.25), cv2.LINE_AA)
        return base, top, faces

    # per-frame ----------------------------------------------------------
    def plate_tex(self, team, alliance):
        if team not in self.plates:
            self.plates[team] = make_plate(team, alliance)
        return self.plates[team]

    def robot_geom(self, Ht, r, app):
        fp = footprint(app["shape"], app["L"], app["W"])
        c, s = math.cos(r["theta"]), math.sin(r["theta"])
        poly = fp @ np.array([[c, s], [-s, c]]) + [r["x"], r["y"]]
        base = proj(Ht, poly)
        k = ppi(Ht, poly)
        top = base - np.c_[np.zeros(len(poly)), app["h"] * k]
        hull = cv2.convexHull(np.round(np.vstack([base, top])).astype(np.int32))
        gp = proj(Ht, [[r["x"], r["y"]]])[0]
        n = len(poly)
        i, j = n - 1, 0   # rear edge
        d = poly[j] - poly[i]
        nr = np.array([d[1], -d[0]])
        nr /= np.linalg.norm(nr)
        v = CAM_F - (poly[i] + poly[j]) / 2
        rear_cos = float(nr @ v / np.linalg.norm(v))
        zh = app["h"]
        el = np.linalg.norm(d)
        pw = min(11.0, 0.72 * el) / el
        u0, u1 = (1 - pw) / 2, 1 - (1 - pw) / 2
        z0, z1 = 5.0, min(11.0, zh - 1.0)

        def pt(u, z):
            b = base[i] + (base[j] - base[i]) * u
            tp = top[i] + (top[j] - top[i]) * u
            return b + (tp - b) * (z / zh)

        plate_q = np.array([pt(u0, z1), pt(u1, z1), pt(u1, z0), pt(u0, z0)])
        x, y, w, h = cv2.boundingRect(hull)
        return dict(poly=poly, base=base, top=top, hull=hull, gp=gp, rear_cos=rear_cos, plate_q=plate_q,
                    bbox=(x, y, x + w, y + h), k=ppi(Ht, [[r["x"], r["y"]]])[0], app=app)

    def draw_robot(self, img, Ht, r, g, plate_draw, occl_patch):
        app = g["app"]
        col = RED if r["alliance"] == "red" else BLUE
        sh = np.round(g["base"] + [0, 3]).astype(np.int32)
        cv2.fillConvexPoly(img, sh, (55, 55, 58), cv2.LINE_AA)
        self._prism(img, Ht, g["poly"], app["h"], app["body"], bump=4.0, bump_col=col, topcol=shade(app["body"], 1.2))
        # marks on the top face
        c, s = math.cos(r["theta"]), math.sin(r["theta"])
        Rm = np.array([[c, s], [-s, c]])
        L, Wd, z = app["L"], app["W"], app["h"]

        def poly_top(loc):
            f = np.asarray(loc, float) @ Rm + [r["x"], r["y"]]
            return np.round(p3(Ht, f[:, 0], f[:, 1], np.full(len(f), z))).astype(np.int32)

        acc = app["accent"]
        m = app["mark"]
        if m == "stripes":
            for sy in (-Wd / 5, Wd / 5):
                cv2.fillConvexPoly(img, poly_top([(-L * .4, sy - 1), (L * .4, sy - 1), (L * .4, sy + 1), (-L * .4, sy + 1)]), acc, cv2.LINE_AA)
        elif m == "turret":
            a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
            cv2.fillConvexPoly(img, poly_top(np.c_[3.6 * np.cos(a), 3.6 * np.sin(a)]), acc, cv2.LINE_AA)
            cv2.fillConvexPoly(img, poly_top([(0, -1), (L * .5, -1), (L * .5, 1), (0, 1)]), (30, 30, 30), cv2.LINE_AA)
        elif m == "roller":
            cv2.fillConvexPoly(img, poly_top([(L / 2 - 4.5, -Wd * .38), (L / 2 - 1.5, -Wd * .38), (L / 2 - 1.5, Wd * .38), (L / 2 - 4.5, Wd * .38)]), acc, cv2.LINE_AA)
        elif m == "arm":
            cv2.fillConvexPoly(img, poly_top([(-L * .35, -Wd * .3 - 1.4), (L * .3, Wd * .05 - 1.4), (L * .3, Wd * .05 + 1.4), (-L * .35, -Wd * .3 + 1.4)]), acc, cv2.LINE_AA)
            a = np.linspace(0, 2 * math.pi, 12, endpoint=False)
            cv2.fillConvexPoly(img, poly_top(np.c_[L * .3 + 2.2 * np.cos(a), Wd * .05 + 2.2 * np.sin(a)]), acc, cv2.LINE_AA)
        cv2.fillConvexPoly(img, poly_top([(L / 2 - 0.2, -2.2), (L / 2 - 3.2, 0), (L / 2 - 0.2, 2.2)]), (250, 250, 250), cv2.LINE_AA)
        if plate_draw:
            blit_quad(img, self.plate_tex(r["team"], r["alliance"]), g["plate_q"])
            if occl_patch:
                q = g["plate_q"]
                cen = q.mean(0)
                cv2.fillConvexPoly(img, np.round((q - cen) * 1.35 + cen).astype(np.int32), (30, 30, 34), cv2.LINE_AA)

    def draw_ball(self, img, Ht, x, y, h, shadow=True):
        c = proj(Ht, [[x, y]])[0]
        k = ppi(Ht, [[x, y]])[0]
        rpx = BALL_R * k
        cx, cy = c[0], c[1] - h * k
        if shadow:
            cv2.ellipse(img, (int(round(c[0])), int(round(c[1]))), (max(2, int(rpx)), max(1, int(rpx * 0.4))), 0, 0, 360, (80, 80, 84), -1, cv2.LINE_AA)
        ctr = (int(round(cx)), int(round(cy)))
        cv2.circle(img, ctr, max(2, int(round(rpx))), shade(BALL_COL, 0.7), -1, cv2.LINE_AA)
        cv2.circle(img, (ctr[0] - int(rpx * .12), ctr[1] - int(rpx * .12)), max(1, int(round(rpx * 0.85))), BALL_COL, -1, cv2.LINE_AA)
        cv2.circle(img, (ctr[0] - int(rpx * .3), ctr[1] - int(rpx * .3)), max(1, int(rpx * .25)), (220, 250, 255), -1, cv2.LINE_AA)
        return cx, cy, rpx

    def world(self, snap, f, t, apps, occl):
        """Render the wide picture (no lighting/overlay). Returns img, robot infos, ball infos."""
        S = self.shake.mat(t)
        Ht = S @ self.H
        img = cv2.warpPerspective(self.bg, S, (W, HP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        robots = snap["robots"]
        geoms = [self.robot_geom(Ht, r, apps[r["team"]]) for r in robots]
        items = [(r["y"], 0, i) for i, r in enumerate(robots)]
        for bi, b in enumerate(snap["balls"]):
            if b[4] == "ground":
                items.append((b[2], 1, bi))
        items.sort(key=lambda a: -a[0])
        rinfo = {}
        for ri, g in enumerate(geoms):
            r = robots[ri]
            vis = g["rear_cos"] > 0.45
            hid = False
            if vis:
                cen = g["plate_q"].mean(0)
                for rj, gj in enumerate(geoms):
                    if rj != ri and robots[rj]["y"] < r["y"] and cv2.pointPolygonTest(gj["hull"], (float(cen[0]), float(cen[1])), False) >= 0:
                        hid = True
            forced = occl(r["team"], f)
            rinfo[ri] = (vis, hid, forced)
        for _, kind, idx in items:
            if kind == 0:
                r, g = robots[idx], geoms[idx]
                vis, hid, forced = rinfo[idx]
                self.draw_robot(img, Ht, r, g, g["rear_cos"] > 0.05, forced)
            else:
                b = snap["balls"][idx]
                self.draw_ball(img, Ht, b[1], b[2], b[3])
        binfo = {}
        for bi, b in enumerate(snap["balls"]):
            if b[4] == "air":
                binfo[bi] = self.draw_ball(img, Ht, b[1], b[2], b[3])
        for bi, b in enumerate(snap["balls"]):
            if b[4] == "ground":
                c = proj(Ht, [[b[1], b[2]]])[0]
                k = ppi(Ht, [[b[1], b[2]]])[0]
                binfo[bi] = (c[0], c[1] - b[3] * k, BALL_R * k)
            else:
                c = proj(Ht, [[b[1], b[2]]])[0]
                k = ppi(Ht, [[b[1], b[2]]])[0]
                binfo[bi] = (c[0], c[1] - b[3] * k, BALL_R * k)
        return img, Ht, geoms, rinfo, binfo

    def light_lut(self, t):
        st = self.st
        g = st["gain"] * (1 + st["gain_amp"] * (0.7 * math.sin(0.35 * t + self.shake.p[6]) + 0.3 * math.sin(1.9 * t + self.shake.p[7])))
        x = np.arange(256) / 255.0
        lut = np.stack([np.clip(255 * (x ** 0.95) * g * c, 0, 255) for c in st["cast"]], axis=1).astype(np.uint8)
        return lut.reshape(256, 1, 3)

    def finish(self, img):
        b = self.st["blur"]
        if b > 0:
            img = cv2.GaussianBlur(img, (0, 0), b)
        n = int(self.rng.integers(0, 4))
        if n == self.lastn:
            n = (n + 1) % 4
        self.lastn = n
        img = cv2.add(img, self.npos[n])
        return cv2.subtract(img, self.nneg[n])


def fit_text(img, text, box, color=(255, 255, 255)):
    x, y, w, h = box
    sc = 2.0
    while sc > 0.3:
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, 2)
        if tw <= w * 0.92 and th <= h * 0.72:
            break
        sc -= 0.05
    cv2.putText(img, text, (x + (w - tw) // 2, y + (h + th) // 2), cv2.FONT_HERSHEY_DUPLEX, sc, color, 2, cv2.LINE_AA)


def draw_overlay(img, clock_s, rs, bs, teams, boxes=OVERLAY):
    roi = img[0:76, 520:1400]
    img[0:76, 520:1400] = (roi * 0.25).astype(np.uint8)
    for key, col in (("red_score", (20, 20, 150)), ("blue_score", (150, 60, 10)), ("clock", (22, 22, 22))):
        x, y, w, h = boxes[key]
        cv2.rectangle(img, (x, y), (x + w, y + h), col, -1)
    m, s = divmod(int(math.ceil(max(clock_s, 0))), 60)
    fit_text(img, f"{m}:{s:02d}", boxes["clock"])
    fit_text(img, str(rs), boxes["red_score"])
    fit_text(img, str(bs), boxes["blue_score"])
    cv2.putText(img, " ".join(map(str, teams["red"])), (540, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 255), 1, cv2.LINE_AA)
    cv2.putText(img, " ".join(map(str, teams["blue"])), (1240, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 190, 130), 1, cv2.LINE_AA)


def make_card(teams, t):
    img = np.zeros((HP, W, 3), np.uint8)
    img[:] = (np.linspace(70, 140, W)[None, :, None] * np.array([1.0, 0.45, 0.2])).astype(np.uint8)
    cv2.putText(img, "MATCH PREVIEW", (560, 330), cv2.FONT_HERSHEY_DUPLEX, 2.6, (255, 255, 255), 6, cv2.LINE_AA)
    cv2.putText(img, "RED  " + " & ".join(map(str, teams["red"])), (420, 560), cv2.FONT_HERSHEY_DUPLEX, 2.2, (110, 110, 255), 5, cv2.LINE_AA)
    cv2.putText(img, "BLUE " + " & ".join(map(str, teams["blue"])), (420, 760), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 170, 90), 5, cv2.LINE_AA)
    x = int(200 + 1500 * ((t * 0.3) % 1))
    cv2.circle(img, (x, 900), 30, BALL_COL, -1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- video writer
def pick_encoder():
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                        "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
    return "h264_nvenc" if r.returncode == 0 else "libx264"


class VideoWriter:
    def __init__(self, path, fps):
        enc = pick_encoder()
        self.enc = enc
        args = ["-preset", "p5", "-rc", "vbr", "-cq", "20", "-b:v", "20M"] if enc == "h264_nvenc" else ["-preset", "veryfast", "-crf", "18"]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{HP}", "-r", str(fps),
               "-i", "-", "-c:v", enc, *args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ----------------------------------------------------------------------------- orchestration
def load_cfg():
    return yaml.safe_load(open(REPO / "configs" / "biobuzz.yaml", encoding="utf-8"))


def occl_windows(rng, teams, n_frames, fps):
    win = {}
    for tm in teams:
        w, f = [], int(rng.integers(0, 4 * fps))
        while f < n_frames:
            ln = int(rng.uniform(1, 3) * fps)
            w.append((f, f + ln))
            f += ln + int(rng.uniform(5, 18) * fps)
        win[tm] = w
    return lambda team, f: any(a <= f <= b for a, b in win[team])


def score_at(makes, f, fps):
    sc = {"red": 0, "blue": 0}
    for mf, al, pts in makes:
        if mf + fps <= f:
            sc[al] += pts
    return sc["red"], sc["blue"]


def choose_cuts(rng, n_frames, fps, duration):
    if duration < 20:
        n, ln = 1, [max(1.5, 0.2 * duration)]
    else:
        n = int(min(3, max(1, duration // 22)))
        ln = [float(rng.uniform(4, 8)) for _ in range(n)]
    cuts = []
    slot = n_frames / n
    for i in range(n):
        L = int(ln[i] * fps)
        lo = int(i * slot + 0.1 * slot)
        hi = int((i + 1) * slot - L - 0.1 * slot)
        f0 = int(rng.integers(lo, max(lo + 1, hi)))
        cuts.append([f0, min(n_frames - 1, f0 + L - 1)])
    return cuts


def render_test(out, cfg, seed, duration, fps):
    tdir = out / "test"
    pdir = out / "preview"
    tdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    n = int(duration * fps)
    rng = np.random.default_rng(seed)
    sim = Sim(cfg, TEAMS, fps, seed, n)
    snaps = sim.run()
    cuts = choose_cuts(np.random.default_rng(seed + 7), n, fps, duration)
    Hb = base_H()
    R = Renderer(cfg, Hb, make_style(rng, False), seed + 3)
    occl = occl_windows(np.random.default_rng(seed + 5), [t for v in TEAMS.values() for t in v], n, fps)
    # reference frame: clean wide view without robots / balls / overlay
    ref = R.finish(cv2.LUT(R.bg, R.light_lut(0.0)))
    cv2.imwrite(str(tdir / "reference.png"), ref)

    vw = VideoWriter(tdir / "clip.mp4", fps)
    rrows, brows, fracs = [], [], []
    prev_idx = {int(n * q) for q in (0.12, 0.45, 0.8)}
    cut_for = {}
    for ci, (a, b) in enumerate(cuts):
        for f in range(a, b + 1):
            cut_for[f] = (ci, "zoom" if ci % 2 == 0 else "card")
    for f in range(n):
        t = f / fps
        snap = snaps[f]
        img, Ht, geoms, rinfo, binfo = R.world(snap, f, t, TEST_APPS, occl)
        img = cv2.LUT(img, R.light_lut(t))
        rs, bs = score_at(sim.makes, f, fps)
        card = False
        if f in cut_for:
            ci, kind = cut_for[f]
            if kind == "zoom":
                g = geoms[ci % 4]
                z = 2.6
                cx, cy = g["gp"][0], g["gp"][1] - 60
                cw, ch = W / z, HP / z
                x0 = int(np.clip(cx - cw / 2, 0, W - cw))
                y0 = int(np.clip(cy - ch / 2, 0, HP - ch))
                img = cv2.resize(img[y0:y0 + int(ch), x0:x0 + int(cw)], (W, HP), interpolation=cv2.INTER_CUBIC)
            else:
                img = make_card(TEAMS, t)
                card = True
        if not card:
            draw_overlay(img, cfg["match"]["auto_s"] + cfg["match"]["teleop_s"] - t, rs, bs, TEAMS)
        img = R.finish(img)
        vw.write(img)
        for ri, r in enumerate(snap["robots"]):
            g = geoms[ri]
            vis, hid, forced = rinfo[ri]
            pv = int(vis and not hid and not forced and not card)
            rrows.append((f, r["team"], r["alliance"], round(r["x"], 3), round(r["y"], 3), round(r["theta"], 4), r["held"], pv,
                          round(float(g["gp"][0]), 2), round(float(g["gp"][1]), 2)))
            x1, y1, x2, y2 = g["bbox"]
            if y2 > y1:
                fracs.append((g["gp"][1] - y1) / (y2 - y1))
        for bi, b in enumerate(snap["balls"]):
            cx, cy, _ = binfo[bi]
            brows.append((f, b[0], round(b[1], 3), round(b[2], 3), round(b[3], 3), round(float(cx), 2), round(float(cy), 2), b[4]))
        if f in prev_idx or (f in cut_for and f == cuts[0][0] + 5) or (f in cut_for and f == cuts[-1][0] + 5):
            cv2.imwrite(str(pdir / f"test_frame_{f:05d}.png"), img)
        if f % 300 == 0:
            print(f"  test frame {f}/{n}", flush=True)
    vw.close()
    # plate montage preview
    # (crops of every robot from a few frames where its plate is visible)
    import csv
    with open(tdir / "gt_robots.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("frame,team,alliance,x,y,theta,held,plate_visible,px,py".split(","))
        w.writerows(rrows)
    with open(tdir / "gt_balls.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("frame,ball_id,x,y,h,px,py,state".split(","))
        w.writerows(brows)
    with open(tdir / "gt_events.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("frame,t,type,team,ball_id".split(","))
        for fr, tt, ty, tm, bid in sim.events:
            w.writerow((fr, round(tt, 4), ty, tm, bid))
    final = score_at(sim.makes, n + 10 * fps, fps)
    frac = round(float(np.median(fracs)), 2) if fracs else 0.5
    meta = dict(fps=fps, width=W, height=HP, n_frames=n, duration_s=duration, seed=seed, teams=TEAMS,
                cut_intervals=cuts, cut_interval_semantics="inclusive [f0,f1]; non-wide picture (zoom close-up or graphic card)",
                H_f2i=[float(v) for v in Hb.ravel()], final_score={"red": final[0], "blue": final[1]},
                overlay_score_delay_s=1.0, ball_radius_in=BALL_R, h_convention="ball centre height above floor, inches",
                clock_start_s=cfg["match"]["auto_s"] + cfg["match"]["teleop_s"], encoder=vw.enc,
                robot_ground_frac_measured=frac)
    json.dump(meta, open(tdir / "gt_meta.json", "w"), indent=1)
    rel_ref = (tdir / "reference.png").as_posix()
    bc = dict(calibration=dict(field_points=FIELD_PTS, image_points=BASE_IMG_PTS, reference_frame=rel_ref),
              overlay={k: list(v) for k, v in OVERLAY.items()}, robot_ground_frac=frac)
    yaml.safe_dump(bc, open(tdir / "broadcast.yaml", "w"), sort_keys=False)
    json.dump(dict(match_id="SYNTH", vod=(tdir / "clip.mp4").as_posix(), vod_start_s=0.0, teams=TEAMS),
              open(tdir / "match_meta.json", "w"), indent=1)
    # plate preview montage
    return meta


def random_app(rng):
    pal = [(60, 55, 55), (225, 225, 225), (60, 150, 60), (30, 30, 32), (40, 160, 200), (150, 150, 150), (110, 70, 130),
           (30, 120, 230), (160, 160, 40), (90, 90, 40)]
    return dict(body=pal[int(rng.integers(len(pal)))], shape=["rect", "chamfer", "wedge"][int(rng.integers(3))],
                L=float(rng.uniform(13, 19)), W=float(rng.uniform(13, 18)), h=float(rng.uniform(11, 18)),
                mark=["stripes", "turret", "roller", "arm"][int(rng.integers(4))],
                accent=tuple(int(v) for v in rng.integers(0, 255, 3)))


def render_train(out, cfg, seed, n_total, fps=30):
    import shutil
    root = out / "train"
    shutil.rmtree(root, ignore_errors=True)
    for sp in ("train", "val"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    n_sims = max(4, math.ceil(n_total / 40))
    per = math.ceil(n_total / n_sims)
    n_val_sims = max(1, round(0.15 * n_sims))
    rng0 = np.random.default_rng(seed + 1000)
    val_ids = set(rng0.choice(n_sims, n_val_sims, replace=False).tolist())
    done = 0
    counts = {0: 0, 1: 0, 2: 0}
    for si in range(n_sims):
        sseed = seed + 1000 + 17 * (si + 1)
        rng = np.random.default_rng(sseed)
        teams = {a: [int(x) for x in rng.integers(1, 30000, 2)] for a in ("red", "blue")}
        apps = {tm: random_app(rng) for v in teams.values() for tm in v}
        nf = 45 * fps
        sim = Sim(cfg, teams, fps, sseed, nf, n_balls=int(rng.integers(8, 20)))
        snaps = sim.run()
        pts = [(np.array(BASE_IMG_PTS) + rng.uniform(-22, 22, (4, 2))).tolist()][0]
        st = make_style(rng, True)
        R = Renderer(cfg, base_H(pts), st, sseed + 3)
        occl = occl_windows(rng, [t for v in teams.values() for t in v], nf, fps)
        k = min(per, n_total - done)
        frames = sorted(rng.choice(np.arange(60, nf, 15), size=min(k, len(range(60, nf, 15))), replace=False).tolist())
        split = "val" if si in val_ids else "train"
        for f in frames:
            t = f / fps
            snap = snaps[f]
            img, Ht, geoms, rinfo, binfo = R.world(snap, f, t, apps, occl)
            img = cv2.LUT(img, R.light_lut(t))
            if rng.random() < 0.7:
                draw_overlay(img, 150 - t, 0, 0, teams)
            img = R.finish(img)
            lines = []

            def add(cls, x1, y1, x2, y2, minvis=0.5):
                ax1, ay1, ax2, ay2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, HP)
                if ax2 - ax1 < 4 or ay2 - ay1 < 4:
                    return
                if (ax2 - ax1) * (ay2 - ay1) < minvis * (x2 - x1) * (y2 - y1):
                    return
                lines.append(f"{cls} {(ax1 + ax2) / 2 / W:.6f} {(ay1 + ay2) / 2 / HP:.6f} {(ax2 - ax1) / W:.6f} {(ay2 - ay1) / HP:.6f}")
                counts[cls] += 1

            for ri, r in enumerate(snap["robots"]):
                x1, y1, x2, y2 = geoms[ri]["bbox"]
                add(0 if r["alliance"] == "red" else 1, x1, y1, x2, y2)
            for bi, b in enumerate(snap["balls"]):
                if b[4] not in ("ground", "air"):
                    continue
                cx, cy, rp = binfo[bi]
                if b[4] == "ground":
                    hidden = any(robots_y < b[2] and cv2.pointPolygonTest(g["hull"], (float(cx), float(cy)), False) >= 0
                                 for robots_y, g in ((rr["y"], gg) for rr, gg in zip(snap["robots"], geoms)))
                    if hidden:
                        continue
                add(2, cx - rp, cy - rp, cx + rp, cy + rp)
            name = f"s{si:02d}_{f:05d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            done += 1
            if si == 0 and f == frames[0]:
                cv2.imwrite(str(out / "preview" / "train_sample.png"), img)
        print(f"  train sim {si + 1}/{n_sims} ({split}) done={done}", flush=True)
    yaml.safe_dump(dict(path=root.resolve().as_posix(), train="images/train", val="images/val",
                        names={0: "robot_red", 1: "robot_blue", 2: "ball"}), open(root / "data.yaml", "w"), sort_keys=False)
    print("  train label counts:", counts)
    return done, counts


def plate_montage(out):
    """Save zoomed crops of each robot around the first frame where its plate is visible."""
    import pandas as pd
    t = out / "test"
    gr = pd.read_csv(t / "gt_robots.csv")
    cap = cv2.VideoCapture(str(t / "clip.mp4"))
    meta = json.load(open(t / "gt_meta.json"))
    cuts = meta["cut_intervals"]
    incut = lambda f: any(a <= f <= b for a, b in cuts)
    crops = []
    for team in sorted(gr.team.unique()):
        d = gr[(gr.team == team) & (gr.plate_visible == 1)]
        d = d[[not incut(f) for f in d.frame]]
        if d.empty:
            continue
        row = d.iloc[len(d) // 2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame))
        ok, fr = cap.read()
        if not ok:
            continue
        cx, cy = int(row.px), int(row.py) - 50
        c = fr[max(cy - 90, 0):cy + 90, max(cx - 90, 0):cx + 90]
        crops.append(cv2.resize(c, (360, 360), interpolation=cv2.INTER_CUBIC))
    if crops:
        cv2.imwrite(str(out / "preview" / "plates.png"), np.hstack(crops))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--train-frames", type=int, default=800)
    ap.add_argument("--only", choices=["both", "test", "train"], default="both")
    a = ap.parse_args(argv)
    out = Path(a.out)
    cfg = load_cfg()
    (out / "preview").mkdir(parents=True, exist_ok=True)
    if a.only in ("both", "test"):
        print("rendering test clip ...")
        meta = render_test(out, cfg, a.seed, a.duration, a.fps)
        plate_montage(out)
        print("  final score", meta["final_score"], "cuts", meta["cut_intervals"], "encoder", meta["encoder"])
    if a.only in ("both", "train") and a.train_frames > 0:
        print("rendering train set ...")
        render_train(out, cfg, a.seed, a.train_frames, a.fps)
    print("done ->", out)


if __name__ == "__main__":
    main()
