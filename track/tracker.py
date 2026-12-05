"""Streaming trackers: constant-velocity Kalman + Hungarian assignment.

RobotTracker works in field inches, alliance-gated, and splits tracklets when two confirmed
same-alliance robots come within ``ambig_in`` so identities never silently swap.
BallTracker works in pixel space.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6


class _KF:
    """2D constant-velocity Kalman filter. State [x, y, vx, vy]."""

    def __init__(self, x, y, r, q):
        self.x = np.array([x, y, 0.0, 0.0], dtype=float)
        self.P = np.diag([r, r, 100.0 * r, 100.0 * r]).astype(float)
        self.r = r
        self.q = q

    def _FQ(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        Q = self.q * (G @ G.T) + 1e-6 * np.eye(4)
        return F, Q

    def predicted(self, dt):
        F, _ = self._FQ(dt)
        return F @ self.x

    def predict(self, dt):
        if dt <= 0:
            return
        F, Q = self._FQ(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + self.r * np.eye(2)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P


class _Track:
    def __init__(self, tid, frame, x, y, r, q, alliance=None, split_from=()):
        self.id = tid
        self.kf = _KF(x, y, r, q)
        self.alliance = alliance
        self.start = frame
        self.last = frame
        self.n = 1
        self.split_from = list(split_from)

    def pred_pos(self, frame, fps):
        dt = (frame - self.last) / fps
        p = self.kf.predicted(dt)
        return p[0], p[1]


class RobotTracker:
    def __init__(self, fps, gate_in=30.0, max_gap_s=1.0, ambig_in=22.0, confirm=3,
                 meas_var=4.0, accel_var=900.0):
        self.fps = float(fps)
        self.gate = gate_in
        self.max_gap = max(1, int(round(max_gap_s * fps)))
        self.ambig = ambig_in
        self.confirm = confirm
        self.r = meas_var
        self.q = accel_var
        self._next = 0
        self.active: list[_Track] = []
        self.done: list[_Track] = []
        self._splits: list[tuple[int, str, list[int]]] = []  # (frame, alliance, ids)

    def _retire(self, tr):
        self.active.remove(tr)
        self.done.append(tr)

    def update(self, frame, dets):
        out = {}
        # close stale tracks
        for tr in list(self.active):
            if frame - tr.last > self.max_gap:
                self._retire(tr)
        alliances = {tr.alliance for tr in self.active} | {d["alliance"] for d in dets}
        for al in alliances:
            tracks = [t for t in self.active if t.alliance == al]
            ds = [d for d in dets if d["alliance"] == al]
            pos = {t.id: t.pred_pos(frame, self.fps) for t in tracks}
            # ambiguity: retire confirmed pairs that come too close
            conf_tr = [t for t in tracks if t.n >= self.confirm]
            retired = set()
            for i in range(len(conf_tr)):
                for j in range(i + 1, len(conf_tr)):
                    a, b = conf_tr[i], conf_tr[j]
                    if a.id in retired and b.id in retired:
                        continue
                    pa, pb = pos[a.id], pos[b.id]
                    if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) < self.ambig:
                        retired.update((a.id, b.id))
                        self._splits.append((frame, al, [a.id, b.id]))
            for t in list(tracks):
                if t.id in retired:
                    self._retire(t)
                    tracks.remove(t)
            # Hungarian
            matched = {}
            if tracks and ds:
                C = np.full((len(tracks), len(ds)), _BIG)
                for i, t in enumerate(tracks):
                    px, py = pos[t.id]
                    gate = self.gate * (1 + 0.5 * min(1.0, (frame - t.last) / self.fps))
                    for j, d in enumerate(ds):
                        dist = np.hypot(d["fx"] - px, d["fy"] - py)
                        if dist <= gate:
                            C[i, j] = dist
                ri, ci = linear_sum_assignment(C)
                for i, j in zip(ri, ci):
                    if C[i, j] < _BIG:
                        matched[j] = tracks[i]
            for j, d in enumerate(ds):
                if j in matched:
                    tr = matched[j]
                    tr.kf.predict((frame - tr.last) / self.fps)
                    tr.kf.update((d["fx"], d["fy"]))
                    tr.last = frame
                    tr.n += 1
                    out[d["det_id"]] = self._res(tr)
            # births for unmatched, unambiguous dets
            live_pos = [(t.kf.x[0], t.kf.x[1]) for t in self.active if t.alliance == al]
            for j, d in enumerate(ds):
                if j in matched:
                    continue
                amb = False
                for k, o in enumerate(ds):
                    if k != j and np.hypot(o["fx"] - d["fx"], o["fy"] - d["fy"]) < self.ambig:
                        amb = True
                        break
                if not amb:
                    for (lx, ly) in live_pos:
                        if np.hypot(lx - d["fx"], ly - d["fy"]) < self.ambig:
                            amb = True
                            break
                if amb:
                    continue
                sf = []
                for (f0, a0, ids) in self._splits:
                    if a0 == al and frame - f0 <= 5 * self.max_gap:
                        sf.extend(ids)
                sf = sorted(set(sf))
                tr = _Track(self._next, frame, d["fx"], d["fy"], self.r, self.q, al, sf)
                self._next += 1
                self.active.append(tr)
                live_pos.append((d["fx"], d["fy"]))
                out[d["det_id"]] = self._res(tr)
        return out

    @staticmethod
    def _res(tr):
        return dict(tracklet=tr.id, kf_fx=float(tr.kf.x[0]), kf_fy=float(tr.kf.x[1]),
                    kf_vx=float(tr.kf.x[2]), kf_vy=float(tr.kf.x[3]))

    def finalize(self):
        rows = []
        for tr in sorted(self.done + self.active, key=lambda t: t.id):
            rows.append(dict(tracklet=tr.id, alliance=tr.alliance, start_frame=tr.start,
                             end_frame=tr.last, n_dets=tr.n, split_from=list(tr.split_from)))
        return rows


class BallTracker:
    def __init__(self, fps, gate_px=90.0, max_gap=4, meas_var=9.0, accel_var=4e5):
        self.fps = float(fps)
        self.gate = gate_px
        self.max_gap = max_gap
        self.r = meas_var
        self.q = accel_var
        self._next = 0
        self.active: list[_Track] = []
        self.done: list[_Track] = []

    def update(self, frame, dets):
        out = {}
        for tr in list(self.active):
            if frame - tr.last > self.max_gap:
                self.active.remove(tr)
                self.done.append(tr)
        tracks = self.active
        matched = {}
        if tracks and dets:
            C = np.full((len(tracks), len(dets)), _BIG)
            pos = [t.pred_pos(frame, self.fps) for t in tracks]
            for i, t in enumerate(tracks):
                gate = self.gate * (1 + 0.25 * (frame - t.last - 1)) if frame > t.last else self.gate
                for j, d in enumerate(dets):
                    dist = np.hypot(d["cx"] - pos[i][0], d["cy"] - pos[i][1])
                    if dist <= gate:
                        C[i, j] = dist
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < _BIG:
                    matched[j] = tracks[i]
        for j, d in enumerate(dets):
            if j in matched:
                tr = matched[j]
                tr.kf.predict((frame - tr.last) / self.fps)
                tr.kf.update((d["cx"], d["cy"]))
                tr.last = frame
                tr.n += 1
            else:
                tr = _Track(self._next, frame, d["cx"], d["cy"], self.r, self.q)
                self._next += 1
                self.active.append(tr)
            k = tr.kf.x
            out[d["det_id"]] = dict(track=tr.id, kf_cx=float(k[0]), kf_cy=float(k[1]),
                                    kf_vx=float(k[2]), kf_vy=float(k[3]))
        return out

    def finalize(self):
        return [dict(track=t.id, start_frame=t.start, end_frame=t.last, n_dets=t.n)
                for t in sorted(self.done + self.active, key=lambda t: t.id)]
