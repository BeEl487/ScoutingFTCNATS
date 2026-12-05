"""Review package renderer: annotated broadcast + top-down map video, and summary plots."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from review_ui.summary import load_tables

FIELD = 144.0
COL = {"red": (60, 60, 235), "blue": (235, 140, 40)}  # BGR
ORANGE = (0, 140, 255)
LOW_CONF = 0.5
FLASH_S = 0.8
EV_COL = {"intake": (0, 220, 0), "shot": (0, 220, 220), "make": (0, 255, 0),
          "miss": (0, 0, 255), "volley": (200, 200, 0), "intake_cancelled": (150, 150, 150)}


def _cfg(c):
    if isinstance(c, (str, Path)):
        import yaml
        return yaml.safe_load(open(c, encoding="utf-8")) or {}
    return c or {}


def _reader(video):
    """Yield (frame_idx, t, bgr). Uses ingest.video (NVDEC) when available, else cv2."""
    try:
        from ingest.video import VideoReader
        yield from VideoReader(str(video))
        return
    except Exception:
        pass
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield i, i / fps, f
        i += 1
    cap.release()


def _video_fps(video) -> float:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def _pick_encoder() -> str:
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                            "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, timeout=30)
        if r.returncode == 0:
            return "h264_nvenc"
    except Exception:
        pass
    return "libx264"


class _Encoder:
    def __init__(self, path, w, h, fps):
        self.codec = _pick_encoder()
        opts = ["-preset", "p4", "-cq", "23"] if self.codec == "h264_nvenc" else ["-preset", "veryfast", "-crf", "23"]
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", f"{fps}", "-i", "-", "-c:v", self.codec, *opts, "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def _dashed_rect(img, p1, p2, color, th=2, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        L = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, L, dash * 2):
            e = min(s + dash, L)
            pa = (int(a[0] + (b[0] - a[0]) * s / max(L, 1)), int(a[1] + (b[1] - a[1]) * s / max(L, 1)))
            pb = (int(a[0] + (b[0] - a[0]) * e / max(L, 1)), int(a[1] + (b[1] - a[1]) * e / max(L, 1)))
            cv2.line(img, pa, pb, color, th)


def _text(img, s, org, scale=0.5, color=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _by_frame(df, cols=None):
    if df is None or len(df) == 0 or "frame" not in df:
        return {}
    return {int(f): g for f, g in df.groupby("frame")}


def _field_base(S, game_cfg):
    m = np.full((S, S, 3), (40, 40, 40), np.uint8)
    s = S / FIELD
    for i in range(7):  # 6x6 tiles of 24 in
        p = int(round(i * 24 * s))
        cv2.line(m, (p, 0), (p, S - 1), (90, 90, 90), 1)
        cv2.line(m, (0, p), (S - 1, p), (90, 90, 90), 1)
    for al, g in (game_cfg.get("goals") or {}).items():
        c = (int(g["x"] * s), int(S - g["y"] * s))
        cv2.circle(m, c, int(9 * s), COL.get(al, (200, 200, 200)), 2)
        _text(m, "goal", (c[0] - 14, c[1] + 22), 0.35)
    return m


def render_review(video, out_dir, game_cfg, broadcast_cfg=None, start=None, duration=None):
    out_dir = Path(out_dir)
    rev = out_dir / "review"
    rev.mkdir(parents=True, exist_ok=True)
    game_cfg, broadcast_cfg = _cfg(game_cfg), _cfg(broadcast_cfg)
    tb = load_tables(out_dir)
    fps = _video_fps(video)

    ident = tb.get("identity", pd.DataFrame())
    idmap = {}
    for _, r in ident.iterrows():
        idmap[int(r["tracklet"])] = (int(r["team"]), float(r["conf"]), str(r["method"]))
    frames = tb.get("frames", pd.DataFrame())
    wide = dict(zip(frames["frame"].astype(int), frames["is_wide"].astype(bool))) if len(frames) else {}
    rd = _by_frame(tb.get("robot_dets"))
    bd = _by_frame(tb.get("ball_dets"))
    pos_all = tb.get("robot_positions", pd.DataFrame())
    pos = _by_frame(pos_all)
    ev = tb.get("events", pd.DataFrame())
    ov = tb.get("overlay", pd.DataFrame())
    ev_list = ev.sort_values("t").to_dict("records") if len(ev) else []
    ov_t = ov["t"].to_numpy() if len(ov) else np.array([])

    H = 720
    enc = None
    trail_ball: dict[int, list] = {}
    trail_rob: dict[int, list] = {}
    n = 0
    fi0 = None
    for fi, t, img in _reader(video):
        if start is not None and t < start:
            continue
        if duration is not None and t > (start or 0) + duration:
            break
        # run_match numbers frames from the start of the analysed window, not the clip
        if fi0 is None:
            fi0 = fi if start else 0
        fi = fi - fi0
        t_rel = t - (start or 0)  # table times are window-relative too
        h0, w0 = img.shape[:2]
        sc = H / h0
        left = cv2.resize(img, (int(round(w0 * sc)) // 2 * 2, H))
        S = H
        is_wide = wide.get(fi, True)
        m = _field_base(S, game_cfg)
        ms = S / FIELD
        held_by_team = {}
        if fi in pos:
            for _, r in pos[fi].iterrows():
                held_by_team[int(r["team"])] = int(r.get("held", 0) or 0)

        if is_wide:
            # robots on the broadcast
            for _, r in rd.get(fi, pd.DataFrame()).iterrows():
                tid = int(r.get("tracklet", -1))
                team, conf, _meth = idmap.get(tid, (-1, 0.0, "none"))
                col = COL.get(r["alliance"], (200, 200, 200))
                p1 = (int(r["x1"] * sc), int(r["y1"] * sc))
                p2 = (int(r["x2"] * sc), int(r["y2"] * sc))
                if conf < LOW_CONF or team < 0:
                    _dashed_rect(left, p1, p2, ORANGE, 2)
                else:
                    cv2.rectangle(left, p1, p2, col, 2)
                lab = (f"{team}" if team >= 0 else "?") + f" {conf * 100:.0f}%"
                if team in held_by_team:
                    lab += f" [{held_by_team[team]}]"
                _text(left, lab, (p1[0], max(12, p1[1] - 5)), 0.5, col if conf >= LOW_CONF else ORANGE)
            # balls + trails
            for _, r in bd.get(fi, pd.DataFrame()).iterrows():
                tr = int(r.get("track", -1))
                c = (int((r["x1"] + r["x2"]) / 2 * sc), int((r["y1"] + r["y2"]) / 2 * sc))
                if tr >= 0:
                    trail_ball.setdefault(tr, []).append(c)
                    trail_ball[tr] = trail_ball[tr][-12:]
                    for a, b in zip(trail_ball[tr][:-1], trail_ball[tr][1:]):
                        cv2.line(left, a, b, (0, 255, 255), 1)
                p1 = (int(r["x1"] * sc), int(r["y1"] * sc))
                p2 = (int(r["x2"] * sc), int(r["y2"] * sc))
                cv2.rectangle(left, p1, p2, (0, 255, 255), 1)
                if np.isfinite(r.get("fx", np.nan)):
                    cv2.circle(m, (int(r["fx"] * ms), int(S - r["fy"] * ms)), 4, (0, 255, 255), -1)
            # map robots
            for _, r in pos.get(fi, pd.DataFrame()).iterrows():
                team = int(r["team"])
                c = (int(r["fx"] * ms), int(S - r["fy"] * ms))
                tr = trail_rob.setdefault(team, [])
                tr.append(c)
                del tr[:-45]
                col = COL.get(r["alliance"], (200, 200, 200))
                for a, b in zip(tr[:-1], tr[1:]):
                    cv2.line(m, a, b, col, 1)
                cv2.circle(m, c, 12, col, -1 if r.get("observed", True) else 2)
                _text(m, str(team), (c[0] - 18, c[1] - 16), 0.45)
        else:
            cv2.rectangle(left, (0, 0), (left.shape[1], 44), (0, 0, 160), -1)
            _text(left, "NOT WIDE - no tracking", (14, 31), 0.9, (255, 255, 255), 2)
            trail_rob.clear()
            trail_ball.clear()

        # event flashes
        y = 70
        for e in ev_list:
            if 0 <= t_rel - e["t"] <= FLASH_S:
                col = EV_COL.get(e["type"], (255, 255, 255))
                _text(left, f"{str(e['type']).upper()} team {int(e['team'])}", (14, y), 0.9, col, 2)
                y += 32
                if np.isfinite(e.get("fx", np.nan)):
                    c = (int(e["fx"] * ms), int(S - e["fy"] * ms))
                    cv2.circle(m, c, 20, col, 2)
                    _text(m, str(e["type"]), (c[0] + 22, c[1]), 0.4, col)
        clock = ""
        if len(ov_t):
            i = max(0, np.searchsorted(ov_t, t_rel, "right") - 1)
            cs = ov["clock_s"].iloc[i]
            if np.isfinite(cs):
                clock = f"  clock {int(cs // 60)}:{int(cs % 60):02d}"
        _text(left, f"t={t:6.2f}s f={fi}{clock}", (14, H - 14), 0.6)
        frame = np.hstack([left, m])
        if enc is None:
            enc = _Encoder(rev / "review.mp4", frame.shape[1], frame.shape[0], fps)
        enc.write(frame)
        n += 1
    if enc is not None:
        enc.close()
    _plots(tb, rev, game_cfg, fps)
    return rev / "review.mp4"


def _plots(tb, rev, game_cfg, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = tb.get("robot_positions", pd.DataFrame())
    ev = tb.get("events", pd.DataFrame())
    ident = tb.get("identity", pd.DataFrame())
    trk = tb.get("tracklets", pd.DataFrame())
    fr = tb.get("frames", pd.DataFrame())
    teams = sorted(pos["team"].unique()) if len(pos) else []

    # heatmaps
    k = max(1, len(teams))
    fig, axs = plt.subplots(1, k, figsize=(4 * k, 4), squeeze=False)
    for ax, team in zip(axs[0], teams or [None]):
        if team is not None:
            d = pos[pos["team"] == team]
            ax.hist2d(d["fx"], d["fy"], bins=36, range=[[0, FIELD], [0, FIELD]], cmap="inferno")
            ax.set_title(f"team {team}")
        ax.set_xlim(0, FIELD)
        ax.set_ylim(0, FIELD)
        ax.set_aspect("equal")
        for g in (game_cfg.get("goals") or {}).values():
            ax.plot(g["x"], g["y"], "c^")
    fig.tight_layout()
    fig.savefig(rev / "field_heatmaps.png", dpi=90)
    plt.close(fig)

    # timeline
    fig, ax = plt.subplots(figsize=(11, 1 + 0.6 * max(1, len(teams))))
    if len(fr) and "is_wide" in fr:
        nw = ~fr["is_wide"].astype(bool).to_numpy()
        t = fr["t"].to_numpy()
        i = 0
        while i < len(nw):
            if nw[i]:
                j = i
                while j + 1 < len(nw) and nw[j + 1]:
                    j += 1
                ax.axvspan(t[i], t[j] + 1 / fps, color="gray", alpha=0.3)
                i = j + 1
            else:
                i += 1
    mk = {"intake": "v", "shot": "^", "make": "o", "miss": "x", "volley": "s", "intake_cancelled": "."}
    for yi, team in enumerate(teams):
        if len(ev):
            for ty, g in ev[ev["team"] == team].groupby("type"):
                ax.scatter(g["t"], [yi] * len(g), marker=mk.get(ty, "o"), label=ty, s=30)
    ax.set_yticks(range(len(teams)))
    ax.set_yticklabels([str(t) for t in teams])
    ax.set_xlabel("match time (s); gray = non-wide / camera cut")
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    if uniq:
        ax.legend(uniq.values(), uniq.keys(), ncol=6, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(rev / "timeline.png", dpi=90)
    plt.close(fig)

    # identity
    fig, ax = plt.subplots(figsize=(11, 1 + 0.6 * max(1, len(teams))))
    if len(ident) and len(trk):
        m = ident.merge(trk[["tracklet", "start_frame", "end_frame"]], on="tracklet")
        yl = {t: i for i, t in enumerate(sorted(m["team"].unique()))}
        cmap = plt.get_cmap("RdYlGn")
        for _, r in m.iterrows():
            y = yl[r["team"]]
            ax.barh(y, (r["end_frame"] - r["start_frame"]) / fps, left=r["start_frame"] / fps,
                    color=cmap(float(r["conf"])), edgecolor="k", height=0.7)
        ax.set_yticks(list(yl.values()))
        ax.set_yticklabels([str(t) for t in yl])
    ax.set_xlabel("match time (s); bar colour = identity confidence (red low, green high)")
    fig.tight_layout()
    fig.savefig(rev / "identity.png", dpi=90)
    plt.close(fig)
