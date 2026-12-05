"""Split a full FTC livestream VOD into one clip per match.

Stages (each is a subcommand; `all` runs them in order):

  scan      read the on-screen match clock once per second  -> data/schedule/clock_scan.csv
  segment   turn clock readings into match boundaries        -> data/schedule/segments.csv
  label     OCR "Qualification N of 63" for each match       -> data/schedule/segments.csv (match_id)
  schedule  fetch teams/scores from ftcscout (no score OCR)  -> data/schedule/schedule.csv
  cut       cut clips + write per-match meta and matches.csv -> videos/matches, data/matches

Only the clock and the match label are read from the video. Teams and scores come from the
public event schedule (ftcscout.org), so no score/team OCR is needed.

Usage (from repo root):
    .venv/Scripts/python -m ingest.split_vod all --vod "videos/<file>.mp4" --event AUCMP --season 2026
See docs/SPLIT_VOD_GUIDE.md for the full walkthrough.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Broadcast layout (1920x1080). The same graphics package is shown either at the BOTTOM
# or at the TOP of the frame; only a vertical offset differs. Boxes are (x, y, w, h).
# --------------------------------------------------------------------------------------
CLOCK_BOX = {"bottom": (865, 950, 190, 90), "top": (865, 125, 190, 90),
             # "Field 2" matches: broadcast shows a FULL-SCREEN clock graphic, no field video
             "field2": (520, 400, 880, 440)}
LABEL_BOX = {"bottom": (1100, 825, 480, 65), "top": (1100, 0, 480, 65)}
LAYOUTS = ("top", "bottom")          # layouts that show the field
NO_FOOTAGE_LAYOUTS = ("field2",)     # clock only, nothing to cut
SCAN_LAYOUTS = LAYOUTS + NO_FOOTAGE_LAYOUTS

MATCH_LEN_S = 150          # largest clock value shown (2:30)
TRANSITION_S = 8           # 0:08 -> 0:00 countdown between auto and teleop
MATCH_TOTAL_S = MATCH_LEN_S + TRANSITION_S   # 30 auto (2:30->2:00) + 8 transition + 120 teleop
PAD_BEFORE_S = 5.0
PAD_AFTER_S = 10.0

SCAN_CSV = Path("data/schedule/clock_scan.csv")
SEG_CSV = Path("data/schedule/segments.csv")
SCHEDULE_CSV = Path("data/schedule/schedule.csv")
CLIP_DIR = Path("videos/matches")
META_DIR = Path("data/matches")


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_split_vod.py)
# --------------------------------------------------------------------------------------
def parse_clock_text(text: str) -> float:
    """'2:30' -> 150.0. Accepts d:dd, or ddd when the colon was lost. A dropped digit ('1:9' for
    1:29) is rejected rather than guessed. NaN if bad."""
    t = (text or "").strip().replace(".", ":").replace(";", ":")
    m = re.fullmatch(r"(\d):(\d\d)", t) or re.fullmatch(r"(\d)(\d\d)", t)
    if not m:
        return float("nan")
    mins, secs = int(m.group(1)), int(m.group(2))
    if secs >= 60 or mins * 60 + secs > MATCH_LEN_S:
        return float("nan")
    return float(mins * 60 + secs)


def parse_match_label(text: str) -> str | None:
    """'Qualification 12 of 63' -> 'Q12'; 'Semifinal 2-1'/'Final 1' best effort."""
    t = (text or "").lower().replace("|", "l")
    m = re.search(r"qual\w*\s*(\d{1,3})", t)
    if m:
        return f"Q{int(m.group(1)):02d}"
    m = re.search(r"semi\w*\s*(\d)\D{0,10}(\d)", t)
    if m:
        return f"SF{m.group(1)}-{m.group(2)}"
    m = re.search(r"semi\w*\s*(\d)", t)
    if m:
        return f"SF{m.group(1)}-1"
    m = re.search(r"final\w*\s*(\d)", t)
    if m:
        return f"F{m.group(1)}"
    return None


def cluster_matches(readings, tol=4.0, max_gap=45.0, min_span=90.0, min_readings=30):
    """Group (t, clock_s) readings into matches.

    The broadcast clock counts 2:30 -> 2:00 (auto), then 0:08 -> 0:00 (transition), then
    2:00 -> 0:00 (teleop), and shows a static 2:30 / 0:00 before and after. During a countdown, t + clock_s is constant, so one
    countdown = one cluster. Static readings (same value for 3+ samples in a row) are dropped
    first, so idle screens can never form a match. A TELEOP run (2:00 -> 0:00, spans >= min_span)
    defines the match end; the AUTO run before it (2:30 -> 2:00) gives the start.
    Returns dicts: start_s, end_s, n, span_s, first_clock, last_clock, auto_seen, transition_s.
    """
    rd = sorted((float(t), float(c)) for t, c in readings if 0 <= c <= MATCH_LEN_S)
    # drop static stretches (frozen 2:30 / 0:00 / paused clock)
    keep, i = [], 0
    while i < len(rd):
        j = i
        while j + 1 < len(rd) and rd[j + 1][1] == rd[i][1] and rd[j + 1][0] - rd[j][0] <= 2:
            j += 1
        if j - i + 1 < 3:
            keep.extend(rd[i:j + 1])
        i = j + 1
    # keep only readings that agree (same t + clock) with many neighbours: removes OCR misreads
    if keep:
        ts = np.array([k[0] for k in keep])
        es = np.array([k[0] + k[1] for k in keep])
        dense = []
        for i, (t, c) in enumerate(keep):
            lo, hi = np.searchsorted(ts, [t - 150, t + 150])
            if int((np.abs(es[lo:hi] - es[i]) <= 2).sum()) >= 15:
                dense.append((t, c))
        keep = dense
    runs, cur = [], []
    for t, c in keep:
        if cur:
            med = statistics.median(x[0] + x[1] for x in cur)
            if abs(t + c - med) > tol or t - cur[-1][0] > max_gap:
                runs.append(cur)
                cur = []
        cur.append((t, c))
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= 8]

    def e_of(r):
        return statistics.median(t + c for t, c in r)

    teleop = [r for r in runs if len(r) >= min_readings and r[-1][0] - r[0][0] >= min_span
              and max(c for _, c in r) >= 100]
    autos = [r for r in runs if min(c for _, c in r) >= 115 and max(c for _, c in r) >= 135]
    out = []
    for r in teleop:
        end = e_of(r)
        # auto run: clock 2:30 -> 2:00, so t + clock = start + 150; it sits TRANSITION_S before
        # the teleop run's constant (end).
        auto = [a for a in autos if 2 <= end - e_of(a) <= 20]
        if auto:
            e_a = e_of(auto[0])
            start, transition = e_a - MATCH_LEN_S, end - e_a
        else:
            start, transition = end - MATCH_TOTAL_S, float(TRANSITION_S)
        out.append({"start_s": start, "end_s": end, "n": len(r),
                    "span_s": r[-1][0] - r[0][0], "first_clock": r[0][1],
                    "last_clock": r[-1][1], "auto_seen": bool(auto), "transition_s": transition})
    return out


def flag_segment(seg: dict) -> tuple[float, str]:
    """(confidence 0..1, notes) for a segment dict from cluster_matches."""
    notes = []
    conf = 1.0
    if seg["span_s"] < 110:
        notes.append(f"teleop clock seen for only {seg['span_s']:.0f}s of 120")
        conf -= 0.3
    if seg["first_clock"] < 110:
        notes.append(f"teleop start (2:00) not seen, first reading {seg['first_clock']:.0f}s")
        conf -= 0.2
    if seg["last_clock"] > 8:
        notes.append(f"end not seen, last reading {seg['last_clock']:.0f}s: end extrapolated")
        conf -= 0.2
    if not seg.get("auto_seen", True):
        notes.append("auto countdown not seen: start extrapolated")
        conf -= 0.2
    if abs(seg.get("transition_s", TRANSITION_S) - TRANSITION_S) > 3:
        notes.append(f"unusual auto->teleop gap {seg['transition_s']:.0f}s (expected {TRANSITION_S})")
    return max(conf, 0.0), "; ".join(notes)


def clip_window(start_s: float, end_s: float, vod_len_s: float | None = None):
    """Requested clip start and duration including padding, clamped to the VOD."""
    a = max(0.0, start_s - PAD_BEFORE_S)
    b = end_s + PAD_AFTER_S
    if vod_len_s is not None:
        b = min(b, vod_len_s)
    return a, b - a


# --------------------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------------------
def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def vod_duration(vod: str) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", vod])
    return float(out.stdout.decode().strip())


def grab_frame(vod: str, t: float):
    """Decode one full-res BGR frame at VOD time t (seconds)."""
    import cv2
    out = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", vod,
               "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
    return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)


def _crop(img, box):
    x, y, w, h = box
    return img[y:y + h, x:x + w]


def _is_clock_box(gray) -> bool:
    """The match clock is black digits on a white box: mostly white, some dark ink."""
    white = float((gray > 190).mean())
    dark = float((gray < 90).mean())
    return white > 0.45 and 0.03 < dark < 0.45


def _reader(gpu=True):
    import easyocr
    return easyocr.Reader(["en"], gpu=gpu, verbose=False)


def _ocr_digits(reader, gray) -> tuple[str, float]:
    h, w = gray.shape[:2]
    res = reader.recognize(gray, horizontal_list=[[0, w, 0, h]], free_list=[],
                           allowlist="0123456789:", detail=1)
    if not res:
        return "", 0.0
    return res[0][1], float(res[0][2])


# --------------------------------------------------------------------------------------
# Stage 1: scan the clock
# --------------------------------------------------------------------------------------
def scan(vod: str, out_csv: Path = SCAN_CSV, fps: float = 1.0, gpu_decode=True, gpu_ocr=True,
         layouts=LAYOUTS, start: float | None = None, end: float | None = None, append=False):
    """Pipe 1 fps crops of each candidate clock box from ffmpeg and OCR the ones that look like a
    clock. Writes t,layout,text,conf,clock_s. `start`/`end` limit the range (seconds) and
    `append` merges into an existing CSV, so a layout can be added without a full rescan."""
    import pandas as pd
    reader = _reader(gpu_ocr)
    W, H = 190, 90
    parts, names = [], []
    n = len(layouts)
    for k, lay in enumerate(layouts):
        x, y, w, h = CLOCK_BOX[lay]
        parts.append(f"[s{k}]crop={w}:{h}:{x}:{y},scale={W}:{H}[c{k}]")
        names.append(f"[c{k}]")
    split = "".join(f"[s{k}]" for k in range(n))
    vf = (f"fps={fps},split={n}{split};" + ";".join(parts) + ";" + "".join(names) +
          (f"vstack=inputs={n}," if n > 1 else "") + "format=gray")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if gpu_decode:
        cmd += ["-hwaccel", "cuda"]
    if start:
        cmd += ["-ss", f"{start}"]
    cmd += ["-i", vod]
    if end:
        cmd += ["-t", f"{end - (start or 0)}"]
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    fsize = W * H * n
    rows, i = [], 0
    while True:
        buf = p.stdout.read(fsize)
        if len(buf) < fsize:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H * n, W)
        t = (start or 0) + i / fps
        for k, layout in enumerate(layouts):
            g = img[k * H:(k + 1) * H]
            if _is_clock_box(g):
                text, conf = _ocr_digits(reader, g)
                rows.append((t, layout, text, conf, parse_clock_text(text)))
        i += 1
        if i % 600 == 0:
            print(f"  scanned {t / 60:.0f} min, {len(rows)} clock readings", flush=True)
    p.wait()
    df = pd.DataFrame(rows, columns=["t", "layout", "text", "conf", "clock_s"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if append and out_csv.exists():
        old = pd.read_csv(out_csv)
        df = pd.concat([old, df]).drop_duplicates(["t", "layout"]).sort_values("t")
    df.to_csv(out_csv, index=False)
    print(f"scan: {len(df)} readings -> {out_csv}")
    return df


# --------------------------------------------------------------------------------------
# Stage 2: segment
# --------------------------------------------------------------------------------------
def segment(scan_csv: Path = SCAN_CSV, out_csv: Path = SEG_CSV, min_conf=0.5):
    """Find matches per layout (a match is one countdown seen in one layout). Matches seen only in
    a NO_FOOTAGE layout (full-screen Field 2 clock) are kept but marked footage=no."""
    import pandas as pd
    df = pd.read_csv(scan_csv)
    df = df[(df.conf >= min_conf) & df.clock_s.notna()]
    rows = []
    for lay_group, footage in ((LAYOUTS, "yes"), (NO_FOOTAGE_LAYOUTS, "no")):
        d = df[df.layout.isin(lay_group)]
        for s_ in cluster_matches(zip(d.t, d.clock_s)):
            mid_t = s_["start_s"] + 75
            dl = d.iloc[(d.t - mid_t).abs().argsort()[:1]]
            conf, notes = flag_segment(s_)
            if footage == "no":
                notes = (notes + "; " if notes else "") + "Field 2: full-screen clock only, no field video"
            rows.append({"match_id": "", "start_s": round(s_["start_s"], 1),
                         "end_s": round(s_["end_s"], 1), "n_readings": s_["n"],
                         "span_s": round(s_["span_s"], 1), "layout": dl.layout.iloc[0],
                         "footage": footage, "confidence": round(conf, 2), "notes": notes})
    out = pd.DataFrame(rows).sort_values("start_s").reset_index(drop=True)
    out.insert(0, "seq", range(1, len(out) + 1))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"segment: {len(out)} matches ({(out.footage == 'yes').sum()} with field footage) -> {out_csv}")
    return out


# --------------------------------------------------------------------------------------
# Stage 3: match label (Qualification N of 63)
# --------------------------------------------------------------------------------------
def label(vod: str, seg_csv: Path = SEG_CSV, gpu_ocr=True):
    import pandas as pd
    reader = _reader(gpu_ocr)
    seg = pd.read_csv(seg_csv).fillna("")
    for i, r in seg.iterrows():
        votes = []
        for dt in (20, 40, 60, 80):               # clock readable, label always on screen
            img = grab_frame(vod, r.start_s + dt)
            order = LAYOUTS if r.layout not in LAYOUTS else [r.layout] + [x for x in LAYOUTS if x != r.layout]
            for lay in order:
                txt = " ".join(x[1] for x in reader.readtext(_crop(img, LABEL_BOX[lay])))
                mid = parse_match_label(txt)
                if mid:
                    votes.append(mid)
                    break
        if votes:
            mid = max(set(votes), key=votes.count)
            seg.loc[i, "match_id"] = mid
            if votes.count(mid) < len(votes):
                seg.loc[i, "notes"] = (r.notes + "; " if r.notes else "") + f"label votes {votes}"
        else:
            seg.loc[i, "notes"] = (r.notes + "; " if r.notes else "") + "label unreadable"
        print(f"  seq {r.seq}: {seg.loc[i, 'match_id'] or '??'} at {r.start_s:.0f}s", flush=True)
    seg.to_csv(seg_csv, index=False)
    return seg


# --------------------------------------------------------------------------------------
# Stage 4: schedule from ftcscout (teams + official scores)
# --------------------------------------------------------------------------------------
def fetch_schedule(event: str, season: int, out_csv: Path = SCHEDULE_CSV):
    """Teams and official scores from api.ftcscout.org. Columns:
    match_id, red1, red2, blue1, blue2, red_score, blue_score."""
    import pandas as pd
    q = ("query($s:Int!,$c:String!){eventByCode(season:$s,code:$c){matches{tournamentLevel series "
         "matchNum teams{alliance station teamNumber} scores{... on MatchScores2025{"
         "red{totalPoints} blue{totalPoints}}}}}}")
    req = urllib.request.Request(
        "https://api.ftcscout.org/graphql",
        data=json.dumps({"query": q, "variables": {"s": season, "c": event}}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "vod-splitter/1.0"})
    data = json.load(urllib.request.urlopen(req, timeout=120))   # api returns 403 without a UA
    if data.get("errors") or not (data.get("data") or {}).get("eventByCode"):
        raise RuntimeError(f"ftcscout returned no event: {data}")
    rows = []
    for m in data["data"]["eventByCode"]["matches"]:
        lvl = m["tournamentLevel"]
        n = m["matchNum"]
        mid = (f"Q{n:02d}" if lvl == "Quals" else f"SF{m['series']}-{n}" if lvl == "Semis"
               else f"F{n}" if lvl == "Finals" else None)
        if not mid:
            continue
        red = sorted((t for t in m["teams"] if t["alliance"] == "Red"), key=lambda t: t["station"])
        blue = sorted((t for t in m["teams"] if t["alliance"] == "Blue"), key=lambda t: t["station"])
        sc = m.get("scores") or {}
        rows.append({"match_id": mid,
                     **{f"red{i + 1}": t["teamNumber"] for i, t in enumerate(red[:2])},
                     **{f"blue{i + 1}": t["teamNumber"] for i, t in enumerate(blue[:2])},
                     "red_score": (sc.get("red") or {}).get("totalPoints"),
                     "blue_score": (sc.get("blue") or {}).get("totalPoints")})
    df = pd.DataFrame(rows, columns=["match_id", "red1", "red2", "blue1", "blue2",
                                     "red_score", "blue_score"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"schedule: {len(df)} matches -> {out_csv}")
    return df


# --------------------------------------------------------------------------------------
# Stage 5: cut clips + metadata
# --------------------------------------------------------------------------------------
def keyframe_at_or_before(vod: str, t: float) -> float:
    """pts of the last keyframe <= t. `-c copy -ss` starts the clip there."""
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
               "-show_entries", "frame=pts_time", "-of", "csv=p=0",
               "-read_intervals", f"{max(0, t - 30):.2f}%{t + 1:.2f}", vod])
    kfs = [float(x) for x in out.stdout.decode().split() if x.strip()]
    kfs = [k for k in kfs if k <= t + 1e-3]
    return max(kfs) if kfs else t


def cut(vod: str, seg_csv: Path = SEG_CSV, sched_csv: Path = SCHEDULE_CSV,
        clip_dir: Path = CLIP_DIR, meta_dir: Path = META_DIR, reencode=False, force=False):
    import pandas as pd
    seg = pd.read_csv(seg_csv).fillna("")
    sched = pd.read_csv(sched_csv).set_index("match_id") if Path(sched_csv).exists() else None
    vlen = vod_duration(vod)
    clip_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for _, r in seg.iterrows():
        mid = r.match_id or f"UNK{int(r.seq):02d}"
        a, dur = clip_window(r.start_s, r.end_s, vlen)
        if r.get("footage", "yes") == "no":
            index.append({"match_id": mid, "clip_path": "", "vod_start_s": round(a, 3),
                          "vod_end_s": round(a + dur, 3), "duration_s": round(dur, 3),
                          "red1": "", "red2": "", "blue1": "", "blue2": "", "red_score": "",
                          "blue_score": "", "confidence": r.confidence,
                          "notes": r.notes + "; NOT CUT (no field footage)"})
            print(f"  skip {mid}: no field footage", flush=True)
            continue
        out = clip_dir / f"{mid}.mp4"
        if reencode:
            enc = ["-c:v", "h264_nvenc", "-cq", "18", "-c:a", "aac"]
            clip_t0 = a                      # re-encode cuts exactly at the requested time
        else:
            enc = ["-c", "copy"]
            clip_t0 = keyframe_at_or_before(vod, a)   # stream copy snaps back to a keyframe
        if force or not out.exists():
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.3f}",
                 "-i", vod, "-t", f"{dur:.3f}", *enc, "-avoid_negative_ts", "make_zero", str(out)])
        in_clip = r.start_s - clip_t0
        row = sched.loc[mid] if sched is not None and mid in sched.index else None
        teams = {"red": [], "blue": []}
        score = {"red": None, "blue": None}
        if row is not None:
            teams = {"red": [int(row.red1), int(row.red2)], "blue": [int(row.blue1), int(row.blue2)]}
            if not pd.isna(row.red_score):
                score = {"red": int(row.red_score), "blue": int(row.blue_score)}
        notes = r.notes + ("; " if r.notes else "") + ("" if row is not None else "not in schedule")
        d = meta_dir / mid
        d.mkdir(parents=True, exist_ok=True)
        mp = d / "match_meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}   # merge: other agents add fields
        meta.update({"match_id": mid, "vod": clip_dir.as_posix() + f"/{mid}.mp4",
                     "vod_start_s": round(clip_t0, 3), "match_start_in_clip_s": round(in_clip, 3)})
        if teams["red"] or not (meta.get("teams") or {}).get("red"):
            meta["teams"] = teams
        if score["red"] is not None or not (meta.get("official_score") or {}).get("red"):
            meta["official_score"] = score
        mp.write_text(json.dumps(meta, indent=1))
        index.append({"match_id": mid, "clip_path": f"{clip_dir.as_posix()}/{mid}.mp4",
                      "vod_start_s": round(clip_t0, 3), "vod_end_s": round(a + dur, 3),
                      "duration_s": round(a + dur - clip_t0, 3),
                      "red1": teams["red"][0] if teams["red"] else "",
                      "red2": teams["red"][1] if teams["red"] else "",
                      "blue1": teams["blue"][0] if teams["blue"] else "",
                      "blue2": teams["blue"][1] if teams["blue"] else "",
                      "red_score": score["red"], "blue_score": score["blue"],
                      "confidence": r.confidence, "notes": notes})
        print(f"  cut {mid}: {out}", flush=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(index).to_csv(meta_dir / "matches.csv", index=False)
    print(f"cut: {len(index)} clips; index -> {meta_dir / 'matches.csv'}")


# --------------------------------------------------------------------------------------
# Stage 6: verify (visual spot-check sheets)
# --------------------------------------------------------------------------------------
def clip_frame(clip: str, t: float):
    import cv2
    out = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{max(t, 0):.2f}", "-i", clip,
               "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
    return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)


def verify(meta_dir: Path = META_DIR, out_dir: Path = Path("data/schedule/verify"), limit=None):
    """For each clip save one sheet: first frame (should show clock ~2:30) next to the last
    match frame (clock 0:00 + final score). View the PNGs to confirm boundaries."""
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = sorted(meta_dir.glob("*/match_meta.json"))
    metas = metas[:limit] if limit else metas
    for mp in metas:
        m = json.loads(mp.read_text())
        if "match_start_in_clip_s" not in m or not Path(m.get("vod", "")).exists():
            continue                      # not one of our clips (e.g. another agent's folder)
        s0 = m["match_start_in_clip_s"]
        a = clip_frame(m["vod"], s0 + 0.5)                 # clock should read ~2:29/2:30
        b = clip_frame(m["vod"], s0 + MATCH_TOTAL_S - 0.5)   # clock should read ~0:00/0:01
        pre = clip_frame(m["vod"], 0.5)                    # padding: robots at start positions
        post = clip_frame(m["vod"], s0 + MATCH_TOTAL_S + PAD_AFTER_S - 1)
        tiles = []
        for img, cap in ((pre, "clip start"), (a, "match start"), (b, "match end"), (post, "clip end")):
            img = cv2.resize(img, (640, 360))
            cv2.putText(img, f"{m['match_id']} {cap}", (10, 345), 0, 0.8, (0, 255, 255), 2)
            tiles.append(img)
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(out_dir / f"{m['match_id']}.png"), sheet)
    print(f"verify: {len(metas)} sheets -> {out_dir}")


def check_counts(seg_csv: Path = SEG_CSV, sched_csv: Path = SCHEDULE_CSV):
    """Compare found matches with the schedule: gaps in numbering, duplicates, unknown labels."""
    import pandas as pd
    seg = pd.read_csv(seg_csv).fillna("")
    ids = [x for x in seg.match_id if x]
    dup = sorted({x for x in ids if ids.count(x) > 1})
    nums = sorted(int(x[1:]) for x in ids if x.startswith("Q"))
    gaps = [n for n in range(nums[0], nums[-1] + 1) if n not in nums] if nums else []
    print(f"found {len(seg)} matches, {len(ids)} labelled; duplicates: {dup or 'none'}; "
          f"missing numbers inside range: {gaps or 'none'}")
    if Path(sched_csv).exists():
        sched = set(pd.read_csv(sched_csv).match_id)
        print(f"not in schedule: {sorted(set(ids) - sched) or 'none'}")
    low = seg[(seg.confidence.astype(float) < 0.8)]
    for _, r in low.iterrows():
        print(f"  low confidence {r.match_id or r.seq}: {r.notes}")
    return gaps, dup


# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["scan", "segment", "label", "schedule", "cut", "verify",
                                      "check", "all"])
    ap.add_argument("--vod", default="videos/FIRST Tech Challenge National Championship.mp4")
    ap.add_argument("--event", default="AUCMP", help="FTC event code (for the schedule)")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--reencode", action="store_true", help="cut with h264_nvenc instead of -c copy")
    ap.add_argument("--cpu", action="store_true", help="no CUDA (slow)")
    ap.add_argument("--force", action="store_true", help="overwrite existing clips")
    ap.add_argument("--layouts", default=",".join(LAYOUTS), help="scan: layouts to read")
    ap.add_argument("--start", type=float, help="scan: start second")
    ap.add_argument("--end", type=float, help="scan: end second")
    ap.add_argument("--append", action="store_true", help="scan: merge into existing clock_scan.csv")
    a = ap.parse_args(argv)
    stages = (["scan", "segment", "label", "schedule", "check", "cut", "verify"]
              if a.stage == "all" else [a.stage])
    for s in stages:
        if s == "scan":
            scan(a.vod, gpu_decode=not a.cpu, gpu_ocr=not a.cpu, layouts=tuple(a.layouts.split(",")),
                 start=a.start, end=a.end, append=a.append)
        elif s == "segment":
            segment()
        elif s == "label":
            label(a.vod, gpu_ocr=not a.cpu)
        elif s == "schedule":
            try:
                fetch_schedule(a.event, a.season)
            except Exception as e:  # network/API failure should not block cutting
                print(f"schedule: FAILED ({e}); put a schedule.csv in data/schedule/ by hand",
                      file=sys.stderr)
        elif s == "check":
            check_counts()
        elif s == "cut":
            cut(a.vod, reencode=a.reencode, force=a.force)
        elif s == "verify":
            verify()


if __name__ == "__main__":
    main()
