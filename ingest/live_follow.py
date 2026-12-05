"""Follow a YouTube livestream: record in rolling segments, detect matches from the clock overlay,
cut each match, run the analysis and notify on Telegram.

Live:
    .venv/Scripts/python -m ingest.live_follow --url https://www.youtube.com/live/<id>
Offline test (an existing VOD plays as a fake live source, optionally with a simulated outage):
    .venv/Scripts/python -m ingest.live_follow --file videos/matches/Q10.mp4 --speed 30 \
        --sim-gap 20:25 --no-analyze --no-notify --live-dir <tmp>/live --match-dir <tmp>/m --meta-dir <tmp>/meta --index-csv ""

Pieces
  recorder   yt-dlp | ffmpeg -f segment (60 s .ts files named seg_YYYYmmdd_HHMMSS.ts = wall clock start).
             Any exit, stall (no file growth for --stall-s) or error -> kill, log, retry with backoff (2 s .. 60 s).
             The recorder never raises; a dropped connection simply shows up as a gap between segments.
  scanner    each finished segment: 1 fps OCR of the match clock (ingest.split_vod helpers) -> clock_readings.csv
  detector   ingest.split_vod.cluster_matches on the last 15 min of readings; a match is complete once the
             recording extends 13 s past the clock's end. Each match is processed once (state.json).
  cutter     concat the covering segments, cut with padding (5 s / 10 s), read "Qualification N" label,
             write videos/matches/<id>.mp4 + data/matches/<id>/match_meta.json (gaps are logged in meta + log).
  analysis   python -m pipeline.overnight --only <id> (one at a time, in a worker thread), then
             tools/notify.py with auto_paths.png and a short review clip.
Gaps: seconds without video are logged to live_follow.log and stored in meta ("live.gaps"). A gap inside the
match window is still cut (the clip is shorter) and flagged in the notification.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ingest import split_vod as sv

SEG_FMT = "seg_%Y%m%d_%H%M%S.ts"
WINDOW_S = 900            # readings kept for clustering
DONE_MARGIN_S = 3.0       # seconds beyond end+PAD_AFTER the recording must reach
LOCK = threading.Lock()
LOG_PATH = Path("videos/live/live_follow.log")


def log(msg: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOCK, open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------------------
# helpers (pure, unit-tested in tests/test_live_follow.py)
# --------------------------------------------------------------------------------------
def seg_name(epoch: float) -> str:
    return time.strftime(SEG_FMT, time.localtime(epoch))


def parse_seg(name: str) -> float | None:
    try:
        return time.mktime(time.strptime(Path(name).name, SEG_FMT))
    except ValueError:
        return None


def find_gaps(segs, tol=2.5):
    """segs: sorted [(start, dur)] -> [(gap_start, gap_len)] for holes longer than tol seconds."""
    out = []
    for (s0, d0), (s1, _) in zip(segs, segs[1:]):
        g = s1 - (s0 + d0)
        if g > tol:
            out.append((s0 + d0, g))
    return out


def covered_time(segs, t0, t1):
    """Seconds of video available inside [t0, t1] (segs: [(start, dur)])."""
    return sum(max(0.0, min(s + d, t1) - max(s, t0)) for s, d in segs)


def next_backoff(b: float, cap=60.0) -> float:
    return min(cap, max(2.0, b * 2))


# --------------------------------------------------------------------------------------
# ffmpeg / probing
# --------------------------------------------------------------------------------------
def probe_duration(path) -> float | None:
    try:
        o = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                            str(path)], capture_output=True, timeout=30)
        return float(o.stdout.decode().strip())
    except Exception:  # noqa: BLE001 - truncated/corrupt segment
        return None


def list_segments(live_dir: Path):
    return sorted(p for p in live_dir.glob("seg_*.ts") if parse_seg(p.name) is not None)


# --------------------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------------------
def _find_ytdlp():
    """yt-dlp: the venv module if installed, else yt-dlp on PATH, else the WinGet copy."""
    import glob, importlib.util, os, shutil
    if importlib.util.find_spec("yt_dlp"):
        return [sys.executable, "-m", "yt_dlp"]
    p = shutil.which("yt-dlp") or next(iter(glob.glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\yt-dlp.yt-dlp_*\yt-dlp.exe"))), None)
    return [p] if p else [sys.executable, "-m", "yt_dlp"]


class Recorder(threading.Thread):
    """yt-dlp | ffmpeg segmenter with retry/backoff. Never raises."""

    def __init__(self, url, live_dir: Path, seg_s=60, stall_s=90, cookies=None, max_hours=None, ytdlp=None):
        super().__init__(daemon=True)
        self.url, self.live_dir, self.seg_s, self.stall_s = url, live_dir, seg_s, stall_s
        self.cookies, self.deadline = cookies, (time.time() + max_hours * 3600 if max_hours else None)
        self.ytdlp = ytdlp or _find_ytdlp()
        self.stop = threading.Event()
        self.procs: list = []

    def _newest_activity(self) -> float:
        segs = list(self.live_dir.glob("seg_*.ts"))
        return max((p.stat().st_mtime for p in segs), default=0.0)

    def _kill(self):
        for p in self.procs:
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass
        self.procs = []

    def run(self):
        backoff, attempt = 0.0, 0
        while not self.stop.is_set() and not (self.deadline and time.time() > self.deadline):
            attempt += 1
            t_start = time.time()
            try:
                y = self.ytdlp + ["-q", "--no-warnings", "-f", "bv*[height<=1080]/best[height<=1080]/best", "-o", "-", self.url]
                if self.cookies:
                    y[len(self.ytdlp):len(self.ytdlp)] = ["--cookies", self.cookies]
                f = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-c", "copy", "-f", "segment",
                     "-segment_time", str(self.seg_s), "-reset_timestamps", "1", "-strftime", "1",
                     str(self.live_dir / SEG_FMT)]
                py = subprocess.Popen(y, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                pf = subprocess.Popen(f, stdin=py.stdout, stderr=subprocess.DEVNULL)
                py.stdout.close()
                self.procs = [py, pf]
                log(f"recorder: attempt {attempt} started")
                last_act = time.time()
                last_seen = self._newest_activity()
                while not self.stop.is_set():
                    time.sleep(2)
                    if py.poll() is not None or pf.poll() is not None:
                        log(f"recorder: process ended (yt-dlp rc={py.poll()}, ffmpeg rc={pf.poll()})")
                        break
                    seen = self._newest_activity()
                    # the newest segment's mtime moves while data flows
                    if seen != last_seen:
                        last_seen, last_act = seen, time.time()
                    elif time.time() - last_act > self.stall_s:
                        log(f"recorder: STALL, no data for {self.stall_s}s; restarting")
                        break
            except Exception as e:  # noqa: BLE001 - must never crash
                log(f"recorder: error {e!r}")
            finally:
                self._kill()
            ran = time.time() - t_start
            backoff = 0.0 if ran > 120 else next_backoff(backoff)
            if self.stop.is_set():
                break
            log(f"recorder: retry in {max(backoff, 2):.0f}s (ran {ran:.0f}s)")
            self.stop.wait(max(backoff, 2))
        log("recorder: stopped")


class FileFeeder(threading.Thread):
    """Plays an existing video as a fake live source: pre-cuts 60 s segments, then 'delivers' them into the
    live dir at 1/speed real time. `sim_gaps` (stream-second ranges) are dropped to mimic an outage; stream time
    continues, so the gap is visible exactly as with a dropped connection."""

    def __init__(self, src, live_dir: Path, work_dir: Path, seg_s=60, speed=1.0, start=0.0, end=None, sim_gaps=(),
                 base_epoch=None):
        super().__init__(daemon=True)
        self.src, self.live_dir, self.work, self.seg_s, self.speed = src, live_dir, work_dir, seg_s, speed
        self.start_s, self.end_s, self.sim_gaps = start, end, list(sim_gaps)
        self.base = base_epoch or (time.time() - 3 * 3600)
        self.finished = threading.Event()

    def run(self):
        try:
            self.work.mkdir(parents=True, exist_ok=True)
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(self.start_s), "-i", str(self.src)]
            if self.end_s:
                cmd += ["-t", str(self.end_s - self.start_s)]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "30", "-sc_threshold", "0",
                    "-force_key_frames", f"expr:gte(t,n_forced*{self.seg_s})", "-c:a", "aac", "-f", "segment",
                    "-segment_time", str(self.seg_s), "-reset_timestamps", "1", str(self.work / "f_%04d.ts")]
            subprocess.run(cmd, check=True)
            t = 0.0
            for p in sorted(self.work.glob("f_*.ts")):
                d = probe_duration(p) or self.seg_s
                dropped = any(a <= t < b or a < t + d <= b or (t <= a and t + d >= b) for a, b in self.sim_gaps)
                if dropped:
                    log(f"feeder: SIMULATED OUTAGE, dropping {p.name} (stream t={t:.0f}-{t + d:.0f}s)")
                else:
                    tmp = self.live_dir / (seg_name(self.base + t) + ".part")
                    tmp.write_bytes(p.read_bytes())
                    tmp.replace(self.live_dir / seg_name(self.base + t))
                    log(f"feeder: delivered {seg_name(self.base + t)} (stream t={t:.0f}s)")
                t += d
                time.sleep(d / self.speed)
        except Exception as e:  # noqa: BLE001
            log(f"feeder: error {e!r}")
        finally:
            self.finished.set()


# --------------------------------------------------------------------------------------
# clock scan of one segment
# --------------------------------------------------------------------------------------
def scan_segment(path: Path, epoch: float, reader, layouts=sv.SCAN_LAYOUTS, gpu=True):
    """1 fps OCR of the clock boxes in one segment. Returns rows (t_abs, layout, text, conf, clock_s)."""
    W, H, n = 190, 90, len(layouts)
    parts, names = [], []
    for k, lay in enumerate(layouts):
        x, y, w, h = sv.CLOCK_BOX[lay]
        parts.append(f"[s{k}]crop={w}:{h}:{x}:{y},scale={W}:{H}[c{k}]")
        names.append(f"[c{k}]")
    vf = (f"fps=1,split={n}" + "".join(f"[s{k}]" for k in range(n)) + ";" + ";".join(parts) + ";" +
          "".join(names) + (f"vstack=inputs={n}," if n > 1 else "") + "format=gray")
    rows: list = []
    for hw in ((["-hwaccel", "cuda"] if gpu else []), []):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *hw, "-i", str(path), "-vf", vf,
               "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        try:
            raw = subprocess.run(cmd, capture_output=True, timeout=300).stdout
        except Exception as e:  # noqa: BLE001
            log(f"scan: ffmpeg failed on {path.name}: {e!r}")
            raw = b""
        if raw or not hw:
            break
    fsize = W * H * n
    for i in range(len(raw) // fsize):
        img = np.frombuffer(raw[i * fsize:(i + 1) * fsize], np.uint8).reshape(H * n, W)
        for k, layout in enumerate(layouts):
            g = img[k * H:(k + 1) * H]
            if sv._is_clock_box(g):
                text, conf = sv._ocr_digits(reader, g)
                rows.append((epoch + i, layout, text, conf, sv.parse_clock_text(text)))
    return rows


# --------------------------------------------------------------------------------------
# follower
# --------------------------------------------------------------------------------------
class Follower:
    def __init__(self, a):
        self.a = a
        self.live = Path(a.live_dir)
        self.match_dir, self.meta_dir = Path(a.match_dir), Path(a.meta_dir)
        self.state_p = Path(a.state) if a.state else self.live / "state.json"
        self.readings_p = self.live / "clock_readings.csv"
        st = json.loads(self.state_p.read_text()) if self.state_p.exists() else {}
        self.scanned: set[str] = set(st.get("scanned", []))
        self.matches: list[dict] = st.get("matches", [])
        self.readings: list[tuple] = []     # (t, layout, conf, clock_s)
        self.segs: dict[str, tuple[float, float]] = {}   # name -> (start, dur)
        self.reader = None
        self.q: queue.Queue = queue.Queue()
        self.worker = threading.Thread(target=self._analysis_loop, daemon=True)
        self.busy = False
        self._load_readings()

    # ---- state
    def save(self):
        tmp = self.state_p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"scanned": sorted(self.scanned), "matches": self.matches}, indent=1))
        tmp.replace(self.state_p)

    def _load_readings(self):
        if self.readings_p.exists():
            for r in csv.DictReader(open(self.readings_p)):
                self.readings.append((float(r["t"]), r["layout"], float(r["conf"]), float(r["clock_s"])))

    def _append_readings(self, rows):
        new = not self.readings_p.exists()
        with open(self.readings_p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["t", "layout", "conf", "clock_s"])
            for t, lay, _txt, conf, c in rows:
                w.writerow([f"{t:.1f}", lay, f"{conf:.3f}", c])

    # ---- segment intake
    def intake(self, final: bool):
        """Scan finished segments. The newest file may still be written by ffmpeg, so it waits unless final."""
        paths = list_segments(self.live)
        for p in (paths if final else paths[:-1]):
            if p.name in self.scanned:
                continue
            ep = parse_seg(p.name)
            d = probe_duration(p)
            if d is None or d < 1:
                if final or time.time() - p.stat().st_mtime > 180:
                    log(f"scan: unreadable segment {p.name}, skipped")
                    self.scanned.add(p.name)
                continue
            if self.segs:   # log gaps against the previous known segment
                prev = max(self.segs.items(), key=lambda kv: kv[1][0])[1]
                if ep > prev[0] and ep - (prev[0] + prev[1]) > 2.5:
                    log(f"GAP of {ep - (prev[0] + prev[1]):.0f}s before {p.name}")
            self.segs[p.name] = (ep, d)
            if self.reader is None:
                self.reader = sv._reader(not self.a.cpu)
            rows = scan_segment(p, ep, self.reader, gpu=not self.a.cpu)
            good = [r for r in rows if r[3] >= 0.5 and not np.isnan(r[4])]
            self.readings += [(t, lay, conf, c) for t, lay, _x, conf, c in good]
            self._append_readings(good)
            self.scanned.add(p.name)
            log(f"scanned {p.name} dur {d:.0f}s: {len(good)} clock readings")
            self.detect(final)
        self.save()

    def _load_segs(self):
        for p in list_segments(self.live):
            if p.name not in self.segs and p.name in self.scanned:
                d = probe_duration(p)
                if d:
                    self.segs[p.name] = (parse_seg(p.name), d)

    # ---- detection
    def detect(self, final=False):
        if not self.segs:
            return
        newest_end = max(s + d for s, d in self.segs.values())
        rd = [(t, c) for t, lay, conf, c in self.readings
              if lay in sv.LAYOUTS and t >= newest_end - WINDOW_S]
        if len(rd) < 30:
            return
        for m in sv.cluster_matches(rd):
            if any(abs(x["start_s"] - m["start_s"]) < 60 for x in self.matches):
                continue
            if not final and newest_end < m["end_s"] + sv.PAD_AFTER_S + DONE_MARGIN_S:
                continue    # match still running / padding not yet recorded
            log(f"match detected: clock start {time.strftime('%H:%M:%S', time.localtime(m['start_s']))} "
                f"({m['span_s']:.0f}s of teleop clock)")
            try:
                self.process_match(m)
            except Exception as e:  # noqa: BLE001 - a bad match must not kill the follower
                log(f"process_match FAILED: {e!r}")

    # ---- cut
    def process_match(self, m):
        segs_all = sorted(self.segs.items(), key=lambda kv: kv[1][0])
        a = m["start_s"] - sv.PAD_BEFORE_S
        b = m["end_s"] + sv.PAD_AFTER_S
        use = [(n, s, d) for n, (s, d) in segs_all if s + d > a and s < b]
        if not use:
            raise RuntimeError("no segments cover the match")
        sd = [(s, d) for _, s, d in use]
        gaps = [g for g in find_gaps(sd)]
        if use[0][1] > a + 2.5:
            gaps.insert(0, (a, use[0][1] - a))
        end_have = use[-1][1] + use[-1][2]
        if end_have < b - 2.5:
            gaps.append((end_have, b - end_have))
        have = covered_time(sd, a, b)
        for gs, gl in gaps:
            log(f"  gap inside match window: {gl:.0f}s at {time.strftime('%H:%M:%S', time.localtime(gs))}")
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(m["start_s"]))
        tmp_id = f"LIVE_{stamp}"
        self.match_dir.mkdir(parents=True, exist_ok=True)
        lst = self.live / f"concat_{stamp}.txt"
        lst.write_text("".join(f"file '{(self.live / n).resolve().as_posix()}'\n" for n, _, _ in use))
        clip_t0 = max(a, use[0][1])
        tmp_clip = self.match_dir / f"{tmp_id}.mp4"
        off = clip_t0 - use[0][1]
        length = min(b, end_have) - clip_t0
        self._encode(lst, off, length, tmp_clip)
        lst.unlink(missing_ok=True)
        # clip time of the clock start, collapsing any gap between clip start and match start
        in_clip = covered_time(sd, clip_t0, m["start_s"])
        layout = self._layout_of(m)
        mid = self._read_label(tmp_clip, in_clip, layout) or tmp_id
        out = self.match_dir / f"{mid}.mp4"
        if mid != tmp_id:
            if out.exists():
                out = self.match_dir / f"{mid}_{stamp}.mp4"
                mid = out.stem
                log(f"  label already used, saving as {mid}")
            tmp_clip.replace(out)
        else:
            out = tmp_clip
        meta = {"match_id": mid, "vod": out.as_posix(), "vod_start_s": 0.0,
                "match_start_in_clip_s": round(in_clip, 3),
                "teams": {"red": [], "blue": []}, "official_score": {"red": None, "blue": None},
                "live": {"wall_start": m["start_s"], "wall_end": m["end_s"], "layout": layout,
                         "gaps": [{"at": round(gs, 1), "len_s": round(gl, 1)} for gs, gl in gaps],
                         "coverage": round(have / max(b - a, 1), 3)}}
        mp = self.meta_dir / mid / "match_meta.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(mp.read_text()) if mp.exists() else {}
        for k in ("teams", "official_score"):      # keep teams/scores filled in by other tools
            if any((old.get(k) or {}).values()):
                meta[k] = old[k]
        old.update(meta)
        mp.write_text(json.dumps(old, indent=1))
        self._update_index(mid, out, b - a, have / max(b - a, 1), gaps)
        rec = {"match_id": mid, "start_s": m["start_s"], "end_s": m["end_s"], "clip": out.as_posix(),
               "gaps": len(gaps), "analysed": False}
        self.matches.append(rec)
        self.save()
        log(f"CUT {mid}: {out} ({length:.0f}s, coverage {have / max(b - a, 1):.0%}, {len(gaps)} gap(s), layout {layout})")
        if self.a.no_analyze:
            return
        self.q.put(rec)

    def _encode(self, lst: Path, off: float, length: float, out: Path):
        base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                "-ss", f"{off:.3f}", "-t", f"{length:.3f}"]
        for enc in (["-c:v", "h264_nvenc", "-cq", "18"], ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"]):
            r = subprocess.run(base + enc + ["-c:a", "aac", str(out)], capture_output=True)
            if r.returncode == 0 and out.exists():
                return
        raise RuntimeError("ffmpeg cut failed: " + r.stderr.decode()[-300:])

    def _layout_of(self, m):
        votes = [lay for t, lay, conf, c in self.readings if m["start_s"] <= t <= m["end_s"] and lay in sv.LAYOUTS]
        return max(set(votes), key=votes.count) if votes else "bottom"

    def _read_label(self, clip: Path, in_clip: float, layout: str):
        try:
            if self.reader is None:
                self.reader = sv._reader(not self.a.cpu)
            votes = []
            for dt in (20, 40, 60, 80):
                img = sv.grab_frame(str(clip), in_clip + dt)
                if img is None:
                    continue
                order = [layout] + [x for x in sv.LAYOUTS if x != layout]
                for lay in order:
                    txt = " ".join(x[1] for x in self.reader.readtext(sv._crop(img, sv.LABEL_BOX[lay])))
                    mid = sv.parse_match_label(txt)
                    if mid:
                        votes.append(mid)
                        break
            return max(set(votes), key=votes.count) if votes else None
        except Exception as e:  # noqa: BLE001
            log(f"  label read failed: {e!r}")
            return None

    def _update_index(self, mid, clip, dur, cov, gaps):
        if not self.a.index_csv:
            return
        p = Path(self.a.index_csv)
        if not p.exists():
            return
        with open(p, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            fields, rows = rd.fieldnames, list(rd)
        rows = [r for r in rows if r.get("match_id") != mid]
        row = {k: "" for k in fields}
        row.update({"match_id": mid, "clip_path": clip.as_posix(), "duration_s": round(dur, 1),
                    "confidence": round(cov, 2), "notes": f"live capture; {len(gaps)} gap(s)"})
        rows.append({k: row.get(k, "") for k in fields})
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(p)

    # ---- analysis + notify
    def _notify(self, msg, file=None):
        cmd = [sys.executable, "tools/notify.py", msg] + (["--file", str(file)] if file else [])
        if self.a.no_notify:
            log("notify (suppressed): " + " ".join(cmd[1:]))
            return
        subprocess.run(cmd, check=False)

    def _analysis_loop(self):
        while True:
            rec = self.q.get()
            if rec is None:
                return
            self.busy = True
            mid, t0 = rec["match_id"], time.time()
            try:
                log(f"analysis start {mid}")
                with open(self.live / f"analysis_{mid}.log", "w", encoding="utf-8") as f:
                    rc = subprocess.run([sys.executable, "-m", "pipeline.overnight", "--only", mid, "--jobs", "1",
                                         "--no-excel", "--no-notify"], stdout=f, stderr=subprocess.STDOUT,
                                        timeout=2 * 3600).returncode
                run_dir = Path(f"data/matches/{mid}_full")
                ok = rc == 0 and (run_dir / "export" / "robot_summary.csv").exists()
                mins = (time.time() - t0) / 60
                gap_note = f" ({rec['gaps']} video gap(s), data may be incomplete)" if rec["gaps"] else ""
                if ok:
                    rec["analysed"] = True
                    log(f"analysis OK {mid} in {mins:.1f} min")
                    self._notify(f"Live: {mid} analysed in {mins:.0f} min{gap_note}. Auto paths attached.",
                                 run_dir / "export" / "auto_paths.png")
                    prev = self._review_clip(mid, rec["clip"])
                    if prev:
                        self._notify(f"Live: {mid} review clip (first 45 s of the match)", prev)
                else:
                    log(f"analysis FAILED {mid} rc={rc}")
                    self._notify(f"Live: {mid} was cut but the analysis FAILED (rc={rc}). Clip: {rec['clip']}")
            except Exception as e:  # noqa: BLE001
                log(f"analysis error {mid}: {e!r}")
            finally:
                self.busy = False
                self.save()

    def _review_clip(self, mid, clip):
        for p in sorted(Path(f"data/matches/{mid}_full").glob("**/*review*.mp4")):
            return p
        try:   # no annotated render exists: a small raw preview of the start of the match
            mp = self.meta_dir / mid / "match_meta.json"
            s0 = json.loads(mp.read_text()).get("match_start_in_clip_s", 5.0)
            out = Path(f"data/matches/{mid}_full") / "live_preview.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(s0), "-i", clip,
                            "-t", "45", "-vf", "scale=960:-2", "-c:v", "libx264", "-crf", "26", "-an", str(out)],
                           check=True, capture_output=True)
            return out
        except Exception as e:  # noqa: BLE001
            log(f"review clip failed: {e!r}")
            return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube live URL")
    src.add_argument("--file", help="fake live source: an existing video")
    ap.add_argument("--seg-s", type=int, default=60)
    ap.add_argument("--stall-s", type=int, default=90, help="restart the recorder after this long without data")
    ap.add_argument("--cookies", help="cookies file for yt-dlp")
    ap.add_argument("--max-hours", type=float, help="stop recording after this long")
    ap.add_argument("--live-dir", default="videos/live")
    ap.add_argument("--match-dir", default="videos/matches")
    ap.add_argument("--meta-dir", default="data/matches")
    ap.add_argument("--index-csv", default="data/matches/matches.csv", help='"" to leave matches.csv alone')
    ap.add_argument("--state", help="state file (default <live-dir>/state.json)")
    ap.add_argument("--no-analyze", action="store_true", help="only record and cut")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="--file: playback speed multiplier")
    ap.add_argument("--start", type=float, default=0.0, help="--file: start second")
    ap.add_argument("--end", type=float, help="--file: end second")
    ap.add_argument("--sim-gap", action="append", default=[], metavar="A:B",
                    help="--file: drop stream seconds A..B to simulate an outage (repeatable)")
    a = ap.parse_args(argv)
    global LOG_PATH
    live = Path(a.live_dir)
    live.mkdir(parents=True, exist_ok=True)
    LOG_PATH = live / "live_follow.log"
    fol = Follower(a)
    fol._load_segs()
    fol.worker.start()
    if a.url:
        src_t = Recorder(a.url, live, a.seg_s, a.stall_s, a.cookies, a.max_hours)
    else:
        gaps = [tuple(float(x) for x in g.split(":")) for g in a.sim_gap]
        src_t = FileFeeder(a.file, live, live / "_feed", a.seg_s, a.speed, a.start, a.end, gaps)
    src_t.start()
    log(f"live_follow started ({'url ' + a.url if a.url else 'file ' + a.file})")
    try:
        while True:
            try:
                ended = (not src_t.is_alive())
                fol.intake(final=ended)
            except Exception as e:  # noqa: BLE001
                log(f"intake error {e!r}")
            if ended:
                break
            time.sleep(3 if a.url else 1)
        while fol.busy or not fol.q.empty():
            time.sleep(5)
    except KeyboardInterrupt:
        log("interrupted")
        if hasattr(src_t, "stop"):
            src_t.stop.set()
    fol.q.put(None)
    fol.worker.join(timeout=5)
    fol.save()
    log(f"done: {len(fol.matches)} match(es) in state")


if __name__ == "__main__":
    main()
