"""Unattended batch: process every match with field footage, then refresh Excel and send one Telegram message.

python -m pipeline.overnight [--jobs 2] [--ocr-every 3] [--force] [--dry] [--no-excel] [--only Q05 Q06]
Double-click: tools/overnight.bat

Per match (in its own worker process, so one crash can't stop the batch):
  read teams from the score bar if match_meta.json has none (ingest.read_teams), detect the score-bar layout
  (bottom/top, majority over the match) and write a config copy with the matching mask_band to
  data/overnight_cfg/<id>.yaml, then pipeline.run_full.run(). Camera config from cameras.csv (B -> cam_B, else A).
Skips matches whose data/matches/<id>_full/export/robot_summary.csv exists (unless --force).
Q01 is excluded (user: frozen camera 0-101 s, then the other camera angle).
Logs: data/overnight.log (summary), data/overnight_logs/<id>.log (full output per match).
Runs at below-normal priority (inherited by all child processes).
"""
import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

EXCLUDE = {"Q01": "frozen camera 0-101 s then the other camera angle (user: don't use)"}
LOG = Path("data/overnight.log")
LOGDIR = Path("data/overnight_logs")
CFGDIR = Path("data/overnight_cfg")
TIMEOUT_S = 2 * 3600
_lock = threading.Lock()


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with _lock, open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def below_normal():
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL_PRIORITY_CLASS


def matches():
    return [r["match_id"] for r in csv.DictReader(open("data/matches/matches.csv")) if r["clip_path"].strip()]


def done(mid):
    return Path(f"data/matches/{mid}_full/export/robot_summary.csv").exists()


def prepare(mid, write=True):
    """Read teams if missing, detect layout, write the config copy. Returns the plan dict."""
    from ingest.read_teams import MASK, read_match
    from pipeline.run_full import CFG, MATCH_S, camera
    p = Path(f"data/matches/{mid}/match_meta.json")
    meta = json.load(open(p))
    r = read_match(mid, meta)
    if write and not any(meta.get("teams", {}).values()):
        meta["teams"] = r["teams"]
        json.dump(meta, open(p, "w"), indent=1)
    cam = camera(mid)
    bc = yaml.safe_load(open(CFG[cam]))
    bc["mask_band"] = MASK[r["layout"]]
    if r["layout"] == "top":   # score-bar boxes measured on Q08 (tools/dbg/top_overlay.jpg)
        bc["overlay"] = {"clock": [865, 95, 195, 160], "red_score": [680, 140, 150, 110], "blue_score": [1110, 140, 130, 110],
                         "red_hive": [240, 148, 60, 55], "blue_hive": [1605, 148, 60, 55]}
    CFGDIR.mkdir(parents=True, exist_ok=True)
    cfg = CFGDIR / f"{mid}.yaml"
    if write:
        yaml.safe_dump(bc, open(cfg, "w"), sort_keys=False)
    s0 = max(0.0, meta.get("match_start_in_clip_s", 5.0) - 0.5)
    teams = meta["teams"] if any(meta.get("teams", {}).values()) else r["teams"]
    return {"match": mid, "camera": cam, "base_cfg": CFG[cam], "layout": r["layout"], "layout_votes": r["layout_votes"],
            "teams": teams, "window": [round(s0, 1), round(s0 + MATCH_S + 1, 1)], "cfg": str(cfg)}


def worker(mid):
    from pipeline.run_full import run
    plan = prepare(mid)
    print("PLAN", json.dumps(plan), flush=True)
    if not all(len(plan["teams"].get(s, [])) == 2 for s in ("red", "blue")):
        print(f"WARNING {mid}: teams incomplete {plan['teams']}", flush=True)
    run(mid, cfg=plan["cfg"])


def launch(mid, ocr_every):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = dict(__import__("os").environ, SCOUT_OCR_EVERY=str(ocr_every), PYTHONUNBUFFERED="1")
    log(f"{mid}: start")
    try:
        with open(LOGDIR / f"{mid}.log", "w", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, "-m", "pipeline.overnight", "--worker", mid], stdout=f,
                                stderr=subprocess.STDOUT, env=env, timeout=TIMEOUT_S).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    except Exception as e:  # noqa: BLE001
        rc = repr(e)
    dt = time.time() - t0
    ok = rc == 0 and done(mid)
    log(f"{mid}: {'OK' if ok else 'FAILED rc=' + str(rc) + ' (see ' + str(LOGDIR / (mid + '.log')) + ')'} in {dt / 60:.1f} min")
    return mid, ok, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2, help="matches in parallel")
    ap.add_argument("--ocr-every", type=int, default=3, help="plate OCR every N frames (track.slots default 6)")
    ap.add_argument("--force", action="store_true", help="re-run matches already exported")
    ap.add_argument("--reuse-dets", action="store_true", help="skip detection when robot/ball detections exist (re-track only)")
    ap.add_argument("--dry", action="store_true", help="print the plan only")
    ap.add_argument("--no-excel", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.reuse_dets:
        import os; os.environ["SCOUT_REUSE_DETS"] = "1"
    below_normal()
    if a.worker:
        return worker(a.worker)

    todo, skipped = [], []
    for mid in (a.only or matches()):
        if mid in EXCLUDE:
            skipped.append(f"{mid} (excluded: {EXCLUDE[mid]})")
        elif done(mid) and not a.force:
            skipped.append(f"{mid} (already done)")
        else:
            todo.append(mid)
    if a.dry:
        for mid in todo:
            p = prepare(mid, write=False)
            print(f"{mid}  camera {p['camera']} ({p['base_cfg']})  layout {p['layout']} {p['layout_votes']}  "
                  f"teams red {p['teams']['red']} blue {p['teams']['blue']}  window {p['window'][0]}-{p['window'][1]} s")
        print("skip:", "; ".join(skipped) or "none")
        print(f"{len(todo)} matches, jobs={a.jobs}, OCR every {a.ocr_every} frames")
        return

    t0 = time.time()
    log(f"=== overnight start: {len(todo)} matches {todo}, jobs={a.jobs}, ocr_every={a.ocr_every}")
    for s in skipped:
        log(f"skip {s}")
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        res = list(ex.map(lambda m: launch(m, a.ocr_every), todo))
    ok = [m for m, k, _ in res if k]
    bad = [m for m, k, _ in res if not k]
    if not a.no_excel and ok:
        try:
            from pipeline.run_full import excel
            excel()
            log("excel refreshed")
        except Exception as e:  # noqa: BLE001
            log(f"excel FAILED: {e!r}")
    total = (time.time() - t0) / 60
    msg = (f"Overnight scouting run finished in {total:.0f} min. Done {len(ok)}/{len(todo)}: {' '.join(ok) or '-'}."
           + (f" FAILED: {' '.join(bad)} (logs in data/overnight_logs)." if bad else "")
           + f" Skipped {len(skipped)}.")
    log(msg)
    if not a.no_notify:
        subprocess.run([sys.executable, "tools/notify.py", msg], check=False)


if __name__ == "__main__":
    sys.exit(main())
