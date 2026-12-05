"""Process whole matches (auto included) with the right camera calibration, then refresh the stats.

Raw data (the source of truth) lands in data/matches/<id>_full/ (parquet + export/*.csv) and the
event-wide tables in data/scouting/all_*.csv. The Excel workbook is only a view of those.

python -m pipeline.run_full Q03 Q04 [--render] [--excel]
Camera per match: data/matches/cameras.csv (A -> configs/broadcast_aus_nats_s1_main.yaml, B -> configs/cam_B.yaml).
Two cameras alternate (user, 2026-12-06): anything not B is A.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

CFG = {"A": "configs/broadcast_aus_nats_s1_main.yaml", "B": "configs/cam_B.yaml"}
MATCH_S = 158.0


def camera(mid):
    for r in csv.DictReader(open("data/matches/cameras.csv")):
        if r["match"] == mid:
            return "B" if r["camera"] == "B" else "A"
    return "A"


def run(mid, render=False, cfg=None):
    """cfg: optional broadcast config path overriding the camera's (pipeline.overnight passes a layout-specific copy)."""
    meta_p = Path(f"data/matches/{mid}/match_meta.json")
    meta = json.load(open(meta_p))
    if not any(meta.get("teams", {}).values()):
        raise SystemExit(f"{mid}: teams missing in {meta_p}")
    out = Path(f"data/matches/{mid}_full"); out.mkdir(parents=True, exist_ok=True)
    shutil.copy(meta_p, out / "match_meta.json")
    start = max(0.0, meta.get("match_start_in_clip_s", 5.0) - 0.5)
    cfg = cfg or CFG[camera(mid)]
    py = sys.executable
    t0 = time.time()
    common = ["--video", f"videos/matches/{mid}.mp4", "--broadcast", cfg, "--start", f"{start}", "--duration", f"{MATCH_S + 1}"]
    import os
    if os.environ.get("SCOUT_REUSE_DETS") and (out / "robot_dets.parquet").exists() and (out / "ball_dets.parquet").exists():
        print(f"{mid}: reusing detections", flush=True)   # tracking/identity/shots re-run only
    else:
        subprocess.run([py, "-m", "pipeline.quick_preview", "--out", str(out), "--meta", str(out / "match_meta.json"),
                        "--no-render", *common], check=True)
    subprocess.run([py, "-m", "track.slots", "--run", str(out), *common] + ([] if render else ["--no-render"]), check=True)
    print(f"{mid}: camera {camera(mid)} done in {time.time() - t0:.0f}s", flush=True)


def excel():
    """Refresh the stats copy of the user's workbook, then merge the tabs into their OneDrive workbook via Excel."""
    from reports.competition_sheet import update_workbook
    from reports.autos_sheet import update_autos
    p = str(Path.home() / "OneDrive - Barker College" / "Scouting data - auto stats.xlsx")
    update_workbook(p); update_autos(p)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tools/excel_merge_tabs.ps1"], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--excel", action="store_true", help="copy the tabs into the user's OneDrive workbook via Excel")
    a = ap.parse_args()
    for m in a.matches:
        run(m, a.render)
    if a.excel:
        excel()

if __name__ == "__main__":
    main()
