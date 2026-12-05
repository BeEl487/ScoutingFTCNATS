"""One-call Excel refresh for the live follower: aggregate -> official rankings -> stats workbook -> merge into the
user's real workbook (Excel COM) -> text-only Telegram note.

    python -m reports.live_excel_update [--no-merge] [--no-notify] [--stats-xlsx X] [--dst-xlsx Y]

State (which matches are included, last update) lives in data/scouting/excel_state.json.
Never raises from update(): returns a dict with ok/status/matches/last_match.
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OD = Path.home() / "OneDrive - Barker College"
STATS_XLSX = OD / "Scouting data - auto stats.xlsx"
REAL_XLSX = OD / "Scouting data.xlsx"
STATE = ROOT / "data" / "scouting" / "excel_state.json"
BACKUPS = ROOT / "data" / "scouting" / "backups"
MERGE_TABS = ["Top teams", "Overview", "Picks", "Match log", "Rundown", "OPR-DPR", "Competition", "Autos", "Key"]
_lock = threading.Lock()


def match_key(m):
    """Sort key: Q2 < Q10 < SF1 (letters first, then number)."""
    mm = re.match(r"([A-Za-z]*)(\d+)", str(m))
    return (mm.group(1), int(mm.group(2))) if mm else (str(m), 0)


def analysed_matches(sd):
    """Matches present in the aggregated robot summary, in match order."""
    import pandas as pd
    p = Path(sd) / "all_robot_summary.csv"
    if not p.exists():
        return []
    return sorted({str(m) for m in pd.read_csv(p, usecols=["match"]).match.dropna()}, key=match_key)


def summary_text(matches, new, when=None, status="ok"):
    when = when or datetime.now()
    last = matches[-1] if matches else "none"
    msg = f"Excel updated through {last}"
    if new:
        msg += ", new shots from " + (new[0] if len(new) == 1 else f"{new[0]}-{new[-1]}")
    msg += f" ({when:%d %b %H:%M})."
    if status == "locked":
        msg = f"Excel NOT updated: Scouting data.xlsx is open; will retry after the next match. Stats copy is current through {last}."
    elif status != "ok":
        msg = f"Excel update problem ({status}); stats copy may be stale. Last match included: {last}."
    return msg


def load_state():
    try:
        return json.loads(STATE.read_text())
    except Exception:  # noqa: BLE001
        return {"matches": []}


def save_state(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def _log(m):
    print(f"{time.strftime('%H:%M:%S')} excel: {m}", flush=True)


def merge(src, dst, tabs=MERGE_TABS, retries=3, wait_s=60):
    """Run the PowerShell merge; retry when the real workbook is locked. Returns 'ok' | 'locked' | 'error'."""
    for i in range(retries):
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "tools" / "excel_merge_tabs.ps1"),
                            "-Src", str(src), "-Dst", str(dst), "-BackupDir", str(BACKUPS), "-Tabs", ",".join(tabs)],
                           capture_output=True, text=True, cwd=ROOT)
        _log(" | ".join(x for x in r.stdout.splitlines() if x)[:900])
        if r.returncode == 0:
            return "ok"
        if r.returncode != 3:
            return "error"
        if i < retries - 1:
            time.sleep(wait_s)
    return "locked"


def update(merge_real=True, notify=True, stats_xlsx=STATS_XLSX, real_xlsx=REAL_XLSX):
    """Whole refresh. Serialised; never raises."""
    with _lock:
        try:
            return _update(merge_real, notify, Path(stats_xlsx), Path(real_xlsx))
        except Exception as e:  # noqa: BLE001
            _log(f"FAILED {e!r}")
            return {"ok": False, "status": repr(e)}


def _update(merge_real, notify, stats_xlsx, real_xlsx):
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sd = ROOT / "data" / "scouting"
    from reports.match_export import rebuild_event
    rebuild_event()                                        # (a) all_*.csv from every *_full/export (bypasses the old scouting.xlsx append)
    try:                                                   # (b) official rankings + schedule
        from ingest import ftc_events_fetch
        ftc_events_fetch.main(["--no-prior"])
    except Exception as e:  # noqa: BLE001
        _log(f"rankings refresh failed (kept old): {e!r}")
    import pandas as pd
    from reports import competition_sheet as CS, match_rundown as MR, autos_sheet as AS
    try:                                                   # quality / strategy tables used by the sheets
        CS.update_workbook(stats_xlsx, sd)                 # Overview (zones), Picks, Match log, Competition, Top teams, Key
        df, tab, _ = MR.build(sd)
        df.to_csv(sd / "match_rundown.csv", index=False); tab.to_csv(sd / "team_rating.csv", index=False)
        MR.write_tabs(stats_xlsx, df, tab)                 # Rundown + OPR-DPR
        CS.update_workbook(stats_xlsx, sd)                 # again so Top teams sees the fresh OPR/DPR
        MR.write_tabs(stats_xlsx, df, tab)
    except Exception as e:  # noqa: BLE001
        _log(f"workbook build failed: {e!r}")
        raise
    try:
        AS.update_autos(stats_xlsx, sd)                    # last: images are dropped by later openpyxl saves
    except Exception as e:  # noqa: BLE001
        _log(f"autos skipped: {e!r}")
    matches = analysed_matches(sd)
    st = load_state()
    new = [m for m in matches if m not in st.get("matches", [])]
    status = "ok"
    if merge_real:
        status = merge(stats_xlsx, real_xlsx)
    if status == "ok":
        st.update(matches=matches, last_match=matches[-1] if matches else None, updated=datetime.now().isoformat(timespec="seconds"))
        save_state(st)
    msg = summary_text(matches, new, status=status)
    _log(msg)
    if notify:
        subprocess.run([sys.executable, str(ROOT / "tools" / "notify.py"), msg], check=False, cwd=ROOT)
    return {"ok": status == "ok", "status": status, "matches": matches, "new": new, "last_match": matches[-1] if matches else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--stats-xlsx", default=str(STATS_XLSX))
    ap.add_argument("--dst-xlsx", default=str(REAL_XLSX))
    a = ap.parse_args(argv)
    r = update(not a.no_merge, not a.no_notify, a.stats_xlsx, a.dst_xlsx)
    print(r)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
