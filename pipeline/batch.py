"""Batch runner: every match in data/matches/matches.csv through run_match + review render.

    .venv/Scripts/python -m pipeline.batch [--limit N] [--low-priority] [--csv path] [--force]

matches.csv columns: match_id, clip_path, vod_start_s, red1, red2, blue1, blue2, red_score, blue_score
Matches whose data/matches/<id>/perf.json exists are skipped. Logs to data/batch.log.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATCH_DIR = ROOT / "data" / "matches"
LOG_PATH = ROOT / "data" / "batch.log"


def set_low_priority() -> bool:
    """Lower this process's priority below normal. Returns True on success."""
    try:
        if sys.platform == "win32":
            import ctypes
            BELOW_NORMAL = 0x00004000
            h = ctypes.windll.kernel32.GetCurrentProcess()
            return bool(ctypes.windll.kernel32.SetPriorityClass(h, BELOW_NORMAL))
        import os
        os.nice(10)
        return True
    except Exception:
        return False


def notify(msg: str) -> None:
    try:
        py = ROOT / ".venv" / "Scripts" / "python"
        exe = str(py) if py.exists() or py.with_suffix(".exe").exists() else sys.executable
        subprocess.run([exe, str(ROOT / "tools" / "notify.py"), msg], timeout=60, check=False)
    except Exception as e:  # never fail the batch because of notifications
        logging.warning("notify failed: %s", e)


def load_matches(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["match_id"] = df["match_id"].astype(str)
    return df


def is_done(match_id: str, match_dir: Path = MATCH_DIR) -> bool:
    return (Path(match_dir) / match_id / "perf.json").exists()


def pending(df: pd.DataFrame, match_dir: Path = MATCH_DIR, force=False, limit=None) -> list[dict]:
    rows = [r for r in df.to_dict("records") if force or not is_done(r["match_id"], match_dir)]
    return rows[:limit] if limit else rows


def match_meta(row: dict) -> dict:
    def _i(k):
        v = row.get(k)
        return int(v) if pd.notna(v) else -1
    meta = {"match_id": row["match_id"], "vod": str(row["clip_path"]),
            "vod_start_s": float(row.get("vod_start_s") or 0.0),
            "teams": {"red": [_i("red1"), _i("red2")], "blue": [_i("blue1"), _i("blue2")]}}
    if pd.notna(row.get("red_score")) and pd.notna(row.get("blue_score")):
        meta["official_score"] = {"red": float(row["red_score"]), "blue": float(row["blue_score"])}
    return meta


def process_one(row: dict, game_cfg, broadcast_cfg, weights, opts, match_dir: Path = MATCH_DIR):
    from pipeline.run_match import run_match
    from review_ui.render import render_review
    from review_ui.summary import write_summary
    out = Path(match_dir) / row["match_id"]
    out.mkdir(parents=True, exist_ok=True)
    meta = match_meta(row)
    (out / "match_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    run_match(row["clip_path"], out, game_cfg, broadcast_cfg, meta, weights, opts)
    render_review(row["clip_path"], out, game_cfg, broadcast_cfg)
    write_summary(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(MATCH_DIR / "matches.csv"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--low-priority", action="store_true",
                    help="below-normal process priority and smaller GPU batch")
    ap.add_argument("--force", action="store_true", help="rerun matches that already have perf.json")
    ap.add_argument("--game", default=str(ROOT / "configs" / "biobuzz.yaml"))
    ap.add_argument("--broadcast", default=str(ROOT / "configs" / "broadcast_aus_nats.yaml"))
    ap.add_argument("--weights", default=str(ROOT / "models" / "scout_det.pt"))
    a = ap.parse_args(argv)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()])
    opts = {}
    if a.low_priority:
        logging.info("low priority: %s", set_low_priority())
        opts.update(batch=2)

    import yaml
    game = yaml.safe_load(open(a.game, encoding="utf-8")) or {}
    bcast = yaml.safe_load(open(a.broadcast, encoding="utf-8")) or {}
    todo = pending(load_matches(a.csv), force=a.force, limit=a.limit)
    logging.info("%d match(es) to process", len(todo))
    ok, t0 = 0, time.time()
    for i, row in enumerate(todo, 1):
        mid = row["match_id"]
        logging.info("[%d/%d] %s start", i, len(todo), mid)
        try:
            process_one(row, game, bcast, a.weights, opts)
            ok += 1
            logging.info("%s done", mid)
        except Exception as e:
            logging.error("%s FAILED: %s\n%s", mid, e, traceback.format_exc())
            notify(f"Batch FAILED on {mid}: {type(e).__name__}: {str(e)[:150]}. {ok}/{len(todo)} done.")
            return 1
    notify(f"Batch finished: {ok}/{len(todo)} matches in {(time.time() - t0) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
