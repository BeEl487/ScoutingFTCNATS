"""Pass 2: load raw tables, run identity -> positions -> events -> metrics, write derived tables."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from events.events import detect_events
from metrics.metrics import compute_metrics
from metrics.positions import apply_held, build_positions
from track.identity import resolve_identity


def _load(out_dir):
    try:
        from common.store import load_match
        tables = dict(load_match(out_dir))
    except Exception:
        tables = {}
    for name in os.listdir(out_dir) if os.path.isdir(out_dir) else []:
        stem, ext = os.path.splitext(name)
        if ext == ".parquet" and stem not in tables:
            try:
                tables[stem] = pd.read_parquet(os.path.join(out_dir, name))
            except Exception:
                pass
    npy = os.path.join(out_dir, "embeddings.npy")
    if "embeddings" not in tables and os.path.exists(npy):
        try:
            tables["embeddings"] = np.load(npy)
        except Exception:
            pass
    return tables


def _save(df, out_dir, name):
    df.to_parquet(os.path.join(out_dir, name + ".parquet"), index=False)
    df.to_csv(os.path.join(out_dir, name + ".csv"), index=False)


def analyze(out_dir, game_cfg, match_meta, manual_tags=None, gallery=None):
    out_dir = str(out_dir)
    tables = _load(out_dir)
    fps = 30.0
    fr = tables.get("frames")
    if fr is not None and len(fr) > 1 and "t" in fr:
        dt = np.diff(fr.t.values[:200])
        if len(dt) and dt.mean() > 0:
            fps = float(round(1.0 / dt.mean(), 3))
    if isinstance(match_meta, dict) and match_meta.get("fps"):
        fps = float(match_meta["fps"])
    ident = resolve_identity(tables, match_meta, gallery=gallery, manual_tags=manual_tags, fps=fps)
    pos = build_positions(tables, ident, fps)
    ev = detect_events(tables, ident, pos, game_cfg, fps)
    pos = apply_held(pos, ev, game_cfg.get("max_balls_held", 3)) if len(pos) and len(ev) else pos
    teams = {}
    for al, ts in (match_meta or {}).get("teams", {}).items():
        for t in ts:
            teams[int(t)] = al
    met = compute_metrics(pos, ev, game_cfg, fps, frames=fr, teams=teams)
    for name, df in (("identity", ident), ("robot_positions", pos), ("events", ev), ("metrics", met)):
        _save(df, out_dir, name)
    return dict(identity=ident, robot_positions=pos, events=ev, metrics=met)
