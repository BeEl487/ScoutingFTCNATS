"""Aggregate per-match metrics/events into per-team scouting tables.

    .venv/Scripts/python -m reports.aggregate [--matches data/matches] [--out reports/out]
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _read(p: Path):
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def load_all(matches_dir) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (metrics, events, meta_by_match) with a match_id column added."""
    ms, es, metas = [], [], {}
    for d in sorted(Path(matches_dir).iterdir()):
        if not d.is_dir():
            continue
        m, e = _read(d / "metrics.parquet"), _read(d / "events.parquet")
        if m.empty and e.empty:
            continue
        if (d / "match_meta.json").exists():
            metas[d.name] = json.load(open(d / "match_meta.json", encoding="utf-8"))
        if not m.empty:
            ms.append(m.assign(match_id=d.name))
        if not e.empty:
            es.append(e.assign(match_id=d.name))
    return (pd.concat(ms, ignore_index=True) if ms else pd.DataFrame(),
            pd.concat(es, ignore_index=True) if es else pd.DataFrame(), metas)


def _cv(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.std(ddof=0) / x.mean()) if len(x) > 1 and x.mean() else np.nan


def team_table(metrics: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per team: means/medians/consistency across matches."""
    if metrics.empty:
        return pd.DataFrame()
    metrics = metrics[metrics["team"] >= 0]
    rows = []
    for team, g in metrics.groupby("team"):
        shots, makes = g["shots"].sum(), g["makes"].sum()
        per_match_acc = (g["makes"] / g["shots"].replace(0, np.nan))
        r = dict(team=int(team), matches_played=g["match_id"].nunique(),
                 intakes=int(g["intakes"].sum()), shots=int(shots), makes=int(makes),
                 accuracy=float(makes / shots) if shots else np.nan,
                 accuracy_cv=_cv(per_match_acc),
                 est_points_mean=float(g["est_points"].mean()),
                 est_points_median=float(g["est_points"].median()),
                 est_points_cv=_cv(g["est_points"]),
                 cycle_time_mean_s=float(g["cycle_time_mean_s"].mean()),
                 cycle_time_median_s=float(g["cycle_time_med_s"].median()),
                 cycle_time_cv=_cv(g["cycle_time_mean_s"]),
                 coverage_mean=float(g["coverage_frac"].mean()) if "coverage_frac" in g else np.nan)
        if not events.empty:
            sh = events[(events["team"] == team) & (events["type"] == "shot")]["value"].dropna()
            r.update(shot_duration_mean_s=float(sh.mean()) if len(sh) else np.nan,
                     shot_duration_median_s=float(sh.median()) if len(sh) else np.nan,
                     shot_duration_cv=_cv(sh))
        else:
            r.update(shot_duration_mean_s=np.nan, shot_duration_median_s=np.nan, shot_duration_cv=np.nan)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("est_points_mean", ascending=False).reset_index(drop=True)


def validate(metrics: pd.DataFrame, metas: dict) -> pd.DataFrame:
    """Estimated alliance points vs official scores per match and alliance."""
    rows = []
    for mid, g in metrics.groupby("match_id"):
        off = (metas.get(mid) or {}).get("official_score") or {}
        for al, gg in g.groupby("alliance"):
            est = float(gg["est_points"].sum())
            o = off.get(al)
            rows.append(dict(match_id=mid, alliance=al, est=est,
                             official=float(o) if o is not None else np.nan,
                             diff=est - float(o) if o is not None else np.nan))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["ratio"] = df["est"] / df["official"].replace(0, np.nan)
    return df


def export(teams: pd.DataFrame, val: pd.DataFrame, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "teams.csv"}
    teams.to_csv(paths["csv"], index=False)
    if not val.empty:
        val.to_csv(out / "validation.csv", index=False)
    try:
        import openpyxl  # noqa: F401
        with pd.ExcelWriter(out / "teams.xlsx", engine="openpyxl") as xw:
            teams.to_excel(xw, "teams", index=False)
            val.to_excel(xw, "validation", index=False)
        paths["xlsx"] = out / "teams.xlsx"
    except ImportError:
        warnings.warn("openpyxl not installed; skipping Excel export (teams.csv written)")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=str(ROOT / "data" / "matches"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "out"))
    a = ap.parse_args(argv)
    metrics, events, metas = load_all(a.matches)
    teams = team_table(metrics, events)
    val = validate(metrics, metas) if not metrics.empty else pd.DataFrame()
    print(export(teams, val, a.out))
    if not val.empty and val["diff"].notna().any():
        print("validation MAE: %.1f pts" % val["diff"].abs().mean())


if __name__ == "__main__":
    main()
