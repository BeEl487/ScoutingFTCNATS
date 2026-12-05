"""Per-team markdown pages, rankings index and alliance-pick helper.

    .venv/Scripts/python -m reports.team_pages [--matches data/matches] [--out reports/out]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from reports.aggregate import ROOT, load_all, team_table  # noqa: E402

FIELD = 144.0


def _fmt(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def chart_cycle(mm: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(mm["match_id"].astype(str), mm["cycle_time_mean_s"])
    ax.set_ylabel("mean cycle time (s)"); ax.set_title("Cycle time per match")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def chart_accuracy(mm: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(5, 3))
    acc = mm["makes"] / mm["shots"].replace(0, np.nan)
    ax.plot(range(len(mm)), acc, marker="o")
    ax.set_xticks(range(len(mm))); ax.set_xticklabels(mm["match_id"].astype(str), rotation=45, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy"); ax.set_title("Accuracy trend")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def chart_heatmap(pos: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.hist2d(pos["fx"], pos["fy"], bins=24, range=[[0, FIELD], [0, FIELD]], cmap="magma")
    ax.set_aspect("equal"); ax.set_title("Field position heatmap")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def load_positions(matches_dir, team: int) -> pd.DataFrame:
    parts = []
    for d in Path(matches_dir).iterdir():
        p = d / "robot_positions.parquet"
        if p.exists():
            df = pd.read_parquet(p, columns=["team", "fx", "fy"])
            parts.append(df[df["team"] == team].dropna(subset=["fx", "fy"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _rank(s: pd.Series, ascending=False) -> pd.Series:
    return s.rank(pct=True, ascending=ascending).fillna(0.5)


def partner_fit(teams: pd.DataFrame, team: int, top=5) -> pd.DataFrame:
    """Rank partners for `team` by complementary strengths.

    fit = partner strength (points, accuracy, speed) weighted by where `team` is weak:
    weakness weights come from `team`'s percentile in each dimension (low percentile -> high weight).
    """
    if team not in set(teams["team"]):
        return pd.DataFrame()
    dims = {"est_points_mean": False, "accuracy": False, "cycle_time_mean_s": True,
            "shot_duration_mean_s": True, "est_points_cv": True}
    pct = pd.DataFrame({k: _rank(teams[k], asc) for k, asc in dims.items() if k in teams}, index=teams.index)
    me = pct[teams["team"] == team].iloc[0]
    w = (1.05 - me)  # weak dimension -> bigger weight
    score = (pct * w).sum(axis=1) / w.sum()
    out = teams.assign(fit=score)[teams["team"] != team].sort_values("fit", ascending=False).head(top)
    weakest = me.idxmin()
    out["covers"] = weakest
    return out[["team", "fit", "covers", "est_points_mean", "accuracy", "cycle_time_mean_s"]].reset_index(drop=True)


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def write_team_page(row: pd.Series, mm: pd.DataFrame, pos: pd.DataFrame, teams: pd.DataFrame, out: Path) -> Path:
    t = int(row["team"])
    tdir = out / "teams"; tdir.mkdir(parents=True, exist_ok=True)
    md = [f"# Team {t}\n", f"Matches played: {int(row['matches_played'])}\n",
          "| metric | value |", "|---|---|"]
    for k in ["est_points_mean", "est_points_median", "est_points_cv", "accuracy", "shots", "makes",
              "cycle_time_mean_s", "cycle_time_median_s", "cycle_time_cv",
              "shot_duration_mean_s", "shot_duration_median_s"]:
        if k in row:
            md.append(f"| {k} | {_fmt(float(row[k]))} |")
    mm = mm.sort_values("match_id")
    if len(mm):
        chart_cycle(mm, tdir / f"{t}_cycle.png"); chart_accuracy(mm, tdir / f"{t}_accuracy.png")
        md += ["", f"![cycle]({t}_cycle.png) ![accuracy]({t}_accuracy.png)"]
    if len(pos):
        chart_heatmap(pos, tdir / f"{t}_heat.png")
        md += ["", f"![heatmap]({t}_heat.png)"]
    pf = partner_fit(teams, t)
    md += ["", "## Best alliance partners (complementary)", "", _md_table(pf)]
    p = tdir / f"{t}.md"
    p.write_text("\n".join(md), encoding="utf-8")
    return p


def write_index(teams: pd.DataFrame, out: Path) -> Path:
    cols = [c for c in ["team", "matches_played", "est_points_mean", "accuracy", "cycle_time_mean_s",
                        "shot_duration_mean_s"] if c in teams]
    md = ["# Team rankings (by mean estimated points)\n", _md_table(teams[cols].reset_index(drop=True))]
    md.append("\nTeam pages: " + ", ".join(f"[{t}](teams/{t}.md)" for t in teams["team"]))
    p = out / "index.md"
    p.write_text("\n".join(md), encoding="utf-8")
    return p


def build(matches_dir, out_dir) -> list[Path]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    metrics, events, _ = load_all(matches_dir)
    teams = team_table(metrics, events)
    if teams.empty:
        return []
    paths = [write_index(teams, out)]
    for _, row in teams.iterrows():
        t = int(row["team"])
        paths.append(write_team_page(row, metrics[metrics["team"] == t], load_positions(matches_dir, t), teams, out))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=str(ROOT / "data" / "matches"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "out"))
    a = ap.parse_args(argv)
    print(f"wrote {len(build(a.matches, a.out))} files")


if __name__ == "__main__":
    main()
