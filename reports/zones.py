"""Per-team shooting zone: where on the field a team scores from, all matches combined.

Blue shots are mirrored (x -> 144 - x) onto the red half so every match combines; the goal is red's
(132, 132) (configs/biobuzz.yaml). Zone = convex hull of the makes after trimming the farthest 10% from
the median position (robust to tracking outliers). Makes only; teams with < MIN_MAKES makes get no zone.

    python -m reports.zones [--scouting-dir data/scouting]   # writes data/scouting/zones/<team>.png + zones.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FIELD = 144.0
GOAL = (132.0, 132.0)
MIN_MAKES = 5
TRIM = 0.90   # keep the closest 90% of makes to the median


def mirror(df):
    """Return Nx2 float array of positions with blue reflected onto red's side."""
    x = df.shooter_x_in.astype(float).to_numpy(); y = df.shooter_y_in.astype(float).to_numpy()
    blue = (df.alliance.astype(str).str.lower() == "blue").to_numpy()
    return np.c_[np.where(blue, FIELD - x, x), y]


def zone_stats(pts):
    """pts: Nx2 mirrored make positions -> dict(area, cx, cy, mean_dist, max_dist, centroid_dist, n, hull) or None."""
    pts = np.asarray(pts, float)
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) < MIN_MAKES:
        return None
    med = np.median(pts, axis=0)
    d = np.hypot(*(pts - med).T)
    keep = pts[d <= np.quantile(d, TRIM)]
    if len(keep) < 3:
        return None
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(keep)
    except Exception:   # collinear / identical points
        return None
    gd = np.hypot(keep[:, 0] - GOAL[0], keep[:, 1] - GOAL[1])
    c = keep.mean(axis=0)
    return dict(area=float(h.volume), cx=float(c[0]), cy=float(c[1]), mean_dist=float(gd.mean()), max_dist=float(gd.max()),
                centroid_dist=float(np.hypot(c[0] - GOAL[0], c[1] - GOAL[1])), n=int(len(keep)), n_all=int(len(pts)),
                hull=keep[h.vertices])


def team_zones(shots):
    """{team: stats} from an all_shots frame."""
    out = {}
    if shots is None or not len(shots):
        return out
    s = shots[shots.team.astype(str).str.isdigit() & shots.shooter_x_in.notna() & shots.shooter_y_in.notna()]
    s = s[s.alliance.astype(str).str.lower().isin(["red", "blue"])]
    for t, d in s.groupby(s.team.astype(str)):
        mk = d[d.made.astype(str).str.lower() == "true"]
        z = zone_stats(mirror(mk)) if len(mk) else None
        out[t] = dict(z or {}, shots=int(len(d)), makes=int(len(mk)), pts_all=mirror(d), pts_made=mirror(mk) if len(mk) else np.empty((0, 2)),
                      blue_all=(d.alliance.astype(str).str.lower() == "blue").to_numpy(), zone=z)
    return out


def _field(ax):
    ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((0, 0), FIELD, FIELD, fill=False, ec="k", lw=1))
    ax.plot(*GOAL, marker="*", ms=14, color="gold", mec="k", zorder=5)
    ax.set_xlim(-4, FIELD + 4); ax.set_ylim(-4, FIELD + 4); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def render(team, info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    z = info.get("zone")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.3), dpi=100)
    for ax in axs:
        _field(ax)
    ax = axs[0]
    ax.set_title(f"{team}: scoring zone (blue mirrored)", fontsize=8)
    if z:
        ax.add_patch(Polygon(z["hull"], closed=True, fc="tab:green", alpha=0.3, ec="tab:green", lw=1.5))
        ax.plot(z["cx"], z["cy"], "k+", ms=10)
        ax.set_xlabel(f"area {z['area']:.0f} sq in | centroid to goal {z['centroid_dist']:.0f} in | max {z['max_dist']:.0f} in | n={z['n']}", fontsize=6)
    else:
        ax.set_xlabel(f"not enough makes ({info['makes']})", fontsize=6)
    pm = info["pts_made"]
    if len(pm):
        ax.scatter(pm[:, 0], pm[:, 1], s=8, c="tab:green", edgecolors="none")
    ax2 = axs[1]
    ax2.set_title("both sides, no mirroring (red=red, blue=blue)", fontsize=7)
    pa, bl = info["pts_all"], info["blue_all"]
    raw = pa.copy(); raw[bl, 0] = FIELD - raw[bl, 0]   # undo mirror
    ax2.scatter(raw[~bl, 0], raw[~bl, 1], s=8, c="tab:red", edgecolors="none")
    ax2.scatter(raw[bl, 0], raw[bl, 1], s=8, c="tab:blue", edgecolors="none")
    ax2.plot(FIELD - GOAL[0], GOAL[1], marker="*", ms=14, color="gold", mec="k", zorder=5)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def build(shots, out_dir="data/scouting/zones", render_png=True):
    """Compute zones for all teams, render PNGs, return {team: stats incl. 'png'}."""
    zs = team_zones(shots)
    for t, info in zs.items():
        p = Path(out_dir) / f"{t}.png"
        if render_png:
            render(t, info, p)
            info["png"] = str(p)
    return zs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scouting-dir", default="data/scouting")
    a = ap.parse_args()
    sd = Path(a.scouting_dir)
    zs = build(pd.read_csv(sd / "all_shots.csv"), sd / "zones")
    rows = [dict(team=t, **{k: v for k, v in (i["zone"] or {}).items() if k != "hull"}, shots=i["shots"], makes=i["makes"]) for t, i in zs.items()]
    pd.DataFrame(rows).to_csv(sd / "zones" / "zones.csv", index=False)
    print(f"{len(zs)} teams, {sum(1 for i in zs.values() if i['zone'])} with a zone -> {sd / 'zones'}")


if __name__ == "__main__":
    main()
