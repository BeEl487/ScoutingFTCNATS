"""Autos tab: per-team unique autonomous paths (clustered), drawn on the BioBuzz field, in the scouting workbook.

update_autos(xlsx_path, scouting_dir) reads data/scouting/all_robot_track.csv + all_shots.csv, builds one auto path
per (match, team), clusters each team's paths, renders one PNG per cluster to <scouting_dir>/autos/<team>_auto<k>.png
and (re)writes only the "Autos" sheet. The manual "Notes" column is kept across updates, keyed by team.

CLI: python -m reports.autos_sheet [--xlsx PATH] [--scouting-dir DIR]

Caveat: openpyxl drops images in sheets it re-saves, so anything that re-saves the workbook after this (e.g.
reports.competition_sheet) strips the Autos pictures until this runs again; match_export calls it last.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELD_PNG = ROOT / "assets" / "biobuzz_field.png"
SHEET = "Autos"
MAX_SHOWN = 4
N_RESAMPLE = 50
CLUSTER_DIST_IN = 18.0
JUMP_IN = 20.0
MIN_AUTO_S = 3.0
IMG_PX = 180          # size of the image in the cell
RENDER_PX = 360


def default_xlsx(scouting_dir="data/scouting") -> Path:
    d = Path(scouting_dir)
    p = d / "Scouting data.xlsx"
    return p if p.exists() else d / "scouting.xlsx"


def _auto_points():
    """Per-ball auto points from configs/biobuzz.yaml, or None if not defined."""
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "configs" / "biobuzz.yaml").read_text())
        v = (cfg.get("points") or {}).get("ball_auto")
        return float(v) if v is not None else None
    except Exception:
        return None


# ---------------------------------------------------------------- paths
def extract_paths(track: pd.DataFrame) -> dict:
    """{(match, team): {"xy": (N,2) array, "t": (N,) match_t}} for auto periods with >= MIN_AUTO_S of data."""
    out = {}
    a = track[track["period"] == "auto"].dropna(subset=["field_x_in", "field_y_in"])
    for (m, team), g in a.groupby(["match", "team"]):
        g = g.sort_values("frame" if "frame" in g else "match_t")
        t = g["match_t"].to_numpy(float)
        if len(t) < 2 or t[-1] - t[0] < MIN_AUTO_S:
            continue
        dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 30
        win = max(3, int(round(0.5 / max(dt, 1e-3))) | 1)
        xy = g[["field_x_in", "field_y_in"]].to_numpy(float)
        sm = pd.DataFrame(xy).rolling(win, center=True, min_periods=1).median().to_numpy()
        # drop jumps > JUMP_IN from the last kept point
        keep = [0]
        for i in range(1, len(sm)):
            if np.hypot(*(sm[i] - sm[keep[-1]])) <= JUMP_IN:
                keep.append(i)
        sm, tk = sm[keep], t[keep]
        if tk[-1] - tk[0] < MIN_AUTO_S:
            continue
        out[(str(m), int(team))] = {"xy": np.clip(sm, 0, 144), "t": tk}
    return out


def arc_length(xy) -> float:
    return float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0


def resample(xy, n=N_RESAMPLE):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    if d[-1] < 1e-6:
        return np.repeat(xy[:1], n, axis=0)
    s = np.linspace(0, d[-1], n)
    return np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])]


def path_distance(a, b) -> float:
    """Mean point-to-point distance between arc-length resampled paths + start-position distance (direction matters)."""
    ra, rb = resample(a), resample(b)
    return float(np.hypot(*(ra - rb).T).mean() + np.hypot(*(a[0] - b[0])))


def cluster_team(paths: list) -> list:
    """Greedy clustering. paths: list of (match, xy). Returns clusters [{"rep": idx, "members": [idx...]}],
    most frequent first. Representative = first member (re-chosen as medoid at the end)."""
    clusters = []
    for i, (_, xy) in enumerate(paths):
        best, bd = None, None
        for c in clusters:
            d = path_distance(xy, paths[c["rep"]][1])
            if d < CLUSTER_DIST_IN and (bd is None or d < bd):
                best, bd = c, d
        if best is None:
            clusters.append({"rep": i, "members": [i]})
        else:
            best["members"].append(i)
    for c in clusters:   # medoid as representative
        if len(c["members"]) > 2:
            mem = c["members"]
            c["rep"] = min(mem, key=lambda k: sum(path_distance(paths[k][1], paths[j][1]) for j in mem))
    clusters.sort(key=lambda c: (-len(c["members"]), c["members"][0]))
    return clusters


# ---------------------------------------------------------------- description
def _zone(x, y) -> str:
    lr = "left" if x < 48 else ("right" if x > 96 else "centre")
    nf = "near" if y < 48 else ("far" if y > 96 else "mid")
    return "centre" if (lr, nf) == ("centre", "mid") else f"{nf}-{lr}"


def _route(xy) -> str:
    """Coarse route: sequence of distinct zones visited after the start (max 3)."""
    zs = []
    for x, y in resample(xy, 20):
        z = _zone(x, y)
        if not zs or zs[-1] != z:
            zs.append(z)
    rest = zs[1:]
    if not rest:
        return "stays in place"
    pretty = {"centre": "centre", "mid-left": "left side", "mid-right": "right side"}
    names = [pretty.get(z, z.replace("-", " ")) for z in (rest[-3:] if len(rest) > 3 else rest)]
    return "drives to " + ", then ".join(names)


def describe(cluster, paths, shots_by_key, n_team, pts_per_ball) -> str:
    rep_xy = paths[cluster["rep"]][1]
    matches = [paths[i][0] for i in cluster["members"]]
    sx, sy = rep_xy[0]
    shot = made = 0
    for m in matches:
        s = shots_by_key.get(m)
        if s is not None:
            shot += len(s)
            made += int(s["made"].astype(bool).sum())
    k = len(matches)
    travelled = np.mean([arc_length(paths[i][1]) for i in cluster["members"]])
    pts = (f"~{made / k * pts_per_ball:.1f} pts/match (cfg {pts_per_ball:g}/ball, placeholder)"
           if pts_per_ball is not None else "points TBD (manual)")
    return (f"Starts {_zone(sx, sy)} (x≈{sx:.0f}, y≈{sy:.0f}), {_route(rep_xy)}. "
            f"{shot} shots ({made} made) total; avg {shot / k:.1f} shot / {made / k:.1f} made per match; {pts}. "
            f"~{travelled:.0f} in travelled. Used in {k}/{n_team} matches ({', '.join(sorted(matches))}).")


# ---------------------------------------------------------------- render
def render_cluster(out_png, cluster, paths, shots_by_key, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig = plt.figure(figsize=(RENDER_PX / 100, RENDER_PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    if FIELD_PNG.exists():
        ax.imshow(Image.open(FIELD_PNG).convert("RGB"), extent=(0, 144, 0, 144), origin="upper", alpha=0.75)
    ax.set_xlim(0, 144)
    ax.set_ylim(0, 144)
    ax.axis("off")
    for i in cluster["members"]:
        if i != cluster["rep"]:
            xy = paths[i][1]
            ax.plot(xy[:, 0], xy[:, 1], color="#ffd400", lw=1.2, alpha=0.45)
    xy = paths[cluster["rep"]][1]
    ax.plot(xy[:, 0], xy[:, 1], color="#ffd400", lw=3.2, alpha=0.95, solid_capstyle="round")
    ax.plot(xy[:, 0], xy[:, 1], color="black", lw=0.8, alpha=0.6)
    ax.scatter([xy[0, 0]], [xy[0, 1]], s=90, c="white", edgecolors="black", zorder=5)
    back = np.hypot(*(xy - xy[-1]).T)
    far = np.nonzero(back >= 6)[0]
    tail = xy[far[-1]] if len(far) else xy[0]
    if np.hypot(*(xy[-1] - tail)) > 0.5:
        ax.annotate("", xy=xy[-1], xytext=tail,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2, mutation_scale=22), zorder=6)
    for i in cluster["members"]:
        s = shots_by_key.get(paths[i][0])
        if s is None or not len(s):
            continue
        mk = s["made"].astype(bool)
        for sel, col in ((mk, "#21c45d"), (~mk, "#e5322d")):
            ss = s[sel]
            ax.scatter(ss["shooter_x_in"], ss["shooter_y_in"], marker="*", s=160, c=col, edgecolors="black",
                       linewidths=0.6, zorder=7)
    if title:
        ax.text(2, 141, title, fontsize=9, va="top", color="white",
                bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- workbook
def _read_notes(xlsx_path) -> dict:
    from openpyxl import load_workbook
    p = Path(xlsx_path)
    if not p.exists():
        return {}
    wb = load_workbook(p, read_only=True)
    if SHEET not in wb.sheetnames:
        return {}
    rows = list(wb[SHEET].iter_rows(values_only=True))
    wb.close()
    if not rows:
        return {}
    hdr = list(rows[0])
    if "Team" not in hdr or "Notes" not in hdr:
        return {}
    ti, ni = hdr.index("Team"), hdr.index("Notes")
    out = {}
    for r in rows[1:]:
        if r[ti] is not None and r[ni] not in (None, ""):
            try:
                out[int(r[ti])] = r[ni]
            except (TypeError, ValueError):
                pass
    return out


def build_autos(scouting_dir="data/scouting"):
    """Returns (rows, pts) where rows = [{team, autos: [(png, desc)], extras, n_paths}]."""
    sd = Path(scouting_dir)
    tp = sd / "all_robot_track.csv"
    track = pd.read_csv(tp) if tp.exists() else pd.DataFrame(columns=["match", "team", "period"])
    sp = sd / "all_shots.csv"
    shots = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    pts = _auto_points()
    paths_all = extract_paths(track) if len(track) else {}
    teams = sorted({int(t) for t in pd.to_numeric(track["team"], errors="coerce").dropna().unique()}) if len(track) else []
    auto_shots = shots[shots["period"] == "auto"].copy() if len(shots) and "period" in shots else pd.DataFrame()
    if len(auto_shots):   # shots with no identified shooter are recorded as team "?": leave them out here
        auto_shots["team"] = pd.to_numeric(auto_shots["team"], errors="coerce")
        auto_shots = auto_shots.dropna(subset=["team"])
    out_dir = sd / "autos"
    rows = []
    for team in teams:
        tpaths = sorted([(m, v["xy"]) for (m, t), v in paths_all.items() if t == team])
        shots_by_key = {}
        if len(auto_shots):
            for m, g in auto_shots[auto_shots["team"].astype(int) == team].groupby("match"):
                shots_by_key[str(m)] = g
        autos, extras = [], 0
        if tpaths:
            cl = cluster_team(tpaths)
            extras = max(0, len(cl) - MAX_SHOWN)
            for k, c in enumerate(cl[:MAX_SHOWN], 1):
                png = out_dir / f"{team}_auto{k}.png"
                render_cluster(png, c, tpaths, shots_by_key, title=f"{team} auto {k} ({len(c['members'])}x)")
                autos.append((png, describe(c, tpaths, shots_by_key, len(tpaths), pts)))
        for k in range(len(autos) + 1, 9):     # remove stale images from earlier runs
            (out_dir / f"{team}_auto{k}.png").unlink(missing_ok=True)
        rows.append({"team": team, "autos": autos, "extras": extras, "n_paths": len(tpaths)})
    return rows, pts


def update_autos(xlsx_path=None, scouting_dir="data/scouting"):
    from openpyxl import Workbook, load_workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    xlsx_path = Path(xlsx_path) if xlsx_path else default_xlsx(scouting_dir)
    notes = _read_notes(xlsx_path)
    rows, _ = build_autos(scouting_dir)

    if xlsx_path.exists():
        wb = load_workbook(xlsx_path)
        idx = None
        if SHEET in wb.sheetnames:
            idx = wb.sheetnames.index(SHEET)
            del wb[SHEET]
        ws = wb.create_sheet(SHEET, idx)
    else:
        xlsx_path.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        ws = wb.active
        ws.title = SHEET

    hdr = ["Team"]
    for k in range(1, MAX_SHOWN + 1):
        hdr += [f"Auto {k} image", f"Auto {k} description"]
    hdr.append("Notes")
    ws.append(hdr)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "B2"

    wrap = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 9
    for k in range(MAX_SHOWN):
        ws.column_dimensions[get_column_letter(2 + 2 * k)].width = 26     # ~185 px
        ws.column_dimensions[get_column_letter(3 + 2 * k)].width = 38
    ws.column_dimensions[get_column_letter(len(hdr))].width = 40

    all_teams = sorted({r["team"] for r in rows} | set(notes))
    by_team = {r["team"]: r for r in rows}
    for ri, team in enumerate(all_teams, start=2):
        r = by_team.get(team, {"autos": [], "extras": 0, "n_paths": 0})
        ws.cell(ri, 1, team).alignment = Alignment(vertical="top")
        for k, (png, desc) in enumerate(r["autos"]):
            img = XLImage(str(png))
            img.width = img.height = IMG_PX
            ws.add_image(img, f"{get_column_letter(2 + 2 * k)}{ri}")
            ws.cell(ri, 3 + 2 * k, desc).alignment = wrap
        if not r["autos"]:
            ws.cell(ri, 3, "No auto path data (auto not in processed footage or < 3 s tracked)").alignment = wrap
        elif r["extras"]:
            last = 3 + 2 * (len(r["autos"]) - 1)
            ws.cell(ri, last).value += f" (+{r['extras']} more unique auto(s) not shown)"
        ws.cell(ri, len(hdr), notes.get(team)).alignment = wrap
        ws.row_dimensions[ri].height = 140 if r["autos"] else 30    # points: 140 pt ~ 187 px
    wb.save(xlsx_path)
    return xlsx_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xlsx", default=None)
    ap.add_argument("--scouting-dir", default="data/scouting")
    a = ap.parse_args(argv)
    p = update_autos(a.xlsx, a.scouting_dir)
    print(f"Autos tab written to {p}")


if __name__ == "__main__":
    main()
