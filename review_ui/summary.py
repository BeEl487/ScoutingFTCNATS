"""Markdown summary of a processed match (review_ui.summary.write_summary)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ["frames", "robot_dets", "ball_dets", "embeddings_index", "ocr", "overlay",
          "tracklets", "identity", "robot_positions", "events", "metrics"]


def load_tables(out_dir) -> dict[str, pd.DataFrame]:
    """Read every parquet in out_dir directly with pandas (no dependency on common.store)."""
    out = {}
    for p in sorted(Path(out_dir).glob("*.parquet")):
        try:
            out[p.stem] = pd.read_parquet(p)
        except Exception:
            out[p.stem] = pd.DataFrame()
    return out


def md_table(df: pd.DataFrame, float_fmt="{:.2f}") -> str:
    if df is None or len(df) == 0:
        return "_(none)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _fmt_t(t) -> str:
    t = float(t)
    return f"{int(t // 60)}:{t % 60:05.2f}"


def uncertain_items(tb: dict[str, pd.DataFrame], fps: float, id_thr=0.5, ev_thr=0.5,
                    gap_s=0.5) -> list[tuple[float, str]]:
    items: list[tuple[float, str]] = []
    ident, trk = tb.get("identity", pd.DataFrame()), tb.get("tracklets", pd.DataFrame())
    if len(ident) and len(trk):
        m = ident.merge(trk[["tracklet", "start_frame", "end_frame"]], on="tracklet", how="left")
        for _, r in m.iterrows():
            t = (r.get("start_frame", 0) or 0) / fps
            if r["method"] == "unanchored":
                items.append((t, f"tracklet {int(r['tracklet'])} ({r['alliance']}) is unanchored (no team)"))
            elif r["conf"] < id_thr and not r.get("dropped", False):
                items.append((t, f"tracklet {int(r['tracklet'])} identity low confidence "
                                 f"{r['conf']:.2f} (team {int(r['team'])}, {r['method']})"))
    ev = tb.get("events", pd.DataFrame())
    if len(ev) and "conf" in ev:
        for _, r in ev[ev["conf"] < ev_thr].iterrows():
            items.append((float(r["t"]), f"{r['type']} team {int(r['team'])} low event confidence {r['conf']:.2f}"))
    fr = tb.get("frames", pd.DataFrame())
    if len(fr) and "is_wide" in fr:
        nw = ~fr["is_wide"].astype(bool).to_numpy()
        t = fr["t"].to_numpy()
        i = 0
        while i < len(nw):
            if nw[i]:
                j = i
                while j + 1 < len(nw) and nw[j + 1]:
                    j += 1
                if t[j] - t[i] >= gap_s:
                    items.append((float(t[i]), f"non-wide gap {_fmt_t(t[i])} - {_fmt_t(t[j])} "
                                               f"({t[j] - t[i]:.1f}s, no tracking)"))
                i = j + 1
            else:
                i += 1
    return sorted(items)


def write_summary(out_dir) -> Path:
    out_dir = Path(out_dir)
    rev = out_dir / "review"
    rev.mkdir(parents=True, exist_ok=True)
    tb = load_tables(out_dir)
    fr = tb.get("frames", pd.DataFrame())
    fps = 30.0
    if len(fr) > 1 and "t" in fr:
        dt = float(np.median(np.diff(fr["t"].to_numpy())))
        fps = 1.0 / dt if dt > 0 else fps
    L = [f"# Match summary: {out_dir.name}\n"]
    if len(fr):
        wide = float(fr["is_wide"].astype(bool).mean()) if "is_wide" in fr else float("nan")
        L.append(f"{len(fr)} frames, {fr['t'].max():.1f} s, ~{fps:.1f} fps, wide-shot fraction {wide:.2f}\n")

    L.append("## Per-team metrics\n")
    m = tb.get("metrics", pd.DataFrame())
    L.append(md_table(m))

    L.append("## Identity (per tracklet)\n")
    ident, trk = tb.get("identity", pd.DataFrame()), tb.get("tracklets", pd.DataFrame())
    if len(ident):
        d = ident.copy()
        if len(trk):
            d = d.merge(trk[["tracklet", "start_frame", "end_frame", "n_dets"]], on="tracklet", how="left")
        L.append(md_table(d))
    else:
        L.append("_(none)_\n")

    L.append("## Event counts\n")
    ev = tb.get("events", pd.DataFrame())
    if len(ev):
        cnt = ev.pivot_table(index="team", columns="type", values="event_id", aggfunc="count", fill_value=0)
        cnt = cnt.reset_index()
        L.append(md_table(cnt))
    else:
        L.append("_(none)_\n")

    L.append("## Uncertain timestamps\n")
    items = uncertain_items(tb, fps)
    if items:
        L += [f"- {_fmt_t(t)}: {msg}" for t, msg in items]
        L.append("")
    else:
        L.append("_(nothing flagged)_\n")

    L.append("## Performance\n")
    pj = out_dir / "perf.json"
    if pj.exists():
        try:
            perf = json.loads(pj.read_text())
        except Exception:
            perf = {}
        for k, v in perf.items():
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
                a = np.asarray(v, float)
                L.append(f"- {k}: mean {a.mean():.1f}, max {a.max():.1f} ({len(a)} samples)")
            elif isinstance(v, (list, dict)):
                L.append(f"- {k}: `{json.dumps(v)[:300]}`")
            else:
                L.append(f"- {k}: {v}")
        L.append("")
    else:
        L.append("_(perf.json not found)_\n")

    L.append("## Data inventory\n")
    inv = [{"table": k, "rows": len(v), "columns": len(v.columns)} for k, v in tb.items()]
    for npy in sorted(out_dir.glob("*.npy")):
        inv.append({"table": npy.name, "rows": int(np.load(npy, mmap_mode="r").shape[0]), "columns": ""})
    L.append(md_table(pd.DataFrame(inv)))

    p = rev / "summary.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p
