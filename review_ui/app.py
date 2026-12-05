"""Streamlit review UI. Run: .venv/Scripts/python -m streamlit run review_ui/app.py

Reads data/matches/<match>/ ; writes corrections.json and manual_tags.json there.
Light-weight: decodes one frame at a time on demand.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MATCHES_DIR = ROOT / "data" / "matches"
EVENT_TYPES = ["intake", "shot", "make", "miss", "volley", "intake_cancelled"]


# ---------------- helpers (no streamlit needed) ----------------
def list_matches(base=MATCHES_DIR):
    base = Path(base)
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir())


def read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_table(match_dir, name):
    """Return DataFrame or None if missing/unreadable."""
    p = Path(match_dir) / f"{name}.parquet"
    if not p.exists():
        return None
    try:
        import pandas as pd
        return pd.read_parquet(p)
    except Exception:
        return None


def find_video(match_dir, meta):
    """Source video for the frame viewer (not the annotated review.mp4)."""
    d = Path(match_dir)
    for c in [meta.get("clip"), d / "clip.mp4", meta.get("vod")]:
        if c and Path(str(c)).exists():
            return str(c)
    return None


def boxes_for_frame(df, frame, cols=("x1", "y1", "x2", "y2")):
    """List of dict(x1,y1,x2,y2,...) for a frame from a dets table."""
    if df is None or len(df) == 0 or "frame" not in df:
        return []
    sub = df[df["frame"] == frame]
    return [r for r in sub.to_dict("records") if all(c in r for c in cols)]


def draw_boxes(img, robots, balls):
    import cv2
    img = img.copy()
    for r in robots:
        col = (0, 0, 255) if r.get("alliance") == "red" else (255, 80, 0)
        p1, p2 = (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"]))
        cv2.rectangle(img, p1, p2, col, 2)
        lab = f"T{int(r['tracklet'])}" if r.get("tracklet", -1) >= 0 else "?"
        cv2.putText(img, lab, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    for b in balls:
        cv2.rectangle(img, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), (0, 255, 255), 2)
    return img


def read_frame(video, frame_idx):
    import cv2
    cap = cv2.VideoCapture(video)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, img = cap.read()
        return img if ok else None
    finally:
        cap.release()


def apply_corrections_to_events(events_df, corrections):
    """Return events with corrections applied: {'edits': {id: {col: val}}, 'deleted': [ids], 'added': [rows]}."""
    import pandas as pd
    df = events_df.copy() if events_df is not None else pd.DataFrame()
    for eid, ch in corrections.get("edits", {}).items():
        if "event_id" in df:
            m = df["event_id"].astype(str) == str(eid)
            for k, v in ch.items():
                df.loc[m, k] = v
    if "event_id" in df:
        df = df[~df["event_id"].astype(str).isin([str(x) for x in corrections.get("deleted", [])])]
    added = corrections.get("added", [])
    if added:
        df = pd.concat([df, pd.DataFrame(added)], ignore_index=True)
    return df


def diff_events(orig, edited):
    """Compare original vs edited events table (edited may have new rows with NaN event_id).
    Returns corrections dict."""
    import pandas as pd
    corr = {"edits": {}, "deleted": [], "added": []}
    cols = ["frame", "t", "type", "team", "alliance"]
    o = orig.set_index(orig["event_id"].map(_id)) if orig is not None and len(orig) else None
    seen = set()
    for _, row in edited.iterrows():
        eid = row.get("event_id")
        if pd.isna(eid) or o is None or _id(eid) not in o.index:
            corr["added"].append({c: (None if pd.isna(row.get(c)) else _py(row.get(c))) for c in cols if c in edited})
            continue
        seen.add(_id(eid))
        ch = {}
        for c in cols:
            if c in edited and c in o and _py(row[c]) != _py(o.loc[_id(eid), c]):
                ch[c] = _py(row[c])
        if ch:
            corr["edits"][_id(eid)] = ch
    if o is not None:
        corr["deleted"] = [i for i in o.index if i not in seen]
    return corr


def _id(v):
    try:
        return str(int(float(v)))
    except Exception:
        return str(v)


def _py(v):
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
    except Exception:
        pass
    return v


def tags_from_table(tbl):
    """tracklet/team rows -> {tracklet: team}, skipping blank/unknown."""
    out = {}
    for _, r in tbl.iterrows():
        t = r.get("assign_team")
        if t is None or (isinstance(t, float) and t != t) or int(t) <= 0:
            continue
        out[str(int(r["tracklet"]))] = int(t)
    return out


# ---------------- UI ----------------
def main():
    import pandas as pd
    import streamlit as st
    st.set_page_config(page_title="FTC scouting review", layout="wide")
    matches = list_matches()
    if not matches:
        st.warning(f"No match directories under {MATCHES_DIR}")
        return
    name = st.sidebar.selectbox("Match", matches)
    mdir = MATCHES_DIR / name
    meta = read_json(mdir / "match_meta.json", {})
    st.title(f"Match {meta.get('match_id', name)}")
    present = [p.stem for p in mdir.glob("*.parquet")]
    st.sidebar.write("Tables: " + (", ".join(sorted(present)) or "none"))

    t_vid, t_frame, t_ev, t_id, t_met = st.tabs(["Review video", "Frames", "Events", "Identity", "Metrics"])

    with t_vid:
        rv = mdir / "review" / "review.mp4"
        if rv.exists():
            st.video(str(rv))
        else:
            st.info("review/review.mp4 not found.")

    with t_frame:
        video = find_video(mdir, meta)
        robots, balls = load_table(mdir, "robot_dets"), load_table(mdir, "ball_dets")
        frames = load_table(mdir, "frames")
        if video is None:
            st.info("No source video found (match_meta vod / clip.mp4).")
        else:
            import cv2
            cap = cv2.VideoCapture(video)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            if frames is not None and len(frames):
                n = min(n, int(frames.frame.max()) + 1) if n else int(frames.frame.max()) + 1
            fi = st.slider("Frame", 0, max(n - 1, 0), 0)
            img = read_frame(video, fi)
            if img is None:
                st.warning("Could not read frame.")
            else:
                img = draw_boxes(img, boxes_for_frame(robots, fi), boxes_for_frame(balls, fi))
                st.image(img[:, :, ::-1], use_container_width=True)

    with t_ev:
        ev = load_table(mdir, "events")
        cpath = mdir / "corrections.json"
        if ev is None:
            st.info("events.parquet not found.")
        else:
            st.caption("Edit team/type, delete rows, or add rows (leave event_id blank). Saved to corrections.json.")
            view = ev[[c for c in ["event_id", "frame", "t", "type", "team", "alliance", "fx", "fy", "value", "conf"] if c in ev]]
            edited = st.data_editor(view, num_rows="dynamic", use_container_width=True, key="ev_editor",
                                    disabled=["event_id"],
                                    column_config={"type": st.column_config.SelectboxColumn(options=EVENT_TYPES)})
            if st.button("Save corrections"):
                write_json(cpath, diff_events(ev, edited))
                st.success(f"Saved {cpath}")
            if cpath.exists():
                st.caption("Current corrections.json")
                st.json(read_json(cpath, {}), expanded=False)

    with t_id:
        ident = load_table(mdir, "identity")
        tl = load_table(mdir, "tracklets")
        tags_path = mdir / "manual_tags.json"
        tags = read_json(tags_path, {})
        base = ident if ident is not None else tl
        if base is None:
            st.info("identity.parquet / tracklets.parquet not found.")
        else:
            tbl = base[[c for c in ["tracklet", "alliance", "team", "conf", "method", "n_dets"] if c in base]].copy()
            tbl["assign_team"] = [tags.get(str(int(t))) for t in tbl["tracklet"]]
            tbl["assign_team"] = pd.to_numeric(tbl["assign_team"], errors="coerce")
            ed = st.data_editor(tbl, use_container_width=True, key="id_editor",
                                disabled=[c for c in tbl.columns if c != "assign_team"])
            c1, c2 = st.columns(2)
            if c1.button("Save tags"):
                write_json(tags_path, tags_from_table(ed))
                st.success(f"Saved {tags_path}")
            if c2.button("Re-run analysis with tags"):
                try:
                    from common.config import load_yaml
                    from pipeline.analyze import analyze
                    write_json(tags_path, tags_from_table(ed))
                    tg = {int(k): v for k, v in read_json(tags_path, {}).items()}
                    with st.spinner("Analyzing..."):
                        analyze(str(mdir), load_yaml(str(ROOT / "configs" / "biobuzz.yaml")), meta, manual_tags=tg)
                    st.success("Analysis done. Reload tabs to see new tables.")
                except Exception as e:
                    st.error(f"Analysis failed: {e}")

    with t_met:
        met = load_table(mdir, "metrics")
        if met is None:
            st.info("metrics.parquet not found.")
        else:
            st.dataframe(met, use_container_width=True)


if __name__ == "__main__":
    main()
