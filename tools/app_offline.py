"""Compute robot appearance fingerprints for an existing run (no re-tracking): python -m tools.app_offline Q02 Q03"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from track.slots import appearance, OCR_EVERY

for m in sys.argv[1:]:
    run = Path(f"data/matches/{m}_full"); meta = json.load(open(run / "match_meta.json"))
    tr = pd.read_parquet(run / "slot_tracks_raw.parquet"); tr = tr[tr.seen & tr.box.notna()]
    by = {f: g for f, g in tr.groupby("frame")}
    cap = cv2.VideoCapture(f"videos/matches/{m}.mp4"); cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, meta["match_start_in_clip_s"] - 0.5) * 1000)
    idx, H = [], []
    for f in range(int(tr.frame.max()) + 1):
        ok, img = cap.read()
        if not ok: break
        if f % OCR_EVERY or f not in by: continue
        for s, b in zip(by[f].slot, by[f].box):
            h = appearance(img, b)
            if h is not None: idx.append((f, int(s))); H.append(h)
    np.save(run / "appearance.npy", np.stack(H)); pd.DataFrame(idx, columns=["frame", "slot"]).to_parquet(run / "appearance_index.parquet")
    print(m, len(H), flush=True)
