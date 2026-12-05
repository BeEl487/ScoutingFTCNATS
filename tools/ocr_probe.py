"""Dump every raw OCR read on tracked robot boxes for a run (for offline plate-matching experiments).
python -m tools.ocr_probe Q02 [every=3]  -> data/matches/<m>_full/ocr_raw.parquet"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, easyocr

m = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 3
run = Path(f"data/matches/{m}_full"); meta = json.load(open(run / "match_meta.json"))
tr = pd.read_parquet(run / "slot_tracks_raw.parquet"); tr = tr[tr.seen & tr.box.notna()]
by = {f: g for f, g in tr.groupby("frame")}
rd = easyocr.Reader(["en"], gpu=True, verbose=False)
cap = cv2.VideoCapture(f"videos/matches/{m}.mp4"); cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, meta["match_start_in_clip_s"] - 0.5) * 1000)
rows = []
for f in range(int(tr.frame.max()) + 1):
    ok, img = cap.read()
    if not ok: break
    if f % every or f not in by: continue
    for s, b in zip(by[f].slot, by[f].box):
        x1, y1, x2, y2 = [int(v) for v in b]
        crop = img[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10]
        if crop.size == 0: continue
        crop = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        for _, txt, conf in rd.readtext(crop, allowlist="0123456789", text_threshold=0.5, low_text=0.3):
            rows.append((f, int(s), txt, float(conf)))
pd.DataFrame(rows, columns=["frame", "slot", "txt", "conf"]).to_parquet(run / "ocr_raw.parquet")
print(m, len(rows))
