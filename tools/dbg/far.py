import sys; sys.path.insert(0, ".")
import cv2, numpy as np, pandas as pd, yaml
bc = yaml.safe_load(open("configs/broadcast_aus_nats_s1_main.yaml"))
rd = pd.read_parquet("data/matches/Q02_tip/robot_dets.parquet")
tr = pd.read_parquet("data/matches/Q02_tip/slot_tracks.parquet")
rd["gy"] = rd.y2
far = rd[rd.gy < 450]
print("dets total", len(rd), "far (y2<450)", len(far), "frames with a far det", far.frame.nunique(), "/1800")
print("far box sizes", (far.x2-far.x1).describe().round(0).to_dict())
# frames where slots report a far robot
print("slot rows far:", (tr.y < 450).sum(), "seen:", ((tr.y < 450) & tr.seen).sum())
c = cv2.VideoCapture("videos/matches/Q02.mp4"); out=[]
for t in (110, 125, 150):
    c.set(cv2.CAP_PROP_POS_MSEC, t*1000); _, f = c.read(); fr = int((t-105)*30)
    for r in rd[rd.frame==fr].itertuples():
        cv2.rectangle(f, (int(r.x1),int(r.y1)), (int(r.x2),int(r.y2)), (0,255,0), 2)
    for x,y,w,h in bc["static_exclude"]: cv2.rectangle(f,(x,y),(x+w,y+h),(0,0,255),2)
    for x,y,w,h in bc["hive_boxes"]: cv2.rectangle(f,(x,y),(x+w,y+h),(255,0,255),2)
    out.append(cv2.resize(f[150:700, 500:1700], (1200//2*1, 550//2*1)))
cv2.imwrite("data/matches/Q02_tip/far.jpg", np.vstack(out))
