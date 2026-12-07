import numpy as np, pandas as pd
from pathlib import Path
for p in sorted(Path("data/labels/follow").glob("*.csv")):
    lab=pd.read_csv(p); lab=lab[lab.in_window==1]; m=lab.match.iloc[0]
    tr=pd.read_csv(f"data/matches/{m}_full/export/robot_track.csv")
    tr["k"]=(tr.clip_t*30).round().astype(int); g={k:v for k,v in tr.groupby("k")}
    best=None
    for lag in np.arange(-3,3.01,0.25):
        ks=((lab.clip_t-lag)*30).round().astype(int)
        d=[]
        for k,x,y in zip(ks,lab.x,lab.y):
            c=g.get(k)
            if c is not None: d.append(np.min(np.hypot(c.img_x-x,c.img_y-(y+40))))
        if d:
            s=np.median(d)
            if best is None or s<best[1]: best=(lag,s,np.mean(np.array(d)<80))
    print(p.stem,"best lag %.2f  nearest-any median %.0fpx within80 %.2f"%best)
