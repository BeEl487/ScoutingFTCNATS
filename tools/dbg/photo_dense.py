"""Dense, track-guided plate OCR for teams without a photo. Writes data/scouting/robot_photos/_dense.csv"""
import sys, re, cv2, numpy as np, pandas as pd, easyocr
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"data/scouting/robot_photos"
T=[int(x) for x in sys.argv[1].split(',')]; STEP=int(sys.argv[2]) if len(sys.argv)>2 else 10
t=pd.read_csv(ROOT/"data/scouting/all_robot_track.csv")
rd=easyocr.Reader(["en"],gpu=True,verbose=False)
rows=[]
for team in T:
    d=t[(t.team==team)&(t.state.isin(['seen','corrected']))&(t.frame%STEP==0)]
    for m,g in d.groupby('match'):
        cap=cv2.VideoCapture(str(ROOT/f"videos/matches/{m}.mp4"))
        for _,r in g.iterrows():
            vf=int(round(r.clip_t*30)); cap.set(cv2.CAP_PROP_POS_FRAMES,vf); ok,img=cap.read()
            if not ok or pd.isna(r.img_x): continue
            S=300; x0=int(min(max(r.img_x-S/2,0),1920-S)); y0=int(min(max(r.img_y-S/2-40,0),1080-S))
            cr=img[y0:y0+S,x0:x0+S]; cr=cv2.resize(cr,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            for box,text,conf in rd.readtext(cr,allowlist="0123456789"):
                for mt in re.finditer(r"\d{5}",text):
                    bx=np.array(box); 
                    rows.append(dict(team=team,match=m,vframe=vf,found=int(mt.group()),conf=conf,
                      x1=x0+bx[:,0].min()/3,y1=y0+bx[:,1].min()/3,x2=x0+bx[:,0].max()/3,y2=y0+bx[:,1].max()/3,ix=r.img_x,iy=r.img_y,state=r.state))
        print(team,m,len(rows),flush=True)
pd.DataFrame(rows).to_csv(OUT/"_dense.csv",index=False)
