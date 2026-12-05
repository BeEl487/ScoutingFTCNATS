"""Manual-assisted photos for teams without a clean OCR candidate (picked by eye from track-guided frames).
Updates data/scouting/robot_photos/<team>.jpg, index.csv rows, _contact.jpg."""
import cv2,numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"data/scouting/robot_photos"
# team: (match, vframe, cx, cy, side, ymax, confirmed, note)
P={11146:("Q17",2323,663,660,260,1080,True,"plate '11146' legible on robot (dense track-guided scan, visual check)"),
 11148:("Q01",4100,1190,590,240,820,True,"plate '11148' legible on robot, isolated (dense frame search, visual check)"),
 11258:("Q21",1887,650,675,240,1080,True,"plate '11258' legible, OCR read conf 0.68 (dense track-guided scan)"),
 18359:("Q03",1197,1340,690,260,820,True,"plate '18359' legible, OCR conf 1.0 (dense scan); robot parked at field edge"),
 30405:("Q02",4758,1312,450,240,1080,True,"plate '30405' legible on robot display (dense frame search, visual check)"),
 30781:("Q02",1588,770,490,240,1080,True,"plate '3078i' legible (30781), robot isolated (dense frame search, visual check)"),
 37617:("Q08",3868,880,610,230,1080,False,"UNCONFIRMED: plate not visible in any frame; identified as the second red-alliance robot in Q08 (the other, orange, has plate 11258). Silver robot with red alliance flag. Low resolution")}
idx=pd.read_csv(OUT/"index.csv",dtype=str).fillna("")
for t,(m,vf,cx,cy,s,ym,conf,note) in P.items():
    cap=cv2.VideoCapture(str(ROOT/f"videos/matches/{m}.mp4"));cap.set(cv2.CAP_PROP_POS_FRAMES,vf);ok,im=cap.read();assert ok
    x=int(min(max(cx-s/2,0),1920-s));y=int(min(max(cy-s/2,0),ym-s))
    cr=im[y:y+s,x:x+s];cr=cv2.resize(cr,None,fx=400/s,fy=400/s,interpolation=cv2.INTER_CUBIC) if s<400 else cr
    cv2.imwrite(str(OUT/f"{t}.jpg"),cr,[cv2.IMWRITE_JPEG_QUALITY,92])
    g=cv2.cvtColor(cv2.resize(cr,(300,300)),cv2.COLOR_BGR2GRAY);sh=round(float(cv2.Laplacian(g,cv2.CV_64F).var()),1)
    row=dict(team=str(t),match=m,clip_t=str(round(vf/30,2)),source=f"videos/matches/{m}.mp4",plate_confirmed=str(conf),sharpness=str(sh),note=note)
    idx=idx[idx.team!=str(t)];idx=pd.concat([idx,pd.DataFrame([row])])
idx=idx.sort_values("team",key=lambda c:c.astype(int));idx.to_csv(OUT/"index.csv",index=False)
tiles=[]
for _,r in idx.iterrows():
    f=OUT/f"{r.team}.jpg"
    if f.exists():
        im=cv2.resize(cv2.imread(str(f)),(300,300));txt=f"{r.team} {r.match} {float(r.clip_t):.0f}s"+("" if r.plate_confirmed=="True" else " UNCONFIRMED")
    else: im=np.full((300,300,3),60,np.uint8);txt=f"{r.team} MISSING"
    cv2.rectangle(im,(0,0),(300,34),(0,0,0),-1);cv2.putText(im,txt,(6,25),0,0.6 if len(txt)>22 else 0.8,(0,255,255),2);tiles.append(im)
while len(tiles)%7:tiles.append(np.zeros((300,300,3),np.uint8))
cv2.imwrite(str(OUT/"_contact.jpg"),np.vstack([np.hstack(tiles[i:i+7]) for i in range(0,len(tiles),7)]),[cv2.IMWRITE_JPEG_QUALITY,88])
new=[cv2.resize(cv2.imread(str(OUT/f"{t}.jpg")),(400,400)) for t in P]
new.append(np.zeros((400,400,3),np.uint8))
cv2.imwrite("C:/Users/minim/AppData/Local/Temp/claude/s/490356350330/scratchpad/new.jpg",np.vstack([np.hstack(new[:4]),np.hstack(new[4:])]))
