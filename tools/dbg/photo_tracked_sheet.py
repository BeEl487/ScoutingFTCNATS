import sys,pandas as pd,cv2,numpy as np
team,match=int(sys.argv[1]),sys.argv[2]; n=int(sys.argv[3]) if len(sys.argv)>3 else 12
t=pd.read_csv('data/scouting/all_robot_track.csv')
g=t[(t.team==team)&(t.match==match)&(t.state=='seen')&(t.period!='pre')]
g=g.iloc[np.linspace(0,len(g)-1,n).astype(int)]
cap=cv2.VideoCapture(f'videos/matches/{match}.mp4');tiles=[]
for _,r in g.iterrows():
    vf=int(round(r.clip_t*30));cap.set(cv2.CAP_PROP_POS_FRAMES,vf);ok,im=cap.read()
    x0=int(min(max(r.img_x-150,0),1620));y0=int(min(max(r.img_y-190,0),780))
    c=cv2.resize(im[y0:y0+300,x0:x0+300],(400,400));cv2.putText(c,f"{team} {match} {vf} ({int(r.img_x)},{int(r.img_y)})",(5,20),0,0.55,(0,255,255),2);tiles.append(c)
while len(tiles)%4:tiles.append(np.zeros((400,400,3),np.uint8))
cv2.imwrite(sys.argv[4],np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
