import cv2, numpy as np, glob, os
def sig(v, t):
    c = cv2.VideoCapture(v); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = c.read()
    if not ok: return None
    g = cv2.cvtColor(cv2.resize(f[300:800], (96, 32)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)
A = np.mean([sig("videos/matches/Q02.mp4", t) for t in (40, 80, 120)], 0)
B = np.mean([sig("videos/matches/Q03.mp4", t) for t in (40, 80, 120)], 0)
for v in sorted(glob.glob("videos/matches/Q*.mp4")):
    res = []
    for t in (30, 60, 90, 120, 150):
        s = sig(v, t)
        if s is None: continue
        a, b = (s * A).mean(), (s * B).mean()
        res.append("A" if a > b + 0.1 else ("B" if b > a + 0.1 else "?"))
    print(os.path.basename(v)[:-4], "".join(res))
