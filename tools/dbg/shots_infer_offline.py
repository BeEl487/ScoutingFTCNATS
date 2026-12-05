"""Re-run occluded-shot inference + score cross-check offline from a run dir (no video). Debug helper."""
import json, sys, numpy as np, pandas as pd, yaml
from events.shots import infer_occluded, score_crosscheck, smooth_scores, shooting_sessions, stats
from calib.field_map import load_H
run = sys.argv[1]; bc = yaml.safe_load(open(sys.argv[2])); fps = 30
meta = json.load(open(run + '/match_meta.json')); alliance = {t: al for al, ts in meta['teams'].items() for t in ts}
bt = pd.read_parquet(run + '/ball_tracks.parquet'); hv = pd.read_parquet(run + '/hives.parquet')
H = {int(f): [tuple(x) for x in json.loads(h)] for f, h in zip(hv.frame, hv.hives)}
hive_at = lambda f: H.get(f - f % 3, [])
tracks = [list(map(tuple, g[['frame', 'x', 'y']].to_numpy())) for _, g in bt.groupby('trk')]
tr = pd.read_parquet(run + '/slot_tracks.parquet'); tr['box'] = None
sh = pd.read_csv(run + '/shots.csv'); sh = sh[sh.source != 'score'] if 'source' in sh else sh
sh = sh.assign(made=sh.outcome.eq('made') if 'outcome' in sh else sh.made, outcome=lambda d: np.where(d.made, 'made', 'miss'),
               inferred=False, confidence=1.0)
sh['path'] = [[tuple(p) for p in tracks[i]] for i in sh.trk]
Hm = np.asarray(load_H(bc), float); hb = [tuple(b) for b in bc['hive_boxes']]
sess = shooting_sessions(sh, tr, Hm, fps)
s2 = infer_occluded(tracks, sh, tr, hb, fps, hive_at, sess)
print(s2[s2.inferred][['f_start', 'f_end', 'team', 'confidence', 'trk']].to_string())
