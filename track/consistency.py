"""Cross-match consistency checks on identity results."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from track.gallery import _norm, _read, match_dirs, tracklet_means


def load_matches(root="data/matches"):
    out = {}
    for md in match_dirs(root):
        mp = os.path.join(md, "match_meta.json")
        if not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        out[meta.get("match_id", os.path.basename(md))] = (md, meta, _read(md, "identity"))
    return out


def schedule_check(matches, min_conf=0.5, min_tracklets=1):
    """Each team should appear in exactly its scheduled matches.
    matches: {match_id: (dir, meta, identity_df)}. Returns DataFrame(team, match, issue)."""
    sched, seen = {}, {}
    for mid, (_, meta, ident) in matches.items():
        for ts in meta.get("teams", {}).values():
            for t in ts:
                sched.setdefault(int(t), set()).add(mid)
        if ident is not None and len(ident):
            ok = ident[(~ident.dropped) & (ident.team >= 0) & (ident.conf >= min_conf)]
            for t, g in ok.groupby("team"):
                if len(g) >= min_tracklets:
                    seen.setdefault(int(t), set()).add(mid)
    rows = []
    for t in sorted(set(sched) | set(seen)):
        for mid in sorted(sched.get(t, set()) - seen.get(t, set())):
            rows.append(dict(team=t, match=mid, issue="scheduled_not_seen"))
        for mid in sorted(seen.get(t, set()) - sched.get(t, set())):
            rows.append(dict(team=t, match=mid, issue="seen_not_scheduled"))
    return pd.DataFrame(rows, columns=["team", "match", "issue"])


def separability(means, ident, alliance_teams):
    """Cosine sim between the centroids of the two same-alliance teams' tracklets; None if unknown."""
    cents = []
    for t in alliance_teams:
        v = [means[int(r.tracklet)][0] for r in ident[(ident.team == t) & (~ident.dropped)].itertuples()
             if int(r.tracklet) in means]
        if v:
            cents.append(_norm(np.mean(v, 0)))
    return float(cents[0] @ cents[1]) if len(cents) == 2 else None


def match_checks(matches, root_means=None, low_conf=0.6, max_low_frac=0.3, max_sim=0.92):
    """Per-match flags: low identity confidence, or same-alliance appearance not separable."""
    rows = []
    for mid, (md, meta, ident) in matches.items():
        if ident is None or not len(ident):
            rows.append(dict(match=mid, issue="no_identity", detail="")); continue
        live = ident[~ident.dropped]
        if len(live):
            frac = float((live.conf < low_conf).mean())
            if frac > max_low_frac:
                rows.append(dict(match=mid, issue="low_conf", detail=f"{frac:.0%} tracklets < {low_conf}"))
        means = (root_means or {}).get(mid) or tracklet_means(md)
        for al, ts in meta.get("teams", {}).items():
            sub = live[live.alliance == al]
            s = separability(means, sub, [int(t) for t in ts])
            if s is not None and s > max_sim:
                rows.append(dict(match=mid, issue="not_separable", detail=f"{al} centroid cos={s:.3f}"))
    return pd.DataFrame(rows, columns=["match", "issue", "detail"])


def run_checks(root="data/matches", **kw):
    m = load_matches(root)
    return schedule_check(m), match_checks(m, **kw)
