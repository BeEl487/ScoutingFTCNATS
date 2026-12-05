"""Time-segmented robot identity for track.slots.

A tracking slot is not one robot for the whole match: slots swap when robots cross, and a lost slot is
re-acquired on whatever robot is free. So each slot's track is cut into segments wherever its identity could
have changed (re-acquire jump, end of a close encounter with another slot, resuming after a long unseen gap).
Each segment is scored against each team from (a) number-plate OCR reads inside it and (b) the detector's
red/blue colour votes. The timeline is then cut into pieces where the set of active segments is constant and
each piece is solved with Hungarian assignment (teams never repeat in a frame), with a bonus for keeping a
segment's team from the previous piece and for a new segment starting where a team was last seen.

Tune offline against the user's mouse labels: python -m tools.tune_identity
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

P = dict(plate_norm=0, w_app=0.0, app_iters=2, close_px=160, close_min_s=0.3, gap_break_s=3.0, w_plate=1.0,
         plate_cap=2.0, w_col=1.0, w_keep=4.0, w_prox=3.0, prox_px=150.0)   # tuned 2026-12-06 04:40 vs mouse labels: 63.4%


def segments(tr, fps, p=P):
    """Adds column seg (global id)."""
    tr = tr.sort_values(["slot", "frame"]).reset_index(drop=True)
    seg = np.zeros(len(tr), int)
    sid = 0
    for _, idx in tr.groupby("slot").indices.items():
        jumps = tr.jump.to_numpy()[idx] if "jump" in tr else np.zeros(len(idx), bool)
        nn = tr.nn_px.to_numpy()[idx] if "nn_px" in tr else np.full(len(idx), 1e4)
        seen = tr.seen.to_numpy()[idx]
        close_run = unseen_run = 0
        cur = sid; sid += 1
        for k in range(len(idx)):
            brk = bool(jumps[k])
            if nn[k] < p["close_px"]:
                close_run += 1
            else:
                if close_run >= p["close_min_s"] * fps:
                    brk = True   # just separated after being close: may have swapped
                close_run = 0
            if seen[k]:
                if unseen_run >= p["gap_break_s"] * fps:
                    brk = True
                unseen_run = 0
            else:
                unseen_run += 1
            if brk and k > 0:
                cur = sid; sid += 1
            seg[idx[k]] = cur
    tr["seg"] = seg
    return tr


def _seg_app(tr, app):
    """Mean appearance histogram per segment: {seg: vec}."""
    idx, H = app
    key = dict(zip(zip(tr.slot, tr.frame), tr.seg))
    sg = np.array([key.get((s, f), -1) for s, f in zip(idx.slot, idx.frame)])
    out = {}
    for s in np.unique(sg[sg >= 0]):
        out[s] = H[sg == s].mean(axis=0)
    return out


def _sim(a, b):
    return float(np.minimum(a, b).sum())   # histogram intersection, 0..1


def identify(tr, reads, alliance, fps, p=P, app=None):
    """tr: slot rows (frame, slot, x, y, seen[, al, alc, jump, nn_px]); reads: DataFrame(frame, slot, team, conf);
    alliance: {team: 'red'|'blue'}. Returns tr with team, team_conf, seg."""
    teams = list(alliance)
    if not len(tr) or not teams:
        return tr.assign(team="?", team_conf=0.0)
    tr = segments(tr, fps, p)
    S = np.sort(tr.seg.unique()); si = {s: i for i, s in enumerate(S)}
    score = np.zeros((len(S), len(teams)))
    if reads is not None and len(reads):
        key = dict(zip(zip(tr.slot, tr.frame), tr.seg))
        rr = reads.assign(seg=[key.get((s, f), -1) for s, f in zip(reads.slot, reads.frame)])
        tot = rr[rr.seg >= 0].groupby("seg").conf.sum()
        for (sg, t), c in rr[rr.seg >= 0].groupby(["seg", "team"]).conf.sum().items():
            if t in teams:
                if p.get("plate_norm", 0):   # vote share x evidence: a few wrong reads can't outvote many right ones
                    score[si[sg], teams.index(t)] += p["w_plate"] * (c / tot[sg]) * min(tot[sg], p["plate_cap"])
                else:
                    score[si[sg], teams.index(t)] += p["w_plate"] * min(c, p["plate_cap"])
    if "al" in tr:
        cv = tr[tr.al.notna()].groupby(["seg", "al"]).alc.sum().unstack(fill_value=0.0)
        for sg, r in cv.iterrows():
            red, blue = float(r.get("red", 0)), float(r.get("blue", 0))
            if red + blue > 0:
                bal = (red - blue) / (red + blue) * min(1.0, (red + blue) / 5.0)
                for j, t in enumerate(teams):
                    score[si[sg], j] += p["w_col"] * (bal if alliance[t] == "red" else -bal)
    base = score.copy()
    sapp = _seg_app(tr, app) if app is not None and p.get("w_app", 0) > 0 else {}
    labels = None
    for it in range(p.get("app_iters", 1) + 1 if sapp else 1):
        if it > 0:
            # team prototypes from segments labelled in the previous round, weighted by plate evidence + length
            score = base.copy()
            protos = {}
            for j in range(len(teams)):
                segs_j = [s for s, jj in labels.items() if jj == j and s in sapp]
                if segs_j:
                    w = np.array([1.0 + base[si[s], j] for s in segs_j])
                    protos[j] = np.average([sapp[s] for s in segs_j], axis=0, weights=np.clip(w, 0.1, None))
            for s, v in sapp.items():
                sims = {j: _sim(v, pr) for j, pr in protos.items()}
                if len(sims) >= 2:
                    mu = np.mean(list(sims.values()))
                    for j, sv in sims.items():
                        score[si[s], j] += p["w_app"] * (sv - mu) * 4
        pieces = _solve(tr, S, si, score, teams, fps, p)
        seg_len = {}
        for sg, a, b, j, sc in pieces:
            seg_len.setdefault(sg, {}).setdefault(j, 0)
            seg_len[sg][j] += b - a
        labels = {sg: max(d, key=d.get) for sg, d in seg_len.items()}
    return _apply(tr, pieces, teams)


def _solve(tr, S, si, score, teams, fps, p):
    g = tr.groupby("seg")
    f0, f1 = g.frame.min(), g.frame.max()
    first = tr.loc[g.frame.idxmin()].set_index("seg")
    pos = {(s, f): (x, y) for s, f, x, y in zip(tr.seg, tr.frame, tr.x, tr.y)}
    cuts = sorted(set(f0.values) | set((f1 + 1).values))
    assigned, team_last, pieces = {}, {}, []
    f0d, f1d = f0.to_dict(), f1.to_dict()
    for a, b in zip(cuts[:-1], cuts[1:]):
        act = [s for s in S if f0d[s] <= a and f1d[s] >= b - 1]
        if not act:
            continue
        C = np.array([-score[si[s]] for s in act])
        for i, sg in enumerate(act):
            if sg in assigned:
                C[i, assigned[sg]] -= p["w_keep"]
            elif f0d[sg] == a:
                for j, (fl, xl, yl) in team_last.items():
                    d = np.hypot(first.x[sg] - xl, first.y[sg] - yl)
                    C[i, j] -= p["w_prox"] * np.exp(-d / p["prox_px"]) * np.exp(-(a - fl) / (5 * fps))
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            sg = act[i]; assigned[sg] = j
            pieces.append((sg, a, b, j, -C[i, j]))
            xy = pos.get((sg, b - 1))
            if xy:
                team_last[j] = (b - 1, *xy)
    return pieces


def _apply(tr, pieces, teams):
    team_col = np.full(len(tr), "?", dtype=object); conf_col = np.zeros(len(tr))
    sgv, fr = tr.seg.to_numpy(), tr.frame.to_numpy()
    order = np.lexsort((fr, sgv)); sgs, frs = sgv[order], fr[order]
    for sg, a, b, j, sc in pieces:
        lo = np.searchsorted(sgs * 10**7 + frs, sg * 10**7 + a); hi = np.searchsorted(sgs * 10**7 + frs, sg * 10**7 + b)
        team_col[order[lo:hi]] = teams[j]; conf_col[order[lo:hi]] = round(float(sc), 2)
    tr["team"] = team_col; tr["team_conf"] = conf_col
    return tr.sort_values(["frame", "slot"]).reset_index(drop=True)
