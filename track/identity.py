"""Whole-match robot identity assignment (tracklet -> team), per alliance."""
from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd

COLS = ["tracklet", "alliance", "team", "conf", "method", "dropped", "ocr_votes", "app_margin"]
_CONFUSE = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1", "S": "5",
                          "B": "8", "Z": "2", "z": "2", "G": "6"})
W_OCR, W_APP, W_LINK, PEN_OVERLAP = 2.0, 3.0, 1.5, 50.0


def _empty():
    return pd.DataFrame({c: pd.Series(dtype=object) for c in COLS}).astype(
        {"tracklet": int, "team": int, "conf": float, "dropped": bool, "ocr_votes": int,
         "app_margin": float})


def _lev(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def match_plate_text(text, teams):
    """Return (team, weight) for the OCR text, or (None, 0). Fuzzy single-error tolerant."""
    s = str(text).translate(_CONFUSE)
    s = "".join(re.findall(r"\d+", s))
    if len(s) < 3:
        return None, 0.0
    best = []
    for t in teams:
        ts = str(int(t))
        d = _lev(s, ts)
        if d == 0:
            best.append((1.0, t))
        elif d == 1 and len(ts) >= 4:
            best.append((0.5, t))
    if not best:
        return None, 0.0
    best.sort(reverse=True)
    if len(best) > 1 and best[0][0] == best[1][0]:
        return None, 0.0
    return best[0][1], best[0][0]


def _tracklet_table(tables):
    tk = tables.get("tracklets")
    if tk is not None and len(tk):
        return tk[["tracklet", "alliance", "start_frame", "end_frame", "n_dets"] +
                  (["split_from"] if "split_from" in tk else [])].copy()
    rd = tables.get("robot_dets")
    if rd is None or not len(rd) or "tracklet" not in rd:
        return pd.DataFrame(columns=["tracklet", "alliance", "start_frame", "end_frame", "n_dets"])
    r = rd[rd.tracklet >= 0]
    g = r.groupby("tracklet").agg(alliance=("alliance", "first"), start_frame=("frame", "min"),
                                  end_frame=("frame", "max"), n_dets=("frame", "size")).reset_index()
    return g


def _anchored(row, k):
    srt = np.sort(row)
    second = srt[-2] if len(row) > 1 else 0.0
    return row.argmax() == k and row[k] > 0.8 and row[k] - second > 0.5


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def resolve_identity(tables, match_meta, gallery=None, manual_tags=None, fps=30.0,
                     min_dets=5, min_frames=None):
    tk = _tracklet_table(tables)
    if not len(tk):
        return _empty()
    manual_tags = {int(k): int(v) for k, v in (manual_tags or {}).items()}
    teams_meta = (match_meta or {}).get("teams", {})
    rd = tables.get("robot_dets")
    ocr = tables.get("ocr")
    emb = tables.get("embeddings")
    eidx = tables.get("embeddings_index")
    min_frames = min_frames if min_frames is not None else max(2, int(0.3 * fps))

    # per-tracklet mean embedding
    mean_emb = {}
    if emb is not None and eidx is not None and len(eidx) and len(emb):
        e = np.asarray(emb, dtype=np.float32)
        for tid, rows in eidx.groupby("tracklet"):
            if tid < 0:
                continue
            rr = rows["row"].values
            rr = rr[rr < len(e)]
            if len(rr):
                mean_emb[int(tid)] = _norm(e[rr].mean(0))

    # first/last positions per tracklet
    ends = {}
    if rd is not None and len(rd) and "tracklet" in rd:
        r = rd[(rd.tracklet >= 0) & rd.fx.notna()].sort_values("frame")
        for tid, g in r.groupby("tracklet"):
            ends[int(tid)] = ((g.fx.iloc[0], g.fy.iloc[0]), (g.fx.iloc[-1], g.fy.iloc[-1]))

    rows_out = []
    for al, grp in tk.groupby("alliance"):
        teams = [int(t) for t in teams_meta.get(al, [])]
        grp = grp.sort_values("start_frame").reset_index(drop=True)
        tids = [int(t) for t in grp.tracklet]
        dropped = {int(r.tracklet): (int(r.n_dets) < min_dets or (r.end_frame - r.start_frame) < min_frames)
                   and int(r.tracklet) not in manual_tags for r in grp.itertuples()}
        live = [t for t in tids if not dropped[t]]
        info = {}
        n, K = len(live), len(teams)
        if K == 0 or n == 0:
            for t in tids:
                rows_out.append(dict(tracklet=t, alliance=al, team=manual_tags.get(t, -1),
                                     conf=1.0 if t in manual_tags else 0.0,
                                     method="manual" if t in manual_tags else "unanchored",
                                     dropped=dropped[t], ocr_votes=0, app_margin=0.0))
            continue
        idx = {t: i for i, t in enumerate(live)}
        S_ocr = np.zeros((n, K))
        votes = np.zeros((n, K), dtype=int)
        has_ocr = np.zeros(n, dtype=bool)
        if ocr is not None and len(ocr):
            o = ocr[(ocr.kind == "plate") & ocr.tracklet.isin(live)] if "kind" in ocr else ocr[ocr.tracklet.isin(live)]
            for r in o.itertuples():
                has_ocr[idx[int(r.tracklet)]] = True
                team, w = match_plate_text(r.text, teams)
                if team is not None:
                    k = teams.index(team)
                    i = idx[int(r.tracklet)]
                    S_ocr[i, k] += W_OCR * w * float(r.conf)
                    votes[i, k] += 1
        # manual tags
        S_man = np.zeros((n, K))
        for t, team in manual_tags.items():
            if t in idx and team in teams:
                S_man[idx[t], teams.index(team)] += 1000.0
        # appearance
        S_app = np.zeros((n, K))
        app_margin = np.zeros(n)
        protos_g = {}
        if gallery:
            for tm in teams:
                if tm in gallery:
                    protos_g[teams.index(tm)] = _norm(np.asarray(gallery[tm], dtype=np.float32))
        for i, t in enumerate(live):
            if t not in mean_emb:
                continue
            protos = dict(protos_g)
            if not protos_g:
                # leave-one-out prototypes from OCR/manual-anchored tracklets
                for k in range(K):
                    sel = [mean_emb[u] for u in live if u != t and u in mean_emb and _anchored(S_ocr[idx[u]], k)]
                    if sel:
                        protos[k] = _norm(np.mean(sel, 0))
            if len(protos) >= 1:
                sims = {k: float(mean_emb[t] @ p) for k, p in protos.items()}
                if len(sims) >= 2:
                    mu = np.mean(list(sims.values()))
                    for k, s in sims.items():
                        S_app[i, k] = W_APP * (s - mu)
                    ss = sorted(sims.values())
                    app_margin[i] = ss[-1] - ss[-2]
                elif K == 2:
                    (k0, s0), = sims.items()
                    S_app[i, k0] = W_APP * (s0 - 0.5) * 0.5
                    S_app[i, 1 - k0] = -S_app[i, k0]
                    app_margin[i] = abs(s0 - 0.5)
        U = S_ocr + S_app + S_man

        # pairwise constraints
        se = {int(r.tracklet): (int(r.start_frame), int(r.end_frame)) for r in grp.itertuples()}
        splitf = {}
        if "split_from" in grp:
            for r in grp.itertuples():
                splitf[int(r.tracklet)] = set(int(x) for x in (r.split_from if r.split_from is not None else []))
        cannot, must = [], []
        for a, b in itertools.combinations(live, 2):
            (sa, ea), (sb, eb) = se[a], se[b]
            if sa <= eb - 1 and sb <= ea - 1:
                cannot.append((idx[a], idx[b]))
        # handoff must-links (unique successor/predecessor)
        succ = {a: [] for a in live}
        pred = {b: [] for b in live}
        for a in live:
            for b in live:
                if a == b or se[b][0] <= se[a][1]:
                    continue
                gap = (se[b][0] - se[a][1]) / fps
                if gap > 1.0 or a not in ends or b not in ends:
                    continue
                if b in splitf and (a in splitf[b]):
                    continue
                pa, pb = ends[a][1], ends[b][0]
                if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= 36.0:
                    succ[a].append(b)
                    pred[b].append(a)
        for a in live:
            if len(succ[a]) == 1 and len(pred[succ[a][0]]) == 1:
                must.append((idx[a], idx[succ[a][0]]))

        def pair_score(lab):
            s = 0.0
            for i, j in cannot:
                if lab[i] == lab[j]:
                    s -= PEN_OVERLAP
            for i, j in must:
                if lab[i] == lab[j]:
                    s += W_LINK
            return s

        def total(lab):
            return sum(U[i, lab[i]] for i in range(n)) + pair_score(lab)

        if K ** n <= 70000:
            best, bl = -1e18, None
            for lab in itertools.product(range(K), repeat=n):
                s = total(lab)
                if s > best:
                    best, bl = s, lab
            lab = list(bl)
        else:
            rng = np.random.default_rng(0)
            best, lab = -1e18, None
            for r_ in range(20):
                cur = list(U.argmax(1)) if r_ == 0 else list(rng.integers(0, K, n))
                improved = True
                while improved:
                    improved = False
                    for i in range(n):
                        base = total(cur)
                        for k in range(K):
                            if k != cur[i]:
                                old = cur[i]
                                cur[i] = k
                                if total(cur) > base + 1e-9:
                                    base = total(cur)
                                    improved = True
                                else:
                                    cur[i] = old
                s = total(cur)
                if s > best:
                    best, lab = s, list(cur)

        for t in live:
            i = idx[t]
            base = total(lab)
            deltas = []
            for k in range(K):
                if k == lab[i]:
                    continue
                alt = list(lab)
                alt[i] = k
                deltas.append((base - total(alt), k))
            delta = min(deltas)[0] if deltas else 10.0
            k0 = lab[i]
            ko = min(deltas)[1] if deltas else k0
            ocr_d = S_ocr[i, k0] - S_ocr[i, ko]
            app_d = S_app[i, k0] - S_app[i, ko]
            con_d = delta - ocr_d - app_d - (S_man[i, k0] - S_man[i, ko])
            if t in manual_tags:
                method, conf = "manual", 1.0
                team = manual_tags[t]
            else:
                team = teams[k0]
                conf = float(1 / (1 + np.exp(-delta)))
                if ocr_d > 0.3:
                    method = "ocr"
                elif app_d > 0.1 and app_d >= con_d:
                    method = "appearance"
                elif con_d > 0.5:
                    method = "constraint"
                else:
                    method, team, conf = "unanchored", -1, 0.0
            info[t] = dict(tracklet=t, alliance=al, team=int(team), conf=conf, method=method,
                           dropped=False, ocr_votes=int(votes[i, k0]) if team == teams[k0] else 0,
                           app_margin=float(app_margin[i]))
        for t in tids:
            if t in info:
                rows_out.append(info[t])
            else:
                rows_out.append(dict(tracklet=t, alliance=al, team=-1, conf=0.0, method="unanchored",
                                     dropped=True, ocr_votes=0, app_margin=0.0))
    df = pd.DataFrame(rows_out, columns=COLS)
    return df.sort_values("tracklet").reset_index(drop=True)
