"""Monte Carlo of the remaining qualification matches -> final rank odds per team.

Usage: python -m reports.simulate_rank [--sims 3000] [--seed 1]
Reads data/scouting/official_results.csv + team_names.csv, writes data/scouting/sim_rankings.csv.

ASSUMPTIONS (the real remaining schedule is unavailable; ftcscout unreachable):
- Matches with no official result are unplayed. 63 qual matches, 42 teams -> 6 matches each; every team's
  remaining count = 6 - played. Remaining matches are a RANDOM schedule (no repeated partners where possible).
- Team strength = ridge OPR (reports.strategy.opr) on official alliance scores; each sim draws the strength from
  N(opr, se) (se ~ resid_sd/sqrt(2n)), alliance score = sum + N(0, resid_sd) (resid sd from the fit).
- RP: win 3, tie 1, loss 0 (configs/biobuzz.yaml) + swarm / pollinator1 / pollinator2 bonus RPs, each a logistic
  function of the alliance score fitted on the played alliances (small sample, treat as rough).
- Rank = average RP, tiebreak average score (proxy for the official TBP), then random. Opponent foul points ignored.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from reports.strategy import opr

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "scouting"
N_MATCHES, PER_TEAM = 63, 6


def fit_logistic(x, y, l2=1.0):
    X = np.c_[np.ones(len(x)), (x - x.mean()) / x.std()]
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1]]
        H = (X.T * (p * (1 - p))) @ X + l2 * np.diag([0, 1]) + 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, g)
    return w, x.mean(), x.std()


def make_schedule(need, played_pairs, rng, tries=30):
    """Random 4-team matches covering `need` (dict team->matches); returns list of (a1,a2,b1,b2)."""
    best, best_pen = None, 1e9
    for _ in range(tries):
        slots = [t for t, k in need.items() for _ in range(k)]
        rng.shuffle(slots)
        n = len(slots) // 4
        ch = [slots[4 * i:4 * i + 4] for i in range(n)]
        for _ in range(200):  # repair duplicates inside a match
            bad = [i for i, c in enumerate(ch) if len(set(c)) < 4]
            if not bad:
                break
            i = bad[0]; c = ch[i]
            j = int(rng.integers(n)); a = int(rng.integers(4)); b = int(rng.integers(4))
            c[a], ch[j][b] = ch[j][b], c[a]
        if any(len(set(c)) < 4 for c in ch):
            continue
        seen, out, pen = set(played_pairs), [], 0
        for c in ch:
            opts = [((c[0], c[k]), tuple(x for x in c[1:] if x != c[k])) for k in (1, 2, 3)]
            sc = [(frozenset(p) in seen) + (frozenset(q) in seen) for p, q in opts]
            m = min(sc); k = rng.choice([i for i, s in enumerate(sc) if s == m])
            p, q = opts[k]; pen += m
            seen |= {frozenset(p), frozenset(q)}
            out.append(p + q)
        if pen < best_pen:
            best, best_pen = out, pen
        if pen == 0:
            break
    return best


def main(sims=3000, seed=1):
    rng = np.random.default_rng(seed)
    off = pd.read_csv(D / "official_results.csv")
    names = pd.read_csv(D / "team_names.csv").set_index("team").name.to_dict()
    off = off.dropna(subset=["team1", "team2", "score"])
    played = sorted(off.match.unique())
    o_all, _ = opr(off)
    teams = sorted(o_all.index)
    ix = {t: i for i, t in enumerate(teams)}
    nt = len(teams)
    # residual sd of alliance score vs OPR prediction
    pred = off.team1.astype(int).map(o_all) + off.team2.astype(int).map(o_all)
    in_sd = float((off.score - pred).std(ddof=2))
    # in-sample residual is far too small (48 alliances, 42 teams): use 8-fold cross-validated residual instead
    off = off.reset_index(drop=True)
    cv = []
    for k in range(8):
        te = off.index % 8 == k
        o_k, _ = opr(off[~te])
        pk = off[te].team1.astype(int).map(o_k) + off[te].team2.astype(int).map(o_k)
        cv += list((off[te].score - pk.fillna(off.score.mean())).dropna())
    resid_sd = float(np.sqrt(np.mean(np.square(cv))))
    n_played = pd.concat([off.team1, off.team2]).astype(int).value_counts()
    se = {t: resid_sd / np.sqrt(2 * n_played.get(t, 1)) for t in teams}
    # bonus-RP models
    bonus = {}
    for c in ("rp_swarm", "rp_pollinator1", "rp_pollinator2"):
        bonus[c] = fit_logistic(off.score.to_numpy(float), off[c].fillna(0).to_numpy(float))
    # current standing
    cur_rp = np.zeros(nt); cur_sc = np.zeros(nt); cur_n = np.zeros(nt)
    for _, r in off.iterrows():
        for t in (int(r.team1), int(r.team2)):
            cur_rp[ix[t]] += r.rp_total; cur_sc[ix[t]] += r.score; cur_n[ix[t]] += 1
    played_pairs = {frozenset((int(r.team1), int(r.team2))) for _, r in off.iterrows()}
    need = {t: PER_TEAM - int(cur_n[ix[t]]) for t in teams}
    mu = np.array([o_all[t] for t in teams]); sd_t = np.array([se[t] for t in teams])
    ranks = np.zeros((sims, nt)); rps = np.zeros((sims, nt))
    for s in range(sims):
        sched = make_schedule(dict(need), played_pairs, rng)
        c = mu + rng.normal(0, 1, nt) * sd_t
        rp, sc, n = cur_rp.copy(), cur_sc.copy(), cur_n.copy()
        for m in sched:
            a = [ix[t] for t in m[:2]]; b = [ix[t] for t in m[2:]]
            sa = c[a].sum() + rng.normal(0, resid_sd); sb = c[b].sum() + rng.normal(0, resid_sd)
            sa, sb = max(sa, 0), max(sb, 0)
            for side, (me, opp, win) in enumerate(((a, b, sa), (b, a, sb))):
                other = sb if side == 0 else sa
                r = 3 if win > other else (1 if abs(win - other) < 0.5 else 0)
                for col, (w, m0, s0) in bonus.items():
                    r += rng.random() < 1 / (1 + np.exp(-(w[0] + w[1] * (win - m0) / s0)))
                for i in me:
                    rp[i] += r; sc[i] += win; n[i] += 1
        key = np.lexsort((rng.random(nt), -sc / n, -rp / n))
        rk = np.empty(nt); rk[key] = np.arange(1, nt + 1)
        ranks[s] = rk; rps[s] = rp / n
    out = pd.DataFrame(dict(
        team=teams, name=[names.get(t, "") for t in teams], played=cur_n.astype(int),
        current_rp_avg=(cur_rp / cur_n).round(2), opr=[o_all[t] for t in teams],
        exp_final_rp_avg=rps.mean(0).round(2), exp_rank=ranks.mean(0).round(1),
        rank_sd=ranks.std(0).round(1), best_rank_p5=np.percentile(ranks, 5, axis=0),
        worst_rank_p95=np.percentile(ranks, 95, axis=0),
        p_top4=(ranks <= 4).mean(0).round(3), p_top8=(ranks <= 8).mean(0).round(3),
        p_top10=(ranks <= 10).mean(0).round(3), p_top1=(ranks <= 1).mean(0).round(3)))
    out = out.sort_values("exp_rank").reset_index(drop=True)
    out.to_csv(D / "sim_rankings.csv", index=False)
    print(f"played={len(played)} matches ({len(off)} alliances), resid_sd(CV)={resid_sd:.1f} (in-sample {in_sd:.1f}), sims={sims}")
    print(out.head(10)[["team", "name", "exp_rank", "p_top10", "p_top4", "exp_final_rp_avg"]].to_string(index=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(a.sims, a.seed)
