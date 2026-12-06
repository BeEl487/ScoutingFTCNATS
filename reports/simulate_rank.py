"""Monte Carlo of the remaining qualification matches -> final rank odds per team.

Usage: python -m reports.simulate_rank [--sims 3000] [--seed 1]
Reads data/scouting/official_results.csv + team_names.csv, writes data/scouting/sim_rankings.csv.

REAL INPUTS (ingest.ftc_events_fetch): schedule_qual.csv (remaining matches are the real schedule), cmp_rankings.csv
(current avg RP / avg score / plays = the standing), prior_team_stats.csv (2026 qualifier OPR per team). Strength is a
Bayesian ridge: prior mean = a + b*prior_OPR (a,b fitted across teams, since championship scores are ~2x qualifier
scores), prior variance tau^2 * n_ref / n_prior_alliances (more prior matches = tighter), updated by this event's
alliance scores; sims draw team strength from the full posterior covariance. Falls back to a random schedule and
official_results.csv if the fetched files are missing.

DEFENCE TEST (reports.rating, leave-one-match-out CV on the played quals): adding an opposing-DPR term (score = own OPR sum
- opposing DPR sum) did NOT beat the prior-shrunk OPR-sum model (CV MAE 25.5 vs 25.4), so the simulation keeps OPR only.

OLD ASSUMPTIONS (still apply where noted):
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


def load_real(off):
    """Real schedule + standings from ingest.ftc_events_fetch outputs, or None if missing."""
    sp, rp_ = D / "schedule_qual.csv", D / "cmp_rankings.csv"
    if not (sp.exists() and rp_.exists()):
        return None
    sch = pd.read_csv(sp)
    rk = pd.read_csv(rp_)
    played = sch[sch.played.astype(str) == "True"]
    rows = []
    for _, r in played.iterrows():   # all played alliances incl. matches missing from official_results (Q11/Q13)
        rows.append(dict(team1=r.red1, team2=r.red2, score=r.red_score, foul=0.0))
        rows.append(dict(team1=r.blue1, team2=r.blue2, score=r.blue_score, foul=0.0))
    return sch[sch.played.astype(str) != "True"], pd.DataFrame(rows), rk


def blended_strength(al, teams, prior, resid_sd, lam_note=None):
    """Bayesian ridge: alliance score = x_a + x_b + noise(resid_sd), team strength x_t ~ N(m_t, v_t) where
    m_t = a + b*prior_opr_t (a,b fitted across teams: CMP scores are ~2x qualifier scores, so the prior is rescaled)
    and v_t = tau^2 * n_ref / n_prior_t (more prior alliances -> tighter prior). tau^2 = spread of the plain
    event OPR around that line minus its sampling noise (floored). Teams with no prior fall back to the event mean.
    Returns posterior mean (len nt), covariance (nt x nt), and a dict of diagnostics."""
    ix = {t: i for i, t in enumerate(teams)}
    nt = len(teams)
    A = np.zeros((len(al), nt))
    for k, (x, y) in enumerate(zip(al.team1.astype(int), al.team2.astype(int))):
        A[k, ix[x]] = A[k, ix[y]] = 1
    y = al.score.to_numpy(float)
    mu = y.mean() / 2
    n_cur = A.sum(0)
    plain = np.linalg.solve(A.T @ A + np.eye(nt), A.T @ (y - 2 * mu)) + mu
    pr = prior.reindex(teams)
    has = pr.opr_prior.notna().to_numpy()
    npri = pr.alliances.fillna(0).to_numpy(float)
    if has.sum() >= 8:
        b, a0 = np.polyfit(pr.opr_prior[has].to_numpy(float), plain[has], 1, w=np.sqrt(np.maximum(n_cur[has], 1)))
        b = max(b, 0.0)
    else:
        b, a0 = 0.0, mu
    m = np.where(has, a0 + b * pr.opr_prior.fillna(0).to_numpy(float), mu)
    res = plain[has] - m[has]
    tau2 = max(res.var() - np.mean(resid_sd ** 2 / (2 * np.maximum(n_cur[has], 1))), (0.6 * plain.std()) ** 2)
    nref = npri[has].mean() if has.any() else 1.0
    v = np.where(has, tau2 * nref / np.maximum(npri, 1), tau2 * 4)
    W = np.diag(resid_sd ** 2 / v)
    M = A.T @ A + W
    x = np.linalg.solve(M, A.T @ (y - 2 * mu) + W @ (m - mu)) + mu
    cov = resid_sd ** 2 * np.linalg.inv(M)
    return x, cov, dict(slope=b, intercept=a0, tau=np.sqrt(tau2), plain=plain,
                        prior_w=float(np.mean(np.diag(W)[has] / (np.diag(A.T @ A)[has] + np.diag(W)[has]))) if has.any() else 0)


def main(sims=3000, seed=1, lose=None, out_name="sim_rankings.csv"):
    rng = np.random.default_rng(seed)
    off = pd.read_csv(D / "official_results.csv")
    names = pd.read_csv(D / "team_names.csv").set_index("team").name.to_dict()
    off = off.dropna(subset=["team1", "team2", "score"])
    real = load_real(off)
    al = real[1] if real else off
    rk = real[2] if real else None
    left = real[0] if real else None
    played = sorted(off.match.unique())
    o_all, _ = opr(al)
    teams = sorted(set(rk.team.astype(int))) if rk is not None else sorted(o_all.index)
    ix = {t: i for i, t in enumerate(teams)}
    nt = len(teams)
    # residual sd of alliance score vs OPR prediction: 8-fold cross-validated (in-sample is far too small)
    al = al.reset_index(drop=True)
    cv = []
    for k in range(8):
        te = al.index % 8 == k
        o_k, _ = opr(al[~te])
        pk = al[te].team1.astype(int).map(o_k) + al[te].team2.astype(int).map(o_k)
        cv += list((al[te].score - pk.fillna(al.score.mean())).dropna())
    resid_sd = float(np.sqrt(np.mean(np.square(cv))))
    n_played = pd.concat([al.team1, al.team2]).astype(int).value_counts()
    # strength: prior-event OPR blended with this event (see blended_strength)
    prior_p = D / "prior_team_stats.csv"
    prior = pd.read_csv(prior_p).set_index("team") if prior_p.exists() else pd.DataFrame(columns=["opr_prior", "alliances"])
    mu, cov, diag = blended_strength(al, teams, prior, resid_sd)
    Lc = np.linalg.cholesky(cov + 1e-9 * np.eye(nt))
    o_plain = pd.Series(diag["plain"], index=teams)
    # bonus-RP models
    bonus = {}
    for c in ("rp_swarm", "rp_pollinator1", "rp_pollinator2"):
        bonus[c] = fit_logistic(off.score.to_numpy(float), off[c].fillna(0).to_numpy(float))
    # current standing: real rankings page (avg RP x plays) when available, else official_results sums
    cur_rp = np.zeros(nt); cur_sc = np.zeros(nt); cur_n = np.zeros(nt)
    if rk is not None:
        for _, r in rk.iterrows():
            i = ix[int(r.team)]
            cur_n[i] = r.plays; cur_rp[i] = r.avg_rp * r.plays; cur_sc[i] = r.avg_match * r.plays
    else:
        for _, r in off.iterrows():
            for t in (int(r.team1), int(r.team2)):
                cur_rp[ix[t]] += r.rp_total; cur_sc[ix[t]] += r.score; cur_n[ix[t]] += 1
    played_pairs = {frozenset((int(r.team1), int(r.team2))) for _, r in al.iterrows()}
    need = {t: PER_TEAM - int(cur_n[ix[t]]) for t in teams}
    fixed = None
    if left is not None:
        fixed = [tuple(int(r[c]) for c in ("red1", "red2", "blue1", "blue2")) for _, r in left.iterrows()]
        cnt = pd.Series([t for m in fixed for t in m]).value_counts()
        bad = [t for t in teams if cnt.get(t, 0) != need[t]]
        print(f"real remaining schedule: {len(fixed)} matches; teams whose remaining count != 6 - plays: {bad or 'none'}")
    ranks = np.zeros((sims, nt)); rps = np.zeros((sims, nt))
    for s in range(sims):
        sched = fixed if fixed is not None else make_schedule(dict(need), played_pairs, rng)
        c = mu + Lc @ rng.normal(0, 1, nt)
        rp, sc, n = cur_rp.copy(), cur_sc.copy(), cur_n.copy()
        for m in sched:
            a = [ix[t] for t in m[:2]]; b = [ix[t] for t in m[2:]]
            sa = c[a].sum() + rng.normal(0, resid_sd); sb = c[b].sum() + rng.normal(0, resid_sd)
            sa, sb = max(sa, 0), max(sb, 0)
            if lose is not None and lose in m:      # what-if: this team loses all its remaining matches
                mine_a = lose in m[:2]
                if (sa >= sb) == mine_a:
                    sa, sb = sb, sa
            for side, (me, opp, win) in enumerate(((a, b, sa), (b, a, sb))):
                other = sb if side == 0 else sa
                r = 3 if win > other else (1 if abs(win - other) < 0.5 else 0)
                for col, (w, m0, s0) in bonus.items():
                    r += rng.random() < 1 / (1 + np.exp(-(w[0] + w[1] * (win - m0) / s0)))
                for i in me:
                    rp[i] += r; sc[i] += win; n[i] += 1
        key = np.lexsort((rng.random(nt), -sc / np.maximum(n, 1), -rp / np.maximum(n, 1)))
        rk_ = np.empty(nt); rk_[key] = np.arange(1, nt + 1)
        ranks[s] = rk_; rps[s] = rp / np.maximum(n, 1)
    out = pd.DataFrame(dict(
        team=teams, name=[names.get(t, "") for t in teams], played=cur_n.astype(int),
        current_rp_avg=(cur_rp / np.maximum(cur_n, 1)).round(2), opr=o_plain.round(1).to_numpy(), opr_blended=mu.round(1),
        prior_opr=[prior.opr_prior.get(t, np.nan) for t in teams],
        exp_final_rp_avg=rps.mean(0).round(2), exp_rank=ranks.mean(0).round(1),
        rank_sd=ranks.std(0).round(1), best_rank_p5=np.percentile(ranks, 5, axis=0),
        worst_rank_p95=np.percentile(ranks, 95, axis=0),
        p_top4=(ranks <= 4).mean(0).round(3), p_top8=(ranks <= 8).mean(0).round(3),
        p_top10=(ranks <= 10).mean(0).round(3), p_top1=(ranks <= 1).mean(0).round(3)))
    out = out.sort_values("exp_rank").reset_index(drop=True)
    out.to_csv(D / out_name, index=False)
    print(f"played={len(al)//2} matches ({len(al)} alliances), resid_sd(CV)={resid_sd:.1f}, sims={sims}; prior line: cur_opr = {diag['intercept']:.1f} + {diag['slope']:.2f}*prior_opr, tau={diag['tau']:.1f}, mean prior weight={diag['prior_w']:.2f}")
    print(out.head(10)[["team", "name", "exp_rank", "p_top10", "p_top4", "exp_final_rp_avg"]].to_string(index=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lose", type=int, default=None, help="what-if: this team loses every remaining match")
    a = ap.parse_args()
    main(a.sims, a.seed, a.lose, "sim_rankings_lose.csv" if a.lose else "sim_rankings.csv")
