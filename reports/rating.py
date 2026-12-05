"""Team offence (OPR) and defence (DPR) ratings + cross-validated match-score models.

Alliance score model (per alliance in a match):  score = sum(own o_t) - sum(opposing d_t)
  o_t = offence (points a team adds), d_t = defence effect (points it takes off the opposing alliance's score;
  positive = strong defence). Joint ridge: o is shrunk toward a + b*prior_event_OPR (or the event mean), d toward 0.
Also reported per team:
  dpr_allowed  classic DPR: ridge LS of the OPPOSING score on each team (lower = better defence, includes its partner's weakness)
  dpr_adj      same on (opp score - opp OPR sum), i.e. points allowed relative to expectation (negative = good defence)
  def_effect   d_t of the joint model (positive = good), the number used for prediction/labels
  video_def_s  mean seconds of video-detected defence (all_strategy.csv), a separate evidence column
Model choice is by leave-one-match-out CV MAE on played matches (honest: ~26 matches, defence is weakly identified).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "scouting"


def load_matches(sd=D):
    s = pd.read_csv(Path(sd) / "schedule_qual.csv")
    return s[s.played.astype(str) == "True"].reset_index(drop=True), s


def teams_of(sched):
    return sorted(set(sched[["red1", "red2", "blue1", "blue2"]].to_numpy().ravel().astype(int)))


def design(m, ix):
    """Two rows per match (red, blue): own indicators, opposing indicators, score."""
    nt = len(ix)
    n = len(m)
    Ao = np.zeros((2 * n, nt)); Ad = np.zeros((2 * n, nt)); y = np.zeros(2 * n); mid = np.zeros(2 * n, int)
    for k, r in enumerate(m.itertuples()):
        red = [ix[int(r.red1)], ix[int(r.red2)]]; blue = [ix[int(r.blue1)], ix[int(r.blue2)]]
        Ao[2 * k, red] = 1; Ad[2 * k, blue] = 1; y[2 * k] = r.red_score
        Ao[2 * k + 1, blue] = 1; Ad[2 * k + 1, red] = 1; y[2 * k + 1] = r.blue_score
        mid[2 * k] = mid[2 * k + 1] = k
    return Ao, Ad, y, mid


def prior_mean(Ao, y, prior, teams, lam=1.0):
    """a + b*prior_opr per team (b,a fitted on the plain ridge OPR), event mean for teams with no prior."""
    nt = len(teams); mu = y.mean() / 2
    plain = np.linalg.solve(Ao.T @ Ao + lam * np.eye(nt), Ao.T @ (y - 2 * mu)) + mu
    pr = prior.reindex(teams).opr_prior
    has = pr.notna().to_numpy()
    if has.sum() >= 8:
        n = Ao.sum(0)
        b, a = np.polyfit(pr[has].to_numpy(float), plain[has], 1, w=np.sqrt(np.maximum(n[has], 1)))
        b = max(b, 0.0)
        return np.where(has, a + b * pr.fillna(0).to_numpy(float), mu), plain
    return np.full(nt, mu), plain


def fit(Ao, Ad, y, m, lam_o, lam_d, use_def=True):
    """Joint ridge; returns theta=[o,d] and (X'X+L)^-1."""
    nt = Ao.shape[1]
    X = np.c_[Ao, -Ad] if use_def else Ao
    k = X.shape[1]
    L = np.diag(np.r_[np.full(nt, lam_o), np.full(k - nt, lam_d)])
    base = np.r_[m, np.zeros(k - nt)]
    Minv = np.linalg.inv(X.T @ X + L)
    th = base + Minv @ (X.T @ (y - X @ base))
    return th, Minv


def predict(th, Ao, Ad, use_def=True):
    nt = Ao.shape[1]
    return Ao @ th[:nt] - (Ad @ th[nt:] if use_def else 0)


def cv_models(m, teams, prior, grid_o=(1, 3), grid_d=(3, 10, 30, 100)):
    """Leave-one-match-out MAE for: plain OPR sum, prior-shrunk OPR sum, OPR+DPR for each lam_d."""
    ix = {t: i for i, t in enumerate(teams)}
    Ao, Ad, y, mid = design(m, ix)
    res = {}
    n = len(m)
    for name in ["plain"] + [f"prior_o{lo}" for lo in grid_o] + [f"def_o{lo}_d{ld}" for lo in grid_o for ld in grid_d]:
        res[name] = []
    for k in range(n):
        tr, te = mid != k, mid == k
        mu0, _ = prior_mean(Ao[tr], y[tr], prior, teams)
        mean_o = np.full(len(teams), y[tr].mean() / 2)
        th, _ = fit(Ao[tr], Ad[tr], y[tr], mean_o, 1.0, 1.0, False)
        res["plain"] += list(y[te] - predict(th, Ao[te], Ad[te], False))
        for lo in grid_o:
            th, _ = fit(Ao[tr], Ad[tr], y[tr], mu0, lo, 1.0, False)
            res[f"prior_o{lo}"] += list(y[te] - predict(th, Ao[te], Ad[te], False))
            for ld in grid_d:
                th, _ = fit(Ao[tr], Ad[tr], y[tr], mu0, lo, ld, True)
                res[f"def_o{lo}_d{ld}"] += list(y[te] - predict(th, Ao[te], Ad[te], True))
    out = pd.DataFrame({k: dict(mae=np.mean(np.abs(v)), rmse=np.sqrt(np.mean(np.square(v)))) for k, v in res.items()}).T
    return out.sort_values("mae"), res


def video_def(sd=D):
    p = Path(sd) / "all_strategy.csv"
    if not p.exists():
        return pd.DataFrame(columns=["match", "team", "defense_s"])
    return pd.read_csv(p)[["match", "team", "defense_s"]]


def cv_video(m, teams, prior, lo=1, ld=30, sd=D):
    """Does adding opposing video-defence seconds (out-of-fold team means) improve LOMO MAE of the chosen model?"""
    ix = {t: i for i, t in enumerate(teams)}
    Ao, Ad, y, mid = design(m, ix)
    v = video_def(sd)
    base, with_v = [], []
    for k in range(len(m)):
        tr, te = mid != k, mid == k
        held = m.match.iloc[k]
        vm = v[v.match != held].groupby("team").defense_s.mean().reindex(teams)
        vz = (vm - vm.mean()).fillna(0).to_numpy()
        mu0, _ = prior_mean(Ao[tr], y[tr], prior, teams)
        th, _ = fit(Ao[tr], Ad[tr], y[tr], mu0, lo, ld, True)
        pb = predict(th, Ao, Ad, True)
        r = y - pb
        f = Ad @ vz   # summed video-defence of the opposing alliance
        beta = (f[tr] @ r[tr]) / (f[tr] @ f[tr] + 50.0)
        base += list(y[te] - pb[te]); with_v += list(y[te] - pb[te] - beta * f[te])
    return np.mean(np.abs(base)), np.mean(np.abs(with_v))


def ratings(sd=D, lo=None, ld=None):
    """Full team table + CV report. lo/ld default to the CV-best defence config."""
    m, sched = load_matches(sd)
    teams = teams_of(sched)
    pp = Path(sd) / "prior_team_stats.csv"
    prior = pd.read_csv(pp).set_index("team") if pp.exists() else pd.DataFrame(columns=["opr_prior", "alliances"])
    cv, raw = cv_models(m, teams, prior)
    best_def = cv[cv.index.str.startswith("def_")].index[0]
    best_plain = cv[~cv.index.str.startswith("def_")].index[0]
    use_def_pred = cv.loc[best_def, "mae"] < cv.loc[best_plain, "mae"] - 0.25   # defence must beat OPR-only by a margin
    lo = 1 if lo is None else lo
    ld = 10 if ld is None else ld   # display strength: lightly shrunk so the numbers are readable; prediction uses the CV winner
    ix = {t: i for i, t in enumerate(teams)}
    Ao, Ad, y, mid = design(m, ix)
    mu0, plain = prior_mean(Ao, y, prior, teams)
    th, Minv = fit(Ao, Ad, y, mu0, lo, ld, True)
    nt = len(teams)
    o, d = th[:nt], th[nt:]
    # classic DPR and defence-adjusted DPR (ridge LS of opposing score / residual on each team)
    mu_opp = y.mean() / 2
    dpr_allowed = np.linalg.solve(Ad.T @ Ad + np.eye(nt), Ad.T @ (y - 2 * mu_opp)) + mu_opp
    opp_exp = Ad @ plain
    adj_y = y - opp_exp
    dpr_adj = np.linalg.solve(Ad.T @ Ad + np.eye(nt), Ad.T @ (adj_y - adj_y.mean())) + adj_y.mean() / 2
    v = video_def(sd)
    vmean = v.groupby("team").defense_s.mean()
    names = pd.read_csv(Path(sd) / "team_names.csv").set_index("team").name.to_dict()
    n_played = Ao.sum(0).astype(int)
    t = pd.DataFrame(dict(team=teams, name=[names.get(x, "") for x in teams], played=n_played,
                          opr=o.round(1), dpr=d.round(1), dpr_allowed=dpr_allowed.round(1),
                          dpr_adj=dpr_adj.round(1), opr_plain=plain.round(1),
                          video_def_s=[round(float(vmean.get(x, np.nan)), 1) for x in teams]))
    t["opr_rank"] = t.opr.rank(ascending=False, method="min").astype(int)
    t["dpr_rank"] = t.dpr.rank(ascending=False, method="min").astype(int)
    z = (t.dpr - t.dpr.mean()) / t.dpr.std()
    t["def_label"] = np.where(z >= 0.5, "strong defence", np.where(z <= -0.5, "weak defence", "average"))
    if use_def_pred:
        th_pred, use_d = th, True
    else:
        th_pred, _ = fit(Ao, Ad, y, mu0, int(best_plain[-1]) if best_plain.startswith("prior_o") else 1, 1.0, False); use_d = False
    info = dict(th_pred=th_pred, use_def_pred=use_d, best_plain=best_plain, cv=cv, lo=lo, ld=ld, best_def=best_def, theta=th, Minv=Minv, teams=teams, mu0=mu0,
                resid_sd=float(cv.loc[best_def if use_def_pred else best_plain, "rmse"]), plain_rmse=float(cv.loc["plain", "rmse"]),
                n_matches=len(m), dpr_shift=float(d.mean()), dpr_sd=float(d.std()))
    return t, info, (m, prior)


if __name__ == "__main__":
    t, info, (m, prior) = ratings()
    print(info["cv"].round(1).to_string())
    print("best defence cfg", info["best_def"], "best OPR-only", info["best_plain"], "use defence in prediction:", info["use_def_pred"], "matches", info["n_matches"])
    c = t[["dpr", "dpr_adj", "video_def_s"]].dropna()
    print(c.corr().round(2))
    print(t.sort_values("opr", ascending=False).head(5)[["team", "name", "opr", "dpr"]])
    print(t.sort_values("dpr", ascending=False).head(5)[["team", "name", "opr", "dpr"]])
    print("video CV (base, +video):", cv_video(m, info["teams"], prior, 1, 30))
