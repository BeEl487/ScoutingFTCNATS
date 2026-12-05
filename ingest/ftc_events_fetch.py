"""Pull qualification schedules/results and rankings from the public ftc-events site (cached HTML).

Usage: python -m ingest.ftc_events_fetch [--event AUCMP] [--no-prior] [--refresh-prior] [--delay 0.6]
Writes under data/scouting/:
  schedule_qual.csv   match,red1,red2,blue1,blue2,played,red_score,blue_score   (all quals of the championship)
  our_schedule.csv    match,red1,red2,blue1,blue2 for team 11143 (--team)
  prior_events.csv    event,match,alliance,team1,team2,score,opp_score,result   (2026 qual matches of every CMP team)
  prior_rankings.csv  event,rank,team,avg_rp,avg_match,avg_tips,avg_auto,wlt,plays
  prior_team_stats.csv team,events,alliances,opr_prior,avg_rp_prior,rp_matches  (OPR via reports.strategy.opr)
HTML is cached in data/scouting/ftc_events/; the championship pages are re-fetched on every run, prior-event pages
only when missing (or --refresh-prior). Be polite: sequential requests with a delay. The site asks not to be
scraped for bulk data; we fetch ~25 pages once. Pages that fail to parse are reported, never invented.
"""
import argparse
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "scouting"
CACHE = D / "ftc_events"
BASE = "https://ftc-events.firstinspires.org/2026"
UA = "Mozilla/5.0"
AU_EVENTS = ["AUBRQ1", "AUBRQ2", "AUBRQ3", "AUMPQ1", "AUMPQ2", "AUNWQ", "AUPEQ", "AUPYQ", "AUTBQ", "AUWAQ", "AUWAQ2"]


def fetch(event, page, force=False, delay=0.6):
    p = CACHE / f"{event}_{page}.html"
    if p.exists() and not force and p.stat().st_size > 5000:
        return p.read_text(encoding="utf8")
    CACHE.mkdir(parents=True, exist_ok=True)
    time.sleep(delay)
    req = urllib.request.Request(f"{BASE}/{event}/{page}", headers={"User-Agent": UA})
    try:
        h = urllib.request.urlopen(req, timeout=30).read().decode("utf8", "replace")
    except Exception as e:
        print(f"  fetch failed {event}/{page}: {e}", file=sys.stderr)
        return p.read_text(encoding="utf8") if p.exists() else ""
    p.write_text(h, encoding="utf8")
    return h


def parse_matches(html):
    """-> list of dict(num, red1, red2, blue1, blue2, red_score, blue_score) (scores None if unplayed)."""
    out = []
    for mid, row in re.findall(r'<tr class="[^"]*" id="match(\d+)a">(.*?)</tr>\s*(?=<tr|</tbody>)', html, flags=re.S):
        m = re.match(r"(\d+)", mid)
        teams = re.findall(r"id=\"team\d_\d+\">.*?<a href=\"/2026/team/(\d+)\"", row, flags=re.S)
        if not m or len(teams) != 4:
            continue
        sc = re.search(r'class="danger compactMode50">(.*?)</div>\s*<div class="info compactMode50">(.*?)</div>', row, flags=re.S)
        nums = [re.sub(r"<[^>]+>", "", g).strip() if sc else "" for g in (sc.groups() if sc else ("", ""))]
        r, b = (int(n) if n.isdigit() else None for n in nums)
        out.append(dict(num=int(m.group(1)), red1=int(teams[0]), red2=int(teams[1]), blue1=int(teams[2]),
                        blue2=int(teams[3]), red_score=r, blue_score=b))
    return out


def parse_rankings(html):
    rows = []
    for tr in re.findall(r"<tr>\s*<td class=\"border-top border-start border-bottom\">(.*?)</tr>", html, flags=re.S):
        rank = re.match(r"\s*(\d+)", tr)
        team = re.search(r'/2026/team/(\d+)">', tr)
        vals = re.findall(r'title="[^"]*?: ([\d.]+)"', tr)
        wlt = re.search(r">(\d+-\d+-\d+)<", tr)
        plays = re.findall(r"<td[^>]*>(\d+)</td>\s*$", tr.strip())
        if rank and team and len(vals) >= 4 and wlt:
            rows.append(dict(rank=int(rank.group(1)), team=int(team.group(1)), avg_rp=float(vals[0]),
                             avg_match=float(vals[1]), avg_tips=float(vals[2]), avg_auto=float(vals[3]),
                             wlt=wlt.group(1), plays=int(plays[-1]) if plays else None))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="AUCMP")
    ap.add_argument("--team", default="11143")
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--refresh-prior", action="store_true")
    ap.add_argument("--delay", type=float, default=0.6)
    a = ap.parse_args(argv)
    D.mkdir(parents=True, exist_ok=True)

    ms = parse_matches(fetch(a.event, "qualifications", True, a.delay))
    if not ms:
        print("could not parse any matches for", a.event); return 1
    sch = pd.DataFrame([dict(match=f"Q{m['num']:02d}", red1=m["red1"], red2=m["red2"], blue1=m["blue1"],
                             blue2=m["blue2"], played=m["red_score"] is not None, red_score=m["red_score"],
                             blue_score=m["blue_score"]) for m in ms]).sort_values("match")
    sch.to_csv(D / "schedule_qual.csv", index=False)
    ours = sch[(sch[["red1", "red2", "blue1", "blue2"]].astype(str) == str(a.team)).any(axis=1)]
    ours[["match", "red1", "red2", "blue1", "blue2"]].to_csv(D / "our_schedule.csv", index=False)
    print(f"{a.event}: {len(sch)} matches, {int(sch.played.sum())} played; team {a.team} in {len(ours)}")
    rk = parse_rankings(fetch(a.event, "rankings", True, a.delay))
    pd.DataFrame(rk).to_csv(D / "cmp_rankings.csv", index=False)
    teams = sorted(set(sch[["red1", "red2", "blue1", "blue2"]].to_numpy().ravel().astype(int)))
    print(f"{len(teams)} teams; rankings parsed for {len(rk)}")
    if a.no_prior:
        return 0

    rows, rks = [], []
    for ev in AU_EVENTS:
        h = fetch(ev, "qualifications", a.refresh_prior, a.delay)
        pm = parse_matches(h)
        if not pm:
            print(f"  {ev}: no matches parsed (page missing or different layout)"); continue
        n = 0
        for m in pm:
            if m["red_score"] is None:
                continue
            for al, (t1, t2, s, o) in dict(red=(m["red1"], m["red2"], m["red_score"], m["blue_score"]),
                                           blue=(m["blue1"], m["blue2"], m["blue_score"], m["red_score"])).items():
                if t1 in teams or t2 in teams:
                    rows.append(dict(event=ev, match=m["num"], alliance=al, team1=t1, team2=t2, score=s, opp_score=o,
                                     result="W" if s > o else ("T" if s == o else "L")))
                    n += 1
        for r in parse_rankings(fetch(ev, "rankings", a.refresh_prior, a.delay)):
            if r["team"] in teams:
                rks.append(dict(event=ev, **r))
        print(f"  {ev}: {len(pm)} matches, {n} alliances with CMP teams")
    pe = pd.DataFrame(rows)
    pe.to_csv(D / "prior_events.csv", index=False)
    pr = pd.DataFrame(rks)
    pr.to_csv(D / "prior_rankings.csv", index=False)
    prior_team_stats(pe, pr, teams).to_csv(D / "prior_team_stats.csv", index=False)
    print(f"prior alliances {len(pe)}, ranking rows {len(pr)}")
    return 0


def prior_team_stats(pe, pr, teams):
    """OPR is fit per event (alliances there contain only that event's teams) then match-weighted per team.
    Fitting one global OPR over all events would mix field strengths; per-event ridge OPR is centred on that
    event's mean, so each is also shifted back to raw points scale (mean/2 added by reports.strategy.opr)."""
    from reports.strategy import opr
    acc = {}
    for ev, g in pe.groupby("event"):
        # the filter kept only alliances with >=1 CMP team; partners not at CMP are included in the fit as teams
        g = g.assign(foul=0.0)
        o, _ = opr(g)
        cnt = pd.concat([g.team1, g.team2]).value_counts()
        for t, v in o.items():
            acc.setdefault(int(t), []).append((v, int(cnt.get(t, 0))))
    rows = []
    for t in teams:
        l = acc.get(t, [])
        n = sum(c for _, c in l)
        rp = pr[pr.team == t] if len(pr) else pr
        w = rp.plays.fillna(0).astype(float) if len(rp) else None
        rows.append(dict(team=t, events=len(l), alliances=n,
                         opr_prior=round(sum(v * c for v, c in l) / n, 1) if n else None,
                         avg_rp_prior=round(float((rp.avg_rp * w).sum() / w.sum()), 2) if len(rp) and w.sum() else None,
                         rp_matches=int(w.sum()) if w is not None else 0))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.exit(main())
