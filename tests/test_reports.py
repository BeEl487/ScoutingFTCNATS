import json

import numpy as np
import pandas as pd

from pipeline import batch
from reports import aggregate, team_pages


def _mk(root, mid, teams, off):
    d = root / mid
    d.mkdir(parents=True)
    rows = []
    for i, (t, al) in enumerate(teams):
        rows.append(dict(team=t, alliance=al, frames_observed=100, coverage_frac=0.9, intakes=5, shots=4 + i,
                         makes=2 + i, misses=2, accuracy=(2 + i) / (4 + i), est_points=10.0 + i * 5,
                         cycle_time_med_s=8.0 + i, cycle_time_mean_s=8.5 + i, shot_duration_med_s=1.0))
    pd.DataFrame(rows).to_parquet(d / "metrics.parquet")
    ev = [dict(event_id=j, frame=j, t=j, type="shot", team=t, alliance=al, value=1.0 + 0.1 * j)
          for j, (t, al) in enumerate(teams)]
    pd.DataFrame(ev).to_parquet(d / "events.parquet")
    pd.DataFrame(dict(team=[teams[0][0]] * 50, fx=np.linspace(10, 130, 50), fy=np.linspace(20, 100, 50))
                 ).to_parquet(d / "robot_positions.parquet")
    (d / "match_meta.json").write_text(json.dumps({"official_score": off}))


def _fixture(tmp_path):
    _mk(tmp_path, "Q1", [(1, "red"), (2, "red"), (3, "blue"), (4, "blue")], {"red": 30, "blue": 40})
    _mk(tmp_path, "Q2", [(1, "red"), (3, "red"), (2, "blue"), (4, "blue")], {"red": 28, "blue": 45})
    return tmp_path


def test_aggregate_and_validate(tmp_path):
    m, e, metas = aggregate.load_all(_fixture(tmp_path))
    t = aggregate.team_table(m, e)
    assert set(t["team"]) == {1, 2, 3, 4}
    assert (t["matches_played"] == 2).all()
    assert t["accuracy"].between(0, 1).all()
    v = aggregate.validate(m, metas)
    assert len(v) == 4 and v["official"].notna().all()
    r = v[(v.match_id == "Q1") & (v.alliance == "red")].iloc[0]
    assert r["est"] == 10 + 15 and r["diff"] == r["est"] - 30
    paths = aggregate.export(t, v, tmp_path / "out")
    assert paths["csv"].exists()


def test_team_pages(tmp_path):
    root = _fixture(tmp_path)
    paths = team_pages.build(root, tmp_path / "out")
    names = {p.name for p in paths}
    assert "index.md" in names and "1.md" in names
    assert (tmp_path / "out" / "teams" / "1_heat.png").exists()
    assert (tmp_path / "out" / "teams" / "1_cycle.png").exists()
    m, e, _ = aggregate.load_all(root)
    pf = team_pages.partner_fit(aggregate.team_table(m, e), 1, top=2)
    assert len(pf) == 2 and 1 not in set(pf["team"])


def test_batch_pending_and_meta(tmp_path):
    (tmp_path / "A").mkdir(); (tmp_path / "A" / "perf.json").write_text("{}")
    df = pd.DataFrame([dict(match_id=i, clip_path=f"{i}.mp4", vod_start_s=1.0, red1=1, red2=2, blue1=3,
                            blue2=4, red_score=10, blue_score=20) for i in ["A", "B", "C"]])
    assert [r["match_id"] for r in batch.pending(df, tmp_path)] == ["B", "C"]
    assert len(batch.pending(df, tmp_path, limit=1)) == 1
    meta = batch.match_meta(df.to_dict("records")[1])
    assert meta["teams"]["blue"] == [3, 4] and meta["official_score"]["red"] == 10
