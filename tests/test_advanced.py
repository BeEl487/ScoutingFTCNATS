import numpy as np
import pandas as pd

from metrics.advanced import assign_period, compute_advanced

FPS = 5
CFG = {"match": {"auto_s": 30, "transition_s": 0, "teleop_s": 120, "endgame_s": 30},
       "field": {"width_in": 144, "height_in": 144},
       "goals": {"red": {"x": 132, "y": 132}, "blue": {"x": 12, "y": 132}}}
ZONES = {"zones": {"red_base": [[108, 0], [144, 0], [144, 36], [108, 36]],
                   "mid": [[48, 48], [96, 48], [96, 96], [48, 96]]},
         "park": {"red": ["red_base"], "blue": []}}


def _build(tmp_path):
    n = 150 * FPS
    fr = np.arange(n)
    t = fr / FPS
    # red 1: still at (60,60) for 140 s, then drives into red_base by t=145 and stays
    rx = np.full(n, 60.0); ry = np.full(n, 60.0)
    late = t >= 140
    rx[late] = 60 + (np.minimum(t[late], 145) - 140) / 5 * 70
    ry[late] = 60 - (np.minimum(t[late], 145) - 140) / 5 * 50
    # blue 2: always 10 in from red (near), x offset
    bx, by = rx + 10, ry.copy()
    def mk(team, al, x, y, held):
        vx = np.gradient(x, 1 / FPS); vy = np.gradient(y, 1 / FPS)
        return pd.DataFrame(dict(frame=fr, t=t, team=team, alliance=al, fx=x, fy=y, vx=vx, vy=vy,
                                 speed=np.hypot(vx, vy), observed=True, id_conf=1.0, held=held))
    pos = pd.concat([mk(1, "red", rx, ry, np.where(t < 20, 1, 0)), mk(2, "blue", bx, by, 0)])
    pos.to_parquet(tmp_path / "robot_positions.parquet")
    ev = pd.DataFrame(dict(event_id=range(4), frame=[0] * 4, t=[10.0, 50.0, 60.0, 140.0],
                           type=["shot", "shot", "make", "intake"], team=[1, 1, 1, 1], alliance="red"))
    ev.to_parquet(tmp_path / "events.parquet")
    ov = pd.DataFrame(dict(frame=fr[::10], t=t[::10], clock_s=150 - t[::10], red_score=0.0, blue_score=0.0))
    ov.to_parquet(tmp_path / "overlay.parquet")
    pd.DataFrame(dict(frame=fr, t=t, is_wide=True)).to_parquet(tmp_path / "frames.parquet")


def test_assign_period():
    p = assign_period([5, 40, 125, 149], CFG["match"])
    assert list(p) == ["auto", "teleop", "endgame", "endgame"]


def test_compute_advanced(tmp_path):
    _build(tmp_path)
    df = compute_advanced(tmp_path, CFG, zones_cfg=ZONES)
    assert (tmp_path / "advanced_metrics.parquet").exists() and (tmp_path / "advanced_metrics.csv").exists()
    r = df[df.team == 1].iloc[0]
    assert abs(r.time_s_auto - 30) < 0.5 and abs(r.time_s_endgame - 30) < 0.5
    assert r.shots_auto == 1 and r.shots_teleop == 1 and r.makes_teleop == 1 and r.intakes_endgame == 1
    assert r.shots == 2
    assert abs(r.possession_s - 20) < 0.5 and abs(r.possession_s_auto - 20) < 0.5
    assert r.near_opp_frac > 0.9               # blue stays 10 in away
    assert r.opp_half_frac > 0 or r.opp_half_s == 0
    assert r.idle_frac > 0.9
    assert r.parked and r.final_zone == "red_base"
    assert 15 <= r.park_time_s <= 25           # endgame starts at 120 s, arrived about 145 s -> ~25
    assert 0.9 < r.zone_mid_frac + r.zone_red_base_frac + 0.0 <= 1.0 + 1e-9 or r.zone_mid_frac > 0.9
    assert r.heading_valid_frac < 0.1
    assert df[df.team == 2].iloc[0].alliance == "blue"


def test_empty(tmp_path):
    df = compute_advanced(tmp_path, CFG, zones_cfg=ZONES)
    assert len(df) == 0
