import json

import numpy as np
import pandas as pd

from track.consistency import load_matches, match_checks, schedule_check
from track.gallery import (build_gallery, for_identity, load_gallery, reanalyze_all, reject_outliers,
                           save_gallery)

rng = np.random.default_rng(1)
D = 16
BASE = {1111: np.eye(D)[0], 2222: np.eye(D)[1], 3333: np.eye(D)[2]}


def emb(team, n=1):
    v = BASE[team] + 0.05 * rng.normal(size=(n, D))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def mk(root, mid, red, blue, rows):
    """rows: (tracklet, alliance, team, conf, method, embedding_team)"""
    d = root / mid
    d.mkdir(parents=True)
    json.dump({"match_id": mid, "teams": {"red": red, "blue": blue}}, open(d / "match_meta.json", "w"))
    E, ix, idr = [], [], []
    for t, al, team, conf, meth, et in rows:
        for _ in range(4):
            ix.append(dict(row=len(E), frame=len(E), det_id=len(E), tracklet=t))
            E.append(emb(et)[0])
        idr.append(dict(tracklet=t, alliance=al, team=team, conf=conf, method=meth, dropped=False,
                        ocr_votes=1, app_margin=0.0))
    np.save(d / "embeddings.npy", np.array(E, np.float16))
    pd.DataFrame(ix).to_parquet(d / "embeddings_index.parquet")
    pd.DataFrame(idr).to_parquet(d / "identity.parquet")


def test_outlier_and_build(tmp_path):
    X = np.vstack([emb(1111, 8), emb(2222, 1)])
    assert not reject_outliers(X)[-1] and reject_outliers(X)[:8].all()
    mk(tmp_path, "Q1", [1111, 2222], [3333, 3333 + 1], [
        (0, "red", 1111, .9, "ocr", 1111), (1, "red", 2222, .9, "ocr", 2222),
        (2, "red", 1111, .9, "appearance", 3333)])  # appearance label excluded
    mk(tmp_path, "Q2", [1111, 3333], [2222, 5], [(0, "red", 1111, .95, "ocr", 1111)])
    g = build_gallery(str(tmp_path), max_protos=2)
    assert set(g) == {1111, 2222} and len(g[1111]) <= 2
    assert (g[1111] @ BASE[1111]).min() > 0.9
    p = save_gallery(g, str(tmp_path / "g.npz"))
    g2 = load_gallery(p)
    assert np.allclose(g2[2222], g[2222])
    assert for_identity(g2)[1111].shape == (D,)


def test_consistency(tmp_path):
    mk(tmp_path, "Q1", [1111, 2222], [3333, 4444], [
        (0, "red", 1111, .9, "ocr", 1111), (1, "red", 2222, .2, "ocr", 1111),
        (2, "blue", 3333, .9, "ocr", 3333), (3, "blue", 9999, .9, "ocr", 3333)])
    m = load_matches(str(tmp_path))
    s = schedule_check(m)
    assert ((s.team == 4444) & (s.issue == "scheduled_not_seen")).any()
    assert ((s.team == 9999) & (s.match == "Q1") & (s.issue == "seen_not_scheduled")).any()
    c = match_checks(m, max_low_frac=0.2)
    assert (c.issue == "not_separable").any()  # red robots look identical (both team-1111 embeddings)
    assert (c.issue == "low_conf").any()


def test_reanalyze(tmp_path):
    mk(tmp_path, "Q1", [1111, 2222], [3333, 4444], [(0, "red", 1111, .9, "ocr", 1111)])
    g = {1111: emb(1111, 2)}

    def fake(md, cfg, meta, manual_tags=None, gallery=None):
        assert 1111 in gallery
        return dict(identity=pd.DataFrame([dict(tracklet=0, alliance="red", team=2222, conf=.7)]))
    ch, summ = reanalyze_all(str(tmp_path), {}, g, analyze_fn=fake)
    assert summ["Q1"]["team_changes"] == 1 and ch.new_team[0] == 2222 and ch.old_team[0] == 1111
