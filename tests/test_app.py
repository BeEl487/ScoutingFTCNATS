import pandas as pd

from review_ui import app


def test_import_and_list():
    assert isinstance(app.list_matches(), list)
    assert app.list_matches("no/such/dir") == []


def test_missing_files(tmp_path):
    assert app.load_table(tmp_path, "events") is None
    assert app.read_json(tmp_path / "x.json", {"a": 1}) == {"a": 1}
    assert app.find_video(tmp_path, {}) is None
    assert app.boxes_for_frame(None, 0) == []


def test_corrections_roundtrip(tmp_path):
    ev = pd.DataFrame({"event_id": [1, 2], "frame": [10, 20], "t": [.3, .6],
                       "type": ["intake", "shot"], "team": [1, 2], "alliance": ["red", "blue"]})
    edited = ev.copy()
    edited.loc[0, "team"] = 9
    edited = edited.iloc[[0]]
    edited = pd.concat([edited, pd.DataFrame([{"frame": 50, "t": 1.6, "type": "make", "team": 2, "alliance": "blue"}])],
                       ignore_index=True)
    c = app.diff_events(ev, edited)
    assert c["edits"] == {"1": {"team": 9}}
    assert c["deleted"] == ["2"] and len(c["added"]) == 1
    app.write_json(tmp_path / "c.json", c)
    out = app.apply_corrections_to_events(ev, app.read_json(tmp_path / "c.json", {}))
    assert sorted(out["type"]) == ["intake", "make"]


def test_tags():
    t = pd.DataFrame({"tracklet": [3, 4], "assign_team": [16091.0, float("nan")]})
    assert app.tags_from_table(t) == {"3": 16091}
