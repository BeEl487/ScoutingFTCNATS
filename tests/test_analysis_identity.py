import numpy as np
import pandas as pd

from track.identity import match_plate_text, resolve_identity

META = {"teams": {"red": [16091, 23567], "blue": [8565, 19237]}}


def tk(rows):
    return pd.DataFrame(rows, columns=["tracklet", "alliance", "start_frame", "end_frame", "n_dets"])


def ocr(rows):
    return pd.DataFrame(rows, columns=["frame", "kind", "det_id", "tracklet", "text", "conf"])


def test_fuzzy_plate():
    assert match_plate_text("16091", [16091, 23567])[0] == 16091
    assert match_plate_text("1609l", [16091, 23567])[0] == 16091
    assert match_plate_text("16081", [16091, 23567])[0] == 16091
    assert match_plate_text("99999", [16091, 23567])[0] is None


def test_plate_brief_then_lost():
    # tracklet 0 plate seen 2x; tracklets 1 plate seen once, other-team; overlapping tracklets
    t = tk([[0, "red", 0, 300, 100], [1, "red", 0, 300, 100]])
    o = ocr([[10, "plate", 1, 0, "16091", .9], [20, "plate", 2, 0, "16091", .8],
             [30, "plate", 3, 1, "23567", .7]])
    r = resolve_identity({"tracklets": t, "ocr": o}, META).set_index("tracklet")
    assert r.team[0] == 16091 and r.team[1] == 23567
    assert r.method[0] == "ocr"


def test_constraint_resolves_no_ocr():
    t = tk([[0, "red", 0, 300, 100], [1, "red", 50, 250, 100]])
    o = ocr([[10, "plate", 1, 0, "16091", .9]])
    r = resolve_identity({"tracklets": t, "ocr": o}, META).set_index("tracklet")
    assert r.team[1] == 23567 and r.method[1] == "constraint"


def test_unanchored_and_dropped():
    t = tk([[0, "blue", 0, 300, 100], [1, "red", 0, 2, 1]])
    r = resolve_identity({"tracklets": t, "ocr": ocr([])}, META).set_index("tracklet")
    assert r.method[0] == "unanchored" and r.team[0] == -1
    assert bool(r.dropped[1])


def test_manual_override_and_appearance():
    t = tk([[0, "red", 0, 100, 100], [1, "red", 200, 300, 100], [2, "red", 0, 100, 100]])
    o = ocr([[10, "plate", 1, 0, "16091", .9], [10, "plate", 2, 2, "23567", .9]])
    emb = np.array([[1, 0], [0, 1], [.1, 1.0], [.1, 1.0]], dtype=np.float32)
    idx = pd.DataFrame(dict(row=[0, 1, 2, 3], frame=[1, 1, 210, 210], det_id=0, tracklet=[0, 2, 1, 1]))
    r = resolve_identity({"tracklets": t, "ocr": o, "embeddings": emb, "embeddings_index": idx}, META)
    r = r.set_index("tracklet")
    assert r.team[1] == 23567
    r2 = resolve_identity({"tracklets": t, "ocr": o}, META, manual_tags={1: 23567}).set_index("tracklet")
    assert r2.team[1] == 23567 and r2.method[1] == "manual"
