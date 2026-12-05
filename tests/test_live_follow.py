from ingest import live_follow as lf


def test_seg_name_roundtrip():
    assert lf.parse_seg(lf.seg_name(1_800_000_000)) == 1_800_000_000
    assert lf.parse_seg("junk.ts") is None


def test_gaps_and_coverage():
    segs = [(0, 60), (60, 60), (200, 60)]
    assert lf.find_gaps(segs) == [(120, 80)]
    assert lf.covered_time(segs, 0, 260) == 180
    assert lf.covered_time(segs, 100, 210) == 30


def test_backoff():
    b = 0.0
    seq = []
    for _ in range(8):
        b = lf.next_backoff(b)
        seq.append(b)
    assert seq[0] == 2 and seq[-1] == 60
