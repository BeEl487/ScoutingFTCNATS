"""CLI: .venv/Scripts/python -m pipeline.cli <cmd>. Heavy modules are imported lazily."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def _yaml(p):
    import yaml
    return yaml.safe_load(open(p, encoding="utf-8")) or {}


def _meta(p):
    return json.load(open(p, encoding="utf-8")) if p else {}


def cmd_cut(a):
    from ingest.cut import cut_clip
    cut_clip(a.vod, a.start, a.duration, a.out)


def cmd_calibrate(a):
    from calib import calibrate
    return calibrate.main(a.rest) if hasattr(calibrate, "main") else None


def cmd_export_engine(a):
    from detect.detector import export_engine
    print(export_engine(a.weights, a.imgsz, a.batch))


def _review(a, out_dir):
    from review_ui.render import render_review
    from review_ui.summary import write_summary
    if not a.no_render:
        render_review(a.video, out_dir, _yaml(a.game), _yaml(a.broadcast),
                      start=getattr(a, "start", None), duration=getattr(a, "duration", None))
    print("summary:", write_summary(out_dir))


def cmd_run(a):
    from pipeline.run_match import run_match
    opts = {}
    if a.start is not None:
        opts["start"] = a.start
    if a.duration is not None:
        opts["duration"] = a.duration
    if a.opts:
        opts.update(json.loads(a.opts))
    perf = run_match(a.video, a.out, _yaml(a.game), _yaml(a.broadcast), _meta(a.meta), a.weights, opts)
    print(json.dumps(perf, indent=1, default=str)[:2000])
    _review(a, a.out)


def cmd_analyze(a):
    from pipeline.analyze import analyze
    tags = None
    if a.tags:
        tags = {int(k): int(v) for k, v in json.load(open(a.tags)).items()}
    analyze(a.out, _yaml(a.game), _meta(a.meta), tags)


def cmd_review(a):
    _review(a, a.out)


def cmd_bench(a):
    from tests import bench
    bench.main(a.rest)


def cmd_train(a):
    from ultralytics import YOLO
    model = a.model
    try:
        m = YOLO(model)
    except Exception as e:  # offline: look for a cached/local weight
        cands = [p for pat in ("models/*.pt", "*.pt", "~/.config/Ultralytics/*.pt")
                 for p in Path(".").glob(pat) if p.name != Path(a.out).name]
        cands += list(Path.home().glob(".config/Ultralytics/*.pt"))
        cands += list(Path(sys.prefix).parent.glob("**/yolo*.pt"))
        if not cands:
            raise SystemExit(f"cannot load {model} ({e}) and no cached weights found")
        print(f"WARNING: could not load/download {model} ({e}); falling back to local {cands[0]}")
        m = YOLO(str(cands[0]))
    batch = -1 if str(a.batch) == "auto" else int(a.batch)
    r = m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=batch, amp=True,
                project=str(Path("models").resolve() / "runs"), name="scout_det", exist_ok=True)
    best = Path(getattr(r, "save_dir", Path("models/runs/scout_det"))) / "weights" / "best.pt"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out)
    print("saved", out)


def build_parser():
    p = argparse.ArgumentParser(prog="pipeline.cli")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("cut"); s.add_argument("vod"); s.add_argument("--start", type=float, required=True)
    s.add_argument("--duration", type=float, required=True); s.add_argument("--out", required=True)
    s.set_defaults(f=cmd_cut)

    s = sp.add_parser("calibrate"); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(f=cmd_calibrate)

    s = sp.add_parser("export-engine"); s.add_argument("--weights", default="models/scout_det.pt")
    s.add_argument("--imgsz", type=int, default=1280); s.add_argument("--batch", type=int, default=8)
    s.set_defaults(f=cmd_export_engine)

    def common(s, video=True):
        if video:
            s.add_argument("--video", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--game", default="configs/biobuzz.yaml")
        s.add_argument("--broadcast", default=None)
        s.add_argument("--meta", default=None)

    s = sp.add_parser("run"); common(s); s.add_argument("--weights", default="models/scout_det.pt")
    s.add_argument("--start", type=float); s.add_argument("--duration", type=float)
    s.add_argument("--opts", help="JSON dict of extra run_match opts"); s.add_argument("--no-render", action="store_true")
    s.set_defaults(f=cmd_run)

    s = sp.add_parser("analyze"); common(s, video=False); s.add_argument("--tags", help="JSON {tracklet: team}")
    s.set_defaults(f=cmd_analyze)

    s = sp.add_parser("review"); common(s); s.add_argument("--start", type=float); s.add_argument("--duration", type=float)
    s.add_argument("--no-render", action="store_true"); s.set_defaults(f=cmd_review)

    s = sp.add_parser("bench"); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(f=cmd_bench)

    s = sp.add_parser("train"); s.add_argument("--data", default="data/synth/train/data.yaml")
    s.add_argument("--model", default="yolo11s.pt"); s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--imgsz", type=int, default=1280); s.add_argument("--batch", default="auto")
    s.add_argument("--out", default="models/scout_det.pt"); s.set_defaults(f=cmd_train)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    main()
