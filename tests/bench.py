"""A/B benchmark: PyTorch FP32 baseline vs FP16 .pt vs TensorRT FP16 .engine on one clip segment.

  .venv/Scripts/python -m pipeline.cli bench --video clip.mp4 --weights models/scout_det.pt \
      --start 0 --duration 20 --out outputs/bench [--full ...]
Writes bench.md / bench.json. Flags accuracy loss beyond tolerance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

TOL = {"recall": 0.98, "precision": 0.98, "max_pos_diff_px": 4.0}


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def agreement(base, opt, iou_thr=0.5):
    """base/opt: lists (per frame) of dict(xyxy, conf, cls). Optimised-vs-baseline recall/precision."""
    from scipy.optimize import linear_sum_assignment
    tp = nb = no = 0
    diffs = []
    for b, o in zip(base, opt):
        bx, ox = np.asarray(b["xyxy"]).reshape(-1, 4), np.asarray(o["xyxy"]).reshape(-1, 4)
        nb += len(bx); no += len(ox)
        if len(bx) and len(ox):
            M = iou_matrix(bx, ox)
            M[np.asarray(b["cls"])[:, None] != np.asarray(o["cls"])[None, :]] = 0
            r, c = linear_sum_assignment(-M)
            for i, j in zip(r, c):
                if M[i, j] >= iou_thr:
                    tp += 1
                    cb = np.array([(bx[i, 0] + bx[i, 2]) / 2, (bx[i, 1] + bx[i, 3]) / 2])
                    co = np.array([(ox[j, 0] + ox[j, 2]) / 2, (ox[j, 1] + ox[j, 3]) / 2])
                    diffs.append(float(np.hypot(*(cb - co))))
    return {"recall": tp / max(nb, 1), "precision": tp / max(no, 1), "n_base": nb, "n_opt": no,
            "mean_pos_diff_px": float(np.mean(diffs)) if diffs else 0.0,
            "max_pos_diff_px": float(np.max(diffs)) if diffs else 0.0}


def event_diff(ev_a, ev_b, tol=0.5):
    out = {}
    for ty in sorted(set(ev_a["type"]) | set(ev_b["type"])):
        a = ev_a[ev_a["type"] == ty]; b = ev_b[ev_b["type"] == ty]
        used, m = set(), 0
        for _, r in a.iterrows():
            for i, q in b.iterrows():
                if i not in used and q["team"] == r["team"] and abs(q["t"] - r["t"]) <= tol:
                    used.add(i); m += 1; break
        out[ty] = {"base": len(a), "opt": len(b), "matched": m}
    return out


def load_frames(video, start, duration, max_frames):
    from review_ui.render import _reader
    fr = []
    for fi, t, img in _reader(video):
        if start is not None and t < start:
            continue
        if duration is not None and t > (start or 0) + duration:
            break
        fr.append(img)
        if len(fr) >= max_frames:
            break
    return fr


def run_variant(name, weights, half, frames, imgsz, batch):
    import torch
    from detect.detector import Detector
    det = Detector(weights, imgsz=imgsz, half=half, conf=0.15, batch=batch)
    det(frames[:batch])  # warmup
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = []
    for i in range(0, len(frames), batch):
        out += det(frames[i:i + batch])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mem = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    return out, {"variant": name, "fps": len(frames) / dt, "detect_ms_per_frame": 1000 * dt / len(frames),
                 "gpu_mem_mb_peak": mem}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--weights", default="models/scout_det.pt")
    ap.add_argument("--engine", default=None); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--duration", type=float, default=20); ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--out", default="outputs/bench")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frames = load_frames(a.video, a.start, a.duration, a.max_frames)
    decode_ms = 1000 * (time.perf_counter() - t0) / max(len(frames), 1)
    variants = [("pt_fp32 (baseline)", a.weights, False), ("pt_fp16", a.weights, True)]
    eng = Path(a.engine) if a.engine else Path(a.weights).with_suffix(".engine")
    if eng.exists():
        variants.append(("trt_fp16", str(eng), True))
    res, base = [], None
    for name, w, half in variants:
        dets, perf = run_variant(name, w, half, frames, a.imgsz, a.batch)
        perf["decode_ms_per_frame"] = decode_ms
        if base is None:
            base = dets
        else:
            perf["agreement"] = agreement(base, dets)
            ag = perf["agreement"]
            perf["flags"] = [f"{k} {ag[k]:.3f} < {TOL[k]}" for k in ("recall", "precision") if ag[k] < TOL[k]]
            if ag["max_pos_diff_px"] > TOL["max_pos_diff_px"]:
                perf["flags"].append(f"max_pos_diff_px {ag['max_pos_diff_px']:.1f} > {TOL['max_pos_diff_px']}")
        res.append(perf)
    json.dump({"n_frames": len(frames), "tolerance": TOL, "variants": res}, open(out / "bench.json", "w"), indent=1)
    L = [f"# Bench ({len(frames)} frames)\n",
         "| variant | fps | detect ms/frame | GPU MB | recall vs base | precision vs base | max pos diff px | flags |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res:
        g = r.get("agreement", {})
        L.append(f"| {r['variant']} | {r['fps']:.1f} | {r['detect_ms_per_frame']:.1f} | {r['gpu_mem_mb_peak']:.0f} | "
                 f"{g.get('recall', 1):.3f} | {g.get('precision', 1):.3f} | {g.get('max_pos_diff_px', 0):.1f} | "
                 f"{'; '.join(r.get('flags', [])) or 'OK'} |")
    L.append(f"\nDecode: {decode_ms:.1f} ms/frame. Event diff: run full pipeline per weights and use "
             "tests.bench.event_diff on the events.parquet files.")
    (out / "bench.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
