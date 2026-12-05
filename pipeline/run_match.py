"""Pass 1 (GPU): decode -> camera -> detect -> project -> track -> embeddings/OCR -> raw Parquet; then analyze."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common.geometry import project
from common.store import MatchStore
from ingest.overlay import parse_clock, parse_score
from ingest.video import VideoReader

DEFAULTS = dict(batch=8, imgsz=1280, conf=0.25, half=True, gpu_decode=True, embed_every=3, plate_every=5,
                overlay_every=15, crop_every=15, ocr=True, embed=True, max_frames=None, start=None,
                duration=None, run_analysis=True, refine_every=5, ocr_gpu=True,
                robot_tracker_cls=None, ball_tracker_cls=None)


class _GpuSampler(threading.Thread):
    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period, self.samples, self._stop_evt = period, [], threading.Event()
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nv = None

    def run(self):
        if not self.nv:
            return
        t0 = time.time()
        while not self._stop_evt.wait(self.period):
            try:
                u = self.nv.nvmlDeviceGetUtilizationRates(self.h)
                m = self.nv.nvmlDeviceGetMemoryInfo(self.h)
                self.samples.append(dict(t=round(time.time() - t0, 2), util=u.gpu, mem_mb=m.used // 2**20))
            except Exception:
                pass

    def stop(self):
        self._stop_evt.set()


def _crop(img, x1, y1, x2, y2, pad=0):
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    x2, y2 = min(w, int(x2) + pad), min(h, int(y2) + pad)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img[y1:y2, x1:x2]


def _roi(img, box):
    x, y, w, h = [int(v) for v in box]
    H, W = img.shape[:2]
    x, y = max(0, x), max(0, y)
    c = img[y:min(H, y + h), x:min(W, x + w)]
    if c.size == 0:
        return None
    c = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    return cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def run_match(video, out_dir, game_cfg, broadcast_cfg, match_meta, weights, opts=None) -> dict:
    o = {**DEFAULTS, **(opts or {})}
    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    store = MatchStore(out_dir)

    if o["robot_tracker_cls"] is None or o["ball_tracker_cls"] is None:
        from track.tracker import BallTracker, RobotTracker
        o["robot_tracker_cls"] = o["robot_tracker_cls"] or RobotTracker
        o["ball_tracker_cls"] = o["ball_tracker_cls"] or BallTracker

    from calib.camera import CameraModel
    from detect.detector import Detector
    cam = CameraModel(broadcast_cfg, refine_every=o["refine_every"],
                      field_w=game_cfg.get("field", {}).get("width_in", 144),
                      field_h=game_cfg.get("field", {}).get("height_in", 144))
    det = Detector(weights, imgsz=o["imgsz"], half=o["half"], conf=o["conf"], batch=o["batch"])
    embedder = None
    if o["embed"]:
        from detect.embed import Embedder
        embedder = Embedder()
    ocr = None
    if o["ocr"]:
        from common.ocr import OCRWorker
        ocr = OCRWorker(gpu=o["ocr_gpu"])

    reader = VideoReader(video, start=o["start"], duration=o["duration"], gpu=o["gpu_decode"])
    fps = reader.fps
    rt = o["robot_tracker_cls"](fps)
    bt = o["ball_tracker_cls"](fps)
    classes = game_cfg.get("classes", ["robot_red", "robot_blue", "ball"])
    cls_alliance = {i: c.split("_")[1] for i, c in enumerate(classes) if c.startswith("robot_")}
    ball_cls = classes.index("ball") if "ball" in classes else 2
    gfrac = float(broadcast_cfg.get("robot_ground_frac", 0.5))
    ov = broadcast_cfg.get("overlay", {}) or {}
    vod_off = float(match_meta.get("vod_start_s", 0.0)) + float(o["start"] or 0.0)

    sampler = _GpuSampler()
    sampler.start()
    stage = dict(decode=0.0, camera=0.0, detect=0.0, track=0.0, embed=0.0, ocr_submit=0.0, crops=0.0)
    pool = ThreadPoolExecutor(max_workers=4)
    emb_rows, emb_index, emb_list = [], [], []
    overlay_by_frame: dict = {}
    robot_id = ball_id = 0
    n_frames = 0
    t_start = time.perf_counter()

    def flush_batch(batch):
        nonlocal robot_id, ball_id
        wide_idx = [k for k, b in enumerate(batch) if b["wide"]]
        t0 = time.perf_counter()
        dets = det([batch[k]["img"] for k in wide_idx]) if wide_idx else []
        dt = (time.perf_counter() - t0) * 1000
        stage["detect"] += dt
        per = dt / max(1, len(wide_idx))
        dmap = dict(zip(wide_idx, dets))
        crops_for_embed = []
        for k, b in enumerate(batch):
            f, img, H = b["frame"], b["img"], b["H"]
            t0 = time.perf_counter()
            rdets, bdets = [], []
            if k in dmap:
                d = dmap[k]
                xy, cf, cl = d["xyxy"], d["conf"], d["cls"]
                rmask = np.isin(cl, list(cls_alliance))
                bmask = cl == ball_cls
                if rmask.any():
                    bx = xy[rmask]
                    g = np.stack([(bx[:, 0] + bx[:, 2]) / 2, bx[:, 1] + gfrac * (bx[:, 3] - bx[:, 1])], 1)
                    fld = project(np.linalg.inv(H), g)
                    for j, (bb, c, cc, gg, ff) in enumerate(zip(bx, cf[rmask], cl[rmask], g, fld)):
                        rdets.append(dict(det_id=robot_id, alliance=cls_alliance[int(cc)], fx=float(ff[0]),
                                          fy=float(ff[1]), conf=float(c), box=bb, g=gg))
                        robot_id += 1
                if bmask.any():
                    bx = xy[bmask]
                    cxy = np.stack([(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2], 1)
                    fld = project(np.linalg.inv(H), cxy)
                    for bb, c, cc, ff in zip(bx, cf[bmask], cxy, fld):
                        bdets.append(dict(det_id=ball_id, cx=float(cc[0]), cy=float(cc[1]), conf=float(c),
                                          box=bb, fx=float(ff[0]), fy=float(ff[1])))
                        ball_id += 1
            rres = rt.update(f, [dict(det_id=r["det_id"], alliance=r["alliance"], fx=r["fx"], fy=r["fy"],
                                      conf=r["conf"]) for r in rdets])
            bres = bt.update(f, [dict(det_id=r["det_id"], cx=r["cx"], cy=r["cy"], conf=r["conf"])
                                 for r in bdets])
            stage["track"] += (time.perf_counter() - t0) * 1000
            nan = float("nan")
            for r in rdets:
                kr = rres.get(r["det_id"], {}) if rres else {}
                x1, y1, x2, y2 = [float(v) for v in r["box"]]
                tr = int(kr.get("tracklet", -1))
                store.add("robot_dets", dict(frame=f, det_id=r["det_id"], alliance=r["alliance"], conf=r["conf"],
                                             x1=x1, y1=y1, x2=x2, y2=y2, gx=float(r["g"][0]), gy=float(r["g"][1]),
                                             fx=r["fx"], fy=r["fy"], tracklet=tr, kf_fx=kr.get("kf_fx", nan),
                                             kf_fy=kr.get("kf_fy", nan), kf_vx=kr.get("kf_vx", nan),
                                             kf_vy=kr.get("kf_vy", nan)))
                crop = None
                if (embedder and f % o["embed_every"] == 0) or (ocr and f % o["plate_every"] == 0) \
                        or (tr >= 0 and f % o["crop_every"] == 0):
                    crop = _crop(img, x1, y1, x2, y2)
                if crop is None:
                    continue
                if embedder and f % o["embed_every"] == 0:
                    crops_for_embed.append((f, r["det_id"], tr, crop))
                if ocr and f % o["plate_every"] == 0:
                    t1 = time.perf_counter()
                    ocr.submit(dict(frame=f, det_id=r["det_id"], tracklet=tr), crop, "plate")
                    stage["ocr_submit"] += (time.perf_counter() - t1) * 1000
                if tr >= 0 and f % o["crop_every"] == 0:
                    pool.submit(cv2.imwrite, str(out_dir / "crops" / f"{tr}_{f}.jpg"), crop.copy())
            for r in bdets:
                kb = bres.get(r["det_id"], {}) if bres else {}
                x1, y1, x2, y2 = [float(v) for v in r["box"]]
                store.add("ball_dets", dict(frame=f, det_id=r["det_id"], conf=r["conf"], x1=x1, y1=y1, x2=x2,
                                            y2=y2, cx=r["cx"], cy=r["cy"], fx=r["fx"], fy=r["fy"],
                                            track=int(kb.get("track", -1)), kf_cx=kb.get("kf_cx", nan),
                                            kf_cy=kb.get("kf_cy", nan), kf_vx=kb.get("kf_vx", nan),
                                            kf_vy=kb.get("kf_vy", nan)))
            if ocr and ov and f % o["overlay_every"] == 0:
                for kind, name in (("overlay_clock", "clock"), ("overlay_red", "red_score"),
                                   ("overlay_blue", "blue_score")):
                    if name in ov:
                        roi = _roi(img, ov[name])
                        if roi is not None:
                            ocr.submit(dict(frame=f, det_id=-1, tracklet=-1), roi, kind)
            store.add("frames", dict(frame=f, t=b["t"], vod_t=vod_off + b["t"], is_wide=bool(b["wide"]),
                                     cam_inliers=int(b["inl"]),
                                     H_f2i=[float(v) for v in H.ravel()] if (H is not None and b["wide"]) else None,
                                     decode_ms=b["decode_ms"], detect_ms=per if k in dmap else 0.0))
        if embedder and crops_for_embed:
            t0 = time.perf_counter()
            E = embedder([c[3] for c in crops_for_embed])
            stage["embed"] += (time.perf_counter() - t0) * 1000
            base = sum(len(e) for e in emb_list)
            emb_list.append(E.astype(np.float16))
            for j, (f, did, tr, _) in enumerate(crops_for_embed):
                emb_index.append(dict(row=base + j, frame=f, det_id=did, tracklet=tr))

    batch = []
    t_last = time.perf_counter()
    for f, t, img in reader:
        now = time.perf_counter()
        dec_ms = (now - t_last) * 1000
        stage["decode"] += dec_ms
        t0 = time.perf_counter()
        H, wide, inl = cam.update(f, img)
        stage["camera"] += (time.perf_counter() - t0) * 1000
        batch.append(dict(frame=f, t=t, img=img, H=H, wide=bool(wide and H is not None), inl=inl,
                          decode_ms=dec_ms))
        n_frames += 1
        if len(batch) >= o["batch"]:
            flush_batch(batch)
            batch = []
        if o["max_frames"] and n_frames >= o["max_frames"]:
            break
        t_last = time.perf_counter()
    if batch:
        flush_batch(batch)

    store.add_many("tracklets", rt.finalize() or [])
    try:
        bt.finalize()
    except Exception:
        pass

    ocr_rows = []
    if ocr:
        ocr.join()
        ocr_rows = ocr.results()
        ocr.close()
    pool.shutdown(wait=True)
    store.add_many("ocr", [dict(frame=r["frame"], kind=r["kind"], det_id=r["det_id"], tracklet=r["tracklet"],
                                text=r["text"], conf=r["conf"]) for r in ocr_rows])
    for r in ocr_rows:
        if r["kind"].startswith("overlay"):
            d = overlay_by_frame.setdefault(r["frame"], {})
            if r["kind"] == "overlay_clock":
                d["clock_s"] = parse_clock(r["text"])
            elif r["kind"] == "overlay_red":
                d["red_score"] = parse_score(r["text"])
            else:
                d["blue_score"] = parse_score(r["text"])
    nan = float("nan")
    for f in sorted(overlay_by_frame):
        d = overlay_by_frame[f]
        store.add("overlay", dict(frame=f, t=f / fps, clock_s=d.get("clock_s", nan),
                                  red_score=d.get("red_score", nan), blue_score=d.get("blue_score", nan)))
    if emb_list:
        store.save_npy("embeddings", np.concatenate(emb_list, 0))
    else:
        store.save_npy("embeddings", np.zeros((0, 512), np.float16))
    store.add_many("embeddings_index", emb_index)
    # make sure empty-but-expected tables exist with columns
    import pandas as pd
    store.flush()
    for tname, cols in dict(robot_dets=["frame", "det_id"], ball_dets=["frame", "det_id"],
                            ocr=["frame", "kind", "det_id", "tracklet", "text", "conf"],
                            overlay=["frame", "t", "clock_s", "red_score", "blue_score"],
                            embeddings_index=["row", "frame", "det_id", "tracklet"]).items():
        p = out_dir / f"{tname}.parquet"
        if not p.exists():
            pd.DataFrame({c: [] for c in cols}).to_parquet(p, index=False)

    sampler.stop()
    wall = time.perf_counter() - t_start
    util = [s["util"] for s in sampler.samples]
    perf = dict(frames=n_frames, wall_s=wall, fps=n_frames / wall if wall else 0.0,
                stage_ms_total={k: round(v, 1) for k, v in stage.items()},
                stage_ms_per_frame={k: round(v / max(1, n_frames), 3) for k, v in stage.items()},
                gpu_util_mean=float(np.mean(util)) if util else None,
                gpu_util_max=max(util) if util else None,
                gpu_mem_mb_max=max((s["mem_mb"] for s in sampler.samples), default=None),
                gpu_samples=sampler.samples[::max(1, len(sampler.samples) // 200)],
                precision=det.precision, model=str(weights), batch=o["batch"], imgsz=o["imgsz"],
                decode="nvdec" if reader.used_gpu else "cpu", ocr_dropped=getattr(ocr, "dropped", 0),
                n_robot_dets=robot_id, n_ball_dets=ball_id)
    (out_dir / "perf.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")

    if o["run_analysis"]:
        try:
            from pipeline.analyze import analyze
        except ImportError:
            analyze = None
        if analyze:
            analyze(out_dir, game_cfg, match_meta)
    return perf
