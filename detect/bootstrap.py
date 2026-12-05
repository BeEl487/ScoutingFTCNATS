"""Bootstrap detector for real broadcast footage, before a trained YOLO exists.

Fixed camera -> robots = foreground vs. a median "empty field" background inside the field
polygon; balls = yellow colour blobs; alliance = red vs blue pixels in the robot box.
Same call interface as detect.detector.Detector, so pipeline.run_match can use it unchanged.
Its output doubles as pseudo-labels for training the real detector.
"""
import cv2
import numpy as np
import torch

from ingest.video import VideoReader


def median_background(video, n=60, start=None, duration=None):
    # let ffmpeg pick ~n evenly spaced frames (fast seek), never decode/pipe the whole clip
    import subprocess
    from ingest.video import probe
    info = probe(video)
    w, h = info["width"], info["height"]
    dur = float(duration or subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True).stdout.strip() or 60)
    t0 = float(start or 0)
    frames = []
    for k in range(n):
        t = t0 + (k + 0.5) * dur / n
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        if len(raw) == w * h * 3:
            frames.append(np.frombuffer(raw, np.uint8).reshape(h, w, 3))
    stack = torch.from_numpy(np.stack(frames)).cuda()
    bg = stack.median(dim=0).values.cpu().numpy()
    del stack
    torch.cuda.empty_cache()
    return bg


class BootstrapDetector:
    precision = "bootstrap-cv"

    def __init__(self, background, field_poly_px, robot_min_area=2500, ball_area=(60, 1500),
                 diff_thresh=45, up_extend_px=90, mask_band=(0, 260)):
        self.bg = torch.from_numpy(background.astype(np.int16)).cuda()
        h, w = background.shape[:2]
        poly = np.asarray(field_poly_px, np.float32)
        # robots stick up above the far wall line: extend the polygon upward a bit
        top = poly.copy()
        top[:, 1] -= up_extend_px
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
        cv2.fillPoly(mask, [cv2.convexHull(np.vstack([poly, top]).astype(np.int32))], 255)
        mask[mask_band[0]:mask_band[1]] = 0  # broadcast overlay band
        self.field_mask = mask
        self.mask_t = torch.from_numpy(mask > 0).cuda()
        self.robot_min_area = robot_min_area
        self.ball_area = ball_area
        self.diff_thresh = diff_thresh

    S = 2  # work at half resolution; boxes are scaled back to full-res pixels

    def _one(self, img, fg):
        S = self.S
        img = cv2.resize(img, (img.shape[1] // S, img.shape[0] // S), interpolation=cv2.INTER_AREA)
        fmask = self.field_mask_s
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (18, 110, 140), (38, 255, 255)) & fmask
        out_b, out_c, out_k = [], [], []
        # balls (vectorised filter over component stats)
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(yellow, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        st = st[1:]
        if len(st):
            a, w, h = st[:, 4], st[:, 2], np.maximum(st[:, 3], 1)
            ok = (a >= self.ball_area[0] / S**2) & (a <= self.ball_area[1] / S**2) & (w / h > 0.5) & (w / h < 2.0)
            b = st[ok][:, :4].astype(np.float32)
            b[:, 2:] += b[:, :2]
            out_b.append(b * S); out_c.append(np.full(len(b), 0.6, np.float32)); out_k.append(np.full(len(b), 2))
        # robots: foreground minus yellow balls
        fg = fg & ~cv2.dilate(yellow, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        red = cv2.inRange(hsv, (0, 120, 90), (8, 255, 255)) | cv2.inRange(hsv, (170, 120, 90), (180, 255, 255))
        blue = cv2.inRange(hsv, (100, 140, 80), (125, 255, 255))
        n, _, st, _ = cv2.connectedComponentsWithStats(fg)
        H = img.shape[0]
        rb, rc, rk = [], [], []
        for x, y, w, h, a in st[1:]:
            if a < self.robot_min_area / S**2 * (0.4 + 0.6 * y / H) or w > 450 // S or h > 400 // S:
                continue
            r = int(np.count_nonzero(red[y:y + h, x:x + w]))
            bl = int(np.count_nonzero(blue[y:y + h, x:x + w]))
            if r + bl < 40 // S**2:
                continue
            rb.append([x * S, y * S, (x + w) * S, (y + h) * S]); rc.append(min(0.95, 0.4 + (r + bl) * S**2 / 4000)); rk.append(0 if r >= bl else 1)
        if rb:
            out_b.append(np.array(rb, np.float32)); out_c.append(np.array(rc, np.float32)); out_k.append(np.array(rk))
        if not out_b:
            return dict(xyxy=np.zeros((0, 4), np.float32), conf=np.zeros(0, np.float32), cls=np.zeros(0, np.int64))
        return dict(xyxy=np.concatenate(out_b), conf=np.concatenate(out_c), cls=np.concatenate(out_k).astype(np.int64))

    def __call__(self, frames):
        if not frames:
            return []
        if not hasattr(self, "field_mask_s"):
            from concurrent.futures import ThreadPoolExecutor
            h, w = self.field_mask.shape
            self.field_mask_s = cv2.resize(self.field_mask, (w // self.S, h // self.S), interpolation=cv2.INTER_NEAREST)
            self._pool = ThreadPoolExecutor(max_workers=6)  # cv2 releases the GIL
        x = torch.from_numpy(np.stack(frames)).cuda().to(torch.int16)
        diff = (x - self.bg).abs().sum(dim=3) > self.diff_thresh * 3 // 2
        fg = ((diff & self.mask_t)[:, ::self.S, ::self.S].to(torch.uint8) * 255).cpu().numpy()
        return list(self._pool.map(lambda k: self._one(frames[k], fg[k]), range(len(frames))))
