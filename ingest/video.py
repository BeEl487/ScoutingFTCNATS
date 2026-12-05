"""Video probing and ffmpeg-pipe frame reader (NVDEC with CPU fallback)."""
from __future__ import annotations

import json
import queue
import subprocess
import threading

import numpy as np


def probe(path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_packets,codec_name:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    num, den = (s.get("avg_frame_rate") or s["r_frame_rate"]).split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    if fps <= 0:
        num, den = s["r_frame_rate"].split("/")
        fps = float(num) / float(den)
    dur = float(j.get("format", {}).get("duration") or 0.0)
    nb = int(s.get("nb_read_packets") or round(dur * fps))
    return dict(width=int(s["width"]), height=int(s["height"]), fps=fps, duration=dur,
                n_frames=nb, codec=s.get("codec_name"))


class VideoReader:
    """Iterate (frame_idx, t, bgr). frame_idx counts from 0 at the start of the requested range."""

    def __init__(self, path, start=None, duration=None, gpu=True, queue_size=32):
        self.path = str(path)
        self.start = start
        self.duration = duration
        self.gpu = gpu
        self.info = probe(path)
        self.fps = self.info["fps"]
        self.width, self.height = self.info["width"], self.info["height"]
        self.queue_size = queue_size
        self.used_gpu = False
        self._proc = None

    def _cmd(self, gpu):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if gpu:
            cmd += ["-hwaccel", "cuda"]
        if self.start:
            cmd += ["-ss", f"{self.start:.3f}"]
        cmd += ["-i", self.path]
        if self.duration:
            cmd += ["-t", f"{self.duration:.3f}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-vsync", "0", "-an", "pipe:1"]
        return cmd

    def _start(self, gpu):
        return subprocess.Popen(self._cmd(gpu), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                bufsize=1 << 24)

    def __iter__(self):
        w, h = self.width, self.height
        nbytes = w * h * 3
        q: queue.Queue = queue.Queue(maxsize=self.queue_size)
        stop = threading.Event()
        state = {"gpu": self.gpu}

        def reader():
            gpu = state["gpu"]
            try:
                while True:
                    proc = self._start(gpu)
                    self._proc = proc
                    n = 0
                    while not stop.is_set():
                        # readinto a preallocated buffer: pipe reads are short on Windows and
                        # `bytes +=` re-copies the whole frame per chunk (was capping decode at ~3 fps)
                        buf = bytearray(nbytes)
                        mv = memoryview(buf)
                        got = 0
                        while got < nbytes:
                            k = proc.stdout.readinto(mv[got:])
                            if not k:
                                break
                            got += k
                        if got < nbytes:
                            break
                        arr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                        q.put(arr)
                        n += 1
                    if stop.is_set():
                        proc.kill()
                        return
                    proc.wait()
                    if n == 0 and gpu:      # NVDEC failed -> CPU fallback
                        gpu = False
                        continue
                    self.used_gpu = gpu
                    return
            finally:
                q.put(None)

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        i = 0
        try:
            while True:
                arr = q.get()
                if arr is None:
                    break
                yield i, i / self.fps, arr
                i += 1
        finally:
            stop.set()
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass
            if self._proc and self._proc.poll() is None:
                self._proc.kill()
            th.join(timeout=5)
