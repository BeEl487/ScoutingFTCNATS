"""easyocr on a worker thread."""
from __future__ import annotations

import queue
import threading


class OCRWorker:
    ALLOW = {"plate": "0123456789", "overlay_clock": "0123456789:", "overlay_red": "0123456789",
             "overlay_blue": "0123456789"}

    def __init__(self, gpu: bool = True, max_queue: int = 256, lazy: bool = True):
        self.gpu = gpu
        self._in: queue.Queue = queue.Queue(maxsize=max_queue)
        self._out: list = []
        self._lock = threading.Lock()
        self._reader = None
        self._stop = False
        self.dropped = 0
        self.busy_s = 0.0
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=self.gpu, verbose=False)
        return self._reader

    def _run(self):
        import time
        while True:
            item = self._in.get()
            if item is None:
                self._in.task_done()
                return
            key, img, kind = item
            t0 = time.perf_counter()
            try:
                res = self._get_reader().readtext(img, allowlist=self.ALLOW.get(kind), detail=1,
                                                  paragraph=False)
                if res:
                    best = max(res, key=lambda r: r[2])
                    text = "".join(r[1] for r in sorted(res, key=lambda r: r[0][0][0]))
                    conf = float(best[2])
                else:
                    text, conf = "", 0.0
            except Exception:
                text, conf = "", 0.0
            self.busy_s += time.perf_counter() - t0
            with self._lock:
                self._out.append({**key, "kind": kind, "text": text, "conf": conf})
            self._in.task_done()

    def submit(self, key: dict, img, kind: str) -> bool:
        try:
            self._in.put_nowait((key, img.copy(), kind))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def results(self) -> list:
        """Drain and return finished results."""
        with self._lock:
            out, self._out = self._out, []
        return out

    def join(self):
        self._in.join()

    def close(self):
        self._in.put(None)
        self._th.join(timeout=60)
