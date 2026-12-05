"""Simple OpenCV tool to correct YOLO labels. Windows-friendly (no extra deps).

  python -m detect.label_review data/real_labels/Q8_pilot [--start 0]

Keys:  d / Right = next   a / Left = prev   (auto-saves on move)
       Tab / Up/Down = select next/prev box   c = cycle class of selected box
       x / Del = delete selected box   s = save   q / Esc = save and quit
       0/1/2 = set class of selected box;  mouse drag = draw new box (uses current class, key 0/1/2
       with nothing selected, or c, changes the "draw class").  Marks meta.json reviewed on quit.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ["robot_red", "robot_blue", "ball"]
COLORS = [(0, 0, 255), (255, 0, 0), (0, 255, 255)]
KEY_NEXT = {ord("d"), 2555904}
KEY_PREV = {ord("a"), 2424832}
KEY_SEL_NEXT = {9, 2490368}
KEY_SEL_PREV = {2621440}
KEY_DEL = {ord("x"), 3014656}


def load_boxes(txt, w, h):
    boxes = []
    if Path(txt).exists():
        for line in Path(txt).read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
                boxes.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def save_boxes(txt, boxes, w, h):
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
        y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    Path(txt).write_text("\n".join(lines) + ("\n" if lines else ""))


def render(img, boxes, sel, draw_cls, name, pos, total, drag=None):
    v = img.copy()
    for i, (c, x1, y1, x2, y2) in enumerate(boxes):
        col = COLORS[int(c) % 3]
        cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), col, 3 if i == sel else 1)
        cv2.putText(v, NAMES[int(c) % 3], (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    if drag:
        cv2.rectangle(v, drag[0], drag[1], COLORS[draw_cls], 1)
    cv2.putText(v, f"{pos + 1}/{total} {name} | draw class: {NAMES[draw_cls]} | boxes {len(boxes)}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return v


class Reviewer:
    def __init__(self, folder, start=0, win="label_review"):
        self.folder = Path(folder)
        self.images = sorted((self.folder / "images").glob("*.jpg")) + sorted((self.folder / "images").glob("*.png"))
        if not self.images:
            raise SystemExit(f"no images in {self.folder / 'images'}")
        (self.folder / "labels").mkdir(exist_ok=True)
        self.i = min(max(start, 0), len(self.images) - 1)
        self.win, self.sel, self.draw_cls, self.drag = win, -1, 0, None
        self.load()

    def load(self):
        self.img = cv2.imread(str(self.images[self.i]))
        self.h, self.w = self.img.shape[:2]
        self.txt = self.folder / "labels" / (self.images[self.i].stem + ".txt")
        self.boxes = load_boxes(self.txt, self.w, self.h)
        self.sel = -1

    def save(self):
        save_boxes(self.txt, self.boxes, self.w, self.h)

    def goto(self, j):
        self.save()
        self.i = min(max(j, 0), len(self.images) - 1)
        self.load()

    def mouse(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag = [(x, y), (x, y)]
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag[1] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.drag:
            (x1, y1), (x2, y2) = self.drag[0], (x, y)
            self.drag = None
            if abs(x2 - x1) > 3 and abs(y2 - y1) > 3:
                self.boxes.append([self.draw_cls, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
                self.sel = len(self.boxes) - 1
            else:  # a click selects the smallest box under the cursor
                hit = [(b[3] - b[1]) * (b[4] - b[2]) for b in self.boxes]
                cand = [k for k, b in enumerate(self.boxes) if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
                self.sel = min(cand, key=lambda k: hit[k]) if cand else -1

    def key(self, k):
        """Handle a key code; returns False to quit. Separated from the GUI for testing."""
        if k in (ord("q"), 27):
            return False
        if k in KEY_NEXT:
            self.goto(self.i + 1)
        elif k in KEY_PREV:
            self.goto(self.i - 1)
        elif k in KEY_SEL_NEXT and self.boxes:
            self.sel = (self.sel + 1) % len(self.boxes)
        elif k in KEY_SEL_PREV and self.boxes:
            self.sel = (self.sel - 1) % len(self.boxes)
        elif k in KEY_DEL and 0 <= self.sel < len(self.boxes):
            self.boxes.pop(self.sel)
            self.sel = -1
        elif k == ord("c"):
            if 0 <= self.sel < len(self.boxes):
                self.boxes[self.sel][0] = (self.boxes[self.sel][0] + 1) % 3
                self.draw_cls = int(self.boxes[self.sel][0])
            else:
                self.draw_cls = (self.draw_cls + 1) % 3
        elif k in (ord("0"), ord("1"), ord("2")):
            c = k - ord("0")
            if 0 <= self.sel < len(self.boxes):
                self.boxes[self.sel][0] = c
            self.draw_cls = c
        elif k == ord("s"):
            self.save()
        return True

    def run(self):
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self.mouse)
        while True:
            cv2.imshow(self.win, render(self.img, self.boxes, self.sel, self.draw_cls,
                                        self.images[self.i].name, self.i, len(self.images), self.drag))
            k = cv2.waitKeyEx(30)
            if k == -1:
                continue
            if not self.key(k):
                break
        self.save()
        cv2.destroyAllWindows()
        mp = self.folder / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            m["reviewed"] = True
            mp.write_text(json.dumps(m, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="dir containing images/ and labels/")
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    Reviewer(a.folder, a.start).run()


if __name__ == "__main__":
    main()
