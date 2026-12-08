"""Generate sample-traffic.mp4 (demo traffic video, no laptop camera needed).

Uses OpenCV only (already a pipeline dependency):
    python make_sample_traffic.py
Writes sample-traffic.mp4 next to this script's parent folder
(anpr-backend/), which is the pipeline's default VIDEO_SOURCE.
"""
import math
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, SECONDS = 1280, 720, 24, 12
OUT = Path(__file__).resolve().parent / "sample-traffic.mp4"
CARS = [
    (320, 500, 1.05, (45, 45, 190), "TS09EX1234"),    # BGR red
    (660, 470, 0.95, (180, 95, 45), "TS10AB1234"),    # BGR blue
    (985, 505, 1.08, (35, 165, 235), "TS11CD5678"),   # BGR amber
]


def draw_car(frame, cx, cy, scale, color, plate):
    w, h = int(340 * scale), int(190 * scale)
    x0, y0, x1, y1 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
    cv2.ellipse(frame, (cx, y1 + 2), (w // 2 + 10, 20), 0, 0, 360, (35, 35, 35), -1)
    cv2.rectangle(frame, (x0, y0 + int(45 * scale)), (x1, y1), color, -1)
    cv2.rectangle(frame, (x0, y0 + int(45 * scale)), (x1, y1), (20, 20, 20), 4)
    cv2.rectangle(frame, (x0 + int(45 * scale), y0), (x1 - int(45 * scale), y0 + int(85 * scale)), color, -1)
    cv2.rectangle(frame, (x0 + int(45 * scale), y0), (x1 - int(45 * scale), y0 + int(85 * scale)), (20, 20, 20), 4)
    cv2.rectangle(frame, (x0 + int(65 * scale), y0 + int(14 * scale)),
                  (x1 - int(65 * scale), y0 + int(72 * scale)), (75, 55, 35), -1)
    for lx in (x0 + int(22 * scale), x1 - int(72 * scale)):
        cv2.rectangle(frame, (lx, y0 + int(78 * scale)),
                      (lx + int(50 * scale), y0 + int(104 * scale)), (60, 70, 255), -1)
    for wx in (x0 + int(28 * scale), x1 - int(78 * scale)):
        cv2.circle(frame, (wx + int(25 * scale), y1 - int(13 * scale)), int(25 * scale), (15, 15, 15), -1)
        cv2.circle(frame, (wx + int(25 * scale), y1 - int(13 * scale)), int(11 * scale), (170, 170, 170), -1)
    pw, ph = int(285 * scale), int(58 * scale)
    px0, py0 = cx - pw // 2, cy + int(18 * scale)
    cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), (245, 250, 250), -1)
    cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), (10, 10, 10), 4)
    font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.05 * scale, max(2, int(3 * scale))
    (tw, th), _ = cv2.getTextSize(plate, font, fscale, thick)
    cv2.putText(frame, plate, (cx - tw // 2, py0 + ph // 2 + th // 2),
                font, fscale, (5, 5, 5), thick, cv2.LINE_AA)


def main():
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise SystemExit(f"Could not open {OUT} for writing")
    for i in range(FPS * SECONDS):
        t = i / FPS
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (225, 190, 135)  # sky (BGR)
        for x in range(0, W, 160):
            bh = 120 + ((x * 37) % 90)
            cv2.rectangle(frame, (x, 300 - bh), (x + 120, 300), (175, 160, 150), -1)
            for wy in range(300 - bh + 18, 285, 34):
                for wx in range(x + 16, x + 105, 34):
                    cv2.rectangle(frame, (wx, wy), (wx + 18, wy + 20), (245, 235, 220), -1)
        cv2.rectangle(frame, (0, 300), (W, H), (80, 150, 80), -1)
        cv2.fillPoly(frame, [np.array([(0, 720), (260, 350), (1020, 350), (1280, 720)])], (62, 58, 55))
        for top, bottom in [(450, 360), (640, 640), (830, 920)]:
            for s in range(8):
                p = ((s / 8) + t * 0.12) % 1
                y, x = int(355 + p * 350), int(top + (bottom - top) * p)
                cv2.line(frame, (x, y), (x, y + int(8 + p * 42)), (90, 220, 245), int(3 + p * 7))
        cv2.rectangle(frame, (38, 70), (330, 150), (55, 90, 20), -1)
        cv2.rectangle(frame, (38, 70), (330, 150), (255, 255, 255), 4)
        cv2.putText(frame, "Hitech City", (58, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, "TrafficLens AI demo", (58, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        for idx, (cx, cy, scale, color, plate) in enumerate(CARS):
            bob = int(math.sin(t * 2 + idx * 1.7) * 4)
            drift = int(math.sin(t * 0.45 + idx) * 14)
            draw_car(frame, cx + drift, cy + bob, scale, color, plate)
        writer.write(frame)
    writer.release()
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
