"""Generate a reproducible synthetic fixed-camera parking clip for testing."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample_parking.mp4"
W, H, FPS, FRAMES = 960, 540, 20, 220


def draw_car(frame, x, y, color):
    cv2.rectangle(frame, (x, y), (x + 112, y + 158), color, -1)
    cv2.rectangle(frame, (x + 13, y + 24), (x + 99, y + 130), (45, 55, 65), -1)
    cv2.rectangle(frame, (x + 20, y + 34), (x + 92, y + 78), (100, 130, 145), -1)
    cv2.circle(frame, (x + 12, y + 38), 8, (25, 25, 25), -1)
    cv2.circle(frame, (x + 100, y + 38), 8, (25, 25, 25), -1)
    cv2.circle(frame, (x + 12, y + 135), 8, (25, 25, 25), -1)
    cv2.circle(frame, (x + 100, y + 135), 8, (25, 25, 25), -1)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError("Could not create sample video. Check MP4 codec support.")
    for i in range(FRAMES):
        frame = np.full((H, W, 3), (75, 78, 72), dtype=np.uint8)
        # Parking aisle and bay markings form a static camera background.
        cv2.rectangle(frame, (35, 55), (925, 480), (82, 85, 78), -1)
        for x in (125, 315, 505, 695):
            cv2.rectangle(frame, (x, 165), (x + 160, 365), (82, 85, 78), 2)
        cv2.line(frame, (50, 420), (910, 420), (190, 190, 185), 3)
        # Cars enter sequentially, creating known occupied/free periods.
        if i >= 45: draw_car(frame, 149, 186, (30, 110, 210))
        if i >= 80: draw_car(frame, 339, 186, (40, 160, 80))
        if 110 <= i < 185: draw_car(frame, 529, 186, (180, 90, 40))
        if i >= 145: draw_car(frame, 719, 186, (90, 70, 170))
        # Mild illumination variation tests whether temporal smoothing stabilizes decisions.
        if 125 <= i <= 130:
            frame = cv2.convertScaleAbs(frame, alpha=0.94, beta=0)
        writer.write(frame)
    writer.release()
    print(f"Generated {OUT} ({FRAMES} frames, {FPS} FPS)")

if __name__ == "__main__": main()
