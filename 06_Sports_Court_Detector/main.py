from pathlib import Path
import argparse, json
import cv2
import numpy as np
from court_detector import detect_lines, draw_detected_lines, warp_to_topdown, run_experiments

ROOT = Path(__file__).resolve().parent


def make_demo_image(path):
    """Create a clearly labelled synthetic perspective court for smoke testing."""
    w, h = 960, 640
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:] = (65, 115, 65)
    # Draw court in a flat plane, then project it into a perspective quadrilateral.
    flat = np.zeros((600, 900, 3), np.uint8); flat[:] = (65, 115, 65)
    cv2.rectangle(flat, (35, 35), (865, 565), (245, 245, 245), 8)
    cv2.line(flat, (450, 35), (450, 565), (245, 245, 245), 6)
    cv2.circle(flat, (450, 300), 85, (245, 245, 245), 6)
    cv2.rectangle(flat, (35, 185), (170, 415), (245, 245, 245), 6)
    cv2.rectangle(flat, (730, 185), (865, 415), (245, 245, 245), 6)
    src = np.float32([[0,0],[899,0],[899,599],[0,599]])
    dst = np.float32([[180,90],[790,55],[900,555],[70,570]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(flat, H, (w,h))
    cv2.imwrite(str(path), warped)
    return warped, dst.tolist()


def main():
    ap = argparse.ArgumentParser(description="Sports Court Line Detector")
    ap.add_argument("--image", default="data/demo_court_synthetic.jpg")
    ap.add_argument("--experiments", action="store_true")
    args = ap.parse_args()
    image_path = ROOT / args.image
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not image_path.exists():
        image, corners = make_demo_image(image_path)
        (ROOT / "data/demo_corners.json").write_text(json.dumps(corners, indent=2))
    else:
        image = cv2.imread(str(image_path))
        if image is None: raise SystemExit(f"Could not read image: {image_path}")
        corner_file = ROOT / "data/demo_corners.json"
        if not corner_file.exists():
            raise SystemExit("For a real photo, create data/court_corners.json with 4 points ordered TL, TR, BR, BL; update main.py to use it.")
        corners = json.loads(corner_file.read_text())

    (ROOT / "output").mkdir(parents=True, exist_ok=True)
    mask, segments = detect_lines(image, "combined")
    overlay, count = draw_detected_lines(image, segments)
    topdown, H = warp_to_topdown(image, corners)
    cv2.imwrite(str(ROOT / "output/line_mask.png"), mask)
    cv2.imwrite(str(ROOT / "output/detected_lines.jpg"), overlay)
    cv2.imwrite(str(ROOT / "output/topdown_view.jpg"), topdown)
    report = {"input": str(image_path.relative_to(ROOT)), "method": "combined",
              "hough_segments": count, "topdown_size": [900, 600]}
    (ROOT / "output/run_report.json").write_text(json.dumps(report, indent=2))
    if args.experiments:
        results = run_experiments(image)
        (ROOT / "output/segmentation_experiment.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))
    print(f"Saved outputs. Hough line segments: {count}")

if __name__ == "__main__": main()
