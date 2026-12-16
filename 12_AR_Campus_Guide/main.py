from pathlib import Path
import argparse
import cv2
from src.ar_guide import generate_demo_assets, run

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Marker-based AR museum/campus guide")
    parser.add_argument("--input", help="Optional path to an image or video frame")
    parser.add_argument("--generate-demo", action="store_true", help="Generate printable markers and sample scene")
    args = parser.parse_args()
    if args.generate_demo:
        print(f"Generated demo scene: {generate_demo_assets()}")
        return
    output, report = run(Path(args.input) if args.input else None)
    print(f"Saved annotated result: {output}")
    print(f"Detected markers: {report['detected_marker_count']}")
    for marker in report["markers"]:
        print(f"  ID {marker['marker_id']}: {marker['title']} | pose solved: {marker['pose_solved']}")


if __name__ == "__main__":
    main()
