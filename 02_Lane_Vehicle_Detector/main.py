import argparse
import os
import sys

import cv2

from lane_detector import LaneDetector


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Classical lane-marking detection for dashcam videos."
    )
    parser.add_argument("--input", required=True, help="Input video path.")
    parser.add_argument(
        "--output",
        default="output/lane_detection.mp4",
        help="Output video path."
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display processed frames while saving the output."
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    if not os.path.isfile(args.input):
        print(f"Error: input video does not exist: {args.input}")
        return 1

    capture = cv2.VideoCapture(args.input)
    if not capture.isOpened():
        print(f"Error: could not open video: {args.input}")
        return 1

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 25.0

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        print("Error: could not read video dimensions.")
        capture.release()
        return 1

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )
    if not writer.isOpened():
        print(f"Error: could not create output video: {args.output}")
        capture.release()
        return 1

    detector = LaneDetector()
    frame_count = 0
    print("Processing video...")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            processed = detector.process_frame(frame)
            writer.write(processed)
            frame_count += 1

            if args.display:
                cv2.imshow("Ring Road Lane Detector", processed)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped by user.")
                    break
    finally:
        capture.release()
        writer.release()
        if args.display:
            cv2.destroyAllWindows()

    if frame_count == 0:
        print("Error: no frames were read. Check the video file.")
        return 1

    print(f"Finished: {frame_count} frames processed.")
    print(f"Output saved to: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
