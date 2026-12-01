import argparse
from pathlib import Path

import cv2
import numpy as np


def order_points(points: np.ndarray) -> np.ndarray:
    """Return four points in top-left, top-right, bottom-right, bottom-left order."""
    rect = np.zeros((4, 2), dtype="float32")
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)
    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    return rect


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points.astype("float32"))
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))

    if max_width < 2 or max_height < 2:
        raise ValueError("Detected page corners are too close together.")

    destination = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1],
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def find_document_contour(image: np.ndarray):
    ratio = image.shape[0] / 500.0
    resized = cv2.resize(image, (int(image.shape[1] / ratio), 500))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 200)

    contours, _ = cv2.findContours(
        edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 1000:
            return approx.reshape(4, 2).astype("float32") * ratio, edges

    return None, edges


def scan_document(image: np.ndarray):
    corners, edges = find_document_contour(image)
    if corners is None:
        raise RuntimeError(
            "Could not detect a four-corner document. Try a clearer photo "
            "with the whole page visible and strong contrast from the background."
        )

    warped = four_point_transform(image, corners)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    scanned = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (5, 5), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )
    return warped, scanned, edges, corners


def main():
    parser = argparse.ArgumentParser(description="Automatic document scanner")
    parser.add_argument("--input", required=True, help="Path to input document photo")
    parser.add_argument("--output", default="results", help="Output directory")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    warped, scanned, edges, corners = scan_document(image)

    cv2.imwrite(str(output_dir / "edges.png"), edges)
    cv2.imwrite(str(output_dir / "perspective_corrected.png"), warped)
    cv2.imwrite(str(output_dir / "scanned.png"), scanned)

    preview = image.copy()
    cv2.polylines(preview, [corners.astype("int32")], True, (0, 255, 0), 3)
    cv2.imwrite(str(output_dir / "detected_corners.png"), preview)

    print(f"Done. Results saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
