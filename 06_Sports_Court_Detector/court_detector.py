"""Classical sports-court line detection and top-down projection."""
from pathlib import Path
import cv2
import numpy as np


def detect_lines(image, method="combined"):
    """Return a binary court-line mask and Hough segments."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 140)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # White paint is bright and weakly saturated; thresholds are configurable
    # so the same pipeline can be tuned for different court lighting.
    white_mask = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 90, 255]))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    if method == "edges":
        line_mask = edges
    elif method == "color":
        line_mask = white_mask
    elif method == "combined":
        # My Improvements: combine color and edge evidence. Color alone can
        # select bright floor patches; edges alone can select texture/noise.
        line_mask = cv2.bitwise_and(white_mask, cv2.dilate(edges, np.ones((3, 3), np.uint8)))
        line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE,
                                     cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    else:
        raise ValueError("method must be edges, color, or combined")

    segments = cv2.HoughLinesP(line_mask, 1, np.pi / 180, threshold=35,
                               minLineLength=25, maxLineGap=18)
    return line_mask, segments


def warp_to_topdown(image, corners, output_size=(900, 600)):
    """Perspective-warp image using corners ordered TL, TR, BR, BL."""
    dst = np.array([[0, 0], [output_size[0]-1, 0],
                    [output_size[0]-1, output_size[1]-1],
                    [0, output_size[1]-1]], dtype=np.float32)
    src = np.asarray(corners, dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, H, output_size), H


def draw_detected_lines(image, segments):
    out = image.copy()
    count = 0 if segments is None else len(segments)
    if segments is not None:
        # OpenCV builds may return HoughLinesP as (N, 1, 4) or (N, 4).
        # Reshape explicitly so drawing works with both output layouts.
        line_segments = np.asarray(segments).reshape(-1, 4)
        for x1, y1, x2, y2 in line_segments:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        count = len(line_segments)
    return out, count


def project_point(point, homography):
    p = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
    q = cv2.perspectiveTransform(p, homography)[0, 0]
    return [float(q[0]), float(q[1])]


def run_experiments(image):
    """Compare edge-only, color-only and combined segmentation on same image."""
    rows = []
    for method in ("edges", "color", "combined"):
        mask, segments = detect_lines(image, method)
        rows.append({"method": method, "line_pixels": int(np.count_nonzero(mask)),
                     "hough_segments": 0 if segments is None else int(len(segments))})
    return rows
