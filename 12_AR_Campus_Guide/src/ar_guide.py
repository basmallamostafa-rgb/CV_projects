"""Marker-based AR guide using ArUco detection, solvePnP, and anchored overlays."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
MARKER_LENGTH_M = 0.08

# Different marker IDs trigger different exhibit information; this extends the
# catalog's single-known-marker baseline into a small multi-stop campus guide.
MARKER_CONTENT = {
    0: {"title": "MSA Campus", "body": "Welcome to the campus guide."},
    1: {"title": "Engineering Faculty", "body": "Computer and engineering programs."},
}


def aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def generate_demo_assets():
    """Create printable marker images and a perspective-view synthetic test scene."""
    DATA.mkdir(parents=True, exist_ok=True)
    marker_size = 300
    markers = []
    for marker_id in MARKER_CONTENT:
        marker = cv2.aruco.generateImageMarker(aruco_dictionary(), marker_id, marker_size)
        marker_path = DATA / f"marker_{marker_id}.png"
        cv2.imwrite(str(marker_path), marker)
        markers.append(marker)

    # A synthetic wall is used so the project can be tested without a camera.
    scene = np.full((720, 1100, 3), (218, 224, 230), dtype=np.uint8)
    cv2.rectangle(scene, (0, 0), (1099, 719), (205, 214, 220), 18)
    placements = [
        (markers[0], np.float32([[130, 255], [440, 230], [455, 550], [145, 570]])),
        (markers[1], np.float32([[625, 290], [910, 315], [895, 595], [610, 570]])),
    ]
    for marker, dst in placements:
        h, w = marker.shape
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        homography = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(marker, homography, (scene.shape[1], scene.shape[0]))
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), homography,
                                   (scene.shape[1], scene.shape[0]))
        scene[mask > 0] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask > 0]
    cv2.imwrite(str(DATA / "sample_scene.jpg"), scene)
    return DATA / "sample_scene.jpg"


def camera_model(width, height):
    # Approximate intrinsics for the synthetic demo. Replace with calibrated
    # camera values when using footage from a real device.
    focal = float(max(width, height))
    matrix = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)
    distortion = np.zeros((5, 1), dtype=np.float32)
    return matrix, distortion


def marker_object_points(length):
    half = length / 2.0
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]], dtype=np.float32)


def draw_info_card(image, corners, title, body):
    """Anchor a readable 2D card just above the detected marker using a homography."""
    pts = corners.reshape(4, 2).astype(np.float32)
    marker_w = max(80, int(np.linalg.norm(pts[1] - pts[0])))
    card_w, card_h = min(300, marker_w + 40), 86
    # The card is mapped to a quadrilateral above the marker, following its perspective.
    top = pts[0] * 0.65 + pts[1] * 0.35
    right = pts[1] * 0.65 + pts[2] * 0.35
    left = pts[0] * 0.65 + pts[3] * 0.35
    shift = (pts[0] - pts[3]) * 0.55
    dst = np.array([top + shift, top + shift + (pts[1] - pts[0]),
                    right + shift, left + shift], dtype=np.float32)
    # For small markers, keep the card attached and avoid extreme extrapolation.
    src = np.float32([[0, 0], [card_w - 1, 0], [card_w - 1, card_h - 1], [0, card_h - 1]])
    overlay = np.zeros((card_h, card_w, 3), dtype=np.uint8)
    overlay[:] = (35, 45, 58)
    cv2.putText(overlay, title[:27], (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, body[:35], (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (170, 230, 255), 1, cv2.LINE_AA)
    h = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(overlay, h, (image.shape[1], image.shape[0]))
    mask = cv2.warpPerspective(np.full((card_h, card_w), 255, np.uint8), h,
                               (image.shape[1], image.shape[0]))
    # Blend only the card pixels so the camera view remains visible elsewhere.
    image[mask > 0] = cv2.addWeighted(image, 0.35, warped, 0.65, 0)[mask > 0]


def process_image(image, marker_length=MARKER_LENGTH_M):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = aruco_dictionary()
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    annotated = image.copy()
    records = []
    if ids is None:
        return annotated, records

    cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
    camera_matrix, distortion = camera_model(image.shape[1], image.shape[0])
    object_points = marker_object_points(marker_length)
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        marker_id = int(marker_id)
        # solvePnP estimates the marker pose from its known physical corner geometry.
        ok, rvec, tvec = cv2.solvePnP(object_points, marker_corners.reshape(4, 2),
                                     camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        content = MARKER_CONTENT.get(marker_id, {
            "title": f"Unknown marker {marker_id}", "body": "No guide entry configured."})
        draw_info_card(annotated, marker_corners, content["title"], content["body"])
        if ok:
            cv2.drawFrameAxes(annotated, camera_matrix, distortion, rvec, tvec,
                              marker_length * 0.55, 2)
        records.append({"marker_id": marker_id, "detected": True,
                        "pose_solved": bool(ok),
                        "translation_m": np.round(tvec.flatten(), 4).tolist() if ok else None,
                        "title": content["title"]})
    return annotated, records


def run(input_path=None):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if input_path is None:
        input_path = DATA / "sample_scene.jpg"
        if not input_path.exists():
            generate_demo_assets()
    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Could not read input image: {input_path}")
    annotated, records = process_image(image)
    output_path = OUTPUT / "ar_guide_result.jpg"
    cv2.imwrite(str(output_path), annotated)
    report = {"input": str(input_path), "detected_marker_count": len(records),
              "markers": records,
              "note": "Synthetic perspective scene; use calibrated camera intrinsics for real footage."}
    (OUTPUT / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path, report
