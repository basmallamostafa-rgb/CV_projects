# Project 12 — AR Museum & Campus Exhibit Guide

A minimal marker-based Augmented Reality guide. The application detects a known planar ArUco marker, estimates its pose with `solvePnP`, and draws an information card anchored to the marker.

## Pipeline
1. One-time camera model setup (approximate intrinsics for the bundled synthetic example; calibrate a real camera for real use).
2. Detect a known planar ArUco marker.
3. Estimate marker pose with `solvePnP` using its known physical size.
4. Render an information card anchored to the detected marker using a perspective homography.

## My Improvements
- **Multiple marker IDs with different content:** marker 0 and marker 1 trigger different campus-guide entries. This implements the catalog's stretch goal rather than stopping at one marker.
- **Pose diagnostics:** the report records whether `solvePnP` succeeded and the estimated translation for each detected marker.
- **Perspective-following overlay:** the information card is warped to follow the marker's perspective instead of being drawn as a fixed screen-space label.
- **Unknown-marker fallback:** detected IDs without configured content receive an explicit fallback label rather than crashing.

The comments in `src/ar_guide.py` explain why multi-marker routing, pose estimation, and perspective anchoring are used.

## Data and limitations
The bundled `data/sample_scene.jpg` is a **synthetic perspective test scene** generated from the project's own printable ArUco markers. It is not self-captured campus footage. The camera matrix is an approximate model for this synthetic test; real deployment requires camera calibration and testing with printed markers in the target environment. This is a marker-based demo, not a complete spatial-mapping AR system.

## Setup
```powershell
pip install -r requirements.txt
python main.py
```

Generate the printable markers and synthetic test scene again:
```powershell
python main.py --generate-demo
```

Process another image:
```powershell
python main.py --input path\to\your_image.jpg
```

## Outputs
- `output/ar_guide_result.jpg` — detected markers, axes, and anchored guide cards.
- `output/run_report.json` — marker IDs, matched content, and pose diagnostics.

## Dependencies
- OpenCV Contrib (provides `cv2.aruco`)
- NumPy


## Demo result
![Project demo result](assets/demo_result.jpg)

The demo scene is generated with the project markers. The camera parameters are approximate, so a real phone or webcam needs calibration before the overlay can be expected to line up accurately.

## Practical note
The overlay follows the marker perspective, which makes the demo more convincing than a fixed label. Its placement still depends on the camera model and the marker size being correct.

## Sample run result
The generated scene detected **2 ArUco markers** (IDs 0 and 1), and pose estimation succeeded for both. The camera model is approximate and the scene is synthetic.
