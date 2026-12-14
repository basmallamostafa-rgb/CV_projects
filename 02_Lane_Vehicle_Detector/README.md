# Ring-Road Lane & Vehicle-Edge Detector

**Status: Implemented – Lane Detection**

## Goal
A classical computer vision system for detecting visible lane markings in forward-facing dashcam footage.

## Processing Pipeline
1. Grayscale conversion.
2. Gaussian Blur for noise reduction.
3. Canny Edge Detection.
4. Trapezoidal Region of Interest (ROI).
5. Probabilistic Hough Line Transform (HoughLinesP).
6. Left and right lane separation using slope and position.
7. Temporal smoothing across consecutive frames.
8. Lane-line visualization on the original video.

## Technologies
- Python
- OpenCV
- NumPy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --input road_video.mp4
```

Display the processed video:

```bash
python main.py --input road_video.mp4 --display
```

## Output
The processed video is saved to `output/lane_detection.mp4` by default. Detected lane markings are displayed in green.

## Limitations
Detection accuracy depends on lighting, road visibility, camera angle, and lane-marking condition. The current implementation focuses on lane-marking detection; vehicle detection is not implemented.
