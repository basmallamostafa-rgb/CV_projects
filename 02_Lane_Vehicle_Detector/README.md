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
python main.py --input data/synthetic_lane_demo.mp4
```

Display the processed video:

```bash
python main.py --input data/synthetic_lane_demo.mp4 --display
```

## Output
The processed video is saved to `output/lane_detection.mp4` by default. Detected lane markings are displayed in green.

### Real-road sample
A road video from another GitHub project was used as an additional test input because the footage initially available to us was not giving reliable results with this implementation. The source video is included as `data/github_source_road_video.mp4`, and the processed result is `output/github_sample_lane_detection.mp4`.

Source: [rmcqueen/Road-Line-Detection – source.mp4](https://github.com/rmcqueen/Road-Line-Detection/blob/master/source.mp4). The video is not our original recording. Check the source repository's licence/terms before redistributing the input video publicly; attribution is provided here.

The supplied run processed **675 frames** at approximately **29.97 FPS** and produced the output video. This is a functional test on one sample clip, not a measured accuracy score or proof that the detector works reliably on all roads.

![Lane detection on the supplied road video](assets/real_video_frame_result.jpg)


## My Improvements
- Added weighted line fitting so longer Hough segments contribute more strongly to the estimated lane boundaries.
- Added temporal smoothing with a short history buffer to reduce frame-to-frame flicker.
- Added a trapezoidal road-region mask and slope/position filtering to reject many irrelevant line segments.
- Added a visible status message for full, partial, or missing lane detection.

## Limitations
Detection accuracy depends on lighting, road visibility, camera angle, and lane-marking condition. The current implementation focuses on lane-marking detection; vehicle detection is not implemented.


## Demo result
![Lane detector demo](assets/demo_result.png)

The image shows the lane-marking pipeline on the bundled synthetic road clip. It is a lane detector; vehicle detection is not part of the current implementation.

## Practical note
The temporal smoothing helps reduce flicker, but it can also make the displayed lane estimate react more slowly when the road direction changes.

## Sample run result
The bundled synthetic road clip was processed successfully: **24 frames**. The additional GitHub road sample was processed successfully: **675 frames**. These are functional smoke tests on the included clips, not real-world accuracy benchmarks.
