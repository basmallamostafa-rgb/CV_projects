# 06 — Sports Court Line Detector & Top-Down Tactical View

Classical OpenCV pipeline that segments court markings, detects line segments with HoughLinesP, and rectifies a perspective court view into a top-down image using a homography.

> **Dataset note:** The bundled `demo_court_synthetic.jpg` is generated programmatically for a reproducible smoke test. It is not a photograph of a real sports court. Replace it with a real court photo for a realistic evaluation.

## Run

```bash
pip install -r requirements.txt
python main.py
python main.py --experiments
```

Outputs are written to `output/`: `line_mask.png`, `detected_lines.jpg`, `topdown_view.jpg`, and `run_report.json`. The experiment command additionally writes `segmentation_experiment.json`.

## Pipeline

1. Gaussian blur and Canny edge detection.
2. HSV white-marking segmentation.
3. Hough line-segment detection.
4. Perspective rectification using four court corners ordered TL, TR, BR, BL.

## My Improvements

- **Combined evidence mask:** combines white-color evidence with edge evidence to reduce detections caused by bright floor patches or unrelated texture.
- **Segmentation comparison:** compares edge-only, color-only, and combined masks on the same input and records mask-pixel counts and Hough segment counts.
- **Reusable point projection:** `project_point()` maps a clicked/image coordinate into the top-down court coordinate system using the computed homography. This supports a future player/ball tactical overlay.
- **Reproducible synthetic smoke-test scene:** generates a perspective court and known corner coordinates so the pipeline can be run before a real photo is available.

## Real-photo setup

For a real court image, place it in `data/` and provide its four court-boundary corners in `data/demo_corners.json`, ordered top-left, top-right, bottom-right, bottom-left. Update `--image` to the image path. Corner coordinates must be measured in the original image. The bundled synthetic test does not establish real-world accuracy.

## Limitations

- The current demo uses known corner coordinates; automatic court-boundary corner estimation is not implemented.
- The segmentation experiment reports pixel and Hough-segment counts, not ground-truth precision/recall. A labelled real-court image is needed for accuracy claims.
- Court dimensions are normalized to a 900×600 output; this is a tactical visualization, not a metric calibration.


## Demo result
![Project demo result](assets/demo_result.jpg)

The result comes from a generated court image. The four court corners are supplied for this demo; automatic corner detection is not implemented yet.

## Practical note
Supplying the four corners makes the perspective transform repeatable. The next meaningful test is to measure those corners on a real court image and compare the detected lines with the actual court markings.

## Sample run result
The combined-mask run produced **86 Hough line segments** and a **900×600** normalized top-down view on the generated synthetic court. This is not a real-court precision/recall score.
