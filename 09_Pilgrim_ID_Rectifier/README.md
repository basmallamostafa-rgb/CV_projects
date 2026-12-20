# 09 — Pilgrim ID & Luggage-Tag Rectifier

## Overview
A classical computer-vision pipeline that detects a document/tag quadrilateral, rectifies perspective with a homography, corrects global color cast, and improves local contrast with CLAHE. The bundled sample is synthetic and contains fictional text; it is not a real pilgrim ID.

## Pipeline
1. Gaussian blur + Canny edges + contour approximation to detect four document corners.
2. Perspective rectification using `getPerspectiveTransform` and `warpPerspective`.
3. Gray-world white balance to reduce channel color cast.
4. LAB-space CLAHE to improve local luminance contrast.

## My Improvements
- **Gray-world white balance:** estimates per-channel gains from image means to compensate for color cast before contrast enhancement.
- **CLAHE parameter experiment:** compares clip limits 1.5, 2.5, and 4.0 using grayscale standard deviation as a simple contrast proxy. This is not an OCR accuracy metric.
- **Intermediate outputs:** saves rectified, white-balanced, and enhanced stages separately to make the effect inspectable.
- **Configurable input and enhancement:** `--input` and clip-limit parameter make the pipeline reusable.

## Run
```powershell
pip install -r requirements.txt
python main.py
python main.py --experiments
```
Alternative image:
```powershell
python main.py --input data/samples/your_tag.jpg --experiments
```

## Outputs
- `output/rectified.jpg` — perspective-corrected document.
- `output/balanced.jpg` — after white balance.
- `output/enhanced.jpg` — final CLAHE-enhanced result.
- `output/run_report.json` and `output/clahe_experiment.json` — detected corners, gains, and experiment measurements.

## Limitations
The sample test is synthetic. Automatic corner detection may fail when document edges are occluded, low contrast, or outside the frame; the current pipeline does not guarantee OCR readability. The catalog stretch goal is OCR with character-accuracy reporting; OCR is not included in this baseline. Test on real, non-sensitive sample tags before making deployment claims. Avoid using real identity documents or personal data in a public repository.


## Demo result
![Project demo result](assets/demo_result.jpg)

The bundled tag is synthetic and contains fictional text. The output demonstrates perspective correction, white balance and contrast enhancement; it does not read or verify identity information.

## Practical note
Rectifying the tag improves its shape for later processing, but it does not guarantee that the text becomes readable. OCR would need to be added and evaluated separately.

## Sample run result
The included sample was rectified to **973×595 px**. The CLAHE comparison recorded grayscale standard deviations of 39.06, 38.703, and 38.311 for clip limits 1.5, 2.5, and 4.0 respectively; this is a contrast descriptor, not OCR accuracy.
