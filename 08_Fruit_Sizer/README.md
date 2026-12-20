# 08 — Photogrammetric Fruit & Produce Sizer

A classical computer-vision project that estimates produce dimensions from a calibrated image. The reference object and produce must lie on the **same flat plane** and the camera should be close to perpendicular to that plane.

## Pipeline

1. Configure a known reference width and its measured pixel width in `config.json`.
2. Calculate `pixels_per_mm` from that reference.
3. Segment the produce using GrabCut (default) or Otsu thresholding.
4. Clean the mask and retain the largest connected component.
5. Convert the bounding-box dimensions and contour area from pixels to millimetres.
6. Report an equivalent-area diameter and a simple HSV-based dominant-color group.

## My Improvements

- **Otsu vs GrabCut comparison:** `main.py --experiments` runs both segmentation methods on the same image and compares their masks against a supplied ground-truth mask using Intersection over Union (IoU).
- **Color-group estimate:** the segmented pixels are summarized in HSV to report a transparent color category (red/orange/yellow/green-dominant). This is a color proxy only, not a scientifically validated ripeness classifier.
- **Morphological cleanup + largest-component selection:** reduces small isolated mask fragments before measurement.
- **Explicit calibration configuration:** the known reference size and its pixel width are kept in `config.json`, so the scale assumption is visible and editable rather than hidden in code.

The implementation comments in `src/fruit_sizer.py` explain why the reference calibration, mask cleanup, and method comparison are used.

## Bundled test data and actual test results

`data/sample_tomato.png` and `data/ground_truth_mask.png` are **synthetic test assets generated for this project**, not photographs of a real tomato. They let the segmentation methods be evaluated against a known mask before testing real produce.

Executed test results on the bundled synthetic image:

| Method | IoU vs synthetic ground truth | Equivalent diameter |
|---|---:|---:|
| Otsu | 0.9910 | 52.36 mm |
| GrabCut | 0.9996 | 52.58 mm |

The GrabCut run produced a measured bounding box of 48.83 mm × 56.83 mm. These are results on the synthetic sample only; they do not establish real-world measurement accuracy.

## Install and run

```powershell
pip install -r requirements.txt
python main.py
python main.py --method otsu
python main.py --experiments
```

Outputs are written to `output/`:

- `grabcut_measurement.jpg` / `otsu_measurement.jpg`
- `grabcut_mask.png` / `otsu_mask.png`
- `grabcut_report.json` / `otsu_report.json`
- `segmentation_comparison.json`

## Using a real produce photo

1. Photograph one fruit on a flat, matte background, with a ruler or reference card beside it on the same plane.
2. Measure the visible pixel width of the known reference in the image.
3. Update `reference_object.known_width_mm` and `reference_object.pixel_width` in `config.json`.
4. Adjust `produce_roi` to enclose the produce object, then run `python main.py`.

Perspective distortion, shadows, occlusion, and a reference object at a different depth can affect the measurement. The current project is a single-image, planar calibration demo, not a calibrated 3D measurement system.


## Demo result
![Project demo result](assets/demo_result.jpg)

The bundled fruit image and mask are test assets. The size estimate uses the supplied pixel-to-millimetre calibration, so changing the camera distance or reference setup changes the measurement.

## Practical note
The calibration step is just as important as the segmentation. A clean mask can still produce the wrong physical size if the reference object is not in the same plane as the fruit.

## Sample run result
On the included calibrated tomato sample, GrabCut estimated **48.83 mm × 56.83 mm** (equivalent diameter **52.58 mm**) at 6 pixels/mm. The measurement depends on the supplied calibration and same-plane assumption.
