# Cairo Junction Vehicle Counter

A fixed-camera vehicle-flow counter using MOG2 background subtraction, morphological cleanup, connected components, centroid association and a virtual line-crossing counter. This is the complete classical detection/counting baseline from the project brief.

## Run
```bash
python -m pip install -r requirements.txt
python main.py --video data/junction.mp4
```
The annotated video and `output/count_report.json` are generated. Use a stationary camera and choose a counting line that vehicles cross once.

## Dataset & classification extension
Place a traffic video at `data/junction.mp4`. For the per-class CNN stage, collect and label cropped detections into `data/crops/train/{bus,car,motorcycle,truck}/` and `data/crops/val/{bus,car,motorcycle,truck}/`. Train MobileNetV3-Small with `python -m src.vehicle_classifier --data data/crops --epochs 5`. This produces a crop classifier checkpoint. The video counter remains a separate explainable MOG2 baseline; connecting a detector+classifier to every tracked crop is a next integration experiment, not silently inferred from contour size.

## Improvements & evaluation
The centroid association is intentionally simple and explainable; it can fail when vehicles overlap or move close together. Compare MOG2 `varThreshold` values (e.g. 16/32/48), minimum contour area, and centroid distance gate. Evaluate against manually counted clips using absolute count error and MAE across clips. Report day/night and shadow conditions separately.
