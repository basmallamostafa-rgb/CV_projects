# Hajj / Umrah Crowd Density Estimator

A runnable classical baseline that extracts candidate foreground/edge blobs and produces a spatial activity heatmap. On video it uses MOG2 background subtraction and tracks the proxy over time. This is a **density proxy**, not a validated people counter or safety system.

## Run
```bash
python -m pip install -r requirements.txt
python main.py --image data/elevated_crowd.jpg
python main.py --video data/crowd_clip.mp4
```

## Outputs
Image mode writes `density_heatmap.png`, `candidate_mask.png` and `density_report.json`. Video mode writes `density_over_time.json`.

## Data and experiments
Use an elevated-view crowd image/video or a public crowd-counting dataset such as ShanghaiTech, respecting its license. Compare `--min-area` values (40/80/140) and MOG2 thresholds. For a research-grade estimator, train a density-regression CNN on images with point annotations and evaluate MAE/RMSE against ground-truth counts; this classical proxy must not be presented as that model.

## Safety limitation
No safe/caution/overcrowded decision is made. Blob count is sensitive to camera motion, shadows, clothing texture and occlusion. Do not use this prototype for real crowd-control or emergency decisions.
