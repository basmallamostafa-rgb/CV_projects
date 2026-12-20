# Vehicle Detection and Line-Crossing Counter Demo

This project demonstrates foreground extraction with MOG2, morphological cleanup, centroid-based association, and virtual-line crossing counts. A separate transfer-learning classifier script is present, but it is not integrated into the counting pipeline in the current version.

## Run (Windows / VS Code)
```powershell
python -m pip install -r requirements.txt
python main.py
```

## Current implementation
- Detects moving foreground regions using MOG2.
- Cleans foreground masks with morphology.
- Associates detections using centroid proximity and counts line crossings.

## My Improvements
- Separates the counting pipeline from the optional classifier training code.
- Keeps the demo workflow reproducible and documents which capabilities are currently connected.

## Limitations
Per-class vehicle classification is not currently integrated with the tracker/count output. Real traffic footage, labeled vehicle crops, camera-specific tuning, and evaluation are needed before reporting real-world counting or classification performance.
