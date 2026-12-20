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


## Demo result
![Project demo result](assets/demo_result.png)

The sample result comes from the bundled synthetic traffic clip. The tracker counts line crossings; the separate vehicle-classifier training script is not connected to this counting result.

## Practical note
Centroid matching is lightweight and works for a controlled demo, but nearby vehicles can merge into one foreground region or swap identities. Real traffic footage is needed to measure counting errors.

## Sample run result
The synthetic traffic clip processed **90 frames** and recorded **12 line crossings**. This is not a real traffic count benchmark.
