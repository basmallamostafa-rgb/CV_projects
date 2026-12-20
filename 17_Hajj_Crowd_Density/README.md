# Crowd-Density Image Heuristic Demo

A classical image-processing demonstration that thresholds foreground/edge-like regions, filters connected components, and creates a smoothed heatmap with heuristic SAFE/CAUTION/OVERCROWDED labels.

## Run (Windows / VS Code)
```powershell
python -m pip install -r requirements.txt
python main.py
```

## My Improvements
- Saves a visual heatmap and intermediate demo outputs for inspection.
- Makes the current threshold/blob-based approach explicit rather than implying a trained density model.

## Limitations and safety
The blob count and thresholds are heuristic and have not been calibrated against a labeled crowd-counting dataset. This is not a validated crowd-safety system and must not be used for operational crowd control or safety decisions. A proper evaluation requires representative elevated-view data, ground-truth counts/density maps, and error analysis.


## Demo result
![Project demo result](assets/demo_result.png)

The heatmap and label are generated from the bundled synthetic elevated-view image. The blob count and thresholds have not been calibrated against real crowd counts.

## Practical note
A heatmap is useful for showing where image activity is concentrated, but it should not be treated as a people count. Ground-truth density maps would be needed to validate the estimate.

## Sample run result
The synthetic elevated-view image produced **145 candidate blobs** and the heuristic label `CAUTION`. This is not calibrated crowd counting or a safety rating.
