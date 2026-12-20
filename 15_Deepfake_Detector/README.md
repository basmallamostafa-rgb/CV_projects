# Frame Blur/Edge Heuristic Demonstration

This project currently demonstrates a simple frame-level sharpness and edge heuristic with video-level aggregation. It is **not a validated deepfake detector**.

## Run (Windows / VS Code)
```powershell
python -m pip install -r requirements.txt
python main.py --demo
```

## Current implementation
- Computes Laplacian-variance and Canny-edge features for frames.
- Produces a heuristic frame label and aggregates frame labels for a video-level demo result.
- Saves annotated output and score/report files where supported by the included demo.

## My Improvements
- Keeps the demo reproducible with the included synthetic fixtures.
- Exposes intermediate frame scores and an aggregate result for inspection.
- Documents the heuristic nature of the current method to avoid presenting it as forensic evidence.

## Limitations
Blur and edge statistics alone cannot reliably distinguish real from manipulated media. A proper deepfake project requires face detection/cropping, a trained model using a licensed real/fake dataset, subject/video-independent evaluation, and calibrated reporting. Do not use this demo to make authenticity or forensic decisions.


## Demo result
![Project demo result](assets/demo_result.png)

The demo processes a generated video and labels frames using blur and edge statistics. These labels are heuristic and do not indicate whether a video is genuinely manipulated.

## Practical note
Sharpness and edge density are simple signals, not reliable proof of authenticity. A real detector would need a trained model and evaluation on separate real and manipulated videos.

## Sample run result
The synthetic video demo processed **40 frames**; 20 were marked “fake-like” by the blur/edge heuristic and the video-level vote was “REAL-LIKE”. This is not validated deepfake detection.
