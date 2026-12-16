# Deepfake / Face-Swap Frame Detector

Transfer-learned EfficientNet-B0 binary classifier with optional face cropping and video-level aggregation. The model samples frames, predicts fake probability per frame, then reports the median score for the clip.

## Dataset
Use a legally accessible, consented dataset (for example a permitted FaceForensics++ subset). Prepare: `data/faces/train/{fake,real}/` and `data/faces/val/{fake,real}/`, with extracted face/frame images. Keep all frames from the same source video in only one split; otherwise near-duplicate leakage can inflate results. Check dataset terms before redistribution.

## Run
```bash
python -m pip install -r requirements.txt
python main.py train --data data/faces --epochs 5
python main.py predict --video path/to/clip.mp4 --model models/deepfake.pt
```

## Design choices & experiments
EfficientNet-B0 is used as a frozen pretrained feature extractor; only the final classifier is trained by default to reduce compute. Face crops are attempted with OpenCV Haar detection; the full frame is retained when no face is found. Compare full-frame vs face-crop inputs, frozen vs partially unfrozen backbone, and median vs majority-vote video aggregation. Save per-video scores and report ROC-AUC, precision, recall, F1 and confusion matrix.

## Responsible use
This is a research screening aid, not proof that a person or video is fake. Compression, lighting, source domain and unseen manipulation methods can break generalization. Never use a prediction alone to accuse, identify, or make consequential decisions about a person. No model accuracy is claimed without a valid held-out video-level test.
