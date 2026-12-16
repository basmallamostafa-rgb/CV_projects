# Arabic OCR Character Classifier

A complete character-level Arabic OCR pipeline: adaptive-threshold preprocessing, a compact CNN, training, and single-character inference. It deliberately predicts **one segmented character per image**; full-word reading is a separate extension.

## Dataset layout
Place a labeled dataset such as AHCD/Hijja into `data/characters/`, with one directory per class: `data/characters/<class_name>/*.png`. Keep train/validation/test splits separate for a final report; do not evaluate on training images.

## Run
```bash
python -m pip install -r requirements.txt
python main.py train --data data/characters --epochs 12
python main.py predict --image path/to/one_character.png --model models/arabic_cnn.pt
```

## Method & experiments
Preprocessing resizes to 64×64, smooths noise, then uses adaptive Gaussian thresholding to cope with uneven paper backgrounds. The CNN uses three convolution stages, batch normalization, pooling and dropout. Compare adaptive thresholding against Otsu by changing `preprocess()` and report held-out accuracy, macro-F1 and a confusion matrix. A meaningful extension is augmentation for rotation, stroke thickness and translation.

## Evaluation protocol
Report per-class precision/recall/F1 and macro-F1 on a held-out test set. Split by writer when writer IDs exist to reduce handwriting leakage. No accuracy is claimed until the dataset is supplied and training is run.

## Limitations
The model classifies isolated character crops, not connected Arabic words. Arabic ligatures, dots, context-dependent letter shapes and segmentation errors require a word-level segmentation/sequence model.
