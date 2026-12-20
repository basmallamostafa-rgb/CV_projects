# Egyptian Crop Leaf-Disease Classifier

A two-stage computer-vision study for classifying leaf images into **healthy**, **leaf_spot**, and **powdery_mildew** categories. The project follows the CSE381/CSE5635 catalog brief: a classical color/texture + kNN baseline, followed by transfer learning with a frozen pretrained CNN backbone and a newly trained classification head.

> **Important:** This repository does not include a real agricultural dataset or claim real-world diagnostic accuracy. Use a properly licensed PlantVillage-style dataset and keep its original labels. The built-in `--demo` uses synthetic illustrations only to smoke-test the classical pipeline; it is not model training or disease validation.

## Pipeline

1. **Classical baseline:** HSV color histogram + grayscale texture statistics (Laplacian variance and Canny edge density) → StandardScaler → distance-weighted kNN.
2. **Transfer learning:** pretrained MobileNetV3-Small → freeze feature extractor → replace and train final classifier layer.
3. **Evaluation:** test-set accuracy, per-class precision/recall/F1, and confusion matrix.
4. **Prediction:** class probabilities and confidence-aware abstention.

## My Improvements

- **Color + texture descriptor:** color histograms are complemented by texture and edge statistics, reducing dependence on color alone under changing illumination.
- **Classical-vs-deep comparison:** the project keeps a kNN baseline alongside the transfer-learning CNN so the improvement can be measured rather than assumed.
- **Confidence-aware abstention:** predictions below a configurable 0.60 confidence threshold are marked uncertain and sent for manual review instead of forcing a potentially misleading disease label.
- **Reproducible evaluation report:** per-class metrics and a confusion matrix are saved as JSON for transparent comparison.

These are implementation choices, not claims of improved accuracy. Actual gains must be established on a held-out real dataset.

## Dataset layout

Download a suitable dataset separately (for example, a PlantVillage-style dataset from Kaggle; check the dataset's license and label definitions). Arrange images as follows:

```text
data/
  train/
    healthy/
    leaf_spot/
    powdery_mildew/
  test/
    healthy/
    leaf_spot/
    powdery_mildew/
```

The folder names must match the three class names in `src/leaf_disease.py`. If your dataset uses different disease names, update `CLASSES` and preserve the original label meaning. Do not mix near-duplicate images of the same leaf across train and test.

## Setup (Windows / VS Code)

```powershell
pip install -r requirements.txt
```

## Run

Synthetic smoke test (no real dataset needed):

```powershell
python main.py --demo
```

Train both models on your real training folders:

```powershell
python main.py --train
```

The first CNN training run downloads pretrained MobileNetV3 weights and therefore needs internet access. Training is set to five epochs as a practical starter; tune epochs and hyperparameters only after checking validation performance.

Evaluate the classical baseline on `data/test`:

```powershell
python main.py --evaluate
```

Predict with the trained CNN:

```powershell
python main.py --predict "data/test/healthy/example.jpg"
```

## Outputs

- `output/synthetic_demo_leaf.jpg` and `output/demo_report.json` — synthetic smoke-test only.
- `output/classical_knn.joblib` — trained classical model.
- `output/mobilenet_leaf_classifier.pth` — trained CNN checkpoint.
- `output/evaluation_report.json` — classical baseline metrics on the test split.

## Limitations

- The CNN and classical model cannot be meaningfully trained or evaluated until a real labelled dataset is added.
- The current evaluation command reports the classical baseline. CNN test-set evaluation and a side-by-side accuracy-delta table are the next extension after the dataset is installed.
- Results can be biased by background, lighting, camera, crop type, and dataset source. Use a held-out split and, ideally, locally captured Egyptian crop images.
- This is an educational prototype, not an agricultural diagnosis system.

## Code map

- `main.py` — command-line entry point.
- `src/leaf_disease.py` — feature extraction, synthetic smoke test, kNN training/evaluation, transfer-learning training, and CNN prediction.


## Demo result
![Project demo result](assets/demo_result.jpg)

The bundled demo uses synthetic leaf illustrations. It checks that the feature and prediction path runs; it is not evidence that the classifier can identify disease in real crops.

## Practical note
The classical baseline and the MobileNet training path are separate parts of the project. A fair comparison needs a real labelled dataset and the same held-out test split for both models.

## Sample run result
The synthetic smoke test completed and returned the demo label `leaf_spot`. This is not a trained disease model result or an accuracy measurement.
