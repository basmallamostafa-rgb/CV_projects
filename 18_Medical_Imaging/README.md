# Medical Imaging Screening Classifier

A transfer-learning baseline using a frozen ResNet-18 backbone and a new classification head. It supports training, held-out evaluation, confusion-matrix reporting and single-image inference. Choose one dataset/task (for example APTOS diabetic-retinopathy grades or a permitted chest-X-ray dataset); do not mix unrelated modalities in one model.

## Dataset layout
```text
data/images/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
```
Use patient-level splits, never image-level random splits when multiple images per patient exist. Preserve the dataset's original label definitions.

## Run
```bash
python -m pip install -r requirements.txt
python main.py train --data data/images --epochs 5
python main.py evaluate --data data/images/test --model models/medical_resnet18.pt
python main.py predict --image data/example.jpg --model models/medical_resnet18.pt
```

## Evaluation & improvements
Report macro-F1, per-class recall, confusion matrix and (for imbalanced datasets) balanced accuracy; include class counts. Compare frozen ResNet-18 with partial fine-tuning and class-weighted loss. Consider calibration and subgroup analysis only when metadata and sample sizes support it.

## Critical limitation
This is an educational research prototype, not a medical device and not suitable for diagnosis, triage or treatment decisions. Dataset bias, label noise and domain shift can cause dangerous errors. No accuracy is claimed until a patient-independent test set has been evaluated.
