# Medical-Image Feature-Baseline Demonstration

An educational baseline that extracts simple grayscale histogram and gradient/statistical features and uses a Logistic Regression classifier. It is not the transfer-learned CNN described as a possible extension in the project catalog.

## Run (Windows / VS Code)
```powershell
python -m pip install -r requirements.txt
python main.py
```

## Current implementation
- Extracts compact grayscale histogram and gradient/statistical features.
- Uses feature scaling and a class-balanced Logistic Regression baseline.
- The training/evaluation workflow expects labeled `data/train` and `data/test` class folders.

## My Improvements
- Uses an interpretable classical feature baseline as a starting point.
- Reports classification metrics and a confusion matrix when valid labeled data are supplied.

## Limitations and safety
The repository does not include a validated clinical dataset. Do not interpret outputs as diagnoses or use them for patient care. A meaningful study requires a licensed public dataset, patient-level separation between training and test data, class-imbalance analysis, and independent validation.


## Demo result
![Project demo result](assets/demo_result.png)

The reported result uses synthetic medical-like images. It only checks the feature and classifier workflow; it is not a clinical result and should not be used for diagnosis.

## Practical note
The histogram and gradient features provide a simple baseline that is easy to inspect. Medical-image performance would need a real, properly split dataset and independent validation before any clinical interpretation.

## Sample run result
The educational classifier evaluated **24 synthetic medical-like images** (12 per class) and recorded 100% accuracy on that synthetic split. This result is not clinical evidence and must not be generalized to medical images.
