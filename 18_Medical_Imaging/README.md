# Medical Imaging Screening Classifier

A reproducible synthetic-image baseline with feature extraction, stratified train/test evaluation, confusion matrix, precision/recall, and prediction. Not for clinical use.

## Quick start (Windows / VS Code)
```powershell
python -m pip install -r requirements.txt
python main.py
```

The `--demo` command uses the included sample data, runs the pipeline, and writes real output files into `output/`.

## Folders
- `data/`: small reproducible sample inputs (synthetic demonstration data where noted).
- `src/`: processing and evaluation code.
- `output/`: generated visualizations/reports from the included demo run.
- `models/`: saved demo model/artifacts where applicable.

## My Improvements
- The demo is reproducible and runs without downloading a large external dataset.
- Intermediate results and a machine-readable JSON report are saved, not just displayed.
- Parameters are exposed through the command line where relevant so the effect can be compared.

## Important limitations
The included data are small synthetic fixtures for verifying that the code runs. They are not a substitute for the public datasets described in the project proposal and must not be used to claim real-world accuracy. For a proper study, replace them with appropriately licensed, real labeled data and retrain/evaluate.
