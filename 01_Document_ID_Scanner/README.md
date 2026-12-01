# Automatic Document & ID Scanner

**Status:** Initial implementation — needs testing with real input photos.

Turn an angled phone photo of a page or ID-style card into a flattened, high-contrast scan.

## Pipeline
1. Resize and convert to grayscale.
2. Apply Gaussian blur and Canny edge detection.
3. Find the largest plausible four-corner contour.
4. Apply a four-point perspective transform (homography).
5. Apply adaptive thresholding to create a scan-like output.

## Project structure
```text
01_Document_ID_Scanner/
├── src/
│   └── scanner.py
├── data/
│   └── input/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
Python 3.9+ is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run
Place a test photo in `data/input/`, then run:

```bash
python src/scanner.py --input data/input/your_photo.jpg --output results
```

The program saves:
- `edges.png` — Canny edge map
- `detected_corners.png` — detected page boundary
- `perspective_corrected.png` — flattened color image
- `scanned.png` — adaptive-threshold scan

## Limitations and next steps
- Automatic contour detection can fail with cluttered backgrounds, low contrast, shadows, or partly hidden page corners.
- The current version selects the first large four-corner contour; it does not yet include manual corner selection.
- Test on 30–50 photos with different angles and lighting, as suggested by the course catalog.
- Record detection success rate and qualitative scan quality after testing. Do not report unmeasured accuracy.

## Data and privacy
Use your own sample pages or public, non-sensitive sample documents. Do not commit real IDs, personal documents, or private information to GitHub.
