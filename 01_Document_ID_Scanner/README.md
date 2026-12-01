# Automatic Document & ID Scanner

OpenCV document detection, perspective correction, adaptive threshold scan, desktop GUI and PDF export.

## Install
`python -m pip install -r requirements.txt`

## Run GUI
`python src/app.py`

Choose a photo with all four document corners visible, scan it, then export the result as PDF. Intermediate PNG results are saved in `results/`.

This is a classical computer-vision baseline. Test different lighting, angles and backgrounds; do not claim accuracy until measured.
