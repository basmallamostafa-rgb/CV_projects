# Automatic Document & ID Scanner

OpenCV document detection, perspective correction, adaptive threshold scan, desktop GUI and PDF export.

## Install
`python -m pip install -r requirements.txt`

## Run GUI
`python src/app.py`

Choose a photo with all four document corners visible, scan it, then export the result as PDF. Intermediate PNG results are saved in `results/`.

This is a classical computer-vision baseline. Test different lighting, angles and backgrounds; do not claim accuracy until measured.

## My Improvements
- Added a desktop GUI so the image can be selected and scanned without editing a file path in code.
- Added a PDF export action for the processed, thresholded scan.
- Saved intermediate outputs (detected-corner preview, perspective-corrected page, and final scan) to a results folder to make the pipeline easier to inspect.
- Added input checks and clear error messages for unreadable images and documents whose four corners cannot be detected.



## Demo result
![Project demo result](assets/demo_result.png)

This visual is from the included sample or synthetic demonstration. It is illustrative and is not a real-world accuracy claim.


## Sample run result
The included generated sample passed four-corner detection, perspective correction, and adaptive thresholding. This is a functional smoke test, not a detection-accuracy measurement.
