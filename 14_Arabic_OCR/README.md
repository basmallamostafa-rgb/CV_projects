# Arabic Character Preprocessing and Template-Matching Demo

A small OpenCV demonstration using the included synthetic Arabic-character samples. It applies Gaussian smoothing and adaptive thresholding, visualizes connected components, and compares a resized binary test image with stored templates using mean-squared pixel error.

## Run (Windows / VS Code)
```powershell
python -m pip install -r requirements.txt
python main.py --demo
```
The `--demo` flag is required. Outputs are written to `output/`: preprocessing image, component visualization, template-comparison image, and `prediction.json`.

## My Improvements
- The entry point now requires an explicit `--demo` option instead of silently running.
- Intermediate processing images and a machine-readable prediction report are saved.
- The report records the selected template, matching distance, and method.

## Limitations
The included samples are tiny synthetic fixtures. Connected components are visualized, but the current classifier compares the complete thresholded test image with each template; it does not classify each component separately. This is not a trained CNN and does not perform full Arabic word/line OCR. No real-world accuracy claim is made.


## Demo result
![Project demo result](assets/demo_result.png)

The included Arabic characters are tiny synthetic samples. The current comparison is template matching on the full thresholded image, not full word or line recognition.

## Practical note
Template matching is easy to inspect, but it is sensitive to character size, position and shape. Segmenting individual characters would be a necessary next step before attempting word-level OCR.

## Sample run result
The synthetic template-matching demo returned character **ث** with binary-template distance **0.0**. The sample is tiny and synthetic; this is not word-level OCR performance.
